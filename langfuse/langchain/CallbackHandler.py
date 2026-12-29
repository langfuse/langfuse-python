import threading
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Type,
    Union,
    cast,
)
from uuid import UUID

import pydantic
from opentelemetry import baggage, context, trace
from opentelemetry.context import _RUNTIME_CONTEXT

from langfuse import propagate_attributes
from langfuse._client.attributes import LangfuseOtelSpanAttributes
from langfuse._client.client import Langfuse
from langfuse._client.get_client import get_client
from langfuse._client.propagation import (
    _detach_context_token_safely,
    _get_propagated_baggage_key,
    _get_propagated_context_key,
    propagated_keys,
)
from langfuse._client.span import (
    LangfuseAgent,
    LangfuseChain,
    LangfuseGeneration,
    LangfuseRetriever,
    LangfuseSpan,
    LangfuseTool,
)
from langfuse._utils import _get_timestamp
from langfuse.langchain.utils import _extract_model_name, _normalize_tool_definition
from langfuse.logger import langfuse_logger
from langfuse.types import TraceContext

try:
    from langchain_core.agents import AgentAction, AgentFinish
    from langchain_core.callbacks import (
        BaseCallbackHandler as LangchainBaseCallbackHandler,
    )
    from langchain_core.documents import Document
    from langchain_core.messages import (
        AIMessage,
        BaseMessage,
        ChatMessage,
        FunctionMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
    )
    from langchain_core.outputs import ChatGeneration, LLMResult

except ImportError:
    raise ModuleNotFoundError(
        "Please install langchain-core>=1 to use the Langfuse langchain integration: 'pip install \"langchain-core>=1\"'"
    )

_var_child_runnable_config: Optional[ContextVar[Any]]
try:
    from langchain_core.runnables.config import (
        var_child_runnable_config as _var_child_runnable_config,
    )
except ImportError:
    _var_child_runnable_config = None

LANGSMITH_TAG_HIDDEN: str = "langsmith:hidden"
CONTROL_FLOW_EXCEPTION_TYPES: Set[Type[BaseException]] = set()
LANGGRAPH_COMMAND_TYPE: Optional[Type[Any]] = None
MAX_PENDING_RESUME_TRACE_CONTEXTS = 1024

try:
    from langgraph.errors import GraphBubbleUp

    CONTROL_FLOW_EXCEPTION_TYPES.add(GraphBubbleUp)
except ImportError:
    pass

try:
    from langgraph.types import Command as LangGraphCommand

    LANGGRAPH_COMMAND_TYPE = LangGraphCommand
except ImportError:
    pass


@dataclass
class _RunState:
    parent_run_id: Optional[UUID]
    root_run_id: UUID


@dataclass
class _RootRunState:
    run_ids: Set[UUID] = field(default_factory=set)
    resume_key: Optional[str] = None
    base_context: Optional[context.Context] = None
    propagation_context: Optional[context.Context] = None
    outer_span_key: Optional[tuple[int, int]] = None


@dataclass(frozen=True)
class _AttachedContextEntry:
    handler_ref: weakref.ReferenceType["LangchainCallbackHandler"]
    attachment_id: object
    run_id: UUID
    root_run_id: UUID
    callback_type: str
    nesting_parent_run_id: Optional[UUID]
    is_top_level: bool
    span: trace.Span
    base_context: context.Context
    restore_context: context.Context
    attached_context: context.Context
    token: Optional[Token[context.Context]]


_CALLBACK_ATTACHMENT_KEY = context.create_key("langfuse_langchain_callback_attachment")

_ACTIVE_CALLBACK_CONTEXTS: ContextVar[tuple[_AttachedContextEntry, ...]] = ContextVar(
    "langfuse_langchain_active_callback_contexts",
    default=(),
)

_MAX_STALE_CALLBACK_CONTEXTS = 32
_STALE_CALLBACK_CONTEXTS: ContextVar[tuple[_AttachedContextEntry, ...]] = ContextVar(
    "langfuse_langchain_stale_callback_contexts",
    default=(),
)

_OUTER_SPAN_LOCK = threading.Lock()
_ACTIVE_OUTER_SPAN_ROOTS: Dict[tuple[int, int], Set[UUID]] = {}

_ALL_PROPAGATED_CONTEXT_KEYS: tuple[str, ...] = tuple(
    _get_propagated_context_key(key) for key in (*propagated_keys, "attach_skills")
)


def _get_current_runnable_parent_run_id() -> Optional[UUID]:
    if _var_child_runnable_config is None:
        return None

    child_config = _var_child_runnable_config.get()
    if not isinstance(child_config, dict):
        return None

    callbacks = child_config.get("callbacks")
    parent_run_id = getattr(callbacks, "parent_run_id", None)
    return parent_run_id if isinstance(parent_run_id, UUID) else None


def _is_entry_live(entry: _AttachedContextEntry) -> bool:
    handler = entry.handler_ref()
    return handler is not None and entry.run_id in handler._runs


def _context_belongs_to_entry(
    current_context: context.Context, entry: _AttachedContextEntry
) -> bool:
    if current_context is entry.attached_context:
        return True

    if current_context.get(_CALLBACK_ATTACHMENT_KEY) is not entry.attachment_id:
        return False

    current_span = trace.get_current_span(current_context)
    if entry.span.get_span_context().is_valid:
        return current_span is entry.span
    return not current_span.get_span_context().is_valid


def _restore_attachment_key(
    ctx: context.Context, target_context: context.Context
) -> context.Context:
    target_attachment = target_context.get(_CALLBACK_ATTACHMENT_KEY)
    if target_attachment is None:
        if _CALLBACK_ATTACHMENT_KEY not in ctx:
            return ctx
        return context.Context(
            {k: v for k, v in ctx.items() if k != _CALLBACK_ATTACHMENT_KEY}
        )
    if ctx.get(_CALLBACK_ATTACHMENT_KEY) is target_attachment:
        return ctx
    return context.set_value(_CALLBACK_ATTACHMENT_KEY, target_attachment, ctx)


def _replace_propagated_attributes_context(
    current_context: context.Context,
    *,
    source_context: context.Context,
    target_context: context.Context,
) -> context.Context:
    # Value-based isolation: entries in current_context that still match
    # source_context are treated as inherited from the sibling run and replaced
    # with target_context (preserving non-Langfuse keys and distinct overrides).
    updated: Dict[str, Any] = dict(current_context)
    changed = False

    for context_key in _ALL_PROPAGATED_CONTEXT_KEYS:
        current_value = current_context.get(context_key)
        source_value = source_context.get(context_key)
        target_value = target_context.get(context_key)

        new_value: Any
        if isinstance(current_value, dict):
            external_entries = {
                k: v
                for k, v in current_value.items()
                if not isinstance(source_value, dict)
                or k not in source_value
                or source_value[k] != v
            }
            if isinstance(target_value, dict):
                merged_dict = target_value | external_entries
                new_value = merged_dict if merged_dict else None
            else:
                new_value = external_entries if external_entries else None
        elif isinstance(current_value, list):
            source_items = (
                set(source_value) if isinstance(source_value, list) else set()
            )
            external_items = [
                item for item in current_value if item not in source_items
            ]
            if isinstance(target_value, list):
                merged_list = list(target_value) + [
                    item for item in external_items if item not in target_value
                ]
                new_value = merged_list if merged_list else None
            else:
                new_value = external_items if external_items else None
        elif current_value is None or current_value == source_value:
            new_value = target_value
        else:
            new_value = current_value

        if new_value is None:
            if context_key in updated:
                del updated[context_key]
                changed = True
        elif updated.get(context_key) != new_value:
            updated[context_key] = new_value
            changed = True

    result = context.Context(updated) if changed else current_context

    baggage_entries = baggage.get_all(context=result)
    if not baggage_entries:
        return result

    # Reconcile Langfuse baggage independently from local OTel context values:
    # only restore values already present in target_baggage so local-only
    # (as_baggage=False) attributes are never promoted into outgoing baggage.
    source_baggage = baggage.get_all(context=source_context)
    target_baggage = baggage.get_all(context=target_context)
    for key in propagated_keys:
        context_key = _get_propagated_context_key(key)
        baggage_key = _get_propagated_baggage_key(key)
        source_value = source_context.get(context_key)

        if key in ("metadata", "experiment_metadata", "experiment_item_metadata"):
            prefix = f"{baggage_key}_"
            source_dict = source_value if isinstance(source_value, dict) else {}
            for b_key, b_val in list(baggage_entries.items()):
                if not b_key.startswith(prefix):
                    continue
                meta_key = b_key[len(prefix) :]
                inherited_from_source = (
                    meta_key in source_dict and source_dict[meta_key] == b_val
                ) or (b_key in source_baggage and source_baggage[b_key] == b_val)
                if inherited_from_source and target_baggage.get(b_key) != b_val:
                    if b_key in target_baggage:
                        result = baggage.set_baggage(
                            name=b_key,
                            value=target_baggage[b_key],
                            context=result,
                        )
                    else:
                        result = baggage.remove_baggage(name=b_key, context=result)
        elif baggage_key in baggage_entries:
            b_val = baggage_entries[baggage_key]
            if isinstance(b_val, list):
                source_b_val = source_baggage.get(baggage_key)
                source_items = (
                    set(source_value) if isinstance(source_value, list) else set()
                )
                if isinstance(source_b_val, list):
                    source_items |= set(source_b_val)
                target_b_val = target_baggage.get(baggage_key)
                target_items = (
                    list(target_b_val) if isinstance(target_b_val, list) else []
                )
                target_item_set = set(target_items)
                if any(
                    item in source_items and item not in target_item_set
                    for item in b_val
                ):
                    external_b_items = [
                        item for item in b_val if item not in source_items
                    ]
                    merged_b_items = target_items + [
                        item for item in external_b_items if item not in target_item_set
                    ]
                    if merged_b_items:
                        result = baggage.set_baggage(
                            name=baggage_key,
                            value=cast(Any, merged_b_items),
                            context=result,
                        )
                    else:
                        result = baggage.remove_baggage(
                            name=baggage_key, context=result
                        )
            elif (
                (
                    source_value is not None
                    and b_val
                    == (
                        str(source_value)
                        if isinstance(source_value, int)
                        else source_value
                    )
                )
                or (
                    baggage_key in source_baggage
                    and source_baggage[baggage_key] == b_val
                )
            ) and target_baggage.get(baggage_key) != b_val:
                if baggage_key in target_baggage:
                    result = baggage.set_baggage(
                        name=baggage_key,
                        value=target_baggage[baggage_key],
                        context=result,
                    )
                else:
                    result = baggage.remove_baggage(name=baggage_key, context=result)

    return result


def _restore_otel_context(
    target_context: context.Context,
    *,
    token: Optional[Token[context.Context]] = None,
) -> None:
    if token is not None:
        try:
            _RUNTIME_CONTEXT.detach(token)
            return
        except Exception:
            pass

    context.attach(target_context)


def _restore_otel_context_for_entry(entry: _AttachedContextEntry) -> bool:
    current_context = context.get_current()
    if current_context is entry.attached_context:
        _restore_otel_context(entry.restore_context, token=entry.token)
        return True

    if not _context_belongs_to_entry(current_context, entry):
        return False

    patched_context = _replace_propagated_attributes_context(
        current_context,
        source_context=entry.attached_context,
        target_context=entry.restore_context,
    )
    restore_span = trace.get_current_span(entry.restore_context)
    patched_context = trace.set_span_in_context(restore_span, patched_context)
    patched_context = _restore_attachment_key(patched_context, entry.restore_context)
    context.attach(patched_context)
    return False


def _remember_stale_entry(entry: _AttachedContextEntry) -> None:
    stale = _STALE_CALLBACK_CONTEXTS.get()
    stale_entry = replace(entry, token=None)
    _STALE_CALLBACK_CONTEXTS.set((*stale, stale_entry)[-_MAX_STALE_CALLBACK_CONTEXTS:])


def _unwind_stale_entries() -> None:
    stale = _STALE_CALLBACK_CONTEXTS.get()
    if not stale:
        return

    # Keep entries in the bounded ring buffer because multiple nested external
    # tokens can re-expose the same ended span on successive detaches.
    visited_indices: Set[int] = set()
    while True:
        current_context = context.get_current()
        match_index: Optional[int] = None
        for index in range(len(stale) - 1, -1, -1):
            if index in visited_indices:
                continue
            entry = stale[index]
            if _context_belongs_to_entry(current_context, entry):
                match_index = index
                break

        if match_index is None:
            break

        visited_indices.add(match_index)
        entry = stale[match_index]
        if not _restore_otel_context_for_entry(entry):
            if _context_belongs_to_entry(context.get_current(), entry):
                break


def _prune_dead_entries() -> tuple[_AttachedContextEntry, ...]:
    stack = _ACTIVE_CALLBACK_CONTEXTS.get()
    if stack and not all(_is_entry_live(entry) for entry in stack):
        entries = list(stack)
        index = len(entries) - 1
        while index >= 0:
            entry = entries[index]
            if _is_entry_live(entry):
                index -= 1
                continue

            if index == len(entries) - 1:
                entries.pop()
                if not _restore_otel_context_for_entry(entry):
                    _remember_stale_entry(entry)
            else:
                next_entry = entries[index + 1]
                if next_entry.restore_context is entry.attached_context:
                    entries[index + 1] = replace(
                        next_entry,
                        restore_context=entry.restore_context,
                        token=None,
                    )
                else:
                    _remember_stale_entry(entry)
                entries.pop(index)
            index -= 1

        stack = tuple(entries)
        _ACTIVE_CALLBACK_CONTEXTS.set(stack)

    _unwind_stale_entries()
    return stack


class _PendingResumeTraceContextStore:
    def __init__(self, max_size: int) -> None:
        self._max_size = max_size
        self._contexts: OrderedDict[str, TraceContext] = OrderedDict()

    def store(self, *, resume_key: str, trace_context: TraceContext) -> None:
        self._contexts[resume_key] = trace_context
        self._contexts.move_to_end(resume_key)

        if len(self._contexts) > self._max_size:
            self._contexts.popitem(last=False)

    def take(self, resume_key: str) -> Optional[TraceContext]:
        return self._contexts.pop(resume_key, None)

    def __contains__(self, resume_key: str) -> bool:
        return resume_key in self._contexts

    def __len__(self) -> int:
        return len(self._contexts)

    def keys(self) -> List[str]:
        return list(self._contexts.keys())


class LangchainCallbackHandler(LangchainBaseCallbackHandler):
    def __init__(
        self,
        *,
        public_key: Optional[str] = None,
        trace_context: Optional[TraceContext] = None,
    ) -> None:
        """Initialize the LangchainCallbackHandler.

        Args:
            public_key: Optional Langfuse public key. If not provided, will use the default client configuration.
            trace_context: Optional context for connecting to an existing trace (distributed tracing) or
                setting a custom trace id for the root LangChain run. Pass a `TraceContext` dict, e.g.
                `{"trace_id": "<trace_id>"}` (and optionally `{"parent_span_id": "<span_id>"}`) to link
                the trace to an upstream system.

        Example:
            Use a custom trace id without context managers:

            ```python
            from langfuse.langchain import CallbackHandler

            handler = CallbackHandler(trace_context={"trace_id": "my-trace-id"})
            ```
        """
        self._langfuse_client = get_client(public_key=public_key)
        self._runs: Dict[
            UUID,
            Union[
                LangfuseSpan,
                LangfuseGeneration,
                LangfuseAgent,
                LangfuseChain,
                LangfuseTool,
                LangfuseRetriever,
            ],
        ] = {}
        self._prompt_to_parent_run_map: Dict[UUID, Any] = {}
        self._updated_completion_start_time_memo: Set[UUID] = set()
        self._trace_context = trace_context
        self._pending_resume_trace_contexts = _PendingResumeTraceContextStore(
            MAX_PENDING_RESUME_TRACE_CONTEXTS
        )
        self._run_states: Dict[UUID, _RunState] = {}
        self._root_run_states: Dict[UUID, _RootRunState] = {}

        self.last_trace_id: Optional[str] = None

    def on_llm_new_token(
        self,
        token: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Run on new LLM token. Only available when streaming is enabled."""
        langfuse_logger.debug(
            "on llm new token: run_id: %s parent_run_id: %s", run_id, parent_run_id
        )
        if (
            run_id in self._runs
            and isinstance(self._runs[run_id], LangfuseGeneration)
            and run_id not in self._updated_completion_start_time_memo
        ):
            current_generation = cast(LangfuseGeneration, self._runs[run_id])
            current_generation.update(completion_start_time=_get_timestamp())

            self._updated_completion_start_time_memo.add(run_id)

    def _get_langgraph_resume_key(
        self, metadata: Optional[Dict[str, Any]]
    ) -> Optional[str]:
        thread_id = metadata.get("thread_id") if metadata else None

        if thread_id is None:
            return None

        return str(thread_id)

    def _track_run(
        self,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if run_id in self._run_states:
            return

        if parent_run_id is None:
            root_run_id = run_id
            self._root_run_states[root_run_id] = _RootRunState(
                run_ids={run_id},
                resume_key=self._get_langgraph_resume_key(metadata),
            )
        else:
            parent_state = self._run_states.get(parent_run_id)
            root_run_id = (
                parent_state.root_run_id if parent_state is not None else parent_run_id
            )
            root_run_state = self._root_run_states.setdefault(
                root_run_id, _RootRunState()
            )
            root_run_state.run_ids.add(run_id)

        self._run_states[run_id] = _RunState(
            parent_run_id=parent_run_id,
            root_run_id=root_run_id,
        )

    def _get_run_state(self, run_id: UUID) -> Optional[_RunState]:
        return self._run_states.get(run_id)

    def _get_root_run_state(self, run_id: UUID) -> Optional[_RootRunState]:
        run_state = self._get_run_state(run_id)

        if run_state is None:
            return None

        return self._root_run_states.get(run_state.root_run_id)

    def _pop_root_run_resume_key(self, run_id: UUID) -> Optional[str]:
        root_run_state = self._get_root_run_state(run_id)

        if root_run_state is None:
            return None

        resume_key = root_run_state.resume_key
        root_run_state.resume_key = None

        return resume_key

    def _get_parent_run_id(self, run_id: UUID) -> Optional[UUID]:
        run_state = self._get_run_state(run_id)
        return run_state.parent_run_id if run_state is not None else None

    def _is_langgraph_resume(self, inputs: Any) -> bool:
        return (
            LANGGRAPH_COMMAND_TYPE is not None
            and isinstance(inputs, LANGGRAPH_COMMAND_TYPE)
            and getattr(inputs, "resume", None) is not None
        )

    def _store_resume_trace_context(
        self, *, resume_key: str, trace_context: TraceContext
    ) -> None:
        self._pending_resume_trace_contexts.store(
            resume_key=resume_key, trace_context=trace_context
        )

    def _take_root_trace_context(
        self, *, inputs: Any, metadata: Optional[Dict[str, Any]]
    ) -> tuple[Optional[str], Optional[TraceContext]]:
        if self._trace_context is not None:
            return None, self._trace_context

        current_span_context = trace.get_current_span().get_span_context()

        # Only reuse the pending resume context when this callback run has no active
        # parent span of its own. Nested callbacks should attach normally.
        if current_span_context.is_valid:
            return None, None

        # Only explicit LangGraph resumes should consume pending trace linkage.
        if not self._is_langgraph_resume(inputs):
            return None, None

        resume_key = self._get_langgraph_resume_key(metadata)
        if resume_key is None:
            return None, None

        return resume_key, self._pending_resume_trace_contexts.take(resume_key)

    def _restore_root_trace_context(
        self, *, resume_key: Optional[str], trace_context: Optional[TraceContext]
    ) -> None:
        if self._trace_context is not None:
            return

        if resume_key is None or trace_context is None:
            return

        # Span creation failed after we consumed the pending linkage, so put it
        # back and let the next retry resume the interrupted trace correctly.
        self._store_resume_trace_context(
            resume_key=resume_key, trace_context=trace_context
        )

    def _clear_root_run_resume_key(self, run_id: UUID) -> None:
        # Keep the pending interrupt context until an explicit Command(resume=...)
        # arrives. A separate root run on the same thread_id is not a resume.
        self._pop_root_run_resume_key(run_id)

    def _persist_resume_trace_context(self, *, run_id: UUID, observation: Any) -> None:
        if self._trace_context is not None:
            return

        resume_key = self._pop_root_run_resume_key(run_id)
        if resume_key is None:
            return

        self._store_resume_trace_context(
            resume_key=resume_key,
            trace_context={
                "trace_id": observation.trace_id,
                "parent_span_id": observation.id,
            },
        )

    def _get_error_level_and_status_message(
        self, error: BaseException
    ) -> tuple[Literal["DEFAULT", "ERROR"], str]:
        # LangGraph uses GraphBubbleUp subclasses for expected control flow such as
        # interrupts and handoffs, so they should stay visible without being errors.
        if any(isinstance(error, t) for t in CONTROL_FLOW_EXCEPTION_TYPES):
            return "DEFAULT", str(error) or type(error).__name__

        return "ERROR", str(error)

    def _get_observation_type_from_serialized(
        self, serialized: Optional[Dict[str, Any]], callback_type: str, **kwargs: Any
    ) -> Union[
        Literal["tool"],
        Literal["retriever"],
        Literal["generation"],
        Literal["agent"],
        Literal["chain"],
        Literal["span"],
    ]:
        """Determine Langfuse observation type from LangChain component.

        Args:
            serialized: LangChain's serialized component dict
            callback_type: The type of callback (e.g., "chain", "tool", "retriever", "llm")
            **kwargs: Additional keyword arguments from the callback

        Returns:
            The appropriate Langfuse observation type string
        """
        # Direct mappings based on callback type
        if callback_type == "tool":
            return "tool"
        elif callback_type == "retriever":
            return "retriever"
        elif callback_type == "llm":
            return "generation"
        elif callback_type == "chain":
            # Detect if it's an agent by examining class path or name
            if serialized and "id" in serialized:
                class_path = serialized["id"]
                if any("agent" in part.lower() for part in class_path):
                    return "agent"

            # Check name for agent-related keywords
            name = self.get_langchain_run_name(serialized, **kwargs)
            if "agent" in name.lower():
                return "agent"

            return "chain"

        return "span"

    def get_langchain_run_name(
        self, serialized: Optional[Dict[str, Any]], **kwargs: Any
    ) -> str:
        """Retrieve the name of a serialized LangChain runnable.

        The prioritization for the determination of the run name is as follows:
        - The value assigned to the "name" key in `kwargs`.
        - The value assigned to the "name" key in `serialized`.
        - The last entry of the value assigned to the "id" key in `serialized`.
        - "<unknown>".

        Args:
            serialized (Optional[Dict[str, Any]]): A dictionary containing the runnable's serialized data.
            **kwargs (Any): Additional keyword arguments, potentially including the 'name' override.

        Returns:
            str: The determined name of the Langchain runnable.
        """
        if "name" in kwargs and kwargs["name"] is not None:
            return str(kwargs["name"])

        if serialized is None:
            return "<unknown>"

        try:
            return str(serialized["name"])
        except (KeyError, TypeError):
            pass

        try:
            return str(serialized["id"][-1])
        except (KeyError, TypeError):
            pass

        return "<unknown>"

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Run when Retriever errors."""
        try:
            self._log_debug_event(
                "on_retriever_error", run_id, parent_run_id, error=error
            )
            observation = self._detach_observation(run_id)

            if observation is not None:
                level, status_message = self._get_error_level_and_status_message(error)
                observation.update(
                    level=cast(
                        Optional[Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]],
                        level,
                    ),
                    status_message=status_message,
                    input=kwargs.get("inputs"),
                    cost_details={"total": 0},
                ).end()

                if parent_run_id is None and level == "DEFAULT":
                    self._persist_resume_trace_context(
                        run_id=run_id, observation=observation
                    )
                elif parent_run_id is None:
                    self._clear_root_run_resume_key(run_id)

        except Exception as e:
            langfuse_logger.exception(e)
        finally:
            if parent_run_id is None:
                self._reset(run_id)

    def _parse_langfuse_trace_attributes(
        self, *, metadata: Optional[Dict[str, Any]], tags: Optional[List[str]]
    ) -> Dict[str, Any]:
        attributes: Dict[str, Any] = {}

        if metadata is None and tags is not None:
            return {"tags": tags}

        if metadata is None:
            return attributes

        if "langfuse_session_id" in metadata and isinstance(
            metadata["langfuse_session_id"], str
        ):
            attributes["session_id"] = metadata["langfuse_session_id"]

        if "langfuse_user_id" in metadata and isinstance(
            metadata["langfuse_user_id"], str
        ):
            attributes["user_id"] = metadata["langfuse_user_id"]

        if "langfuse_trace_name" in metadata and isinstance(
            metadata["langfuse_trace_name"], str
        ):
            attributes["trace_name"] = metadata["langfuse_trace_name"]

        if tags is not None or (
            "langfuse_tags" in metadata and isinstance(metadata["langfuse_tags"], list)
        ):
            langfuse_tags = (
                metadata["langfuse_tags"]
                if "langfuse_tags" in metadata
                and isinstance(metadata["langfuse_tags"], list)
                else []
            )
            merged_tags = list(set(langfuse_tags) | set(tags or []))
            attributes["tags"] = [str(tag) for tag in set(merged_tags)]

        attributes["metadata"] = _strip_langfuse_keys_from_dict(metadata, False)

        return attributes

    def _get_langchain_observation_metadata(
        self,
        *,
        parent_run_id: Optional[UUID],
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        keep_langfuse_trace_attributes: bool = False,
    ) -> Optional[Dict[str, Any]]:
        observation_metadata = self.__join_tags_and_metadata(
            tags=tags,
            metadata=metadata,
            keep_langfuse_trace_attributes=keep_langfuse_trace_attributes,
        )

        if parent_run_id is not None:
            return observation_metadata

        root_metadata = observation_metadata.copy() if observation_metadata else {}
        root_metadata["is_langchain_root"] = True

        return root_metadata

    def on_chain_start(
        self,
        serialized: Optional[Dict[str, Any]],
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        self._track_run(run_id=run_id, parent_run_id=parent_run_id, metadata=metadata)

        span = None
        resume_key = None
        trace_context = None

        try:
            self._log_debug_event(
                "on_chain_start", run_id, parent_run_id, inputs=inputs
            )
            self._register_langfuse_prompt(
                run_id=run_id, parent_run_id=parent_run_id, metadata=metadata
            )

            span_name = self.get_langchain_run_name(serialized, **kwargs)
            span_metadata = self._get_langchain_observation_metadata(
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=metadata,
            )
            span_level = "DEBUG" if tags and LANGSMITH_TAG_HIDDEN in tags else None

            observation_type = self._get_observation_type_from_serialized(
                serialized, "chain", **kwargs
            )

            obs = self._get_parent_observation(parent_run_id)
            nesting_parent_run_id = _get_current_runnable_parent_run_id()
            if isinstance(obs, Langfuse):
                base_context, is_sibling = self._get_top_level_chain_base_context(
                    nesting_parent_run_id=nesting_parent_run_id,
                )
                root_run_state = self._get_root_run_state(run_id)
                if parent_run_id is None and root_run_state is not None:
                    root_run_state.base_context = base_context

                run_context = base_context
                if parent_run_id is None:
                    parsed_trace_attributes = self._parse_langfuse_trace_attributes(
                        metadata=metadata, tags=tags
                    )
                    base_span = trace.get_current_span(base_context)
                    has_concurrent_outer_sibling = self._register_outer_span_root(
                        run_id=run_id, base_span=base_span
                    )
                    propagation_base_context = (
                        trace.set_span_in_context(trace.INVALID_SPAN, base_context)
                        if (is_sibling or has_concurrent_outer_sibling)
                        and base_span.get_span_context().is_valid
                        else base_context
                    )
                    with self._use_context(propagation_base_context):
                        with propagate_attributes(
                            user_id=parsed_trace_attributes.get("user_id", None),
                            session_id=parsed_trace_attributes.get("session_id", None),
                            tags=parsed_trace_attributes.get("tags", None),
                            metadata=parsed_trace_attributes.get("metadata", None),
                            trace_name=parsed_trace_attributes.get("trace_name", None),
                        ):
                            propagated_context = context.get_current()

                    run_context = (
                        trace.set_span_in_context(base_span, propagated_context)
                        if propagation_base_context is not base_context
                        else propagated_context
                    )
                    if root_run_state is not None:
                        root_run_state.propagation_context = run_context

                with self._use_context(run_context):
                    resume_key, trace_context = self._take_root_trace_context(
                        inputs=inputs, metadata=metadata
                    )
                    span = obs.start_observation(
                        trace_context=trace_context,
                        name=span_name,
                        as_type=observation_type,
                        metadata=span_metadata,
                        input=inputs,
                        level=cast(
                            Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"] | None,
                            span_level,
                        ),
                    )

                self._attach_observation(
                    run_id,
                    span,
                    callback_type="chain",
                    nesting_parent_run_id=nesting_parent_run_id,
                    is_top_level=True,
                    base_context=base_context,
                    run_context=run_context,
                )
            else:
                with self._use_root_propagated_attributes(run_id) as child_context:
                    span = obs.start_observation(
                        name=span_name,
                        as_type=observation_type,
                        metadata=span_metadata,
                        input=inputs,
                        level=cast(
                            Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"] | None,
                            span_level,
                        ),
                    )

                self._attach_observation(
                    run_id,
                    span,
                    callback_type="chain",
                    nesting_parent_run_id=nesting_parent_run_id,
                    is_top_level=False,
                    run_context=child_context,
                )

            self.last_trace_id = self._runs[run_id].trace_id

        except Exception as e:
            if span is None:
                self._restore_root_trace_context(
                    resume_key=resume_key, trace_context=trace_context
                )
                if parent_run_id is None:
                    self._reset(run_id)
            langfuse_logger.exception(e)

    def _register_langfuse_prompt(
        self,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID],
        metadata: Optional[Dict[str, Any]],
    ) -> None:
        """We need to register any passed Langfuse prompt to the parent_run_id so that we can link following generations with that prompt.

        If parent_run_id is None, we are at the root of a trace and should not attempt to register the prompt, as there will be no LLM invocation following it.
        Otherwise it would have been traced in with a parent run consisting of the prompt template formatting and the LLM invocation.
        """
        if not parent_run_id or not run_id:
            return

        langfuse_prompt = metadata and metadata.get("langfuse_prompt", None)

        if langfuse_prompt:
            self._prompt_to_parent_run_map[parent_run_id] = langfuse_prompt

        # If we have a registered prompt that has not been linked to a generation yet, we need to allow _children_ of that chain to link to it.
        # Otherwise, we only allow generations on the same level of the prompt rendering to be linked, not if they are nested.
        elif parent_run_id in self._prompt_to_parent_run_map:
            registered_prompt = self._prompt_to_parent_run_map[parent_run_id]
            self._prompt_to_parent_run_map[run_id] = registered_prompt

    def _deregister_langfuse_prompt(self, run_id: Optional[UUID]) -> None:
        if run_id is not None and run_id in self._prompt_to_parent_run_map:
            del self._prompt_to_parent_run_map[run_id]

    def _get_parent_observation(
        self, parent_run_id: Optional[UUID]
    ) -> Union[
        Langfuse,
        LangfuseAgent,
        LangfuseChain,
        LangfuseGeneration,
        LangfuseRetriever,
        LangfuseSpan,
        LangfuseTool,
    ]:
        if parent_run_id and parent_run_id in self._runs:
            return self._runs[parent_run_id]

        return self._langfuse_client

    @contextmanager
    def _use_context(self, target_context: context.Context) -> Iterator[None]:
        if context.get_current() is target_context:
            yield
            return

        token = context.attach(target_context)
        try:
            yield
        finally:
            _detach_context_token_safely(token)

    def _register_outer_span_root(self, *, run_id: UUID, base_span: trace.Span) -> bool:
        span_context = base_span.get_span_context()
        if not span_context.is_valid:
            return False

        outer_span_key = (span_context.trace_id, span_context.span_id)
        root_run_state = self._get_root_run_state(run_id)
        with _OUTER_SPAN_LOCK:
            active_roots = _ACTIVE_OUTER_SPAN_ROOTS.setdefault(outer_span_key, set())
            has_other_active_root = any(other_id != run_id for other_id in active_roots)
            active_roots.add(run_id)
            if root_run_state is not None:
                root_run_state.outer_span_key = outer_span_key
            return has_other_active_root

    def _get_top_level_chain_base_context(
        self,
        *,
        nesting_parent_run_id: Optional[UUID],
    ) -> tuple[context.Context, bool]:
        stack = _prune_dead_entries()
        current_context = context.get_current()
        if not stack:
            return current_context, False

        top_entry = stack[-1]
        if not (
            top_entry.is_top_level
            and top_entry.callback_type == "chain"
            and top_entry.nesting_parent_run_id == nesting_parent_run_id
        ):
            return current_context, False

        if current_context is top_entry.attached_context:
            return top_entry.base_context, True

        if _context_belongs_to_entry(current_context, top_entry):
            base_context = _replace_propagated_attributes_context(
                current_context,
                source_context=top_entry.attached_context,
                target_context=top_entry.base_context,
            )
            base_span = trace.get_current_span(top_entry.base_context)
            base_context = trace.set_span_in_context(base_span, base_context)
            base_context = _restore_attachment_key(base_context, top_entry.base_context)
            return base_context, True

        return current_context, False

    @contextmanager
    def _observation_start_context(
        self,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID],
        is_top_level: bool,
    ) -> Iterator[context.Context]:
        if is_top_level:
            _prune_dead_entries()
            base_context = context.get_current()
            root_run_state = self._get_root_run_state(run_id)
            if parent_run_id is None and root_run_state is not None:
                root_run_state.base_context = base_context
            yield base_context
            return

        with self._use_root_propagated_attributes(run_id) as child_context:
            yield child_context

    @staticmethod
    def _get_sibling_base_context(
        stack: tuple[_AttachedContextEntry, ...],
    ) -> context.Context:
        index = len(stack) - 1
        while (
            index > 0
            and stack[index].restore_context is stack[index - 1].attached_context
        ):
            index -= 1

        return stack[index].restore_context

    def _attach_observation(
        self,
        run_id: UUID,
        observation: Union[
            LangfuseAgent,
            LangfuseChain,
            LangfuseGeneration,
            LangfuseRetriever,
            LangfuseSpan,
            LangfuseTool,
        ],
        *,
        callback_type: str,
        nesting_parent_run_id: Optional[UUID],
        is_top_level: bool,
        base_context: Optional[context.Context] = None,
        run_context: Optional[context.Context] = None,
    ) -> None:
        stack = _prune_dead_entries()
        prev_context = context.get_current()
        ctx_base = prev_context if run_context is None else run_context
        attachment_id = object()
        ctx = trace.set_span_in_context(observation._otel_span, ctx_base)
        ctx = context.set_value(_CALLBACK_ATTACHMENT_KEY, attachment_id, ctx)
        token = context.attach(ctx)

        run_state = self._get_run_state(run_id)
        root_run_id = run_state.root_run_id if run_state is not None else run_id
        entry = _AttachedContextEntry(
            handler_ref=weakref.ref(self),
            attachment_id=attachment_id,
            run_id=run_id,
            root_run_id=root_run_id,
            callback_type=callback_type,
            nesting_parent_run_id=nesting_parent_run_id,
            is_top_level=is_top_level,
            span=observation._otel_span,
            base_context=prev_context if base_context is None else base_context,
            restore_context=prev_context,
            attached_context=ctx,
            token=token,
        )
        self._runs[run_id] = observation
        _ACTIVE_CALLBACK_CONTEXTS.set((*stack, entry))

    def _detach_observation(
        self, run_id: UUID
    ) -> Optional[
        Union[
            LangfuseAgent,
            LangfuseChain,
            LangfuseGeneration,
            LangfuseRetriever,
            LangfuseSpan,
            LangfuseTool,
        ]
    ]:
        stack = _prune_dead_entries()
        match_index: Optional[int] = None
        for index in range(len(stack) - 1, -1, -1):
            entry = stack[index]
            if entry.handler_ref() is self and entry.run_id == run_id:
                match_index = index
                break

        if match_index is not None:
            entry = stack[match_index]
            if match_index == len(stack) - 1:
                _ACTIVE_CALLBACK_CONTEXTS.set(stack[:-1])
                if not _restore_otel_context_for_entry(entry):
                    _remember_stale_entry(entry)
                _unwind_stale_entries()
            else:
                next_entry = stack[match_index + 1]
                if next_entry.restore_context is entry.attached_context:
                    next_entry = replace(
                        next_entry,
                        restore_context=entry.restore_context,
                        token=None,
                    )
                else:
                    _remember_stale_entry(entry)
                _ACTIVE_CALLBACK_CONTEXTS.set(
                    (*stack[:match_index], next_entry, *stack[match_index + 2 :])
                )

        return cast(
            Union[
                LangfuseAgent,
                LangfuseChain,
                LangfuseGeneration,
                LangfuseRetriever,
                LangfuseSpan,
                LangfuseTool,
            ],
            self._runs.pop(run_id, None),
        )

    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Run on agent action."""
        self._track_run(run_id=run_id, parent_run_id=parent_run_id)

        try:
            self._log_debug_event(
                "on_agent_action", run_id, parent_run_id, action=action
            )

            agent_run = self._runs.get(run_id, None)

            if agent_run is not None:
                agent_run._otel_span.set_attribute(
                    LangfuseOtelSpanAttributes.OBSERVATION_TYPE, "agent"
                )

                agent_run.update(
                    output=action,
                    input=kwargs.get("inputs"),
                )

        except Exception as e:
            langfuse_logger.exception(e)

    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        try:
            self._log_debug_event(
                "on_agent_finish", run_id, parent_run_id, finish=finish
            )
            # Langchain is sending same run ID for both agent finish and chain end
            # handle cleanup of observation in the chain end callback
            agent_run = self._runs.get(run_id, None)

            if agent_run is not None:
                agent_run._otel_span.set_attribute(
                    LangfuseOtelSpanAttributes.OBSERVATION_TYPE, "agent"
                )

                agent_run.update(
                    output=finish,
                    input=kwargs.get("inputs"),
                )

        except Exception as e:
            langfuse_logger.exception(e)

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        try:
            self._log_debug_event(
                "on_chain_end", run_id, parent_run_id, outputs=outputs
            )

            span = self._detach_observation(run_id)

            if span is not None:
                span.update(
                    output=outputs,
                    input=kwargs.get("inputs"),
                )

                if parent_run_id is None:
                    self._clear_root_run_resume_key(run_id)

                span.end()

                self._deregister_langfuse_prompt(run_id)

        except Exception as e:
            langfuse_logger.exception(e)

        finally:
            if parent_run_id is None:
                self._reset(run_id)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        try:
            self._log_debug_event("on_chain_error", run_id, parent_run_id, error=error)
            level, status_message = self._get_error_level_and_status_message(error)

            observation = self._detach_observation(run_id)

            if observation is not None:
                observation.update(
                    level=cast(
                        Optional[Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]],
                        level,
                    ),
                    status_message=status_message,
                    input=kwargs.get("inputs"),
                    cost_details={"total": 0},
                )

                if parent_run_id is None:
                    if level == "DEFAULT":
                        self._persist_resume_trace_context(
                            run_id=run_id, observation=observation
                        )
                    else:
                        self._clear_root_run_resume_key(run_id)

                observation.end()

        except Exception as e:
            langfuse_logger.exception(e)
        finally:
            self._deregister_langfuse_prompt(run_id)

            if parent_run_id is None:
                self._reset(run_id)

    def on_chat_model_start(
        self,
        serialized: Optional[Dict[str, Any]],
        messages: List[List[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        self._track_run(run_id=run_id, parent_run_id=parent_run_id, metadata=metadata)

        try:
            self._log_debug_event(
                "on_chat_model_start", run_id, parent_run_id, messages=messages
            )
            self.__on_llm_action(
                serialized,
                run_id,
                cast(
                    List,
                    _flatten_comprehension(
                        [self._create_message_dicts(m) for m in messages]
                    ),
                ),
                parent_run_id,
                tags=tags,
                metadata=metadata,
                **kwargs,
            )
        except Exception as e:
            langfuse_logger.exception(e)

    def on_llm_start(
        self,
        serialized: Optional[Dict[str, Any]],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        self._track_run(run_id=run_id, parent_run_id=parent_run_id, metadata=metadata)

        try:
            self._log_debug_event(
                "on_llm_start", run_id, parent_run_id, prompts=prompts
            )
            self.__on_llm_action(
                serialized,
                run_id,
                cast(List, prompts[0] if len(prompts) == 1 else prompts),
                parent_run_id,
                tags=tags,
                metadata=metadata,
                **kwargs,
            )
        except Exception as e:
            langfuse_logger.exception(e)

    def on_tool_start(
        self,
        serialized: Optional[Dict[str, Any]],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        self._track_run(run_id=run_id, parent_run_id=parent_run_id, metadata=metadata)

        try:
            self._log_debug_event(
                "on_tool_start", run_id, parent_run_id, input_str=input_str
            )

            structured_input = kwargs.get("inputs")
            tool_input = structured_input if structured_input is not None else input_str

            meta = self._get_langchain_observation_metadata(
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=metadata,
            )

            if not meta:
                meta = {}

            meta.update(
                {
                    key: value
                    for key, value in kwargs.items()
                    if value is not None and key != "inputs"
                }
            )

            observation_type = self._get_observation_type_from_serialized(
                serialized, "tool", **kwargs
            )

            parent_observation = self._get_parent_observation(parent_run_id)
            is_top_level = isinstance(parent_observation, Langfuse)
            nesting_parent_run_id = _get_current_runnable_parent_run_id()
            with self._observation_start_context(
                run_id=run_id,
                parent_run_id=parent_run_id,
                is_top_level=is_top_level,
            ) as run_context:
                if isinstance(parent_observation, Langfuse):
                    span = parent_observation.start_observation(
                        trace_context=self._trace_context,
                        name=self.get_langchain_run_name(serialized, **kwargs),
                        as_type=observation_type,
                        input=tool_input,
                        metadata=meta,
                        level="DEBUG"
                        if tags and LANGSMITH_TAG_HIDDEN in tags
                        else None,
                    )
                else:
                    span = parent_observation.start_observation(
                        name=self.get_langchain_run_name(serialized, **kwargs),
                        as_type=observation_type,
                        input=tool_input,
                        metadata=meta,
                        level="DEBUG"
                        if tags and LANGSMITH_TAG_HIDDEN in tags
                        else None,
                    )

            self._attach_observation(
                run_id,
                span,
                callback_type="tool",
                nesting_parent_run_id=nesting_parent_run_id,
                is_top_level=is_top_level,
                base_context=run_context if is_top_level else None,
                run_context=run_context,
            )

        except Exception as e:
            langfuse_logger.exception(e)

    def on_retriever_start(
        self,
        serialized: Optional[Dict[str, Any]],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        self._track_run(run_id=run_id, parent_run_id=parent_run_id, metadata=metadata)

        try:
            self._log_debug_event(
                "on_retriever_start", run_id, parent_run_id, query=query
            )
            span_name = self.get_langchain_run_name(serialized, **kwargs)
            span_metadata = self._get_langchain_observation_metadata(
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=metadata,
            )
            span_level = "DEBUG" if tags and LANGSMITH_TAG_HIDDEN in tags else None

            observation_type = self._get_observation_type_from_serialized(
                serialized, "retriever", **kwargs
            )
            parent_observation = self._get_parent_observation(parent_run_id)
            is_top_level = isinstance(parent_observation, Langfuse)
            nesting_parent_run_id = _get_current_runnable_parent_run_id()
            with self._observation_start_context(
                run_id=run_id,
                parent_run_id=parent_run_id,
                is_top_level=is_top_level,
            ) as run_context:
                if isinstance(parent_observation, Langfuse):
                    span = parent_observation.start_observation(
                        trace_context=self._trace_context,
                        name=span_name,
                        as_type=observation_type,
                        metadata=span_metadata,
                        input=query,
                        level=cast(
                            Optional[Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]],
                            span_level,
                        ),
                    )
                else:
                    span = parent_observation.start_observation(
                        name=span_name,
                        as_type=observation_type,
                        metadata=span_metadata,
                        input=query,
                        level=cast(
                            Optional[Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]],
                            span_level,
                        ),
                    )

            self._attach_observation(
                run_id,
                span,
                callback_type="retriever",
                nesting_parent_run_id=nesting_parent_run_id,
                is_top_level=is_top_level,
                base_context=run_context if is_top_level else None,
                run_context=run_context,
            )

        except Exception as e:
            langfuse_logger.exception(e)

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        try:
            self._log_debug_event(
                "on_retriever_end", run_id, parent_run_id, documents=documents
            )
            observation = self._detach_observation(run_id)

            if observation is not None:
                if parent_run_id is None:
                    self._clear_root_run_resume_key(run_id)
                observation.update(
                    output=documents,
                    input=kwargs.get("inputs"),
                ).end()

        except Exception as e:
            langfuse_logger.exception(e)
        finally:
            if parent_run_id is None:
                self._reset(run_id)

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        try:
            self._log_debug_event("on_tool_end", run_id, parent_run_id, output=output)

            observation = self._detach_observation(run_id)

            if observation is not None:
                if parent_run_id is None:
                    self._clear_root_run_resume_key(run_id)

                update_kwargs: Dict[str, Any] = {
                    "output": output,
                    "input": kwargs.get("inputs"),
                }

                if (
                    isinstance(output, ToolMessage)
                    and getattr(output, "status", None) == "error"
                ):
                    update_kwargs["level"] = "ERROR"
                    update_kwargs["status_message"] = (
                        output.content
                        if isinstance(output.content, str)
                        else str(output.content)
                    )

                observation.update(**update_kwargs).end()

        except Exception as e:
            langfuse_logger.exception(e)
        finally:
            if parent_run_id is None:
                self._reset(run_id)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        try:
            self._log_debug_event("on_tool_error", run_id, parent_run_id, error=error)
            observation = self._detach_observation(run_id)

            if observation is not None:
                level, status_message = self._get_error_level_and_status_message(error)
                observation.update(
                    status_message=status_message,
                    level=cast(
                        Optional[Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]],
                        level,
                    ),
                    input=kwargs.get("inputs"),
                    cost_details={"total": 0},
                ).end()

                if parent_run_id is None and level == "DEFAULT":
                    self._persist_resume_trace_context(
                        run_id=run_id, observation=observation
                    )
                elif parent_run_id is None:
                    self._clear_root_run_resume_key(run_id)

        except Exception as e:
            langfuse_logger.exception(e)
        finally:
            if parent_run_id is None:
                self._reset(run_id)

    def __on_llm_action(
        self,
        serialized: Optional[Dict[str, Any]],
        run_id: UUID,
        prompts: List[Any],
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self._track_run(run_id=run_id, parent_run_id=parent_run_id, metadata=metadata)

        try:
            tools = kwargs.get("invocation_params", {}).get("tools", None)
            if tools and isinstance(tools, list):
                prompts.extend(
                    [
                        {"role": "tool", "content": _normalize_tool_definition(tool)}
                        for tool in tools
                    ]
                )

            model_name = self._parse_model_and_log_errors(
                serialized=serialized, metadata=metadata, kwargs=kwargs
            )

            registered_prompt = None
            current_parent_run_id = parent_run_id

            # Check all parents for registered prompt
            while current_parent_run_id is not None:
                registered_prompt = self._prompt_to_parent_run_map.get(
                    current_parent_run_id
                )

                if registered_prompt:
                    self._deregister_langfuse_prompt(current_parent_run_id)
                    break
                else:
                    current_parent_run_id = self._get_parent_run_id(
                        current_parent_run_id
                    )

            content = {
                "name": self.get_langchain_run_name(serialized, **kwargs),
                "input": prompts,
                "metadata": self._get_langchain_observation_metadata(
                    parent_run_id=parent_run_id,
                    tags=tags,
                    metadata=metadata,
                    # If llm is run isolated and outside chain, keep trace attributes
                    keep_langfuse_trace_attributes=True
                    if parent_run_id is None
                    else False,
                ),
                "model": model_name,
                "model_parameters": self._parse_model_parameters(kwargs),
                "prompt": registered_prompt,
            }

            parent_observation = self._get_parent_observation(parent_run_id)
            is_top_level = isinstance(parent_observation, Langfuse)
            nesting_parent_run_id = _get_current_runnable_parent_run_id()
            batch_size = kwargs.get("batch_size")
            is_batched_llm = isinstance(batch_size, int) and batch_size > 1

            with self._observation_start_context(
                run_id=run_id,
                parent_run_id=parent_run_id,
                is_top_level=is_top_level,
            ) as run_context:
                if isinstance(parent_observation, Langfuse):
                    generation = parent_observation.start_observation(
                        trace_context=self._trace_context,
                        as_type="generation",
                        **content,
                    )  # type: ignore
                else:
                    generation = parent_observation.start_observation(
                        as_type="generation", **content
                    )  # type: ignore

            # Multi-input generate()/agenerate() starts all prompts up front and
            # BaseChatModel.generate() stops emitting end callbacks for untouched
            # items when an item fails mid-batch. Keeping batched generations out
            # of the ambient OTel context prevents sibling nesting and leaked spans.
            if is_batched_llm:
                self._runs[run_id] = generation
            else:
                self._attach_observation(
                    run_id,
                    generation,
                    callback_type="llm",
                    nesting_parent_run_id=nesting_parent_run_id,
                    is_top_level=is_top_level,
                    base_context=run_context if is_top_level else None,
                    run_context=run_context,
                )

            self.last_trace_id = self._runs[run_id].trace_id

        except Exception as e:
            langfuse_logger.exception(e)

    @staticmethod
    def _parse_model_parameters(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Parse the model parameters from the kwargs."""
        if kwargs["invocation_params"].get("_type") == "IBM watsonx.ai" and kwargs[
            "invocation_params"
        ].get("params"):
            kwargs["invocation_params"] = {
                **kwargs["invocation_params"],
                **kwargs["invocation_params"]["params"],
            }
            del kwargs["invocation_params"]["params"]
        return {
            key: value
            for key, value in {
                "temperature": kwargs["invocation_params"].get("temperature"),
                "max_tokens": kwargs["invocation_params"].get("max_tokens"),
                "max_completion_tokens": kwargs["invocation_params"].get(
                    "max_completion_tokens"
                ),
                "top_p": kwargs["invocation_params"].get("top_p"),
                "frequency_penalty": kwargs["invocation_params"].get(
                    "frequency_penalty"
                ),
                "presence_penalty": kwargs["invocation_params"].get("presence_penalty"),
                "request_timeout": kwargs["invocation_params"].get("request_timeout"),
                "decoding_method": kwargs["invocation_params"].get("decoding_method"),
                "min_new_tokens": kwargs["invocation_params"].get("min_new_tokens"),
                "max_new_tokens": kwargs["invocation_params"].get("max_new_tokens"),
                "stop_sequences": kwargs["invocation_params"].get("stop_sequences"),
            }.items()
            if value is not None
        }

    def _parse_model_and_log_errors(
        self,
        *,
        serialized: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]],
        kwargs: Dict[str, Any],
    ) -> Optional[str]:
        """Parse the model name and log errors if parsing fails."""
        try:
            model_name = _parse_model_name_from_metadata(
                metadata
            ) or _extract_model_name(serialized, **kwargs)

            if model_name:
                return model_name

        except Exception as e:
            langfuse_logger.exception(e)

        self._log_model_parse_warning()
        return None

    def _log_model_parse_warning(self) -> None:
        if not hasattr(self, "_model_parse_warning_logged"):
            langfuse_logger.warning(
                "Langfuse was not able to parse the LLM model. The LLM call will be recorded without model name. Please create an issue: https://github.com/langfuse/langfuse/issues/new/choose"
            )

            self._model_parse_warning_logged = True

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        try:
            self._log_debug_event(
                "on_llm_end", run_id, parent_run_id, response=response, kwargs=kwargs
            )
            response_generation = response.generations[-1][-1]
            extracted_response = (
                self._convert_message_to_dict(response_generation.message)
                if isinstance(response_generation, ChatGeneration)
                else _extract_raw_response(response_generation)
            )

            llm_usage = _parse_usage(response)

            # e.g. azure returns the model name in the response
            model = _parse_model(response)

            generation = self._detach_observation(run_id)

            if generation is not None:
                generation.update(
                    output=extracted_response,
                    usage_details=llm_usage,
                    input=kwargs.get("inputs"),
                    model=model,
                ).end()

        except Exception as e:
            langfuse_logger.exception(e)

        finally:
            self._updated_completion_start_time_memo.discard(run_id)

            if parent_run_id is None:
                self._clear_root_run_resume_key(run_id)
                self._reset(run_id)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        try:
            self._log_debug_event("on_llm_error", run_id, parent_run_id, error=error)

            generation = self._detach_observation(run_id)

            if generation is not None:
                level, status_message = self._get_error_level_and_status_message(error)
                generation.update(
                    status_message=status_message,
                    level=cast(
                        Optional[Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]],
                        level,
                    ),
                    input=kwargs.get("inputs"),
                    cost_details={"total": 0},
                ).end()

                if parent_run_id is None and level == "DEFAULT":
                    self._persist_resume_trace_context(
                        run_id=run_id, observation=generation
                    )
                elif parent_run_id is None:
                    self._clear_root_run_resume_key(run_id)

        except Exception as e:
            langfuse_logger.exception(e)
        finally:
            self._updated_completion_start_time_memo.discard(run_id)

            if parent_run_id is None:
                self._reset(run_id)

    def _reset(self, root_run_id: UUID) -> None:
        run_state = self._get_run_state(root_run_id)
        if run_state is None:
            return

        root_run_state = self._root_run_states.pop(run_state.root_run_id, None)
        if root_run_state is None:
            self._run_states.pop(root_run_id, None)
            return

        if root_run_state.outer_span_key is not None:
            with _OUTER_SPAN_LOCK:
                active_roots = _ACTIVE_OUTER_SPAN_ROOTS.get(
                    root_run_state.outer_span_key
                )
                if active_roots is not None:
                    active_roots.discard(run_state.root_run_id)
                    if not active_roots:
                        _ACTIVE_OUTER_SPAN_ROOTS.pop(
                            root_run_state.outer_span_key, None
                        )

        for run_id in root_run_state.run_ids:
            self._run_states.pop(run_id, None)

    @contextmanager
    def _use_root_propagated_attributes(
        self, run_id: UUID
    ) -> Iterator[context.Context]:
        # Async LangChain runs sync handlers in a copied context per callback, so
        # attributes the root run propagated are missing when children start.
        run_state = self._get_run_state(run_id)
        root_run_id = run_state.root_run_id if run_state is not None else run_id
        root_run_state = self._get_root_run_state(run_id)
        root_context = (
            root_run_state.propagation_context if root_run_state is not None else None
        )

        stack = _prune_dead_entries()
        current_context = context.get_current()

        sibling_entry: Optional[_AttachedContextEntry] = None
        matched_span_entry = False
        for entry in reversed(stack):
            if _context_belongs_to_entry(current_context, entry):
                matched_span_entry = True
                if entry.root_run_id != root_run_id:
                    sibling_entry = entry
                break
        if not matched_span_entry and stack and stack[-1].root_run_id != root_run_id:
            sibling_entry = stack[-1]

        if sibling_entry is not None:
            target_context = (
                root_context
                if root_context is not None
                else (
                    root_run_state.base_context
                    if root_run_state is not None
                    and root_run_state.base_context is not None
                    else self._get_sibling_base_context(stack)
                )
            )
            resolved_context = (
                target_context
                if current_context is sibling_entry.attached_context
                else _replace_propagated_attributes_context(
                    current_context,
                    source_context=sibling_entry.attached_context,
                    target_context=target_context,
                )
            )
            if resolved_context is current_context:
                yield current_context
                return

            token = context.attach(resolved_context)
            try:
                yield resolved_context
            finally:
                _detach_context_token_safely(token)
            return

        if root_context is None:
            yield current_context
            return

        merged_context = current_context

        for key in propagated_keys:
            context_key = _get_propagated_context_key(key)
            root_value = context.get_value(context_key, root_context)

            if root_value is None:
                continue

            current_value = context.get_value(context_key, current_context)
            merged_value: Any

            if isinstance(root_value, dict) and isinstance(current_value, dict):
                merged_value = root_value | current_value
            elif isinstance(root_value, list) and isinstance(current_value, list):
                merged_value = root_value + [
                    item for item in current_value if item not in root_value
                ]
            elif current_value is None:
                merged_value = root_value
            else:
                continue

            if merged_value != current_value:
                merged_context = context.set_value(
                    context_key, merged_value, merged_context
                )

        if merged_context is current_context:
            yield current_context
            return

        token = context.attach(merged_context)

        try:
            yield merged_context
        finally:
            _detach_context_token_safely(token)

    def __join_tags_and_metadata(
        self,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        keep_langfuse_trace_attributes: bool = False,
    ) -> Optional[Dict[str, Any]]:
        final_dict = {}
        if tags is not None and len(tags) > 0:
            final_dict["tags"] = tags
        if metadata is not None:
            final_dict.update(metadata)

        return (
            _strip_langfuse_keys_from_dict(final_dict, keep_langfuse_trace_attributes)
            if final_dict != {}
            else None
        )

    def _convert_message_to_dict(self, message: BaseMessage) -> Dict[str, Any]:
        # assistant message
        if isinstance(message, HumanMessage):
            message_dict: Dict[str, Any] = {"role": "user", "content": message.content}
        elif isinstance(message, AIMessage):
            message_dict = {"role": "assistant", "content": message.content}

            if (
                hasattr(message, "tool_calls")
                and message.tool_calls is not None
                and len(message.tool_calls) > 0
            ):
                message_dict["tool_calls"] = message.tool_calls

            if (
                hasattr(message, "invalid_tool_calls")
                and message.invalid_tool_calls is not None
                and len(message.invalid_tool_calls) > 0
            ):
                message_dict["invalid_tool_calls"] = message.invalid_tool_calls

        elif isinstance(message, SystemMessage):
            message_dict = {"role": "system", "content": message.content}
        elif isinstance(message, ToolMessage):
            message_dict = {
                "role": "tool",
                "content": message.content,
                "tool_call_id": message.tool_call_id,
            }
        elif isinstance(message, FunctionMessage):
            message_dict = {"role": "function", "content": message.content}
        elif isinstance(message, ChatMessage):
            message_dict = {"role": message.role, "content": message.content}
        else:
            raise ValueError(f"Got unknown type {message}")
        # LangChain stores the name on the message itself; older integrations
        # put it in additional_kwargs.
        name = message.name or message.additional_kwargs.get("name")
        if name:
            message_dict["name"] = name

        if message.additional_kwargs:
            message_dict["additional_kwargs"] = message.additional_kwargs  # type: ignore

        return message_dict

    def _create_message_dicts(
        self, messages: List[BaseMessage]
    ) -> List[Dict[str, Any]]:
        return [self._convert_message_to_dict(m) for m in messages]

    def _log_debug_event(
        self,
        event_name: str,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        langfuse_logger.debug(
            "Event: %s, run_id: %s, parent_run_id: %s",
            event_name,
            run_id,
            parent_run_id,
        )


def _extract_raw_response(last_response: Any) -> Any:
    """Extract the response from the last response of the LLM call."""
    # We return the text of the response if not empty
    if last_response.text is not None and last_response.text.strip() != "":
        return last_response.text.strip()
    elif hasattr(last_response, "message"):
        # Additional kwargs contains the response in case of tool usage
        return last_response.message.additional_kwargs
    else:
        # Not tool usage, some LLM responses can be simply empty
        return ""


def _flatten_comprehension(matrix: Any) -> Any:
    return [item for row in matrix for item in row]


def _parse_usage_model(usage: Union[pydantic.BaseModel, dict]) -> Any:
    # maintains a list of key translations. For each key, the usage model is checked
    # and a new object will be created with the new key if the key exists in the usage model
    # All non matched keys will remain on the object.

    if hasattr(usage, "__dict__"):
        usage = usage.__dict__

    conversion_list = [
        # https://pypi.org/project/langchain-anthropic/ (works also for Bedrock-Anthropic)
        ("input_tokens", "input"),
        ("output_tokens", "output"),
        ("total_tokens", "total"),
        # ChatBedrock API follows a separate format compared to ChatBedrockConverse API
        ("prompt_tokens", "input"),
        ("completion_tokens", "output"),
        # https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/get-token-count
        ("prompt_token_count", "input"),
        ("candidates_token_count", "output"),
        ("total_token_count", "total"),
        # Bedrock: https://docs.aws.amazon.com/bedrock/latest/userguide/monitoring-cw.html#runtime-cloudwatch-metrics
        ("inputTokenCount", "input"),
        ("outputTokenCount", "output"),
        ("totalTokenCount", "total"),
        # langchain-ibm https://pypi.org/project/langchain-ibm/
        ("input_token_count", "input"),
        ("generated_token_count", "output"),
    ]

    usage_model = cast(Dict, usage.copy())  # Copy all existing key-value pairs

    # Skip OpenAI usage types as they are handled server side
    if (
        all(
            openai_key in usage_model
            for openai_key in [
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "prompt_tokens_details",
                "completion_tokens_details",
            ]
        )
        and len(usage_model.keys()) == 5
    ) or (
        all(
            openai_key in usage_model
            for openai_key in [
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
            ]
        )
        and len(usage_model.keys()) == 3
    ):
        return usage_model

    for model_key, langfuse_key in conversion_list:
        if model_key in usage_model:
            captured_count = usage_model.pop(model_key)
            final_count = (
                sum(captured_count)
                if isinstance(captured_count, list)
                else captured_count
            )  # For Bedrock, the token count is a list when streamed

            usage_model[langfuse_key] = final_count  # Translate key and keep the value

    if isinstance(usage_model, dict):
        if "input_token_details" in usage_model:
            input_token_details = usage_model.pop("input_token_details", {})

            for key, value in input_token_details.items():
                usage_model[f"input_{key}"] = value

                # Skip priority-tier keys as they are not exclusive sub-categories
                if key == "priority" or key.startswith("priority_"):
                    continue

                if "input" in usage_model:
                    usage_model["input"] = max(0, usage_model["input"] - value)

        if "output_token_details" in usage_model:
            output_token_details = usage_model.pop("output_token_details", {})

            for key, value in output_token_details.items():
                usage_model[f"output_{key}"] = value

                # Skip priority-tier keys as they are not exclusive sub-categories
                if key == "priority" or key.startswith("priority_"):
                    continue

                if "output" in usage_model:
                    usage_model["output"] = max(0, usage_model["output"] - value)

        # OpenAI / LiteLLM — prompt_tokens_details as dict
        # e.g. {"cached_tokens": 12000}
        if "prompt_tokens_details" in usage_model and isinstance(
            usage_model["prompt_tokens_details"], dict
        ):
            prompt_tokens_details = usage_model.pop("prompt_tokens_details")

            for key, value in prompt_tokens_details.items():
                if not isinstance(value, int):
                    continue

                usage_model[f"input_{key}"] = value

                if "input" in usage_model:
                    usage_model["input"] = max(0, usage_model["input"] - value)

        # Vertex AI — prompt_tokens_details as list
        # e.g. [{"modality": "text", "token_count": N}]
        elif "prompt_tokens_details" in usage_model and isinstance(
            usage_model["prompt_tokens_details"], list
        ):
            prompt_tokens_details = usage_model.pop("prompt_tokens_details")

            for item in prompt_tokens_details:
                if (
                    isinstance(item, dict)
                    and "modality" in item
                    and "token_count" in item
                ):
                    value = item["token_count"]
                    usage_model[f"input_modality_{item['modality']}"] = value

                    if "input" in usage_model:
                        usage_model["input"] = max(0, usage_model["input"] - value)

        # Vertex AI
        if "candidates_tokens_details" in usage_model and isinstance(
            usage_model["candidates_tokens_details"], list
        ):
            candidates_tokens_details = usage_model.pop("candidates_tokens_details")

            for item in candidates_tokens_details:
                if (
                    isinstance(item, dict)
                    and "modality" in item
                    and "token_count" in item
                ):
                    value = item["token_count"]
                    usage_model[f"output_modality_{item['modality']}"] = value

                    if "output" in usage_model:
                        usage_model["output"] = max(0, usage_model["output"] - value)

        # Vertex AI
        if "cache_tokens_details" in usage_model and isinstance(
            usage_model["cache_tokens_details"], list
        ):
            cache_tokens_details = usage_model.pop("cache_tokens_details")

            for item in cache_tokens_details:
                if (
                    isinstance(item, dict)
                    and "modality" in item
                    and "token_count" in item
                ):
                    value = item["token_count"]
                    usage_model[f"cached_modality_{item['modality']}"] = value

                    if "input" in usage_model:
                        usage_model["input"] = max(0, usage_model["input"] - value)

                    if f"input_modality_{item['modality']}" in usage_model:
                        usage_model[f"input_modality_{item['modality']}"] = max(
                            0, usage_model[f"input_modality_{item['modality']}"] - value
                        )

        # Anthropic extended prompt caching: cache_creation nests cache writes by TTL
        # (e.g. {"ephemeral_5m_input_tokens": 2048, "ephemeral_1h_input_tokens": 0}).
        # Map known tiers to canonical Langfuse keys and keep only the unattributed
        # remainder in cache_creation_input_tokens so writes are not counted twice.
        if "cache_creation" in usage_model and isinstance(
            usage_model["cache_creation"], dict
        ):
            cache_creation = usage_model.pop("cache_creation")
            attributed = 0
            has_tier = False

            for tier_key, output_key in (
                ("ephemeral_5m_input_tokens", "input_cache_creation_5m"),
                ("ephemeral_1h_input_tokens", "input_cache_creation_1h"),
            ):
                value = cache_creation.get(tier_key)
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value >= 0
                ):
                    has_tier = True
                    usage_model[output_key] = value
                    attributed += value

            if has_tier:
                aggregate = usage_model.get("cache_creation_input_tokens")
                aggregate_count = (
                    aggregate
                    if isinstance(aggregate, int) and not isinstance(aggregate, bool)
                    else 0
                )
                remainder = aggregate_count - attributed
                if remainder > 0:
                    usage_model["cache_creation_input_tokens"] = remainder
                else:
                    usage_model.pop("cache_creation_input_tokens", None)

    usage_model = {k: v for k, v in usage_model.items() if isinstance(v, int)}

    return usage_model if usage_model else None


def _parse_usage(response: LLMResult) -> Any:
    # langchain-anthropic uses the usage field
    llm_usage_keys = ["token_usage", "usage"]
    llm_usage = None
    if response.llm_output is not None:
        for key in llm_usage_keys:
            if key in response.llm_output and response.llm_output[key]:
                llm_usage = _parse_usage_model(response.llm_output[key])
                break

    if hasattr(response, "generations"):
        for generation in response.generations:
            for generation_chunk in generation:
                if generation_chunk.generation_info and (
                    "usage_metadata" in generation_chunk.generation_info
                ):
                    llm_usage = _parse_usage_model(
                        generation_chunk.generation_info["usage_metadata"]
                    )

                    if llm_usage is not None:
                        break

                message_chunk = getattr(generation_chunk, "message", {})
                response_metadata = getattr(message_chunk, "response_metadata", {})

                chunk_usage = (
                    (
                        response_metadata.get("usage", None)  # for Bedrock-Anthropic
                        if isinstance(response_metadata, dict)
                        else None
                    )
                    or (
                        response_metadata.get(
                            "amazon-bedrock-invocationMetrics", None
                        )  # for Bedrock-Titan
                        if isinstance(response_metadata, dict)
                        else None
                    )
                    or getattr(message_chunk, "usage_metadata", None)  # for Ollama
                )

                if chunk_usage:
                    llm_usage = _parse_usage_model(chunk_usage)
                    break

    return llm_usage


def _parse_model(response: LLMResult) -> Any:
    # langchain-anthropic uses the usage field
    llm_model_keys = ["model_name"]
    llm_model = None
    if response.llm_output is not None:
        for key in llm_model_keys:
            if key in response.llm_output and response.llm_output[key]:
                llm_model = response.llm_output[key]
                break

    return llm_model


def _parse_model_name_from_metadata(metadata: Optional[Dict[str, Any]]) -> Any:
    if metadata is None or not isinstance(metadata, dict):
        return None

    return metadata.get("ls_model_name", None)


def _strip_langfuse_keys_from_dict(
    metadata: Optional[Dict[str, Any]], keep_langfuse_trace_attributes: bool
) -> Any:
    if metadata is None or not isinstance(metadata, dict):
        return metadata

    langfuse_metadata_keys = [
        "langfuse_prompt",
    ]

    langfuse_trace_attribute_keys = [
        "langfuse_session_id",
        "langfuse_user_id",
        "langfuse_tags",
        "langfuse_trace_name",
    ]

    metadata_copy = metadata.copy()

    for key in langfuse_metadata_keys:
        metadata_copy.pop(key, None)

    if not keep_langfuse_trace_attributes:
        for key in langfuse_trace_attribute_keys:
            metadata_copy.pop(key, None)

    return metadata_copy
