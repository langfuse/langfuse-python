import importlib
from contextvars import copy_context
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    FunctionMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult, Generation, LLMResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI, OpenAI
from opentelemetry import baggage as otel_baggage
from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from pydantic import BaseModel, Field

from langfuse._client.attributes import LangfuseOtelSpanAttributes
from langfuse._client.propagation import _get_propagated_context_key
from langfuse.langchain import CallbackHandler
from langfuse.langchain.utils import _normalize_tool_definition

callback_handler_module = importlib.import_module("langfuse.langchain.CallbackHandler")


def _assert_parent_child(parent_span, child_span) -> None:
    assert child_span.parent is not None
    assert child_span.parent.span_id == parent_span.context.span_id


def _has_pending_resume_context(handler, resume_key: str) -> bool:
    return resume_key in handler._pending_resume_trace_contexts


def _pending_resume_context_keys(handler) -> list[str]:
    return handler._pending_resume_trace_contexts.keys()


def _get_root_resume_key(handler, root_run_id):
    root_run_state = handler._root_run_states.get(root_run_id)
    return None if root_run_state is None else root_run_state.resume_key


def _has_run_state(handler, run_id) -> bool:
    return run_id in handler._run_states


def test_chat_model_callback_exports_generation_span(
    langfuse_memory_client, get_span, json_attr
):
    response = ChatResult(
        generations=[
            ChatGeneration(message=AIMessage(content="bonjour"), text="bonjour")
        ],
        llm_output={
            "token_usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
            },
            "model_name": "gpt-4o-mini",
        },
    )

    with patch.object(ChatOpenAI, "_generate", return_value=response):
        handler = CallbackHandler()

        with langfuse_memory_client.start_as_current_observation(name="parent"):
            ChatOpenAI(api_key="test", temperature=0).invoke(
                [HumanMessage(content="hello")],
                config={"callbacks": [handler]},
            )

    langfuse_memory_client.flush()
    parent_span = get_span("parent")
    generation_span = get_span("ChatOpenAI")

    _assert_parent_child(parent_span, generation_span)
    assert (
        generation_span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE]
        == "generation"
    )
    assert json_attr(generation_span, LangfuseOtelSpanAttributes.OBSERVATION_INPUT) == [
        {"role": "user", "content": "hello"}
    ]
    assert json_attr(
        generation_span, LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT
    ) == {
        "role": "assistant",
        "content": "bonjour",
    }
    assert (
        generation_span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL]
        == "gpt-4o-mini"
    )
    assert json_attr(
        generation_span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS
    ) == {
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "total_tokens": 6,
    }


def test_chat_model_input_keeps_message_names(
    langfuse_memory_client, get_span, json_attr
):
    response = ChatResult(
        generations=[ChatGeneration(message=AIMessage(content="sunny"), text="sunny")]
    )

    with patch.object(ChatOpenAI, "_generate", return_value=response):
        ChatOpenAI(api_key="test").invoke(
            [
                HumanMessage(content="weather?", name="alice"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "get_weather", "args": {}, "id": "call_1"}],
                ),
                ToolMessage(content="sunny", tool_call_id="call_1", name="get_weather"),
                FunctionMessage(content="sunny", name="get_weather"),
                HumanMessage(content="legacy", additional_kwargs={"name": "bob"}),
            ],
            config={"callbacks": [CallbackHandler()]},
        )

    langfuse_memory_client.flush()
    messages = json_attr(
        get_span("ChatOpenAI"), LangfuseOtelSpanAttributes.OBSERVATION_INPUT
    )

    assert [(message["role"], message.get("name")) for message in messages] == [
        ("user", "alice"),
        ("assistant", None),
        ("tool", "get_weather"),
        ("function", "get_weather"),
        ("user", "bob"),
    ]


def test_llm_callback_exports_generation_span(langfuse_memory_client, get_span):
    response = LLMResult(
        generations=[[Generation(text="sockzilla")]],
        llm_output={
            "token_usage": {
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "total_tokens": 10,
            },
            "model_name": "gpt-4o-mini-instruct",
        },
    )

    with patch.object(OpenAI, "_generate", return_value=response):
        handler = CallbackHandler()

        with langfuse_memory_client.start_as_current_observation(name="parent"):
            OpenAI(api_key="test", temperature=0).invoke(
                "name a sock company",
                config={"callbacks": [handler], "run_name": "sock-name"},
            )

    langfuse_memory_client.flush()
    span = get_span("sock-name")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "sockzilla"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL]
        == "gpt-4o-mini-instruct"
    )


def test_lcel_chain_exports_intermediate_chain_spans(
    langfuse_memory_client, get_span, find_spans
):
    response = ChatResult(
        generations=[
            ChatGeneration(
                message=AIMessage(content="knock knock"),
                text="knock knock",
            )
        ],
        llm_output={
            "token_usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
            },
            "model_name": "gpt-4o-mini",
        },
    )

    with patch.object(ChatOpenAI, "_generate", return_value=response):
        handler = CallbackHandler()
        prompt = ChatPromptTemplate.from_template("tell me a joke about {topic}")
        chain = prompt | ChatOpenAI(api_key="test", temperature=0) | StrOutputParser()

        with langfuse_memory_client.start_as_current_observation(name="parent"):
            result = chain.invoke({"topic": "otters"}, config={"callbacks": [handler]})

    assert result == "knock knock"

    langfuse_memory_client.flush()
    sequence_span = get_span("RunnableSequence")
    prompt_span = get_span("ChatPromptTemplate")
    generation_span = get_span("ChatOpenAI")
    parser_span = get_span("StrOutputParser")

    _assert_parent_child(sequence_span, prompt_span)
    _assert_parent_child(sequence_span, generation_span)
    _assert_parent_child(sequence_span, parser_span)
    assert len(find_spans("ChatOpenAI")) == 1


def test_chat_model_error_marks_generation_error(langfuse_memory_client, get_span):
    with patch.object(ChatOpenAI, "_generate", side_effect=RuntimeError("boom")):
        handler = CallbackHandler()

        with langfuse_memory_client.start_as_current_observation(name="parent"):
            with pytest.raises(RuntimeError, match="boom"):
                ChatOpenAI(api_key="test", temperature=0).invoke(
                    [HumanMessage(content="hello")],
                    config={"callbacks": [handler]},
                )

    langfuse_memory_client.flush()
    span = get_span("ChatOpenAI")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_LEVEL] == "ERROR"
    assert (
        "boom" in span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_STATUS_MESSAGE]
    )


def test_root_chain_metadata_propagates_trace_name(
    langfuse_memory_client, get_span, find_spans
):
    response = ChatResult(
        generations=[
            ChatGeneration(
                message=AIMessage(content="knock knock"),
                text="knock knock",
            )
        ],
        llm_output={
            "token_usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
            },
            "model_name": "gpt-4o-mini",
        },
    )

    with patch.object(ChatOpenAI, "_generate", return_value=response):
        handler = CallbackHandler()
        prompt = ChatPromptTemplate.from_template("tell me a joke about {topic}")
        chain = prompt | ChatOpenAI(api_key="test", temperature=0) | StrOutputParser()

        result = chain.invoke(
            {"topic": "otters"},
            config={
                "callbacks": [handler],
                "metadata": {"langfuse_trace_name": "langchain-trace-name"},
            },
        )

    assert result == "knock knock"

    langfuse_memory_client.flush()
    root_span = get_span("RunnableSequence")
    generation_span = get_span("ChatOpenAI")

    assert (
        root_span.attributes[LangfuseOtelSpanAttributes.TRACE_NAME]
        == "langchain-trace-name"
    )
    assert (
        generation_span.attributes[LangfuseOtelSpanAttributes.TRACE_NAME]
        == "langchain-trace-name"
    )
    assert (
        f"{LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.langfuse_trace_name"
        not in root_span.attributes
    )
    assert len(find_spans("ChatOpenAI")) == 1


@pytest.mark.asyncio
async def test_root_chain_metadata_propagates_session_id_to_children_on_ainvoke(
    langfuse_memory_client, get_span
):
    response = ChatResult(
        generations=[
            ChatGeneration(
                message=AIMessage(content="knock knock"),
                text="knock knock",
            )
        ],
        llm_output={"model_name": "gpt-4o-mini"},
    )

    with patch.object(ChatOpenAI, "_agenerate", return_value=response):
        handler = CallbackHandler()
        prompt = ChatPromptTemplate.from_template("tell me a joke about {topic}")
        chain = prompt | ChatOpenAI(api_key="test", temperature=0) | StrOutputParser()

        result = await chain.ainvoke(
            {"topic": "otters"},
            config={
                "callbacks": [handler],
                "metadata": {
                    "langfuse_session_id": "async-session",
                    "langfuse_user_id": "async-user",
                },
            },
        )

    assert result == "knock knock"

    langfuse_memory_client.flush()

    for span_name in (
        "RunnableSequence",
        "ChatPromptTemplate",
        "ChatOpenAI",
        "StrOutputParser",
    ):
        span = get_span(span_name)
        assert (
            span.attributes[LangfuseOtelSpanAttributes.TRACE_SESSION_ID]
            == "async-session"
        ), span_name
        assert (
            span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "async-user"
        ), span_name


def test_child_run_keeps_attributes_propagated_in_its_own_context(
    langfuse_memory_client, get_span
):
    handler = CallbackHandler()
    root_run_id = uuid4()
    child_run_id = uuid4()

    handler.on_chain_start(
        {"id": ["RunnableSequence"]},
        {"topic": "otters"},
        run_id=root_run_id,
        metadata={"langfuse_session_id": "root-session"},
    )

    def start_child_with_own_session():
        with callback_handler_module.propagate_attributes(session_id="child-session"):
            handler.on_chain_start(
                {"id": ["ChildChain"]},
                {"topic": "otters"},
                run_id=child_run_id,
                parent_run_id=root_run_id,
            )

    copy_context().run(start_child_with_own_session)
    copy_context().run(
        handler.on_chain_end,
        {"output": "done"},
        run_id=child_run_id,
        parent_run_id=root_run_id,
    )
    handler.on_chain_end({"output": "done"}, run_id=root_run_id)

    langfuse_memory_client.flush()

    assert (
        get_span("ChildChain").attributes[LangfuseOtelSpanAttributes.TRACE_SESSION_ID]
        == "child-session"
    )


def test_root_chain_exports_when_end_runs_in_copied_context(
    langfuse_memory_client, get_span
):
    context_token = otel_context.attach(otel_context.Context())
    handler = CallbackHandler()
    run_id = uuid4()

    try:
        handler.on_chain_start(
            {"id": ["RunnableSequence"]},
            {"topic": "otters"},
            run_id=run_id,
            metadata={"langfuse_trace_name": "async-root-trace"},
        )

        copy_context().run(
            handler.on_chain_end,
            {"output": "knock knock"},
            run_id=run_id,
        )

        langfuse_memory_client.flush()
        root_span = get_span("RunnableSequence")

        assert root_span.attributes[LangfuseOtelSpanAttributes.TRACE_NAME] == (
            "async-root-trace"
        )
    finally:
        otel_context.detach(context_token)


def test_control_flow_errors_use_default_level_and_keep_status_message(
    langfuse_memory_client, get_span, monkeypatch
):
    class DummyControlFlowError(RuntimeError):
        pass

    monkeypatch.setattr(
        callback_handler_module,
        "CONTROL_FLOW_EXCEPTION_TYPES",
        {DummyControlFlowError},
    )

    handler = CallbackHandler()

    tool_run_id = uuid4()
    retriever_run_id = uuid4()
    llm_run_id = uuid4()
    chain_run_id = uuid4()

    handler.on_tool_start(
        {"name": "human_approval"},
        "{}",
        run_id=tool_run_id,
    )
    handler.on_tool_error(
        DummyControlFlowError("tool interrupt"),
        run_id=tool_run_id,
    )

    handler.on_retriever_start(
        {"name": "knowledge_base"},
        "approval policy",
        run_id=retriever_run_id,
    )
    handler.on_retriever_error(
        DummyControlFlowError("retriever bubble-up"),
        run_id=retriever_run_id,
    )

    handler.on_llm_start(
        {"name": "TestLLM"},
        ["need approval"],
        run_id=llm_run_id,
        invocation_params={},
    )
    handler.on_llm_error(
        DummyControlFlowError("llm bubble-up"),
        run_id=llm_run_id,
    )

    handler.on_chain_start(
        {"name": "LangGraph"},
        {"messages": ["need approval"]},
        run_id=chain_run_id,
    )
    handler.on_chain_error(
        DummyControlFlowError("graph interrupt"),
        run_id=chain_run_id,
    )

    handler._langfuse_client.flush()

    for span_name, message in [
        ("human_approval", "tool interrupt"),
        ("knowledge_base", "retriever bubble-up"),
        ("TestLLM", "llm bubble-up"),
        ("LangGraph", "graph interrupt"),
    ]:
        span = get_span(span_name)
        assert (
            span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_LEVEL] == "DEFAULT"
        )
        assert (
            span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_STATUS_MESSAGE]
            == message
        )


def test_streamed_llm_error_cleans_only_its_completion_start_time_memo(
    langfuse_memory_client,
):
    handler = CallbackHandler()
    failed_run_id = uuid4()
    active_run_id = uuid4()
    failed_context = copy_context()
    active_context = copy_context()

    for context, run_id in (
        (failed_context, failed_run_id),
        (active_context, active_run_id),
    ):
        context.run(
            handler.on_llm_start,
            {"name": "TestLLM"},
            ["prompt"],
            run_id=run_id,
            metadata={"ls_model_name": "test-model"},
            invocation_params={},
        )
        context.run(handler.on_llm_new_token, "first token", run_id=run_id)

    response = LLMResult(generations=[[Generation(text="done")]], llm_output={})

    try:
        assert failed_run_id in handler._updated_completion_start_time_memo
        assert active_run_id in handler._updated_completion_start_time_memo

        failed_context.run(
            handler.on_llm_error,
            RuntimeError("synthetic failure"),
            run_id=failed_run_id,
        )

        assert active_run_id in handler._updated_completion_start_time_memo
        assert failed_run_id not in handler._updated_completion_start_time_memo
    finally:
        active_context.run(
            handler.on_llm_end,
            response,
            run_id=active_run_id,
        )


def test_chain_error_deregisters_prompt_registered_for_the_run(
    langfuse_memory_client,
):
    handler = CallbackHandler()

    root_run_id = uuid4()
    prompt_chain_run_id = uuid4()

    handler.on_chain_start(
        {"name": "RootChain"},
        {"input": "hi"},
        run_id=root_run_id,
    )
    handler.on_chain_start(
        {"name": "PromptChain"},
        {"input": "hi"},
        run_id=prompt_chain_run_id,
        parent_run_id=root_run_id,
        metadata={"langfuse_prompt": "sentinel-prompt"},
    )

    assert handler._prompt_to_parent_run_map.get(root_run_id) == "sentinel-prompt"

    handler.on_chain_error(
        RuntimeError("synthetic failure"),
        run_id=root_run_id,
    )

    assert root_run_id not in handler._prompt_to_parent_run_map


def test_nested_chain_error_deregisters_propagated_prompt(
    langfuse_memory_client,
):
    handler = CallbackHandler()

    root_run_id = uuid4()
    prompt_chain_run_id = uuid4()
    nested_chain_run_id = uuid4()

    handler.on_chain_start(
        {"name": "RootChain"},
        {"input": "hi"},
        run_id=root_run_id,
    )
    handler.on_chain_start(
        {"name": "PromptChain"},
        {"input": "hi"},
        run_id=prompt_chain_run_id,
        parent_run_id=root_run_id,
        metadata={"langfuse_prompt": "sentinel-prompt"},
    )
    handler.on_chain_start(
        {"name": "NestedChain"},
        {"input": "hi"},
        run_id=nested_chain_run_id,
        parent_run_id=root_run_id,
    )

    assert (
        handler._prompt_to_parent_run_map.get(nested_chain_run_id) == "sentinel-prompt"
    )

    handler.on_chain_error(
        RuntimeError("synthetic failure"),
        run_id=nested_chain_run_id,
        parent_run_id=root_run_id,
    )

    assert nested_chain_run_id not in handler._prompt_to_parent_run_map

    # The parent-level registration survives so a following LLM sibling
    # can still consume it, matching the success-path lifecycle.
    assert handler._prompt_to_parent_run_map.get(root_run_id) == "sentinel-prompt"


def test_control_flow_resume_uses_thread_keyed_explicit_resume_context(
    memory_exporter, langfuse_memory_client, monkeypatch
):
    class DummyControlFlowError(RuntimeError):
        pass

    Command = pytest.importorskip("langgraph.types").Command

    context_token = otel_context.attach(otel_context.Context())
    monkeypatch.setattr(
        callback_handler_module,
        "CONTROL_FLOW_EXCEPTION_TYPES",
        {DummyControlFlowError},
    )

    try:
        handler = CallbackHandler()

        thread_one_interrupt_run_id = uuid4()
        thread_two_interrupt_run_id = uuid4()
        thread_one_fresh_run_id = uuid4()
        thread_two_resume_run_id = uuid4()
        thread_one_resume_run_id = uuid4()

        handler.on_chain_start(
            {"name": "LangGraph"},
            {"messages": ["need approval"]},
            run_id=thread_one_interrupt_run_id,
            metadata={"thread_id": "thread-1"},
        )
        handler.on_chain_error(
            DummyControlFlowError("graph interrupt 1"),
            run_id=thread_one_interrupt_run_id,
        )

        handler.on_chain_start(
            {"name": "LangGraph"},
            {"messages": ["need approval"]},
            run_id=thread_two_interrupt_run_id,
            metadata={"thread_id": "thread-2"},
        )
        handler.on_chain_error(
            DummyControlFlowError("graph interrupt 2"),
            run_id=thread_two_interrupt_run_id,
        )

        handler.on_chain_start(
            {"name": "LangGraph"},
            {"messages": ["fresh invocation"]},
            run_id=thread_one_fresh_run_id,
            metadata={"thread_id": "thread-1"},
        )
        handler.on_chain_end(
            {"messages": ["completed"]},
            run_id=thread_one_fresh_run_id,
        )

        handler.on_chain_start(
            {"name": "LangGraph"},
            Command(resume={"approved": True}),
            run_id=thread_two_resume_run_id,
            metadata={"thread_id": "thread-2"},
        )
        handler.on_chain_end(
            {"messages": ["approved"]},
            run_id=thread_two_resume_run_id,
        )

        handler.on_chain_start(
            {"name": "LangGraph"},
            Command(resume={"approved": True}),
            run_id=thread_one_resume_run_id,
            metadata={"thread_id": "thread-1"},
        )
        handler.on_chain_end(
            {"messages": ["approved"]},
            run_id=thread_one_resume_run_id,
        )

        handler._langfuse_client.flush()

        root_spans = [
            span
            for span in memory_exporter.get_finished_spans()
            if span.name == "LangGraph"
        ]

        assert len(root_spans) == 5
        spans_by_trace_id = {}
        for span in root_spans:
            spans_by_trace_id.setdefault(span.context.trace_id, []).append(span)

        assert sorted(len(spans) for spans in spans_by_trace_id.values()) == [1, 2, 2]

        resumed_trace_spans = [
            spans for spans in spans_by_trace_id.values() if len(spans) == 2
        ]
        assert len(resumed_trace_spans) == 2

        for spans in resumed_trace_spans:
            initial_span = next(span for span in spans if span.parent is None)
            resumed_span = next(span for span in spans if span.parent is not None)
            assert resumed_span.parent.span_id == initial_span.context.span_id

        fresh_trace_spans = next(
            spans for spans in spans_by_trace_id.values() if len(spans) == 1
        )
        assert fresh_trace_spans[0].parent is None
    finally:
        otel_context.detach(context_token)


def test_control_flow_resume_restores_context_after_failed_root_start(
    memory_exporter, langfuse_memory_client, monkeypatch
):
    class DummyControlFlowError(RuntimeError):
        pass

    Command = pytest.importorskip("langgraph.types").Command

    context_token = otel_context.attach(otel_context.Context())
    monkeypatch.setattr(
        callback_handler_module,
        "CONTROL_FLOW_EXCEPTION_TYPES",
        {DummyControlFlowError},
    )

    try:
        handler = CallbackHandler()

        interrupt_run_id = uuid4()
        failed_resume_run_id = uuid4()
        successful_resume_run_id = uuid4()

        handler.on_chain_start(
            {"name": "LangGraph"},
            {"messages": ["need approval"]},
            run_id=interrupt_run_id,
            metadata={"thread_id": "thread-1"},
        )
        handler.on_chain_error(
            DummyControlFlowError("graph interrupt"),
            run_id=interrupt_run_id,
        )

        assert _has_pending_resume_context(handler, "thread-1")

        with patch.object(
            handler._langfuse_client,
            "start_observation",
            side_effect=RuntimeError("trace create failed"),
        ):
            handler.on_chain_start(
                {"name": "LangGraph"},
                Command(resume={"approved": True}),
                run_id=failed_resume_run_id,
                metadata={"thread_id": "thread-1"},
            )

        assert _has_pending_resume_context(handler, "thread-1")
        assert _get_root_resume_key(handler, failed_resume_run_id) is None
        assert not _has_run_state(handler, failed_resume_run_id)
        assert failed_resume_run_id not in handler._root_run_states

        handler.on_chain_start(
            {"name": "LangGraph"},
            Command(resume={"approved": True}),
            run_id=successful_resume_run_id,
            metadata={"thread_id": "thread-1"},
        )
        handler.on_chain_end(
            {"messages": ["approved"]},
            run_id=successful_resume_run_id,
        )

        handler._langfuse_client.flush()

        root_spans = [
            span
            for span in memory_exporter.get_finished_spans()
            if span.name == "LangGraph"
        ]

        assert len(root_spans) == 2

        initial_span = next(span for span in root_spans if span.parent is None)
        resumed_span = next(span for span in root_spans if span.parent is not None)

        assert resumed_span.parent.span_id == initial_span.context.span_id
    finally:
        otel_context.detach(context_token)


def test_control_flow_resume_ignores_non_resume_commands(
    memory_exporter, langfuse_memory_client, monkeypatch
):
    class DummyControlFlowError(RuntimeError):
        pass

    Command = pytest.importorskip("langgraph.types").Command

    context_token = otel_context.attach(otel_context.Context())
    monkeypatch.setattr(
        callback_handler_module,
        "CONTROL_FLOW_EXCEPTION_TYPES",
        {DummyControlFlowError},
    )

    try:
        handler = CallbackHandler()

        interrupt_run_id = uuid4()
        goto_run_id = uuid4()
        resume_run_id = uuid4()

        handler.on_chain_start(
            {"name": "LangGraph"},
            {"messages": ["need approval"]},
            run_id=interrupt_run_id,
            metadata={"thread_id": "thread-1"},
        )
        handler.on_chain_error(
            DummyControlFlowError("graph interrupt"),
            run_id=interrupt_run_id,
        )

        handler.on_chain_start(
            {"name": "LangGraph"},
            Command(goto="approval_node"),
            run_id=goto_run_id,
            metadata={"thread_id": "thread-1"},
        )
        handler.on_chain_end(
            {"messages": ["routed"]},
            run_id=goto_run_id,
        )

        assert _has_pending_resume_context(handler, "thread-1")

        handler.on_chain_start(
            {"name": "LangGraph"},
            Command(resume={"approved": True}),
            run_id=resume_run_id,
            metadata={"thread_id": "thread-1"},
        )
        handler.on_chain_end(
            {"messages": ["approved"]},
            run_id=resume_run_id,
        )

        handler._langfuse_client.flush()

        root_spans = [
            span
            for span in memory_exporter.get_finished_spans()
            if span.name == "LangGraph"
        ]

        assert len(root_spans) == 3

        spans_by_trace_id = {}
        for span in root_spans:
            spans_by_trace_id.setdefault(span.context.trace_id, []).append(span)

        assert sorted(len(spans) for spans in spans_by_trace_id.values()) == [1, 2]

        resumed_trace_spans = next(
            spans for spans in spans_by_trace_id.values() if len(spans) == 2
        )
        initial_span = next(span for span in resumed_trace_spans if span.parent is None)
        resumed_span = next(
            span for span in resumed_trace_spans if span.parent is not None
        )

        assert resumed_span.parent.span_id == initial_span.context.span_id
    finally:
        otel_context.detach(context_token)


def test_root_reset_preserves_other_inflight_resume_keys(
    memory_exporter, langfuse_memory_client, monkeypatch
):
    class DummyControlFlowError(RuntimeError):
        pass

    Command = pytest.importorskip("langgraph.types").Command

    context_token = otel_context.attach(otel_context.Context())
    monkeypatch.setattr(
        callback_handler_module,
        "CONTROL_FLOW_EXCEPTION_TYPES",
        {DummyControlFlowError},
    )

    try:
        handler = CallbackHandler()
        root_one_context = copy_context()
        root_two_context = copy_context()

        root_one_run_id = uuid4()
        root_two_run_id = uuid4()
        root_two_resume_run_id = uuid4()

        root_one_context.run(
            handler.on_chain_start,
            {"name": "LangGraph"},
            {"messages": ["completed"]},
            run_id=root_one_run_id,
            metadata={"thread_id": "thread-1"},
        )
        root_two_context.run(
            handler.on_chain_start,
            {"name": "LangGraph"},
            {"messages": ["need approval"]},
            run_id=root_two_run_id,
            metadata={"thread_id": "thread-2"},
        )

        assert _get_root_resume_key(handler, root_two_run_id) == "thread-2"

        root_one_context.run(
            handler.on_chain_end,
            {"messages": ["completed"]},
            run_id=root_one_run_id,
        )

        assert _get_root_resume_key(handler, root_two_run_id) == "thread-2"

        root_two_context.run(
            handler.on_chain_error,
            DummyControlFlowError("graph interrupt"),
            run_id=root_two_run_id,
        )

        assert _has_pending_resume_context(handler, "thread-2")

        root_two_context.run(
            handler.on_chain_start,
            {"name": "LangGraph"},
            Command(resume={"approved": True}),
            run_id=root_two_resume_run_id,
            metadata={"thread_id": "thread-2"},
        )
        root_two_context.run(
            handler.on_chain_end,
            {"messages": ["approved"]},
            run_id=root_two_resume_run_id,
        )

        handler._langfuse_client.flush()

        root_spans = [
            span
            for span in memory_exporter.get_finished_spans()
            if span.name == "LangGraph"
        ]

        assert len(root_spans) == 3

        spans_by_trace_id = {}
        for span in root_spans:
            spans_by_trace_id.setdefault(span.context.trace_id, []).append(span)

        assert sorted(len(spans) for spans in spans_by_trace_id.values()) == [1, 2]
    finally:
        otel_context.detach(context_token)


def test_root_tool_and_retriever_runs_seed_resume_keys_and_cleanup(
    langfuse_memory_client, monkeypatch
):
    class DummyControlFlowError(RuntimeError):
        pass

    monkeypatch.setattr(
        callback_handler_module,
        "CONTROL_FLOW_EXCEPTION_TYPES",
        {DummyControlFlowError},
    )

    handler = CallbackHandler()

    tool_error_run_id = uuid4()
    tool_end_run_id = uuid4()
    retriever_run_id = uuid4()

    handler.on_tool_start(
        {"name": "human_approval"},
        "{}",
        run_id=tool_error_run_id,
        metadata={"thread_id": "tool-error-thread"},
    )
    assert _get_root_resume_key(handler, tool_error_run_id) == "tool-error-thread"

    handler.on_tool_error(
        DummyControlFlowError("tool interrupt"),
        run_id=tool_error_run_id,
    )

    assert _has_pending_resume_context(handler, "tool-error-thread")
    assert _get_root_resume_key(handler, tool_error_run_id) is None
    assert not _has_run_state(handler, tool_error_run_id)

    handler.on_tool_start(
        {"name": "human_approval"},
        "{}",
        run_id=tool_end_run_id,
        metadata={"thread_id": "tool-end-thread"},
    )
    assert _get_root_resume_key(handler, tool_end_run_id) == "tool-end-thread"

    handler.on_tool_end(
        '{"approved": true}',
        run_id=tool_end_run_id,
    )

    assert _get_root_resume_key(handler, tool_end_run_id) is None
    assert not _has_run_state(handler, tool_end_run_id)

    handler.on_retriever_start(
        {"name": "knowledge_base"},
        "approval policy",
        run_id=retriever_run_id,
        metadata={"thread_id": "retriever-thread"},
    )
    assert _get_root_resume_key(handler, retriever_run_id) == "retriever-thread"

    handler.on_retriever_error(
        DummyControlFlowError("retriever interrupt"),
        run_id=retriever_run_id,
    )

    assert _has_pending_resume_context(handler, "retriever-thread")
    assert _get_root_resume_key(handler, retriever_run_id) is None
    assert not _has_run_state(handler, retriever_run_id)


def test_tool_start_prefers_structured_inputs_when_available(
    langfuse_memory_client, get_span, json_attr
):
    handler = CallbackHandler()
    run_id = uuid4()
    structured_inputs = {
        "path": "/tmp/example.md",
        "content": '# Title\n\nThis has "quotes" and JSON-like text: {"a": 1}',
    }

    handler.on_tool_start(
        {"name": "write_document"},
        str(structured_inputs),
        run_id=run_id,
        inputs=structured_inputs,
    )
    handler.on_tool_end("ok", run_id=run_id)

    langfuse_memory_client.flush()
    span = get_span("write_document")

    assert (
        json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_INPUT)
        == structured_inputs
    )


def test_tool_when_structured_inputs_only_store_in_inputs_attribute_not_metadata(
    langfuse_memory_client, get_span, json_attr
):
    handler = CallbackHandler()
    run_id = uuid4()
    structured_inputs = {
        "path": "/tmp/example.md",
        "content": "this should be in inputs, not metadata",
    }

    handler.on_tool_start(
        {"name": "write_document"},
        str(structured_inputs),
        run_id=run_id,
        metadata={"custom_key": "custom_value"},
        inputs=structured_inputs,
    )
    handler.on_tool_end("ok", run_id=run_id)

    langfuse_memory_client.flush()
    span = get_span("write_document")

    metadata_prefix = LangfuseOtelSpanAttributes.OBSERVATION_METADATA

    assert span.attributes[f"{metadata_prefix}.custom_key"] == '"custom_value"'
    assert f"{metadata_prefix}.inputs" not in span.attributes


def test_handled_tool_error_marks_observation_error(
    langfuse_memory_client, get_span, json_attr
):
    handler = CallbackHandler()
    run_id = uuid4()

    handler.on_tool_start(
        {"name": "failing_tool"},
        '{"query": "x"}',
        run_id=run_id,
    )
    handler.on_tool_end(
        ToolMessage(
            content="handled failure",
            tool_call_id="call_1",
            status="error",
        ),
        run_id=run_id,
    )

    langfuse_memory_client.flush()
    span = get_span("failing_tool")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_LEVEL] == "ERROR"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_STATUS_MESSAGE]
        == "handled failure"
    )
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT)["status"] == (
        "error"
    )


def test_pending_resume_contexts_are_capped(langfuse_memory_client, monkeypatch):
    class DummyControlFlowError(RuntimeError):
        pass

    monkeypatch.setattr(
        callback_handler_module,
        "CONTROL_FLOW_EXCEPTION_TYPES",
        {DummyControlFlowError},
    )
    monkeypatch.setattr(
        callback_handler_module,
        "MAX_PENDING_RESUME_TRACE_CONTEXTS",
        4,
    )

    handler = CallbackHandler()

    for index in range(5):
        run_id = uuid4()
        thread_id = f"thread-{index}"

        handler.on_chain_start(
            {"name": "LangGraph"},
            {"messages": ["need approval"]},
            run_id=run_id,
            metadata={"thread_id": thread_id},
        )
        handler.on_chain_error(
            DummyControlFlowError(f"graph interrupt {index}"),
            run_id=run_id,
        )

    assert len(handler._pending_resume_trace_contexts) == 4
    assert _pending_resume_context_keys(handler) == [
        "thread-1",
        "thread-2",
        "thread-3",
        "thread-4",
    ]


def test_graphbubbleup_import_is_independent_from_command_import():
    pytest.importorskip("langgraph.errors")
    real_import = __import__

    def import_without_langgraph_command(
        name, globals=None, locals=None, fromlist=(), level=0
    ):
        if name == "langgraph.types":
            raise ImportError("Command unavailable")

        return real_import(name, globals, locals, fromlist, level)

    with patch("builtins.__import__", side_effect=import_without_langgraph_command):
        reloaded_module = importlib.reload(callback_handler_module)
        assert reloaded_module.LANGGRAPH_COMMAND_TYPE is None
        assert any(
            exception_type.__name__ == "GraphBubbleUp"
            for exception_type in reloaded_module.CONTROL_FLOW_EXCEPTION_TYPES
        )

    importlib.reload(callback_handler_module)


class _ExampleToolArgs(BaseModel):
    query: str = Field(description="What to search for")


def _make_example_tool() -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda query: query,
        name="example_tool",
        description="Example tool description",
        args_schema=_ExampleToolArgs,
    )


def _invoke_chat_model_with_tools(langfuse_memory_client, bind):
    response = ChatResult(
        generations=[ChatGeneration(message=AIMessage(content="ok"), text="ok")],
        llm_output={"token_usage": {}, "model_name": "gpt-4o-mini"},
    )

    with patch.object(ChatOpenAI, "_generate", return_value=response):
        handler = CallbackHandler()

        with langfuse_memory_client.start_as_current_observation(name="parent"):
            bind(ChatOpenAI(api_key="test", temperature=0)).invoke(
                [HumanMessage(content="hello")],
                config={"callbacks": [handler]},
            )

    langfuse_memory_client.flush()


def _tool_definition_messages(generation_span, json_attr):
    input_messages = json_attr(
        generation_span, LangfuseOtelSpanAttributes.OBSERVATION_INPUT
    )
    return [message for message in input_messages if message.get("role") == "tool"]


def test_normalize_tool_definition_passes_openai_format_through():
    openai_tool = {
        "type": "function",
        "function": {"name": "example_tool", "parameters": {"type": "object"}},
    }

    assert _normalize_tool_definition(openai_tool) is openai_tool


def test_normalize_tool_definition_converts_base_tool_instances():
    normalized = _normalize_tool_definition(_make_example_tool())

    assert normalized["type"] == "function"
    assert normalized["function"]["name"] == "example_tool"
    assert normalized["function"]["description"] == "Example tool description"
    assert "query" in normalized["function"]["parameters"]["properties"]


def test_normalize_tool_definition_wraps_bare_function_schemas():
    bare_function = {
        "name": "example_tool",
        "description": "Example tool description",
        "parameters": {"type": "object", "properties": {}},
    }

    normalized = _normalize_tool_definition(bare_function)

    assert normalized["type"] == "function"
    assert normalized["function"]["name"] == "example_tool"


def test_normalize_tool_definition_returns_unconvertible_values_unchanged():
    unconvertible = object()

    assert _normalize_tool_definition(unconvertible) is unconvertible


def test_raw_bound_tools_are_normalized_in_generation_input(
    langfuse_memory_client, get_span, json_attr
):
    # .bind() (unlike .bind_tools()) forwards raw tool objects into
    # invocation_params -- the path that produced unrenderable tool
    # definitions in the Langfuse UI.
    _invoke_chat_model_with_tools(
        langfuse_memory_client, lambda model: model.bind(tools=[_make_example_tool()])
    )

    tool_messages = _tool_definition_messages(get_span("ChatOpenAI"), json_attr)

    assert len(tool_messages) == 1
    tool_definition = tool_messages[0]["content"]
    assert tool_definition["type"] == "function"
    assert tool_definition["function"]["name"] == "example_tool"
    assert "query" in tool_definition["function"]["parameters"]["properties"], (
        "args schema should be exposed as OpenAI-style parameters"
    )


def test_bind_tools_tool_definitions_stay_in_openai_format(
    langfuse_memory_client, get_span, json_attr
):
    # Regression guard for the standard path: bind_tools() already provides
    # OpenAI-format definitions, which must pass through unchanged.
    _invoke_chat_model_with_tools(
        langfuse_memory_client, lambda model: model.bind_tools([_make_example_tool()])
    )

    tool_messages = _tool_definition_messages(get_span("ChatOpenAI"), json_attr)

    assert len(tool_messages) == 1
    tool_definition = tool_messages[0]["content"]
    assert tool_definition["type"] == "function"
    assert tool_definition["function"]["name"] == "example_tool"
    assert "query" in tool_definition["function"]["parameters"]["properties"]


def test_runnable_sequence_batch_creates_sibling_traces_and_restores_context(
    langfuse_memory_client, get_span, find_spans, json_attr
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        chain = RunnablePassthrough(name="step-1") | RunnablePassthrough(name="step-2")

        results = chain.batch(
            [1, 2, 3],
            config={"callbacks": [handler], "run_name": "batch-item"},
        )
        assert results == [1, 2, 3]
        assert not otel_trace.get_current_span().get_span_context().is_valid

        with langfuse_memory_client.start_as_current_observation(name="next-request"):
            pass
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    batch_items = find_spans("batch-item")
    step_1_spans = find_spans("step-1")
    step_2_spans = find_spans("step-2")
    next_request = get_span("next-request")

    assert len(batch_items) == 3
    assert len(step_1_spans) == 3
    assert len(step_2_spans) == 3
    assert all(span.parent is None for span in batch_items)
    batch_trace_ids = {span.context.trace_id for span in batch_items}
    assert len(batch_trace_ids) == 3

    item_inputs_by_span_id = {
        span.context.span_id: json_attr(
            span, LangfuseOtelSpanAttributes.OBSERVATION_INPUT
        )
        for span in batch_items
    }
    assert set(item_inputs_by_span_id.values()) == {1, 2, 3}
    for child_spans in (step_1_spans, step_2_spans):
        assert {span.parent.span_id for span in child_spans} == set(
            item_inputs_by_span_id
        )
        for child_span in child_spans:
            assert (
                json_attr(child_span, LangfuseOtelSpanAttributes.OBSERVATION_INPUT)
                == item_inputs_by_span_id[child_span.parent.span_id]
            )

    assert next_request.parent is None
    assert next_request.context.trace_id not in batch_trace_ids


def test_runnable_sequence_batch_under_outer_span_keeps_siblings_and_outer_context(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        chain = RunnablePassthrough(name="step-1") | RunnablePassthrough(name="step-2")

        with langfuse_memory_client.start_as_current_observation(name="outer") as outer:
            outer_span_id = outer._otel_span.get_span_context().span_id
            chain.batch(
                [1, 2, 3],
                config={"callbacks": [handler], "run_name": "batch-item"},
            )
            assert (
                otel_trace.get_current_span().get_span_context().span_id
                == outer_span_id
            )
            with langfuse_memory_client.start_as_current_observation(
                name="after-batch"
            ):
                pass
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    outer_span = get_span("outer")
    batch_items = find_spans("batch-item")
    after_batch = get_span("after-batch")

    assert len(batch_items) == 3
    for item_span in batch_items:
        _assert_parent_child(outer_span, item_span)
        assert item_span.context.trace_id == outer_span.context.trace_id
    _assert_parent_child(outer_span, after_batch)


def test_llm_generate_creates_sibling_generations_and_restores_context(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        llm = FakeListLLM(responses=["a", "b", "c"], name="batch-llm")

        llm.generate(["p1", "p2", "p3"], callbacks=[handler])
        assert not otel_trace.get_current_span().get_span_context().is_valid

        with langfuse_memory_client.start_as_current_observation(name="next-request"):
            pass

        with langfuse_memory_client.start_as_current_observation(name="outer") as outer:
            outer_span_id = outer._otel_span.get_span_context().span_id
            llm_outer = FakeListLLM(responses=["x", "y"], name="outer-llm")
            llm_outer.generate(["q1", "q2"], callbacks=[handler])
            assert (
                otel_trace.get_current_span().get_span_context().span_id
                == outer_span_id
            )
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    standalone_llms = find_spans("batch-llm")
    next_request = get_span("next-request")
    outer_span = get_span("outer")
    nested_llms = find_spans("outer-llm")

    assert len(standalone_llms) == 3
    assert all(span.parent is None for span in standalone_llms)
    standalone_trace_ids = {span.context.trace_id for span in standalone_llms}
    assert len(standalone_trace_ids) == 3
    assert next_request.parent is None
    assert next_request.context.trace_id not in standalone_trace_ids

    assert len(nested_llms) == 2
    for llm_span in nested_llms:
        _assert_parent_child(outer_span, llm_span)


def test_runnable_sequence_batch_isolates_per_item_propagated_attributes_and_batched_llm(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        chain = RunnablePassthrough(name="step-1") | FakeListLLM(
            responses=["ans-1", "ans-2"], name="batch-llm"
        )

        results = chain.batch(
            ["p1", "p2"],
            config=[
                {
                    "callbacks": [handler],
                    "run_name": "item-1",
                    "metadata": {
                        "langfuse_user_id": "user-1",
                        "langfuse_session_id": "session-1",
                        "langfuse_tags": ["tag-1"],
                    },
                },
                {
                    "callbacks": [handler],
                    "run_name": "item-2",
                    "metadata": {
                        "langfuse_user_id": "user-2",
                        "langfuse_tags": ["tag-2"],
                    },
                },
            ],
        )
        assert results == ["ans-1", "ans-2"]
        assert not otel_trace.get_current_span().get_span_context().is_valid

        with langfuse_memory_client.start_as_current_observation(name="next-request"):
            pass
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    item_1 = get_span("item-1")
    item_2 = get_span("item-2")
    next_request = get_span("next-request")

    assert item_1.parent is None
    assert item_2.parent is None
    assert item_1.context.trace_id != item_2.context.trace_id

    step_1_spans = find_spans("step-1")
    llm_spans = find_spans("batch-llm")
    assert len(step_1_spans) == 2
    assert len(llm_spans) == 2

    step_1_by_parent = {span.parent.span_id: span for span in step_1_spans}
    llm_by_parent = {span.parent.span_id: span for span in llm_spans}

    assert (
        step_1_by_parent[item_1.context.span_id].attributes[
            LangfuseOtelSpanAttributes.OBSERVATION_INPUT
        ]
        == "p1"
    )
    assert (
        llm_by_parent[item_1.context.span_id].attributes[
            LangfuseOtelSpanAttributes.OBSERVATION_INPUT
        ]
        == "p1"
    )
    assert (
        step_1_by_parent[item_2.context.span_id].attributes[
            LangfuseOtelSpanAttributes.OBSERVATION_INPUT
        ]
        == "p2"
    )
    assert (
        llm_by_parent[item_2.context.span_id].attributes[
            LangfuseOtelSpanAttributes.OBSERVATION_INPUT
        ]
        == "p2"
    )

    for span in (
        item_1,
        step_1_by_parent[item_1.context.span_id],
        llm_by_parent[item_1.context.span_id],
    ):
        assert span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-1"
        assert (
            span.attributes[LangfuseOtelSpanAttributes.TRACE_SESSION_ID] == "session-1"
        )
        assert list(span.attributes[LangfuseOtelSpanAttributes.TRACE_TAGS]) == ["tag-1"]

    for span in (
        item_2,
        step_1_by_parent[item_2.context.span_id],
        llm_by_parent[item_2.context.span_id],
    ):
        assert span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-2"
        assert LangfuseOtelSpanAttributes.TRACE_SESSION_ID not in span.attributes
        assert list(span.attributes[LangfuseOtelSpanAttributes.TRACE_TAGS]) == ["tag-2"]

    assert next_request.parent is None
    assert LangfuseOtelSpanAttributes.TRACE_USER_ID not in next_request.attributes
    assert LangfuseOtelSpanAttributes.TRACE_SESSION_ID not in next_request.attributes
    assert LangfuseOtelSpanAttributes.TRACE_TAGS not in next_request.attributes


def test_nested_invoke_and_batch_inside_runnable_lambda_preserve_hierarchy(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        inner = RunnablePassthrough(name="inner-s1") | RunnablePassthrough(
            name="inner-s2"
        )

        def run_nested(x):
            inner.invoke(x, config={"callbacks": [handler], "run_name": "nested-call"})
            inner.batch(
                [1, 2],
                config={"callbacks": [handler], "run_name": "nested-batch-item"},
            )
            with langfuse_memory_client.start_as_current_observation(
                name="manual-span"
            ) as manual:
                manual_span_id = manual._otel_span.get_span_context().span_id
                inner.batch(
                    [3, 4],
                    config={"callbacks": [handler], "run_name": "manual-batch-item"},
                )
                assert (
                    otel_trace.get_current_span().get_span_context().span_id
                    == manual_span_id
                )
            return x

        outer = RunnableLambda(run_nested, name="outer-node")
        outer.invoke("go", config={"callbacks": [handler], "run_name": "outer-node"})
        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    outer_span = get_span("outer-node")
    nested_call = get_span("nested-call")
    nested_batch_items = find_spans("nested-batch-item")
    manual_span = get_span("manual-span")
    manual_batch_items = find_spans("manual-batch-item")

    assert outer_span.parent is None
    _assert_parent_child(outer_span, nested_call)

    assert len(nested_batch_items) == 2
    for span in nested_batch_items:
        _assert_parent_child(outer_span, span)

    _assert_parent_child(outer_span, manual_span)
    assert len(manual_batch_items) == 2
    for span in manual_batch_items:
        _assert_parent_child(manual_span, span)


def test_runnable_sequence_batch_with_errors_restores_context(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()

        def fail_on_two(x):
            if x == 2:
                raise ValueError("item 2 failed")
            return x

        chain = RunnablePassthrough(name="step-1") | RunnableLambda(
            fail_on_two, name="maybe-fail"
        )
        results = chain.batch(
            [1, 2, 3],
            config={"callbacks": [handler], "run_name": "batch-item"},
            return_exceptions=True,
        )
        assert results[0] == 1
        assert isinstance(results[1], ValueError)
        assert results[2] == 3
        assert not otel_trace.get_current_span().get_span_context().is_valid

        with langfuse_memory_client.start_as_current_observation(name="next-request"):
            pass
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    batch_items = find_spans("batch-item")
    next_request = get_span("next-request")

    assert len(batch_items) == 3
    assert all(span.parent is None for span in batch_items)
    assert len({span.context.trace_id for span in batch_items}) == 3
    assert next_request.parent is None
    assert next_request.context.trace_id not in {
        span.context.trace_id for span in batch_items
    }


class _FailingMidBatchChatModel(BaseChatModel):
    fail_on_content: str = "boom"
    model_name: str = "fake-chat-model"

    @property
    def _llm_type(self) -> str:
        return "failing-mid-batch-chat-model"

    @property
    def _identifying_params(self) -> dict[str, object]:
        return {"model_name": self.model_name}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        content = str(messages[-1].content)
        if content == self.fail_on_content:
            raise RuntimeError("chat model mid-batch failure")
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content=f"reply:{content}"),
                    text=f"reply:{content}",
                )
            ]
        )


def test_chat_model_generate_mid_batch_error_restores_context(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        model = _FailingMidBatchChatModel(name="failing-chat")

        with pytest.raises(RuntimeError, match="chat model mid-batch failure"):
            model.generate(
                [
                    [HumanMessage(content="ok-1")],
                    [HumanMessage(content="boom")],
                    [HumanMessage(content="ok-3")],
                ],
                callbacks=[handler],
            )

        assert not otel_trace.get_current_span().get_span_context().is_valid
        assert callback_handler_module._ACTIVE_CALLBACK_CONTEXTS.get() == ()

        with langfuse_memory_client.start_as_current_observation(name="next-request"):
            pass

        result = model.generate([[HumanMessage(content="after")]], callbacks=[handler])
        assert result.generations[0][0].text == "reply:after"
        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    chat_spans = find_spans("failing-chat")
    next_request = get_span("next-request")

    error_spans = [
        span
        for span in chat_spans
        if span.attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_LEVEL) == "ERROR"
    ]
    succeeded_spans = [
        span
        for span in chat_spans
        if span.attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_LEVEL) != "ERROR"
    ]
    assert len(error_spans) == 1
    assert error_spans[0].parent is None
    assert len(succeeded_spans) == 1
    assert succeeded_spans[0].parent is None
    assert next_request.parent is None
    assert next_request.context.trace_id not in {
        span.context.trace_id for span in chat_spans
    }


@pytest.mark.asyncio
async def test_chat_model_agenerate_partial_error_exports_surviving_generations(
    langfuse_memory_client, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        model = _FailingMidBatchChatModel(name="async-chat")

        with pytest.raises(RuntimeError, match="chat model mid-batch failure"):
            await model.agenerate(
                [
                    [HumanMessage(content="ok-1")],
                    [HumanMessage(content="boom")],
                    [HumanMessage(content="ok-3")],
                ],
                callbacks=[handler],
            )

        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    chat_spans = find_spans("async-chat")
    assert len(chat_spans) == 3
    assert all(span.parent is None for span in chat_spans)
    assert len({span.context.trace_id for span in chat_spans}) == 3
    error_spans = [
        span
        for span in chat_spans
        if span.attributes.get(LangfuseOtelSpanAttributes.OBSERVATION_LEVEL) == "ERROR"
    ]
    assert len(error_spans) == 1


class _StaticRetriever(BaseRetriever):
    doc_prefix: str = "doc"

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        return [Document(page_content=f"{self.doc_prefix}:{query}")]


class _DelegatingRetriever(BaseRetriever):
    delegate: object
    handler: object
    delegate_run_name: str

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        result = self.delegate.invoke(
            query,
            config={
                "callbacks": [self.handler],
                "run_name": self.delegate_run_name,
            },
        )
        if isinstance(result, list):
            return result
        return [Document(page_content=str(result))]


def test_nested_retriever_and_batch_retriever_preserve_parent_hierarchy(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        inner_retriever = _StaticRetriever(doc_prefix="inner")
        outer_retriever = _DelegatingRetriever(
            delegate=inner_retriever,
            handler=handler,
            delegate_run_name="inner-retriever",
        )

        docs = outer_retriever.invoke(
            "hello",
            config={"callbacks": [handler], "run_name": "outer-retriever"},
        )
        assert docs[0].page_content == "inner:hello"
        assert not otel_trace.get_current_span().get_span_context().is_valid

        inner_chain = RunnablePassthrough(
            name="inner-chain-step"
        ) | RunnablePassthrough(name="inner-chain-tail")
        batch_retriever = _DelegatingRetriever(
            delegate=inner_chain,
            handler=handler,
            delegate_run_name="retriever-invoked-chain",
        )
        batch_chain = batch_retriever | RunnablePassthrough(name="after-retriever")
        batch_results = batch_chain.batch(
            ["q1", "q2"],
            config={"callbacks": [handler], "run_name": "outer-batch"},
        )
        assert len(batch_results) == 2
        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    outer_ret_span = get_span("outer-retriever")
    inner_ret_span = get_span("inner-retriever")
    assert outer_ret_span.parent is None
    _assert_parent_child(outer_ret_span, inner_ret_span)
    assert inner_ret_span.context.trace_id == outer_ret_span.context.trace_id

    outer_batch_spans = find_spans("outer-batch")
    batch_ret_spans = find_spans("_DelegatingRetriever")
    invoked_chain_spans = find_spans("retriever-invoked-chain")
    assert len(outer_batch_spans) == 2
    assert len(batch_ret_spans) == 2
    assert len(invoked_chain_spans) == 2

    batch_ret_ids = {span.context.span_id for span in batch_ret_spans}
    assert {span.parent.span_id for span in invoked_chain_spans} == batch_ret_ids


def test_sibling_child_isolates_attributes_when_external_otel_context_is_active(
    langfuse_memory_client, get_span
):
    context_token = otel_context.attach(otel_context.Context())
    ext_token = None
    try:
        handler = CallbackHandler()
        run_a = uuid4()
        run_b = uuid4()
        child_a = uuid4()

        handler.on_chain_start(
            {"id": ["RootA"]},
            {"x": 1},
            run_id=run_a,
            metadata={
                "langfuse_user_id": "user-A",
                "langfuse_tags": ["tag-A"],
                "scope": "a",
            },
        )
        handler.on_chain_start(
            {"id": ["RootB"]},
            {"x": 2},
            run_id=run_b,
            metadata={
                "langfuse_user_id": "user-B",
                "langfuse_session_id": "session-B",
                "langfuse_tags": ["tag-B"],
                "scope": "b",
                "only_b": "1",
            },
        )

        ext_token = otel_context.attach(otel_context.set_value("request-marker", 1))
        handler.on_chain_start(
            {"id": ["ChildA"]},
            {"x": 1},
            run_id=child_a,
            parent_run_id=run_a,
        )
        assert otel_context.get_value("request-marker") == 1
        handler.on_chain_end({"ok": True}, run_id=child_a, parent_run_id=run_a)
        assert otel_context.get_value("request-marker") == 1

        otel_context.detach(ext_token)
        ext_token = None

        handler.on_chain_end({"ok": True}, run_id=run_a)
        handler.on_chain_end({"ok": True}, run_id=run_b)
        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        if ext_token is not None:
            otel_context.detach(ext_token)
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    root_a_span = get_span("RootA")
    child_a_span = get_span("ChildA")
    _assert_parent_child(root_a_span, child_a_span)
    assert child_a_span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-A"
    assert LangfuseOtelSpanAttributes.TRACE_SESSION_ID not in child_a_span.attributes
    assert list(child_a_span.attributes[LangfuseOtelSpanAttributes.TRACE_TAGS]) == [
        "tag-A"
    ]
    assert (
        child_a_span.attributes[f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.scope"]
        == '"a"'
    )
    assert (
        f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.only_b"
        not in child_a_span.attributes
    )


def test_sibling_child_isolates_baggage_attributes_when_external_baggage_is_active(
    langfuse_memory_client, get_span
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        run_a = uuid4()
        run_b = uuid4()
        child_a = uuid4()

        handler.on_chain_start(
            {"id": ["BaggageRootA"]},
            {"x": 1},
            run_id=run_a,
            metadata={
                "langfuse_user_id": "user-A",
                "langfuse_tags": ["tag-A"],
            },
        )
        handler.on_chain_start(
            {"id": ["BaggageRootB"]},
            {"x": 2},
            run_id=run_b,
            metadata={
                "langfuse_user_id": "user-B",
                "langfuse_tags": ["tag-B"],
                "scope": "B",
                "onlyB": "secret-b",
            },
        )

        with callback_handler_module.propagate_attributes(
            metadata={"new": "external"},
            tags=["ext-tag"],
            as_baggage=True,
        ):
            with callback_handler_module.propagate_attributes(
                metadata={"scope": "private"},
                as_baggage=False,
            ):
                handler.on_chain_start(
                    {"id": ["BaggageChildA"]},
                    {"x": 1},
                    run_id=child_a,
                    parent_run_id=run_a,
                )
                active_baggage = dict(otel_baggage.get_all())
                assert active_baggage.get("langfuse_metadata_new") == '"external"'
                assert "langfuse_metadata_onlyB" not in active_baggage
                assert "langfuse_metadata_scope" not in active_baggage
                assert active_baggage.get("langfuse_tags") == ["ext-tag"]
                handler.on_chain_end({"ok": True}, run_id=child_a, parent_run_id=run_a)

        handler.on_chain_end({"ok": True}, run_id=run_a)
        handler.on_chain_end({"ok": True}, run_id=run_b)
        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    root_a_span = get_span("BaggageRootA")
    child_a_span = get_span("BaggageChildA")
    _assert_parent_child(root_a_span, child_a_span)
    assert child_a_span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-A"
    assert (
        child_a_span.attributes[f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.new"]
        == '"external"'
    )
    assert (
        child_a_span.attributes[f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.scope"]
        == '"private"'
    )
    assert (
        f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyB"
        not in child_a_span.attributes
    )
    assert set(child_a_span.attributes[LangfuseOtelSpanAttributes.TRACE_TAGS]) == {
        "tag-A",
        "ext-tag",
    }


def test_interleaved_external_otel_context_is_not_clobbered_on_chain_end(
    langfuse_memory_client, get_span
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        run_a = uuid4()
        handler.on_chain_start(
            {"id": ["InterleavedA"]},
            {"x": 1},
            run_id=run_a,
            metadata={"langfuse_user_id": "user-A"},
        )
        ext_value_token = otel_context.attach(otel_context.set_value("ext-key", "keep"))
        try:
            handler.on_chain_end({"ok": True}, run_id=run_a)
            assert otel_context.get_value("ext-key") == "keep"
            assert not otel_trace.get_current_span().get_span_context().is_valid
            assert (
                otel_context.get_value(_get_propagated_context_key("user_id")) is None
            )
        finally:
            otel_context.detach(ext_value_token)

        # Without resetting context manually, the next callback must unwind the
        # stale InterleavedA context restored by ext_value_token's detach.
        run_b = uuid4()
        handler.on_chain_start(
            {"id": ["InterleavedB"]},
            {"x": 2},
            run_id=run_b,
            metadata={"langfuse_user_id": "user-B"},
        )
        with langfuse_memory_client.start_as_current_observation(
            name="external-span"
        ) as ext_span:
            ext_span_id = ext_span._otel_span.get_span_context().span_id
            handler.on_chain_end({"ok": True}, run_id=run_b)
            assert (
                otel_trace.get_current_span().get_span_context().span_id == ext_span_id
            )

        # After external-span exits, the next callback must unwind the stale
        # InterleavedB context rather than parenting under ended InterleavedB.
        run_c = uuid4()
        handler.on_chain_start({"id": ["InterleavedC"]}, {"x": 3}, run_id=run_c)
        handler.on_chain_end({"ok": True}, run_id=run_c)
        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    span_a = get_span("InterleavedA")
    span_b = get_span("InterleavedB")
    span_c = get_span("InterleavedC")
    ext_span_exported = get_span("external-span")

    assert span_a.parent is None
    assert span_b.parent is None
    assert span_b.context.trace_id != span_a.context.trace_id
    assert span_b.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-B"
    _assert_parent_child(span_b, ext_span_exported)
    assert span_c.parent is None
    assert span_c.context.trace_id not in {
        span_a.context.trace_id,
        span_b.context.trace_id,
    }
    assert LangfuseOtelSpanAttributes.TRACE_USER_ID not in span_c.attributes


def test_interleaved_nested_tokens_and_non_top_end_unwind_stale_span(
    langfuse_memory_client, get_span
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()

        # Sequence 1: two stacked external tokens over the same ended span.
        run_a = uuid4()
        run_b = uuid4()
        run_c = uuid4()
        handler.on_chain_start(
            {"id": ["StackedA"]},
            {"x": 1},
            run_id=run_a,
            metadata={"langfuse_user_id": "user-A"},
        )
        tok1 = otel_context.attach(otel_context.set_value("k1", "v1"))
        tok2 = otel_context.attach(otel_context.set_value("k2", "v2"))
        try:
            handler.on_chain_end({"ok": True}, run_id=run_a)
            assert otel_context.get_value("k1") == "v1"
            assert otel_context.get_value("k2") == "v2"
            assert not otel_trace.get_current_span().get_span_context().is_valid
        finally:
            otel_context.detach(tok2)

        try:
            handler.on_chain_start({"id": ["StackedB"]}, {"x": 2}, run_id=run_b)
            assert otel_context.get_value("k1") == "v1"
            handler.on_chain_end({"ok": True}, run_id=run_b)
            assert otel_context.get_value("k1") == "v1"
            assert not otel_trace.get_current_span().get_span_context().is_valid
        finally:
            otel_context.detach(tok1)

        handler.on_chain_start({"id": ["StackedC"]}, {"x": 3}, run_id=run_c)
        handler.on_chain_end({"ok": True}, run_id=run_c)
        assert not otel_trace.get_current_span().get_span_context().is_valid

        # Sequence 2: non-top entry ends when successor has external context in between.
        run_d = uuid4()
        run_e = uuid4()
        run_f = uuid4()
        handler.on_chain_start(
            {"id": ["NonTopD"]},
            {"x": 4},
            run_id=run_d,
            metadata={"langfuse_user_id": "user-D"},
        )
        tok_mid = otel_context.attach(otel_context.set_value("mid-key", "mid-val"))
        try:
            handler.on_chain_start({"id": ["NonTopE"]}, {"x": 5}, run_id=run_e)
            assert otel_context.get_value("mid-key") == "mid-val"
            handler.on_chain_end({"ok": True}, run_id=run_d)
            handler.on_chain_end({"ok": True}, run_id=run_e)
            assert otel_context.get_value("mid-key") == "mid-val"
            assert not otel_trace.get_current_span().get_span_context().is_valid
        finally:
            otel_context.detach(tok_mid)

        handler.on_chain_start({"id": ["NonTopF"]}, {"x": 6}, run_id=run_f)
        handler.on_chain_end({"ok": True}, run_id=run_f)
        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    span_a = get_span("StackedA")
    span_b = get_span("StackedB")
    span_c = get_span("StackedC")
    assert span_a.parent is None
    assert span_b.parent is None
    assert span_c.parent is None
    assert len({s.context.trace_id for s in (span_a, span_b, span_c)}) == 3
    assert LangfuseOtelSpanAttributes.TRACE_USER_ID not in span_b.attributes
    assert LangfuseOtelSpanAttributes.TRACE_USER_ID not in span_c.attributes

    span_d = get_span("NonTopD")
    span_e = get_span("NonTopE")
    span_f = get_span("NonTopF")
    assert span_d.parent is None
    assert span_e.parent is None
    assert span_f.parent is None
    assert len({s.context.trace_id for s in (span_d, span_e, span_f)}) == 3
    assert LangfuseOtelSpanAttributes.TRACE_USER_ID not in span_e.attributes
    assert LangfuseOtelSpanAttributes.TRACE_USER_ID not in span_f.attributes


def test_disabled_tracing_stale_entry_does_not_leak_into_fresh_contexts(
    langfuse_memory_client, get_span
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        disabled_handler = CallbackHandler()
        real_handler = CallbackHandler()
        with patch.object(
            disabled_handler._langfuse_client, "_otel_tracer", otel_trace.NoOpTracer()
        ):
            # Case 1: stale disabled entry under outer-private must not leak into
            # fresh empty contexts on subsequent calls.
            with callback_handler_module.propagate_attributes(user_id="outer-private"):
                run_a = uuid4()
                disabled_handler.on_chain_start(
                    {"id": ["DisabledA"]}, {"x": 1}, run_id=run_a
                )
                assert not (
                    disabled_handler._runs[run_a]._otel_span.get_span_context().is_valid
                )
                ext_tok = otel_context.attach(otel_context.set_value("ext-flag", True))
                try:
                    disabled_handler.on_chain_end({"ok": True}, run_id=run_a)
                finally:
                    otel_context.detach(ext_tok)

            for idx in range(2):
                fresh_tok = otel_context.attach(otel_context.Context())
                try:
                    run_next = uuid4()
                    disabled_handler.on_chain_start(
                        {"id": [f"DisabledNext{idx}"]}, {"x": idx}, run_id=run_next
                    )
                    assert (
                        otel_context.get_value(_get_propagated_context_key("user_id"))
                        is None
                    )
                    disabled_handler.on_chain_end({"ok": True}, run_id=run_next)
                    assert (
                        otel_context.get_value(_get_propagated_context_key("user_id"))
                        is None
                    )
                finally:
                    otel_context.detach(fresh_tok)

            # Case 2: ending a disabled run while an external token stays active
            # must strip user-A while preserving mid-key for subsequent real runs.
            run_disabled = uuid4()
            disabled_handler.on_chain_start(
                {"id": ["DisabledUserA"]},
                {"x": 1},
                run_id=run_disabled,
                metadata={"langfuse_user_id": "user-A"},
            )
            assert not (
                disabled_handler._runs[run_disabled]
                ._otel_span.get_span_context()
                .is_valid
            )
            mid_tok = otel_context.attach(otel_context.set_value("mid-key", "keep"))
            try:
                disabled_handler.on_chain_end({"ok": True}, run_id=run_disabled)
                assert otel_context.get_value("mid-key") == "keep"
                assert (
                    otel_context.get_value(_get_propagated_context_key("user_id"))
                    is None
                )

                # Now run a normal traced callback while mid-key is still active.
                with patch.object(
                    real_handler._langfuse_client,
                    "_otel_tracer",
                    langfuse_memory_client._otel_tracer,
                ):
                    run_real = uuid4()
                    real_handler.on_chain_start(
                        {"id": ["RealAfterDisabled"]}, {"x": 2}, run_id=run_real
                    )
                    assert otel_context.get_value("mid-key") == "keep"
                    real_handler.on_chain_end({"ok": True}, run_id=run_real)
            finally:
                otel_context.detach(mid_tok)
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    real_span = get_span("RealAfterDisabled")
    assert real_span.parent is None
    assert LangfuseOtelSpanAttributes.TRACE_USER_ID not in real_span.attributes


def test_cross_context_end_prunes_stale_entry_in_original_context(
    langfuse_memory_client, get_span
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        run_a = uuid4()
        run_b = uuid4()

        handler.on_chain_start(
            {"id": ["CrossCtxA"]},
            {"x": 1},
            run_id=run_a,
            metadata={"langfuse_user_id": "user-A"},
        )
        copy_context().run(handler.on_chain_end, {"ok": True}, run_id=run_a)

        # In the original context, starting a new top-level run must prune the
        # already-ended entry and not nest under CrossCtxA or inherit user-A.
        handler.on_chain_start({"id": ["CrossCtxB"]}, {"x": 2}, run_id=run_b)
        active_entries = callback_handler_module._ACTIVE_CALLBACK_CONTEXTS.get()
        assert [entry.run_id for entry in active_entries] == [run_b]
        handler.on_chain_end({"ok": True}, run_id=run_b)
        assert not otel_trace.get_current_span().get_span_context().is_valid
        assert callback_handler_module._ACTIVE_CALLBACK_CONTEXTS.get() == ()
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    span_a = get_span("CrossCtxA")
    span_b = get_span("CrossCtxB")
    assert span_a.parent is None
    assert span_b.parent is None
    assert span_a.context.trace_id != span_b.context.trace_id
    assert LangfuseOtelSpanAttributes.TRACE_USER_ID not in span_b.attributes


def test_outer_span_batch_with_per_item_metadata_avoids_mixed_outer_attributes(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        chain = RunnablePassthrough(name="step-1") | RunnablePassthrough(name="step-2")

        with langfuse_memory_client.start_as_current_observation(
            name="outer-batch-host"
        ):
            chain.batch(
                ["a", "b"],
                config=[
                    {
                        "callbacks": [handler],
                        "run_name": "outer-item-1",
                        "metadata": {
                            "langfuse_user_id": "user-1",
                            "langfuse_session_id": "session-1",
                            "langfuse_tags": ["tag-1"],
                        },
                    },
                    {
                        "callbacks": [handler],
                        "run_name": "outer-item-2",
                        "metadata": {
                            "langfuse_user_id": "user-2",
                            "langfuse_tags": ["tag-2"],
                        },
                    },
                ],
            )

        with langfuse_memory_client.start_as_current_observation(
            name="outer-single-host"
        ):
            chain.invoke(
                "single",
                config={
                    "callbacks": [handler],
                    "run_name": "outer-single-item",
                    "metadata": {"langfuse_user_id": "single-user"},
                },
            )
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    outer_span = get_span("outer-batch-host")
    outer_single_span = get_span("outer-single-host")
    outer_single_item = get_span("outer-single-item")
    item_1 = get_span("outer-item-1")
    item_2 = get_span("outer-item-2")

    _assert_parent_child(outer_single_span, outer_single_item)
    assert (
        outer_single_span.attributes.get(LangfuseOtelSpanAttributes.TRACE_USER_ID)
        == "single-user"
    )
    assert (
        outer_single_item.attributes.get(LangfuseOtelSpanAttributes.TRACE_USER_ID)
        == "single-user"
    )

    _assert_parent_child(outer_span, item_1)
    _assert_parent_child(outer_span, item_2)
    # Outer span must not receive a mixed user-2 / session-1 combination.
    assert (
        outer_span.attributes.get(LangfuseOtelSpanAttributes.TRACE_USER_ID) == "user-1"
    )
    assert (
        outer_span.attributes.get(LangfuseOtelSpanAttributes.TRACE_SESSION_ID)
        == "session-1"
    )
    assert list(outer_span.attributes[LangfuseOtelSpanAttributes.TRACE_TAGS]) == [
        "tag-1"
    ]

    step_1_by_parent = {span.parent.span_id: span for span in find_spans("step-1")}
    for span in (item_1, step_1_by_parent[item_1.context.span_id]):
        assert span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-1"
        assert (
            span.attributes[LangfuseOtelSpanAttributes.TRACE_SESSION_ID] == "session-1"
        )
        assert list(span.attributes[LangfuseOtelSpanAttributes.TRACE_TAGS]) == ["tag-1"]

    for span in (item_2, step_1_by_parent[item_2.context.span_id]):
        assert span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-2"
        assert LangfuseOtelSpanAttributes.TRACE_SESSION_ID not in span.attributes
        assert list(span.attributes[LangfuseOtelSpanAttributes.TRACE_TAGS]) == ["tag-2"]


@pytest.mark.asyncio
async def test_runnable_sequence_abatch_creates_sibling_traces(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        chain = RunnablePassthrough(name="async-step-1") | RunnablePassthrough(
            name="async-step-2"
        )

        results = await chain.abatch(
            ["a", "b"],
            config=[
                {
                    "callbacks": [handler],
                    "run_name": "async-item-1",
                    "metadata": {"langfuse_user_id": "async-user-1"},
                },
                {
                    "callbacks": [handler],
                    "run_name": "async-item-2",
                    "metadata": {"langfuse_user_id": "async-user-2"},
                },
            ],
        )
        assert results == ["a", "b"]
        assert not otel_trace.get_current_span().get_span_context().is_valid
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    item_1 = get_span("async-item-1")
    item_2 = get_span("async-item-2")
    assert item_1.parent is None
    assert item_2.parent is None
    assert item_1.context.trace_id != item_2.context.trace_id
    assert item_1.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "async-user-1"
    assert item_2.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "async-user-2"
    step_1_by_parent = {
        span.parent.span_id: span for span in find_spans("async-step-1")
    }
    assert (
        step_1_by_parent[item_1.context.span_id].attributes[
            LangfuseOtelSpanAttributes.TRACE_USER_ID
        ]
        == "async-user-1"
    )
    assert (
        step_1_by_parent[item_2.context.span_id].attributes[
            LangfuseOtelSpanAttributes.TRACE_USER_ID
        ]
        == "async-user-2"
    )


@pytest.mark.asyncio
async def test_outer_span_abatch_with_per_item_metadata_avoids_mixed_outer_attributes(
    langfuse_memory_client, get_span, find_spans
):
    context_token = otel_context.attach(otel_context.Context())
    try:
        handler = CallbackHandler()
        chain = RunnablePassthrough(name="abatch-step-1") | RunnablePassthrough(
            name="abatch-step-2"
        )

        with langfuse_memory_client.start_as_current_observation(
            name="outer-abatch-host"
        ):
            await chain.abatch(
                ["a", "b"],
                config=[
                    {
                        "callbacks": [handler],
                        "run_name": "outer-abatch-item-1",
                        "metadata": {
                            "langfuse_user_id": "user-A",
                            "langfuse_session_id": "session-A",
                            "onlyA": "1",
                        },
                    },
                    {
                        "callbacks": [handler],
                        "run_name": "outer-abatch-item-2",
                        "metadata": {
                            "langfuse_user_id": "user-B",
                            "onlyB": "2",
                        },
                    },
                ],
            )
    finally:
        otel_context.detach(context_token)

    langfuse_memory_client.flush()
    outer_span = get_span("outer-abatch-host")
    item_1 = get_span("outer-abatch-item-1")
    item_2 = get_span("outer-abatch-item-2")

    _assert_parent_child(outer_span, item_1)
    _assert_parent_child(outer_span, item_2)

    # Outer span must reflect at most one concurrent item, never a mixed pair.
    outer_user = outer_span.attributes.get(LangfuseOtelSpanAttributes.TRACE_USER_ID)
    if outer_user == "user-A":
        assert (
            outer_span.attributes.get(LangfuseOtelSpanAttributes.TRACE_SESSION_ID)
            == "session-A"
        )
        assert (
            outer_span.attributes.get(
                f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyA"
            )
            == '"1"'
        )
        assert (
            f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyB"
            not in outer_span.attributes
        )
    else:
        assert outer_user == "user-B"
        assert LangfuseOtelSpanAttributes.TRACE_SESSION_ID not in outer_span.attributes
        assert (
            outer_span.attributes.get(
                f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyB"
            )
            == '"2"'
        )
        assert (
            f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyA"
            not in outer_span.attributes
        )

    step_1_by_parent = {
        span.parent.span_id: span for span in find_spans("abatch-step-1")
    }
    for span in (item_1, step_1_by_parent[item_1.context.span_id]):
        assert span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-A"
        assert (
            span.attributes[LangfuseOtelSpanAttributes.TRACE_SESSION_ID] == "session-A"
        )
        assert (
            span.attributes[f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyA"]
            == '"1"'
        )
        assert (
            f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyB" not in span.attributes
        )

    for span in (item_2, step_1_by_parent[item_2.context.span_id]):
        assert span.attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "user-B"
        assert LangfuseOtelSpanAttributes.TRACE_SESSION_ID not in span.attributes
        assert (
            span.attributes[f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyB"]
            == '"2"'
        )
        assert (
            f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyA" not in span.attributes
        )

    # Also verify separate CallbackHandler instances per abatch item under one outer span.
    context_token_sep = otel_context.attach(otel_context.Context())
    try:
        chain_sep = RunnablePassthrough(name="abatch-sep-step-1") | RunnablePassthrough(
            name="abatch-sep-step-2"
        )
        with langfuse_memory_client.start_as_current_observation(
            name="outer-abatch-separate-handlers"
        ):
            await chain_sep.abatch(
                ["a", "b"],
                config=[
                    {
                        "callbacks": [CallbackHandler()],
                        "run_name": "outer-abatch-sep-1",
                        "metadata": {
                            "langfuse_user_id": "user-A",
                            "langfuse_session_id": "session-A",
                            "onlyA": "1",
                        },
                    },
                    {
                        "callbacks": [CallbackHandler()],
                        "run_name": "outer-abatch-sep-2",
                        "metadata": {
                            "langfuse_user_id": "user-B",
                            "onlyB": "2",
                        },
                    },
                ],
            )
    finally:
        otel_context.detach(context_token_sep)

    langfuse_memory_client.flush()
    outer_sep = get_span("outer-abatch-separate-handlers")
    sep_user = outer_sep.attributes.get(LangfuseOtelSpanAttributes.TRACE_USER_ID)
    if sep_user == "user-A":
        assert (
            outer_sep.attributes.get(LangfuseOtelSpanAttributes.TRACE_SESSION_ID)
            == "session-A"
        )
        assert (
            f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyB"
            not in outer_sep.attributes
        )
    else:
        assert sep_user == "user-B"
        assert LangfuseOtelSpanAttributes.TRACE_SESSION_ID not in outer_sep.attributes
        assert (
            f"{LangfuseOtelSpanAttributes.TRACE_METADATA}.onlyA"
            not in outer_sep.attributes
        )
