"""Spans created inside async LangChain / LangGraph run bodies nest under the run."""

import asyncio
import operator
from typing import Annotated, TypedDict

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from opentelemetry import trace as otel_trace

from langfuse import Langfuse, observe, propagate_attributes
from langfuse._client.attributes import LangfuseOtelSpanAttributes
from langfuse.langchain import CallbackHandler
from langfuse.openai import AsyncOpenAI

langgraph_graph = pytest.importorskip("langgraph.graph")
END, START, StateGraph = (
    langgraph_graph.END,
    langgraph_graph.START,
    langgraph_graph.StateGraph,
)

COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

STREAM_BODY = (
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"gpt-4o-mini",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n'
    'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"gpt-4o-mini",'
    '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)


class State(TypedDict):
    log: Annotated[list, operator.add]


def _openai_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="sk-test",
        base_url="http://fake-openai/v1",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json=COMPLETION)
            )
        ),
    )


@observe(name="helper")
async def helper():
    await asyncio.sleep(0)


@observe(name="helper_sync")
def helper_sync():
    pass


def _single_node_graph(node):
    graph = StateGraph(State)
    graph.add_node("node", node)
    graph.add_edge(START, "node")
    graph.add_edge("node", END)
    return graph.compile()


def _helper_and_openai_graph():
    client = _openai_client()

    async def node(state):
        await helper()
        await client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}]
        )
        return {"log": ["node"]}

    return _single_node_graph(node)


def _trees(langfuse_client, memory_exporter):
    """Return one sorted list of (span name, parent span name) per trace."""
    langfuse_client.flush()
    spans = memory_exporter.get_finished_spans()
    names_by_id = {span.context.span_id: span.name for span in spans}
    trees = {}

    for span in spans:
        parent_name = (
            names_by_id.get(span.parent.span_id, "<missing>") if span.parent else None
        )
        trees.setdefault(span.context.trace_id, []).append((span.name, parent_name))

    return sorted(sorted(tree, key=str) for tree in trees.values())


def _current_span_id():
    span_context = otel_trace.get_current_span().get_span_context()
    return span_context.span_id if span_context.is_valid else None


NODE_TREE = sorted(
    [
        ("LangGraph", None),
        ("OpenAI-generation", "node"),
        ("helper", "node"),
        ("node", "LangGraph"),
    ],
    key=str,
)


@pytest.mark.asyncio
async def test_ainvoke_nests_node_body_spans_under_node(
    langfuse_memory_client, memory_exporter
):
    await _helper_and_openai_graph().ainvoke(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    )

    assert _trees(langfuse_memory_client, memory_exporter) == [NODE_TREE]


@pytest.mark.asyncio
async def test_astream_nests_node_body_spans_under_node(
    langfuse_memory_client, memory_exporter
):
    async for _ in _helper_and_openai_graph().astream(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    ):
        pass

    assert _trees(langfuse_memory_client, memory_exporter) == [NODE_TREE]


@pytest.mark.asyncio
async def test_abatch_keeps_one_trace_per_input(
    langfuse_memory_client, memory_exporter
):
    await _helper_and_openai_graph().abatch(
        [{"log": []}, {"log": []}, {"log": []}],
        config={"callbacks": [CallbackHandler()]},
    )

    assert _trees(langfuse_memory_client, memory_exporter) == [NODE_TREE] * 3


@pytest.mark.asyncio
async def test_parallel_nodes_nest_each_helper_under_its_own_node(
    langfuse_memory_client, memory_exporter
):
    both_started = asyncio.Barrier(2)

    def make_node(name):
        @observe(name=f"helper_{name}")
        async def node_helper():
            await both_started.wait()

        async def node(state):
            await node_helper()
            return {"log": [name]}

        return node

    graph = StateGraph(State)
    for name in ("a", "b"):
        graph.add_node(name, make_node(name))
        graph.add_edge(START, name)
        graph.add_edge(name, END)

    await graph.compile().ainvoke(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    )

    assert _trees(langfuse_memory_client, memory_exporter) == [
        sorted(
            [
                ("LangGraph", None),
                ("a", "LangGraph"),
                ("b", "LangGraph"),
                ("helper_a", "a"),
                ("helper_b", "b"),
            ],
            key=str,
        )
    ]


@pytest.mark.asyncio
async def test_sync_node_run_by_ainvoke_nests_under_node(
    langfuse_memory_client, memory_exporter
):
    def node(state):
        helper_sync()
        return {"log": ["node"]}

    await _single_node_graph(node).ainvoke(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    )

    assert _trees(langfuse_memory_client, memory_exporter) == [
        sorted(
            [("LangGraph", None), ("helper_sync", "node"), ("node", "LangGraph")],
            key=str,
        )
    ]


@pytest.mark.asyncio
async def test_span_opened_in_node_stays_parent_of_its_children(
    langfuse_memory_client, memory_exporter
):
    async def node(state):
        with langfuse_memory_client.start_as_current_observation(name="user-span"):
            await helper()
            langfuse_memory_client.start_observation(name="manual").end()
        return {"log": ["node"]}

    await _single_node_graph(node).ainvoke(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    )

    assert _trees(langfuse_memory_client, memory_exporter) == [
        sorted(
            [
                ("LangGraph", None),
                ("helper", "user-span"),
                ("manual", "user-span"),
                ("node", "LangGraph"),
                ("user-span", "node"),
            ],
            key=str,
        )
    ]


@pytest.mark.asyncio
async def test_ainvoke_wrapped_in_root_span_nests_helper_under_node(
    langfuse_memory_client, memory_exporter
):
    with langfuse_memory_client.start_as_current_observation(name="root") as root:
        await _helper_and_openai_graph().ainvoke(
            {"log": []}, config={"callbacks": [CallbackHandler()]}
        )
        assert _current_span_id() == root._otel_span.get_span_context().span_id

    assert _trees(langfuse_memory_client, memory_exporter) == [
        sorted(
            [
                ("LangGraph", "root"),
                ("OpenAI-generation", "node"),
                ("helper", "node"),
                ("node", "LangGraph"),
                ("root", None),
            ],
            key=str,
        )
    ]


@pytest.mark.asyncio
async def test_lcel_ainvoke_nests_lambda_body_spans_under_lambda(
    langfuse_memory_client, memory_exporter
):
    from langchain_core.runnables import RunnableLambda

    async def body(value):
        await helper()
        return value

    chain = RunnableLambda(body, name="body") | RunnableLambda(lambda value: value)
    await chain.ainvoke(1, config={"callbacks": [CallbackHandler()]})

    assert _trees(langfuse_memory_client, memory_exporter) == [
        sorted(
            [
                ("RunnableSequence", None),
                ("body", "RunnableSequence"),
                ("helper", "body"),
                ("RunnableLambda", "RunnableSequence"),
            ],
            key=str,
        )
    ]


@pytest.mark.asyncio
async def test_node_body_spans_keep_attributes_propagated_by_root_run(
    langfuse_memory_client, memory_exporter, get_span
):
    with propagate_attributes(user_id="outer-user"):
        await _helper_and_openai_graph().ainvoke(
            {"log": []},
            config={
                "callbacks": [CallbackHandler()],
                "metadata": {"langfuse_session_id": "graph-session"},
            },
        )

    assert _trees(langfuse_memory_client, memory_exporter) == [NODE_TREE]
    for span_name in ("LangGraph", "node", "helper", "OpenAI-generation"):
        attributes = get_span(span_name).attributes
        assert (
            attributes[LangfuseOtelSpanAttributes.TRACE_SESSION_ID] == "graph-session"
        ), span_name
        assert attributes[LangfuseOtelSpanAttributes.TRACE_USER_ID] == "outer-user", (
            span_name
        )


def test_sync_invoke_tree_is_unchanged(langfuse_memory_client, memory_exporter):
    def node(state):
        helper_sync()
        return {"log": ["node"]}

    _single_node_graph(node).invoke(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    )

    assert _trees(langfuse_memory_client, memory_exporter) == [
        sorted(
            [("LangGraph", None), ("helper_sync", "node"), ("node", "LangGraph")],
            key=str,
        )
    ]


def _explicit_child_graph(parent_holder):
    def node(state):
        with parent_holder["root"].start_as_current_observation(name="explicit"):
            pass
        return {"log": ["node"]}

    return _single_node_graph(node)


EXPLICIT_CHILD_TREE = sorted(
    [
        ("LangGraph", "root"),
        ("explicit", "root"),
        ("node", "LangGraph"),
        ("root", None),
    ],
    key=str,
)


@pytest.mark.asyncio
async def test_ainvoke_child_of_explicit_span_stays_under_that_span(
    langfuse_memory_client, memory_exporter
):
    parent_holder = {}

    with langfuse_memory_client.start_as_current_observation(name="root") as root:
        parent_holder["root"] = root
        await _explicit_child_graph(parent_holder).ainvoke(
            {"log": []}, config={"callbacks": [CallbackHandler()]}
        )

    assert _trees(langfuse_memory_client, memory_exporter) == [EXPLICIT_CHILD_TREE]


def test_sync_invoke_child_of_explicit_span_stays_under_that_span(
    langfuse_memory_client, memory_exporter
):
    parent_holder = {}

    with langfuse_memory_client.start_as_current_observation(name="root") as root:
        parent_holder["root"] = root
        _explicit_child_graph(parent_holder).invoke(
            {"log": []}, config={"callbacks": [CallbackHandler()]}
        )

    assert _trees(langfuse_memory_client, memory_exporter) == [EXPLICIT_CHILD_TREE]


@pytest.mark.asyncio
async def test_ainvoke_child_of_explicit_span_keeps_root_run_attributes(
    langfuse_memory_client, memory_exporter, get_span
):
    parent_holder = {}

    with langfuse_memory_client.start_as_current_observation(name="root") as root:
        parent_holder["root"] = root
        await _explicit_child_graph(parent_holder).ainvoke(
            {"log": []},
            config={
                "callbacks": [CallbackHandler()],
                "metadata": {"langfuse_session_id": "graph-session"},
            },
        )

    assert _trees(langfuse_memory_client, memory_exporter) == [EXPLICIT_CHILD_TREE]
    attributes = get_span("explicit").attributes
    assert attributes[LangfuseOtelSpanAttributes.TRACE_SESSION_ID] == "graph-session"


def test_sync_invoke_child_of_explicit_span_keeps_root_run_attributes(
    langfuse_memory_client, memory_exporter, get_span
):
    parent_holder = {}

    with langfuse_memory_client.start_as_current_observation(name="root") as root:
        parent_holder["root"] = root
        _explicit_child_graph(parent_holder).invoke(
            {"log": []},
            config={
                "callbacks": [CallbackHandler()],
                "metadata": {"langfuse_session_id": "graph-session"},
            },
        )

    assert _trees(langfuse_memory_client, memory_exporter) == [EXPLICIT_CHILD_TREE]
    attributes = get_span("explicit").attributes
    assert attributes[LangfuseOtelSpanAttributes.TRACE_SESSION_ID] == "graph-session"


# Non-regression: the run spans must never leak into the caller's context.


@pytest.mark.asyncio
async def test_ainvoke_leaves_no_current_span_in_caller(
    langfuse_memory_client, memory_exporter
):
    await _helper_and_openai_graph().ainvoke(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    )

    assert _current_span_id() is None


@pytest.mark.asyncio
async def test_astream_leaves_no_current_span_in_consumer(
    langfuse_memory_client, memory_exporter
):
    seen = []
    async for _ in _helper_and_openai_graph().astream(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    ):
        seen.append(_current_span_id())

    assert seen == [None]
    assert _current_span_id() is None


@pytest.mark.asyncio
async def test_observe_after_interrupted_astream_starts_its_own_trace(
    langfuse_memory_client, memory_exporter
):
    async def first(state):
        return {"log": ["first"]}

    async def second(state):
        return {"log": ["second"]}

    graph = StateGraph(State)
    graph.add_node("first", first)
    graph.add_node("second", second)
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)

    stream = graph.compile().astream(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    )
    async for _ in stream:
        break
    await stream.aclose()

    @observe(name="later")
    async def later():
        pass

    await later()

    trees = _trees(langfuse_memory_client, memory_exporter)
    assert [("later", None)] in trees
    assert all(("later", None) not in tree or len(tree) == 1 for tree in trees)


@pytest.mark.asyncio
async def test_sequential_ainvokes_produce_separate_traces(
    langfuse_memory_client, memory_exporter
):
    graph = _helper_and_openai_graph()

    await graph.ainvoke({"log": []}, config={"callbacks": [CallbackHandler()]})
    await graph.ainvoke({"log": []}, config={"callbacks": [CallbackHandler()]})

    assert _trees(langfuse_memory_client, memory_exporter) == [NODE_TREE] * 2


@pytest.mark.asyncio
async def test_span_after_chat_model_call_nests_under_node(
    langfuse_memory_client, memory_exporter
):
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        api_key="sk-test",
        base_url="http://fake-openai/v1",
        http_async_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    text=STREAM_BODY,
                    headers={"content-type": "text/event-stream"},
                )
            )
        ),
        streaming=True,
    )

    @observe(name="before")
    async def before():
        pass

    @observe(name="after")
    async def after():
        pass

    async def node(state):
        await before()
        await llm.ainvoke("x")
        await after()
        return {"log": ["node"]}

    async for _ in _single_node_graph(node).astream(
        {"log": []},
        config={"callbacks": [CallbackHandler()]},
        stream_mode="messages",
    ):
        pass

    assert _trees(langfuse_memory_client, memory_exporter) == [
        sorted(
            [
                ("ChatOpenAI", "node"),
                ("LangGraph", None),
                # langfuse.openai patches the client ChatOpenAI uses internally.
                ("OpenAI-generation", "node"),
                ("after", "node"),
                ("before", "node"),
                ("node", "LangGraph"),
            ],
            key=str,
        )
    ]


@pytest.mark.asyncio
async def test_node_body_span_of_other_project_stays_in_its_project(
    langfuse_memory_client, memory_exporter
):
    other_client = Langfuse(
        public_key="other-public-key",
        secret_key="other-secret-key",
        base_url="http://test-host",
        tracer_provider=langfuse_memory_client._resources.tracer_provider,
    )

    async def node(state):
        other_client.start_observation(name="other").end()
        return {"log": ["node"]}

    await _single_node_graph(node).ainvoke(
        {"log": []},
        config={
            "callbacks": [
                CallbackHandler(public_key="test-public-key"),
                CallbackHandler(public_key="other-public-key"),
            ]
        },
    )
    langfuse_memory_client.flush()
    other_client.flush()

    spans = memory_exporter.get_finished_spans()
    spans_by_id = {span.context.span_id: span for span in spans}
    other = next(span for span in spans if span.name == "other")
    parent = spans_by_id[other.parent.span_id]

    assert parent.name == "node"
    assert parent.instrumentation_scope.attributes["public_key"] == "other-public-key"


@pytest.mark.asyncio
async def test_current_ids_in_node_body_point_to_node(
    langfuse_memory_client, memory_exporter
):
    seen = {}

    async def node(state):
        seen["trace_id"] = langfuse_memory_client.get_current_trace_id()
        seen["observation_id"] = langfuse_memory_client.get_current_observation_id()
        return {"log": ["node"]}

    await _single_node_graph(node).ainvoke(
        {"log": []}, config={"callbacks": [CallbackHandler()]}
    )
    langfuse_memory_client.flush()

    node_span = next(
        span for span in memory_exporter.get_finished_spans() if span.name == "node"
    )
    assert seen == {
        "trace_id": format(node_span.context.trace_id, "032x"),
        "observation_id": format(node_span.context.span_id, "016x"),
    }


class _ForeignHandlerReturningNonContext(BaseCallbackHandler):
    def _get_run_body_context(self, *args):
        return "not-a-context"


class _ForeignHandlerRaising(BaseCallbackHandler):
    def _get_run_body_context(self, *args):
        raise RuntimeError("foreign handler")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "foreign_handler_type",
    [_ForeignHandlerReturningNonContext, _ForeignHandlerRaising],
)
async def test_foreign_handler_with_same_method_name_is_skipped(
    langfuse_memory_client, memory_exporter, foreign_handler_type
):
    async def node(state):
        await helper()
        return {"log": ["node"]}

    await _single_node_graph(node).ainvoke(
        {"log": []},
        config={"callbacks": [foreign_handler_type(), CallbackHandler()]},
    )

    assert _trees(langfuse_memory_client, memory_exporter) == [
        sorted(
            [("LangGraph", None), ("helper", "node"), ("node", "LangGraph")],
            key=str,
        )
    ]
