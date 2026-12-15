"""Usage and cost details on span-like observations (langfuse/langfuse#22099)."""

import pytest

from langfuse import observe
from langfuse._client.attributes import LangfuseOtelSpanAttributes
from langfuse._client.constants import (
    ObservationTypeSpanLike,
    get_observation_types_list,
)

USAGE = {"sandbox_seconds": 21}
COST = {"total": 0.42}

USAGE_KEY = LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS
COST_KEY = LangfuseOtelSpanAttributes.OBSERVATION_COST_DETAILS

SPAN_LIKE_TYPES = get_observation_types_list(ObservationTypeSpanLike)


def _assert_usage_and_cost(span, json_attr, as_type):
    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE] == as_type
    assert json_attr(span, USAGE_KEY) == USAGE
    assert json_attr(span, COST_KEY) == COST


@pytest.mark.parametrize("as_type", SPAN_LIKE_TYPES)
def test_update_writes_usage_and_cost(
    langfuse_memory_client, get_span, json_attr, as_type
):
    with langfuse_memory_client.start_as_current_observation(
        name="obs", as_type=as_type
    ) as observation:
        observation.update(usage_details=USAGE, cost_details=COST)

    langfuse_memory_client.flush()

    _assert_usage_and_cost(get_span("obs"), json_attr, as_type)


@pytest.mark.parametrize("as_type", SPAN_LIKE_TYPES)
def test_start_observation_writes_usage_and_cost(
    langfuse_memory_client, get_span, json_attr, as_type
):
    langfuse_memory_client.start_observation(
        name="obs", as_type=as_type, usage_details=USAGE, cost_details=COST
    ).end()

    langfuse_memory_client.flush()

    _assert_usage_and_cost(get_span("obs"), json_attr, as_type)


@pytest.mark.parametrize("as_type", SPAN_LIKE_TYPES)
def test_start_as_current_observation_writes_usage_and_cost(
    langfuse_memory_client, get_span, json_attr, as_type
):
    with langfuse_memory_client.start_as_current_observation(
        name="obs", as_type=as_type, usage_details=USAGE, cost_details=COST
    ):
        pass

    langfuse_memory_client.flush()

    _assert_usage_and_cost(get_span("obs"), json_attr, as_type)


@pytest.mark.parametrize("as_type", ["agent", "tool"])
def test_remote_parent_paths_write_usage_and_cost(
    langfuse_memory_client, get_span, json_attr, as_type
):
    trace_context = {"trace_id": langfuse_memory_client.create_trace_id()}

    langfuse_memory_client.start_observation(
        trace_context=trace_context,
        name="started",
        as_type=as_type,
        usage_details=USAGE,
        cost_details=COST,
    ).end()
    with langfuse_memory_client.start_as_current_observation(
        trace_context=trace_context,
        name="current",
        as_type=as_type,
        usage_details=USAGE,
        cost_details=COST,
    ):
        pass

    langfuse_memory_client.flush()

    _assert_usage_and_cost(get_span("started"), json_attr, as_type)
    _assert_usage_and_cost(get_span("current"), json_attr, as_type)


@pytest.mark.parametrize("as_type", SPAN_LIKE_TYPES)
def test_child_observations_write_usage_and_cost(
    langfuse_memory_client, get_span, json_attr, as_type
):
    with langfuse_memory_client.start_as_current_observation(name="parent") as parent:
        parent.start_observation(
            name="child", as_type=as_type, usage_details=USAGE, cost_details=COST
        ).end()
        with parent.start_as_current_observation(
            name="current-child",
            as_type=as_type,
            usage_details=USAGE,
            cost_details=COST,
        ):
            pass

    langfuse_memory_client.flush()

    _assert_usage_and_cost(get_span("child"), json_attr, as_type)
    _assert_usage_and_cost(get_span("current-child"), json_attr, as_type)


def test_event_paths_write_usage_and_cost(langfuse_memory_client, get_span, json_attr):
    langfuse_memory_client.start_observation(
        name="event", as_type="event", usage_details=USAGE, cost_details=COST
    ).end()
    with langfuse_memory_client.start_as_current_observation(name="parent") as parent:
        parent.start_observation(
            name="started-child-event",
            as_type="event",
            usage_details=USAGE,
            cost_details=COST,
        )
        with parent.start_as_current_observation(
            name="child-event",
            as_type="event",
            usage_details=USAGE,
            cost_details=COST,
        ):
            pass

    langfuse_memory_client.flush()

    _assert_usage_and_cost(get_span("event"), json_attr, "event")
    _assert_usage_and_cost(get_span("started-child-event"), json_attr, "event")
    _assert_usage_and_cost(get_span("child-event"), json_attr, "event")


def test_update_current_span_writes_usage_and_cost_under_observe(
    langfuse_memory_client, get_span, json_attr
):
    @observe(name="paid-tool", as_type="tool")
    def paid_tool():
        langfuse_memory_client.update_current_span(
            usage_details=USAGE, cost_details=COST
        )

    paid_tool()
    langfuse_memory_client.flush()

    _assert_usage_and_cost(get_span("paid-tool"), json_attr, "tool")


def test_metadata_leaves_room_for_later_usage_and_cost(monkeypatch, request, json_attr):
    # The environment must be set before the client fixture is built.
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "production")
    client = request.getfixturevalue("langfuse_memory_client")
    get_span = request.getfixturevalue("get_span")

    with client.start_as_current_observation(
        name="full-tool",
        as_type="tool",
        input="the input",
        version="v1",
        metadata={f"key_{i}": i for i in range(300)},
    ) as tool:
        tool.update(output="done", level="WARNING", status_message="slow")
        tool.update(usage_details=USAGE, cost_details=COST)

    client.flush()

    _assert_usage_and_cost(get_span("full-tool"), json_attr, "tool")


def test_span_without_usage_or_cost_writes_neither(langfuse_memory_client, get_span):
    with langfuse_memory_client.start_as_current_observation(
        name="obs", as_type="tool"
    ) as observation:
        observation.update(output="done")

    langfuse_memory_client.flush()

    span = get_span("obs")
    assert USAGE_KEY not in span.attributes
    assert COST_KEY not in span.attributes


def test_generation_usage_and_cost_are_unchanged(
    langfuse_memory_client, get_span, json_attr
):
    generation_usage = {"input": 10, "output": 5}
    generation_cost = {"input": 0.001, "output": 0.002}

    with langfuse_memory_client.start_as_current_observation(
        name="gen",
        as_type="generation",
        model="gpt-4o",
        usage_details=generation_usage,
    ) as generation:
        generation.update(cost_details=generation_cost)

    langfuse_memory_client.flush()

    span = get_span("gen")
    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE] == "generation"
    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-4o"
    assert json_attr(span, USAGE_KEY) == generation_usage
    assert json_attr(span, COST_KEY) == generation_cost
