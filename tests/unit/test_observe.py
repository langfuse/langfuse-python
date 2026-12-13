import asyncio
import contextvars
import gc
import json
import types
from typing import Any, AsyncGenerator, Generator, cast

import pytest

from langfuse import observe
from langfuse._client.attributes import LangfuseOtelSpanAttributes
from langfuse._client.observe import (
    _ContextBoundAwaitable,
    _ContextPreservedAsyncGeneratorWrapper,
    _ContextPreservedSyncGeneratorWrapper,
)


class SpanRecorder:
    def __init__(self) -> None:
        self.ended = 0
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> "SpanRecorder":
        self.updates.append(kwargs)
        return self

    def end(self) -> "SpanRecorder":
        self.ended += 1
        return self


def _finished_spans_by_name(memory_exporter: Any, name: str) -> list[Any]:
    return [span for span in memory_exporter.get_finished_spans() if span.name == name]


@pytest.mark.asyncio
async def test_capture_output_false_preserves_type_when_current_span_is_updated(
    langfuse_memory_client: Any, memory_exporter: Any
) -> None:
    @observe(name="guardrail_check", as_type="guardrail", capture_output=False)
    async def guardrail_check() -> bool:
        langfuse_memory_client.update_current_span(output={"verdict": "manually set"})
        return True

    assert await guardrail_check() is True

    langfuse_memory_client.flush()

    guardrail_span = _finished_spans_by_name(memory_exporter, "guardrail_check")[0]
    attributes = guardrail_span.attributes

    assert attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE] == "guardrail"
    assert json.loads(attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]) == {
        "verdict": "manually set"
    }


def test_sync_generator_preserves_context_without_output_capture(
    langfuse_memory_client: Any, memory_exporter: Any
) -> None:
    @observe(name="child_step")
    def child_step(index: int) -> str:
        return f"item_{index}"

    @observe(name="root", capture_output=False)
    def root() -> Generator[str, None, None]:
        def body() -> Generator[str, None, None]:
            for index in range(2):
                yield child_step(index)

        return body()

    generator = root()

    assert memory_exporter.get_finished_spans() == []

    assert list(generator) == ["item_0", "item_1"]
    assert cast(Any, generator).items == []

    langfuse_memory_client.flush()

    root_span = _finished_spans_by_name(memory_exporter, "root")[0]
    child_spans = _finished_spans_by_name(memory_exporter, "child_step")

    assert len(child_spans) == 2
    assert all(child.parent is not None for child in child_spans)
    assert all(
        child.parent.span_id == root_span.context.span_id for child in child_spans
    )
    assert all(
        child.context.trace_id == root_span.context.trace_id for child in child_spans
    )
    assert LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT not in root_span.attributes


@pytest.mark.asyncio
async def test_streaming_response_preserves_context_without_output_capture(
    langfuse_memory_client: Any, memory_exporter: Any
) -> None:
    class StreamingResponse:
        def __init__(self, body_iterator: AsyncGenerator[str, None]) -> None:
            self.body_iterator = body_iterator

    @observe(name="stream_step")
    async def stream_step(index: int) -> str:
        return f"chunk_{index}"

    async def body() -> AsyncGenerator[str, None]:
        for index in range(2):
            yield await stream_step(index)

    @observe(name="endpoint", capture_output=False)
    async def endpoint() -> StreamingResponse:
        return StreamingResponse(body())

    response = await endpoint()

    assert memory_exporter.get_finished_spans() == []

    assert [item async for item in response.body_iterator] == ["chunk_0", "chunk_1"]
    assert cast(Any, response.body_iterator).items == []

    langfuse_memory_client.flush()

    endpoint_span = _finished_spans_by_name(memory_exporter, "endpoint")[0]
    step_spans = _finished_spans_by_name(memory_exporter, "stream_step")

    assert len(step_spans) == 2
    assert all(step.parent is not None for step in step_spans)
    assert all(
        step.parent.span_id == endpoint_span.context.span_id for step in step_spans
    )
    assert all(
        step.context.trace_id == endpoint_span.context.trace_id for step in step_spans
    )
    assert LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT not in endpoint_span.attributes


def test_sync_generator_wrapper_close_ends_span_without_exhaustion() -> None:
    def generator() -> Generator[str, None, None]:
        yield "item_0"
        yield "item_1"

    span = SpanRecorder()
    wrapper = _ContextPreservedSyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )

    assert next(wrapper) == "item_0"

    wrapper.close()
    wrapper.close()

    assert span.ended == 1
    assert span.updates == []


def test_sync_generator_wrapper_close_preserves_context() -> None:
    marker = contextvars.ContextVar("marker", default="ambient")
    seen: list[str] = []

    def generator() -> Generator[str, None, None]:
        try:
            yield "item_0"
            yield "item_1"
        finally:
            seen.append(marker.get())

    span = SpanRecorder()
    context = contextvars.copy_context()
    context.run(marker.set, "preserved")
    wrapper = _ContextPreservedSyncGeneratorWrapper(
        generator(),
        context,
        cast(Any, span),
        False,
        None,
    )

    assert next(wrapper) == "item_0"
    marker.set("ambient-now")

    wrapper.close()

    assert seen == ["preserved"]
    assert span.ended == 1


def test_sync_generator_wrapper_del_ends_span_when_abandoned() -> None:
    def generator() -> Generator[str, None, None]:
        yield "item_0"
        yield "item_1"

    span = SpanRecorder()
    wrapper = _ContextPreservedSyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )

    assert next(wrapper) == "item_0"

    del wrapper
    gc.collect()

    assert span.ended == 1
    assert span.updates == []


@pytest.mark.asyncio
async def test_async_generator_wrapper_aclose_ends_span_without_exhaustion() -> None:
    async def generator() -> AsyncGenerator[str, None]:
        yield "item_0"
        yield "item_1"

    span = SpanRecorder()
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )

    assert await wrapper.__anext__() == "item_0"

    await wrapper.aclose()
    await wrapper.close()

    assert span.ended == 1
    assert span.updates == []


@pytest.mark.asyncio
async def test_async_generator_wrapper_aclose_preserves_context() -> None:
    marker = contextvars.ContextVar("marker", default="ambient")
    seen: list[str] = []

    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
            yield "item_1"
        finally:
            seen.append(marker.get())

    span = SpanRecorder()
    context = contextvars.copy_context()
    context.run(marker.set, "preserved")
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        context,
        cast(Any, span),
        False,
        None,
    )

    assert await wrapper.__anext__() == "item_0"
    marker.set("ambient-now")

    await wrapper.aclose()

    assert seen == ["preserved"]
    assert span.ended == 1


def test_sync_generator_wrapper_close_closes_generator_after_span_ended() -> None:
    marker = contextvars.ContextVar("marker", default="ambient")
    seen: list[str] = []

    def generator() -> Generator[str, None, None]:
        try:
            yield "item_0"
            yield "item_1"
        finally:
            seen.append(marker.get())

    span = SpanRecorder()
    context = contextvars.copy_context()
    context.run(marker.set, "preserved")
    wrapper = _ContextPreservedSyncGeneratorWrapper(
        generator(),
        context,
        cast(Any, span),
        False,
        None,
    )

    assert next(wrapper) == "item_0"

    # An error from __next__ that never resumed the generator ends the span.
    with pytest.raises(RuntimeError):
        context.run(lambda: next(wrapper))

    assert span.ended == 1
    assert seen == []

    marker.set("ambient-now")
    wrapper.close()

    assert seen == ["preserved"]
    assert span.ended == 1


@pytest.mark.asyncio
async def test_async_generator_wrapper_aclose_closes_generator_after_span_ended() -> (
    None
):
    marker = contextvars.ContextVar("marker", default="ambient")
    seen: list[str] = []

    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
            yield "item_1"
        finally:
            seen.append(marker.get())

    span = SpanRecorder()
    context = contextvars.copy_context()
    context.run(marker.set, "preserved")
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        context,
        cast(Any, span),
        False,
        None,
    )

    assert await wrapper.__anext__() == "item_0"

    # Span ends while the generator is still suspended.
    wrapper._finalize_with_error(RuntimeError("ended early"))
    assert span.ended == 1
    assert seen == []

    marker.set("ambient-now")
    await wrapper.aclose()

    assert seen == ["preserved"]
    assert span.ended == 1


@pytest.mark.asyncio
async def test_async_generator_wrapper_cancel_runs_cleanup_before_span_end() -> None:
    marker = contextvars.ContextVar("marker", default="ambient")
    seen: list[str] = []
    cleanup_span_states: list[int] = []
    started = asyncio.Event()

    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
            started.set()
            await asyncio.sleep(5)
            yield "item_1"
        finally:
            seen.append(marker.get())
            cleanup_span_states.append(span.ended)
            span.update(cleanup=True)

    span = SpanRecorder()
    context = contextvars.copy_context()
    context.run(marker.set, "preserved")
    raw = generator()
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        raw,
        context,
        cast(Any, span),
        False,
        None,
    )

    async def consume() -> None:
        async for _ in wrapper:
            pass

    marker.set("ambient-now")
    consumer = asyncio.create_task(consume())
    await started.wait()
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert raw.ag_frame is None  # closed by the cancellation
    assert seen == ["preserved"]
    assert cleanup_span_states == [0]
    assert span.ended == 1
    assert span.updates == [
        {"cleanup": True},
        {"level": "ERROR", "status_message": "CancelledError"},
    ]


@pytest.mark.asyncio
async def test_async_generator_wrapper_aclose_propagates_cleanup_type_error() -> None:
    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
        finally:
            raise TypeError("cleanup failed")

    span = SpanRecorder()
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )

    assert await wrapper.__anext__() == "item_0"

    with pytest.raises(TypeError, match="cleanup failed"):
        await wrapper.aclose()

    assert span.ended == 1
    assert span.updates[-1] == {"level": "ERROR", "status_message": "cleanup failed"}


@pytest.mark.asyncio
async def test_async_generator_wrapper_del_ends_span_when_abandoned() -> None:
    async def generator() -> AsyncGenerator[str, None]:
        yield "item_0"
        yield "item_1"

    span = SpanRecorder()
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )

    assert await wrapper.__anext__() == "item_0"

    del wrapper
    gc.collect()
    await asyncio.sleep(0)

    assert span.ended == 1
    assert span.updates == []


@pytest.mark.asyncio
async def test_observe_treats_legacy_marked_coroutine_function_as_async(
    langfuse_memory_client: Any, memory_exporter: Any
) -> None:
    async def work() -> str:
        await asyncio.sleep(0)
        return "done"

    def marked() -> Any:
        return work()

    # The marker asgiref's markcoroutinefunction sets on Python < 3.12.
    cast(Any, marked)._is_coroutine = asyncio.coroutines._is_coroutine  # type: ignore[attr-defined]

    observed = observe(name="marked")(marked)

    assert await observed() == "done"

    langfuse_memory_client.flush()

    span = _finished_spans_by_name(memory_exporter, "marked")[0]
    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "done"


@pytest.mark.asyncio
async def test_async_generator_wrapper_runs_in_consumer_task() -> None:
    consumer_task = asyncio.current_task()
    seen_tasks: list[Any] = []

    async def generator() -> AsyncGenerator[str, None]:
        try:
            seen_tasks.append(asyncio.current_task())
            yield "item_0"
            seen_tasks.append(asyncio.current_task())
            yield "item_1"
        finally:
            seen_tasks.append(asyncio.current_task())

    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, SpanRecorder()),
        False,
        None,
    )

    assert await wrapper.__anext__() == "item_0"
    assert await wrapper.__anext__() == "item_1"
    await wrapper.aclose()

    assert seen_tasks == [consumer_task] * 3


@pytest.mark.asyncio
async def test_async_generator_wrapper_preserves_context_across_yields() -> None:
    marker = contextvars.ContextVar("marker", default="ambient")
    seen: list[str] = []

    async def generator() -> AsyncGenerator[str, None]:
        seen.append(marker.get())
        marker.set("set-inside-generator")
        yield "item_0"
        await asyncio.sleep(0)
        seen.append(marker.get())
        yield "item_1"

    context = contextvars.copy_context()
    context.run(marker.set, "preserved")
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        context,
        cast(Any, SpanRecorder()),
        False,
        None,
    )

    assert [item async for item in wrapper] == ["item_0", "item_1"]
    # Context changes made inside the generator persist across yields
    # but do not leak into the consumer's context.
    assert seen == ["preserved", "set-inside-generator"]
    assert marker.get() == "ambient"


@pytest.mark.asyncio
async def test_observe_async_generator_respects_asyncio_timeout(
    langfuse_memory_client: Any, memory_exporter: Any
) -> None:
    @observe(name="timed_stream")
    async def timed_stream() -> AsyncGenerator[int, None]:
        async with asyncio.timeout(0.05):
            yield 1
            await asyncio.sleep(5)
            yield 2

    items: list[int] = []
    with pytest.raises(TimeoutError):
        async for item in timed_stream():
            items.append(item)

    assert items == [1]

    langfuse_memory_client.flush()
    spans = _finished_spans_by_name(memory_exporter, "timed_stream")
    assert len(spans) == 1
    assert spans[0].attributes[LangfuseOtelSpanAttributes.OBSERVATION_LEVEL] == (
        "ERROR"
    )


@pytest.mark.asyncio
async def test_observe_async_generator_supports_anyio_cancel_scope(
    langfuse_memory_client: Any,
) -> None:
    anyio = pytest.importorskip("anyio")

    @observe(name="scoped_stream")
    async def scoped_stream() -> AsyncGenerator[int, None]:
        with anyio.CancelScope():
            yield 1
            await asyncio.sleep(0)
            yield 2

    assert [item async for item in scoped_stream()] == [1, 2]


def test_async_generator_wrapper_works_under_trio() -> None:
    trio = pytest.importorskip("trio")
    marker = contextvars.ContextVar("marker", default="ambient")

    async def generator() -> AsyncGenerator[str, None]:
        yield marker.get()
        await trio.sleep(0)
        yield marker.get()

    context = contextvars.copy_context()
    context.run(marker.set, "preserved")

    async def consume() -> list[str]:
        wrapper = _ContextPreservedAsyncGeneratorWrapper(
            generator(), context, cast(Any, SpanRecorder()), False, None
        )
        return [item async for item in wrapper]

    assert trio.run(consume) == ["preserved", "preserved"]


@types.coroutine
def _suspend() -> Generator[None, None, None]:
    yield


def test_context_bound_awaitable_close_closes_inner_in_context() -> None:
    marker = contextvars.ContextVar("marker", default="ambient")
    seen: list[str] = []

    async def inner() -> None:
        try:
            await _suspend()
        finally:
            seen.append(marker.get())

    context = contextvars.copy_context()
    context.run(marker.set, "preserved")

    async def outer() -> None:
        await _ContextBoundAwaitable(inner(), context)

    coroutine = outer()
    coroutine.send(None)
    # Closing the outer coroutine mid-await must close the inner one too,
    # running its cleanup in the preserved context.
    coroutine.close()

    assert seen == ["preserved"]
