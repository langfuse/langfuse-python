import asyncio
import contextvars
import gc
import inspect
import json
import logging
from contextlib import asynccontextmanager, contextmanager
from tempfile import TemporaryFile
from typing import Any, AsyncGenerator, BinaryIO, Generator, cast

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import StatusCode, get_current_span

from langfuse import Langfuse, observe
from langfuse._client.attributes import LangfuseOtelSpanAttributes
from langfuse._client.observe import (
    _ContextPreservedAsyncGeneratorWrapper,
    _ContextPreservedSyncGeneratorWrapper,
)
from tests.conftest import InMemorySpanExporter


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


@pytest.fixture
def native_memory_client(
    monkeypatch: pytest.MonkeyPatch, memory_exporter: InMemorySpanExporter
) -> Generator[Langfuse, None, None]:
    monkeypatch.setenv(name="LANGFUSE_PUBLIC_KEY", value="test-generator-protocol")
    client = Langfuse(
        public_key="test-generator-protocol",
        secret_key="test-secret-key",
        base_url="http://127.0.0.1:9",
        tracer_provider=TracerProvider(),
        span_exporter=memory_exporter,
        tracing_enabled=True,
        sample_rate=1.0,
    )
    try:
        yield client
    finally:
        client.shutdown()


@pytest.mark.parametrize("suppress", [False, True])
@pytest.mark.parametrize(
    "error_type", [ValueError, BaseException, KeyboardInterrupt, SystemExit]
)
def test_observed_context_manager_preserves_exception_handling(
    native_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
    suppress: bool,
    error_type: type[BaseException],
) -> None:
    opened_file: BinaryIO | None = None
    caught_error: BaseException | None = None
    application_error = error_type("application failed")

    @contextmanager
    @observe(capture_output=False)
    def resource() -> Generator[BinaryIO, None, None]:
        with TemporaryFile() as handle:
            try:
                yield handle
            except error_type:
                if not suppress:
                    raise

    manager = resource()
    try:
        try:
            with manager as handle:
                opened_file = handle
                raise application_error
        except BaseException as error:
            caught_error = error

        assert opened_file is not None
        native_memory_client.flush()
        spans = memory_exporter.get_finished_spans()
        logging.getLogger(__name__).info(
            "sync suppress=%s error=%r resource_closed=%s finished_spans=%s",
            suppress,
            caught_error,
            opened_file.closed,
            len(spans),
        )
        if suppress:
            assert caught_error is None
        else:
            assert caught_error is application_error
        assert opened_file.closed
        assert len(spans) == 1
        assert spans[0].status.status_code == (
            StatusCode.UNSET if suppress else StatusCode.ERROR
        )
    finally:
        manager.gen.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("suppress", [False, True])
@pytest.mark.parametrize(
    "error_type", [ValueError, BaseException, KeyboardInterrupt, SystemExit]
)
async def test_observed_async_context_manager_preserves_exception_handling(
    native_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
    suppress: bool,
    error_type: type[BaseException],
) -> None:
    opened_file: BinaryIO | None = None
    caught_error: BaseException | None = None
    application_error = error_type("application failed")

    @asynccontextmanager
    @observe(capture_output=False)
    async def resource() -> AsyncGenerator[BinaryIO, None]:
        with TemporaryFile() as handle:
            try:
                yield handle
            except error_type:
                if not suppress:
                    raise

    manager = resource()
    try:
        try:
            async with manager as handle:
                opened_file = handle
                raise application_error
        except BaseException as error:
            caught_error = error

        assert opened_file is not None
        native_memory_client.flush()
        spans = memory_exporter.get_finished_spans()
        logging.getLogger(__name__).info(
            "async suppress=%s error=%r resource_closed=%s finished_spans=%s",
            suppress,
            caught_error,
            opened_file.closed,
            len(spans),
        )
        if suppress:
            assert caught_error is None
        else:
            assert caught_error is application_error
        assert opened_file.closed
        assert len(spans) == 1
        assert spans[0].status.status_code == (
            StatusCode.UNSET if suppress else StatusCode.ERROR
        )
    finally:
        await manager.gen.aclose()


def test_closing_enclosing_generator_ends_observed_context_manager_normally(
    native_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
) -> None:
    opened_file: BinaryIO | None = None

    @contextmanager
    @observe(capture_output=False)
    def resource() -> Generator[BinaryIO, None, None]:
        with TemporaryFile() as handle:
            yield handle

    def outer() -> Generator[int, None, None]:
        nonlocal opened_file
        with resource() as handle:
            opened_file = handle
            yield 1

    generator = outer()
    assert next(generator) == 1
    generator.close()

    assert opened_file is not None
    assert opened_file.closed
    native_memory_client.flush()
    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_closing_enclosing_async_generator_ends_observed_context_manager_normally(
    native_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
) -> None:
    opened_file: BinaryIO | None = None

    @asynccontextmanager
    @observe(capture_output=False)
    async def resource() -> AsyncGenerator[BinaryIO, None]:
        with TemporaryFile() as handle:
            yield handle

    async def outer() -> AsyncGenerator[int, None]:
        nonlocal opened_file
        async with resource() as handle:
            opened_file = handle
            yield 1

    generator = outer()
    assert await generator.__anext__() == 1
    await generator.aclose()

    assert opened_file is not None
    assert opened_file.closed
    native_memory_client.flush()
    spans = memory_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_observed_async_context_manager_closes_when_cancelled_before_athrow(
    native_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
) -> None:
    opened_file: BinaryIO | None = None

    @asynccontextmanager
    @observe(capture_output=False)
    async def resource() -> AsyncGenerator[BinaryIO, None]:
        with TemporaryFile() as handle:
            yield handle

    manager = resource()

    async def use_resource() -> None:
        nonlocal opened_file
        async with manager as handle:
            opened_file = handle
            # Cancel lands before the athrow() task's first step.
            asyncio.get_running_loop().call_soon(consumer.cancel)
            raise ValueError("application failed")

    consumer = asyncio.create_task(use_resource())
    try:
        with pytest.raises(asyncio.CancelledError):
            await consumer

        assert opened_file is not None
        assert opened_file.closed
        native_memory_client.flush()
        spans = memory_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.status_code == StatusCode.ERROR
    finally:
        await manager.gen.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
async def test_observed_async_context_manager_cleanup_exit_reaches_handler_when_cancelled_before_athrow(
    native_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
    error_type: type[BaseException],
) -> None:
    caught_error: BaseException | None = None
    cleanup_error = error_type("cleanup failed")

    @asynccontextmanager
    @observe(capture_output=False)
    async def resource() -> AsyncGenerator[None, None]:
        try:
            yield
        finally:
            raise cleanup_error

    manager = resource()

    async def use_resource() -> None:
        nonlocal caught_error
        try:
            async with manager:
                # Cancel lands before the athrow() task's first step.
                asyncio.get_running_loop().call_soon(consumer.cancel)
                raise ValueError("application failed")
        except error_type as error:
            caught_error = error

    consumer = asyncio.create_task(use_resource())
    try:
        await consumer

        assert caught_error is cleanup_error
        native_memory_client.flush()
        spans = memory_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.status_code == StatusCode.ERROR
    finally:
        await manager.gen.aclose()


@pytest.mark.asyncio
async def test_observed_async_context_manager_second_cancel_escapes_hung_cleanup(
    native_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
) -> None:
    cleanup: list[str] = []
    cleanup_waiting = asyncio.Event()
    release = asyncio.Event()

    @asynccontextmanager
    @observe(capture_output=False)
    async def resource() -> AsyncGenerator[None, None]:
        try:
            yield
        finally:
            cleanup_waiting.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cleanup.append("cancelled")
                raise

    manager = resource()

    async def use_resource() -> None:
        async with manager:
            # Cancel lands before the athrow() task's first step.
            asyncio.get_running_loop().call_soon(consumer.cancel)
            raise ValueError("application failed")

    consumer = asyncio.create_task(use_resource())
    try:
        await cleanup_waiting.wait()
        consumer.cancel()
        done, _ = await asyncio.wait({consumer}, timeout=1)
        release.set()
        await asyncio.wait({consumer})

        assert consumer in done
        assert consumer.cancelled()
        assert cleanup == ["cancelled"]
        native_memory_client.flush()
        spans = memory_exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.status_code == StatusCode.ERROR
    finally:
        await manager.gen.aclose()


def test_observed_generator_send_and_throw_preserve_context_and_output(
    langfuse_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
) -> None:
    observation_ids: list[str | None] = []

    @observe()
    def stream() -> Generator[str, str, None]:
        observation_ids.append(langfuse_memory_client.get_current_observation_id())
        try:
            value = yield "ready"
            observation_ids.append(langfuse_memory_client.get_current_observation_id())
            yield value
        except ValueError:
            observation_ids.append(langfuse_memory_client.get_current_observation_id())
            yield "recovered"

    generator = stream()
    try:
        assert next(generator) == "ready"
        assert generator.send("sent") == "sent"
        assert generator.throw(ValueError("recover")) == "recovered"
        with pytest.raises(StopIteration):
            next(generator)

        langfuse_memory_client.flush()
        spans = memory_exporter.get_finished_spans()
        assert len(spans) == 1
        assert len(observation_ids) == 3
        assert observation_ids[0] is not None
        assert len(set(observation_ids)) == 1
        assert not get_current_span().get_span_context().is_valid
        assert (
            (spans[0].attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT])
            == "readysentrecovered"
        )
    finally:
        generator.close()


@pytest.mark.asyncio
async def test_observed_async_generator_send_and_throw_preserve_context_and_output(
    langfuse_memory_client: Langfuse,
    memory_exporter: InMemorySpanExporter,
) -> None:
    observation_ids: list[str | None] = []

    @observe()
    async def stream() -> AsyncGenerator[str, str]:
        observation_ids.append(langfuse_memory_client.get_current_observation_id())
        try:
            value = yield "ready"
            observation_ids.append(langfuse_memory_client.get_current_observation_id())
            yield value
        except ValueError:
            observation_ids.append(langfuse_memory_client.get_current_observation_id())
            yield "recovered"

    generator = stream()
    try:
        assert await generator.__anext__() == "ready"
        assert await generator.asend("sent") == "sent"
        assert await generator.athrow(ValueError("recover")) == "recovered"
        with pytest.raises(StopAsyncIteration):
            await generator.__anext__()

        langfuse_memory_client.flush()
        spans = memory_exporter.get_finished_spans()
        assert len(spans) == 1
        assert len(observation_ids) == 3
        assert observation_ids[0] is not None
        assert len(set(observation_ids)) == 1
        assert not get_current_span().get_span_context().is_valid
        assert (
            (spans[0].attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT])
            == "readysentrecovered"
        )
    finally:
        await generator.aclose()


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


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_sync_generator_wrapper_close_records_cleanup_exit(
    error_type: type[BaseException],
) -> None:
    cleanup_error = error_type("cleanup failed")

    def generator() -> Generator[str, None, None]:
        try:
            yield "item_0"
        finally:
            raise cleanup_error

    span = SpanRecorder()
    wrapper = _ContextPreservedSyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )

    def outer() -> Generator[str, None, None]:
        yield from wrapper

    enclosing = outer()
    assert next(enclosing) == "item_0"

    # Closing the enclosing generator delegates to wrapper.close().
    with pytest.raises(error_type) as caught:
        enclosing.close()

    assert caught.value is cleanup_error
    assert span.ended == 1
    assert span.updates == [{"level": "ERROR", "status_message": "cleanup failed"}]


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
async def test_async_generator_wrapper_aclose_runs_cleanup_when_cancelled_before_close_starts() -> (
    None
):
    cleanup: list[str] = []

    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
        finally:
            cleanup.append("closed")

    span = SpanRecorder()
    raw = generator()
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        raw,
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )
    assert await wrapper.__anext__() == "item_0"

    closer = asyncio.create_task(wrapper.aclose())
    await asyncio.sleep(0)
    # Cancel lands before the close task's first step.
    closer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closer

    assert raw.ag_frame is None
    assert cleanup == ["closed"]
    assert span.ended == 1


@pytest.mark.asyncio
async def test_async_generator_wrapper_aclose_timeout_escapes_hung_cleanup() -> None:
    cleanup: list[str] = []
    release = asyncio.Event()

    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
        finally:
            try:
                await release.wait()
            except asyncio.CancelledError:
                cleanup.append("cancelled")
                raise

    span = SpanRecorder()
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )
    assert await wrapper.__anext__() == "item_0"

    closer = asyncio.create_task(asyncio.wait_for(wrapper.aclose(), timeout=0.05))
    done, _ = await asyncio.wait({closer}, timeout=1)
    release.set()
    await asyncio.wait({closer})

    assert closer in done
    with pytest.raises(TimeoutError):
        closer.result()
    assert cleanup == ["cancelled"]
    assert span.ended == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_reraises", [True, False])
async def test_async_generator_wrapper_aclose_forwards_cancel_message_to_cleanup(
    cleanup_reraises: bool,
) -> None:
    seen: list[tuple[Any, ...]] = []
    cleanup_waiting = asyncio.Event()
    release = asyncio.Event()

    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
        finally:
            cleanup_waiting.set()
            try:
                await release.wait()
            except asyncio.CancelledError as cancelled:
                seen.append(cancelled.args)
                if cleanup_reraises:
                    raise

    span = SpanRecorder()
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )
    assert await wrapper.__anext__() == "item_0"

    async def close() -> tuple[Any, ...] | None:
        try:
            await wrapper.aclose()
        except asyncio.CancelledError as cancelled:
            return cancelled.args
        return None

    closer = asyncio.create_task(close())
    await cleanup_waiting.wait()
    closer.cancel("shutdown")
    done, _ = await asyncio.wait({closer}, timeout=1)
    release.set()
    await asyncio.wait({closer})

    assert closer in done
    assert seen == [("shutdown",)]
    # As with a native aclose(), the caller sees the cancel only if cleanup re-raises it.
    assert closer.result() == (("shutdown",) if cleanup_reraises else None)
    assert span.ended == 1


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
async def test_async_generator_wrapper_defers_span_end_for_unresumed_cancel() -> None:
    marker = contextvars.ContextVar("marker", default="ambient")
    seen: list[str] = []
    cleanup_span_states: list[int] = []

    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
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
            await asyncio.sleep(0)

    consumer = asyncio.create_task(consume())
    for _ in range(4):
        await asyncio.sleep(0)
    # Cancel lands before the inner __anext__ task's first step.
    asyncio.get_running_loop().call_soon(consumer.cancel)
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert raw.ag_frame is not None  # still suspended, never resumed
    # Span end is deferred so the generator's cleanup can still update it.
    assert span.ended == 0

    marker.set("ambient-now")
    await wrapper.aclose()

    assert raw.ag_frame is None  # closed
    assert seen == ["preserved"]
    assert cleanup_span_states == [0]
    assert span.ended == 1
    assert span.updates == [
        {"cleanup": True},
        {"level": "ERROR", "status_message": "CancelledError"},
    ]


@pytest.mark.asyncio
async def test_async_generator_wrapper_defers_unresumed_cancel_without_inspect_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python < 3.12 has no inspect.getasyncgenstate; the fallback must still defer.
    monkeypatch.delattr(inspect, "getasyncgenstate", raising=False)

    seen: list[str] = []

    async def generator() -> AsyncGenerator[str, None]:
        try:
            yield "item_0"
            yield "item_1"
        finally:
            seen.append("closed")

    span = SpanRecorder()
    wrapper = _ContextPreservedAsyncGeneratorWrapper(
        generator(),
        contextvars.copy_context(),
        cast(Any, span),
        False,
        None,
    )

    async def consume() -> None:
        async for _ in wrapper:
            await asyncio.sleep(0)

    consumer = asyncio.create_task(consume())
    for _ in range(4):
        await asyncio.sleep(0)
    asyncio.get_running_loop().call_soon(consumer.cancel)
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert span.ended == 0

    await wrapper.aclose()

    assert seen == ["closed"]
    assert span.ended == 1
    assert span.updates[-1] == {
        "level": "ERROR",
        "status_message": "CancelledError",
    }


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
