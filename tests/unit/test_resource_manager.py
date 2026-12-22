"""Test the LangfuseResourceManager and get_client() function."""

import logging
import threading
from queue import Queue
from types import SimpleNamespace
from typing import Sequence
from unittest.mock import Mock

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from langfuse import Langfuse, LangfuseMedia
from langfuse._client.get_client import get_client
from langfuse._client.resource_manager import LangfuseResourceManager
from langfuse._task_manager.media_manager import MediaManager
from langfuse._task_manager.media_upload_consumer import MediaUploadConsumer
from langfuse._task_manager.score_consumer import ScoreConsumer
from langfuse.types import MaskOtelSpansResult


class NoOpSpanExporter(SpanExporter):
    """Minimal exporter used to verify configuration propagation."""

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def test_get_client_preserves_all_settings(monkeypatch):
    """Test that get_client() preserves environment and all client settings."""
    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-comprehensive-default")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-comprehensive-default")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")

    def should_export(span):
        return span.name != "drop"

    def mask_otel_spans(*, params):
        return MaskOtelSpansResult()

    span_exporter = NoOpSpanExporter()

    settings = {
        "public_key": "pk-comprehensive",
        "secret_key": "sk-comprehensive",
        "environment": "test-env",
        "release": "v1.2.3",
        "timeout": 30,
        "flush_at": 100,
        "sample_rate": 0.8,
        "should_export_span": should_export,
        "mask_otel_spans": mask_otel_spans,
        "additional_headers": {"X-Custom": "value"},
        "span_exporter": span_exporter,
        "skills": {"available": [{"name": "support", "version": 2}]},
    }

    original_client = Langfuse(**settings)
    retrieved_client = get_client()

    assert retrieved_client._environment == settings["environment"]
    assert retrieved_client._release == settings["release"]

    assert retrieved_client._resources is not None
    rm = retrieved_client._resources
    assert rm.environment == settings["environment"]
    assert rm.timeout == settings["timeout"]
    assert rm.sample_rate == settings["sample_rate"]
    assert rm.should_export_span is should_export
    assert rm.mask_otel_spans is mask_otel_spans
    assert rm.additional_headers == settings["additional_headers"]
    assert rm.span_exporter is span_exporter
    assert rm.skills is settings["skills"]

    original_client.shutdown()


def test_get_client_multiple_clients_preserve_different_settings():
    """Test that get_client() preserves different settings for multiple clients."""

    def should_export_a(span):
        return span.name.startswith("a")

    def should_export_b(span):
        return span.name.startswith("b")

    exporter_a = NoOpSpanExporter()
    exporter_b = NoOpSpanExporter()

    # Settings for client A
    settings_a = {
        "public_key": "pk-comprehensive-a",
        "secret_key": "sk-comprehensive-a",
        "environment": "env-a",
        "release": "release-a",
        "timeout": 10,
        "sample_rate": 0.5,
        "should_export_span": should_export_a,
        "span_exporter": exporter_a,
    }

    # Settings for client B
    settings_b = {
        "public_key": "pk-comprehensive-b",
        "secret_key": "sk-comprehensive-b",
        "environment": "env-b",
        "release": "release-b",
        "timeout": 20,
        "sample_rate": 0.9,
        "should_export_span": should_export_b,
        "span_exporter": exporter_b,
    }

    client_a = Langfuse(**settings_a)
    client_b = Langfuse(**settings_b)

    # Get clients via get_client()
    retrieved_a = get_client(public_key="pk-comprehensive-a")
    retrieved_b = get_client(public_key="pk-comprehensive-b")

    # Verify each client preserves its own settings
    assert retrieved_a._environment == settings_a["environment"]
    assert retrieved_b._environment == settings_b["environment"]

    if retrieved_a._resources and retrieved_b._resources:
        assert retrieved_a._resources.timeout == settings_a["timeout"]
        assert retrieved_b._resources.timeout == settings_b["timeout"]
        assert retrieved_a._resources.sample_rate == settings_a["sample_rate"]
        assert retrieved_b._resources.sample_rate == settings_b["sample_rate"]
        assert retrieved_a._resources.release == settings_a["release"]
        assert retrieved_b._resources.release == settings_b["release"]
        assert retrieved_a._resources.should_export_span is should_export_a
        assert retrieved_b._resources.should_export_span is should_export_b
        assert retrieved_a._resources.span_exporter is exporter_a
        assert retrieved_b._resources.span_exporter is exporter_b

    client_a.shutdown()
    client_b.shutdown()


def test_score_consumer_pause_wakes_blocked_thread():
    consumer = ScoreConsumer(
        score_queue=Queue(),
        identifier=0,
        api_client=Mock(),
        flush_interval=30,
    )

    consumer.start()
    consumer.pause()
    consumer.join(timeout=0.5)

    assert not consumer.is_alive()


def test_media_upload_consumer_signal_shutdown_wakes_blocked_thread():
    media_manager = MediaManager(
        api_client=Mock(),
        httpx_client=Mock(),
        media_upload_queue=Queue(),
    )
    consumer = MediaUploadConsumer(identifier=0, media_manager=media_manager)

    consumer.start()
    consumer.pause()
    media_manager.signal_shutdown()
    consumer.join(timeout=0.5)

    assert not consumer.is_alive()


def test_at_fork_reinit_creates_new_queues_and_consumers(monkeypatch):
    """_at_fork_reinit() must replace queues and start fresh consumer threads."""
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    client = Langfuse(
        public_key="pk-fork-reinit",
        secret_key="sk-fork-reinit",
        span_exporter=NoOpSpanExporter(),
    )
    rm = client._resources
    assert rm is not None

    old_score_queue = rm._score_queue
    old_media_queue = rm._media_upload_queue
    old_score_consumers = list(rm._score_consumers)

    rm._at_fork_reinit()

    assert rm._score_queue is not old_score_queue
    assert rm._media_upload_queue is not old_media_queue
    assert len(rm._score_consumers) == 1
    assert rm._score_consumers[0].is_alive()

    # In a real fork, old threads don't exist in the child process.
    # In this unit test they do — stop them explicitly to avoid leaking threads.
    for consumer in old_score_consumers:
        consumer.pause()
        consumer.join(timeout=1.0)

    client.shutdown()


def test_at_fork_reinit_skips_when_shutdown(monkeypatch):
    """_at_fork_reinit() must not restart threads after intentional shutdown."""
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    client = Langfuse(
        public_key="pk-fork-shutdown",
        secret_key="sk-fork-shutdown",
        span_exporter=NoOpSpanExporter(),
    )
    rm = client._resources
    assert rm is not None

    old_score_queue = rm._score_queue
    old_lock = LangfuseResourceManager._lock

    rm._shutdown = True
    rm._at_fork_reinit()

    assert rm._score_queue is old_score_queue  # queue must not be replaced
    # The class-level lock is shared state the child still needs (e.g. to create
    # a new client), so it must be replaced even when this instance is shut down.
    assert LangfuseResourceManager._lock is not old_lock

    client.shutdown()


def test_at_fork_reinit_replaces_lock(monkeypatch):
    """_at_fork_reinit() must replace the class-level lock with a fresh one.

    If a thread held _lock at fork time, the child has no such thread and the
    lock can never be released, causing a deadlock.  The reinit handler must
    replace it before doing any other work so the child can always acquire it.
    """
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    client = Langfuse(
        public_key="pk-fork-lock",
        secret_key="sk-fork-lock",
        span_exporter=NoOpSpanExporter(),
    )
    rm = client._resources
    assert rm is not None

    old_lock = LangfuseResourceManager._lock

    rm._at_fork_reinit()

    assert LangfuseResourceManager._lock is not old_lock
    # New lock must be immediately acquirable (not held by any thread).
    acquired = LangfuseResourceManager._lock.acquire(blocking=False)
    assert acquired, "New lock must not be held after _at_fork_reinit()"
    LangfuseResourceManager._lock.release()

    client.shutdown()


def test_at_fork_reinit_new_lock_acquirable_even_if_old_lock_was_held(monkeypatch):
    """Simulate the fork-deadlock scenario: old lock held, new lock must still be acquirable.

    In a real fork, a thread holding _lock in the parent disappears in the child,
    leaving the lock permanently acquired.  Here we replicate that by acquiring the
    old lock without releasing it, then calling _at_fork_reinit() and verifying that
    the replacement lock is free.
    """
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    client = Langfuse(
        public_key="pk-fork-lock-held",
        secret_key="sk-fork-lock-held",
        span_exporter=NoOpSpanExporter(),
    )
    rm = client._resources
    assert rm is not None

    # Simulate the lock being permanently held (as it would be in a forked child
    # when the owning thread no longer exists).
    stuck_lock = LangfuseResourceManager._lock
    stuck_lock.acquire()  # held, never released — simulates the fork scenario

    try:
        rm._at_fork_reinit()

        # The new lock must be a different object and must be acquirable.
        new_lock = LangfuseResourceManager._lock
        assert new_lock is not stuck_lock
        acquired = new_lock.acquire(blocking=False)
        assert acquired, "Replacement lock must be acquirable after _at_fork_reinit()"
        new_lock.release()
    finally:
        stuck_lock.release()  # clean up so other tests are not affected

    client.shutdown()


def test_at_fork_reinit_recreates_httpx_client_by_default(monkeypatch):
    """_at_fork_reinit() must create a new httpx.Client to avoid sharing
    connection-pool file descriptors (TCP sockets) across forked processes.
    httpx.Client is thread-safe but not process-safe."""
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    client = Langfuse(
        public_key="pk-fork-httpx-default",
        secret_key="sk-fork-httpx-default",
        span_exporter=NoOpSpanExporter(),
    )
    rm = client._resources
    assert rm is not None

    old_httpx_client = rm.httpx_client
    old_api = rm.api
    old_async_api = rm.async_api
    assert client.api is old_api
    assert client.async_api is old_async_api

    rm._at_fork_reinit()

    assert rm.httpx_client is not old_httpx_client
    assert rm.api is not old_api
    assert rm.async_api is not old_async_api
    assert client.api is rm.api
    assert client.api is not old_api
    assert client.async_api is rm.async_api
    assert client.async_api is not old_async_api
    assert rm._score_consumers[0]._api_client is rm.api

    client.shutdown()


def test_at_fork_reinit_preserves_custom_httpx_client(monkeypatch):
    """After fork, a caller-supplied httpx.Client is reused as-is.
    The caller is responsible for their own fork-safety (e.g. via their own
    os.register_at_fork handler). The SDK must not silently replace it."""
    import httpx

    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    custom_client = httpx.Client(timeout=99)
    client = Langfuse(
        public_key="pk-fork-httpx-custom",
        secret_key="sk-fork-httpx-custom",
        httpx_client=custom_client,
        span_exporter=NoOpSpanExporter(),
    )
    rm = client._resources
    assert rm is not None
    assert rm.httpx_client is custom_client

    rm._at_fork_reinit()

    # Custom client must be preserved — caller owns process-safety for it.
    assert rm.httpx_client is custom_client
    assert rm.api is not None
    assert rm.async_api is not None
    assert rm._score_consumers[0]._api_client is rm.api

    custom_client.close()
    client.shutdown()


def test_at_fork_reinit_new_httpx_client_uses_configured_timeout_and_headers(
    monkeypatch,
):
    """After fork, the recreated httpx.Client must reflect the timeout and
    additional_headers that were set on the resource manager."""
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    client = Langfuse(
        public_key="pk-fork-httpx-settings",
        secret_key="sk-fork-httpx-settings",
        timeout=42,
        additional_headers={"X-Custom": "value"},
        span_exporter=NoOpSpanExporter(),
    )
    rm = client._resources
    assert rm is not None

    rm._at_fork_reinit()

    assert rm.httpx_client.timeout.connect == 42
    assert rm.httpx_client.headers.get("X-Custom") == "value"

    client.shutdown()


def test_create_score_logs_error_instead_of_raising(monkeypatch, caplog):
    monkeypatch.setenv("LANGFUSE_MEDIA_UPLOAD_ENABLED", "false")

    with LangfuseResourceManager._lock:
        LangfuseResourceManager._instances.clear()

    client = Langfuse(
        public_key="pk-invalid-score",
        secret_key="sk-invalid-score",
        span_exporter=NoOpSpanExporter(),
    )
    rm = client._resources
    assert rm is not None

    def fail(event, **_):
        raise RuntimeError("enqueue failed")

    monkeypatch.setattr(rm, "add_score_task", fail)

    with caplog.at_level(logging.ERROR, logger="langfuse"):
        client.create_score(name="invalid", value=1.0, trace_id="a" * 32)

    assert rm._score_queue.empty()
    error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_records) == 1
    assert "Error creating score" in error_records[0].getMessage()

    client.shutdown()


def test_stop_and_join_consumer_threads_broadcasts_media_shutdown_after_pausing_all():
    events = []

    class FakeConsumer:
        def __init__(self, identifier):
            self._identifier = identifier

        def pause(self):
            events.append(("pause", self._identifier))

        def join(self):
            events.append(("join", self._identifier))

    class FakeMediaManager:
        def signal_shutdown(self, *, count):
            events.append(("signal_shutdown", count))

    fake_resource_manager = SimpleNamespace(
        _media_upload_consumers=[FakeConsumer(0), FakeConsumer(1)],
        _score_consumers=[],
        _media_manager=FakeMediaManager(),
    )

    LangfuseResourceManager._stop_and_join_consumer_threads(fake_resource_manager)

    assert events == [
        ("pause", 0),
        ("pause", 1),
        ("signal_shutdown", 2),
        ("join", 0),
        ("join", 1),
    ]


@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("concurrent", [False, True], ids=["sequential", "concurrent"])
def test_flush_returns_after_repeated_shutdown(concurrent):
    client = Langfuse(
        public_key="pk-repeated-shutdown",
        secret_key="sk-repeated-shutdown",
        span_exporter=NoOpSpanExporter(),
    )
    media_queue = client._resources._media_upload_queue
    shutdowns = [
        threading.Thread(target=client.shutdown, daemon=True) for _ in range(2)
    ]

    for shutdown in shutdowns:
        shutdown.start()
        if not concurrent:
            shutdown.join(timeout=5)
    for shutdown in shutdowns:
        shutdown.join(timeout=5)

    flush = threading.Thread(target=client.flush, daemon=True)
    flush.start()
    flush.join(timeout=2)
    hung = [thread for thread in (*shutdowns, flush) if thread.is_alive()]
    # Acknowledge shutdown signals that no consumer took, so a hung thread and
    # the reset() in the autouse fixture can finish.
    while media_queue.unfinished_tasks:
        media_queue.get_nowait()
        media_queue.task_done()

    assert not hung


def test_shutdown_evicts_instance_and_reconstructs_fresh_manager():
    exported_a = []
    exported_b = []

    class RecordingExporter(SpanExporter):
        def __init__(self, target):
            self._target = target

        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            self._target.extend(spans)
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            pass

    client_a = Langfuse(
        public_key="pk-evict-after-shutdown",
        secret_key="sk-evict-after-shutdown",
        span_exporter=RecordingExporter(exported_a),
    )
    rm_a = client_a._resources
    assert rm_a is not None

    client_a.shutdown()

    assert "pk-evict-after-shutdown" not in LangfuseResourceManager._instances

    client_b = Langfuse(
        public_key="pk-evict-after-shutdown",
        secret_key="sk-evict-after-shutdown",
        span_exporter=RecordingExporter(exported_b),
    )
    rm_b = client_b._resources
    assert rm_b is not None
    assert rm_b is not rm_a
    assert rm_b._shutdown is False
    assert all(c.is_alive() for c in rm_b._score_consumers)
    assert all(c.is_alive() for c in rm_b._media_upload_consumers)

    with client_b.start_as_current_observation(name="after-reconstruct"):
        pass

    client_b.shutdown()

    assert [s.name for s in exported_a] == []
    assert [s.name for s in exported_b] == ["after-reconstruct"]


def test_stale_client_media_after_shutdown_does_not_hang_flush_or_shutdown():
    client_a = Langfuse(
        public_key="pk-stale-media-shutdown",
        secret_key="sk-stale-media-shutdown",
        span_exporter=NoOpSpanExporter(),
    )
    client_b = Langfuse(
        public_key="pk-stale-media-shutdown",
        secret_key="sk-stale-media-shutdown",
        span_exporter=NoOpSpanExporter(),
    )
    assert client_a._resources is client_b._resources
    media_queue = client_b._resources._media_upload_queue

    client_a.shutdown()

    media = LangfuseMedia(content_bytes=b"hello", content_type="text/plain")
    with client_b.start_as_current_observation(
        name="stale-span", input={"file": media}
    ):
        pass
    if client_b._resources.tracer_provider is not None:
        client_b._resources.tracer_provider.force_flush()

    client_b._resources._media_manager._process_media(
        media=media,
        trace_id="a" * 32,
        observation_id="b" * 16,
        field="input",
    )

    flush_thread = threading.Thread(target=client_b.flush, daemon=True)
    flush_thread.start()
    flush_thread.join(timeout=2)

    shutdown_thread = threading.Thread(target=client_b.shutdown, daemon=True)
    shutdown_thread.start()
    shutdown_thread.join(timeout=2)

    hung = [t for t in (flush_thread, shutdown_thread) if t.is_alive()]
    unfinished = media_queue.unfinished_tasks

    # Drain any leaked items so hung daemon threads and autouse reset() can exit.
    while media_queue.unfinished_tasks:
        media_queue.get_nowait()
        media_queue.task_done()

    assert unfinished == 0
    assert not hung


def test_media_manager_drops_uploads_after_signal_shutdown_and_recovers_on_reinitialize(
    caplog,
):
    queue: Queue = Queue()
    media_manager = MediaManager(
        api_client=Mock(),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )
    media = LangfuseMedia(content_bytes=b"payload", content_type="text/plain")

    media_manager.signal_shutdown(count=1)

    with caplog.at_level(logging.WARNING, logger="langfuse"):
        media_manager._process_media(
            media=media,
            trace_id="a" * 32,
            observation_id="b" * 16,
            field="input",
        )

    assert queue.unfinished_tasks == 0
    assert any("shut down" in record.getMessage() for record in caplog.records)

    new_queue: Queue = Queue()
    media_manager.reinitialize(
        api_client=Mock(),
        httpx_client=Mock(),
        media_upload_queue=new_queue,
    )
    media_manager._process_media(
        media=media,
        trace_id="a" * 32,
        observation_id="b" * 16,
        field="input",
    )

    assert new_queue.unfinished_tasks == 1


def test_reset_shuts_down_all_instances_safely():
    client_a = Langfuse(
        public_key="pk-reset-a",
        secret_key="sk-reset-a",
        span_exporter=NoOpSpanExporter(),
    )
    client_b = Langfuse(
        public_key="pk-reset-b",
        secret_key="sk-reset-b",
        span_exporter=NoOpSpanExporter(),
    )
    rm_a = client_a._resources
    rm_b = client_b._resources
    assert rm_a is not None
    assert rm_b is not None

    LangfuseResourceManager.reset()

    assert LangfuseResourceManager._instances == {}
    assert all(not c.is_alive() for c in rm_a._score_consumers)
    assert all(not c.is_alive() for c in rm_b._score_consumers)


def test_get_client_disabled_fallback_does_not_pollute_instances():
    client_a = Langfuse(
        public_key="pk-fallback-a",
        secret_key="sk-fallback-a",
        span_exporter=NoOpSpanExporter(),
    )
    client_b = Langfuse(
        public_key="pk-fallback-b",
        secret_key="sk-fallback-b",
        span_exporter=NoOpSpanExporter(),
    )

    client_a.shutdown()

    disabled = get_client(public_key="pk-fallback-a")
    assert disabled._tracing_enabled is False
    assert disabled._resources is None
    assert "fake" not in LangfuseResourceManager._instances
    assert list(LangfuseResourceManager._instances.keys()) == ["pk-fallback-b"]

    retrieved_b = get_client()
    assert retrieved_b._resources is client_b._resources

    client_b.shutdown()
    assert LangfuseResourceManager._instances == {}


def test_shutdown_processor_ignores_future_spans_and_preserves_custom_exporter():
    class SharedExporter(SpanExporter):
        def __init__(self) -> None:
            self.closed = False
            self.exported_names: list[str] = []

        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            if self.closed:
                return SpanExportResult.FAILURE
            self.exported_names.extend(span.name for span in spans)
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            self.closed = True

    shared_exporter = SharedExporter()
    filter_calls_a: list[str] = []

    def filter_a(span: ReadableSpan) -> bool:
        filter_calls_a.append(span.name)
        return True

    client_a = Langfuse(
        public_key="pk-shared-exporter",
        secret_key="sk-shared-exporter",
        span_exporter=shared_exporter,
        should_export_span=filter_a,
    )
    client_a.shutdown()

    assert shared_exporter.closed is False

    client_b = Langfuse(
        public_key="pk-shared-exporter",
        secret_key="sk-shared-exporter",
        span_exporter=shared_exporter,
    )
    with client_b.start_as_current_observation(name="span-after-reinit"):
        pass

    client_b.shutdown()

    assert filter_calls_a == []
    assert shared_exporter.exported_names == ["span-after-reinit"]
    assert shared_exporter.closed is False
