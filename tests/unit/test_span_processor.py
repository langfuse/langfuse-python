import gzip
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import List, NamedTuple, Optional, Sequence
from unittest.mock import patch

import pytest
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from opentelemetry.sdk.environment_variables import (
    OTEL_BSP_MAX_QUEUE_SIZE,
    OTEL_EXPORTER_OTLP_COMPRESSION,
    OTEL_EXPORTER_OTLP_TRACES_COMPRESSION,
)
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

import langfuse._client.span_processor as span_processor_module
from langfuse import LangfuseOtelSpanAttributes, propagate_attributes
from langfuse._client.client import Langfuse
from langfuse._client.environment_variables import (
    LANGFUSE_FLUSH_AT,
    LANGFUSE_FLUSH_INTERVAL,
    LANGFUSE_OTEL_COMPRESSION,
    LANGFUSE_OTEL_MAX_BATCH_SIZE_BYTES,
)
from langfuse._client.span_processor import LangfuseSpanProcessor


class NoOpSpanExporter(SpanExporter):
    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def test_span_processor_uses_constructor_flush_settings_without_env(monkeypatch):
    monkeypatch.delenv(LANGFUSE_FLUSH_AT, raising=False)
    monkeypatch.delenv(LANGFUSE_FLUSH_INTERVAL, raising=False)
    processor = LangfuseSpanProcessor(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="http://localhost:3000",
        flush_at=17,
        flush_interval=2.5,
        span_exporter=NoOpSpanExporter(),
    )

    try:
        assert processor._batch_processor._max_export_batch_size == 17
        assert processor._batch_processor._schedule_delay_millis == 2500
    finally:
        processor.shutdown()


def test_span_processor_uses_env_flush_settings_when_constructor_omits_them(
    monkeypatch,
):
    monkeypatch.setenv(LANGFUSE_FLUSH_AT, "19")
    monkeypatch.setenv(LANGFUSE_FLUSH_INTERVAL, "3.25")
    processor = LangfuseSpanProcessor(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="http://localhost:3000",
        span_exporter=NoOpSpanExporter(),
    )

    try:
        assert processor._batch_processor._max_export_batch_size == 19
        assert processor._batch_processor._schedule_delay_millis == 3250
    finally:
        processor.shutdown()


def _make_processor(**kwargs) -> LangfuseSpanProcessor:
    return LangfuseSpanProcessor(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="http://localhost:3000",
        span_exporter=NoOpSpanExporter(),
        **kwargs,
    )


@pytest.fixture
def queue_env(monkeypatch):
    monkeypatch.delenv(LANGFUSE_FLUSH_AT, raising=False)
    monkeypatch.delenv(OTEL_BSP_MAX_QUEUE_SIZE, raising=False)
    return monkeypatch


def test_flush_at_above_default_queue_size_widens_queue(queue_env):
    flush_at = BatchSpanProcessor._default_max_queue_size() + 1
    processor = _make_processor(flush_at=flush_at)

    try:
        assert processor._batch_processor._max_export_batch_size == flush_at
        assert processor._batch_processor._max_queue_size == flush_at
    finally:
        processor.shutdown()


def test_env_flush_at_above_default_queue_size_widens_queue(queue_env):
    flush_at = BatchSpanProcessor._default_max_queue_size() + 1
    queue_env.setenv(LANGFUSE_FLUSH_AT, str(flush_at))
    processor = _make_processor()

    try:
        assert processor._batch_processor._max_export_batch_size == flush_at
        assert processor._batch_processor._max_queue_size == flush_at
    finally:
        processor.shutdown()


def test_flush_at_above_otel_env_queue_size_widens_queue(queue_env):
    queue_env.setenv(OTEL_BSP_MAX_QUEUE_SIZE, "100")
    processor = _make_processor(flush_at=500)

    try:
        assert processor._batch_processor._max_export_batch_size == 500
        assert processor._batch_processor._max_queue_size == 500
    finally:
        processor.shutdown()


@pytest.mark.parametrize(
    "otel_queue_size, flush_at",
    [(None, None), (None, 17), ("100", 50), ("100", 100), ("5000", 3000)],
)
def test_flush_at_within_queue_size_keeps_otel_queue_default(
    queue_env, otel_queue_size, flush_at
):
    if otel_queue_size is not None:
        queue_env.setenv(OTEL_BSP_MAX_QUEUE_SIZE, otel_queue_size)
    expected_queue_size = BatchSpanProcessor._default_max_queue_size()
    processor = _make_processor(flush_at=flush_at)

    try:
        assert processor._batch_processor._max_queue_size == expected_queue_size
    finally:
        processor.shutdown()


def test_span_processor_strips_trailing_slash_from_base_url(monkeypatch):
    exporter_endpoints = []

    class RecordingExporter(NoOpSpanExporter):
        def __init__(self, *, endpoint, **kwargs):
            exporter_endpoints.append(endpoint)

    monkeypatch.setattr(span_processor_module, "OTLPSpanExporter", RecordingExporter)
    processor = LangfuseSpanProcessor(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="http://localhost:3000/",
    )

    try:
        assert exporter_endpoints == ["http://localhost:3000/api/public/otel/v1/traces"]
    finally:
        processor.shutdown()


class _RecordedRequest(NamedTuple):
    content_encoding: Optional[str]
    body: bytes


class _RecordingOTLPHandler(BaseHTTPRequestHandler):
    received_requests: List[_RecordedRequest]

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.received_requests.append(
            _RecordedRequest(self.headers.get("Content-Encoding"), body)
        )
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def otlp_http_server():
    received_requests: List[_RecordedRequest] = []
    handler = type(
        "Handler",
        (_RecordingOTLPHandler,),
        {"received_requests": received_requests},
    )
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    yield f"http://127.0.0.1:{server.server_port}", received_requests

    server.shutdown()
    server.server_close()


def _finished_spans(payload: str) -> List[ReadableSpan]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer("test").start_as_current_span("span") as span:
        span.set_attribute("input", payload)
    provider.shutdown()

    return list(exporter.get_finished_spans())


def _serialized_request_size(spans: List[ReadableSpan]) -> int:
    return len(encode_spans(spans).SerializePartialToString())


def _uncompressed_size(request: _RecordedRequest) -> int:
    body = gzip.decompress(request.body) if request.content_encoding else request.body
    return len(body)


def _default_exporter_processor(base_url: str) -> LangfuseSpanProcessor:
    return LangfuseSpanProcessor(
        public_key="pk-test",
        secret_key="sk-test",
        base_url=base_url,
    )


@pytest.mark.parametrize(
    ("limit_offset", "expected_result"),
    [
        (-1, SpanExportResult.FAILURE),
        (0, SpanExportResult.SUCCESS),
        (1, SpanExportResult.SUCCESS),
    ],
)
def test_default_exporter_enforces_max_batch_size_bytes_at_boundary(
    monkeypatch, otlp_http_server, limit_offset, expected_result
):
    base_url, received_requests = otlp_http_server
    spans = _finished_spans("x" * 1_000)
    request_size = _serialized_request_size(spans)
    monkeypatch.setenv(
        LANGFUSE_OTEL_MAX_BATCH_SIZE_BYTES, str(request_size + limit_offset)
    )
    processor = _default_exporter_processor(base_url)

    try:
        result = processor._batch_processor._exporter.export(spans)
    finally:
        processor.shutdown()

    assert result == expected_result
    expected_requests = (
        [] if expected_result == SpanExportResult.FAILURE else [request_size]
    )
    assert [_uncompressed_size(request) for request in received_requests] == (
        expected_requests
    )


def test_oversized_batch_is_dropped_on_flush_without_blocking_later_batches(
    monkeypatch, caplog, otlp_http_server
):
    base_url, received_requests = otlp_http_server
    oversized_spans = _finished_spans("secret-payload" * 1_000)
    small_spans = _finished_spans("ok")
    monkeypatch.setenv(
        LANGFUSE_OTEL_MAX_BATCH_SIZE_BYTES,
        str(_serialized_request_size(oversized_spans) - 1),
    )
    processor = _default_exporter_processor(base_url)

    try:
        with caplog.at_level(logging.WARNING):
            super(LangfuseSpanProcessor, processor).on_end(oversized_spans[0])
            assert processor.force_flush()

        assert received_requests == []
        assert "Dropping span batch" in caplog.text
        assert "secret-payload" not in caplog.text

        super(LangfuseSpanProcessor, processor).on_end(small_spans[0])
        assert processor.force_flush()
    finally:
        processor.shutdown()

    assert [_uncompressed_size(request) for request in received_requests] == [
        _serialized_request_size(small_spans)
    ]


def test_default_exporter_uses_64_mib_limit_when_env_unset(monkeypatch):
    monkeypatch.delenv(LANGFUSE_OTEL_MAX_BATCH_SIZE_BYTES, raising=False)
    processor = _default_exporter_processor("http://localhost:3000")

    try:
        exporter = processor._batch_processor._exporter
        assert exporter._max_request_size == 64 * 1024 * 1024
    finally:
        processor.shutdown()


@pytest.mark.parametrize("raw_value", ["0", "-5", "abc", "1.5"])
def test_invalid_max_batch_size_bytes_falls_back_to_default_limit(
    monkeypatch, caplog, raw_value
):
    monkeypatch.setenv(LANGFUSE_OTEL_MAX_BATCH_SIZE_BYTES, raw_value)

    with caplog.at_level(logging.WARNING, logger="langfuse"):
        processor = _default_exporter_processor("http://localhost:3000")

    try:
        exporter = processor._batch_processor._exporter
        assert exporter._max_request_size == 64 * 1024 * 1024
        assert LANGFUSE_OTEL_MAX_BATCH_SIZE_BYTES in caplog.text
    finally:
        processor.shutdown()


def _decode_request(request: _RecordedRequest) -> ExportTraceServiceRequest:
    body = gzip.decompress(request.body) if request.content_encoding else request.body
    return ExportTraceServiceRequest.FromString(body)


def _span_names(request: ExportTraceServiceRequest) -> List[str]:
    return [
        span.name
        for resource_spans in request.resource_spans
        for scope_spans in resource_spans.scope_spans
        for span in scope_spans.spans
    ]


@pytest.fixture
def compression_env(monkeypatch):
    for name in (
        LANGFUSE_OTEL_COMPRESSION,
        OTEL_EXPORTER_OTLP_TRACES_COMPRESSION,
        OTEL_EXPORTER_OTLP_COMPRESSION,
    ):
        monkeypatch.delenv(name, raising=False)

    return monkeypatch


def _export_one_span(processor: LangfuseSpanProcessor) -> None:
    provider = TracerProvider()
    provider.add_span_processor(processor)
    with provider.get_tracer("test").start_as_current_span(
        "llm-call", attributes={"gen_ai.system": "test"}
    ):
        pass

    try:
        assert processor.force_flush()
    finally:
        provider.shutdown()


def test_client_otel_compression_sends_gzip_request(compression_env, otlp_http_server):
    base_url, received_requests = otlp_http_server
    langfuse = Langfuse(
        public_key="pk-test",
        secret_key="sk-test",
        base_url=base_url,
        tracer_provider=TracerProvider(),
        otel_compression="gzip",
    )

    with langfuse.start_as_current_observation(name="compressed-span"):
        pass
    langfuse.flush()

    assert [request.content_encoding for request in received_requests] == ["gzip"]
    assert _span_names(_decode_request(received_requests[0])) == ["compressed-span"]


@pytest.mark.parametrize(
    ("otel_compression", "env", "expected_encoding"),
    [
        # Nothing configured: gzip by default.
        (None, {}, "gzip"),
        # The argument wins over every environment variable.
        ("gzip", {LANGFUSE_OTEL_COMPRESSION: "none"}, "gzip"),
        ("none", {OTEL_EXPORTER_OTLP_TRACES_COMPRESSION: "gzip"}, None),
        # LANGFUSE_OTEL_COMPRESSION wins over the OTEL variables (case-insensitive).
        (None, {LANGFUSE_OTEL_COMPRESSION: " GZIP "}, "gzip"),
        (
            None,
            {LANGFUSE_OTEL_COMPRESSION: "None", OTEL_EXPORTER_OTLP_COMPRESSION: "gzip"},
            None,
        ),
        # The traces-specific OTEL variable wins over the generic one.
        (
            None,
            {
                OTEL_EXPORTER_OTLP_TRACES_COMPRESSION: "gzip",
                OTEL_EXPORTER_OTLP_COMPRESSION: "none",
            },
            "gzip",
        ),
        (None, {OTEL_EXPORTER_OTLP_TRACES_COMPRESSION: "NONE"}, None),
        (None, {OTEL_EXPORTER_OTLP_COMPRESSION: "none"}, None),
        # Invalid values fall through to the next setting, then gzip.
        ("brotli", {LANGFUSE_OTEL_COMPRESSION: "none"}, None),
        ("brotli", {}, "gzip"),
        (
            None,
            {LANGFUSE_OTEL_COMPRESSION: "zstd", OTEL_EXPORTER_OTLP_COMPRESSION: "none"},
            None,
        ),
        (
            None,
            {
                OTEL_EXPORTER_OTLP_TRACES_COMPRESSION: "deflate",
                OTEL_EXPORTER_OTLP_COMPRESSION: "none",
            },
            None,
        ),
        (None, {OTEL_EXPORTER_OTLP_TRACES_COMPRESSION: "bogus"}, "gzip"),
    ],
)
def test_default_exporter_compression_precedence(
    compression_env, otlp_http_server, otel_compression, env, expected_encoding
):
    base_url, received_requests = otlp_http_server
    for name, value in env.items():
        compression_env.setenv(name, value)

    _export_one_span(
        LangfuseSpanProcessor(
            public_key="pk-test",
            secret_key="sk-test",
            base_url=base_url,
            otel_compression=otel_compression,
        )
    )

    assert [request.content_encoding for request in received_requests] == [
        expected_encoding
    ]
    assert _span_names(_decode_request(received_requests[0])) == ["llm-call"]


@pytest.fixture
def tracer_with_processor():
    processor = LangfuseSpanProcessor(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="http://localhost:3000",
        span_exporter=NoOpSpanExporter(),
    )
    provider = TracerProvider()
    provider.add_span_processor(processor)
    yield provider.get_tracer("test-instrumentor")
    processor.shutdown()


@pytest.mark.parametrize(
    ("level", "expected_formatter_calls"),
    [(logging.WARNING, 0), (logging.DEBUG, 1)],
)
def test_on_end_formats_span_only_when_debug_enabled(
    caplog, tracer_with_processor, level, expected_formatter_calls
):
    caplog.set_level(level, logger="langfuse")

    with patch.object(
        span_processor_module, "span_formatter", return_value="{}"
    ) as span_formatter:
        # gen_ai.* attribute makes the span pass the default export filter
        with tracer_with_processor.start_as_current_span(
            "llm-call", attributes={"gen_ai.system": "test"}
        ):
            pass

    assert span_formatter.call_count == expected_formatter_calls
    assert ("Processing span name='llm-call'" in caplog.text) == bool(
        expected_formatter_calls
    )


@pytest.fixture
def skills_tracer(memory_exporter):
    providers = []

    def create(skills, *, span_limits=None):
        provider = TracerProvider(span_limits=span_limits)
        provider.add_span_processor(
            LangfuseSpanProcessor(
                public_key="pk-test",
                secret_key="sk-test",
                base_url="http://localhost:3000",
                span_exporter=memory_exporter,
                should_export_span=lambda span: True,
                skills=skills,
            )
        )
        providers.append(provider)
        return provider.get_tracer("test-skills"), provider

    yield create
    for provider in providers:
        provider.shutdown()


def test_skills_attachment_default_and_nested_overrides(skills_tracer, memory_exporter):
    key = LangfuseOtelSpanAttributes.OBSERVATION_SKILLS_AVAILABLE
    catalog = [{"name": "configured", "version": 2}]
    tracer, provider = skills_tracer({"available": catalog})
    with tracer.start_as_current_span("default") as span:
        assert key not in span.attributes
    with propagate_attributes(attach_skills=True):
        with tracer.start_as_current_span("enabled") as span:
            assert json.loads(span.attributes[key]) == catalog
        with propagate_attributes(attach_skills=False):
            with tracer.start_as_current_span("disabled") as span:
                assert key not in span.attributes
            with propagate_attributes(skills_available=[]):
                with tracer.start_as_current_span("explicit") as span:
                    assert span.attributes[key] == "[]"
        with tracer.start_as_current_span("restored"):
            pass
    provider.force_flush()
    default, enabled, disabled, explicit, restored = (
        memory_exporter.get_finished_spans()
    )
    assert key not in default.attributes
    assert json.loads(enabled.attributes[key]) == catalog
    assert key not in disabled.attributes
    assert explicit.attributes[key] == "[]"
    assert json.loads(restored.attributes[key]) == catalog


@pytest.mark.parametrize("propagated", [[], [{"name": "propagated"}]])
def test_skill_attachment_precedence(skills_tracer, propagated):
    key = LangfuseOtelSpanAttributes.OBSERVATION_SKILLS_AVAILABLE
    tracer, _ = skills_tracer({"available": [{"name": "configured"}]})
    with propagate_attributes(attach_skills=True, skills_available=propagated):
        with tracer.start_as_current_span("propagated") as span:
            assert json.loads(span.attributes[key]) == propagated
        with tracer.start_as_current_span("direct", attributes={key: "[]"}) as span:
            assert span.attributes[key] == "[]"


def test_configured_skills_are_serialized_once(skills_tracer, memory_exporter):
    skills = [{"name": "configured", "future_field": {"enabled": True}}]
    tracer, provider = skills_tracer({"available": skills})
    skills.clear()
    with propagate_attributes(attach_skills=True):
        span = tracer.start_span("configured")
    span.end()
    provider.force_flush()
    span = memory_exporter.get_finished_spans()[0]
    assert json.loads(
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_SKILLS_AVAILABLE]
    ) == [{"name": "configured", "future_field": {"enabled": True}}]


def test_configured_skills_respect_span_attribute_limit(
    skills_tracer, memory_exporter, caplog
):
    tracer, provider = skills_tracer(
        {"available": [{"name": "configured"}]},
        span_limits=SpanLimits(max_attributes=1),
    )
    with propagate_attributes(attach_skills=True):
        span = tracer.start_span("full", attributes={"keep": "value"})
    span.end()
    provider.force_flush()
    assert dict(memory_exporter.get_finished_spans()[0].attributes) == {"keep": "value"}
    assert LangfuseOtelSpanAttributes.OBSERVATION_SKILLS_AVAILABLE in caplog.text


def test_skill_catalog_is_scoped_to_its_project(memory_exporter):
    provider = TracerProvider()
    for project in ("A", "B"):
        provider.add_span_processor(
            LangfuseSpanProcessor(
                public_key=project,
                secret_key="test-secret",
                base_url="http://localhost:3000",
                span_exporter=memory_exporter,
                skills={
                    "available": [{"name": project}],
                },
            )
        )
    try:
        tracer = provider.get_tracer("langfuse-sdk", attributes={"public_key": "B"})
        with (
            propagate_attributes(attach_skills=True),
            tracer.start_as_current_span("project-b") as span,
        ):
            assert (
                span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_SKILLS_AVAILABLE]
                == '[{"name":"B"}]'
            )
        provider.force_flush()
        assert len(memory_exporter.get_finished_spans()) == 1
    finally:
        provider.shutdown()
