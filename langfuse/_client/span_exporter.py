import json
from collections.abc import Mapping as MappingCollection
from collections.abc import Sequence as SequenceCollection
from types import MappingProxyType
from typing import Any, Dict, Optional, Sequence, Union, cast

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.util import BoundedList
from opentelemetry.trace import Status, StatusCode, format_span_id, format_trace_id

from langfuse._client.attributes import LangfuseOtelSpanAttributes
from langfuse._task_manager.media_manager import MediaManager
from langfuse._utils.serializer import EventSerializer
from langfuse.logger import langfuse_logger
from langfuse.media import LangfuseMedia
from langfuse.types import (
    AttributeValue,
    MaskOtelSpansFunction,
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanData,
    OtelSpanEventData,
    OtelSpanEventPatch,
    OtelSpanIdentifier,
    OtelSpanPatch,
)

_INPUT_MEDIA_ATTRIBUTE_KEYS = frozenset(
    {
        LangfuseOtelSpanAttributes.OBSERVATION_INPUT,
        "ai.prompt.messages",
        "ai.prompt",
        "ai.toolCall.args",
        "gcp.vertex.agent.llm_request",
        "gcp.vertex.agent.tool_call_args",
        "prompt",
        "lk.input_text",
        "lk.user_transcript",
        "lk.chat_ctx",
        "lk.user_input",
        "mlflow.spanInputs",
        "traceloop.entity.input",
        "input.value",
        "pydantic_ai.all_messages",
        "gen_ai.system_instructions",
        "input",
        "gen_ai.input.messages",
        "gen_ai.tool.call.arguments",
        "genkit:input",
        "tool_arguments",
    }
)

_OUTPUT_MEDIA_ATTRIBUTE_KEYS = frozenset(
    {
        LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT,
        "ai.response.text",
        "ai.result.text",
        "ai.toolCall.result",
        "ai.response.object",
        "ai.result.object",
        "ai.response.toolCalls",
        "ai.result.toolCalls",
        "gcp.vertex.agent.llm_response",
        "gcp.vertex.agent.tool_response",
        "all_messages_events",
        "lk.function_tool.output",
        "lk.response.text",
        "mlflow.spanOutputs",
        "traceloop.entity.output",
        "output.value",
        "final_result",
        "output",
        "gen_ai.output.messages",
        "gen_ai.tool.call.result",
        "genkit:output",
        "tool_response",
    }
)

_INPUT_MEDIA_ATTRIBUTE_PREFIXES = (
    "gen_ai.prompt",
    "llm.input_messages",
)

_OUTPUT_MEDIA_ATTRIBUTE_PREFIXES = (
    "gen_ai.completion",
    "llm.output_messages",
)

# Includes the leading quote of a JSON-encoded data URI.
_MAX_DATA_URI_HEADER_LENGTH = 256


class LangfuseTransformingSpanExporter(SpanExporter):
    """Apply Langfuse export-stage transformations before delegating export."""

    def __init__(
        self,
        *,
        exporter: SpanExporter,
        media_manager: Optional[MediaManager],
        mask_otel_spans: Optional[MaskOtelSpansFunction],
    ) -> None:
        self._exporter = exporter
        self._media_manager = media_manager
        self._mask_otel_spans = mask_otel_spans

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        span_attributes = [
            (
                span,
                self._process_media_attributes(
                    span=span,
                    attributes=_attributes_dict(span.attributes),
                ),
            )
            for span in spans
        ]

        if self._mask_otel_spans is not None:
            masked_span_attributes = self._apply_mask_otel_spans(
                span_attributes=span_attributes
            )

            if masked_span_attributes is None:
                return SpanExportResult.SUCCESS

            span_attributes = masked_span_attributes

        transformed_spans = [
            self._clone_span(span=span, attributes=attributes)
            for span, attributes in span_attributes
        ]

        if not transformed_spans:
            return SpanExportResult.SUCCESS

        return self._exporter.export(transformed_spans)

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._exporter.force_flush(timeout_millis=timeout_millis)

    def _process_media_attributes(
        self, *, span: ReadableSpan, attributes: Dict[str, AttributeValue]
    ) -> Dict[str, AttributeValue]:
        if self._media_manager is None:
            return attributes

        processed_attributes: Dict[str, AttributeValue] = {}

        for key, value in attributes.items():
            try:
                processed_attributes[key] = self._process_media_attribute_value(
                    span=span,
                    attribute_key=key,
                    value=value,
                )
            except Exception as error:
                langfuse_logger.warning(
                    "Media processing error: Failed to process span attribute before export. "
                    "Leaving attribute unchanged. span_name='%s' trace_id='%s' span_id='%s' "
                    "attribute_key='%s' error='%s'",
                    span.name,
                    _get_trace_id(span),
                    _get_span_id(span),
                    key,
                    error,
                )
                processed_attributes[key] = value

        return processed_attributes

    def _process_media_attribute_value(
        self,
        *,
        span: ReadableSpan,
        attribute_key: str,
        value: AttributeValue,
    ) -> AttributeValue:
        if isinstance(value, str):
            return self._process_media_string(
                span=span,
                attribute_key=attribute_key,
                value=value,
            )

        if _is_attribute_sequence(value):
            sequence_value = cast(Sequence[Any], value)

            return cast(
                AttributeValue,
                tuple(
                    self._process_media_string(
                        span=span,
                        attribute_key=attribute_key,
                        value=item,
                    )
                    if isinstance(item, str)
                    else item
                    for item in sequence_value
                ),
            )

        return value

    def _process_media_string(
        self,
        *,
        span: ReadableSpan,
        attribute_key: str,
        value: str,
    ) -> str:
        if value.startswith('"data:') and _is_langfuse_metadata_attribute(
            attribute_key
        ):
            return self._process_json_encoded_media_string(
                span=span, attribute_key=attribute_key, value=value
            )

        media_manager = cast(MediaManager, self._media_manager)
        field = _media_field_for_attribute(attribute_key)

        if _is_base64_data_uri(value):
            trace_id, observation_id = _get_required_media_processing_identifiers(span)
            processed_direct_value = media_manager._find_and_process_media(
                data=value,
                trace_id=trace_id,
                observation_id=observation_id,
                field=field,
            )

            direct_reference = _media_reference_string(processed_direct_value)

            if direct_reference is not None:
                return direct_reference

            if processed_direct_value != value:
                return _serialize_media_value(processed_direct_value, fallback=value)

        stripped_value = value.lstrip()

        if not stripped_value.startswith(("{", "[")):
            return value

        if not _may_contain_serialized_media(value):
            return value

        try:
            parsed_value = json.loads(value)
        except Exception:
            return value

        if not isinstance(parsed_value, (dict, list)):
            return value

        trace_id, observation_id = _get_required_media_processing_identifiers(span)
        processed_json_value = media_manager._find_and_process_media(
            data=parsed_value,
            trace_id=trace_id,
            observation_id=observation_id,
            field=field,
        )

        if processed_json_value == parsed_value:
            return value

        return _serialize_media_value(processed_json_value, fallback=value)

    def _process_json_encoded_media_string(
        self,
        *,
        span: ReadableSpan,
        attribute_key: str,
        value: str,
    ) -> str:
        # Langfuse metadata values are JSON-encoded, so a top-level data URI
        # arrives quoted. A JSON string without backslashes holds its characters
        # literally, so stripping the outer quotes yields the data URI without
        # json.loads. The media reference is built from that backslash- and
        # quote-free data URI, so quoting it again is valid JSON. Escaped or
        # malformed values are left unchanged.
        header_end = value.find(",", 0, _MAX_DATA_URI_HEADER_LENGTH)

        if (
            header_end == -1
            or not value.endswith('"')
            or not value[:header_end].endswith(";base64")
            or "\\" in value
            or value.find('"', 1, -1) != -1
        ):
            return value

        data_uri = value[1:-1]
        processed_value = self._process_media_string(
            span=span, attribute_key=attribute_key, value=data_uri
        )

        if processed_value == data_uri:
            return value

        return f'"{processed_value}"'

    def _apply_mask_otel_spans(
        self,
        *,
        span_attributes: Sequence[tuple[ReadableSpan, Dict[str, AttributeValue]]],
    ) -> Optional[list[tuple[ReadableSpan, Dict[str, AttributeValue]]]]:
        mask_otel_spans = cast(MaskOtelSpansFunction, self._mask_otel_spans)
        span_attributes_by_identifier: Dict[
            OtelSpanIdentifier, tuple[ReadableSpan, Dict[str, AttributeValue]]
        ] = {}

        for span, attributes in span_attributes:
            if not _has_valid_span_context(span):
                langfuse_logger.warning(
                    "Masking error: Dropping span from export because span context is missing "
                    "or invalid. span_name='%s'",
                    span.name,
                )
                continue

            identifier = _create_otel_span_identifier(span)

            if identifier in span_attributes_by_identifier:
                span_attributes_by_identifier.pop(identifier)

            span_attributes_by_identifier[identifier] = (span, attributes)

        maskable_span_attributes = list(span_attributes_by_identifier.values())

        if not maskable_span_attributes:
            return []

        span_data_by_identifier = {
            identifier: _create_otel_span_data(
                span=span, attributes=attributes, identifier=identifier
            )
            for identifier, (span, attributes) in span_attributes_by_identifier.items()
        }

        try:
            result: Any = mask_otel_spans(
                params=MaskOtelSpansParams(
                    spans=MappingProxyType(dict(span_data_by_identifier))
                )
            )
        except Exception as error:
            langfuse_logger.error(
                "Masking error: mask_otel_spans raised an exception. Dropping export "
                "batch. span_count=%s error='%s'",
                len(span_attributes),
                error,
            )
            return None

        if result is None:
            return maskable_span_attributes

        if not isinstance(result, MaskOtelSpansResult):
            langfuse_logger.error(
                "Masking error: mask_otel_spans returned an invalid result. Dropping "
                "export batch. result_type='%s'",
                type(result).__name__,
            )
            return None

        span_patches: Any = result.span_patches

        if not isinstance(span_patches, MappingCollection):
            langfuse_logger.error(
                "Masking error: mask_otel_spans returned invalid span_patches. Dropping "
                "export batch. span_patches_type='%s'",
                type(span_patches).__name__,
            )
            return None

        span_identifiers = set(span_data_by_identifier)

        for identifier in span_patches:
            if identifier not in span_identifiers:
                langfuse_logger.error(
                    "Masking error: mask_otel_spans returned a patch for an unknown span "
                    "identifier. Dropping export batch. identifier_type='%s'",
                    type(identifier).__name__,
                )
                return None

        masked_span_attributes: list[
            tuple[ReadableSpan, Dict[str, AttributeValue]]
        ] = []

        for span, attributes in maskable_span_attributes:
            identifier = _create_otel_span_identifier(span)
            patch = span_patches.get(identifier)

            if patch is None:
                masked_span_attributes.append((span, attributes))
                continue

            patched_span = self._apply_otel_span_patch(
                span=span,
                attributes=attributes,
                patch=patch,
            )

            if patched_span is not None:
                masked_span_attributes.append(patched_span)

        return masked_span_attributes

    def _apply_otel_span_patch(
        self,
        *,
        span: ReadableSpan,
        attributes: Dict[str, AttributeValue],
        patch: Any,
    ) -> Optional[tuple[ReadableSpan, Dict[str, AttributeValue]]]:
        if not isinstance(patch, OtelSpanPatch):
            langfuse_logger.error(
                "Masking error: mask_otel_spans returned an invalid span patch. Dropping "
                "span. span_name='%s' trace_id='%s' span_id='%s' patch_type='%s'",
                span.name,
                _get_trace_id(span),
                _get_span_id(span),
                type(patch).__name__,
            )
            return None

        patched_attributes = self._apply_attribute_patch(
            span=span, attributes=attributes, patch=patch
        )

        if patched_attributes is None:
            return None

        status_description: Any = patch.status_description

        if status_description is not None and not isinstance(status_description, str):
            langfuse_logger.error(
                "Masking error: mask_otel_spans returned an invalid status_description. "
                "Dropping span. span_name='%s' trace_id='%s' span_id='%s' "
                "status_description_type='%s'",
                span.name,
                _get_trace_id(span),
                _get_span_id(span),
                type(status_description).__name__,
            )
            return None

        patched_events = self._apply_event_patches(
            span=span, event_patches=patch.event_patches
        )

        if patched_events is None:
            return None

        status = span.status

        # OpenTelemetry only allows a description on error statuses.
        if status_description is not None and status.status_code is StatusCode.ERROR:
            status = Status(StatusCode.ERROR, status_description)

        return (
            self._clone_span(
                span=span,
                attributes=patched_attributes,
                events=patched_events,
                status=status,
            ),
            patched_attributes,
        )

    def _apply_event_patches(
        self, *, span: ReadableSpan, event_patches: Any
    ) -> Optional[Sequence[Event]]:
        events = span.events

        if not isinstance(event_patches, MappingCollection):
            langfuse_logger.error(
                "Masking error: mask_otel_spans returned invalid event_patches. Dropping "
                "span. span_name='%s' trace_id='%s' span_id='%s' event_patches_type='%s'",
                span.name,
                _get_trace_id(span),
                _get_span_id(span),
                type(event_patches).__name__,
            )
            return None

        patched_events = list(events)

        for index, event_patch in event_patches.items():
            if (
                not isinstance(index, int)
                or not 0 <= index < len(events)
                or not isinstance(event_patch, OtelSpanEventPatch)
            ):
                langfuse_logger.error(
                    "Masking error: mask_otel_spans returned an invalid event patch or an "
                    "unknown event index. Dropping span. span_name='%s' trace_id='%s' "
                    "span_id='%s' event_count=%s event_patch_type='%s'",
                    span.name,
                    _get_trace_id(span),
                    _get_span_id(span),
                    len(events),
                    type(event_patch).__name__,
                )
                return None

            event = events[index]
            patched_attributes = self._apply_attribute_patch(
                span=span,
                attributes=_attributes_dict(event.attributes),
                patch=event_patch,
            )

            if patched_attributes is None:
                return None

            bounded_attributes = BoundedAttributes(
                maxlen=None, attributes=patched_attributes, immutable=True
            )
            bounded_attributes.dropped = event.dropped_attributes
            patched_events[index] = Event(
                name=event.name,
                attributes=bounded_attributes,
                timestamp=event.timestamp,
            )

        return patched_events

    def _apply_attribute_patch(
        self,
        *,
        span: ReadableSpan,
        attributes: Dict[str, AttributeValue],
        patch: Union[OtelSpanPatch, OtelSpanEventPatch],
    ) -> Optional[Dict[str, AttributeValue]]:
        set_attributes: Any = patch.set_attributes
        delete_attributes: Any = patch.delete_attributes

        if not isinstance(set_attributes, MappingCollection):
            langfuse_logger.error(
                "Masking error: mask_otel_spans returned invalid set_attributes. Dropping "
                "span. span_name='%s' trace_id='%s' span_id='%s' set_attributes_type='%s'",
                span.name,
                _get_trace_id(span),
                _get_span_id(span),
                type(set_attributes).__name__,
            )
            return None

        if isinstance(delete_attributes, (str, bytes)) or not isinstance(
            delete_attributes, SequenceCollection
        ):
            langfuse_logger.error(
                "Masking error: mask_otel_spans returned invalid delete_attributes. "
                "Dropping span. span_name='%s' trace_id='%s' span_id='%s' "
                "delete_attributes_type='%s'",
                span.name,
                _get_trace_id(span),
                _get_span_id(span),
                type(delete_attributes).__name__,
            )
            return None

        masked_attributes = dict(attributes)

        for key in delete_attributes:
            if not _is_valid_attribute_key(key):
                langfuse_logger.warning(
                    "Masking error: mask_otel_spans requested deletion with an invalid "
                    "attribute key. Ignoring delete entry. span_name='%s' trace_id='%s' "
                    "span_id='%s' delete_key_type='%s'",
                    span.name,
                    _get_trace_id(span),
                    _get_span_id(span),
                    type(key).__name__,
                )
                continue

            masked_attributes.pop(key, None)

        for key, value in set_attributes.items():
            if not _is_valid_attribute_key(key):
                langfuse_logger.warning(
                    "Masking error: mask_otel_spans returned an invalid set_attributes key. "
                    "Ignoring set entry. span_name='%s' trace_id='%s' span_id='%s' "
                    "attribute_key_type='%s'",
                    span.name,
                    _get_trace_id(span),
                    _get_span_id(span),
                    type(key).__name__,
                )
                continue

            cleaned_attribute = _clean_attribute_value(key=key, value=value)

            if cleaned_attribute is None:
                masked_attributes.pop(key, None)
                langfuse_logger.warning(
                    "Masking error: mask_otel_spans returned an invalid attribute value. "
                    "Deleting attribute from export. span_name='%s' trace_id='%s' "
                    "span_id='%s' attribute_key='%s' value_type='%s'",
                    span.name,
                    _get_trace_id(span),
                    _get_span_id(span),
                    key,
                    type(value).__name__,
                )
                continue

            masked_attributes[key] = cleaned_attribute

        return masked_attributes

    @staticmethod
    def _clone_span(
        *,
        span: ReadableSpan,
        attributes: Dict[str, AttributeValue],
        events: Optional[Sequence[Event]] = None,
        status: Optional[Status] = None,
    ) -> ReadableSpan:
        return ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=_clone_attributes_with_dropped_count(span, attributes),
            events=_clone_events_with_dropped_count(span, events),
            links=_clone_links_with_dropped_count(span),
            kind=span.kind,
            status=span.status if status is None else status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_info=getattr(span, "_instrumentation_info", None),
            instrumentation_scope=span.instrumentation_scope,
        )


def _create_otel_span_identifier(span: ReadableSpan) -> OtelSpanIdentifier:
    return OtelSpanIdentifier(
        trace_id=_get_trace_id(span),
        span_id=_get_span_id(span),
    )


def _has_valid_span_context(span: ReadableSpan) -> bool:
    context = span.context

    if context is None:
        return False

    is_valid = getattr(context, "is_valid", None)

    if isinstance(is_valid, bool):
        return is_valid

    return bool(
        getattr(context, "trace_id", None) and getattr(context, "span_id", None)
    )


def _create_otel_span_data(
    *,
    span: ReadableSpan,
    attributes: Dict[str, AttributeValue],
    identifier: OtelSpanIdentifier,
) -> OtelSpanData:
    instrumentation_scope = span.instrumentation_scope or getattr(
        span, "_instrumentation_info", None
    )

    return OtelSpanData(
        trace_id=identifier.trace_id,
        span_id=identifier.span_id,
        parent_span_id=_get_parent_span_id(span),
        name=span.name,
        instrumentation_scope_name=instrumentation_scope.name
        if instrumentation_scope
        else None,
        instrumentation_scope_version=instrumentation_scope.version
        if instrumentation_scope
        else None,
        attributes=MappingProxyType(dict(attributes)),
        resource_attributes=MappingProxyType(
            _attributes_dict(span.resource.attributes)
        ),
        status_description=span.status.description,
        events=tuple(
            OtelSpanEventData(
                name=event.name,
                timestamp=event.timestamp,
                attributes=MappingProxyType(_attributes_dict(event.attributes)),
            )
            for event in span.events
        ),
    )


def _attributes_dict(
    attributes: Optional[MappingCollection[str, Any]],
) -> Dict[str, AttributeValue]:
    # The SDK types attribute values as the recursive ``AnyValue``, which also
    # allows bytes, mappings and None. The exporter passes such values through
    # unchanged, so they are treated as opaque ``AttributeValue``s here.
    return cast(Dict[str, AttributeValue], dict(attributes or {}))


def _clean_attribute_value(*, key: str, value: Any) -> Optional[AttributeValue]:
    cleaned_attributes = BoundedAttributes(maxlen=1, immutable=False)

    try:
        cleaned_attributes[key] = value
    except Exception:
        return None

    if key not in cleaned_attributes:
        return None

    return cast(AttributeValue, cleaned_attributes[key])


def _is_valid_attribute_key(key: Any) -> bool:
    return isinstance(key, str) and bool(key)


def _is_attribute_sequence(value: AttributeValue) -> bool:
    return isinstance(value, SequenceCollection) and not isinstance(value, (str, bytes))


def _is_langfuse_metadata_attribute(attribute_key: str) -> bool:
    return any(
        attribute_key == prefix or attribute_key.startswith(f"{prefix}.")
        for prefix in (
            LangfuseOtelSpanAttributes.OBSERVATION_METADATA,
            LangfuseOtelSpanAttributes.TRACE_METADATA,
        )
    )


def _is_base64_data_uri(value: str) -> bool:
    if not value.startswith("data:") or "," not in value:
        return False

    header, _ = value.split(",", 1)

    return header.endswith(";base64")


def _may_contain_serialized_media(value: str) -> bool:
    if "data:" in value or "inline_data" in value or "inlineData" in value:
        return True

    has_media_type_key = (
        '"media_type"' in value or '"mime_type"' in value or '"mimeType"' in value
    )

    return has_media_type_key and '"data"' in value


def _media_reference_string(value: Any) -> Optional[str]:
    if not isinstance(value, LangfuseMedia):
        return None

    return value._reference_string


def _media_upload_failed_marker(content_type: Any) -> str:
    return f"<Upload handling failed for LangfuseMedia of type {content_type}>"


def _get_required_media_processing_identifiers(span: ReadableSpan) -> tuple[str, str]:
    context = span.context

    if context is None:
        raise ValueError("Span context is required for media processing")

    trace_id = getattr(context, "trace_id", None)
    span_id = getattr(context, "span_id", None)

    if not trace_id or not span_id:
        raise ValueError("Trace ID and span ID are required for media processing")

    return format_trace_id(trace_id), format_span_id(span_id)


def _serialize_media_value(value: Any, *, fallback: str) -> str:
    if isinstance(value, str):
        return value

    if isinstance(value, LangfuseMedia):
        return _media_reference_string(value) or _media_upload_failed_marker(
            value._content_type
        )

    try:
        return json.dumps(value, cls=EventSerializer)
    except Exception:
        return fallback


def _clone_attributes_with_dropped_count(
    span: ReadableSpan, attributes: Dict[str, AttributeValue]
) -> BoundedAttributes:
    cloned_attributes = BoundedAttributes(
        maxlen=None,
        attributes=attributes,
        immutable=True,
    )
    cloned_attributes.dropped = span.dropped_attributes

    return cloned_attributes


def _clone_events_with_dropped_count(
    span: ReadableSpan, events: Optional[Sequence[Event]] = None
) -> BoundedList:
    cloned_events: BoundedList = BoundedList(cast(Any, None))
    cloned_events.extend(span.events if events is None else events)
    cloned_events.dropped = span.dropped_events

    return cloned_events


def _clone_links_with_dropped_count(span: ReadableSpan) -> BoundedList:
    cloned_links: BoundedList = BoundedList(cast(Any, None))
    cloned_links.extend(span.links)
    cloned_links.dropped = span.dropped_links

    return cloned_links


def _media_field_for_attribute(
    attribute_key: str,
) -> str:
    if attribute_key in _INPUT_MEDIA_ATTRIBUTE_KEYS or attribute_key.startswith(
        _INPUT_MEDIA_ATTRIBUTE_PREFIXES
    ):
        return "input"

    if attribute_key in _OUTPUT_MEDIA_ATTRIBUTE_KEYS or attribute_key.startswith(
        _OUTPUT_MEDIA_ATTRIBUTE_PREFIXES
    ):
        return "output"

    return "metadata"


def _get_trace_id(span: ReadableSpan) -> str:
    if span.context is None:
        return ""

    return format_trace_id(span.context.trace_id)


def _get_span_id(span: ReadableSpan) -> str:
    if span.context is None:
        return ""

    return format_span_id(span.context.span_id)


def _get_parent_span_id(span: ReadableSpan) -> Optional[str]:
    if span.parent is None:
        return None

    return format_span_id(span.parent.span_id)
