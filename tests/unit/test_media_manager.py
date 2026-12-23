import time
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from langfuse._task_manager.media_manager import MediaManager
from langfuse.api import LangfuseAPI
from langfuse.api.core.api_error import ApiError
from langfuse.media import LangfuseMedia


def _upload_response(status_code: int, text: str = "") -> httpx.Response:
    request = httpx.Request("PUT", "https://example.com/upload")
    return httpx.Response(status_code=status_code, request=request, text=text)


def _upload_job() -> dict:
    return {
        "media_id": "media-id",
        "content_bytes": b"payload",
        "content_type": "image/jpeg",
        "content_length": 7,
        "content_sha256_hash": "sha256hash",
        "trace_id": "trace-id",
        "observation_id": None,
        "dataset_id": None,
        "dataset_item_id": None,
        "field": "input",
    }


def test_media_upload_retries_on_retryable_http_status():
    media_api = Mock()
    media_api.get_upload_url.return_value = SimpleNamespace(
        upload_url="https://example.com/upload",
        media_id="media-id",
    )
    media_api.patch.return_value = None

    httpx_client = Mock()
    httpx_client.put.side_effect = [
        _upload_response(503, "temporary failure"),
        _upload_response(200, "ok"),
    ]

    manager = MediaManager(
        api_client=SimpleNamespace(media=media_api),
        httpx_client=httpx_client,
        media_upload_queue=Queue(),
        max_retries=3,
    )

    manager._process_upload_media_job(data=_upload_job())

    assert httpx_client.put.call_count == 2
    media_api.patch.assert_called_once()
    assert media_api.patch.call_args.kwargs["upload_http_status"] == 200


def test_media_upload_gives_up_on_non_retryable_http_status():
    media_api = Mock()
    media_api.get_upload_url.return_value = SimpleNamespace(
        upload_url="https://example.com/upload",
        media_id="media-id",
    )
    media_api.patch.return_value = None

    httpx_client = Mock()
    httpx_client.put.return_value = _upload_response(403, "forbidden")

    manager = MediaManager(
        api_client=SimpleNamespace(media=media_api),
        httpx_client=httpx_client,
        media_upload_queue=Queue(),
        max_retries=3,
    )

    with pytest.raises(httpx.HTTPStatusError):
        manager._process_upload_media_job(data=_upload_job())

    assert httpx_client.put.call_count == 1
    media_api.patch.assert_called_once()
    assert media_api.patch.call_args.kwargs["upload_http_status"] == 403


def test_find_and_process_media_sse_done_passes_through():
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    data = "data: [DONE]"
    result = manager._find_and_process_media(
        data=data, trace_id="trace-id", observation_id=None, field="output"
    )

    assert result == data
    assert queue.empty()


def test_find_and_process_media_sse_json_payload_passes_through():
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    plain_sse = 'data: {"choices": [{"delta": {"content": "hello"}}]}'
    result = manager._find_and_process_media(
        data=plain_sse, trace_id="trace-id", observation_id=None, field="output"
    )
    assert result == plain_sse

    tricky_sse = 'data: {"text": "what is ;base64 encoding?", "count": 1}'
    result = manager._find_and_process_media(
        data=tricky_sse, trace_id="trace-id", observation_id=None, field="output"
    )
    assert result == tricky_sse
    assert queue.empty()


def test_find_and_process_media_valid_base64_uri_is_processed():
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    valid_base64_data_uri = (
        "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/4QBARXhpZgAA"
    )
    result = manager._find_and_process_media(
        data=valid_base64_data_uri,
        trace_id="trace-id",
        observation_id=None,
        field="input",
    )

    assert isinstance(result, LangfuseMedia)
    assert not queue.empty()


def test_upload_media_sync_rejects_invalid_media():
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=Queue(),
    )
    media = LangfuseMedia()

    with pytest.raises(ValueError, match="Cannot upload invalid LangfuseMedia"):
        manager._upload_media_sync(media=media)


def test_find_and_process_media_data_uri_without_comma_passes_through():
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    data = "data:image/png;base64"
    result = manager._find_and_process_media(
        data=data, trace_id="trace-id", observation_id=None, field="input"
    )

    assert result == data
    assert queue.empty()


def test_find_and_process_media_non_base64_data_uri_passes_through():
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    data = "data:text/plain,hello world"
    result = manager._find_and_process_media(
        data=data, trace_id="trace-id", observation_id=None, field="input"
    )

    assert result == data
    assert queue.empty()


def test_find_and_process_media_sse_in_nested_structure_passes_through():
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    data = [
        {"role": "assistant", "content": "data: [DONE]"},
        {"role": "user", "content": "data: hello"},
    ]
    result = manager._find_and_process_media(
        data=data, trace_id="trace-id", observation_id=None, field="output"
    )

    assert result == data
    assert queue.empty()


def test_find_and_process_media_gemini_inline_data_is_processed():
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    data = {
        "inline_data": {
            "mime_type": "image/jpeg",
            "data": "/9j/4AAQSkZJRgABAQAAAQABAAD/4QBARXhpZgAA",
        }
    }
    result = manager._find_and_process_media(
        data=data, trace_id="trace-id", observation_id=None, field="input"
    )

    assert isinstance(result["inline_data"]["data"], LangfuseMedia)
    assert not queue.empty()


def test_find_and_process_media_gemini_inline_data_camel_case_is_processed():
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    data = {
        "inlineData": {
            "mimeType": "image/png",
            "data": "iVBORw0KGgo=",
        }
    }
    result = manager._find_and_process_media(
        data=data, trace_id="trace-id", observation_id=None, field="input"
    )

    assert isinstance(result["inlineData"]["data"], LangfuseMedia)
    assert not queue.empty()


@pytest.mark.parametrize("inline_data_value", [b"image-bytes", 123, {"raw": "data"}])
def test_find_and_process_media_gemini_inline_data_non_string_data_passes_through(
    inline_data_value,
):
    queue = Queue()
    manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=queue,
    )

    data = {
        "inline_data": {
            "mime_type": "image/jpeg",
            "data": inline_data_value,
        }
    }
    result = manager._find_and_process_media(
        data=data, trace_id="trace-id", observation_id=None, field="input"
    )

    assert result == data
    assert queue.empty()


_BASE64_BLOCKS = [
    pytest.param({"type": "base64", "media_type": "image/png"}, id="anthropic"),
    pytest.param({"type": "media", "mime_type": "image/png"}, id="vertex"),
]


@pytest.mark.parametrize("block", _BASE64_BLOCKS)
@pytest.mark.parametrize("data", [None, 123, {"raw": "data"}])
def test_find_and_process_media_base64_block_non_string_data_passes_through(
    block, data
):
    queue = Queue()
    manager = MediaManager(
        api_client=Mock(), httpx_client=Mock(), media_upload_queue=queue
    )
    payload = {**block, "data": data}

    result = manager._find_and_process_media(
        data=payload, trace_id="trace-id", observation_id=None, field="input"
    )

    assert result == payload
    assert queue.empty()


@pytest.mark.parametrize("block", _BASE64_BLOCKS)
def test_find_and_process_media_base64_block_uploads_raw_bytes(block):
    queue = Queue()
    manager = MediaManager(
        api_client=Mock(), httpx_client=Mock(), media_upload_queue=queue
    )
    payload = {**block, "data": b"image-bytes"}

    result = manager._find_and_process_media(
        data=payload, trace_id="trace-id", observation_id=None, field="input"
    )

    assert isinstance(result["data"], LangfuseMedia)
    assert payload["data"] == b"image-bytes"
    job = queue.get_nowait()
    assert job["content_bytes"] == b"image-bytes"
    assert job["content_type"] == "image/png"


@pytest.mark.parametrize("block", _BASE64_BLOCKS)
def test_find_and_process_media_base64_block_uploads_langfuse_media(block):
    queue = Queue()
    manager = MediaManager(
        api_client=Mock(), httpx_client=Mock(), media_upload_queue=queue
    )
    media = LangfuseMedia(content_bytes=b"image-bytes", content_type="image/png")

    result = manager._find_and_process_media(
        data={**block, "data": media},
        trace_id="trace-id",
        observation_id=None,
        field="input",
    )

    assert result["data"] is media
    assert queue.qsize() == 1


@pytest.mark.parametrize("status_code", [429, 503])
def test_media_api_calls_do_not_multiply_client_retries(monkeypatch, status_code):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status_code, json={})

    api_client = LangfuseAPI(
        base_url="http://test-host",
        username="pk",
        password="sk",
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    manager = MediaManager(
        api_client=api_client,
        httpx_client=Mock(),
        media_upload_queue=Queue(),
        max_retries=3,
    )

    with pytest.raises(ApiError):
        manager._process_upload_media_job(data=_upload_job())

    # max_retries=3 means 3 attempts in total, with no nested client retries
    assert len(requests) == 3


def test_media_api_calls_share_one_retry_budget_across_failure_kinds(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) % 2 == 0:
            raise httpx.ConnectError("connection reset", request=request)

        return httpx.Response(429, json={})

    api_client = LangfuseAPI(
        base_url="http://test-host",
        username="pk",
        password="sk",
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    manager = MediaManager(
        api_client=api_client,
        httpx_client=Mock(),
        media_upload_queue=Queue(),
        max_retries=3,
    )

    with pytest.raises(ApiError):
        manager._process_upload_media_job(data=_upload_job())

    assert len(requests) == 3
