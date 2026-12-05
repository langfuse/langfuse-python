import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from openai.types.chat import ChatCompletion
from openai.types.responses import ParsedResponseOutputMessage, ParsedResponseOutputText
from pydantic import BaseModel

import langfuse.openai as lf_openai_module
from langfuse._client.attributes import LangfuseOtelSpanAttributes
from langfuse.media import LangfuseMedia
from langfuse.openai import openai as lf_openai


class DummySyncResponse:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class DummyAsyncResponse:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class DummyOpenAIStream(lf_openai.Stream):
    def __init__(self, items, response) -> None:
        self.response = response
        self._iterator = iter(items)


class DummyOpenAIAsyncStream(lf_openai.AsyncStream):
    def __init__(self, items, response) -> None:
        self.response = response
        self._iterator = self._stream(items)

    async def _stream(self, items):
        for item in items:
            yield item


class DummyGeneration:
    def __init__(self) -> None:
        self.end_calls = 0

    def update(self, **kwargs):
        return self

    def end(self) -> None:
        self.end_calls += 1


class DummyFallbackAsyncResponse:
    def __init__(self) -> None:
        self.close_calls = 0
        self.aclose_calls = 0

    async def close(self) -> None:
        self.close_calls += 1

    async def aclose(self) -> None:
        self.aclose_calls += 1


def _make_chat_stream_chunks():
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4)

    return [
        SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role="assistant",
                        content="2",
                        function_call=None,
                        tool_calls=None,
                    ),
                    finish_reason=None,
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role=None,
                        content=None,
                        function_call=None,
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        ),
    ]


def _make_chat_stream_chunks_with_trailing_content_filter_chunk():
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4)

    return [
        SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role="assistant",
                        content="2",
                        function_call=None,
                        tool_calls=None,
                    ),
                    finish_reason=None,
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role=None,
                        content=None,
                        function_call=None,
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        ),
        SimpleNamespace(
            model="",
            choices=[
                SimpleNamespace(
                    delta=None,
                    finish_reason=None,
                    content_filter_offsets={
                        "check_offset": 44,
                        "start_offset": 44,
                        "end_offset": 121,
                    },
                    content_filter_results={
                        "hate": {"filtered": False, "severity": "safe"},
                        "self_harm": {"filtered": False, "severity": "safe"},
                        "sexual": {"filtered": False, "severity": "safe"},
                        "violence": {"filtered": False, "severity": "safe"},
                    },
                )
            ],
            usage=None,
        ),
    ]


def _make_chat_stream_chunks_with_content_before_tool_call():
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    return [
        SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role="assistant",
                        content="\n\n",
                        function_call=None,
                        tool_calls=None,
                    ),
                    finish_reason=None,
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role=None,
                        content=None,
                        function_call=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_weather",
                                type="function",
                                function=SimpleNamespace(
                                    name="get_weather",
                                    arguments='{"city"',
                                ),
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role=None,
                        content=None,
                        function_call=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                type=None,
                                function=SimpleNamespace(
                                    name=None,
                                    arguments=': "Berlin"}',
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=usage,
        ),
    ]


def _make_single_chunk_stream():
    return SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    role="assistant",
                    content="2",
                    function_call=None,
                    tool_calls=None,
                ),
                finish_reason="stop",
            )
        ],
        usage=None,
    )


def test_chat_completion_audio_preserves_provider_response(
    langfuse_memory_client, get_span, json_attr
):
    encoded_audio = base64.b64encode(b"audio bytes").decode()
    response = ChatCompletion.model_validate(
        {
            "id": "audio-response",
            "object": "chat.completion",
            "created": 0,
            "model": "test-audio",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "audio": {
                            "id": "audio-test",
                            "data": encoded_audio,
                            "expires_at": 1,
                            "transcript": "hello",
                        },
                    },
                }
            ],
        }
    )
    original = response.model_dump_json()
    openai_client = lf_openai.OpenAI(api_key="test")
    with (
        patch.object(openai_client.chat.completions, "_post", return_value=response),
        patch.object(
            langfuse_memory_client._resources._media_manager,
            "_process_upload_media_job",
        ),
    ):
        result = openai_client.chat.completions.create(
            name="unit-openai-audio",
            model="test-audio",
            messages=[{"role": "user", "content": "Say hello"}],
            modalities=["text", "audio"],
            audio={"voice": "alloy", "format": "wav"},
        )
        langfuse_memory_client.flush()

    assert result is response
    assert result.model_dump_json() == original
    assert base64.b64decode(result.choices[0].message.audio.data) == b"audio bytes"
    output = json_attr(
        get_span("unit-openai-audio"), LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT
    )
    assert output["audio"]["transcript"] == "hello"
    assert (
        LangfuseMedia.parse_reference_string(output["audio"]["data"])["content_type"]
        == "audio/wav"
    )


def test_chat_completion_exports_generation_span(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content="2",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
    )

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        result = openai_client.chat.completions.create(
            name="unit-openai-chat",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            metadata={"suite": "unit"},
        )

    assert result is response

    langfuse_memory_client.flush()
    span = get_span("unit-openai-chat")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE] == "generation"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-4o-mini"
    )
    assert span.attributes["langfuse.observation.metadata.suite"] == '"unit"'
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_INPUT) == [
        {"role": "user", "content": "1 + 1 = ?"}
    ]
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT) == {
        "role": "assistant",
        "content": "2",
    }
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS) == {
        "temperature": 0,
        "max_tokens": "Infinity",
        "top_p": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
    }
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


def test_chat_completion_does_not_consume_messages_iterator(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = ChatCompletion.model_validate(
        {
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
        }
    )
    messages = [{"role": "user", "content": "hello"}]

    with patch.object(
        openai_client.chat.completions, "_post", return_value=response
    ) as post:
        openai_client.chat.completions.create(
            name="unit-openai-iterator",
            model="gpt-4o-mini",
            messages=(message for message in messages),
        )

    assert post.call_args.kwargs["body"]["messages"] == messages

    langfuse_memory_client.flush()
    span = get_span("unit-openai-iterator")
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_INPUT) == messages


def test_chat_completion_with_none_choices_does_not_crash(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = SimpleNamespace(
        model="gpt-4o-mini",
        choices=None,
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
    )

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        result = openai_client.chat.completions.create(
            name="unit-openai-chat-none-choices",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
        )

    assert result is response

    langfuse_memory_client.flush()
    span = get_span("unit-openai-chat-none-choices")

    assert LangfuseOtelSpanAttributes.OBSERVATION_LEVEL not in span.attributes
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-4o-mini"
    )
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


def test_openai_stream_with_none_choices_chunk_does_not_crash(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    chunks_with_none_choices = [
        SimpleNamespace(model="gpt-4o-mini", choices=None, usage=None),
        *_make_chat_stream_chunks(),
    ]
    raw_stream = DummyOpenAIStream(chunks_with_none_choices, DummySyncResponse())

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = openai_client.chat.completions.create(
            name="unit-openai-stream-none-choices",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            stream=True,
        )

    chunks = list(stream)
    stream.close()

    assert len(chunks) == 3

    langfuse_memory_client.flush()
    span = get_span("unit-openai-stream-none-choices")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"
    assert span.attributes["langfuse.observation.metadata.finish_reason"] == '"stop"'


def test_streaming_chat_completion_preserves_tool_calls_after_content():
    model, completion, usage, metadata, _service_tier = (
        lf_openai_module._extract_streamed_openai_response(
            SimpleNamespace(type="chat"),
            _make_chat_stream_chunks_with_content_before_tool_call(),
        )
    )

    assert model == "gpt-4o-mini"
    assert completion == {
        "role": "assistant",
        "content": "\n\n",
        "tool_calls": [
            {
                "id": "call_weather",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "Berlin"}',
                },
            }
        ],
    }
    assert usage.prompt_tokens == 10
    assert metadata == {"finish_reason": "tool_calls"}


def test_response_api_output_serializes_openai_parsed_response_objects():
    class ParsedOutput(BaseModel):
        name: str

    _, completion, _, _ = lf_openai_module._get_langfuse_data_from_default_response(
        SimpleNamespace(type="chat", object="Responses"),
        {
            "model": "gpt-4.1-mini",
            "output": [
                ParsedResponseOutputMessage(
                    id="msg_1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[
                        ParsedResponseOutputText(
                            annotations=[],
                            text='{"name":"dave"}',
                            type="output_text",
                            parsed=ParsedOutput(name="dave"),
                        )
                    ],
                )
            ],
            "usage": None,
        },
    )

    assert completion == {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [
            {
                "annotations": [],
                "text": '{"name":"dave"}',
                "type": "output_text",
                "logprobs": None,
                "parsed": {"name": "dave"},
            }
        ],
        "phase": None,
    }


def test_streaming_chat_completion_exports_ttft(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4)

    def fake_stream():
        yield SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role="assistant",
                        content="2",
                        function_call=None,
                        tool_calls=None,
                    ),
                    finish_reason=None,
                )
            ],
            usage=None,
        )
        yield SimpleNamespace(
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        role=None,
                        content=None,
                        function_call=None,
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )

    with patch.object(
        openai_client.chat.completions, "_post", return_value=fake_stream()
    ):
        stream = openai_client.chat.completions.create(
            name="unit-openai-stream",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            stream=True,
        )
        chunks = list(stream)

    assert len(chunks) == 2

    langfuse_memory_client.flush()
    span = get_span("unit-openai-stream")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_COMPLETION_START_TIME]
        is not None
    )
    assert span.attributes["langfuse.observation.metadata.finish_reason"] == '"stop"'
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


def test_chat_completion_error_marks_generation_error(langfuse_memory_client, get_span):
    openai_client = lf_openai.OpenAI(api_key="test")

    with patch.object(
        openai_client.chat.completions,
        "_post",
        side_effect=RuntimeError("boom"),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            openai_client.chat.completions.create(
                name="unit-openai-error",
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "explode"}],
                temperature=0,
            )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-error")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_LEVEL] == "ERROR"
    assert (
        "boom" in span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_STATUS_MESSAGE]
    )
    assert LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT not in span.attributes


def test_openai_stream_preserves_original_stream_contract(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    raw_response = DummySyncResponse()
    raw_stream = DummyOpenAIStream(_make_chat_stream_chunks(), raw_response)

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = openai_client.chat.completions.create(
            name="unit-openai-native-stream",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            stream=True,
        )

    assert stream is raw_stream
    assert isinstance(stream, lf_openai.Stream)
    assert stream.response is raw_response

    chunks = list(stream)
    stream.close()

    assert len(chunks) == 2
    assert raw_response.closed is True

    langfuse_memory_client.flush()
    span = get_span("unit-openai-native-stream")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_COMPLETION_START_TIME]
        is not None
    )
    assert span.attributes["langfuse.observation.metadata.finish_reason"] == '"stop"'
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


def test_openai_stream_handles_trailing_azure_content_filter_chunk(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    raw_stream = DummyOpenAIStream(
        _make_chat_stream_chunks_with_trailing_content_filter_chunk(),
        DummySyncResponse(),
    )

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = openai_client.chat.completions.create(
            name="unit-openai-native-stream-azure-filter",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            stream=True,
        )

    chunks = list(stream)
    stream.close()

    assert len(chunks) == 3

    langfuse_memory_client.flush()
    span = get_span("unit-openai-native-stream-azure-filter")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"
    assert span.attributes["langfuse.observation.metadata.finish_reason"] == '"stop"'
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


def test_openai_stream_break_still_finalizes_generation(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    raw_response = DummySyncResponse()
    raw_stream = DummyOpenAIStream(_make_chat_stream_chunks(), raw_response)

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = openai_client.chat.completions.create(
            name="unit-openai-native-stream-break",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            stream=True,
        )

    for chunk in stream:
        assert chunk.choices[0].delta.content == "2"
        break

    assert raw_response.closed is False

    langfuse_memory_client.flush()
    span = get_span("unit-openai-native-stream-break")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_COMPLETION_START_TIME]
        is not None
    )


@pytest.mark.asyncio
async def test_async_chat_completion_exports_generation_span(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.AsyncOpenAI(api_key="test")
    response = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content="async result",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        result = await openai_client.chat.completions.create(
            name="unit-openai-async",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0,
        )

    assert result is response

    langfuse_memory_client.flush()
    span = get_span("unit-openai-async")

    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT) == {
        "role": "assistant",
        "content": "async result",
    }
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }


@pytest.mark.asyncio
async def test_openai_async_stream_preserves_original_stream_contract(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.AsyncOpenAI(api_key="test")
    raw_response = DummyAsyncResponse()
    raw_stream = DummyOpenAIAsyncStream(_make_chat_stream_chunks(), raw_response)

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = await openai_client.chat.completions.create(
            name="unit-openai-native-async-stream",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            stream=True,
        )

    assert stream is raw_stream
    assert isinstance(stream, lf_openai.AsyncStream)
    assert stream.response is raw_response
    assert hasattr(stream, "aclose")

    chunks = []
    async for chunk in stream:
        chunks.append(chunk)

    await stream.aclose()

    assert len(chunks) == 2
    assert raw_response.closed is True

    langfuse_memory_client.flush()
    span = get_span("unit-openai-native-async-stream")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_COMPLETION_START_TIME]
        is not None
    )
    assert span.attributes["langfuse.observation.metadata.finish_reason"] == '"stop"'
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


@pytest.mark.asyncio
async def test_openai_async_stream_supports_anext(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.AsyncOpenAI(api_key="test")
    raw_stream = DummyOpenAIAsyncStream(
        _make_chat_stream_chunks(), DummyAsyncResponse()
    )

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = await openai_client.chat.completions.create(
            name="unit-openai-native-async-anext",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            stream=True,
        )

    first = await stream.__anext__()
    second = await stream.__anext__()

    assert first.choices[0].delta.content == "2"
    assert second.choices[0].finish_reason == "stop"

    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()

    langfuse_memory_client.flush()
    span = get_span("unit-openai-native-async-anext")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_COMPLETION_START_TIME]
        is not None
    )
    assert span.attributes["langfuse.observation.metadata.finish_reason"] == '"stop"'
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "total_tokens": 4,
    }


@pytest.mark.asyncio
async def test_openai_async_stream_break_still_finalizes_generation(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.AsyncOpenAI(api_key="test")
    raw_stream = DummyOpenAIAsyncStream(
        _make_chat_stream_chunks(), DummyAsyncResponse()
    )

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = await openai_client.chat.completions.create(
            name="unit-openai-native-async-stream-break",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            stream=True,
        )

    async for chunk in stream:
        assert chunk.choices[0].delta.content == "2"
        break

    # Async generator finalizers are scheduled across event-loop turns.
    for _ in range(5):
        await asyncio.sleep(0)

    langfuse_memory_client.flush()
    span = get_span("unit-openai-native-async-stream-break")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"
    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_COMPLETION_START_TIME]
        is not None
    )


def test_fallback_sync_stream_finalizes_once():
    resource = SimpleNamespace(object="Completions", type="chat")
    generation = DummyGeneration()

    def fallback_stream():
        yield _make_single_chunk_stream()

    wrapper = lf_openai_module.LangfuseResponseGeneratorSync(
        resource=resource,
        response=fallback_stream(),
        generation=generation,
    )

    list(wrapper)

    with pytest.raises(StopIteration):
        next(wrapper)

    assert generation.end_calls == 1


def test_fallback_sync_stream_exit_finalizes_once():
    resource = SimpleNamespace(object="Completions", type="chat")
    generation = DummyGeneration()

    def fallback_stream():
        yield _make_single_chunk_stream()

    wrapper = lf_openai_module.LangfuseResponseGeneratorSync(
        resource=resource,
        response=fallback_stream(),
        generation=generation,
    )

    wrapper.__exit__(None, None, None)

    assert generation.end_calls == 1


@pytest.mark.asyncio
async def test_fallback_async_stream_finalizes_once():
    resource = SimpleNamespace(object="Completions", type="chat")
    generation = DummyGeneration()

    async def fallback_stream():
        yield _make_single_chunk_stream()

    wrapper = lf_openai_module.LangfuseResponseGeneratorAsync(
        resource=resource,
        response=fallback_stream(),
        generation=generation,
    )

    async for _ in wrapper:
        pass

    with pytest.raises(StopAsyncIteration):
        await wrapper.__anext__()

    assert generation.end_calls == 1


@pytest.mark.asyncio
async def test_fallback_async_stream_close_and_exit_finalize_once():
    resource = SimpleNamespace(object="Completions", type="chat")
    generation = DummyGeneration()
    response = DummyFallbackAsyncResponse()

    wrapper = lf_openai_module.LangfuseResponseGeneratorAsync(
        resource=resource,
        response=response,
        generation=generation,
    )

    await wrapper.close()
    await wrapper.__aexit__(None, None, None)

    assert generation.end_calls == 1
    assert response.close_calls == 1
    assert response.aclose_calls == 1


@pytest.mark.asyncio
async def test_fallback_async_stream_aclose_finalizes_once():
    resource = SimpleNamespace(object="Completions", type="chat")
    generation = DummyGeneration()

    async def fallback_stream():
        yield _make_single_chunk_stream()

    wrapper = lf_openai_module.LangfuseResponseGeneratorAsync(
        resource=resource,
        response=fallback_stream(),
        generation=generation,
    )

    await wrapper.aclose()

    assert generation.end_calls == 1


def test_embedding_exports_dimensions_and_count(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = SimpleNamespace(
        model="text-embedding-3-small",
        data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])],
        usage=SimpleNamespace(prompt_tokens=2, total_tokens=2),
    )

    with patch.object(openai_client.embeddings, "_post", return_value=response):
        result = openai_client.embeddings.create(
            name="unit-openai-embedding",
            model="text-embedding-3-small",
            input="hello world",
        )

    assert result is response

    langfuse_memory_client.flush()
    span = get_span("unit-openai-embedding")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE] == "embedding"
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT) == {
        "dimensions": 3,
        "count": 1,
    }
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS) == {
        "input": 2
    }


def _make_chat_response(**extra_response_fields):
    return SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content="2",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
        **extra_response_fields,
    )


def test_chat_completion_captures_request_service_tier(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-service-tier-request",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            service_tier="flex",
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-service-tier-request")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert model_parameters["service_tier"] == "flex"
    assert model_parameters["temperature"] == 0


def test_chat_completion_service_tier_not_given_is_absent(
    langfuse_memory_client, get_span, json_attr
):
    from openai._types import NOT_GIVEN

    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-service-tier-not-given",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            service_tier=NOT_GIVEN,
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-service-tier-not-given")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert "service_tier" not in model_parameters


def test_chat_completion_service_tier_absent_by_default(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-service-tier-absent",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-service-tier-absent")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert "service_tier" not in model_parameters


def test_chat_completion_response_service_tier_overrides_request(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response(service_tier="default")

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-service-tier-override",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            service_tier="auto",
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-service-tier-override")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    # Response value is authoritative: it reflects the tier actually used.
    assert model_parameters["service_tier"] == "default"
    # Request-side model parameters must be preserved (merge, not clobber).
    assert model_parameters["temperature"] == 0
    assert model_parameters["top_p"] == 1


@pytest.mark.asyncio
async def test_async_chat_completion_response_service_tier_overrides_request(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.AsyncOpenAI(api_key="test")
    response = _make_chat_response(service_tier="priority")

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        await openai_client.chat.completions.create(
            name="unit-openai-async-service-tier-override",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            service_tier="auto",
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-async-service-tier-override")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert model_parameters["service_tier"] == "priority"
    assert model_parameters["temperature"] == 0


def test_openai_stream_captures_service_tier_from_chunks(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    chunks = _make_chat_stream_chunks()
    for chunk in chunks:
        chunk.service_tier = "default"
    raw_stream = DummyOpenAIStream(chunks, DummySyncResponse())

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = openai_client.chat.completions.create(
            name="unit-openai-stream-service-tier",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            service_tier="auto",
            stream=True,
        )

    list(stream)
    stream.close()

    langfuse_memory_client.flush()
    span = get_span("unit-openai-stream-service-tier")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert model_parameters["service_tier"] == "default"
    assert model_parameters["temperature"] == 0


@pytest.mark.asyncio
async def test_openai_async_stream_captures_service_tier_from_chunks(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.AsyncOpenAI(api_key="test")
    chunks = _make_chat_stream_chunks()
    for chunk in chunks:
        chunk.service_tier = "flex"
    raw_stream = DummyOpenAIAsyncStream(chunks, DummyAsyncResponse())

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = await openai_client.chat.completions.create(
            name="unit-openai-async-stream-service-tier",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            temperature=0,
            stream=True,
        )

    async for _ in stream:
        pass

    await stream.aclose()

    langfuse_memory_client.flush()
    span = get_span("unit-openai-async-stream-service-tier")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert model_parameters["service_tier"] == "flex"
    assert model_parameters["temperature"] == 0


def test_chat_completion_captures_reasoning_parameters(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-reasoning-params",
            model="gpt-5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            reasoning_effort="minimal",
            verbosity="low",
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-reasoning-params")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert model_parameters["reasoning_effort"] == "minimal"
    assert model_parameters["verbosity"] == "low"


def test_chat_completion_reasoning_parameters_absent_by_default(
    langfuse_memory_client, get_span, json_attr
):
    from openai._types import NOT_GIVEN

    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-reasoning-params-absent",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            reasoning_effort=NOT_GIVEN,
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-reasoning-params-absent")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert "reasoning_effort" not in model_parameters
    assert "verbosity" not in model_parameters


def test_responses_kwargs_capture_reasoning_parameters():
    data = lf_openai_module._get_langfuse_data_from_kwargs(
        SimpleNamespace(type="chat", object="Responses"),
        {
            "model": "gpt-5",
            "input": "1 + 1 = ?",
            "reasoning": {"effort": "high", "summary": "auto"},
            "text": {"verbosity": "high", "format": {"type": "text"}},
            "max_output_tokens": 256,
        },
    )

    model_parameters = data["model_parameters"]
    assert model_parameters["reasoning_effort"] == "high"
    assert model_parameters["reasoning_summary"] == "auto"
    assert model_parameters["verbosity"] == "high"
    assert model_parameters["max_output_tokens"] == 256
    assert "max_tokens" not in model_parameters


def test_embedding_model_parameters_do_not_include_service_tier(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = SimpleNamespace(
        model="text-embedding-3-small",
        data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])],
        usage=SimpleNamespace(prompt_tokens=2, total_tokens=2),
    )

    with patch.object(openai_client.embeddings, "_post", return_value=response):
        openai_client.embeddings.create(
            name="unit-openai-embedding-no-service-tier",
            model="text-embedding-3-small",
            input="hello world",
            dimensions=3,
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-embedding-no-service-tier")

    model_parameters = json_attr(
        span, LangfuseOtelSpanAttributes.OBSERVATION_MODEL_PARAMETERS
    )
    assert model_parameters == {"dimensions": 3}


def test_default_response_extraction_returns_service_tier():
    (
        model,
        _completion,
        _usage,
        service_tier,
    ) = lf_openai_module._get_langfuse_data_from_default_response(
        SimpleNamespace(type="chat", object="Responses"),
        {
            "model": "gpt-4.1-mini",
            "output": [],
            "usage": None,
            "service_tier": "flex",
        },
    )

    assert model == "gpt-4.1-mini"
    assert service_tier == "flex"


def test_streamed_response_api_extraction_returns_service_tier():
    final_response = SimpleNamespace(
        model="gpt-4.1-mini",
        output=[],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2),
        service_tier="priority",
        created_at=1700000000,
        text=None,
    )
    chunks = [
        SimpleNamespace(type="response.completed", response=final_response),
    ]

    (
        model,
        _completion,
        _usage,
        _metadata,
        service_tier,
    ) = lf_openai_module._extract_streamed_response_api_response(chunks)

    assert model == "gpt-4.1-mini"
    assert service_tier == "priority"


def _chat_completion_payload():
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "2"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 1,
            "total_tokens": 11,
            "prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 0},
        },
    }


def _chat_completion_chunk_sse_body():
    return (
        'data: {"id":"chatcmpl-test","object":"chat.completion.chunk",'
        '"created":1700000000,"model":"gpt-4o-mini-2024-07-18",'
        '"choices":[{"index":0,"delta":{"role":"assistant","content":"2"},'
        '"finish_reason":null}]}\n\n'
        "data: [DONE]\n\n"
    )


def _mock_transport_openai_client(async_client: bool = False):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if b'"stream": true' in request.content or b'"stream":true' in request.content:
            return httpx.Response(
                200,
                content=_chat_completion_chunk_sse_body().encode(),
                headers={"content-type": "text/event-stream"},
            )

        return httpx.Response(200, json=_chat_completion_payload())

    if async_client:
        return lf_openai.AsyncOpenAI(
            api_key="test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )

    return lf_openai.OpenAI(
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_with_raw_response_chat_completion_captures_output_and_usage(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = _mock_transport_openai_client()

    raw_response = openai_client.chat.completions.with_raw_response.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "1 + 1 = ?"}],
    )

    parsed = raw_response.parse()
    assert parsed.choices[0].message.content == "2"

    langfuse_memory_client.flush()
    span = get_span("OpenAI-generation")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE] == "generation"
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT) == {
        "role": "assistant",
        "content": "2",
    }

    usage = json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS)
    assert usage["prompt_tokens"] == 10
    assert usage["completion_tokens"] == 1
    assert usage["total_tokens"] == 11
    assert usage["prompt_tokens_details"] == {"cached_tokens": 4, "audio_tokens": 0}


@pytest.mark.asyncio
async def test_async_with_raw_response_chat_completion_captures_output_and_usage(
    langfuse_memory_client, get_span, json_attr
):
    openai_client = _mock_transport_openai_client(async_client=True)

    raw_response = await openai_client.chat.completions.with_raw_response.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "1 + 1 = ?"}],
    )

    parsed = raw_response.parse()
    assert parsed.choices[0].message.content == "2"

    langfuse_memory_client.flush()
    span = get_span("OpenAI-generation")

    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT) == {
        "role": "assistant",
        "content": "2",
    }

    usage = json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_USAGE_DETAILS)
    assert usage["prompt_tokens_details"] == {"cached_tokens": 4, "audio_tokens": 0}


def test_with_raw_response_skip_flag_disables_instrumentation(
    langfuse_memory_client, memory_exporter, get_span, monkeypatch
):
    monkeypatch.setenv("LANGFUSE_OPENAI_SKIP_RAW_RESPONSES", "True")
    openai_client = _mock_transport_openai_client()

    raw_response = openai_client.chat.completions.with_raw_response.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "1 + 1 = ?"}],
    )
    assert raw_response.parse().choices[0].message.content == "2"

    langfuse_memory_client.flush()
    assert all(
        span.name != "OpenAI-generation"
        for span in memory_exporter.get_finished_spans()
    )

    openai_client.chat.completions.create(
        name="unit-openai-direct-with-skip-flag",
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "1 + 1 = ?"}],
    )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-direct-with-skip-flag")
    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE] == "generation"


def test_with_raw_response_streaming_passes_through_untraced(
    langfuse_memory_client, memory_exporter
):
    openai_client = _mock_transport_openai_client()

    raw_response = openai_client.chat.completions.with_raw_response.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "1 + 1 = ?"}],
        stream=True,
    )

    chunks = list(raw_response.parse())
    assert chunks[0].choices[0].delta.content == "2"

    langfuse_memory_client.flush()
    assert all(
        span.name != "OpenAI-generation"
        for span in memory_exporter.get_finished_spans()
    )


def test_responses_create_does_not_consume_input_iterator(
    langfuse_memory_client, get_span, json_attr
):
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "model": "gpt-4o-mini",
                "status": "completed",
                "output": [],
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    openai_client = lf_openai.OpenAI(
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    messages = [{"role": "user", "content": "hello"}]

    openai_client.responses.create(
        name="unit-responses-iterator",
        model="gpt-4o-mini",
        input=(message for message in messages),
    )

    assert sent == [messages]

    langfuse_memory_client.flush()
    span = get_span("unit-responses-iterator")
    assert json_attr(span, LangfuseOtelSpanAttributes.OBSERVATION_INPUT) == messages


# `langfuse_model` lets callers record a canonical model name, e.g. when Azure
# OpenAI requires the deployment name as the request `model`.


def test_chat_completion_without_langfuse_model_uses_response_model(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()
    response.model = "gpt-5.5-2026-01-01"

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-model-default",
            model="my-azure-deployment",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-model-default")

    assert (
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL]
        == "gpt-5.5-2026-01-01"
    )


def test_chat_completion_langfuse_model_overrides_request_and_response_model(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()
    response.model = "gpt-5.5-2026-01-01"

    with patch.object(
        openai_client.chat.completions, "_post", return_value=response
    ) as post:
        result = openai_client.chat.completions.create(
            name="unit-openai-langfuse-model",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
        )

    assert result is response
    # The override is Langfuse-only and must not reach the provider request.
    request_body = post.call_args.kwargs["body"]
    assert "langfuse_model" not in request_body
    assert request_body["model"] == "my-azure-deployment"

    langfuse_memory_client.flush()
    span = get_span("unit-openai-langfuse-model")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-5.5"


@pytest.mark.asyncio
async def test_async_chat_completion_langfuse_model_overrides_response_model(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.AsyncOpenAI(api_key="test")
    response = _make_chat_response()
    response.model = "gpt-5.5-2026-01-01"

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        await openai_client.chat.completions.create(
            name="unit-openai-async-langfuse-model",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-async-langfuse-model")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-5.5"


def test_openai_stream_langfuse_model_overrides_chunk_model(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    raw_stream = DummyOpenAIStream(_make_chat_stream_chunks(), DummySyncResponse())

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = openai_client.chat.completions.create(
            name="unit-openai-stream-langfuse-model",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            stream=True,
        )
        list(stream)
        stream.close()

    langfuse_memory_client.flush()
    span = get_span("unit-openai-stream-langfuse-model")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-5.5"
    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT] == "2"


def test_generator_stream_langfuse_model_overrides_chunk_model(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")

    with patch.object(
        openai_client.chat.completions,
        "_post",
        return_value=(chunk for chunk in _make_chat_stream_chunks()),
    ):
        stream = openai_client.chat.completions.create(
            name="unit-openai-generator-stream-langfuse-model",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            stream=True,
        )
        list(stream)

    langfuse_memory_client.flush()
    span = get_span("unit-openai-generator-stream-langfuse-model")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-5.5"


@pytest.mark.asyncio
async def test_openai_async_stream_langfuse_model_overrides_chunk_model(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.AsyncOpenAI(api_key="test")
    raw_stream = DummyOpenAIAsyncStream(
        _make_chat_stream_chunks(), DummyAsyncResponse()
    )

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = await openai_client.chat.completions.create(
            name="unit-openai-async-stream-langfuse-model",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            stream=True,
        )
        async for _ in stream:
            pass
        await stream.aclose()

    langfuse_memory_client.flush()
    span = get_span("unit-openai-async-stream-langfuse-model")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-5.5"


def test_chat_completion_error_uses_langfuse_model(langfuse_memory_client, get_span):
    openai_client = lf_openai.OpenAI(api_key="test")

    with patch.object(
        openai_client.chat.completions,
        "_post",
        side_effect=RuntimeError("boom"),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            openai_client.chat.completions.create(
                name="unit-openai-error-langfuse-model",
                model="my-azure-deployment",
                langfuse_model="gpt-5.5",
                messages=[{"role": "user", "content": "explode"}],
            )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-error-langfuse-model")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_LEVEL] == "ERROR"
    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-5.5"


def test_langfuse_model_must_be_a_string():
    openai_client = lf_openai.OpenAI(api_key="test")

    with patch.object(openai_client.chat.completions, "_post") as post:
        with pytest.raises(TypeError, match="langfuse_model must be a string"):
            openai_client.chat.completions.create(
                model="my-azure-deployment",
                langfuse_model=123,
                messages=[{"role": "user", "content": "1 + 1 = ?"}],
            )

    post.assert_not_called()


def test_langfuse_model_keeps_request_and_response_model_in_metadata(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()
    response.model = "gpt-5.5-2026-01-01"

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-langfuse-model-metadata",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            metadata={"suite": "unit"},
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-langfuse-model-metadata")

    assert span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_MODEL] == "gpt-5.5"
    assert (
        span.attributes["langfuse.observation.metadata.request_model"]
        == '"my-azure-deployment"'
    )
    assert (
        span.attributes["langfuse.observation.metadata.response_model"]
        == '"gpt-5.5-2026-01-01"'
    )
    assert span.attributes["langfuse.observation.metadata.suite"] == '"unit"'


def test_langfuse_model_does_not_overwrite_caller_metadata_keys(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")

    with patch.object(
        openai_client.chat.completions, "_post", return_value=_make_chat_response()
    ):
        openai_client.chat.completions.create(
            name="unit-openai-langfuse-model-caller-metadata",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            metadata={"request_model": "caller-value"},
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-langfuse-model-caller-metadata")

    assert (
        span.attributes["langfuse.observation.metadata.request_model"]
        == '"caller-value"'
    )


def test_openai_stream_langfuse_model_keeps_response_model_in_metadata(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    raw_stream = DummyOpenAIStream(_make_chat_stream_chunks(), DummySyncResponse())

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = openai_client.chat.completions.create(
            name="unit-openai-stream-langfuse-model-metadata",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            stream=True,
        )
        list(stream)
        stream.close()

    langfuse_memory_client.flush()
    span = get_span("unit-openai-stream-langfuse-model-metadata")

    assert (
        span.attributes["langfuse.observation.metadata.request_model"]
        == '"my-azure-deployment"'
    )
    assert (
        span.attributes["langfuse.observation.metadata.response_model"]
        == '"gpt-4o-mini"'
    )
    assert span.attributes["langfuse.observation.metadata.finish_reason"] == '"stop"'


def test_langfuse_model_metadata_skips_names_equal_to_override(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()
    response.model = "gpt-5.5"

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-langfuse-model-equal",
            model="gpt-5.5",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-langfuse-model-equal")

    assert "langfuse.observation.metadata.request_model" not in span.attributes
    assert "langfuse.observation.metadata.response_model" not in span.attributes


def test_without_langfuse_model_no_model_metadata_is_added(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()
    response.model = "gpt-5.5-2026-01-01"

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-no-langfuse-model-metadata",
            model="my-azure-deployment",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-no-langfuse-model-metadata")

    assert "langfuse.observation.metadata.request_model" not in span.attributes
    assert "langfuse.observation.metadata.response_model" not in span.attributes


def test_langfuse_model_does_not_overwrite_caller_response_model_metadata(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    response = _make_chat_response()
    response.model = "gpt-5.5-2026-01-01"

    with patch.object(openai_client.chat.completions, "_post", return_value=response):
        openai_client.chat.completions.create(
            name="unit-openai-langfuse-model-caller-response-model",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            metadata={"response_model": "caller-value"},
        )

    langfuse_memory_client.flush()
    span = get_span("unit-openai-langfuse-model-caller-response-model")

    assert (
        span.attributes["langfuse.observation.metadata.response_model"]
        == '"caller-value"'
    )


def test_openai_stream_langfuse_model_does_not_overwrite_caller_response_model(
    langfuse_memory_client, get_span
):
    openai_client = lf_openai.OpenAI(api_key="test")
    raw_stream = DummyOpenAIStream(_make_chat_stream_chunks(), DummySyncResponse())

    with patch.object(openai_client.chat.completions, "_post", return_value=raw_stream):
        stream = openai_client.chat.completions.create(
            name="unit-openai-stream-langfuse-model-caller-response-model",
            model="my-azure-deployment",
            langfuse_model="gpt-5.5",
            messages=[{"role": "user", "content": "1 + 1 = ?"}],
            metadata={"response_model": "caller-value"},
            stream=True,
        )
        list(stream)
        stream.close()

    langfuse_memory_client.flush()
    span = get_span("unit-openai-stream-langfuse-model-caller-response-model")

    assert (
        span.attributes["langfuse.observation.metadata.response_model"]
        == '"caller-value"'
    )
    assert span.attributes["langfuse.observation.metadata.finish_reason"] == '"stop"'
