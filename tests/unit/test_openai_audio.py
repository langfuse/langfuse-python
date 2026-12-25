import io
import json

import httpx
import pytest

from langfuse._client.attributes import LangfuseOtelSpanAttributes as Attr
from langfuse.openai import openai as lf_openai

AUDIO = b"RIFF\nfake\naudio\n"
TOKEN_USAGE = {
    "type": "tokens",
    "input_tokens": 14,
    "output_tokens": 5,
    "total_tokens": 19,
    "input_token_details": {"audio_tokens": 10, "text_tokens": 4},
}
EXPECTED_TOKEN_USAGE = {
    "input_tokens": 14,
    "output_tokens": 5,
    "total_tokens": 19,
    "input_tokens_details": {"audio_tokens": 10, "text_tokens": 4},
}


def _client(cls, handler):
    http_client = (httpx.AsyncClient if cls is lf_openai.AsyncOpenAI else httpx.Client)(
        transport=httpx.MockTransport(handler)
    )

    return cls(api_key="test", http_client=http_client, max_retries=0)


def _json_handler(body, requests=None):
    def handler(request):
        if requests is not None:
            requests.append(request.read())
        return httpx.Response(200, json=body)

    return handler


def _sse_handler(request):
    events = [
        {"type": "transcript.text.delta", "delta": "hello "},
        {"type": "transcript.text.delta", "delta": "world"},
        {"type": "transcript.text.done", "text": "hello world", "usage": TOKEN_USAGE},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)

    return httpx.Response(
        200, content=body, headers={"content-type": "text/event-stream"}
    )


def _speech_handler(request):
    return httpx.Response(200, content=AUDIO, headers={"content-type": "audio/mpeg"})


def test_transcription_exports_token_usage(langfuse_memory_client, get_span, json_attr):
    client = _client(
        lf_openai.OpenAI, _json_handler({"text": "hello world", "usage": TOKEN_USAGE})
    )

    result = client.audio.transcriptions.create(
        name="unit-transcription",
        model="gpt-4o-transcribe",
        file=("dir/speech.wav", AUDIO),
        prompt="greeting",
        language="en",
        metadata={"source": "unit"},
    )

    assert result.text == "hello world"
    langfuse_memory_client.flush()
    span = get_span("unit-transcription")
    assert span.attributes[Attr.OBSERVATION_TYPE] == "generation"
    assert span.attributes[Attr.OBSERVATION_MODEL] == "gpt-4o-transcribe"
    assert span.attributes[Attr.OBSERVATION_OUTPUT] == "hello world"
    assert json_attr(span, Attr.OBSERVATION_INPUT) == {
        "file": "speech.wav",
        "prompt": "greeting",
    }
    assert json_attr(span, Attr.OBSERVATION_MODEL_PARAMETERS) == {"language": "en"}
    assert json_attr(span, Attr.OBSERVATION_USAGE_DETAILS) == EXPECTED_TOKEN_USAGE


def test_transcription_rounds_up_duration_usage(
    langfuse_memory_client, get_span, json_attr
):
    body = {
        "text": "hello",
        "language": "english",
        "duration": 3.2,
        "usage": {"type": "duration", "seconds": 3.2},
    }
    client = _client(lf_openai.OpenAI, _json_handler(body))

    client.audio.transcriptions.create(
        name="unit-duration",
        model="whisper-1",
        file=("a.wav", AUDIO),
        response_format="verbose_json",
    )

    langfuse_memory_client.flush()
    span = get_span("unit-duration")
    assert json_attr(span, Attr.OBSERVATION_USAGE_DETAILS) == {"seconds": 4}


@pytest.mark.parametrize("response_format", ["text", "srt", "vtt"])
def test_transcription_supports_string_responses(
    langfuse_memory_client, get_span, response_format
):
    client = _client(
        lf_openai.OpenAI, lambda request: httpx.Response(200, text="hello world")
    )

    result = client.audio.transcriptions.create(
        name="unit-string",
        model="whisper-1",
        file=("a.wav", AUDIO),
        response_format=response_format,
    )

    assert result == "hello world"
    langfuse_memory_client.flush()
    span = get_span("unit-string")
    assert span.attributes[Attr.OBSERVATION_OUTPUT] == "hello world"
    assert Attr.OBSERVATION_LEVEL not in span.attributes


def test_transcription_uploads_open_file_unchanged(
    langfuse_memory_client, get_span, json_attr, tmp_path
):
    requests = []
    client = _client(lf_openai.OpenAI, _json_handler({"text": "hi"}, requests))
    path = tmp_path / "speech.wav"
    path.write_bytes(AUDIO)

    with path.open("rb") as file:
        client.audio.transcriptions.create(
            name="unit-open-file", model="whisper-1", file=file
        )
    client.audio.transcriptions.create(
        name="unit-bytesio", model="whisper-1", file=io.BytesIO(AUDIO)
    )

    assert all(AUDIO in request for request in requests)
    assert b'filename="speech.wav"' in requests[0]
    langfuse_memory_client.flush()
    assert json_attr(get_span("unit-open-file"), Attr.OBSERVATION_INPUT) == {
        "file": "speech.wav"
    }


def test_streamed_transcription(langfuse_memory_client, get_span, json_attr):
    client = _client(lf_openai.OpenAI, _sse_handler)

    events = list(
        client.audio.transcriptions.create(
            name="unit-stream",
            model="gpt-4o-transcribe",
            file=("a.wav", AUDIO),
            stream=True,
        )
    )

    assert len(events) == 3
    langfuse_memory_client.flush()
    span = get_span("unit-stream")
    assert span.attributes[Attr.OBSERVATION_OUTPUT] == "hello world"
    assert Attr.OBSERVATION_COMPLETION_START_TIME in span.attributes
    assert json_attr(span, Attr.OBSERVATION_USAGE_DETAILS) == EXPECTED_TOKEN_USAGE


def test_interrupted_transcription_stream_keeps_partial_text(
    langfuse_memory_client, get_span
):
    client = _client(lf_openai.OpenAI, _sse_handler)
    stream = client.audio.transcriptions.create(
        name="unit-partial",
        model="gpt-4o-transcribe",
        file=("a.wav", AUDIO),
        stream=True,
    )

    next(iter(stream))
    stream.close()

    langfuse_memory_client.flush()
    assert (
        get_span("unit-partial").attributes[Attr.OBSERVATION_OUTPUT].strip() == "hello"
    )


def test_speech_describes_audio(langfuse_memory_client, get_span, json_attr):
    client = _client(lf_openai.OpenAI, _speech_handler)

    result = client.audio.speech.create(
        name="unit-speech",
        model="gpt-4o-mini-tts",
        voice="alloy",
        input="hello world",
        instructions="cheerful",
    )

    assert result.content == AUDIO
    langfuse_memory_client.flush()
    span = get_span("unit-speech")
    assert json_attr(span, Attr.OBSERVATION_INPUT) == {
        "input": "hello world",
        "instructions": "cheerful",
    }
    assert json_attr(span, Attr.OBSERVATION_OUTPUT) == {
        "content_type": "audio/mpeg",
        "bytes": len(AUDIO),
    }
    assert json_attr(span, Attr.OBSERVATION_MODEL_PARAMETERS) == {"voice": "alloy"}
    assert Attr.OBSERVATION_USAGE_DETAILS not in span.attributes


def test_speech_streaming_response_is_passed_through(
    langfuse_memory_client, memory_exporter
):
    client = _client(lf_openai.OpenAI, _speech_handler)

    with client.audio.speech.with_streaming_response.create(
        model="tts-1", voice="alloy", input="hello"
    ) as response:
        assert b"".join(response.iter_bytes()) == AUDIO

    langfuse_memory_client.flush()
    assert not memory_exporter.get_finished_spans()


def test_raw_transcription_response(langfuse_memory_client, get_span):
    client = _client(lf_openai.OpenAI, _json_handler({"text": "hello"}))

    raw = client.audio.transcriptions.with_raw_response.create(
        model="whisper-1", file=("a.wav", AUDIO)
    )

    assert raw.parse().text == "hello"
    langfuse_memory_client.flush()
    span = get_span("OpenAI-transcription")
    assert span.attributes[Attr.OBSERVATION_OUTPUT] == "hello"


def test_audio_error_is_traced(langfuse_memory_client, get_span):
    client = _client(
        lf_openai.OpenAI,
        lambda request: httpx.Response(400, json={"error": {"message": "bad"}}),
    )

    with pytest.raises(lf_openai.BadRequestError):
        client.audio.speech.create(model="tts-1", voice="alloy", input="hello")

    langfuse_memory_client.flush()
    span = get_span("OpenAI-speech")
    assert span.attributes[Attr.OBSERVATION_LEVEL] == "ERROR"


@pytest.mark.asyncio
async def test_async_audio(langfuse_memory_client, get_span, json_attr):
    transcriber = _client(lf_openai.AsyncOpenAI, _json_handler({"text": "hello"}))
    streamer = _client(lf_openai.AsyncOpenAI, _sse_handler)
    speaker = _client(lf_openai.AsyncOpenAI, _speech_handler)

    await transcriber.audio.transcriptions.create(
        name="unit-async", model="whisper-1", file=("a.wav", AUDIO)
    )
    stream = await streamer.audio.transcriptions.create(
        name="unit-async-stream",
        model="gpt-4o-transcribe",
        file=("a.wav", AUDIO),
        stream=True,
    )
    async for _ in stream:
        pass
    await speaker.audio.speech.create(
        name="unit-async-speech", model="tts-1", voice="alloy", input="hello"
    )

    langfuse_memory_client.flush()
    assert get_span("unit-async").attributes[Attr.OBSERVATION_OUTPUT] == "hello"
    assert (
        get_span("unit-async-stream").attributes[Attr.OBSERVATION_OUTPUT]
        == "hello world"
    )
    assert json_attr(get_span("unit-async-speech"), Attr.OBSERVATION_OUTPUT)[
        "bytes"
    ] == len(AUDIO)
