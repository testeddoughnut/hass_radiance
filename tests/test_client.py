"""Unit tests for RadianceClient against MockRadianceServer."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from typing import TYPE_CHECKING

import aiohttp
import pytest

from custom_components.radiance.client import (
    DEFAULT_AUDIO_CHAT_USER_PROMPT,
    RadianceAuthError,
    RadianceClient,
    RadianceError,
    RadianceModelLoadError,
    RadianceWebSocketError,
)

from .mock_radiance import MockRadianceServer

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


@pytest.fixture
async def mock_server() -> AsyncGenerator[MockRadianceServer]:
    server = MockRadianceServer(api_key="secret-key")
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


@pytest.fixture
async def client(mock_server: MockRadianceServer) -> AsyncGenerator[RadianceClient]:
    async with aiohttp.ClientSession() as session:
        yield RadianceClient(mock_server.base_url, session, api_key="secret-key")


async def test_discovery_and_fleet(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    ver, models, health = await client.probe_server()
    assert ver.version == "2.12.1"
    assert ver.engine == "radiance"

    ver_model = await client.get_version(model="qwen4-35b")
    assert ver_model.abi_version == 51

    assert health.is_ok
    assert health.in_flight == 1

    by_id = {m.id: m for m in models}
    assert by_id["qwen4-35b"].capabilities.chat is True
    assert by_id["qwen4-35b"].capabilities.tools is True
    assert by_id["qwen4-35b"].display_name == "Qwen 4 35B"
    assert by_id["cold-chat-model"].capabilities.is_known is False
    assert by_id["qwen-image"].capabilities.image_generation is True
    assert by_id["clef-2"].capabilities.decision == "clef"
    assert by_id["ming3-tts"].capabilities.is_tts is True

    fleet = await client.get_fleet()
    assert fleet.uptime_s == 3600.0
    assert len(fleet.cards) == 1
    assert fleet.cards[0].name == "Radeon AI PRO R9700"
    assert fleet.models[0].load_generation == (1, 0)

    voices = await client.list_voices("ming3-tts")
    assert voices.voices == ["narrator"]
    assert voices.builtin == ["US_Emma"]
    assert voices.all_voices == ["narrator", "US_Emma"]


async def test_auth_and_model_load_errors(mock_server: MockRadianceServer) -> None:
    async with aiohttp.ClientSession() as session:
        bad_client = RadianceClient(mock_server.base_url, session, api_key="wrong")
        with pytest.raises(RadianceAuthError) as exc_info:
            await bad_client.list_models()
        assert exc_info.value.status == 401

        ok_client = RadianceClient(mock_server.base_url, session, api_key="secret-key")
        mock_server.chat_error = (
            503,
            {
                "error": {
                    "message": "Not enough VRAM",
                    "code": "insufficient_memory",
                    "type": "server_error",
                }
            },
            {"Retry-After": "15"},
        )
        with pytest.raises(RadianceModelLoadError) as load_exc:
            await ok_client.chat_completion(
                {"model": "qwen4-35b", "messages": [{"role": "user", "content": "hi"}]}
            )
        assert load_exc.value.code == "insufficient_memory"
        assert load_exc.value.retry_after == 15.0


async def test_chat_stream_and_session_header(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    chunks = [
        chunk
        async for chunk in client.chat_completion_stream(
            {"model": "qwen4-35b", "messages": [{"role": "user", "content": "hi"}]},
            session_id="conv-123",
        )
    ]
    assert chunks[0].role == "assistant"
    assert chunks[0].reasoning_content == "Let me check. "
    assert "".join(c.content or "" for c in chunks) == "Hello world!"
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.cached_tokens == 40
    req_body, headers = mock_server.chat_requests[0]
    assert req_body["stream_options"] == {"include_usage": True}
    assert headers["X-Session-Id"] == "conv-123"


async def test_warm_cache_and_fallback(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    resp = await client.warm_cache(
        "qwen4-35b",
        "You are a voice assistant.",
        tools=[{"type": "function", "function": {"name": "test"}}],
        extra_params={"reasoning": {"min_tokens": 64, "max_tokens": 512}},
    )
    assert resp.usage is not None
    body, _ = mock_server.chat_requests[-1]
    assert body["priority"] == -1
    assert body["max_tokens"] == 1
    assert body["messages"] == [
        {"role": "system", "content": "You are a voice assistant."}
    ]
    assert body["reasoning"] == {"max_tokens": 512}

    # Test automatic fallback when a model template rejects system-only turns
    mock_server.reject_system_only = True
    mock_server.chat_requests.clear()
    await client.warm_cache("qwen4-35b", "You are a voice assistant.")
    assert len(mock_server.chat_requests) == 2
    assert len(mock_server.chat_requests[1][0]["messages"]) == 2
    assert mock_server.chat_requests[1][0]["messages"][1]["role"] == "user"


async def test_images_and_systemone(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    models = {m.id: m for m in await client.list_models()}
    caps = models["qwen-image"].capabilities

    imgs = await client.generate_image(
        "qwen-image",
        "a lighthouse",
        size="1000x1000",
        steps=20,
        caps=caps,
    )
    assert len(imgs) == 1
    assert mock_server.image_requests[0]["size"] == "960x960"

    edited = await client.edit_image(
        "qwen-image",
        "make it sunset",
        [("in.png", b"PNGDATA", "image/png")],
        caps=caps,
    )
    assert len(edited) == 1
    assert mock_server.edit_requests[0]["files"][0][0] == "image"

    decision = await client.evaluate_decision(
        "clef-2",
        {"door": "open"},
        {"is_open": {"type": "noul", "instructions": "Is the door open?"}},
    )
    assert decision["answers"]["is_open"]["noul"] == 0.87


async def test_tts_batch_and_ws_streaming(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    wav_bytes = await client.synthesize_speech(
        "ming3-tts",
        "Hello there.",
        voice="narrator",
        language="en",
    )
    assert wav_bytes[:4] == b"RIFF"
    assert mock_server.speech_requests[0]["language"] == "en"
    assert "speed" not in mock_server.speech_requests[0]

    async def text_gen() -> AsyncGenerator[str]:
        yield "First sentence. "
        yield "Second sentence."

    chunks = [
        chunk
        async for chunk in client.stream_speech(
            "ming3-tts",
            text_gen(),
            voice="narrator",
            split_granularity="clause",
            wrap_wav=True,
        )
    ]
    # First chunk is the single 44-byte streaming WAV header
    assert len(chunks[0]) == 44
    assert chunks[0][:4] == b"RIFF"
    (sr,) = struct.unpack("<I", chunks[0][24:28])
    assert sr == 24000
    # Subsequent chunks are pure PCM (no duplicate RIFF headers for sentence 2!)
    pcm_chunks = chunks[1:]
    assert len(pcm_chunks) == 4  # 2 sentences * 2 chunks
    assert all(not c.startswith(b"RIFF") for c in pcm_chunks)
    assert "language" not in mock_server.speech_ws_configs[0]


async def test_tts_ws_error(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    mock_server.speech_ws_error = "model does not make audio"

    async def text_gen() -> AsyncGenerator[str]:
        yield "Hello."

    with pytest.raises(RadianceWebSocketError, match="model does not make audio"):
        async for _ in client.stream_speech("ming3-tts", text_gen()):
            pass

    mock_server.speech_ws_error = None

    # Empty/whitespace utterance still yields a valid 44-byte silent WAV container
    async def empty_gen() -> AsyncGenerator[str]:
        yield "   "

    empty_chunks = [
        c async for c in client.stream_speech("ming3-tts", empty_gen(), wrap_wav=True)
    ]
    assert len(empty_chunks) == 1
    assert empty_chunks[0][:4] == b"RIFF"
    assert len(empty_chunks[0]) == 44

    # WS close reason from Radiance (e.g. unauthorized 1008) is preserved in error message
    async with aiohttp.ClientSession() as bad_session:
        bad_client = RadianceClient(mock_server.base_url, bad_session, api_key="wrong")
        with pytest.raises(RadianceWebSocketError, match="1008: unauthorized"):
            async for _ in bad_client.stream_speech("ming3-tts", text_gen()):
                pass

        async def pcm_gen() -> AsyncGenerator[bytes]:
            yield b"\x00" * 4000

        with pytest.raises(RadianceWebSocketError, match="1008: unauthorized"):
            async for _ in bad_client.stream_transcription("qwen3-asr", pcm_gen()):
                pass


async def test_stt_batch_and_realtime_streaming(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    text = await client.transcribe_audio("qwen3-asr", b"RIFF....", language="en")
    assert text == "turn on the kitchen lights"
    assert mock_server.transcription_requests[0]["language"] == "en"

    # Odd-sized chunks to verify even-byte boundary buffering!
    async def pcm_gen() -> AsyncGenerator[bytes]:
        # 16 kHz, 16-bit mono => 32000 bytes/sec => 4000 bytes = 125 ms (>100 ms min)
        yield b"\x00" * 1601  # odd
        yield b"\x00" * 2399  # brings total to 4000 (even)

    events = [
        ev
        async for ev in client.stream_transcription(
            "qwen3-asr",
            pcm_gen(),
            sample_rate=16000,
            language="en",
            delay="low",
        )
    ]
    partials = [e for e in events if e.kind == "partial"]
    finals = [e for e in events if e.kind == "completed"]
    assert len(partials) >= 2
    assert partials[-1].text == "turn on the kitchen light"
    assert len(finals) == 1
    assert finals[0].text == "turn on the kitchen lights"
    assert (
        mock_server.realtime_updates[0]["session"]["audio"]["input"]["turn_detection"]
        is None
    )
    assert all(len(b) % 2 == 0 for b in mock_server.realtime_pcm_bytes)


async def test_stt_realtime_too_short_and_autosplit(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    # < 100 ms (< 3200 bytes at 16 kHz 16-bit mono) skips commit cleanly
    async def short_pcm() -> AsyncGenerator[bytes]:
        yield b"\x00" * 1000

    events = [ev async for ev in client.stream_transcription("qwen3-asr", short_pcm())]
    assert len(events) == 1
    assert events[0].kind == "completed"
    assert events[0].text == ""

    # Multi-turn auto-split (>30s) accumulates completed turns
    mock_server.realtime_auto_split_first_turn = "first part"
    mock_server.realtime_transcript = "second part"

    async def long_pcm() -> AsyncGenerator[bytes]:
        yield b"\x00" * 3400
        yield b"\x00" * 3400

    events2 = [ev async for ev in client.stream_transcription("qwen3-asr", long_pcm())]
    assert events2[-1].kind == "completed"
    assert events2[-1].text == "first part second part"


async def test_stt_realtime_partials_do_not_double_settled_words(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    """Advancing delta strips matching or stale tentative text so words never double."""
    mock_server.realtime_partials = [
        ("", "What's the status of?"),
        ("What's", " the status of the cooler?"),
        (" the status of", " the Coolertron 3000?"),
    ]
    mock_server.realtime_transcript = "What's the status of the Coolertron 3000?"

    async def pcm_gen() -> AsyncGenerator[bytes]:
        yield b"\x00" * 4000

    events = [ev async for ev in client.stream_transcription("qwen3-asr", pcm_gen())]
    partials = [e.text for e in events if e.kind == "partial"]
    assert partials == [
        "What's the status of?",
        "What's the status of the cooler?",
        "What's the status of the Coolertron 3000?",
    ]
    assert events[-1].kind == "completed"
    assert events[-1].text == "What's the status of the Coolertron 3000?"


async def test_chat_stream_multibyte_utf8_split_across_chunks(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    """Multi-byte UTF-8 characters split across SSE TCP chunks decode without corruption."""
    payload = (
        "data: "
        + json.dumps(
            {
                "model": "qwen4-35b",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Hello — café 🎉"},
                        "finish_reason": "stop",
                    }
                ],
            },
            ensure_ascii=False,
        )
        + "\n\ndata: [DONE]\n\n"
    ).encode("utf-8")
    # Split every 1 byte to guarantee every multi-byte UTF-8 sequence is split
    mock_server.raw_sse_chunks = [payload[i : i + 1] for i in range(len(payload))]

    chunks = [
        chunk
        async for chunk in client.chat_completion_stream(
            {"model": "qwen4-35b", "messages": [{"role": "user", "content": "hi"}]}
        )
    ]
    assert "".join(c.content or "" for c in chunks) == "Hello — café 🎉"


async def test_ws_sender_exceptions_abort_without_hanging(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    """Mid-stream exceptions in TTS/STT senders close the WS and propagate promptly."""

    async def failing_text() -> AsyncGenerator[str]:
        yield "Hello "
        raise RuntimeError("upstream LLM failed")

    async def _run_tts() -> None:
        async for _ in client.stream_speech("ming3-tts", failing_text()):
            pass

    with pytest.raises(RuntimeError, match="upstream LLM failed"):
        await asyncio.wait_for(_run_tts(), timeout=2.0)

    async def failing_pcm() -> AsyncGenerator[bytes]:
        yield b"\x00" * 1600
        raise RuntimeError("microphone disconnected")

    async def _run_stt() -> None:
        async for _ in client.stream_transcription("qwen3-asr", failing_pcm()):
            pass

    with pytest.raises(RuntimeError, match="microphone disconnected"):
        await asyncio.wait_for(_run_stt(), timeout=2.0)


async def test_transcribe_audio_chat_payload_and_validation(
    client: RadianceClient, mock_server: MockRadianceServer
) -> None:
    """transcribe_audio_chat encodes input_audio + user anchor and propagates errors."""
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
    mock_server.chat_completion_text = "Turn on the kitchen lights."
    resp = await client.transcribe_audio_chat(
        "nemotron-3.5-bolt-e4b",
        wav_bytes,
        audio_format="wav",
        system_prompt="Transcribe verbatim.",
        temperature=0.0,
        top_p=0.95,
        max_tokens=512,
        extra_params={"enable_thinking": False, "reasoning_effort": "none"},
    )
    assert resp.content == "Turn on the kitchen lights."

    body, _ = mock_server.chat_requests[-1]
    assert body["model"] == "nemotron-3.5-bolt-e4b"
    assert body["stream"] is False
    assert body["temperature"] == 0.0
    assert body["top_p"] == 0.95
    assert body["max_tokens"] == 512
    assert body["enable_thinking"] is False
    assert body["reasoning_effort"] == "none"
    assert body["messages"][0] == {"role": "system", "content": "Transcribe verbatim."}
    user_parts = body["messages"][1]["content"]
    assert user_parts[0] == {
        "type": "input_audio",
        "input_audio": {
            "data": base64.b64encode(wav_bytes).decode("ascii"),
            "format": "wav",
        },
    }
    assert user_parts[1] == {"type": "text", "text": DEFAULT_AUDIO_CHAT_USER_PROMPT}

    # Empty system_prompt omits the system message; OGG format is forwarded
    mock_server.chat_completion_text = None
    ogg_bytes = b"OggS\x00\x02"
    resp_ogg = await client.transcribe_audio_chat(
        "gemma-4-e4b",
        ogg_bytes,
        audio_format="ogg",
        system_prompt="   ",
        user_prompt=None,
    )
    assert resp_ogg.content == mock_server.realtime_transcript
    ogg_body, _ = mock_server.chat_requests[-1]
    assert len(ogg_body["messages"]) == 1
    assert ogg_body["messages"][0]["role"] == "user"
    assert len(ogg_body["messages"][0]["content"]) == 1
    assert ogg_body["messages"][0]["content"][0]["input_audio"]["format"] == "ogg"

    # Invalid audio format is rejected with HTTP 400
    with pytest.raises(RadianceError) as fmt_err:
        await client.transcribe_audio_chat(
            "gemma-4-e4b",
            wav_bytes,
            audio_format="invalid_fmt",
        )
    assert fmt_err.value.status == 400

    # Invalid base64 is rejected with HTTP 400
    with pytest.raises(RadianceError) as b64_err:
        await client.chat_completion(
            {
                "model": "gemma-4-e4b",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": "!!!not-base64!!!",
                                    "format": "wav",
                                },
                            }
                        ],
                    }
                ],
            }
        )
    assert b64_err.value.status == 400
