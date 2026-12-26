"""Tests for Radiance TTS platform (WS streaming and HTTP batch)."""

from __future__ import annotations

import logging
import struct
from typing import TYPE_CHECKING

from homeassistant.components import tts
from homeassistant.components.tts import (
    DOMAIN as TTS_DOMAIN,
    TextToSpeechCommonOption,
    TTSAudioRequest,
)
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.setup import async_setup_component

from custom_components.radiance.const import (
    CONF_DEBUG_LOG_PROMPTS,
    CONF_INSTRUCTIONS,
    CONF_LANGUAGE,
    CONF_MODEL,
    CONF_SPLIT_GRANULARITY,
    CONF_STREAMING,
    CONF_VOICE,
    SPLIT_GRANULARITY_CLAUSE,
    SUBENTRY_TTS,
)

from .conftest import setup_radiance_entry

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from homeassistant.core import HomeAssistant
    import pytest

    from .mock_radiance import MockRadianceServer


async def test_tts_streaming_and_voice_discovery(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_TTS,
            title="Ming Voice",
            unique_id=None,
            data={
                CONF_MODEL: "ming3-tts",
                CONF_VOICE: "narrator",
                CONF_INSTRUCTIONS: "Speak warmly.",
                CONF_STREAMING: True,
                CONF_SPLIT_GRANULARITY: SPLIT_GRANULARITY_CLAUSE,
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    entity = hass.data[TTS_DOMAIN].get_entity("tts.ming_voice")
    assert entity is not None
    assert entity.async_supports_streaming_input() is True

    voices = entity.async_get_supported_voices("en-US")
    assert voices is not None
    assert [v.voice_id for v in voices] == ["narrator", "US_Emma"]

    async def llm_tokens() -> AsyncGenerator[str]:
        yield "Lights are on. "
        yield "Anything else?"

    response = await entity.internal_async_stream_tts_audio(
        TTSAudioRequest(
            language="en-US",
            options={TextToSpeechCommonOption.VOICE: "narrator"},
            message_gen=llm_tokens(),
        )
    )
    assert response.extension == "wav"
    chunks = [chunk async for chunk in response.data_gen]
    # Single 44-byte streaming WAV header + 4 raw PCM chunks (2 sentences * 2 chunks)
    assert len(chunks) == 5
    assert chunks[0][:4] == b"RIFF"
    (sr,) = struct.unpack("<I", chunks[0][24:28])
    assert sr == 24000
    assert all(not c.startswith(b"RIFF") for c in chunks[1:])
    assert mock_radiance.speech_ws_configs[0]["voice"] == "narrator"
    assert mock_radiance.speech_ws_configs[0]["instructions"] == "Speak warmly."
    assert mock_radiance.speech_ws_configs[0]["split_granularity"] == "clause"


async def test_tts_batch_mode(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_TTS,
            title="Batch Voice",
            unique_id=None,
            data={
                CONF_MODEL: "ming3-tts",
                CONF_VOICE: "US_Emma",
                CONF_STREAMING: False,
                CONF_LANGUAGE: "en",
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    entity = hass.data[TTS_DOMAIN].get_entity("tts.batch_voice")
    assert entity is not None
    assert entity.async_supports_streaming_input() is False

    ext, audio = await entity.async_internal_get_tts_audio(
        "Hello batch world", "en-US", {}
    )
    assert ext == "wav"
    assert audio is not None
    assert audio[:4] == b"RIFF"
    assert mock_radiance.speech_requests[0]["voice"] == "US_Emma"
    assert mock_radiance.speech_requests[0]["language"] == "en"


async def test_tts_jinja_instructions_cache_options_and_override(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """TTS instructions support Jinja templates, default_options caching, and per-call overrides."""
    hass.states.async_set("input_boolean.quiet_hours", "on")
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_TTS,
            title="Adaptive Voice",
            unique_id=None,
            data={
                CONF_MODEL: "ming3-tts",
                CONF_VOICE: "US_Emma",
                CONF_INSTRUCTIONS: (
                    "{% if is_state('input_boolean.quiet_hours', 'on') %}"
                    "Whisper softly.{% else %}Speak cheerfully.{% endif %}"
                ),
                CONF_STREAMING: False,
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    entity = hass.data[TTS_DOMAIN].get_entity("tts.adaptive_voice")
    assert entity is not None
    assert CONF_INSTRUCTIONS in entity.supported_options
    assert entity.default_options[CONF_INSTRUCTIONS] == "Whisper softly."

    # Dynamic state change updates default_options (and thus HA's TTS cache key)
    hass.states.async_set("input_boolean.quiet_hours", "off")
    assert entity.default_options[CONF_INSTRUCTIONS] == "Speak cheerfully."

    await entity.async_internal_get_tts_audio("Good morning", "en-US", {})
    assert mock_radiance.speech_requests[0]["instructions"] == "Speak cheerfully."

    # Per-call instructions override takes precedence over configured template
    await entity.async_internal_get_tts_audio(
        "Alert!", "en-US", {CONF_INSTRUCTIONS: "Speak urgently."}
    )
    assert mock_radiance.speech_requests[1]["instructions"] == "Speak urgently."


async def test_tts_does_not_wake_cold_model_on_setup(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Cold TTS models must not call /v1/audio/voices during startup, only once open."""
    for model in mock_radiance.models:
        if model["id"] == "ming3-tts":
            model["state"] = "cold"
    for fm in mock_radiance.fleet["models"]:
        if fm["id"] == "ming3-tts":
            fm["state"] = "cold"

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_TTS,
            title="Cold Voice",
            unique_id=None,
            data={CONF_MODEL: "ming3-tts"},
        )
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)
    assert mock_radiance.voices_requests == []

    entity = hass.data[TTS_DOMAIN].get_entity("tts.cold_voice")
    assert entity is not None
    # Built-in voices from card capabilities are still available without waking
    voices = entity.async_get_supported_voices("en-US")
    assert voices is not None
    assert [v.voice_id for v in voices] == ["US_Emma"]

    # Once the model becomes resident, coordinator refresh lazily populates library voices
    for model in mock_radiance.models:
        if model["id"] == "ming3-tts":
            model["state"] = "resident"
    for fm in mock_radiance.fleet["models"]:
        if fm["id"] == "ming3-tts":
            fm["state"] = "resident"
    await entry.runtime_data.coordinator.async_refresh()
    await hass.async_block_till_done()

    assert mock_radiance.voices_requests == ["ming3-tts"]
    voices_after = entity.async_get_supported_voices("en-US")
    assert voices_after is not None
    assert [v.voice_id for v in voices_after] == ["narrator", "US_Emma"]


async def test_tts_speech_manager_create_stream_streaming_and_batch(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """TTS entities work end-to-end through HA's SpeechManager (tts.async_create_stream)."""
    assert await async_setup_component(hass, "http", {})
    assert await async_setup_component(hass, TTS_DOMAIN, {TTS_DOMAIN: []})

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_TTS,
            title="Streaming Voice",
            unique_id=None,
            data={
                CONF_MODEL: "ming3-tts",
                CONF_VOICE: "narrator",
                CONF_STREAMING: True,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_TTS,
            title="HTTP Voice",
            unique_id=None,
            data={
                CONF_MODEL: "ming3-tts",
                CONF_VOICE: "US_Emma",
                CONF_STREAMING: False,
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Streaming engine through SpeechManager (validates entity.name is non-None)
    stream = tts.async_create_stream(
        hass,
        engine="tts.streaming_voice",
        language="en-US",
    )

    async def _llm_stream() -> AsyncGenerator[str]:
        yield "Kitchen lights are on. "
        yield "Have a great night."

    stream.async_set_message_stream(_llm_stream())
    stream_bytes = b"".join([chunk async for chunk in stream.async_stream_result()])
    assert stream_bytes[:4] == b"RIFF"
    assert len(stream_bytes) > 44

    # Batch engine through SpeechManager
    batch_stream = tts.async_create_stream(
        hass,
        engine="tts.http_voice",
        language="en-US",
    )
    batch_stream.async_set_message("Good morning.")
    batch_bytes = b"".join(
        [chunk async for chunk in batch_stream.async_stream_result()]
    )
    assert batch_bytes[:4] == b"RIFF"
    assert len(batch_bytes) > 44


async def test_tts_debug_logging_streaming_and_batch(
    hass: HomeAssistant,
    mock_radiance: MockRadianceServer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TTS logs baseline metrics and opts into instructions/text via debug_log_prompts."""
    assert await async_setup_component(hass, "http", {})
    assert await async_setup_component(hass, TTS_DOMAIN, {TTS_DOMAIN: []})

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_TTS,
            title="Verbose Stream TTS",
            unique_id=None,
            data={
                CONF_MODEL: "ming3-tts",
                CONF_VOICE: "narrator",
                CONF_INSTRUCTIONS: "TTS_INSTR_SENTINEL",
                CONF_STREAMING: True,
                CONF_DEBUG_LOG_PROMPTS: True,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_TTS,
            title="Quiet Batch TTS",
            unique_id=None,
            data={
                CONF_MODEL: "ming3-tts",
                CONF_VOICE: "US_Emma",
                CONF_INSTRUCTIONS: "QUIET_INSTR_SENTINEL",
                CONF_STREAMING: False,
                CONF_DEBUG_LOG_PROMPTS: False,
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    with caplog.at_level(logging.DEBUG, logger="custom_components.radiance"):
        caplog.clear()
        stream = tts.async_create_stream(
            hass, engine="tts.verbose_stream_tts", language="en-US"
        )

        async def _llm_stream() -> AsyncGenerator[str]:
            yield "STREAM_PART_ONE "
            yield "STREAM_PART_TWO"

        stream.async_set_message_stream(_llm_stream())
        _ = b"".join([chunk async for chunk in stream.async_stream_result()])
        stream_logs = caplog.text
        assert (
            "Radiance streaming TTS request for tts.verbose_stream_tts" in stream_logs
        )
        assert "TTS_INSTR_SENTINEL" in stream_logs
        assert "STREAM_PART_ONE STREAM_PART_TWO" in stream_logs
        assert "ttfa_ms=" in stream_logs

        caplog.clear()
        batch_stream = tts.async_create_stream(
            hass, engine="tts.quiet_batch_tts", language="en-US"
        )
        batch_stream.async_set_message("QUIET_TEXT_SENTINEL")
        _ = b"".join([chunk async for chunk in batch_stream.async_stream_result()])
        batch_logs = caplog.text
        assert "Radiance batch TTS request for tts.quiet_batch_tts" in batch_logs
        assert "Radiance batch TTS completed for tts.quiet_batch_tts" in batch_logs
        assert "QUIET_INSTR_SENTINEL" not in batch_logs
        assert "QUIET_TEXT_SENTINEL" not in batch_logs
