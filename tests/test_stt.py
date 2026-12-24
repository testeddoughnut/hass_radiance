"""Tests for Radiance STT platform (WS realtime streaming and HTTP batch)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.components import stt
from homeassistant.config_entries import ConfigSubentryData

from custom_components.radiance.const import (
    CONF_LANGUAGE,
    CONF_MODEL,
    CONF_STREAMING,
    CONF_STT_DELAY,
    CONF_STT_KEYWORDS,
    CONF_STT_PROMPT,
    SUBENTRY_STT,
)

from .conftest import setup_radiance_entry

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from homeassistant.core import HomeAssistant

    from .mock_radiance import MockRadianceServer


def _pcm_metadata() -> stt.SpeechMetadata:
    return stt.SpeechMetadata(
        language="en-US",
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )


async def test_stt_realtime_streaming_with_partials(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Qwen ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: "Smart home commands",
                CONF_STT_KEYWORDS: "kitchen, bedroom",
                CONF_STT_DELAY: "low",
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    entity = stt.async_get_speech_to_text_entity(hass, "stt.qwen_asr")
    assert entity is not None

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000
        yield b"\x00" * 2000

    results = [
        item
        async for item in entity.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    partials = [r for r in results if isinstance(r, stt.PartialSpeechResult)]
    finals = [r for r in results if isinstance(r, stt.SpeechResult)]

    assert len(partials) >= 2
    assert partials[-1].text == "turn on the kitchen light"
    assert len(finals) == 1
    assert finals[0].result is stt.SpeechResultState.SUCCESS
    assert finals[0].text == "turn on the kitchen lights"

    tr_cfg = mock_radiance.realtime_updates[0]["session"]["audio"]["input"][
        "transcription"
    ]
    assert tr_cfg["language"] == "en"
    assert tr_cfg["prompt"] == "Smart home commands"
    assert tr_cfg["keywords"] == ["kitchen", "bedroom"]
    assert tr_cfg["delay"] == "low"


async def test_stt_batch_fallback(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Batch ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: False,
                CONF_LANGUAGE: "auto",
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    entity = stt.async_get_speech_to_text_entity(hass, "stt.batch_asr")
    assert entity is not None

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x01\x00" * 800

    result = await entity.internal_async_process_audio_stream(
        _pcm_metadata(), mic_stream()
    )
    assert result.result is stt.SpeechResultState.SUCCESS
    assert result.text == "turn on the kitchen lights"
    # "auto" omits forced language field
    assert "language" not in mock_radiance.transcription_requests[0]
    assert mock_radiance.transcription_requests[0]["file"][1][:4] == b"RIFF"
