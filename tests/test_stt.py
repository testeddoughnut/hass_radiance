"""Tests for Radiance STT platform (WS realtime streaming and HTTP batch)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.components import conversation, stt
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import ATTR_ENTITY_ID
from homeassistant.helpers import (
    area_registry as ar,
    entity_registry as er,
    floor_registry as fr,
)

from custom_components.radiance.const import (
    CONF_LANGUAGE,
    CONF_MODEL,
    CONF_PREWARM_MODE,
    CONF_STREAMING,
    CONF_STT_DELAY,
    CONF_STT_KEYWORDS,
    CONF_STT_PRESEED_AREAS_FLOORS,
    CONF_STT_PRESEED_EXPOSED_ENTITIES,
    CONF_STT_PRESEED_PERSONS,
    CONF_STT_PROMPT,
    DOMAIN,
    PREWARM_MODE_WHEN_LOADED,
    SERVICE_WARM_CACHE,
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
                CONF_STT_KEYWORDS: ["kitchen", "bedroom"],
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


async def test_stt_dynamic_preseed_realtime_and_dedup(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Preseeded persons, areas/floors, and exposed entities merge dynamically."""
    floor_reg = fr.async_get(hass)
    floor_reg.async_create("Upstairs", aliases={"Second Floor"})

    area_reg = ar.async_get(hass)
    area_reg.async_create("Living Room", aliases={"Front Room"})

    ent_reg = er.async_get(hass)
    lamp_entry = ent_reg.async_get_or_create(
        "light",
        "test",
        "lamp_1",
        suggested_object_id="sconce",
        original_name="Dining Sconce",
    )
    ent_reg.async_update_entity(
        lamp_entry.entity_id,
        aliases=[er.COMPUTED_NAME, "Table Lamp"],
    )
    hass.states.async_set(
        lamp_entry.entity_id, "off", {"friendly_name": "Dining Sconce"}
    )
    async_expose_entity(hass, conversation.DOMAIN, lamp_entry.entity_id, True)

    hidden_entry = ent_reg.async_get_or_create(
        "sensor",
        "test",
        "hidden_1",
        suggested_object_id="secret_metric",
        original_name="Secret Metric",
    )
    hass.states.async_set(
        hidden_entry.entity_id, "42", {"friendly_name": "Secret Metric"}
    )
    async_expose_entity(hass, conversation.DOMAIN, hidden_entry.entity_id, False)

    # Person entity (does not need to be exposed to Assist)
    hass.states.async_set("person.kathryn", "home", {"friendly_name": "Kathryn"})

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Seeded ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: "Keep custom prompt intact.",
                CONF_STT_KEYWORDS: ["living room", "Radiance"],
                CONF_STT_PRESEED_EXPOSED_ENTITIES: True,
                CONF_STT_PRESEED_AREAS_FLOORS: True,
                CONF_STT_PRESEED_PERSONS: True,
                CONF_STT_DELAY: "low",
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    entity = stt.async_get_speech_to_text_entity(hass, "stt.seeded_asr")
    assert entity is not None

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000
        yield b"\x00" * 2000

    _ = [
        item
        async for item in entity.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]

    tr_cfg = mock_radiance.realtime_updates[0]["session"]["audio"]["input"][
        "transcription"
    ]
    assert tr_cfg["prompt"] == "Keep custom prompt intact."
    kws = tr_cfg["keywords"]
    # Manual keywords first; case-insensitive dedup drops duplicate "Living Room"
    assert kws[:2] == ["living room", "Radiance"]
    assert "Living Room" not in kws
    assert "Kathryn" in kws
    assert "Upstairs" in kws
    assert "Second Floor" in kws
    assert "Front Room" in kws
    assert "Dining Sconce" in kws
    assert "Table Lamp" in kws
    assert "Secret Metric" not in kws

    # Dynamic update: adding a new person after setup appears on the next call
    hass.states.async_set("person.siobhan", "home", {"friendly_name": "Siobhan"})
    _ = [
        item
        async for item in entity.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    tr_cfg_2 = mock_radiance.realtime_updates[1]["session"]["audio"]["input"][
        "transcription"
    ]
    assert "Siobhan" in tr_cfg_2["keywords"]


async def test_stt_batch_merges_prompt_and_preseeded_keywords(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Batch HTTP STT appends keywords/preseeds after the custom prompt."""
    hass.states.async_set("person.kathryn", "home", {"friendly_name": "Kathryn"})
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Batch Seeded ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: False,
                CONF_STT_PROMPT: "Household voice commands",
                CONF_STT_KEYWORDS: ["Sonos"],
                CONF_STT_PRESEED_PERSONS: True,
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    entity = stt.async_get_speech_to_text_entity(hass, "stt.batch_seeded_asr")
    assert entity is not None

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x01\x00" * 800

    result = await entity.internal_async_process_audio_stream(
        _pcm_metadata(), mic_stream()
    )
    assert result.result is stt.SpeechResultState.SUCCESS
    assert (
        mock_radiance.transcription_requests[0]["prompt"]
        == "Household voice commands\nSonos, Kathryn"
    )


async def test_stt_prefix_cache_prewarm_and_skip_non_chat_asr(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Chat-capable ASR models pre-warm their context prefix; non-chat ASR skips cleanly."""
    mock_radiance.models.append(
        {
            "id": "cohere-asr",
            "object": "model",
            "owned_by": "radiance",
            "state": "resident",
            "capabilities": {
                "chat": False,
                "audio_transcription": True,
            },
        }
    )
    mock_radiance.fleet["models"].append(
        {
            "id": "cohere-asr",
            "state": "resident",
            "tp": 1,
            "cards": [0],
            "pinned": False,
            "in_flight": 0,
            "waiting": 0,
            "loads": 1,
            "restores": 0,
        }
    )
    hass.states.async_set("person.kathryn", "home", {"friendly_name": "Kathryn"})

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Warm ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STT_PROMPT: "Smart home",
                CONF_STT_KEYWORDS: ["Sonos"],
                CONF_STT_PRESEED_PERSONS: True,
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Cohere ASR",
            unique_id=None,
            data={
                CONF_MODEL: "cohere-asr",
                CONF_STT_PROMPT: "Ignored by cross-attention ASR",
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
        ),
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Only qwen3-asr warmed; cohere-asr (chat=False) skipped gracefully
    assert len(mock_radiance.chat_requests) == 1
    warm_body = mock_radiance.chat_requests[0][0]
    assert warm_body["model"] == "qwen3-asr"
    assert warm_body["priority"] == -1
    assert warm_body["max_tokens"] == 1
    assert warm_body["messages"][0]["content"] == "Smart home\nSonos, Kathryn"

    warm_state = hass.states.get("stt.warm_asr")
    assert warm_state is not None
    assert warm_state.attributes["cache_warmed"] is True

    warm_bs = hass.states.get("binary_sensor.warm_asr_prefix_cache_warmed")
    assert warm_bs is not None
    assert warm_bs.state == "on"

    cohere_bs = hass.states.get("binary_sensor.cohere_asr_prefix_cache_warmed")
    assert cohere_bs is not None
    assert cohere_bs.state == "off"

    # Adding a new person changes the rendered context digest -> next warm re-warms
    warm_entity = entry.runtime_data.warmable_entities["stt.warm_asr"]
    assert await warm_entity.async_warm_cache(force=False) is False

    hass.states.async_set("person.siobhan", "home", {"friendly_name": "Siobhan"})
    assert await warm_entity.async_warm_cache(force=False) is True
    assert (
        mock_radiance.chat_requests[-1][0]["messages"][0]["content"]
        == "Smart home\nSonos, Kathryn, Siobhan"
    )

    # Manual radiance.warm_cache service works on STT entities
    before = len(mock_radiance.chat_requests)
    await hass.services.async_call(
        DOMAIN,
        SERVICE_WARM_CACHE,
        {ATTR_ENTITY_ID: ["stt.warm_asr"]},
        blocking=True,
    )
    assert len(mock_radiance.chat_requests) == before + 1


async def test_stt_jinja_prompt_rendering(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """STT context prompt renders Home Assistant Jinja templates dynamically."""
    hass.states.async_set("input_text.guest_name", "Alistair")
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Jinja ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: "Current guest: {{ states('input_text.guest_name') }}",
                CONF_STT_KEYWORDS: ["Sonos"],
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    entity = stt.async_get_speech_to_text_entity(hass, "stt.jinja_asr")
    assert entity is not None

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000
        yield b"\x00" * 2000

    _ = [
        item
        async for item in entity.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    tr_cfg = mock_radiance.realtime_updates[0]["session"]["audio"]["input"][
        "transcription"
    ]
    assert tr_cfg["prompt"] == "Current guest: Alistair"
    assert tr_cfg["keywords"] == ["Sonos"]
