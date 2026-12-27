"""Tests for Radiance STT platform (WS realtime, HTTP batch, and multimodal LLM)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

from homeassistant.components import stt
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import ATTR_ENTITY_ID, CONF_EXCLUDE, TargetKey
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
    floor_registry as fr,
    label_registry as lr,
)

from custom_components.radiance.const import (
    CONF_DEBUG_LOG_PROMPTS,
    CONF_DEBUG_LOG_RESPONSES,
    CONF_LANGUAGE,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_PREWARM_MODE,
    CONF_REASONING_EFFORT,
    CONF_REASONING_MAX_TOKENS,
    CONF_STREAMING,
    CONF_STT_CHAT_PROMPT,
    CONF_STT_DELAY,
    CONF_STT_KEYWORDS,
    CONF_STT_LANGUAGE_MODE,
    CONF_STT_MODE,
    CONF_STT_PRESEED_TARGETS,
    CONF_STT_PROMPT,
    CONF_TEMPERATURE,
    CONF_THINKING_MODE,
    CONF_TOP_P,
    DEFAULT_STT_CHAT_MAX_TOKENS,
    DEFAULT_STT_CHAT_PROMPT,
    DEFAULT_STT_CHAT_USER_PROMPT,
    DOMAIN,
    PREWARM_MODE_WHEN_LOADED,
    SERVICE_WARM_CACHE,
    STT_LANGUAGE_MODE_CUSTOM,
    STT_LANGUAGE_MODE_PIPELINE,
    STT_MODE_CHAT,
    SUBENTRY_STT,
    THINKING_MODE_DEFAULT,
    THINKING_MODE_EFFORT,
)
from custom_components.radiance.entity import _sanitize_messages_for_log
from custom_components.radiance.stt import (
    CHAT_SUPPORTED_LANGUAGES,
    SUPPORTED_LANGUAGES,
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
    # Default language mode is auto-detect (None); keywords are newline-formatted in prompt
    assert tr_cfg["language"] is None
    assert tr_cfg["prompt"] == "Smart home commands\nkitchen\nbedroom"
    assert "keywords" not in tr_cfg
    assert tr_cfg["delay"] == "low"


async def test_stt_language_modes_auto_pipeline_custom_and_legacy(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """STT language mode resolves auto, pipeline, custom (normalized), and legacy."""
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Pipeline ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_PIPELINE,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Custom ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_CUSTOM,
                CONF_LANGUAGE: "es-MX",
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Legacy Custom ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_LANGUAGE: "fr",
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000
        yield b"\x00" * 2000

    for entity_id, expected_lang in (
        ("stt.pipeline_asr", "en"),
        ("stt.custom_asr", "es"),
        ("stt.legacy_custom_asr", "fr"),
    ):
        entity = stt.async_get_speech_to_text_entity(hass, entity_id)
        assert entity is not None
        _ = [
            item
            async for item in entity.internal_async_process_audio_stream_with_progress(
                _pcm_metadata(), mic_stream()
            )
        ]
        tr_cfg = mock_radiance.realtime_updates[-1]["session"]["audio"]["input"][
            "transcription"
        ]
        assert tr_cfg["language"] == expected_lang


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


async def test_stt_target_preseed_floors_areas_devices_entities_labels_and_exclude(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """TargetSelector preseed resolves floors, areas, devices, entities, labels, and excludes."""
    floor_reg = fr.async_get(hass)
    upstairs = floor_reg.async_create("Upstairs", aliases={"Second Floor"})
    floor_reg.async_create("Basement")

    area_reg = ar.async_get(hass)
    living = area_reg.async_create("Living Room", aliases={"Front Room"})
    patio = area_reg.async_create("Patio")
    area_reg.async_create("Garage")

    label_reg = lr.async_get(hass)
    voice_label = label_reg.async_create("Voice Vocabulary")
    area_reg.async_update(patio.id, labels={voice_label.label_id})

    ent_reg = er.async_get(hass)
    lamp_entry = ent_reg.async_get_or_create(
        "light",
        "test",
        "target_lamp",
        suggested_object_id="target_lamp",
        original_name="Dining Sconce",
    )
    ent_reg.async_update_entity(
        lamp_entry.entity_id,
        aliases=[er.COMPUTED_NAME, "Table Lamp"],
        labels={voice_label.label_id},
    )
    hass.states.async_set(
        lamp_entry.entity_id, "off", {"friendly_name": "Dining Sconce"}
    )

    excluded_entry = ent_reg.async_get_or_create(
        "switch",
        "test",
        "target_excluded",
        suggested_object_id="target_excluded",
        original_name="Hidden Pump",
    )
    ent_reg.async_update_entity(excluded_entry.entity_id, labels={voice_label.label_id})
    hass.states.async_set(
        excluded_entry.entity_id, "off", {"friendly_name": "Hidden Pump"}
    )

    disabled_entry = ent_reg.async_get_or_create(
        "sensor",
        "test",
        "target_disabled",
        suggested_object_id="target_disabled",
        original_name="Disabled Diagnostic",
        disabled_by=er.RegistryEntryDisabler.USER,
    )
    ent_reg.async_update_entity(disabled_entry.entity_id, labels={voice_label.label_id})

    hass.states.async_set("person.kathryn", "home", {"friendly_name": "Kathryn"})
    hass.states.async_set("person.unselected", "home", {"friendly_name": "Unselected"})

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Target Seeded ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: "Household prompt.",
                CONF_STT_KEYWORDS: ["living room", "Radiance"],
                CONF_STT_PRESEED_TARGETS: {
                    TargetKey.FLOOR_ID: [upstairs.floor_id],
                    TargetKey.AREA_ID: [living.id],
                    TargetKey.ENTITY_ID: ["person.kathryn"],
                    TargetKey.LABEL_ID: [voice_label.label_id],
                    CONF_EXCLUDE: {
                        TargetKey.ENTITY_ID: [excluded_entry.entity_id],
                    },
                },
                CONF_STT_DELAY: "low",
            },
        )
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Also test device name resolution (enabled included, disabled excluded)
    dev_reg = dr.async_get(hass)
    sonos_dev = dev_reg.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("test", "sonos_arc")},
        name="Sonos Arc",
    )
    dev_reg.async_update_device(
        sonos_dev.id, name_by_user="Living Room Soundbar", labels={voice_label.label_id}
    )
    disabled_dev = dev_reg.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={("test", "old_hub")},
        name="Disabled Hub",
    )
    dev_reg.async_update_device(
        disabled_dev.id,
        disabled_by=dr.DeviceEntryDisabler.USER,
        labels={voice_label.label_id},
    )

    entity = stt.async_get_speech_to_text_entity(hass, "stt.target_seeded_asr")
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
    assert "keywords" not in tr_cfg
    prompt_lines = tr_cfg["prompt"].splitlines()
    assert prompt_lines[0] == "Household prompt."
    kws = prompt_lines[1:]
    assert kws[:2] == ["living room", "Radiance"]
    assert "Living Room" not in kws  # case-insensitive dedup with manual keyword
    assert "Upstairs" in kws
    assert "Second Floor" in kws
    assert "Basement" not in kws
    assert "Front Room" in kws
    assert "Patio" in kws  # resolved via label
    assert "Garage" not in kws
    assert "Living Room Soundbar" in kws  # resolved via labeled device
    assert "Kathryn" in kws
    assert "Unselected" not in kws
    assert "Dining Sconce" in kws  # resolved via labeled entity
    assert "Table Lamp" in kws
    assert "Hidden Pump" not in kws  # removed via exclude
    assert "Disabled Diagnostic" not in kws  # disabled entity skipped
    assert "Disabled Hub" not in kws  # disabled device skipped

    # Dynamic rename/alias update is picked up on the next call automatically
    area_reg.async_update(living.id, aliases={"Front Room", "Parlor"})
    _ = [
        item
        async for item in entity.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    tr_cfg_2 = mock_radiance.realtime_updates[1]["session"]["audio"]["input"][
        "transcription"
    ]
    assert "Parlor" in tr_cfg_2["prompt"].splitlines()[1:]


async def test_stt_realtime_default_delay_and_keywords_only_prompt(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Unset delay defaults to medium and keywords-only prompts format one per line."""
    kws = ["Coolertron 3000", "Alice Smith", "J. Bob Smith"]
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Default Delay RT ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_KEYWORDS: kws,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Keywords Only Batch ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: False,
                CONF_STT_KEYWORDS: kws,
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000
        yield b"\x00" * 2000

    rt_entity = stt.async_get_speech_to_text_entity(hass, "stt.default_delay_rt_asr")
    assert rt_entity is not None
    rt_results = [
        item
        async for item in rt_entity.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    finals = [r for r in rt_results if isinstance(r, stt.SpeechResult)]
    assert len(finals) == 1
    assert finals[0].result is stt.SpeechResultState.SUCCESS
    assert finals[0].text == "turn on the kitchen lights"

    tr_cfg = mock_radiance.realtime_updates[-1]["session"]["audio"]["input"][
        "transcription"
    ]
    assert tr_cfg["delay"] == "medium"
    assert tr_cfg["prompt"] == "Coolertron 3000\nAlice Smith\nJ. Bob Smith"
    assert "keywords" not in tr_cfg

    batch_entity = stt.async_get_speech_to_text_entity(
        hass, "stt.keywords_only_batch_asr"
    )
    assert batch_entity is not None
    batch_res = await batch_entity.internal_async_process_audio_stream(
        _pcm_metadata(), mic_stream()
    )
    assert batch_res.result is stt.SpeechResultState.SUCCESS
    assert batch_res.text == "turn on the kitchen lights"
    assert (
        mock_radiance.transcription_requests[-1]["prompt"]
        == "Coolertron 3000\nAlice Smith\nJ. Bob Smith"
    )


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
                CONF_STT_PRESEED_TARGETS: {TargetKey.ENTITY_ID: ["person.kathryn"]},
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
        == "Household voice commands\nSonos\nKathryn"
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
                CONF_STT_PRESEED_TARGETS: {
                    TargetKey.ENTITY_ID: ["person.kathryn", "person.siobhan"]
                },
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
    assert warm_body["messages"][0]["content"] == "Smart home\nSonos\nKathryn"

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
        == "Smart home\nSonos\nKathryn\nSiobhan"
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
    assert tr_cfg["prompt"] == "Current guest: Alistair\nSonos"
    assert "keywords" not in tr_cfg


async def test_stt_jinja_prompt_keywords_variable(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Templates referencing `keywords` control formatting across realtime, batch, and prewarm."""
    hass.states.async_set("person.alice", "home", {"friendly_name": "Alice Smith"})
    tpl = "{% if keywords %}Vocabulary: {{ keywords | join(', ') }}.{% endif %}"
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Custom Format RT",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: tpl,
                CONF_STT_KEYWORDS: ["Coolertron 3000"],
                CONF_STT_PRESEED_TARGETS: {TargetKey.ENTITY_ID: ["person.alice"]},
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Custom Format Batch",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: False,
                CONF_STT_PROMPT: tpl,
                CONF_STT_KEYWORDS: ["Coolertron 3000"],
                CONF_STT_PRESEED_TARGETS: {TargetKey.ENTITY_ID: ["person.alice"]},
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Empty Keywords RT",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: tpl,
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    expected = "Vocabulary: Coolertron 3000, Alice Smith."
    # Prewarm uses the exact same rendered template (no duplicate appended keywords)
    assert len(mock_radiance.chat_requests) == 1
    assert mock_radiance.chat_requests[0][0]["messages"][0]["content"] == expected

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000
        yield b"\x00" * 2000

    rt = stt.async_get_speech_to_text_entity(hass, "stt.custom_format_rt")
    assert rt is not None
    _ = [
        item
        async for item in rt.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    tr_cfg = mock_radiance.realtime_updates[0]["session"]["audio"]["input"][
        "transcription"
    ]
    assert tr_cfg["prompt"] == expected
    assert "keywords" not in tr_cfg

    batch = stt.async_get_speech_to_text_entity(hass, "stt.custom_format_batch")
    assert batch is not None
    await batch.internal_async_process_audio_stream(_pcm_metadata(), mic_stream())
    assert mock_radiance.transcription_requests[0]["prompt"] == expected

    empty_rt = stt.async_get_speech_to_text_entity(hass, "stt.empty_keywords_rt")
    assert empty_rt is not None
    _ = [
        item
        async for item in empty_rt.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    empty_cfg = mock_radiance.realtime_updates[1]["session"]["audio"]["input"][
        "transcription"
    ]
    assert "prompt" not in empty_cfg
    assert "keywords" not in empty_cfg


async def test_stt_invalid_jinja_prompt_returns_error_state(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Invalid Jinja prompt templates return SpeechResultState.ERROR cleanly."""
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Bad Prompt Realtime",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: "{{ unclosed",
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Bad Prompt Batch",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: False,
                CONF_STT_PROMPT: "{{ unclosed",
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000

    rt = stt.async_get_speech_to_text_entity(hass, "stt.bad_prompt_realtime")
    assert rt is not None
    rt_results = [
        item
        async for item in rt.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    assert len(rt_results) == 1
    assert isinstance(rt_results[0], stt.SpeechResult)
    assert rt_results[0].result is stt.SpeechResultState.ERROR

    batch = stt.async_get_speech_to_text_entity(hass, "stt.bad_prompt_batch")
    assert batch is not None
    batch_res = await batch.internal_async_process_audio_stream(
        _pcm_metadata(), mic_stream()
    )
    assert batch_res.result is stt.SpeechResultState.ERROR


async def test_stt_supported_languages_and_cold_non_chat_prewarm(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """STT supported languages match Radiance ASR and cold non-chat ASR skips prewarm."""
    mock_radiance.models.append(
        {
            "id": "cold-cohere-asr",
            "object": "model",
            "owned_by": "radiance",
            "state": "cold",
        }
    )

    def _wake_non_chat_on_error() -> None:
        for m in mock_radiance.models:
            if m["id"] == "cold-cohere-asr":
                m["state"] = "resident"
                m["capabilities"] = {"chat": False, "audio_transcription": True}

    mock_radiance.chat_error = (
        501,
        {"error": {"message": "model has no chat template", "type": "not_implemented"}},
        {},
    )
    _wake_non_chat_on_error()
    # Revert to cold until first chat attempt; auto_load_on_request will mark resident
    mock_radiance.models[-1]["state"] = "cold"
    mock_radiance.models[-1].pop("capabilities", None)
    mock_radiance.auto_load_on_request = True

    orig_maybe_mark = mock_radiance._maybe_mark_loaded

    def _mark_with_caps(model_id: str) -> None:
        orig_maybe_mark(model_id)
        if model_id == "cold-cohere-asr":
            for m in mock_radiance.models:
                if m["id"] == "cold-cohere-asr":
                    m["capabilities"] = {"chat": False, "audio_transcription": True}

    mock_radiance._maybe_mark_loaded = _mark_with_caps  # type: ignore[method-assign]
    mock_radiance.chat_error = None

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Cold Cohere",
            unique_id=None,
            data={CONF_MODEL: "cold-cohere-asr"},
        )
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)
    entity = stt.async_get_speech_to_text_entity(hass, "stt.cold_cohere")
    assert entity is not None
    for supported_tag in ("fil-PH", "fa-IR", "mk-MK", "yue-HK"):
        assert supported_tag in entity.supported_languages
    for unsupported_tag in ("he-IL", "no-NO", "uk-UA"):
        assert unsupported_tag not in entity.supported_languages

    # Simulate 501 when waking cold non-chat ASR via warm_cache
    def _reject_non_chat_after_wake(model_id: str) -> None:
        _mark_with_caps(model_id)
        mock_radiance.chat_error = (
            501,
            {"error": {"message": "no chat template"}},
            {},
        )

    mock_radiance._maybe_mark_loaded = _reject_non_chat_after_wake  # type: ignore[method-assign]
    # Move _maybe_mark_loaded before chat_error by invoking warm_cache when chat_error triggers after wake
    mock_radiance.models[-1]["state"] = "resident"
    mock_radiance.models[-1]["capabilities"] = {
        "chat": False,
        "audio_transcription": True,
    }
    mock_radiance.chat_error = (
        501,
        {"error": {"message": "no chat template"}},
        {},
    )
    warmable = entry.runtime_data.warmable_entities["stt.cold_cohere"]
    # Before coordinator refresh, coordinator still thinks cold-cohere-asr is cold
    assert await warmable.async_warm_cache(force=True) is False


async def test_stt_debug_logging_baseline_and_opt_in_toggles(
    hass: HomeAssistant,
    mock_radiance: MockRadianceServer,
    caplog: Any,
) -> None:
    """STT logs baseline counts/timing and respects debug_log_prompts / debug_log_responses."""
    hass.states.async_set("person.alice", "home", {"friendly_name": "Alice Smith"})
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Quiet RT STT",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: "QUIET_STT_PROMPT",
                CONF_STT_KEYWORDS: ["Sonos"],
                CONF_STT_PRESEED_TARGETS: {TargetKey.ENTITY_ID: ["person.alice"]},
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Verbose RT STT",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_PROMPT: "VERBOSE_STT_PROMPT",
                CONF_STT_KEYWORDS: ["Sonos"],
                CONF_STT_PRESEED_TARGETS: {TargetKey.ENTITY_ID: ["person.alice"]},
                CONF_DEBUG_LOG_PROMPTS: True,
                CONF_DEBUG_LOG_RESPONSES: True,
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000
        yield b"\x00" * 2000

    with caplog.at_level(logging.DEBUG, logger="custom_components.radiance"):
        caplog.clear()
        quiet = stt.async_get_speech_to_text_entity(hass, "stt.quiet_rt_stt")
        assert quiet is not None
        _ = [
            item
            async for item in quiet.internal_async_process_audio_stream_with_progress(
                _pcm_metadata(), mic_stream()
            )
        ]
        quiet_logs = caplog.text
        assert "Radiance realtime STT request for stt.quiet_rt_stt" in quiet_logs
        assert "keywords=2 [custom=1, preseeded=1]" in quiet_logs
        assert "QUIET_STT_PROMPT" not in quiet_logs
        assert "turn on the kitchen lights" not in quiet_logs

        caplog.clear()
        verbose = stt.async_get_speech_to_text_entity(hass, "stt.verbose_rt_stt")
        assert verbose is not None
        _ = [
            item
            async for item in verbose.internal_async_process_audio_stream_with_progress(
                _pcm_metadata(), mic_stream()
            )
        ]
        verb_logs = caplog.text
        assert "VERBOSE_STT_PROMPT\nSonos\nAlice Smith" in verb_logs
        assert "Radiance realtime STT transcript for stt.verbose_rt_stt" in verb_logs
        assert "turn on the kitchen lights" in verb_logs


def _add_multimodal_audio_model(
    mock_radiance: MockRadianceServer,
    model_id: str = "nemotron-3.5-bolt-e4b",
) -> None:
    mock_radiance.models.append(
        {
            "id": model_id,
            "object": "model",
            "owned_by": "radiance",
            "state": "resident",
            "capabilities": {
                "chat": True,
                "tools": True,
                "reasoning": True,
                "audio": True,
                "image": True,
            },
        }
    )
    mock_radiance.fleet["models"].append(
        {
            "id": model_id,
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


async def test_stt_chat_mode_transcription_prompts_ogg_and_errors(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Chat STT sends vocab-before-instruction, user text anchor, WAV/OGG, and handles templates."""
    _add_multimodal_audio_model(mock_radiance)
    hass.states.async_set("person.bob", "home", {"friendly_name": "Bob Jr."})

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Default",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_STT_KEYWORDS: ["Sonos"],
                CONF_STT_PRESEED_TARGETS: {TargetKey.ENTITY_ID: ["person.bob"]},
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Custom No Kw",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_STT_CHAT_PROMPT: "Transcribe {{ language }} audio accurately.",
                CONF_STT_KEYWORDS: ["Sonos"],
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Custom With Kw",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_STT_CHAT_PROMPT: (
                    "{% set ns = namespace(items=[]) %}"
                    "{% for k in keywords %}"
                    "{% set ns.items = ns.items + [k] %}{% break %}"
                    "{% endfor %}"
                    "Vocab={{ ns.items | join(';') }} Lang={{ language }}"
                ),
                CONF_STT_KEYWORDS: ["Sonos"],
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Empty Render",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_STT_CHAT_PROMPT: "{% if false %}{{ keywords }}{% endif %}",
                CONF_STT_KEYWORDS: ["Sonos"],
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Bad Template",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_STT_CHAT_PROMPT: "{{ unclosed",
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    async def pcm_stream() -> AsyncGenerator[bytes]:
        yield b"\x01\x00" * 800

    async def ogg_stream() -> AsyncGenerator[bytes]:
        yield b"OggS\x00\x02\x00\x00"

    # 1. Default prompt places comma-separated vocabulary ahead of instruction without ".."
    mock_radiance.chat_completion_text = "  Turn on the Sonos for Bob Jr.  "
    ent_def = stt.async_get_speech_to_text_entity(hass, "stt.chat_default")
    assert ent_def is not None
    res_def = [
        item
        async for item in ent_def.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), pcm_stream()
        )
    ]
    assert len(res_def) == 1
    assert isinstance(res_def[0], stt.SpeechResult)
    assert res_def[0].result is stt.SpeechResultState.SUCCESS
    assert res_def[0].text == "Turn on the Sonos for Bob Jr."

    req_def = mock_radiance.chat_requests[-1][0]
    assert req_def["temperature"] == 0.0
    assert req_def["max_tokens"] == DEFAULT_STT_CHAT_MAX_TOKENS
    assert req_def["enable_thinking"] is False
    assert req_def["reasoning_effort"] == "none"
    assert req_def["messages"][0]["content"] == (
        "Speech-to-text transcription. "
        "Possible proper nouns and device names: Sonos, Bob Jr. "
        "Output the complete verbatim transcript of all words spoken in the audio."
    )
    user_parts = req_def["messages"][1]["content"]
    assert user_parts[0]["type"] == "input_audio"
    assert user_parts[0]["input_audio"]["format"] == "wav"
    assert user_parts[1] == {"type": "text", "text": DEFAULT_STT_CHAT_USER_PROMPT}

    # 2. Custom prompt without {{ keywords }} prepends vocabulary + renders {{ language }} + OGG
    ogg_meta = stt.SpeechMetadata(
        language="fr-FR",
        format=stt.AudioFormats.OGG,
        codec=stt.AudioCodecs.OPUS,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )
    ent_no_kw = stt.async_get_speech_to_text_entity(hass, "stt.chat_custom_no_kw")
    assert ent_no_kw is not None
    await ent_no_kw.internal_async_process_audio_stream(ogg_meta, ogg_stream())
    req_no_kw = mock_radiance.chat_requests[-1][0]
    assert req_no_kw["messages"][0]["content"] == (
        "Possible proper nouns and device names: Sonos.\n\n"
        "Transcribe fr-FR audio accurately."
    )
    assert req_no_kw["messages"][1]["content"][0]["input_audio"]["format"] == "ogg"

    # 3. Custom prompt referencing {{ keywords }} renders verbatim
    ent_kw = stt.async_get_speech_to_text_entity(hass, "stt.chat_custom_with_kw")
    assert ent_kw is not None
    await ent_kw.internal_async_process_audio_stream(_pcm_metadata(), pcm_stream())
    assert (
        mock_radiance.chat_requests[-1][0]["messages"][0]["content"]
        == "Vocab=Sonos Lang=en-US"
    )

    # 4. Empty-rendering {{ keywords }} template falls back to default with keywords inserted
    ent_empty = stt.async_get_speech_to_text_entity(hass, "stt.chat_empty_render")
    assert ent_empty is not None
    await ent_empty.internal_async_process_audio_stream(_pcm_metadata(), pcm_stream())
    assert mock_radiance.chat_requests[-1][0]["messages"][0]["content"] == (
        "Speech-to-text transcription. "
        "Possible proper nouns and device names: Sonos. "
        "Output the complete verbatim transcript of all words spoken in the audio."
    )

    # 5. Invalid Jinja template returns SpeechResultState.ERROR
    ent_bad = stt.async_get_speech_to_text_entity(hass, "stt.chat_bad_template")
    assert ent_bad is not None
    bad_res = await ent_bad.internal_async_process_audio_stream(
        _pcm_metadata(), pcm_stream()
    )
    assert bad_res.result is stt.SpeechResultState.ERROR


async def test_stt_chat_supported_languages_and_base_lora_card_lookup(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Chat STT exposes broad multilingual BCP-47 list and resolves base:lora model cards."""
    _add_multimodal_audio_model(mock_radiance)
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Lora STT",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b:home",
                CONF_STT_MODE: STT_MODE_CHAT,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="ASR STT",
            unique_id=None,
            data={CONF_MODEL: "qwen3-asr"},
        ),
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Coordinator falls back to base model card for cold/unlisted base:lora name
    base_card = entry.runtime_data.coordinator.get_model_card(
        "nemotron-3.5-bolt-e4b:home"
    )
    assert base_card is not None
    assert base_card.id == "nemotron-3.5-bolt-e4b"

    chat_entity = stt.async_get_speech_to_text_entity(hass, "stt.chat_lora_stt")
    asr_entity = stt.async_get_speech_to_text_entity(hass, "stt.asr_stt")
    assert chat_entity is not None
    assert asr_entity is not None

    assert set(SUPPORTED_LANGUAGES).issubset(CHAT_SUPPORTED_LANGUAGES)
    assert chat_entity.supported_languages == CHAT_SUPPORTED_LANGUAGES
    for lang in ("yue-HK", "uk-UA", "he-IL", "no-NO", "en-GB", "pt-BR"):
        assert lang in chat_entity.supported_languages

    assert asr_entity.supported_languages == SUPPORTED_LANGUAGES
    assert "uk-UA" not in asr_entity.supported_languages


async def test_stt_chat_sampling_thinking_headroom_and_length_warning(
    hass: HomeAssistant,
    mock_radiance: MockRadianceServer,
    caplog: Any,
) -> None:
    """Chat STT handles explicit overrides, thinking budget headroom, unlimited thinking, and length warning."""
    _add_multimodal_audio_model(mock_radiance)
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Overrides",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_TEMPERATURE: 0.2,
                CONF_TOP_P: 0.9,
                CONF_MAX_TOKENS: 1024,
                CONF_THINKING_MODE: THINKING_MODE_EFFORT,
                CONF_REASONING_EFFORT: "low",
                CONF_REASONING_MAX_TOKENS: 256,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Budget Headroom",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_THINKING_MODE: THINKING_MODE_DEFAULT,
                CONF_REASONING_MAX_TOKENS: 300,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Unlimited Thinking",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_THINKING_MODE: THINKING_MODE_EFFORT,
                CONF_REASONING_EFFORT: "medium",
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    async def pcm_stream() -> AsyncGenerator[bytes]:
        yield b"\x01\x00" * 800

    # 1. Explicit overrides respected
    ent_ovr = stt.async_get_speech_to_text_entity(hass, "stt.chat_overrides")
    assert ent_ovr is not None
    await ent_ovr.internal_async_process_audio_stream(_pcm_metadata(), pcm_stream())
    req_ovr = mock_radiance.chat_requests[-1][0]
    assert req_ovr["temperature"] == 0.2
    assert req_ovr["top_p"] == 0.9
    assert req_ovr["max_tokens"] == 1024
    assert req_ovr["reasoning_effort"] == "low"
    assert req_ovr["reasoning"] == {"max_tokens": 256}
    assert "enable_thinking" not in req_ovr

    # 2. Blank max_tokens + thinking budget -> expands to 512 + budget
    ent_budget = stt.async_get_speech_to_text_entity(hass, "stt.chat_budget_headroom")
    assert ent_budget is not None
    await ent_budget.internal_async_process_audio_stream(_pcm_metadata(), pcm_stream())
    req_budget = mock_radiance.chat_requests[-1][0]
    assert req_budget["max_tokens"] == DEFAULT_STT_CHAT_MAX_TOKENS + 300
    assert req_budget["reasoning"] == {"max_tokens": 300}

    # 3. Blank max_tokens + thinking enabled without budget -> omits max_tokens
    ent_unlim = stt.async_get_speech_to_text_entity(hass, "stt.chat_unlimited_thinking")
    assert ent_unlim is not None
    mock_radiance.chat_completion_text = ""
    mock_radiance.chat_completion_finish_reason = "length"
    with caplog.at_level(logging.WARNING, logger="custom_components.radiance"):
        caplog.clear()
        res_empty = await ent_unlim.internal_async_process_audio_stream(
            _pcm_metadata(), pcm_stream()
        )
    assert res_empty.result is stt.SpeechResultState.SUCCESS
    assert res_empty.text == ""
    req_unlim = mock_radiance.chat_requests[-1][0]
    assert "max_tokens" not in req_unlim
    assert req_unlim["reasoning_effort"] == "medium"
    assert "finish_reason=length" in caplog.text


async def test_stt_chat_prewarm_language_resolution_and_debug_redaction(
    hass: HomeAssistant,
    mock_radiance: MockRadianceServer,
    caplog: Any,
    monkeypatch: Any,
) -> None:
    """Chat STT pre-warms with matching language/thinking params and redacts base64 audio."""
    _add_multimodal_audio_model(mock_radiance)

    @dataclass
    class _FakePipeline:
        stt_engine: str | None
        stt_language: str | None

    fake_ap = ModuleType("homeassistant.components.assist_pipeline")
    fake_ap.PipelineNotFound = KeyError  # type: ignore[attr-defined]
    fake_ap.async_get_pipeline = lambda _hass: _FakePipeline(  # type: ignore[attr-defined]
        stt_engine="stt.chat_warm", stt_language="de-DE"
    )
    fake_ap.async_get_pipelines = lambda _hass: [  # type: ignore[attr-defined]
        _FakePipeline(stt_engine="stt.chat_warm", stt_language="de-DE")
    ]
    monkeypatch.setitem(
        sys.modules, "homeassistant.components.assist_pipeline", fake_ap
    )
    hass.config.components.add("assist_pipeline")

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Warm",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_STT_CHAT_PROMPT: "Transcribe ({{ language }}).",
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
                CONF_DEBUG_LOG_PROMPTS: True,
                CONF_DEBUG_LOG_RESPONSES: True,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Chat Fallback Lang",
            unique_id=None,
            data={
                CONF_MODEL: "nemotron-3.5-bolt-e4b",
                CONF_STT_MODE: STT_MODE_CHAT,
                CONF_STT_CHAT_PROMPT: "Fallback ({{ language }}).",
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
        ),
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Initial pre-warm resolved de-DE from Assist pipeline for stt.chat_warm
    warm_reqs = {
        req[0]["messages"][0]["content"]: req[0] for req in mock_radiance.chat_requests
    }
    assert "Transcribe (de-DE)." in warm_reqs
    assert warm_reqs["Transcribe (de-DE)."]["enable_thinking"] is False
    assert warm_reqs["Transcribe (de-DE)."]["reasoning_effort"] == "none"

    # stt.chat_fallback_lang had no matching pipeline -> resolved HA config language
    fallback_prompts = [p for p in warm_reqs if p.startswith("Fallback (")]
    assert len(fallback_prompts) == 1
    assert fallback_prompts[0] != "Fallback ()."

    # Live turn updates _last_language so subsequent forced warm uses live language
    mock_radiance.chat_completion_text = "Hallo Welt"
    mock_radiance.chat_completion_reasoning = "Heard German greeting."
    ent = stt.async_get_speech_to_text_entity(hass, "stt.chat_warm")
    assert ent is not None

    async def pcm_stream() -> AsyncGenerator[bytes]:
        yield b"\x01\x02" * 800

    es_meta = stt.SpeechMetadata(
        language="es-MX",
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )
    with caplog.at_level(logging.DEBUG, logger="custom_components.radiance"):
        caplog.clear()
        res = await ent.internal_async_process_audio_stream(es_meta, pcm_stream())
    assert res.text == "Hallo Welt"
    assert "Radiance chat STT request for stt.chat_warm" in caplog.text
    assert "prefix_hash=" in caplog.text
    assert "Transcribe (es-MX)." in caplog.text
    assert DEFAULT_STT_CHAT_USER_PROMPT in caplog.text
    assert "Heard German greeting." in caplog.text
    assert "Hallo Welt" in caplog.text
    # Raw base64 audio payload must never appear in logs
    sent_b64 = mock_radiance.chat_requests[-1][0]["messages"][1]["content"][0][
        "input_audio"
    ]["data"]
    assert sent_b64 not in caplog.text

    warmable = entry.runtime_data.warmable_entities["stt.chat_warm"]
    assert await warmable.async_warm_cache(force=True) is True
    assert (
        mock_radiance.chat_requests[-1][0]["messages"][0]["content"]
        == "Transcribe (es-MX)."
    )

    # _sanitize_messages_for_log redacts input_audio.data cleanly
    sanitized = _sanitize_messages_for_log(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "QUJDRA==", "format": "wav"},
                    },
                    {"type": "text", "text": DEFAULT_STT_CHAT_USER_PROMPT},
                ],
            }
        ]
    )
    assert sanitized[0]["content"][0]["input_audio"] == {
        "data": "<wav, 8 chars>",
        "format": "wav",
    }
    assert sanitized[0]["content"][1] == {
        "type": "text",
        "text": DEFAULT_STT_CHAT_USER_PROMPT,
    }
    assert DEFAULT_STT_CHAT_PROMPT.startswith("Speech-to-text transcription.")
