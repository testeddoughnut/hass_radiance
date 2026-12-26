"""Tests for Radiance STT platform (WS realtime streaming and HTTP batch)."""

from __future__ import annotations

import logging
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
    CONF_MODEL,
    CONF_PREWARM_MODE,
    CONF_STREAMING,
    CONF_STT_DELAY,
    CONF_STT_KEYWORDS,
    CONF_STT_LANGUAGE_MODE,
    CONF_STT_PRESEED_TARGETS,
    CONF_STT_PROMPT,
    DOMAIN,
    PREWARM_MODE_WHEN_LOADED,
    SERVICE_WARM_CACHE,
    STT_LANGUAGE_MODE_AUTO,
    STT_LANGUAGE_MODE_CUSTOM,
    STT_LANGUAGE_MODE_PIPELINE,
    SUBENTRY_STT,
)
from custom_components.radiance.stt import (
    _is_context_echo,
    _strip_trailing_keyword_echo,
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


def test_stt_echo_guard_heuristics() -> None:
    """Echo guard catches verbatim/partial context dumps without false positives."""
    keywords = [
        "First",
        "Second",
        "Amelia's Bedroom",
        "Master Bedroom",
        "Loft",
        "Front Door",
        "Kitchen",
        "Living Room",
        "Living Room Light",
        "Loft Light",
        "Master Bedroom Light",
        "Office Light",
    ]
    # Full verbatim keyword echo
    assert _is_context_echo(", ".join(keywords), prompt=None, keywords=keywords) is True
    # Truncated prefix echo with slightly drifted punctuation
    assert (
        _is_context_echo(
            "First. Second. Amelia's Bedroom, Master Bedroom, Loft",
            prompt=None,
            keywords=keywords,
        )
        is True
    )
    # Gapped ordered keyword dump
    assert (
        _is_context_echo(
            "First, Amelia's Bedroom, Front Door, Living Room, Office Light",
            prompt=None,
            keywords=keywords,
        )
        is True
    )
    # Custom prompt echoed verbatim
    assert (
        _is_context_echo(
            "Smart home voice commands for the Bennett house.",
            prompt="Smart home voice commands for the Bennett house",
            keywords=None,
        )
        is True
    )

    # Legitimate short answers and commands MUST NOT be suppressed
    assert _is_context_echo("Living Room", prompt=None, keywords=keywords) is False
    assert (
        _is_context_echo("Master Bedroom Light", prompt=None, keywords=keywords)
        is False
    )
    assert (
        _is_context_echo(
            "Living room light and master bedroom light",
            prompt=None,
            keywords=keywords,
        )
        is False
    )
    assert (
        _is_context_echo(
            "Turn off the Kitchen, Living Room, and Office Light",
            prompt=None,
            keywords=keywords,
        )
        is False
    )
    assert (
        _is_context_echo(
            "What time is it?",
            prompt="Smart home voice commands for the Bennett house",
            keywords=keywords,
        )
        is False
    )


def test_stt_trailing_keyword_echo_trimming() -> None:
    """Trailing keyword-list continuations are trimmed while preserving spoken text."""
    kws = ["Coolertron 3000", "Alice Smith", "J. Bob Smith"]
    assert (
        _strip_trailing_keyword_echo(
            "What's the status of the Coolertron 3000, Alice Smith, J. Bob Smith?",
            keywords=kws,
        )
        == "What's the status of the Coolertron 3000?"
    )
    assert (
        _strip_trailing_keyword_echo(
            "What's the status of the Coolertron 3000? Alice Smith, J. Bob Smith.",
            keywords=kws,
        )
        == "What's the status of the Coolertron 3000?"
    )
    assert (
        _strip_trailing_keyword_echo(
            "Check the Coolertron 3000, Alice Smith, J. Bob Smith",
            keywords=kws,
        )
        == "Check the Coolertron 3000"
    )

    # Legitimate utterances must remain intact
    device_kws = ["Kitchen", "Living Room", "Office Light"]
    assert (
        _strip_trailing_keyword_echo(
            "Turn off the Kitchen, Living Room, and Office Light",
            keywords=device_kws,
        )
        == "Turn off the Kitchen, Living Room, and Office Light"
    )
    assert (
        _strip_trailing_keyword_echo(
            "Check Alice Smith, J. Bob Smith?",
            keywords=kws,
        )
        == "Check Alice Smith, J. Bob Smith?"
    )
    assert (
        _strip_trailing_keyword_echo(
            "What's the status of the Coolertron 3000?",
            keywords=kws,
        )
        == "What's the status of the Coolertron 3000?"
    )
    # Full-utterance echoes (anchor_start == 0) are left to _is_context_echo
    assert (
        _strip_trailing_keyword_echo(
            "Coolertron 3000, Alice Smith, J. Bob Smith",
            keywords=kws,
        )
        == "Coolertron 3000, Alice Smith, J. Bob Smith"
    )


async def test_stt_trailing_keyword_echo_trimmed_in_realtime_and_batch(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Realtime and batch STT trim trailing keyword continuations and default delay to medium."""
    hallucinated = (
        "What's the status of the Coolertron 3000, Alice Smith, J. Bob Smith?"
    )
    mock_radiance.realtime_partials = [
        (
            "What's the status of the Coolertron 3000",
            ", Alice Smith, J. Bob Smith?",
        )
    ]
    mock_radiance.realtime_transcript = hallucinated
    mock_radiance.transcription_text = hallucinated

    kws = ["Coolertron 3000", "Alice Smith", "J. Bob Smith"]
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Trim Realtime ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_KEYWORDS: kws,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Trim Batch ASR",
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

    rt_entity = stt.async_get_speech_to_text_entity(hass, "stt.trim_realtime_asr")
    assert rt_entity is not None
    rt_results = [
        item
        async for item in rt_entity.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    partials = [r.text for r in rt_results if isinstance(r, stt.PartialSpeechResult)]
    finals = [r for r in rt_results if isinstance(r, stt.SpeechResult)]
    assert all("Alice" not in p for p in partials)
    assert len(finals) == 1
    assert finals[0].result is stt.SpeechResultState.SUCCESS
    assert finals[0].text == "What's the status of the Coolertron 3000?"

    tr_cfg = mock_radiance.realtime_updates[-1]["session"]["audio"]["input"][
        "transcription"
    ]
    assert tr_cfg["delay"] == "medium"
    assert tr_cfg["prompt"] == "Coolertron 3000\nAlice Smith\nJ. Bob Smith"
    assert "keywords" not in tr_cfg

    batch_entity = stt.async_get_speech_to_text_entity(hass, "stt.trim_batch_asr")
    assert batch_entity is not None
    batch_res = await batch_entity.internal_async_process_audio_stream(
        _pcm_metadata(), mic_stream()
    )
    assert batch_res.result is stt.SpeechResultState.SUCCESS
    assert batch_res.text == "What's the status of the Coolertron 3000?"


async def test_stt_echo_guard_suppresses_realtime_and_batch_hallucinations(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Realtime and batch STT suppress context-echo transcripts cleanly."""
    echo_text = "First, Second, Amelia's Bedroom, Master Bedroom, Loft, Front Door"
    mock_radiance.realtime_partials = [
        ("First, Second, Amelia's Bedroom, ", "Master Bedroom, Loft")
    ]
    mock_radiance.realtime_transcript = echo_text

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Echo Realtime ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: True,
                CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_AUTO,
                CONF_STT_KEYWORDS: [
                    "First",
                    "Second",
                    "Amelia's Bedroom",
                    "Master Bedroom",
                    "Loft",
                    "Front Door",
                ],
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_STT,
            title="Echo Batch ASR",
            unique_id=None,
            data={
                CONF_MODEL: "qwen3-asr",
                CONF_STREAMING: False,
                CONF_STT_KEYWORDS: [
                    "First",
                    "Second",
                    "Amelia's Bedroom",
                    "Master Bedroom",
                    "Loft",
                    "Front Door",
                ],
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    async def mic_stream() -> AsyncGenerator[bytes]:
        yield b"\x00" * 2000
        yield b"\x00" * 2000

    rt_entity = stt.async_get_speech_to_text_entity(hass, "stt.echo_realtime_asr")
    assert rt_entity is not None
    rt_results = [
        item
        async for item in rt_entity.internal_async_process_audio_stream_with_progress(
            _pcm_metadata(), mic_stream()
        )
    ]
    assert [r for r in rt_results if isinstance(r, stt.PartialSpeechResult)] == []
    finals = [r for r in rt_results if isinstance(r, stt.SpeechResult)]
    assert len(finals) == 1
    assert finals[0].result is stt.SpeechResultState.SUCCESS
    assert finals[0].text == ""

    batch_entity = stt.async_get_speech_to_text_entity(hass, "stt.echo_batch_asr")
    assert batch_entity is not None
    batch_res = await batch_entity.internal_async_process_audio_stream(
        _pcm_metadata(), mic_stream()
    )
    assert batch_res.result is stt.SpeechResultState.SUCCESS
    assert batch_res.text == ""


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
