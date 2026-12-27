"""Tests for Radiance server config flow and subentry flows."""

from __future__ import annotations

import json
from pathlib import Path
import string
from typing import TYPE_CHECKING, Any

from homeassistant import config_entries
from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.const import CONF_LLM_HASS_API, CONF_NAME, CONF_PROMPT, TargetKey
from homeassistant.data_entry_flow import FlowResultType, section
from homeassistant.helpers import (
    area_registry as ar,
    entity_registry as er,
    floor_registry as fr,
    llm,
)
from homeassistant.helpers.selector import (
    LanguageSelector,
    SelectSelector,
    SelectSelectorMode,
    TargetSelector,
    TemplateSelector,
    TextSelector,
)

from custom_components.radiance.client import ModelCard
from custom_components.radiance.config_flow import _matches_kind, _model_select_options
from custom_components.radiance.const import (
    CONF_API_KEY,
    CONF_CHAT_MODEL,
    CONF_CLEAR_API_KEY,
    CONF_CONTINUE_CONVERSATION,
    CONF_DEBUG_LOG_PROMPTS,
    CONF_DEBUG_LOG_RESPONSES,
    CONF_DEBUG_LOG_TOOLS,
    CONF_ENABLE_FLEET_MONITORING,
    CONF_IMAGE_GUIDANCE,
    CONF_IMAGE_MODEL,
    CONF_IMAGE_SIZE,
    CONF_IMAGE_STEPS,
    CONF_INSTRUCTIONS,
    CONF_LANGUAGE,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_PARALLEL_TOOL_CALLS,
    CONF_PREWARM_MODE,
    CONF_REASONING_EFFORT,
    CONF_REASONING_MAX_TOKENS,
    CONF_SEND_SESSION_ID,
    CONF_SKIP_SSL_VALIDATION,
    CONF_SPLIT_GRANULARITY,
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
    CONF_URL,
    CONF_VOICE,
    DEFAULT_STT_CHAT_PROMPT,
    DOMAIN,
    PREWARM_MODE_OFF,
    PREWARM_MODE_WHEN_LOADED,
    REASONING_EFFORT_OPTIONS,
    SECTION_ADVANCED_SETTINGS,
    SECTION_DEBUG_LOGGING,
    SECTION_IMAGE_SETTINGS,
    SECTION_MODEL_SETTINGS,
    SECTION_REASONING_SETTINGS,
    SECTION_SPEECH_SETTINGS,
    SPLIT_GRANULARITY_CLAUSE,
    STT_LANGUAGE_MODE_AUTO,
    STT_LANGUAGE_MODE_CUSTOM,
    STT_MODE_BATCH,
    STT_MODE_CHAT,
    STT_MODE_REALTIME,
    SUBENTRY_AI_TASK_DATA,
    SUBENTRY_AI_TASK_EVALUATE,
    SUBENTRY_CONVERSATION,
    SUBENTRY_STT,
    SUBENTRY_TTS,
    THINKING_MODE_DEFAULT,
    THINKING_MODE_EFFORT,
    THINKING_MODE_OFF,
)

from .conftest import StaticTestAPI, setup_radiance_entry
from .mock_radiance import MockRadianceServer, default_models

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

COMPONENT_DIR = (
    Path(__file__).resolve().parent.parent / "custom_components" / "radiance"
)


def _schema_fields(data_schema: Any) -> dict[str, Any]:
    """Return mapping of field/section key name -> validator from a probatio Schema."""
    return {
        (key.schema if hasattr(key, "schema") else key): val
        for key, val in data_schema.schema.items()
    }


def test_model_select_options_prioritize_capabilities_and_include_cold() -> None:
    cards = [ModelCard.from_dict(m) for m in default_models()]

    chat_opts = [o["value"] for o in _model_select_options(cards, "chat")]
    assert chat_opts[0] == "qwen4-35b"
    assert "cold-chat-model" in chat_opts
    assert "qwen-image" not in chat_opts

    img_opts = [o["value"] for o in _model_select_options(cards, "image")]
    assert img_opts[0] == "qwen-image"
    assert "cold-chat-model" in img_opts

    dec_opts = [o["value"] for o in _model_select_options(cards, "decision")]
    assert dec_opts[0] == "clef-2"

    tts_opts = [o["value"] for o in _model_select_options(cards, "tts")]
    assert tts_opts[0] == "ming3-tts"

    stt_opts = [o["value"] for o in _model_select_options(cards, "stt")]
    assert stt_opts[0] == "qwen3-asr"
    assert "cold-chat-model" in stt_opts


def test_strings_and_translations_in_sync_and_valid() -> None:
    """strings.json and translations/en.json must stay identical and consistent."""
    strings_text = (COMPONENT_DIR / "strings.json").read_text(encoding="utf-8")
    en_text = (COMPONENT_DIR / "translations" / "en.json").read_text(encoding="utf-8")
    assert strings_text == en_text

    parsed = json.loads(strings_text)
    assert parsed["selector"]["reasoning_effort"]["options"]["xhigh"] == "Very high"

    def _check_step_container(container: dict[str, Any]) -> None:
        for step in container.get("step", {}).values():
            data = step.get("data", {})
            for key in step.get("data_description", {}):
                assert key in data, f"data_description key {key!r} missing from data"
            for sec_name, sec in step.get("sections", {}).items():
                sec_data = sec.get("data", {})
                for key in sec.get("data_description", {}):
                    assert key in sec_data, (
                        f"section {sec_name!r} data_description key {key!r} missing from data"
                    )

    def _check_placeholders(obj: Any, path: str = "") -> None:
        if isinstance(obj, str):
            assert "{{" not in obj, (
                f"Double braces forbidden in translation {path}: {obj!r}"
            )
            assert "}}" not in obj, (
                f"Double braces forbidden in translation {path}: {obj!r}"
            )
            for _, field_name, format_spec, conversion in string.Formatter().parse(obj):
                if field_name is not None:
                    assert field_name.isidentifier(), (
                        f"Invalid placeholder {field_name!r} in {path}: {obj!r}"
                    )
                    assert not format_spec, f"Format spec forbidden in {path}: {obj!r}"
                    assert conversion is None, (
                        f"Conversion forbidden in {path}: {obj!r}"
                    )
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _check_placeholders(v, f"{path}.{k}" if path else str(k))

    _check_placeholders(parsed)

    _check_step_container(parsed["config"])
    for sub in parsed["config_subentries"].values():
        _check_step_container(sub)


async def test_server_config_flow_success_reconfigure_and_errors(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    fields = _schema_fields(result["data_schema"])
    assert SECTION_ADVANCED_SETTINGS in fields
    assert isinstance(fields[SECTION_ADVANCED_SETTINGS], section)
    assert fields[SECTION_ADVANCED_SETTINGS].options["collapsed"] is True

    # Invalid URL
    bad_url = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_URL: "not-a-url",
            SECTION_ADVANCED_SETTINGS: {
                CONF_SKIP_SSL_VALIDATION: False,
                CONF_ENABLE_FLEET_MONITORING: True,
            },
        },
    )
    assert bad_url["type"] is FlowResultType.FORM
    assert bad_url["errors"][CONF_URL] == "invalid_url"

    # Wrong API key
    bad_auth = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_URL: mock_radiance.base_url,
            CONF_API_KEY: "wrong-key",
            SECTION_ADVANCED_SETTINGS: {
                CONF_SKIP_SSL_VALIDATION: False,
                CONF_ENABLE_FLEET_MONITORING: True,
            },
        },
    )
    assert bad_auth["type"] is FlowResultType.FORM
    assert bad_auth["errors"]["base"] == "invalid_auth"

    # Success (strips trailing /v1/ and flattens advanced_settings into entry.data)
    ok = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_URL: f"{mock_radiance.base_url}/v1/",
            CONF_API_KEY: "test-key",
            SECTION_ADVANCED_SETTINGS: {
                CONF_SKIP_SSL_VALIDATION: True,
                CONF_ENABLE_FLEET_MONITORING: False,
            },
        },
    )
    assert ok["type"] is FlowResultType.CREATE_ENTRY
    assert ok["data"][CONF_URL] == mock_radiance.base_url
    assert ok["data"][CONF_API_KEY] == "test-key"
    assert ok["data"][CONF_SKIP_SSL_VALIDATION] is True
    assert ok["data"][CONF_ENABLE_FLEET_MONITORING] is False
    assert SECTION_ADVANCED_SETTINGS not in ok["data"]

    # Reconfigure omits api_key from suggested values and preserves it when left blank
    entry = ok["result"]
    reconf = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "entry_id": entry.entry_id,
        },
    )
    assert reconf["type"] is FlowResultType.FORM
    assert reconf["step_id"] == "reconfigure"
    api_key_marker = next(
        k
        for k in reconf["data_schema"].schema
        if getattr(k, "schema", k) == CONF_API_KEY
    )
    assert getattr(api_key_marker, "description", None) is None

    reconf_ok = await hass.config_entries.flow.async_configure(
        reconf["flow_id"],
        {
            CONF_URL: mock_radiance.base_url,
            SECTION_ADVANCED_SETTINGS: {
                CONF_SKIP_SSL_VALIDATION: False,
                CONF_ENABLE_FLEET_MONITORING: True,
            },
        },
    )
    assert reconf_ok["type"] is FlowResultType.ABORT
    assert reconf_ok["reason"] == "reconfigure_successful"
    assert entry.data[CONF_API_KEY] == "test-key"
    assert entry.data[CONF_SKIP_SSL_VALIDATION] is False
    assert entry.data[CONF_ENABLE_FLEET_MONITORING] is True

    # Reauth updates stored API key
    reauth = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={
            "source": config_entries.SOURCE_REAUTH,
            "entry_id": entry.entry_id,
        },
    )
    assert reauth["type"] is FlowResultType.FORM
    assert reauth["step_id"] == "reauth_confirm"
    mock_radiance.api_key = "rotated-key"
    reauth_ok = await hass.config_entries.flow.async_configure(
        reauth["flow_id"],
        {CONF_API_KEY: "rotated-key"},
    )
    assert reauth_ok["type"] is FlowResultType.ABORT
    assert reauth_ok["reason"] == "reauth_successful"
    assert entry.data[CONF_API_KEY] == "rotated-key"

    # Reconfigure with clear_api_key=True removes stored API key when server disables auth
    mock_radiance.api_key = None
    reconf_clear = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "entry_id": entry.entry_id,
        },
    )
    clear_ok = await hass.config_entries.flow.async_configure(
        reconf_clear["flow_id"],
        {
            CONF_URL: mock_radiance.base_url,
            CONF_CLEAR_API_KEY: True,
            SECTION_ADVANCED_SETTINGS: {
                CONF_SKIP_SSL_VALIDATION: False,
                CONF_ENABLE_FLEET_MONITORING: True,
            },
        },
    )
    assert clear_ok["type"] is FlowResultType.ABORT
    assert clear_ok["reason"] == "reconfigure_successful"
    assert CONF_API_KEY not in entry.data


async def test_subentry_flows_all_five_types(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    entry = await setup_radiance_entry(hass, mock_radiance)

    # Conversation subentry (collapsed sections -> flat stored data)
    for model in mock_radiance.models:
        if model["id"] == "qwen4-35b":
            model["capabilities"]["reasoning_efforts"] = [
                "none",
                "minimal",
                "low",
                "high",
                "xhigh",
            ]
    conv_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_CONVERSATION),
        context={"source": config_entries.SOURCE_USER},
    )
    assert conv_flow["type"] is FlowResultType.FORM
    conv_fields = _schema_fields(conv_flow["data_schema"])
    assert isinstance(conv_fields[CONF_PROMPT], TemplateSelector)
    assert isinstance(conv_fields[CONF_LLM_HASS_API], SelectSelector)
    assert conv_fields[CONF_LLM_HASS_API].config["mode"] == SelectSelectorMode.DROPDOWN
    reason_fields = _schema_fields(conv_fields[SECTION_REASONING_SETTINGS].schema)
    assert reason_fields[CONF_REASONING_EFFORT].config["options"] == [
        "none",
        "minimal",
        "low",
        "high",
        "xhigh",
    ]

    conv_res = await hass.config_entries.subentries.async_configure(
        conv_flow["flow_id"],
        {
            CONF_NAME: "Voice Assistant",
            CONF_MODEL: "qwen4-35b",
            SECTION_MODEL_SETTINGS: {},
            SECTION_REASONING_SETTINGS: {
                CONF_THINKING_MODE: THINKING_MODE_EFFORT,
                CONF_REASONING_EFFORT: "low",
                CONF_REASONING_MAX_TOKENS: 512,
            },
            SECTION_ADVANCED_SETTINGS: {
                CONF_PARALLEL_TOOL_CALLS: True,
                CONF_SEND_SESSION_ID: True,
                CONF_CONTINUE_CONVERSATION: False,
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert conv_res["type"] is FlowResultType.CREATE_ENTRY
    assert conv_res["title"] == "Voice Assistant"
    assert conv_res["data"][CONF_MODEL] == "qwen4-35b"
    assert conv_res["data"][CONF_REASONING_EFFORT] == "low"
    assert conv_res["data"][CONF_REASONING_MAX_TOKENS] == 512
    assert conv_res["data"][CONF_CONTINUE_CONVERSATION] is False
    assert conv_res["data"][CONF_PREWARM_MODE] == PREWARM_MODE_WHEN_LOADED
    assert SECTION_REASONING_SETTINGS not in conv_res["data"]
    await hass.async_block_till_done()

    # AI Task Data subentry (2-step: init -> options, combined text + image)
    task_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_AI_TASK_DATA),
        context={"source": config_entries.SOURCE_USER},
    )
    assert task_flow["type"] is FlowResultType.FORM
    assert task_flow["step_id"] == "init"

    # Reject empty model selection
    task_err = await hass.config_entries.subentries.async_configure(
        task_flow["flow_id"],
        {CONF_NAME: "Home AI Task"},
    )
    assert task_err["type"] is FlowResultType.FORM
    assert task_err["errors"]["base"] == "model_required"

    # Select both chat + image model -> advances to options step
    task_opts = await hass.config_entries.subentries.async_configure(
        task_flow["flow_id"],
        {
            CONF_NAME: "Home AI Task",
            CONF_CHAT_MODEL: "qwen4-35b",
            CONF_IMAGE_MODEL: "qwen-image",
        },
    )
    assert task_opts["type"] is FlowResultType.FORM
    assert task_opts["step_id"] == "options"
    opt_fields = _schema_fields(task_opts["data_schema"])
    assert SECTION_IMAGE_SETTINGS in opt_fields
    assert SECTION_MODEL_SETTINGS in opt_fields
    assert SECTION_REASONING_SETTINGS in opt_fields
    assert SECTION_ADVANCED_SETTINGS in opt_fields

    task_res = await hass.config_entries.subentries.async_configure(
        task_opts["flow_id"],
        {
            SECTION_IMAGE_SETTINGS: {CONF_IMAGE_SIZE: "1024x1024"},
            SECTION_MODEL_SETTINGS: {},
            SECTION_REASONING_SETTINGS: {CONF_THINKING_MODE: THINKING_MODE_DEFAULT},
            SECTION_ADVANCED_SETTINGS: {
                CONF_PARALLEL_TOOL_CALLS: True,
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert task_res["type"] is FlowResultType.CREATE_ENTRY
    assert task_res["data"][CONF_CHAT_MODEL] == "qwen4-35b"
    assert task_res["data"][CONF_IMAGE_MODEL] == "qwen-image"
    assert task_res["data"][CONF_IMAGE_SIZE] == "1024x1024"
    assert task_res["data"][CONF_PREWARM_MODE] == PREWARM_MODE_WHEN_LOADED
    await hass.async_block_till_done()

    # Evaluation subentry
    eval_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_AI_TASK_EVALUATE),
        context={"source": config_entries.SOURCE_USER},
    )
    assert eval_flow["type"] is FlowResultType.FORM
    eval_res = await hass.config_entries.subentries.async_configure(
        eval_flow["flow_id"],
        {
            CONF_NAME: "Clef Eval",
            CONF_MODEL: "clef-2",
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert eval_res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()

    # TTS subentry (TemplateSelector on instructions + discovered library & built-in voices)
    tts_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TTS),
        context={"source": config_entries.SOURCE_USER},
    )
    assert tts_flow["type"] is FlowResultType.FORM
    tts_fields = _schema_fields(tts_flow["data_schema"])
    assert isinstance(tts_fields[CONF_INSTRUCTIONS], TemplateSelector)
    assert isinstance(tts_fields[CONF_VOICE], SelectSelector)
    assert "narrator" in tts_fields[CONF_VOICE].config["options"]
    assert "US_Emma" in tts_fields[CONF_VOICE].config["options"]
    assert tts_fields[CONF_VOICE].config["custom_value"] is True

    tts_res = await hass.config_entries.subentries.async_configure(
        tts_flow["flow_id"],
        {
            CONF_NAME: "Ming TTS",
            CONF_MODEL: "ming3-tts",
            CONF_VOICE: "US_Emma",
            CONF_INSTRUCTIONS: "Speak warmly.",
            SECTION_SPEECH_SETTINGS: {
                CONF_STREAMING: True,
                CONF_SPLIT_GRANULARITY: SPLIT_GRANULARITY_CLAUSE,
            },
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert tts_res["type"] is FlowResultType.CREATE_ENTRY
    assert tts_res["data"][CONF_VOICE] == "US_Emma"
    assert tts_res["data"][CONF_INSTRUCTIONS] == "Speak warmly."
    assert tts_res["data"][CONF_STREAMING] is True
    await hass.async_block_till_done()

    # STT subentry (2-step: init -> options; LanguageSelector, TemplateSelector, TargetSelector)
    floor_up = fr.async_get(hass).async_create("Upstairs")
    area_kitchen = ar.async_get(hass).async_create("Kitchen")
    ent_reg = er.async_get(hass)
    lamp = ent_reg.async_get_or_create(
        "light", "test", "lamp_cf", suggested_object_id="lamp_cf", original_name="Lamp"
    )
    hass.states.async_set(lamp.entity_id, "off", {"friendly_name": "Lamp"})
    async_expose_entity(hass, conversation.DOMAIN, lamp.entity_id, True)
    hass.states.async_set("person.kathryn", "home", {"friendly_name": "Kathryn"})

    stt_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    assert stt_flow["type"] is FlowResultType.FORM
    assert stt_flow["step_id"] == "init"

    # Reject blank/whitespace custom model selection on Step 1
    stt_blank = await hass.config_entries.subentries.async_configure(
        stt_flow["flow_id"],
        {CONF_NAME: "Qwen ASR", CONF_MODEL: "   "},
    )
    assert stt_blank["type"] is FlowResultType.FORM
    assert stt_blank["step_id"] == "init"
    assert stt_blank["errors"][CONF_MODEL] == "model_required"

    stt_opts = await hass.config_entries.subentries.async_configure(
        stt_flow["flow_id"],
        {CONF_NAME: "Qwen ASR", CONF_MODEL: "qwen3-asr"},
    )
    assert stt_opts["type"] is FlowResultType.FORM
    assert stt_opts["step_id"] == "options"
    stt_fields = _schema_fields(stt_opts["data_schema"])
    assert isinstance(stt_fields[CONF_STT_MODE], SelectSelector)
    assert isinstance(stt_fields[CONF_STT_LANGUAGE_MODE], SelectSelector)
    assert isinstance(stt_fields[CONF_LANGUAGE], LanguageSelector)
    assert isinstance(stt_fields[CONF_STT_PROMPT], TemplateSelector)
    assert isinstance(stt_fields[CONF_STT_CHAT_PROMPT], TemplateSelector)
    assert isinstance(stt_fields[CONF_STT_KEYWORDS], TextSelector)
    assert stt_fields[CONF_STT_KEYWORDS].config["multiple"] is True
    assert isinstance(stt_fields[CONF_STT_PRESEED_TARGETS], TargetSelector)

    # New STT subentry defaults preseed_targets to person entities only
    stt_suggested = {
        getattr(k, "schema", k): getattr(k, "description", None)
        for k in stt_opts["data_schema"].schema
    }
    assert stt_suggested[CONF_STT_PRESEED_TARGETS] == {
        "suggested_value": {TargetKey.ENTITY_ID: ["person.kathryn"]}
    }

    # Selecting custom language mode without a language shows validation error
    stt_err = await hass.config_entries.subentries.async_configure(
        stt_opts["flow_id"],
        {
            CONF_STT_MODE: STT_MODE_REALTIME,
            CONF_STT_DELAY: "low",
            CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_CUSTOM,
            SECTION_ADVANCED_SETTINGS: {CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED},
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert stt_err["type"] is FlowResultType.FORM
    assert stt_err["step_id"] == "options"
    assert stt_err["errors"][CONF_LANGUAGE] == "language_required"

    stt_res = await hass.config_entries.subentries.async_configure(
        stt_opts["flow_id"],
        {
            CONF_STT_MODE: STT_MODE_REALTIME,
            CONF_STT_DELAY: "low",
            CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_AUTO,
            CONF_STT_PROMPT: "Smart home",
            CONF_STT_KEYWORDS: ["  kitchen ", "", "bedroom"],
            CONF_STT_PRESEED_TARGETS: {
                TargetKey.FLOOR_ID: [floor_up.floor_id],
                TargetKey.AREA_ID: [area_kitchen.id],
                TargetKey.ENTITY_ID: ["person.kathryn", lamp.entity_id],
            },
            SECTION_ADVANCED_SETTINGS: {CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED},
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert stt_res["type"] is FlowResultType.CREATE_ENTRY
    assert stt_res["data"][CONF_STT_MODE] == STT_MODE_REALTIME
    assert stt_res["data"][CONF_STT_LANGUAGE_MODE] == STT_LANGUAGE_MODE_AUTO
    assert CONF_LANGUAGE not in stt_res["data"]
    assert stt_res["data"][CONF_STT_KEYWORDS] == ["kitchen", "bedroom"]
    assert stt_res["data"][CONF_STT_PRESEED_TARGETS] == {
        TargetKey.FLOOR_ID: [floor_up.floor_id],
        TargetKey.AREA_ID: [area_kitchen.id],
        TargetKey.ENTITY_ID: ["person.kathryn", lamp.entity_id],
    }
    assert stt_res["data"][CONF_PREWARM_MODE] == PREWARM_MODE_WHEN_LOADED
    await hass.async_block_till_done()


async def test_ai_task_capability_aware_options(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """AI Task Step 2 exposes only fields applicable to the chosen model(s)."""
    # Add a fixed-step image model to mock server
    mock_radiance.models.append(
        {
            "id": "flux-schnell",
            "object": "model",
            "owned_by": "radiance",
            "state": "resident",
            "capabilities": {
                "image_generation": True,
                "image_fixed_steps": 4,
            },
        }
    )
    entry = await setup_radiance_entry(hass, mock_radiance)

    # 1. Text-only chat model -> NO image generation section or fields
    text_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_AI_TASK_DATA),
        context={"source": config_entries.SOURCE_USER},
    )
    text_opts = await hass.config_entries.subentries.async_configure(
        text_flow["flow_id"],
        {CONF_NAME: "Text Only", CONF_CHAT_MODEL: "qwen4-35b"},
    )
    assert text_opts["step_id"] == "options"
    text_fields = _schema_fields(text_opts["data_schema"])
    assert SECTION_IMAGE_SETTINGS not in text_fields
    assert CONF_IMAGE_SIZE not in text_fields
    assert SECTION_MODEL_SETTINGS in text_fields
    assert SECTION_REASONING_SETTINGS in text_fields

    # 2. Image-only model (non-fixed steps) -> ONLY image fields + debug logging section
    img_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_AI_TASK_DATA),
        context={"source": config_entries.SOURCE_USER},
    )
    img_opts = await hass.config_entries.subentries.async_configure(
        img_flow["flow_id"],
        {CONF_NAME: "Image Only", CONF_IMAGE_MODEL: "qwen-image"},
    )
    assert img_opts["step_id"] == "options"
    img_fields = _schema_fields(img_opts["data_schema"])
    assert set(img_fields) == {
        CONF_IMAGE_SIZE,
        CONF_IMAGE_STEPS,
        CONF_IMAGE_GUIDANCE,
        SECTION_DEBUG_LOGGING,
    }
    assert SECTION_MODEL_SETTINGS not in img_fields
    assert SECTION_REASONING_SETTINGS not in img_fields
    assert CONF_LLM_HASS_API not in img_fields

    # Invalid custom image size is rejected before saving
    bad_size = await hass.config_entries.subentries.async_configure(
        img_opts["flow_id"],
        {
            CONF_IMAGE_SIZE: "not-a-size",
            CONF_IMAGE_STEPS: 20,
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert bad_size["type"] is FlowResultType.FORM
    assert bad_size["errors"]["base"] == "invalid_image_size"

    img_res = await hass.config_entries.subentries.async_configure(
        img_opts["flow_id"],
        {
            CONF_IMAGE_SIZE: "768x768",
            CONF_IMAGE_STEPS: 20,
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert img_res["type"] is FlowResultType.CREATE_ENTRY
    assert img_res["data"] == {
        CONF_IMAGE_MODEL: "qwen-image",
        CONF_IMAGE_SIZE: "768x768",
        CONF_IMAGE_STEPS: 20,
        CONF_DEBUG_LOG_PROMPTS: False,
        CONF_DEBUG_LOG_RESPONSES: False,
    }
    await hass.async_block_till_done()

    # 3. Fixed-step image model -> omits image_steps
    fixed_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_AI_TASK_DATA),
        context={"source": config_entries.SOURCE_USER},
    )
    fixed_opts = await hass.config_entries.subentries.async_configure(
        fixed_flow["flow_id"],
        {CONF_NAME: "Flux Schnell", CONF_IMAGE_MODEL: "flux-schnell"},
    )
    fixed_fields = _schema_fields(fixed_opts["data_schema"])
    assert CONF_IMAGE_STEPS not in fixed_fields
    assert set(fixed_fields) == {
        CONF_IMAGE_SIZE,
        CONF_IMAGE_GUIDANCE,
        SECTION_DEBUG_LOGGING,
    }


async def test_llm_api_admin_labels_and_stale_pruning(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Admin-only LLM APIs are tagged '(Admin)' and removed APIs are pruned."""
    user_api = StaticTestAPI(
        hass=hass,
        id="assist_custom",
        name="Device control",
        api_prompt="Normal tools",
        tools=[],
        requires_admin=False,
    )
    admin_api = StaticTestAPI(
        hass=hass,
        id="ha_admin_custom",
        name="Home Assistant",
        api_prompt="Admin tools",
        tools=[],
        requires_admin=True,
    )
    unreg_user = llm.async_register_api(hass, user_api)
    unreg_admin = llm.async_register_api(hass, admin_api)
    try:
        entry = await setup_radiance_entry(
            hass,
            mock_radiance,
            subentries_data=[
                config_entries.ConfigSubentryData(
                    subentry_type=SUBENTRY_CONVERSATION,
                    title="Existing Agent",
                    unique_id=None,
                    data={
                        CONF_MODEL: "qwen4-35b",
                        CONF_LLM_HASS_API: ["assist_custom", "removed_stale_api"],
                    },
                )
            ],
        )
        subentry_id = next(iter(entry.subentries))

        reconf = await hass.config_entries.subentries.async_init(
            (entry.entry_id, SUBENTRY_CONVERSATION),
            context={
                "source": config_entries.SOURCE_RECONFIGURE,
                "subentry_id": subentry_id,
            },
        )
        assert reconf["type"] is FlowResultType.FORM
        fields = _schema_fields(reconf["data_schema"])
        api_sel: SelectSelector = fields[CONF_LLM_HASS_API]
        assert api_sel.config["mode"] == SelectSelectorMode.DROPDOWN
        assert api_sel.config["multiple"] is True
        labels = {opt["value"]: opt["label"] for opt in api_sel.config["options"]}
        assert labels["assist_custom"] == "Device control"
        assert labels["ha_admin_custom"] == "Home Assistant (Admin)"

        # Stale API ID was stripped from suggested_value on reconfigure
        llm_key = next(
            k
            for k in reconf["data_schema"].schema
            if getattr(k, "schema", k) == CONF_LLM_HASS_API
        )
        assert llm_key.description == {"suggested_value": ["assist_custom"]}
    finally:
        unreg_admin()
        unreg_user()


async def test_field_visibility_strips_hidden_dependent_fields(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """HA 2026.12 visible conditions strip hidden reasoning and STT delay fields."""
    entry = await setup_radiance_entry(hass, mock_radiance)

    # Thinking disabled -> strips both reasoning_effort and reasoning_max_tokens
    conv_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_CONVERSATION),
        context={"source": config_entries.SOURCE_USER},
    )
    conv_res = await hass.config_entries.subentries.async_configure(
        conv_flow["flow_id"],
        {
            CONF_NAME: "No Thinking",
            CONF_MODEL: "qwen4-35b",
            SECTION_MODEL_SETTINGS: {},
            SECTION_REASONING_SETTINGS: {
                CONF_THINKING_MODE: THINKING_MODE_OFF,
                CONF_REASONING_EFFORT: "high",
                CONF_REASONING_MAX_TOKENS: 2048,
            },
            SECTION_ADVANCED_SETTINGS: {
                CONF_PARALLEL_TOOL_CALLS: True,
                CONF_SEND_SESSION_ID: True,
                CONF_CONTINUE_CONVERSATION: True,
                CONF_PREWARM_MODE: PREWARM_MODE_OFF,
            },
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert conv_res["type"] is FlowResultType.CREATE_ENTRY
    assert conv_res["data"][CONF_THINKING_MODE] == THINKING_MODE_OFF
    assert CONF_REASONING_EFFORT not in conv_res["data"]
    assert CONF_REASONING_MAX_TOKENS not in conv_res["data"]
    await hass.async_block_till_done()

    # STT batch mode -> strips delay, chat_prompt, and LLM sections; auto language -> strips language
    stt_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    stt_opts = await hass.config_entries.subentries.async_configure(
        stt_flow["flow_id"],
        {CONF_NAME: "Batch STT", CONF_MODEL: "qwen3-asr"},
    )
    stt_res = await hass.config_entries.subentries.async_configure(
        stt_opts["flow_id"],
        {
            CONF_STT_MODE: STT_MODE_BATCH,
            CONF_STT_DELAY: "xhigh",
            CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_AUTO,
            CONF_LANGUAGE: "en",
            CONF_STT_CHAT_PROMPT: "Should be stripped",
            SECTION_MODEL_SETTINGS: {CONF_TEMPERATURE: 0.4},
            SECTION_ADVANCED_SETTINGS: {CONF_PREWARM_MODE: PREWARM_MODE_OFF},
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert stt_res["type"] is FlowResultType.CREATE_ENTRY
    assert stt_res["data"][CONF_STT_MODE] == STT_MODE_BATCH
    assert CONF_STREAMING not in stt_res["data"]
    assert CONF_STT_DELAY not in stt_res["data"]
    assert CONF_LANGUAGE not in stt_res["data"]
    assert CONF_STT_CHAT_PROMPT not in stt_res["data"]
    assert CONF_TEMPERATURE not in stt_res["data"]


async def test_stt_reconfigure_prunes_stale_target_ids_and_clears(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Reconfiguring STT prunes stale target IDs and allows clearing targets."""
    floor_main = fr.async_get(hass).async_create("Main")
    area_office = ar.async_get(hass).async_create("Office")
    hass.states.async_set("person.david", "home", {"friendly_name": "David"})

    entry = await setup_radiance_entry(
        hass,
        mock_radiance,
        subentries_data=[
            config_entries.ConfigSubentryData(
                subentry_type=SUBENTRY_STT,
                title="Seeded STT",
                unique_id=None,
                data={
                    CONF_MODEL: "qwen3-asr",
                    CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_CUSTOM,
                    CONF_LANGUAGE: "en",
                    CONF_STT_PRESEED_TARGETS: {
                        TargetKey.FLOOR_ID: [floor_main.floor_id, "deleted_floor"],
                        TargetKey.AREA_ID: [area_office.id],
                        TargetKey.ENTITY_ID: ["person.david", "person.deleted"],
                    },
                },
            )
        ],
    )
    subentry_id = next(iter(entry.subentries))

    reconf_init = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": subentry_id,
        },
    )
    assert reconf_init["type"] is FlowResultType.FORM
    assert reconf_init["step_id"] == "init"

    reconf = await hass.config_entries.subentries.async_configure(
        reconf_init["flow_id"],
        {CONF_MODEL: "qwen3-asr"},
    )
    assert reconf["type"] is FlowResultType.FORM
    assert reconf["step_id"] == "options"

    lang_mode_key = next(
        k
        for k in reconf["data_schema"].schema
        if getattr(k, "schema", k) == CONF_STT_LANGUAGE_MODE
    )
    lang_key = next(
        k
        for k in reconf["data_schema"].schema
        if getattr(k, "schema", k) == CONF_LANGUAGE
    )
    assert lang_mode_key.description == {"suggested_value": STT_LANGUAGE_MODE_CUSTOM}
    assert lang_key.description == {"suggested_value": "en"}

    # Stale floor/person IDs were pruned from TargetSelector suggested_value
    opt_suggested = {
        getattr(k, "schema", k): getattr(k, "description", None)
        for k in reconf["data_schema"].schema
    }
    assert opt_suggested[CONF_STT_PRESEED_TARGETS] == {
        "suggested_value": {
            TargetKey.FLOOR_ID: [floor_main.floor_id],
            TargetKey.AREA_ID: [area_office.id],
            TargetKey.ENTITY_ID: ["person.david"],
        }
    }

    # Submitting with empty targets clears preseed_targets
    cleared = await hass.config_entries.subentries.async_configure(
        reconf["flow_id"],
        {
            CONF_STT_MODE: STT_MODE_REALTIME,
            CONF_STT_DELAY: "low",
            CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_CUSTOM,
            CONF_LANGUAGE: "en",
            CONF_STT_PRESEED_TARGETS: {},
            SECTION_ADVANCED_SETTINGS: {CONF_PREWARM_MODE: PREWARM_MODE_OFF},
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert cleared["type"] is FlowResultType.ABORT
    assert cleared["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()
    updated_data = entry.subentries[subentry_id].data
    assert CONF_STT_PRESEED_TARGETS not in updated_data

    # Reopening reconfigure after clearing stays empty (does not re-add persons)
    reconf_empty_init = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": subentry_id,
        },
    )
    reconf_empty = await hass.config_entries.subentries.async_configure(
        reconf_empty_init["flow_id"],
        {CONF_MODEL: "qwen3-asr"},
    )
    assert reconf_empty["type"] is FlowResultType.FORM
    opt_suggested_2 = {
        getattr(k, "schema", k): getattr(k, "description", None)
        for k in reconf_empty["data_schema"].schema
    }
    assert opt_suggested_2[CONF_STT_PRESEED_TARGETS] is None


async def test_subentry_debug_logging_sections_and_reconfigure(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Every subentry exposes a collapsed debug_logging section tailored to its type."""
    entry = await setup_radiance_entry(hass, mock_radiance)

    # Conversation: prompts + tools + responses, collapsed by default
    conv_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_CONVERSATION),
        context={"source": config_entries.SOURCE_USER},
    )
    conv_dbg = _schema_fields(conv_flow["data_schema"])[SECTION_DEBUG_LOGGING]
    assert isinstance(conv_dbg, section)
    assert conv_dbg.options["collapsed"] is True
    assert set(_schema_fields(conv_dbg.schema)) == {
        CONF_DEBUG_LOG_PROMPTS,
        CONF_DEBUG_LOG_TOOLS,
        CONF_DEBUG_LOG_RESPONSES,
    }
    conv_res = await hass.config_entries.subentries.async_configure(
        conv_flow["flow_id"],
        {
            CONF_NAME: "Debug Agent",
            CONF_MODEL: "qwen4-35b",
            SECTION_MODEL_SETTINGS: {},
            SECTION_REASONING_SETTINGS: {CONF_THINKING_MODE: THINKING_MODE_DEFAULT},
            SECTION_ADVANCED_SETTINGS: {
                CONF_PARALLEL_TOOL_CALLS: True,
                CONF_SEND_SESSION_ID: True,
                CONF_CONTINUE_CONVERSATION: True,
                CONF_PREWARM_MODE: PREWARM_MODE_OFF,
            },
            SECTION_DEBUG_LOGGING: {
                CONF_DEBUG_LOG_PROMPTS: True,
                CONF_DEBUG_LOG_TOOLS: True,
                CONF_DEBUG_LOG_RESPONSES: False,
            },
        },
    )
    assert conv_res["type"] is FlowResultType.CREATE_ENTRY
    assert SECTION_DEBUG_LOGGING not in conv_res["data"]
    assert conv_res["data"][CONF_DEBUG_LOG_PROMPTS] is True
    assert conv_res["data"][CONF_DEBUG_LOG_TOOLS] is True
    assert conv_res["data"][CONF_DEBUG_LOG_RESPONSES] is False
    await hass.async_block_till_done()

    # Reconfigure re-nests saved debug logging toggles
    subentry_id = next(iter(entry.subentries))
    reconf = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_CONVERSATION),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": subentry_id,
        },
    )
    reconf_dbg = _schema_fields(reconf["data_schema"])[SECTION_DEBUG_LOGGING]
    suggested = {
        getattr(k, "schema", k): getattr(k, "description", None)
        for k in reconf_dbg.schema.schema
    }
    assert suggested[CONF_DEBUG_LOG_PROMPTS] == {"suggested_value": True}
    assert suggested[CONF_DEBUG_LOG_TOOLS] == {"suggested_value": True}
    assert suggested[CONF_DEBUG_LOG_RESPONSES] == {"suggested_value": False}

    # TTS: prompts only (no tools or responses toggle)
    tts_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TTS),
        context={"source": config_entries.SOURCE_USER},
    )
    tts_dbg = _schema_fields(tts_flow["data_schema"])[SECTION_DEBUG_LOGGING]
    assert isinstance(tts_dbg, section)
    assert tts_dbg.options["collapsed"] is True
    assert set(_schema_fields(tts_dbg.schema)) == {CONF_DEBUG_LOG_PROMPTS}

    # Evaluation: prompts + responses on step 1
    eval_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_AI_TASK_EVALUATE),
        context={"source": config_entries.SOURCE_USER},
    )
    eval_dbg = _schema_fields(eval_flow["data_schema"])[SECTION_DEBUG_LOGGING]
    assert isinstance(eval_dbg, section)
    assert eval_dbg.options["collapsed"] is True
    assert set(_schema_fields(eval_dbg.schema)) == {
        CONF_DEBUG_LOG_PROMPTS,
        CONF_DEBUG_LOG_RESPONSES,
    }

    # STT: prompts + responses on step 2 (options)
    stt_init = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    stt_opts = await hass.config_entries.subentries.async_configure(
        stt_init["flow_id"],
        {CONF_NAME: "Debug STT", CONF_MODEL: "qwen3-asr"},
    )
    stt_dbg = _schema_fields(stt_opts["data_schema"])[SECTION_DEBUG_LOGGING]
    assert isinstance(stt_dbg, section)
    assert stt_dbg.options["collapsed"] is True
    assert set(_schema_fields(stt_dbg.schema)) == {
        CONF_DEBUG_LOG_PROMPTS,
        CONF_DEBUG_LOG_RESPONSES,
    }


def test_stt_matches_kind_excludes_embeddings_and_forced_aligners() -> None:
    """STT model filtering excludes embedding/aligner cards and keeps ASR + audio LLMs."""
    embedding_gemma = ModelCard.from_dict(
        {
            "id": "embeddinggemma-2",
            "capabilities": {"audio": True, "embedding": True, "chat": False},
        }
    )
    forced_aligner = ModelCard.from_dict(
        {
            "id": "qwen3-forcedaligner",
            "capabilities": {"audio": True, "chat": False, "grammar": False},
        }
    )
    cohere_asr = ModelCard.from_dict(
        {
            "id": "cohere-transcribe-2",
            "capabilities": {"audio": True, "chat": False, "grammar": True},
        }
    )
    qwen_asr = ModelCard.from_dict(
        {
            "id": "qwen3-asr",
            "capabilities": {"audio": True, "chat": True},
        }
    )
    multimodal_llm = ModelCard.from_dict(
        {
            "id": "nemotron-3.5-bolt-e4b",
            "capabilities": {
                "audio": True,
                "chat": True,
                "tools": True,
                "reasoning": True,
                "image": True,
            },
        }
    )

    assert _matches_kind(embedding_gemma, "stt") is False
    assert _matches_kind(forced_aligner, "stt") is False
    assert _matches_kind(cohere_asr, "stt") is True
    assert _matches_kind(qwen_asr, "stt") is True
    assert _matches_kind(multimodal_llm, "stt") is True


async def test_stt_two_step_multimodal_defaults_reasoning_and_mode_stripping(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """STT Step 2 auto-defaults chat mode, scopes reasoning, and strips hidden sections."""
    mock_radiance.models.extend(
        [
            {
                "id": "nemotron-3.5-bolt-e4b",
                "object": "model",
                "owned_by": "radiance",
                "state": "resident",
                "capabilities": {
                    "chat": True,
                    "tools": True,
                    "reasoning": True,
                    "reasoning_efforts": None,
                    "audio": True,
                    "image": True,
                },
            },
            {
                "id": "gemma-4-e4b",
                "object": "model",
                "owned_by": "radiance",
                "state": "resident",
                "capabilities": {
                    "chat": True,
                    "tools": True,
                    "reasoning": True,
                    "reasoning_efforts": ["none", "minimal", "low", "high"],
                    "audio": True,
                    "image": True,
                },
            },
        ]
    )
    entry = await setup_radiance_entry(hass, mock_radiance)

    # 1. Multimodal LLM (including base:lora) defaults to chat mode and uses full
    #    REASONING_EFFORT_OPTIONS when card.reasoning_efforts is None (like AI Task)
    flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    opts = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {CONF_NAME: "Nemotron STT", CONF_MODEL: "nemotron-3.5-bolt-e4b:home-lora"},
    )
    assert opts["step_id"] == "options"
    opt_keys = {getattr(k, "schema", k): k for k in opts["data_schema"].schema}
    assert opt_keys[CONF_STT_MODE].description == {"suggested_value": STT_MODE_CHAT}
    assert opt_keys[CONF_STT_CHAT_PROMPT].description == {
        "suggested_value": DEFAULT_STT_CHAT_PROMPT
    }
    fields = _schema_fields(opts["data_schema"])
    assert SECTION_MODEL_SETTINGS in fields
    assert SECTION_REASONING_SETTINGS in fields
    reason_fields = _schema_fields(fields[SECTION_REASONING_SETTINGS].schema)
    assert reason_fields[CONF_REASONING_EFFORT].config["options"] == list(
        REASONING_EFFORT_OPTIONS
    )
    reason_keys = {
        getattr(k, "schema", k): k
        for k in fields[SECTION_REASONING_SETTINGS].schema.schema
    }
    assert reason_keys[CONF_THINKING_MODE].default() == THINKING_MODE_OFF

    # Submitting chat mode with blank chat_prompt strips whitespace & hides ASR fields
    created = await hass.config_entries.subentries.async_configure(
        opts["flow_id"],
        {
            CONF_STT_MODE: STT_MODE_CHAT,
            CONF_STT_DELAY: "high",
            CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_CUSTOM,
            CONF_LANGUAGE: "en",
            CONF_STT_PROMPT: "ignored asr prompt",
            CONF_STT_CHAT_PROMPT: "   ",
            CONF_STT_KEYWORDS: ["Sonos"],
            SECTION_MODEL_SETTINGS: {CONF_TEMPERATURE: 0.1, CONF_MAX_TOKENS: 256},
            SECTION_REASONING_SETTINGS: {CONF_THINKING_MODE: THINKING_MODE_OFF},
            SECTION_ADVANCED_SETTINGS: {CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED},
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert created["type"] is FlowResultType.CREATE_ENTRY
    assert created["data"][CONF_MODEL] == "nemotron-3.5-bolt-e4b:home-lora"
    assert created["data"][CONF_STT_MODE] == STT_MODE_CHAT
    assert CONF_STT_CHAT_PROMPT not in created["data"]
    assert CONF_STT_PROMPT not in created["data"]
    assert CONF_STT_DELAY not in created["data"]
    assert CONF_STT_LANGUAGE_MODE not in created["data"]
    assert CONF_LANGUAGE not in created["data"]
    assert created["data"][CONF_TEMPERATURE] == 0.1
    assert created["data"][CONF_MAX_TOKENS] == 256
    assert created["data"][CONF_THINKING_MODE] == THINKING_MODE_OFF
    await hass.async_block_till_done()

    # Reconfiguring a chat subentry and hitting a validation error in another mode
    # preserves previously saved model_settings / reasoning_settings suggestions
    chat_sub_id = next(
        sub_id
        for sub_id, sub in entry.subentries.items()
        if sub.title == "Nemotron STT"
    )
    reconf_chat = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": chat_sub_id,
        },
    )
    reconf_opts = await hass.config_entries.subentries.async_configure(
        reconf_chat["flow_id"],
        {CONF_MODEL: "nemotron-3.5-bolt-e4b:home-lora"},
    )
    reconf_err = await hass.config_entries.subentries.async_configure(
        reconf_opts["flow_id"],
        {
            CONF_STT_MODE: STT_MODE_BATCH,
            CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_CUSTOM,
            SECTION_ADVANCED_SETTINGS: {CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED},
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert reconf_err["type"] is FlowResultType.FORM
    assert reconf_err["errors"][CONF_LANGUAGE] == "language_required"
    err_model_sec = _schema_fields(reconf_err["data_schema"])[SECTION_MODEL_SETTINGS]
    err_model_suggested = {
        getattr(k, "schema", k): getattr(k, "description", None)
        for k in err_model_sec.schema.schema
    }
    assert err_model_suggested[CONF_TEMPERATURE] == {"suggested_value": 0.1}
    assert err_model_suggested[CONF_MAX_TOKENS] == {"suggested_value": 256}

    # 2. Dedicated ASR model (reasoning=False) defaults to realtime and omits reasoning_settings
    asr_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    asr_opts = await hass.config_entries.subentries.async_configure(
        asr_flow["flow_id"],
        {CONF_NAME: "Qwen ASR", CONF_MODEL: "qwen3-asr"},
    )
    asr_keys = {getattr(k, "schema", k): k for k in asr_opts["data_schema"].schema}
    assert asr_keys[CONF_STT_MODE].description == {"suggested_value": STT_MODE_REALTIME}
    assert SECTION_REASONING_SETTINGS not in _schema_fields(asr_opts["data_schema"])

    # 3. Model with explicit reasoning_efforts scopes dropdown to that model's list
    gemma_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    gemma_opts = await hass.config_entries.subentries.async_configure(
        gemma_flow["flow_id"],
        {CONF_NAME: "Gemma STT", CONF_MODEL: "gemma-4-e4b"},
    )
    gemma_reason = _schema_fields(
        _schema_fields(gemma_opts["data_schema"])[SECTION_REASONING_SETTINGS].schema
    )
    assert gemma_reason[CONF_REASONING_EFFORT].config["options"] == [
        "none",
        "minimal",
        "low",
        "high",
    ]


async def test_stt_reconfigure_mode_preservation_and_legacy_streaming_migration(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Reconfigure preserves mode safely and migrates legacy streaming booleans."""
    mock_radiance.models.extend(
        [
            {
                "id": "qwen3-asr-v2",
                "object": "model",
                "owned_by": "radiance",
                "state": "resident",
                "capabilities": {"chat": True, "audio": True},
            },
            {
                "id": "batch-only-asr",
                "object": "model",
                "owned_by": "radiance",
                "state": "resident",
                "capabilities": {
                    "audio": True,
                    "audio_transcription": True,
                    "audio_realtime": False,
                },
            },
            {
                "id": "nemotron-3.5-bolt-e4b",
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
            },
        ]
    )
    entry = await setup_radiance_entry(
        hass,
        mock_radiance,
        subentries_data=[
            config_entries.ConfigSubentryData(
                subentry_type=SUBENTRY_STT,
                title="Legacy Batch",
                unique_id=None,
                data={CONF_MODEL: "qwen3-asr", CONF_STREAMING: False},
            ),
            config_entries.ConfigSubentryData(
                subentry_type=SUBENTRY_STT,
                title="Legacy Realtime",
                unique_id=None,
                data={CONF_MODEL: "qwen3-asr", CONF_STREAMING: True},
            ),
        ],
    )
    by_title = {sub.title: sub.subentry_id for sub in entry.subentries.values()}

    # 1. Legacy streaming=False migrates to batch; switching to another realtime-capable
    #    ASR model preserves intentional batch choice
    flow_1 = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": by_title["Legacy Batch"],
        },
    )
    opts_1 = await hass.config_entries.subentries.async_configure(
        flow_1["flow_id"],
        {CONF_MODEL: "qwen3-asr-v2"},
    )
    keys_1 = {getattr(k, "schema", k): k for k in opts_1["data_schema"].schema}
    assert keys_1[CONF_STT_MODE].description == {"suggested_value": STT_MODE_BATCH}

    # 2. Switching to a cold/unknown model preserves saved mode (batch)
    flow_cold = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": by_title["Legacy Batch"],
        },
    )
    opts_cold = await hass.config_entries.subentries.async_configure(
        flow_cold["flow_id"],
        {CONF_MODEL: "cold-chat-model"},
    )
    keys_cold = {getattr(k, "schema", k): k for k in opts_cold["data_schema"].schema}
    assert keys_cold[CONF_STT_MODE].description == {"suggested_value": STT_MODE_BATCH}

    # 3. Switching from ASR -> multimodal LLM auto-flips mode to chat (suggested_value updated)
    flow_flip = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": by_title["Legacy Realtime"],
        },
    )
    opts_flip = await hass.config_entries.subentries.async_configure(
        flow_flip["flow_id"],
        {CONF_MODEL: "nemotron-3.5-bolt-e4b"},
    )
    keys_flip = {getattr(k, "schema", k): k for k in opts_flip["data_schema"].schema}
    assert keys_flip[CONF_STT_MODE].description == {"suggested_value": STT_MODE_CHAT}

    # 4. Switching from realtime ASR -> batch-only ASR auto-flips mode to batch
    flow_bo = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "subentry_id": by_title["Legacy Realtime"],
        },
    )
    opts_bo = await hass.config_entries.subentries.async_configure(
        flow_bo["flow_id"],
        {CONF_MODEL: "batch-only-asr"},
    )
    keys_bo = {getattr(k, "schema", k): k for k in opts_bo["data_schema"].schema}
    assert keys_bo[CONF_STT_MODE].description == {"suggested_value": STT_MODE_BATCH}

    # Saving removes legacy CONF_STREAMING and writes CONF_STT_MODE
    saved = await hass.config_entries.subentries.async_configure(
        opts_bo["flow_id"],
        {
            CONF_STT_MODE: STT_MODE_BATCH,
            CONF_STT_LANGUAGE_MODE: STT_LANGUAGE_MODE_AUTO,
            SECTION_ADVANCED_SETTINGS: {CONF_PREWARM_MODE: PREWARM_MODE_OFF},
            SECTION_DEBUG_LOGGING: {},
        },
    )
    assert saved["type"] is FlowResultType.ABORT
    assert saved["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()
    migrated = entry.subentries[by_title["Legacy Realtime"]].data
    assert migrated[CONF_STT_MODE] == STT_MODE_BATCH
    assert CONF_STREAMING not in migrated
