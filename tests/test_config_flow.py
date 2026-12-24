"""Tests for Radiance hub config flow and subentry flows."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant import config_entries
from homeassistant.const import CONF_NAME
from homeassistant.data_entry_flow import FlowResultType

from custom_components.radiance.client import ModelCard
from custom_components.radiance.config_flow import _model_select_options
from custom_components.radiance.const import (
    CONF_API_KEY,
    CONF_CHAT_MODEL,
    CONF_ENABLE_FLEET_MONITORING,
    CONF_IMAGE_MODEL,
    CONF_MODEL,
    CONF_PREWARM_MODE,
    CONF_STREAMING,
    CONF_STT_PRESEED_AREAS_FLOORS,
    CONF_STT_PRESEED_EXPOSED_ENTITIES,
    CONF_STT_PRESEED_PERSONS,
    CONF_URL,
    CONF_VERIFY_SSL,
    DOMAIN,
    PREWARM_MODE_WHEN_LOADED,
    SUBENTRY_AI_TASK_DATA,
    SUBENTRY_AI_TASK_EVALUATE,
    SUBENTRY_CONVERSATION,
    SUBENTRY_STT,
    SUBENTRY_TTS,
)

from .conftest import setup_radiance_entry
from .mock_radiance import MockRadianceServer, default_models

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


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


async def test_hub_config_flow_success_and_errors(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"

    # Invalid URL
    bad_url = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_URL: "not-a-url",
            CONF_VERIFY_SSL: True,
            CONF_ENABLE_FLEET_MONITORING: True,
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
            CONF_VERIFY_SSL: True,
            CONF_ENABLE_FLEET_MONITORING: True,
        },
    )
    assert bad_auth["type"] is FlowResultType.FORM
    assert bad_auth["errors"]["base"] == "invalid_auth"

    # Success (also strips trailing /v1/)
    ok = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            CONF_URL: f"{mock_radiance.base_url}/v1/",
            CONF_API_KEY: "test-key",
            CONF_VERIFY_SSL: True,
            CONF_ENABLE_FLEET_MONITORING: True,
        },
    )
    assert ok["type"] is FlowResultType.CREATE_ENTRY
    assert ok["data"][CONF_URL] == mock_radiance.base_url
    assert ok["data"][CONF_API_KEY] == "test-key"


async def test_subentry_flows_all_five_types(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    entry = await setup_radiance_entry(hass, mock_radiance)

    # Conversation subentry
    conv_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_CONVERSATION),
        context={"source": config_entries.SOURCE_USER},
    )
    assert conv_flow["type"] is FlowResultType.FORM
    conv_res = await hass.config_entries.subentries.async_configure(
        conv_flow["flow_id"],
        {
            CONF_NAME: "Voice Assistant",
            CONF_MODEL: "qwen4-35b",
            CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
        },
    )
    assert conv_res["type"] is FlowResultType.CREATE_ENTRY
    assert conv_res["title"] == "Voice Assistant"
    assert conv_res["data"][CONF_MODEL] == "qwen4-35b"
    assert conv_res["data"][CONF_PREWARM_MODE] == PREWARM_MODE_WHEN_LOADED
    await hass.async_block_till_done()

    # AI Task Data subentry
    task_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_AI_TASK_DATA),
        context={"source": config_entries.SOURCE_USER},
    )
    assert task_flow["type"] is FlowResultType.FORM
    task_res = await hass.config_entries.subentries.async_configure(
        task_flow["flow_id"],
        {
            CONF_NAME: "Home AI Task",
            CONF_CHAT_MODEL: "qwen4-35b",
            CONF_IMAGE_MODEL: "qwen-image",
            CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
        },
    )
    assert task_res["type"] is FlowResultType.CREATE_ENTRY
    assert task_res["data"][CONF_IMAGE_MODEL] == "qwen-image"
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
        {CONF_NAME: "Clef Eval", CONF_MODEL: "clef-2"},
    )
    assert eval_res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()

    # TTS subentry
    tts_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TTS),
        context={"source": config_entries.SOURCE_USER},
    )
    assert tts_flow["type"] is FlowResultType.FORM
    tts_res = await hass.config_entries.subentries.async_configure(
        tts_flow["flow_id"],
        {CONF_NAME: "Ming TTS", CONF_MODEL: "ming3-tts", CONF_STREAMING: True},
    )
    assert tts_res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()

    # STT subentry
    stt_flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_STT),
        context={"source": config_entries.SOURCE_USER},
    )
    assert stt_flow["type"] is FlowResultType.FORM
    stt_res = await hass.config_entries.subentries.async_configure(
        stt_flow["flow_id"],
        {
            CONF_NAME: "Qwen ASR",
            CONF_MODEL: "qwen3-asr",
            CONF_STREAMING: True,
            CONF_STT_PRESEED_EXPOSED_ENTITIES: True,
            CONF_STT_PRESEED_AREAS_FLOORS: True,
            CONF_STT_PRESEED_PERSONS: True,
            CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
        },
    )
    assert stt_res["type"] is FlowResultType.CREATE_ENTRY
    assert stt_res["data"][CONF_STT_PRESEED_EXPOSED_ENTITIES] is True
    assert stt_res["data"][CONF_STT_PRESEED_AREAS_FLOORS] is True
    assert stt_res["data"][CONF_STT_PRESEED_PERSONS] is True
    assert stt_res["data"][CONF_PREWARM_MODE] == PREWARM_MODE_WHEN_LOADED
    await hass.async_block_till_done()
