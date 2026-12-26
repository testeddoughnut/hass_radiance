"""Tests for Radiance AI Task platform (data, image gen/edit, and evaluation)."""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING

from homeassistant.components import ai_task
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import ATTR_ENTITY_ID, CONF_LLM_HASS_API
from homeassistant.helpers import llm
import probatio

from custom_components.radiance.const import (
    CONF_CHAT_MODEL,
    CONF_DEBUG_LOG_PROMPTS,
    CONF_DEBUG_LOG_RESPONSES,
    CONF_IMAGE_MODEL,
    CONF_IMAGE_SIZE,
    CONF_IMAGE_STEPS,
    CONF_MODEL,
    CONF_PREWARM_MODE,
    DOMAIN,
    PREWARM_MODE_WHEN_LOADED,
    SERVICE_WARM_CACHE,
    SUBENTRY_AI_TASK_DATA,
    SUBENTRY_AI_TASK_EVALUATE,
)

from .conftest import StaticTestAPI, setup_radiance_entry
from .mock_radiance import DEFAULT_PNG_B64

if TYPE_CHECKING:
    from pathlib import Path

    from homeassistant.core import HomeAssistant
    import pytest

    from .mock_radiance import MockRadianceServer


async def test_ai_task_generate_data_structured_and_plain(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_AI_TASK_DATA,
            title="Home AI Task",
            unique_id=None,
            data={
                CONF_CHAT_MODEL: "qwen4-35b",
                CONF_IMAGE_MODEL: "qwen-image",
                CONF_IMAGE_SIZE: "1000x1000",
                CONF_IMAGE_STEPS: 12,
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Structured output task
    mock_radiance.chat_response_queue = [
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": '{"room": "kitchen", "temp": 21}',
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        ]
    ]

    result = await ai_task.async_generate_data(
        hass,
        task_name="extract_room",
        entity_id="ai_task.home_ai_task",
        instructions="Extract room and target temp",
        structure=probatio.Schema(
            {probatio.Required("room"): str, probatio.Required("temp"): int}
        ),
    )
    assert result.data == {"room": "kitchen", "temp": 21}
    req_body = mock_radiance.chat_requests[-1][0]
    assert req_body["response_format"]["type"] == "json_schema"
    assert req_body["response_format"]["json_schema"]["name"] == "extract_room"


async def test_ai_task_generate_and_edit_image(
    hass: HomeAssistant,
    mock_radiance: MockRadianceServer,
    tmp_path: Path,
) -> None:
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_AI_TASK_DATA,
            title="Home AI Task",
            unique_id=None,
            data={
                CONF_CHAT_MODEL: "qwen4-35b",
                CONF_IMAGE_MODEL: "qwen-image",
                CONF_IMAGE_SIZE: "1000x1000",
                CONF_IMAGE_STEPS: 12,
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Pure generation -> size snapped to 960x960 by card multiple 64
    gen_res = await ai_task.async_generate_image(
        hass,
        task_name="render_garden",
        entity_id="ai_task.home_ai_task",
        instructions="A sunny backyard garden",
    )
    assert gen_res["width"] == 16
    assert gen_res["height"] == 16
    assert gen_res["mime_type"] == "image/png"
    assert gen_res["model"] == "qwen-image"
    assert mock_radiance.image_requests[0]["size"] == "960x960"
    assert mock_radiance.image_requests[0]["num_inference_steps"] == 12

    # Attachment-based image edit -> hits /v1/images/edits multipart
    img_path = tmp_path / "media" / "source.png"
    img_path.write_bytes(base64.b64decode(DEFAULT_PNG_B64))
    edit_res = await ai_task.async_generate_image(
        hass,
        task_name="edit_garden",
        entity_id="ai_task.home_ai_task",
        instructions="Add twilight lighting",
        attachments=[
            {
                "media_content_id": "media-source://media_source/local/source.png",
                "media_content_type": "image/png",
            }
        ],
    )
    assert edit_res["width"] == 16
    assert len(mock_radiance.edit_requests) == 1
    assert mock_radiance.edit_requests[0]["files"][0][1] == "source.png"


async def test_ai_task_image_only_entity(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Image-only AI Task entities expose GENERATE_IMAGE without GENERATE_DATA or prewarm."""
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_AI_TASK_DATA,
            title="Image Studio",
            unique_id=None,
            data={
                CONF_IMAGE_MODEL: "qwen-image",
                CONF_IMAGE_SIZE: "512x512",
            },
        )
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    state = hass.states.get("ai_task.image_studio")
    assert state is not None
    supported = state.attributes["supported_features"]
    assert supported & ai_task.AITaskEntityFeature.GENERATE_IMAGE
    assert not (supported & ai_task.AITaskEntityFeature.GENERATE_DATA)
    assert "ai_task.image_studio" not in entry.runtime_data.warmable_entities
    assert "cache_warmed" not in state.attributes
    assert hass.states.get("binary_sensor.image_studio_prefix_cache_warmed") is None

    gen_res = await ai_task.async_generate_image(
        hass,
        task_name="render_icon",
        entity_id="ai_task.image_studio",
        instructions="A minimalist sun icon",
    )
    assert gen_res["model"] == "qwen-image"
    assert mock_radiance.image_requests[0]["size"] == "512x512"


async def test_ai_task_decision_evaluation_systemone(
    hass: HomeAssistant,
    mock_radiance: MockRadianceServer,
    tmp_path: Path,
) -> None:
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_AI_TASK_EVALUATE,
            title="Clef Decision",
            unique_id=None,
            data={CONF_MODEL: "clef-2"},
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    img_path = tmp_path / "media" / "front_door.png"
    img_path.write_bytes(base64.b64decode(DEFAULT_PNG_B64))

    eval_res = await ai_task.async_evaluate(
        hass,
        task_name="door_check",
        entity_id="ai_task.clef_decision",
        state={"motion": True},
        questions={
            "package": {
                "type": "noul",
                "instructions": "Is there a package on the porch?",
            },
            "lighting": {
                "type": "choice",
                "instructions": "What time of day is shown?",
                "criteria": {"day": "Bright daylight", "night": "Dark outside"},
            },
            "urgency": {
                "type": "score",
                "instructions": "Rate urgency",
                "criteria": ["none", "moderate", "high"],
            },
        },
        attachments=[
            {
                "media_content_id": "media-source://media_source/local/front_door.png",
                "media_content_type": "image/png",
            }
        ],
    )
    assert isinstance(eval_res.answers["package"], ai_task.NoulAnswer)
    assert eval_res.answers["package"].noul == 0.87
    assert isinstance(eval_res.answers["lighting"], ai_task.ChoiceAnswer)
    assert eval_res.answers["lighting"].choice == "day"
    assert isinstance(eval_res.answers["urgency"], ai_task.ScoreAnswer)
    assert eval_res.answers["urgency"].score == 1.0
    assert len(eval_res.answers["urgency"].probabilities) == 3

    req = mock_radiance.systemone_requests[0]
    assert req["model"] == "clef-2"
    assert len(req["images"]) == 1
    assert req["images"][0].startswith("data:image/png;base64,")


async def test_ai_task_prefix_cache_prewarm_and_service(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """AI Task chat models support prefix-cache pre-warming and warm_cache service."""
    api = StaticTestAPI(
        hass=hass,
        id="task_test_api",
        name="Task Test API",
        api_prompt="Available home sensors summary.",
        tools=[],
    )
    unreg = llm.async_register_api(hass, api)
    try:
        subentries = [
            ConfigSubentryData(
                subentry_type=SUBENTRY_AI_TASK_DATA,
                title="Home AI Task",
                unique_id=None,
                data={
                    CONF_CHAT_MODEL: "qwen4-35b",
                    CONF_LLM_HASS_API: ["task_test_api"],
                    CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
                },
            ),
            ConfigSubentryData(
                subentry_type=SUBENTRY_AI_TASK_EVALUATE,
                title="Clef Decision",
                unique_id=None,
                data={CONF_MODEL: "clef-2"},
            ),
        ]
        entry = await setup_radiance_entry(
            hass, mock_radiance, subentries_data=subentries
        )

        # AI Task warmed its chat model with DEFAULT_SYSTEM_PROMPT + configured API prompt
        assert len(mock_radiance.chat_requests) == 1
        warm_body = mock_radiance.chat_requests[0][0]
        assert warm_body["model"] == "qwen4-35b"
        assert warm_body["priority"] == -1
        assert warm_body["max_tokens"] == 1
        assert "Available home sensors summary." in warm_body["messages"][0]["content"]

        task_state = hass.states.get("ai_task.home_ai_task")
        assert task_state is not None
        assert task_state.attributes["cache_warmed"] is True
        assert task_state.attributes["cache_prompt_tokens"] == 120

        task_bs = hass.states.get("binary_sensor.home_ai_task_prefix_cache_warmed")
        assert task_bs is not None
        assert task_bs.state == "on"

        # Decision evaluation entities are not pre-warmable
        assert "ai_task.clef_decision" not in entry.runtime_data.warmable_entities
        assert (
            hass.states.get("binary_sensor.clef_decision_prefix_cache_warmed") is None
        )

        # Server restart invalidates cache_warmed until re-warmed via service
        mock_radiance.fleet["uptime_s"] = 3.0
        await entry.runtime_data.coordinator.async_refresh()
        restarted_bs = hass.states.get("binary_sensor.home_ai_task_prefix_cache_warmed")
        assert restarted_bs is not None
        assert restarted_bs.state == "off"

        await hass.services.async_call(
            DOMAIN,
            SERVICE_WARM_CACHE,
            {ATTR_ENTITY_ID: ["ai_task.home_ai_task"]},
            blocking=True,
        )
        assert len(mock_radiance.chat_requests) == 2
        rewarmed_bs = hass.states.get("binary_sensor.home_ai_task_prefix_cache_warmed")
        assert rewarmed_bs is not None
        assert rewarmed_bs.state == "on"

        # Calling async_generate_data without caller tools injects subentry CONF_LLM_HASS_API
        gen_res = await ai_task.async_generate_data(
            hass,
            task_name="summarize_home",
            entity_id="ai_task.home_ai_task",
            instructions="Summarize home status",
        )
        assert gen_res.data == "Hello world!"
        gen_body = mock_radiance.chat_requests[-1][0]
        assert "Available home sensors summary." in gen_body["messages"][0]["content"]
    finally:
        unreg()


async def test_ai_task_cold_omni_model_updates_supported_features_when_loaded(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Cold chat model that later reports image_generation gains GENERATE_IMAGE dynamically."""
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_AI_TASK_DATA,
            title="Omni Task",
            unique_id=None,
            data={CONF_CHAT_MODEL: "cold-chat-model"},
        )
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    initial_state = hass.states.get("ai_task.omni_task")
    assert initial_state is not None
    assert not (
        initial_state.attributes["supported_features"]
        & ai_task.AITaskEntityFeature.GENERATE_IMAGE
    )

    for model in mock_radiance.models:
        if model["id"] == "cold-chat-model":
            model["state"] = "resident"
            model["capabilities"] = {"chat": True, "image_generation": True}
    await entry.runtime_data.coordinator.async_refresh()
    await hass.async_block_till_done()

    loaded_state = hass.states.get("ai_task.omni_task")
    assert loaded_state is not None
    assert (
        loaded_state.attributes["supported_features"]
        & ai_task.AITaskEntityFeature.GENERATE_IMAGE
    )


async def test_ai_task_image_and_evaluation_debug_logging(
    hass: HomeAssistant,
    mock_radiance: MockRadianceServer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Image and evaluation entities respect per-subentry debug logging toggles."""
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_AI_TASK_DATA,
            title="Debug Image",
            unique_id=None,
            data={
                CONF_IMAGE_MODEL: "qwen-image",
                CONF_IMAGE_SIZE: "515x515",
                CONF_DEBUG_LOG_PROMPTS: True,
                CONF_DEBUG_LOG_RESPONSES: True,
            },
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_AI_TASK_EVALUATE,
            title="Debug Eval",
            unique_id=None,
            data={
                CONF_MODEL: "clef-2",
                CONF_DEBUG_LOG_PROMPTS: True,
                CONF_DEBUG_LOG_RESPONSES: True,
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    with caplog.at_level(logging.DEBUG, logger="custom_components.radiance"):
        caplog.clear()
        mock_radiance.image_revised_prompt = "REVISED_NEON_CAT"
        await ai_task.async_generate_image(
            hass,
            task_name="dbg_img",
            entity_id="ai_task.debug_image",
            instructions="DRAW_NEON_CAT",
        )
        img_logs = caplog.text
        assert "size=515x515->512x512" in img_logs
        assert "DRAW_NEON_CAT" in img_logs
        assert "REVISED_NEON_CAT" in img_logs

        caplog.clear()
        await ai_task.async_evaluate(
            hass,
            task_name="dbg_eval",
            entity_id="ai_task.debug_eval",
            state={"temp_f": 72},
            questions={
                "is_warm": {
                    "type": "noul",
                    "instructions": "Is the room warm?",
                }
            },
        )
        eval_logs = caplog.text
        assert "Radiance evaluation request for ai_task.debug_eval" in eval_logs
        assert "Is the room warm?" in eval_logs
        assert "Radiance evaluation answers for ai_task.debug_eval" in eval_logs
