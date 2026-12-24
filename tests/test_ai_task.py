"""Tests for Radiance AI Task platform (data, image gen/edit, and evaluation)."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

from homeassistant.components import ai_task
from homeassistant.config_entries import ConfigSubentryData
import probatio

from custom_components.radiance.const import (
    CONF_CHAT_MODEL,
    CONF_IMAGE_MODEL,
    CONF_IMAGE_SIZE,
    CONF_IMAGE_STEPS,
    CONF_MODEL,
    SUBENTRY_AI_TASK_DATA,
    SUBENTRY_AI_TASK_EVALUATE,
)

from .conftest import setup_radiance_entry
from .mock_radiance import DEFAULT_PNG_B64

if TYPE_CHECKING:
    from pathlib import Path

    from homeassistant.core import HomeAssistant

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
