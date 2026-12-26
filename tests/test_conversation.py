"""Tests for Radiance Conversation platform (streaming, tools, and pre-warming)."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from homeassistant import config_entries
from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import (
    ATTR_AREA_ID,
    ATTR_DEVICE_ID,
    ATTR_ENTITY_ID,
    CONF_LLM_HASS_API,
    CONF_PROMPT,
)
from homeassistant.core import Context
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import (
    area_registry as ar,
    chat_session,
    device_registry as dr,
    entity_registry as er,
    llm,
)
import probatio
import pytest

from custom_components.radiance.const import (
    ATTR_SATELLITE_DEVICE_ID,
    CONF_CONTINUE_CONVERSATION,
    CONF_DEBUG_LOG_PROMPTS,
    CONF_DEBUG_LOG_RESPONSES,
    CONF_DEBUG_LOG_TOOLS,
    CONF_MODEL,
    CONF_PARALLEL_TOOL_CALLS,
    CONF_PREWARM_MODE,
    CONF_REASONING_EFFORT,
    CONF_REASONING_MAX_TOKENS,
    CONF_SEND_SESSION_ID,
    CONF_THINKING_MODE,
    DOMAIN,
    PREWARM_MODE_ALWAYS,
    PREWARM_MODE_OFF,
    PREWARM_MODE_WHEN_LOADED,
    SECTION_ADVANCED_SETTINGS,
    SECTION_DEBUG_LOGGING,
    SECTION_MODEL_SETTINGS,
    SECTION_REASONING_SETTINGS,
    SERVICE_WARM_CACHE,
    SUBENTRY_CONVERSATION,
    THINKING_MODE_DEFAULT,
    THINKING_MODE_EFFORT,
)
from custom_components.radiance.entity import (
    _trim_messages,
    encode_attachments,
)

from .conftest import StaticTestAPI, setup_radiance_entry

if TYPE_CHECKING:
    from pathlib import Path

    from homeassistant.core import HomeAssistant

    from .mock_radiance import MockRadianceServer


class _DummyTool(llm.Tool):
    """Simple test tool for verifying streamed tool calling."""

    name = "test__toggle_light"
    description = "Toggle a light"
    parameters = probatio.Schema({probatio.Required("room"): str})

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        self.calls.append(dict(tool_input.tool_args))
        return llm.ToolResult(
            data={"status": "turned_on", "room": tool_input.tool_args["room"]}
        )


async def test_conversation_streaming_thinking_and_session_id(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="Voice Assistant",
            unique_id=None,
            data={
                CONF_MODEL: "qwen4-35b",
                CONF_PROMPT: "Be brief.",
                CONF_THINKING_MODE: THINKING_MODE_EFFORT,
                CONF_REASONING_EFFORT: "low",
                CONF_REASONING_MAX_TOKENS: 256,
            },
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    result = await conversation.async_converse(
        hass,
        text="Say hello",
        conversation_id="conv-abc",
        context=Context(),
        agent_id="conversation.voice_assistant",
    )
    assert result.response.speech["plain"]["speech"] == "Hello world!"
    assert len(mock_radiance.chat_requests) == 1
    body, headers = mock_radiance.chat_requests[0]
    assert body["model"] == "qwen4-35b"
    assert body["reasoning_effort"] == "low"
    assert body["reasoning"] == {"max_tokens": 256}
    assert body["session_id"] == "conv-abc"
    assert headers["X-Session-Id"] == "conv-abc"


async def test_conversation_streamed_tool_calling_loop(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    tool = _DummyTool()
    api = StaticTestAPI(
        hass=hass,
        id="test_api",
        name="Test API",
        api_prompt="Use test__toggle_light when asked.",
        tools=[tool],
    )
    unreg = llm.async_register_api(hass, api)

    # First LLM turn streams a fragmented tool call; second turn streams the final answer
    mock_radiance.chat_response_queue = [
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "reasoning_content": "User asked to toggle kitchen light.",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "test__toggle_light",
                                        "arguments": '{"ro',
                                    },
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": 'om": "kitchen"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ],
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": "Kitchen light is on.",
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        ],
    ]

    try:
        subentries = [
            ConfigSubentryData(
                subentry_type=SUBENTRY_CONVERSATION,
                title="Home Control",
                unique_id=None,
                data={
                    CONF_MODEL: "qwen4-35b",
                    CONF_LLM_HASS_API: ["test_api"],
                },
            )
        ]
        await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

        result = await conversation.async_converse(
            hass,
            text="Turn on the kitchen light",
            conversation_id="conv-tools",
            context=Context(),
            agent_id="conversation.home_control",
        )
        assert result.response.speech["plain"]["speech"] == "Kitchen light is on."
        assert tool.calls == [{"room": "kitchen"}]
        assert len(mock_radiance.chat_requests) == 2
        # Second request preserves assistant reasoning_content and includes tool result
        second_msgs = mock_radiance.chat_requests[1][0]["messages"]
        assistant_msgs = [m for m in second_msgs if m["role"] == "assistant"]
        assert len(assistant_msgs) == 1
        assert (
            assistant_msgs[0]["reasoning_content"]
            == "User asked to toggle kitchen light."
        )
        tool_msgs = [m for m in second_msgs if m["role"] == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_1"
    finally:
        unreg()


async def test_prefix_cache_prewarm_modes_restart_and_service(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    subentries = [
        # Open model with when_loaded -> warms immediately on setup
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="Primary Voice",
            unique_id=None,
            data={
                CONF_MODEL: "qwen4-35b",
                CONF_PROMPT: "Primary prompt.",
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
        ),
        # Cold model with when_loaded -> MUST NOT wake on setup
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="Cold Voice",
            unique_id=None,
            data={
                CONF_MODEL: "cold-chat-model",
                CONF_PROMPT: "Cold prompt.",
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
        ),
        # Cold model with always -> DOES warm on setup
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="Pinned Cold",
            unique_id=None,
            data={
                CONF_MODEL: "cold-chat-model",
                CONF_PROMPT: "Always warm.",
                CONF_PREWARM_MODE: PREWARM_MODE_ALWAYS,
            },
        ),
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Primary Voice (open) and Pinned Cold (always) warmed; Cold Voice (when_loaded) skipped
    warmed_models = [req[0]["model"] for req in mock_radiance.chat_requests]
    assert warmed_models.count("qwen4-35b") == 1
    assert warmed_models.count("cold-chat-model") == 1
    assert all(req[0]["priority"] == -1 for req in mock_radiance.chat_requests)
    assert all(req[0]["max_tokens"] == 1 for req in mock_radiance.chat_requests)

    # Calling async_warm_cache(force=False) again without restart is deduplicated
    primary = entry.runtime_data.warmable_entities["conversation.primary_voice"]
    assert await primary.async_warm_cache(force=False) is False

    # Entity attributes show warmed state, prompt token count, and timestamp
    primary_state = hass.states.get("conversation.primary_voice")
    assert primary_state is not None
    assert primary_state.attributes["cache_warmed"] is True
    assert primary_state.attributes["cache_prompt_tokens"] == 120
    assert primary_state.attributes["cache_last_warmed"] is not None
    assert isinstance(primary_state.attributes["cache_warm_ms"], int)

    cold_state = hass.states.get("conversation.cold_voice")
    assert cold_state is not None
    assert cold_state.attributes["cache_warmed"] is False

    # Diagnostic binary_sensor mirrors cache_warmed state on each conversation device
    primary_bs = hass.states.get("binary_sensor.primary_voice_prefix_cache_warmed")
    assert primary_bs is not None
    assert primary_bs.state == "on"
    assert primary_bs.attributes["cache_prompt_tokens"] == 120

    cold_bs = hass.states.get("binary_sensor.cold_voice_prefix_cache_warmed")
    assert cold_bs is not None
    assert cold_bs.state == "off"

    # Simulate Radiance server restart (uptime drops) -> cache_warmed flips False until re-warmed
    mock_radiance.fleet["uptime_s"] = 5.0
    await entry.runtime_data.coordinator.async_refresh()
    restarted_state = hass.states.get("conversation.primary_voice")
    assert restarted_state is not None
    assert restarted_state.attributes["cache_warmed"] is False
    restarted_bs = hass.states.get("binary_sensor.primary_voice_prefix_cache_warmed")
    assert restarted_bs is not None
    assert restarted_bs.state == "off"

    assert await primary.async_warm_cache(force=False) is True
    rewarmed_state = hass.states.get("conversation.primary_voice")
    assert rewarmed_state is not None
    assert rewarmed_state.attributes["cache_warmed"] is True
    rewarmed_bs = hass.states.get("binary_sensor.primary_voice_prefix_cache_warmed")
    assert rewarmed_bs is not None
    assert rewarmed_bs.state == "on"

    # Manual radiance.warm_cache service forces a warm even when already cached
    before = len(mock_radiance.chat_requests)
    await hass.services.async_call(
        DOMAIN,
        SERVICE_WARM_CACHE,
        {ATTR_ENTITY_ID: ["conversation.cold_voice"]},
        blocking=True,
    )
    assert len(mock_radiance.chat_requests) == before + 1
    assert mock_radiance.chat_requests[-1][0]["model"] == "cold-chat-model"

    # Real turn with extra_system_prompt is remembered and reused on subsequent restart warm
    await conversation.async_converse(
        hass,
        text="Hello",
        conversation_id="conv-sat",
        context=Context(),
        device_id="sat-device-1",
        agent_id="conversation.primary_voice",
        extra_system_prompt="You are in the Kitchen.",
    )
    mock_radiance.fleet["uptime_s"] = 1.0
    await entry.runtime_data.coordinator.async_refresh()
    assert await primary.async_warm_cache(force=False) is True
    warm_sys = mock_radiance.chat_requests[-1][0]["messages"][0]["content"]
    assert "You are in the Kitchen." in warm_sys
    sat_state = hass.states.get("conversation.primary_voice")
    assert sat_state is not None
    assert sat_state.attributes["cache_warm_device_id"] == "sat-device-1"


async def test_conversation_continue_conversation_toggle(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Disabling continue_conversation suppresses follow-up listening on questions."""
    question_chunk = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "It's 11:47 PM. Pretty late for being up, huh?",
                    },
                    "finish_reason": "stop",
                }
            ]
        }
    ]
    mock_radiance.chat_response_queue = [question_chunk, question_chunk]

    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="Default Followup",
            unique_id=None,
            data={CONF_MODEL: "qwen4-35b"},
        ),
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="No Followup",
            unique_id=None,
            data={
                CONF_MODEL: "qwen4-35b",
                CONF_CONTINUE_CONVERSATION: False,
            },
        ),
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    res_default = await conversation.async_converse(
        hass,
        text="What time is it?",
        conversation_id="conv-q1",
        context=Context(),
        agent_id="conversation.default_followup",
    )
    assert res_default.continue_conversation is True

    res_disabled = await conversation.async_converse(
        hass,
        text="What time is it?",
        conversation_id="conv-q2",
        context=Context(),
        agent_id="conversation.no_followup",
    )
    assert res_disabled.continue_conversation is False


async def test_prewarm_does_not_spam_on_steady_state_polls_and_tracks_cold_wake(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Steady-state polls do not re-warm, and waking a cold model records its new gen."""
    mock_radiance.auto_load_on_request = True
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="Cold Always",
            unique_id=None,
            data={
                CONF_MODEL: "cold-chat-model",
                # Dynamic Jinja changes on every render; steady-state polls must NOT re-warm
                CONF_PROMPT: "Prompt {{ states('sensor.tick') }}",
                CONF_PREWARM_MODE: PREWARM_MODE_ALWAYS,
            },
        )
    ]
    hass.states.async_set("sensor.tick", "1")
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    # Cold model woke once and immediately shows cache_warmed=True for the loaded generation
    assert len(mock_radiance.chat_requests) == 1
    state = hass.states.get("conversation.cold_always")
    assert state is not None
    assert state.attributes["cache_warmed"] is True
    bs = hass.states.get("binary_sensor.cold_always_prefix_cache_warmed")
    assert bs is not None
    assert bs.state == "on"

    # Changing a template value + steady-state coordinator refreshes must NOT re-warm
    hass.states.async_set("sensor.tick", "2")
    await entry.runtime_data.coordinator.async_refresh()
    await hass.async_block_till_done()
    assert len(mock_radiance.chat_requests) == 1


async def test_warm_cache_service_targets_device_and_area_with_satellite_id(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """radiance.warm_cache resolves device/area targets without colliding with satellite_device_id."""
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="Kitchen Voice",
            unique_id=None,
            data={CONF_MODEL: "qwen4-35b"},
        )
    ]
    await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)

    ent_reg = er.async_get(hass)
    ent_entry = ent_reg.async_get("conversation.kitchen_voice")
    assert ent_entry is not None
    assert ent_entry.device_id is not None

    area = ar.async_get(hass).async_create("Kitchen")
    dr.async_get(hass).async_update_device(ent_entry.device_id, area_id=area.id)

    # Target by device_id + pass satellite_device_id cleanly (no key collision!)
    await hass.services.async_call(
        DOMAIN,
        SERVICE_WARM_CACHE,
        {
            ATTR_DEVICE_ID: [ent_entry.device_id],
            ATTR_SATELLITE_DEVICE_ID: "sat-kitchen-1",
        },
        blocking=True,
    )
    assert len(mock_radiance.chat_requests) == 1
    state = hass.states.get("conversation.kitchen_voice")
    assert state is not None
    assert state.attributes["cache_warm_device_id"] == "sat-kitchen-1"

    # Target by area_id
    await hass.services.async_call(
        DOMAIN,
        SERVICE_WARM_CACHE,
        {ATTR_AREA_ID: area.id},
        blocking=True,
    )
    assert len(mock_radiance.chat_requests) == 2


async def test_lora_child_model_resolves_parent_open_state_and_generation(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """LoRA child cards (state=None, parent=<base>) inherit resident state and load gen."""
    mock_radiance.models.append(
        {
            "id": "qwen4-35b:uncensored",
            "object": "model",
            "owned_by": "radiance",
            "state": None,
            "parent": "qwen4-35b",
            "capabilities": {"chat": True, "tools": True, "reasoning": True},
        }
    )
    subentries = [
        ConfigSubentryData(
            subentry_type=SUBENTRY_CONVERSATION,
            title="LoRA Voice",
            unique_id=None,
            data={
                CONF_MODEL: "qwen4-35b:uncensored",
                CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
            },
        )
    ]
    entry = await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)
    coordinator = entry.runtime_data.coordinator
    assert coordinator.is_model_open("qwen4-35b:uncensored") is True
    assert len(mock_radiance.chat_requests) == 1
    assert mock_radiance.chat_requests[0][0]["model"] == "qwen4-35b:uncensored"

    state = hass.states.get("conversation.lora_voice")
    assert state is not None
    assert state.attributes["cache_warmed"] is True
    bs = hass.states.get("binary_sensor.lora_voice_prefix_cache_warmed")
    assert bs is not None
    assert bs.state == "on"

    # Reloading the parent model invalidates the LoRA child's warm status
    for fm in mock_radiance.fleet["models"]:
        if fm["id"] == "qwen4-35b":
            fm["loads"] = 2
    await coordinator.async_refresh()
    reloaded_bs = hass.states.get("binary_sensor.lora_voice_prefix_cache_warmed")
    assert reloaded_bs is not None
    assert reloaded_bs.state == "off"


def test_trim_messages_and_encode_attachments(tmp_path: Path) -> None:
    """History trimming starts on a user turn, and attachment encoding honors allow_docs."""
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "u3"},
    ]
    trimmed = _trim_messages(msgs, max_history=4)
    assert [m["role"] for m in trimmed] == ["system", "user", "assistant", "user"]
    assert trimmed[1]["content"] == "u2"

    # Active user turn with tool chain exceeding max_history must never be dropped
    active_tool_turn = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old_u"},
        {"role": "assistant", "content": "old_a"},
        {"role": "user", "content": "turn off all lights"},
        {"role": "assistant", "tool_calls": [{"id": "c1"}, {"id": "c2"}, {"id": "c3"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        {"role": "tool", "tool_call_id": "c2", "content": "{}"},
        {"role": "tool", "tool_call_id": "c3", "content": "{}"},
    ]
    trimmed_active = _trim_messages(active_tool_turn, max_history=2)
    assert [m["role"] for m in trimmed_active] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
    ]
    assert trimmed_active[1]["content"] == "turn off all lights"

    img_file = tmp_path / "photo.jpg"
    img_file.write_bytes(b"\xff\xd8\xff")
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")

    attachments = [
        conversation.Attachment(
            media_content_id="1", mime_type="image/jpg", path=img_file
        ),
        conversation.Attachment(
            media_content_id="2", mime_type="application/pdf", path=pdf_file
        ),
    ]
    parts = encode_attachments(attachments, allow_documents=True)
    assert parts[0]["type"] == "image_url"
    assert parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert parts[1]["type"] == "file"
    assert parts[1]["file"]["filename"] == "doc.pdf"

    with pytest.raises(HomeAssistantError, match="Unsupported attachment MIME type"):
        encode_attachments([attachments[1]], allow_documents=False)


async def test_conversation_reconfigure_updates_prompt_in_active_session(
    hass: HomeAssistant, mock_radiance: MockRadianceServer
) -> None:
    """Reconfiguring instructions takes effect immediately on active ChatLogs.

    Also verifies steady-state multi-turn requests keep the system prompt
    static between turns so Radiance KV prefix caching is preserved.
    """
    api = StaticTestAPI(
        hass=hass,
        id="reconf_test_api",
        name="Test API",
        api_prompt="Control devices.",
        tools=[],
    )
    unreg = llm.async_register_api(hass, api)
    try:
        entry = await setup_radiance_entry(
            hass,
            mock_radiance,
            subentries_data=[
                ConfigSubentryData(
                    subentry_type=SUBENTRY_CONVERSATION,
                    title="Reconf Agent",
                    unique_id=None,
                    data={
                        CONF_MODEL: "qwen4-35b",
                        CONF_PROMPT: "OLD INSTRUCTIONS",
                        CONF_LLM_HASS_API: ["reconf_test_api"],
                    },
                )
            ],
        )
        subentry_id = next(iter(entry.subentries))
        ctx = Context(user_id="user-1")

        # Turn 1 -> initial prompt rendered
        await conversation.async_converse(
            hass,
            text="Hello 1",
            conversation_id="conv-active",
            context=ctx,
            agent_id="conversation.reconf_agent",
        )
        turn1_sys = mock_radiance.chat_requests[-1][0]["messages"][0]["content"]
        assert "OLD INSTRUCTIONS" in turn1_sys

        # Turn 2 (no reconfigure) -> system prompt stays static for KV caching
        await conversation.async_converse(
            hass,
            text="Hello 2",
            conversation_id="conv-active",
            context=ctx,
            agent_id="conversation.reconf_agent",
        )
        turn2_sys = mock_radiance.chat_requests[-1][0]["messages"][0]["content"]
        assert turn2_sys == turn1_sys

        # Reconfigure instructions while the same ChatSession is still active
        flow = await hass.config_entries.subentries.async_init(
            (entry.entry_id, SUBENTRY_CONVERSATION),
            context={
                "source": config_entries.SOURCE_RECONFIGURE,
                "subentry_id": subentry_id,
            },
        )
        await hass.config_entries.subentries.async_configure(
            flow["flow_id"],
            {
                CONF_MODEL: "qwen4-35b",
                CONF_PROMPT: "NEW INSTRUCTIONS",
                CONF_LLM_HASS_API: ["reconf_test_api"],
                SECTION_MODEL_SETTINGS: {},
                SECTION_REASONING_SETTINGS: {
                    CONF_THINKING_MODE: THINKING_MODE_DEFAULT,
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
        await hass.async_block_till_done()

        # Turn 3 on the SAME conversation_id picks up the updated instructions
        await conversation.async_converse(
            hass,
            text="Hello 3",
            conversation_id="conv-active",
            context=ctx,
            agent_id="conversation.reconf_agent",
        )
        turn3_sys = mock_radiance.chat_requests[-1][0]["messages"][0]["content"]
        assert "NEW INSTRUCTIONS" in turn3_sys
        assert "OLD INSTRUCTIONS" not in turn3_sys

        # Turn 4 resumes static prompt reuse for KV caching
        await conversation.async_converse(
            hass,
            text="Hello 4",
            conversation_id="conv-active",
            context=ctx,
            agent_id="conversation.reconf_agent",
        )
        turn4_sys = mock_radiance.chat_requests[-1][0]["messages"][0]["content"]
        assert turn4_sys == turn3_sys
    finally:
        unreg()


async def test_upstream_chat_log_prompt_cache_canary(hass: HomeAssistant) -> None:
    """Canary for HA Core ChatLog.async_provide_llm_data ignoring prompt edits.

    HA Core caches chat_log.content[0] across turns in the same ChatSession
    keyed by (agent_id, user_id, device_id, api_ids) without user_llm_prompt.
    RadianceConversationEntity works around this by clearing chat_log.llm_api
    and chat_log._llm_api_key once when a session predates a reload or prompt
    change.

    If this test fails after upgrading Home Assistant, HA Core either fixed
    prompt-change invalidation natively or refactored ChatLog._llm_api_key —
    re-evaluate and remove the workaround in
    custom_components/radiance/conversation.py along with this canary.
    """
    api = StaticTestAPI(
        hass=hass,
        id="canary_api",
        name="Canary API",
        api_prompt="Canary tools.",
        tools=[],
    )
    unreg = llm.async_register_api(hass, api)
    ctx = Context(user_id="canary-user")
    llm_context = llm.LLMContext(
        platform=DOMAIN,
        context=ctx,
        language="en",
        assistant=conversation.DOMAIN,
        device_id=None,
        agent_id="conversation.canary_agent",
    )

    try:
        # Turn 1: establish a live ChatSession / ChatLog with the initial prompt
        with (
            chat_session.async_get_chat_session(
                hass, "canary-conv", context=ctx
            ) as session,
            conversation.async_get_chat_log(hass, session) as chat_log,
        ):
            await chat_log.async_provide_llm_data(
                llm_context,
                ["canary_api"],
                "OLD INSTRUCTIONS",
                None,
            )
            chat_log.async_add_user_content(conversation.UserContent(content="Hi"))
            chat_log.async_add_assistant_content_without_tools(
                conversation.AssistantContent(
                    agent_id="conversation.canary_agent",
                    content="Hello",
                )
            )
            assert hasattr(chat_log, "_llm_api_key"), (
                "HA Core removed or renamed ChatLog._llm_api_key; review the "
                "prompt-cache workaround in custom_components/radiance/conversation.py."
            )
            assert "OLD INSTRUCTIONS" in chat_log.content[0].content

        # Turn 2 on the same session with updated user_llm_prompt (bypassing Radiance)
        with (
            chat_session.async_get_chat_session(
                hass, "canary-conv", context=ctx
            ) as session,
            conversation.async_get_chat_log(hass, session) as chat_log,
        ):
            await chat_log.async_provide_llm_data(
                llm_context,
                ["canary_api"],
                "NEW INSTRUCTIONS",
                None,
            )
            current_prompt = chat_log.content[0].content

        canary_msg = (
            "HA Core ChatLog.async_provide_llm_data now refreshes the cached "
            "system prompt when user_llm_prompt changes! Remove the workaround "
            "in custom_components/radiance/conversation.py and delete this canary."
        )
        assert "OLD INSTRUCTIONS" in current_prompt, canary_msg
        assert "NEW INSTRUCTIONS" not in current_prompt, canary_msg
    finally:
        unreg()


async def test_conversation_debug_logging_baseline_and_opt_in_toggles(
    hass: HomeAssistant,
    mock_radiance: MockRadianceServer,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Any,
) -> None:
    """Baseline debug logs emit compact summaries; toggles opt into prompts/tools/responses."""
    img_path = tmp_path / "snap.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    class _PingTool(llm.Tool):
        name = "ping_device"
        description = "Ping a smart home device."
        parameters = probatio.Schema({probatio.Required("target"): str})

        async def async_call(
            self,
            hass: HomeAssistant,
            tool_input: llm.ToolInput,
            llm_context: llm.LLMContext,
        ) -> llm.ToolResult:
            return llm.ToolResult(
                data={"status": "pong", "target": tool_input.tool_args["target"]}
            )

    class _GetDateTimeTool(llm.Tool):
        name = "HassGetDateTime"
        description = "Return the current date and time."
        parameters = probatio.Schema({})

        async def async_call(
            self,
            hass: HomeAssistant,
            tool_input: llm.ToolInput,
            llm_context: llm.LLMContext,
        ) -> llm.ToolResult:
            return llm.ToolResult(data={"time": "12:00:00"})

    api = StaticTestAPI(
        hass=hass,
        id="debug_log_api",
        name="Debug API",
        api_prompt="STATIC_API_PROMPT_SENTINEL",
        tools=[_PingTool(), _GetDateTimeTool()],
    )
    unreg = llm.async_register_api(hass, api)
    try:
        subentries = [
            ConfigSubentryData(
                subentry_type=SUBENTRY_CONVERSATION,
                title="Baseline Agent",
                unique_id=None,
                data={
                    CONF_MODEL: "qwen4-35b",
                    CONF_PROMPT: "BASELINE_SYS_SENTINEL",
                    CONF_LLM_HASS_API: ["debug_log_api"],
                    CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
                },
            ),
            ConfigSubentryData(
                subentry_type=SUBENTRY_CONVERSATION,
                title="Verbose Agent",
                unique_id=None,
                data={
                    CONF_MODEL: "qwen4-35b",
                    CONF_PROMPT: "VERBOSE_SYS_SENTINEL",
                    CONF_LLM_HASS_API: ["debug_log_api"],
                    CONF_PREWARM_MODE: PREWARM_MODE_WHEN_LOADED,
                    CONF_DEBUG_LOG_PROMPTS: True,
                    CONF_DEBUG_LOG_TOOLS: True,
                    CONF_DEBUG_LOG_RESPONSES: True,
                },
            ),
        ]

        with caplog.at_level(logging.DEBUG, logger="custom_components.radiance"):
            await setup_radiance_entry(hass, mock_radiance, subentries_data=subentries)
            prewarm_logs = caplog.text
            # Baseline pre-warm logs prefix_hash + token stats, NOT raw prompt/tools
            assert "BASELINE_SYS_SENTINEL" not in prewarm_logs
            # Verbose pre-warm logs system prompt AND full tool schema
            assert "VERBOSE_SYS_SENTINEL" in prewarm_logs
            assert "Ping a smart home device." in prewarm_logs

            prewarm_hashes = re.findall(
                r"Pre-warming Radiance prefix cache for conversation\.verbose_agent .*prefix_hash=([0-9a-f]{12})",
                prewarm_logs,
            )
            assert len(prewarm_hashes) == 1

            # Turn 1: Baseline agent (all opt-in toggles False)
            caplog.clear()
            await conversation.async_converse(
                hass,
                text="BASELINE_USER_MSG",
                conversation_id="conv-base",
                context=Context(),
                agent_id="conversation.baseline_agent",
            )
            base_text = caplog.text
            assert "Radiance chat request for conversation.baseline_agent" in base_text
            assert "Radiance chat response for conversation.baseline_agent" in base_text
            assert "BASELINE_SYS_SENTINEL" not in base_text
            assert "BASELINE_USER_MSG" not in base_text
            assert "Ping a smart home device." not in base_text
            assert "Hello world!" not in base_text

            # Turn 2: Verbose agent with tool call + thinking + attachment
            caplog.clear()
            mock_radiance.chat_response_queue = [
                [
                    {
                        "id": "cmpl-dbg-1",
                        "model": "qwen4-35b",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "reasoning_content": "NEED_TO_PING",
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "cmpl-dbg-1",
                        "model": "qwen4-35b",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_dbg",
                                            "type": "function",
                                            "function": {
                                                "name": "ping_device",
                                                "arguments": '{"target": "lamp"}',
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                    },
                ],
                [
                    {
                        "id": "cmpl-dbg-2",
                        "model": "qwen4-35b",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "content": "VERBOSE_FINAL_REPLY",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                    }
                ],
            ]
            with (
                chat_session.async_get_chat_session(
                    hass, "conv-verb", context=Context()
                ) as session,
                conversation.async_get_chat_log(hass, session) as chat_log,
            ):
                chat_log.async_add_user_content(
                    conversation.UserContent(
                        content="VERBOSE_USER_MSG",
                        attachments=[
                            conversation.Attachment(
                                media_content_id="media-source://test/snap.png",
                                mime_type="image/png",
                                path=img_path,
                            )
                        ],
                    )
                )
                entity = hass.data["conversation"].get_entity(
                    "conversation.verbose_agent"
                )
                assert entity is not None
                await chat_log.async_provide_llm_data(
                    llm.LLMContext(
                        platform=DOMAIN,
                        context=Context(),
                        language="en",
                        assistant=conversation.DOMAIN,
                        device_id=None,
                        agent_id="conversation.verbose_agent",
                    ),
                    ["debug_log_api"],
                    "VERBOSE_SYS_SENTINEL",
                    None,
                )
                await entity._async_handle_chat_log(chat_log)

            verb_text = caplog.text
            assert "VERBOSE_SYS_SENTINEL" in verb_text
            assert "VERBOSE_USER_MSG" in verb_text
            # Base64 payload is redacted to a compact size placeholder
            assert "<data:image/png;base64," in verb_text
            assert "iVBORw0KGgo" not in verb_text
            # Tools and responses (thinking, tool call, tool result, assistant reply)
            assert "Ping a smart home device." in verb_text
            assert "NEED_TO_PING" in verb_text
            assert "ping_device" in verb_text
            assert '"status":"pong"' in verb_text
            assert "VERBOSE_FINAL_REPLY" in verb_text

            # Prefix hash on live turn matches pre-warm hash (same prompt + tools)
            live_hashes = re.findall(
                r"Radiance chat request for conversation\.verbose_agent .*prefix_hash=([0-9a-f]{12})",
                verb_text,
            )
            assert live_hashes[0] == prewarm_hashes[0]

        # With logger at INFO, even verbose agent emits zero DEBUG logs
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="custom_components.radiance"):
            await conversation.async_converse(
                hass,
                text="SILENT_AT_INFO",
                conversation_id="conv-info",
                context=Context(),
                agent_id="conversation.verbose_agent",
            )
            assert "SILENT_AT_INFO" not in caplog.text
            assert "VERBOSE_SYS_SENTINEL" not in caplog.text
    finally:
        unreg()
