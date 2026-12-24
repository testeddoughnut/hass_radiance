"""Tests for Radiance Conversation platform (streaming, tools, and pre-warming)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import ATTR_ENTITY_ID, CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.core import Context
from homeassistant.helpers import llm
import probatio

from custom_components.radiance.const import (
    CONF_CONTINUE_CONVERSATION,
    CONF_MODEL,
    CONF_PREWARM_MODE,
    CONF_REASONING_EFFORT,
    CONF_REASONING_MAX_TOKENS,
    CONF_THINKING_MODE,
    DOMAIN,
    PREWARM_MODE_ALWAYS,
    PREWARM_MODE_WHEN_LOADED,
    SERVICE_WARM_CACHE,
    SUBENTRY_CONVERSATION,
    THINKING_MODE_EFFORT,
)

from .conftest import StaticTestAPI, setup_radiance_entry

if TYPE_CHECKING:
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
        # Second request includes tool role message with structured result
        second_msgs = mock_radiance.chat_requests[1][0]["messages"]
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
