"""Base LLM entity shared by Radiance Conversation and AI Task entities."""

from __future__ import annotations

import asyncio
import base64
import contextlib
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import logging
import time
from typing import TYPE_CHECKING, Any, override

from homeassistant.components import conversation
from homeassistant.core import Context, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import chat_session, device_registry as dr, llm
from homeassistant.helpers.entity import Entity
from homeassistant.helpers.json import json_dumps
from homeassistant.util import dt as dt_util
import probatio

from . import WarmCacheStatus
from .client import (
    ChatStreamChunk,
    ChatUsage,
    RadianceError,
    RadianceModelLoadError,
)
from .const import (
    CONF_CHAT_MODEL,
    CONF_DEBUG_LOG_PROMPTS,
    CONF_DEBUG_LOG_RESPONSES,
    CONF_DEBUG_LOG_TOOLS,
    CONF_IMAGE_MODEL,
    CONF_MAX_HISTORY,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_PARALLEL_TOOL_CALLS,
    CONF_PREWARM_MODE,
    CONF_REASONING_EFFORT,
    CONF_REASONING_MAX_TOKENS,
    CONF_SEND_SESSION_ID,
    CONF_TEMPERATURE,
    CONF_THINKING_MODE,
    CONF_TOP_P,
    DEFAULT_DEBUG_LOG_PROMPTS,
    DEFAULT_DEBUG_LOG_RESPONSES,
    DEFAULT_DEBUG_LOG_TOOLS,
    DEFAULT_MAX_HISTORY,
    DEFAULT_PARALLEL_TOOL_CALLS,
    DEFAULT_PREWARM_MODE,
    DEFAULT_SEND_SESSION_ID,
    DOMAIN,
    LOGGER,
    MAX_TOOL_ITERATIONS,
    PREWARM_MODE_OFF,
    PREWARM_MODE_WHEN_LOADED,
    THINKING_MODE_DEFAULT,
    THINKING_MODE_EFFORT,
    THINKING_MODE_OFF,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterable, Callable, Mapping

    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant

    from . import RadianceConfigEntry
    from .coordinator import RadianceCoordinator

PREWARM_DEBOUNCE_SECONDS = 2.0


@dataclass(slots=True)
class PrewarmPayload:
    """Rendered prompt inputs for a Radiance prefix-cache pre-warm request."""

    system_prompt: str
    tools: list[dict[str, Any]] | None = None
    extra_params: dict[str, Any] | None = None
    device_id: str | None = None


def is_warm_status_current(
    coordinator: RadianceCoordinator,
    model_id: str,
    status: WarmCacheStatus | None,
) -> bool:
    """Return True if tracked warm status matches the current server and model load."""
    if status is None or status.warm_gen is None:
        return False
    if not coordinator.is_model_open(model_id):
        return False
    coord_data = coordinator.data
    current_gen = (
        coord_data.boot_generation,
        coordinator.get_model_generation(model_id),
    )
    return status.warm_gen == current_gen


def build_warm_attributes(
    model_id: str,
    prewarm_mode: str,
    status: WarmCacheStatus | None,
    *,
    is_warmed: bool | None = None,
) -> dict[str, Any]:
    """Build shared state attributes describing prefix-cache warm status."""
    attrs: dict[str, Any] = {
        "model": model_id,
        "prewarm_mode": prewarm_mode,
    }
    if is_warmed is not None:
        attrs["cache_warmed"] = is_warmed
    if status is not None:
        if status.last_warmed_at is not None:
            attrs["cache_last_warmed"] = status.last_warmed_at
        if status.prompt_tokens is not None:
            attrs["cache_prompt_tokens"] = status.prompt_tokens
        if status.duration_ms is not None:
            attrs["cache_warm_ms"] = status.duration_ms
        if status.device_id is not None:
            attrs["cache_warm_device_id"] = status.device_id
    return attrs


async def async_render_chat_log_prewarm(
    hass: HomeAssistant,
    llm_context: llm.LLMContext,
    *,
    llm_hass_api: Any,
    prompt: str | None,
    extra_system_prompt: str | None,
    options: Mapping[str, Any],
) -> PrewarmPayload:
    """Render a ChatLog's system prompt and tools for prefix-cache pre-warming."""
    with (
        chat_session.async_get_chat_session(
            hass, context=llm_context.context or Context()
        ) as session,
        conversation.async_get_chat_log(hass, session) as chat_log,
    ):
        try:
            await chat_log.async_provide_llm_data(
                llm_context,
                llm_hass_api,
                prompt,
                extra_system_prompt,
            )
        except conversation.ConverseError as err:
            raise HomeAssistantError(
                f"Failed to render prompt for cache warming: {err}"
            ) from err

        system_prompt = (
            chat_log.content[0].content
            if chat_log.content
            and isinstance(chat_log.content[0], conversation.SystemContent)
            else ""
        )
        tools = (
            [
                format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]
            if chat_log.llm_api and chat_log.llm_api.tools
            else None
        )

    return PrewarmPayload(
        system_prompt=system_prompt,
        tools=tools,
        extra_params=build_thinking_params(options),
        device_id=llm_context.device_id,
    )


def format_tool(
    tool: llm.Tool,
    custom_serializer: Callable[[Any], Any] | None,
) -> dict[str, Any]:
    """Convert a Home Assistant LLM tool to OpenAI/Radiance function schema."""
    tool_spec: dict[str, Any] = {
        "name": tool.name,
        "parameters": probatio.to_openapi(
            tool.parameters,
            custom_serializer=custom_serializer,
            openapi_version="3.1.0",
        ),
    }
    if tool.description:
        tool_spec["description"] = tool.description
    return {"type": "function", "function": tool_spec}


def _redact_data_url(url: str) -> str:
    """Replace base64 data URLs with a compact size placeholder for debug logs."""
    if url.startswith("data:") and "," in url:
        header, payload = url.split(",", 1)
        return f"<{header}, {len(payload)} chars>"
    return url


def _sanitize_messages_for_log(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of chat messages with base64 attachments redacted for logging."""
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            clean_parts: list[Any] = []
            for part in content:
                if not isinstance(part, dict):
                    clean_parts.append(part)
                    continue
                if part.get("type") == "image_url" and isinstance(
                    part.get("image_url"), dict
                ):
                    img_obj = dict(part["image_url"])
                    if isinstance(img_obj.get("url"), str):
                        img_obj["url"] = _redact_data_url(img_obj["url"])
                    clean_parts.append({**part, "image_url": img_obj})
                elif part.get("type") == "file" and isinstance(part.get("file"), dict):
                    file_obj = dict(part["file"])
                    if isinstance(file_obj.get("file_data"), str):
                        file_obj["file_data"] = _redact_data_url(file_obj["file_data"])
                    clean_parts.append({**part, "file": file_obj})
                elif part.get("type") == "input_audio" and isinstance(
                    part.get("input_audio"), dict
                ):
                    audio_obj = dict(part["input_audio"])
                    if isinstance(audio_obj.get("data"), str):
                        fmt = audio_obj.get("format") or "audio"
                        audio_obj["data"] = f"<{fmt}, {len(audio_obj['data'])} chars>"
                    clean_parts.append({**part, "input_audio": audio_obj})
                else:
                    clean_parts.append(part)
            sanitized.append({**msg, "content": clean_parts})
        else:
            sanitized.append(msg)
    return sanitized


def _compute_prefix_hash(
    system_prompt: str,
    tools: list[dict[str, Any]] | None,
) -> str:
    """Return a short stable hash of (system_prompt, tools) for KV-cache comparison."""
    return hashlib.sha256(
        json_dumps({"system": system_prompt, "tools": tools}).encode()
    ).hexdigest()[:12]


@dataclass(slots=True)
class _StreamMetrics:
    """Timing and finish metadata captured while streaming a chat completion."""

    first_token_at: float | None = None
    finish_reason: str | None = None


def _repair_tool_arg_value(value: Any) -> Any:
    """Repair JSON-encoded nested arguments occasionally emitted by local models."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            repaired = json.loads(stripped)
        except json.JSONDecodeError:
            return value
        LOGGER.debug("Repaired stringified JSON tool argument value")
        return repaired
    return value


def _parse_tool_arguments(raw_args: str) -> dict[str, Any]:
    """Parse tool call JSON arguments safely for local LLMs."""
    if not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        LOGGER.warning("Failed to parse tool call JSON arguments: %s", raw_args)
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {
        k: _repair_tool_arg_value(v)
        for k, v in parsed.items()
        if v is not None and v != ""
    }


def encode_attachments(
    attachments: list[conversation.Attachment],
    *,
    allow_documents: bool = True,
) -> list[dict[str, Any]]:
    """Read and base64-encode HA attachments into Radiance chat content parts.

    Must be executed in an executor thread.
    """
    parts: list[dict[str, Any]] = []
    for attachment in attachments:
        mime = attachment.mime_type.partition(";")[0].strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        try:
            raw = attachment.path.read_bytes()
        except OSError as err:
            raise HomeAssistantError(
                f"Failed to read attachment {attachment.path.name}: {err}"
            ) from err

        encoded = base64.b64encode(raw).decode("ascii")
        data_url = f"data:{mime};base64,{encoded}"

        if mime.startswith("image/"):
            parts.append({"type": "image_url", "image_url": {"url": data_url}})
        elif allow_documents and (
            mime == "application/pdf" or mime.startswith("text/")
        ):
            parts.append(
                {
                    "type": "file",
                    "file": {
                        "filename": attachment.path.name,
                        "file_data": data_url,
                    },
                }
            )
        else:
            raise HomeAssistantError(
                f"Unsupported attachment MIME type for Radiance: {attachment.mime_type}"
            )
    return parts


def build_thinking_params(
    options: Mapping[str, Any],
    *,
    default_mode: str = THINKING_MODE_DEFAULT,
) -> dict[str, Any]:
    """Build Radiance-native thinking / reasoning request fields from options."""
    params: dict[str, Any] = {}
    mode = options.get(CONF_THINKING_MODE, default_mode)
    if mode == THINKING_MODE_OFF:
        params["enable_thinking"] = False
        params["reasoning_effort"] = "none"
    elif mode == THINKING_MODE_EFFORT:
        effort = options.get(CONF_REASONING_EFFORT)
        if isinstance(effort, str) and effort.strip():
            params["reasoning_effort"] = effort.strip()

    max_thinking = options.get(CONF_REASONING_MAX_TOKENS)
    if (
        isinstance(max_thinking, (int, float))
        and not isinstance(max_thinking, bool)
        and int(max_thinking) > 0
        and mode != THINKING_MODE_OFF
    ):
        params["reasoning"] = {"max_tokens": int(max_thinking)}
    return params


def _trim_messages(
    messages: list[dict[str, Any]],
    max_history: int,
) -> list[dict[str, Any]]:
    """Trim non-system messages to max_history without cutting the active turn."""
    if max_history <= 0:
        return messages
    sys_end = 0
    while sys_end < len(messages) and messages[sys_end].get("role") == "system":
        sys_end += 1
    system_msgs = messages[:sys_end]
    rest = messages[sys_end:]
    if len(rest) <= max_history:
        return messages

    # Never trim past the start of the active user turn so multi-step or
    # parallel tool calls within the current turn are never orphaned or dropped.
    last_user_idx = next(
        (
            idx
            for idx in range(len(rest) - 1, -1, -1)
            if rest[idx].get("role") == "user"
        ),
        0,
    )
    start_idx = min(len(rest) - max_history, last_user_idx)
    while start_idx < last_user_idx and rest[start_idx].get("role") != "user":
        start_idx += 1
    return system_msgs + rest[start_idx:]


async def _transform_stream(
    stream: AsyncIterable[ChatStreamChunk],
    on_usage: Callable[[ChatUsage], None] | None = None,
    metrics: _StreamMetrics | None = None,
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Transform Radiance SSE chunks into Home Assistant ChatLog delta dicts."""
    sent_role = False
    tool_buffers: dict[int, dict[str, str]] = {}

    async for chunk in stream:
        if chunk.usage is not None and on_usage is not None:
            on_usage(chunk.usage)
        if chunk.finish_reason is not None and metrics is not None:
            metrics.finish_reason = chunk.finish_reason

        delta: conversation.AssistantContentDeltaDict = {}
        if not sent_role:
            sent_role = True
            delta["role"] = "assistant"

        if chunk.reasoning_content:
            delta["thinking_content"] = chunk.reasoning_content
        if chunk.content:
            delta["content"] = chunk.content

        if (
            metrics is not None
            and metrics.first_token_at is None
            and (chunk.content or chunk.reasoning_content or chunk.tool_calls)
        ):
            metrics.first_token_at = time.perf_counter()

        for tc in chunk.tool_calls:
            buf = tool_buffers.setdefault(
                tc.index, {"id": "", "name": "", "arguments": ""}
            )
            if tc.id:
                buf["id"] = tc.id
            if tc.name:
                buf["name"] += tc.name
            if tc.arguments:
                buf["arguments"] += tc.arguments

        if delta:
            yield delta

    if tool_buffers:
        tool_inputs = [
            llm.ToolInput(
                id=buf["id"] or f"call_{idx}",
                tool_name=buf["name"],
                tool_args=_parse_tool_arguments(buf["arguments"]),
            )
            for idx, buf in sorted(tool_buffers.items())
            if buf["name"]
        ]
        if tool_inputs:
            final_delta: conversation.AssistantContentDeltaDict = {
                "tool_calls": tool_inputs
            }
            if not sent_role:
                final_delta["role"] = "assistant"
            yield final_delta


class RadianceBaseLLMEntity(Entity):
    """Base entity for Radiance LLM-backed platforms."""

    _attr_has_entity_name = True
    _attr_name: str | None = None

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
        *,
        model_key: str = CONF_MODEL,
    ) -> None:
        """Initialize the base entity."""
        self.entry = entry
        self.subentry = subentry
        self._model_key = model_key
        self._attr_unique_id = subentry.subentry_id
        model_name = str(
            subentry.data.get(model_key)
            or subentry.data.get(CONF_CHAT_MODEL)
            or subentry.data.get(CONF_IMAGE_MODEL)
            or subentry.data.get(CONF_MODEL)
            or "radiance"
        )
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="Radiance",
            model=model_name,
            sw_version=entry.runtime_data.version.version,
            entry_type=dr.DeviceEntryType.SERVICE,
            via_device_id=entry.runtime_data.server_device_id,
        )

    @property
    def model_id(self) -> str:
        """Return the configured Radiance model ID."""
        return str(
            self.subentry.data.get(self._model_key)
            or self.subentry.data.get(CONF_CHAT_MODEL)
            or self.subentry.data.get(CONF_IMAGE_MODEL)
            or self.subentry.data[CONF_MODEL]
        )

    @property
    def _debug_log_prompts(self) -> bool:
        """Return True if opt-in prompt debug logging is enabled for this subentry."""
        return bool(
            self.subentry.data.get(CONF_DEBUG_LOG_PROMPTS, DEFAULT_DEBUG_LOG_PROMPTS)
        )

    @property
    def _debug_log_tools(self) -> bool:
        """Return True if opt-in tool-schema debug logging is enabled for this subentry."""
        return bool(
            self.subentry.data.get(CONF_DEBUG_LOG_TOOLS, DEFAULT_DEBUG_LOG_TOOLS)
        )

    @property
    def _debug_log_responses(self) -> bool:
        """Return True if opt-in response debug logging is enabled for this subentry."""
        return bool(
            self.subentry.data.get(
                CONF_DEBUG_LOG_RESPONSES, DEFAULT_DEBUG_LOG_RESPONSES
            )
        )

    async def _async_convert_chat_log(
        self,
        chat_log: conversation.ChatLog,
    ) -> list[dict[str, Any]]:
        """Convert HA ChatLog entries into OpenAI/Radiance message dicts."""
        card = self.entry.runtime_data.coordinator.get_model_card(self.model_id)
        allow_docs = (
            True
            if card is None or not card.capabilities.is_known
            else card.capabilities.documents
        )

        messages: list[dict[str, Any]] = []
        for item in chat_log.content:
            if isinstance(item, conversation.SystemContent):
                messages.append({"role": "system", "content": item.content})
            elif isinstance(item, conversation.UserContent):
                if item.attachments:
                    attachment_parts = await self.hass.async_add_executor_job(
                        partial(
                            encode_attachments,
                            item.attachments,
                            allow_documents=allow_docs,
                        )
                    )
                    parts: list[dict[str, Any]] = []
                    if item.content:
                        parts.append({"type": "text", "text": item.content})
                    parts.extend(attachment_parts)
                    messages.append({"role": "user", "content": parts})
                else:
                    messages.append({"role": "user", "content": item.content})
            elif isinstance(item, conversation.AssistantContent):
                msg: dict[str, Any] = {"role": "assistant"}
                if item.content is not None:
                    msg["content"] = item.content
                elif not item.tool_calls:
                    msg["content"] = ""
                if item.thinking_content:
                    msg["reasoning_content"] = item.thinking_content
                if item.tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.tool_name,
                                "arguments": json_dumps(tc.tool_args),
                            },
                        }
                        for tc in item.tool_calls
                    ]
                messages.append(msg)
            elif isinstance(item, conversation.ToolResultContent):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.tool_call_id,
                        "name": item.tool_name,
                        "content": json_dumps(
                            {
                                "data": item.result.data,
                                "error": item.result.error,
                            }
                        ),
                    }
                )
        return messages

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        *,
        structure_name: str | None = None,
        structure: probatio.Schema | None = None,
    ) -> None:
        """Stream a chat completion (with tool-call loop) into chat_log."""
        options = self.subentry.data
        client = self.entry.runtime_data.client
        model = self.model_id

        tools: list[dict[str, Any]] | None = None
        if chat_log.llm_api and chat_log.llm_api.tools:
            tools = [
                format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]

        response_format: dict[str, Any] | None = None
        if structure is not None:
            schema = probatio.to_openapi(
                structure,
                custom_serializer=(
                    chat_log.llm_api.custom_serializer
                    if chat_log.llm_api
                    else llm.selector_serializer
                ),
                openapi_version="3.1.0",
            )
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": structure_name or "response",
                    "schema": schema,
                    "strict": True,
                },
            }

        thinking_params = build_thinking_params(options)
        max_history = int(options.get(CONF_MAX_HISTORY, DEFAULT_MAX_HISTORY))
        send_session_id = bool(
            options.get(CONF_SEND_SESSION_ID, DEFAULT_SEND_SESSION_ID)
        )
        session_id = chat_log.conversation_id if send_session_id else None

        for iteration in range(MAX_TOOL_ITERATIONS):
            messages = await self._async_convert_chat_log(chat_log)
            messages = _trim_messages(messages, max_history)

            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                **thinking_params,
            }
            if tools:
                payload["tools"] = tools
                payload["parallel_tool_calls"] = bool(
                    options.get(CONF_PARALLEL_TOOL_CALLS, DEFAULT_PARALLEL_TOOL_CALLS)
                )
            if response_format is not None:
                payload["response_format"] = response_format
            if (max_tokens := options.get(CONF_MAX_TOKENS)) and int(max_tokens) > 0:
                payload["max_tokens"] = int(max_tokens)
            if (temp := options.get(CONF_TEMPERATURE)) is not None:
                payload["temperature"] = float(temp)
            if (top_p := options.get(CONF_TOP_P)) is not None:
                payload["top_p"] = float(top_p)
            if session_id:
                payload["session_id"] = session_id

            debug_enabled = LOGGER.isEnabledFor(logging.DEBUG)
            if debug_enabled:
                system_prompt = (
                    messages[0]["content"]
                    if messages
                    and messages[0].get("role") == "system"
                    and isinstance(messages[0].get("content"), str)
                    else ""
                )
                prefix_hash = _compute_prefix_hash(system_prompt, tools)
                req_params = {
                    key: value
                    for key, value in payload.items()
                    if key
                    not in (
                        "model",
                        "messages",
                        "tools",
                        "response_format",
                        "session_id",
                    )
                }
                if response_format is not None:
                    req_params["response_format"] = response_format["json_schema"][
                        "name"
                    ]
                LOGGER.debug(
                    "Radiance chat request for %s (model=%s, iter=%d, messages=%d, "
                    "tools=%d, prefix_hash=%s, session_id=%s, params=%s)",
                    self.entity_id,
                    model,
                    iteration + 1,
                    len(messages),
                    len(tools) if tools else 0,
                    prefix_hash,
                    session_id,
                    req_params,
                )
                if self._debug_log_prompts:
                    LOGGER.debug(
                        "Radiance chat messages for %s (model=%s, iter=%d): %s",
                        self.entity_id,
                        model,
                        iteration + 1,
                        json_dumps(_sanitize_messages_for_log(messages)),
                    )
                    if response_format is not None and not self._debug_log_tools:
                        LOGGER.debug(
                            "Radiance chat response_format for %s (model=%s): %s",
                            self.entity_id,
                            model,
                            json_dumps(response_format),
                        )
                if self._debug_log_tools:
                    if tools:
                        LOGGER.debug(
                            "Radiance chat tools for %s (model=%s, count=%d): %s",
                            self.entity_id,
                            model,
                            len(tools),
                            json_dumps(tools),
                        )
                    if response_format is not None:
                        LOGGER.debug(
                            "Radiance chat response_format for %s (model=%s): %s",
                            self.entity_id,
                            model,
                            json_dumps(response_format),
                        )

            last_usage: ChatUsage | None = None
            stream_metrics = _StreamMetrics()
            before_len = len(chat_log.content)
            started = time.perf_counter()

            def _capture_usage(usage: ChatUsage) -> None:
                nonlocal last_usage
                last_usage = usage

            try:
                stream = client.chat_completion_stream(payload, session_id=session_id)
                async for _content in chat_log.async_add_delta_content_stream(
                    self.entity_id,
                    _transform_stream(stream, _capture_usage, stream_metrics),
                ):
                    pass
            except RadianceModelLoadError as err:
                LOGGER.error("Radiance model %s failed to load: %s", model, err)
                raise HomeAssistantError(
                    f"Radiance model '{model}' could not be loaded: {err.message}"
                ) from err
            except RadianceError as err:
                LOGGER.error("Error communicating with Radiance: %s", err)
                raise HomeAssistantError(
                    f"Error talking to Radiance: {err.message}"
                ) from err

            if LOGGER.isEnabledFor(logging.DEBUG):
                duration_ms = round((time.perf_counter() - started) * 1000)
                ttft_ms = (
                    round((stream_metrics.first_token_at - started) * 1000)
                    if stream_metrics.first_token_at is not None
                    else None
                )
                new_items = chat_log.content[before_len:]
                tool_call_names = [
                    tc.tool_name
                    for item in new_items
                    if isinstance(item, conversation.AssistantContent)
                    and item.tool_calls
                    for tc in item.tool_calls
                ]
                LOGGER.debug(
                    "Radiance chat response for %s (model=%s, iter=%d, finish=%s, "
                    "ttft_ms=%s, duration_ms=%d, prompt_tokens=%s, cached_tokens=%s, "
                    "output_tokens=%s, reasoning_tokens=%s, tool_calls=%s)",
                    self.entity_id,
                    model,
                    iteration + 1,
                    stream_metrics.finish_reason,
                    ttft_ms,
                    duration_ms,
                    last_usage.prompt_tokens if last_usage else None,
                    last_usage.cached_tokens if last_usage else None,
                    last_usage.completion_tokens if last_usage else None,
                    last_usage.reasoning_tokens if last_usage else None,
                    tool_call_names,
                )
                if self._debug_log_responses:
                    for item in new_items:
                        if isinstance(item, conversation.AssistantContent):
                            if item.thinking_content:
                                LOGGER.debug(
                                    "Radiance thinking response for %s (model=%s, iter=%d): %s",
                                    self.entity_id,
                                    model,
                                    iteration + 1,
                                    item.thinking_content,
                                )
                            if item.content:
                                LOGGER.debug(
                                    "Radiance assistant response for %s (model=%s, iter=%d): %s",
                                    self.entity_id,
                                    model,
                                    iteration + 1,
                                    item.content,
                                )
                            if item.tool_calls:
                                LOGGER.debug(
                                    "Radiance tool calls for %s (model=%s, iter=%d): %s",
                                    self.entity_id,
                                    model,
                                    iteration + 1,
                                    json_dumps(
                                        [
                                            {
                                                "id": tc.id,
                                                "name": tc.tool_name,
                                                "args": tc.tool_args,
                                            }
                                            for tc in item.tool_calls
                                        ]
                                    ),
                                )
                        elif isinstance(item, conversation.ToolResultContent):
                            LOGGER.debug(
                                "Radiance tool result for %s (tool=%s, id=%s): %s",
                                self.entity_id,
                                item.tool_name,
                                item.tool_call_id,
                                json_dumps(
                                    {
                                        "data": item.result.data,
                                        "error": item.result.error,
                                    }
                                ),
                            )

            if last_usage is not None:
                chat_log.async_trace(
                    {
                        "stats": {
                            "input_tokens": last_usage.prompt_tokens,
                            "cached_tokens": last_usage.cached_tokens,
                            "output_tokens": last_usage.completion_tokens,
                            "reasoning_tokens": last_usage.reasoning_tokens,
                            "total_tokens": last_usage.total_tokens,
                        }
                    }
                )

            if not chat_log.unresponded_tool_results:
                break
        else:
            if chat_log.unresponded_tool_results:
                raise HomeAssistantError(
                    f"Exceeded maximum tool call iterations ({MAX_TOOL_ITERATIONS})"
                )


class RadiancePrewarmEntity(RadianceBaseLLMEntity):
    """Base entity adding opt-in Radiance prefix-cache pre-warming and tracking."""

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
        *,
        model_key: str = CONF_MODEL,
    ) -> None:
        """Initialize shared pre-warm state."""
        super().__init__(entry, subentry, model_key=model_key)
        self._last_warm_key: str | None = None
        self._prewarm_task: asyncio.Task[None] | None = None
        self._prewarm_lock = asyncio.Lock()
        self._unsub_coordinator: Callable[[], None] | None = None

    @property
    def _warm_status(self) -> WarmCacheStatus:
        """Return the shared warm-cache status object for this subentry."""
        return self.entry.runtime_data.warm_status.setdefault(
            self.subentry.subentry_id, WarmCacheStatus()
        )

    @property
    def _prewarm_mode(self) -> str:
        """Return the configured prefix-cache pre-warming policy."""
        return str(self.subentry.data.get(CONF_PREWARM_MODE, DEFAULT_PREWARM_MODE))

    @property
    def is_cache_warmed(self) -> bool:
        """Return True if the prefix cache is warmed for the current server/model load."""
        return is_warm_status_current(
            self.entry.runtime_data.coordinator,
            self.model_id,
            self._warm_status,
        )

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose prefix-cache pre-warming status on the entity."""
        return build_warm_attributes(
            self.model_id,
            self._prewarm_mode,
            self._warm_status,
            is_warmed=self.is_cache_warmed,
        )

    @override
    async def async_added_to_hass(self) -> None:
        """Register entity for cache warming and subscribe to coordinator updates."""
        await super().async_added_to_hass()
        self.entry.runtime_data.warmable_entities[self.entity_id] = self

        coordinator = self.entry.runtime_data.coordinator
        self._unsub_coordinator = coordinator.async_add_listener(
            self._handle_coordinator_update
        )
        if self._prewarm_mode != PREWARM_MODE_OFF:
            self._schedule_prewarm(delay=0.0)

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Clean up coordinator subscription, pending pre-warm task, and registry."""
        if self._unsub_coordinator is not None:
            self._unsub_coordinator()
            self._unsub_coordinator = None
        if self._prewarm_task is not None and not self._prewarm_task.done():
            self._prewarm_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._prewarm_task
        self.entry.runtime_data.warmable_entities.pop(self.entity_id, None)
        await super().async_will_remove_from_hass()

    @callback
    def _handle_coordinator_update(self) -> None:
        """Update cache_warmed state and schedule a pre-warm check on restart/load."""
        self.async_write_ha_state()
        if self._prewarm_mode == PREWARM_MODE_OFF or self.is_cache_warmed:
            return
        self._schedule_prewarm(delay=PREWARM_DEBOUNCE_SECONDS)

    @callback
    def _schedule_prewarm(self, *, delay: float) -> None:
        """Schedule a debounced background pre-warm task."""
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return

        async def _runner() -> None:
            if delay > 0:
                await asyncio.sleep(delay)
            try:
                await self.async_warm_cache(force=False)
            except HomeAssistantError as err:
                LOGGER.debug(
                    "Background pre-warm skipped/failed for %s: %s", self.entity_id, err
                )
            except Exception:
                LOGGER.exception("Unexpected error pre-warming %s", self.entity_id)

        self._prewarm_task = self.entry.async_create_background_task(
            self.hass,
            _runner(),
            f"{DOMAIN}_prewarm_{self.subentry.subentry_id}",
        )

    async def _async_build_prewarm_payload(
        self,
        *,
        device_id: str | None = None,
    ) -> PrewarmPayload | None:
        """Build the system prompt, tools, and extra params to pre-warm.

        Subclasses override this to return their platform-specific prompt inputs,
        or None if the configured model does not support prefix-cache warming.
        """
        raise NotImplementedError

    @staticmethod
    def _warm_digest(
        boot_gen: int,
        model_gen: tuple[int, int],
        model: str,
        payload: PrewarmPayload,
    ) -> str:
        """Return a stable digest for deduplicating identical warm requests."""
        return hashlib.sha256(
            json_dumps(
                {
                    "boot": boot_gen,
                    "model_gen": model_gen,
                    "model": model,
                    "system": payload.system_prompt,
                    "tools": payload.tools,
                    "extra": payload.extra_params,
                }
            ).encode()
        ).hexdigest()

    async def async_warm_cache(
        self,
        *,
        force: bool = False,
        device_id: str | None = None,
    ) -> bool:
        """Pre-warm Radiance's KV prefix cache for this entity.

        Returns True if a warm request was sent, False if skipped (e.g. cold
        model under `when_loaded` policy, unsupported model, or already warmed
        for the current prompt and server/model generation).
        """
        async with self._prewarm_lock:
            coordinator = self.entry.runtime_data.coordinator
            model = self.model_id
            mode = self._prewarm_mode
            was_open = coordinator.is_model_open(model)

            if not force and mode == PREWARM_MODE_WHEN_LOADED and not was_open:
                LOGGER.debug(
                    "Skipping pre-warm for %s (model=%s is not loaded under when_loaded policy)",
                    self.entity_id,
                    model,
                )
                return False

            payload = await self._async_build_prewarm_payload(device_id=device_id)
            if payload is None:
                return False

            coord_data = coordinator.data
            boot_gen = coord_data.boot_generation
            model_gen = coordinator.get_model_generation(model)
            digest = self._warm_digest(boot_gen, model_gen, model, payload)

            if not force and digest == self._last_warm_key:
                LOGGER.debug(
                    "Skipping pre-warm for %s (model=%s already warmed for current prompt/generation)",
                    self.entity_id,
                    model,
                )
                return False

            prefix_hash: str | None = None
            if LOGGER.isEnabledFor(logging.DEBUG):
                prefix_hash = _compute_prefix_hash(payload.system_prompt, payload.tools)
                LOGGER.debug(
                    "Pre-warming Radiance prefix cache for %s (model=%s, prompt_chars=%d, "
                    "tools=%d, prefix_hash=%s, device_id=%s, extra_params=%s)",
                    self.entity_id,
                    model,
                    len(payload.system_prompt),
                    len(payload.tools) if payload.tools else 0,
                    prefix_hash,
                    payload.device_id,
                    payload.extra_params,
                )
                if self._debug_log_prompts:
                    LOGGER.debug(
                        "Radiance pre-warm system prompt for %s (model=%s): %s",
                        self.entity_id,
                        model,
                        payload.system_prompt,
                    )
                if self._debug_log_tools and payload.tools:
                    LOGGER.debug(
                        "Radiance pre-warm tools for %s (model=%s, count=%d): %s",
                        self.entity_id,
                        model,
                        len(payload.tools),
                        json_dumps(payload.tools),
                    )

            started = time.perf_counter()
            try:
                resp = await self.entry.runtime_data.client.warm_cache(
                    model,
                    payload.system_prompt,
                    tools=payload.tools,
                    extra_params=payload.extra_params,
                )
            except RadianceError as err:
                if not was_open and err.status in (400, 404, 501):
                    with contextlib.suppress(Exception):
                        await coordinator.async_refresh()
                    if (
                        await self._async_build_prewarm_payload(device_id=device_id)
                        is None
                    ):
                        return False
                raise HomeAssistantError(
                    f"Failed to pre-warm Radiance prefix cache for '{model}': {err.message}"
                ) from err

            if not was_open:
                # Waking a cold model increments its load generation on Radiance;
                # refresh coordinator state so warm_gen tracks the loaded instance.
                with contextlib.suppress(Exception):
                    await coordinator.async_refresh()
                coord_data = coordinator.data
                boot_gen = coord_data.boot_generation
                model_gen = coordinator.get_model_generation(model)
                digest = self._warm_digest(boot_gen, model_gen, model, payload)

            self._last_warm_key = digest
            status = self._warm_status
            status.warm_gen = (boot_gen, model_gen)
            status.last_warmed_at = dt_util.utcnow().isoformat()
            status.prompt_tokens = resp.usage.prompt_tokens if resp.usage else None
            status.duration_ms = round((time.perf_counter() - started) * 1000)
            status.device_id = payload.device_id
            self.async_write_ha_state()
            self.entry.runtime_data.notify_warm_update(self.subentry.subentry_id)
            LOGGER.debug(
                "Pre-warmed Radiance prefix cache for %s (model=%s, prefix_hash=%s, "
                "duration_ms=%d, prompt_tokens=%s, cached=%s)",
                self.entity_id,
                model,
                prefix_hash,
                status.duration_ms,
                status.prompt_tokens,
                resp.usage.cached_tokens if resp.usage else None,
            )
            return True
