"""Conversation platform for Radiance with streaming and prefix-cache pre-warming."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import time
from typing import TYPE_CHECKING, Any, Literal, override

from homeassistant.components import conversation, intent as intent_comp
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT, MATCH_ALL
from homeassistant.core import callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import (
    chat_session,
    entity_registry as er,
    llm,
)
from homeassistant.helpers.json import json_dumps
from homeassistant.util import dt as dt_util

from . import WarmCacheStatus
from .client import RadianceError
from .const import (
    CONF_PREWARM_MODE,
    DEFAULT_PREWARM_MODE,
    DOMAIN,
    LOGGER,
    PREWARM_MODE_OFF,
    PREWARM_MODE_WHEN_LOADED,
    SUBENTRY_CONVERSATION,
)
from .entity import RadianceBaseLLMEntity, build_thinking_params, format_tool

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

    from . import RadianceConfigEntry

PARALLEL_UPDATES = 0
PREWARM_DEBOUNCE_SECONDS = 2.0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: RadianceConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Radiance conversation entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_CONVERSATION:
            continue
        entity = RadianceConversationEntity(config_entry, subentry)
        async_add_entities([entity], config_subentry_id=subentry.subentry_id)


class RadianceConversationEntity(
    conversation.ConversationEntity,
    conversation.AbstractConversationAgent,
    RadianceBaseLLMEntity,
):
    """Radiance streaming conversation agent with opt-in prefix-cache pre-warming."""

    _attr_supports_streaming = True

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the conversation agent."""
        super().__init__(entry, subentry)
        if self.subentry.data.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )
        self._last_warm_key: str | None = None
        self._last_llm_context: llm.LLMContext | None = None
        self._last_extra_system_prompt: str | None = None
        self._prewarm_task: asyncio.Task[None] | None = None
        self._unsub_coordinator: Any = None

    @property
    def _warm_status(self) -> WarmCacheStatus:
        """Return the shared warm-cache status object for this subentry."""
        return self.entry.runtime_data.warm_status.setdefault(
            self.subentry.subentry_id, WarmCacheStatus()
        )

    @property
    @override
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return all languages."""
        return MATCH_ALL

    @property
    def _prewarm_mode(self) -> str:
        return str(self.subentry.data.get(CONF_PREWARM_MODE, DEFAULT_PREWARM_MODE))

    @property
    def is_cache_warmed(self) -> bool:
        """Return True if the prefix cache is warmed for the current server/model load."""
        status = self._warm_status
        if status.warm_gen is None:
            return False
        coordinator = self.entry.runtime_data.coordinator
        if not coordinator.is_model_open(self.model_id):
            return False
        coord_data = coordinator.data
        current_gen = (
            coord_data.boot_generation,
            coord_data.model_generations.get(self.model_id, (0, 0)),
        )
        return status.warm_gen == current_gen

    @property
    @override
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose prefix-cache pre-warming status on the conversation entity."""
        status = self._warm_status
        attrs: dict[str, Any] = {
            "model": self.model_id,
            "prewarm_mode": self._prewarm_mode,
            "cache_warmed": self.is_cache_warmed,
        }
        if status.last_warmed_at is not None:
            attrs["cache_last_warmed"] = status.last_warmed_at
        if status.prompt_tokens is not None:
            attrs["cache_prompt_tokens"] = status.prompt_tokens
        if status.duration_ms is not None:
            attrs["cache_warm_ms"] = status.duration_ms
        if status.device_id is not None:
            attrs["cache_warm_device_id"] = status.device_id
        return attrs

    @override
    async def async_added_to_hass(self) -> None:
        """Register agent, registry tracking, and optional pre-warm listener."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)
        self.entry.runtime_data.conversation_entities[self.entity_id] = self

        coordinator = self.entry.runtime_data.coordinator
        self._unsub_coordinator = coordinator.async_add_listener(
            self._handle_coordinator_update
        )
        if self._prewarm_mode != PREWARM_MODE_OFF:
            self._schedule_prewarm(delay=0.0)

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Clean up agent registration and pending pre-warm tasks."""
        if self._unsub_coordinator is not None:
            self._unsub_coordinator()
            self._unsub_coordinator = None
        if self._prewarm_task is not None and not self._prewarm_task.done():
            self._prewarm_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._prewarm_task
        self.entry.runtime_data.conversation_entities.pop(self.entity_id, None)
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    @callback
    def _handle_coordinator_update(self) -> None:
        """Update cache_warmed state and schedule a pre-warm check on restart/load."""
        self.async_write_ha_state()
        if self._prewarm_mode == PREWARM_MODE_OFF:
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

    def _find_default_satellite_device_id(self) -> str | None:
        """Return a timer-capable Assist satellite device_id if one exists.

        Voice satellites with timers cause HA's AssistAPI to inject timer tool
        schemas at the start of the prompt (~1,000 tokens). Using a real
        satellite device_id ensures the pre-warmed prefix matches voice turns.
        """
        ent_reg = er.async_get(self.hass)
        for ent in ent_reg.entities.values():
            if (
                ent.domain == "assist_satellite"
                and ent.disabled_by is None
                and ent.device_id is not None
                and intent_comp.async_device_supports_timers(self.hass, ent.device_id)
            ):
                return ent.device_id
        return None

    async def async_warm_cache(
        self,
        *,
        force: bool = False,
        device_id: str | None = None,
    ) -> bool:
        """Pre-warm Radiance's KV prefix cache for this conversation entity.

        Returns True if a warm request was sent, False if skipped (e.g. cold
        model under `when_loaded` policy or already warmed for current prompt
        and server/model generation).
        """
        coordinator = self.entry.runtime_data.coordinator
        model = self.model_id
        mode = self._prewarm_mode

        if (
            not force
            and mode == PREWARM_MODE_WHEN_LOADED
            and not coordinator.is_model_open(model)
        ):
            return False

        # Reuse the last real turn's LLMContext (preserving satellite device_id,
        # timer tools, user permissions, language, and extra_system_prompt) so
        # the pre-warmed prefix matches real Assist requests token-for-token.
        if device_id is not None:
            warm_context = llm.LLMContext(
                platform=DOMAIN,
                context=self._last_llm_context.context
                if self._last_llm_context
                else None,
                language=self._last_llm_context.language
                if self._last_llm_context
                else self.hass.config.language,
                assistant=conversation.DOMAIN,
                device_id=device_id,
                agent_id=self.entity_id,
            )
            extra_prompt = self._last_extra_system_prompt
        elif self._last_llm_context is not None:
            warm_context = self._last_llm_context
            extra_prompt = self._last_extra_system_prompt
        else:
            warm_context = llm.LLMContext(
                platform=DOMAIN,
                context=None,
                language=self.hass.config.language,
                assistant=conversation.DOMAIN,
                device_id=self._find_default_satellite_device_id(),
                agent_id=self.entity_id,
            )
            extra_prompt = None

        # Render the exact system prompt & tools that a real conversation turn uses
        options = self.subentry.data
        with (
            chat_session.async_get_chat_session(self.hass) as session,
            conversation.async_get_chat_log(self.hass, session) as chat_log,
        ):
            try:
                await chat_log.async_provide_llm_data(
                    warm_context,
                    options.get(CONF_LLM_HASS_API),
                    options.get(CONF_PROMPT),
                    extra_prompt,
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

        thinking_params = build_thinking_params(options)
        coord_data = coordinator.data
        boot_gen = coord_data.boot_generation
        model_gen = coord_data.model_generations.get(model, (0, 0))
        digest = hashlib.sha256(
            json_dumps(
                {
                    "boot": boot_gen,
                    "model_gen": model_gen,
                    "model": model,
                    "system": system_prompt,
                    "tools": tools,
                    "thinking": thinking_params,
                }
            ).encode()
        ).hexdigest()

        if not force and digest == self._last_warm_key:
            return False

        started = time.perf_counter()
        try:
            resp = await self.entry.runtime_data.client.warm_cache(
                model,
                system_prompt,
                tools=tools,
                extra_params=thinking_params,
            )
        except RadianceError as err:
            raise HomeAssistantError(
                f"Failed to pre-warm Radiance prefix cache for '{model}': {err.message}"
            ) from err

        self._last_warm_key = digest
        status = self._warm_status
        status.warm_gen = (boot_gen, model_gen)
        status.last_warmed_at = dt_util.utcnow().isoformat()
        status.prompt_tokens = resp.usage.prompt_tokens if resp.usage else None
        status.duration_ms = round((time.perf_counter() - started) * 1000)
        status.device_id = warm_context.device_id
        self.async_write_ha_state()
        self.entry.runtime_data.notify_warm_update(self.subentry.subentry_id)
        LOGGER.debug(
            "Pre-warmed Radiance prefix cache for %s (model=%s, prompt_tokens=%s, cached=%s)",
            self.entity_id,
            model,
            status.prompt_tokens,
            resp.usage.cached_tokens if resp.usage else None,
        )
        return True

    @override
    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process a user conversation turn with streaming."""
        options = self.subentry.data
        llm_context = user_input.as_llm_context(DOMAIN)
        self._last_llm_context = llm_context
        self._last_extra_system_prompt = user_input.extra_system_prompt
        try:
            await chat_log.async_provide_llm_data(
                llm_context,
                options.get(CONF_LLM_HASS_API),
                options.get(CONF_PROMPT),
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        await self._async_handle_chat_log(chat_log)
        return conversation.async_get_result_from_chat_log(user_input, chat_log)
