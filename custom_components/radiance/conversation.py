"""Conversation platform for Radiance with streaming and prefix-cache pre-warming."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, override

from homeassistant.components import conversation, intent as intent_comp
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT, MATCH_ALL
from homeassistant.helpers import entity_registry as er, llm

from .const import (
    CONF_CONTINUE_CONVERSATION,
    DEFAULT_CONTINUE_CONVERSATION,
    DOMAIN,
    LOGGER,
    SUBENTRY_CONVERSATION,
)
from .entity import (
    PrewarmPayload,
    RadiancePrewarmEntity,
    async_render_chat_log_prewarm,
)

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

    from . import RadianceConfigEntry

PARALLEL_UPDATES = 0
_MAX_TRACKED_CHAT_LOGS = 256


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
    RadiancePrewarmEntity,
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
        self._last_llm_context: llm.LLMContext | None = None
        self._last_extra_system_prompt: str | None = None
        # WORKAROUND (HA Core ChatLog prompt caching):
        # HA Core's ChatLog.async_provide_llm_data() caches SystemContent across
        # turns in an active ChatSession keyed by (agent_id, user_id, device_id,
        # api_ids) without user_llm_prompt. Reconfiguring a conversation subentry
        # reloads this entity without clearing HA's in-memory ChatLogs, so active
        # sessions (Assist UI / voice satellites within the 5-minute timeout)
        # otherwise keep sending the old instructions until a new session starts
        # or HA restarts. Track conversation_id -> last applied raw CONF_PROMPT
        # on this entity instance so we invalidate once after a reload or prompt
        # edit while keeping steady-state turns static for KV caching. Remove
        # once HA Core invalidates ChatLog on prompt changes (guarded by
        # test_upstream_chat_log_prompt_cache_canary).
        self._applied_prompts: dict[str, str | None] = {}

    @property
    @override
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return all languages."""
        return MATCH_ALL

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

    @override
    async def _async_build_prewarm_payload(
        self,
        *,
        device_id: str | None = None,
    ) -> PrewarmPayload:
        """Render the exact system prompt and tools used by a conversation turn."""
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

        options = self.subentry.data
        return await async_render_chat_log_prewarm(
            self.hass,
            warm_context,
            llm_hass_api=options.get(CONF_LLM_HASS_API),
            prompt=options.get(CONF_PROMPT),
            extra_system_prompt=extra_prompt,
            options=options,
        )

    @override
    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process a user conversation turn with streaming."""
        options = self.subentry.data
        prompt: str | None = options.get(CONF_PROMPT)
        llm_context = user_input.as_llm_context(DOMAIN)
        self._last_llm_context = llm_context
        self._last_extra_system_prompt = user_input.extra_system_prompt

        # WORKAROUND (HA Core ChatLog prompt caching): invalidate HA's cached
        # system prompt once when an active ChatLog predates this reloaded
        # entity instance or its configured prompt changed. Clearing both
        # llm_api and _llm_api_key covers current HA Core (#188523) as well as
        # no-LLM-API prompt caching (home-assistant/core#196830).
        conv_id = chat_log.conversation_id
        prompt_stale = (
            conv_id not in self._applied_prompts
            or self._applied_prompts[conv_id] != prompt
        )
        if prompt_stale and (
            chat_log.llm_api is not None
            or getattr(chat_log, "_llm_api_key", None) is not None
        ):
            LOGGER.debug(
                "Invalidating cached ChatLog system prompt for %s (conversation_id=%s)",
                self.entity_id,
                conv_id,
            )
            chat_log.llm_api = None
            if hasattr(chat_log, "_llm_api_key"):
                chat_log._llm_api_key = None

        try:
            await chat_log.async_provide_llm_data(
                llm_context,
                options.get(CONF_LLM_HASS_API),
                prompt,
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        self._applied_prompts.pop(conv_id, None)
        self._applied_prompts[conv_id] = prompt
        if len(self._applied_prompts) > _MAX_TRACKED_CHAT_LOGS:
            self._applied_prompts.pop(next(iter(self._applied_prompts)))

        await self._async_handle_chat_log(chat_log)
        result = conversation.async_get_result_from_chat_log(user_input, chat_log)
        if not bool(
            options.get(CONF_CONTINUE_CONVERSATION, DEFAULT_CONTINUE_CONVERSATION)
        ):
            if result.continue_conversation:
                LOGGER.debug(
                    "Suppressing follow-up listening for %s (continue_conversation disabled)",
                    self.entity_id,
                )
            result.continue_conversation = False
        return result
