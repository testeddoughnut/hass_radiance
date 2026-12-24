"""Config flow and subentry flows for the Radiance integration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override
from urllib.parse import urlsplit

from homeassistant.config_entries import (
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import CONF_LLM_HASS_API, CONF_NAME, CONF_PROMPT
from homeassistant.core import callback
from homeassistant.helpers import llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    BooleanSelector,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)
import probatio

from .client import (
    ModelCard,
    RadianceAuthError,
    RadianceClient,
    RadianceConnectionError,
    RadianceError,
    normalize_base_url,
)
from .const import (
    CONF_API_KEY,
    CONF_CHAT_MODEL,
    CONF_ENABLE_FLEET_MONITORING,
    CONF_IMAGE_GUIDANCE,
    CONF_IMAGE_MODEL,
    CONF_IMAGE_SIZE,
    CONF_IMAGE_STEPS,
    CONF_INSTRUCTIONS,
    CONF_LANGUAGE,
    CONF_MAX_HISTORY,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_PARALLEL_TOOL_CALLS,
    CONF_PREWARM_MODE,
    CONF_REASONING_EFFORT,
    CONF_REASONING_MAX_TOKENS,
    CONF_SEND_SESSION_ID,
    CONF_SPLIT_GRANULARITY,
    CONF_STREAMING,
    CONF_STT_DELAY,
    CONF_STT_KEYWORDS,
    CONF_STT_PRESEED_AREAS_FLOORS,
    CONF_STT_PRESEED_EXPOSED_ENTITIES,
    CONF_STT_PRESEED_PERSONS,
    CONF_STT_PROMPT,
    CONF_TEMPERATURE,
    CONF_THINKING_MODE,
    CONF_TOP_P,
    CONF_TTS_SPEED,
    CONF_URL,
    CONF_VERIFY_SSL,
    CONF_VOICE,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_ENABLE_FLEET_MONITORING,
    DEFAULT_EVALUATION_NAME,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAX_HISTORY,
    DEFAULT_PARALLEL_TOOL_CALLS,
    DEFAULT_PREWARM_MODE,
    DEFAULT_SEND_SESSION_ID,
    DEFAULT_SPLIT_GRANULARITY,
    DEFAULT_STT_DELAY,
    DEFAULT_STT_NAME,
    DEFAULT_STT_PRESEED_AREAS_FLOORS,
    DEFAULT_STT_PRESEED_EXPOSED_ENTITIES,
    DEFAULT_STT_PRESEED_PERSONS,
    DEFAULT_STT_STREAMING,
    DEFAULT_TTS_NAME,
    DEFAULT_TTS_SPEED,
    DEFAULT_TTS_STREAMING,
    DEFAULT_URL,
    DEFAULT_VERIFY_SSL,
    DOMAIN,
    LOGGER,
    PREWARM_MODE_ALWAYS,
    PREWARM_MODE_OFF,
    PREWARM_MODE_WHEN_LOADED,
    SPLIT_GRANULARITY_CLAUSE,
    SPLIT_GRANULARITY_NONE,
    SPLIT_GRANULARITY_SENTENCE,
    SUBENTRY_AI_TASK_DATA,
    SUBENTRY_AI_TASK_EVALUATE,
    SUBENTRY_CONVERSATION,
    SUBENTRY_STT,
    SUBENTRY_TTS,
    THINKING_MODE_DEFAULT,
    THINKING_MODE_EFFORT,
    THINKING_MODE_OFF,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from . import RadianceConfigEntry

STEP_USER_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Required(CONF_URL, default=DEFAULT_URL): TextSelector(
            TextSelectorConfig(type=TextSelectorType.URL)
        ),
        probatio.Optional(probatio.Secret(CONF_API_KEY)): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        ),
        probatio.Required(
            CONF_VERIFY_SSL, default=DEFAULT_VERIFY_SSL
        ): BooleanSelector(),
        probatio.Required(
            CONF_ENABLE_FLEET_MONITORING, default=DEFAULT_ENABLE_FLEET_MONITORING
        ): BooleanSelector(),
    }
)

STEP_REAUTH_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Optional(probatio.Secret(CONF_API_KEY)): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        ),
    }
)


def _prewarm_mode_selector() -> SelectSelector:
    """Return the shared prefix-cache pre-warming policy selector."""
    return SelectSelector(
        SelectSelectorConfig(
            options=[
                SelectOptionDict(value=PREWARM_MODE_OFF, label="Off"),
                SelectOptionDict(
                    value=PREWARM_MODE_WHEN_LOADED,
                    label="When model is loaded",
                ),
                SelectOptionDict(
                    value=PREWARM_MODE_ALWAYS,
                    label="Always (wake on restart/startup)",
                ),
            ],
            mode=SelectSelectorMode.DROPDOWN,
        )
    )


def _format_model_label(card: ModelCard) -> str:
    """Format a user-friendly label for a Radiance model card."""
    base = card.display_name
    if card.display_name != card.id:
        base = f"{card.display_name} ({card.id})"
    if not card.capabilities.is_known:
        state = card.state or "cold"
        return f"{base} [{state} - capabilities unknown]"
    if card.state and not card.is_resident:
        return f"{base} [{card.state}]"
    return base


def _matches_kind(card: ModelCard, kind: str) -> bool:
    """Return True if a model card's declared capabilities match the requested kind."""
    caps = card.capabilities
    if kind == "chat":
        return caps.chat
    if kind == "image":
        return caps.image_generation
    if kind == "decision":
        return caps.decision is not None
    if kind == "tts":
        return caps.is_tts
    if kind == "stt":
        return caps.audio_transcription or (
            caps.audio_input
            and not caps.image_generation
            and not caps.audio_generation
            and caps.decision is None
        )
    return False


def _model_select_options(
    models: list[ModelCard],
    kind: str,
) -> list[SelectOptionDict]:
    """Build capability-prioritized model dropdown options with cold-model fallback."""
    matched: list[ModelCard] = []
    unknown: list[ModelCard] = []
    others: list[ModelCard] = []

    for card in models:
        if not card.capabilities.is_known:
            unknown.append(card)
        elif _matches_kind(card, kind):
            matched.append(card)
        else:
            others.append(card)

    if kind == "chat":
        matched.sort(key=lambda c: (not c.capabilities.tools, c.id))
    else:
        matched.sort(key=lambda c: c.id)

    ordered = matched + sorted(unknown, key=lambda c: c.id)
    if not ordered:
        ordered = sorted(others, key=lambda c: c.id)

    return [
        SelectOptionDict(value=card.id, label=_format_model_label(card))
        for card in ordered
    ]


class RadianceConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Radiance."""

    VERSION = 1
    MINOR_VERSION = 1

    async def _async_validate_connection(
        self,
        url: str,
        api_key: str | None,
        verify_ssl: bool,
    ) -> tuple[dict[str, str], str]:
        """Validate Radiance server connectivity and credentials."""
        errors: dict[str, str] = {}
        try:
            normalized = normalize_base_url(url)
        except ValueError:
            return {CONF_URL: "invalid_url"}, url

        session = async_get_clientsession(self.hass, verify_ssl=verify_ssl)
        client = RadianceClient(normalized, session, api_key=api_key)
        try:
            version, _, _ = await client.probe_server(timeout=10.0)
            if version.engine.lower() != "radiance":
                errors["base"] = "not_radiance"
                return errors, normalized
        except RadianceAuthError:
            errors["base"] = "invalid_auth"
        except RadianceConnectionError:
            errors["base"] = "cannot_connect"
        except RadianceError:
            LOGGER.exception("Unexpected Radiance error during validation")
            errors["base"] = "unknown"
        except Exception:
            LOGGER.exception("Unexpected error during Radiance validation")
            errors["base"] = "unknown"

        return errors, normalized

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}
        if user_input is not None:
            api_key = (user_input.get(CONF_API_KEY) or "").strip() or None
            verify_ssl = bool(user_input.get(CONF_VERIFY_SSL, DEFAULT_VERIFY_SSL))
            enable_fleet = bool(
                user_input.get(
                    CONF_ENABLE_FLEET_MONITORING, DEFAULT_ENABLE_FLEET_MONITORING
                )
            )
            errors, normalized_url = await self._async_validate_connection(
                user_input[CONF_URL], api_key, verify_ssl
            )
            if not errors:
                self._async_abort_entries_match({CONF_URL: normalized_url})
                data: dict[str, Any] = {
                    CONF_URL: normalized_url,
                    CONF_VERIFY_SSL: verify_ssl,
                    CONF_ENABLE_FLEET_MONITORING: enable_fleet,
                }
                if api_key:
                    data[CONF_API_KEY] = api_key
                host = urlsplit(normalized_url).netloc or normalized_url
                return self.async_create_entry(
                    title=f"Radiance ({host})",
                    data=data,
                )

        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(
                STEP_USER_DATA_SCHEMA, user_input
            ),
            errors=errors,
        )

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        """Handle reauthentication when credentials become invalid."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Confirm updated API key during reauthentication."""
        reauth_entry = self._get_reauth_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            api_key = (user_input.get(CONF_API_KEY) or "").strip() or None
            verify_ssl = bool(
                reauth_entry.data.get(CONF_VERIFY_SSL, DEFAULT_VERIFY_SSL)
            )
            errors, _ = await self._async_validate_connection(
                reauth_entry.data[CONF_URL], api_key, verify_ssl
            )
            if not errors:
                updated_data = dict(reauth_entry.data)
                if api_key:
                    updated_data[CONF_API_KEY] = api_key
                else:
                    updated_data.pop(CONF_API_KEY, None)
                return self.async_update_reload_and_abort(
                    reauth_entry, data=updated_data
                )

        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=STEP_REAUTH_DATA_SCHEMA,
            errors=errors,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reconfiguring the Radiance hub connection."""
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            api_key = (user_input.get(CONF_API_KEY) or "").strip() or None
            verify_ssl = bool(user_input.get(CONF_VERIFY_SSL, DEFAULT_VERIFY_SSL))
            enable_fleet = bool(
                user_input.get(
                    CONF_ENABLE_FLEET_MONITORING, DEFAULT_ENABLE_FLEET_MONITORING
                )
            )
            errors, normalized_url = await self._async_validate_connection(
                user_input[CONF_URL], api_key, verify_ssl
            )
            if not errors:
                updated_data: dict[str, Any] = {
                    CONF_URL: normalized_url,
                    CONF_VERIFY_SSL: verify_ssl,
                    CONF_ENABLE_FLEET_MONITORING: enable_fleet,
                }
                if api_key:
                    updated_data[CONF_API_KEY] = api_key
                return self.async_update_reload_and_abort(entry, data=updated_data)

        suggested = user_input if user_input is not None else dict(entry.data)
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                STEP_USER_DATA_SCHEMA, suggested
            ),
            errors=errors,
        )

    @classmethod
    @callback
    @override
    def async_get_supported_subentry_types(
        cls, config_entry: RadianceConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by Radiance."""
        return {
            SUBENTRY_CONVERSATION: RadianceConversationSubentryFlow,
            SUBENTRY_AI_TASK_DATA: RadianceAITaskSubentryFlow,
            SUBENTRY_AI_TASK_EVALUATE: RadianceEvaluationSubentryFlow,
            SUBENTRY_TTS: RadianceTTSSubentryFlow,
            SUBENTRY_STT: RadianceSTTSubentryFlow,
        }


class _BaseRadianceSubentryFlow(ConfigSubentryFlow):
    """Shared helper base for Radiance subentry flows."""

    @property
    def _is_new(self) -> bool:
        return self.source == "user"

    @property
    def _radiance_entry(self) -> RadianceConfigEntry:
        entry: RadianceConfigEntry = self._get_entry()
        return entry

    async def _async_get_models(self) -> list[ModelCard]:
        """Fetch live models from Radiance, falling back to cached coordinator data."""
        entry = self._radiance_entry
        try:
            return await entry.runtime_data.client.list_models(timeout=10.0)
        except RadianceError:
            coord_data = entry.runtime_data.coordinator.data
            if coord_data is not None:
                return list(coord_data.models.values())
            raise

    def _current_data(self) -> dict[str, Any]:
        if self._is_new:
            return {}
        return dict(self._get_reconfigure_subentry().data)

    def _finish_subentry(
        self, title: str | None, data: dict[str, Any]
    ) -> SubentryFlowResult:
        if self._is_new:
            assert title is not None
            return self.async_create_entry(title=title, data=data)
        return self.async_update_and_abort(
            self._radiance_entry,
            self._get_reconfigure_subentry(),
            data=data,
        )


class RadianceConversationSubentryFlow(_BaseRadianceSubentryFlow):
    """Subentry flow for Radiance Conversation agents."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a Radiance conversation agent."""
        if self._radiance_entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        try:
            models = await self._async_get_models()
        except RadianceError:
            return self.async_abort(reason="cannot_connect")

        if user_input is not None:
            data = dict(user_input)
            title = data.pop(CONF_NAME, None) if self._is_new else None
            if not data.get(CONF_LLM_HASS_API):
                data.pop(CONF_LLM_HASS_API, None)
            if data.get(CONF_MAX_TOKENS) in (None, 0):
                data.pop(CONF_MAX_TOKENS, None)
            if data.get(CONF_REASONING_MAX_TOKENS) in (None, 0):
                data.pop(CONF_REASONING_MAX_TOKENS, None)
            return self._finish_subentry(title, data)

        current = self._current_data()
        model_opts = _model_select_options(models, "chat")
        hass_apis = [
            SelectOptionDict(label=api.name, value=api.id)
            for api in llm.async_get_apis(self.hass)
        ]

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_CONVERSATION_NAME)] = (
                str
            )

        schema.update(
            {
                probatio.Required(CONF_MODEL): SelectSelector(
                    SelectSelectorConfig(
                        options=model_opts,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Optional(
                    CONF_PROMPT,
                    description={
                        "suggested_value": current.get(
                            CONF_PROMPT, llm.DEFAULT_INSTRUCTIONS_PROMPT
                        )
                    },
                ): TemplateSelector(),
                probatio.Optional(CONF_LLM_HASS_API): SelectSelector(
                    SelectSelectorConfig(
                        options=hass_apis,
                        multiple=True,
                        mode=SelectSelectorMode.LIST,
                    )
                ),
                probatio.Optional(CONF_MAX_TOKENS): NumberSelector(
                    NumberSelectorConfig(
                        min=0, max=65536, step=1, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Optional(
                    CONF_MAX_HISTORY, default=DEFAULT_MAX_HISTORY
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=0, max=200, step=1, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Optional(CONF_TEMPERATURE): NumberSelector(
                    NumberSelectorConfig(
                        min=0.0, max=2.0, step=0.05, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Optional(CONF_TOP_P): NumberSelector(
                    NumberSelectorConfig(
                        min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Required(
                    CONF_THINKING_MODE, default=THINKING_MODE_DEFAULT
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=[
                            SelectOptionDict(
                                value=THINKING_MODE_DEFAULT, label="Model default"
                            ),
                            SelectOptionDict(value=THINKING_MODE_OFF, label="Disabled"),
                            SelectOptionDict(
                                value=THINKING_MODE_EFFORT, label="Reasoning effort"
                            ),
                        ],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Optional(CONF_REASONING_EFFORT): SelectSelector(
                    SelectSelectorConfig(
                        options=["none", "minimal", "low", "medium", "high"],
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Optional(CONF_REASONING_MAX_TOKENS): NumberSelector(
                    NumberSelectorConfig(
                        min=0, max=32768, step=1, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Required(
                    CONF_PARALLEL_TOOL_CALLS, default=DEFAULT_PARALLEL_TOOL_CALLS
                ): BooleanSelector(),
                probatio.Required(
                    CONF_SEND_SESSION_ID, default=DEFAULT_SEND_SESSION_ID
                ): BooleanSelector(),
                probatio.Required(
                    CONF_PREWARM_MODE, default=DEFAULT_PREWARM_MODE
                ): _prewarm_mode_selector(),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema), current
            ),
        )


class RadianceAITaskSubentryFlow(_BaseRadianceSubentryFlow):
    """Subentry flow for Radiance AI Task (data & image generation)."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a Radiance AI Task entity."""
        if self._radiance_entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        try:
            models = await self._async_get_models()
        except RadianceError:
            return self.async_abort(reason="cannot_connect")

        if user_input is not None:
            data = dict(user_input)
            title = data.pop(CONF_NAME, None) if self._is_new else None
            if not data.get(CONF_IMAGE_MODEL):
                data.pop(CONF_IMAGE_MODEL, None)
            if not data.get(CONF_LLM_HASS_API):
                data.pop(CONF_LLM_HASS_API, None)
            if data.get(CONF_MAX_TOKENS) in (None, 0):
                data.pop(CONF_MAX_TOKENS, None)
            if data.get(CONF_IMAGE_STEPS) in (None, 0):
                data.pop(CONF_IMAGE_STEPS, None)
            return self._finish_subentry(title, data)

        current = self._current_data()
        chat_opts = _model_select_options(models, "chat")
        image_opts = _model_select_options(models, "image")
        hass_apis = [
            SelectOptionDict(label=api.name, value=api.id)
            for api in llm.async_get_apis(self.hass)
        ]

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_AI_TASK_NAME)] = str

        schema.update(
            {
                probatio.Required(CONF_CHAT_MODEL): SelectSelector(
                    SelectSelectorConfig(
                        options=chat_opts,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Optional(CONF_IMAGE_MODEL): SelectSelector(
                    SelectSelectorConfig(
                        options=image_opts,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Optional(
                    CONF_IMAGE_SIZE, default=DEFAULT_IMAGE_SIZE
                ): TextSelector(),
                probatio.Optional(CONF_IMAGE_STEPS): NumberSelector(
                    NumberSelectorConfig(
                        min=0, max=150, step=1, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Optional(CONF_IMAGE_GUIDANCE): NumberSelector(
                    NumberSelectorConfig(
                        min=0.0, max=30.0, step=0.5, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Optional(CONF_LLM_HASS_API): SelectSelector(
                    SelectSelectorConfig(
                        options=hass_apis,
                        multiple=True,
                        mode=SelectSelectorMode.LIST,
                    )
                ),
                probatio.Optional(CONF_MAX_TOKENS): NumberSelector(
                    NumberSelectorConfig(
                        min=0, max=65536, step=1, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Optional(CONF_TEMPERATURE): NumberSelector(
                    NumberSelectorConfig(
                        min=0.0, max=2.0, step=0.05, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Required(
                    CONF_THINKING_MODE, default=THINKING_MODE_DEFAULT
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=[
                            SelectOptionDict(
                                value=THINKING_MODE_DEFAULT, label="Model default"
                            ),
                            SelectOptionDict(value=THINKING_MODE_OFF, label="Disabled"),
                            SelectOptionDict(
                                value=THINKING_MODE_EFFORT, label="Reasoning effort"
                            ),
                        ],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Optional(CONF_REASONING_EFFORT): SelectSelector(
                    SelectSelectorConfig(
                        options=["none", "minimal", "low", "medium", "high"],
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Required(
                    CONF_PREWARM_MODE, default=DEFAULT_PREWARM_MODE
                ): _prewarm_mode_selector(),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema), current
            ),
        )


class RadianceEvaluationSubentryFlow(_BaseRadianceSubentryFlow):
    """Subentry flow for Radiance Decision / Evaluation models."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a Radiance decision model evaluation entity."""
        if self._radiance_entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        try:
            models = await self._async_get_models()
        except RadianceError:
            return self.async_abort(reason="cannot_connect")

        if user_input is not None:
            data = dict(user_input)
            title = data.pop(CONF_NAME, None) if self._is_new else None
            return self._finish_subentry(title, data)

        current = self._current_data()
        decision_opts = _model_select_options(models, "decision")

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_EVALUATION_NAME)] = str
        schema[probatio.Required(CONF_MODEL)] = SelectSelector(
            SelectSelectorConfig(
                options=decision_opts,
                custom_value=True,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema), current
            ),
        )


class RadianceTTSSubentryFlow(_BaseRadianceSubentryFlow):
    """Subentry flow for Radiance Text-to-Speech models."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a Radiance TTS entity."""
        if self._radiance_entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        try:
            models = await self._async_get_models()
        except RadianceError:
            return self.async_abort(reason="cannot_connect")

        if user_input is not None:
            data = dict(user_input)
            title = data.pop(CONF_NAME, None) if self._is_new else None
            for opt_key in (CONF_VOICE, CONF_INSTRUCTIONS, CONF_LANGUAGE):
                if isinstance(data.get(opt_key), str) and not data[opt_key].strip():
                    data.pop(opt_key, None)
            return self._finish_subentry(title, data)

        current = self._current_data()
        tts_opts = _model_select_options(models, "tts")

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_TTS_NAME)] = str

        schema.update(
            {
                probatio.Required(CONF_MODEL): SelectSelector(
                    SelectSelectorConfig(
                        options=tts_opts,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Optional(CONF_VOICE): TextSelector(),
                probatio.Optional(CONF_INSTRUCTIONS): TextSelector(
                    TextSelectorConfig(multiline=True)
                ),
                probatio.Required(
                    CONF_STREAMING, default=DEFAULT_TTS_STREAMING
                ): BooleanSelector(),
                probatio.Required(
                    CONF_SPLIT_GRANULARITY, default=DEFAULT_SPLIT_GRANULARITY
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=[
                            SelectOptionDict(
                                value=SPLIT_GRANULARITY_CLAUSE,
                                label="Clause (lowest latency)",
                            ),
                            SelectOptionDict(
                                value=SPLIT_GRANULARITY_SENTENCE, label="Sentence"
                            ),
                            SelectOptionDict(
                                value=SPLIT_GRANULARITY_NONE, label="None (full text)"
                            ),
                        ],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Optional(
                    CONF_TTS_SPEED, default=DEFAULT_TTS_SPEED
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=0.25, max=4.0, step=0.05, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Optional(CONF_LANGUAGE): TextSelector(),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema), current
            ),
        )


class RadianceSTTSubentryFlow(_BaseRadianceSubentryFlow):
    """Subentry flow for Radiance Speech-to-Text (ASR) models."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Configure a Radiance STT entity."""
        if self._radiance_entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        try:
            models = await self._async_get_models()
        except RadianceError:
            return self.async_abort(reason="cannot_connect")

        if user_input is not None:
            data = dict(user_input)
            title = data.pop(CONF_NAME, None) if self._is_new else None
            for opt_key in (CONF_LANGUAGE, CONF_STT_PROMPT, CONF_STT_KEYWORDS):
                if isinstance(data.get(opt_key), str) and not data[opt_key].strip():
                    data.pop(opt_key, None)
            return self._finish_subentry(title, data)

        current = self._current_data()
        stt_opts = _model_select_options(models, "stt")

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_STT_NAME)] = str

        schema.update(
            {
                probatio.Required(CONF_MODEL): SelectSelector(
                    SelectSelectorConfig(
                        options=stt_opts,
                        custom_value=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Required(
                    CONF_STREAMING, default=DEFAULT_STT_STREAMING
                ): BooleanSelector(),
                probatio.Optional(CONF_LANGUAGE): TextSelector(),
                probatio.Optional(CONF_STT_PROMPT): TextSelector(
                    TextSelectorConfig(multiline=True)
                ),
                probatio.Optional(CONF_STT_KEYWORDS): TextSelector(),
                probatio.Required(
                    CONF_STT_PRESEED_EXPOSED_ENTITIES,
                    default=DEFAULT_STT_PRESEED_EXPOSED_ENTITIES,
                ): BooleanSelector(),
                probatio.Required(
                    CONF_STT_PRESEED_AREAS_FLOORS,
                    default=DEFAULT_STT_PRESEED_AREAS_FLOORS,
                ): BooleanSelector(),
                probatio.Required(
                    CONF_STT_PRESEED_PERSONS,
                    default=DEFAULT_STT_PRESEED_PERSONS,
                ): BooleanSelector(),
                probatio.Required(
                    CONF_STT_DELAY, default=DEFAULT_STT_DELAY
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=["minimal", "low", "medium", "high", "xhigh"],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                probatio.Required(
                    CONF_PREWARM_MODE, default=DEFAULT_PREWARM_MODE
                ): _prewarm_mode_selector(),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema), current
            ),
        )
