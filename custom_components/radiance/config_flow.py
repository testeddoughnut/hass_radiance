"""Config flow and subentry flows for the Radiance integration."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, override
from urllib.parse import urlsplit

from homeassistant import data_entry_flow
from homeassistant.config_entries import (
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_EXCLUDE,
    CONF_LLM_HASS_API,
    CONF_NAME,
    CONF_PROMPT,
    TargetKey,
)
from homeassistant.core import callback
from homeassistant.data_entry_flow import SectionConfig, section
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
    floor_registry as fr,
    label_registry as lr,
    llm,
)
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.field_visibility import ConditionOperator
from homeassistant.helpers.selector import (
    BooleanSelector,
    LanguageSelector,
    LanguageSelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TargetSelector,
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
    parse_size,
)
from .const import (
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
    CONF_MAX_HISTORY,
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
    CONF_TOP_P,
    CONF_URL,
    CONF_VOICE,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONTINUE_CONVERSATION,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_DEBUG_LOG_PROMPTS,
    DEFAULT_DEBUG_LOG_RESPONSES,
    DEFAULT_DEBUG_LOG_TOOLS,
    DEFAULT_ENABLE_FLEET_MONITORING,
    DEFAULT_EVALUATION_NAME,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAX_HISTORY,
    DEFAULT_PARALLEL_TOOL_CALLS,
    DEFAULT_PREWARM_MODE,
    DEFAULT_SEND_SESSION_ID,
    DEFAULT_SKIP_SSL_VALIDATION,
    DEFAULT_SPLIT_GRANULARITY,
    DEFAULT_STT_CHAT_PROMPT,
    DEFAULT_STT_DELAY,
    DEFAULT_STT_LANGUAGE_MODE,
    DEFAULT_STT_MODE,
    DEFAULT_STT_NAME,
    DEFAULT_TTS_NAME,
    DEFAULT_TTS_STREAMING,
    DEFAULT_URL,
    DOMAIN,
    IMAGE_SIZE_PRESETS,
    LOGGER,
    PREWARM_MODE_ALWAYS,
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
    SPLIT_GRANULARITY_NONE,
    SPLIT_GRANULARITY_SENTENCE,
    STT_DELAY_OPTIONS,
    STT_LANGUAGE_MODE_AUTO,
    STT_LANGUAGE_MODE_CUSTOM,
    STT_LANGUAGE_MODE_PIPELINE,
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

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from . import RadianceConfigEntry

_SERVER_SECTION_MAP: dict[str, tuple[str, ...]] = {
    SECTION_ADVANCED_SETTINGS: (
        CONF_SKIP_SSL_VALIDATION,
        CONF_ENABLE_FLEET_MONITORING,
    ),
}

_CONVERSATION_SECTION_MAP: dict[str, tuple[str, ...]] = {
    SECTION_MODEL_SETTINGS: (
        CONF_TEMPERATURE,
        CONF_TOP_P,
        CONF_MAX_TOKENS,
        CONF_MAX_HISTORY,
    ),
    SECTION_REASONING_SETTINGS: (
        CONF_THINKING_MODE,
        CONF_REASONING_EFFORT,
        CONF_REASONING_MAX_TOKENS,
    ),
    SECTION_ADVANCED_SETTINGS: (
        CONF_PARALLEL_TOOL_CALLS,
        CONF_SEND_SESSION_ID,
        CONF_CONTINUE_CONVERSATION,
        CONF_PREWARM_MODE,
    ),
    SECTION_DEBUG_LOGGING: (
        CONF_DEBUG_LOG_PROMPTS,
        CONF_DEBUG_LOG_TOOLS,
        CONF_DEBUG_LOG_RESPONSES,
    ),
}

_EVALUATION_SECTION_MAP: dict[str, tuple[str, ...]] = {
    SECTION_DEBUG_LOGGING: (
        CONF_DEBUG_LOG_PROMPTS,
        CONF_DEBUG_LOG_RESPONSES,
    ),
}

_TTS_SECTION_MAP: dict[str, tuple[str, ...]] = {
    SECTION_SPEECH_SETTINGS: (
        CONF_STREAMING,
        CONF_SPLIT_GRANULARITY,
        CONF_LANGUAGE,
    ),
    SECTION_DEBUG_LOGGING: (CONF_DEBUG_LOG_PROMPTS,),
}

_STT_SECTION_MAP: dict[str, tuple[str, ...]] = {
    SECTION_MODEL_SETTINGS: (
        CONF_TEMPERATURE,
        CONF_TOP_P,
        CONF_MAX_TOKENS,
    ),
    SECTION_REASONING_SETTINGS: (
        CONF_THINKING_MODE,
        CONF_REASONING_EFFORT,
        CONF_REASONING_MAX_TOKENS,
    ),
    SECTION_ADVANCED_SETTINGS: (CONF_PREWARM_MODE,),
    SECTION_DEBUG_LOGGING: (
        CONF_DEBUG_LOG_PROMPTS,
        CONF_DEBUG_LOG_RESPONSES,
    ),
}

_TARGET_KEYS: tuple[str, ...] = (
    TargetKey.FLOOR_ID,
    TargetKey.AREA_ID,
    TargetKey.DEVICE_ID,
    TargetKey.ENTITY_ID,
    TargetKey.LABEL_ID,
)

STEP_USER_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Required(CONF_URL, default=DEFAULT_URL): TextSelector(
            TextSelectorConfig(type=TextSelectorType.URL)
        ),
        probatio.Optional(probatio.Secret(CONF_API_KEY)): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        ),
        probatio.Required(SECTION_ADVANCED_SETTINGS): section(
            probatio.Schema(
                {
                    probatio.Required(
                        CONF_SKIP_SSL_VALIDATION,
                        default=DEFAULT_SKIP_SSL_VALIDATION,
                    ): BooleanSelector(),
                    probatio.Required(
                        CONF_ENABLE_FLEET_MONITORING,
                        default=DEFAULT_ENABLE_FLEET_MONITORING,
                    ): BooleanSelector(),
                }
            ),
            options=SectionConfig(collapsed=True),
        ),
    }
)


def _build_reconfigure_schema(*, has_api_key: bool) -> probatio.Schema:
    """Build the server reconfigure schema, offering API-key removal if stored."""
    fields: dict[Any, Any] = {
        probatio.Required(CONF_URL, default=DEFAULT_URL): TextSelector(
            TextSelectorConfig(type=TextSelectorType.URL)
        ),
        probatio.Optional(probatio.Secret(CONF_API_KEY)): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        ),
    }
    if has_api_key:
        fields[probatio.Optional(CONF_CLEAR_API_KEY, default=False)] = BooleanSelector()
    fields[probatio.Required(SECTION_ADVANCED_SETTINGS)] = section(
        probatio.Schema(
            {
                probatio.Required(
                    CONF_SKIP_SSL_VALIDATION,
                    default=DEFAULT_SKIP_SSL_VALIDATION,
                ): BooleanSelector(),
                probatio.Required(
                    CONF_ENABLE_FLEET_MONITORING,
                    default=DEFAULT_ENABLE_FLEET_MONITORING,
                ): BooleanSelector(),
            }
        ),
        options=SectionConfig(collapsed=True),
    )
    return probatio.Schema(fields)


STEP_REAUTH_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Optional(probatio.Secret(CONF_API_KEY)): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        ),
    }
)


def _nest_section_data(
    flat_data: Mapping[str, Any],
    section_map: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    """Reshape flat entry/subentry data into section-nested suggested values."""
    nested_keys = {key for fields in section_map.values() for key in fields}
    result: dict[str, Any] = {
        key: value for key, value in flat_data.items() if key not in nested_keys
    }
    for section_key, field_keys in section_map.items():
        section_values = {key: flat_data[key] for key in field_keys if key in flat_data}
        if section_values:
            result[section_key] = section_values
    return result


def _flatten_section_data(
    user_input: Mapping[str, Any],
    section_keys: Iterable[str],
) -> dict[str, Any]:
    """Flatten section-nested form submission back to flat storage keys."""
    section_set = set(section_keys)
    result: dict[str, Any] = {}
    for key, value in user_input.items():
        if key in section_set and isinstance(value, Mapping):
            result.update(value)
        else:
            result[key] = value
    return result


def _build_debug_logging_section(
    *,
    include_tools: bool = False,
    include_responses: bool = True,
) -> section:
    """Build the collapsed per-subentry debug logging options section."""
    fields: dict[Any, Any] = {
        probatio.Required(
            CONF_DEBUG_LOG_PROMPTS,
            default=DEFAULT_DEBUG_LOG_PROMPTS,
        ): BooleanSelector(),
    }
    if include_tools:
        fields[
            probatio.Required(
                CONF_DEBUG_LOG_TOOLS,
                default=DEFAULT_DEBUG_LOG_TOOLS,
            )
        ] = BooleanSelector()
    if include_responses:
        fields[
            probatio.Required(
                CONF_DEBUG_LOG_RESPONSES,
                default=DEFAULT_DEBUG_LOG_RESPONSES,
            )
        ] = BooleanSelector()
    return section(probatio.Schema(fields), options=SectionConfig(collapsed=True))


def _prewarm_mode_selector() -> SelectSelector:
    """Return the shared prefix-cache pre-warming policy selector."""
    return SelectSelector(
        SelectSelectorConfig(
            options=[
                PREWARM_MODE_OFF,
                PREWARM_MODE_WHEN_LOADED,
                PREWARM_MODE_ALWAYS,
            ],
            mode=SelectSelectorMode.DROPDOWN,
            translation_key="prewarm_mode",
        )
    )


def _thinking_mode_selector() -> SelectSelector:
    """Return the shared thinking / reasoning mode selector."""
    return SelectSelector(
        SelectSelectorConfig(
            options=[
                THINKING_MODE_DEFAULT,
                THINKING_MODE_OFF,
                THINKING_MODE_EFFORT,
            ],
            mode=SelectSelectorMode.DROPDOWN,
            translation_key="thinking_mode",
        )
    )


def _reasoning_effort_selector(efforts: list[str] | None = None) -> SelectSelector:
    """Return the reasoning effort selector, using model-reported levels if known."""
    options = efforts if efforts else list(REASONING_EFFORT_OPTIONS)
    return SelectSelector(
        SelectSelectorConfig(
            options=options,
            custom_value=True,
            mode=SelectSelectorMode.DROPDOWN,
            translation_key="reasoning_effort",
        )
    )


def _find_model_card(
    models: list[ModelCard],
    selected_model: str | None,
) -> ModelCard | None:
    """Return the ModelCard for selected_model, falling back to base for base:lora."""
    if not isinstance(selected_model, str) or not selected_model:
        return None
    card = next((c for c in models if c.id == selected_model), None)
    if card is not None:
        return card
    if ":" in selected_model:
        base = selected_model.partition(":")[0]
        if base:
            return next((c for c in models if c.id == base), None)
    return None


def _discover_reasoning_efforts(
    models: list[ModelCard],
    selected_model: str | None,
) -> list[str] | None:
    """Return model-reported reasoning_efforts for selected_model or known chat models."""
    card = _find_model_card(models, selected_model)
    if card is not None and card.capabilities.reasoning_efforts:
        return card.capabilities.reasoning_efforts

    combined: list[str] = []
    seen: set[str] = set()
    for card in models:
        if not card.capabilities.chat or not card.capabilities.reasoning_efforts:
            continue
        for effort in card.capabilities.reasoning_efforts:
            if effort not in seen:
                seen.add(effort)
                combined.append(effort)
    return combined or None


def _stt_mode_selector() -> SelectSelector:
    """Return the STT transcription mode selector."""
    return SelectSelector(
        SelectSelectorConfig(
            options=[
                STT_MODE_REALTIME,
                STT_MODE_BATCH,
                STT_MODE_CHAT,
            ],
            mode=SelectSelectorMode.DROPDOWN,
            translation_key="stt_mode",
        )
    )


def _default_stt_mode(card: ModelCard | None) -> str:
    """Return the default STT transcription mode for a model card."""
    if card is None or not card.capabilities.is_known:
        return DEFAULT_STT_MODE
    caps = card.capabilities
    if (
        caps.audio_input
        and caps.chat
        and not caps.audio_transcription
        and (
            caps.tools
            or caps.image_input
            or caps.reasoning
            or "audio_transcription" in caps.raw
        )
    ):
        return STT_MODE_CHAT
    if (
        caps.audio_transcription
        and "audio_realtime" in caps.raw
        and not caps.audio_realtime
    ):
        return STT_MODE_BATCH
    return STT_MODE_REALTIME


def _split_granularity_selector() -> SelectSelector:
    """Return the TTS text split granularity selector."""
    return SelectSelector(
        SelectSelectorConfig(
            options=[
                SPLIT_GRANULARITY_CLAUSE,
                SPLIT_GRANULARITY_SENTENCE,
                SPLIT_GRANULARITY_NONE,
            ],
            mode=SelectSelectorMode.DROPDOWN,
            translation_key="split_granularity",
        )
    )


def _stt_delay_selector() -> SelectSelector:
    """Return the STT realtime settle delay selector."""
    return SelectSelector(
        SelectSelectorConfig(
            options=list(STT_DELAY_OPTIONS),
            mode=SelectSelectorMode.DROPDOWN,
            translation_key="stt_delay",
        )
    )


def _stt_language_mode_selector() -> SelectSelector:
    """Return the STT language resolution mode selector."""
    return SelectSelector(
        SelectSelectorConfig(
            options=[
                STT_LANGUAGE_MODE_AUTO,
                STT_LANGUAGE_MODE_PIPELINE,
                STT_LANGUAGE_MODE_CUSTOM,
            ],
            mode=SelectSelectorMode.DROPDOWN,
            translation_key="stt_language_mode",
        )
    )


def _stt_language_selector(
    models: list[ModelCard],
    selected_model: str | None,
) -> LanguageSelector:
    """Return a LanguageSelector, narrowed to model-reported languages if known."""
    card = _find_model_card(models, selected_model)
    if card is not None and card.capabilities.audio_transcription_languages:
        return LanguageSelector(
            LanguageSelectorConfig(
                languages=sorted(card.capabilities.audio_transcription_languages)
            )
        )
    return LanguageSelector()


def _clean_target_dict(
    raw: Any,
    valid_ids: Mapping[str, set[str]] | None = None,
    *,
    allow_exclude: bool = True,
) -> dict[str, Any]:
    """Normalize a TargetSelector dict, stripping empty keys and optional stale IDs."""
    if not isinstance(raw, Mapping):
        return {}

    cleaned: dict[str, Any] = {}
    for key in _TARGET_KEYS:
        val = raw.get(key)
        raw_items: list[str]
        if isinstance(val, str):
            raw_items = [val]
        elif isinstance(val, list):
            raw_items = [item for item in val if isinstance(item, str)]
        else:
            raw_items = []

        seen: set[str] = set()
        items: list[str] = []
        allowed = valid_ids.get(key) if valid_ids is not None else None
        for item in raw_items:
            stripped = item.strip()
            if not stripped or stripped in seen:
                continue
            if allowed is not None and stripped not in allowed:
                continue
            seen.add(stripped)
            items.append(stripped)
        if items:
            cleaned[key] = items

    if allow_exclude and isinstance(raw.get(CONF_EXCLUDE), Mapping):
        cleaned_exclude = _clean_target_dict(
            raw[CONF_EXCLUDE], valid_ids, allow_exclude=False
        )
        if cleaned_exclude:
            cleaned[CONF_EXCLUDE] = cleaned_exclude

    return cleaned


def _valid_target_id_sets(hass: HomeAssistant) -> dict[str, set[str]]:
    """Return currently valid IDs per TargetKey for pruning stale target selections."""
    return {
        TargetKey.FLOOR_ID: {
            f.floor_id for f in fr.async_get(hass).async_list_floors()
        },
        TargetKey.AREA_ID: {a.id for a in ar.async_get(hass).async_list_areas()},
        TargetKey.DEVICE_ID: {d.id for d in dr.async_get(hass).devices},
        TargetKey.ENTITY_ID: (
            {s.entity_id for s in hass.states.async_all()}
            | set(er.async_get(hass).entities.keys())
        ),
        TargetKey.LABEL_ID: {
            lbl.label_id for lbl in lr.async_get(hass).async_list_labels()
        },
    }


def _default_person_entity_ids(hass: HomeAssistant) -> list[str]:
    """Return sorted person entity IDs for default STT keyword preseeding."""
    return sorted(state.entity_id for state in hass.states.async_all("person"))


def _image_size_selector() -> SelectSelector:
    """Return the AI Task image size preset selector with custom WIDTHxHEIGHT input."""
    return SelectSelector(
        SelectSelectorConfig(
            options=list(IMAGE_SIZE_PRESETS),
            custom_value=True,
            mode=SelectSelectorMode.DROPDOWN,
            translation_key="image_size",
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
        if caps.audio_transcription:
            return True
        return (
            caps.audio_input
            and not caps.image_generation
            and not caps.audio_generation
            and not caps.embedding
            and not caps.rerank
            and not caps.classify
            and caps.decision is None
            and (caps.chat or caps.grammar)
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
    """Handle a config flow for connecting to a Radiance server."""

    VERSION = 1
    MINOR_VERSION = 1

    async def _async_validate_connection(
        self,
        url: str,
        api_key: str | None,
        skip_ssl_validation: bool,
    ) -> tuple[dict[str, str], str]:
        """Validate Radiance server connectivity and credentials."""
        errors: dict[str, str] = {}
        try:
            normalized = normalize_base_url(url)
        except ValueError:
            return {CONF_URL: "invalid_url"}, url

        session = async_get_clientsession(self.hass, verify_ssl=not skip_ssl_validation)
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
            flat = _flatten_section_data(user_input, _SERVER_SECTION_MAP)
            api_key = (flat.get(CONF_API_KEY) or "").strip() or None
            skip_ssl_validation = bool(
                flat.get(CONF_SKIP_SSL_VALIDATION, DEFAULT_SKIP_SSL_VALIDATION)
            )
            enable_fleet = bool(
                flat.get(CONF_ENABLE_FLEET_MONITORING, DEFAULT_ENABLE_FLEET_MONITORING)
            )
            errors, normalized_url = await self._async_validate_connection(
                flat[CONF_URL], api_key, skip_ssl_validation
            )
            if not errors:
                self._async_abort_entries_match({CONF_URL: normalized_url})
                data: dict[str, Any] = {
                    CONF_URL: normalized_url,
                    CONF_SKIP_SSL_VALIDATION: skip_ssl_validation,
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
            skip_ssl_validation = bool(
                reauth_entry.data.get(
                    CONF_SKIP_SSL_VALIDATION, DEFAULT_SKIP_SSL_VALIDATION
                )
            )
            errors, _ = await self._async_validate_connection(
                reauth_entry.data[CONF_URL], api_key, skip_ssl_validation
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
        """Handle reconfiguring the Radiance server connection."""
        entry = self._get_reconfigure_entry()
        has_stored_key = bool(entry.data.get(CONF_API_KEY))
        errors: dict[str, str] = {}
        if user_input is not None:
            flat = _flatten_section_data(user_input, _SERVER_SECTION_MAP)
            submitted_api_key = (flat.get(CONF_API_KEY) or "").strip() or None
            clear_api_key = bool(flat.get(CONF_CLEAR_API_KEY, False))
            if submitted_api_key is not None:
                api_key: str | None = submitted_api_key
            elif clear_api_key:
                api_key = None
            else:
                api_key = entry.data.get(CONF_API_KEY)
            skip_ssl_validation = bool(
                flat.get(CONF_SKIP_SSL_VALIDATION, DEFAULT_SKIP_SSL_VALIDATION)
            )
            enable_fleet = bool(
                flat.get(CONF_ENABLE_FLEET_MONITORING, DEFAULT_ENABLE_FLEET_MONITORING)
            )
            errors, normalized_url = await self._async_validate_connection(
                flat[CONF_URL], api_key, skip_ssl_validation
            )
            if not errors:
                for existing in self._async_current_entries():
                    if (
                        existing.entry_id != entry.entry_id
                        and existing.data.get(CONF_URL) == normalized_url
                    ):
                        return self.async_abort(reason="already_configured")
                updated_data: dict[str, Any] = {
                    CONF_URL: normalized_url,
                    CONF_SKIP_SSL_VALIDATION: skip_ssl_validation,
                    CONF_ENABLE_FLEET_MONITORING: enable_fleet,
                }
                if api_key:
                    updated_data[CONF_API_KEY] = api_key

                old_url = str(entry.data.get(CONF_URL, ""))
                old_host = urlsplit(old_url).netloc or old_url
                new_host = urlsplit(normalized_url).netloc or normalized_url
                new_title = (
                    f"Radiance ({new_host})"
                    if entry.title == f"Radiance ({old_host})"
                    else entry.title
                )
                return self.async_update_reload_and_abort(
                    entry, title=new_title, data=updated_data
                )

        if user_input is not None:
            suggested = {k: v for k, v in user_input.items() if k != CONF_API_KEY}
        else:
            suggested = _nest_section_data(
                {k: v for k, v in entry.data.items() if k != CONF_API_KEY},
                _SERVER_SECTION_MAP,
            )
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                _build_reconfigure_schema(has_api_key=has_stored_key), suggested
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


class _BaseLLMSubentryFlow(_BaseRadianceSubentryFlow):
    """Shared LLM schema builders and cleanup for Conversation, AI Task, and STT flows."""

    def _get_llm_api_options(self) -> list[SelectOptionDict]:
        """Return registered LLM APIs, tagging admin-only providers."""
        return [
            SelectOptionDict(
                label=f"{api.name} (Admin)" if api.requires_admin else api.name,
                value=api.id,
            )
            for api in llm.async_get_apis(self.hass)
        ]

    def _filter_valid_llm_apis(self, selected: Any) -> list[str]:
        """Filter saved LLM API IDs against currently registered providers."""
        if not selected:
            return []
        raw = [selected] if isinstance(selected, str) else list(selected)
        valid_ids = {api.id for api in llm.async_get_apis(self.hass)}
        return [api_id for api_id in raw if api_id in valid_ids]

    def _llm_api_selector(self) -> SelectSelector:
        """Return compact multi-select dropdown for LLM tool providers."""
        return SelectSelector(
            SelectSelectorConfig(
                options=self._get_llm_api_options(),
                multiple=True,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )

    @staticmethod
    def _build_model_settings_section(*, include_max_history: bool) -> section:
        """Build the collapsed sampling and token limit settings section."""
        fields: dict[Any, Any] = {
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
            probatio.Optional(CONF_MAX_TOKENS): NumberSelector(
                NumberSelectorConfig(
                    min=0, max=65536, step=1, mode=NumberSelectorMode.BOX
                )
            ),
        }
        if include_max_history:
            fields[probatio.Optional(CONF_MAX_HISTORY, default=DEFAULT_MAX_HISTORY)] = (
                NumberSelector(
                    NumberSelectorConfig(
                        min=0, max=200, step=1, mode=NumberSelectorMode.BOX
                    )
                )
            )
        return section(probatio.Schema(fields), options=SectionConfig(collapsed=True))

    @staticmethod
    def _build_reasoning_settings_section(
        reasoning_efforts: list[str] | None = None,
        *,
        default_thinking_mode: str = THINKING_MODE_DEFAULT,
    ) -> section:
        """Build the collapsed thinking and reasoning settings section."""
        return section(
            probatio.Schema(
                {
                    probatio.Required(
                        CONF_THINKING_MODE, default=default_thinking_mode
                    ): _thinking_mode_selector(),
                    data_entry_flow.Optional(
                        CONF_REASONING_EFFORT,
                        visible={
                            "field": CONF_THINKING_MODE,
                            "value": THINKING_MODE_EFFORT,
                        },
                    ): _reasoning_effort_selector(reasoning_efforts),
                    data_entry_flow.Optional(
                        CONF_REASONING_MAX_TOKENS,
                        visible={
                            "field": CONF_THINKING_MODE,
                            "operator": ConditionOperator.NOT_EQ,
                            "value": THINKING_MODE_OFF,
                        },
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0, max=32768, step=1, mode=NumberSelectorMode.BOX
                        )
                    ),
                }
            ),
            options=SectionConfig(collapsed=True),
        )

    @staticmethod
    def _build_advanced_settings_section(
        *,
        include_session_id: bool,
        include_parallel_tools: bool,
        include_continue_conversation: bool = False,
    ) -> section:
        """Build the collapsed tools, caching, and session settings section."""
        fields: dict[Any, Any] = {}
        if include_parallel_tools:
            fields[
                probatio.Required(
                    CONF_PARALLEL_TOOL_CALLS, default=DEFAULT_PARALLEL_TOOL_CALLS
                )
            ] = BooleanSelector()
        if include_session_id:
            fields[
                probatio.Required(CONF_SEND_SESSION_ID, default=DEFAULT_SEND_SESSION_ID)
            ] = BooleanSelector()
        if include_continue_conversation:
            fields[
                probatio.Required(
                    CONF_CONTINUE_CONVERSATION,
                    default=DEFAULT_CONTINUE_CONVERSATION,
                )
            ] = BooleanSelector()
        fields[probatio.Required(CONF_PREWARM_MODE, default=DEFAULT_PREWARM_MODE)] = (
            _prewarm_mode_selector()
        )
        return section(probatio.Schema(fields), options=SectionConfig(collapsed=True))

    @staticmethod
    def _clean_llm_data(data: dict[str, Any]) -> None:
        """Remove empty or zero-valued optional LLM settings before storing."""
        if not data.get(CONF_LLM_HASS_API):
            data.pop(CONF_LLM_HASS_API, None)
        if data.get(CONF_MAX_TOKENS) in (None, 0):
            data.pop(CONF_MAX_TOKENS, None)
        if data.get(CONF_REASONING_MAX_TOKENS) in (None, 0):
            data.pop(CONF_REASONING_MAX_TOKENS, None)
        if (
            isinstance(data.get(CONF_REASONING_EFFORT), str)
            and not data[CONF_REASONING_EFFORT].strip()
        ):
            data.pop(CONF_REASONING_EFFORT, None)


class RadianceConversationSubentryFlow(_BaseLLMSubentryFlow):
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
            data = _flatten_section_data(user_input, _CONVERSATION_SECTION_MAP)
            title = data.pop(CONF_NAME, None) if self._is_new else None
            self._clean_llm_data(data)
            return self._finish_subentry(title, data)

        current = self._current_data()
        if CONF_LLM_HASS_API in current:
            filtered = self._filter_valid_llm_apis(current[CONF_LLM_HASS_API])
            if filtered:
                current[CONF_LLM_HASS_API] = filtered
            else:
                current.pop(CONF_LLM_HASS_API, None)

        model_opts = _model_select_options(models, "chat")
        current_model_id = current.get(CONF_MODEL)
        reasoning_efforts = _discover_reasoning_efforts(
            models,
            current_model_id if isinstance(current_model_id, str) else None,
        )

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
                probatio.Optional(CONF_LLM_HASS_API): self._llm_api_selector(),
                probatio.Required(
                    SECTION_MODEL_SETTINGS
                ): self._build_model_settings_section(include_max_history=True),
                probatio.Required(
                    SECTION_REASONING_SETTINGS
                ): self._build_reasoning_settings_section(
                    reasoning_efforts=reasoning_efforts
                ),
                probatio.Required(
                    SECTION_ADVANCED_SETTINGS
                ): self._build_advanced_settings_section(
                    include_session_id=True,
                    include_parallel_tools=True,
                    include_continue_conversation=True,
                ),
                probatio.Required(SECTION_DEBUG_LOGGING): _build_debug_logging_section(
                    include_tools=True,
                    include_responses=True,
                ),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema),
                _nest_section_data(current, _CONVERSATION_SECTION_MAP),
            ),
        )


class RadianceAITaskSubentryFlow(_BaseLLMSubentryFlow):
    """Two-step subentry flow for Radiance AI Task (data and/or image models)."""

    def __init__(self) -> None:
        """Initialize AI Task flow state."""
        super().__init__()
        self._models: list[ModelCard] = []
        self._title: str | None = None
        self._chat_model: str | None = None
        self._image_model: str | None = None

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    @staticmethod
    def _build_image_fields(*, fixed_steps: bool) -> dict[Any, Any]:
        """Return image generation option fields tailored to model capabilities."""
        fields: dict[Any, Any] = {
            probatio.Optional(
                CONF_IMAGE_SIZE, default=DEFAULT_IMAGE_SIZE
            ): _image_size_selector(),
        }
        if not fixed_steps:
            fields[probatio.Optional(CONF_IMAGE_STEPS)] = NumberSelector(
                NumberSelectorConfig(
                    min=0, max=150, step=1, mode=NumberSelectorMode.BOX
                )
            )
        fields[probatio.Optional(CONF_IMAGE_GUIDANCE)] = NumberSelector(
            NumberSelectorConfig(
                min=0.0, max=30.0, step=0.5, mode=NumberSelectorMode.BOX
            )
        )
        return fields

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Step 1: select chat and/or image generation models."""
        if self._radiance_entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        if not self._models:
            try:
                self._models = await self._async_get_models()
            except RadianceError:
                return self.async_abort(reason="cannot_connect")

        errors: dict[str, str] = {}
        if user_input is not None:
            raw_chat = user_input.get(CONF_CHAT_MODEL)
            raw_image = user_input.get(CONF_IMAGE_MODEL)
            chat_model = (
                raw_chat.strip()
                if isinstance(raw_chat, str) and raw_chat.strip()
                else None
            )
            image_model = (
                raw_image.strip()
                if isinstance(raw_image, str) and raw_image.strip()
                else None
            )
            if not chat_model and not image_model:
                errors["base"] = "model_required"
            else:
                self._title = user_input.get(CONF_NAME) if self._is_new else None
                self._chat_model = chat_model
                self._image_model = image_model
                return await self.async_step_options()

        current = self._current_data()
        suggested = user_input if user_input is not None else current
        chat_opts = _model_select_options(self._models, "chat")
        image_opts = _model_select_options(self._models, "image")

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_AI_TASK_NAME)] = str
        schema[probatio.Optional(CONF_CHAT_MODEL)] = SelectSelector(
            SelectSelectorConfig(
                options=chat_opts,
                custom_value=True,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )
        schema[probatio.Optional(CONF_IMAGE_MODEL)] = SelectSelector(
            SelectSelectorConfig(
                options=image_opts,
                custom_value=True,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema), suggested
            ),
            errors=errors,
            last_step=False,
        )

    async def async_step_options(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Step 2: configure only options applicable to the selected model(s)."""
        models_by_id = {card.id: card for card in self._models}
        chat_card = models_by_id.get(self._chat_model) if self._chat_model else None
        image_card = models_by_id.get(self._image_model) if self._image_model else None

        has_chat = self._chat_model is not None
        has_image = self._image_model is not None or (
            chat_card is not None and chat_card.capabilities.image_generation
        )
        supports_tools = has_chat and not (
            chat_card is not None
            and chat_card.capabilities.is_known
            and not chat_card.capabilities.tools
        )
        supports_reasoning = has_chat and not (
            chat_card is not None
            and chat_card.capabilities.is_known
            and not chat_card.capabilities.reasoning
        )
        img_card = image_card or (chat_card if has_image else None)
        fixed_image_steps = (
            img_card is not None
            and img_card.capabilities.is_known
            and img_card.capabilities.image_fixed_steps is not None
        )

        section_map: dict[str, tuple[str, ...]] = {}
        schema: dict[Any, Any] = {}

        if has_chat:
            if supports_tools:
                schema[probatio.Optional(CONF_LLM_HASS_API)] = self._llm_api_selector()

            if has_image:
                image_fields = self._build_image_fields(fixed_steps=fixed_image_steps)
                section_map[SECTION_IMAGE_SETTINGS] = (
                    CONF_IMAGE_SIZE,
                    CONF_IMAGE_STEPS,
                    CONF_IMAGE_GUIDANCE,
                )
                schema[probatio.Required(SECTION_IMAGE_SETTINGS)] = section(
                    probatio.Schema(image_fields),
                    options=SectionConfig(collapsed=True),
                )

            section_map[SECTION_MODEL_SETTINGS] = (
                CONF_TEMPERATURE,
                CONF_TOP_P,
                CONF_MAX_TOKENS,
            )
            schema[probatio.Required(SECTION_MODEL_SETTINGS)] = (
                self._build_model_settings_section(include_max_history=False)
            )

            if supports_reasoning:
                section_map[SECTION_REASONING_SETTINGS] = (
                    CONF_THINKING_MODE,
                    CONF_REASONING_EFFORT,
                    CONF_REASONING_MAX_TOKENS,
                )
                efforts = (
                    chat_card.capabilities.reasoning_efforts if chat_card else None
                )
                schema[probatio.Required(SECTION_REASONING_SETTINGS)] = (
                    self._build_reasoning_settings_section(reasoning_efforts=efforts)
                )

            section_map[SECTION_ADVANCED_SETTINGS] = (
                CONF_PARALLEL_TOOL_CALLS,
                CONF_PREWARM_MODE,
            )
            schema[probatio.Required(SECTION_ADVANCED_SETTINGS)] = (
                self._build_advanced_settings_section(
                    include_session_id=False,
                    include_parallel_tools=supports_tools,
                )
            )
        else:
            schema.update(self._build_image_fields(fixed_steps=fixed_image_steps))

        section_map[SECTION_DEBUG_LOGGING] = (
            (
                CONF_DEBUG_LOG_PROMPTS,
                CONF_DEBUG_LOG_TOOLS,
                CONF_DEBUG_LOG_RESPONSES,
            )
            if supports_tools
            else (
                CONF_DEBUG_LOG_PROMPTS,
                CONF_DEBUG_LOG_RESPONSES,
            )
        )
        schema[probatio.Required(SECTION_DEBUG_LOGGING)] = _build_debug_logging_section(
            include_tools=supports_tools,
            include_responses=True,
        )

        errors: dict[str, str] = {}
        if user_input is not None:
            data = _flatten_section_data(user_input, section_map)
            raw_size = data.get(CONF_IMAGE_SIZE)
            if (
                isinstance(raw_size, str)
                and raw_size.strip()
                and raw_size.strip().lower() != DEFAULT_IMAGE_SIZE
            ):
                try:
                    parse_size(raw_size)
                except ValueError:
                    errors["base"] = "invalid_image_size"

            if not errors:
                if self._chat_model:
                    data[CONF_CHAT_MODEL] = self._chat_model
                if self._image_model:
                    data[CONF_IMAGE_MODEL] = self._image_model
                self._clean_llm_data(data)
                if data.get(CONF_IMAGE_STEPS) in (None, 0):
                    data.pop(CONF_IMAGE_STEPS, None)
                if (
                    isinstance(data.get(CONF_IMAGE_SIZE), str)
                    and not data[CONF_IMAGE_SIZE].strip()
                ):
                    data.pop(CONF_IMAGE_SIZE, None)
                return self._finish_subentry(self._title, data)

        current = self._current_data()
        if CONF_LLM_HASS_API in current:
            filtered = self._filter_valid_llm_apis(current[CONF_LLM_HASS_API])
            if filtered:
                current[CONF_LLM_HASS_API] = filtered
            else:
                current.pop(CONF_LLM_HASS_API, None)

        suggested = (
            user_input
            if user_input is not None
            else _nest_section_data(current, section_map)
        )
        return self.async_show_form(
            step_id="options",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema),
                suggested,
            ),
            errors=errors,
            last_step=True,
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
            data = _flatten_section_data(user_input, _EVALUATION_SECTION_MAP)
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
        schema[probatio.Required(SECTION_DEBUG_LOGGING)] = _build_debug_logging_section(
            include_tools=False,
            include_responses=True,
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema),
                _nest_section_data(current, _EVALUATION_SECTION_MAP),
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

    async def _async_discover_voices(
        self, models: list[ModelCard], current_model: str | None
    ) -> list[str]:
        """Collect known TTS voices without waking cold models."""
        coordinator = self._radiance_entry.runtime_data.coordinator
        voices: list[str] = []
        seen: set[str] = set()

        def _add(voice: str) -> None:
            if voice and voice not in seen:
                seen.add(voice)
                voices.append(voice)

        if current_model and coordinator.is_model_open(current_model):
            discovered = await coordinator.async_get_voices(current_model)
            for v in discovered.all_voices:
                _add(v)

        for card in models:
            if not card.capabilities.is_tts:
                continue
            if card.id != current_model and coordinator.is_model_open(card.id):
                discovered = await coordinator.async_get_voices(card.id)
                for v in discovered.all_voices:
                    _add(v)
            for v in card.capabilities.audio_voices:
                _add(v)

        return voices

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
            data = _flatten_section_data(user_input, _TTS_SECTION_MAP)
            title = data.pop(CONF_NAME, None) if self._is_new else None
            for opt_key in (CONF_VOICE, CONF_INSTRUCTIONS, CONF_LANGUAGE):
                if isinstance(data.get(opt_key), str) and not data[opt_key].strip():
                    data.pop(opt_key, None)
            return self._finish_subentry(title, data)

        current = self._current_data()
        tts_opts = _model_select_options(models, "tts")
        current_model = current.get(CONF_MODEL)
        voices = await self._async_discover_voices(
            models, current_model if isinstance(current_model, str) else None
        )
        voice_selector: SelectSelector | TextSelector
        if voices:
            voice_selector = SelectSelector(
                SelectSelectorConfig(
                    options=voices,
                    custom_value=True,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            )
        else:
            voice_selector = TextSelector(
                TextSelectorConfig(type=TextSelectorType.TEXT)
            )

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
                probatio.Optional(CONF_VOICE): voice_selector,
                probatio.Optional(CONF_INSTRUCTIONS): TemplateSelector(),
                probatio.Required(SECTION_SPEECH_SETTINGS): section(
                    probatio.Schema(
                        {
                            probatio.Required(
                                CONF_STREAMING, default=DEFAULT_TTS_STREAMING
                            ): BooleanSelector(),
                            probatio.Required(
                                CONF_SPLIT_GRANULARITY,
                                default=DEFAULT_SPLIT_GRANULARITY,
                            ): _split_granularity_selector(),
                            probatio.Optional(CONF_LANGUAGE): TextSelector(
                                TextSelectorConfig(type=TextSelectorType.TEXT)
                            ),
                        }
                    ),
                    options=SectionConfig(collapsed=True),
                ),
                probatio.Required(SECTION_DEBUG_LOGGING): _build_debug_logging_section(
                    include_tools=False,
                    include_responses=False,
                ),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema),
                _nest_section_data(current, _TTS_SECTION_MAP),
            ),
        )


class RadianceSTTSubentryFlow(_BaseLLMSubentryFlow):
    """Two-step subentry flow for Radiance Speech-to-Text (ASR & multimodal LLM)."""

    def __init__(self) -> None:
        """Initialize STT flow state."""
        super().__init__()
        self._models: list[ModelCard] = []
        self._title: str | None = None
        self._model: str = ""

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
        """Step 1: select the Radiance STT model."""
        if self._radiance_entry.state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        if not self._models:
            try:
                self._models = await self._async_get_models()
            except RadianceError:
                return self.async_abort(reason="cannot_connect")

        errors: dict[str, str] = {}
        if user_input is not None:
            raw_model = str(user_input.get(CONF_MODEL, "")).strip()
            if not raw_model:
                errors[CONF_MODEL] = "model_required"
            else:
                self._title = user_input.get(CONF_NAME) if self._is_new else None
                self._model = raw_model
                return await self.async_step_options()

        current = self._current_data()
        suggested = user_input if user_input is not None else current
        stt_opts = _model_select_options(self._models, "stt")

        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[probatio.Required(CONF_NAME, default=DEFAULT_STT_NAME)] = str
        schema[probatio.Required(CONF_MODEL)] = SelectSelector(
            SelectSelectorConfig(
                options=stt_opts,
                custom_value=True,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema),
                suggested,
            ),
            errors=errors,
            last_step=False,
        )

    async def async_step_options(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Step 2: configure mode, prompts, vocabulary, and model-scoped settings."""
        selected_model = self._model
        card = _find_model_card(self._models, selected_model)
        supports_reasoning = not (
            card is not None
            and card.capabilities.is_known
            and not card.capabilities.reasoning
        )

        current = self._current_data()
        raw_saved_mode = current.get(CONF_STT_MODE)
        saved_mode: str | None
        if raw_saved_mode in (STT_MODE_REALTIME, STT_MODE_BATCH, STT_MODE_CHAT):
            saved_mode = str(raw_saved_mode)
        elif CONF_STREAMING in current:
            saved_mode = (
                STT_MODE_REALTIME if current[CONF_STREAMING] else STT_MODE_BATCH
            )
        else:
            saved_mode = None

        if self._is_new or saved_mode is None:
            resolved_mode = _default_stt_mode(card)
        elif (
            selected_model == current.get(CONF_MODEL)
            or card is None
            or not card.capabilities.is_known
        ):
            resolved_mode = saved_mode
        else:
            new_default = _default_stt_mode(card)
            if (saved_mode == STT_MODE_CHAT) != (new_default == STT_MODE_CHAT) or (
                saved_mode == STT_MODE_REALTIME and new_default == STT_MODE_BATCH
            ):
                resolved_mode = new_default
            else:
                resolved_mode = saved_mode

        current[CONF_STT_MODE] = resolved_mode

        errors: dict[str, str] = {}
        if user_input is not None:
            data = _flatten_section_data(user_input, _STT_SECTION_MAP)
            mode = str(data.get(CONF_STT_MODE, resolved_mode))
            data[CONF_STT_MODE] = mode
            data[CONF_MODEL] = selected_model
            data.pop(CONF_STREAMING, None)

            if mode != STT_MODE_CHAT:
                lang_mode = data.get(CONF_STT_LANGUAGE_MODE, DEFAULT_STT_LANGUAGE_MODE)
                raw_lang = data.get(CONF_LANGUAGE)
                clean_lang = (
                    raw_lang.strip()
                    if isinstance(raw_lang, str) and raw_lang.strip()
                    else None
                )
                if lang_mode == STT_LANGUAGE_MODE_CUSTOM:
                    if clean_lang is None:
                        errors[CONF_LANGUAGE] = "language_required"
                    else:
                        data[CONF_LANGUAGE] = clean_lang
                else:
                    data.pop(CONF_LANGUAGE, None)

                if mode != STT_MODE_REALTIME:
                    data.pop(CONF_STT_DELAY, None)

                if (
                    isinstance(data.get(CONF_STT_PROMPT), str)
                    and not data[CONF_STT_PROMPT].strip()
                ):
                    data.pop(CONF_STT_PROMPT, None)

                for chat_only in (
                    CONF_STT_CHAT_PROMPT,
                    CONF_TEMPERATURE,
                    CONF_TOP_P,
                    CONF_MAX_TOKENS,
                    CONF_THINKING_MODE,
                    CONF_REASONING_EFFORT,
                    CONF_REASONING_MAX_TOKENS,
                ):
                    data.pop(chat_only, None)
            else:
                for asr_only in (
                    CONF_STT_DELAY,
                    CONF_STT_LANGUAGE_MODE,
                    CONF_LANGUAGE,
                    CONF_STT_PROMPT,
                ):
                    data.pop(asr_only, None)

                if (
                    isinstance(data.get(CONF_STT_CHAT_PROMPT), str)
                    and not data[CONF_STT_CHAT_PROMPT].strip()
                ):
                    data.pop(CONF_STT_CHAT_PROMPT, None)

                self._clean_llm_data(data)

            raw_keywords = data.get(CONF_STT_KEYWORDS)
            if isinstance(raw_keywords, list):
                cleaned_keywords = [
                    cleaned
                    for item in raw_keywords
                    if isinstance(item, str) and (cleaned := item.strip())
                ]
                if cleaned_keywords:
                    data[CONF_STT_KEYWORDS] = cleaned_keywords
                else:
                    data.pop(CONF_STT_KEYWORDS, None)
            elif raw_keywords is not None:
                data.pop(CONF_STT_KEYWORDS, None)

            cleaned_targets = _clean_target_dict(data.get(CONF_STT_PRESEED_TARGETS))
            if cleaned_targets:
                data[CONF_STT_PRESEED_TARGETS] = cleaned_targets
            else:
                data.pop(CONF_STT_PRESEED_TARGETS, None)

            if not errors:
                return self._finish_subentry(self._title, data)

        # Migrate legacy language field without explicit language_mode
        if CONF_STT_LANGUAGE_MODE not in current:
            raw_lang = current.get(CONF_LANGUAGE)
            if (
                isinstance(raw_lang, str)
                and raw_lang.strip()
                and raw_lang.strip().lower() != "auto"
            ):
                current[CONF_STT_LANGUAGE_MODE] = STT_LANGUAGE_MODE_CUSTOM
                current[CONF_LANGUAGE] = raw_lang.strip()
            else:
                current[CONF_STT_LANGUAGE_MODE] = DEFAULT_STT_LANGUAGE_MODE
                current.pop(CONF_LANGUAGE, None)
        elif current.get(CONF_STT_LANGUAGE_MODE) != STT_LANGUAGE_MODE_CUSTOM:
            current.pop(CONF_LANGUAGE, None)

        valid_ids = _valid_target_id_sets(self.hass)
        if self._is_new:
            if person_ids := _default_person_entity_ids(self.hass):
                current[CONF_STT_PRESEED_TARGETS] = {TargetKey.ENTITY_ID: person_ids}
        elif CONF_STT_PRESEED_TARGETS in current:
            cleaned_targets = _clean_target_dict(
                current[CONF_STT_PRESEED_TARGETS], valid_ids
            )
            if cleaned_targets:
                current[CONF_STT_PRESEED_TARGETS] = cleaned_targets
            else:
                current.pop(CONF_STT_PRESEED_TARGETS, None)

        language_selector = _stt_language_selector(self._models, selected_model)
        # If reconfigure has a saved language outside the model's narrowed list,
        # keep it valid by widening to the unrestricted selector.
        saved_lang = current.get(CONF_LANGUAGE)
        if (
            isinstance(saved_lang, str)
            and "languages" in language_selector.config
            and saved_lang not in language_selector.config["languages"]
        ):
            language_selector = LanguageSelector()

        schema: dict[Any, Any] = {
            probatio.Required(
                CONF_STT_MODE, default=resolved_mode
            ): _stt_mode_selector(),
            data_entry_flow.Optional(
                CONF_STT_DELAY,
                default=DEFAULT_STT_DELAY,
                visible={"field": CONF_STT_MODE, "value": STT_MODE_REALTIME},
            ): _stt_delay_selector(),
            data_entry_flow.Required(
                CONF_STT_LANGUAGE_MODE,
                default=DEFAULT_STT_LANGUAGE_MODE,
                visible={
                    "field": CONF_STT_MODE,
                    "operator": ConditionOperator.NOT_EQ,
                    "value": STT_MODE_CHAT,
                },
            ): _stt_language_mode_selector(),
            data_entry_flow.Optional(
                CONF_LANGUAGE,
                visible={
                    "field": CONF_STT_LANGUAGE_MODE,
                    "value": STT_LANGUAGE_MODE_CUSTOM,
                },
            ): language_selector,
            data_entry_flow.Optional(
                CONF_STT_PROMPT,
                visible={
                    "field": CONF_STT_MODE,
                    "operator": ConditionOperator.NOT_EQ,
                    "value": STT_MODE_CHAT,
                },
            ): TemplateSelector(),
            data_entry_flow.Optional(
                CONF_STT_CHAT_PROMPT,
                description={
                    "suggested_value": current.get(
                        CONF_STT_CHAT_PROMPT, DEFAULT_STT_CHAT_PROMPT
                    )
                },
                visible={"field": CONF_STT_MODE, "value": STT_MODE_CHAT},
            ): TemplateSelector(),
            probatio.Optional(CONF_STT_KEYWORDS): TextSelector(
                TextSelectorConfig(multiple=True, type=TextSelectorType.TEXT)
            ),
            probatio.Optional(CONF_STT_PRESEED_TARGETS): TargetSelector(),
            data_entry_flow.Required(
                SECTION_MODEL_SETTINGS,
                visible={"field": CONF_STT_MODE, "value": STT_MODE_CHAT},
            ): self._build_model_settings_section(include_max_history=False),
        }

        if supports_reasoning:
            efforts = card.capabilities.reasoning_efforts if card else None
            schema[
                data_entry_flow.Required(
                    SECTION_REASONING_SETTINGS,
                    visible={"field": CONF_STT_MODE, "value": STT_MODE_CHAT},
                )
            ] = self._build_reasoning_settings_section(
                reasoning_efforts=efforts,
                default_thinking_mode=THINKING_MODE_OFF,
            )

        schema[probatio.Required(SECTION_ADVANCED_SETTINGS)] = section(
            probatio.Schema(
                {
                    probatio.Required(
                        CONF_PREWARM_MODE, default=DEFAULT_PREWARM_MODE
                    ): _prewarm_mode_selector(),
                }
            ),
            options=SectionConfig(collapsed=True),
        )
        schema[probatio.Required(SECTION_DEBUG_LOGGING)] = _build_debug_logging_section(
            include_tools=False,
            include_responses=True,
        )

        nested_current = _nest_section_data(current, _STT_SECTION_MAP)
        suggested = (
            {**nested_current, **user_input}
            if user_input is not None
            else nested_current
        )
        return self.async_show_form(
            step_id="options",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(schema),
                suggested,
            ),
            errors=errors,
            last_step=True,
        )
