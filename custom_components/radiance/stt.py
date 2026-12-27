"""Speech-to-Text platform for Radiance (WS realtime, HTTP batch, and multimodal LLM)."""

from __future__ import annotations

from collections.abc import Mapping
import logging
import time
from typing import TYPE_CHECKING, Any, override

from homeassistant.components import stt
from homeassistant.const import CONF_EXCLUDE, TargetKey
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
    floor_registry as fr,
    intent,
    template,
)
from homeassistant.util import language as language_util
from jinja2 import (
    Environment as JinjaEnvironment,
    TemplateSyntaxError,
    meta as jinja_meta,
)

from .client import RadianceError, pcm_to_wav
from .const import (
    CONF_LANGUAGE,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_REASONING_MAX_TOKENS,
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
    DEFAULT_STT_CHAT_MAX_TOKENS,
    DEFAULT_STT_CHAT_PROMPT,
    DEFAULT_STT_CHAT_TEMPERATURE,
    DEFAULT_STT_CHAT_USER_PROMPT,
    DEFAULT_STT_DELAY,
    DEFAULT_STT_LANGUAGE_MODE,
    DEFAULT_STT_MODE,
    LOGGER,
    STT_LANGUAGE_MODE_AUTO,
    STT_LANGUAGE_MODE_CUSTOM,
    STT_LANGUAGE_MODE_PIPELINE,
    STT_MODE_BATCH,
    STT_MODE_CHAT,
    STT_MODE_REALTIME,
    SUBENTRY_STT,
    THINKING_MODE_OFF,
)
from .entity import (
    PrewarmPayload,
    RadiancePrewarmEntity,
    _compute_prefix_hash,
    build_thinking_params,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterable, Callable

    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant, State
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

    from . import RadianceConfigEntry

PARALLEL_UPDATES = 0

SUPPORTED_LANGUAGES: list[str] = [
    "ar-SA",
    "cs-CZ",
    "da-DK",
    "de-DE",
    "el-GR",
    "en-US",
    "es-ES",
    "fa-IR",
    "fi-FI",
    "fil-PH",
    "fr-FR",
    "hi-IN",
    "hu-HU",
    "id-ID",
    "it-IT",
    "ja-JP",
    "ko-KR",
    "mk-MK",
    "ms-MY",
    "nl-NL",
    "pl-PL",
    "pt-PT",
    "ro-RO",
    "ru-RU",
    "sv-SE",
    "th-TH",
    "tr-TR",
    "vi-VN",
    "yue-HK",
    "zh-CN",
]

_EXTRA_CHAT_LANGUAGES: tuple[str, ...] = (
    "af-ZA",
    "am-ET",
    "az-AZ",
    "bg-BG",
    "bn-BD",
    "bn-IN",
    "bs-BA",
    "ca-ES",
    "de-AT",
    "de-CH",
    "en-AU",
    "en-CA",
    "en-GB",
    "en-IN",
    "es-AR",
    "es-CO",
    "es-MX",
    "es-US",
    "et-EE",
    "eu-ES",
    "fr-BE",
    "fr-CA",
    "fr-CH",
    "gl-ES",
    "gu-IN",
    "he-IL",
    "hr-HR",
    "hy-AM",
    "is-IS",
    "ka-GE",
    "kk-KZ",
    "km-KH",
    "kn-IN",
    "lo-LA",
    "lt-LT",
    "lv-LV",
    "ml-IN",
    "mn-MN",
    "mr-IN",
    "my-MM",
    "nb-NO",
    "ne-NP",
    "nl-BE",
    "no-NO",
    "pa-IN",
    "pt-BR",
    "si-LK",
    "sk-SK",
    "sl-SI",
    "sq-AL",
    "sr-RS",
    "sw-KE",
    "ta-IN",
    "te-IN",
    "uk-UA",
    "ur-PK",
    "uz-UZ",
    "zh-HK",
    "zh-TW",
)

CHAT_SUPPORTED_LANGUAGES: list[str] = sorted(
    {*SUPPORTED_LANGUAGES, *_EXTRA_CHAT_LANGUAGES}
)

_DEFAULT_CHAT_PROMPT_LEAD = "Speech-to-text transcription."
_JINJA_ENV = JinjaEnvironment(extensions=["jinja2.ext.loopcontrols", "jinja2.ext.do"])


def _template_uses_variable(raw: str, name: str) -> bool:
    """Return True if a Jinja template references the given top-level variable."""
    try:
        ast = _JINJA_ENV.parse(raw)
    except TemplateSyntaxError:
        return False
    return name in jinja_meta.find_undeclared_variables(ast)


def _entity_names(
    hass: HomeAssistant, state: State, entry: er.RegistryEntry | None
) -> list[str]:
    """Return non-empty spoken names and aliases for an entity."""
    names = [
        cleaned
        for raw in intent.async_get_entity_aliases(
            hass, entry, state=state, allow_empty=False
        )
        if (cleaned := " ".join(raw.split()))
    ]
    if not names and (fallback := " ".join(state.name.split())):
        names.append(fallback)
    return names


def _extract_target_ids(mapping: Mapping[str, Any], key: str) -> set[str]:
    """Extract a set of non-empty string IDs from a target selection key."""
    val = mapping.get(key)
    if isinstance(val, str):
        stripped = val.strip()
        return {stripped} if stripped else set()
    if isinstance(val, list):
        return {
            stripped
            for item in val
            if isinstance(item, str) and (stripped := item.strip())
        }
    return set()


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: RadianceConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Radiance STT entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_STT:
            continue
        async_add_entities(
            [RadianceSTTEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class RadianceSTTEntity(stt.SpeechToTextEntity, RadiancePrewarmEntity):
    """Radiance Speech-to-Text entity (WS realtime, HTTP batch, and multimodal LLM)."""

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the STT entity."""
        super().__init__(entry, subentry, model_key=CONF_MODEL)
        self._last_language: str | None = None

    def _resolve_mode(self) -> str:
        """Return the active STT mode, migrating legacy streaming configs."""
        raw = self.subentry.data.get(CONF_STT_MODE)
        if raw in (STT_MODE_REALTIME, STT_MODE_BATCH, STT_MODE_CHAT):
            return str(raw)
        if CONF_STREAMING in self.subentry.data:
            return (
                STT_MODE_REALTIME
                if bool(self.subentry.data[CONF_STREAMING])
                else STT_MODE_BATCH
            )
        return DEFAULT_STT_MODE

    @property
    @override
    def supported_languages(self) -> list[str]:
        """Return supported transcription languages."""
        card = self.entry.runtime_data.coordinator.get_model_card(self.model_id)
        if card is not None and card.capabilities.audio_transcription_languages:
            return card.capabilities.audio_transcription_languages
        if self._resolve_mode() == STT_MODE_CHAT:
            return CHAT_SUPPORTED_LANGUAGES
        return SUPPORTED_LANGUAGES

    @property
    @override
    def supported_formats(self) -> list[stt.AudioFormats]:
        """Return supported audio container formats."""
        return [stt.AudioFormats.WAV, stt.AudioFormats.OGG]

    @property
    @override
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        """Return supported audio codecs."""
        return [stt.AudioCodecs.PCM, stt.AudioCodecs.OPUS]

    @property
    @override
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        """Return supported PCM bit depths."""
        return [
            stt.AudioBitRates.BITRATE_8,
            stt.AudioBitRates.BITRATE_16,
            stt.AudioBitRates.BITRATE_24,
            stt.AudioBitRates.BITRATE_32,
        ]

    @property
    @override
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        """Return supported sample rates."""
        return [
            stt.AudioSampleRates.SAMPLERATE_8000,
            stt.AudioSampleRates.SAMPLERATE_11000,
            stt.AudioSampleRates.SAMPLERATE_16000,
            stt.AudioSampleRates.SAMPLERATE_18900,
            stt.AudioSampleRates.SAMPLERATE_22000,
            stt.AudioSampleRates.SAMPLERATE_32000,
            stt.AudioSampleRates.SAMPLERATE_37800,
            stt.AudioSampleRates.SAMPLERATE_44100,
            stt.AudioSampleRates.SAMPLERATE_48000,
        ]

    @property
    @override
    def supported_channels(self) -> list[stt.AudioChannels]:
        """Return supported channel counts."""
        return [stt.AudioChannels.CHANNEL_MONO, stt.AudioChannels.CHANNEL_STEREO]

    def _resolve_language(self, metadata: stt.SpeechMetadata) -> str | None:
        mode = self.subentry.data.get(CONF_STT_LANGUAGE_MODE)
        configured = self.subentry.data.get(CONF_LANGUAGE)
        configured_clean = (
            configured.strip()
            if isinstance(configured, str) and configured.strip()
            else None
        )

        # Backwards compatibility for legacy configs without language_mode
        if mode is None:
            if configured_clean is not None and configured_clean.lower() != "auto":
                mode = STT_LANGUAGE_MODE_CUSTOM
            else:
                mode = DEFAULT_STT_LANGUAGE_MODE

        if mode == STT_LANGUAGE_MODE_AUTO:
            return None
        if mode == STT_LANGUAGE_MODE_PIPELINE:
            if metadata.language:
                return metadata.language.split("-", 1)[0]
            return None
        if mode == STT_LANGUAGE_MODE_CUSTOM and configured_clean:
            if configured_clean.lower() == "auto":
                return None
            return configured_clean.split("-", 1)[0]
        return None

    def _resolve_prompt(
        self,
        keywords: list[str] | None = None,
    ) -> tuple[str | None, bool]:
        """Render the optional Jinja context prompt with `keywords` exposed."""
        raw = self.subentry.data.get(CONF_STT_PROMPT)
        if not isinstance(raw, str) or not raw.strip():
            return None, False
        uses_keywords = _template_uses_variable(raw, "keywords")
        try:
            rendered = template.Template(raw, self.hass).async_render(
                variables={"keywords": keywords or []},
                parse_result=False,
            )
        except TemplateError as err:
            raise HomeAssistantError(
                f"Error rendering Radiance STT prompt template: {err}"
            ) from err
        text = str(rendered).strip()
        return text or None, uses_keywords

    def _resolve_keywords_with_counts(self) -> tuple[list[str] | None, int, int]:
        """Resolve deduplicated keywords and return (keywords, custom_count, preseeded_count)."""
        seen: set[str] = set()
        keywords: list[str] = []

        def _add(raw_name: str) -> None:
            cleaned = " ".join(raw_name.split())
            if not cleaned:
                return
            key = cleaned.casefold()
            if key not in seen:
                seen.add(key)
                keywords.append(cleaned)

        raw = self.subentry.data.get(CONF_STT_KEYWORDS)
        if isinstance(raw, list):
            for part in raw:
                if isinstance(part, str):
                    _add(part)
        custom_count = len(keywords)

        raw_targets = self.subentry.data.get(CONF_STT_PRESEED_TARGETS)
        if isinstance(raw_targets, Mapping):
            self._add_target_keywords(raw_targets, _add)
        preseeded_count = len(keywords) - custom_count

        return keywords or None, custom_count, preseeded_count

    def _resolve_keywords(self) -> list[str] | None:
        keywords, _, _ = self._resolve_keywords_with_counts()
        return keywords

    def _add_target_keywords(
        self,
        raw_targets: Mapping[str, Any],
        add_keyword: Callable[[str], None],
    ) -> None:
        """Resolve names and aliases from a TargetSelector selection."""
        floor_ids = _extract_target_ids(raw_targets, TargetKey.FLOOR_ID)
        area_ids = _extract_target_ids(raw_targets, TargetKey.AREA_ID)
        device_ids = _extract_target_ids(raw_targets, TargetKey.DEVICE_ID)
        entity_ids = _extract_target_ids(raw_targets, TargetKey.ENTITY_ID)
        label_ids = _extract_target_ids(raw_targets, TargetKey.LABEL_ID)

        raw_exclude = raw_targets.get(CONF_EXCLUDE)
        ex_floors: set[str] = set()
        ex_areas: set[str] = set()
        ex_devices: set[str] = set()
        ex_entities: set[str] = set()
        ex_labels: set[str] = set()
        if isinstance(raw_exclude, Mapping):
            ex_floors = _extract_target_ids(raw_exclude, TargetKey.FLOOR_ID)
            ex_areas = _extract_target_ids(raw_exclude, TargetKey.AREA_ID)
            ex_devices = _extract_target_ids(raw_exclude, TargetKey.DEVICE_ID)
            ex_entities = _extract_target_ids(raw_exclude, TargetKey.ENTITY_ID)
            ex_labels = _extract_target_ids(raw_exclude, TargetKey.LABEL_ID)

        if label_ids or ex_labels:
            ent_reg = er.async_get(self.hass)
            dev_reg = dr.async_get(self.hass)
            area_reg = ar.async_get(self.hass)
            for label_id in label_ids - ex_labels:
                for ent_entry in ent_reg.entities.get_entries_for_label(label_id):
                    if ent_entry.disabled_by is None and ent_entry.hidden_by is None:
                        entity_ids.add(ent_entry.entity_id)
                for dev_entry in dr.async_entries_for_label(dev_reg, label_id):
                    if dev_entry.disabled_by is None:
                        device_ids.add(dev_entry.id)
                for area_entry in area_reg.areas.get_areas_for_label(label_id):
                    area_ids.add(area_entry.id)
            for label_id in ex_labels:
                for ent_entry in ent_reg.entities.get_entries_for_label(label_id):
                    ex_entities.add(ent_entry.entity_id)
                for dev_entry in dr.async_entries_for_label(dev_reg, label_id):
                    ex_devices.add(dev_entry.id)
                for area_entry in area_reg.areas.get_areas_for_label(label_id):
                    ex_areas.add(area_entry.id)

        floor_ids -= ex_floors
        area_ids -= ex_areas
        device_ids -= ex_devices
        entity_ids -= ex_entities

        if floor_ids:
            floor_reg = fr.async_get(self.hass)
            for floor_id in sorted(floor_ids):
                if (floor := floor_reg.async_get_floor(floor_id)) is None:
                    continue
                add_keyword(floor.name)
                for alias in sorted(floor.aliases):
                    add_keyword(alias)

        if area_ids:
            area_reg = ar.async_get(self.hass)
            for area_id in sorted(area_ids):
                if (area := area_reg.async_get_area(area_id)) is None:
                    continue
                add_keyword(area.name)
                for alias in sorted(area.aliases):
                    add_keyword(alias)

        if device_ids:
            dev_reg = dr.async_get(self.hass)
            for device_id in sorted(device_ids):
                if (device := dev_reg.async_get(device_id)) is None:
                    continue
                if dev_name := (device.name_by_user or device.name):
                    add_keyword(dev_name)

        if entity_ids:
            ent_reg = er.async_get(self.hass)
            for entity_id in sorted(entity_ids):
                entry = ent_reg.async_get(entity_id)
                if (state := self.hass.states.get(entity_id)) is not None:
                    for name in _entity_names(self.hass, state, entry):
                        add_keyword(name)
                elif entry is not None:
                    if fallback_name := (entry.name or entry.original_name):
                        add_keyword(fallback_name)
                    for alias in sorted(a for a in entry.aliases if isinstance(a, str)):
                        add_keyword(alias)

    @staticmethod
    def _combine_context_prompt(
        prompt: str | None,
        keywords: list[str] | None,
        *,
        prompt_uses_keywords: bool = False,
    ) -> str | None:
        """Build recognition context prompt with one keyword per line.

        When `prompt_uses_keywords` is True, the rendered prompt already controls
        how `keywords` are formatted and is returned verbatim. Otherwise,
        keywords are appended one per line so autoregressive ASR models do not
        copy-continue `, <next keyword>` and realtime, batch, and prefix-cache
        pre-warming stay byte-for-byte identical.
        """
        if prompt_uses_keywords or not keywords:
            return prompt
        kw_text = "\n".join(keywords)
        if prompt:
            return f"{prompt}\n{kw_text}"
        return kw_text

    def _resolve_context_prompt(self) -> str | None:
        """Resolve and combine prompt and keywords for realtime, batch, and prewarm."""
        keywords = self._resolve_keywords()
        prompt, uses_keywords = self._resolve_prompt(keywords)
        return self._combine_context_prompt(
            prompt, keywords, prompt_uses_keywords=uses_keywords
        )

    def _resolve_chat_system_prompt(
        self,
        keywords: list[str] | None,
        *,
        language: str | None = None,
    ) -> tuple[str, bool]:
        """Render the multimodal LLM STT system prompt with vocab before instructions."""
        raw = self.subentry.data.get(CONF_STT_CHAT_PROMPT)
        uses_keywords = False
        text = ""
        if isinstance(raw, str) and raw.strip():
            uses_keywords = _template_uses_variable(raw, "keywords")
            try:
                rendered = template.Template(raw, self.hass).async_render(
                    variables={
                        "keywords": keywords or [],
                        "language": language or "",
                    },
                    parse_result=False,
                )
            except TemplateError as err:
                raise HomeAssistantError(
                    f"Error rendering Radiance STT prompt template: {err}"
                ) from err
            text = str(rendered).strip()

        if not text:
            text = DEFAULT_STT_CHAT_PROMPT
            uses_keywords = False

        if uses_keywords or not keywords:
            return text, uses_keywords

        kw_csv = ", ".join(keywords).rstrip(".")
        if not kw_csv:
            return text, False
        vocab_sentence = f"Possible proper nouns and device names: {kw_csv}."
        if text.startswith(_DEFAULT_CHAT_PROMPT_LEAD):
            remainder = text[len(_DEFAULT_CHAT_PROMPT_LEAD) :].strip()
            if remainder:
                return (
                    f"{_DEFAULT_CHAT_PROMPT_LEAD} {vocab_sentence} {remainder}",
                    False,
                )
            return f"{_DEFAULT_CHAT_PROMPT_LEAD} {vocab_sentence}", False
        return f"{vocab_sentence}\n\n{text}", False

    def _resolve_prewarm_language(self) -> str:
        """Resolve the language variable for chat-mode prefix-cache pre-warming."""
        if self._last_language:
            return self._last_language
        if "assist_pipeline" in self.hass.config.components:
            try:
                from homeassistant.components import assist_pipeline

                try:
                    preferred = assist_pipeline.async_get_pipeline(self.hass)
                    if (
                        preferred.stt_engine == self.entity_id
                        and preferred.stt_language
                    ):
                        return preferred.stt_language
                except KeyError, assist_pipeline.PipelineNotFound:
                    pass

                for pipeline in assist_pipeline.async_get_pipelines(self.hass):
                    if pipeline.stt_engine == self.entity_id and pipeline.stt_language:
                        return pipeline.stt_language
            except ImportError, KeyError:
                pass

        matches = language_util.matches(
            self.hass.config.language,
            self.supported_languages,
            country=self.hass.config.country,
        )
        return matches[0] if matches else ""

    def _resolve_chat_max_tokens(self) -> int | None:
        """Resolve max_tokens for chat STT with thinking-budget headroom."""
        options = self.subentry.data
        raw_max = options.get(CONF_MAX_TOKENS)
        if (
            isinstance(raw_max, (int, float))
            and not isinstance(raw_max, bool)
            and int(raw_max) > 0
        ):
            return int(raw_max)

        thinking_mode = options.get(CONF_THINKING_MODE, THINKING_MODE_OFF)
        if thinking_mode == THINKING_MODE_OFF:
            return DEFAULT_STT_CHAT_MAX_TOKENS

        raw_budget = options.get(CONF_REASONING_MAX_TOKENS)
        if (
            isinstance(raw_budget, (int, float))
            and not isinstance(raw_budget, bool)
            and int(raw_budget) > 0
        ):
            return DEFAULT_STT_CHAT_MAX_TOKENS + int(raw_budget)

        return None

    @override
    async def _async_build_prewarm_payload(
        self,
        *,
        device_id: str | None = None,
    ) -> PrewarmPayload | None:
        """Build the STT system prompt for prefix-cache pre-warming."""
        card = self.entry.runtime_data.coordinator.get_model_card(self.model_id)
        if (
            card is not None
            and card.capabilities.is_known
            and not card.capabilities.chat
        ):
            LOGGER.debug(
                "Skipping prefix-cache pre-warm for STT model %s (no chat/context template)",
                self.model_id,
            )
            return None
        if self._resolve_mode() == STT_MODE_CHAT:
            keywords = self._resolve_keywords()
            language = self._resolve_prewarm_language()
            system_prompt, _ = self._resolve_chat_system_prompt(
                keywords, language=language
            )
            return PrewarmPayload(
                system_prompt=system_prompt,
                extra_params=build_thinking_params(
                    self.subentry.data, default_mode=THINKING_MODE_OFF
                ),
            )
        return PrewarmPayload(system_prompt=self._resolve_context_prompt() or "")

    def _can_use_realtime(self, metadata: stt.SpeechMetadata) -> bool:
        return (
            self._resolve_mode() == STT_MODE_REALTIME
            and metadata.format is stt.AudioFormats.WAV
            and metadata.codec is stt.AudioCodecs.PCM
            and metadata.bit_rate is stt.AudioBitRates.BITRATE_16
            and metadata.channel is stt.AudioChannels.CHANNEL_MONO
        )

    @override
    async def async_process_audio_stream_with_progress(
        self,
        metadata: stt.SpeechMetadata,
        stream: AsyncIterable[bytes],
    ) -> AsyncGenerator[stt.PartialSpeechResult | stt.SpeechResult]:
        """Stream audio over WS /v1/realtime yielding live partials and final text."""
        if not self._can_use_realtime(metadata):
            LOGGER.debug(
                "STT %s using buffered HTTP path (mode=%s, format=%s, codec=%s, "
                "bit_rate=%s, channel=%s)",
                self.entity_id,
                self._resolve_mode(),
                metadata.format.value,
                metadata.codec.value,
                metadata.bit_rate.value,
                metadata.channel.value,
            )
            yield await self.async_process_audio_stream(metadata, stream)
            return

        client = self.entry.runtime_data.client
        delay = str(self.subentry.data.get(CONF_STT_DELAY, DEFAULT_STT_DELAY))
        yielded_final = False
        started = time.perf_counter()

        try:
            keywords, custom_kw_count, preseeded_kw_count = (
                self._resolve_keywords_with_counts()
            )
            prompt, uses_keywords = self._resolve_prompt(keywords)
            combined_prompt = self._combine_context_prompt(
                prompt, keywords, prompt_uses_keywords=uses_keywords
            )
            language = self._resolve_language(metadata)
            if LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    "Radiance realtime STT request for %s (model=%s, sample_rate=%d, "
                    "language=%s, delay=%s, prompt_chars=%d, keywords=%d "
                    "[custom=%d, preseeded=%d], prompt_uses_keywords=%s)",
                    self.entity_id,
                    self.model_id,
                    metadata.sample_rate.value,
                    language,
                    delay,
                    len(combined_prompt) if combined_prompt else 0,
                    len(keywords) if keywords else 0,
                    custom_kw_count,
                    preseeded_kw_count,
                    uses_keywords,
                )
                if self._debug_log_prompts:
                    LOGGER.debug(
                        "Radiance realtime STT prompt for %s (model=%s): %s",
                        self.entity_id,
                        self.model_id,
                        combined_prompt if combined_prompt is not None else "<none>",
                    )
            async for event in client.stream_transcription(
                self.model_id,
                stream,
                sample_rate=metadata.sample_rate.value,
                language=language,
                prompt=combined_prompt,
                delay=delay,
            ):
                if event.kind == "partial":
                    if event.text:
                        yield stt.PartialSpeechResult(text=event.text)
                else:
                    yielded_final = True
                    if LOGGER.isEnabledFor(logging.DEBUG):
                        duration_ms = round((time.perf_counter() - started) * 1000)
                        LOGGER.debug(
                            "Radiance realtime STT completed for %s (model=%s, "
                            "duration_ms=%d, chars=%d)",
                            self.entity_id,
                            self.model_id,
                            duration_ms,
                            len(event.text),
                        )
                        if self._debug_log_responses:
                            LOGGER.debug(
                                "Radiance realtime STT transcript for %s (model=%s): %r",
                                self.entity_id,
                                self.model_id,
                                event.text,
                            )
                    yield stt.SpeechResult(
                        event.text,
                        stt.SpeechResultState.SUCCESS,
                    )
        except (RadianceError, HomeAssistantError) as err:
            LOGGER.error("Radiance realtime STT error for %s: %s", self.model_id, err)
            yield stt.SpeechResult(None, stt.SpeechResultState.ERROR)
            return

        if not yielded_final:
            if LOGGER.isEnabledFor(logging.DEBUG):
                duration_ms = round((time.perf_counter() - started) * 1000)
                LOGGER.debug(
                    "Radiance realtime STT completed for %s (model=%s, "
                    "duration_ms=%d, chars=0)",
                    self.entity_id,
                    self.model_id,
                    duration_ms,
                )
            yield stt.SpeechResult("", stt.SpeechResultState.SUCCESS)

    @override
    async def async_process_audio_stream(
        self,
        metadata: stt.SpeechMetadata,
        stream: AsyncIterable[bytes],
    ) -> stt.SpeechResult:
        """Transcribe buffered audio via HTTP batch ASR or multimodal chat LLM."""
        if metadata.language:
            self._last_language = metadata.language
        started = time.perf_counter()
        audio_bytes = bytearray()
        async for chunk in stream:
            audio_bytes.extend(chunk)
        raw_data = bytes(audio_bytes)
        if not raw_data:
            return stt.SpeechResult("", stt.SpeechResultState.SUCCESS)

        if metadata.format is stt.AudioFormats.WAV:
            upload_bytes = pcm_to_wav(
                raw_data,
                sample_rate=metadata.sample_rate.value,
                channels=metadata.channel.value,
                sample_width=metadata.bit_rate.value // 8,
            )
            filename = "audio.wav"
            content_type = "audio/wav"
            audio_format = "wav"
        else:
            upload_bytes = raw_data
            filename = f"audio.{metadata.format.value}"
            content_type = f"audio/{metadata.format.value}"
            audio_format = metadata.format.value

        mode = self._resolve_mode()
        if mode == STT_MODE_CHAT:
            return await self._async_process_audio_chat(
                metadata,
                upload_bytes,
                audio_format=audio_format,
                started=started,
            )

        try:
            keywords, custom_kw_count, preseeded_kw_count = (
                self._resolve_keywords_with_counts()
            )
            prompt, uses_keywords = self._resolve_prompt(keywords)
            combined_prompt = self._combine_context_prompt(
                prompt, keywords, prompt_uses_keywords=uses_keywords
            )
            language = self._resolve_language(metadata)
            if LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    "Radiance batch STT request for %s (model=%s, bytes=%d, "
                    "content_type=%s, language=%s, prompt_chars=%d, keywords=%d "
                    "[custom=%d, preseeded=%d], prompt_uses_keywords=%s)",
                    self.entity_id,
                    self.model_id,
                    len(upload_bytes),
                    content_type,
                    language,
                    len(combined_prompt) if combined_prompt else 0,
                    len(keywords) if keywords else 0,
                    custom_kw_count,
                    preseeded_kw_count,
                    uses_keywords,
                )
                if self._debug_log_prompts:
                    LOGGER.debug(
                        "Radiance batch STT prompt for %s (model=%s): %s",
                        self.entity_id,
                        self.model_id,
                        combined_prompt if combined_prompt is not None else "<none>",
                    )
            text = await self.entry.runtime_data.client.transcribe_audio(
                self.model_id,
                upload_bytes,
                filename=filename,
                content_type=content_type,
                language=language,
                prompt=combined_prompt,
            )
        except (RadianceError, HomeAssistantError) as err:
            LOGGER.error("Radiance batch STT error for %s: %s", self.model_id, err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        if LOGGER.isEnabledFor(logging.DEBUG):
            duration_ms = round((time.perf_counter() - started) * 1000)
            LOGGER.debug(
                "Radiance batch STT completed for %s (model=%s, duration_ms=%d, chars=%d)",
                self.entity_id,
                self.model_id,
                duration_ms,
                len(text),
            )
            if self._debug_log_responses:
                LOGGER.debug(
                    "Radiance batch STT transcript for %s (model=%s): %r",
                    self.entity_id,
                    self.model_id,
                    text,
                )
        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)

    async def _async_process_audio_chat(
        self,
        metadata: stt.SpeechMetadata,
        upload_bytes: bytes,
        *,
        audio_format: str,
        started: float,
    ) -> stt.SpeechResult:
        """Transcribe buffered audio via a multimodal LLM on POST /v1/chat/completions."""
        options = self.subentry.data
        thinking_params = build_thinking_params(options, default_mode=THINKING_MODE_OFF)
        raw_temp = options.get(CONF_TEMPERATURE)
        temperature = (
            float(raw_temp)
            if isinstance(raw_temp, (int, float)) and not isinstance(raw_temp, bool)
            else DEFAULT_STT_CHAT_TEMPERATURE
        )
        raw_top_p = options.get(CONF_TOP_P)
        top_p = (
            float(raw_top_p)
            if isinstance(raw_top_p, (int, float)) and not isinstance(raw_top_p, bool)
            else None
        )
        max_tokens = self._resolve_chat_max_tokens()

        try:
            keywords, custom_kw_count, preseeded_kw_count = (
                self._resolve_keywords_with_counts()
            )
            system_prompt, uses_keywords = self._resolve_chat_system_prompt(
                keywords, language=metadata.language
            )
            if LOGGER.isEnabledFor(logging.DEBUG):
                prefix_hash = _compute_prefix_hash(system_prompt, None)
                req_params: dict[str, Any] = {"temperature": temperature}
                if top_p is not None:
                    req_params["top_p"] = top_p
                if max_tokens is not None:
                    req_params["max_tokens"] = max_tokens
                req_params.update(thinking_params)
                LOGGER.debug(
                    "Radiance chat STT request for %s (model=%s, bytes=%d, "
                    "audio_format=%s, prefix_hash=%s, prompt_chars=%d, keywords=%d "
                    "[custom=%d, preseeded=%d], prompt_uses_keywords=%s, params=%s)",
                    self.entity_id,
                    self.model_id,
                    len(upload_bytes),
                    audio_format,
                    prefix_hash,
                    len(system_prompt),
                    len(keywords) if keywords else 0,
                    custom_kw_count,
                    preseeded_kw_count,
                    uses_keywords,
                    req_params,
                )
                if self._debug_log_prompts:
                    LOGGER.debug(
                        "Radiance chat STT prompts for %s (model=%s): system=%r, user=%r",
                        self.entity_id,
                        self.model_id,
                        system_prompt,
                        DEFAULT_STT_CHAT_USER_PROMPT,
                    )
            resp = await self.entry.runtime_data.client.transcribe_audio_chat(
                self.model_id,
                upload_bytes,
                audio_format=audio_format,
                system_prompt=system_prompt,
                user_prompt=DEFAULT_STT_CHAT_USER_PROMPT,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                extra_params=thinking_params,
            )
        except (RadianceError, HomeAssistantError) as err:
            LOGGER.error("Radiance chat STT error for %s: %s", self.model_id, err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        text = resp.content.strip()
        if not text and resp.finish_reason == "length":
            LOGGER.warning(
                "Radiance chat STT for %s (model=%s) returned an empty transcript with "
                "finish_reason=length; consider increasing max_tokens or lowering the "
                "thinking budget",
                self.entity_id,
                self.model_id,
            )

        if LOGGER.isEnabledFor(logging.DEBUG):
            duration_ms = round((time.perf_counter() - started) * 1000)
            usage = resp.usage
            LOGGER.debug(
                "Radiance chat STT completed for %s (model=%s, duration_ms=%d, "
                "finish=%s, prompt_tokens=%s, cached_tokens=%s, "
                "completion_tokens=%s, reasoning_tokens=%s, chars=%d)",
                self.entity_id,
                self.model_id,
                duration_ms,
                resp.finish_reason,
                usage.prompt_tokens if usage else None,
                usage.cached_tokens if usage else None,
                usage.completion_tokens if usage else None,
                usage.reasoning_tokens if usage else None,
                len(text),
            )
            if self._debug_log_responses:
                if resp.reasoning_content:
                    LOGGER.debug(
                        "Radiance chat STT thinking for %s (model=%s): %s",
                        self.entity_id,
                        self.model_id,
                        resp.reasoning_content,
                    )
                LOGGER.debug(
                    "Radiance chat STT transcript for %s (model=%s): %r",
                    self.entity_id,
                    self.model_id,
                    text,
                )
        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)
