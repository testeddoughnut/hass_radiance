"""Speech-to-Text platform for Radiance (WS realtime streaming and HTTP batch)."""

from __future__ import annotations

from collections.abc import Mapping
from difflib import SequenceMatcher
import re
from typing import TYPE_CHECKING, Any, override

from homeassistant.components import conversation, stt
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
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

from .client import RadianceError, pcm_to_wav
from .const import (
    CONF_LANGUAGE,
    CONF_MODEL,
    CONF_STREAMING,
    CONF_STT_DELAY,
    CONF_STT_KEYWORDS,
    CONF_STT_LANGUAGE_MODE,
    CONF_STT_PRESEED_AREAS,
    CONF_STT_PRESEED_AREAS_FLOORS,
    CONF_STT_PRESEED_EXPOSED_ENTITIES,
    CONF_STT_PRESEED_FLOORS,
    CONF_STT_PRESEED_PERSONS,
    CONF_STT_PRESEED_TARGETS,
    CONF_STT_PROMPT,
    DEFAULT_STT_DELAY,
    DEFAULT_STT_LANGUAGE_MODE,
    DEFAULT_STT_STREAMING,
    LOGGER,
    STT_LANGUAGE_MODE_AUTO,
    STT_LANGUAGE_MODE_CUSTOM,
    STT_LANGUAGE_MODE_PIPELINE,
    SUBENTRY_STT,
)
from .entity import PrewarmPayload, RadiancePrewarmEntity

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
    "fi-FI",
    "fr-FR",
    "he-IL",
    "hi-IN",
    "hu-HU",
    "id-ID",
    "it-IT",
    "ja-JP",
    "ko-KR",
    "ms-MY",
    "nl-NL",
    "no-NO",
    "pl-PL",
    "pt-PT",
    "ro-RO",
    "ru-RU",
    "sv-SE",
    "th-TH",
    "tr-TR",
    "uk-UA",
    "vi-VN",
    "zh-CN",
]


_WORD_RE = re.compile(r"\w+", re.UNICODE)
_MIN_PROMPT_ECHO_WORDS = 4
_MIN_CONTEXT_SLICE_WORDS = 6
_MIN_ORDERED_KEYWORD_HITS = 3
_MIN_ORDERED_KEYWORD_WORDS = 4
_ECHO_MATCH_RATIO = 0.85
_CONTEXT_SPAN_RATIO = 0.70


def _normalize_words(text: str) -> list[str]:
    """Return lowercased word tokens for context-echo comparison."""
    return _WORD_RE.findall(text.casefold())


def _ordered_keyword_coverage(
    transcript_words: list[str],
    keyword_word_lists: list[list[str]],
) -> tuple[int, int]:
    """Count distinct keywords matched in sent order and transcript words covered."""
    hits = 0
    covered = 0
    t_idx = 0
    t_len = len(transcript_words)
    for kw_words in keyword_word_lists:
        k_len = len(kw_words)
        if k_len == 0 or t_idx + k_len > t_len:
            continue
        for pos in range(t_idx, t_len - k_len + 1):
            if transcript_words[pos : pos + k_len] == kw_words:
                hits += 1
                covered += k_len
                t_idx = pos + k_len
                break
    return hits, covered


def _is_context_echo(
    text: str,
    *,
    prompt: str | None,
    keywords: list[str] | None,
) -> bool:
    """Return True if a transcript looks like a verbatim/slice echo of sent context."""
    transcript_words = _normalize_words(text)
    if not transcript_words:
        return False

    prompt_words = _normalize_words(prompt) if prompt else []
    kw_word_lists = [
        words for kw in (keywords or ()) if (words := _normalize_words(kw))
    ]
    kw_flat_words = [w for words in kw_word_lists for w in words]

    # 1. Exact/near-exact echo or long slice of a custom context prompt
    if len(prompt_words) >= _MIN_PROMPT_ECHO_WORDS:
        matcher = SequenceMatcher(None, transcript_words, prompt_words, autojunk=False)
        blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]
        matched = sum(b.size for b in blocks)
        t_ratio = matched / len(transcript_words)
        p_ratio = matched / len(prompt_words)
        if t_ratio >= _ECHO_MATCH_RATIO and p_ratio >= _ECHO_MATCH_RATIO:
            return True
        if len(transcript_words) >= _MIN_CONTEXT_SLICE_WORDS and blocks:
            span = (blocks[-1].b + blocks[-1].size) - blocks[0].b
            if (
                t_ratio >= _ECHO_MATCH_RATIO
                and span > 0
                and matched / span >= _CONTEXT_SPAN_RATIO
            ):
                return True

    # 2. Ordered keyword-list dump (catches full, truncated, or slightly gapped echoes)
    hits = 0
    if kw_word_lists and len(transcript_words) >= _MIN_ORDERED_KEYWORD_WORDS:
        hits, covered = _ordered_keyword_coverage(transcript_words, kw_word_lists)
        if (
            hits >= _MIN_ORDERED_KEYWORD_HITS
            and covered / len(transcript_words) >= _ECHO_MATCH_RATIO
        ):
            return True

    # 3. Contiguous slice across combined prompt + keywords (handles minor word drift)
    context_words = prompt_words + kw_flat_words
    if len(transcript_words) >= _MIN_CONTEXT_SLICE_WORDS and context_words:
        matcher = SequenceMatcher(None, transcript_words, context_words, autojunk=False)
        blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]
        matched = sum(b.size for b in blocks)
        if blocks and matched / len(transcript_words) >= _ECHO_MATCH_RATIO:
            span = (blocks[-1].b + blocks[-1].size) - blocks[0].b
            # If the match lies inside the keyword list rather than the prompt,
            # require >= 3 distinct ordered keywords so short multi-device
            # replies like "living room light and master bedroom light" pass.
            if (
                span > 0
                and matched / span >= _CONTEXT_SPAN_RATIO
                and (
                    blocks[0].b < len(prompt_words) or hits >= _MIN_ORDERED_KEYWORD_HITS
                )
            ):
                return True

    return False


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
    """Radiance Speech-to-Text entity with realtime streaming and pre-warming."""

    _attr_has_entity_name = False

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the STT entity."""
        super().__init__(entry, subentry, model_key=CONF_MODEL)
        self._attr_name = subentry.title

    @property
    @override
    def supported_languages(self) -> list[str]:
        """Return supported transcription languages."""
        card = self.entry.runtime_data.coordinator.get_model_card(self.model_id)
        if card is not None and card.capabilities.audio_transcription_languages:
            return card.capabilities.audio_transcription_languages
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

    def _resolve_prompt(self) -> str | None:
        raw = self.subentry.data.get(CONF_STT_PROMPT)
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            rendered = template.Template(raw, self.hass).async_render(
                parse_result=False
            )
        except TemplateError as err:
            raise HomeAssistantError(
                f"Error rendering Radiance STT prompt template: {err}"
            ) from err
        text = str(rendered).strip()
        return text or None

    def _resolve_keywords(self) -> list[str] | None:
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

        raw_targets = self.subentry.data.get(CONF_STT_PRESEED_TARGETS)
        if isinstance(raw_targets, Mapping):
            self._add_target_keywords(raw_targets, _add)
            return keywords or None

        raw_persons = self.subentry.data.get(CONF_STT_PRESEED_PERSONS)
        raw_floors = self.subentry.data.get(CONF_STT_PRESEED_FLOORS)
        raw_areas = self.subentry.data.get(CONF_STT_PRESEED_AREAS)
        raw_entities = self.subentry.data.get(CONF_STT_PRESEED_EXPOSED_ENTITIES)

        # Legacy combined areas/floors boolean fallback
        if (
            raw_floors is None
            and raw_areas is None
            and self.subentry.data.get(CONF_STT_PRESEED_AREAS_FLOORS) is True
        ):
            raw_floors = True
            raw_areas = True

        need_entity_reg = bool(raw_persons) or bool(raw_entities)
        entity_registry = er.async_get(self.hass) if need_entity_reg else None

        if raw_persons and entity_registry is not None:
            if raw_persons is True:
                person_states = sorted(
                    self.hass.states.async_all("person"), key=lambda s: s.entity_id
                )
            elif isinstance(raw_persons, list):
                person_states = [
                    state
                    for entity_id in sorted(
                        {p for p in raw_persons if isinstance(p, str)}
                    )
                    if (state := self.hass.states.get(entity_id)) is not None
                ]
            else:
                person_states = []
            for state in person_states:
                entry = entity_registry.async_get(state.entity_id)
                for name in _entity_names(self.hass, state, entry):
                    _add(name)

        if raw_floors:
            floor_reg = fr.async_get(self.hass)
            if raw_floors is True:
                floors = sorted(floor_reg.async_list_floors(), key=lambda f: f.floor_id)
            elif isinstance(raw_floors, list):
                floors = [
                    floor
                    for floor_id in sorted(
                        {f for f in raw_floors if isinstance(f, str)}
                    )
                    if (floor := floor_reg.async_get_floor(floor_id)) is not None
                ]
            else:
                floors = []
            for floor in floors:
                _add(floor.name)
                for alias in sorted(floor.aliases):
                    _add(alias)

        if raw_areas:
            area_reg = ar.async_get(self.hass)
            if raw_areas is True:
                areas = sorted(area_reg.async_list_areas(), key=lambda a: a.id)
            elif isinstance(raw_areas, list):
                areas = [
                    area
                    for area_id in sorted({a for a in raw_areas if isinstance(a, str)})
                    if (area := area_reg.async_get_area(area_id)) is not None
                ]
            else:
                areas = []
            for area in areas:
                _add(area.name)
                for alias in sorted(area.aliases):
                    _add(alias)

        if raw_entities and entity_registry is not None:
            if raw_entities is True:
                entity_states = [
                    state
                    for state in sorted(
                        self.hass.states.async_all(), key=lambda s: s.entity_id
                    )
                    if async_should_expose(
                        self.hass, conversation.DOMAIN, state.entity_id
                    )
                ]
            elif isinstance(raw_entities, list):
                entity_states = [
                    state
                    for entity_id in sorted(
                        {e for e in raw_entities if isinstance(e, str)}
                    )
                    if async_should_expose(self.hass, conversation.DOMAIN, entity_id)
                    and (state := self.hass.states.get(entity_id)) is not None
                ]
            else:
                entity_states = []
            for state in entity_states:
                entry = entity_registry.async_get(state.entity_id)
                for name in _entity_names(self.hass, state, entry):
                    _add(name)

        return keywords or None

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
                    if ent_entry.hidden_by is None:
                        entity_ids.add(ent_entry.entity_id)
                for dev_entry in dr.async_entries_for_label(dev_reg, label_id):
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
    def _combine_batch_prompt(
        prompt: str | None,
        keywords: list[str] | None,
    ) -> str | None:
        """Build batch transcription prompt, matching Radiance's realtime context format."""
        if not keywords:
            return prompt
        kw_text = ", ".join(keywords)
        if prompt:
            return f"{prompt}\n{kw_text}"
        return kw_text

    def _resolve_batch_prompt(self) -> str | None:
        """Resolve and combine prompt and keywords for batch/prewarm use."""
        return self._combine_batch_prompt(
            self._resolve_prompt(), self._resolve_keywords()
        )

    def _filter_echo(
        self,
        text: str,
        *,
        prompt: str | None,
        keywords: list[str] | None,
        is_partial: bool = False,
    ) -> str:
        """Suppress transcripts that echo back the sent recognition context."""
        if not text or not _is_context_echo(text, prompt=prompt, keywords=keywords):
            return text
        if not is_partial:
            LOGGER.warning(
                "Suppressed likely STT context-echo hallucination for %s: %.120r",
                self.model_id,
                text,
            )
        return ""

    @override
    async def _async_build_prewarm_payload(
        self,
        *,
        device_id: str | None = None,
    ) -> PrewarmPayload | None:
        """Build the ASR context system prompt for prefix-cache pre-warming."""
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
        return PrewarmPayload(system_prompt=self._resolve_batch_prompt() or "")

    def _can_use_realtime(self, metadata: stt.SpeechMetadata) -> bool:
        return (
            bool(self.subentry.data.get(CONF_STREAMING, DEFAULT_STT_STREAMING))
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
            yield await self.async_process_audio_stream(metadata, stream)
            return

        client = self.entry.runtime_data.client
        delay = str(self.subentry.data.get(CONF_STT_DELAY, DEFAULT_STT_DELAY))
        yielded_final = False
        prompt = self._resolve_prompt()
        keywords = self._resolve_keywords()

        try:
            async for event in client.stream_transcription(
                self.model_id,
                stream,
                sample_rate=metadata.sample_rate.value,
                language=self._resolve_language(metadata),
                prompt=prompt,
                keywords=keywords,
                delay=delay,
            ):
                if event.kind == "partial":
                    cleaned = self._filter_echo(
                        event.text,
                        prompt=prompt,
                        keywords=keywords,
                        is_partial=True,
                    )
                    if cleaned:
                        yield stt.PartialSpeechResult(text=cleaned)
                else:
                    yielded_final = True
                    cleaned = self._filter_echo(
                        event.text,
                        prompt=prompt,
                        keywords=keywords,
                    )
                    yield stt.SpeechResult(
                        cleaned,
                        stt.SpeechResultState.SUCCESS,
                    )
        except (RadianceError, HomeAssistantError) as err:
            LOGGER.error("Radiance realtime STT error for %s: %s", self.model_id, err)
            yield stt.SpeechResult(None, stt.SpeechResultState.ERROR)
            return

        if not yielded_final:
            yield stt.SpeechResult("", stt.SpeechResultState.SUCCESS)

    @override
    async def async_process_audio_stream(
        self,
        metadata: stt.SpeechMetadata,
        stream: AsyncIterable[bytes],
    ) -> stt.SpeechResult:
        """Transcribe buffered audio via POST /v1/audio/transcriptions."""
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
        else:
            upload_bytes = raw_data
            filename = f"audio.{metadata.format.value}"
            content_type = f"audio/{metadata.format.value}"

        prompt = self._resolve_prompt()
        keywords = self._resolve_keywords()
        try:
            text = await self.entry.runtime_data.client.transcribe_audio(
                self.model_id,
                upload_bytes,
                filename=filename,
                content_type=content_type,
                language=self._resolve_language(metadata),
                prompt=self._combine_batch_prompt(prompt, keywords),
            )
        except (RadianceError, HomeAssistantError) as err:
            LOGGER.error("Radiance batch STT error for %s: %s", self.model_id, err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        cleaned = self._filter_echo(text, prompt=prompt, keywords=keywords)
        return stt.SpeechResult(cleaned, stt.SpeechResultState.SUCCESS)
