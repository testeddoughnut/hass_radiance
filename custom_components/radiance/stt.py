"""Speech-to-Text platform for Radiance (WS realtime streaming and HTTP batch)."""

from __future__ import annotations

from collections.abc import Mapping
from difflib import SequenceMatcher
import logging
import re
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
from jinja2 import (
    Environment as JinjaEnvironment,
    TemplateSyntaxError,
    meta as jinja_meta,
)

from .client import RadianceError, pcm_to_wav
from .const import (
    CONF_LANGUAGE,
    CONF_MODEL,
    CONF_STREAMING,
    CONF_STT_DELAY,
    CONF_STT_KEYWORDS,
    CONF_STT_LANGUAGE_MODE,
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


_WORD_RE = re.compile(r"\w+", re.UNICODE)
_LIST_SEP_RE = re.compile(r"^[\s,.;:?!\-\u2013\u2014]+$")
_LIST_PUNCT_CHARS = frozenset(",;.:?!\n-\u2013\u2014")
_TERMINAL_PUNCT_RE = re.compile(r"^[.!?…]+$")
_JINJA_ENV = JinjaEnvironment()
_MIN_PROMPT_ECHO_WORDS = 4
_MIN_CONTEXT_SLICE_WORDS = 6
_MIN_ORDERED_KEYWORD_HITS = 3
_MIN_ORDERED_KEYWORD_WORDS = 4
_ECHO_MATCH_RATIO = 0.85
_CONTEXT_SPAN_RATIO = 0.70


def _normalize_words(text: str) -> list[str]:
    """Return lowercased word tokens for context-echo comparison."""
    return _WORD_RE.findall(text.casefold())


def _template_uses_variable(raw: str, name: str) -> bool:
    """Return True if a Jinja template references the given top-level variable."""
    try:
        ast = _JINJA_ENV.parse(raw)
    except TemplateSyntaxError:
        return False
    return name in jinja_meta.find_undeclared_variables(ast)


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


def _strip_trailing_keyword_echo(
    text: str,
    *,
    keywords: list[str] | None,
) -> str:
    """Trim a trailing punctuation-only run of >= 3 ordered keywords from a transcript.

    Catches partial copy-continuation hallucinations (for example,
    "What's the status of the Coolertron 3000, Alice Smith, J. Bob Smith?")
    where an autoregressive ASR model appends subsequent keywords from the
    recognition list after matching a spoken term, without discarding the real
    utterance.
    """
    if not text or not keywords:
        return text

    kw_word_lists = [words for kw in keywords if (words := _normalize_words(kw))]
    if len(kw_word_lists) < _MIN_ORDERED_KEYWORD_HITS:
        return text

    matches = list(_WORD_RE.finditer(text))
    if not matches:
        return text
    words = [m.group(0).casefold() for m in matches]
    n_tok = len(words)

    memo: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}

    def _best_chain(end_tok: int, max_kw_idx: int) -> tuple[tuple[int, int], ...]:
        state = (end_tok, max_kw_idx)
        if state in memo:
            return memo[state]
        best: tuple[tuple[int, int], ...] = ()
        for k_idx in range(max_kw_idx, -1, -1):
            kw_words = kw_word_lists[k_idx]
            k_len = len(kw_words)
            start_tok = end_tok - k_len
            if start_tok < 0 or words[start_tok:end_tok] != kw_words:
                continue
            cand: tuple[tuple[int, int], ...] = ((start_tok, end_tok),)
            if start_tok > 0 and k_idx > 0:
                gap = text[matches[start_tok - 1].end() : matches[start_tok].start()]
                if _LIST_SEP_RE.match(gap) and any(
                    ch in _LIST_PUNCT_CHARS for ch in gap
                ):
                    prefix_chain = _best_chain(start_tok, k_idx - 1)
                    if prefix_chain:
                        cand = (*prefix_chain, (start_tok, end_tok))
            if len(cand) > len(best):
                best = cand
        memo[state] = best
        return best

    chain = _best_chain(n_tok, len(kw_word_lists) - 1)
    if len(chain) < _MIN_ORDERED_KEYWORD_HITS:
        return text

    anchor_start, anchor_end = chain[0]
    if anchor_start == 0:
        return text

    trimmed = text[: matches[anchor_end - 1].end()].rstrip()
    anchor_gap = text[
        matches[anchor_end - 1].end() : matches[anchor_end].start()
    ].strip()
    if anchor_gap and _TERMINAL_PUNCT_RE.match(anchor_gap):
        return trimmed + anchor_gap

    tail_punct = text[matches[-1].end() :].strip()
    if (
        tail_punct
        and _TERMINAL_PUNCT_RE.match(tail_punct)
        and not trimmed.endswith((".", "!", "?", "…"))
    ):
        trimmed += tail_punct
    return trimmed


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

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the STT entity."""
        super().__init__(entry, subentry, model_key=CONF_MODEL)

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

    def _filter_echo(
        self,
        text: str,
        *,
        prompt: str | None,
        keywords: list[str] | None,
        is_partial: bool = False,
    ) -> str:
        """Suppress full context echoes and trim trailing keyword continuations."""
        if not text:
            return text
        if _is_context_echo(text, prompt=prompt, keywords=keywords):
            if not is_partial:
                LOGGER.warning(
                    "Suppressed likely STT context-echo hallucination for %s: %.120r",
                    self.model_id,
                    text,
                )
            elif self._debug_log_responses and LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    "Suppressed partial STT context-echo for %s (model=%s): %.120r",
                    self.entity_id,
                    self.model_id,
                    text,
                )
            return ""
        trimmed = _strip_trailing_keyword_echo(text, keywords=keywords)
        if trimmed != text:
            if not is_partial:
                LOGGER.warning(
                    "Trimmed likely STT trailing keyword-echo hallucination for %s: %.120r -> %.120r",
                    self.model_id,
                    text,
                    trimmed,
                )
            elif self._debug_log_responses and LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    "Trimmed partial STT keyword-echo for %s (model=%s): %.120r -> %.120r",
                    self.entity_id,
                    self.model_id,
                    text,
                    trimmed,
                )
        return trimmed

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
        return PrewarmPayload(system_prompt=self._resolve_context_prompt() or "")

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
            LOGGER.debug(
                "STT %s using batch HTTP fallback (streaming=%s, format=%s, codec=%s, "
                "bit_rate=%s, channel=%s)",
                self.entity_id,
                bool(self.subentry.data.get(CONF_STREAMING, DEFAULT_STT_STREAMING)),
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
                    if LOGGER.isEnabledFor(logging.DEBUG):
                        duration_ms = round((time.perf_counter() - started) * 1000)
                        LOGGER.debug(
                            "Radiance realtime STT completed for %s (model=%s, "
                            "duration_ms=%d, chars=%d)",
                            self.entity_id,
                            self.model_id,
                            duration_ms,
                            len(cleaned),
                        )
                        if self._debug_log_responses:
                            LOGGER.debug(
                                "Radiance realtime STT transcript for %s (model=%s): %r",
                                self.entity_id,
                                self.model_id,
                                cleaned,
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
        """Transcribe buffered audio via POST /v1/audio/transcriptions."""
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
        else:
            upload_bytes = raw_data
            filename = f"audio.{metadata.format.value}"
            content_type = f"audio/{metadata.format.value}"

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

        cleaned = self._filter_echo(text, prompt=prompt, keywords=keywords)
        if LOGGER.isEnabledFor(logging.DEBUG):
            duration_ms = round((time.perf_counter() - started) * 1000)
            LOGGER.debug(
                "Radiance batch STT completed for %s (model=%s, duration_ms=%d, chars=%d)",
                self.entity_id,
                self.model_id,
                duration_ms,
                len(cleaned),
            )
            if self._debug_log_responses:
                LOGGER.debug(
                    "Radiance batch STT transcript for %s (model=%s): %r",
                    self.entity_id,
                    self.model_id,
                    cleaned,
                )
        return stt.SpeechResult(cleaned, stt.SpeechResultState.SUCCESS)
