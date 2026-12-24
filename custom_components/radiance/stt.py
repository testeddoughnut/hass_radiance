"""Speech-to-Text platform for Radiance (WS realtime streaming and HTTP batch)."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from homeassistant.components import conversation, stt
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import (
    area_registry as ar,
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
    CONF_STT_PRESEED_AREAS_FLOORS,
    CONF_STT_PRESEED_EXPOSED_ENTITIES,
    CONF_STT_PRESEED_PERSONS,
    CONF_STT_PROMPT,
    DEFAULT_STT_DELAY,
    DEFAULT_STT_PRESEED_AREAS_FLOORS,
    DEFAULT_STT_PRESEED_EXPOSED_ENTITIES,
    DEFAULT_STT_PRESEED_PERSONS,
    DEFAULT_STT_STREAMING,
    LOGGER,
    SUBENTRY_STT,
)
from .entity import PrewarmPayload, RadiancePrewarmEntity

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterable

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
        configured = self.subentry.data.get(CONF_LANGUAGE)
        if isinstance(configured, str) and configured.strip():
            val = configured.strip()
            return None if val.lower() == "auto" else val
        if metadata.language:
            return metadata.language.split("-", 1)[0]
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

        preseed_persons = bool(
            self.subentry.data.get(
                CONF_STT_PRESEED_PERSONS, DEFAULT_STT_PRESEED_PERSONS
            )
        )
        preseed_areas = bool(
            self.subentry.data.get(
                CONF_STT_PRESEED_AREAS_FLOORS, DEFAULT_STT_PRESEED_AREAS_FLOORS
            )
        )
        preseed_entities = bool(
            self.subentry.data.get(
                CONF_STT_PRESEED_EXPOSED_ENTITIES,
                DEFAULT_STT_PRESEED_EXPOSED_ENTITIES,
            )
        )

        entity_registry = (
            er.async_get(self.hass) if (preseed_persons or preseed_entities) else None
        )

        if preseed_persons and entity_registry is not None:
            for state in sorted(
                self.hass.states.async_all("person"), key=lambda s: s.entity_id
            ):
                entry = entity_registry.async_get(state.entity_id)
                for name in _entity_names(self.hass, state, entry):
                    _add(name)

        if preseed_areas:
            for floor in sorted(
                fr.async_get(self.hass).async_list_floors(),
                key=lambda f: f.floor_id,
            ):
                _add(floor.name)
                for alias in sorted(floor.aliases):
                    _add(alias)
            for area in sorted(
                ar.async_get(self.hass).async_list_areas(),
                key=lambda a: a.id,
            ):
                _add(area.name)
                for alias in sorted(area.aliases):
                    _add(alias)

        if preseed_entities and entity_registry is not None:
            for state in sorted(
                self.hass.states.async_all(), key=lambda s: s.entity_id
            ):
                if not async_should_expose(
                    self.hass, conversation.DOMAIN, state.entity_id
                ):
                    continue
                entry = entity_registry.async_get(state.entity_id)
                for name in _entity_names(self.hass, state, entry):
                    _add(name)

        return keywords or None

    def _resolve_batch_prompt(self) -> str | None:
        """Build batch transcription prompt, matching Radiance's realtime context format."""
        prompt = self._resolve_prompt()
        keywords = self._resolve_keywords()
        if not keywords:
            return prompt
        kw_text = ", ".join(keywords)
        if prompt:
            return f"{prompt}\n{kw_text}"
        return kw_text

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

        try:
            async for event in client.stream_transcription(
                self.model_id,
                stream,
                sample_rate=metadata.sample_rate.value,
                language=self._resolve_language(metadata),
                prompt=self._resolve_prompt(),
                keywords=self._resolve_keywords(),
                delay=delay,
            ):
                if event.kind == "partial":
                    yield stt.PartialSpeechResult(text=event.text)
                else:
                    yielded_final = True
                    yield stt.SpeechResult(
                        event.text,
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

        try:
            text = await self.entry.runtime_data.client.transcribe_audio(
                self.model_id,
                upload_bytes,
                filename=filename,
                content_type=content_type,
                language=self._resolve_language(metadata),
                prompt=self._resolve_batch_prompt(),
            )
        except (RadianceError, HomeAssistantError) as err:
            LOGGER.error("Radiance batch STT error for %s: %s", self.model_id, err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)
