"""Text-to-Speech platform for Radiance (WS streaming and HTTP batch)."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Any, override

from homeassistant.components.tts import (
    TextToSpeechCommonOption,
    TextToSpeechEntity,
    TTSAudioRequest,
    TTSAudioResponse,
    TtsAudioType,
    Voice,
)
from homeassistant.core import callback
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import template

from .client import RadianceError
from .const import (
    CONF_INSTRUCTIONS,
    CONF_LANGUAGE,
    CONF_MODEL,
    CONF_SPLIT_GRANULARITY,
    CONF_STREAMING,
    CONF_TTS_SPEED,
    CONF_VOICE,
    DEFAULT_SPLIT_GRANULARITY,
    DEFAULT_TTS_SPEED,
    DEFAULT_TTS_STREAMING,
    LOGGER,
    SUBENTRY_TTS,
)
from .entity import RadianceBaseLLMEntity

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Mapping

    from homeassistant.config_entries import ConfigSubentry
    from homeassistant.core import HomeAssistant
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


SUPPORTED_OPTIONS: list[str] = [
    TextToSpeechCommonOption.VOICE,
    TextToSpeechCommonOption.PREFERRED_FORMAT,
    CONF_INSTRUCTIONS,
]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: RadianceConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Radiance TTS entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_TTS:
            continue
        async_add_entities(
            [RadianceTTSEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class RadianceTTSEntity(TextToSpeechEntity, RadianceBaseLLMEntity):
    """Radiance Text-to-Speech entity with low-latency WebSocket streaming."""

    _attr_default_language = "en-US"
    _attr_supported_languages = SUPPORTED_LANGUAGES
    _attr_supported_options = SUPPORTED_OPTIONS

    def __init__(
        self,
        entry: RadianceConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the TTS entity."""
        super().__init__(entry, subentry, model_key=CONF_MODEL)
        self._voices: list[Voice] = []
        self._voices_fetched = False
        self._voices_task: asyncio.Task[None] | None = None
        self._unsub_coordinator: Callable[[], None] | None = None
        card = entry.runtime_data.coordinator.get_model_card(self.model_id)
        if card is not None and card.capabilities.audio_voices:
            self._voices = [Voice(v, v) for v in card.capabilities.audio_voices]

    async def _async_refresh_voices(self) -> None:
        """Fetch library and built-in voices for an already-open TTS model."""
        voices = await self.entry.runtime_data.coordinator.async_get_voices(
            self.model_id
        )
        self._voices_fetched = True
        if voices.all_voices:
            self._voices = [Voice(v, v) for v in voices.all_voices]

    @callback
    def _handle_coordinator_update(self) -> None:
        """Lazily fetch voices once a previously cold TTS model becomes resident."""
        if self._voices_fetched:
            return
        if self._voices_task is not None and not self._voices_task.done():
            return
        if not self.entry.runtime_data.coordinator.is_model_open(self.model_id):
            return
        self._voices_task = self.entry.async_create_task(
            self.hass,
            self._async_refresh_voices(),
            f"radiance_tts_voices_{self.subentry.subentry_id}",
        )

    @override
    async def async_added_to_hass(self) -> None:
        """Populate available voices without waking cold TTS models."""
        await super().async_added_to_hass()
        coordinator = self.entry.runtime_data.coordinator
        if coordinator.is_model_open(self.model_id):
            await self._async_refresh_voices()
        self._unsub_coordinator = coordinator.async_add_listener(
            self._handle_coordinator_update
        )

    @override
    async def async_will_remove_from_hass(self) -> None:
        """Clean up coordinator listener and any in-flight voice fetch."""
        if self._unsub_coordinator is not None:
            self._unsub_coordinator()
            self._unsub_coordinator = None
        if self._voices_task is not None and not self._voices_task.done():
            self._voices_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._voices_task
        await super().async_will_remove_from_hass()

    @property
    def _streaming_enabled(self) -> bool:
        return bool(self.subentry.data.get(CONF_STREAMING, DEFAULT_TTS_STREAMING))

    @override
    def async_supports_streaming_input(self) -> bool:
        """Return whether streaming text input over WS is enabled."""
        return self._streaming_enabled

    @callback
    @override
    def async_get_supported_voices(self, language: str) -> list[Voice] | None:
        """Return discovered voice library and built-in voices."""
        return self._voices or None

    def _render_configured_instructions(self) -> str | None:
        raw = self.subentry.data.get(CONF_INSTRUCTIONS)
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            rendered = template.Template(raw, self.hass).async_render(
                parse_result=False
            )
        except TemplateError as err:
            raise HomeAssistantError(
                f"Error rendering Radiance TTS instructions template: {err}"
            ) from err
        text = str(rendered).strip()
        return text or None

    @property
    @override
    def default_options(self) -> Mapping[str, Any]:
        """Return default TTS options, including rendered instructions for caching."""
        opts: dict[str, Any] = {
            TextToSpeechCommonOption.PREFERRED_FORMAT: "wav",
        }
        configured_voice = self.subentry.data.get(CONF_VOICE)
        if isinstance(configured_voice, str) and configured_voice.strip():
            opts[TextToSpeechCommonOption.VOICE] = configured_voice.strip()
        elif self._voices:
            opts[TextToSpeechCommonOption.VOICE] = self._voices[0].voice_id
        try:
            if instructions := self._render_configured_instructions():
                opts[CONF_INSTRUCTIONS] = instructions
        except HomeAssistantError as err:
            LOGGER.warning("Skipping invalid TTS instructions template: %s", err)
        return opts

    def _resolve_voice(self, options: Mapping[str, Any]) -> str | None:
        voice = options.get(TextToSpeechCommonOption.VOICE) or self.subentry.data.get(
            CONF_VOICE
        )
        if isinstance(voice, str) and voice.strip():
            return voice.strip()
        return None

    def _resolve_instructions(self, options: Mapping[str, Any]) -> str | None:
        if CONF_INSTRUCTIONS in options:
            instr = options[CONF_INSTRUCTIONS]
            if isinstance(instr, str) and instr.strip():
                return instr.strip()
            return None
        return self._render_configured_instructions()

    def _resolve_speed(self) -> float | None:
        raw = self.subentry.data.get(CONF_TTS_SPEED, DEFAULT_TTS_SPEED)
        speed = float(raw) if raw is not None else DEFAULT_TTS_SPEED
        return None if speed == 1.0 else speed

    def _resolve_split_granularity(self) -> str:
        return str(
            self.subentry.data.get(CONF_SPLIT_GRANULARITY, DEFAULT_SPLIT_GRANULARITY)
        )

    @override
    async def async_stream_tts_audio(
        self, request: TTSAudioRequest
    ) -> TTSAudioResponse:
        """Stream LLM text deltas over WS /v1/audio/speech/stream into WAV audio."""
        if not self._streaming_enabled:
            return await super().async_stream_tts_audio(request)

        client = self.entry.runtime_data.client
        model = self.model_id
        voice = self._resolve_voice(request.options)
        instructions = self._resolve_instructions(request.options)
        split_granularity = self._resolve_split_granularity()
        speed = self._resolve_speed()

        async def _data_gen() -> AsyncGenerator[bytes]:
            try:
                async for chunk in client.stream_speech(
                    model,
                    request.message_gen,
                    voice=voice,
                    instructions=instructions,
                    split_granularity=split_granularity,
                    speed=speed,
                    wrap_wav=True,
                ):
                    yield chunk
            except RadianceError as err:
                raise HomeAssistantError(
                    f"Radiance streaming TTS failed: {err.message}"
                ) from err

        return TTSAudioResponse("wav", _data_gen())

    @override
    async def async_get_tts_audio(
        self, message: str, language: str, options: dict[str, Any]
    ) -> TtsAudioType:
        """Synthesize complete WAV audio via POST /v1/audio/speech."""
        client = self.entry.runtime_data.client
        configured_lang = self.subentry.data.get(CONF_LANGUAGE)
        lang_param = (
            configured_lang.strip()
            if isinstance(configured_lang, str) and configured_lang.strip()
            else None
        )
        try:
            audio_bytes = await client.synthesize_speech(
                self.model_id,
                message,
                voice=self._resolve_voice(options),
                instructions=self._resolve_instructions(options),
                language=lang_param,
                speed=self._resolve_speed(),
                split_granularity=self._resolve_split_granularity(),
                response_format="wav",
            )
        except RadianceError as err:
            raise HomeAssistantError(f"Radiance TTS failed: {err.message}") from err

        return "wav", audio_bytes
