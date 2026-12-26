"""Text-to-Speech platform for Radiance (WS streaming and HTTP batch)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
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
    CONF_VOICE,
    DEFAULT_SPLIT_GRANULARITY,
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

    # SpeechManager._async_get_tts_audio requires entity.name to be non-None,
    # matching HA Core's subentry-based TTS entities (openai_conversation, litellm).
    _attr_has_entity_name = False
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
        self._attr_name = subentry.title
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
        LOGGER.debug(
            "Discovered %d voices for Radiance TTS %s (model=%s)",
            len(self._voices),
            self.entity_id,
            self.model_id,
        )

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
            LOGGER.debug(
                "TTS %s using batch HTTP mode (streaming disabled)",
                self.entity_id,
            )
            return await super().async_stream_tts_audio(request)

        client = self.entry.runtime_data.client
        model = self.model_id
        voice = self._resolve_voice(request.options)
        instructions = self._resolve_instructions(request.options)
        split_granularity = self._resolve_split_granularity()
        log_prompts = self._debug_log_prompts
        debug_enabled = LOGGER.isEnabledFor(logging.DEBUG)

        if debug_enabled:
            LOGGER.debug(
                "Radiance streaming TTS request for %s (model=%s, voice=%s, "
                "split_granularity=%s, has_instructions=%s)",
                self.entity_id,
                model,
                voice,
                split_granularity,
                bool(instructions),
            )
            if log_prompts:
                LOGGER.debug(
                    "Radiance streaming TTS instructions for %s (model=%s): %s",
                    self.entity_id,
                    model,
                    instructions if instructions is not None else "<none>",
                )

        logged_text_parts: list[str] = []
        message_gen = request.message_gen
        if debug_enabled and log_prompts:

            async def _tee_text() -> AsyncGenerator[str]:
                async for text_chunk in request.message_gen:
                    logged_text_parts.append(text_chunk)
                    yield text_chunk

            message_gen = _tee_text()

        async def _data_gen() -> AsyncGenerator[bytes]:
            started = time.perf_counter()
            ttfa_ms: int | None = None
            total_bytes = 0
            try:
                async for chunk in client.stream_speech(
                    model,
                    message_gen,
                    voice=voice,
                    instructions=instructions,
                    split_granularity=split_granularity,
                    wrap_wav=True,
                ):
                    if ttfa_ms is None and chunk:
                        ttfa_ms = round((time.perf_counter() - started) * 1000)
                    total_bytes += len(chunk)
                    yield chunk
            except RadianceError as err:
                raise HomeAssistantError(
                    f"Radiance streaming TTS failed: {err.message}"
                ) from err
            finally:
                if LOGGER.isEnabledFor(logging.DEBUG):
                    duration_ms = round((time.perf_counter() - started) * 1000)
                    LOGGER.debug(
                        "Radiance streaming TTS completed for %s (model=%s, "
                        "ttfa_ms=%s, duration_ms=%d, bytes=%d)",
                        self.entity_id,
                        model,
                        ttfa_ms,
                        duration_ms,
                        total_bytes,
                    )
                    if log_prompts and logged_text_parts:
                        LOGGER.debug(
                            "Radiance streaming TTS text for %s (model=%s): %s",
                            self.entity_id,
                            model,
                            "".join(logged_text_parts),
                        )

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
        voice = self._resolve_voice(options)
        instructions = self._resolve_instructions(options)
        split_granularity = self._resolve_split_granularity()
        started = time.perf_counter()

        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                "Radiance batch TTS request for %s (model=%s, voice=%s, language=%s, "
                "split_granularity=%s, text_chars=%d, has_instructions=%s)",
                self.entity_id,
                self.model_id,
                voice,
                lang_param,
                split_granularity,
                len(message),
                bool(instructions),
            )
            if self._debug_log_prompts:
                LOGGER.debug(
                    "Radiance batch TTS prompt for %s (model=%s, instructions=%r): %s",
                    self.entity_id,
                    self.model_id,
                    instructions,
                    message,
                )

        try:
            audio_bytes = await client.synthesize_speech(
                self.model_id,
                message,
                voice=voice,
                instructions=instructions,
                language=lang_param,
                split_granularity=split_granularity,
                response_format="wav",
            )
        except RadianceError as err:
            raise HomeAssistantError(f"Radiance TTS failed: {err.message}") from err

        if LOGGER.isEnabledFor(logging.DEBUG):
            duration_ms = round((time.perf_counter() - started) * 1000)
            LOGGER.debug(
                "Radiance batch TTS completed for %s (model=%s, duration_ms=%d, bytes=%d)",
                self.entity_id,
                self.model_id,
                duration_ms,
                len(audio_bytes),
            )

        return "wav", audio_bytes
