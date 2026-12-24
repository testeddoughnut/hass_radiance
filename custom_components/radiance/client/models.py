"""Typed data models for Radiance HTTP, SSE, and WebSocket responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


def _opt_str(data: dict[str, Any], key: str) -> str | None:
    val = data.get(key)
    return val if isinstance(val, str) else None


def _opt_int(data: dict[str, Any], key: str) -> int | None:
    val = data.get(key)
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    return None


def _opt_float(data: dict[str, Any], key: str) -> float | None:
    val = data.get(key)
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _opt_bool(data: dict[str, Any], key: str) -> bool | None:
    val = data.get(key)
    return val if isinstance(val, bool) else None


def _str_list(data: dict[str, Any], key: str) -> list[str]:
    val = data.get(key)
    if not isinstance(val, list):
        return []
    return [item for item in val if isinstance(item, str)]


@dataclass(slots=True)
class ServerVersion:
    """Response from GET /version."""

    version: str
    engine: str = "radiance"
    abi_version: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServerVersion:
        """Parse /version JSON."""
        return cls(
            version=str(data.get("version", "unknown")),
            engine=str(data.get("engine", "radiance")),
            abi_version=_opt_int(data, "abi_version"),
        )


RESIDENT_STATES = frozenset({"resident", "open"})


@dataclass(slots=True)
class HealthStatus:
    """Response from GET /health."""

    status: str
    model: str | None = None
    in_flight: int = 0
    queue_cap: int | None = None
    models: dict[str, str] = field(default_factory=dict)

    @property
    def is_ok(self) -> bool:
        """Return True if the server reports healthy status."""
        return self.status.lower() in ("ok", "healthy", "ready")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HealthStatus:
        """Parse /health JSON."""
        raw_models = data.get("models")
        models = (
            {str(k): str(v) for k, v in raw_models.items()}
            if isinstance(raw_models, dict)
            else {}
        )
        return cls(
            status=str(data.get("status", "unknown")),
            model=_opt_str(data, "model"),
            in_flight=_opt_int(data, "in_flight") or 0,
            queue_cap=_opt_int(data, "queue_cap"),
            models=models,
        )


@dataclass(slots=True)
class LoadProgress:
    """Progress of an in-flight model load."""

    phase: str
    read_bytes: int | None = None
    total_bytes: int | None = None

    @property
    def percent(self) -> float | None:
        """Return read progress percentage if available."""
        if (
            self.read_bytes is not None
            and self.total_bytes is not None
            and self.total_bytes > 0
        ):
            return round(min(100.0, (self.read_bytes / self.total_bytes) * 100.0), 1)
        return None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoadProgress:
        """Parse load_progress object."""
        return cls(
            phase=str(data.get("phase", "")),
            read_bytes=_opt_int(data, "read_bytes"),
            total_bytes=_opt_int(data, "total_bytes"),
        )


@dataclass(slots=True)
class ModelCapabilities:
    """Capabilities reported on a Radiance /v1/models card."""

    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_known(self) -> bool:
        """Return True when the server has reported capability fields."""
        return bool(self.raw)

    @property
    def chat(self) -> bool:
        return bool(self.raw.get("chat"))

    @property
    def tools(self) -> bool:
        return bool(self.raw.get("tools"))

    @property
    def reasoning(self) -> bool:
        return bool(self.raw.get("reasoning"))

    @property
    def reasoning_efforts(self) -> list[str] | None:
        val = self.raw.get("reasoning_efforts")
        if not isinstance(val, list):
            return None
        return [item for item in val if isinstance(item, str)]

    @property
    def grammar(self) -> bool:
        return bool(self.raw.get("grammar"))

    @property
    def documents(self) -> bool:
        return bool(self.raw.get("documents"))

    @property
    def image_input(self) -> bool:
        return bool(self.raw.get("image"))

    @property
    def video_input(self) -> bool:
        return bool(self.raw.get("video"))

    @property
    def audio_input(self) -> bool:
        return bool(self.raw.get("audio"))

    @property
    def image_generation(self) -> bool:
        return bool(self.raw.get("image_generation"))

    @property
    def image_edit(self) -> bool:
        return bool(self.raw.get("image_edit"))

    @property
    def image_edit_mask(self) -> bool:
        return bool(self.raw.get("image_edit_mask"))

    @property
    def image_max_ref_images(self) -> int | None:
        return _opt_int(self.raw, "image_max_ref_images")

    @property
    def image_size_multiple(self) -> int | None:
        return _opt_int(self.raw, "image_size_multiple")

    @property
    def image_max_output_pixels(self) -> int | None:
        return _opt_int(self.raw, "image_max_output_pixels")

    @property
    def image_default_size(self) -> str | None:
        return _opt_str(self.raw, "image_default_size")

    @property
    def image_default_steps(self) -> int | None:
        return _opt_int(self.raw, "image_default_steps")

    @property
    def image_fixed_steps(self) -> int | None:
        return _opt_int(self.raw, "image_fixed_steps")

    @property
    def image_negative_prompt(self) -> bool | None:
        return _opt_bool(self.raw, "image_negative_prompt")

    @property
    def image_transparent(self) -> bool:
        return bool(self.raw.get("image_transparent"))

    @property
    def audio_generation(self) -> bool:
        return bool(self.raw.get("audio_generation"))

    @property
    def audio_kind(self) -> str | None:
        return _opt_str(self.raw, "audio_kind")

    @property
    def is_tts(self) -> bool:
        """Return True when the model is a speech generation (TTS) model."""
        return self.audio_generation and self.audio_kind in (None, "speech")

    @property
    def audio_voice(self) -> bool:
        return bool(self.raw.get("audio_voice"))

    @property
    def audio_voices(self) -> list[str]:
        return _str_list(self.raw, "audio_voices")

    @property
    def audio_voice_free(self) -> bool:
        return bool(self.raw.get("audio_voice_free"))

    @property
    def audio_voice_library(self) -> bool:
        return bool(self.raw.get("audio_voice_library"))

    @property
    def audio_instructions(self) -> bool:
        return bool(self.raw.get("audio_instructions"))

    @property
    def audio_instructions_required(self) -> bool:
        return bool(self.raw.get("audio_instructions_required"))

    @property
    def audio_response_formats(self) -> list[str]:
        return _str_list(self.raw, "audio_response_formats")

    @property
    def audio_transcription(self) -> bool:
        """Return True if upstream Radiance declares audio_transcription."""
        return bool(self.raw.get("audio_transcription"))

    @property
    def audio_realtime(self) -> bool:
        """Return True if upstream Radiance declares audio_realtime."""
        return bool(self.raw.get("audio_realtime"))

    @property
    def audio_transcription_languages(self) -> list[str]:
        return _str_list(self.raw, "audio_transcription_languages")

    @property
    def decision(self) -> str | None:
        return _opt_str(self.raw, "decision")

    @property
    def embedding(self) -> bool:
        return bool(self.raw.get("embedding"))

    @property
    def rerank(self) -> bool:
        return bool(self.raw.get("rerank"))

    @property
    def classify(self) -> bool:
        return bool(self.raw.get("classify"))

    @property
    def loras(self) -> bool:
        return bool(self.raw.get("loras"))


@dataclass(slots=True)
class ModelCard:
    """One model card returned by GET /v1/models."""

    id: str
    state: str | None = None
    max_model_len: int | None = None
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)
    metadata: dict[str, Any] = field(default_factory=dict)
    request_defaults: dict[str, Any] = field(default_factory=dict)
    pool: list[str] = field(default_factory=list)
    routes_to: str | None = None
    load_progress: LoadProgress | None = None
    parent: str | None = None
    owned_by: str = "radiance"

    @property
    def display_name(self) -> str:
        """Return operator-supplied display_name metadata or the model ID."""
        name = self.metadata.get("display_name")
        return name if isinstance(name, str) and name.strip() else self.id

    @property
    def is_resident(self) -> bool:
        """Return True if the model is currently resident/open in VRAM."""
        return self.state in RESIDENT_STATES

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelCard:
        """Parse a model object from /v1/models."""
        raw_caps = data.get("capabilities")
        caps = (
            ModelCapabilities(dict(raw_caps))
            if isinstance(raw_caps, dict)
            else ModelCapabilities()
        )
        raw_meta = data.get("metadata")
        meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        raw_defs = data.get("request_defaults")
        defs = dict(raw_defs) if isinstance(raw_defs, dict) else {}
        raw_prog = data.get("load_progress")
        prog = LoadProgress.from_dict(raw_prog) if isinstance(raw_prog, dict) else None
        return cls(
            id=str(data.get("id", "")),
            state=_opt_str(data, "state"),
            max_model_len=_opt_int(data, "max_model_len"),
            capabilities=caps,
            metadata=meta,
            request_defaults=defs,
            pool=_str_list(data, "pool"),
            routes_to=_opt_str(data, "routes_to"),
            load_progress=prog,
            parent=_opt_str(data, "parent"),
            owned_by=str(data.get("owned_by", "radiance")),
        )


@dataclass(slots=True)
class FleetCard:
    """One GPU accelerator entry from GET /admin/fleet."""

    card: int
    name: str | None = None
    vram_bytes: int | None = None
    free_bytes: int | None = None
    used_bytes: int | None = None
    process_bytes: int | None = None
    busy: float | None = None
    mem_busy: float | None = None
    power_w: float | None = None
    temp_c: float | None = None
    temp_mem_c: float | None = None
    fan_pct: float | None = None
    sclk_mhz: float | None = None
    mclk_mhz: float | None = None
    queues: int | None = None
    queues_idle: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FleetCard:
        """Parse one card object from /admin/fleet."""
        return cls(
            card=_opt_int(data, "card") or 0,
            name=_opt_str(data, "name"),
            vram_bytes=_opt_int(data, "vram_bytes"),
            free_bytes=_opt_int(data, "free_bytes"),
            used_bytes=_opt_int(data, "used_bytes"),
            process_bytes=_opt_int(data, "process_bytes"),
            busy=_opt_float(data, "busy"),
            mem_busy=_opt_float(data, "mem_busy"),
            power_w=_opt_float(data, "power_w"),
            temp_c=_opt_float(data, "temp_c"),
            temp_mem_c=_opt_float(data, "temp_mem_c"),
            fan_pct=_opt_float(data, "fan_pct"),
            sclk_mhz=_opt_float(data, "sclk_mhz"),
            mclk_mhz=_opt_float(data, "mclk_mhz"),
            queues=_opt_int(data, "queues"),
            queues_idle=_opt_int(data, "queues_idle"),
        )


@dataclass(slots=True)
class FleetModel:
    """One model row from GET /admin/fleet."""

    id: str
    state: str
    aliases: list[str] = field(default_factory=list)
    priority: int | None = None
    pinned: bool = False
    tp: int | None = None
    cards: list[int] = field(default_factory=list)
    in_flight: int = 0
    waiting: int = 0
    loads: int = 0
    unloads: int = 0
    parks: int = 0
    restores: int = 0
    vram_bytes_per_card: int | None = None
    host_bytes: int | None = None
    error: str | None = None
    error_code: str | None = None
    load_progress: LoadProgress | None = None
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)

    @property
    def load_generation(self) -> tuple[int, int]:
        """Return (loads, restores) tuple for detecting reloads/restores."""
        return (self.loads, self.restores)

    @property
    def is_resident(self) -> bool:
        """Return True if the model is currently resident/open."""
        return self.state in RESIDENT_STATES

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FleetModel:
        """Parse one model object from /admin/fleet."""
        raw_cards = data.get("cards")
        cards = (
            [c for c in raw_cards if isinstance(c, int) and not isinstance(c, bool)]
            if isinstance(raw_cards, list)
            else []
        )
        raw_caps = data.get("capabilities")
        caps = (
            ModelCapabilities(dict(raw_caps))
            if isinstance(raw_caps, dict)
            else ModelCapabilities()
        )
        raw_prog = data.get("load_progress")
        prog = LoadProgress.from_dict(raw_prog) if isinstance(raw_prog, dict) else None
        return cls(
            id=str(data.get("id", "")),
            state=str(data.get("state", "unknown")),
            aliases=_str_list(data, "aliases"),
            priority=_opt_int(data, "priority"),
            pinned=bool(data.get("pinned", False)),
            tp=_opt_int(data, "tp"),
            cards=cards,
            in_flight=_opt_int(data, "in_flight") or 0,
            waiting=_opt_int(data, "waiting") or 0,
            loads=_opt_int(data, "loads") or 0,
            unloads=_opt_int(data, "unloads") or 0,
            parks=_opt_int(data, "parks") or 0,
            restores=_opt_int(data, "restores") or 0,
            vram_bytes_per_card=_opt_int(data, "vram_bytes_per_card"),
            host_bytes=_opt_int(data, "host_bytes"),
            error=_opt_str(data, "error"),
            error_code=_opt_str(data, "error_code"),
            load_progress=prog,
            capabilities=caps,
        )


@dataclass(slots=True)
class FleetStatus:
    """Response from GET /admin/fleet."""

    version: str
    uptime_s: float
    models: list[FleetModel] = field(default_factory=list)
    cards: list[FleetCard] = field(default_factory=list)
    host: dict[str, Any] = field(default_factory=dict)
    warm_up: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FleetStatus:
        """Parse /admin/fleet JSON."""
        raw_models = data.get("models")
        models = [
            FleetModel.from_dict(m)
            for m in (raw_models if isinstance(raw_models, list) else [])
            if isinstance(m, dict)
        ]
        raw_cards = data.get("cards")
        cards = [
            FleetCard.from_dict(c)
            for c in (raw_cards if isinstance(raw_cards, list) else [])
            if isinstance(c, dict)
        ]
        raw_host = data.get("host")
        raw_warm = data.get("warm_up")
        return cls(
            version=str(data.get("version", "unknown")),
            uptime_s=_opt_float(data, "uptime_s") or 0.0,
            models=models,
            cards=cards,
            host=dict(raw_host) if isinstance(raw_host, dict) else {},
            warm_up=dict(raw_warm) if isinstance(raw_warm, dict) else {},
        )


@dataclass(slots=True)
class AudioVoices:
    """Response from GET /v1/audio/voices."""

    voices: list[str] = field(default_factory=list)
    builtin: list[str] = field(default_factory=list)

    @property
    def all_voices(self) -> list[str]:
        """Return library voices followed by non-shadowed built-in voices."""
        seen = set(self.voices)
        return [*self.voices, *(v for v in self.builtin if v not in seen)]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioVoices:
        """Parse /v1/audio/voices JSON."""
        return cls(
            voices=_str_list(data, "voices"),
            builtin=_str_list(data, "builtin"),
        )


@dataclass(slots=True)
class ToolCallDelta:
    """Incremental tool call fragment from a streaming chat chunk."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str | None = None


@dataclass(slots=True)
class ChatUsage:
    """Token usage reported on chat completions."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatUsage:
        """Parse usage object."""
        prompt_details = data.get("prompt_tokens_details")
        comp_details = data.get("completion_tokens_details")
        cached = (
            _opt_int(prompt_details, "cached_tokens") or 0
            if isinstance(prompt_details, dict)
            else 0
        )
        reasoning = (
            _opt_int(comp_details, "reasoning_tokens") or 0
            if isinstance(comp_details, dict)
            else 0
        )
        return cls(
            prompt_tokens=_opt_int(data, "prompt_tokens") or 0,
            completion_tokens=_opt_int(data, "completion_tokens") or 0,
            total_tokens=_opt_int(data, "total_tokens") or 0,
            cached_tokens=cached,
            reasoning_tokens=reasoning,
        )


@dataclass(slots=True)
class ChatStreamChunk:
    """Parsed chunk from a streaming /v1/chat/completions response."""

    role: str | None = None
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCallDelta] = field(default_factory=list)
    finish_reason: str | None = None
    usage: ChatUsage | None = None
    model: str | None = None


@dataclass(slots=True)
class ChatCompletionResponse:
    """Parsed non-streaming /v1/chat/completions response."""

    content: str
    reasoning_content: str | None = None
    finish_reason: str | None = None
    model: str | None = None
    usage: ChatUsage | None = None


@dataclass(slots=True)
class GeneratedImage:
    """One image returned by /v1/images/generations or /v1/images/edits."""

    b64_json: str
    revised_prompt: str | None = None


@dataclass(slots=True)
class RealtimeTranscriptEvent:
    """Event emitted by streaming /v1/realtime transcription."""

    kind: Literal["partial", "completed"]
    text: str
    item_id: str | None = None
