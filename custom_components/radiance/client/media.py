"""Pure media, image sizing, WAV framing, and decision request helpers."""

from __future__ import annotations

import io
import struct
from typing import TYPE_CHECKING, Any
import wave

if TYPE_CHECKING:
    from .models import ModelCapabilities


def parse_size(text: str) -> tuple[int, int]:
    """Parse 'WIDTHxHEIGHT' in any casing or spacing."""
    parts = text.strip().lower().replace("*", "x").split("x")
    if len(parts) != 2:
        raise ValueError('size must be "WIDTHxHEIGHT", such as 1024x1024, or "auto"')
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(
            f'"{text}" is not a size: give WIDTHxHEIGHT, such as 1024x1024'
        ) from None
    if width < 1 or height < 1:
        raise ValueError("each side must be at least 1 pixel")
    return width, height


def snap_size(
    width: int,
    height: int,
    caps: ModelCapabilities | None = None,
) -> tuple[int, int]:
    """Snap (width, height) into a model's declared multiple and pixel-area law."""
    if not width or not height:
        return 0, 0
    mult = (caps.image_size_multiple or 0) if caps else 0
    max_px = (caps.image_max_output_pixels or 0) if caps else 0

    if mult > 1:
        width = max(mult, (width // mult) * mult)
        height = max(mult, (height // mult) * mult)

    if max_px and width * height > max_px:
        scale = (max_px / float(width * height)) ** 0.5
        width = max(1, int(width * scale))
        height = max(1, int(height * scale))
        if mult > 1:
            width = max(mult, (width // mult) * mult)
            height = max(mult, (height // mult) * mult)
        while mult > 1 and width * height > max_px and max(width, height) > mult:
            if width >= height:
                width -= mult
            else:
                height -= mult

    if max_px and width * height > max_px:
        raise ValueError(
            f"{width}x{height} needs {width * height} px, this model makes at most {max_px}"
        )
    return width, height


def normalize_size(
    size: str | None,
    caps: ModelCapabilities | None = None,
) -> str:
    """Return 'auto' or snapped 'WIDTHxHEIGHT'."""
    raw = (size or "auto").strip()
    if raw.lower() == "auto":
        return "auto"
    width, height = parse_size(raw)
    width, height = snap_size(width, height, caps)
    return f"{width}x{height}"


def make_streaming_wav_header(
    sample_rate: int,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Create a 44-byte RIFF/WAVE header with unknown/streaming length (0xFFFFFFFF).

    Browsers and WAV readers treat a data size of 0 literally (failing playback),
    so unknown-length streaming WAV headers mark both RIFF and data chunk sizes
    as 0xFFFFFFFF (matching Radiance's wav_header(-1) and HA's google_cloud TTS).
    """
    byte_rate = sample_rate * channels * sample_width
    block_align = channels * sample_width
    bits_per_sample = sample_width * 8
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        0xFFFFFFFF,
    )


def pcm_to_wav(
    pcm_bytes: bytes,
    sample_rate: int,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw little-endian PCM frames in a complete WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def build_systemone_payload(
    model: str,
    state: Any,
    questions: dict[str, Any],
    images: list[str] | None = None,
) -> dict[str, Any]:
    """Build a /v1/systemone decision request body."""
    payload: dict[str, Any] = {
        "model": model,
        "state": "" if state is None else state,
        "questions": questions,
    }
    if images:
        payload["images"] = images
    return payload
