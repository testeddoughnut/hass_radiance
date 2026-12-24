"""Unit tests for media, image sizing, WAV framing, and SystemOne helpers."""

from __future__ import annotations

import io
import struct
import wave

import pytest

from custom_components.radiance.client import (
    ModelCapabilities,
    build_systemone_payload,
    make_streaming_wav_header,
    normalize_base_url,
    normalize_size,
    parse_size,
    pcm_to_wav,
    snap_size,
)


def test_normalize_base_url() -> None:
    assert normalize_base_url("http://localhost:8000/") == "http://localhost:8000"
    assert normalize_base_url("http://localhost:8000/v1/") == "http://localhost:8000"
    assert (
        normalize_base_url("https://rad.local:8443/prefix/v1")
        == "https://rad.local:8443/prefix"
    )
    with pytest.raises(ValueError, match="Invalid Radiance URL"):
        normalize_base_url("localhost:8000")
    with pytest.raises(ValueError, match="Invalid Radiance URL"):
        normalize_base_url("http://localhost:8000/#fleet")
    with pytest.raises(ValueError, match="Invalid Radiance URL"):
        normalize_base_url("http://localhost:8000/?tab=models")


def test_parse_and_snap_size() -> None:
    assert parse_size("1024x768") == (1024, 768)
    assert parse_size(" 512 * 512 ") == (512, 512)
    with pytest.raises(ValueError, match="WIDTHxHEIGHT"):
        parse_size("invalid")

    caps = ModelCapabilities(
        {"image_size_multiple": 64, "image_max_output_pixels": 1024 * 1024}
    )
    # Rounds down to multiple of 64
    assert snap_size(1000, 1000, caps) == (960, 960)
    # Scales down to fit pixel budget
    w, h = snap_size(2048, 1024, caps)
    assert w % 64 == 0
    assert h % 64 == 0
    assert w * h <= 1024 * 1024
    assert normalize_size("auto", caps) == "auto"
    assert normalize_size("1000x1000", caps) == "960x960"


def test_streaming_wav_header_and_pcm_to_wav() -> None:
    header = make_streaming_wav_header(sample_rate=24000, channels=1, sample_width=2)
    assert len(header) == 44
    assert header[:4] == b"RIFF"
    assert header[8:12] == b"WAVE"
    (riff_size,) = struct.unpack("<I", header[4:8])
    (sr,) = struct.unpack("<I", header[24:28])
    (data_size,) = struct.unpack("<I", header[40:44])
    assert riff_size == 0xFFFFFFFF
    assert sr == 24000
    assert data_size == 0xFFFFFFFF

    pcm = b"\x01\x00\x02\x00" * 10
    wav_bytes = pcm_to_wav(pcm, sample_rate=16000, channels=1, sample_width=2)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.readframes(100) == pcm


def test_build_systemone_payload() -> None:
    payload = build_systemone_payload(
        "clef-2",
        None,
        {"q1": {"type": "noul", "instructions": "Is the door open?"}},
        images=["data:image/png;base64,AAAA"],
    )
    assert payload == {
        "model": "clef-2",
        "state": "",
        "questions": {"q1": {"type": "noul", "instructions": "Is the door open?"}},
        "images": ["data:image/png;base64,AAAA"],
    }
