#!/usr/bin/env python3
"""Live smoke test against a running Radiance server using the native client.

Example:
    python scripts/smoke_test.py --url http://radiance.local:8000 --api-key "$RADIANCE_API_KEY" \
        --chat-model qwen4-35b --tts-model ming3-tts --stt-model qwen3-asr
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import struct
import sys
import time
from typing import TYPE_CHECKING

import aiohttp

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from custom_components.radiance.client import (  # noqa: E402
    RadianceClient,
    RadianceError,
    pcm_to_wav,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


async def _run(args: argparse.Namespace) -> int:
    async with aiohttp.ClientSession() as session:
        client = RadianceClient(args.url, session, api_key=args.api_key)

        version, models, health = await client.probe_server()
        print(
            f"[OK] probe: engine={version.engine} version={version.version} "
            f"abi={version.abi_version} health={health.status}"
        )

        print(f"[OK] /v1/models: {len(models)} model(s)")
        for card in models:
            caps = [k for k, v in card.capabilities.raw.items() if v is True]
            if card.capabilities.decision:
                caps.append(f"decision={card.capabilities.decision}")
            print(
                f"     - {card.id} (state={card.state or 'resident'}): "
                f"{', '.join(caps) or 'cold/unknown'}"
            )

        try:
            fleet = await client.get_fleet()
            print(
                f"[OK] /admin/fleet: uptime={fleet.uptime_s:.0f}s "
                f"cards={len(fleet.cards)} models={len(fleet.models)}"
            )
        except RadianceError as err:
            print(f"[INFO] /admin/fleet skipped ({err.status}): {err.message}")

        if args.chat_model:
            chat_card = next((c for c in models if c.id == args.chat_model), None)
            no_think = (
                {"enable_thinking": False, "reasoning_effort": "none"}
                if chat_card is not None and chat_card.capabilities.reasoning
                else {}
            )
            t0 = time.perf_counter()
            warm = await client.warm_cache(
                args.chat_model,
                "You are a concise Home Assistant voice assistant.",
                extra_params=no_think,
            )
            dt_warm = (time.perf_counter() - t0) * 1000
            print(
                f"[OK] warm_cache ({args.chat_model}): {dt_warm:.0f} ms "
                f"(prompt_tokens={warm.usage.prompt_tokens if warm.usage else '?'})"
            )

            t1 = time.perf_counter()
            first_token_ms: float | None = None
            parts: list[str] = []
            cached_tok: int | str = "?"
            async for chunk in client.chat_completion_stream(
                {
                    "model": args.chat_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a concise Home Assistant voice assistant.",
                        },
                        {
                            "role": "user",
                            "content": "Reply with exactly two words: all good.",
                        },
                    ],
                    "max_tokens": 32,
                    **no_think,
                },
                session_id="smoke-test",
            ):
                if (
                    chunk.content or chunk.reasoning_content
                ) and first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t1) * 1000
                if chunk.content:
                    parts.append(chunk.content)
                if chunk.usage is not None:
                    cached_tok = chunk.usage.cached_tokens
            print(
                f"[OK] chat stream ({args.chat_model}): TTFT={first_token_ms or 0:.0f} ms "
                f"cached_tokens={cached_tok} reply={''.join(parts).strip()!r}"
            )

        tts_wav_bytes: bytes | None = None
        if args.tts_model:
            voices = await client.list_voices(args.tts_model)
            print(f"[OK] /v1/audio/voices ({args.tts_model}): {voices.all_voices}")

            async def _tokens() -> AsyncGenerator[str]:
                yield "Radiance streaming test. "
                yield "Everything works."

            t2 = time.perf_counter()
            first_pcm_ms: float | None = None
            chunk_count = 0
            buf = bytearray()
            async for chunk in client.stream_speech(
                args.tts_model,
                _tokens(),
                voice=args.voice,
                split_granularity="clause",
                wrap_wav=True,
            ):
                chunk_count += 1
                if chunk_count == 2 and first_pcm_ms is None:
                    first_pcm_ms = (time.perf_counter() - t2) * 1000
                buf.extend(chunk)
            tts_wav_bytes = bytes(buf)
            wav_sr = (
                struct.unpack("<I", tts_wav_bytes[24:28])[0]
                if len(tts_wav_bytes) >= 44
                else 24000
            )
            print(
                f"[OK] WS TTS ({args.tts_model}): first_pcm={first_pcm_ms or 0:.0f} ms "
                f"sr={wav_sr}Hz chunks={chunk_count} bytes={len(tts_wav_bytes)}"
            )

        if args.stt_model and tts_wav_bytes and len(tts_wav_bytes) > 44:
            wav_sr = struct.unpack("<I", tts_wav_bytes[24:28])[0]
            pcm_body = tts_wav_bytes[44:]

            async def _pcm_chunks() -> AsyncGenerator[bytes]:
                step = 3200
                for idx in range(0, len(pcm_body), step):
                    yield pcm_body[idx : idx + step]
                    await asyncio.sleep(0.01)

            t3 = time.perf_counter()
            partials = 0
            final_text = ""
            async for ev in client.stream_transcription(
                args.stt_model,
                _pcm_chunks(),
                sample_rate=wav_sr,
                language="en",
                delay="low",
            ):
                if ev.kind == "partial":
                    partials += 1
                else:
                    final_text = ev.text
            dt_stt = (time.perf_counter() - t3) * 1000
            print(
                f"[OK] WS STT ({args.stt_model}): {dt_stt:.0f} ms "
                f"partials={partials} transcript={final_text!r}"
            )

        if args.chat_stt_model:
            if tts_wav_bytes and len(tts_wav_bytes) > 44:
                wav_sr = struct.unpack("<I", tts_wav_bytes[24:28])[0]
                chat_wav = pcm_to_wav(tts_wav_bytes[44:], sample_rate=wav_sr)
            else:
                chat_wav = pcm_to_wav(b"\x00\x00" * 8000, sample_rate=16000)

            t4 = time.perf_counter()
            chat_resp = await client.transcribe_audio_chat(
                args.chat_stt_model,
                chat_wav,
                audio_format="wav",
                system_prompt=(
                    "Speech-to-text transcription. "
                    "Output the complete verbatim transcript of all words spoken in the audio."
                ),
                temperature=0.0,
                max_tokens=512,
                extra_params={"enable_thinking": False, "reasoning_effort": "none"},
            )
            dt_chat_stt = (time.perf_counter() - t4) * 1000
            print(
                f"[OK] Chat STT ({args.chat_stt_model}): {dt_chat_stt:.0f} ms "
                f"transcript={chat_resp.content.strip()!r}"
            )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test a live Radiance server")
    parser.add_argument(
        "--url", default=os.environ.get("RADIANCE_URL", "http://localhost:8000")
    )
    parser.add_argument("--api-key", default=os.environ.get("RADIANCE_API_KEY"))
    parser.add_argument("--chat-model", default=None)
    parser.add_argument("--tts-model", default=None)
    parser.add_argument("--voice", default=None)
    parser.add_argument("--stt-model", default=None)
    parser.add_argument("--chat-stt-model", default=None)
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
