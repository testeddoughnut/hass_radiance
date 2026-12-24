# Radiance for Home Assistant

A multipurpose HACS custom component for Home Assistant (**2026.12+**) that connects directly to a [Radiance](https://codeberg.org/StillDeadcode/radiance) inference server using a lightweight native async `aiohttp` client.

Replace separate OpenAI, Ollama, Wyoming, and local-LLM integrations with a single Radiance hub providing end-to-end streaming voice and AI capabilities plus basic GPU/fleet monitoring.

## Features

- **Single Hub + Subentry Architecture:** Configure your Radiance server once, then add any combination of subentries per model (supports multi-model fleets, virtual pool IDs, aliases, and cold/unloaded models).
- **Streaming Conversation (`conversation`):**
  - Token-by-token SSE streaming (`POST /v1/chat/completions`) piped straight into Home Assistant Assist TTS.
  - Separated `thinking_content` (not spoken aloud), thinking effort & token-budget controls, streamed HA `llm.API` tool calling, vision/PDF attachments, and `X-Session-Id` prefix/vision cache reuse.
  - **Opt-in Prefix-Cache Pre-Warming:** Automatically warms Radiance's KV prefix cache and linear-attention checkpoints (at `priority: -1`) on startup and after Radiance restarts/model loads (`when_loaded` or `always`), plus a `radiance.warm_cache` action for automations.
- **AI Task (`ai_task`):**
  - **Generate Data:** Plain or structured JSON output (`json_schema`), optional tools, and image/PDF attachments.
  - **Generate & Edit Images:** `POST /v1/images/generations` and attachment-based `POST /v1/images/edits` with automatic size snapping to the model's `image_size_multiple` and `image_max_output_pixels`.
  - **Decision Evaluation:** Native `POST /v1/systemone` integration (`noul`, `choice`, `score` + image attachments) for decision models like Clef, Laya, Mica, D1, and readout models.
- **Low-Latency Streaming TTS (`tts`):**
  - Streams LLM text tokens directly into `WS /v1/audio/speech/stream` (`clause` or `sentence` splitting) and yields a single gapless streaming WAV audio stream.
  - Automatic voice discovery via `GET /v1/audio/voices` (voice library + built-in voices) and batch HTTP fallback (`POST /v1/audio/speech`).
- **Low-Latency Streaming STT (`stt`):**
  - Streams raw 16 kHz PCM binary frames directly into `WS /v1/realtime` (`turn_detection: null`, HA Assist VAD controlled) with live `PartialSpeechResult` updates and multi-turn accumulation.
  - Batch HTTP fallback (`POST /v1/audio/transcriptions`) when streaming is disabled or non-PCM audio is used.
- **Basic Fleet & GPU Monitoring (`binary_sensor`, `sensor`):**
  - Server health, loaded model count, requests in flight, uptime, per-model state (`cold`/`loading`/`open`/`parked`), and per-GPU VRAM, utilization, temperature, and power via `/admin/fleet` (degrades gracefully if `/admin/fleet` is unauthorized or disabled).

## Installation (HACS)

1. In Home Assistant, open **HACS → Integrations → ⋮ → Custom repositories**.
2. Add this repository URL with category **Integration**.
3. Install **Radiance** and restart Home Assistant.
4. Go to **Settings → Devices & Services → Add Integration → Radiance** and enter your server URL (e.g. `http://radiance.local:8000`) and optional API key.
5. Open the Radiance hub entry and add subentries for **Conversation**, **AI Task**, **Decision / Evaluation**, **Text-to-Speech**, and **Speech-to-Text**.

## Prefix-Cache Pre-Warming

To eliminate cold-prefix latency on the first voice command after a Radiance restart:
1. On your primary `conversation` subentry, set **Prefix-cache pre-warming** to:
   - **When model is loaded** (`when_loaded`): Safe for multi-model fleets — only warms when the model is already `open`, never triggering an unwanted model swap.
   - **Always** (`always`): Also wakes the model on HA startup or after a Radiance restart (recommended for a pinned primary voice model).
2. You can also trigger pre-warming from any automation via the `radiance.warm_cache` action.
3. For even faster restarts, pair this with `prefix-cache-save` in your `radiance.yaml`.

## Development

This project uses `uv` and `tox` (`tox-uv`):

```sh
# Sync dev environment
uv sync --group dev

# Run all tox environments (tests, lint, typecheck)
uv run tox

# Or run individually
uv run pytest
uv run ruff check custom_components tests scripts
uv run mypy custom_components
```

### Live Smoke Test

To verify against a running Radiance server:

```sh
python scripts/smoke_test.py \
  --url http://localhost:8000 \
  --api-key "$RADIANCE_API_KEY" \
  --chat-model qwen4-35b \
  --tts-model ming3-tts \
  --stt-model qwen3-asr
```

## Planning & Upstream Notes

- Architecture plan: [docs/PLAN.md](docs/PLAN.md)
- Upstream Radiance improvement ideas: [docs/UPSTREAM_RADIANCE_RECOMMENDATIONS.md](docs/UPSTREAM_RADIANCE_RECOMMENDATIONS.md)
