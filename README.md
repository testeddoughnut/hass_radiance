# Radiance for Home Assistant

A multipurpose custom integration for Home Assistant (**2026.12+**) that connects directly to a [Radiance](https://codeberg.org/StillDeadcode/radiance) inference server using a lightweight native async `aiohttp` client.

Replace separate OpenAI, Ollama, Wyoming, and local-LLM integrations with a single Radiance server integration providing end-to-end streaming voice and AI capabilities plus basic GPU/fleet monitoring.

## Features

- **Single Server + Subentry Architecture:** Configure your Radiance server once, then add any combination of subentries per model (supports multi-model fleets, virtual pool IDs, aliases, and cold/unloaded models).
- **Streaming Conversation (`conversation`):**
  - Token-by-token SSE streaming (`POST /v1/chat/completions`) piped straight into Home Assistant Assist TTS.
  - Separated `thinking_content` (not spoken aloud), thinking effort & token-budget controls, streamed HA `llm.API` tool calling, vision/PDF attachments, `X-Session-Id` prefix/vision cache reuse, and a toggle to suppress unwanted follow-up microphone re-opening (`continue_conversation`).
  - **Opt-in Prefix-Cache Pre-Warming:** Automatically warms Radiance's KV prefix cache and linear-attention checkpoints (at `priority: -1`) on startup and after Radiance restarts/model loads (`when_loaded` or `always`) across **Conversation**, **AI Task**, and **STT** entities, with a diagnostic `Prefix cache warmed` binary sensor per subentry and a `radiance.warm_cache` action for automations.
- **AI Task (`ai_task`):**
  - **Generate Data:** Plain or structured JSON output (`json_schema`), optional tools, image/PDF attachments, and opt-in prefix-cache pre-warming.
  - **Generate & Edit Images:** `POST /v1/images/generations` and attachment-based `POST /v1/images/edits` with automatic size snapping to the model's `image_size_multiple` and `image_max_output_pixels`.
  - **Decision Evaluation:** Native `POST /v1/systemone` integration (`noul`, `choice`, `score` + image attachments) for decision models like Clef, Laya, Mica, D1, and readout models.
- **Low-Latency Streaming TTS (`tts`):**
  - Streams LLM text tokens directly into `WS /v1/audio/speech/stream` (`clause` or `sentence` splitting) and yields a single gapless streaming WAV audio stream.
  - Automatic voice discovery via `GET /v1/audio/voices` (voice library + built-in voices, without waking cold models), Jinja-templated voice `instructions` (with per-call override & TTS cache participation), and batch HTTP fallback (`POST /v1/audio/speech`).
- **Flexible Speech-to-Text (`stt`):**
  - Three transcription modes tailored to the chosen model: **Streaming ASR** (`WS /v1/realtime`, `turn_detection: null`, live `PartialSpeechResult` updates), **Buffered ASR** (`POST /v1/audio/transcriptions`), and **Multimodal LLM** (`POST /v1/chat/completions` with `input_audio` for audio-capable LLMs such as Nemotron-3.5-Bolt-E4B or Gemma 4 E2B/E4B, with sampling and reasoning controls).
  - Flexible language modes (`auto-detect`, `match Assist pipeline`, or `specific language`) for dedicated ASR, broad multilingual support for multimodal LLMs, Jinja-templated prompts, custom keywords, Home Assistant TargetSelector vocabulary preseeding (floors, areas, devices, entities, labels with exclusions), and opt-in prefix-cache pre-warming.
- **Basic Fleet & GPU Monitoring (`binary_sensor`, `sensor`):**
  - Server health, loaded model count, requests in flight, uptime, per-model state (`cold`/`loading`/`open`/`parked`), and per-GPU VRAM, utilization, temperature, and power via `/admin/fleet` (degrades gracefully if `/admin/fleet` is unauthorized or disabled).

## Installation

### 1. Install via Home Assistant Marketplace

Click the badge below to open this repository directly in Home Assistant's built-in **Marketplace** and install **Radiance**:

[![Open your Home Assistant instance and open a repository in the Marketplace.](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=testeddoughnut&repository=hass_radiance&category=integration)

<details>
<summary>Manual installation steps</summary>

1. In Home Assistant, go to **Settings → Marketplace**.
2. Click **Add from link**, paste `https://github.com/testeddoughnut/hass_radiance`, and select category **Integration**.
3. Open **Radiance** and click **Install**.

*(On a fresh install in Home Assistant 2026.12+, Marketplace loads the integration immediately — no restart is required. Future updates still prompt for a restart.)*

</details>

### 2. Set Up Your Radiance Server

Click the badge below to start adding the integration (or go to **Settings → Devices & services → Add integration → Radiance**):

[![Open your Home Assistant instance and start setting up a new integration.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=radiance)

1. Enter your Radiance server URL (e.g. `http://radiance.local:8000`) and optional API key.
2. Open the new **Radiance** server entry and add subentries for **Conversation**, **AI Task**, **Decision / Evaluation**, **Text-to-Speech**, and **Speech-to-Text**.

#### Recommended `radiance.yaml` Settings for Low-Latency Assist

Home Assistant sends a large, mostly static system prompt and tool schema on every Assist turn. Tuning your primary voice/chat model in `radiance.yaml` for long-lived prefix caching and tighter prefix matching keeps time-to-first-token near instant:

```yaml
models:
  my-assist-model:
    model: /path/to/model.rad

    # Long-lived prefix caching
    pin: true                                          # Multi-model fleets: keep resident in VRAM
    prefix-cache-ttl: 0                                # Never expire idle prompts (default: 3600s)
    prefix-cache-mib: 4096                             # Host RAM tier for evicted KV blocks & checkpoints
    prefix-cache-save: /var/lib/radiance/assist.cache  # Persist cache across graceful restarts/unloads

    # Improved prefix matching (especially for hybrid / linear-attention models & drafters)
    prefix-resume: nearest                             # Resume from the deepest matching snapshot
    prefill-tail-snapshot: on                          # Snapshot right at the end of a prompt
    checkpoint-interval: 1024                          # Finer linear-state resume points (default: 2048)
    checkpoint-dtype: bf16                             # ~2x snapshot capacity in host RAM (live state stays f32)
    checkpoint-draft-window: true                      # Include block drafter sliding-window KV in checkpoints
```

- **Long-lived prefix caching:**
  - `prefix-cache-ttl: 0` stops Radiance from expiring your cached Home Assistant system prompt and tool definitions after the default 1 hour (`3600` s) of quiet time; entries stay cached until memory is actually needed.
  - `prefix-cache-mib` offloads evicted KV blocks and checkpoints to host RAM instead of discarding them (also required for `prefix-cache-save`).
  - `prefix-cache-save` saves the host tier and checkpoints on graceful stop/unload and restores them on the next start (raise your service/container stop timeout so the write finishes cleanly). On non-pinned models, you can instead pair `prefix-cache-save` with a non-zero `prefix-cache-ttl` and `prefix-cache-ttl-stop: true` to unload and save the cache when idle rather than expiring it.
  - `pin: true` (in multi-model fleets) prevents other models from evicting your primary Assist model and dropping its resident VRAM prefix cache.
- **Improved prefix matching:**
  - `prefix-resume: nearest` (default `exact`) resumes from the deepest matching snapshot rather than only cold-prefill chunk boundaries, avoiding up to a full chunk of redundant re-prefill per turn.
  - `prefill-tail-snapshot: on` (default `on`; keep enabled even if starting from a throughput-tuned sample config that disables it) places a linear-attention snapshot at the end of the prompt so the next turn resumes right after your warmed prefix.
  - `checkpoint-interval` (default `2048`) controls linear-attention checkpoint spacing — lowering it to `512`–`1024` reduces re-prefill when the prompt diverges partway through. Leave `checkpoint-slots` enabled (`auto`, or cap to e.g. `32` on very large models if `auto` pins too much host RAM — never `0` if you want linear-attention prefix reuse), and use `checkpoint-dtype: bf16` (or `f16`) to roughly double snapshot capacity.
  - `checkpoint-draft-window: true` stores a block drafter's sliding-window KV in linear-state checkpoints so prefix hits restore it instead of re-prefilling for the drafter.
  - Keep dynamic values (such as rapidly changing timestamps or sensors) out of your Home Assistant **Conversation** and **STT** prompt templates — any token change invalidates the prefix cache from that point onward.

## Prefix-Cache Pre-Warming

To eliminate cold-prefix latency on the first voice command, AI task, or transcription after a Radiance restart:
1. On any `conversation`, text-capable `ai_task`, or `stt` subentry, set **Prefix-cache pre-warming** to:
   - **When model is loaded** (`when_loaded`): Safe for multi-model fleets — only warms when the model is already `resident`/`open`, never triggering an unwanted model swap.
   - **Always** (`always`): Also wakes the model on HA startup or after a Radiance restart (recommended for a pinned primary voice model).
2. Monitor warm state per subentry via its diagnostic **Prefix cache warmed** binary sensor (and entity attributes).
3. Trigger pre-warming on demand from any automation via the `radiance.warm_cache` action (supports targeting by entity, device, area, floor, or label, plus an optional `satellite_device_id`).
4. For even faster restarts, pair this with `prefix-cache-save` in your `radiance.yaml`.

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
uv run python scripts/smoke_test.py \
  --url http://localhost:8000 \
  --api-key "$RADIANCE_API_KEY" \
  --chat-model qwen4-35b \
  --tts-model ming3-tts \
  --stt-model qwen3-asr
```

## Upstream Notes

- Upstream Radiance improvement ideas: [docs/UPSTREAM_RADIANCE_RECOMMENDATIONS.md](docs/UPSTREAM_RADIANCE_RECOMMENDATIONS.md)
