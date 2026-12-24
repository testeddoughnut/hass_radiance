# `hass_radiance` — Architecture & Implementation Plan

A multipurpose HACS custom component for Home Assistant (targeting latest HA: **2026.12+**, `probatio`, `ConfigSubentryFlow`, streaming Conversation/TTS/STT) that connects directly to a [Radiance](https://codeberg.org/StillDeadcode/radiance) inference server (single-model or multi-model fleet) with a lightweight native async Python client.

---

## 1. Goals & Scope

### v1 (Initial Release)
- **Single integration** replacing separate OpenAI/Ollama/Wyoming/local-LLM setups for a Radiance server.
- **Native lightweight async client** built directly on `aiohttp` (reusing Home Assistant's managed `aiohttp.ClientSession` — zero heavy third-party SDK dependencies like `openai`).
  - *API Spec Check:* Radiance does **not** currently export an OpenAPI/Swagger specification (`tools/rad-schemas` is for internal kernel plugin op schemas, not HTTP routes). The native client will therefore be typed directly against Radiance's verified HTTP/SSE/WebSocket routes and response schemas, and structured cleanly as an internal package (`custom_components/radiance/client/`) so it can be extracted to PyPI later if desired.
- **Core AI & Voice Platforms (Subentry-based):**
  - `conversation` — Streaming chat completions, HA `llm.API` tool calling, reasoning/thinking controls, vision/PDF attachments, prefix-cache-friendly sessions, and **opt-in prefix-cache pre-warming** (auto-warm on Radiance restart / model load + `radiance.warm_cache` action).
  - `ai_task` — Data generation (with structured JSON output + optional tools + attachments), image generation/editing (with model size-law snapping), and decision-model evaluation (`/v1/systemone`).
  - `tts` — Low-latency streaming TTS over `WS /v1/audio/speech/stream` (`async_stream_tts_audio`) + batch `POST /v1/audio/speech`, dynamic voice discovery (`/v1/audio/voices`).
  - `stt` — Low-latency streaming STT over `WS /v1/realtime` (`async_process_audio_stream_with_progress` with live `PartialSpeechResult`s) + batch fallback via `POST /v1/audio/transcriptions`.
- **Basic Fleet Monitoring:**
  - Read-only telemetry via a `DataUpdateCoordinator` polling `/health` + `/v1/models` (always available) and `/admin/fleet` (when authorized; graceful degradation on 401/403).
  - Compact set of server, GPU, and per-model state sensors (avoiding entity sprawl in v1).

### Deferred to Later Phases (v2+)
- Mutating fleet controls (`button`/`switch`/`number` for `load`/`park`/`unload`/`pin`, `max-in-flight`, `POST /admin/reload`, prefix-cache reset/save).
- Domain actions (`radiance.*`) for image upscaling (`/v1/images/edits`), subject masks (`/v1/images/mask`), video/music/3D generation, embeddings/rerank/classify, LoRAs, and control vectors.
- Optional Radiance-side `server_vad` mode (`requires_external_vad = False`) once basic Assist pipeline streaming is battle-tested.

---

## 2. Repository & Package Layout

```text
hass_radiance/
├── hacs.json
├── pyproject.toml
├── README.md
├── docs/
│   ├── PLAN.md
│   └── UPSTREAM_RADIANCE_RECOMMENDATIONS.md
├── custom_components/
│   └── radiance/
│       ├── __init__.py            # Hub setup, client lifecycle, coordinator, platform forwarding
│       ├── manifest.json          # domain: "radiance", requirements: [] (uses HA aiohttp + pillow)
│       ├── const.py               # Domain, config keys, defaults, subentry types
│       ├── config_flow.py         # Hub ConfigFlow + ConfigSubentryFlow (conversation, ai_task_data, ai_task_evaluate, tts, stt)
│       ├── coordinator.py         # Fleet/models/health DataUpdateCoordinator
│       ├── diagnostics.py         # Redacted entry/subentry/fleet diagnostics
│       ├── entity.py              # Base LLM entity (chat_log <-> /v1/chat/completions streaming & tools)
│       ├── conversation.py        # ConversationEntity (streaming)
│       ├── ai_task.py             # AITaskEntity (data + image gen/edit) & EvaluationEntity (/v1/systemone)
│       ├── tts.py                 # TextToSpeechEntity (WS streaming + HTTP batch)
│       ├── stt.py                 # SpeechToTextEntity (WS realtime streaming + HTTP batch)
│       ├── sensor.py              # Basic server, GPU, and model-state sensors
│       ├── binary_sensor.py       # Server connectivity / health binary sensor
│       ├── strings.json
│       ├── translations/
│       │   └── en.json
│       └── client/                # Lightweight native async Radiance client (no HA imports)
│           ├── __init__.py
│           ├── exceptions.py      # RadianceError, AuthError, ConnectionError, ModelLoadError (with error_code & retry_after)
│           ├── models.py          # Dataclasses/TypedDicts for ModelCard, Capabilities, Fleet, ChatChunk, AudioEvents, etc.
│           ├── client.py          # HTTP/JSON, SSE streaming, multipart uploads, WS helpers over aiohttp.ClientSession
│           ├── chat.py            # /v1/chat/completions streaming & non-streaming helpers
│           ├── media.py           # /v1/images/* & /v1/systemone helpers + size-law snapping
│           ├── speech_stream.py   # WS /v1/audio/speech/stream + POST /v1/audio/speech + GET /v1/audio/voices
│           └── realtime_stt.py    # WS /v1/realtime + POST /v1/audio/transcriptions
└── tests/
    ├── conftest.py
    ├── test_client_*.py           # Pure unit tests for HTTP, SSE, WS TTS, WS STT, size snapping
    ├── test_config_flow.py
    ├── test_conversation.py
    ├── test_ai_task.py
    ├── test_tts.py
    ├── test_stt.py
    └── test_sensors.py
```

Keeping `client/` completely decoupled from `homeassistant.*` makes it trivial to unit-test against local `aiohttp.web` mock HTTP/WebSocket servers and easy to extract later.

---

## 3. Config Entry & Subentry Architecture

Following HA 2026.12's `openai_conversation` / `ollama` pattern:

### Hub `ConfigEntry` (1 per Radiance server)
- **Fields:**
  - `url` (e.g. `http://radiance.local:8000` — normalized without trailing `/v1`)
  - `api_key` (optional `probatio.Secret`, sent via `Authorization: Bearer <key>` on both HTTP and WebSocket upgrade requests)
  - `verify_ssl` (default `True`, optional toggle for self-signed LAN certs)
  - `enable_fleet_monitoring` (default `True`, polls `/admin/fleet` when available)
- **Validation on setup:** `GET /version` (confirms it is a Radiance server and captures `version` + `abi_version`) and `GET /v1/models` (verifies auth and discovers configured models).
- **Reauth & Reconfigure:** Supported via `SOURCE_REAUTH` and `SOURCE_RECONFIGURE`.

### `ConfigSubentry` Types (Add as many as needed per server)

| `subentry_type` | HA Platform | Model Picker Filtering | Key Options |
|---|---|---|---|
| `conversation` | `conversation` | Prefer `capabilities.chat == True`, plus cold/unknown models and custom input | `name`, `model`, `prompt`, `llm_hass_api`, `max_tokens`, `max_history`, `temperature`, `top_p`, `reasoning_effort` / `enable_thinking`, `reasoning_max_tokens`, `parallel_tool_calls`, `send_session_id`, `prewarm_mode` |
| `ai_task_data` | `ai_task` | Chat model (`chat == True` / cold) + optional separate Image model (`image_generation == True` / cold) | `name`, `chat_model`, `image_model`, `image_size`, `image_steps`, `image_guidance`, `llm_hass_api`, `max_tokens`, `temperature`, `reasoning_effort` |
| `ai_task_evaluate` | `ai_task` | Prefer `capabilities.decision is not None`, plus cold/unknown models | `name`, `model` |
| `tts` | `tts` | Prefer `capabilities.audio_generation == True` and `audio_kind == "speech"`, plus cold/unknown models | `name`, `model`, `voice`, `instructions`, `split_granularity` (`clause` / `sentence` / `none`), `streaming` (default `True`), `language` (batch only until upstream fix) |
| `stt` | `stt` | Show non-image/non-audio-gen/non-decision models (and cold/unknown), since Radiance does not yet emit an `audio_transcription` capability flag | `name`, `model`, `streaming` (default `True`), `language` (optional default / auto), `prompt`, `keywords`, `delay` (`minimal`..`xhigh`) |

> **Cold-Model UX Note:** On a multi-model fleet, unloaded models without `capabilities:` or `server.capabilities-cache` have no `capabilities` object yet. Model selectors will present **matching capable models first**, followed by **unloaded/unknown models** (clearly labeled e.g. `my-model (cold)`), with `custom_value=True` so virtual pool IDs, aliases, and `base:lora` names always work.

---

## 4. Deep Dive: Low-Latency Streaming Design

The primary reason to unify STT, Conversation, and TTS inside one Radiance integration is **end-to-end streaming** through Home Assistant's Assist Pipeline:

```text
Mic PCM (16 kHz)
  ──[WS binary frames]──▶ Radiance /v1/realtime?model=asr
                            │ (incremental 0.5 s passes → PartialSpeechResult)
                            ▼ (on HA VAD end → input_audio_buffer.commit)
                       Final Transcript (low post-VAD tail latency)
                            │
                            ▼
  ──[HTTP SSE stream]───▶ Radiance /v1/chat/completions (stream: true)
                            │ (deltas → chat_log.async_add_delta_content_stream)
                            ▼ (Assist pipes text deltas straight to TTS)
  ──[WS input.text]─────▶ Radiance /v1/audio/speech/stream?model=tts
                            │ (splits on clause/sentence; vocoder streams PCM)
                            ▼ (single WAV header + raw PCM chunks)
                       Media Player / Voice Satellite (plays while LLM still writes!)
```

### 4.1 STT (`stt.py` + `client/realtime_stt.py`)

**Target HA API:** `SpeechToTextEntity.async_process_audio_stream_with_progress(metadata, stream)` (available in HA 2026.12.3+).

- **Supported Audio Formats:**
  - Declare `WAV` + `PCM`, 16-bit, mono, sample rates supported by Radiance's `mm::Resampler` (16 kHz is HA Assist's standard; Radiance resamples internally to the model's native rate).
- **Streaming Mode (Default, `WS /v1/realtime?model=<model>`):**
  1. Connect WebSocket to `ws(s)://<host>/v1/realtime?model=<url-encoded-model>` with `Authorization: Bearer <key>` if configured.
  2. Wait for `session.created`, then send `session.update`:
     ```json
     {
       "type": "session.update",
       "session": {
         "type": "transcription",
         "audio": {
           "input": {
             "format": {"type": "audio/pcm", "rate": 16000},
             "transcription": {
               "model": "<model>",
               "language": "<lang_code_or_null>",
               "prompt": "<optional_prompt>",
               "keywords": ["..."],
               "delay": "low"
             },
             "turn_detection": null
           }
         }
       }
     }
     ```
     - Setting `turn_detection: null` keeps HA Assist's VAD in charge (`requires_external_vad = True`) so there is no conflict between two VADs.
     - Wait for `session.updated` (or fail fast on `error`, e.g., unsupported language code).
  3. **Concurrent Sender & Receiver Tasks:**
     - **Sender task:** Iterates `async for chunk in stream:` and sends raw 16-bit LE PCM chunks as **WebSocket binary frames** (zero base64 overhead — directly supported by `realtime.cpp:638`). Buffers any odd byte across chunk boundaries so every frame has even byte length (`n % 2 == 0`). When `stream` finishes, sends `{"type": "input_audio_buffer.commit"}` (only if ≥ 100 ms of audio was sent; otherwise closes cleanly with empty result).
     - **Receiver loop (yields to HA):**
       - Tracks per-`item_id` settled text (`conversation.item.input_audio_transcription.delta`) and current tentative tail (`radiance.input_audio_transcription.tentative`), plus completed transcripts from earlier auto-split turns (for utterances > 30 s where `bound_open()` auto-commits).
       - On each `delta` or `tentative`, yields `PartialSpeechResult(text=combined_so_far)`.
       - On `conversation.item.input_audio_transcription.completed`, appends to completed turns list. Once the final committed turn completes (after sender sent `commit`), yields `SpeechResult(text=" ".join(completed).strip(), result=SpeechResultState.SUCCESS)` and closes the socket.
       - On `input_audio_buffer_commit_empty` (< 100 ms of speech), yields `SpeechResult("", SpeechResultState.SUCCESS)` (or `ERROR` on real failures) cleanly.
  4. **Fallback / Batch Mode (`POST /v1/audio/transcriptions`):**
     - Used when user disables streaming in the STT subentry or for non-PCM formats (e.g. OGG/Opus).
     - Wraps raw PCM in an in-memory WAV header and sends multipart `file`, `model`, `language`, `prompt`, `response_format="json"`.
- **Language Handling:**
  - Radiance validates `language` strictly against the model's known languages (e.g. Qwen3-ASR's 30 languages, Cohere Transcribe 2's 14 languages).
  - Until Radiance exposes `audio_transcription_languages` on `/v1/models`, we expose the standard HA language list, map BCP-47 tags (`en-US` → `en`), and allow an "Auto-detect" option (`language: null`) so unsupported language codes never hard-fail transcription.

### 4.2 Conversation (`conversation.py` + `entity.py` + `client/chat.py`)

**Target HA API:** `ConversationEntity` with `_attr_supports_streaming = True`, `chat_log.async_add_delta_content_stream(...)`.

- **Endpoint Choice: `POST /v1/chat/completions` (over `/v1/responses`)**
  - Radiance's `/v1/responses` is a thin stateless translator to `/v1/chat/completions` anyway (`oai_responses.cpp`), with no server-side state (`previous_response_id` is refused).
  - Using `/v1/chat/completions` directly avoids translation overhead and gives first-class access to Radiance-native controls: `chat_template_kwargs`, `enable_thinking`, `reasoning_effort`, `reasoning: {min_tokens, max_tokens}`, `response_format` (`json_schema`), and `X-Session-Id`.
- **Low-Latency & Prefix-Cache Optimizations:**
  - **Streaming SSE:** Parse `data: {...}` chunks as they arrive and yield `AssistantContentDeltaDict`:
    - `role: "assistant"` on first chunk
    - `thinking_content` from `delta.reasoning_content` (or `delta.reasoning`) — HA Assist does *not* speak thinking tokens to TTS, only `content`!
    - `content` from `delta.content` — streamed straight into HA's TTS pipeline as tokens arrive!
    - `tool_calls` accumulated by `index` across deltas (`id`, `function.name`, `function.arguments` fragments), parsed & repaired (handling empty/stringified args from smaller local models, similar to `ollama/entity.py`), and yielded once the finish/tool-call boundary is reached so HA executes tools and loops back (up to `MAX_TOOL_ITERATIONS = 10`).
  - **Prefix Cache & Vision Cache Reuse:** Send `session_id` / `X-Session-Id: <chat_log.conversation_id>` (when enabled) so Radiance labels sessions cleanly and reuses its vision encoder cache across multi-turn conversations. (Note: Radiance's KV prefix cache and linear-attention checkpoints are content-hashed globally per model, so all conversations sharing the same rendered system prompt + tool definitions automatically share the warmed prefix!)
  - **Prefix-Cache Pre-Warming (Opt-In):**
    - *Why it works so well on HA 2026.12 + Radiance:* HA 2026.12 moves date/time into the `llm__GetDateTime` tool instead of injecting a per-second `Current time` string into the system prompt, so the rendered system prompt + tool definitions stay largely static across requests. In Radiance, `POST /v1/chat/completions` snapshots KV blocks and (on hybrid/linear-attention models like Qwen3.5/3.8/4, GLM, Nemotron) linear-attention state at `history_end` (`core/server/oai.cpp:2756`) — right at the end of the system turn before `<|im_start|>user`.
    - *Warm request shape:* Renders the exact same `system` prompt and `tools` schema as a real turn, and sends a background `POST /v1/chat/completions` with:
      - `messages: [{"role": "system", "content": system_prompt}]`, `add_generation_prompt: true` (automatically falling back to `[system, {"role": "user", "content": " "}]` if a model's chat template rejects system-only messages with HTTP 400)
      - `max_tokens: 1`, `temperature: 0`, `stream: false` (Radiance currently rejects `max_tokens: 0`; `reasoning.min_tokens` is omitted on warm requests so `max_tokens: 1` is accepted)
      - `priority: -1` (never preempts real user voice/chat requests and never triggers virtual-pool spill)
    - *Triggers & Fleet Safety (per-conversation subentry config):*
      - `prewarm_mode`: `"off"` (default) | `"when_loaded"` (auto-warm only when the model is already `open` — never forces a cold/parked model to swap in on a multi-model fleet) | `"always"` (also wakes the model on HA startup or after a Radiance restart, ideal for a pinned primary voice model).
      - Automatic triggers via `RadianceCoordinator`: detects Radiance server restarts (`uptime_s` drop) and model reloads/restores (`state` → `"open"` or `loads`/`restores` counter bump), plus initial HA setup / subentry reload. Deduplicated by `(model_generation_id, prompt_and_tools_hash)` with debouncing so repeated polls never re-warm unnecessarily.
      - Explicit action `radiance.warm_cache` (targeting one or more `conversation` entities) so users can also warm from automations (e.g. morning routine, arrival home, or periodic keep-warm before `prefix-cache-ttl` expires).
    - *Caveats to surface in docs/UI:* Live entity state changes or dynamic Jinja (`now()`) inside a custom user prompt shift the first differing token and shorten the cached prefix; pairing HA pre-warming with Radiance's `prefix-cache-ttl` (or `prefix-cache-save` for graceful restarts) gives the best results.
  - **History Trimming:** Optional `max_history` (keeping system message + last N turns cleanly without splitting tool call/result pairs).
  - **Thinking Controls:** Expose clean user-facing options:
    - `thinking_mode`: `model_default` | `off` (`enable_thinking: false` / `reasoning_effort: "none"`) | `effort` (`low`/`medium`/`high` from `capabilities.reasoning_efforts` when known)
    - Optional `thinking_max_tokens` (mapped to `reasoning: {max_tokens: N}` — critical for voice latency so thinking models don't ramble before speaking!).
  - **Attachments:** Read `image/*` and (when `capabilities.documents` is true or user enables it) `application/pdf` & `text/*` in the executor (`hass.async_add_executor_job`), encoding as `data:<mime>;base64,...` (`image_url` for images, OpenAI `file` part for PDFs/text).
  - **Cold-Start / Swap Resilience:** Use a short connect timeout (e.g. 10 s) and generous read/sock-read timeout (e.g. 300 s, matching Radiance's default `scheduler.load-timeout`) so a model waking from cold/parked state doesn't spuriously time out. Parse Radiance's structured error `code` (`insufficient_memory`, `load_timeout`, `load_failed`, `context_length_exceeded`) into clear translated `HomeAssistantError` messages.

### 4.3 TTS (`tts.py` + `client/speech_stream.py`)

**Target HA API:** `TextToSpeechEntity` implementing `async_supports_streaming_input() -> True`, `async_stream_tts_audio(TTSAudioRequest)`, and `async_get_tts_audio(message, language, options)`.

- **Streaming Mode (Default, `WS /v1/audio/speech/stream?model=<model>`):**
  1. Connect WebSocket to `ws(s)://<host>/v1/audio/speech/stream?model=<url-encoded-model>`.
  2. Send `session.config`:
     ```json
     {
       "type": "session.config",
       "model": "<model>",
       "response_format": "pcm",
       "stream_audio": true,
       "split_granularity": "clause",
       "text_input_mode": "buffered",
       "voice": "<optional_voice>",
       "instructions": "<optional_instructions>"
     }
     ```
     - **Why `response_format: "pcm"` (not `"wav"`)?** In `speech_stream.cpp:358`, `wav` emits a fresh WAV header at the beginning of *every* sentence. Requesting raw `pcm` lets our integration emit **one single streaming WAV header** (`nframes = 0`, using `sample_rate` and `channels` from the first `audio.start` event — identical to HA's `wyoming/tts.py`), followed by all raw 16-bit LE PCM binary frames across every sentence until `session.done`. This yields a single gapless, click-free `TTSAudioResponse("wav", data_gen())`.
     - **Why `split_granularity: "clause"` (configurable: `clause` / `sentence` / `none`)?** For voice assistants, `clause` minimizes time-to-first-audio (TTFA) while preserving natural prosody on models like Ming-3.0-TTS and Breeze-TTS-2.
     - **Omit unset fields:** Do **not** send `speed` unless `!= 1.0`, and do **not** send `voice`/`instructions` if empty (Radiance models reject unsupported fields or non-1.0 speeds). Do **not** send `language` on WS (rejected by current `speech_stream.cpp` `kFields`; tracked in upstream recommendations).
  3. **Concurrent Writer & Reader:**
     - Background task (registered via `entry.async_create_background_task` or `asyncio.Task` cancelled in `data_gen`'s `finally`) iterates `async for chunk in request.message_gen:` and sends `{"type": "input.text", "text": chunk}` (ignoring empty chunks), then sends `{"type": "input.done"}`.
     - `data_gen()` reads WS frames:
       - First `audio.start` → emit 44-byte streaming WAV header (`wave.open` with `sample_rate`, `channels`, `sampwidth=2`, `nframes=0`).
       - Binary frames → `yield frame` immediately!
       - `audio.done` with `error: true` or `error` event → raise `HomeAssistantError` with server message.
       - `session.done` → send `{"type": "session.close"}` and break.
     - Always close the WS in `finally` (if a user interrupts/cancels playback, closing the WS causes Radiance's `speech_stream_run` to cancel the active `AudioTicket` immediately, freeing the GPU!).
- **Batch Mode (`POST /v1/audio/speech`):**
  - Used by `async_get_tts_audio` (and when streaming is disabled on the TTS subentry).
  - Requests `response_format: "wav"` (returns complete WAV bytes) and passes `language` when configured.
- **Dynamic Voice Discovery:**
  - On setup / refresh (cached in coordinator or fetched lazily when the model is open), query `GET /v1/audio/voices?model=<id>` which returns `{"voices": [...library], "builtin": [...]}` (merging with card `capabilities.audio_voices`).
  - Expose voices via `async_get_supported_voices(language)` and support custom voice names when `audio_voice_free` is true (e.g. Ming-3.0-TTS `US_Emma`).

### 4.4 AI Task (`ai_task.py` + `client/media.py`)

- **`RadianceAITaskEntity` (`subentry_type == "ai_task_data"`):**
  - `AITaskEntityFeature.GENERATE_DATA | AITaskEntityFeature.SUPPORT_ATTACHMENTS`, plus `AITaskEntityFeature.GENERATE_IMAGE` when an `image_model` is configured (or the selected model supports `image_generation`).
  - `_async_generate_data`: Reuses `RadianceBaseLLMEntity._async_handle_chat_log` with `structure` converted via `probatio.to_openapi(structure, ..., openapi_version="3.1.0")` into `response_format: {"type": "json_schema", "json_schema": {"name": ..., "schema": ..., "strict": true}}`.
  - `_async_generate_image`:
    - Without attachments → `POST /v1/images/generations` (JSON).
    - With image attachments → `POST /v1/images/edits` (multipart `image` / `image[]`).
    - Snaps requested/configured `size` against card `image_size_multiple` and `image_max_output_pixels` (reusing the exact snapping rules from `radiance_client.py`).
    - Decodes `data[0].b64_json`, inspects `width`/`height`/`mime_type` via Pillow in executor, returns `GenImageTaskResult`.
- **`RadianceEvaluationEntity` (`subentry_type == "ai_task_evaluate"`):**
  - `AITaskEntityFeature.EVALUATE | AITaskEntityFeature.SUPPORT_ATTACHMENTS`.
  - Calls `POST /v1/systemone` with `{"model": ..., "state": "" if task.state is None else task.state, "questions": task.questions, "images": [...]}` and maps `answers` directly into `NoulAnswer`, `ChoiceAnswer`, `ScoreAnswer` (matching Radiance's [systemone.cpp](file:///home/david/Development/radiance/core/server/adapters/systemone.cpp)).

---

## 5. Basic Fleet Monitoring (v1)

A lightweight `RadianceCoordinator(DataUpdateCoordinator)` (default poll interval: 30 s) keeps entity count modest and useful:

- **Data sources:**
  1. `GET /health` + `GET /v1/models` (always works with normal API key or no key)
  2. `GET /admin/fleet` (attempted when `enable_fleet_monitoring` is enabled; if it returns 401/403, log a single warning and silently fall back to `/v1/models` + `/health` without breaking AI platforms!)
- **Entities (created under one Hub Device for the Radiance server):**
  - `binary_sensor`: **Server Healthy** (`device_class: connectivity`)
  - `sensor`: **Loaded Models** (count of models with `state == "open"`, attributes listing model IDs by state)
  - `sensor`: **Requests In Flight** (sum of `in_flight` across fleet / `/health`)
  - `sensor`: **Uptime** (diagnostic, disabled by default or enabled as timestamp/duration)
- **Per-GPU Sensors (only when `/admin/fleet` returns `cards`):**
  - Grouped under a child device per card (`GPU 0: <card.name>`, `via_device` → Hub):
    - **VRAM Used** (bytes → GiB, or `%` with used/total/process bytes in attributes)
    - **GPU Busy** (`%`)
    - **Temperature** (`°C`, junction; memory temp in attributes when present)
    - **Power** (`W`, when reported by driver)
- **Per-Model State Sensor (from `/v1/models` or `/admin/fleet`):**
  - One `sensor` per configured model (enum state: `cold`, `loading`, `open`, `parked`, `failed`, etc.) with attributes (`tp`, `cards`, `in_flight`, `waiting`, `vram_bytes_per_card`, `pinned`, `load_progress`, `error_code`, `aliases`).

---

## 6. Implementation Phases

### Phase 1: Project Scaffold & Native Client (`client/`)
1. Initialize HACS repo scaffolding (`hacs.json`, `pyproject.toml`, `manifest.json`, ruff/mypy/pytest config).
2. Build `custom_components/radiance/client/` (`aiohttp`-based):
   - Core HTTP client (`/version`, `/health`, `/v1/models`, `/admin/fleet`, `/v1/audio/voices`), auth headers, structured error mapping.
   - Streaming SSE chat completions parser (content, `reasoning_content`, incremental tool calls).
   - Image generation/edit + `/v1/systemone` decision client.
   - Streaming WS TTS client (`/v1/audio/speech/stream`) + batch HTTP TTS (`/v1/audio/speech`).
   - Streaming WS STT client (`/v1/realtime`) + batch HTTP STT (`/v1/audio/transcriptions`).
3. Unit tests for all client modules using local `aiohttp.web` test servers (real HTTP/SSE/WebSocket round-trips, including cancellation and error paths).

### Phase 2: Config Flow, Hub Setup & Fleet Monitoring
1. Implement `config_flow.py` (`ConfigFlow` + `ConfigSubentryFlow` for all 5 subentry types, capability-aware model selection with cold-model fallback, reauth/reconfigure).
2. Implement `__init__.py`, `coordinator.py`, `diagnostics.py`, `binary_sensor.py`, `sensor.py`.
3. Add config flow & coordinator/sensor tests.

### Phase 3: Conversation & AI Task Platforms
1. Implement `entity.py` (shared streaming chat log loop, tool calling + arg repair, attachments, thinking controls, `X-Session-Id`).
2. Implement `conversation.py` (including opt-in prefix-cache pre-warming on Radiance restart/model load + `radiance.warm_cache` action) and `ai_task.py` (`RadianceAITaskEntity` + `RadianceEvaluationEntity`).
3. Add comprehensive tests (streaming deltas, tool loops, structured JSON output, image gen/edit, decision evaluation).

### Phase 4: Streaming TTS & STT Platforms
1. Implement `tts.py` (`async_stream_tts_audio` with single-header PCM→WAV framing + `async_get_tts_audio` + dynamic voices).
2. Implement `stt.py` (`async_process_audio_stream_with_progress` with live `PartialSpeechResult` + `SpeechResult` + batch fallback).
3. Add tests covering full streaming pipelines, odd-byte PCM chunk boundaries, `<100 ms` commits, multi-turn >30 s splits, and mid-stream cancellation.

### Phase 5: Integration Polish & Documentation
1. End-to-end manual verification against a live Radiance server in Home Assistant Assist Pipeline (wake word → streaming STT → streaming LLM → streaming TTS).
2. Finalize `README.md`, `strings.json` / `translations/en.json`, HACS metadata, and CI workflow (pytest, ruff, hassfest/hacs validation).
