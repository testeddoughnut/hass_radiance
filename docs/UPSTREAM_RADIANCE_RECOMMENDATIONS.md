# Upstream Radiance Improvement Recommendations

Opportunities identified while designing and reviewing `hass_radiance` against Radiance **v2.13.0**. None of these are hard blockers for `hass_radiance` (each has a clean workaround on the Home Assistant side), but addressing them upstream in Radiance would improve capability discovery, streaming voice parity, and client ergonomics across all Radiance clients.

---

## 1. Expose Speech Recognition (ASR) & Aligner Capabilities in `/v1/models`

**Where:** `core/server/admin.cpp` (`Server::capabilities()`, lines 427–540)

**Current behavior:**
`Server::capabilities()` reports `audio_generation`, `image_generation`, `video_generation`, `decision`, `embedding`, `rerank`, and `classify`, but does **not** emit capability fields for ASR (`deps_.speech->transcribes()`) or forced alignment (`deps_.speech->aligns()`). In addition, ASR models like `Qwen/Qwen3-ASR-1.7B-hf` report `chat: true` alongside `audio: true`, so clients inspecting `GET /v1/models` cannot reliably distinguish ASR models from audio-input chat models or discover supported languages (even though `SpeechFormat::languages` and `deps_.mm->audio_max_samples()` are already known in C++).

**Recommendation:**
Add the following fields to `Server::capabilities()` (and propagate through `capabilities-cache` / virtual pool cards):
- `audio_transcription`: `bool` (`deps_.speech && deps_.speech->transcribes() && deps_.mm && deps_.mm->accepts(MediaKind::Audio)`)
- `audio_realtime`: `bool` (same + `deps_.mm->audio_max_samples() > 0`)
- `audio_align`: `bool` (`deps_.speech && deps_.speech->aligns()`)
- `audio_transcription_languages`: `string[]` (ISO codes from `deps_.speech->languages`, when `audio_transcription` is true)

**Impact on `hass_radiance`:**
Allows the STT subentry config flow to show *only* actual ASR models and dynamically populate `SpeechToTextEntity.supported_languages` per model instead of relying on a static fallback list.

---

## 2. Support `language` in `WS /v1/audio/speech/stream` (`session.config`)

**Where:** `core/server/speech_stream.cpp` (`kFields`, lines 192–196)

**Current behavior:**
`POST /v1/audio/speech` (`core/server/audio_gen.cpp`) accepts `"language"` for models whose template has a `{language}` slot, but `speech_stream.cpp` maintains a separate `kFields` allowlist for `session.config` that omits `"language"`. Passing `"language"` in `session.config` returns an error (`'language' is not a field of session.config`).

**Recommendation:**
Add `"language"` to `kFields` in `speech_stream.cpp` so streaming TTS sessions have full parameter parity with `POST /v1/audio/speech`.

**Impact on `hass_radiance`:**
Enables forwarding Home Assistant's per-request `language` option during streaming TTS sessions, not just batch HTTP TTS.

---

## 3. Preserve Fleet Lease Failure Reasons on WebSocket Upgrades

**Where:** `core/server/front.cpp` (`Front::forward_socket()`, lines 1679–1689)

**Current behavior:**
When `lease(...) != Got::Leased` during a WebSocket upgrade (`/v1/realtime`, `/v1/audio/speech/stream`), `Front::forward_socket` discards the `refusal` `HttpResponse` and unconditionally closes the socket with code `1008` and reason `"model '<name>' is not served here"` — even when the model *does* exist but failed to load due to `insufficient_memory`, `load_timeout`, `load_failed`, or auth/queue limits.

**Recommendation:**
Extract the error `code` / `message` from `refusal` (or send a JSON `error` frame before closing with an appropriate close code such as `1013` for transient `503` / `insufficient_memory` / `load_timeout` vs `1008` for unknown model).

**Impact on `hass_radiance`:**
Allows Home Assistant to surface accurate errors to users (e.g. "Model failed to load: insufficient VRAM" vs "Model not found") and distinguish retryable transient states from configuration mistakes.

---

## 4. Expose Audio Output Format & Language Capabilities in `Server::audio_caps()`

**Where:** `core/server/audio_gen.cpp` (`Server::audio_caps()`, lines 526–543)

**Current behavior:**
`audio_caps()` exposes `audio_response_formats` (`["wav", "pcm"]`), voices, and max seconds, but does not expose `audio_sample_rate`, `audio_channels`, whether the model's audio template accepts `{language}` (models like `Ming3-TTS` accept `language`, whereas `Breeze-TTS-2` rejects it with `"this model takes no language; it speaks the input's own"`), or whether `WS /v1/audio/speech/stream` / `stream_audio` is supported for that model.

**Recommendation:**
Add `audio_sample_rate`, `audio_channels`, `audio_language` (bool or supported language list), and `audio_streaming` (or `audio_stream_audio`) to `audio_caps()`.

**Impact on `hass_radiance`:**
Lets clients inspect audio parameters ahead of time, hide or narrow the TTS `language` selector for models that speak the input's language directly, and accurately advertise streaming support on cold/cached model cards.

---

## 5. Export an OpenAPI / JSON Schema Specification for HTTP Routes

**Where:** `core/server/` (e.g. a build-time generator or `GET /openapi.json` endpoint)

**Current behavior:**
Radiance has strong internal schema discipline for kernel plugins (`abi/rad_op_schemas.h`, `rad-schemas`), and `core/server/oai.cpp` / `audio_gen.cpp` / `server.cpp` already maintain strict field allowlists (`kAcceptedChat`, `kFields`, etc.), plus `dashboard/src/lib/api.ts` defines TypeScript interfaces for `/admin/fleet` and `/stats`. However, there is no machine-readable OpenAPI or JSON Schema specification for the HTTP/WS API.

**Recommendation:**
Publish a machine-readable OpenAPI 3.1 (or JSON Schema) document covering at least Radiance's native extensions (`/v1/models` `capabilities`, `/admin/fleet`, `/stats`, `/v1/systemone`, `/v1/audio/voices`, `/v1/images/mask`, `/v1/videos`) and validate it in CI alongside the existing dashboard field tests.

**Impact on `hass_radiance`:**
Makes generating and contract-testing typed clients (Python, TypeScript, ComfyUI, Home Assistant) much easier and prevents silent drift across Radiance releases.

---

## 6. Optional: Push/SSE Fleet State Events

**Where:** `core/server/front.cpp` / `core/fleet/`

**Current behavior:**
Clients monitoring fleet state (`cold` → `loading` → `open` → `parked`) must poll `GET /admin/fleet` or `GET /v1/models`.

**Recommendation:**
An optional SSE endpoint (e.g. `GET /admin/fleet/events`) emitting model state transitions and `load_progress` updates would eliminate polling overhead for both the built-in dashboard and external integrations like Home Assistant.

---

## 7. Optional: Compressed Audio Formats (`opus` / `mp3`) for TTS

**Where:** `core/server/audio_gen.cpp` (`kSpeechFormats`)

**Current behavior:**
`/v1/audio/speech` only outputs uncompressed `wav` and `pcm`.

**Recommendation:**
Supporting `opus` or `mp3` (optional build dependency or FFmpeg/libopus when available) would reduce bandwidth for remote/Wi-Fi media players and mobile Home Assistant Companion App announcements (uncompressed PCM/WAV remains ideal for low-latency local streaming satellites).

---

## 8. Prefill-Only Cache Pre-Warming (`max_tokens: 0` or Dedicated Warm Route)

**Where:** `core/server/oai.cpp` (line 855, `max_tokens` validation) and `core/server/server.cpp`

**Current behavior:**
`POST /v1/chat/completions` rejects `max_tokens: 0` (`"must be >= 1, or -1 for no limit"`). Clients that want to pre-warm a system prompt and tool schema into the KV prefix cache (and linear-attention state checkpoints) must send `max_tokens: 1`, which pays for an unnecessary decode step + sampling and requires stripping `reasoning.min_tokens` if configured. Additionally, some model chat templates refuse a system-only `messages` list without a `user` turn.

**Recommendation:**
Allow `max_tokens: 0` (or a dedicated `POST /v1/chat/completions/warm` endpoint) that:
1. Renders `messages` (including system-only + `tools`) and runs prompt prefill only,
2. Populates KV prefix-cache blocks and snapshots linear-attention state at the exact end of the prefix (even without `add_generation_prompt` or a dummy `user` turn),
3. Skips sampling/decode and returns token counts (`prompt_tokens`, `cached_tokens`) immediately.

**Impact on `hass_radiance`:**
Makes HA's opt-in prefix-cache pre-warming cleaner, slightly faster, and universally compatible across all chat templates (including Gemma/Mistral templates that reject system-only chat turns).

---

## 9. Answer `GET /version` Directly on `Front` in Multi-Model Fleet Mode

**Where:** `core/server/front.cpp` (`Front::install_routes()`, lines 282–290)

**Current behavior:**
On a multi-model fleet server (observed on Radiance 2.13.0), `Front::install_routes()` only handles `/v1/models`, `/models`, `/v1/models/*id`, `/health`, `/v1/health`, and `/metrics` directly. `GET /version` is forwarded to a model engine, so calling `GET /version` without `?model=` returns HTTP `400` (`"this server serves several models (...); name one with 'model'"`) — and passing a cold model would wake it.

**Recommendation:**
Add `/version` to `Front`'s process-level `own` routes so `GET /version` returns `{"version": "...", "engine": "radiance", "abi_version": ...}` directly on both single-model and multi-model servers without requiring a model name or admin permissions.

**Impact on `hass_radiance`:**
Simplifies initial server discovery and version detection when `/admin/fleet` is restricted or all models are cold.

---

## 10. Serve `GET /v1/audio/voices` Without Waking Cold TTS Models in Fleet Mode

**Where:** `core/server/front.cpp` (`Front::install_routes()`, lines 282–306) and `core/server/audio_gen.cpp` (`Server::handle_voices()`, lines 545–570)

**Current behavior:**
`GET /v1/audio/voices?model=<id>` is not handled directly by `Front::own[]`; it is forwarded through `Front::forward()` → `lease()`, which loads a cold or parked TTS model into VRAM solely to list voice names (and can evict another model). However, library voices come from the configured `voice_dir` directory and built-in voices are already cached on the model card's `capabilities.audio_voices`.

**Recommendation:**
Answer `GET /v1/audio/voices` directly on `Front` using the configured voice directory plus cached `capabilities.audio_voices` when a model is cold/parked (or expose library voice names on `/v1/models` alongside `audio_voice_library`), reserving model leasing for actual synthesis requests.

**Impact on `hass_radiance`:**
Allows Home Assistant TTS setup and config flows to populate both voice-library and built-in voices immediately for cold/parked TTS models without waking them.

---

## 11. Require Multi-Pass Prefix Agreement (LocalAgreement) for `/v1/realtime` Settling

**Where:** `core/server/realtime.cpp` (`finish_pass()`, lines 864–870, and `start_pass()`, line 770)

**Current behavior:**
After `kSettleAfterSeconds` (1.0 s), `finish_pass()` permanently settles `ids[:-unsettled]` from a **single** interim pass whenever `ids.size() - unsettled > t->settled.size()`, and `start_pass()` forces every subsequent pass (including the final committed pass) to decode from `t->settled`. On mid-word truncated audio clips, autoregressive ASR models like Qwen3-ASR can transiently overshoot or echo context vocabulary on a single interim pass; when that overshoot exceeds `unsettled` tokens (3–10), the hallucinated tokens are frozen into `t->settled` and survive into the final transcript even when the full clip would transcribe cleanly in batch mode.

**Recommendation:**
Require longest-common-prefix agreement across at least two consecutive interim passes (e.g. LocalAgreement-2, optionally bounded by a plausible tokens-per-second cap) before advancing `t->settled`, and/or allow the final committed pass to re-decode cleanly when the committed transcript diverges significantly from speculative interim tokens.

**Impact on `hass_radiance`:**
Prevents transient mid-utterance context hallucinations or premature word guesses from being permanently locked into final Assist voice commands during low-latency streaming.

---

## 12. Model-Aware Keyword Formatting in `RadAudioFormat` and `/v1/realtime`

**Where:** `core/server/realtime.cpp` (`RealtimeSession::context()`, lines 185–192) and `abi/rad_builder.h` (`RadAudioFormat`)

**Current behavior:**
`WS /v1/realtime` accepts `session.audio.input.transcription.keywords`, while `POST /v1/audio/transcriptions` does not, and `RealtimeSession::context()` simply concatenates `keywords` onto `prompt` after `\n` joined by `", "` with no framing or label — regardless of architecture (models without a `{context}` slot such as Cohere Transcribe 2 silently ignore both). On Qwen3-ASR, placing an unlabeled comma-separated list directly after a prompt encourages mid-utterance copy-continuation across unrelated terms (`term1, term2, term3`).

**Recommendation:**
Let speech architecture plugins declare how (and whether) they format vocabulary hints (for example, newline-separated items or `Vocabulary: ...`), apply the same formatting consistently across `/v1/realtime` and `/v1/audio/transcriptions`, and expose context/keyword support in `/v1/models` capabilities.

**Impact on `hass_radiance`:**
Eliminates the need for `hass_radiance` to bypass `transcription.keywords` and pre-format newline-separated vocabulary inside `prompt` to prevent copy-continuation and keep KV prefix-cache digests aligned across realtime, batch, and pre-warming.


