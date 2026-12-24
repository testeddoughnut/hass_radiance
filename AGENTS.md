# AGENTS.md

Guidelines for AI agents working on `hass_radiance`.

## Project Overview

**Radiance for Home Assistant** (`hass_radiance`) is a multipurpose HACS custom component targeting **Home Assistant 2026.12+** (Python 3.14+) that connects directly to a [Radiance](https://codeberg.org/StillDeadcode/radiance) inference server (single-model or multi-model fleet).

- **Domain**: `radiance`
- **Architecture**: Single Hub `ConfigEntry` per Radiance server + `ConfigSubentry` instances for `conversation`, `ai_task` (data/image & decision evaluation), `tts`, and `stt`, plus read-only fleet/GPU/cache-warm monitoring (`sensor`, `binary_sensor`).
- **Runtime dependencies**: Zero external PyPI packages (`manifest.json` `"requirements": []`). Built directly on Home Assistant's managed `aiohttp.ClientSession`, `probatio`, and `Pillow`.

---

## Repository Structure

```text
custom_components/radiance/
├── __init__.py          # Domain service (radiance.warm_cache), hub setup, RadianceRuntimeData
├── manifest.json        # domain, dependencies (conversation), after_dependencies (assist_pipeline, intent)
├── const.py             # Domain, config keys, defaults, subentry types, LOGGER
├── config_flow.py       # Hub ConfigFlow (user/reauth/reconfigure) + 5 ConfigSubentryFlow classes
├── coordinator.py       # DataUpdateCoordinator polling /health, /v1/models, optional /admin/fleet
├── diagnostics.py       # Redacted entry, subentry, model, and fleet diagnostics
├── entity.py            # RadianceBaseLLMEntity (ChatLog <-> /v1/chat/completions SSE & tool loop)
├── conversation.py      # Streaming ConversationEntity + opt-in prefix-cache pre-warming
├── ai_task.py           # RadianceAITaskEntity (data/JSON/image) & RadianceEvaluationEntity (/v1/systemone)
├── tts.py               # Streaming WS (/v1/audio/speech/stream) + batch HTTP TTS entity
├── stt.py               # Streaming WS (/v1/realtime) + batch HTTP STT entity
├── binary_sensor.py     # Hub server_health + per-conversation diagnostic cache_warmed binary sensor
├── sensor.py            # Hub, per-model state, and per-GPU (VRAM/busy/temp/power) sensors
├── services.yaml        # radiance.warm_cache service schema
├── strings.json         # Source UI translations (must stay identical to translations/en.json)
├── translations/en.json # English UI translations (keep in sync with strings.json)
└── client/              # Pure async aiohttp Radiance client (NO homeassistant.* imports!)
    ├── __init__.py
    ├── client.py        # HTTP/JSON, SSE chat, warm_cache, multipart images/STT, WS TTS & realtime STT
    ├── models.py        # Slotted dataclasses for /version, /health, /v1/models, /admin/fleet, chat, audio
    ├── media.py         # Image size snapping, streaming WAV header, PCM->WAV, /v1/systemone builder
    └── exceptions.py    # RadianceError hierarchy (Auth, Connection, ModelLoad, WebSocket)

tests/
├── conftest.py          # Lightweight real HomeAssistant fixture, create_config_entry, setup_radiance_entry
├── mock_radiance.py     # In-process aiohttp.web MockRadianceServer mirroring real Radiance HTTP/SSE/WS quirks
└── test_*.py            # Pure client/media unit tests + full HA integration tests per platform

scripts/
└── smoke_test.py        # Manual live smoke test against a running Radiance server

docs/
├── PLAN.md                              # Architecture plan and v1/v2 scope
└── UPSTREAM_RADIANCE_RECOMMENDATIONS.md # Documented Radiance server quirks & workarounds
```

---

## Development & Verification Commands

This repository uses `uv` and `tox` (`tox-uv`) with **Python 3.14+**.

```bash
# Install/sync dev dependencies
uv sync --group dev

# Run the full CI check suite (pytest, ruff check, ruff format --check, mypy)
uv run tox

# Or run checks individually
uv run pytest
uv run ruff check custom_components tests scripts
uv run ruff format --check custom_components tests scripts
uv run mypy custom_components

# Auto-format and fix lint issues
uv run ruff format custom_components tests scripts
uv run ruff check --fix custom_components tests scripts
```

### Live Smoke Test

To manually test against a running Radiance server (requires network access to the server; not run in CI):

```bash
uv run python scripts/smoke_test.py \
  --url http://localhost:8000 \
  --api-key "$RADIANCE_API_KEY" \
  --chat-model qwen4-35b \
  --tts-model ming3-tts \
  --stt-model qwen3-asr
```

### CI Workflows (`.github/workflows/ci.yml`)

Every push to `main` and every PR runs:

1. `uvx --with tox-uv tox` (`py314` pytest, `lint` ruff check + format check, `typecheck` mypy on `custom_components`)
2. Home Assistant `hassfest` validation
3. `hacs/action` integration validation

Always ensure `pytest`, `ruff check`, `ruff format --check`, and `mypy custom_components` pass before finishing a task.

---

## Architecture & Critical Invariants

### Hard Package Boundary (`client/`)

- `custom_components/radiance/client/` MUST NOT import anything from `homeassistant.*`. Keep it pure `aiohttp` + standard library so it remains independently unit-testable and extractable.
- All HA-specific translation (converting `RadianceError` to `HomeAssistantError`/`ConfigEntryAuthFailed`/`ConfigEntryNotReady`, reading HA `Attachment` files in executor threads, HA entities/flows) belongs outside `client/`.

### Home Assistant 2026.12 Conventions

- **Schemas use `probatio`**, not `voluptuous` (`probatio.Schema`, `probatio.Required`, `probatio.Optional`, `probatio.Secret`, and `probatio.to_openapi(..., openapi_version="3.1.0")` for LLM tools and structured output).
- **Runtime state** lives on typed `entry.runtime_data` (`RadianceRuntimeData`), never arbitrary `hass.data` string keys.
- **Load ordering**: `manifest.json` declares `"dependencies": ["conversation"]` and `"after_dependencies": ["assist_pipeline", "intent"]` so Assist satellites and timer tools are registered before prefix-cache pre-warming runs.
- **No blocking I/O on the event loop**: Reading attachment files (`Path.read_bytes`) and Pillow image decoding (`PIL.Image.open`) must run via `hass.async_add_executor_job(...)`.
- **Platform concurrency**: Set `PARALLEL_UPDATES = 0` on entity platforms.
- **Translations**: `custom_components/radiance/strings.json` and `custom_components/radiance/translations/en.json` MUST be kept identical whenever UI labels, config fields, errors, abort reasons, or entity translation keys change.
- **Secrets**: Mark API key fields with `probatio.Secret(CONF_API_KEY)` in `config_flow.py` and keep `CONF_API_KEY` in `TO_REDACT` in `diagnostics.py`.

### Radiance Server & Protocol Quirks

These are verified behaviors of live Radiance servers (2.12–2.13+) that must not be regressed:

- **Never wake cold models during discovery/probing**: On multi-model fleets, bare `GET /version` returns HTTP `400` (`?model=` required), and passing a cold model wakes it. `RadianceClient.probe_server()` checks `/health` and `/v1/models` first, then reads version from `/admin/fleet`, bare `/version`, or `/version?model=<already_resident>`.
- **Resident model states**: Radiance uses `"resident"` or `"open"` (`RESIDENT_STATES` in `client/models.py`), while single-model servers may omit `state` on `/v1/models`. Always check `card.is_resident` / `coordinator.is_model_open(model_id)` rather than comparing against a single literal string.
- **Graceful `/admin/fleet` degradation**: `/admin/fleet` may return `401`/`403` (non-admin or missing API key) or `404` (single-model server). `RadianceCoordinator` latches `_fleet_access_denied` and continues operating cleanly with `/health` + `/v1/models`.
- **Cold models & custom IDs in selectors**: Unloaded models may have empty `capabilities`. Config flow model dropdowns must present matching capable models first, then cold/unknown models, with `custom_value=True` so virtual pool IDs, aliases, and `base:lora` names always work.
- **Streaming TTS (`WS /v1/audio/speech/stream`)**:
  - Pass `?model=<id>` on the WebSocket URL and `Authorization: Bearer <key>` header when configured.
  - Radiance's `session.config` allowlist rejects `"language"`; do NOT send `"language"` in `session.config` (only in batch `POST /v1/audio/speech`).
  - `make_streaming_wav_header()` MUST write `0xFFFFFFFF` (unknown/streaming length) for both RIFF and `data` chunk sizes—never `0`, which breaks browser playback.
- **Realtime STT (`WS /v1/realtime`)**:
  - Pass `?model=<id>`, wait for `session.created`, then send `session.update` with `turn_detection: None` (HA Assist VAD controls turn end).
  - Re-align odd-length PCM chunks onto even 16-bit LE frame boundaries before `ws.send_bytes`.
  - Radiance rejects `input_audio_buffer.commit` with less than `100 ms` of audio (`REALTIME_MIN_COMMIT_SECONDS = 0.1`); follow `commit` with `input_audio_buffer.clear` as a FIFO fence so multi-turn auto-splits drain cleanly before yielding the final transcript.
  - Only use WS realtime for 16-bit mono WAV/PCM when streaming is enabled; fall back to batch `POST /v1/audio/transcriptions` otherwise.
- **Prefix-cache pre-warming (`conversation.py`, `binary_sensor.py`, `client.warm_cache`)**:
  - Sends `priority: -1`, `max_tokens: 1`, `temperature: 0.0`, stripping `reasoning.min_tokens` if configured. Prefers a system-only turn and automatically falls back on HTTP `400` to adding a minimal user message (for templates such as Gemma/Mistral).
  - Reuses `_last_llm_context` (or falls back to a timer-capable `assist_satellite` `device_id`) so HA's `AssistAPI` injects the exact same timer tool schemas and prompt prefix as live voice turns.
  - Tracks `WarmCacheStatus` on `entry.runtime_data.warm_status[subentry_id]` and notifies the paired diagnostic `RadianceCacheWarmedBinarySensor` via `add_warm_listener` / `notify_warm_update`. Warmth invalidates automatically when `boot_generation` (uptime drop) or `model_generations` (`(loads, restores)`) changes or the model is no longer open.
- **Image generation & editing (`ai_task.py`, `client/media.py`)**:
  - Snap sizes with `normalize_size(size, caps)` against `image_size_multiple` and `image_max_output_pixels`.
  - Omit `num_inference_steps` when `caps.image_fixed_steps` is set.
- **Decision evaluation (`ai_task.py`)**:
  - `SUBENTRY_AI_TASK_EVALUATE` maps HA `EvaluationTask` (`noul`, `choice`, `score` + optional image data URLs) directly onto `POST /v1/systemone`.

---

## Code Style & Typing Conventions

- Start every Python file with `from __future__ import annotations`.
- Use strict type annotations throughout `custom_components/` (`mypy` enforces `disallow_untyped_defs`, `disallow_incomplete_defs`, `disallow_untyped_calls`, `disallow_untyped_decorators`, `disallow_subclassing_any`, `warn_return_any`, `warn_unreachable`, `strict_equality`, `no_implicit_optional`).
- Put annotation-only imports under `if TYPE_CHECKING:` (Ruff `TC` rules are enabled).
- Mark overridden methods with `@override` from `typing`.
- Use `@dataclass(slots=True)` for data models and runtime state containers.
- Use `LOGGER` imported from `.const` (do not create per-module loggers).
- Follow Ruff formatting (line length 88, Python 3.14 target, sorted combined imports with `custom_components.radiance` as first-party).

---

## Testing Guidelines

- **No `pytest-homeassistant-custom-component`**: `tests/conftest.py` creates a lightweight real `HomeAssistant` instance with `tmp_path/custom_components` symlinked to the repo. `pytest.ini_options` explicitly disables `pytest_socket` and `respx` so tests talk over localhost sockets to `MockRadianceServer`.
- **Use `MockRadianceServer` (`tests/mock_radiance.py`)**: Keep the mock server faithful to real Radiance protocol rules (e.g., multi-model `/version` 400 without `?model=`, `session.config` field allowlist, odd-length PCM rejection, `input_audio_buffer_commit_empty`). When adding support for a new Radiance route or field, add it to `MockRadianceServer` first.
- **Test coverage**: Add unit tests in `tests/test_client.py` / `tests/test_media.py` for client/protocol logic and integration tests in the corresponding `tests/test_<platform>.py` for HA entity/flow/coordinator behavior.
- Mark any test that hits a live Radiance server with `@pytest.mark.live`.

---

## Checklists for Common Changes

### Adding or Modifying a Subentry Option

1. Add key and default constants in `custom_components/radiance/const.py`.
2. Expose the selector and cleanup logic in the matching subentry flow in `custom_components/radiance/config_flow.py`.
3. Consume the option in the target platform module (`entity.py`, `conversation.py`, `ai_task.py`, `tts.py`, or `stt.py`).
4. Update **both** `custom_components/radiance/strings.json` and `custom_components/radiance/translations/en.json` identically.
5. Add tests in `tests/test_config_flow.py` and the relevant platform test file.

### Adding a Radiance Endpoint or Capability

1. Add typed fields/dataclasses in `custom_components/radiance/client/models.py` and client methods in `custom_components/radiance/client/client.py` (or `media.py`), keeping `client/` free of HA imports.
2. Mirror the endpoint and its validation behavior in `tests/mock_radiance.py`.
3. Add client unit tests in `tests/test_client.py` (or `tests/test_media.py`) and platform integration tests.
4. If an upstream Radiance limitation requires a workaround, document it in `docs/UPSTREAM_RADIANCE_RECOMMENDATIONS.md`.
