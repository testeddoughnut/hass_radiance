# AGENTS.md

Guidelines for AI agents working on `hass_radiance`.

## Project Overview

**Radiance for Home Assistant** (`hass_radiance`) is a multipurpose HACS custom component targeting **Home Assistant 2026.12+** (Python 3.14+) that connects directly to a [Radiance](https://codeberg.org/StillDeadcode/radiance) inference server (single-model or multi-model fleet).

- **Domain**: `radiance`
- **Architecture**: Single Service `ConfigEntry` per Radiance server + `ConfigSubentry` instances for `conversation`, `ai_task` (data/image & decision evaluation), `tts`, and `stt`, plus read-only fleet/GPU/cache-warm monitoring (`sensor`, `binary_sensor`).
- **Runtime dependencies**: Zero external PyPI packages (`manifest.json` `"requirements": []`). Built directly on Home Assistant's managed `aiohttp.ClientSession`, `probatio`, and `Pillow`.

---

## Repository Structure

```text
custom_components/radiance/
├── __init__.py          # Domain service (radiance.warm_cache), server setup, RadianceRuntimeData
├── manifest.json        # domain, integration_type (service), dependencies (conversation), after_dependencies
├── const.py             # Domain, config keys, section keys, defaults, subentry types, LOGGER
├── config_flow.py       # Server ConfigFlow (user/reauth/reconfigure) + 5 ConfigSubentryFlow classes
├── coordinator.py       # DataUpdateCoordinator polling /health, /v1/models, optional /admin/fleet
├── diagnostics.py       # Redacted entry, subentry, model, fleet, and warm_status diagnostics
├── entity.py            # RadianceBaseLLMEntity (ChatLog <-> SSE & tool loop) + RadiancePrewarmEntity
├── conversation.py      # Streaming ConversationEntity + follow-up toggle + satellite pre-warming
├── ai_task.py           # RadianceAITaskEntity (data/JSON/image/prewarm) & RadianceEvaluationEntity (/v1/systemone)
├── tts.py               # Streaming WS (/v1/audio/speech/stream) + batch HTTP TTS entity (Jinja instructions)
├── stt.py               # Streaming WS (/v1/realtime), batch HTTP, & multimodal chat LLM STT (Jinja prompt, TargetSelector preseed, prewarm)
├── binary_sensor.py     # Server health + per-subentry diagnostic cache_warmed binary sensor
├── sensor.py            # Server, per-model state, and per-GPU (VRAM/busy/temp/power) sensors
├── icons.json           # MDI icons for entities, warm_cache service, and config flow sections
├── services.yaml        # radiance.warm_cache service schema
├── strings.json         # Source UI translations (must stay identical to translations/en.json)
├── translations/en.json # English UI translations (keep in sync with strings.json)
├── brand/               # Local HA brand icons (icon.png, icon@2x.png, dark_icon.png, dark_icon@2x.png)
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
├── prepare_release.py   # SemVer tag calculation, metadata stamping, & Conventional Commit changelog builder
├── smoke_test.py        # Manual live smoke test against a running Radiance server
└── tests/               # Unit tests for repository helper scripts (`uv run tox -e scripts`)

docs/
└── UPSTREAM_RADIANCE_RECOMMENDATIONS.md # Documented Radiance server quirks & workarounds
```

---

## Development & Verification Commands

This repository uses `uv` and `tox` (`tox-uv`) with **Python 3.14+**.

```bash
# Install/sync dev dependencies
uv sync --group dev

# Run the full CI check suite (pytest, ruff check, ruff format --check, mypy)
make test          # runs `uv run tox`

# Run tox plus local Home Assistant hassfest validation (via podman or docker)
make full-test     # runs `make test` + `make hassfest`

# Or run checks individually
uv run pytest
uv run tox -e scripts
uv run ruff check custom_components tests scripts
uv run ruff format --check custom_components tests scripts
uv run mypy custom_components

# Auto-format and fix lint issues
make format        # runs ruff format + ruff check --fix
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

### CI & Release Workflows (`.github/workflows/`)

- **`ci.yml`**: Every push to `main` and PR runs:
  1. `uvx --with tox-uv tox` (`py314` pytest, `lint` ruff check + format check, `typecheck` mypy on `custom_components`) + `0.0.0` version invariant check
  2. Home Assistant `hassfest` validation
  3. `hacs/action` integration validation
- **`scripts.yml`**: Runs `uvx --with tox-uv tox -e scripts` on `push`/`pull_request` filtered to `scripts/**` (or `.github/workflows/scripts.yml`), and on `workflow_dispatch`.
- **`release.yml`**: Manual `workflow_dispatch` ("click-to-release") taking `bump` (`patch` / `minor` / `major`) and `prerelease` (`bool`). `main` permanently stays at `"0.0.0"` in `manifest.json`, `pyproject.toml`, and `uv.lock`; a `prepare` stage computes the next SemVer tag, builds Conventional Commit release notes, and uploads stamped metadata once, fans out to parallel `tox`, `hassfest`, and `hacs/action` validation jobs, and then pauses `publish` on the `release` GitHub Environment for human approval before pushing the detached annotated `vX.Y.Z` tag (`main` untouched) and creating the GitHub Release.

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
- **Translations**: `custom_components/radiance/strings.json` and `custom_components/radiance/translations/en.json` MUST be kept identical whenever UI labels, config fields, errors, abort reasons, service fields, or entity translation keys change.
- **Secrets**: Mark API key fields with `probatio.Secret(CONF_API_KEY)` in `config_flow.py`, never echo `CONF_API_KEY` back in `suggested_values` on `reconfigure` (preserve the stored key when left blank), and keep `CONF_API_KEY` in `TO_REDACT` in `diagnostics.py`.
- **Entity naming**: Primary subentry entities (`conversation`, `ai_task`, `stt`) use `_attr_has_entity_name = True` and `_attr_name = None` so they inherit the subentry device name cleanly. `RadianceTTSEntity` MUST override `_attr_has_entity_name = False` and `self._attr_name = subentry.title` because HA Core's `SpeechManager._async_get_tts_audio` rejects any TTS entity whose `entity.name` is `None`.
- **Targeted services**: Domain services with `target:` in `services.yaml` must build schemas with `cv.TARGET_SERVICE_FIELDS`, resolve targets via `service.async_extract_entity_ids`, and never name custom fields after standard target keys (`entity_id`, `device_id`, `area_id`, `floor_id`, `label_id`—e.g. `warm_cache` uses `satellite_device_id`).
- **Chat sessions**: Always pass a `Context` to `chat_session.async_get_chat_session(hass, context=...)` (required for HA 2027.5+ compatibility).

### Config Flow & UI Conventions

- **Service / Server framing**: Keep `manifest.json` `"integration_type": "service"` and refer to the Radiance server as **"Server"** (not "Hub") in all user-facing UI strings. Use the inverted `CONF_SKIP_SSL_VALIDATION` toggle (`default=False`) inside the collapsed `advanced_settings` section alongside `CONF_ENABLE_FLEET_MONITORING` (`default=True`).
- **In-line help text (`data_description`)**: Every config and subentry form field MUST have a concise `data_description` explaining its purpose and default behavior, and field labels MUST stay clean (no parenthetical hints like `"(optional)"` or `"(0 = default)"`). Every KV-cached Jinja prompt (`conversation.prompt`, `stt.prompt`) MUST warn in `data_description` that rapidly changing dynamic template values cause KV-cache misses.
- **Consistent selectors**:
  - Use `TemplateSelector()` for all Jinja-rendered prompt/instruction fields (`conversation.prompt`, `tts.instructions`, `stt.prompt`). For `tts.instructions`, include `CONF_INSTRUCTIONS` in `SUPPORTED_OPTIONS` and render it into `default_options` so dynamic template output participates in HA's TTS cache key and allows per-call overrides.
  - Use `SelectSelector` with `multiple=True` and `mode=SelectSelectorMode.DROPDOWN` for `CONF_LLM_HASS_API`, tagging admin-only APIs with `f"{api.name} (Admin)" if api.requires_admin else api.name`, pruning stale API IDs on reconfigure, and clarifying in `data_description` that **Home Assistant (Admin)** only works for administrators (not voice assistant devices).
  - Use `TextSelector(TextSelectorConfig(multiple=True, type=TextSelectorType.TEXT))` for multi-item lists (`CONF_STT_KEYWORDS`, stored as `list[str]`).
  - Use `TargetSelector()` for `CONF_STT_PRESEED_TARGETS` (resolving selected floors, areas, devices, entities, and labels with exclusions, skipping disabled/hidden entries during label expansion and pruning stale IDs on reconfigure).
  - Use `LanguageSelector` for `CONF_LANGUAGE` in STT (narrowed to model-reported `audio_transcription_languages` when known).
  - Use `NumberSelectorMode.BOX` for numeric inputs so optional fields remain cleanly blankable.
  - Use `translation_key` with top-level `"selector"` entries in `strings.json` / `translations/en.json` for all fixed enum dropdowns (never hardcode English labels or expose raw lowercase slugs like `"xhigh"`).
- **Progressive disclosure & flat storage**: Keep primary fields (2–4) at the top of each form and group secondary options into collapsed `data_entry_flow.section(..., options=SectionConfig(collapsed=True))` blocks. Flatten sections back to flat `entry.data` / `subentry.data` on submit via `_flatten_section_data` and re-nest on reconfigure via `_nest_section_data` so runtime entities stay decoupled from UI layout.
- **Conditional visibility (`FieldCondition`)**: Use `data_entry_flow.Optional(..., visible=...)` for dependent fields (`reasoning_effort`, `reasoning_max_tokens`, `stt.language`, `stt.delay`). Because HA evaluates `visible` conditions within the same nesting level only, always keep controlling and dependent fields as siblings in the same schema or section.
- **Deduplicated LLM flows & capability-aware 2-step flows**: Keep shared Conversation / AI Task / STT schema builders and cleanup helpers on `_BaseLLMSubentryFlow`. Keep both AI Task and STT as 2-step flows (`init` model selection → `options`) so Step 2 only exposes options applicable to the selected model(s) (no image fields for text-only AI Task models, no chat/tool/reasoning/prewarm fields for image-only AI Task models, no `image_steps` for fixed-step image models, and capability-based STT mode defaults + conditional sections for `realtime` / `batch` / `chat` modes).
- **`hassfest` translation constraints**: Every key in `data_description` MUST exist in `data` at the same step or section level; never include raw URLs (`http://...`, `https://...`), HTML tags, or `[%key:...%]` references in translation strings (Markdown `**bold**` is valid); keep `strings.json` and `translations/en.json` byte-for-byte identical.
- **Local brand icons**: Keep `custom_components/radiance/brand/` (`icon.png`, `icon@2x.png`, `dark_icon.png`, `dark_icon@2x.png`) derived from Radiance's official mark in light/dark `--primary` blue.

### Radiance Server & Protocol Quirks

These are verified behaviors of live Radiance servers (2.12–2.13+) that must not be regressed:

- **Never wake cold models during discovery/probing**: On multi-model fleets, bare `GET /version` returns HTTP `400` (`?model=` required), and passing a cold model to `/version` or `GET /v1/audio/voices?model=<id>` wakes it. `RadianceClient.probe_server()` checks `/health` and `/v1/models` first, then reads version from `/admin/fleet`, bare `/version`, or `/version?model=<already_resident>`. Both `tts.py` and `config_flow.py` MUST guard `/v1/audio/voices` calls with `coordinator.is_model_open(...)`.
- **SSE & WebSocket stream resilience (`client/client.py`)**:
  - Decode SSE chat streams with `codecs.getincrementaldecoder("utf-8")` so multi-byte UTF-8 sequences split across TCP chunks never corrupt, and pass `stream_options: {"include_usage": True}` by default so Radiance emits final token and `cached_tokens` usage chunks.
  - Read WebSocket frames via `await ws.receive()` (not `async for msg in ws`, whose `__anext__` swallows `CLOSE` frames) so `1008` close codes and `msg.extra` close reasons surface as `RadianceWebSocketError`.
  - In `stream_speech` and `stream_transcription`, close the WebSocket immediately when the upstream sender coroutine raises so the receiver loop aborts and propagates the exception instead of hanging until the 300 s receive timeout.
- **Resident model states & LoRA children**: Radiance uses `"resident"` or `"open"` (`RESIDENT_STATES` in `client/models.py`), single-model servers may omit `state` on `/v1/models`, and LoRA child cards (`base:lora`) report `state=None` with `parent=<base>` (and are omitted from `/admin/fleet`). Always check `card.is_resident` / `coordinator.is_model_open(model_id)` and `coordinator.get_model_generation(model_id)` so LoRA children and routed virtual pools inherit residency and `(loads, restores)` generations from their base model.
- **Graceful `/admin/fleet` degradation**: `/admin/fleet` may return `401`/`403` (non-admin or missing API key) or `404` (single-model server). `RadianceCoordinator` latches `_fleet_access_denied` and continues operating cleanly with `/health` + `/v1/models`.
- **Cold models & custom IDs in selectors**: Unloaded models may have empty `capabilities`. Config flow model dropdowns must present matching capable models first, then cold/unknown models, with `custom_value=True` so virtual pool IDs, aliases, and `base:lora` names always work.
- **Streaming & batch TTS (`WS /v1/audio/speech/stream`, `POST /v1/audio/speech`)**:
  - Pass `?model=<id>` on the WebSocket URL and `Authorization: Bearer <key>` header when configured.
  - Radiance's `session.config` allowlist rejects `"language"`; do NOT send `"language"` in `session.config` (only in batch `POST /v1/audio/speech`). Do NOT expose `speed` in the TTS UI (`audio_gen.cpp` rejects any `speed != 1.0` across all audio models).
  - `make_streaming_wav_header()` MUST write `0xFFFFFFFF` (unknown/streaming length) for both RIFF and `data` chunk sizes—never `0`, which breaks browser playback—and `stream_speech(..., wrap_wav=True)` must yield a valid empty WAV header if an utterance produces zero spoken segments.
- **STT modes (`WS /v1/realtime`, `POST /v1/audio/transcriptions`, `POST /v1/chat/completions`)**:
  - Three-way `CONF_STT_MODE` (`realtime`, `batch`, `chat`, migrating legacy `CONF_STREAMING` booleans automatically):
    - `realtime`: Pass `?model=<id>`, wait for `session.created`, send `session.update` with `turn_detection: None` (HA Assist VAD controls turn end), re-align odd-length PCM chunks onto even 16-bit LE frame boundaries, skip commit below `100 ms` (`REALTIME_MIN_COMMIT_SECONDS = 0.1`), and follow `commit` with `input_audio_buffer.clear` as a FIFO fence. Only use WS realtime for 16-bit mono WAV/PCM; fall back to batch HTTP otherwise.
    - `batch`: Sends buffered WAV/OGG audio to `POST /v1/audio/transcriptions`.
    - `chat`: Sends base64 WAV/OGG audio (`input_audio`) plus a short trailing user text anchor (`"Transcribe the full audio verbatim."`) to `POST /v1/chat/completions` for audio-capable multimodal LLMs (e.g. Nemotron-3.5-Bolt-E4B, Gemma 4 E2B/E4B). Places automatic comma-separated vocabulary **ahead** of the transcription instruction, advertises broad multilingual `CHAT_SUPPORTED_LANGUAGES`, and defaults to greedy decoding (`temperature=0.0`), `thinking_mode="off"`, and `max_tokens=512` (expanding by `reasoning_max_tokens` when budgeted, or omitting `max_tokens` when thinking is enabled without a budget).
- **Prefix-cache pre-warming (`entity.py`, `conversation.py`, `ai_task.py`, `stt.py`, `binary_sensor.py`, `client.warm_cache`)**:
  - Unified via `RadiancePrewarmEntity` across conversation, text-capable AI Task, and chat-capable STT entities (image-only AI Task and decision evaluation entities do not participate).
  - Sends `priority: -1`, `max_tokens: 1`, `temperature: 0.0`, stripping `reasoning.min_tokens` if configured. Prefers a system-only turn and automatically falls back on HTTP `400` to adding a minimal user message (for templates such as Gemma/Mistral).
  - Conversation entities reuse `_last_llm_context` (or fall back to a timer-capable `assist_satellite` `device_id`) so HA's `AssistAPI` injects the exact same timer tool schemas and prompt prefix as live voice turns.
  - Only schedule background pre-warming on coordinator updates when `not self.is_cache_warmed` (never re-warm on steady-state 30 s polls, even when `DATE_TIME_PROMPT` or dynamic Jinja is present). Serialize `async_warm_cache` with `_prewarm_lock`, and refresh coordinator state after waking a cold model so `warm_gen` tracks the newly loaded `(loads, restores)` generation without double-warming.
  - Tracks `WarmCacheStatus` on `entry.runtime_data.warm_status[subentry_id]` and notifies the paired diagnostic `RadianceCacheWarmedBinarySensor` via `add_warm_listener` / `notify_warm_update`. Warmth invalidates automatically when `boot_generation` (uptime drop or outage recovery) or `model_generations` (`(loads, restores)`) changes or the model is no longer open.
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

## Git Hygiene

- **Logical, reviewable commits**: Break work into small, focused, logical commits rather than bundling unrelated changes together (for example, keep bug fixes, new features, refactors, and documentation updates in separate commits so each diff is easy to review and bisect).
- **Accurate commit messages**: Follow Conventional Commits style matching the repository history (`feat(scope): ...`, `fix(scope): ...`, `refactor(scope): ...`, `docs: ...`, `test(scope): ...`, `chore(scope): ...`). Keep the subject concise and accurate to the diff, and add a brief body explaining *why* when behavior or workarounds are non-obvious.
- **Line length**: Follow standard Git commit formatting—keep the subject line under 72 characters (ideally ≤ 50), separate subject and body with a blank line, and wrap body lines at 72 characters.
- **Keep commits green**: Aim for each commit to leave tests, linting, and type checking passing (`make test`).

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
