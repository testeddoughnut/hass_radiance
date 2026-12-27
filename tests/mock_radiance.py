"""High-fidelity local mock Radiance HTTP/SSE/WebSocket server for tests."""

from __future__ import annotations

import base64
import binascii
import io
import json
from typing import Any

from aiohttp import WSMsgType, web
from PIL import Image

from custom_components.radiance.client.media import pcm_to_wav

ALLOWED_AUDIO_FORMATS = frozenset(
    {"wav", "mp3", "flac", "ogg", "opus", "m4a", "aac", "webm", "aiff"}
)


def _make_png_b64(width: int = 16, height: int = 16) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(12, 34, 56)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


DEFAULT_PNG_B64 = _make_png_b64()


def default_models() -> list[dict[str, Any]]:
    """Return a realistic multi-model fleet model list."""
    return [
        {
            "id": "qwen4-35b",
            "object": "model",
            "owned_by": "radiance",
            "state": "resident",
            "max_model_len": 131072,
            "metadata": {"display_name": "Qwen 4 35B"},
            "capabilities": {
                "chat": True,
                "tools": True,
                "reasoning": True,
                "reasoning_efforts": ["none", "minimal", "low", "medium", "high"],
                "grammar": True,
                "documents": True,
                "image": True,
            },
        },
        {
            "id": "cold-chat-model",
            "object": "model",
            "owned_by": "radiance",
            "state": "cold",
        },
        {
            "id": "qwen-image",
            "object": "model",
            "owned_by": "radiance",
            "state": "parked",
            "capabilities": {
                "chat": False,
                "image_generation": True,
                "image_edit": True,
                "image_edit_mask": True,
                "image_max_ref_images": 3,
                "image_size_multiple": 64,
                "image_max_output_pixels": 1024 * 1024,
                "image_default_size": "1024x1024",
                "image_default_steps": 20,
                "image_negative_prompt": True,
            },
        },
        {
            "id": "clef-2",
            "object": "model",
            "owned_by": "radiance",
            "state": "resident",
            "capabilities": {
                "chat": False,
                "decision": "clef",
                "image": True,
            },
        },
        {
            "id": "ming3-tts",
            "object": "model",
            "owned_by": "radiance",
            "state": "resident",
            "capabilities": {
                "chat": False,
                "audio_generation": True,
                "audio_kind": "speech",
                "audio_voice": True,
                "audio_voices": ["US_Emma"],
                "audio_voice_free": True,
                "audio_voice_library": True,
                "audio_instructions": True,
                "audio_instructions_required": False,
                "audio_response_formats": ["wav", "pcm"],
            },
        },
        {
            "id": "qwen3-asr",
            "object": "model",
            "owned_by": "radiance",
            "state": "resident",
            "capabilities": {
                "chat": True,
                "audio": True,
            },
        },
    ]


def default_fleet() -> dict[str, Any]:
    """Return a realistic /admin/fleet payload."""
    return {
        "version": "2.12.1",
        "uptime_s": 3600.0,
        "cards": [
            {
                "card": 0,
                "name": "Radeon AI PRO R9700",
                "vram_bytes": 32 * 1024**3,
                "free_bytes": 12 * 1024**3,
                "used_bytes": 20 * 1024**3,
                "process_bytes": 19 * 1024**3,
                "busy": 0.42,
                "mem_busy": 0.35,
                "power_w": 185.5,
                "temp_c": 61.0,
                "temp_mem_c": 68.0,
                "fan_pct": 45.0,
            }
        ],
        "models": [
            {
                "id": "qwen4-35b",
                "state": "resident",
                "aliases": ["chat"],
                "tp": 1,
                "cards": [0],
                "pinned": True,
                "in_flight": 1,
                "waiting": 0,
                "loads": 1,
                "unloads": 0,
                "parks": 0,
                "restores": 0,
                "vram_bytes_per_card": 18 * 1024**3,
            },
            {
                "id": "cold-chat-model",
                "state": "cold",
                "tp": 1,
                "cards": [0],
                "pinned": False,
                "in_flight": 0,
                "waiting": 0,
                "loads": 0,
                "unloads": 0,
                "parks": 0,
                "restores": 0,
            },
            {
                "id": "ming3-tts",
                "state": "resident",
                "tp": 1,
                "cards": [0],
                "pinned": False,
                "in_flight": 0,
                "waiting": 0,
                "loads": 1,
                "restores": 0,
            },
            {
                "id": "qwen3-asr",
                "state": "resident",
                "tp": 1,
                "cards": [0],
                "pinned": False,
                "in_flight": 0,
                "waiting": 0,
                "loads": 1,
                "restores": 0,
            },
        ],
        "groups": [],
        "host": {"budget_bytes": 64 * 1024**3, "held_bytes": 4 * 1024**3},
        "warm_up": {"queued": 0, "loading": None},
    }


class MockRadianceServer:
    """In-process mock Radiance server running on localhost."""

    def __init__(self, *, api_key: str | None = None) -> None:
        self.api_key = api_key
        self.version = "2.12.1"
        self.abi_version = 51
        self.models: list[dict[str, Any]] = default_models()
        self.fleet: dict[str, Any] = default_fleet()
        self.fleet_status_code: int = 200
        self.health_payload: dict[str, Any] = {
            "status": "ok",
            "model": "qwen4-35b",
            "in_flight": 1,
            "queue_cap": 32,
        }
        self.voices_payload: dict[str, Any] = {
            "voices": ["narrator"],
            "builtin": ["US_Emma"],
        }

        # Recorded requests for test assertions
        self.chat_requests: list[tuple[dict[str, Any], dict[str, str]]] = []
        self.voices_requests: list[str] = []
        self.image_requests: list[dict[str, Any]] = []
        self.edit_requests: list[dict[str, Any]] = []
        self.systemone_requests: list[dict[str, Any]] = []
        self.speech_requests: list[dict[str, Any]] = []
        self.speech_ws_configs: list[dict[str, Any]] = []
        self.speech_ws_texts: list[str] = []
        self.transcription_requests: list[dict[str, Any]] = []
        self.realtime_updates: list[dict[str, Any]] = []
        self.realtime_pcm_bytes: list[bytes] = []

        # Programmable behavior hooks
        self.chat_stream_chunks: list[dict[str, Any]] | None = None
        self.raw_sse_chunks: list[bytes] | None = None
        self.chat_response_queue: list[list[dict[str, Any]]] = []
        self.chat_error: tuple[int, dict[str, Any], dict[str, str]] | None = None
        self.chat_completion_text: str | None = None
        self.chat_completion_reasoning: str | None = None
        self.chat_completion_finish_reason: str = "stop"
        self.reject_system_only: bool = False
        self.auto_load_on_request: bool = False
        self.speech_ws_error: str | None = None
        self.image_revised_prompt: str | None = None
        self.realtime_transcript: str = "turn on the kitchen lights"
        self.realtime_partials: list[tuple[str, str]] = [
            ("turn on ", "the"),
            ("the kitchen ", "light"),
        ]
        self.realtime_auto_split_first_turn: str | None = None
        self.realtime_error_code: str | None = None

        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.base_url: str = ""

    def _check_auth(self, request: web.Request) -> web.Response | None:
        if not self.api_key:
            return None
        auth = request.headers.get("Authorization", "")
        if auth == f"Bearer {self.api_key}":
            return None
        return web.json_response(
            {
                "error": {
                    "message": "Invalid API key",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
            status=401,
        )

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/version", self._handle_version)
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/v1/models", self._handle_models)
        app.router.add_get("/admin/fleet", self._handle_fleet)
        app.router.add_get("/v1/audio/voices", self._handle_voices)
        app.router.add_post("/v1/chat/completions", self._handle_chat)
        app.router.add_post("/v1/images/generations", self._handle_image_gen)
        app.router.add_post("/v1/images/edits", self._handle_image_edit)
        app.router.add_post("/v1/systemone", self._handle_systemone)
        app.router.add_post("/v1/audio/speech", self._handle_speech)
        app.router.add_get("/v1/audio/speech/stream", self._handle_speech_stream)
        app.router.add_post("/v1/audio/transcriptions", self._handle_transcriptions)
        app.router.add_get("/v1/realtime", self._handle_realtime)

        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        sockets = self._site._server.sockets  # type: ignore[union-attr]
        port = sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    async def _handle_version(self, request: web.Request) -> web.Response:
        # Mirror Radiance multi-model Front: bare /version requires ?model=
        if len(self.models) > 1 and not request.query.get("model"):
            names = ", ".join(m["id"] for m in self.models)
            return web.json_response(
                {
                    "error": {
                        "message": f"this server serves several models ({names}); name one with `model`",
                        "type": "invalid_request_error",
                    }
                },
                status=400,
            )
        return web.json_response(
            {
                "version": self.version,
                "engine": "radiance",
                "abi_version": self.abi_version,
            }
        )

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response(self.health_payload)

    async def _handle_models(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        return web.json_response({"object": "list", "data": self.models})

    async def _handle_fleet(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        if self.fleet_status_code != 200:
            return web.json_response(
                {"error": {"message": "Admin access denied", "type": "auth_error"}},
                status=self.fleet_status_code,
            )
        return web.json_response(self.fleet)

    async def _handle_voices(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        self.voices_requests.append(request.query.get("model", ""))
        return web.json_response(self.voices_payload)

    def _maybe_mark_loaded(self, model_id: str) -> None:
        if not self.auto_load_on_request:
            return
        for model in self.models:
            if model.get("id") == model_id and model.get("state") != "resident":
                model["state"] = "resident"
        for fm in self.fleet.get("models", []):
            if fm.get("id") == model_id and fm.get("state") != "resident":
                fm["state"] = "resident"
                fm["loads"] = int(fm.get("loads", 0)) + 1

    async def _handle_chat(self, request: web.Request) -> web.StreamResponse:
        if err := self._check_auth(request):
            return err
        body = await request.json()
        self.chat_requests.append((body, dict(request.headers)))

        if self.chat_error is not None:
            status, payload, headers = self.chat_error
            return web.json_response(payload, status=status, headers=headers)

        self._maybe_mark_loaded(str(body.get("model", "")))

        messages = body.get("messages") or []
        has_input_audio = False
        for msg_idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for part_idx, part in enumerate(content):
                if not isinstance(part, dict) or part.get("type") != "input_audio":
                    continue
                has_input_audio = True
                field = f"messages[{msg_idx}].content[{part_idx}]"
                audio_obj = part.get("input_audio")
                if not isinstance(audio_obj, dict):
                    return web.json_response(
                        {
                            "error": {
                                "message": 'expected {"data": ..., "format": ...}',
                                "type": "invalid_request_error",
                                "param": f"{field}.input_audio",
                            }
                        },
                        status=400,
                    )
                fmt = audio_obj.get("format")
                if not isinstance(fmt, str) or fmt not in ALLOWED_AUDIO_FORMATS:
                    return web.json_response(
                        {
                            "error": {
                                "message": "unsupported audio format",
                                "type": "invalid_request_error",
                                "param": f"{field}.input_audio.format",
                            }
                        },
                        status=400,
                    )
                raw_b64 = audio_obj.get("data")
                if not isinstance(raw_b64, str) or not raw_b64:
                    return web.json_response(
                        {
                            "error": {
                                "message": "invalid base64",
                                "type": "invalid_request_error",
                                "param": f"{field}.input_audio.data",
                            }
                        },
                        status=400,
                    )
                try:
                    base64.b64decode(raw_b64, validate=True)
                except binascii.Error, ValueError:
                    return web.json_response(
                        {
                            "error": {
                                "message": "invalid base64",
                                "type": "invalid_request_error",
                                "param": f"{field}.input_audio.data",
                            }
                        },
                        status=400,
                    )

        if (
            self.reject_system_only
            and len(messages) == 1
            and messages[0].get("role") == "system"
        ):
            return web.json_response(
                {
                    "error": {
                        "message": "template requires at least one user message",
                        "type": "invalid_request_error",
                        "param": "messages",
                    }
                },
                status=400,
            )

        if not body.get("stream"):
            if self.chat_completion_text is not None:
                reply_text = self.chat_completion_text
            elif has_input_audio:
                reply_text = self.realtime_transcript
            else:
                reply_text = "ok"
            message_obj: dict[str, Any] = {
                "role": "assistant",
                "content": reply_text,
            }
            if self.chat_completion_reasoning is not None:
                message_obj["reasoning_content"] = self.chat_completion_reasoning
            usage_obj: dict[str, Any] = {
                "prompt_tokens": 120,
                "completion_tokens": 1,
                "total_tokens": 121,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
            if self.chat_completion_reasoning is not None:
                usage_obj["completion_tokens_details"] = {"reasoning_tokens": 16}
            return web.json_response(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": body.get("model", "qwen4-35b"),
                    "choices": [
                        {
                            "index": 0,
                            "message": message_obj,
                            "finish_reason": self.chat_completion_finish_reason,
                        }
                    ],
                    "usage": usage_obj,
                }
            )

        if self.raw_sse_chunks is not None:
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream"},
            )
            await resp.prepare(request)
            for raw_chunk in self.raw_sse_chunks:
                await resp.write(raw_chunk)
            await resp.write_eof()
            return resp

        chunks: list[dict[str, Any]]
        if self.chat_response_queue:
            chunks = self.chat_response_queue.pop(0)
        elif self.chat_stream_chunks is not None:
            chunks = self.chat_stream_chunks
        else:
            final_chunk: dict[str, Any] = {
                "model": body.get("model", "qwen4-35b"),
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "world!"},
                        "finish_reason": "stop",
                    }
                ],
            }
            stream_opts = body.get("stream_options")
            usage_opt = body.get("usage")
            include_usage = (
                isinstance(stream_opts, dict) and bool(stream_opts.get("include_usage"))
            ) or (isinstance(usage_opt, dict) and bool(usage_opt.get("include")))
            if include_usage:
                final_chunk["usage"] = {
                    "prompt_tokens": 50,
                    "completion_tokens": 5,
                    "total_tokens": 55,
                    "prompt_tokens_details": {"cached_tokens": 40},
                }
            chunks = [
                {
                    "model": body.get("model", "qwen4-35b"),
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "reasoning_content": "Let me check. ",
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "model": body.get("model", "qwen4-35b"),
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Hello "},
                            "finish_reason": None,
                        }
                    ],
                },
                final_chunk,
            ]

        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream"},
        )
        await resp.prepare(request)
        for chunk in chunks:
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def _handle_image_gen(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        body = await request.json()
        self.image_requests.append(body)
        item: dict[str, Any] = {"b64_json": DEFAULT_PNG_B64}
        if self.image_revised_prompt is not None:
            item["revised_prompt"] = self.image_revised_prompt
        return web.json_response(
            {
                "created": 1700000000,
                "data": [item],
            }
        )

    async def _handle_image_edit(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        reader = await request.multipart()
        fields: dict[str, Any] = {"files": []}
        while part := await reader.next():
            if part.filename:
                fields["files"].append((part.name, part.filename, await part.read()))
            else:
                fields[part.name] = await part.text()
        self.edit_requests.append(fields)
        item: dict[str, Any] = {"b64_json": DEFAULT_PNG_B64}
        if self.image_revised_prompt is not None:
            item["revised_prompt"] = self.image_revised_prompt
        return web.json_response(
            {
                "created": 1700000000,
                "data": [item],
            }
        )

    async def _handle_systemone(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        body = await request.json()
        self.systemone_requests.append(body)
        answers: dict[str, Any] = {}
        for q_id, q in (body.get("questions") or {}).items():
            q_type = q.get("type", "choice")
            if q_type == "noul":
                answers[q_id] = {"type": "noul", "noul": 0.87}
            elif q_type == "choice":
                options = list((q.get("criteria") or {}).keys())
                probs = {
                    opt: (0.8 if i == 0 else 0.2 / max(1, len(options) - 1))
                    for i, opt in enumerate(options)
                }
                answers[q_id] = {
                    "type": "choice",
                    "choice": options[0],
                    "confidence": probs[options[0]],
                    "probabilities": probs,
                }
            elif q_type == "score":
                levels = q.get("criteria") or []
                probs = {
                    str(i): (0.7 if i == 1 else 0.3 / max(1, len(levels) - 1))
                    for i in range(len(levels))
                }
                answers[q_id] = {
                    "type": "score",
                    "score": 1.0,
                    "confidence": 0.7,
                    "probabilities": probs,
                }
        return web.json_response({"answers": answers})

    async def _handle_speech(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        body = await request.json()
        self.speech_requests.append(body)
        wav = pcm_to_wav(b"\x01\x00\x02\x00" * 16, sample_rate=24000, channels=1)
        return web.Response(body=wav, content_type="audio/wav")

    async def _handle_speech_stream(
        self, request: web.Request
    ) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        if (
            self.api_key
            and request.headers.get("Authorization") != f"Bearer {self.api_key}"
        ):
            await ws.close(code=1008, message=b"unauthorized")
            return ws

        model_param = request.query.get("model")
        if not model_param:
            await ws.close(code=1008, message=b"name a model with ?model=")
            return ws

        if self.speech_ws_error:
            await ws.send_json(
                {"type": "error", "message": self.speech_ws_error, "param": None}
            )
            await ws.close(code=1008)
            return ws

        configured = False
        pending = ""
        sent_sentences = 0

        async def _emit_sentence(sentence: str) -> None:
            nonlocal sent_sentences
            idx = sent_sentences
            sent_sentences += 1
            await ws.send_json(
                {
                    "type": "audio.start",
                    "utterance_index": 0,
                    "sentence_index": idx,
                    "sentence_text": sentence,
                    "format": "pcm",
                    "sample_rate": 24000,
                    "channels": 1,
                }
            )
            # Emit two PCM chunks per sentence
            chunk_a = b"\x10\x00\x20\x00" * 4
            chunk_b = b"\x30\x00\x40\x00" * 4
            await ws.send_bytes(chunk_a)
            await ws.send_bytes(chunk_b)
            await ws.send_json(
                {
                    "type": "audio.done",
                    "utterance_index": 0,
                    "sentence_index": idx,
                    "total_bytes": len(chunk_a) + len(chunk_b),
                    "error": False,
                }
            )

        async for msg in ws:
            if msg.type is not WSMsgType.TEXT:
                continue
            ev = json.loads(msg.data)
            ev_type = ev.get("type")
            if ev_type == "session.config":
                # Mirror Radiance's speech_stream.cpp kFields check (rejects 'language')
                if "language" in ev:
                    await ws.send_json(
                        {
                            "type": "error",
                            "message": "'language' is not a field of session.config",
                            "param": "language",
                        }
                    )
                    continue
                self.speech_ws_configs.append(ev)
                configured = True
            elif ev_type == "input.text":
                if not configured:
                    await ws.send_json(
                        {"type": "error", "message": "send session.config first"}
                    )
                    continue
                text = ev.get("text", "")
                self.speech_ws_texts.append(text)
                pending += text
                while "." in pending:
                    sent, pending = pending.split(".", 1)
                    if sent.strip():
                        await _emit_sentence(sent.strip() + ".")
            elif ev_type == "input.done":
                if pending.strip():
                    await _emit_sentence(pending.strip())
                    pending = ""
                await ws.send_json(
                    {
                        "type": "session.done",
                        "utterance_index": 0,
                        "total_sentences": sent_sentences,
                    }
                )
            elif ev_type == "session.close":
                await ws.close(code=1000)
                break
        return ws

    async def _handle_transcriptions(self, request: web.Request) -> web.Response:
        if err := self._check_auth(request):
            return err
        reader = await request.multipart()
        fields: dict[str, Any] = {}
        while part := await reader.next():
            if part.filename:
                fields["file"] = (part.filename, await part.read())
            else:
                fields[part.name] = await part.text()
        self.transcription_requests.append(fields)
        return web.json_response({"text": self.realtime_transcript})

    async def _handle_realtime(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        if (
            self.api_key
            and request.headers.get("Authorization") != f"Bearer {self.api_key}"
        ):
            await ws.close(code=1008, message=b"unauthorized")
            return ws

        if not request.query.get("model"):
            await ws.close(code=1008, message=b"name a model with ?model=")
            return ws

        await ws.send_json(
            {
                "type": "session.created",
                "session": {"id": "sess_mock", "type": "transcription"},
            }
        )

        pcm_buf = bytearray()
        emitted_partials = False
        auto_split_emitted = False

        async for msg in ws:
            if msg.type is WSMsgType.BINARY:
                if len(msg.data) % 2 != 0:
                    await ws.send_json(
                        {
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "code": "invalid_value",
                                "message": "odd PCM chunk length",
                                "param": "audio",
                            },
                        }
                    )
                    continue
                pcm_buf.extend(msg.data)
                self.realtime_pcm_bytes.append(msg.data)

                if (
                    self.realtime_auto_split_first_turn
                    and not auto_split_emitted
                    and len(pcm_buf) >= 3200
                ):
                    auto_split_emitted = True
                    await ws.send_json(
                        {
                            "type": "input_audio_buffer.committed",
                            "item_id": "item_auto_1",
                        }
                    )
                    await ws.send_json(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "item_id": "item_auto_1",
                            "transcript": self.realtime_auto_split_first_turn,
                        }
                    )
                elif not emitted_partials and len(pcm_buf) >= 1600:
                    emitted_partials = True
                    for delta, tent in self.realtime_partials:
                        await ws.send_json(
                            {
                                "type": "conversation.item.input_audio_transcription.delta",
                                "item_id": "item_final",
                                "delta": delta,
                            }
                        )
                        await ws.send_json(
                            {
                                "type": "radiance.input_audio_transcription.tentative",
                                "item_id": "item_final",
                                "text": tent,
                            }
                        )
            elif msg.type is WSMsgType.TEXT:
                ev = json.loads(msg.data)
                ev_type = ev.get("type")
                if ev_type == "session.update":
                    self.realtime_updates.append(ev)
                    await ws.send_json(
                        {"type": "session.updated", "session": ev.get("session", {})}
                    )
                elif ev_type == "input_audio_buffer.commit":
                    if self.realtime_error_code == "input_audio_buffer_commit_empty":
                        await ws.send_json(
                            {
                                "type": "error",
                                "error": {
                                    "type": "invalid_request_error",
                                    "code": "input_audio_buffer_commit_empty",
                                    "message": "the buffer holds less than 100 ms of audio",
                                },
                            }
                        )
                        continue
                    await ws.send_json(
                        {
                            "type": "input_audio_buffer.committed",
                            "item_id": "item_final",
                        }
                    )
                    await ws.send_json(
                        {
                            "type": "conversation.item.input_audio_transcription.completed",
                            "item_id": "item_final",
                            "transcript": self.realtime_transcript,
                        }
                    )
                elif ev_type == "input_audio_buffer.clear":
                    await ws.send_json({"type": "input_audio_buffer.cleared"})
        return ws
