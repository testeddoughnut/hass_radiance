"""Native async aiohttp client for Radiance HTTP, SSE, and WebSocket endpoints."""

from __future__ import annotations

import asyncio
import base64
import codecs
import contextlib
import json
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urlsplit, urlunsplit

import aiohttp

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterable, Mapping

from .exceptions import (
    RadianceAuthError,
    RadianceConnectionError,
    RadianceError,
    RadianceModelLoadError,
    RadianceWebSocketError,
)
from .media import (
    build_systemone_payload,
    make_streaming_wav_header,
    normalize_size,
    pcm_to_wav,
)
from .models import (
    AudioVoices,
    ChatCompletionResponse,
    ChatStreamChunk,
    ChatUsage,
    FleetStatus,
    GeneratedImage,
    HealthStatus,
    ModelCapabilities,
    ModelCard,
    RealtimeTranscriptEvent,
    ServerVersion,
    ToolCallDelta,
)

MODEL_LOAD_ERROR_CODES = frozenset(
    {
        "insufficient_memory",
        "load_timeout",
        "load_failed",
        "weights_unavailable",
        "unsupported",
    }
)

# Minimum audio Radiance's /v1/realtime accepts on input_audio_buffer.commit (100 ms)
REALTIME_MIN_COMMIT_SECONDS = 0.1

# Default user-turn text anchor paired with `input_audio` for multimodal chat STT
DEFAULT_AUDIO_CHAT_USER_PROMPT = "Transcribe the full audio verbatim."


def normalize_base_url(url: str) -> str:
    """Normalize a Radiance server base URL (no trailing slash or /v1 suffix)."""
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    parts = urlsplit(cleaned)
    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
        or parts.query
        or parts.fragment
    ):
        raise ValueError(f"Invalid Radiance URL: {url!r}")
    return cleaned


def _parse_chat_chunk(data: dict[str, Any]) -> ChatStreamChunk:
    """Parse one OpenAI/Radiance chat completion SSE JSON object."""
    chunk = ChatStreamChunk(
        model=data.get("model") if isinstance(data.get("model"), str) else None
    )
    raw_usage = data.get("usage")
    if isinstance(raw_usage, dict):
        chunk.usage = ChatUsage.from_dict(raw_usage)

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return chunk
    first = choices[0]
    if not isinstance(first, dict):
        return chunk

    finish = first.get("finish_reason")
    if isinstance(finish, str):
        chunk.finish_reason = finish

    delta = first.get("delta")
    if not isinstance(delta, dict):
        return chunk

    role = delta.get("role")
    if isinstance(role, str):
        chunk.role = role

    content = delta.get("content")
    if isinstance(content, str):
        chunk.content = content

    reasoning = delta.get("reasoning_content")
    if not isinstance(reasoning, str):
        reasoning = delta.get("reasoning")
    if isinstance(reasoning, str):
        chunk.reasoning_content = reasoning

    raw_tool_calls = delta.get("tool_calls")
    if isinstance(raw_tool_calls, list):
        for tc in raw_tool_calls:
            if not isinstance(tc, dict):
                continue
            idx = tc.get("index", 0)
            if not isinstance(idx, int) or isinstance(idx, bool):
                idx = 0
            tc_id = tc.get("id") if isinstance(tc.get("id"), str) else None
            fn = tc.get("function")
            fn_name: str | None = None
            fn_args: str | None = None
            if isinstance(fn, dict):
                if isinstance(fn.get("name"), str):
                    fn_name = fn["name"]
                if isinstance(fn.get("arguments"), str):
                    fn_args = fn["arguments"]
            chunk.tool_calls.append(
                ToolCallDelta(index=idx, id=tc_id, name=fn_name, arguments=fn_args)
            )
    return chunk


class RadianceClient:
    """Lightweight native async client for a Radiance server."""

    def __init__(
        self,
        base_url: str,
        session: aiohttp.ClientSession,
        *,
        api_key: str | None = None,
        connect_timeout: float = 10.0,
        request_timeout: float = 300.0,
    ) -> None:
        """Initialize the client with a caller-managed aiohttp session."""
        self.base_url = normalize_base_url(base_url)
        self._session = session
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self._connect_timeout = connect_timeout
        self._request_timeout = request_timeout

    def _url(self, path: str, params: Mapping[str, str] | None = None) -> str:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urlencode(params)}"
        return url

    def _ws_url(self, path: str, params: Mapping[str, str] | None = None) -> str:
        parts = urlsplit(self.base_url)
        ws_scheme = "wss" if parts.scheme == "https" else "ws"
        full_path = f"{parts.path.rstrip('/')}{path}"
        query = urlencode(params) if params else ""
        return urlunsplit((ws_scheme, parts.netloc, full_path, query, ""))

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _timeout(
        self,
        *,
        total: float | None = None,
        sock_read: float | None = None,
    ) -> aiohttp.ClientTimeout:
        return aiohttp.ClientTimeout(
            total=total,
            sock_connect=self._connect_timeout,
            sock_read=sock_read if sock_read is not None else self._request_timeout,
        )

    async def _raise_for_status(self, resp: aiohttp.ClientResponse) -> None:
        if resp.status < 400:
            return
        retry_after: float | None = None
        if (ra_raw := resp.headers.get("Retry-After")) is not None:
            with contextlib.suppress(ValueError):
                retry_after = float(ra_raw)

        text = await resp.text()
        message = text[:500] or resp.reason or f"HTTP {resp.status}"
        code: str | None = None
        param: str | None = None
        error_type: str | None = None
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                if isinstance(err.get("message"), str):
                    message = err["message"]
                if isinstance(err.get("code"), str):
                    code = err["code"]
                if isinstance(err.get("param"), str):
                    param = err["param"]
                if isinstance(err.get("type"), str):
                    error_type = err["type"]
            elif isinstance(err, str):
                message = err

        kwargs: dict[str, Any] = {
            "status": resp.status,
            "code": code,
            "param": param,
            "error_type": error_type,
            "retry_after": retry_after,
        }
        if resp.status in (401, 403):
            raise RadianceAuthError(message, **kwargs)
        if code in MODEL_LOAD_ERROR_CODES or resp.status == 503:
            raise RadianceModelLoadError(message, **kwargs)
        raise RadianceError(message, **kwargs)

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        data: aiohttp.FormData | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        try:
            async with self._session.request(
                method,
                self._url(path, params),
                json=json_body,
                data=data,
                headers=self._headers(headers),
                timeout=self._timeout(
                    total=timeout,
                    sock_read=timeout if timeout is not None else self._request_timeout,
                ),
            ) as resp:
                await self._raise_for_status(resp)
                return await resp.json(content_type=None)
        except RadianceError:
            raise
        except (aiohttp.ClientError, TimeoutError) as err:
            raise RadianceConnectionError(
                f"Failed to communicate with Radiance at {self.base_url}: {err}"
            ) from err

    # ------------------------------------------------------------------ Discovery & Fleet

    async def get_version(
        self,
        *,
        model: str | None = None,
        timeout: float = 10.0,
    ) -> ServerVersion:
        """Fetch server version metadata from GET /version."""
        params = {"model": model} if model else None
        data = await self._request_json(
            "GET", "/version", params=params, timeout=timeout
        )
        if not isinstance(data, dict):
            raise RadianceError("Unexpected /version response format")
        return ServerVersion.from_dict(data)

    async def probe_server(
        self, *, timeout: float = 10.0
    ) -> tuple[ServerVersion, list[ModelCard], HealthStatus]:
        """Validate connectivity, auth, and fetch version without waking cold models.

        Multi-model Radiance fleets require `?model=` on `GET /version`, so we
        always check `/health` and `/v1/models` first, then pull `version` from
        `/admin/fleet`, bare `/version`, or `/version?model=<resident>`.
        """
        health = await self.get_health(timeout=timeout)
        models = await self.list_models(timeout=timeout)

        # Prefer /admin/fleet for version on multi-model servers (never wakes models)
        try:
            fleet = await self.get_fleet(timeout=timeout)
            return (
                ServerVersion(version=fleet.version, engine="radiance"),
                models,
                health,
            )
        except RadianceError:
            pass

        # Single-model servers answer bare GET /version directly
        try:
            version = await self.get_version(timeout=timeout)
            return version, models, health
        except RadianceError:
            pass

        # Multi-model server without admin access: query /version on an already-resident model
        for card in models:
            if card.is_resident and card.parent is None:
                try:
                    version = await self.get_version(model=card.id, timeout=timeout)
                    return version, models, health
                except RadianceError:
                    break

        is_radiance = any(m.owned_by == "radiance" for m in models) or bool(
            health.models
        )
        return (
            ServerVersion(
                version="unknown",
                engine="radiance" if is_radiance else "unknown",
            ),
            models,
            health,
        )

    async def get_health(self, *, timeout: float = 10.0) -> HealthStatus:
        """Fetch health summary from GET /health."""
        data = await self._request_json("GET", "/health", timeout=timeout)
        if not isinstance(data, dict):
            raise RadianceError("Unexpected /health response format")
        return HealthStatus.from_dict(data)

    async def list_models(self, *, timeout: float = 10.0) -> list[ModelCard]:
        """Fetch configured model cards from GET /v1/models."""
        data = await self._request_json("GET", "/v1/models", timeout=timeout)
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise RadianceError("Unexpected /v1/models response format")
        return [
            ModelCard.from_dict(item)
            for item in data["data"]
            if isinstance(item, dict) and item.get("id")
        ]

    async def get_fleet(self, *, timeout: float = 10.0) -> FleetStatus:
        """Fetch multi-model fleet & GPU telemetry from GET /admin/fleet."""
        data = await self._request_json("GET", "/admin/fleet", timeout=timeout)
        if not isinstance(data, dict):
            raise RadianceError("Unexpected /admin/fleet response format")
        return FleetStatus.from_dict(data)

    async def list_voices(self, model: str, *, timeout: float = 10.0) -> AudioVoices:
        """Fetch available library & built-in voices for a TTS model."""
        data = await self._request_json(
            "GET",
            "/v1/audio/voices",
            params={"model": model},
            timeout=timeout,
        )
        if not isinstance(data, dict):
            raise RadianceError("Unexpected /v1/audio/voices response format")
        return AudioVoices.from_dict(data)

    # ------------------------------------------------------------------ Chat & Pre-warming

    async def chat_completion_stream(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> AsyncGenerator[ChatStreamChunk]:
        """Stream SSE chunks from POST /v1/chat/completions."""
        body: dict[str, Any] = {**payload, "stream": True}
        if "stream_options" not in body and "usage" not in body:
            body["stream_options"] = {"include_usage": True}
        extra_headers: dict[str, str] = {"Accept": "text/event-stream"}
        if session_id:
            extra_headers["X-Session-Id"] = session_id

        try:
            async with self._session.post(
                self._url("/v1/chat/completions"),
                json=body,
                headers=self._headers(extra_headers),
                timeout=self._timeout(total=None, sock_read=self._request_timeout),
            ) as resp:
                await self._raise_for_status(resp)
                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                buffer = ""
                async for raw_bytes in resp.content.iter_any():
                    buffer += decoder.decode(raw_bytes)
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.rstrip("\r")
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            return
                        try:
                            event_obj = json.loads(data_str)
                        except ValueError:
                            continue
                        if isinstance(event_obj, dict):
                            if isinstance(event_obj.get("error"), dict):
                                err = event_obj["error"]
                                raise RadianceError(
                                    str(err.get("message", "Stream error")),
                                    code=err.get("code")
                                    if isinstance(err.get("code"), str)
                                    else None,
                                    error_type=err.get("type")
                                    if isinstance(err.get("type"), str)
                                    else None,
                                )
                            yield _parse_chat_chunk(event_obj)
                tail = (buffer + decoder.decode(b"", final=True)).strip()
                if tail.startswith("data:"):
                    data_str = tail[5:].strip()
                    if data_str and data_str != "[DONE]":
                        with contextlib.suppress(ValueError):
                            event_obj = json.loads(data_str)
                            if isinstance(event_obj, dict):
                                if isinstance(event_obj.get("error"), dict):
                                    err = event_obj["error"]
                                    raise RadianceError(
                                        str(err.get("message", "Stream error")),
                                        code=err.get("code")
                                        if isinstance(err.get("code"), str)
                                        else None,
                                        error_type=err.get("type")
                                        if isinstance(err.get("type"), str)
                                        else None,
                                    )
                                yield _parse_chat_chunk(event_obj)
        except RadianceError:
            raise
        except (aiohttp.ClientError, TimeoutError) as err:
            raise RadianceConnectionError(
                f"Chat stream failed against {self.base_url}: {err}"
            ) from err

    async def chat_completion(
        self,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> ChatCompletionResponse:
        """Execute a non-streaming POST /v1/chat/completions request."""
        body = {**payload, "stream": False}
        extra_headers = {"X-Session-Id": session_id} if session_id else None
        data = await self._request_json(
            "POST",
            "/v1/chat/completions",
            json_body=body,
            headers=extra_headers,
        )
        if not isinstance(data, dict):
            raise RadianceError("Unexpected chat completion response")
        choices = data.get("choices")
        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
        ):
            raise RadianceError("Chat completion returned no choices")
        first = choices[0]
        raw_msg = first.get("message")
        msg: dict[str, Any] = raw_msg if isinstance(raw_msg, dict) else {}
        raw_content = msg.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        raw_reasoning = msg.get("reasoning_content")
        if not isinstance(raw_reasoning, str):
            raw_reasoning = msg.get("reasoning")
        reasoning = raw_reasoning if isinstance(raw_reasoning, str) else None
        raw_usage = data.get("usage")
        usage = ChatUsage.from_dict(raw_usage) if isinstance(raw_usage, dict) else None
        return ChatCompletionResponse(
            content=content,
            reasoning_content=reasoning,
            finish_reason=first.get("finish_reason")
            if isinstance(first.get("finish_reason"), str)
            else None,
            model=data.get("model") if isinstance(data.get("model"), str) else None,
            usage=usage,
        )

    async def warm_cache(
        self,
        model: str,
        system_prompt: str,
        *,
        tools: list[dict[str, Any]] | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> ChatCompletionResponse:
        """Pre-warm Radiance's KV prefix cache and linear-attention checkpoints.

        Sends a low-priority (`priority: -1`), 1-token chat completion with the
        exact system prompt and tool schema. Prefers a system-only turn so
        Radiance snapshots linear-attention state right at `history_end`, and
        automatically falls back to adding a minimal user turn if a model's chat
        template refuses system-only messages with HTTP 400.
        """
        base_payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system_prompt}],
            "max_tokens": 1,
            "temperature": 0.0,
            "priority": -1,
            "add_generation_prompt": True,
        }
        if tools:
            base_payload["tools"] = tools
        if extra_params:
            for key, value in extra_params.items():
                if key == "reasoning" and isinstance(value, dict):
                    # Omit min_tokens so max_tokens=1 is never rejected
                    filtered = {k: v for k, v in value.items() if k != "min_tokens"}
                    if filtered:
                        base_payload["reasoning"] = filtered
                elif key not in (
                    "max_tokens",
                    "max_completion_tokens",
                    "stream",
                    "priority",
                ):
                    base_payload[key] = value

        try:
            return await self.chat_completion(base_payload)
        except RadianceError as err:
            if err.status != 400:
                raise
            # Fallback for templates (e.g. Gemma/Mistral) requiring a user message
            fallback_payload = {
                **base_payload,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": " "},
                ],
            }
            return await self.chat_completion(fallback_payload)

    # ------------------------------------------------------------------ Images & Decisions

    async def generate_image(
        self,
        model: str,
        prompt: str,
        *,
        size: str | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
        n: int = 1,
        output_format: str | None = None,
        caps: ModelCapabilities | None = None,
    ) -> list[GeneratedImage]:
        """Generate image(s) via POST /v1/images/generations."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": normalize_size(size, caps),
        }
        if n > 1:
            payload["n"] = n
        if steps and steps > 0 and not (caps and caps.image_fixed_steps):
            payload["num_inference_steps"] = steps
        if negative_prompt and negative_prompt.strip():
            payload["negative_prompt"] = negative_prompt.strip()
        if guidance_scale is not None and guidance_scale > 0:
            payload["guidance_scale"] = guidance_scale
        if seed is not None and seed >= 0:
            payload["seed"] = seed
        if output_format:
            payload["output_format"] = output_format

        data = await self._request_json(
            "POST", "/v1/images/generations", json_body=payload
        )
        return self._parse_images(data)

    async def edit_image(
        self,
        model: str,
        prompt: str,
        images: list[tuple[str, bytes, str]],
        *,
        size: str | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        mask: tuple[str, bytes, str] | None = None,
        caps: ModelCapabilities | None = None,
    ) -> list[GeneratedImage]:
        """Edit image(s) via multipart POST /v1/images/edits."""
        form = aiohttp.FormData()
        form.add_field("model", model)
        form.add_field("prompt", prompt)
        if size:
            form.add_field("size", normalize_size(size, caps))
        if steps and steps > 0 and not (caps and caps.image_fixed_steps):
            form.add_field("num_inference_steps", str(steps))
        if guidance_scale is not None and guidance_scale > 0:
            form.add_field("guidance_scale", str(guidance_scale))

        field_name = "image" if len(images) == 1 else "image[]"
        for filename, content, mime in images:
            form.add_field(field_name, content, filename=filename, content_type=mime)
        if mask is not None:
            m_name, m_bytes, m_mime = mask
            form.add_field("mask", m_bytes, filename=m_name, content_type=m_mime)

        data = await self._request_json("POST", "/v1/images/edits", data=form)
        return self._parse_images(data)

    @staticmethod
    def _parse_images(data: Any) -> list[GeneratedImage]:
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise RadianceError("Image endpoint returned unexpected payload")
        results: list[GeneratedImage] = []
        for item in data["data"]:
            if not isinstance(item, dict) or not isinstance(item.get("b64_json"), str):
                continue
            revised = (
                item["revised_prompt"]
                if isinstance(item.get("revised_prompt"), str)
                else None
            )
            results.append(
                GeneratedImage(b64_json=item["b64_json"], revised_prompt=revised)
            )
        if not results:
            raise RadianceError("No image data returned by Radiance")
        return results

    async def evaluate_decision(
        self,
        model: str,
        state: Any,
        questions: dict[str, Any],
        *,
        images: list[str] | None = None,
    ) -> dict[str, Any]:
        """Call POST /v1/systemone for decision-model evaluation."""
        payload = build_systemone_payload(model, state, questions, images)
        data = await self._request_json("POST", "/v1/systemone", json_body=payload)
        if not isinstance(data, dict):
            raise RadianceError("Unexpected /v1/systemone response format")
        return data

    # ------------------------------------------------------------------ Audio TTS

    async def synthesize_speech(
        self,
        model: str,
        text: str,
        *,
        voice: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
        speed: float | None = None,
        split_granularity: str | None = None,
        response_format: str = "wav",
    ) -> bytes:
        """Synthesize complete audio via POST /v1/audio/speech."""
        payload: dict[str, Any] = {
            "model": model,
            "input": text,
            "response_format": response_format,
        }
        if voice and voice.strip():
            payload["voice"] = voice.strip()
        if instructions and instructions.strip():
            payload["instructions"] = instructions.strip()
        if language and language.strip():
            payload["language"] = language.strip()
        if speed is not None and speed != 1.0:
            payload["speed"] = speed
        if split_granularity:
            payload["split_granularity"] = split_granularity

        try:
            async with self._session.post(
                self._url("/v1/audio/speech"),
                json=payload,
                headers=self._headers(),
                timeout=self._timeout(total=None, sock_read=self._request_timeout),
            ) as resp:
                await self._raise_for_status(resp)
                return await resp.read()
        except RadianceError:
            raise
        except (aiohttp.ClientError, TimeoutError) as err:
            raise RadianceConnectionError(
                f"Speech synthesis failed against {self.base_url}: {err}"
            ) from err

    async def stream_speech(
        self,
        model: str,
        text_stream: AsyncIterable[str],
        *,
        voice: str | None = None,
        instructions: str | None = None,
        split_granularity: str = "clause",
        speed: float | None = None,
        wrap_wav: bool = True,
    ) -> AsyncGenerator[bytes]:
        """Stream speech audio over WS /v1/audio/speech/stream as text arrives.

        Requests raw 16-bit LE PCM from Radiance and, when `wrap_wav` is True,
        emits a single streaming WAV header on the first `audio.start` event so
        multi-sentence replies form one seamless WAV stream.
        """
        ws_url = self._ws_url("/v1/audio/speech/stream", {"model": model})
        config_msg: dict[str, Any] = {
            "type": "session.config",
            "model": model,
            "response_format": "pcm",
            "stream_audio": True,
            "split_granularity": split_granularity,
            "text_input_mode": "buffered",
        }
        if voice and voice.strip():
            config_msg["voice"] = voice.strip()
        if instructions and instructions.strip():
            config_msg["instructions"] = instructions.strip()
        if speed is not None and speed != 1.0:
            config_msg["speed"] = speed

        try:
            ws = await self._session.ws_connect(
                ws_url,
                headers=self._headers(),
                timeout=aiohttp.ClientWSTimeout(
                    ws_receive=self._request_timeout, ws_close=10.0
                ),
            )
        except (aiohttp.ClientError, TimeoutError) as err:
            raise RadianceConnectionError(
                f"Failed to open speech stream WebSocket at {ws_url}: {err}"
            ) from err

        sender_exc: BaseException | None = None

        async def _send_text() -> None:
            nonlocal sender_exc
            try:
                await ws.send_json(config_msg)
                async for chunk in text_stream:
                    if chunk:
                        await ws.send_json({"type": "input.text", "text": chunk})
                await ws.send_json({"type": "input.done"})
            except asyncio.CancelledError:
                raise
            except Exception as err:
                sender_exc = err
                if not ws.closed:
                    with contextlib.suppress(Exception):
                        await ws.close()
                raise

        sender_task = asyncio.create_task(_send_text())
        header_sent = False

        try:
            while True:
                try:
                    msg = await ws.receive()
                except (aiohttp.ClientError, TimeoutError) as err:
                    if sender_exc is not None:
                        break
                    raise RadianceConnectionError(
                        f"Speech stream WebSocket receive failed: {err}"
                    ) from err

                if msg.type is aiohttp.WSMsgType.BINARY:
                    if msg.data:
                        yield msg.data
                elif msg.type is aiohttp.WSMsgType.TEXT:
                    try:
                        event = json.loads(msg.data)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    ev_type = event.get("type")
                    if ev_type == "audio.start":
                        if wrap_wav and not header_sent:
                            sr = int(event.get("sample_rate") or 24000)
                            ch = int(event.get("channels") or 1)
                            yield make_streaming_wav_header(sr, ch, sample_width=2)
                            header_sent = True
                    elif ev_type == "audio.done":
                        if event.get("error"):
                            raise RadianceWebSocketError(
                                "Radiance speech synthesis failed for sentence"
                            )
                    elif ev_type == "session.done":
                        with contextlib.suppress(aiohttp.ClientError):
                            await ws.send_json({"type": "session.close"})
                        break
                    elif ev_type == "error":
                        raise RadianceWebSocketError(
                            str(event.get("message") or "Speech stream error"),
                            param=event.get("param")
                            if isinstance(event.get("param"), str)
                            else None,
                        )
                elif msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.CLOSED,
                ):
                    close_code = (
                        msg.data
                        if isinstance(msg.data, int) and not isinstance(msg.data, bool)
                        else ws.close_code
                    )
                    reason = (
                        msg.extra.strip()
                        if isinstance(msg.extra, str) and msg.extra.strip()
                        else None
                    )
                    if sender_exc is None and close_code not in (None, 1000):
                        detail = (
                            f"{close_code}: {reason}" if reason else str(close_code)
                        )
                        raise RadianceWebSocketError(
                            f"Speech stream closed unexpectedly (code {detail})",
                            close_code=close_code,
                        )
                    break
                elif msg.type is aiohttp.WSMsgType.ERROR:
                    if sender_exc is not None:
                        break
                    raise RadianceConnectionError(
                        f"Speech stream WebSocket error: {ws.exception()}"
                    )

            if sender_exc is not None:
                raise sender_exc
            # Propagate any sender failure (unless cancelled during normal close)
            if sender_task.done() and not sender_task.cancelled():
                sender_task.result()
            if wrap_wav and not header_sent:
                yield pcm_to_wav(b"", 24000)
        finally:
            if not sender_task.done():
                sender_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await sender_task
            if not ws.closed:
                await ws.close()

    # ------------------------------------------------------------------ Audio STT

    async def transcribe_audio(
        self,
        model: str,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        *,
        content_type: str = "audio/wav",
        language: str | None = None,
        prompt: str | None = None,
    ) -> str:
        """Transcribe a complete audio recording via POST /v1/audio/transcriptions."""
        form = aiohttp.FormData()
        form.add_field("model", model)
        form.add_field("response_format", "json")
        form.add_field(
            "file", audio_bytes, filename=filename, content_type=content_type
        )
        if language and language.strip():
            form.add_field("language", language.strip())
        if prompt and prompt.strip():
            form.add_field("prompt", prompt.strip())

        data = await self._request_json("POST", "/v1/audio/transcriptions", data=form)
        if isinstance(data, dict):
            text = data.get("text")
            if isinstance(text, str):
                return text
        raise RadianceError("Unexpected /v1/audio/transcriptions response")

    async def transcribe_audio_chat(
        self,
        model: str,
        audio_bytes: bytes,
        *,
        audio_format: str = "wav",
        system_prompt: str | None = None,
        user_prompt: str | None = DEFAULT_AUDIO_CHAT_USER_PROMPT,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> ChatCompletionResponse:
        """Transcribe audio via a multimodal LLM on POST /v1/chat/completions."""
        encoded = base64.b64encode(audio_bytes).decode("ascii")
        user_parts: list[dict[str, Any]] = [
            {
                "type": "input_audio",
                "input_audio": {
                    "data": encoded,
                    "format": audio_format,
                },
            }
        ]
        if user_prompt and user_prompt.strip():
            user_parts.append({"type": "text", "text": user_prompt.strip()})

        messages: list[dict[str, Any]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": user_parts})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if max_tokens is not None and max_tokens > 0:
            payload["max_tokens"] = max_tokens
        if extra_params:
            payload.update(extra_params)

        return await self.chat_completion(payload)

    async def stream_transcription(
        self,
        model: str,
        pcm_stream: AsyncIterable[bytes],
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        prompt: str | None = None,
        keywords: list[str] | None = None,
        delay: str | None = None,
    ) -> AsyncGenerator[RealtimeTranscriptEvent]:
        """Stream 16-bit LE mono PCM audio over WS /v1/realtime?model=<id>.

        Yields zero or more `partial` events (settled + tentative text across
        turns) followed by a single `completed` event once the audio stream ends
        and all turns settle.
        """
        ws_url = self._ws_url("/v1/realtime", {"model": model})
        try:
            ws = await self._session.ws_connect(
                ws_url,
                headers=self._headers(),
                timeout=aiohttp.ClientWSTimeout(
                    ws_receive=self._request_timeout, ws_close=10.0
                ),
            )
        except (aiohttp.ClientError, TimeoutError) as err:
            raise RadianceConnectionError(
                f"Failed to open realtime STT WebSocket at {ws_url}: {err}"
            ) from err

        transcription_cfg: dict[str, Any] = {
            "model": model,
            "language": language.strip() if language and language.strip() else None,
        }
        if prompt and prompt.strip():
            transcription_cfg["prompt"] = prompt.strip()
        if keywords:
            transcription_cfg["keywords"] = keywords
        if delay:
            transcription_cfg["delay"] = delay

        update_msg: dict[str, Any] = {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": sample_rate},
                        "transcription": transcription_cfg,
                        "turn_detection": None,
                    }
                },
            },
        }

        min_commit_bytes = int(sample_rate * 2 * REALTIME_MIN_COMMIT_SECONDS)
        session_ready = asyncio.Event()
        commit_sent = False
        commit_skipped_too_short = False
        sender_exc: BaseException | None = None
        fence_received = False

        async def _send_audio() -> None:
            nonlocal commit_sent, commit_skipped_too_short, sender_exc
            try:
                await session_ready.wait()
                pending_byte = b""
                total_bytes = 0
                async for chunk in pcm_stream:
                    if not chunk:
                        continue
                    data = pending_byte + chunk
                    if len(data) % 2:
                        pending_byte = data[-1:]
                        data = data[:-1]
                    else:
                        pending_byte = b""
                    if data:
                        total_bytes += len(data)
                        await ws.send_bytes(data)

                if total_bytes >= min_commit_bytes:
                    commit_sent = True
                    await ws.send_json({"type": "input_audio_buffer.commit"})
                    # FIFO fence: once `input_audio_buffer.cleared` arrives, every
                    # preceding `committed` event (auto-splits + final commit) has
                    # already been delivered on the server's session thread.
                    await ws.send_json({"type": "input_audio_buffer.clear"})
                else:
                    commit_skipped_too_short = True
                    await ws.close()
            except asyncio.CancelledError:
                raise
            except Exception as err:
                sender_exc = err
                if not ws.closed:
                    with contextlib.suppress(Exception):
                        await ws.close()
                raise

        sender_task: asyncio.Task[None] | None = None
        completed_turns: list[str] = []
        pending_committed: set[str] = set()
        settled_by_item: dict[str, str] = {}
        tentative_by_item: dict[str, str] = {}
        active_item_id: str | None = None
        last_partial: str = ""

        def _combined_partial() -> str:
            parts = [t for t in completed_turns if t]
            if active_item_id is not None and active_item_id not in pending_committed:
                cur = (
                    settled_by_item.get(active_item_id, "")
                    + tentative_by_item.get(active_item_id, "")
                ).strip()
                if cur:
                    parts.append(cur)
            return " ".join(parts).strip()

        try:
            sender_task = asyncio.create_task(_send_audio())
            while True:
                try:
                    msg = await ws.receive()
                except (aiohttp.ClientError, TimeoutError) as err:
                    if sender_exc is not None:
                        break
                    raise RadianceConnectionError(
                        f"Realtime STT WebSocket receive failed: {err}"
                    ) from err

                if msg.type is aiohttp.WSMsgType.TEXT:
                    try:
                        event = json.loads(msg.data)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    ev_type = event.get("type")

                    if ev_type == "session.created":
                        await ws.send_json(update_msg)
                    elif ev_type in (
                        "session.updated",
                        "transcription_session.updated",
                    ):
                        session_ready.set()
                    elif ev_type == "input_audio_buffer.committed":
                        item_id = event.get("item_id")
                        if isinstance(item_id, str):
                            pending_committed.add(item_id)
                    elif ev_type == "input_audio_buffer.cleared":
                        fence_received = True
                        if not pending_committed:
                            break
                    elif ev_type == "conversation.item.input_audio_transcription.delta":
                        item_id = event.get("item_id")
                        delta_text = event.get("delta")
                        if isinstance(item_id, str) and isinstance(delta_text, str):
                            active_item_id = item_id
                            settled_by_item[item_id] = (
                                settled_by_item.get(item_id, "") + delta_text
                            )
                            prev_tent = tentative_by_item.get(item_id, "")
                            if prev_tent:
                                if prev_tent.startswith(delta_text):
                                    tentative_by_item[item_id] = prev_tent[
                                        len(delta_text) :
                                    ]
                                else:
                                    tentative_by_item.pop(item_id, None)
                            combined = _combined_partial()
                            if combined and combined != last_partial:
                                last_partial = combined
                                yield RealtimeTranscriptEvent(
                                    kind="partial", text=combined, item_id=item_id
                                )
                    elif ev_type == "radiance.input_audio_transcription.tentative":
                        item_id = event.get("item_id")
                        tent_text = event.get("text")
                        if isinstance(item_id, str) and isinstance(tent_text, str):
                            active_item_id = item_id
                            tentative_by_item[item_id] = tent_text
                            combined = _combined_partial()
                            if combined and combined != last_partial:
                                last_partial = combined
                                yield RealtimeTranscriptEvent(
                                    kind="partial", text=combined, item_id=item_id
                                )
                    elif (
                        ev_type
                        == "conversation.item.input_audio_transcription.completed"
                    ):
                        item_id = event.get("item_id")
                        transcript = event.get("transcript")
                        if isinstance(item_id, str):
                            pending_committed.discard(item_id)
                            settled_by_item.pop(item_id, None)
                            tentative_by_item.pop(item_id, None)
                            if active_item_id == item_id:
                                active_item_id = None
                        if isinstance(transcript, str) and transcript.strip():
                            completed_turns.append(transcript.strip())
                        if fence_received and not pending_committed:
                            break
                    elif (
                        ev_type == "conversation.item.input_audio_transcription.failed"
                    ):
                        err_obj = event.get("error")
                        err_msg = (
                            str(err_obj.get("message"))
                            if isinstance(err_obj, dict) and err_obj.get("message")
                            else "Realtime transcription failed"
                        )
                        raise RadianceWebSocketError(err_msg)
                    elif ev_type == "error":
                        err_obj = event.get("error")
                        err_code = (
                            err_obj.get("code")
                            if isinstance(err_obj, dict)
                            and isinstance(err_obj.get("code"), str)
                            else None
                        )
                        err_msg = (
                            str(err_obj.get("message"))
                            if isinstance(err_obj, dict) and err_obj.get("message")
                            else "Realtime session error"
                        )
                        err_param = (
                            err_obj.get("param")
                            if isinstance(err_obj, dict)
                            and isinstance(err_obj.get("param"), str)
                            else None
                        )
                        if (
                            err_code == "input_audio_buffer_commit_empty"
                            and commit_sent
                        ):
                            continue
                        raise RadianceWebSocketError(
                            err_msg, code=err_code, param=err_param
                        )
                elif msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.CLOSED,
                ):
                    close_code = (
                        msg.data
                        if isinstance(msg.data, int) and not isinstance(msg.data, bool)
                        else ws.close_code
                    )
                    reason = (
                        msg.extra.strip()
                        if isinstance(msg.extra, str) and msg.extra.strip()
                        else None
                    )
                    if (
                        not commit_skipped_too_short
                        and sender_exc is None
                        and close_code
                        not in (
                            None,
                            1000,
                        )
                    ):
                        detail = (
                            f"{close_code}: {reason}" if reason else str(close_code)
                        )
                        raise RadianceWebSocketError(
                            f"Realtime STT closed unexpectedly (code {detail})",
                            close_code=close_code,
                        )
                    break
                elif msg.type is aiohttp.WSMsgType.ERROR:
                    if sender_exc is not None:
                        break
                    raise RadianceConnectionError(
                        f"Realtime STT WebSocket error: {ws.exception()}"
                    )

            if sender_exc is not None:
                raise sender_exc
            if sender_task.done() and not sender_task.cancelled():
                sender_task.result()

            yield RealtimeTranscriptEvent(
                kind="completed",
                text=" ".join(completed_turns).strip(),
            )
        finally:
            session_ready.set()
            if sender_task is not None and not sender_task.done():
                sender_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await sender_task
            if not ws.closed:
                await ws.close()
