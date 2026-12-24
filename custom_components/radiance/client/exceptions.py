"""Exceptions for the Radiance client."""

from __future__ import annotations


class RadianceError(Exception):
    """Base exception for Radiance API errors."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        param: str | None = None,
        error_type: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Initialize the Radiance error."""
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.param = param
        self.error_type = error_type
        self.retry_after = retry_after


class RadianceConnectionError(RadianceError):
    """Raised when the Radiance server cannot be reached or times out."""


class RadianceAuthError(RadianceError):
    """Raised when authentication fails (HTTP 401 or 403)."""


class RadianceModelLoadError(RadianceError):
    """Raised when a model fails to load (e.g. insufficient VRAM, timeout)."""


class RadianceWebSocketError(RadianceError):
    """Raised on WebSocket upgrade, close, or protocol errors."""

    def __init__(
        self,
        message: str,
        *,
        close_code: int | None = None,
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        """Initialize the WebSocket error."""
        super().__init__(message, code=code, param=param)
        self.close_code = close_code
