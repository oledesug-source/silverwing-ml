"""HTTP API for serving Silverwing models.

Provides a lightweight REST API using Python's built-in http.server
(no external dependencies required).
"""

from __future__ import annotations

import hmac
import json
import re
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from typing import Any

DEFAULT_MAX_BODY_BYTES = 64 * 1024   # request body cap (413 above this)
DEFAULT_TIMEOUT_SECONDS = 10.0       # socket timeout for reads
MAX_PROMPT_CHARS = 16_000
MAX_NEW_TOKENS_LIMIT = 1024
_CONTENT_LENGTH_RE = re.compile(r"^[0-9]{1,12}$")


@dataclass
class ApiResponse:
    """Standard API response envelope."""

    success: bool
    data: Any = None
    error: str = ""

    def to_json(self) -> str:
        return json.dumps({
            "success": self.success,
            "data": self.data,
            "error": self.error,
        }, ensure_ascii=False, indent=2)


class SilverwingHandler(BaseHTTPRequestHandler):
    """HTTP request handler for Silverwing inference.

    Endpoints:
        POST /generate   — generate text from a prompt (auth required if a token is set)
        GET  /health     — health check (always open)
        GET  /info       — model info (auth required if a token is set)

    Security controls: bounded request bodies (``max_body_bytes``), strict
    ``Content-Length`` validation, socket timeouts, bearer-token authentication
    (``api_token``, compared in constant time), and generic 500 responses that
    never echo internal exception text. There is no TLS, rate limiting or
    per-user identity; deploy behind a reviewed gateway for external exposure.
    """

    server_model = None  # Set by Runtime.serve()
    server_config = None
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    timeout = DEFAULT_TIMEOUT_SECONDS
    api_token: str | None = None

    # ------------------------------------------------------------------ #
    # Routing
    # ------------------------------------------------------------------ #

    def do_POST(self) -> None:
        if self.path != "/generate":
            self._send_error_json("Not found", 404)
            return
        if not self._authorized():
            return
        self._handle_generate()

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(ApiResponse(success=True, data={"status": "ok"}))
        elif self.path == "/info":
            if self._authorized():
                self._handle_info()
        else:
            self._send_error_json("Not found", 404)

    # ------------------------------------------------------------------ #
    # Authentication
    # ------------------------------------------------------------------ #

    def _authorized(self) -> bool:
        token = self.api_token
        if not token:
            return True  # loopback-only development mode; Runtime enforces this
        header = self.headers.get("Authorization", "")
        scheme, _, presented = header.partition(" ")
        if scheme != "Bearer" or not hmac.compare_digest(presented.strip(), token):
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Bearer realm="silverwing"')
            body = ApiResponse(success=False, error="Unauthorized").to_json().encode("utf-8")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(body)
            return False
        return True

    # ------------------------------------------------------------------ #
    # Body handling
    # ------------------------------------------------------------------ #

    def _read_body(self) -> bytes | None:
        """Return the request body, or None after sending an error response."""
        if self.headers.get("Transfer-Encoding") is not None:
            self._reject(400, "chunked or transfer-encoded bodies are not supported")
            return None
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._reject(411, "Content-Length header is required")
            return None
        raw_length = raw_length.strip()
        if not _CONTENT_LENGTH_RE.match(raw_length):
            self._reject(400, "Content-Length must be a non-negative integer")
            return None
        length = int(raw_length)
        if length > self.max_body_bytes:
            self._reject(413, f"request body exceeds {self.max_body_bytes} bytes")
            return None
        if length == 0:
            return b""
        data = self.rfile.read(length)
        if len(data) != length:
            self._reject(400, "request body was truncated")
            return None
        return data

    def _reject(self, status: int, message: str) -> None:
        # The unread body (if any) cannot be safely consumed; close the connection.
        self.close_connection = True
        self._send_error_json(message, status, extra_headers={"Connection": "close"})

    def _handle_generate(self) -> None:
        raw = self._read_body()
        if raw is None:
            return
        try:
            request = json.loads(raw.decode("utf-8")) if raw else {}
        except UnicodeDecodeError:
            self._send_error_json("request body must be UTF-8", 400)
            return
        except json.JSONDecodeError as exc:
            self._send_error_json(f"Invalid JSON: {exc.msg}", 400)
            return
        if not isinstance(request, dict):
            self._send_error_json("request body must be a JSON object", 400)
            return

        prompt = request.get("prompt", "")
        max_new_tokens = request.get("max_new_tokens", 128)
        temperature = request.get("temperature", 0.0)
        error = _validate_generate_fields(prompt, max_new_tokens, temperature)
        if error:
            self._send_error_json(error, 400)
            return
        if self.server_model is None:
            self._send_error_json("No model loaded", 503)
            return

        try:
            result = self.server_model.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=float(temperature),
            )
        except Exception as exc:  # classify without leaking internals
            from foundation.inference.generator import ContextLengthError

            if isinstance(exc, (ContextLengthError, ValueError)):
                self._send_error_json(str(exc), 400)
            else:
                self._send_error_json("internal error during generation", 500)
            return
        self._send_json(ApiResponse(
            success=True,
            data={"text": result.text, "token_ids": result.token_ids, "prompt": prompt},
        ))

    def _handle_info(self) -> None:
        model = self.server_model
        if model is None:
            self._send_error_json("No model loaded", 503)
            return
        config = self.server_config
        inner = getattr(model, "_model", None)
        block_size = inner.cfg.block_size if inner is not None else None
        self._send_json(ApiResponse(
            success=True,
            data={
                "model_id": getattr(config, "checkpoint_path", "unknown"),
                "max_new_tokens": getattr(model, "_max_new_tokens", None),
                "block_size": block_size,
                "max_body_bytes": self.max_body_bytes,
            },
        ))

    # ------------------------------------------------------------------ #
    # Responses
    # ------------------------------------------------------------------ #

    def _send_error_json(self, message: str, status: int, extra_headers: dict[str, str] | None = None) -> None:
        self._send_json(ApiResponse(success=False, error=message), status, extra_headers)

    def _send_json(
        self,
        response: ApiResponse,
        status: int = 200,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = response.to_json().encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass  # Suppress default logging


def _validate_generate_fields(prompt: Any, max_new_tokens: Any, temperature: Any) -> str | None:
    if not isinstance(prompt, str) or not prompt:
        return "Missing 'prompt' (must be a non-empty string)"
    if len(prompt) > MAX_PROMPT_CHARS:
        return f"prompt exceeds {MAX_PROMPT_CHARS} characters"
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
        return "'max_new_tokens' must be an integer"
    if not 0 <= max_new_tokens <= MAX_NEW_TOKENS_LIMIT:
        return f"'max_new_tokens' must be between 0 and {MAX_NEW_TOKENS_LIMIT}"
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        return "'temperature' must be a number"
    if not 0.0 <= float(temperature) <= 2.0:
        return "'temperature' must be between 0 and 2"
    return None
