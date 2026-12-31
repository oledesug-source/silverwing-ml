"""SW-R08I: HTTP hardening tests against a real loopback server."""

from __future__ import annotations

import http.server
import json
import socket
import threading
from types import SimpleNamespace

import pytest

from foundation.inference.generator import ContextLengthError
from serving.api.server import MAX_NEW_TOKENS_LIMIT, SilverwingHandler
from serving.runtime import Runtime, RuntimeConfig


class FakeModel:
    _max_new_tokens = 16
    _model = SimpleNamespace(cfg=SimpleNamespace(block_size=32))

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.calls = 0

    def generate(self, prompt, max_new_tokens=16, temperature=0.0):
        self.calls += 1
        if self.mode == "context":
            raise ContextLengthError("prompt_tokens (30) + max_new_tokens (9) exceeds block_size 32")
        if self.mode == "crash":
            raise RuntimeError("SECRET internal path /srv/private/model.pt")
        return SimpleNamespace(text=f"echo:{prompt}", token_ids=[1, 2])


@pytest.fixture()
def serve():
    servers = []

    def _make(model=None, token=None, max_body=1024, timeout=2.0):
        attrs = {
            "server_model": model or FakeModel(),
            "server_config": RuntimeConfig(),
            "max_body_bytes": max_body,
            "timeout": timeout,
            "api_token": token,
        }
        handler = type("H", (SilverwingHandler,), attrs)
        srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv.server_address[1], attrs["server_model"]

    yield _make
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def raw(port: int, payload: bytes, *, half_close: bool = False) -> tuple[int, dict]:
    with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
        sock.sendall(payload)
        if half_close:
            sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            try:
                data = sock.recv(65536)
            except socket.timeout:
                break
            if not data:
                break
            chunks.append(data)
    response = b"".join(chunks)
    head, _, body = response.partition(b"\r\n\r\n")
    status = int(head.split(b" ")[1]) if head else 0
    try:
        parsed = json.loads(body.decode("utf-8")) if body else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        parsed = {"_raw": body[:200].decode("utf-8", "replace")}
    return status, parsed


def post(port: int, body: bytes, *, cl: str | None = None, extra: bytes = b"") -> tuple[int, dict]:
    headers = b"POST /generate HTTP/1.1\r\nHost: x\r\n"
    if cl is not None:
        headers += b"Content-Length: " + cl.encode() + b"\r\n"
    headers += extra + b"Connection: close\r\n\r\n"
    return raw(port, headers + body, half_close=True)


def good_body(**over) -> bytes:
    data = {"prompt": "hi", "max_new_tokens": 4, "temperature": 0.0}
    data.update(over)
    return json.dumps(data).encode()


# ----------------------------- Content-Length ------------------------------ #


def test_valid_request_succeeds(serve) -> None:
    port, model = serve()
    body = good_body()
    status, data = post(port, body, cl=str(len(body)))
    assert status == 200
    assert data["success"] is True and data["data"]["text"] == "echo:hi"
    assert model.calls == 1


def test_missing_content_length_rejected(serve) -> None:
    port, model = serve()
    status, data = post(port, good_body(), cl=None)
    assert status == 411 and data["success"] is False
    assert model.calls == 0


@pytest.mark.parametrize("value", ["abc", "+5", "1 2", "", "1.5", "0x10", "-1", "99999999999999999999"])
def test_invalid_content_length_rejected(serve, value: str) -> None:
    port, model = serve()
    status, _ = post(port, good_body(), cl=value)
    assert status in (400, 413)
    assert model.calls == 0


def test_negative_content_length_rejected(serve) -> None:
    port, _ = serve()
    status, _ = post(port, b"", cl="-10")
    assert status == 400


def test_oversized_body_rejected_without_reading(serve) -> None:
    port, model = serve(max_body=128)
    status, data = post(port, b"x" * 10, cl="100000")
    assert status == 413
    assert "exceeds" in data["error"]
    assert model.calls == 0


def test_body_at_limit_is_accepted(serve) -> None:
    port, _ = serve(max_body=len(good_body()))
    body = good_body()
    status, _ = post(port, body, cl=str(len(body)))
    assert status == 200


def test_truncated_body_rejected(serve) -> None:
    port, model = serve()
    head = b"POST /generate HTTP/1.1\r\nHost: x\r\nContent-Length: 200\r\nConnection: close\r\n\r\n"
    status, data = raw(port, head + b'{"prompt": "hi"', half_close=True)
    assert status == 400
    assert "truncated" in data["error"]
    assert model.calls == 0


def test_chunked_transfer_rejected(serve) -> None:
    port, _ = serve()
    payload = (
        b"POST /generate HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n"
        b"Connection: close\r\n\r\n5\r\nhello\r\n0\r\n\r\n"
    )
    status, _ = raw(port, payload, half_close=True)
    assert status == 400


# ----------------------------- JSON and fields ----------------------------- #


def test_malformed_json_rejected(serve) -> None:
    port, model = serve()
    body = b'{"prompt": '
    status, data = post(port, body, cl=str(len(body)))
    assert status == 400 and "Invalid JSON" in data["error"]
    assert model.calls == 0


def test_non_utf8_body_rejected(serve) -> None:
    port, _ = serve()
    body = b'{"prompt": "\xff\xfe"}'
    status, _ = post(port, body, cl=str(len(body)))
    assert status == 400


@pytest.mark.parametrize("body", [b"[1, 2]", b'"text"', b"42"])
def test_non_object_json_rejected(serve, body: bytes) -> None:
    port, _ = serve()
    status, _ = post(port, body, cl=str(len(body)))
    assert status == 400


@pytest.mark.parametrize(
    "fields",
    [
        {"prompt": ""},
        {"prompt": 5},
        {"prompt": "hi", "max_new_tokens": True},
        {"prompt": "hi", "max_new_tokens": "4"},
        {"prompt": "hi", "max_new_tokens": -1},
        {"prompt": "hi", "max_new_tokens": MAX_NEW_TOKENS_LIMIT + 1},
        {"prompt": "hi", "temperature": 5},
        {"prompt": "hi", "temperature": "hot"},
        {"prompt": "x" * 20000},
    ],
)
def test_invalid_fields_rejected(serve, fields: dict) -> None:
    port, model = serve(max_body=64 * 1024)
    body = json.dumps(fields).encode()
    status, _ = post(port, body, cl=str(len(body)))
    assert status == 400
    assert model.calls == 0


def test_context_overflow_maps_to_400(serve) -> None:
    port, _ = serve(model=FakeModel("context"))
    body = good_body()
    status, data = post(port, body, cl=str(len(body)))
    assert status == 400 and "exceeds" in data["error"]


def test_internal_error_is_generic(serve) -> None:
    port, _ = serve(model=FakeModel("crash"))
    body = good_body()
    status, data = post(port, body, cl=str(len(body)))
    assert status == 500
    assert "SECRET" not in json.dumps(data)
    assert "/srv/private" not in json.dumps(data)


# ----------------------------- Authentication ------------------------------ #


def test_unauthenticated_generate_rejected_when_token_set(serve) -> None:
    port, model = serve(token="s3cret-token")
    body = good_body()
    status, _ = post(port, body, cl=str(len(body)))
    assert status == 401
    assert model.calls == 0


def test_wrong_token_rejected(serve) -> None:
    port, model = serve(token="s3cret-token")
    body = good_body()
    status, _ = post(port, body, cl=str(len(body)),
                     extra=b"Authorization: Bearer nope\r\n")
    assert status == 401
    assert model.calls == 0


def test_correct_token_accepted(serve) -> None:
    port, _ = serve(token="s3cret-token")
    body = good_body()
    status, _ = post(port, body, cl=str(len(body)),
                     extra=b"Authorization: Bearer s3cret-token\r\n")
    assert status == 200


def test_basic_scheme_rejected(serve) -> None:
    port, _ = serve(token="s3cret-token")
    body = good_body()
    status, _ = post(port, body, cl=str(len(body)),
                     extra=b"Authorization: Basic s3cret-token\r\n")
    assert status == 401


def test_health_stays_open_and_info_requires_token(serve) -> None:
    port, _ = serve(token="s3cret-token")
    status, data = raw(port, b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    assert status == 200 and data["data"]["status"] == "ok"
    status, _ = raw(port, b"GET /info HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    assert status == 401
    status, data = raw(
        port,
        b"GET /info HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret-token\r\nConnection: close\r\n\r\n",
    )
    assert status == 200
    assert data["data"]["block_size"] == 32
    assert data["data"]["max_new_tokens"] == 16


def test_info_without_token_configured_is_open(serve) -> None:
    port, _ = serve(token=None)
    status, _ = raw(port, b"GET /info HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    assert status == 200


# ----------------------------- Runtime exposure gate ----------------------- #


def test_external_bind_refused_without_token(monkeypatch) -> None:
    monkeypatch.delenv("SILVERWING_TEST_TOKEN", raising=False)
    rt = Runtime(RuntimeConfig(host="0.0.0.0", api_token_env="SILVERWING_TEST_TOKEN"), log=lambda *_: None)
    rt._generator = FakeModel()  # bypass checkpoint loading
    with pytest.raises(RuntimeError, match="external exposure requires an API token"):
        rt.serve()


def test_default_runtime_is_loopback() -> None:
    assert RuntimeConfig().host == "127.0.0.1"


def test_health_output_never_contains_token(monkeypatch) -> None:
    monkeypatch.setenv("SILVERWING_TEST_TOKEN", "super-secret-value")
    rt = Runtime(RuntimeConfig(api_token_env="SILVERWING_TEST_TOKEN"), log=lambda *_: None)
    assert "super-secret-value" not in json.dumps(rt.health())


def test_serve_starts_on_loopback_and_answers(monkeypatch) -> None:
    """Regression: Runtime.serve() previously failed with a bad relative import."""
    monkeypatch.delenv("SILVERWING_TEST_TOKEN", raising=False)
    cfg = RuntimeConfig(host="127.0.0.1", port=0, api_token_env="SILVERWING_TEST_TOKEN")
    rt = Runtime(cfg, log=lambda *_: None)
    rt._generator = FakeModel()
    captured: dict = {}

    class OneRequest(http.server.HTTPServer):
        def serve_forever(self, *a, **k):
            port = self.server_address[1]
            body = good_body()

            def client():
                captured["resp"] = post(port, body, cl=str(len(body)))

            thread = threading.Thread(target=client)
            thread.start()
            self.handle_request()  # serve exactly one request
            thread.join(timeout=10)
            raise KeyboardInterrupt  # ends serve() through its normal shutdown path

    monkeypatch.setattr(http.server, "HTTPServer", OneRequest)
    rt.serve()
    assert captured["resp"][0] == 200
