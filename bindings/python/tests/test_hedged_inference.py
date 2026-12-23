"""Hedged ``generate_text``, ``generate_text_stream`` and ``embed`` against a
local stdlib HTTP server.

The server stands in for a gateway whose connection freezes: its first request
(or every request) stalls for 30 s, either before the headers or between them
and the body, while later ones answer at once. A hedged call (only with
``hedge_after``) must come back from the second send well before the stall ends;
when every send stalls, the overall timeout ends the call. Without
``hedge_after`` the server must get each request exactly once. No network beyond
127.0.0.1.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import pytest

pytest.importorskip("inferencekey._inferencekey")

from inferencekey import ApiError, DataClient, PermissionDenied, ValidationError  # noqa: E402

STALL_SECONDS = 30.0


class _Gateway(ThreadingHTTPServer):
    """Answers chat, streaming chat and embedding requests, naming the request
    index in the answer. ``freeze`` is where the first request (every request
    with ``stall_all``) stalls: ``"headers"`` (before them) or ``"body"``
    (after them). ``status`` other than 200 rejects every request."""

    daemon_threads = True
    block_on_close = False

    def __init__(self, freeze: Optional[str], stall_all: bool, stall: float, status: int) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.freeze = freeze
        self.stall_all = stall_all
        self.stall = stall
        self.status = status
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.requests: List[dict] = []

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class _Handler(BaseHTTPRequestHandler):
    server: _Gateway

    def do_POST(self) -> None:  # noqa: N802 (http.server naming)
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        with self.server.lock:
            index = len(self.server.requests)
            self.server.requests.append({"path": self.path, "body": body})
        freeze = self.server.freeze if index == 0 or self.server.stall_all else None
        content_type, payload = _answer(self.path, json.loads(body), index)
        try:
            if freeze == "headers":
                self.server.release.wait(self.server.stall)
            self.send_response(self.server.status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.flush()
            if freeze == "body":
                self.server.release.wait(self.server.stall)
            self.wfile.write(payload)
        except OSError:
            pass  # the client dropped the losing send

    def log_message(self, format: str, *args: object) -> None:
        pass


def _answer(path: str, request: dict, index: int) -> Tuple[str, bytes]:
    """The (content type, body) answering a request."""
    if path.endswith("/embeddings"):
        answer = {"model": "m", "data": [{"embedding": [float(index)]} for _ in request["input"]]}
        return "application/json", json.dumps(answer).encode()
    if not request["stream"]:
        choice = {"message": {"content": f"hola {index}"}, "finish_reason": "stop"}
        return "application/json", json.dumps({"model": "m", "choices": [choice]}).encode()
    frames = [
        "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"
        for text in ("hola", " ", str(index))
    ]
    return "text/event-stream", "".join(frames + ["data: [DONE]\n\n"]).encode()


@contextmanager
def _serve(
    freeze: Optional[str] = None,
    stall_all: bool = False,
    stall: float = STALL_SECONDS,
    status: int = 200,
) -> Iterator[_Gateway]:
    server = _Gateway(freeze, stall_all, stall, status)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()


def _endpoint(server: _Gateway):
    data = DataClient(base_url=server.base_url, project="acme", api_key="ik_live_test")
    return data.endpoint("bot")


def _generate_text(server: _Gateway, **options) -> str:
    out = _endpoint(server).generate_text(prompt="hola", **options)
    assert out.hedged is (len(server.requests) == 2)
    assert out.attempts == len(server.requests)
    return out.text


def _embed(server: _Gateway, **options) -> str:
    out = _endpoint(server).embed(input="hola", **options)
    assert out.hedged is (len(server.requests) == 2)
    assert out.attempts == len(server.requests)
    return f"hola {out.embeddings[0][0]:.0f}"


def _stream(server: _Gateway, **options) -> str:
    chunks = _endpoint(server).generate_text_stream(prompt="hola", **options)
    return "".join(chunk.text for chunk in chunks)


#: Each call returns ``"hola <index of the request that answered>"``.
CALLS: Dict[str, Callable[..., str]] = {
    "text generation": _generate_text,
    "embedding": _embed,
    "text generation stream": _stream,
}


#: What it takes to hedge a call after 1.5 s: none does it by default.
HEDGED = {"hedge_after": 1.5}


@pytest.fixture(params=sorted(CALLS))
def call(request: pytest.FixtureRequest) -> Tuple[str, Callable[..., str]]:
    return request.param, CALLS[request.param]


@pytest.mark.parametrize("freeze", ["headers", "body"])
def test_frozen_first_request_is_hedged(call, freeze: str, caplog: pytest.LogCaptureFixture) -> None:
    name, run = call
    with _serve(freeze) as server:
        started = time.monotonic()
        with caplog.at_level(logging.WARNING, logger="inferencekey"):
            text = run(server, **HEDGED)
        elapsed = time.monotonic() - started

        assert elapsed < 2.0, elapsed
        assert text == "hola 1"
        first, second = server.requests
        assert second == first
    (record,) = caplog.records
    assert record.getMessage() == (
        f"{name} to bot got no response within 1.5 s; resent on a new connection (attempts=2)"
    )


@pytest.mark.parametrize("freeze", ["headers", "body"])
def test_slow_answer_is_requested_once_by_default(
    call, freeze: str, caplog: pytest.LogCaptureFixture
) -> None:
    _, run = call
    with _serve(freeze, stall=2.5) as server:
        with caplog.at_level(logging.WARNING, logger="inferencekey"):
            assert run(server) == "hola 0"
        assert len(server.requests) == 1
    assert not caplog.records


def test_stalled_connection_is_dialed_once_more_by_default(call) -> None:
    # TCP connections that never finish their TLS handshake: the first stays
    # silent, the second is closed at once.
    _, run = call
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(5)
        base_url = f"https://127.0.0.1:{listener.getsockname()[1]}"
        received: List[bytes] = []

        def freeze() -> None:
            first, _ = listener.accept()
            second, _ = listener.accept()
            second.close()
            with first:
                first.settimeout(5)
                while data := first.recv(65536):
                    received.append(data)

        thread = threading.Thread(target=freeze, daemon=True)
        thread.start()
        started = time.monotonic()
        with pytest.raises(ApiError, match="network error"):
            run(SimpleNamespace(base_url=base_url))
        elapsed = time.monotonic() - started
        thread.join(5)

    assert 1.5 <= elapsed < 2.5, elapsed
    # Only a TLS ClientHello, in one handshake record: no HTTP bytes.
    hello = b"".join(received)
    assert hello[0] == 0x16
    assert len(hello) == 5 + int.from_bytes(hello[3:5], "big")


def test_first_stream_chunk_arrives_in_time() -> None:
    with _serve("body") as server:
        started = time.monotonic()
        chunks = _endpoint(server).generate_text_stream(prompt="hola", **HEDGED)
        first = next(chunks)
        elapsed = time.monotonic() - started

        assert elapsed < 2.0, elapsed
        assert first.text == "hola"
        assert [chunk.text for chunk in chunks] == [" ", "1"]


def test_answering_gateway_is_not_hedged(call, caplog: pytest.LogCaptureFixture) -> None:
    _, run = call
    for options in ({}, HEDGED):
        with _serve() as server:
            with caplog.at_level(logging.WARNING, logger="inferencekey"):
                assert run(server, **options) == "hola 0"
            assert len(server.requests) == 1
    assert not caplog.records


@pytest.mark.parametrize("hedge_after", [None, 0])
def test_hedge_disabled_waits_for_the_first_send(call, hedge_after: Optional[float]) -> None:
    _, run = call
    with _serve("headers", stall=0.5) as server:
        assert run(server, hedge_after=hedge_after) == "hola 0"
        assert len(server.requests) == 1


@pytest.mark.parametrize("freeze", ["headers", "body"])
def test_frozen_sends_end_at_the_timeout(call, freeze: str) -> None:
    name, run = call
    with _serve(freeze, stall_all=True) as server:
        started = time.monotonic()
        with pytest.raises(ApiError, match=f"{name} got no answer within 1 s"):
            run(server, hedge_after=0.3, timeout=1)
        elapsed = time.monotonic() - started

        assert 1.0 <= elapsed < 2.0, elapsed
        assert len(server.requests) == 2


def test_invalid_hedge_after_and_timeout_are_validation_errors(call) -> None:
    _, run = call
    with _serve() as server:
        for timeout in (0, -1.0, float("nan")):
            with pytest.raises(ValidationError, match="invalid timeout"):
                run(server, timeout=timeout)
        for hedge_after in (-1.0, float("nan")):
            with pytest.raises(ValidationError, match="invalid hedge_after"):
                run(server, hedge_after=hedge_after)
        assert server.requests == []


def test_stream_errors_raise_at_the_call_not_on_iteration() -> None:
    with _serve(status=401) as server:
        ep = _endpoint(server)
        for options in ({}, HEDGED, {"hedge_after": None, "timeout": None}):
            with pytest.raises(PermissionDenied, match="authentication failed"):
                ep.generate_text_stream(prompt="hola", **options)
        assert len(server.requests) == 3

        with pytest.raises(ValidationError):
            ep.generate_text_stream(prompt=" ")
        assert len(server.requests) == 3
