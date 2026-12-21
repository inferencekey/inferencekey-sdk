"""``Endpoint.transcribe`` against a local stdlib HTTP server.

The server stands in for a gateway whose connection freezes: its first upload
can stall for 30 s while later ones answer at once. A hedged upload must come
back from the second send, on a new connection, well before the stall ends.
No network beyond 127.0.0.1.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, List, Optional

import pytest

pytest.importorskip("inferencekey._inferencekey")

from inferencekey import DataClient, TranscriptionResult  # noqa: E402
from inferencekey.clients import _audio_upload  # noqa: E402

AUDIO = b"RIFF\x00\xff\r\n--WAVEfmt "

STALL_SECONDS = 30.0


class _Gateway(ThreadingHTTPServer):
    """Answers every upload with a fixed transcription, after an optional
    delay on the first request only, and records what it received."""

    daemon_threads = True
    block_on_close = False

    def __init__(self, first_delay: Optional[float]) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.first_delay = first_delay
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
            self.server.requests.append(
                {
                    "path": self.path,
                    "content_type": self.headers.get("Content-Type", ""),
                    "authorization": self.headers.get("Authorization", ""),
                    "body": body,
                }
            )
        if index == 0 and self.server.first_delay:
            self.server.release.wait(self.server.first_delay)
        payload = json.dumps({"text": f"hola mundo {index}"}).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except OSError:
            pass  # the client dropped the losing send

    def log_message(self, format: str, *args: object) -> None:
        pass


def _serve(first_delay: Optional[float]) -> Iterator[_Gateway]:
    server = _Gateway(first_delay)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()


@pytest.fixture
def stalling_gateway() -> Iterator[_Gateway]:
    yield from _serve(STALL_SECONDS)


@pytest.fixture
def gateway() -> Iterator[_Gateway]:
    yield from _serve(None)


def _endpoint(server: _Gateway):
    data = DataClient(base_url=server.base_url, project="acme", api_key="ik_live_test")
    return data.endpoint("whisper")


def test_frozen_first_upload_is_hedged(
    stalling_gateway: _Gateway, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(AUDIO)

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="inferencekey"):
        out = _endpoint(stalling_gateway).transcribe(audio, language="es")
    elapsed = time.monotonic() - started

    assert isinstance(out, TranscriptionResult)
    assert elapsed < 2.5, elapsed
    assert out.text == "hola mundo 1"
    assert out.hedged is True
    assert out.attempts == 2
    assert out.model == "whisper"
    assert any("resent on a new connection" in r.getMessage() for r in caplog.records)

    first, second = stalling_gateway.requests
    assert first["path"] == "/endpoint/acme/whisper/v1/audio/transcriptions"
    assert second["body"] == first["body"]
    assert second["content_type"] == first["content_type"]


def test_answering_gateway_is_not_hedged(gateway: _Gateway, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="inferencekey"):
        out = _endpoint(gateway).transcribe(AUDIO, response_format="json")

    assert out.text == "hola mundo 0"
    assert out.hedged is False
    assert out.attempts == 1
    assert not caplog.records

    (request,) = gateway.requests
    assert request["authorization"] == "Bearer ik_live_test"
    boundary = request["content_type"].split("boundary=", 1)[1]
    assert request["content_type"].startswith("multipart/form-data; boundary=")
    body = request["body"]
    assert b'name="file"; filename="audio"\r\nContent-Type: application/octet-stream\r\n\r\n' + AUDIO in body
    assert b'name="model"\r\n\r\nwhisper\r\n' in body
    assert b'name="response_format"\r\n\r\njson\r\n' in body
    assert b'name="language"' not in body
    assert body.endswith(f"--{boundary}--\r\n".encode())


def test_hedge_disabled_waits_for_the_first_send() -> None:
    for server in _serve(1.0):
        out = _endpoint(server).transcribe(AUDIO, hedge_after=None)
        assert (out.text, out.attempts, out.hedged) == ("hola mundo 0", 1, False)
        assert len(server.requests) == 1


def test_audio_upload_infers_name_and_content_type(tmp_path: Path) -> None:
    cases = {
        "a.wav": "audio/wav",
        "b.MP3": "audio/mpeg",
        "c.ogg": "audio/ogg",
        "d.flac": "audio/flac",
        "e.m4a": "audio/mp4",
        "f.webm": "audio/webm",
        "g.aiff": "application/octet-stream",
    }
    for name, content_type in cases.items():
        path = tmp_path / name
        path.write_bytes(AUDIO)
        assert _audio_upload(path) == (AUDIO, name, content_type)
        assert _audio_upload(str(path)) == (AUDIO, name, content_type)
    assert _audio_upload(AUDIO) == (AUDIO, "audio", "application/octet-stream")


def test_invalid_response_format_is_a_validation_error(gateway: _Gateway) -> None:
    from inferencekey import ValidationError

    with pytest.raises(ValidationError):
        _endpoint(gateway).transcribe(AUDIO, response_format="srt")
    assert gateway.requests == []
