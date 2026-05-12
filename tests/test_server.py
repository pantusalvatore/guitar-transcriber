import json
import socket
import threading
import time
from unittest.mock import patch

import pytest

_FAKE_EVENTS = [(69, 0.0, 0.5, 80)]
_PATCH = "models.basic_pitch.BasicPitchModel.predict"
_TEST_PORT = 17891  # different from production port to avoid conflicts


@pytest.fixture(autouse=True, scope="module")
def _server():
    from inference.server import run_server
    with patch(_PATCH, return_value=_FAKE_EVENTS):
        t = threading.Thread(
            target=run_server,
            kwargs={"host": "127.0.0.1", "port": _TEST_PORT},
            daemon=True,
        )
        t.start()
        time.sleep(0.3)  # wait for server to bind
        yield


def _send(request: dict) -> dict:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect(("127.0.0.1", _TEST_PORT))
        s.sendall(json.dumps(request).encode() + b"\n")
        data = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
            if data.endswith(b"\n"):
                break
    return json.loads(data.decode())


def test_server_returns_midi_path(synthetic_wav, tmp_path):
    resp = _send({"audio_path": str(synthetic_wav), "output_dir": str(tmp_path), "formats": ["midi"]})
    assert resp["midi_path"] is not None


def test_server_returns_musicxml_path(synthetic_wav, tmp_path):
    resp = _send({"audio_path": str(synthetic_wav), "output_dir": str(tmp_path), "formats": ["musicxml"]})
    assert resp["musicxml_path"] is not None


def test_server_response_has_all_keys(synthetic_wav, tmp_path):
    resp = _send({"audio_path": str(synthetic_wav), "output_dir": str(tmp_path), "formats": ["midi"]})
    assert "midi_path" in resp
    assert "musicxml_path" in resp
    assert "pdf_path" in resp
