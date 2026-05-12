import json
import logging
import socket
import threading

from inference.transcriber import Transcriber

HOST = "127.0.0.1"
PORT = 17890

_logger = logging.getLogger(__name__)


def _handle(conn: socket.socket, transcriber: Transcriber) -> None:
    with conn:
        data = b""
        while True:
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
            if data.endswith(b"\n"):
                break
        try:
            req = json.loads(data.decode())
            result = transcriber.run(
                req["audio_path"],
                req.get("output_dir", "output"),
                req.get("formats", ["midi", "musicxml"]),
            )
            resp = {
                "midi_path": result.midi_path,
                "musicxml_path": result.musicxml_path,
                "pdf_path": result.pdf_path,
            }
        except Exception as exc:
            _logger.exception("Request failed")
            resp = {"error": str(exc), "midi_path": None, "musicxml_path": None, "pdf_path": None}
        conn.sendall(json.dumps(resp).encode() + b"\n")


def run_server(host: str = HOST, port: int = PORT) -> None:
    transcriber = Transcriber()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen()
        _logger.info("Listening on %s:%d", host, port)
        while True:
            conn, addr = srv.accept()
            threading.Thread(target=_handle, args=(conn, transcriber), daemon=True).start()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_server()
