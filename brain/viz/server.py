"""Dependency-free visualization server.

Streams the latest world + brain-activity frame to the browser over Server-Sent
Events. No external packages: just the standard library ``http.server``. The server
always holds only the most recent frame, so a slow browser can never back up the
training loop.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

_INDEX = Path(__file__).with_name("index.html")


def _json_default(obj):
    """Coerce numpy scalars/arrays (and anything else) into JSON-safe values."""
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return obj.item()
        except (ValueError, TypeError):
            pass
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return obj.tolist()
    return str(obj)


class VizServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8080):
        self.host = host
        self.port = port
        self._version = 0
        self._frame = json.dumps({"t": 0, "world": None, "brain": None, "metrics": {}})
        self._condition = threading.Condition()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._inbox: list = []
        self._inbox_lock = threading.Lock()

    def messages(self) -> list:
        """Drain and return any text the user has sent from the dashboard."""
        with self._inbox_lock:
            pending = self._inbox[:]
            self._inbox.clear()
        return pending

    def publish(self, frame: dict) -> None:
        payload = json.dumps(frame, separators=(",", ":"), default=_json_default)
        with self._condition:
            self._frame = payload
            self._version += 1
            self._condition.notify_all()

    def _wait_for(self, last_version: int, timeout: float = 15.0):
        with self._condition:
            if self._version == last_version:
                self._condition.wait(timeout)
            return self._version, self._frame

    def start(self) -> "VizServer":
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):  # silence default logging
                pass

            def do_GET(self):  # noqa: N802 (http.server API)
                if self.path.startswith("/stream"):
                    self._serve_stream()
                else:
                    self._serve_index()

            def do_POST(self):  # noqa: N802 (http.server API)
                if not self.path.startswith("/say"):
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    text = str(json.loads(raw).get("text", "")).strip()
                except (ValueError, TypeError):
                    text = ""
                if text:
                    with server._inbox_lock:
                        server._inbox.append(text)
                self.send_response(204)
                self.end_headers()

            def _serve_index(self):
                body = _INDEX.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _serve_stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last = -1
                try:
                    while True:
                        last, payload = server._wait_for(last)
                        self.wfile.write(b"data: ")
                        self.wfile.write(payload.encode("utf-8"))
                        self.wfile.write(b"\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        thread.start()
        print(f"Visualization: http://{self.host}:{self.port}")
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd = None
