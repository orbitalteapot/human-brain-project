"""The realistic world's fixes, each held to what it fixed.

Each test runs ``tests/godot_fixes_checks.gd`` in one headless Godot process (skipped without
a Godot 4.3+ binary, ``GODOT_BIN``) in the mode for its fix, and reads the one line it prints.

* A person's own model is asked with the key their household card names (``key_env``), as the
  probe already was; a person whose card names none, with ``--mind-key-env``.
* A being given a name goes by it in its figure too (``humanoid.gd`` set_label, which
  ``world.gd`` rename calls).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKS = Path(__file__).with_name("godot_fixes_checks.gd")
HOUSEHOLD = ROOT / "world" / "household.json"


def godot_checks(*args: str, env: dict | None = None) -> dict:
    """The check script's measurements in one mode (``CHECKS <json>``); no script errors."""
    from test_realistic_world import GODOT, PROJECT

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script", str(CHECKS), "--", *args],
                          capture_output=True, text=True, timeout=300, env={**os.environ, **(env or {})})
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said and "Parse Error" not in said, said[-3000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-3000:]
    out = json.loads(line[len("CHECKS "):])
    assert "error" not in out, out.get("error")
    return out


# ----------------------------------------------------------------- the people's keys --
class KeyedModel:
    """An OpenAI-compatible endpoint that answers every person and keeps, for each model
    asked, the Authorization header each chat request carried."""

    def __init__(self):
        self.keys: dict[str, list] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, data):
                body = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send({"object": "list", "data": [{"id": "tiny-chat"}]})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
                outer.keys.setdefault(str(request.get("model", "")), []).append(self.headers.get("Authorization"))
                self._send({"choices": [{"message": {"role": "assistant", "content": "A good day, thank you."}}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()


def test_each_person_s_model_is_asked_with_their_own_key(tmp_path):
    model = KeyedModel()
    try:
        data = json.loads(HOUSEHOLD.read_text(encoding="utf-8"))
        for card in data["household"]:
            card["mind"] = {}
            if card["name"] == "Marit":         # her card names her own key
                card["mind"] = {"url": model.base, "model": "marit-model", "key_env": "HBP_FIX_KEY_MARIT"}
            elif card["name"] == "Tobias":      # his names none: the world's --mind-key-env
                card["mind"] = {"url": model.base, "model": "tobias-model"}
        data["minds"] = {**data.get("minds", {}), "timeout": 5, "retry_seconds": 300}
        household = tmp_path / "household.json"
        household.write_text(json.dumps(data))
        out = godot_checks("keys", str(household), model.base,
                           env={"HBP_FIX_KEY_MARIT": "key-marit", "HBP_FIX_KEY_GLOBAL": "key-global"})
    finally:
        model.close()
    assert out["replied"] == {"Marit": "replied", "Tobias": "replied"}, out
    assert set(model.keys.get("marit-model", [])) == {"Bearer key-marit"}, model.keys
    assert set(model.keys.get("tobias-model", [])) == {"Bearer key-global"}, model.keys


# ------------------------------------------------------------------- a being named --
def test_a_named_being_s_figure_goes_by_its_new_name():
    out = godot_checks("rename")
    assert out == {"before": "Nova", "refused": "", "name": "Ada", "figure": "Ada"}, out
