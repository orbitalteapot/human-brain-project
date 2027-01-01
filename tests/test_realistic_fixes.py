"""The realistic world's fixes, each held to what it fixed.

Each test runs ``tests/godot_fixes_checks.gd`` in one headless Godot process (skipped without
a Godot 4.3+ binary, ``GODOT_BIN``) in the mode for its fix, and reads the one line it prints.

* A person's own model is asked with the key their household card names (``key_env``), as the
  probe already was; a person whose card names none, with ``--mind-key-env``.
* A being given a name goes by it in its figure too (``humanoid.gd`` set_label, which
  ``world.gd`` rename calls).
* The roof (and the snow on it) is built over the house's own footprint, the rectangle of its
  walls or the roof's own "footprint", its ridge along the longer side; the designed house's
  is exactly where it always was.
* The reflection cameras' layer mask is worked out once, from consts.gd's layers, for both of
  eyes.gd's functions and every MirrorView: the same value as before, and no layer numbers
  written out by hand to drift from the constants.
* The owner's voice is low-passed before the visit client downsamples it to 16 kHz: a tone
  above 8 kHz no longer folds back into the speech, and one in the speech band passes.
"""

from __future__ import annotations

import json
import math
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


# ------------------------------------------------------------------------ the roof --
DESIGNED = json.loads((ROOT / "world" / "realistic" / "data" / "house.json").read_text(encoding="utf-8"))


def _pieces(out: dict, name: str) -> list:
    return [p for p in out["pieces"] if p["name"] == name]


def test_the_designed_house_roof_is_where_it_always_was():
    """The old house's roof (the named house ``small``) is where it always was; the large
    designed house's lies over its 12 x 18 m footprint, its ridge along the long side."""
    roof = DESIGNED["scenery"]["roof"]
    _check_roof(godot_checks("roof"), roof["footprint"], float(roof["ridge_height"]), float(roof["overhang"]))
    out = godot_checks("roof", "small")
    roof = DESIGNED["scenery"]["roof"]
    ridge, over, wall = float(roof["ridge_height"]), float(roof["overhang"]), float(out["wall_height"])
    run = 4.0 + over                                   # the footprint 0..12 x 0..8, ridge along x at y = 4
    angle = math.atan2(ridge - wall, 4.0)
    slope = run / math.cos(angle)
    zc = ridge - math.tan(angle) * run * 0.5 + 0.06
    expected = {
        "roof_slope": [((6.0, 4.0 - run / 2, zc), (angle, 0, 0), (12.0 + 2 * over, 0.12, slope)),
                       ((6.0, 4.0 + run / 2, zc), (-angle, 0, 0), (12.0 + 2 * over, 0.12, slope))],
        "roof_ridge": [((6.0, 4.0, ridge + 0.05), (0, 0, 0), (12.0 + 2 * over, 0.14, 0.32))],
        "roof_snow": [((6.0, 4.0 - run / 2, zc + 0.1 / math.cos(angle)), (angle, 0, 0), (12.0 + 2 * over, 0.08, slope - 0.1)),
                      ((6.0, 4.0 + run / 2, zc + 0.1 / math.cos(angle)), (-angle, 0, 0), (12.0 + 2 * over, 0.08, slope - 0.1))],
        "roof_snow_ridge": [((6.0, 4.0, ridge + 0.12), (0, 0, 0), (12.0 + 2 * over, 0.2, 0.5))]}
    for name, wanted in expected.items():
        got = sorted(_pieces(out, name), key=lambda p: p["at"][1])
        assert len(got) == len(wanted), (name, out["pieces"])
        for piece, (at, rotation, size) in zip(got, wanted):
            assert piece["at"] == pytest.approx(list(at), abs=1e-4), name
            assert piece["rotation"] == pytest.approx(list(rotation), abs=1e-5), name
            assert piece["size"] == pytest.approx(list(size), abs=1e-5), name
    gables = sorted(_pieces(out, "roof_gable"), key=lambda p: p["box"][0])
    half, low = out["wall_thickness"] / 2, _gable_low(out, ridge, 4.0)
    assert [g["box"] for g in gables] == [pytest.approx([x, -half, low, x, 8.0 + half, ridge], abs=1e-4)
                                          for x in (-half, 12.0 + half)]          # on the end walls' outer faces
    assert not any(p["visible"] for p in out["pieces"] if p["name"].startswith("roof_snow"))


def _gable_low(out: dict, ridge: float, half_span: float) -> float:
    """How low a gable's base is (builder.gd ``_roof``): under the slopes at the long walls' outer
    faces, a centimetre over the wall's top."""
    wall = float(out["wall_height"])
    return wall - (ridge - wall) / half_span * out["wall_thickness"] / 2 - 0.01


def _check_roof(out: dict, footprint: list, ridge: float, over: float) -> None:
    """The roof's pieces lie over ``footprint`` [x0, y0, x1, y1]: the slopes reach from the
    ridge (along the longer side, through the middle) past the eaves by the overhang and rise
    toward the ridge, the cap is on the ridge, and the gables close its two ends on the end
    walls' outer faces (half a wall outside the footprint, where nothing inside shows through)."""
    x0, y0, x1, y1 = footprint
    along_x = x1 - x0 >= y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for name in ("roof_slope", "roof_snow"):
        slopes = _pieces(out, name)
        assert len(slopes) == 2, (name, out["pieces"])
        lo = [min(p["box"][k] for p in slopes) for k in range(3)]
        hi = [max(p["box"][k + 3] for p in slopes) for k in range(3)]
        assert lo[:2] == pytest.approx([x0 - over, y0 - over], abs=0.15), name
        assert hi[:2] == pytest.approx([x1 + over, y1 + over], abs=0.15), name
        for piece in slopes:                            # high at the ridge, low at the eaves
            corners = sorted(piece["corners"], key=lambda c: c[2])
            across = (lambda c: abs(c[1] - cy)) if along_x else (lambda c: abs(c[0] - cx))
            assert max(across(c) for c in corners[-4:]) < max(across(c) for c in corners[:4]) - 0.5, name
            assert corners[-1][2] == pytest.approx(ridge, abs=0.3), name
    cap = _pieces(out, "roof_ridge")[0]
    assert cap["at"][:2] == pytest.approx([cx, cy], abs=1e-4)
    assert cap["rotation"][1] == pytest.approx(0.0 if along_x else math.pi / 2, abs=1e-5)
    gables = sorted(_pieces(out, "roof_gable"), key=lambda p: p["box"][0] if along_x else p["box"][1])
    h = out["wall_thickness"] / 2
    ends = [(x0 - h, y0 - h, x0 - h, y1 + h), (x1 + h, y0 - h, x1 + h, y1 + h)] if along_x else \
        [(x0 - h, y0 - h, x1 + h, y0 - h), (x0 - h, y1 + h, x1 + h, y1 + h)]
    low = _gable_low(out, ridge, (y1 - y0) / 2 if along_x else (x1 - x0) / 2)
    for gable, (gx0, gy0, gx1, gy1) in zip(gables, ends):
        assert gable["box"] == pytest.approx([gx0, gy0, low, gx1, gy1, ridge], abs=1e-3)


def _home_with_roof(tmp_path: Path, roof: dict) -> tuple:
    """The synthetic two-room home (tests/home_scans.py), imported, with a roof declared."""
    import home_scans
    from world.realistic.import_home import import_scan

    scan = home_scans.roomplan_json(tmp_path)
    import_scan(scan, tmp_path / "home", "roofed", None, log=lambda *_: None)
    path = tmp_path / "home" / "house.json"
    house = json.loads(path.read_text())
    house.setdefault("scenery", {})["roof"] = roof
    path.write_text(json.dumps(house))
    walls = [p for line in house["lines"] if line.get("kind", "wall") == "wall" for p in (line["a"], line["b"])]
    footprint = [min(p[0] for p in walls), min(p[1] for p in walls), max(p[0] for p in walls), max(p[1] for p in walls)]
    return tmp_path / "home", house, footprint


def test_an_imported_home_s_roof_is_over_its_own_walls(tmp_path):
    folder, house, footprint = _home_with_roof(tmp_path, {"ridge_height": 3.6, "overhang": 0.3})
    assert footprint == pytest.approx([0.0, 0.0, 8.0, 4.0], abs=0.1)       # living room and bedroom
    out = godot_checks("roof", str(folder))
    _check_roof(out, footprint, 3.6, 0.3)


def test_a_roof_s_own_footprint_turns_its_ridge_along_the_longer_side(tmp_path):
    footprint = [0.5, -0.5, 3.5, 6.5]                    # deeper than wide: the ridge runs north
    folder, _, _ = _home_with_roof(tmp_path, {"ridge_height": 3.9, "overhang": 0.25, "footprint": footprint})
    out = godot_checks("roof", str(folder))
    _check_roof(out, footprint, 3.9, 0.25)


# ------------------------------------------------------------- the mirrors' layers --
# Layer 2 the wall behind a mirror, 20 the depth quad, 12..19 the viewers' mirror surfaces:
# the mask as it has always been.
REFLECTION_MASK = 0xFFFFF & ~(1 << 1) & ~(1 << 19) & ~(0xFF << 11)


def test_the_reflection_mask_is_one_value_made_from_the_layer_constants():
    out = godot_checks("mask")
    assert out["outer"] == out["inner"] == out["made"] == REFLECTION_MASK, out
    for slot in ("0", "3"):
        drawn, wanted = out["surfaces"][slot]
        assert drawn == wanted == 1 << (11 + int(slot)), out["surfaces"]
        assert out["surfaces"][f"cull_{slot}"] == REFLECTION_MASK


def test_no_mirror_layer_is_written_out_by_hand():
    source = (ROOT / "world" / "realistic" / "scripts" / "eyes.gd").read_text(encoding="utf-8")
    inner = source[source.index("class MirrorView"):]
    assert "1 << (" not in inner and "(1 << 1)" not in inner and "(1 << 19)" not in inner, \
        "MirrorView writes layer numbers out instead of using consts.gd's"


# ---------------------------------------------------------------- the owner's voice --
def test_the_owner_s_voice_is_low_passed_before_it_is_downsampled():
    out = godot_checks("mic")
    for rate in (44100, 48000):
        for hz in (1000, 3000):                          # speech: passes
            got = out[f"{rate}/{hz}"]
            assert got["level"] == pytest.approx(1.0, abs=0.03), (rate, hz, got)
        for hz in (9000, 10000, 12000):                  # above 8 kHz: stopped, not folded back
            got = out[f"{rate}/{hz}"]
            assert got["level"] < 0.01, (rate, hz, got)  # 40 dB down at least
        for got in (out[f"{rate}/{hz}"] for hz in (1000, 3000, 9000, 10000, 12000)):
            assert abs(got["samples"] - 16000) <= 64, got          # 16 kHz, a filter's length short
            assert got["differs"] < 1e-5, got                      # pieces as good as the whole
