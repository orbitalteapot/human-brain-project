"""The page the door shows while a life grows up (deploy/container/progress.py)."""

import importlib.util
from datetime import datetime
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "progress", Path(__file__).resolve().parents[1] / "deploy" / "container" / "progress.py")
progress = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(progress)

LOG = """[grow] growing up: accelerated day 1 of 4 (0/100 steps; lived now)
[grow] day 1: step 20/100 · 10.20h · loss 11.797 · reward +0.000 · guidance 1.78 · 15.00s/step
[grow] day 1: step 100/100 · 23.00h · loss 9.500 · reward +0.001 · guidance 1.70 · 10.00s/step
[grow] day 1 done in 1300 s; saved checkpoints/life.pt
[grow] growing up: accelerated day 2 of 4 (0/100 steps; lived now)
[grow] day 2: step 50/100 · 15.00h · loss 8.000 · reward +0.001 · guidance 1.60 · 10.00s/step""".splitlines()


def test_it_reads_the_day_the_step_and_what_is_left():
    state = progress.read(LOG)
    assert (state["day"], state["days"], state["step"], state["steps"]) == (2, 4, 50, 100)
    assert state["losses"] == {1: 9.5, 2: 8.0} and state["night"] == 300.0
    assert progress.left(state, 100.0) == (500 + 300 - 100) + 2 * 1300
    text = progress.page(state, "Nova <b>", datetime(2026, 1, 1, 20, 0), 100.0)
    assert "2 of 4" in text and "38% done" in text and "About 21:00" in text and "<b>" not in text


def test_it_says_when_it_starts_stops_and_wakes():
    now = datetime(2026, 1, 1, 20, 0)
    assert "starting up" in progress.page(progress.read([]), "Nova", now, 0.0)
    assert "has stopped" in progress.page(progress.read(LOG + ["CUDA out of memory"]), "Nova", now, 0.0)
    assert "has stopped" not in progress.page(progress.read(["Traceback (most recent call last)"] + LOG), "Nova", now, 0.0)


def test_a_compressed_day_is_read(tmp_path):
    import gzip
    (tmp_path / "2026-01-01.log.gz").write_bytes(gzip.compress("\n".join(LOG[:3]).encode()))
    (tmp_path / "2026-01-02.log").write_text("\n".join(LOG[3:]), encoding="utf-8")
    assert progress.read(progress.lines_of(tmp_path))["day"] == 2
