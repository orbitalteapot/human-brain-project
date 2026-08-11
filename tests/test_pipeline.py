"""Checkpoint safety and run controls — what makes a fortnight unattended survivable."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from brain.checkpoint import (
    find_corruption,
    free_gigabytes,
    generations,
    load_newest_valid,
    rotate,
    safe_save,
)

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ safety
def test_a_corrupt_save_never_replaces_a_good_one(tmp_path):
    """The failure this exists to prevent: one NaN step destroying two weeks of work."""
    path = tmp_path / "brain.pt"
    safe_save({"model": {"w": torch.ones(4, 4)}, "steps": 100}, path)

    result = safe_save({"model": {"w": torch.full((4, 4), float("nan"))}, "steps": 101}, path)
    assert not result["saved"]
    assert result["reason"] == "non-finite weights"
    assert torch.load(path, weights_only=False)["steps"] == 100


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_every_kind_of_non_finite_is_caught(bad):
    assert find_corruption({"w": torch.tensor([1.0, bad])}) == ["w"]


def test_integer_tensors_are_not_flagged():
    """Only floating-point tensors can be NaN; step counters must not trip the check."""
    assert find_corruption({"steps": torch.tensor([1, 2, 3])}) == []


def test_generations_are_kept_and_rotated(tmp_path):
    path = tmp_path / "brain.pt"
    for step in range(6):
        safe_save({"model": {"w": torch.full((2, 2), float(step))}, "steps": step}, path, keep=3)

    kept = generations(path)
    assert len(kept) == 4  # current plus three older
    assert torch.load(kept[0], weights_only=False)["steps"] == 5
    assert torch.load(kept[1], weights_only=False)["steps"] == 4


def test_recovery_walks_back_through_the_generations(tmp_path):
    """A truncated newest file should cost one generation, not the run."""
    path = tmp_path / "brain.pt"
    for step in range(3):
        safe_save({"model": {"w": torch.ones(2, 2)}, "steps": step}, path, keep=3)

    path.write_bytes(b"truncated by a power cut")
    payload, source = load_newest_valid(path)
    assert payload is not None
    assert payload["steps"] == 1
    assert source.name == "brain.pt.1"


def test_recovery_skips_generations_with_bad_weights(tmp_path):
    """Recovery must reject non-finite weights, not merely unreadable files.

    Also shows why writes go through ``safe_save``: the raw ``torch.save`` below
    replaces the newest generation *without rotating*, so the good step-2 state is gone
    and recovery lands on step 1. Bypassing the guard costs a generation every time.
    """
    path = tmp_path / "brain.pt"
    safe_save({"model": {"w": torch.ones(2, 2)}, "steps": 1}, path, keep=3)
    safe_save({"model": {"w": torch.ones(2, 2)}, "steps": 2}, path, keep=3)
    torch.save({"model": {"w": torch.full((2, 2), float("nan"))}, "steps": 3}, path)

    payload, source = load_newest_valid(path)
    assert payload["steps"] == 1, "step 2 was overwritten by the unguarded write"
    assert source.name == "brain.pt.1"


def test_nothing_loadable_is_reported_not_raised(tmp_path):
    payload, _ = load_newest_valid(tmp_path / "absent.pt")
    assert payload is None


def test_milestones_survive_rotation(tmp_path):
    """Finishing a stage must be permanent however often the rotation turns over."""
    path, milestone = tmp_path / "brain.pt", tmp_path / "milestones" / "reading.pt"
    safe_save({"model": {"w": torch.ones(2, 2)}, "steps": 50}, path, keep=2, milestone=milestone)
    for step in range(51, 60):
        safe_save({"model": {"w": torch.ones(2, 2)}, "steps": step}, path, keep=2)

    assert milestone.exists()
    assert torch.load(milestone, weights_only=False)["steps"] == 50


def test_a_full_disk_is_refused_rather_than_half_written(tmp_path, monkeypatch):
    monkeypatch.setattr("brain.checkpoint.free_gigabytes", lambda _: 0.001)
    result = safe_save({"model": {"w": torch.ones(1000, 1000)}}, tmp_path / "brain.pt")
    assert not result["saved"] and "free" in result["reason"]


def test_rotate_on_a_missing_file_is_harmless(tmp_path):
    rotate(tmp_path / "absent.pt", keep=3)  # must not raise


# ---------------------------------------------------------------- controls
def test_pause_and_resume_are_visible_to_the_trainer():
    from brain.interface import Broadcast

    broadcast = Broadcast()
    assert not broadcast.paused
    broadcast.command("pause")
    assert broadcast.paused
    broadcast.command("resume")
    assert not broadcast.paused


def test_one_shot_commands_are_drained_once():
    """The loop must act on a click exactly once, not on every subsequent step."""
    from brain.interface import Broadcast

    broadcast = Broadcast()
    broadcast.command("save")
    broadcast.command("stop")
    assert broadcast.take_commands() == ["save", "stop"]
    assert broadcast.take_commands() == []


def test_unknown_commands_are_rejected():
    from brain.interface import Broadcast

    assert "error" in Broadcast().command("delete_everything")


def test_control_endpoint_reaches_the_broadcast():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from brain.interface import Broadcast, create_app

    broadcast = Broadcast()
    client = TestClient(create_app(session=None, dashboard=broadcast, mode="training"))

    assert client.post("/api/control", json={"action": "pause"}).json()["paused"] is True
    assert broadcast.paused
    client.post("/api/control", json={"action": "save"})
    assert broadcast.take_commands() == ["save"]


def test_pipeline_status_is_readable_from_the_browser(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from brain.interface import Broadcast, create_app

    state = tmp_path / "pipeline.state.json"
    state.write_text(json.dumps({
        "started": "2026-01-01T00:00:00", "own_senses": True,
        "stages": {"reading": {"status": "done", "hours": 101.5, "note": ""}},
    }))

    client = TestClient(create_app(session=None, dashboard=Broadcast(), mode="training"))
    body = client.get("/api/pipeline", params={"path": str(state)}).json()
    assert body["running"] and body["stages"]["reading"]["status"] == "done"

    absent = client.get("/api/pipeline", params={"path": str(tmp_path / "none.json")}).json()
    assert absent["running"] is False


# ---------------------------------------------------------------- pipeline
def _pipeline(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "run_pipeline.py"), *args],
        capture_output=True, text=True, cwd=ROOT,
    )


def test_plan_lists_every_stage_and_the_gate():
    result = _pipeline("--days", "18", "--plan")
    assert result.returncode == 0
    for stage in ("reading", "vision", "merge", "lifecycle", "hearing"):
        assert stage in result.stdout
    assert "voice" not in result.stdout, "there is no voice stage; nothing here is motor"
    assert "asks first" in result.stdout, "the own-senses gate must be visible up front"


def test_budget_scales_with_the_requested_days():
    short = _pipeline("--days", "9", "--plan").stdout
    long = _pipeline("--days", "18", "--plan").stdout
    assert "216.0h" in short and "432.0h" in long


def test_status_on_a_fresh_directory_is_not_an_error(tmp_path):
    result = _pipeline("--checkpoints", str(tmp_path), "--status")
    assert result.returncode == 0
    assert "Not started" in result.stdout


def test_completed_stages_are_recorded_for_resume(tmp_path):
    state = tmp_path / "pipeline.state.json"
    state.write_text(json.dumps({
        "started": "2026-01-01T00:00:00", "own_senses": False,
        "stages": {
            "reading": {"status": "done", "started": None, "finished": None,
                        "hours": 101.5, "note": ""},
            "hearing": {"status": "skipped", "started": None, "finished": None,
                        "hours": 0.0, "note": "borrowed ear kept"},
        },
    }))
    result = _pipeline("--checkpoints", str(tmp_path), "--status")
    assert "101.5" in result.stdout
    assert "OK" in result.stdout and "--" in result.stdout


def test_reset_marks_a_stage_for_rerun(tmp_path):
    state = tmp_path / "pipeline.state.json"
    state.write_text(json.dumps({
        "started": None, "own_senses": None,
        "stages": {"vision": {"status": "done", "started": None, "finished": None,
                              "hours": 80.0, "note": ""}},
    }))
    assert _pipeline("--checkpoints", str(tmp_path), "--reset", "vision").returncode == 0
    assert json.loads(state.read_text())["stages"]["vision"]["status"] == "pending"


# ------------------------------------------------------------- GPU sharing
def test_a_live_run_pushes_conversation_onto_the_cpu(tmp_path):
    """Training uses ~25 GB of 32; a second process wanting 5 more kills one of them."""
    import json as _json
    import os as _os
    import time as _time

    from brain.runlock import active, choose_device

    (tmp_path / ".training.lock").write_text(
        _json.dumps({"pid": _os.getpid(), "started": _time.time(), "stage": "lifecycle",
                     "port": 8080, "checkpoint": "x"})
    )
    assert active(tmp_path) is not None
    device, lock = choose_device("auto", tmp_path)
    assert device == "cpu"
    assert lock.stage == "lifecycle"


def test_an_explicit_device_overrides_the_fallback(tmp_path):
    import json as _json
    import os as _os
    import time as _time

    from brain.runlock import choose_device

    (tmp_path / ".training.lock").write_text(
        _json.dumps({"pid": _os.getpid(), "started": _time.time()})
    )
    device, lock = choose_device("cuda", tmp_path)
    assert device == "cuda" and lock is not None


def test_a_stale_lock_is_cleaned_up_not_obeyed(tmp_path):
    """A crashed trainer must not push every future conversation onto the CPU forever."""
    import json as _json
    import time as _time

    from brain.runlock import active

    lock = tmp_path / ".training.lock"
    lock.write_text(_json.dumps({"pid": 999_999, "started": _time.time()}))
    assert active(tmp_path) is None
    assert not lock.exists()


def test_no_lock_means_the_gpu_is_free(tmp_path):
    from brain.runlock import active

    assert active(tmp_path) is None


def test_acquire_and_release_round_trip(tmp_path):
    from brain.runlock import acquire, active, release

    acquire(tmp_path, stage="reading", port=8080)
    held = active(tmp_path)
    assert held is not None and held.stage == "reading" and held.port == 8080
    release(tmp_path)
    assert active(tmp_path) is None


# --------------------------------------------------------------- preflight
def _preflight(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "preflight.py"), *args],
        capture_output=True, text=True, cwd=ROOT,
    )


def test_preflight_blocks_when_there_is_no_gpu(tmp_path):
    """A run that starts without a working GPU is still running a fortnight later."""
    import torch

    if torch.cuda.is_available():
        pytest.skip("a GPU is present, so this path cannot be exercised here")

    result = _preflight("--corpora", str(tmp_path), "--checkpoints", str(tmp_path))
    assert result.returncode == 1
    assert "CUDA" in result.stdout
    assert "blocking" in result.stdout


def test_preflight_says_what_to_do_about_each_problem(tmp_path):
    """A check that reports a failure without a fix is a check that wastes your time."""
    result = _preflight("--corpora", str(tmp_path), "--checkpoints", str(tmp_path))
    assert "What to do:" in result.stdout
    assert "reboot" in result.stdout or "install" in result.stdout


def test_preflight_allows_a_deliberate_cpu_run(tmp_path):
    result = _preflight("--device", "cpu", "--corpora", str(tmp_path),
                        "--checkpoints", str(tmp_path))
    assert result.returncode == 0
    assert "smoke test" in result.stdout


def test_preflight_notices_an_empty_video_folder(tmp_path):
    """The one corpus the user supplies, and the easiest to forget."""
    (tmp_path / "video").mkdir()
    (tmp_path / "text").mkdir()
    result = _preflight("--device", "cpu", "--corpora", str(tmp_path),
                        "--checkpoints", str(tmp_path))
    assert "corpus: video" in result.stdout
    assert "one corpus you supply" in result.stdout


def test_preflight_flags_untranscribed_video(tmp_path, video_file):
    """Without transcripts there is no word-to-object grounding."""
    import shutil

    video = tmp_path / "video"
    video.mkdir()
    (tmp_path / "text").mkdir()
    shutil.copy(video_file, video / "clip.mp4")

    result = _preflight("--device", "cpu", "--corpora", str(tmp_path),
                        "--checkpoints", str(tmp_path))
    assert "1 files, 0 transcribed" in result.stdout
    assert "transcribe.py" in result.stdout


def test_preflight_is_the_pipelines_first_stage():
    result = _pipeline("--days", "14", "--plan")
    lines = [line for line in result.stdout.splitlines() if line.startswith(("preflight", "corpora"))]
    assert lines and lines[0].startswith("preflight"), "nothing should run before the check"


def test_module_trainers_honour_dashboard_controls():
    """Most of a long run is spent in the module trainers, not the lifecycle stage.

    Controls that only worked in `train.py` would leave Pause and Stop dead through the
    reading and vision stages, which is where the days actually go.
    """
    source = (ROOT / "brain" / "modular.py").read_text()
    assert "take_commands()" in source, "module trainers must drain dashboard commands"
    assert "broadcast.paused" in source, "Pause must reach the module trainers"
    assert "stopping" in source, "Stop must break the loop cleanly rather than kill it"


def test_publisher_does_not_throttle_what_the_caller_already_throttled():
    """Two intervals multiplied together left the dashboard looking frozen."""
    from brain.config import Config
    from brain.interface.publish import TrainingPublisher

    publisher = TrainingPublisher(broadcast=None, cfg=Config())
    assert publisher.every == 1
