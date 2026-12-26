"""Checkpoint safety and run controls — what makes a fortnight unattended survivable."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import urllib.error
import zipfile
from pathlib import Path

import pytest
import torch

from brain.checkpoint import (
    find_corruption,
    generations,
    load_newest_valid,
    rotate,
    safe_save,
)

ROOT = Path(__file__).resolve().parent.parent


def _owner(app, **options):
    """The life's page as its owner uses it: with the page token (brain/interface/server.py)."""
    from fastapi.testclient import TestClient

    from brain.interface.server import bearer

    return TestClient(app, headers=bearer(app), **options)


def _module(name: str, relative: str):
    """Load a script that is not importable as a package: scripts/, or the root runner."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fetcher():
    return _module("fetch_corpora", "scripts/fetch_corpora.py")


@pytest.fixture(scope="module")
def runner():
    return _module("run_pipeline_under_test", "run_pipeline.py")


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

    from brain.interface import Broadcast, create_app

    broadcast = Broadcast()
    client = _owner(create_app(session=None, dashboard=broadcast, mode="training"))

    assert client.post("/api/control", json={"action": "pause"}).json()["paused"] is True
    assert broadcast.paused
    client.post("/api/control", json={"action": "save"})
    assert broadcast.take_commands() == ["save"]


def test_pipeline_status_is_readable_from_the_browser(tmp_path):
    pytest.importorskip("fastapi")

    from brain.interface import Broadcast, create_app

    state = tmp_path / "pipeline.state.json"
    state.write_text(json.dumps({
        "started": "2026-01-01T00:00:00", "own_senses": True,
        "stages": {"reading": {"status": "done", "hours": 101.5, "note": ""}},
    }))

    client = _owner(create_app(session=None, dashboard=Broadcast(), mode="training", pipeline_state=state))
    body = client.get("/api/pipeline").json()
    assert body["running"] and body["stages"]["reading"]["status"] == "done"
    # The one state file it was given: a path from the request is not read (M10).
    other = client.get("/api/pipeline", params={"path": str(tmp_path / "none.json")}).json()
    assert other["running"] and other["stages"]["reading"]["status"] == "done"

    absent = _owner(create_app(session=None, dashboard=Broadcast(), mode="training",
                               pipeline_state=tmp_path / "none.json")).get("/api/pipeline").json()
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


def test_remerging_its_own_ear_keeps_what_the_lifecycle_trained(runner, tmp_path):
    """The remerge stage runs after the lifecycle: it must fold the ear into that brain,
    not rebuild brain.pt from the module checkpoints and lose the lifecycle's days."""
    import dataclasses

    from brain import Brain, Config
    from brain.config import write_config_sidecar

    cfg = dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
        frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1, text_encoder_layers=1,
        language_production_layers=1, narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32,
        param_dtype="fp32", episodic_capacity=200)
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    words, ear = "language_cortex.embedding.weight", "auditory_cortex.ctc_head.weight"

    def save(name, fills, **extra):
        state = Brain(cfg).state_dict()
        for key, value in fills.items():
            state[key] = torch.full_like(state[key], value)
        torch.save({"config": dataclasses.asdict(cfg), "model": state, **extra}, checkpoints / name)
        write_config_sidecar(cfg, checkpoints / name)

    lived_target = {f"modules_.{ear}": torch.full_like(Brain(cfg).state_dict()[ear], 0.5)}
    save("brain.pt", {words: 0.25, ear: 0.5}, steps=123, self_model={"sessions": 7}, target=lived_target)
    save("reading.pt", {words: -1.0})            # the module the lifecycle trained further
    save("hearing.pt", {ear: 0.75})              # its own ear, trained after the lifecycle

    args = runner.build_parser().parse_args(["--checkpoints", str(checkpoints), "--logs", str(tmp_path / "logs")])
    assert runner.Pipeline(args).stage_remerge(0.0) == 0, (tmp_path / "logs" / "merge.log").read_text()
    brain = torch.load(checkpoints / "brain.pt", map_location="cpu", weights_only=False)
    assert brain["steps"] == 123 and brain["self_model"] == {"sessions": 7}
    assert torch.all(brain["model"][words] == 0.25)            # the lifecycle's reading kept
    assert torch.all(brain["model"][ear] == 0.75)              # and its own ear folded in
    assert torch.all(brain["target"][f"modules_.{ear}"] == 0.75)   # its slow target follows the ear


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


# ----------------------------------------------------------------- fetching
# Nothing below touches the network. Every byte comes from a stand-in for one HTTP
# endpoint, which is the whole reason the transport is a single injectable seam: a
# fetcher that can only be tested by downloading 12 GiB is a fetcher nobody tests.
class _Response:
    def __init__(self, body: bytes, status: int, headers: dict):
        self.body = io.BytesIO(body)
        self.status = status
        self.headers = headers

    def read(self, size: int = -1) -> bytes:
        return self.body.read(size)

    def close(self) -> None:
        self.body.close()


class _Server:
    """One endpoint, serving bytes from memory, with the failure modes that matter.

    ``ranges=False`` is a server that ignores the Range header — common, and the case
    where appending to the partial file would produce a corrupt archive that only fails
    hours later at extraction time.
    """

    def __init__(self, payload: bytes = b"", *, ranges: bool = True, fails: int = 0,
                 error: BaseException | None = None, cut_first: int | None = None):
        self.payload = payload
        self.ranges = ranges
        self.fails = fails
        self.error = error
        self.cut_first = cut_first
        self.offsets: list[int] = []

    def __call__(self, url: str, offset: int = 0):
        self.offsets.append(offset)
        if self.fails > 0:
            self.fails -= 1
            raise self.error or ConnectionResetError("connection reset by peer")
        start = offset if self.ranges else 0
        body = self.payload[start:]
        if self.cut_first is not None:
            body, self.cut_first = body[: self.cut_first], None
        return _Response(
            body,
            status=206 if (offset and self.ranges) else 200,
            headers={"Content-Length": str(len(self.payload) - start)},
        )


def _tar_gz(files: dict) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            archive.addfile(info, io.BytesIO(text.encode()))
    return buffer.getvalue()


def _tar_inside_zip(files: dict) -> bytes:
    """Gutenberg's shape: a .tar of the books, wrapped in a .zip."""
    inner = io.BytesIO()
    with tarfile.open(fileobj=inner, mode="w") as archive:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            archive.addfile(info, io.BytesIO(text.encode()))
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, mode="w") as bundle:
        bundle.writestr("txt-files.tar", inner.getvalue())
    return outer.getvalue()


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid/x", code, "nope", {}, None)


@pytest.fixture
def toy(fetcher, monkeypatch):
    """A corpus shaped like the real ones, small enough to serve from memory."""
    monkeypatch.setitem(fetcher.SOURCES, "toy", {
        "url": "https://example.invalid/toy.tar.gz",
        "mirrors": (),
        "folder": "toy",
        "note": "a test corpus",
        "size_gb": 0.001,
        "suffixes": {".txt"},
        "min_files": 3,
        "min_gb": 0.0,
        "optional": False,
    })
    return "toy"


def test_a_download_resumes_instead_of_starting_over(fetcher, tmp_path):
    """The failure this prevents: an 11-of-12-GiB download restarting from zero."""
    payload = bytes(range(256)) * 500
    archives = tmp_path / "_archives"
    archives.mkdir()
    (archives / "corpus.tar.gz.part").write_bytes(payload[:40_000])

    server = _Server(payload)
    result = fetcher.download("https://example.invalid/corpus.tar.gz", archives,
                              opener=server, chunk=4096, sleep=lambda _: None)

    assert result.read_bytes() == payload
    assert server.offsets == [40_000], "it asked for the whole file again"
    assert not (archives / "corpus.tar.gz.part").exists()


def test_a_server_without_range_support_restarts_cleanly(fetcher, tmp_path):
    """Appending to the partial when the server ignored Range would splice the file."""
    payload = b"REAL" * 5_000
    archives = tmp_path / "_archives"
    archives.mkdir()
    (archives / "corpus.tar.gz.part").write_bytes(b"stale" * 100)

    server = _Server(payload, ranges=False)
    result = fetcher.download("https://example.invalid/corpus.tar.gz", archives,
                              opener=server, chunk=1024, sleep=lambda _: None)

    assert result.read_bytes() == payload


def test_a_body_that_stops_early_is_resumed_not_accepted(fetcher, tmp_path):
    """Content-Length is the contract: a short body is a failure, not a small corpus."""
    payload = b"x" * 20_000
    server = _Server(payload, cut_first=5_000)
    result = fetcher.download("https://example.invalid/corpus.tar.gz", tmp_path,
                              opener=server, chunk=1024, sleep=lambda _: None)

    assert result.read_bytes() == payload
    assert server.offsets == [0, 5_000], "the retry should carry on from the short body"


def test_transient_failures_back_off_exponentially(fetcher, tmp_path):
    delays: list[float] = []
    server = _Server(b"payload" * 100, fails=2)
    result = fetcher.download("https://example.invalid/corpus.tar.gz", tmp_path,
                              opener=server, base_delay=1.0, sleep=delays.append)

    assert result.exists()
    assert delays == [1.0, 2.0]


def test_a_missing_url_is_not_retried(fetcher, tmp_path):
    """Retrying a 404 wastes minutes and tells you nothing; a 503 is worth retrying."""
    gone = _Server(b"", fails=99, error=_http_error(404))
    with pytest.raises(fetcher.PermanentError):
        fetcher.download("https://example.invalid/corpus.tar.gz", tmp_path,
                         opener=gone, sleep=lambda _: None)
    assert len(gone.offsets) == 1

    busy = _Server(b"", fails=99, error=_http_error(503))
    with pytest.raises(fetcher.TransientError):
        fetcher.download("https://example.invalid/corpus.tar.gz", tmp_path,
                         opener=busy, attempts=3, sleep=lambda _: None)
    assert len(busy.offsets) == 3


def test_a_mirror_is_tried_when_the_primary_fails(fetcher, tmp_path):
    """And what the primary left behind is discarded: mirrors lag, and finishing one
    host's file off with another's build makes an archive that fails at extraction."""
    payload = b"mirrored" * 100
    calls = []
    (tmp_path / "corpus.tar.gz.part").write_bytes(b"half a different build")

    def opener(url, offset=0):
        calls.append((url, offset))
        if "primary" in url:
            raise _http_error(404)
        return _Response(payload, 200, {"Content-Length": str(len(payload))})

    result = fetcher.download_any(
        ["https://primary.invalid/corpus.tar.gz", "https://mirror.invalid/corpus.tar.gz"],
        tmp_path, opener=opener, sleep=lambda _: None,
    )
    assert result.read_bytes() == payload
    assert [url.split("//")[1].split(".")[0] for url, _ in calls] == ["primary", "mirror"]
    assert calls[-1][1] == 0, "the mirror was asked to continue another host's file"


def test_the_tar_inside_the_zip_is_unwrapped(fetcher, tmp_path):
    """One unwrap leaves a single huge .tar where the reader is globbing for .txt."""
    archive = tmp_path / "txt-files.tar.zip"
    archive.write_bytes(_tar_inside_zip({"pg1.txt": "call me ishmael", "pg2.txt": "hello"}))

    fetcher.extract(archive, tmp_path / "text")

    assert sorted(p.name for p in (tmp_path / "text").glob("*.txt")) == ["pg1.txt", "pg2.txt"]
    assert not list((tmp_path / "text").glob("*.tar")), "the inner tar should be gone"


def test_a_corpus_that_extracted_to_almost_nothing_is_not_complete(fetcher, toy, tmp_path):
    """The whole point of the marker: 8% of a corpus reads exactly like all of it."""
    server = _Server(_tar_gz({"only.txt": "one lonely file"}))
    with pytest.raises(fetcher.FetchError, match="almost nothing"):
        fetcher.fetch(toy, tmp_path, opener=server, sleep=lambda _: None)

    assert not (tmp_path / "toy" / fetcher.MARKER).exists()
    assert (tmp_path / "_archives" / "toy.tar.gz").exists(), "the download should be reusable"


def test_the_marker_is_written_only_once_verification_passes(fetcher, toy, tmp_path):
    server = _Server(_tar_gz({f"book{i}.txt": "prose " * 50 for i in range(4)}))
    result = fetcher.fetch(toy, tmp_path, opener=server, sleep=lambda _: None)

    assert result.ok and result.files == 4
    payload = json.loads((tmp_path / "toy" / fetcher.MARKER).read_text())
    assert payload["files"] == 4 and payload["corpus"] == "toy"

    # And a complete corpus is never fetched again, however often the pipeline restarts.
    fetcher.fetch(toy, tmp_path, opener=server, sleep=lambda _: None)
    assert server.offsets == [0]


def test_a_nested_corpus_does_not_make_its_host_look_present(fetcher, tmp_path):
    """FineWeb-Edu unpacks inside text/. Counting it would skip Gutenberg entirely."""
    modern = tmp_path / "text" / "fineweb-edu"
    modern.mkdir(parents=True)
    for index in range(50):
        (modern / f"shard{index}.txt").write_text("modern prose " * 100)
    (modern / fetcher.MARKER).write_text("{}")

    assert fetcher.verify_corpus("text", tmp_path).files == 0
    assert not fetcher.is_ready("text", tmp_path)
    assert fetcher.is_ready("modern_text", tmp_path)


def test_an_optional_corpus_failing_does_not_fail_the_run(fetcher, tmp_path, monkeypatch):
    """Reading is the critical path; the modern extra is a bonus, not a blocker."""
    gone = _Server(b"", fails=99, error=_http_error(404))
    # Patched on the module, not passed in, so this also pins down that the transport
    # stays replaceable — a default bound at import time would silently go online.
    monkeypatch.setattr(fetcher, "http_open", gone)

    assert fetcher.run_fetch(["modern_text"], tmp_path, sleep=lambda _: None) == 0
    assert fetcher.run_fetch(["text"], tmp_path, sleep=lambda _: None) == 1
    assert gone.offsets, "nothing was asked of the stand-in — a real request escaped"


def test_parquet_needs_pyarrow_and_says_so_before_downloading(fetcher, tmp_path, monkeypatch):
    """4 GiB spent discovering a missing import is 4 GiB of somebody's connection."""
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(fetcher.MissingDependency, match="pyarrow"):
        fetcher.parquet_to_text(tmp_path / "shard.parquet", tmp_path / "out")

    monkeypatch.setattr(fetcher.importlib.util, "find_spec", lambda _: None)
    never = _Server(b"", fails=99)
    with pytest.raises(fetcher.MissingDependency):
        fetcher.fetch("modern_text", tmp_path, opener=never, sleep=lambda _: None)
    assert not never.offsets, "it asked the network for something it could not unpack"


def test_video_is_never_fetchable(fetcher, capsys):
    """The one corpus the owner supplies. Nothing here may go looking for it."""
    assert "video" not in fetcher.SOURCES
    with pytest.raises(SystemExit):
        fetcher.main(["--video"])
    assert "transcribe.py" in capsys.readouterr().err


def test_the_urls_are_the_ones_the_corpora_actually_live_at(fetcher):
    """A stale URL costs a day: the pipeline stops at the first stage that needs bytes."""
    text, speech = fetcher.SOURCES["text"], fetcher.SOURCES["speech"]
    assert text["url"] == "https://www.gutenberg.org/cache/epub/feeds/txt-files.tar.zip"
    assert speech["url"].startswith("https://www.openslr.org/resources/12/")
    assert speech["url"].endswith("train-clean-100.tar.gz")
    for source in fetcher.SOURCES.values():
        for url in (source["url"], *source["mirrors"]):
            assert url.startswith("https://"), url


def test_the_optional_corpus_is_off_by_default(fetcher):
    """28 GiB should never arrive because somebody typed --all."""
    parse = fetcher.build_parser().parse_args
    assert fetcher.chosen(parse(["--all"])) == ["text", "speech"]
    assert fetcher.chosen(parse(["--all", "--modern-text"])) == ["text", "speech", "modern_text"]
    assert fetcher.chosen(parse(["--modern-text"])) == ["modern_text"]
    assert len(fetcher.urls_for("modern_text", shards=3)) == 3


# ------------------------------------------------------- the pipeline fetches
def test_the_pipeline_stops_early_when_there_is_no_footage(runner, tmp_path):
    """Everything else downloads itself; this is the only thing it can ask you for."""
    (tmp_path / "video").mkdir()
    problem = runner.video_problem(tmp_path)
    assert problem and "transcribe.py" in problem
    assert str(tmp_path / "video") in problem


def test_footage_without_transcripts_is_refused(runner, tmp_path, video_file):
    import shutil

    video = tmp_path / "video"
    video.mkdir()
    shutil.copy(video_file, video / "clip.mp4")
    assert "transcript" in runner.video_problem(tmp_path)

    (video / "clip.transcript.jsonl").write_text('{"start": 0, "end": 1, "text": "hi"}\n')
    assert runner.video_problem(tmp_path) is None


def test_the_pipeline_fetches_text_and_speech_and_never_video(runner, tmp_path):
    args = runner.build_parser().parse_args(["--corpora", str(tmp_path)])
    jobs = runner.Pipeline(args).fetch_jobs()

    assert [job.corpus for job in jobs] == ["text", "speech"]
    assert all(job.needed for job in jobs), "an absent corpus must be fetched"
    assert [job.fatal for job in jobs] == [True, False], "reading is the critical path"
    for job in jobs:
        assert "video" not in " ".join(job.command)
        assert "--root" in job.command and str(tmp_path) in job.command


def test_a_corpus_already_present_is_not_fetched_again(runner, fetcher, tmp_path):
    (tmp_path / "text").mkdir()
    (tmp_path / "text" / fetcher.MARKER).write_text("{}")
    args = runner.build_parser().parse_args(["--corpora", str(tmp_path)])
    jobs = {job.corpus: job for job in runner.Pipeline(args).fetch_jobs()}

    assert not jobs["text"].needed
    assert jobs["speech"].needed


def test_the_optional_modern_text_is_requested_only_when_asked(runner, tmp_path):
    plain = runner.build_parser().parse_args(["--corpora", str(tmp_path)])
    assert "modern_text" not in {job.corpus for job in runner.Pipeline(plain).fetch_jobs()}

    asked = runner.build_parser().parse_args(
        ["--corpora", str(tmp_path), "--modern-text", "--modern-text-shards", "3"]
    )
    jobs = {job.corpus: job for job in runner.Pipeline(asked).fetch_jobs()}
    assert not jobs["modern_text"].fatal, "a bonus corpus must not stop the run"
    assert "3" in jobs["modern_text"].command


def test_the_fetcher_loads_in_a_fresh_process(runner):
    """It is loaded by path rather than imported, which breaks in ways this file hides:
    the first @dataclass in a module missing from sys.modules raises at import time."""
    result = subprocess.run(
        [sys.executable, "-c",
         "import run_pipeline; assert run_pipeline.load_fetcher() is not None; print('ok')"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr


def test_speech_only_blocks_the_run_when_its_own_ear_was_asked_for(runner, tmp_path):
    args = runner.build_parser().parse_args(
        ["--corpora", str(tmp_path), "--own-senses", "yes"]
    )
    jobs = {job.corpus: job for job in runner.Pipeline(args).fetch_jobs()}
    assert jobs["speech"].fatal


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


def test_preflight_says_which_corpora_arrive_by_themselves(tmp_path):
    """Before a fortnight, the owner should be able to see that only video is theirs."""
    (tmp_path / "video").mkdir()
    result = _preflight("--device", "cpu", "--corpora", str(tmp_path),
                        "--checkpoints", str(tmp_path))
    assert "corpus: text" in result.stdout and "fetched automatically" in result.stdout
    assert "corpus: speech" in result.stdout
    assert "fetched automatically except video" in result.stdout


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


# ------------------------------------------------- two cards, tracked separately
def _write_lock(path, *, pid=None, device="", stage="lifecycle"):
    import json as _json
    import os as _os
    import time as _time

    path.write_text(_json.dumps({
        "pid": _os.getpid() if pid is None else pid, "started": _time.time(),
        "stage": stage, "port": 8080, "checkpoint": "x", "device": device,
    }))


def test_two_trainers_on_two_cards_do_not_clobber_each_other(tmp_path):
    """One lock file could only say "training is happening".

    With a single record the second trainer overwrote the first's, and the first's
    release was then a no-op — so growing two cortices at once, which is the whole
    point of owning a second card, silently lost track of one of them.
    """
    from brain.runlock import acquire, held_devices, release

    acquire(tmp_path, stage="reading", device="cuda:0")
    acquire(tmp_path, stage="vision", device="cuda:1")

    held = held_devices(tmp_path)
    assert set(held) == {"cuda:0", "cuda:1"}
    assert held["cuda:0"].stage == "reading"
    assert held["cuda:1"].stage == "vision"

    release(tmp_path, device="cuda:0")
    assert set(held_devices(tmp_path)) == {"cuda:1"}


def test_cuda_and_cuda0_are_the_same_card(tmp_path):
    from brain.runlock import acquire, held_devices

    acquire(tmp_path, stage="reading", device="cuda")
    acquire(tmp_path, stage="vision", device="cuda:0")
    assert set(held_devices(tmp_path)) == {"cuda:0"}, "one card, one lock"


def test_a_conversation_takes_the_free_card_not_the_cpu(tmp_path, monkeypatch):
    """The reason for the whole change: an idle second card should be used."""
    import brain.runlock as runlock

    _write_lock(tmp_path / ".training.cuda0.lock", device="cuda:0")

    class _Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 2

    monkeypatch.setattr(runlock, "torch", type("_T", (), {"cuda": _Cuda}), raising=False)
    monkeypatch.setitem(__import__("sys").modules, "torch", type("_T", (), {"cuda": _Cuda}))

    assert runlock.free_device(tmp_path) == "cuda:1"
    device, lock = runlock.choose_device("auto", tmp_path)
    assert device == "cuda:1"
    assert lock is not None and lock.device == "cuda:0"
    assert "cuda:1" in runlock.explain(lock, device)


def test_the_cpu_is_the_fallback_only_when_every_card_is_busy(tmp_path, monkeypatch):
    import brain.runlock as runlock

    _write_lock(tmp_path / ".training.cuda0.lock", device="cuda:0")
    _write_lock(tmp_path / ".training.cuda1.lock", device="cuda:1")

    class _Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 2

    monkeypatch.setitem(__import__("sys").modules, "torch", type("_T", (), {"cuda": _Cuda}))
    assert runlock.free_device(tmp_path) is None
    device, lock = runlock.choose_device("auto", tmp_path)
    assert device == "cpu" and lock is not None
    assert "Every GPU is busy" in runlock.explain(lock, device)


def test_a_legacy_lock_still_counts_against_the_first_card(tmp_path):
    """A lock written before locks knew about devices meant cuda:0."""
    from brain.runlock import held_devices

    _write_lock(tmp_path / ".training.lock", device="")
    assert set(held_devices(tmp_path)) == {"cuda:0"}


def test_a_stale_per_device_lock_is_cleaned_up(tmp_path):
    from brain.runlock import held_devices

    path = tmp_path / ".training.cuda0.lock"
    _write_lock(path, pid=999_999, device="cuda:0")
    assert held_devices(tmp_path) == {}
    assert not path.exists()
