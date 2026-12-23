"""The corpus scripts on the owner's devices, end to end on 127.0.0.1.

``build_vocabulary.py --distributed`` counts byte-identically to counting alone (BPE and
transformers tokenizers alike); ``transcode_life.py --distributed`` writes the same
files as a local run in both modes (a shared folder, shipped bytes), resumes, survives
a worker killed mid-file, and reports a file no device can do; the pipeline passes
``--distributed`` on to the vocabulary stage.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import shutil
import ssl
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_distributed_cluster import _streams, make_cluster, wait_for  # noqa: E402

from brain.core.tokenizer import BPETokenizer  # noqa: E402
from brain.distributed import tasks  # noqa: E402
from brain.distributed.limits import Limits  # noqa: E402

pytestmark = pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False),
                                reason="TLS-PSK needs Python 3.13+")

ROOT = Path(__file__).resolve().parent.parent


def script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test",
                                                  ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cluster(tmp_path):
    made = make_cluster(tmp_path, max_attempts=3)
    yield made
    for worker in made.workers:
        worker.stop(timeout=2)
    made.coordinator.stop()


# ----------------------------------------------------------------- vocabulary
LINES = ("the quick brown fox jumps over the lazy dog\n",
         "Ellingsworth remembered the summer of 1987 — ø, é, 日本\n",
         "all happy families are alike; every unhappy family is unhappy in its own way\n")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """Two roots of prose, subtitles and transcripts — files that end mid-word, so a
    shard that ran them together would count other tokens."""
    root = tmp_path_factory.mktemp("vocab-corpus")
    text, video = root / "text", root / "video"
    (text / "shelf").mkdir(parents=True)
    video.mkdir()
    for index in range(9):
        body = "".join(LINES[(index + k) % 3] for k in range(20 + index * 7))
        (text / "shelf" / f"book{index}.txt").write_text(body + f"unfinished{index}",
                                                         encoding="utf-8")
    (text / "notes.md").write_text("# Notes\n\n\n\nfox  and   dog\n" * 30, encoding="utf-8")
    (video / "day.srt").write_text(
        "".join(f"{i}\n00:00:0{i % 10},000 --> 00:00:0{i % 10},900\n<i>{LINES[i % 3]}</i>\n"
                for i in range(1, 40)), encoding="utf-8")
    (video / "day.transcript.jsonl").write_text(
        "".join(json.dumps({"start": i, "end": i + 1, "text": LINES[i % 3].strip()}) + "\n"
                for i in range(60)), encoding="utf-8")
    tokenizer = root / "tokenizer.json"
    BPETokenizer.train(sorted((text / "shelf").glob("*.txt")), vocab_size=400,
                       save_to=tokenizer)
    return {"roots": [text, video], "tokenizer": tokenizer}


def _counts(tallies):
    return [(t.counts.tobytes(), t.files, t.bytes) for t in tallies]


@pytest.mark.parametrize("local_workers", [0, 1])
def test_distributed_vocabulary_counts_are_byte_identical(cluster, corpus, local_workers):
    vocabulary = script("build_vocabulary")
    tokenizer = BPETokenizer.load(corpus["tokenizer"])
    cluster.add("pc")
    cluster.add("phone", limits=Limits(max_cpu=1.0, max_tasks=2))
    for max_bytes in (None, 9_000):
        alone = vocabulary.count_corpus(tokenizer, corpus["roots"], max_bytes=max_bytes)
        shared = vocabulary.count_corpus(
            tokenizer, corpus["roots"], max_bytes=max_bytes,
            coordinator=cluster.coordinator, shard_bytes=2_500, local_workers=local_workers)
        assert _counts(shared) == _counts(alone)
        assert sum(t.tokens for t in alone) > 1000
    done = sum(cluster.coordinator.stats[w.device.id]["done"] for w in cluster.workers)
    assert done >= 4                                # the devices really counted shards


def test_distributed_vocabulary_file_matches_a_local_one(cluster, corpus, tmp_path, capsys):
    vocabulary = script("build_vocabulary")
    cluster.add("pc")
    common = [*map(str, corpus["roots"]), "--teacher", f"bpe:{corpus['tokenizer']}",
              "--min-count", "2"]
    assert vocabulary.main([*common, "--out", str(tmp_path / "alone.json")]) == 0
    assert vocabulary.main([*common, "--out", str(tmp_path / "shared.json"),
                            "--distributed", "--local-workers", "0", "--shard-bytes", "3000",
                            "--wait-for-devices", "0"],
                           coordinator=cluster.coordinator) == 0
    alone, shared = (json.loads((tmp_path / f"{n}.json").read_text())
                     for n in ("alone", "shared"))
    for data in (alone, shared):
        del data["meta"]["built"]
    assert shared == alone
    assert "pc" in capsys.readouterr().out
    assert cluster.coordinator.stats[cluster.workers[0].device.id]["done"] >= 2


def test_a_transformers_tokenizer_is_shipped_as_it_encodes_here(cluster, corpus):
    """Called with add_special_tokens=False and no truncation: the worker is told the
    same, and its counts equal this machine's."""
    from transformers import PreTrainedTokenizerFast

    from brain.core.tokenizer import HFTokenizer

    vocabulary = script("build_vocabulary")
    hf = HFTokenizer(PreTrainedTokenizerFast(tokenizer_file=str(corpus["tokenizer"]),
                                             eos_token="</s>", model_max_length=8))
    sample = "".join(LINES) * 40                       # far past model_max_length
    raw, special = vocabulary.shippable_tokenizer(hf, sample)
    assert special is False
    cluster.add("pc")
    blocks = [sample + "unfin", "ished business", LINES[1] * 3]
    params, body = tasks.pack_vocab_count(raw, blocks, add_special_tokens=special)
    assert params["add_special_tokens"] is False and len(params["segments"]) == 3
    result = cluster.coordinator.submit("vocab_count", params, body).result(timeout=20)
    vocab = vocabulary._Vocabulary(hf)
    here = sum(vocabulary.count_block(vocab, block, hf.vocab_size) for block in blocks)
    there = np.zeros(hf.vocab_size, dtype=np.int64)
    for token, count in tasks.unpack_counts(result.body).items():
        there[token] = count
    assert there.tobytes() == here.tobytes()
    # Ran together as one text, the blocks would be counted differently.
    joined = vocabulary.count_block(vocab, "".join(blocks), hf.vocab_size)
    assert joined.tobytes() != here.tobytes()


def test_vocab_count_segments_are_checked(tmp_path):
    raw = b'{"x": 1}'
    params, body = tasks.pack_vocab_count(raw, ["ab", "c"])
    with pytest.raises(tasks.TaskError, match="add up"):
        tasks.run("vocab_count", {**params, "segments": [1, 1]}, body, tmp_path, Limits())
    with pytest.raises(tasks.TaskError, match="segments must"):
        tasks.run("vocab_count", {**params, "segments": "2,1"}, body, tmp_path, Limits())


# ------------------------------------------------------------------ transcode
@pytest.fixture(scope="module")
def ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")


@pytest.fixture
def archive(tmp_path, video_file):
    """A shared folder with two clips (one with its transcript) under ``life/``."""
    shared = tmp_path / "nas"
    life = shared / "life"
    (life / "2019").mkdir(parents=True)
    shutil.copy(video_file, life / "a.mp4")
    shutil.copy(video_file.with_name("sample.transcript.jsonl"),
                life / "a.transcript.jsonl")
    shutil.copy(video_file, life / "2019" / "b.mp4")
    return shared, life


def _outputs(folder: Path):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


@pytest.mark.parametrize("mode", ["shared-root", "shipped"])
def test_distributed_transcode_writes_what_a_local_run_writes(cluster, archive, ffmpeg,
                                                              tmp_path, capsys, mode):
    transcode = script("transcode_life")
    shared, life = archive
    local_out, far_out = tmp_path / "local", tmp_path / "far"
    assert transcode.main([str(life), "--out", str(local_out), "--workers", "2"]) == 0

    limits = Limits(max_cpu=1.0, shared_folder=str(shared) if mode == "shared-root" else None)
    worker = cluster.add("cpu-pc", limits=limits)
    flags = ["--distributed", "--workers", "0", "--wait-for-devices", "0"]
    if mode == "shared-root":
        flags += ["--shared-root", str(shared)]
    capsys.readouterr()
    assert transcode.main([str(life), "--out", str(far_out), *flags],
                          coordinator=cluster.coordinator) == 0
    out = capsys.readouterr().out
    assert ("Shipping bytes" in out) == (mode == "shipped")
    assert "32.4 days over 1 GbE" in out or mode != "shipped"
    assert "cpu-pc" in out and "2/2 done" in out        # progress, per device

    assert _outputs(far_out) == _outputs(local_out) == [
        "2019/b.mp4", "a.mp4", "a.transcript.jsonl"]
    for name in ("a.mp4", "2019/b.mp4"):
        here = _streams((local_out / name).read_bytes(), tmp_path)
        there = _streams((far_out / name).read_bytes(), tmp_path)
        assert there == here and min(there[:2]) == 128 and there[2:] == (16000, 1)
    assert (far_out / "a.transcript.jsonl").read_bytes() == (life / "a.transcript.jsonl").read_bytes()
    assert cluster.coordinator.stats[worker.device.id]["done"] == 2

    # Resumable: a second run finds both done, sends nothing, rewrites nothing.
    stamps = {p: p.stat().st_mtime_ns for p in far_out.rglob("*.mp4")}
    assert transcode.main([str(life), "--out", str(far_out), *flags],
                          coordinator=cluster.coordinator) == 0
    assert "2 already done" in capsys.readouterr().out
    assert {p: p.stat().st_mtime_ns for p in far_out.rglob("*.mp4")} == stamps
    assert cluster.coordinator.stats[worker.device.id]["done"] == 2


def test_a_worker_killed_mid_file_has_it_done_elsewhere(cluster, archive, ffmpeg, tmp_path,
                                                        capsys):
    transcode = script("transcode_life")
    shared, life = archive
    started = threading.Event()

    def hangs(params, body, workdir, limits):
        started.set()
        tasks.CANCEL.get().wait(30)                    # until the device "dies"
        raise tasks.Cancelled("cancelled")

    real = tasks.KINDS["transcode"]
    doomed = cluster.add("doomed", kinds={"transcode": dataclasses.replace(real, handler=hangs)})
    out = tmp_path / "out"
    codes = []
    run = threading.Thread(target=lambda: codes.append(transcode.main(
        [str(life / "2019"), "--out", str(out), "--distributed", "--workers", "0",
         "--wait-for-devices", "0"], coordinator=cluster.coordinator)))
    run.start()
    try:
        assert started.wait(20)
        survivor = cluster.add("survivor")
        doomed.crash()                                 # the connection just drops
        run.join(60)
    finally:
        run.join(60)
    assert codes == [0]
    assert _outputs(out) == ["b.mp4"]
    assert min(_streams((out / "b.mp4").read_bytes(), tmp_path)[:2]) == 128
    assert cluster.coordinator.stats[doomed.device.id]["vanished"] == 1
    assert cluster.coordinator.stats[survivor.device.id]["done"] == 1
    assert "survivor 1" in capsys.readouterr().out


def test_a_file_no_device_can_do_is_reported_not_dropped(cluster, archive, ffmpeg, tmp_path,
                                                         capsys):
    transcode = script("transcode_life")
    shared, life = archive
    (life / "broken.mp4").write_bytes(b"\x00not a video" * 100)
    cluster.add("pc", limits=Limits(max_cpu=1.0, shared_folder=str(shared)))
    out = tmp_path / "out"
    code = transcode.main([str(life), "--out", str(out), "--distributed", "--workers", "0",
                           "--shared-root", str(shared), "--wait-for-devices", "0"],
                          coordinator=cluster.coordinator)
    text = capsys.readouterr().out
    assert code == 1
    assert "1 failed" in text and "broken.mp4" in text and "ffmpeg failed" in text
    assert _outputs(out) == ["2019/b.mp4", "a.mp4", "a.transcript.jsonl"]
    assert not list(out.rglob("*.part.mp4"))
    assert cluster.coordinator.stats[cluster.workers[0].device.id]["failed"] == 3


def test_dry_run_starts_nothing_and_names_the_task_paths(archive, ffmpeg, tmp_path, capsys):
    transcode = script("transcode_life")
    shared, life = archive
    assert transcode.main([str(life), "--out", str(tmp_path / "out"), "--distributed",
                           "--shared-root", str(shared), "--dry-run"]) == 0
    assert "task path life/a.mp4" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit, match="not inside --shared-root"):
        transcode.main([str(life), "--out", str(tmp_path / "out"), "--distributed",
                        "--shared-root", str(life / "2019"), "--dry-run"])


# ------------------------------------------------------------------- pipeline
def test_the_pipeline_passes_distributed_to_the_vocabulary_stage(tmp_path, capsys):
    sys.path.insert(0, str(ROOT))
    import run_pipeline as runner

    def pipeline(*flags):
        args = runner.build_parser().parse_args(
            ["--corpora", str(tmp_path / "corpora"), "--checkpoints", str(tmp_path / "ck"),
             "--logs", str(tmp_path / "logs"), "--preset", "spark", *flags])
        return runner.Pipeline(args)

    (tmp_path / "corpora" / "text").mkdir(parents=True)
    assert "--distributed" in map(str, pipeline("--distributed").vocabulary_command())
    assert "--distributed" not in map(str, pipeline().vocabulary_command())
    pipeline("--distributed").plan()
    plan = capsys.readouterr().out
    assert "transcode_life.py" in plan and "not a stage" in plan
    assert "transcode_life.py" in runner.build_parser().format_help()
