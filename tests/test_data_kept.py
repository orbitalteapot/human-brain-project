"""Nothing is lost unless someone wants it lost (docs/data.md): the owner's rule.

What the life keeps that once went on its own: the episodes its ring overwrote, the
checkpoints its rotation dropped, the frames of the day it saw; and how all of it reaches
another machine every night (``./hbp backup --schedule nightly``) and comes back from any of
the last 30 nights. No real ssh, rsync or Docker: the backup machine is a folder here, behind
stand-ins for ssh and rsync, as tests/test_trip.py does it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ the episodic ring
def test_the_episodic_ring_past_its_capacity_keeps_every_episode_and_recall_still_reaches_it(tmp_path):
    """Past its capacity the ring overwrites its oldest row; the episode that was there goes to
    the store's archive with the next save, vector, visual signature and text, and a deep
    search finds it there, as it did in the ring."""
    from brain.memory.episodic import EpisodicStore

    torch.manual_seed(0)
    store = EpisodicStore(16, capacity=8)
    vectors = [torch.randn(16) for _ in range(30)]
    for i, vector in enumerate(vectors):
        store.write(vector, text=f"moment {i}", timestamp=1000.0 + i, visual=vector * 2)
    assert len(store) == 8 and store.archived == 22, "the ring holds 8; the 22 it let go of wait for the save"
    assert store.search(vectors[0], 1, deep=True)[0].text == "moment 0", "found before it is even saved"
    path = tmp_path / "world.episodes"
    store.save(path)

    again = EpisodicStore.load(path)
    assert sorted(e.text for e in again.episodes if e is not None) == [f"moment {i}" for i in range(22, 30)]
    kept = again.archive.rows()
    assert [row[3]["text"] for row in kept] == [f"moment {i}" for i in range(22)], "every one, in order"
    assert np.allclose(kept[5][0].astype(np.float32), vectors[5].numpy(), atol=1e-2)
    assert np.allclose(kept[5][1].astype(np.float32), (vectors[5] * 2).numpy(), atol=2e-2) and kept[5][2]
    for i in (0, 7, 21, 25):
        assert again.search(vectors[i], 1, deep=True)[0].text == f"moment {i}", "recall reaches the archive"
    assert again.search(vectors[0], 1)[0].text != "moment 0", "the ring alone no longer holds it"

    for i in range(30, 34):                                  # more life, another save: one more segment
        again.write(torch.randn(16), text=f"moment {i}", timestamp=1000.0 + i)
    again.save(path)
    assert len(EpisodicStore.load(path).archive.rows()) == 26 and len(again.archive.segments()) == 2


def test_a_save_that_never_finished_does_not_keep_an_episode_twice(tmp_path):
    """The archive's segment is written before the store's file; a crash between the two leaves
    a segment the file does not count, whose episodes are still in the file's ring. Loading
    takes it away rather than keeping them twice, and the next save keeps them once."""
    from brain.memory.episodic import EpisodeArchive, EpisodicStore

    path = tmp_path / "world.episodes"
    store = EpisodicStore(4, capacity=2)
    for i in range(3):
        store.write(torch.eye(4)[i % 4], text=f"m{i}", timestamp=float(i))
    store.save(path)                                         # m0 archived; the ring holds m1, m2
    store.write(torch.eye(4)[3], text="m3", timestamp=3.0)  # m1 let go of
    EpisodeArchive(EpisodicStore.archive_of(path)).append(store._let_go)    # ... the crash comes here
    again = EpisodicStore.load(path)
    assert [r[3]["text"] for r in again.archive.rows()] == ["m0"]
    assert sorted(e.text for e in again.episodes if e) == ["m1", "m2"]
    again.write(torch.eye(4)[3], text="m3", timestamp=3.0)
    again.save(path)
    assert [r[3]["text"] for r in EpisodicStore.load(path).archive.rows()] == ["m0", "m1"]


def test_prune_and_an_undone_growth_move_episodes_to_the_archive_and_forgetting_reaches_it(tmp_path):
    """``prune`` (the ring keeps its most salient) and ``shrink_capacity`` (the night's undo of a
    growth that made things worse) take episodes out of the ring, not out of its life; a person
    who withdraws is forgotten in the ring, in what waits, and in the archive."""
    from brain.memory.episodic import EpisodicStore

    path = tmp_path / "world.episodes"
    store = EpisodicStore(4, capacity=10)
    for i in range(10):
        store.write(torch.randn(4), text=("Anna said hi" if i % 3 == 0 else f"m{i}"), salience=float(i),
                    timestamp=float(i))
    assert store.prune(6) == 4 and store.archived == 4
    store.grow_capacity(12)
    store.shrink_capacity(4)
    assert len(store) == 4 and store.archived == 6
    store.save(path)
    store = EpisodicStore.load(path)
    assert store.forget(lambda e: "Anna" in e.text, dry_run=True) == 4
    assert store.forget(lambda e: "Anna" in e.text) == 4
    store.save(path)
    left = EpisodicStore.load(path)
    texts = [r[3]["text"] for r in left.archive.rows()] + [e.text for e in left.episodes if e]
    assert sorted(texts) == ["m1", "m2", "m4", "m5", "m7", "m8"], "every episode but theirs"


# ------------------------------------------------------------------ checkpoints
def _save_on(path: Path, when, value: float, policy) -> None:
    """One save as ``safe_save`` makes it, on the day ``when`` (a datetime): written, rotated,
    put in place, and with a ``policy`` kept in the history and the history pruned."""
    from brain import checkpoint

    temporary = path.with_suffix(".pt.tmp")
    torch.save({"model": {"w": torch.full((2,), value)}, "steps": int(value)}, temporary)
    os.utime(temporary, (when.timestamp(), when.timestamp()))
    checkpoint.rotate(path, 3, history=policy)
    temporary.replace(path)
    if policy is not None:
        checkpoint.keep_in_history(path)
        checkpoint.prune_history(path, policy)


def test_the_checkpoint_history_keeps_seven_nights_a_year_of_weeks_and_every_month(tmp_path):
    """The rotation keeps the last few saves only. The history keeps the newest save of each of
    the last 7 days, of each of the last 52 weeks, and of every month for good: after 400
    nights, 67 states, each one a night's."""
    import datetime as dt

    from brain import checkpoint

    policy = checkpoint.history_policy("7,52,all")
    assert policy == (7, 52, None) and checkpoint.history_policy("off") is None
    with pytest.raises(ValueError):
        checkpoint.history_policy("7,52")
    path = tmp_path / "life.pt"
    start = dt.datetime(2027, 1, 1, 4, 50)
    for night in range(400):
        _save_on(path, start + dt.timedelta(days=night), float(night), policy)
    kept = checkpoint.history(path)
    days = [checkpoint._when(p).date() for p in kept]
    last = (start + dt.timedelta(days=399)).date()
    assert days[:7] == [last - dt.timedelta(days=d) for d in range(7)], "the last seven nights"
    weeks = {d.isocalendar()[:2] for d in days}
    assert len(weeks) >= 52, "a night of each of the last 52 weeks"
    months = {(d.year, d.month) for d in days}
    assert months == {(start + dt.timedelta(days=n)).timetuple()[:2] for n in range(400)}, "every month"
    assert len(kept) == 67
    assert torch.load(kept[-1], weights_only=False)["steps"] == 30, "January's newest night, kept for good"
    assert all(checkpoint._when(p).time() == dt.time(4, 50) for p in kept)


def test_the_rotation_never_deletes_the_only_copy_of_a_save(tmp_path):
    """A generation the rotation would drop that the history does not hold (saved before there
    was a history) goes to the history first; the history never drops its newest; and loading
    falls back through the history when every generation is broken."""
    import datetime as dt

    from brain import checkpoint

    path = tmp_path / "life.pt"
    start = dt.datetime(2027, 3, 1, 4, 50)
    for night in range(4):                           # four generations, from before the history
        _save_on(path, start + dt.timedelta(days=night), float(night), None)
    assert not checkpoint.history(path) and len(checkpoint.generations(path)) == 4
    policy = (7, 52, None)
    _save_on(path, start + dt.timedelta(days=4), 4.0, policy)
    steps = sorted(torch.load(p, weights_only=False)["steps"] for p in checkpoint.history(path))
    assert steps == [0, 4], "the dropped generation (night 0) was kept, as was the new save"
    every = {torch.load(p, weights_only=False)["steps"] for p in checkpoint.generations(path) + checkpoint.history(path)}
    assert every == {0, 1, 2, 3, 4}, "no save lost"

    nothing = (0, 0, 0)                              # a policy that keeps nothing still keeps the newest
    assert checkpoint.prune_history(path, nothing) and [p.name for p in checkpoint.history(path)] == \
        [checkpoint.history(path)[0].name]
    for generation in checkpoint.generations(path):  # every generation broken (a bad disk, say)
        generation.unlink()
        generation.write_bytes(b"cut short")
    payload, source = checkpoint.load_newest_valid(path)
    assert payload["steps"] == 4 and source.parent == checkpoint.history_folder(path)


def test_safe_save_keeps_each_save_in_the_history_as_a_link_not_a_copy(tmp_path, monkeypatch):
    """Every save is kept in the history as a hard link to the file written (no second copy on
    disk), under the owner's policy; a mistyped policy never costs a save."""
    from brain import checkpoint

    monkeypatch.delenv(checkpoint.HISTORY_ENV, raising=False)
    path = tmp_path / "life.pt"
    for step in range(3):
        result = checkpoint.safe_save({"model": {"w": torch.ones(2) * step}, "steps": step}, path, keep=3)
        assert result["saved"] and result["history"] == 1, "three saves today: the day's newest is kept"
    (entry,) = checkpoint.history(path)
    assert entry.stat().st_ino == path.stat().st_ino and path.stat().st_nlink == 2
    monkeypatch.setenv(checkpoint.HISTORY_ENV, "every night")
    assert checkpoint.safe_save({"model": {"w": torch.ones(2)}, "steps": 3}, path)["saved"]
    monkeypatch.setenv(checkpoint.HISTORY_ENV, "off")
    result = checkpoint.safe_save({"model": {"w": torch.ones(2)}, "steps": 4}, path)
    assert result["saved"] and "history" not in result


# ------------------------------------------------------------------ logs, batteries
def _keep_log():
    import importlib.util

    spec = importlib.util.spec_from_file_location("keep_log", REPO / "deploy" / "container" / "keep_log.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_lifes_log_is_kept_a_file_a_day_and_compressed_only_once_it_reads_back(tmp_path):
    """Docker's own log of a container is capped, its oldest lines deleted; the life's lines are
    also kept in a file a day, compressed once the day is over and checked before the plain
    file goes, and every line still reaches Docker's log."""
    import gzip
    import io
    import time

    keep_log = _keep_log()
    now = [time.mktime((2027, 1, 5, 23, 59, 0, 0, 0, -1))]
    out = io.BytesIO()
    keeper = keep_log.Keeper(tmp_path / "life", out=out, clock=lambda: now[0])
    keeper.line(b"[night] Night 12 begins\n")
    keeper.line(b"[night] saved\n")
    now[0] += 120                                                     # past midnight: a new day
    keeper.line(b"woke at 05:00\n")
    keeper.close()
    for _ in range(100):
        if (tmp_path / "life" / "2027-01-05.log.gz").exists():
            break
        time.sleep(0.05)
    assert gzip.decompress((tmp_path / "life" / "2027-01-05.log.gz").read_bytes()) == \
        b"[night] Night 12 begins\n[night] saved\n"
    assert not (tmp_path / "life" / "2027-01-05.log").exists()
    assert (tmp_path / "life" / "2027-01-06.log").read_bytes() == b"woke at 05:00\n"
    assert out.getvalue().count(b"\n") == 3, "Docker's log gets every line too"

    code = keep_log.run([os.sys.executable, "-c", "print('hello'); raise SystemExit(3)"], tmp_path / "cmd")
    assert code == 3 and b"hello" in b"".join(p.read_bytes() for p in (tmp_path / "cmd").glob("*.log"))


def test_every_battery_keeps_its_record_unless_the_owner_says_otherwise(tmp_path):
    """The daily battery's experiments were deleted past the newest 7, each with the record of
    what its measures heard and said; now every one is kept (its copy of the life is freed
    once its rows are safe), unless ``--keep N`` asks for the newest N only."""
    import json

    from brain.research.protocol import build_parser
    from brain.research.targets import _prune

    for n in range(10):
        folder = tmp_path / f"battery-{n:02d}"
        folder.mkdir()
        (folder / "experiment.json").write_text(json.dumps({"created_t": float(n)}))
    assert build_parser().parse_args(["battery", "--checkpoint", "x"]).keep == 0
    _prune(tmp_path, "battery-", 0)
    assert len(list(tmp_path.glob("battery-*"))) == 10
    _prune(tmp_path, "battery-", 3)
    assert sorted(p.name for p in tmp_path.glob("battery-*")) == ["battery-07", "battery-08", "battery-09"]


# ------------------------------------------------------------------ disk space
def test_the_disk_space_left_is_measured_and_warned_of_a_month_ahead(tmp_path):
    """Samples of the disk give the rate it fills and the days left at that rate; under 30
    days ``./hbp status`` warns, and says nothing is deleted to make room."""
    from brain import diskspace

    samples = diskspace.Samples(tmp_path / "disk.jsonl")
    assert samples.rate() is None
    total, t0 = 4_000 * diskspace.GB, 1_800_000_000.0
    for day in range(11):                                        # 20 GB a day, for ten days
        used = (1_000 + 20 * day) * diskspace.GB
        samples.add(total, used, total - used, now=t0 + day * 86400)
    samples.add(total, used, total - used, now=t0 + 10 * 86400 + 60)    # within the hour: not kept
    assert len(samples.read()) == 11
    assert samples.rate() == pytest.approx(20 * diskspace.GB)
    line, warn = diskspace.describe(total, used, total - used, samples.rate())
    assert not warn and "~140 days left" in line
    line, warn = diskspace.describe(total, total - 500 * diskspace.GB, 500 * diskspace.GB, samples.rate())
    assert warn and "~25 days left" in line and "WARNING" in line and "nothing is deleted" in line
    assert diskspace.describe(total, used, total - used, None)[0].endswith("half a day of samples)")


def test_a_full_disk_pauses_the_life_loudly_and_it_lives_on_once_there_is_room(tmp_path):
    """With too little space left, or a write refused for want of it, the life must not live
    a tick (nothing new is made that could not be kept); it says so, and lives on by itself
    once there is room again. A stretch's frames that cannot go to disk stay in memory."""
    import errno

    from brain import diskspace
    from brain.embodiment import day_frames
    from brain.embodiment.life import Recorder

    said, now = [], [0.0]
    guard = diskspace.Guard([tmp_path], floor=1e18, log=said.append, clock=lambda: now[0])
    assert guard.paused() and "THE LIFE IS PAUSED" in said[0] and "under" in said[0]
    guard.floor = 0.0
    assert guard.paused(), "looked again only a minute later"
    now[0] += diskspace.LOOK_EVERY
    assert not guard.paused() and "lives on" in said[-1]
    assert not guard.failed(ValueError("not about space"))
    assert guard.failed(OSError(errno.ENOSPC, "No space left on device")) and guard.paused()
    now[0] += diskspace.LOOK_EVERY
    assert not guard.paused()

    from test_world_sight import _cfg

    class Tick:
        def __init__(self):
            self.change, self.change_mask, self.value = [[0.0]], [0.0], 0.0

    def refuse(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    recorder = Recorder(_cfg(), 0, "kit", limit=60, spill=tmp_path / "spill")
    original = day_frames.write_stretch
    day_frames.write_stretch = refuse
    try:
        for i in range(8):
            recorder.add(Tick(), {"needs": torch.zeros(6)}, torch.zeros(4, dtype=torch.long),
                         frame=torch.full((3, 8, 8), i / 10.0))
    finally:
        day_frames.write_stretch = original
    assert recorder.stretches and all(t.frame is not None for _, ticks, _ in recorder.stretches for t in ticks)
    recorder.close()                                       # room again: to disk, and archived
    (day,) = day_frames.days(day_frames.archive_root())
    assert sum(e["frames"] for e in day.entries()) == 8


# ------------------------------------------------------------------ the nightly backup
SSH = r'''#!{python}
"""A stand-in for ssh: logs what it was asked, and runs it here (the backup machine is a folder
of this machine, its path the same here as there)."""
import json, os, subprocess, sys
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(["ssh", *args]) + "\n")
i = 0
while i < len(args) and args[i].startswith("-"):
    i += 2 if args[i] in ("-p", "-o", "-i", "-J", "-l") else 1
script = " ".join(args[i + 1:])
sys.exit(subprocess.run(["sh", "-c", script]).returncode)
'''

RSYNC = r'''#!{python}
"""A stand-in for rsync: logs what it was asked, and copies as rsync -a would between folders of
this machine (USER@HOST: taken off), with --link-dest (an unchanged file a hard link to the night
before's, not itemized), --delete, --files-from, --dry-run, --checksum, and --itemize-changes'
lines, and --exclude=PATTERN (rsync's: from the top with "/", "*" within a name, "/" at the end a
folder and all in it). FAKE_CORRUPT=NAME: a file whose path ends so is damaged on the backup after it
is copied; FAKE_GROW=NAME: a source file whose path ends so is written to again as it is copied;
FAKE_CHMOD=NAME: a source file whose path ends so has its mode changed just after it is copied."""
import hashlib, json, os, re, shutil, sys
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(["rsync", *args]) + "\n")
dry = checksum = delete = False
link = files = None
paths, excludes = [], []
i = 0
while i < len(args):
    a = args[i]
    if a == "-e":
        i += 2
        continue
    if a in ("--dry-run", "-n"):
        dry = True
    elif a in ("--checksum", "-c"):
        checksum = True
    elif a == "--delete":
        delete = True
    elif a.startswith("--link-dest="):
        link = a.split("=", 1)[1]
    elif a.startswith("--files-from="):
        files = a.split("=", 1)[1]
    elif a.startswith("--exclude="):
        excludes.append(a.split("=", 1)[1])
    elif not a.startswith("-"):
        paths.append(a)
    i += 1
src, dst = (p.split(":", 1)[1] if ":" in p and not p.startswith("/") else p for p in paths)
src, dst = src.rstrip("/"), dst.rstrip("/")
link = os.path.normpath(os.path.join(dst, link)) if link else None

def digest(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()

def same(a, b):
    sa, sb = os.stat(a), os.stat(b)
    if sa.st_size != sb.st_size:
        return False
    return digest(a) == digest(b) if checksum else int(sa.st_mtime) == int(sb.st_mtime)

def excluded(rel):
    for pattern in excludes:
        body = pattern.lstrip("/")
        if body.endswith("/"):
            if ("/" + rel).startswith("/" + body) if pattern.startswith("/") else ("/" + body) in ("/" + rel):
                return True
        elif re.fullmatch(re.escape(body).replace(r"\*", "[^/]*"),
                          rel if pattern.startswith("/") else rel.rsplit("/", 1)[-1]):
            return True
    return False

if files:
    rels = [l.strip() for l in open(files) if l.strip()]
else:
    rels = sorted(os.path.relpath(os.path.join(h, f), src) for h, _, fs in os.walk(src) for f in fs)
for rel in rels:
    s, d = os.path.join(src, rel), os.path.join(dst, rel)
    if not os.path.isfile(s) or excluded(rel):
        continue
    if os.path.isfile(d) and same(s, d):
        mode = os.stat(s).st_mode & 0o7777
        if mode != os.stat(d).st_mode & 0o7777:              # the same bytes, another mode: attributes only
            print(".f...p..... " + rel)
            if not dry:
                os.chmod(d, mode)
        continue
    if dry:
        print((">f.st...... " if os.path.exists(d) else ">f+++++++++ ") + rel)
        continue
    os.makedirs(os.path.dirname(d), exist_ok=True)
    before = link and os.path.join(link, rel)
    if before and not os.path.exists(d) and os.path.isfile(before) and same(s, before):
        os.link(before, d)
        continue
    print((">f.st...... " if os.path.exists(d) else ">f+++++++++ ") + rel)
    if os.path.exists(d):
        os.unlink(d)
    shutil.copy2(s, d)
    if os.environ.get("FAKE_CORRUPT") and rel.endswith(os.environ["FAKE_CORRUPT"]):
        with open(d, "r+b") as handle:
            handle.write(b"XX")
    if os.environ.get("FAKE_CHMOD") and rel.endswith(os.environ["FAKE_CHMOD"]):
        os.chmod(s, 0o600 if os.stat(s).st_mode & 0o077 else 0o644)
    if os.environ.get("FAKE_GROW") and rel.endswith(os.environ["FAKE_GROW"]):
        with open(s, "ab") as handle:
            handle.write(b"written as it was copied\n")
        os.utime(s, (4e9, 4e9))
if delete and not files and not dry and os.path.isdir(dst):
    for h, _, fs in os.walk(dst):
        for f in fs:
            rel = os.path.relpath(os.path.join(h, f), dst)
            if not os.path.exists(os.path.join(src, rel)) and not excluded(rel):     # rsync's: what it excludes stays
                os.unlink(os.path.join(h, f))
                print("*deleting   " + rel)
'''


@pytest.fixture()
def standins(tmp_path, monkeypatch):
    """ssh and rsync stand-ins first on PATH; returns the log of what they were asked."""
    import json
    import sys

    folder = tmp_path / "bin"
    folder.mkdir()
    for name, text in (("ssh", SSH), ("rsync", RSYNC)):
        (folder / name).write_text(text.replace("{python}", sys.executable))
        (folder / name).chmod(0o755)
    log = tmp_path / "standins.jsonl"
    log.write_text("")
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.delenv("FAKE_CORRUPT", raising=False)
    monkeypatch.delenv("FAKE_GROW", raising=False)
    monkeypatch.delenv("FAKE_CHMOD", raising=False)
    return lambda: [json.loads(line) for line in log.read_text().splitlines()]


def _sources(root: Path) -> Path:
    """What the backup container sees: a folder per volume, and the owner's settings."""
    from brain.research.record import ResearchRecord

    clone = root / "life-home" / "human-brain-project"
    (clone / "checkpoints" / "memory" / "lifelog").mkdir(parents=True)
    (clone / "checkpoints" / "life.pt").write_bytes(os.urandom(4096))
    (clone / "checkpoints" / "memory" / "lifelog" / "rows.jsonl").write_text('{"text": "hello"}\n')
    (root / "life-home" / "day-frames" / "2027-01-04").mkdir(parents=True)
    (root / "life-home" / "day-frames" / "2027-01-04" / "000001.mp4").write_bytes(os.urandom(2048))
    with ResearchRecord(root / "record") as record:
        record.event("heard", {"text": "hello there", "speaker": "Anna"}, who="Anna")
    (root / "record-home").mkdir()
    (root / "record-home" / "anchor-key").write_text("k")
    (root / "settings").mkdir()
    (root / "settings" / "hbp.json").write_text("{}")
    return root


def _job(tmp_path: Path, clock, keep: int = 30, full=None):
    from brain import backup

    target = backup.Target("", "nas.lan", str(tmp_path / "nas" / "hbp"))
    return backup.Job(tmp_path / "sources", target, tmp_path / "state", keep=keep, clock=clock, full=full,
                      log=lambda line: None)


def test_the_nightly_backup_keeps_30_nights_linked_checked_and_says_when(tmp_path, standins):
    """Every night, after the night, everything goes to the backup machine as a night of its own:
    a file unchanged since the night before is a hard link to it there, every night is checked
    (the files sent, the whole record, the record's chain on the backup's copy), only a whole
    night is named, and the newest 30 are kept. ./hbp status says when the last good one was,
    and warns once it is older than 36 hours."""
    import datetime as dt
    import json

    from brain import backup

    sources = _sources(tmp_path / "sources")
    lifelog = sources / "life-home" / "human-brain-project" / "checkpoints" / "memory" / "lifelog" / "rows.jsonl"
    start = dt.datetime(2027, 1, 5, 5, 20)
    for night in range(33):
        now = (start + dt.timedelta(days=night)).timestamp()
        with lifelog.open("a") as handle:                      # the day's lifelog grows
            handle.write(json.dumps({"night": night}) + "\n")
        outcome = _job(tmp_path, lambda now=now: now).run()
        assert outcome["ok"], outcome.get("problem")
    nas = tmp_path / "nas" / "hbp"
    kept = sorted(p.name for p in nas.iterdir())
    assert kept == [(start + dt.timedelta(days=n - 1)).date().isoformat() for n in range(3, 33)], "30 nights"
    first, second = nas / kept[0], nas / kept[1]
    model = "life-home/human-brain-project/checkpoints/life.pt"
    assert (first / model).stat().st_ino == (second / model).stat().st_ino, "unchanged: one copy, linked"
    assert (first / model).read_bytes() == (sources / model.split("/", 1)[0] / model.split("/", 1)[1]).read_bytes()
    log = "life-home/human-brain-project/checkpoints/memory/lifelog/rows.jsonl"
    assert (first / log).read_text() != (second / log).read_text(), "what changed: a night's own copy"
    assert (nas / kept[-1] / "settings" / "hbp.json").exists() and (nas / kept[-1] / "record-home").is_dir()
    summary = json.loads((nas / kept[-1] / backup.SUMMARY).read_text())
    assert summary["checks"]["record"].startswith("intact") and summary["previous"] == kept[-2]

    status = backup.read_status(tmp_path / "state")
    assert status["last_good"]["night"] == kept[-1] and len(status["nights"]) == 30
    assert len((tmp_path / "state" / backup.HISTORY).read_text().splitlines()) == 33
    last = (start + dt.timedelta(days=32)).timestamp()
    line, warn = backup.describe_status(status, now=last + 3600)
    assert not warn and line.startswith("last good backup: 2027-02-06 05:20,") and "30 nights kept" in line
    line, warn = backup.describe_status(status, now=last + 40 * 3600)
    assert warn and "WARNING: no good backup for 40 hours" in line
    assert backup.describe_status({}, now=last)[1], "none at all is warned of too"
    calls = standins()
    assert any("--link-dest=../" + kept[-2] in " ".join(c) for c in calls if c[0] == "rsync")
    assert all(f"--rsync-path={backup.FAKE_SUPER}" in c for c in calls if c[0] == "rsync"), "owners kept there"


def test_a_backup_that_does_not_check_is_never_named_and_says_so(tmp_path, standins, monkeypatch):
    """A file that reaches the backup damaged fails the night: nothing is named after it, the
    night before stays the last good one, and the failure is in status.json (and so in ./hbp
    status and check) and said for the record. A file the life writes as it is copied is sent
    again and still checks."""
    import datetime as dt

    from brain import backup

    _sources(tmp_path / "sources")
    night1 = dt.datetime(2027, 1, 5, 5, 20).timestamp()
    assert _job(tmp_path, lambda: night1).run()["ok"]
    model = tmp_path / "sources" / "life-home" / "human-brain-project" / "checkpoints" / "life.pt"
    model.write_bytes(os.urandom(4096))                    # the night's save: a new brain
    os.utime(model, (night1 + 3600, night1 + 3600))
    monkeypatch.setenv("FAKE_CORRUPT", "life.pt")
    said = []
    job = _job(tmp_path, lambda: night1 + 86400)
    job.log = said.append
    outcome = job.run()
    assert not outcome["ok"] and "not what was sent" in outcome["problem"]
    assert sorted(p.name for p in (tmp_path / "nas" / "hbp").iterdir()) == [".partial-2027-01-05", "2027-01-04"]
    status = backup.read_status(tmp_path / "state")
    line, warn = backup.describe_status(status, now=night1 + 86400 + 60)
    assert warn and "FAILED" in line and status["last_good"]["night"] == "2027-01-04"
    assert any("NOT backed up" in s for s in said), "said for the record (here: no writer, so in the log)"

    monkeypatch.delenv("FAKE_CORRUPT")
    monkeypatch.setenv("FAKE_GROW", "rows.jsonl")              # the lifelog grows as it is copied
    lifelog = tmp_path / "sources" / "life-home" / "human-brain-project" / "checkpoints" / "memory" / "lifelog"
    with (lifelog / "rows.jsonl").open("a") as handle:
        handle.write('{"text": "a new day"}\n')
    os.utime(lifelog / "rows.jsonl", (night1 + 80000, night1 + 80000))
    outcome = _job(tmp_path, lambda: night1 + 2 * 86400).run()
    assert outcome["ok"] and outcome["checks"]["sent again (written while copied)"] == 1
    assert sorted(p.name for p in (tmp_path / "nas" / "hbp").iterdir()) == ["2027-01-04", "2027-01-06"], \
        "the failed night's partial copy is gone once a later one is whole"


def test_the_records_chain_is_walked_on_the_backups_own_copy(tmp_path, standins):
    """The record goes on being written after the night is copied: the backup's day file is then a
    shorter copy of the Spark's, fetched back and walked in its place. A backup whose copy of the
    record was changed is not intact."""
    import datetime as dt
    import json

    from brain import backup
    from brain.research.record import ResearchRecord

    _sources(tmp_path / "sources")
    now = dt.datetime(2027, 1, 5, 5, 20).timestamp()
    job = _job(tmp_path, lambda: now)
    assert job.run()["ok"]
    with ResearchRecord(tmp_path / "sources" / "record") as record:      # the life lives on
        record.event("said", {"text": "good morning", "to": "Anna"}, who="entity")
    checks = job.verify_record("2027-01-04")
    assert checks["record"].startswith("intact: 3 rows") and checks["record_days_fetched"] == 1
    day = next((tmp_path / "nas" / "hbp" / "2027-01-04" / "record" / "days").glob("*.jsonl"))
    rows = [json.loads(line) for line in day.read_text().splitlines()]
    rows[-1]["data"]["text"] = "something else"
    day.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(backup.BackupFailed, match="not intact"):
        job.verify_record("2027-01-04")


def test_the_backup_waits_for_the_night_to_end(tmp_path):
    """At 05:20 a night that overran is still running: the backup waits for its ledger to say it
    ended (or, after three hours, backs up what it saved, and says so)."""
    import datetime as dt
    import json

    from brain import backup

    ledger = tmp_path / "life.pt.night.json"
    ledger.write_text(json.dumps({"night": "2027-01-14", "state": "began"}))
    now = [dt.datetime(2027, 1, 15, 5, 20).timestamp()]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            ledger.write_text(json.dumps({"night": "2027-01-14", "state": "ended", "how": "finished"}))

    job = backup.Job(tmp_path, backup.Target("", "nas", "/x"), tmp_path / "state", clock=lambda: now[0],
                     log=lambda line: None)
    assert job.wait_for_the_night(ledger, sleep=sleep) == "2027-01-14" and len(waits) == 3
    ledger.write_text(json.dumps({"night": "2027-01-14", "state": "began"}))
    said = []
    job.log = said.append
    assert job.wait_for_the_night(ledger, wait_hours=0.05, sleep=lambda s: None) == "2027-01-14"
    assert "has not ended after" in said[-1]


def _load_hbp():
    import importlib.machinery
    import importlib.util
    import sys

    loader = importlib.machinery.SourceFileLoader("hbp_data_kept", str(REPO / "hbp"))
    spec = importlib.util.spec_from_loader("hbp_data_kept", loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules["hbp_data_kept"] = module
    loader.exec_module(module)
    return module


def _hbp_run(hbp, tmp_path, monkeypatch, *argv):
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    code = hbp.main(list(argv))
    return code, [command for docker in ran for command in docker.ran]


def test_hbp_schedules_the_nightly_backup_on_the_home_network_only(tmp_path, monkeypatch, capsys):
    """./hbp backup --schedule nightly --to USER@HOST:PATH: a machine of the house only, never an
    address on the internet; its clock, its network and the door's relay to that machine's ssh
    come with it; --off takes them away, and the nights already there stay."""
    hbp = _load_hbp()
    _hbp_run(hbp, tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
             "--owner-uid", "1000:1000", "--world", "worldpc")
    with pytest.raises(SystemExit, match="never over the internet"):
        _hbp_run(hbp, tmp_path, monkeypatch, "backup", "--schedule", "nightly", "--to", "me@93.184.216.34:/backups")
    _hbp_run(hbp, tmp_path, monkeypatch, "backup", "--schedule", "nightly", "--to", "me@192.168.1.20:/backups/hbp")
    home = tmp_path / "hbp"
    cfg = hbp.load(home)
    assert cfg["backup"]["to"] == "me@192.168.1.20:/backups/hbp" and cfg["backup"]["keep"] == 30
    assert "backup" in hbp.role_profiles(cfg) and "backup" in cfg["nets"]
    env = (home / "compose.env").read_text()
    assert "HBP_BACKUP_TO=me@192.168.1.20:/backups/hbp" in env and f"HBP_BACKUP_VIA=backup-host:{hbp.BACKUP_RELAY}" in env
    door = (home / "door.conf").read_text()
    gateway = hbp.net_hosts(cfg["nets"]["backup"])[0]
    assert f"listen {gateway}:{hbp.BACKUP_RELAY}; allow {cfg['nets']['backup']}; deny all;" in door
    assert "proxy_pass 192.168.1.20:22;" in door
    out = capsys.readouterr().out
    assert "restrict" in out and "authorized_keys" in out and "the last 30 nights" in out
    lines, warn = hbp.data_lines(cfg, home, hbp.Docker(dry=True))
    assert warn and lines[0] == "nightly backup: last good backup: none yet. WARNING: no good backup yet"
    _hbp_run(hbp, tmp_path, monkeypatch, "backup", "--off")
    cfg = hbp.load(home)
    assert not cfg["backup"]["to"] and "backup" not in hbp.role_profiles(cfg)
    assert "proxy_pass 192.168.1.20:22" not in (home / "door.conf").read_text()
    lines, warn = hbp.data_lines(cfg, home, hbp.Docker(dry=True))
    assert not warn and "none set" in lines[0], "said, and noted by check, not a fault"
    report = hbp.Report()
    hbp.check_kept(cfg, home, hbp.Docker(dry=True), report)
    assert report.rows == [("nightly backup", "note", lines[0][len("nightly backup: "):])]


def test_hbp_restores_a_chosen_night_settings_first_on_a_new_machine(tmp_path, monkeypatch, standins, capsys):
    """./hbp restore --from USER@HOST:PATH --night DATE: that night (not the newest), its
    settings first where there are none (a new disk), then each volume filled from it as root,
    owners kept (fake-super), the volume emptied first; refused where a life lives, unless --force."""
    import datetime as dt
    import shlex
    import subprocess

    hbp = _load_hbp()
    _hbp_run(hbp, tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
             "--owner-uid", "1000:1000", "--world", "worldpc")
    sources = _sources(tmp_path / "sources")
    (sources / "settings" / "hbp.json").write_text((tmp_path / "hbp" / "hbp.json").read_text())
    model = sources / "life-home" / "human-brain-project" / "checkpoints" / "life.pt"
    states = {}
    for n in range(3):
        model.write_bytes(f"brain of night {n}".encode())
        now = dt.datetime(2027, 1, 5 + n, 5, 20).timestamp()
        os.utime(model, (now - 1200, now - 1200))          # saved at the night's end
        assert _job(tmp_path, lambda now=now: now).run()["ok"]
        states[dt.date(2027, 1, 4 + n).isoformat()] = model.read_bytes()
    import shutil

    shutil.rmtree(tmp_path / "hbp")                        # the Spark's disk was lost
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, docker: [])
    source = f"me@nas.lan:{tmp_path / 'nas' / 'hbp'}"
    with pytest.raises(SystemExit, match="No night 2027-02-01"):
        _hbp_run(hbp, tmp_path, monkeypatch, "restore", "--from", source, "--night", "2027-02-01")
    # A night holds no key nor token: the settings come back, and the volumes wait for this
    # machine's own backup key (./hbp backup --schedule makes it).
    with pytest.raises(SystemExit, match="through this machine's own backup key, which no backup holds"):
        _hbp_run(hbp, tmp_path, monkeypatch, "restore", "--from", source, "--night", "2027-01-05")
    out = capsys.readouterr().out
    assert hbp.load(tmp_path / "hbp")["owner"]["name"] == "Kari"
    assert "Your settings are back" in out and "without the keys and tokens" in out and "pair the rest again" in out
    (tmp_path / "hbp" / hbp.BACKUP_STATE).mkdir(parents=True, exist_ok=True)
    (tmp_path / "hbp" / hbp.BACKUP_STATE / "key").write_text("this machine's backup key")
    code, ran = _hbp_run(hbp, tmp_path, monkeypatch, "restore", "--from", source, "--night", "2027-01-05")
    assert code == 0
    out = capsys.readouterr().out
    assert "Restored the night 2027-01-05" in out and "no key nor token" in out and "./hbp up makes" in out
    assert "tokens are back" not in out
    fills = [c for c in ran if c[:3] == ["docker", "run", "--rm"] and "--network" in c and "host" in c]
    assert [c[c.index("-v") + 1].split(":")[0] for c in fills] == ["hbp_life-home", "hbp_record", "hbp_record-home"]
    script = fills[0][-1]
    # The volume emptied by rsync's --delete, but for the keys a night never holds (the devices' registry): those
    # stay as they are here, so no device is paired again.
    assert "--exclude=/.brain/" in script and "find /v" not in script and "--fake-super" in script
    # What the container would run, here: the night of the 5th's brain comes back, not the newest.
    restored = tmp_path / "restored"
    (restored / ".brain").mkdir(parents=True)
    (restored / ".brain" / "devices.json").write_text('{"devices": "kept here"}')
    (restored / "lived-since.txt").write_text("gone with the restore")
    fetch = script.split("; ", 1)[1].replace(" /v/", f" {restored}/")
    assert subprocess.run(["sh", "-c", fetch]).returncode == 0
    assert (restored / "human-brain-project" / "checkpoints" / "life.pt").read_bytes() == states["2027-01-05"]
    assert (restored / ".brain" / "devices.json").read_text() == '{"devices": "kept here"}'
    assert not (restored / "lived-since.txt").exists()
    assert shlex.quote(f"me@nas.lan:{tmp_path / 'nas' / 'hbp'}/2027-01-05/life-home/") in script


def test_a_withdrawal_takes_what_it_saw_while_they_were_there_out_of_the_frames(tmp_path, monkeypatch):
    """The day's frames are kept for good now, and they hold everyone it saw. A person who
    withdraws is cut from the frames lived while they were there (the lifelog says when), the
    rest of the segment encoded again and checked; nothing else leaves the archive."""
    from brain.embodiment import day_frames
    from brain.memory.lifelog import LifeLog
    from brain.research import governance

    archive = tmp_path / "archive"
    monkeypatch.setenv(day_frames.ARCHIVE_ENV, str(archive))
    spill = tmp_path / "spill" / "kit-ab12"
    spill.mkdir(parents=True)
    base = 1_800_000_000.0
    for n in range(4):                                     # four stretches, an hour apart
        day_frames.write_stretch(spill, f"0-{n}", n, np.full((5, 3, 8, 8), 40 * n, np.uint8), lead=0,
                                 day="2027-01-05", t1=base + 3600 * n)
        day_frames.release(spill, f"0-{n}")
    assert day_frames.archive(spill, archive)["archived"] == 4
    memory = tmp_path / "checkpoints" / "memory"
    log = LifeLog(memory / "lifelog")
    log.append({"t": base + 3600 - 0.5, "k": "heard", "who": "p7", "text": "hello"})   # their visit
    log.append({"t": base + 3 * 3600 - 0.5, "k": "heard", "who": "p2", "text": "hi"})   # someone else's
    log.close()
    stores = governance.Stores(record=None, checkpoint=tmp_path / "checkpoints" / "life.pt", household=None,
                               journal=None)

    class Person:
        pids = ("p7",)

    spans = governance._presence(stores, Person())
    assert len(spans) == 1 and spans[0][0] <= base + 3600 - 0.5 <= spans[0][1]
    assert governance._day_frames(spans, dry_run=True) == {"stretches": 1, "frames": 5, "segments": 1}
    assert governance._day_frames(spans, dry_run=False)["stretches"] == 1
    (day,) = day_frames.days(archive)
    held = sorted(s["index"] for e in day.entries() for s in e["stretches"])
    assert held == [0, 2, 3] and day.check() == []
    frames = list(day_frames.decode(day.folder / day.entries()[0]["segment"]))
    assert len(frames) == 15 and abs(int(frames[5].mean()) - 80) <= 4, "the others' frames, as they were (lossy, close)"


def test_the_nightly_backup_never_holds_the_houses_keys_and_tokens_but_keeps_the_trips_folder(tmp_path, standins):
    """A night's backup sits on another machine for a month: the keys and tokens that open the
    house's doors are never copied there (each is made or paired again after a restore). The
    rest of the settings goes, the trip's folder with it (the copy kept from before a return, the
    voices and faces held back at home): it stays home, and so is backed up."""
    import datetime as dt

    sources = _sources(tmp_path / "sources")
    secrets = ["settings/backup/key", "settings/agent/key", "settings/page-token", "settings/world-being-token",
               "settings/console-token", "settings/owner.token", "settings/gateway.key", "settings/code-writer.key",
               "settings/devices.json", "life-home/.config/hbp/world-being-token", "life-home/.brain/devices.json",
               "life-home/human-brain-project/research/.token", "life-home/human-brain-project/research/.page-token",
               "record/.token", "record/.page-token", "record/join/R01.token", "record-home/.ssh/hbp-anchor",
               "web-config/gateway.key"]
    kept = ["settings/backup/key.pub", "settings/hbp.json", "settings/trip/before/trip.json",
            "settings/trip/held/held.json", "record-home/.ssh/hbp-anchor.pub", "life-home/human-brain-project/research/notes.md"]
    for rel in secrets + kept:
        (sources / rel).parent.mkdir(parents=True, exist_ok=True)
        (sources / rel).write_text("secret" if rel in secrets else "kept")
    outcome = _job(tmp_path, lambda: dt.datetime(2027, 1, 5, 5, 20).timestamp(), full=True).run()
    assert outcome["ok"], outcome.get("problem")
    night = tmp_path / "nas" / "hbp" / outcome["name"]
    assert [rel for rel in secrets if (night / rel).exists()] == [], "no key nor token on the backup"
    assert all((night / rel).read_text() == "kept" for rel in kept)


def test_a_mode_changed_while_it_was_copied_is_said_as_such_not_as_a_broken_file(tmp_path, standins, monkeypatch):
    """A file whose bytes reached the backup whole but whose mode changed as it was copied (the life
    made it its own alone, say) differs from the source only in an attribute: rsync's check says
    so (``.f...p``). It failed the night as "not what was sent"; it is set again, and said."""
    import datetime as dt

    from brain import backup

    _sources(tmp_path / "sources")
    monkeypatch.setenv("FAKE_CHMOD", "rows.jsonl")
    outcome = _job(tmp_path, lambda: dt.datetime(2027, 1, 5, 5, 20).timestamp(), full=True).run()
    assert outcome["ok"], outcome.get("problem")
    assert outcome["checks"]["attributes set again (the same bytes)"] == 1
    assert "attributes still differ" not in outcome["checks"]
    assert backup._itemized(".f...p..... a/b\n>f.st...... a/c\n.f..t...... a/d\n") == [
        ("a/b", True), ("a/c", False), ("a/d", True)]


def test_the_backups_kept_are_counted_as_nights_not_as_runs(tmp_path, standins):
    """``keep`` is how many nights the backup machine holds. A second backup of a night (./hbp
    backup --now, a night tried again: ``YYYY-MM-DD.1``) was counted as a night more, so a few of
    them pushed whole nights out early; they now go with their night."""
    import datetime as dt

    nas = tmp_path / "nas" / "hbp"
    runs = ["2027-01-01", "2027-01-02", "2027-01-03", "2027-01-03.1", "2027-01-03.2", "2027-01-04"]
    for name in runs:
        (nas / name).mkdir(parents=True)
    job = _job(tmp_path, lambda: dt.datetime(2027, 1, 5, 5, 20).timestamp(), keep=3)
    assert job.prune(runs, "2027-01-04") == ["2027-01-01"]
    assert sorted(p.name for p in nas.iterdir()) == runs[1:], "three nights, every backup of each"

