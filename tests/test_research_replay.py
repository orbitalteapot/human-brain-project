"""Session replay: world snapshots beside the research record, checked against its chain.

A scripted research session in the reference world: a researcher (Anna) walks up to the
being, greets it, it answers, she marks a moment, a lamp is switched on and a door
opened, all while the world writes snapshots and the life's record writes what the being
heard, said and felt. Then: the snapshot files are small, every record row's tick has a
frame at the same tick and moment, the ``replay`` rows' hashes match the files, tampering
with a file (or a row) is found, a person who withdraws leaves the files, and the
browser replay is self-contained and renders in headless Chromium. One test runs the
realistic world under Godot headless with ``--snapshots`` and plays them back with
``--replay`` (skipped without a Godot 4.3+ binary, ``GODOT_BIN``).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from brain.research import record as rec
from brain.research import replay as rp
from world import snapshots as sn
from world.api import Action
from world.world import World

ROOT = Path(__file__).resolve().parents[1]
START = 1799150400.0                      # 2027-01-05 12:00 UTC
#: Where the rendered replay's picture is kept to be looked at; the test's own folder otherwise.
SHOTS = os.environ.get("REPLAY_SHOTS")


class Clock:
    def __init__(self, t: float):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t


def scripted_session(root: Path, seconds: float = 90.0, people: bool = True, seed: int = 4):
    """A research session in the reference world, recorded as a life records it (the
    rows a life's capture writes are written here by the script). Returns what the
    checks need."""
    clock = Clock(START)
    world = World(seed=seed, clock="sim", start="10:00", people=people)
    record = rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test", "dirty": False})
    snaps = sn.SnapshotWriter(root / rp.FOLDER, mode="session", clock=clock, fsync=False).attach(world)
    rp.attach(record, snaps)
    world.join("Lumen")
    world.join("Anna", kind="visitor")
    world.place_agent("Lumen", 2.5, 2.0, 0.0)              # the living room
    world.place_agent("Anna", 6.0, 1.0, math.pi)          # the hall, facing west
    world.observe("Lumen")
    for _ in range(25):                                   # before the session: not recorded
        clock.t += 0.2
        world.step()
    sid = record.begin("Replay check", protocol="replay-v1", participants=[{"name": "Anna", "role": "researcher"}],
                       who="Anna")
    script = {10: ("Anna", "Hello there, I'm Anna."), 40: ("Lumen", "hello Anna"),
              120: ("Anna", "Can you see the lamp?"), 150: ("Lumen", "lamp")}
    marks = {60: ("greeted", "it answered her"), 200: ("lamp on", "")}
    ticks = int(round(seconds / 0.2))
    rows = []
    for k in range(ticks):
        anna = world.agent("Anna")
        lumen = world.agent("Lumen")
        dx, dy = lumen.x - anna.x, lumen.y - anna.y
        far = math.hypot(dx, dy) > 1.4
        turn = math.atan2(math.sin(math.atan2(dy, dx) - anna.heading), math.cos(math.atan2(dy, dx) - anna.heading))
        world.set_action("Anna", Action(forward=1.0 if far else 0.0, turn=max(-1.0, min(1.0, turn * 2))))
        say = script.get(k)
        if k == 200:
            world.things["lamp"].lit = True
        if k == 230:
            world.doors[next(iter(world.doors))].open = True
        lumen_action = Action(turn=0.3 if 60 < k < 90 else 0.0, look=(0.02, 0.0) if k < 30 else (0.0, 0.0))
        if say and say[0] == "Lumen":
            lumen_action.say = say[1]
        elif say:
            world.set_action("Anna", Action(say=say[1]))
        world.set_action("Lumen", lumen_action)
        clock.t += 0.2
        world.step()
        obs = world.observe("Lumen")
        for heard in obs.heard:
            if heard.own:
                continue
            rows.append(record.event("heard", {"text": heard.text, "speaker": heard.speaker, "media": False,
                                               "distance": round(heard.distance, 2), "loudness": round(heard.loudness, 3)},
                                     who=heard.speaker, tick=world.tick))
        if say and say[0] == "Lumen":
            rows.append(record.event("said", {"text": say[1], "to": "Anna", "kind": "reply"}, who="entity",
                                     tick=world.tick))
        if k in marks:
            rows.append(record.mark(marks[k][0], marks[k][1], who="Anna"))
        if k % 5 == 0:
            rows.append(record.event("state", {
                "valence": round(0.1 + 0.3 * math.sin(k / 40), 4), "arousal": round(0.3 + 0.1 * math.cos(k / 25), 4),
                "confidence": 0.6, "disturbance": 0.1, "needs": {"energy": 0.8, "rest": 0.9},
                "place": world.place.zone_at(lumen.x, lumen.y), "posture": lumen.posture, "holding": None},
                who="entity", tick=world.tick))
    record.end(sid, reason="done", who="Anna")
    for _ in range(25):                                   # after it: not recorded either
        clock.t += 0.2
        world.step()
    snaps.close()
    record.close()
    (root / "participants.json").write_text(json.dumps({"version": 1, "people": {
        "Anna": {"pseudonym": "R01", "role": "researcher", "consent": {"date": "2027-01-04", "text_version": "1",
                                                                       "recorded": ["words", "movement"]},
                 "withdrawn": None}}}))
    return {"root": root, "sid": sid, "rows": rows, "world": world, "ticks": ticks, "seconds": seconds}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    return scripted_session(tmp_path_factory.mktemp("replay") / "research")


def _copy(session, tmp_path) -> Path:
    root = tmp_path / "research"
    shutil.copytree(session["root"], root)
    return root


# ------------------------------------------------------------------ the snapshots
def test_snapshots_cover_the_session_and_only_it(session):
    root, sid = session["root"], session["sid"]
    replays = rp.replay_rows(root, sid)
    assert len(replays) == 1 and replays[0]["data"]["sessions"] == [sid]
    assert replays[0]["session"] == sid                   # written while the session was open
    data = replays[0]["data"]
    assert data["frames"] == session["ticks"] and data["format"] == sn.FORMAT and data["world"] == "reference"
    segment = sn.read(root / data["path"])
    assert segment.complete and segment.head["sessions"] == [sid]
    assert len(segment.states) == session["ticks"] and segment.keyframes[0] == 0
    info = rec.session_info(root, sid)
    assert info["started"] <= segment.times[0] and segment.times[-1] <= info["ended"]
    bodies = {b["name"]: b for b in segment.states[-1]["bodies"].values()}
    assert {"Lumen", "Anna"} <= set(bodies) and bodies["Lumen"]["kind"] == "being"
    plan = segment.plan
    assert plan["walls"] and plan["doors"] and plan["furniture"] and plan["zones"]


def test_snapshots_are_small(session):
    """A few MB per hour: measured on the scripted session, and on a busy household hour."""
    data = rp.replay_rows(session["root"], session["sid"])[0]["data"]
    per_hour = data["bytes"] * 3600.0 / session["seconds"]
    assert per_hour < 5e6, per_hour
    lines = list(sn.lines(session["root"] / data["path"]))
    deltas = [len(json.dumps(line)) for line in lines if line["k"] == "d"]
    assert sum(deltas) / len(deltas) < 400                # uncompressed, before gzip


def test_an_hour_of_the_household_is_a_few_megabytes(tmp_path):
    """Ten minutes of a busy morning (everyone up and about), extrapolated to an hour."""
    clock = Clock(START)
    world = World(seed=1, clock="sim", start="07:00")
    world.join("Lumen")
    snaps = sn.SnapshotWriter(tmp_path, clock=clock, fsync=False).attach(world)
    for k in range(3000):
        world.set_action("Lumen", Action(forward=0.6 if (k // 50) % 2 else 0.0, turn=0.4 if (k // 25) % 3 == 0 else 0.0))
        clock.t += 0.2
        world.step()
    sealed = snaps.close()
    per_hour = sum(s["bytes"] for s in sealed) * 6
    assert sum(s["frames"] for s in sealed) == 3000
    assert per_hour < 5e6, per_hour


def test_rate_is_configurable_and_deltas_rebuild_the_state(tmp_path):
    clock = Clock(START)
    world = World(seed=2, clock="sim", start="12:00")
    world.join("Lumen")
    snaps = sn.SnapshotWriter(tmp_path, rate=1.0, keyframe_every=10.0, clock=clock, fsync=False).attach(world)
    for _ in range(200):                                  # 40 s of world time at 1 frame per second
        world.set_action("Lumen", Action(forward=1.0, turn=0.2))
        clock.t += 0.2
        world.step()
    snaps.close()
    segment = sn.read(sn.segment_files(tmp_path)[0])
    assert len(segment.states) == 40 and all(b - a == 5 for a, b in zip(segment.ticks, segment.ticks[1:]))
    assert len(segment.keyframes) == 4                    # one every 10 s
    final = sn.state_of(world)
    rebuilt = segment.states[-1]
    assert rebuilt["bodies"] == final["bodies"] and rebuilt["things"] == final["things"]


def test_frames_align_with_the_record(session):
    """Every row with a tick has a frame of that tick at the same moment, and the frame
    agrees with the row: where it was, who was speaking."""
    root = session["root"]
    data = rp.replay_rows(root, session["sid"])[0]["data"]
    segment = sn.read(root / data["path"])
    by_tick = {n: (t, s) for n, t, s in zip(segment.ticks, segment.times, segment.states)}
    checked = 0
    for row in session["rows"]:
        if row["tick"] is None:
            continue
        t, state = by_tick[row["tick"]]
        assert abs(t - row["t"]) < 1e-3
        bodies = {b["name"]: b for b in state["bodies"].values()}
        if row["kind"] == "state":
            assert bodies["Lumen"]["zone"] == row["data"]["place"]
        if row["kind"] == "heard" and row["data"]["speaker"] == "Anna":
            assert bodies["Anna"]["say"] is True
        if row["kind"] == "said":
            assert bodies["Lumen"]["say"] is True
        checked += 1
    assert checked > 50
    lamp_on = [n for n, (_, s) in sorted(by_tick.items()) if s["lights"]["lamp"]["on"]]
    assert lamp_on and lamp_on[0] == segment.ticks[200]


# ------------------------------------------------------------------ checked against the chain
def test_the_replay_row_matches_the_file(session):
    checked = rp.verify(session["root"], session["sid"])
    assert checked.ok, checked.describe()
    data = checked.files[0].row["data"]
    assert sn.sha256_file(checked.files[0].path) == data["hash"]
    entry = sn.read_index(session["root"] / rp.FOLDER)[0]
    assert entry["sha256"] == data["hash"] and entry["file"] == data["file"]


def test_tampering_with_a_file_is_found(session, tmp_path):
    root = _copy(session, tmp_path)
    path = rp.verify(root, session["sid"]).files[0].path
    lines = list(sn.lines(path))
    for line in lines:                                    # move the researcher a metre, everywhere
        for body in ((line.get("s") or {}).get("bodies") or {}).values():
            if body and body.get("name") == "Anna" and "x" in body:
                body["x"] += 100
    path.write_bytes(__import__("gzip").compress(("\n".join(json.dumps(row) for row in lines) + "\n").encode()))
    checked = rp.verify(root, session["sid"])
    assert not checked.ok and "do not match the chain" in checked.files[0].problem
    assert rp.main([session["sid"], "--root", str(root), "--verify"]) == 1


def test_tampering_with_the_row_breaks_the_chain(session, tmp_path):
    root = _copy(session, tmp_path)
    day = rec.day_files(root)[0]
    text = day.read_text()
    original = rp.replay_rows(root, session["sid"])[0]["data"]["hash"]
    fake = sn.sha256_file(rp.verify(root, session["sid"]).files[0].path)[::-1]
    day.write_text(text.replace(original, fake))
    checked = rp.verify(root, session["sid"])
    assert not checked.chain.ok and not checked.ok


def test_a_withdrawn_person_leaves_the_snapshots(session, tmp_path):
    root = _copy(session, tmp_path)
    before = rp.replay_rows(root, session["sid"])[0]["data"]["hash"]
    clock = Clock(START + 86_400)
    with rec.ResearchRecord(root, clock=clock, provenance_of={}) as record:
        counts = rp.forget(root, ["Anna"], record=record)
    assert counts == {"files": 1, "bodies": 1}
    checked = rp.verify(root, session["sid"])
    assert checked.ok, checked.describe()                 # the new row supersedes the old
    row = checked.files[0].row
    assert row["data"]["supersedes"] == before and row["data"]["reason"] == "forget"
    for line in sn.lines(checked.files[0].path):
        assert "Anna" not in json.dumps(line)
    assert rec.verify(root).ok


def test_a_withdrawn_person_leaves_the_snapshots_in_any_spelling(session, tmp_path):
    """Their body is found by its name in every spelling (``world.join_tokens.fold_name``):
    registered as "Ánna", the world's "Anna" is theirs."""
    root = _copy(session, tmp_path)
    with rec.ResearchRecord(root, clock=Clock(START + 86_400), provenance_of={}) as record:
        counts = rp.forget(root, ["ÁNNA"], record=record)
    assert counts == {"files": 1, "bodies": 1}
    for line in sn.lines(rp.verify(root, session["sid"]).files[0].path):
        assert "Anna" not in json.dumps(line)


def test_withdrawing_forgets_them_in_the_snapshots_too(session, tmp_path):
    """The governance path (``participants withdraw``): the snapshot files are part of it."""
    from brain.research import governance as gov

    root = _copy(session, tmp_path)
    stores = gov.Stores(record=root, checkpoint=None, household=None, journal=None)
    dry = gov.forget_person("Anna", stores, dry_run=True, log=lambda *_: None)
    assert dry.stores["world_snapshots"] == {"files": 1, "bodies": 1}
    report = gov.forget_person("Anna", stores, log=lambda *_: None)
    assert report.stores["world_snapshots"] == {"files": 1, "bodies": 1}
    checked = rp.verify(root, session["sid"])
    assert checked.ok, checked.describe()
    assert "Anna" not in json.dumps(list(sn.lines(checked.files[0].path)))
    forget_rows = list(rec.rows(root, kinds=["forget"]))
    assert forget_rows and forget_rows[-1]["data"]["stores"]["world_snapshots"]["files"] == 1


def test_wire_finds_the_worlds_writer(tmp_path):
    clock = Clock(START)
    world = World(seed=0, clock="sim", people=False)
    world.join("Lumen")
    with rec.ResearchRecord(tmp_path / "research", clock=clock, provenance_of={}) as record:
        writer = rp.wire(record, world)
        assert isinstance(writer, sn.SnapshotWriter) and world.snapshots is writer and writer.mode == "session"
        assert writer.directory == tmp_path / "research" / rp.FOLDER
        world.step(10)
        assert not writer.sealed and writer.status()["frames"] == 0          # no session: nothing recorded
        sid = record.begin("wired", participants=[])
        world.step(10)
        record.end(sid)

        class Remote:                                                       # a world over a socket
            def _call(self, kind, **payload):
                return {"type": kind, **payload}
        assert isinstance(rp.wire(record, Remote()), rp.RemoteSnapshots)
        assert rp.wire(record, object()) is None
    assert [row["data"]["frames"] for row in rp.replay_rows(tmp_path / "research", sid)] == [10]
    assert rp.verify(tmp_path / "research", sid).ok


# ------------------------------------------------------------------ the browser replay
def _node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    for root in filter(None, [os.environ.get("NODE_PATH", ""), "/opt/node22/lib/node_modules",
                              "/usr/lib/node_modules", "/usr/local/lib/node_modules"]):
        if (Path(root) / "playwright").exists():
            return root
    pytest.skip("playwright for node is not installed")


def test_the_browser_replay_is_self_contained_and_pseudonymised(session, tmp_path):
    out = rp.write_browser_replay(session["root"], session["sid"], tmp_path / "replay.html")
    html = out.read_text()
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, re.IGNORECASE)
    assert "<link" not in html and "<script src" not in html and "@import" not in html
    assert "Anna" not in html and "R01" in html          # pseudonymised by default
    assert "matches the chain" in html
    model = json.loads(re.search(r'<script type="application/json" id="replay-data">(.*?)</script>', html, re.S)
                       .group(1))
    assert len(model["t"]) == session["ticks"] and model["markers"][0]["label"] == "greeted"
    assert any(w["kind"] == "said" and w["text"] == "hello R01" for w in model["words"])
    identified = rp.write_browser_replay(session["root"], session["sid"], tmp_path / "id.html", identified=True)
    assert "Anna" in identified.read_text()


def test_the_browser_replay_renders(session, tmp_path):
    root = _node()
    out = rp.write_browser_replay(session["root"], session["sid"], tmp_path / "replay.html")
    shots = Path(SHOTS) if SHOTS else tmp_path
    shots.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["node", str(ROOT / "tests" / "replay_shot.js"), str(out), str(shots / "browser-replay.png")],
                            capture_output=True, text=True, timeout=180, env=dict(os.environ, NODE_PATH=root))
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert not report["errors"], report["errors"]
    assert not report["requests"], report["requests"]
    assert report["bodies"] >= 2 and report["moved"], report
    assert report["subtitle"] and "R01" in report["subtitle"], report
    assert report["timeAfterSeek"] > 30 and report["stepped"] > 0, report


def test_the_session_report_links_its_replay(session, tmp_path):
    from brain.research import report as rpt

    out = tmp_path / "session.html"
    rpt.main([session["sid"], "--root", str(session["root"]), "--out", str(out), "--replay"])
    html = out.read_text()
    replay = tmp_path / "session.replay.html"
    assert replay.exists() and 'href="session.replay.html"' in html


def test_a_bundle_for_the_3d_replay(session, tmp_path):
    out = rp.bundle(session["root"], session["sid"], tmp_path / "bundle")
    timeline = json.loads((out / "timeline.json").read_text())
    assert timeline["verified"] and timeline["session"] == session["sid"]
    assert any(w["who"] == "R01" for w in timeline["words"])
    files = sn.segment_files(out)
    assert len(files) == 1 and "Anna" not in json.dumps(list(sn.lines(files[0])))


# ------------------------------------------------------------------ Godot
def _godot():
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from test_research_visit import GODOT, Godot, _free_port
    finally:
        sys.path.remove(str(ROOT / "tests"))
    return GODOT, Godot, _free_port


def test_godot_writes_snapshots_and_replays_them(tmp_path):
    godot, Godot, free_port = _godot()
    if godot is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    folder = tmp_path / "snapshots"
    port = free_port()
    server = Godot(["--server", "--clock", "sim", "--start", "09:00", "--port", str(port), "--placeholders",
                    "--quality", "low", "--no-view", "--speed", "4", "--snapshots", str(folder),
                    "--admin-token", "t0k3n", "--quit-after", "40",
                    # this world's own join files, not the checkout's (world/join_tokens.py)
                    "--being-token-file", str(tmp_path / "being-token"),
                    "--visitors-file", str(tmp_path / "visitors.json")], tmp_path / "server.log")
    try:
        from world.realistic_client import RealisticWorld

        server.wait_for(lambda: "ready" in server.output(), 120, "the world")
        world = RealisticWorld(f"ws://127.0.0.1:{port}/ws", timeout=30)
        world.admin_token = "t0k3n"
        remote = rp.RemoteSnapshots(world)
        assert remote.status()["recording"] is True           # --snapshots: always
        assert remote.begin_session("s-20270105-120000-abcd")["recording"] is True
        time.sleep(4.0)                                        # 4 s at speed 4: about 80 ticks
        sealed = remote.end_session("s-20270105-120000-abcd")
        world.close()
    finally:
        server.close()
    assert len(sealed) == 1 and sealed[0]["sessions"] == ["s-20270105-120000-abcd"]
    path = folder / sealed[0]["file"]
    assert sn.sha256_file(path) == sealed[0]["sha256"]
    segment = sn.read(path)
    assert segment.complete and segment.head["world"] == "realistic" and len(segment.states) >= 30
    assert segment.ticks == sorted(segment.ticks) and segment.plan["walls"] and segment.plan["doors"]
    names = {b["name"] for b in segment.states[-1]["bodies"].values()}
    assert {"Marit", "Tobias"} & names                         # the household
    assert all(len(json.dumps(s)) > 200 for s in segment.states[:1])
    # the 3D replay: rebuild the house and play the frames for a few seconds
    replay = Godot(["--replay", str(folder), "--placeholders", "--quality", "low", "--speed", "4",
                    "--quit-after", "12", "--replay-log"], tmp_path / "replay.log")
    try:
        replay.wait_for(lambda: "replay: done" in replay.output() or replay.process.poll() is not None, 90, "the replay")
    finally:
        out = replay.output()
        replay.close()
    assert "replay: loaded" in out, out[-3000:]
    frames = [int(m) for m in re.findall(r"replay: frame (\d+)", out)]
    assert frames and max(frames) >= 20, out[-3000:]
    assert "SCRIPT ERROR" not in out and "Parse Error" not in out, out[-3000:]


def test_godot_replays_a_bundle_with_its_words(session, tmp_path):
    """The reference world's session, bundled, played by the realistic world: one format,
    with the words and markers from the record on its timeline."""
    godot, Godot, _ = _godot()
    if godot is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    folder = rp.bundle(session["root"], session["sid"], tmp_path / "bundle")
    replay = Godot(["--replay", str(folder), "--placeholders", "--quality", "low", "--speed", "16", "--from", "5",
                    "--quit-after", "30", "--replay-log"], tmp_path / "replay.log")
    try:
        replay.wait_for(lambda: "replay: done" in replay.output() or replay.process.poll() is not None, 90, "the replay")
    finally:
        out = replay.output()
        replay.close()
    found = re.search(r"replay: loaded (\d+) frames from 1 files .*; (\d+) words, (\d+) markers", out)
    assert found, out[-3000:]
    assert int(found.group(1)) == session["ticks"] and int(found.group(2)) >= 3 and int(found.group(3)) == 2
    assert "replay: done" in out and "SCRIPT ERROR" not in out, out[-3000:]
