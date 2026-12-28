"""Parts moved between the house's machines, and nothing lost: the machine agent and the moves.

The agent (brain/console/agent.py) applies its machine's part of the placement plan and nothing
else: an assignment a card cannot run, or one that would bring the life or the world without
their data, is refused whole; a frame of any other kind is refused and the link closed; it talks
to the console's manager over the device link's TLS with a pre-shared key of its own. A part that
keeps nothing of a life moves by a stop and a start (the plan changes, each machine applies its
part). A part that does (the life, the world) moves with everything (brain/console/move.py),
here between two stand-in machines (as tests/test_trip.py stands in for the rented one): the
record's chain continues on the new machine, nothing is missing, the checkpoint loads, and any
failure leaves it running where it was with its volumes untouched.
"""

from __future__ import annotations

import json
import os
import shutil
import ssl
import stat
import threading
import time
from pathlib import Path

import pytest

from brain.console import agent as AG
from brain.console import move as MV
from brain import placement as P
from brain.console.demo import owner_set
from brain.trip import CHECKPOINT, CLONE, chain_continues, record_head

ME = os.getuid()


def _machines():
    data = owner_set(time.time())
    return {m["name"]: m for m in data["fit"]["machines"]}, data["status"]["plan"]


class Here(AG.Here):
    """This machine, but ./hbp up and ./hbp fetch --missing only counted (``fetched``: its exit status)."""

    def __init__(self, home: Path, roles, fetched: int = 0):
        super().__init__(home, Path("/nonexistent/hbp"))
        self._roles, self.ups, self.fetches, self.fetched = list(roles), 0, 0, fetched
        self.order = []
        (home / "hbp.json").write_text(json.dumps({"roles": self._roles, "gpu": {"hosts": "features"}}))

    def roles(self):
        return list(self._roles)

    def up(self):
        self.ups += 1
        self.order.append("up")
        return 0, ["up"]

    def fetch(self):
        self.fetches += 1
        self.order.append("fetch")
        return self.fetched, ["fetch"]


# ------------------------------------------------------------------ the agent
def test_the_agent_applies_its_part_and_refuses_one_its_cards_cannot_run(tmp_path):
    machines, plan = _machines()
    laptop = Here(tmp_path / "laptop", ["gpu"]) if (tmp_path / "laptop").mkdir() is None else None
    moved = P.assign(plan, "asr", machines["laptop"], None)
    out = AG.apply(P.assignment(moved, "laptop"), moved, machines["laptop"], laptop)
    assert out["ok"] and laptop.ups == 1 and out["changed"] == ["gpu.hosts: the plan"]   # ./hbp reads its parts from it
    assert P.load(laptop.home)["roles"]["asr"] == {"machine": "laptop", "card": "cpu"}
    teacher = P.assign(plan, "teacher", machines["laptop"], 0)
    out = AG.apply(P.assignment(teacher, "laptop"), teacher, machines["laptop"], laptop)
    assert out["ok"] and out["changed"] == [] and laptop.ups == 2
    hbp_json = json.loads((laptop.home / "hbp.json").read_text())
    assert hbp_json["gpu"]["hosts"] == "" and stat.S_IMODE((laptop.home / "hbp.json").stat().st_mode) == 0o600
    assert P.load(laptop.home)["roles"]["teacher"] == {"machine": "laptop", "card": "0", "image": "gpu"}
    # A card that cannot run it: the whole assignment refused, nothing changed, ./hbp up not run.
    xeon = Here(tmp_path / "xeon", ["gpu", "world"]) if (tmp_path / "xeon").mkdir() is None else None
    wrong = {"machine": "xeon", "roles": {"teacher": {"card": "0"}, "world": {"card": "1"}}, "shard": False}
    out = AG.apply(wrong, plan, machines["xeon"], xeon)
    assert not out["ok"] and "Turing" in out["problems"][0] and xeon.ups == 0 and not (xeon.home / P.FILE).exists()
    # The life and the world arrive only by a move, with their data.
    out = AG.apply({"machine": "laptop", "roles": {"brain": {"card": "0", "mode": "offload"}}}, plan, machines["laptop"], laptop)
    assert not out["ok"] and "only by a move" in out["problems"][0]
    out = AG.apply({"machine": "laptop", "roles": {"world": {"card": "0"}}}, plan, machines["laptop"], laptop)
    assert "an index or cpu" in AG.apply({"machine": "laptop", "roles": {"senses": {"card": 0}}}, plan,
                                         machines["laptop"], laptop)["problems"][0]
    assert not out["ok"] and "./hbp move world" in out["problems"][0]
    assert AG.apply({"machine": "xeon", "roles": {}}, plan, machines["laptop"], laptop)["problems"] == \
        ["this is not laptop's assignment"]
    log = [json.loads(line) for line in (laptop.home / "agent" / "applied.jsonl").read_text().splitlines()]
    assert [entry["step"] for entry in log] == ["applied", "applied", "refused", "refused", "refused", "refused"]



def test_a_part_placed_from_the_console_starts_only_with_its_models_here(tmp_path):
    """Placed from the page, a GPU host's part never starts without its model: the agent fetches what is
    missing (./hbp fetch --missing, no network when nothing is) before ./hbp up, and if that fails it says
    so and starts nothing. A part that needs no model there (none of its hosts) fetches nothing."""
    machines, plan = _machines()
    (tmp_path / "laptop").mkdir()
    laptop = Here(tmp_path / "laptop", ["gpu"])
    moved = P.assign(plan, "asr", machines["laptop"], None)
    out = AG.apply(P.assignment(moved, "laptop"), moved, machines["laptop"], laptop)
    assert out["ok"] and laptop.order == ["fetch", "up"]
    (tmp_path / "offline").mkdir()
    offline = Here(tmp_path / "offline", ["gpu"], fetched=1)
    out = AG.apply(P.assignment(moved, "laptop"), moved, machines["laptop"], offline)
    assert not out["ok"] and offline.ups == 0 and "internet once" in out["problems"][0]
    assert json.loads((offline.home / "agent" / "applied.jsonl").read_text().splitlines()[-1])["step"] == "not fetched"
    # Its hosts taken away (no GPU host part left here): nothing to fetch, ./hbp up only.
    (tmp_path / "bare").mkdir()
    bare = Here(tmp_path / "bare", ["gpu"])
    out = AG.apply({"machine": "laptop", "roles": {}, "shard": False}, plan, machines["laptop"], bare)
    assert out["ok"] and bare.order == ["up"]

def test_the_agent_takes_assignments_and_move_steps_and_refuses_anything_else(tmp_path):
    machines, plan = _machines()
    home = tmp_path / "laptop"
    home.mkdir()
    AG.join(home, AG.encode("laptop", "192.168.1.10", AG.PORT, os.urandom(32)))
    here = Here(home, ["gpu"])
    agent = AG.Agent(home, here, lambda: machines["laptop"], lambda: {}, landing=None, connect=lambda *a, **k: None)
    for kind in ("run", "exec", "shell", "code", "hello", None):
        answer_kind, answer = agent.handle({"type": kind}, b"rm -rf /")
        assert answer_kind == "refused" and here.ups == 0
    assert agent.handle({"type": "move", "step": "land"}, b"{}")[0] == "refused"        # no landing here
    kind, answer = agent.handle({"type": "assign"}, b"not json")
    assert kind == "applied" and not answer["ok"]
    body = json.dumps({"assignment": P.assignment(plan, "laptop"), "plan": plan, "seq": "s1"}).encode()
    kind, answer = agent.handle({"type": "assign"}, body)
    assert kind == "applied" and answer["ok"] and answer["seq"] == "s1" and here.ups == 1


def test_an_agents_code_carries_its_key_and_a_damaged_one_is_refused(tmp_path):
    code = AG.pair(tmp_path / "main", "laptop", "192.168.1.10")
    name, address, port, key = AG.decode(code)
    assert (name, address, port) == ("laptop", "192.168.1.10", AG.PORT)
    file = AG.key_path(tmp_path / "main", "laptop")
    assert file.read_bytes() == key and stat.S_IMODE(file.stat().st_mode) == 0o600
    assert AG.lookup(tmp_path / "main")("agent:laptop") == key
    assert AG.lookup(tmp_path / "main")("laptop") is None and AG.lookup(tmp_path / "main")("agent:../x") is None
    for bad in ("hbpagent1.x.y", code[:-1] + ("0" if code[-1] != "0" else "1"), "hbpgw1.abc", ""):
        with pytest.raises(ValueError):
            AG.decode(bad)
    settings = AG.join(tmp_path / "laptop", code)
    assert settings["name"] == "laptop" and (tmp_path / "laptop" / "agent" / "key").read_bytes() == key
    with pytest.raises(ValueError):
        AG.key_path(tmp_path, "../../etc")


@pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False), reason="this Python's ssl has no TLS-PSK")
def test_over_the_device_links_tls_the_manager_sends_each_machine_its_part_and_records_it(tmp_path):
    machines, plan = _machines()
    main, laptop_home = tmp_path / "main", tmp_path / "laptop"
    laptop_home.mkdir()
    P.save(main, plan, by="a test")
    recorded = []
    door = AG.Door(main, record=lambda step, data: recorded.append((step, data)) or "", log=lambda text: None)
    door.serve(port=0)
    AG.join(laptop_home, AG.pair(main, "laptop", "127.0.0.1", door.port))
    here = Here(laptop_home, ["gpu"])
    agent = AG.Agent(laptop_home, here, lambda: machines["laptop"], lambda: {"cpu": 0.1}, log=lambda text: None)
    thread = threading.Thread(target=agent.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if recorded:
                break
            time.sleep(0.05)
        assert recorded and recorded[0][0] == "applied" and recorded[0][1]["machine"] == "laptop" and recorded[0][1]["ok"]
        status = json.loads((main / "agents" / "laptop.json").read_text())
        assert status["connected"] and status["applied"]["ok"] and here.ups == 1
        # A stateless move: the plan changes, and the machine's part follows (here: the recogniser comes over).
        P.save(main, P.assign(plan, "asr", machines["laptop"], None), by="a test")
        door.push()
        for _ in range(200):
            if len(recorded) > 1:
                break
            time.sleep(0.05)
        assert here.ups == 2 and P.load(laptop_home)["roles"]["asr"]["machine"] == "laptop"
        # A wrong key never completes the handshake.
        from brain.distributed.transport import connect
        with pytest.raises((ssl.SSLError, OSError, ConnectionError)):
            connect(("127.0.0.1", door.port), "agent:laptop", os.urandom(32), timeout=5).recv(timeout=5)
        assert door.ask("ghost", "check", {})["why"].startswith("ghost's agent is not connected")
    finally:
        agent.stopping.set()
        door.stopping.set()


# ------------------------------------------------------------------ a part with its data, between two machines
def _life(volumes: Path) -> None:
    """A life's volumes: its home (its clone, a checkpoint that loads, a memory), its record (a chain)."""
    import torch

    from brain.research.record import ResearchRecord

    home = volumes / "life-home" / CLONE
    (home / "checkpoints").mkdir(parents=True)
    torch.save({"model": {"w": torch.ones(3)}, "step": 7}, home / CHECKPOINT)
    (home / "checkpoints" / "life.pt.night.json").write_text(json.dumps({"night": "2026-12-25", "state": "ended"}))
    (home / "memory").mkdir()
    (home / "memory" / "meta.json").write_text(json.dumps({"episodes": 3}))
    (home / "frames").mkdir()
    (home / "frames" / "2026-12-25.tar.zst").write_bytes(os.urandom(4096))
    os.symlink("checkpoints/life.pt", home / "latest")
    record = ResearchRecord(volumes / "record")
    for i in range(5):
        record.event("note", {"text": f"row {i}"}, who="entity")
    record.close()
    for other in ("selfchange-state", "record-home", "web-state", "web-config"):
        (volumes / other).mkdir()
        (volumes / other / "kept.json").write_text(json.dumps({"volume": other}))


class Stand:
    """A stand-in machine: its volumes are folders, its containers a flag."""

    def __init__(self, root: Path):
        self.root = root
        self.volumes = root / "volumes"
        self.volumes.mkdir(parents=True, exist_ok=True)
        self.running = {"brain": False, "world": False}


class FakeSource(MV.Source):
    def __init__(self, machine: Stand, night: bool = False):
        self.machine, self.night, self.rows = machine, night, []
        machine.running["brain"] = True

    def quiet(self, role):
        return "it is 02:10 on the house's clock, inside its night" if self.night else ""

    def stop(self, role):
        self.machine.running[role] = False

    def start(self, role):
        self.machine.running[role] = True

    def pack(self, volume, folder):
        return MV.pack_volume(self.machine.volumes / volume, Path(folder) / f"{volume}.tar", volume)

    def head(self):
        return record_head(self.machine.volumes / "record")

    def record(self, step, data):
        self.rows.append((step, data))
        return ""


class FakeDestination(MV.Destination):
    """The other machine's agent's side, over folders; ``damage`` flips a byte of a piece in transit."""

    def __init__(self, machine: Stand, damage: str = "", fail_start: bool = False):
        self.machine, self.damage, self.fail_start = machine, damage, fail_start
        self.incoming = machine.root / "incoming"
        self.staging = machine.root / "staging"
        self.asked = []

    def ask(self, step, data, body=b""):
        self.asked.append(step)
        return getattr(self, f"do_{step}")(data, body)

    def do_check(self, data, body):
        held = [v for v in data["volumes"] if (self.machine.volumes / v).exists() and any((self.machine.volumes / v).iterdir())]
        return {"ok": not held, "why": f"it holds a life already ({', '.join(held)})", "free_gb": 900}

    def do_receive(self, data, body):
        self.incoming.mkdir(exist_ok=True)
        file = self.incoming / f"{data['volume']}.tar"
        if data["offset"] == 0 and file.exists():
            file.unlink()
        if body and data["volume"] == self.damage:
            body = body[:-1] + bytes([body[-1] ^ 1])
        with open(file, "ab") as handle:
            handle.write(body)
        return {"ok": True, **({"tar": MV.digest(file)} if data["last"] else {})}

    def do_land(self, data, body):
        for volume in data["manifests"]:
            MV.land_volume(self.incoming / f"{volume}.tar", self.staging / volume)
        return {"ok": True}

    def do_verify(self, data, body):
        problems = [f"{v}: {p}" for v, m in data["manifests"].items() for p in MV.verify_volume(self.staging / v, m)]
        return {"ok": not problems, "problems": problems}

    def do_swap(self, data, body):
        for volume in data["volumes"]:
            shutil.copytree(self.staging / volume, self.machine.volumes / volume, symlinks=True, dirs_exist_ok=True)
        return {"ok": True}

    def do_start(self, data, body):
        if self.fail_start:
            return {"ok": False, "why": "the life did not start there (a stand-in's refusal)"}
        from brain.research.record import ResearchRecord

        self.machine.running[data["role"]] = True
        record = ResearchRecord(self.machine.volumes / "record")       # the same writer continues the chain
        record.event("note", {"text": "living here now"}, who="entity")
        record.close()
        return {"ok": True}

    def do_running(self, data, body):
        head = record_head(self.machine.volumes / "record")
        return {"ok": head.get("seq", -1) > data["head"]["seq"], "seq": head.get("seq")}

    def do_discard(self, data, body):
        shutil.rmtree(self.staging, ignore_errors=True)
        shutil.rmtree(self.incoming, ignore_errors=True)
        if not data.get("staging_only"):
            self.machine.running["brain"] = False
        return {"ok": True}


def _pair(tmp_path):
    a, b = Stand(tmp_path / "xeon"), Stand(tmp_path / "laptop")
    _life(a.volumes)
    before = {v: MV.files_of(a.volumes / v) for v in MV.VOLUMES["brain"]}
    return a, b, before


def test_the_life_moves_home_to_home_with_everything_and_its_chain_continues(tmp_path):
    a, b, before = _pair(tmp_path)
    source, there = FakeSource(a), FakeDestination(b)
    move = MV.run(MV.Move("m1", "brain", "laptop", 0, "offload"), source, there, tmp_path / "pack", say=lambda text: None,
                  sleep=lambda s: None)
    assert move.state == "done", move.steps
    assert [s["step"] for s in move.steps] == ["check", "pause", "pack", "send", "land", "verify", "swap", "start", "done"]
    assert there.asked[:3] == ["check", "receive", "receive"] and there.asked[-1] == "discard"
    # Nothing lost: every file there, with its digest; the chain whole there and through the row it left with.
    for volume, files in before.items():
        now = MV.files_of(b.volumes / volume)
        same = {rel for rel, sha in files.items() if now.get(rel) == sha}
        grown = set(files) - same               # only the record's day and its head, by the row written there since
        assert grown == ({rel for rel in files if rel.startswith("days/") or rel == "head.json"}
                         if volume == "record" else set()), volume
        for rel in grown - {"head.json"}:
            assert (b.volumes / volume / rel).read_bytes().startswith((a.volumes / volume / rel).read_bytes())
    ok, said = chain_continues(b.volumes / "record", move.head)
    assert ok, said
    assert record_head(b.volumes / "record")["seq"] > move.head["seq"]               # its first new rows, there
    # Where it was: stopped, its volumes untouched (kept, not deleted).
    assert {v: MV.files_of(a.volumes / v) for v in MV.VOLUMES["brain"]} == before
    assert a.running["brain"] is False and b.running["brain"] is True
    assert [d["step"] for s, d in source.rows] == ["begins"]


@pytest.mark.parametrize("trouble", ["damaged", "night", "held", "start"])
def test_any_failure_leaves_the_life_running_where_it_was_and_loses_nothing(tmp_path, trouble):
    a, b, before = _pair(tmp_path)
    if trouble == "held":
        (b.volumes / "record").mkdir()
        (b.volumes / "record" / "someone-elses.jsonl").write_text("{}\n")
    source = FakeSource(a, night=trouble == "night")
    there = FakeDestination(b, damage="life-home" if trouble == "damaged" else "", fail_start=trouble == "start")
    move = MV.run(MV.Move("m2", "brain", "laptop", 0), source, there, tmp_path / "pack", say=lambda text: None,
                  sleep=lambda s: None)
    assert move.state == "failed" and move.steps[-1]["step"] == "failed"
    words = move.steps[-1]["words"]
    expected = {"damaged": "another digest", "night": "inside its night", "held": "holds a life already",
                "start": "did not start there"}[trouble]
    assert expected in words, words
    assert a.running["brain"] is True                                        # it runs where it was
    assert {v: MV.files_of(a.volumes / v) for v in MV.VOLUMES["brain"]} == before
    assert not (b.root / "staging").exists() or trouble in ("night", "held")
    if trouble == "held":
        assert (b.volumes / "record" / "someone-elses.jsonl").read_text() == "{}\n"     # never overwritten
    if trouble in ("night", "held"):
        assert "receive" not in there.asked and source.rows[-1][1]["step"] == "failed"


def test_a_landed_copy_that_differs_is_caught_by_its_digests_and_its_chain(tmp_path):
    a, _, _ = _pair(tmp_path)
    manifest = MV.pack_volume(a.volumes / "record", tmp_path / "record.tar", "record")
    MV.land_volume(tmp_path / "record.tar", tmp_path / "landed")
    assert MV.verify_volume(tmp_path / "landed", manifest) == []
    day = next((tmp_path / "landed" / "days").glob("*.jsonl"))
    lines = day.read_text().splitlines()
    day.write_text("\n".join(lines[:-1] + [lines[-1].replace("row 4", "row 9")]) + "\n")
    problems = MV.verify_volume(tmp_path / "landed", manifest)
    assert any("arrived different" in p for p in problems) and any("chain" in p for p in problems)
    life = MV.pack_volume(a.volumes / "life-home", tmp_path / "life.tar", "life-home")
    MV.land_volume(tmp_path / "life.tar", tmp_path / "life")
    assert MV.verify_volume(tmp_path / "life", life) == []                      # the checkpoint loads, the memory reads
    (tmp_path / "life" / CLONE / CHECKPOINT).write_bytes(b"not a checkpoint")
    assert any("does not load" in p for p in MV.verify_volume(tmp_path / "life", life))
    with pytest.raises(MV.MoveError, match="not empty"):
        MV.land_volume(tmp_path / "life.tar", tmp_path / "life")
