"""What the life's account is given, and what it can fill (docs/security-review.md, H1).

* **The owner's admin token, lent to a live protocol with measures** run as the life's
  account. It was lent through the environment, which every process of the account reads
  for as long as the run lasts (the living life included) and which cannot be taken back.
  Now it is lent as a file of the life's account's own (0600), read once and deleted at
  once, and let go (its connection closed) once the protocol's last step that speaks to
  the world has run, before the measures, whose fork runs the life's own code in that
  process.
* **Forks' records deposited on the research side** had a cap per deposit (8 GiB), none in
  all: the life's account could deposit until the record's disk was full. Now all of them
  together have one (``--deposits-max``, ``$HBP_DEPOSITS_MAX``), refused in words."""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))


# ------------------------------------------------------------------ the lent admin token
def _lend(path: Path, text: str = "world-secret\n", mode: int = 0o600) -> Path:
    path.write_text(text)
    os.chmod(path, mode)
    return path


def test_a_lent_token_is_read_once_and_deleted_at_once(tmp_path):
    from brain.research.targets import take_lent

    lent = _lend(tmp_path / "lent-admin-token")
    assert take_lent(lent) == "world-secret"
    assert not lent.exists()
    # Only the running account's own file, which no one else may read.
    loose = _lend(tmp_path / "lent-admin-token", mode=0o640)
    with pytest.raises(ValueError, match="mode is 0640: others could read it.*it was deleted"):
        take_lent(loose)
    assert not loose.exists()                             # deleted all the same: it was seen
    real = _lend(tmp_path / "elsewhere")
    link = tmp_path / "lent-admin-token"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="it is a link"):
        take_lent(link)
    assert not os.path.lexists(link) and real.read_text() == "world-secret\n"   # the link went, not its target
    with pytest.raises(ValueError, match="it is empty"):
        take_lent(_lend(tmp_path / "lent-admin-token", text="\n"))
    with pytest.raises(ValueError, match="could not be read"):
        take_lent(tmp_path / "never-lent")
    # The owner's own copy is never taken for a lent one (taking it would delete it).
    own = _lend(tmp_path / "world-admin-token")
    with pytest.raises(ValueError, match="owner's own copy"):
        take_lent(own)
    assert own.exists()
    if os.geteuid() == 0:                                 # only root can give a file away here
        theirs = _lend(tmp_path / "lent-admin-token")
        os.chown(theirs, 4242, -1)
        with pytest.raises(ValueError, match="uid 4242's, not this account's"):
            take_lent(theirs)
        assert not theirs.exists()


def test_a_live_run_takes_the_lent_token_first_and_never_from_the_environment(tmp_path, monkeypatch):
    from brain.research import protocol as P
    from brain.research import targets

    monkeypatch.setenv("WORLD_ADMIN_TOKEN", "from-the-environment")
    made = {}

    class World:
        def __init__(self, url, admin_token=None, timeout=0):
            made["token"] = admin_token

    monkeypatch.setattr("world.realistic_client.RealisticWorld", World)
    lent = _lend(tmp_path / "lent-admin-token", text="lent-secret\n")
    args = P.build_parser().parse_args(["run", "x.toml", "--live", "--token", "t", "--live-world",
                                        "ws://127.0.0.1:8800", "--lent-admin-token-file", str(lent),
                                        "--checkpoint", str(tmp_path / "none.pt")])
    target = targets.live_target(args)
    assert made["token"] == "lent-secret" and not lent.exists()
    assert isinstance(target, targets.LiveTarget)
    # A lent file that is not right refuses the run before anything else, and is deleted.
    loose = _lend(tmp_path / "lent-admin-token", mode=0o644)
    args.lent_admin_token_file = loose
    with pytest.raises(P.ProtocolError, match="others could read it"):
        targets.live_target(args)
    assert not loose.exists()


LIVE = """
[protocol]
name = "lent"
version = "1"
description = "The household out, a stranger speaks, the household back; then measures."
learn = false
[[participants]]
name = "Sam"
role = "guest"
[[steps]]
do = "begin"
title = "lent"
[[steps]]
do = "household"
mode = "elsewhere"
[[steps]]
do = "say"
who = "Sam"
text = "Hello."
reply = false
[[steps]]
do = "household"
mode = "normal"
[[steps]]
do = "measure"
name = "drift"
[[steps]]
do = "measure"
name = "selfother"
[[steps]]
do = "end"
"""


class _Client:
    base = "http://127.0.0.1:8080"

    def head(self):
        return {"seq": 1}

    def row(self, kind, data, who=""):
        return {}

    def begin(self, title, **_):
        return "s-1"

    def end(self, sid, reason):
        return None

    def session(self, sid):
        return {"ended": None}

    def mark(self, *_):
        return None


class _World:
    def __init__(self):
        self.admin_token = "world-secret"
        self.closed = 0
        self.said = []

    def hello(self):
        return {}

    def say_as(self, who, text):
        self.said.append(who)
        return True

    def close(self):
        self.closed += 1


def _live(monkeypatch, text):
    from brain.research import protocol as P
    from brain.research import targets

    monkeypatch.setattr(targets, "_household", lambda world, protocol, step, fork, why="": {
        "household": {"mode": step.get("mode")}})
    world = _World()
    lines = []
    target = targets.LiveTarget(_Client(), world, source=object(), log=lines.append)
    seen = []

    def measure(name, args, seed=0):
        seen.append((name, target.world is None, world.admin_token))
        return {"summary": {}}
    target.measure = measure
    outcome = P.run(P.parse(text, "lent.toml", mode="live"), target, log=lambda *_: None)
    return world, seen, lines, outcome


def test_the_admin_token_is_let_go_before_the_measures(monkeypatch):
    world, seen, lines, outcome = _live(monkeypatch, LIVE)
    assert world.said == ["Sam"] and not outcome.stopped
    # The household is back and no step speaks to the world again: closed and let go
    # before the first measure (a fork of the life, its own code in this process).
    assert seen == [("drift", True, ""), ("selfother", True, "")]
    assert world.closed == 1
    assert any("admin token let go" in line for line in lines)


def test_the_token_is_kept_while_a_later_step_needs_it(monkeypatch):
    """A measure before the household comes back: the token stays for that later step (and
    for a stop, which would bring them back), and goes after it."""
    early = LIVE.replace('[[steps]]\ndo = "household"\nmode = "normal"',
                         '[[steps]]\ndo = "measure"\nname = "memory"\n[[steps]]\ndo = "household"\nmode = "normal"')
    world, seen, lines, _ = _live(monkeypatch, early)
    assert seen == [("memory", False, "world-secret"), ("drift", True, ""), ("selfother", True, "")]
    assert world.closed == 1


# ------------------------------------------------------------------ the deposits' cap
def test_the_research_side_keeps_forks_records_only_up_to_a_cap(tmp_path, monkeypatch):
    from brain.research import fork as F
    from brain.research import recorder as R
    from brain.research.record import verify
    from brain.research.recorder import Recorder, RemoteRecord
    from test_two_accounts import _lived, _shared, _small_source

    sock = tmp_path / "w.sock"
    if len(os.fsencode(str(sock))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    record = _shared(tmp_path / "research")
    experiments = tmp_path / "life" / "experiments"
    source = _small_source(tmp_path / "life")
    first = F.Experiment.create(source, experiments, label="one", log=lambda *_: None)
    _lived(first)
    second = F.Experiment.create(source, experiments, label="two", log=lambda *_: None)
    _lived(second)
    size = sum(p.stat().st_size for p in second.research.rglob("*") if p.is_file())
    writer = Recorder(record, sock, [os.getuid()], [], log=lambda text: None).start()
    try:
        assert writer.deposits_max == R.DEPOSITS_MAX_BYTES == 32 << 30
        F.deposit(first, sock, log=lambda *_: None)
        kept = record / "experiments" / first.id
        assert verify(kept / "research").ok
        # Room for the one kept and half of another, not for two.
        writer.deposits_max = writer._deposits_kept() + size // 2
        with pytest.raises(ValueError, match=r"forks' records on the research side would hold .* more than the "
                                             r".* they may \(HBP_DEPOSITS_MAX in /etc/hbp/record.env"):
            F.deposit(second, sock, log=lambda *_: None)
        assert not (record / "experiments" / second.id).exists()
        assert not list((record / "experiments" / ".incoming").iterdir())           # nothing left half-sent
        # The same fork again (a later run, or the redacted copy a withdrawal sends) replaces
        # its own copy, so its own bytes are not counted twice.
        _lived(first, notes=1)
        F.deposit(first, sock, log=lambda *_: None)
        assert verify(kept / "research").rows == verify(first.research).rows
        # A deposit begun when the cap is already reached is refused at once.
        with RemoteRecord(sock, provenance_of={}) as life:
            writer.deposits_max = 1
            with pytest.raises(ValueError, match="not kept"):
                life.call("deposit", step="begin", experiment=second.id, info={}, summary={})
            writer.deposits_max = size * 100
            life.call("deposit", step="begin", experiment=second.id, info={}, summary={})
            writer.deposits_max = writer._deposits_kept(second.id) + 10     # others kept more meanwhile
            day = sorted((second.research / "days").glob("*.jsonl"))[0]
            with pytest.raises(ValueError, match="more than the"):
                life.call("deposit", step="file", path=f"research/days/{day.name}", offset=0,
                          data=base64.b64encode(day.read_bytes()).decode())
    finally:
        writer.stop()
    # Set from the record's settings, or on its command line, in words.
    assert R.parse_size("32G") == 32 << 30 and R.parse_size("500M") == 500 << 20 and R.parse_size(4096) == 4096
    for bad in ("0", "lots", "1.5G"):
        with pytest.raises(ValueError, match="not a size"):
            R.parse_size(bad)
    example = (REPO / "deploy" / "systemd" / "system" / "record.env.example").read_text()
    assert "HBP_DEPOSITS_MAX" in example
