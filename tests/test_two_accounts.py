"""The Spark set up with its own accounts (``deploy/accounts.sh``): the life as ``hbp-life``,
the record written by ``hbp-record``, read by the group ``hbp-research``. What the owner's
operations manual found did not work there, and now does:

* registering someone writes the visitors file beside the registry, as the record's account,
  and the two change together or not at all;
* the visitors' join tokens stay the record account's alone (0700, 0600), whatever
  ``accounts.sh`` does to the rest of the record;
* a fork's finished record reaches the research side through the record's writer, and the
  fork's copy of the life's memory does not outlive the run;
* a record restored from a backup can be anchored again, said in the anchors' log;
* the life joins its world with its being token only;
* the research page bounds the reports and exports it makes at once.

No account is made and nothing runs as another: ownership and modes are checked with this
account, under umasks chosen here."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


class _umask:
    def __init__(self, mask: int):
        self.mask = mask

    def __enter__(self):
        self.old = os.umask(self.mask)

    def __exit__(self, *_):
        os.umask(self.old)


def _shared(root: Path) -> Path:
    """A record folder as accounts.sh makes it: setgid, 2750."""
    root.mkdir(parents=True)
    os.chmod(root, 0o2750)
    return root


# ------------------------------------------------------------------ the visitors file
def test_the_visitors_file_is_written_beside_the_registry_by_default(tmp_path, capsys):
    from brain.research.participants import Registry, main
    from world.join_tokens import digest, read_visitors

    root = _shared(tmp_path / "research")
    with _umask(0o002):
        assert main(["--root", str(root), "add", "Anna", "--role", "researcher", "--consent-version", "1"]) == 0
    visitors = root / "visitors.json"
    out = capsys.readouterr().out
    assert str(visitors) in out and "world/visitors.json there" in out
    token = (root / "join" / "R01.token").read_text().strip()
    # Group-readable as the registry is (the owner copies it to the world PC), never the token.
    assert _mode(visitors) == 0o640 == _mode(root / "participants.json")
    assert token not in visitors.read_text()
    assert json.loads(visitors.read_text())["visitors"]["Anna"]["sha256"] == digest(token)
    assert main(["--root", str(root), "token", "R01"]) == 0
    fresh = (root / "join" / "R01.token").read_text().strip()
    assert fresh != token and read_visitors(visitors)["anna"][1] == digest(fresh)
    assert Registry.at(root).find("Anna")[1]["join"]["sha256"] == digest(fresh)
    assert main(["--root", str(root), "visitors"]) == 0


def test_the_registry_and_the_visitors_file_change_together_or_not_at_all(tmp_path, capsys, monkeypatch):
    from brain.research import participants as p

    root = tmp_path / "research"
    assert p.main(["--root", str(root), "add", "Anna", "--role", "researcher", "--consent-version", "1"]) == 0
    registry_before = (root / "participants.json").read_bytes()
    visitors_before = (root / "visitors.json").read_bytes()
    token_before = (root / "join" / "R01.token").read_bytes()
    capsys.readouterr()

    # A visitors file the account cannot write (here: its folder is a file): nobody is added.
    blocked = tmp_path / "not-a-folder"
    blocked.write_text("")
    assert p.main(["--root", str(root), "--visitors-file", str(blocked / "visitors.json"), "add", "Ben",
                   "--role", "researcher", "--consent-version", "1"]) == 1
    assert "nothing changed" in capsys.readouterr().out
    assert (root / "participants.json").read_bytes() == registry_before
    assert not (root / "join" / "R02.token").exists()
    # A new token whose visitors file cannot be written: the old token, digest and file stand.
    assert p.main(["--root", str(root), "--visitors-file", str(blocked / "visitors.json"), "token", "R01"]) == 1
    assert (root / "join" / "R01.token").read_bytes() == token_before
    assert (root / "participants.json").read_bytes() == registry_before
    assert _mode(root / "join" / "R01.token") == 0o600

    # The registry cannot be saved after the visitors file was written: the file is put back.
    def refuse(self):
        raise PermissionError(13, "Permission denied", str(self.path))

    monkeypatch.setattr(p.Registry, "save", refuse)
    assert p.main(["--root", str(root), "token", "R01"]) == 1
    assert (root / "visitors.json").read_bytes() == visitors_before
    assert (root / "join" / "R01.token").read_bytes() == token_before
    assert p.main(["--root", str(root), "add", "Ben", "--role", "guest", "--consent-version", "1"]) == 1
    assert (root / "visitors.json").read_bytes() == visitors_before
    assert not (root / "join" / "G01.token").exists()
    assert (root / "participants.json").read_bytes() == registry_before


# ------------------------------------------------------------------ the join tokens' modes
def test_join_tokens_stay_the_record_accounts_alone(tmp_path):
    """participants writes them 0600 in a 0700 folder under any umask, also inside the
    setgid record; accounts.sh's modes (deploy/record-modes.sh) keep them so while making
    the rest of the record 2750/0640; system_check says when they are not."""
    from brain.research.participants import Registry, issue_join_token

    root = _shared(tmp_path / "research")
    registry = Registry.at(root)
    registry.add("Anna", "researcher", text_version="1")
    with _umask(0):
        _, path = issue_join_token(registry, "Anna", root)
        registry.save()
    assert _mode(path.parent) == 0o700 and _mode(path) == 0o600       # setgid cleared too

    # As if the record had been lent to another account and loosened, or copied in with --from.
    (root / "days").mkdir()
    (root / "days" / "2027-01-05.jsonl").write_text("")
    os.chmod(root / "days", 0o755)
    os.chmod(root / "days" / "2027-01-05.jsonl", 0o644)
    os.chmod(path.parent, 0o2755)
    os.chmod(path, 0o644)
    (path.parent / "old").mkdir()
    (root / "elsewhere").write_text("x")
    os.symlink(root / "elsewhere", path.parent / "link.token")
    os.chmod(root / "elsewhere", 0o600)
    script = REPO / "deploy" / "record-modes.sh"
    for mask in (0, 0o077):
        with _umask(mask), script.open("rb") as source:         # as accounts.sh runs it: from stdin
            done = subprocess.run(["sh", "-s", "--", str(root)], stdin=source, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert _mode(root) == 0o2750 and _mode(root / "days") == 0o2750
        assert _mode(root / "days" / "2027-01-05.jsonl") == 0o640 and _mode(root / "participants.json") == 0o640
        assert _mode(path.parent) == 0o700 and _mode(path.parent / "old") == 0o700
        assert _mode(path) == 0o600
        assert _mode(root / "elsewhere") == 0o640                        # through no link
        assert (path.parent / "link.token").is_symlink()
    assert subprocess.run(["sh", "-n", str(script)]).returncode == 0
    accounts = (REPO / "deploy" / "accounts.sh").read_text()
    assert 'sh -s -- "$RECORD" < "$HERE/record-modes.sh"' in accounts
    assert "-exec chmod 0640" not in accounts and "-exec chmod 2750" not in accounts

    # system_check: a join folder the readers' group could open is red.
    import pwd

    import system_check as sc

    me = pwd.getpwuid(os.getuid()).pw_name
    old = sc.RECORD_ACCOUNT
    sc.RECORD_ACCOUNT = me
    try:
        checklist = sc.Checklist()
        sc._check_record_owner(checklist, root, None, None)
        assert checklist.checks[0].state == sc.OK, checklist.checks[0]
        os.chmod(path.parent, 0o750)
        checklist = sc.Checklist()
        sc._check_record_owner(checklist, root, None, None)
        assert checklist.checks[0].state == sc.FAIL and "join tokens" in checklist.checks[0].detail
    finally:
        sc.RECORD_ACCOUNT = old


# ------------------------------------------------------------------ a record restored from a backup
T0 = 1_800_000_000.0


class Clock:
    def __init__(self, start: float = T0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def _live(root: Path, clock: Clock, notes: int) -> None:
    from brain.research.record import ResearchRecord

    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        for i in range(notes):
            record.note(f"note {i}", who="Anna")
            clock.now += 3600.0


def _forced_command(log: Path):
    """ssh as the other machine runs it: only deploy/anchor-append.sh."""
    script = REPO / "deploy" / "anchor-append.sh"

    def run(command, input=None, capture_output=True, text=True, timeout=None):
        env = {**os.environ, "SSH_ORIGINAL_COMMAND": command[-1], "HBP_ANCHOR_LOG": str(log)}
        return subprocess.run(["sh", str(script)], input=input, capture_output=True, text=True,
                              timeout=timeout, env=env)
    return run


class _Flaky:
    """A place that refuses the next append once."""

    def __init__(self, inner):
        self.inner, self.fail = inner, False
        self.name = inner.name

    def read(self):
        return self.inner.read()

    def append(self, line):
        if self.fail:
            self.fail = False
            raise OSError("the NAS is asleep")
        self.inner.append(line)


def test_a_record_restored_from_a_backup_is_anchored_again_after_an_explicit_rebase(tmp_path, monkeypatch):
    import shutil

    from brain.research import anchor as anchors
    from brain.research.record import verify

    if not shutil.which("flock"):
        pytest.skip("flock (util-linux) is needed by the forced command")
    clock = Clock()
    root = tmp_path / "record"
    _live(root, clock, 3)
    nas = tmp_path / "nas" / "anchors.jsonl"
    nas.parent.mkdir()
    folder = _Flaky(anchors.Folder(tmp_path / "share"))
    targets = [folder, anchors.SSH("hbp-anchor@nas", run=_forced_command(nas))]
    local = root / "anchors.jsonl"
    assert anchors.push(root, local, targets, clock=clock)[0] == 0
    first = anchors.parse(local.read_text())[0][0]
    backup = tmp_path / "backup"
    shutil.copytree(root, backup)                                    # the night's backup
    _live(root, clock, 3)
    clock.now += 86400
    assert anchors.push(root, local, targets, clock=clock)[0] == 0
    second = anchors.parse(local.read_text())[0][-1]
    assert second["seq"] > first["seq"]

    # The disk fails; the backup comes back (its own copy of the local anchors, one short).
    shutil.rmtree(root)
    shutil.copytree(backup, root)
    status, said = anchors.check(root, local, targets, now=clock.now)
    assert status == 2 and "rows were removed" in "\n".join(said)
    assert anchors.push(root, local, targets, clock=clock)[0] == 2

    # Refused: no reason; a row that is not there; a row before what the backup holds.
    assert anchors.rebase(root, local, targets, "  ", clock=clock)[0] == 1
    assert anchors.rebase(root, local, targets, "restored", seq=second["seq"], clock=clock)[0] == 1
    status, said = anchors.rebase(root, local, targets, "restored", seq=first["seq"] - 1, clock=clock)
    assert status == 1 and f"--seq {first['seq']} or later" in said[-1], said
    # A "backup" that is not the anchored history is never vouched for.
    tampered = tmp_path / "tampered"
    shutil.copytree(root, tampered)
    day = sorted((tampered / "days").glob("*.jsonl"))[0]
    rows = [json.loads(line) for line in day.read_text().splitlines()]
    from brain.research.record import row_hash

    prev, changed = None, False
    for row in rows:
        if row["kind"] == "note" and not changed:
            row["data"]["text"], changed = "something else", True
        if prev is not None:
            row["prev"] = prev
        row["hash"] = row_hash(row)
        prev = row["hash"]
    day.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    assert changed and verify(tampered).ok
    status, said = anchors.rebase(tampered, None, targets, "restored", clock=clock)
    assert status == 2 and "not the history the anchors saw" in said[-1], said
    # Every machine must answer.
    gone = anchors.Folder(tmp_path / "share")
    status, said = anchors.rebase(root, local, [*targets, anchors.SSH("x@nowhere", run=lambda *a, **k:
                                  subprocess.CompletedProcess(a, 255, "", "unreachable"))], "restored", clock=clock)
    assert status == 1 and "every machine" in said[-1]
    assert "rebase" not in local.read_text() and "rebase" not in gone.read()

    # The owner's rebase, one place asleep: said where it is missing; run again, it finishes.
    clock.now += 3600
    folder.fail = True
    reason = 'Disk failed on 2 March; restored the "night" backup — Ünïcode dropped'
    status, said = anchors.rebase(root, local, targets, reason, clock=clock)
    assert status == 1 and any(line.startswith("NOT on") for line in said), said
    assert anchors.rebase(root, local, targets, reason, clock=clock)[0] == 0
    for text in (local.read_text(), nas.read_text(), gone.read()):
        line = [row for row in text.splitlines() if '"rebase"' in row]
        assert len(line) == 1 and anchors.LINE.match(line[0])
        kept = json.loads(line[0])
        assert kept["seq"] == anchors.newest_row(root)["seq"] and "'night' backup" in kept["rebase"]
        assert "\\u" not in line[0] and len(kept["rebase"]) <= 200
    assert len(nas.read_text().splitlines()) == 3                     # the old anchors stay as they were
    status, said = anchors.check(root, local, targets, now=clock.now)
    text = "\n".join(said)
    assert status == 0 and "re-baselined" in text and "1 earlier anchor(s) beyond it retired" in text, text
    assert anchors.rebase(root, local, targets, reason, clock=clock)[0] == 1     # nothing left to do

    # The daily anchors go on, over the new history.
    _live(root, clock, 4)
    clock.now += 86400
    assert anchors.push(root, local, targets, clock=clock)[0] == 0
    status, said = anchors.check(root, local, targets, now=clock.now)
    assert status == 0, said
    # A rewrite after the re-baseline is caught as before.
    _rewrite_note(root, anchors.newest_row(root)["seq"] - 1)
    assert anchors.check(root, local, targets, now=clock.now)[0] == 2

    # The command line: the record's own account only, an explicit reason, a confirmation.
    monkeypatch.setattr(anchors.os, "getuid", lambda: os.stat(root / "days").st_uid + 1)
    assert anchors.main(["rebase", "--root", str(root), "--to", str(tmp_path / "share"), "--reason", "x",
                         "--yes"]) == 1
    monkeypatch.undo()
    assert anchors.main(["rebase", "--root", str(root), "--to", str(tmp_path / "share"), "--yes"]) == 1


def _rewrite_note(root: Path, seq: int) -> None:
    from brain.research.record import row_hash

    prev = None
    for path in sorted((root / "days").glob("*.jsonl")):
        out = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["seq"] == seq:
                row["data"]["text"] = "changed"
            if prev is not None:
                row["prev"] = prev
            if row["seq"] >= seq:
                row["hash"] = row_hash(row)
            prev = row["hash"]
            out.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        path.write_text("\n".join(out) + "\n")


# ------------------------------------------------------------------ the research page's limits
def test_the_research_page_bounds_reports_and_exports(tmp_path, monkeypatch):
    import threading

    from fastapi.testclient import TestClient

    from brain.research import page
    from brain.research.record import ResearchRecord

    root = tmp_path / "research"
    clock = Clock()
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        sid = record.begin("visit", participants=[{"name": "Anna", "role": "researcher"}])
        record.event("heard", {"text": "hello", "speaker": "Anna"}, who="Anna")
        clock.now += 5
        record.end(sid)
    ticks = Clock(0.0)
    limiter = page.Limiter(at_once=1, per_client=3, window=60.0, wait=0.3, clock=ticks)
    app = page.create_app(root, token="t" * 40, limiter=limiter)
    good = {"Authorization": "Bearer " + "t" * 40}
    anna = TestClient(app, client=("192.168.1.20", 4000))
    ben = TestClient(app, client=("192.168.1.21", 4000))
    for path in (f"/api/sessions/{sid}/report", "/api/development/report", f"/api/export.zip?session={sid}"):
        assert anna.get(path, headers=good).status_code == 200, path
    refused = anna.get(f"/api/sessions/{sid}/report", headers=good)
    assert refused.status_code == 429 and int(refused.headers["retry-after"]) > 0
    assert anna.get("/api/export.zip", headers=good).status_code == 429
    assert anna.get("/api/head", headers=good).status_code == 200            # light reading goes on
    assert ben.get("/api/export.zip", headers=good).status_code == 200       # another address
    assert anna.get("/api/sessions/nope/report", headers=good).status_code == 404   # refused before counting
    ticks.now += 61
    assert anna.get(f"/api/sessions/{sid}/report", headers=good).status_code == 200

    # One at a time: while a report is being made, another waits, then is told to come back.
    started, release = threading.Event(), threading.Event()
    made = page.session_report

    def slow(*args, **kwargs):
        started.set()
        release.wait(10)
        return made(*args, **kwargs)

    monkeypatch.setattr(page, "session_report", slow)
    first = {}
    worker = threading.Thread(target=lambda: first.update(
        r=TestClient(app, client=("192.168.1.30", 1)).get(f"/api/sessions/{sid}/report", headers=good)))
    worker.start()
    assert started.wait(10)
    busy = TestClient(app, client=("192.168.1.31", 1)).get("/api/export.zip", headers=good)
    assert busy.status_code == 503 and busy.headers["retry-after"] == "10"
    release.set()
    worker.join(10)
    assert first["r"].status_code == 200
    assert TestClient(app, client=("192.168.1.31", 1)).get("/api/export.zip", headers=good).status_code == 200
    # The defaults: two at once, thirty a minute per address.
    assert (page.HEAVY_AT_ONCE, page.HEAVY_PER_CLIENT, page.HEAVY_WINDOW) == (2, 30, 60.0)


# ------------------------------------------------------------------ forks: their records and their copies
def _writer_at(tmp_path: Path, root: Path):
    from brain.research.recorder import Recorder

    sock = tmp_path / "w.sock"
    if len(os.fsencode(str(sock))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    return Recorder(root, sock, [os.getuid()], [], log=lambda text: None).start(), sock


def _small_source(home: Path):
    """The files a fork copies, without a brain: enough for the copy and its cleanup."""
    from brain.research.fork import Source

    (home / "checkpoints" / "memory" / "people").mkdir(parents=True)
    (home / "checkpoints" / "life.pt").write_bytes(b"weights" * 1000)
    (home / "checkpoints" / "life.pt.config.json").write_text("{}")
    (home / "checkpoints" / "world.state").write_text("state")
    (home / "checkpoints" / "memory" / "people" / "p1.json").write_text('{"name": "Anna"}')
    (home / "journal").mkdir()
    (home / "journal" / "journal.txt").write_text("told\n")
    (home / "workspace" / "tools").mkdir(parents=True)
    return Source.of(home / "checkpoints" / "life.pt", journal=home / "journal" / "journal.txt",
                     workspace=home / "workspace")


def _lived(experiment, notes: int = 3) -> None:
    from brain.research.record import ResearchRecord

    with ResearchRecord(experiment.research, provenance_of={"fork": True}) as record:
        sid = record.begin("on a fork", participants=[{"name": "Anna", "role": "researcher"}])
        for i in range(notes):
            record.event("heard", {"text": f"line {i}", "speaker": "Anna"}, who="Anna")
        record.end(sid)


def test_a_forks_record_is_deposited_through_the_writer_and_its_copy_freed(tmp_path):
    from types import SimpleNamespace

    from brain.research import fork as F
    from brain.research import _rigour as rg
    from brain.research.analysis import read_registry
    from brain.research.participants import Registry
    from brain.research.record import rows, verify
    from brain.research.recorder import RemoteRecord
    from brain.research.targets import ForkTarget

    source = _small_source(tmp_path / "life")
    record = _shared(tmp_path / "research")
    registry = Registry.at(record)
    registry.add("Anna", "researcher", text_version="1")
    registry.save()
    experiments = tmp_path / "life" / "experiments"                       # the life's account's
    writer, sock = _writer_at(tmp_path, record)
    try:
        first = F.Experiment.create(source, experiments, label="mirror", log=lambda *_: None, keep=True)
        target = ForkTarget(first, log=lambda *_: None, deposit_to=str(sock), keep_forks=1)
        target.run = first.new_run()
        assert (target.run.root / ".running").exists() and first.running() == [1]
        _lived(first)
        target.protocol = SimpleNamespace(ident="mirror-mark@1", seed=7)
        target._verdict = verify(first.research)
        target.verified = target._verdict.describe()
        target._finish()
        # The run's working copy is gone; the fork stays (the newest); the summary says what ran.
        assert not (first.root / "runs" / "1").exists() and first.kept
        summary = json.loads(first.summary_path.read_text())
        assert summary["runs"][0]["run"] == 1 and summary["runs"][0]["protocol"] == "mirror-mark@1"
        assert summary["deposited"]["rows"] == target._verdict.rows
        # The research side: the record only, readable by the group, vouched for in the life's record.
        kept = record / "experiments" / first.id
        assert verify(kept / "research").ok and verify(kept / "research").head == target._verdict.head
        assert sorted(p.name for p in kept.iterdir()) == ["experiment.json", "research", "summary.json"]
        assert "files" not in json.loads((kept / "experiment.json").read_text())   # never the list of copies
        assert not (kept / "fork").exists() and not list(kept.rglob("*.pt"))
        for path in kept.rglob("*"):
            assert _mode(path) == (0o2750 if path.is_dir() else 0o640), path
        (deposited,) = [r for r in rows(record) if r["kind"] == "experiment.deposit"]
        assert deposited["data"]["id"] == first.id and deposited["data"]["head"] == target._verdict.head
        assert not (record / "experiments" / ".incoming").exists() or \
            not list((record / "experiments" / ".incoming").iterdir())

        # Readers find it beside nothing else: prereg, study, coding and the page look there.
        found = rg.Records.find(record, experiments=True)
        assert found.extra == [kept / "research"]
        assert found.label(kept / "research") == f"research/experiments/{first.id}/research"
        assert "Anna" in read_registry(kept / "research")

        # A second run on the same fork continues its record: deposited again, longer.
        again = ForkTarget(F.Experiment.open(first.id, experiments), log=lambda *_: None,
                           deposit_to=str(sock), keep_forks=1)
        again.run = again.experiment.new_run()
        assert again.run.number == 2                                     # numbers go on
        _lived(again.experiment, notes=2)
        again.protocol, again._verdict = SimpleNamespace(ident="mirror-mark@1", seed=7), verify(first.research)
        again._finish()
        assert verify(kept / "research").rows == again._verdict.rows > target._verdict.rows
        assert [r["data"]["previous_rows"] for r in rows(record) if r["kind"] == "experiment.deposit"] == \
            [0, target._verdict.rows]

        # A newer experiment: the older one's copy of the life is freed (keep 1), its record stays.
        second = F.Experiment.create(source, experiments, label="false-belief", log=lambda *_: None, keep=True)
        newest = ForkTarget(second, log=lambda *_: None, deposit_to="", keep_forks=1)
        newest.run = second.new_run()
        _lived(second)
        newest.protocol, newest._verdict = SimpleNamespace(ident="false-belief@1", seed=0), verify(second.research)
        newest._finish()
        assert second.kept and not first.kept and (first.research / "days").is_dir()
        assert json.loads(first.summary_path.read_text())["freed"]
        assert not (record / "experiments" / second.id).exists()         # deposit_to="": never
        with pytest.raises(FileNotFoundError, match="no longer has its copy"):
            F.Experiment.open(first.id, experiments).new_run()
        # Sent later, by hand (as the life's account), for one that was not.
        assert F.main(["--experiments", str(experiments), "deposit", "--record-socket", str(sock)]) == 0
        assert verify(record / "experiments" / second.id / "research").ok
        # Never freed while a run is still going.
        third = F.Experiment.create(source, experiments, label="third", log=lambda *_: None, keep=True)
        busy = third.new_run()
        assert F.prune(experiments, keep=0, log=lambda *_: None) == [second.id]
        assert third.kept and busy.root.exists()

        # The writer keeps only a whole record that continues the one it kept.
        with RemoteRecord(sock, provenance_of={}) as life:
            life.call("deposit", step="begin", experiment=first.id, info={}, summary={})
            with pytest.raises(ValueError, match="not a file of a record"):
                life.call("deposit", step="file", path="research/../../participants.json", offset=0, data="")
            with pytest.raises(ValueError, match="offset"):
                life.call("deposit", step="file", path="research/head.json", offset=5, data="")
            day = sorted((first.research / "days").glob("*.jsonl"))[0]
            shortened = "".join(day.read_text().splitlines(keepends=True)[:4]).encode()
            import base64

            life.call("deposit", step="file", path=f"research/days/{day.name}", offset=0,
                      data=base64.b64encode(shortened).decode())
            with pytest.raises(ValueError, match="does not continue the record kept before"):
                life.call("deposit", step="end")
            with pytest.raises(ValueError, match="no deposit begun"):
                life.call("deposit", step="end")
            with pytest.raises(Exception, match="writer's own"):
                life.event("experiment.deposit", {"id": "forged"})
        assert verify(kept / "research").rows == again._verdict.rows          # untouched
    finally:
        writer.stop()


def test_a_protocol_run_on_a_fork_reaches_the_research_side_and_leaves_no_copy_behind(tmp_path, monkeypatch, capsys):
    """End to end, as the life's account runs it on the Spark: HBP_RECORD_SOCKET set (the
    units set it; operations.md says to for a fork run by hand), HBP_EXPERIMENTS naming
    where forks are made."""
    from brain.research import protocol as P
    from brain.research.record import rows, verify
    from test_research_protocols import _make_life

    life = _make_life(tmp_path / "life")
    record = _shared(tmp_path / "research")
    writer, sock = _writer_at(tmp_path, record)
    experiments = tmp_path / "life" / "experiments"
    monkeypatch.setenv("HBP_RECORD_SOCKET", str(sock))
    monkeypatch.setenv("HBP_EXPERIMENTS", str(experiments))
    try:
        assert P.main(["run", str(REPO / "protocols" / "owner-returns.toml"), "--fork", "--smoke", "--yes",
                       "--checkpoint", str(life.checkpoint), "--journal", str(life.journal),
                       "--workspace", str(life.workspace)]) == 0
    finally:
        writer.stop()
    out = capsys.readouterr().out
    (made,) = [p for p in experiments.iterdir()]
    assert "on the research side" in out
    assert not (made / "fork").exists() and not (made / "runs").exists()    # deposited: its copy went
    kept = record / "experiments" / made.name / "research"
    assert verify(kept).ok and verify(kept).rows == verify(made / "research").rows
    assert any(r["kind"] == "session.begin" for r in rows(kept))
    assert [r["data"]["id"] for r in rows(record) if r["kind"] == "experiment.deposit"] == [made.name]


# ------------------------------------------------------------------ the life's key to its world
ADMIN = "owner-admin-" + "a" * 36
BEING = "life-being-" + "b" * 36


def _tiny_life(tmp_path: Path, url: str, being_file: Path, *extra: str):
    """A tiny embodied life (text and a body) in the world at ``url``, as hbp-life runs it:
    its being token's file, and nothing else."""
    import torch

    import live_in_world
    from brain import Brain
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer
    from test_embodiment import tiny

    checkpoint = tmp_path / "checkpoints" / "life.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    cfg = tiny("text,scene")
    torch.manual_seed(0)
    LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10, curriculum=Curriculum(cfg)).save(checkpoint)
    args = live_in_world.build_parser().parse_args([
        "--world", url, "--checkpoint", str(checkpoint), "--state", str(tmp_path / "checkpoints/world.state"),
        "--journal", str(tmp_path / "journal.txt"), "--workspace", str(tmp_path / "workspace"),
        "--corpora", str(tmp_path / "corpora"), "--fast", "--self-change", "off", "--no-mind",
        "--being-token-file", str(being_file), *extra])
    return live_in_world.Living(args, cfg, torch.device("cpu"))


def _token_file(path: Path, token: str) -> Path:
    path.write_text(token + "\n")
    os.chmod(path, 0o600)
    return path


def test_the_life_lives_in_the_reference_world_with_its_being_token_alone(tmp_path, monkeypatch, capsys):
    from test_world_server import serving

    import world.server as server
    from world import World
    from world.realistic_client import RealisticWorld, WorldError

    from world.snapshots import SnapshotWriter

    monkeypatch.setenv("WORLD_ADMIN_TOKEN", ADMIN)          # in the environment: never taken by the life
    monkeypatch.delenv("WORLD_BEING_TOKEN", raising=False)
    assert "snapshots" in server.ADMIN
    import test_world_server

    monkeypatch.setattr(test_world_server, "ADMIN", ADMIN)
    monkeypatch.setattr(test_world_server, "BEING", BEING)
    being_file = _token_file(tmp_path / "world-being-token", BEING)
    world = World(seed=0, start="12:00", people=False)
    SnapshotWriter(tmp_path / "snapshots", mode="session").attach(world)    # --snapshots-when session
    with serving(world, pace="lockstep") as port:
        url = f"ws://127.0.0.1:{port}/ws"
        living = _tiny_life(tmp_path, url, being_file)
        try:
            assert living.world.admin_token == "" and living.world._joined_with == BEING
            assert "admin token" not in capsys.readouterr().out
            tick = living.being.observation.tick
            living.run(3)
            assert living.being.observation.tick > tick                    # it lives
            client = living.world
            assert client.hello()["world"] == "reference"                  # anyone may ask
            for refused in (lambda: client.scenario("mirror_mark"), lambda: client.place(living.being.name, 1, 1),
                            lambda: client.snapshot(), lambda: client._call("snapshots", op="erase")):
                with pytest.raises(WorldError, match="admin token"):
                    refused()
            # The replay's snapshots, as its record drives them (replay.RemoteSnapshots): BEING_MAY.
            assert client._call("snapshots", op="begin", session="s-1")["type"] == "snapshots"
            living.run(2)
            sealed = client._call("snapshots", op="end", session="s-1")["sealed"]
            assert sealed and all(info["file"] for info in sealed)
            assert client._call("snapshots", op="status")["sessions"] == []
            # The owner's tools keep the admin token.
            owner = RealisticWorld(url, admin_token=ADMIN)
            try:
                assert owner.snapshot()
            finally:
                owner.close()
        finally:
            living.close()

    # Given the admin token anyway (an old life.env), it says so; a copy taken back is no stop.
    import live_in_world
    from types import SimpleNamespace

    assert live_in_world.held_admin_token(SimpleNamespace(admin_token="", admin_token_file=None)) == ""
    assert live_in_world.held_admin_token(SimpleNamespace(admin_token=ADMIN, admin_token_file=None)) == ADMIN
    assert "WARNING: this life holds the world's admin token" in capsys.readouterr().out
    assert live_in_world.held_admin_token(SimpleNamespace(admin_token="",
                                                          admin_token_file=tmp_path / "taken-back")) == ""
    assert "joins with its being token alone" in capsys.readouterr().out


def test_the_join_rules_let_the_being_token_send_the_replays_snapshots_only():
    from world.join_tokens import BEING_MAY, JoinRules

    rules = JoinRules(ADMIN, BEING)
    assert BEING_MAY == {"snapshots": ("begin", "end", "status")}
    for op in ("begin", "end", "status", None):
        message = {"token": BEING, **({"op": op} if op else {})}
        assert rules.being_may("snapshots", message)
    assert not rules.being_may("snapshots", {"token": BEING, "op": "erase"})
    assert not rules.being_may("snapshots", {"token": "x" * 40, "op": "begin"})
    assert not rules.being_may("snapshots", {"op": "begin"})
    for kind in ("scenario", "place", "say_as", "needs", "household", "control", "snapshot", "host"):
        assert not rules.being_may(kind, {"token": BEING})
    gd = (REPO / "world" / "realistic" / "scripts" / "net_join.gd").read_text()
    assert 'const BEING_MAY := {"snapshots": ["begin", "end", "status"]}' in gd
    assert "and not join.being_may(t, m)" in (REPO / "world" / "realistic" / "scripts" / "net_server.gd").read_text()


def test_the_life_lives_in_the_godot_world_with_its_being_token_alone(tmp_path, monkeypatch):
    from test_realistic_world import GODOT, GodotWorld

    from world.realistic_client import WorldError

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (GODOT_BIN)")
    monkeypatch.delenv("WORLD_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("WORLD_BEING_TOKEN", raising=False)
    server = GodotWorld(extra=["--no-people", "--snapshots", str(tmp_path / "snapshots"),
                               "--snapshots-when", "session"])
    try:
        being = server.being_token_file.read_text().strip()
        living = _tiny_life(tmp_path, server.url, server.being_token_file)
        try:
            client = living.world
            assert client.admin_token == "" and client._joined_with == being
            tick = living.being.observation.tick
            living.run(3)
            assert living.being.observation.tick > tick
            assert client.hello()["world"] == "realistic"
            for refused in (lambda: client.scenario("mirror_mark", being=living.being.name),
                            lambda: client.place(living.being.name, 1.0, 1.0), lambda: client.snapshot(),
                            lambda: client._call("snapshots", op="erase")):
                with pytest.raises(WorldError, match="admin token"):
                    refused()
            # The replay's snapshots, as its record drives them (replay.RemoteSnapshots): BEING_MAY.
            begun = client._call("snapshots", op="begin", session="s-1")
            assert begun.get("session") == "s-1" and "error" not in begun, begun
            living.run(2)
            assert "error" not in client._call("snapshots", op="end", session="s-1")
            assert server.client().snapshot()                            # the owner's token: everything
        finally:
            living.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]


def test_accounts_and_life_env_give_the_life_its_being_token_only(tmp_path):
    import system_check as sc

    example = (REPO / "deploy" / "systemd" / "system" / "life.env.example").read_text()
    life_args = next(line for line in example.splitlines() if line.startswith("LIFE_ARGS="))
    assert "--being-token-file /srv/hbp/life/.config/hbp/world-being-token" in life_args
    assert "--admin-token" not in life_args
    assert "--admin-token" not in next(row for row in (REPO / "deploy" / "life.env.example").read_text().splitlines()
                                       if row.startswith("LIFE_ARGS="))
    done = subprocess.run(["bash", str(REPO / "deploy" / "accounts.sh"), "--owner", "someone", "--dir",
                           str(tmp_path / "hbp"), "--dry-run"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "world-admin-token, mode" not in done.stdout                    # never written for the life
    assert f"rm -f {tmp_path / 'hbp' / 'life' / '.config' / 'hbp' / 'world-admin-token'}" in done.stdout
    script = (REPO / "deploy" / "accounts.sh").read_text()
    assert 'write_as hbp-life 0600 "$LIFE_HOME/.config/hbp/world-being-token"' in script
    assert 'write_as hbp-life 0600 "$LIFE_HOME/.config/hbp/world-admin-token"' not in script

    # system_check: a warning when the life could read the admin token, or is given it.
    life = (os.getuid() + 7000, {os.getuid() + 7000})
    copy = _token_file(tmp_path / "world-admin-token", ADMIN)
    for args, readable, state in (
            (["python", "run_life.py", "--being-token-file", "x"], lambda *a: False, sc.OK),
            (["python", "run_life.py", "--admin-token-file", "/srv/hbp/life/.config/hbp/world-admin-token"],
             lambda *a: False, sc.WARN),
            (["python", "run_life.py", "--admin-token=abc"], lambda *a: False, sc.WARN),
            (["python", "run_life.py"], lambda path, uid, gids: path == copy, sc.WARN)):
        checklist = sc.Checklist()
        sc.check_life_admin(checklist, 4242, life, [copy, tmp_path / "none"], process_args=lambda pid, args=args: args,
                            readable=readable)
        (check,) = checklist.checks
        assert check.name == "life's world key" and check.state == state, (args, check)
        if state == sc.WARN:
            assert "being token" in check.detail and "life.env" in check.fix


def test_a_refusal_is_read_even_when_the_request_could_not_be_sent(tmp_path, monkeypatch):
    """The writer refuses an account it does not serve (or one connection too many) at
    once and closes: a client whose hello comes after the close still learns why (it was
    a race: BrokenPipe, 'unavailable', in system_check and RemoteRecord under load)."""
    import time

    import brain.research.recorder as R
    import system_check as sc

    sock = tmp_path / "w.sock"
    if len(os.fsencode(str(sock))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    writer = R.Recorder(tmp_path / "record", sock, [os.getuid() + 1], [], log=lambda text: None).start()
    sent = R.send_message

    def late(conn, value, timeout=R.IO_SECONDS):
        time.sleep(0.3)                                   # the writer has refused and closed by now
        return sent(conn, value, timeout)

    monkeypatch.setattr(R, "send_message", late)
    try:
        with pytest.raises(R.RecorderRefused, match="may not write this record"):
            R.RemoteRecord(sock, provenance_of={})
        checklist = sc.Checklist()
        sc._check_writer(checklist, str(sock), None, None)
        assert checklist.checks[0].state == sc.OK and "refuses this account" in checklist.checks[0].detail
    finally:
        writer.stop()
