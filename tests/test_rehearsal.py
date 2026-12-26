"""What the deployment rehearsal (``docs/rehearsal.md``) found when every guide was followed
end to end on one machine, each role under its own account, and now holds.

Nothing here makes an account or runs as another: the scripts are read, or run with
``--dry-run``."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _dry_accounts(tmp_path: Path) -> str:
    done = subprocess.run(["bash", str(REPO / "deploy" / "accounts.sh"), "--owner", "someone", "--dir",
                           str(tmp_path / "hbp"), "--install-units", "--dry-run"],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_accounts_comments_are_ones_useradd_takes():
    # useradd refuses a comment holding ':' (the passwd file's separator): accounts.sh stopped
    # at its first account on every machine. Commas split the field into finger's parts.
    for script in ("deploy/accounts.sh", "deploy/searxng/install.sh"):
        comments = re.findall(r'--comment "([^"]*)"', (REPO / script).read_text())
        assert comments, script
        for comment in comments:
            assert ":" not in comment and "," not in comment, (script, comment)


def test_what_accounts_sh_says_next_keeps_each_command_whole(tmp_path):
    out = _dry_accounts(tmp_path)
    # A backslash at a line's end inside the unquoted here-document joined two lines.
    assert "hbp-web-names.service \\\n      hbp-web-gateway.service" in out
    assert "hbp-web-names.service       hbp-web-gateway.service" not in out


def test_accounts_sh_says_what_is_missing_instead_of_stopping():
    script = (REPO / "deploy" / "accounts.sh").read_text()
    # No ssh-keygen (openssh-client not installed): said, and the rest still done.
    assert "command -v ssh-keygen" in script and "apt install openssh-client" in script
    # No systemd running: the units are copied, and it says nothing loads them.
    assert "[ -d /run/systemd/system ]" in script


def test_the_life_trusts_the_owners_checkout_in_its_own_gitconfig(tmp_path):
    # git (2.43 with Ubuntu's fixes, and upstream from 2.45.1) refuses a local clone of a
    # repository another account owns unless the reader's own config trusts it; a
    # `-c safe.directory=...` does not reach the side that reads it. The life's clone and every
    # pull of the owner's changes into it failed with "dubious ownership". The clone is now the
    # self-change gate's account's (the one that may write it), so that account trusts it.
    out = _dry_accounts(tmp_path).splitlines()
    code = tmp_path / "hbp" / "code"
    trust = next(i for i, line in enumerate(out) if "safe.directory" in line and str(code / ".git") in line)
    clone = next(i for i, line in enumerate(out) if line.startswith("+ ") and " clone " in line and str(code) in line)
    assert trust < clone and "runuser -u hbp-selfchange" in out[trust] and "git config --global" in out[trust]
    assert "runuser -u hbp-selfchange" in out[clone]
    for doc in ("docs/setup.md", "docs/operations.md", "deploy/accounts.sh"):
        text = (REPO / doc).read_text()
        assert not re.search(r'-c\s+safe\.directory=["$/]', text), doc


def test_every_python_unit_writes_its_log_lines_as_they_come():
    # stdout to the journal is not a terminal, so Python held its lines back by the 8 KB: the
    # research page's "Research page on port 8090" never reached the log while it ran.
    units = [u for u in (REPO / "deploy").rglob("*.service")
             if any(line.startswith("ExecStart=") and "python" in line and "get_godot" not in line
                    for line in u.read_text().splitlines())]
    assert len(units) >= 15
    for unit in units:
        assert "Environment=PYTHONUNBUFFERED=1" in unit.read_text().splitlines(), unit
    assert "PYTHONUNBUFFERED=1" in (REPO / "deploy" / "cron" / "hbp.cron").read_text().splitlines()


def test_the_lifes_page_listens_on_the_home_network_as_the_guides_use_it():
    # live_in_world's --host defaults to 127.0.0.1: researchers' PCs, the visit client's
    # --research http://spark:8080 and the owner's browser could not reach it.
    for example in ("deploy/life.env.example", "deploy/systemd/system/life.env.example"):
        args = next(row for row in (REPO / example).read_text().splitlines() if row.startswith("LIFE_ARGS="))
        assert "--host 0.0.0.0" in args, example


def test_the_world_check_never_says_the_life_holds_the_admin_token():
    import system_check

    source = Path(system_check.__file__).read_text()
    assert "the life's token opens it" not in source and "give the life the same" not in source


def test_alerts_from_before_a_restart_are_still_the_newest_alerts(tmp_path):
    # The writer answers the research API's alerts from its monitor's memory: after its
    # restart (every update) a pain alert of a minute before was "No welfare alerts".
    import json

    from brain.research.welfare import ALERTS_NAME, WelfareMonitor, load_config

    alert = {"t": 1.0, "seq": 4, "channel": "pain", "rule": "pain", "action": "alert",
             "message": "pain at or above 0.60 for 31 s (now 0.79)"}
    (tmp_path / ALERTS_NAME).write_text(json.dumps(alert) + "\n\n{not json\n")
    monitor = WelfareMonitor(load_config(None), alerts_path=tmp_path / ALERTS_NAME, log=lambda text: None)
    assert monitor.newest(20) == [alert]
    assert WelfareMonitor(load_config(None), alerts_path=tmp_path / "none.jsonl").newest(20) == []


def test_a_local_command_never_begins_a_new_record_beside_the_records_writer(tmp_path, monkeypatch, capsys):
    # The pause's message said "python -m brain.research resume --reason TEXT". The owner ran it
    # from /srv/hbp/code, as the manual says to run everything: without HBP_RECORD_SOCKET it
    # opened a new, empty record in /srv/hbp/code/research and said "not paused".
    from brain.research import recorder
    from brain.research.__main__ import main

    socket = tmp_path / "record.sock"
    socket.write_text("")                                  # this machine's writer, as /run/hbp-record has it
    monkeypatch.setattr(recorder, "DEFAULT_SOCKET", str(socket))
    monkeypatch.delenv("HBP_RECORD_SOCKET", raising=False)
    monkeypatch.chdir(tmp_path)
    for command in (["resume", "--reason", "checked on it"], ["begin", "--title", "x"], ["note", "a note"]):
        assert main(command) == 1
        said = capsys.readouterr().out
        assert "holds no record" in said and "HBP_RECORD_SOCKET=" in said and "recorder resume" in said
    assert not (tmp_path / "research").exists()
    # Where there is no writer (a single-user Spark), a record is still begun as before.
    monkeypatch.setattr(recorder, "DEFAULT_SOCKET", str(tmp_path / "none.sock"))
    assert main(["begin", "--title", "prepared"]) == 0 and (tmp_path / "research" / "days").is_dir()


def test_the_pause_names_the_owners_commands_that_lift_it(monkeypatch):
    from brain.research.record import _pause

    monkeypatch.delenv("HBP_CONTAINER", raising=False)
    message = _pause({"seq": 3, "t": 0.0, "data": {"rule": "pain", "sessions": ["s"]}})["message"]
    assert "python -m brain.research.recorder resume --reason TEXT" in message
    assert "python -m brain.research resume --life http://127.0.0.1:8080 --reason TEXT" in message
    # In the containers (the writer's image): the owner's own command, ./hbp resume.
    monkeypatch.setenv("HBP_CONTAINER", "1")
    message = _pause({"seq": 3, "t": 0.0, "data": {"rule": "pain", "sessions": ["s"]}})["message"]
    assert "on the Spark: ./hbp resume --reason TEXT" in message and "--life http" not in message


def test_an_account_the_gateway_refuses_is_told_so_not_a_broken_pipe(tmp_path):
    # A third account asking the web gateway saw "the web gateway stopped answering
    # (BrokenPipeError ...)": the gateway sends its refusal and closes before the client's
    # hello is written. The client now reads the refusal that is waiting.
    import os

    import pytest

    from world.web_gateway import Gateway, GatewayRefused, GatewayServer, WebClient

    path = tmp_path / "w.sock"
    if len(os.fsencode(str(path))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    gateway = Gateway({"searxng": "", "ports": None}, log=lambda text: None)
    server = GatewayServer(gateway, path, life_uids=[os.getuid() + 4321], log=lambda text: None).start()
    try:
        for _ in range(30):                                     # the race: either order of events
            with pytest.raises(GatewayRefused, match="may not use the web gateway"):
                WebClient(path, timeout=5).call("search", query="rain")
    finally:
        server.stop()


def test_record_env_is_not_the_lifes_to_read_by_its_mode(tmp_path):
    # It was 0644: only the life's units' InaccessiblePaths kept it from the life's account.
    out = _dry_accounts(tmp_path)
    assert "+ chown root:hbp-research /etc/hbp/record.env" in out
    assert "+ chmod 0640 /etc/hbp/record.env" in out
    assert 'chmod 0644 "$ETC/record.env"' not in (REPO / "deploy" / "accounts.sh").read_text()


def test_the_re_consent_refusal_says_who_records_it_and_where():
    # A researcher refused for an older consent passes the line to the owner; run as written
    # from /srv/hbp/code it looked for research/participants.json there and found nobody.
    from brain.research.participants import CONSENT_VERSION, consent_outdated

    said = consent_outdated({"pseudonym": "G02", "role": "guest",
                             "consent": {"text_version": "1", "date": "2026-12-24"}})
    assert f"consent NAME --consent-version {CONSENT_VERSION}" in said
    assert "sudo -u hbp-record" in said and "--root /srv/hbp/research" in said


def test_the_account_check_does_not_say_root_when_systemd_does_not_answer(tmp_path):
    # Without systemd (systemctl show prints nothing) it said "hbp-life.service runs as 'root'".
    import system_check as sc

    (tmp_path / "hbp-life.service").write_text("[Service]\nUser=hbp-life\n")
    checklist = sc.Checklist()
    sc.check_accounts(checklist, record_root=tmp_path / "research", unit_dir=tmp_path,
                      unit=lambda name: {}, lookup=lambda name: (4242, {4242}), owner_paths=[],
                      anchors=tmp_path / "anchors.jsonl")
    check = next(c for c in checklist.checks if c.name == "life's account")
    assert check.state == sc.WARN and "systemd did not answer" in check.detail and "root" not in check.detail


def test_a_withdrawal_without_the_writers_socket_is_refused_where_another_account_writes(
        tmp_path, monkeypatch, capsys):
    # As documented (no socket, no HBP_RECORD_SOCKET), the owner's dry run on the two-account
    # Spark read the record as a reader and looked for the life's stores in /srv/hbp/code:
    # "lifelog: nothing", "people_memory: 0" -- numbers that looked like an answer.
    import os

    from brain.research.participants import main

    root = tmp_path / "research"
    root.mkdir()
    (root / ".writer").write_text("")                         # the writer's lock, another account's
    monkeypatch.delenv("HBP_RECORD_SOCKET", raising=False)
    real = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real + 4321)
    assert main(["--root", str(root), "withdraw", "R01", "--dry-run"]) == 3
    said = capsys.readouterr().out
    assert said.startswith("Nothing was changed") and "--socket /run/hbp-record/record.sock" in said
    assert main(["--root", str(root), "show", "R01", "--holdings"]) in (1, 3)


def test_a_name_in_a_pickle_is_found_though_an_opcode_follows_it(tmp_path):
    # world.state.learnable (a torch-saved mind state) kept a withdrawn researcher's name and
    # turn after forgetting, and the scan said nothing held it: in the pickle "Anna" is followed
    # by a memo opcode ("r"), so the name was not at a word's end in the bytes.
    import torch

    from brain.research.governance import Redactor, scan

    path = tmp_path / "world.state.learnable"
    torch.save({"transcript": [{"speaker": "Anna", "text": "hello, how are you?"}] * 300,
                "other": list(range(400))}, path)
    assert b"Annar" in path.read_bytes() or b"Annaq" in path.read_bytes() or b"Anna" in path.read_bytes()
    redactor = Redactor(["Anna"])
    assert redactor.file_holds(path) == "name"
    assert scan([tmp_path], redactor) == [(path, "name")]
    assert Redactor(["Ben"]).file_holds(path) is None


def test_forgetting_reaches_the_nights_learnable_copy_of_the_mind_state(tmp_path):
    from brain.memory import MindState
    from brain.memory.state import Turn
    from brain.research.governance import Stores, _life_handled, _mind_states, _Person, _transcripts, Redactor

    folder = tmp_path / "checkpoints"
    folder.mkdir()
    state = MindState()
    state.transcript = [Turn(speaker="Anna", text="the mirror on the left is mine", timestamp=1.0),
                        Turn(speaker="Marit", text="good morning", timestamp=2.0)]
    state.save(folder / "world.state.learnable")
    stores = Stores(record=None, checkpoint=folder / "life.pt")
    assert folder / "world.state.learnable" in _mind_states(stores)
    assert folder / "world.state.learnable" in _life_handled(stores)[1]
    person = _Person(key="Anna", pseudonym="R01", role="researcher", names={"Anna"}, pids=set(),
                     redactor=Redactor(["Anna"], ["the mirror on the left is mine"]))
    assert _transcripts(stores, person, dry_run=False)["turns_removed"] == 1
    assert [t.speaker for t in MindState.load(folder / "world.state.learnable").transcript] == ["Marit"]


def test_a_night_with_nothing_to_hold_back_removes_an_earlier_nights_copy(tmp_path):
    from types import SimpleNamespace

    import live_in_world

    state = tmp_path / "world.state"
    state.write_bytes(b"")
    copy = tmp_path / "world.state.learnable"
    copy.write_bytes(b"an earlier night's copy, with someone's turns")
    nights = []
    living = SimpleNamespace(
        args=SimpleNamespace(state=state, workspace=tmp_path / "workspace", journal=tmp_path / "journal.txt"),
        research=SimpleNamespace(unlearned_spans=lambda: [], night=lambda *a, **k: nights.append((a, k))),
        _unlearned_ticks=0)
    assert live_in_world.Living._night_begins(living) == state
    assert not copy.exists() and nights


def test_the_withdrawals_check_reads_the_registry_where_join_is_not_its_to_see(tmp_path, monkeypatch):
    # As the owner after a withdrawal: "withdrawals: PermissionError: ... join/R01.token" (join/ is
    # the record account's alone), a red check for a finished withdrawal.
    import json
    from pathlib import Path as P

    import system_check as sc
    from brain.research.record import ResearchRecord

    root = tmp_path / "research"
    with ResearchRecord(root) as record:
        record.event("forget", {"pseudonym": "R01", "rows": 0, "fields": 0, "sessions": 0, "redacted": 0,
                                "date": "2026-12-24", "stores": {}})
    (root / "participants.json").write_text(json.dumps({"version": 1, "people": {
        "[forgotten] R01": {"pseudonym": "R01", "role": "researcher", "withdrawn": "2026-12-24"}}}))
    real_exists = P.exists

    def exists(self, *args, **kwargs):
        if "join" in self.parts:
            raise PermissionError(13, "Permission denied", str(self))
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(P, "exists", exists)
    checklist = sc.Checklist()
    sc.check_withdrawals(checklist, root, visitors_file=tmp_path / "none.json", experiments=tmp_path / "none")
    (check,) = checklist.checks
    assert check.state == sc.OK, check.detail


def test_the_life_pass_and_the_owners_commands_as_the_life_keep_its_files_its_own():
    # Run through sudo -u hbp-life, the forget pass rewrote the lifelog and transcripts 0664
    # (the owner's umask); the units' UMask is 0077. The owner's commands as the life now go
    # through deploy/as_life.py, which takes the unit's UMask with the rest of its sandbox
    # (tests/test_security_as_life.py); --no-sandbox applies it too.
    import inspect

    from brain.research import governance

    assert "os.umask(0o077)" in inspect.getsource(governance.main)
    for doc in ("docs/setup.md", "docs/operations.md"):
        text = (REPO / doc).read_text()
        assert "sh -c 'cd /srv/hbp/life" not in text and "sudo -u hbp-life sh -c" not in text, doc
        assert "deploy/as_life.py" in text, doc


def test_the_life_pass_writes_owner_only_and_puts_the_umask_back(monkeypatch):
    """The life pass runs with umask 077, as the life's units do; and puts the umask back as
    it returns, so a process that goes on (the test suite, a tool calling it) does not write
    every later file owner-only (the full suite's shared-record mode tests failed after it)."""
    import io

    from brain.research import governance

    seen = {}

    def life_main(args):
        seen["mask"] = os.umask(0o077)                    # read it (and set it back the same)
        return 0, {"ok": True}

    monkeypatch.setattr(governance, "_life_main", life_main)
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    before = os.umask(0o022)
    try:
        assert governance.main(["life", "count"]) == 0
        after = os.umask(0o022)
    finally:
        os.umask(before)
    assert seen["mask"] == 0o077 and after == 0o022
