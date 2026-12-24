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
