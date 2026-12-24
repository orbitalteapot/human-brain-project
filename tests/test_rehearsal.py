"""What the deployment rehearsal (``docs/rehearsal.md``) found when every guide was followed
end to end on one machine, each role under its own account, and now holds.

Nothing here makes an account or runs as another: the scripts are read, or run with
``--dry-run``."""

from __future__ import annotations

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
    # pull of the owner's changes into it failed with "dubious ownership".
    out = _dry_accounts(tmp_path).splitlines()
    code = tmp_path / "hbp" / "code"
    trust = next(i for i, line in enumerate(out) if "safe.directory" in line and str(code / ".git") in line)
    clone = next(i for i, line in enumerate(out) if line.startswith("+ ") and " clone " in line and str(code) in line)
    assert trust < clone and "runuser -u hbp-life" in out[trust] and "git config --global" in out[trust]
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
        args = next(l for l in (REPO / example).read_text().splitlines() if l.startswith("LIFE_ARGS="))
        assert "--host 0.0.0.0" in args, example


def test_the_world_check_never_says_the_life_holds_the_admin_token():
    import system_check

    source = Path(system_check.__file__).read_text()
    assert "the life's token opens it" not in source and "give the life the same" not in source
