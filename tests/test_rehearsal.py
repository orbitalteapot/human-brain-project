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
