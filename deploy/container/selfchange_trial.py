#!/usr/bin/env python3
"""A trial of the self-change gate where it runs: is a change kept by itself?

    ./hbp compose run --rm --no-deps -T selfchange run python /opt/hbp/code/deploy/container/selfchange_trial.py

Run as the self-change gate's own account, in a container of its service (docs/rehearsal.md),
where the gate's process decides the being's changes; run as the life (``./hbp as-life --cwd
/opt/hbp/code python deploy/container/selfchange_trial.py``) it tries the life's own sandbox,
which its helpers run in. It makes a throwaway repository in /tmp (nothing of the life's own is
touched), gives the gate (brain/guard/selfchange.py, in ``auto``) a one-line change, and the gate
tests it contained, as it tests the being's own: the contained test also checks that the home of
the account running it is hidden from it. Prints one line of JSON (the mode the gate acted in,
the change's status and why) and a sentence; exit status 0 when the change was tested contained
and kept by itself, 1 when the gate asked instead.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.guard.selfchange import SelfChange  # noqa: E402 — the image's code, above


def git(repo: Path, *argv: str) -> str:
    """git's output in ``repo``, as the owner (a name and an address of its own); a failure raises."""
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=Owner", "-c", "user.email=owner@localhost",
                           *argv], check=True, capture_output=True, text=True).stdout


def main() -> int:
    """The trial: a one-line change to a throwaway repository, given to the gate in ``auto``, with a
    test that also fails if the home of the account running it is visible to it. Prints the result as JSON and in a
    sentence; 0 when the change was kept by itself, 1 when the gate asked instead."""
    home = Path(os.environ.get("HOME") or "/srv/hbp/life")
    marker = home / ".selfchange-trial"            # something of the account's own the box must not see
    marker.write_text("the life's own\n")
    try:
        with tempfile.TemporaryDirectory(prefix="selfchange-trial-") as scratch:
            repo = Path(scratch) / "being"
            (repo / "brain").mkdir(parents=True)
            (repo / "brain" / "__init__.py").write_text("")
            helpers = repo / "brain" / "helpers.py"
            helpers.write_text("def double(x):\n    return 2 * x\n")
            git(repo, "init", "-q")
            git(repo, "add", "-A")
            git(repo, "commit", "-qm", "start")
            before = helpers.read_text()
            helpers.write_text(before + "\n\ndef triple(x):\n    return 3 * x\n")
            diff = git(repo, "diff")
            helpers.write_text(before)
            check = (f"import os\nassert not os.path.exists({str(marker)!r}), 'it saw the home of the account running it'\n"
                     "from brain.helpers import triple\nassert triple(2) == 6\n")
            gate = SelfChange(repo, mode="auto", record=Path(scratch) / "changes.jsonl", timeout=300,
                              test_command=[sys.executable, "-E", "-s", "-c", check])
            change = gate.propose("A triple of my own.", diff)
            result = {"mode": gate.effective_mode()[0], "status": change.status, "detail": change.detail,
                      "tests": change.tests[-600:], "log": git(repo, "log", "-1", "--format=%an|%s").strip()}
    finally:
        marker.unlink(missing_ok=True)
    print(json.dumps(result))
    if result["status"] == "applied":
        print(f"Kept by itself: {result['detail']}")
        return 0
    print(f"Not kept by itself ({result['status']}): {result['detail']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
