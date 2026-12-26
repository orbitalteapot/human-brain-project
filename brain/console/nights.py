"""The last night, as the research record holds it: what each phase did and whether it was kept.

    python -m brain.console.nights --root /srv/hbp/research      # JSON on one line

Run by the console's manager in the owner's tools container (``./hbp owner``: the record
read-only), as the owner. It reads the newest days of the record, never writes, and answers
the newest night: its ``report`` row (``live_in_world.py``: the window, when it began and ended,
each phase with its minutes, summary, whether it was kept and whether it was cut short, what of
the brain trained when not all of it, and the partial night's plan), the ``growth`` rows of that
night, and the self-change gate's decisions of that night (``selfchange`` rows: kept, undone,
waiting for the owner). The next nights' rotation (``rotation``) is worked out from the plan:
which workspace layers each of the next nights trains (``brain/growth/partial.py``'s rotation).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

#: Days of the record looked at, newest first: a night's rows are in the day it began or the next.
DAYS = 3
#: Nights of the rotation shown ahead.
AHEAD = 7


def _rows(root: Path, days: int = DAYS) -> List[Dict[str, object]]:
    """The rows of the newest ``days`` day files, oldest first; a line that does not read (the last
    one still being written) is skipped."""
    files = sorted((Path(root) / "days").glob("*.jsonl"))[-days:]
    out: List[Dict[str, object]] = []
    for file in files:
        try:
            lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def rotation(plan: Optional[Dict[str, object]], ahead: int = AHEAD) -> List[Dict[str, object]]:
    """The next ``ahead`` nights of a partial plan (``NightPlan.as_dict``: ``layers`` tonight,
    ``total``, ``start``): which layers each trains, in turn, round the workspace, from where the
    rotation goes once tonight's are saved (``NightPlan.next``). Empty for a whole night or none."""
    if not plan or plan.get("mode") != "partial":
        return []
    total = int(plan.get("total") or 0)
    count = len(plan.get("layers") or [])
    if total <= 0 or count <= 0:
        return []
    start = int(plan["next"]) if plan.get("next") is not None else (int(plan.get("start") or 0) + count) % total
    out = []
    for night in range(1, ahead + 1):
        first = (start + (night - 1) * count) % total
        out.append({"night": night, "layers": [(first + i) % total for i in range(count)]})
    return out


def last_night(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """The newest night in ``rows``: its report, growth and the gate's decisions between its
    ``begin`` (or bedtime) and its report; ``{}`` when the record holds no night yet."""
    reports = [i for i, r in enumerate(rows) if r.get("kind") == "night" and (r.get("data") or {}).get("phase") == "report"]
    if not reports:
        return {}
    at = reports[-1]
    began = max((i for i in range(at) if rows[i].get("kind") == "night"
                 and (rows[i].get("data") or {}).get("phase") in ("begin", "bedtime")), default=max(at - 2000, 0))
    report = dict(rows[at].get("data") or {})
    growth = [dict(r.get("data") or {}) for r in rows[began:at] if r.get("kind") == "night"
              and (r.get("data") or {}).get("phase") == "growth"]
    changes = []
    for r in rows[began:]:
        if r.get("kind") == "selfchange":
            d = r.get("data") or {}
            changes.append({k: d.get(k) for k in ("id", "status", "files", "reason", "commit") if k in d})
    phases = []
    for p in report.get("phases") or []:
        phases.append({"phase": p.get("phase"), "minutes": p.get("minutes"), "summary": p.get("summary"),
                       "kept": p.get("kept"), "cut_short": p.get("cut_short") or ""})
    return {"t": rows[at].get("t"), "day": rows[at].get("day"), "window": report.get("window"),
            "began": report.get("began"), "ended": report.get("ended"), "kept": report.get("kept"),
            "saved": report.get("saved"), "abandoned": report.get("abandoned"), "lost": report.get("lost"),
            "trained": report.get("trained"), "plan": report.get("plan"), "phases": phases,
            "teacher": report.get("teacher"),
            "growth": growth, "changes": changes, "rotation": rotation(report.get("plan"))}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the last night (``last_night``) of the record at ``--root`` as one JSON line."""
    parser = argparse.ArgumentParser(prog="python -m brain.console.nights", description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="research", help="the record's folder")
    args = parser.parse_args(argv)
    print(json.dumps({"night": last_night(_rows(Path(args.root)))}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
