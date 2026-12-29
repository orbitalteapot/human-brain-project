"""Asking by confidence: how often it asks when it is unsure, against when it is sure.

The household gives it a life where asking the right person pays (``world/household_life.py``:
dinner's plan, what happened in a room it was not in, where something was put while it was
elsewhere). Whether its sense of how sure it is reaches what it does is measured here, from
the research record, and named **asking by confidence** (``MEASURE``). It is a measure of its
life, read by people; nothing trains on it (no night, no practice and no loss reads it).

What the record holds for it (``live_in_world.py`` writes both):

* ``state`` rows, sampled through its day (``--research-state-hz``), each with its measured
  ``confidence`` (its metacognition's, ``brain/selfhood/metacognition.py``): the moments it
  lived, unsure (below ``UNSURE``) or sure;
* ``said`` rows, each line it said with ``question`` (whether it was a question, by its form,
  ``is_question``) and its ``confidence`` when it said it.

``asking_by_confidence`` counts, for unsure moments and for sure ones, the moments, the lines
it said and the questions among them; its questions per hundred moments in each, and their
ratio (``ratio``: above 1, it asks more when unsure). The household's own log says whom it
asked and whether they knew (``asked`` events, ``world/household_life.py``)::

    python -m brain.research.asking                       # the record beside the checkpoints
    python -m brain.research.asking --root research --since 2027-01-01
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

#: The measure's name, as the record and the docs say it.
MEASURE = "asking_by_confidence"
#: Below this confidence it is unsure.
UNSURE = 0.5
_QUESTION_START = re.compile(
    r"^\s*(?:\w+\s*,\s*)?(?:what|where|who|whose|when|why|how|which|is|are|am|do|does|did|can|could|will|"
    r"would|shall|should)\b", re.IGNORECASE)


def is_question(text: Optional[str]) -> bool:
    """Whether a line it said is a question, by its form (as the household hears one,
    ``world/conversation.py``): it ends with a question mark or opens with a question word."""
    text = str(text or "").strip()
    return bool(text) and (text.endswith("?") or bool(_QUESTION_START.match(text)))


def _confidence(row: Dict[str, Any]) -> Optional[float]:
    value = (row.get("data") or {}).get("confidence")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if 0.0 <= value <= 1.0 else None


def asking_by_confidence(rows: Iterable[Dict[str, Any]], threshold: float = UNSURE) -> Dict[str, Any]:
    """The measure over record rows (``state`` and ``said``; any others are passed over): for
    ``unsure`` (confidence below ``threshold``) and ``sure`` moments, how many ``moments``,
    ``lines`` said, ``questions`` among them, ``per_100_moments`` and ``share_of_lines``; and
    ``ratio``, its questions per moment unsure over sure (None while either is not known)."""
    groups = {"unsure": {"moments": 0, "lines": 0, "questions": 0},
              "sure": {"moments": 0, "lines": 0, "questions": 0}}
    for row in rows:
        kind = row.get("kind")
        if kind not in ("state", "said"):
            continue
        confidence = _confidence(row)
        if confidence is None:
            continue
        group = groups["unsure" if confidence < threshold else "sure"]
        if kind == "state":
            group["moments"] += 1
            continue
        data = row.get("data") or {}
        if data.get("kind") not in (None, "speech", "reply") or "question" not in data:
            continue                                  # a thought or a draft is not said to anyone
        group["lines"] += 1
        group["questions"] += int(bool(data.get("question")))
    for group in groups.values():
        group["per_100_moments"] = (round(100.0 * group["questions"] / group["moments"], 3)
                                    if group["moments"] else None)
        group["share_of_lines"] = round(group["questions"] / group["lines"], 3) if group["lines"] else None
    unsure, sure = groups["unsure"]["per_100_moments"], groups["sure"]["per_100_moments"]
    ratio = round(unsure / sure, 3) if unsure is not None and sure else None
    return {"measure": MEASURE, "threshold": threshold, **groups, "ratio": ratio,
            "trained_on": False}


def from_record(root, start: Optional[float] = None, end: Optional[float] = None,
                threshold: float = UNSURE) -> Dict[str, Any]:
    """The measure over a research record's folder (``record.rows``), from ``start`` to
    ``end`` (Unix seconds) when given."""
    from .record import rows

    return asking_by_confidence(rows(Path(root), start=start, end=end, kinds=("state", "said")), threshold)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m brain.research.asking``: the measure over a record, as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path("research"), help="the research record's folder")
    parser.add_argument("--since", default=None, help="from this day (YYYY-MM-DD, UTC)")
    parser.add_argument("--threshold", type=float, default=UNSURE, help=f"unsure below this (default {UNSURE})")
    args = parser.parse_args(argv)
    start = (dt.datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp()
             if args.since else None)
    print(json.dumps(from_record(args.root, start=start, threshold=args.threshold), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
