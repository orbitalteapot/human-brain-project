"""Rows written into the record from outside the living process, through its research API.

The life owns the record's writer lock, so a protocol run against it (``--live``) and the
battery run on a fork of its newest checkpoint (``brain/research/protocol.py``) write
their rows through the life's research API: ``POST /api/research/rows`` with
``{"kind", "data", "who", "tick", "request"}`` (``docs/research/contract.md`` §3). ``accept`` is what
that endpoint does with a body: only the kinds a protocol writes are taken, each checked
for its required field, and written with the record's own ``event``. Everything else the
API already has its own call for (sessions, markers, notes), or is the life's own to
write (what it heard, said, did and felt).

Standard library only, so the page server can import it cheaply.
"""

from __future__ import annotations

import re
from typing import Any, Dict

#: A row's request id (``request``): one delivery that may reach the record by more than one
#: road (``targets.Deliverer``) is written once (``record.ResearchRecord.event``).
REQUEST_ID = re.compile(r"[0-9a-f]{32}")

#: Kinds the API takes from a protocol or the battery, and the field each must carry.
KINDS: Dict[str, str] = {
    "scenario": "name",          # a world scenario a protocol ran: {"name", "args", "live", "result", "fork"}
    "measure": "name",           # a measurement: {"name", "version", "result", "fork", "provenance", ...}
    "protocol.step": "do",       # a protocol's step began: {"protocol", "index", "do", ...}
    "perturbation": "kind",      # an injection into a fork's workspace: {"kind", "stream", "phase", ...}
    "experiment": "id",          # a fork was made or run: {"id", "run", "source", "provenance"}
    "prereg": "study",           # a study's plan registered: {"study", "sha256", "text", ...} (rigour.md)
    "coding": "scheme",          # blind coding: segments sealed, judgements, resolutions (rigour.md)
    "household": "mode",         # a protocol set the household's mode: {"mode", "people", "room", "event",
                                 # "household", ...} (protocols.md, household.md)
}


class RowRefused(ValueError):
    """The body is not a row this API takes (a 400)."""


def accept(record, body: Dict[str, Any]) -> Dict[str, Any]:
    """Validate ``body`` and write it to ``record`` (a ``ResearchRecord``); the row."""
    if not isinstance(body, dict):
        raise RowRefused("a row is a JSON object: {\"kind\", \"data\", \"who\", \"tick\"}")
    kind = str(body.get("kind") or "")
    if kind not in KINDS:
        raise RowRefused(f"kind {kind!r} is not written through this call; it takes {sorted(KINDS)} "
                         f"(sessions, markers and notes have their own calls)")
    data = body.get("data")
    if not isinstance(data, dict):
        raise RowRefused("data must be a JSON object")
    if not data.get(KINDS[kind]):
        raise RowRefused(f"a {kind} row needs data.{KINDS[kind]}")
    tick = body.get("tick")
    if tick is not None and not isinstance(tick, int):
        raise RowRefused("tick must be an integer or absent")
    request = body.get("request")
    if request is not None and not (isinstance(request, str) and REQUEST_ID.fullmatch(request)):
        raise RowRefused("request must be an id of 32 hexadecimal digits, or absent")
    extra = {"request": request} if request else {}
    return record.event(kind, data, who=str(body.get("who") or ""), tick=tick, **extra)
