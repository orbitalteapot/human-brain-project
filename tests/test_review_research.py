"""Defects a correctness review of ``brain/research`` and ``brain/eval`` found, each
proved by a test that failed on the code as it was.

Every test here writes a small record of its own through ``ResearchRecord`` (or calls the
function under review directly) and checks one claim its docstring or the research docs
make.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

from brain.research import analysis as an  # noqa: E402
from brain.research import export as ex  # noqa: E402
from brain.research import record as rec  # noqa: E402


class Clock:
    """A clock a test sets by hand."""

    def __init__(self, t: float = 1_767_600_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _write(root: Path, rows, clock: Clock = None) -> Clock:
    """Rows ``(t, kind, data, who)`` appended to a record at ``root``."""
    clock = clock or Clock()
    base = clock.t
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        for t, kind, data, who in rows:
            clock.t = base + t
            record.event(kind, data, who=who)
    return clock


# ------------------------------------------------------------------ pseudonymised exports
def test_a_pseudonymised_export_hides_a_name_known_only_from_its_bonds(tmp_path):
    """A state row's ``bonds`` are keyed by the names it knows (``record.MAY_NAME``). A
    visitor nobody registered whose only trace in the exported window is that key must
    still get a U-number: no file of a pseudonymised export may hold their name."""
    root = tmp_path / "research"
    root.mkdir()
    (root / "participants.json").write_text(json.dumps(
        {"version": 1, "people": {"Anna": {"pseudonym": "R01", "role": "researcher", "consent": None,
                                           "withdrawn": None}}}))
    bonds = {"Anna": {"warmth": 0.4, "trust": 0.3}, "Quentin": {"warmth": 0.7, "trust": 0.6}}
    _write(root, [(1, "heard", {"text": "hello there", "speaker": "Anna"}, "Anna"),
                  (2, "state", {"valence": 0.1, "bonds": bonds}, "entity")])
    data = an.load(root)
    out = tmp_path / "export"
    body = ex.export(data, out, parquet=False)
    for path in sorted(out.iterdir()):
        assert "Quentin" not in path.read_text(encoding="utf-8"), path.name
    states = pd.read_csv(out / "states.csv")
    assert any(c.startswith("bonds.U01") for c in states.columns)
    assert body["registry"]["unregistered_names_replaced"] == 1


# ------------------------------------------------------------------ withdrawal
def test_withdrawing_forgets_the_nicknames_the_registry_lists(tmp_path):
    """A registry entry may list ``aliases`` (nicknames: ``export.Pseudonymiser`` replaces
    them as the person's names). Withdrawing forgets the person by every name they were
    known by: rows that name them by a nickname are forgotten too, the nickname is kept
    nowhere in clear in the registry, and a session that names them by it is refused."""
    import time

    from brain.research import governance as gov
    from brain.research import participants as parts

    root = tmp_path / "research"
    registry = parts.Registry.at(root)
    registry.add("Anna", "researcher", consent_date="2027-01-04", text_version="2")
    registry.people["Anna"]["aliases"] = ["Annie"]
    registry.save()
    clock = Clock(time.time() - 3600)
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        clock.t += 1
        record.event("heard", {"text": "it is me, Annie, back with my blue umbrella from Bergen",
                               "speaker": "Annie"}, who="Annie")
        clock.t += 1
        record.event("said", {"text": "hello Annie", "to": "Annie", "kind": "reply"}, who="entity")
    report = gov.forget_person("Anna", gov.Stores(record=root, checkpoint=None, household=None, journal=None),
                               log=lambda line: None)
    assert report.finished
    for path in sorted((root / "days").glob("*.jsonl")):
        assert "Annie" not in path.read_text(encoding="utf-8"), path.name
        assert "umbrella" not in path.read_text(encoding="utf-8"), path.name
    assert "Annie" not in (root / "participants.json").read_text(encoding="utf-8")
    assert rec.verify(root).ok
    with pytest.raises(rec.ParticipantRefused):
        rec.check_participants(root, [{"name": "Annie", "role": "researcher"}])
