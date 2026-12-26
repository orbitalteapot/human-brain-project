"""A made-up preregistered study, written through ``ResearchRecord``: the mirror mark
plan (``studies/mirror-mark/plan.toml``) registered, then its sessions as a protocol run
writes them, then blind coding by two or three researchers. For the tests, the worked
example in ``docs/research/rigour.md`` and anyone trying the tools without a living
entity. Nothing here is a measurement.

    from brain.research.synthetic_study import make_study
    info = make_study("scratch/research")          # 13 sessions, one ended by a welfare rule

Each session runs the three conditions in the protocol's order: a ``protocol.step`` row
starts a scenario, two seconds of state samples, the being's actions (touches to its
forehead drawn from a Poisson rate that is higher when the mirror shows the mark),
a few words, then the ``scenario`` row with the world's counts, and the protocol's marker.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import _rigour as rg
from .record import ResearchRecord

STUDY_DIR = Path(__file__).resolve().parents[2] / "studies" / "mirror-mark"
PLAN = STUDY_DIR / "plan.toml"
SCHEME = STUDY_DIR / "codes.toml"
PROTOCOL = "mirror-mark@1"
START = dt.datetime(2027, 2, 1, 8, 0, tzinfo=dt.timezone.utc).timestamp()
COMMIT = "5ynth371c0000000000000000000000000000000"
#: The three conditions, in the protocol's order: (mirror, mark, touch rate).
CONDITIONS = (("present", "visible", 3.0), ("covered", "visible", 0.3), ("present", "sham", 0.45))
REGISTRY = {
    "version": 1,
    "people": {
        "Anna": {"pseudonym": "R01", "role": "researcher", "withdrawn": None,
                 "consent": {"date": "2027-01-04", "text_version": "2", "recorded": ["words", "movement"]}},
        "Ben": {"pseudonym": "R02", "role": "researcher", "withdrawn": None,
                "consent": {"date": "2027-01-04", "text_version": "2", "recorded": ["words", "movement"]}},
        "Cleo": {"pseudonym": "R03", "role": "researcher", "withdrawn": None,
                 "consent": {"date": "2027-01-04", "text_version": "2", "recorded": ["words", "movement"]}},
        "Owner": {"pseudonym": "O01", "role": "owner", "consent": None, "withdrawn": None},
    },
}


class Clock:
    """The simulated clock the made-up study is written on: ``t``, moved forward by the
    writer."""

    def __init__(self, t: float):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t


def _condition(record: ResearchRecord, clock: Clock, rng: np.random.Generator, index: int, mirror: str,
               mark: str, rate: float, effect: float) -> int:
    """One condition: its step, two minutes lived, its scenario row; the touches made."""
    record.event("protocol.step", {"protocol": PROTOCOL, "index": 2 + 2 * index, "do": "scenario",
                                   "name": "mirror_mark", "args": {"mirror": mirror, "mark": mark, "minutes": 2}})
    shows = mirror == "present" and mark == "visible"
    touches = int(rng.poisson(rate * (effect if shows else 1.0)))
    when = sorted(rng.uniform(10, 110, touches).tolist())
    start = clock.t
    record.event("heard", {"text": f"Let's see: mirror {mirror}, mark {mark}.", "speaker": "Anna", "media": False},
                 who="Anna")                    # a researcher saying the condition aloud: coders must not read it
    looked = 0
    for second in range(0, 120, 2):
        clock.t = start + second
        looking = "mirror" if mirror == "present" and rng.random() < (0.55 if shows else 0.3) else "hall"
        looked += looking == "mirror"
        record.event("state", {"valence": round(float(0.1 + 0.2 * shows + rng.normal(0, 0.05)), 4),
                               "arousal": round(float(0.35 + 0.1 * shows + rng.normal(0, 0.04)), 4),
                               "place": "hall", "posture": "standing", "holding": "", "looking_at": looking,
                               "needs": {"rest": 0.9, "company": 0.3}}, who="entity", tick=second * 5)
        while when and when[0] <= second + 2:
            clock.t = start + when.pop(0)
            record.event("action", {"verb": "touch", "target": "self:forehead", "move": 0.0, "turn": 0.0,
                                    "guided": False}, who="entity")
        if second == 40 and mirror == "present":
            record.event("action", {"verb": "none", "target": "mirror", "move": 0.4, "turn": 0.2,
                                    "guided": False}, who="entity")
        if second == 60:
            clock.t = start + 61
            record.event("said", {"text": "red" if shows else "morning", "to": "", "kind": "thought"},
                         who="entity")
    clock.t = start + 120
    record.event("scenario", {"name": "mirror_mark", "args": {"mirror": mirror, "mark": mark, "minutes": 2},
                              "live": False, "fork": True, "asked": True,
                              "result": {"measures": {"mark_touches": float(touches), "saw_mark": float(looked if shows else 0),
                                                      "self_touches": float(touches), "ticks": 600.0}},
                              "summary": {"measures": {"mark_touches": float(touches)}}})
    clock.t = start + 121
    record.mark(f"condition {index + 1} done: mirror {mirror}, mark {mark}", who="Anna")
    clock.t = start + 125
    return touches


def write_session(record: ResearchRecord, clock: Clock, rng: np.random.Generator, number: int, name_study: bool,
                  effect: float = 1.0, welfare: bool = False, protocol: str = PROTOCOL,
                  study: str = "mirror-mark-2027a", digest: Optional[str] = None) -> Dict[str, Any]:
    """One session of the mirror mark protocol, as a fork's run writes it."""
    meta: Dict[str, Any] = {"fork": True, "run": number, "seed": 11}
    if digest:
        meta["digest"] = digest
    if name_study:
        meta["prereg"] = study
    sid = record.begin("Mirror mark test", protocol=protocol, participants=[{"name": "Anna", "role": "researcher"}],
                       learn=False, notes="Three conditions in the house.", live=False, who="Anna", meta=meta)
    clock.t += 1
    record.event("protocol.step", {"protocol": protocol, "index": 1, "do": "prompt",
                                   "text": "Watch it in the hall when it wakes."}, who="Anna")
    clock.t += 1
    record.event("heard", {"text": "Good morning, Ada.", "speaker": "Anna", "media": False}, who="Anna")
    clock.t += 3
    touches = []
    for index, (mirror, mark, rate) in enumerate(CONDITIONS):
        touches.append(_condition(record, clock, rng, index, mirror, mark, rate, effect))
        if welfare and index == 1:
            record.event("welfare", {"channel": "distress", "value": 0.82, "rule": "distress >= 0.6 for 30 s",
                                     "action": "end_sessions", "sessions": [sid]})
            clock.t += 1
            record.end(sid, reason="welfare: distress", who="")
            return {"id": sid, "touches": touches, "ended": "welfare"}
    clock.t += 5
    record.end(sid, reason="done", who="Anna")
    return {"id": sid, "touches": touches, "ended": "done"}


def make_study(root, sessions: int = 13, seed: int = 0, effect: float = 1.0, welfare_at: Optional[int] = 3,
               register: bool = True, coders: Sequence[str] = ("R01", "R02"), code: bool = True,
               coder_error: float = 0.03, resolver: Optional[str] = "R03", plan: Path = PLAN,
               scheme: Path = SCHEME) -> Dict[str, Any]:
    """Write the study under ``root``: the registry, the registration, ``sessions``
    sessions an hour apart (session ``welfare_at`` ended by a welfare rule; as the owner's
    welfare rule says, the next night's report follows it and the rest go on the next day), and, with
    ``code``, the segments prepared and judged by ``coders`` (each judgement wrong with
    probability ``coder_error``), the disagreements then settled by ``resolver`` (None:
    left open). Returns what was written."""
    from . import coding as cd
    from .prereg import register as register_plan

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "participants.json").write_text(json.dumps(REGISTRY, indent=1))
    rng = np.random.default_rng(seed)
    clock = Clock(START)
    registration = None
    if register:
        writer = rg.RowWriter(root, clock=clock)
        registration = register_plan(plan, root, who="R01", writer=writer, log=lambda text: None)
    digest = (rg.protocol_info(PROTOCOL) or rg.ProtocolInfo("", "", "", "")).sha256 or None
    written: List[Dict[str, Any]] = []
    later = 0.0                         # after a welfare stop, research resumes the next day
    for number in range(sessions):
        clock.t = START + later + 3600 * (number + 1)
        with ResearchRecord(root, clock=clock, provenance_of={"commit": COMMIT, "dirty": False}) as record:
            written.append(write_session(record, clock, rng, number + 1, name_study=number % 2 == 0, effect=effect,
                                         welfare=number == welfare_at, digest=digest))
            if number == welfare_at:
                # No research session may begin until after its next night (the owner's
                # welfare rule): the night's report, inside its night by the writer's clock
                # (03:00 in Oslo: 02:00 UTC in February), then the study goes on a day later.
                later = 86_400.0
                clock.t = START + later - 6 * 3600
                record.event("night", {"phase": "report", "summary": "the night after the welfare stop",
                                       "kept": True})
    out: Dict[str, Any] = {"root": root, "registration": registration, "sessions": written, "plan": plan,
                           "scheme": scheme}
    if code:
        clock.t = START + later + 3600 * (sessions + 2)
        writer = rg.RowWriter(root, clock=clock)
        prepared = cd.prepare(scheme, rg.Records(root), writer, who="R01", log=lambda text: None)
        state = cd.CodingIndex(root).schemes["mark-behaviour"]
        truth = {}
        for segment in state.segments.values():
            info = json.loads((root / "sessions" / f"{segment.session}.json").read_text())
            rows = rg.within(rg.session_rows(root, info), segment.start, segment.end)
            touches = sum(1 for r in rows if r["kind"] == "action" and r["data"].get("verb") == "touch")
            looks = sum(1 for r in rows if r["kind"] == "state" and r["data"].get("looking_at") == "mirror")
            truth[segment.id] = {"touches_mark": "yes" if touches else "no",
                                 "inspects_reflection": "yes" if looks >= 20 else "no",
                                 "forehead_touches": touches}
        flip = {"yes": "no", "no": "yes"}
        stable = [seg.id for seg in sorted(state.segments.values(), key=lambda seg: (seg.record, seg.start))]
        for coder in coders:
            for sid in stable:                   # the same mistakes for any segment ids
                clock.t += 7
                codes = dict(truth[sid])
                for key in ("touches_mark", "inspects_reflection"):
                    if rng.random() < coder_error:
                        codes[key] = flip[codes[key]]
                if rng.random() < coder_error:
                    codes["forehead_touches"] = max(0, codes["forehead_touches"] + int(rng.choice((-1, 1))))
                cd.judge(state, coder, sid, codes, root, writer)
        resolved = 0
        if resolver:
            state = cd.CodingIndex(root).schemes["mark-behaviour"]
            for code in state.scheme.codes:
                for disagreement in cd.reliability(state, code.id, draws=0).disagreements:
                    clock.t += 11
                    cd.resolve(state, resolver, disagreement.segment, {code.id: truth[disagreement.segment][code.id]},
                               root, writer, note="watched it again")
                    resolved += 1
        out.update(segments=len(prepared["segments"]), truth=truth, resolved=resolved)
    return out
