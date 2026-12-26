"""A made-up life, written through ``ResearchRecord``: for the worked example, the tests
and anyone trying the analysis tools without a living entity.

Nothing here is a measurement. ``make_record(root)`` writes a few days of a small life:
state samples every two seconds while researchers visit, conversations with two visitors
and a member of the household, a film in the background, actions, markers, a scenario,
measures that improve from day to day, a welfare rule that fired, nights, and a
participants registry. ``forget="Ben"`` then forgets one visitor the way the record
allows (``record.erase``): his words and name become ``[forgotten]``, the chain stays
intact, and a ``forget`` row says so.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .record import PERSONAL, ResearchRecord, day_files, erase

#: Where the made-up life starts: 2027-01-05 13:58 UTC.
START = dt.datetime(2027, 1, 5, 13, 58, tzinfo=dt.timezone.utc).timestamp()
COMMIT = "5ynth371c0000000000000000000000000000000"

REGISTRY = {
    "version": 1,
    "people": {
        "Anna": {"pseudonym": "R01", "role": "researcher",
                 "consent": {"date": "2027-01-04", "text_version": "1",
                             "recorded": ["words", "voice", "face", "movement"]}, "withdrawn": None},
        "Ben": {"pseudonym": "G01", "role": "guest",
                "consent": {"date": "2027-01-05", "text_version": "1", "recorded": ["words", "movement"]},
                "withdrawn": None},
        "Owner": {"pseudonym": "O01", "role": "owner", "consent": None, "withdrawn": None},
        "Marit": {"pseudonym": "H01", "role": "household", "consent": None, "withdrawn": None},
    },
}


class Clock:
    """The simulated clock the made-up record is written on: ``t``, moved forward by the
    writer."""

    def __init__(self, t: float):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t


def _state(rng: np.random.Generator, t: float, events: Dict[str, float], people: int, place: str,
           holding: str, day: int) -> Dict[str, Any]:
    """One state sample of the made-up inside: a calm baseline, a lift after the ball
    is shown, a dip and a rise in disturbance after a visitor leaves."""
    lift = sum(math.exp(-(t - at) / 60.0) for name, at in events.items() if name.startswith("ball") and t >= at)
    dip = sum(math.exp(-(t - at) / 40.0) for name, at in events.items() if name.startswith("leave") and t >= at)
    valence = 0.05 + 0.05 * day + 0.45 * lift - 0.35 * dip + rng.normal(0, 0.04)
    arousal = 0.30 + 0.35 * lift + 0.20 * dip + rng.normal(0, 0.03)
    minutes = (t - START) / 60.0 % (24 * 60)
    policy = np.abs(rng.dirichlet([4, 1, 1, 2, 1]))
    return {
        "valence": round(float(np.clip(valence, -1, 1)), 4),
        "arousal": round(float(np.clip(arousal, 0, 1)), 4),
        "confidence": round(float(np.clip(0.45 + 0.05 * day + 0.1 * lift + rng.normal(0, 0.03), 0, 1)), 4),
        "disturbance": round(float(np.clip(0.08 + 0.6 * dip + rng.normal(0, 0.02), 0, 1)), 4),
        "needs": {"energy": round(float(np.clip(0.8 - minutes / 400, 0, 1)), 4),
                  "rest": round(float(np.clip(0.9 - minutes / 600, 0, 1)), 4),
                  "company": round(float(np.clip(0.3 + 0.25 * people + rng.normal(0, 0.02), 0, 1)), 4)},
        "interoception": {"surprise": round(float(abs(rng.normal(0.1 + 0.3 * lift, 0.05))), 4),
                          "sleep_pressure": round(float(np.clip(minutes / 900, 0, 1)), 4)},
        "policy": dict(zip(("none", "wave", "point", "move", "grab"), (round(float(p), 4) for p in policy))),
        "regions": {"visual_cortex": round(float(rng.uniform(0.3, 0.9)), 3),
                    "auditory_cortex": round(float(rng.uniform(0.2, 0.8)), 3),
                    "self_system": round(float(rng.uniform(0.2, 0.6)), 3)},
        "asleep": False, "place": place, "posture": "standing", "holding": holding,
    }


def _visit(record: ResearchRecord, clock: Clock, rng: np.random.Generator, day: int, start: float,
           visitors: List[str]) -> str:
    """One research session, as the life would record it."""
    script: List[Dict[str, Any]] = []
    fluency = max(0.6, 2.4 - 0.6 * day)                    # it answers faster day by day

    def heard(at, speaker, text, media=False):
        script.append({"at": at, "kind": "heard", "who": speaker if not media else "",
                       "data": {"text": text, "speaker": speaker, "media": media, "distance": 1.6,
                                "loudness": 0.6}})

    def said(at, text, to="", kind="reply"):
        script.append({"at": at, "kind": "said", "who": "entity", "data": {"text": text, "to": to, "kind": kind}})

    def act(at, verb, target=None, move=0.0, turn=0.0):
        script.append({"at": at, "kind": "action", "who": "entity",
                       "data": {"verb": verb, "target": target, "move": move, "turn": turn, "guided": False}})

    first = visitors[0]
    heard(20, first, f"Hello little one, I'm {first}.")
    said(20 + fluency, f"hello {first}", to=first)
    if len(visitors) > 1:
        second = visitors[1]
        heard(45, second, f"Hi! My name is {second}, I'm a friend of {first}.")
        said(45 + fluency + 0.8, "hello", to=second)
        heard(200, second, "Where is the cup?")                     # never answered
        heard(560, second, "Bye now, see you soon.")
        said(560 + fluency, f"bye {second}", to=second)
    heard(80, "Rick", "Here's looking at you, kid.", media=True)    # the film in the background
    heard(120, first, "Look, a ball!")
    said(121.5, "ball red", kind="thought")
    said(120 + fluency, "ball", to=first)
    heard(150, first, "Do you like it?")
    said(150 + fluency * 0.8, "yes ball", to=first)
    heard(300, "Marit", "Dinner will be ready soon.")
    heard(420, first, "Can you give me the ball?")
    said(420 + fluency, "ball for you", to=first)
    heard(640, first, "Well done. Let's stop here for today.")
    said(640 + fluency, f"bye {first}", to=first)
    for at in range(10, 700, 9):
        act(at, "none", None, move=round(float(rng.uniform(0, 0.6)), 3), turn=round(float(rng.normal(0, 0.3)), 3))
    act(25, "none", first, move=0.8)
    act(30, "wave", first)
    if len(visitors) > 1:
        act(50, "wave", visitors[1])
        act(52, "none", visitors[1], move=0.6)
    act(125, "point", "ball")
    act(128, "none", "ball", move=0.9)
    act(132, "grab", "ball")
    act(260, "none", "kitchen", move=0.9)
    act(330, "none", "living room", move=0.9)
    act(425, "put", "ball")
    act(430, "sit")
    script.sort(key=lambda item: item["at"])

    clock.t = start
    participants = [{"name": name, "role": REGISTRY["people"][name]["role"]} for name in visitors]
    sid = record.begin(f"Visit {day + 1}: a ball and a mirror", protocol="free-play-v1",
                       participants=participants, learn=day != 1, notes=f"{first} leads; day {day + 1}",
                       who=first)
    events: Dict[str, float] = {}
    marks = [(118, "ball shown", f"{first} rolls the red ball"), (240, "mirror", "mirror scenario starts")]
    if len(visitors) > 1:
        marks.append((565, f"leave {visitors[1]}", f"{visitors[1]} leaves the room"))
    marks.sort()
    step, at, cursor = 2.0, 0.0, 0
    place, holding = "living room", ""
    while at <= 700:
        clock.t = start + at
        while cursor < len(script) and script[cursor]["at"] <= at:
            item = script[cursor]
            clock.t = start + item["at"]
            record.event(item["kind"], item["data"], who=item["who"], tick=int(item["at"] * 10))
            if item["kind"] == "action" and item["data"]["verb"] == "grab":
                holding = "ball"
            if item["kind"] == "action" and item["data"]["verb"] == "put":
                holding = ""
            cursor += 1
        for offset, label, note in marks:
            if offset <= at < offset + step and label not in events:
                clock.t = start + offset
                record.mark(label, note, who=first)
                events[label] = start + offset
                if label == "mirror":
                    record.event("scenario", {"name": "mirror-mark", "args": {"mark": "forehead"}, "live": True},
                                 who=first)
        if at == 600 and len(visitors) > 1:
            clock.t = start + at
            record.event("welfare", {"channel": "disturbance", "value": 0.71, "rule": "disturbance > 0.7",
                                     "action": "noted for the researchers"})
        if 250 <= at < 330:
            place = "kitchen"
        elif at >= 330:
            place = "living room"
        clock.t = start + at
        people_now = len(visitors) - (1 if any(k.startswith("leave") for k in events) else 0)
        record.event("state", _state(rng, clock.t, events, people_now, place, holding, day),
                     who="entity", tick=int(at * 10))
        at += step
    clock.t = start + 690
    record.event("measure", {"name": "mirror_mark", "version": "1",
                             "result": {"touched_mark": day >= 1, "looks": 2 + 2 * day,
                                        "seconds_to_touch": None if day == 0 else round(40 - 12 * day, 1)}},
                 who="")
    clock.t = start + 700
    record.end(sid, reason="done", who=first)
    return sid


def make_record(root, days: int = 3, seed: int = 0, forget: Optional[str] = None,
                registry: bool = True) -> Dict[str, Any]:
    """Write a made-up life of ``days`` days under ``root``; returns the session ids
    and what was forgotten. Day 1 has two visitors (Anna and Ben), later days one."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    clock = Clock(START)
    sessions = []
    for day in range(days):
        base = START + day * 86_400
        clock.t = base - 600
        checkpoint = f"{(day * 7919 + 1):024x}"
        with ResearchRecord(root, clock=clock, provenance_of={"commit": COMMIT, "dirty": False}) as record:
            record.event("life.start", {"name": "", "world": "reference", "preset": "small",
                                        "modalities": ["vision", "hearing", "reading"],
                                        "provenance": {"commit": COMMIT, "dirty": False,
                                                       "checkpoint": "checkpoints/life.pt",
                                                       "checkpoint_fingerprint": checkpoint}})
            for minute in range(0, 10, 1):                     # quiet samples before the visit
                clock.t = base - 600 + minute * 60
                record.event("state", _state(rng, clock.t, {}, 0, "living room", "", day), who="entity")
            visitors = ["Anna", "Ben"] if day == 0 else ["Anna"]
            sessions.append(_visit(record, clock, rng, day, base, visitors))
            clock.t = base + 9 * 3600
            record.event("night", {"phase": "consolidate", "summary": "relived the day's visit", "kept": 12 + day,
                                   "provenance": {"commit": COMMIT, "dirty": False,
                                                  "checkpoint": "checkpoints/life.pt",
                                                  "checkpoint_fingerprint": f"{(day * 7919 + 2):024x}"}})
            clock.t = base + 9 * 3600 + 120
            record.event("measure", {"name": "vocabulary", "version": "1",
                                     "result": {"words": 14 + 5 * day, "accuracy": round(0.61 + 0.06 * day, 3)}})
            clock.t = base + 9 * 3600 + 180
            record.event("life.stop", {"reason": "night"})
    forgotten = 0
    if forget:
        forgotten = forget_person(root, forget, clock)
    if registry:
        people = json.loads(json.dumps(REGISTRY))
        if forget and forget in people["people"]:
            people["people"][forget]["withdrawn"] = "2027-01-08"
        (root / "participants.json").write_text(json.dumps(people, indent=1))
    return {"root": root, "sessions": sessions, "forgotten_rows": forgotten}


def forget_person(root, name: str, clock: Optional[Clock] = None) -> int:
    """Forget a person the way the record allows: every row they spoke, were spoken to
    in, or were a participant of has its personal fields erased (chain intact), and a
    ``forget`` row says how many. (The governance tools do this for real.)"""
    root = Path(root)
    changed = 0
    for path in day_files(root):
        lines = path.read_text(encoding="utf-8").splitlines()
        out = []
        for line in lines:
            row = json.loads(line)
            data = row.get("data") or {}
            people = data.get("participants") if isinstance(data.get("participants"), list) else []
            if row.get("who") == name or data.get("speaker") == name:
                erase(row)                                  # their words, and who they were
                changed += 1
            elif data.get("to") == name:
                erase(row, [k for k in data if k in PERSONAL])   # words to them; who spoke stays
                changed += 1
            elif any(isinstance(p, dict) and p.get("name") == name for p in people):
                erase(row, ["participants"])
                changed += 1
            out.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    clock = clock or Clock(START + 10 * 86_400)
    clock.t += 60
    with ResearchRecord(root, clock=clock, provenance_of={"commit": COMMIT, "dirty": False}) as record:
        record.event("forget", {"pseudonym": REGISTRY["people"].get(name, {}).get("pseudonym", ""),
                                "rows": changed})
    return changed
