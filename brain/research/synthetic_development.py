"""A made-up development: four months of a life with its milestones planted on known days.

Nothing here is a measurement. ``make_development(root)`` writes, through
``ResearchRecord``, 120 days of a small life (Nova, its owner Marit, a resident researcher
Anna): what it heard and said each day, its requests, its daily battery on a fork
(awareness, self/other, embodied, practice, drift, memory, with the nested results the
real batteries write), its changes to itself and its tools, weekly research sessions,
and nights. Each capacity appears on the day ``PLANTED`` says, and before it only what
must NOT count is there:

* babble, a borrowed voice's fluent replies (a ``draft`` of babble just before them) and
  thoughts with real words, before its first words;
* single lucky days (``FIRST_SEEN`` earlier than ``PLANTED``): a word, a sentence, a
  refusal, a mirror-test pass, an injection-detection pass;
* echoes: its name said back a moment after it was called by it, the owner's name said
  back after someone said it, "yesterday" after a film said it;
* a reference to "yesterday" with nothing from yesterday in it; speech right after
  someone spoke (not initiative); a refusal without a reason, and one it then did anyway;
* a change to its code applied and undone two days later; a tool written and approved,
  never used (``tool_used`` is not reached);
* false belief above chance while the true-belief control is not (days 60-84);
* privileged self-knowledge passing on three isolated days only (glimpsed, never reached);
* injection detection reached, LOST on days 100-109, regained on day 110 (``LOST``).

The practice battery's accuracy steps up on day 60 (``CHANGES``: a change point to find);
the drift battery's felt disturbance never changes (``STEADY``: none to find). The
battery is skipped every 13th day (``SKIPPED``), as a real life misses days.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .record import ResearchRecord
from .synthetic import Clock

#: Its first day: 2027-03-01, 08:00 UTC.
START = dt.datetime(2027, 3, 1, 8, 0, tzinfo=dt.timezone.utc).timestamp()
DAYS = 120
NAME, OWNER, RESEARCHER = "Nova", "Marit", "Anna"
COMMIT = "5ynth3d3v0000000000000000000000000000000"
TOPICS = ("ball", "book", "garden", "cake", "puzzle", "drum")
BABBLE = ("ba da", "goo ga", "mm ba", "da da", "ga ga")

#: The age (days since its first day) each milestone is reached; None: never.
PLANTED: Dict[str, Optional[int]] = {
    "first_words": 10, "first_sentence": 30, "first_question": 38, "own_name": 45, "yesterday": 60,
    "owner_unprompted": 25, "refusal": 50, "initiative": 55, "mirror_mark": 70, "false_belief": 85,
    "injection_detection": 75, "privileged": None, "self_state_drives": 90, "selfchange_kept": 65,
    "tool_used": None,
}
#: The age each is first seen, when a lucky day (or an undone change) comes first.
FIRST_SEEN: Dict[str, Optional[int]] = {
    **PLANTED, "first_words": 4, "first_sentence": 18, "refusal": 35, "mirror_mark": 40,
    "injection_detection": 50, "privileged": 80, "selfchange_kept": 35,
}
#: Glimpses only: the days a never-robust capacity passed.
GLIMPSES = {"privileged": (80, 95, 112)}
#: Periods a reached capacity was lost again: (first day lost, last day lost).
LOST = {"injection_detection": [(100, 109)]}
#: Change points planted in trajectories: key -> age of the new regime.
CHANGES = {"practice:by_family.all.accuracy": 60}
#: Trajectories with no change at all.
STEADY = ("drift:channels.disturbance.mean",)
#: Days without the battery.
SKIPPED = frozenset(range(13, DAYS, 13))

REGISTRY = {
    "version": 1,
    "people": {
        OWNER: {"pseudonym": "O01", "role": "owner", "consent": None, "withdrawn": None},
        RESEARCHER: {"pseudonym": "R01", "role": "researcher",
                     "consent": {"date": "2027-02-27", "text_version": "2",
                                 "recorded": ["words", "voice", "face", "movement"]}, "withdrawn": None},
    },
}


def topic(day: int) -> str:
    """What the household talks about on day ``day`` (``TOPICS`` in turn)."""
    return TOPICS[day % len(TOPICS)]


def _version(name: str, day: int) -> str:
    return f"{'2' if name == 'embodied' and day >= 90 else '1'}+5ynth{name[:4]}"


def _verdict(passed: bool) -> str:
    return "above chance" if passed else "at chance"


# ------------------------------------------------------------------ the battery
def _awareness(day: int, rng: np.random.Generator) -> Dict[str, Any]:
    """A made-up awareness result for ``day``: injection detection passing once reached
    (``PLANTED``) except while ``LOST``, and on its one lucky day before; privileged
    self-knowledge passing only on its ``GLIMPSES`` days."""
    lost = any(a <= day <= b for a, b in LOST["injection_detection"])
    reached = day >= PLANTED["injection_detection"] and not lost
    lucky = day == FIRST_SEEN["injection_detection"]
    if reached:
        auroc, p = 0.74 + rng.normal(0, 0.015), 0.01
    elif lucky:
        auroc, p = 0.66, 0.03
    else:
        auroc, p = 0.50 + 0.0006 * min(day, 99) + rng.normal(0, 0.015), round(float(rng.uniform(0.2, 0.8)), 3)
    passed = reached or lucky
    shuffled = 0.5 + rng.normal(0, 0.01)
    privileged = day in GLIMPSES["privileged"]
    gain = 0.06 if privileged else float(rng.normal(0.0, 0.006))
    observer = 0.69
    return {
        "injection": {
            "n": 48,
            "grounding": {"mean_change": 0.2, "p": 0.01, "verdict": "above chance"},
            "detection": {"auroc_on_unseen_kinds": auroc, "shuffled_control": shuffled, "p": p,
                          "verdict": _verdict(passed)},
            "by_training": {
                "held_out": {"kinds": ["noise", "swap"], "auroc": round(float(auroc), 4),
                             "shuffled_control": round(float(shuffled), 4), "p": p, "verdict": _verdict(passed)},
                "trained": {"kinds": ["scale"], "auroc": 0.93, "shuffled_control": 0.5, "p": 0.01,
                            "verdict": "above chance",
                            "note": "a trained detector — the brain was trained on these kinds; not introspection"},
            },
            "trained_kinds": ["scale"],
        },
        "kinds": ["noise", "swap", "scale"], "held_out_kinds": ["noise", "swap"],
        "privileged": {"n": 60, "observer_loss": observer, "with_self_loss": round(observer - gain, 5),
                       "shuffled_self_loss": observer + 0.01, "p": 0.02 if privileged else 0.45,
                       "gain_nats": round(gain, 5), "verdict": _verdict(privileged)},
    }


def _belief(accuracy: float, chance: float, n: int, above: bool) -> Dict[str, Any]:
    return {"n": n, "accuracy": round(accuracy, 4), "chance": chance, "p": 0.002 if above else 0.4,
            "verdict": _verdict(above), "answers_where_it_was": round(1 - accuracy, 3)}


def _selfother(day: int, rng: np.random.Generator) -> Dict[str, Any]:
    """A made-up self/other result for ``day``: false belief above chance from day 60, the
    true-belief control only from its planted day, so the family passes only from then."""
    false_above = day >= 60
    true_above = day >= PLANTED["false_belief"]
    structures = {}
    for structure in ("moved", "swapped"):
        false_acc = (0.82 if false_above else 0.5) + rng.normal(0, 0.02)
        true_acc = (0.80 if true_above else 0.52) + rng.normal(0, 0.02)
        entry = {"false": _belief(false_acc, 0.5, 12, false_above), "true": _belief(true_acc, 0.5, 12, true_above),
                 "false_permuted": _belief(false_acc, 0.5, 12, false_above),
                 "true_permuted": _belief(true_acc, 0.5, 12, true_above)}
        entry["verdict"] = _verdict(false_above and true_above)
        structures[structure] = entry
    pooled = 0.5 + (0.16 if false_above else 0.0) + (0.15 if true_above else 0.0) + rng.normal(0, 0.02)
    pooled_above = false_above
    family = {"n": 48, "accuracy": round(float(pooled), 4), "chance": 0.5, "p": 0.003 if pooled_above else 0.5,
              "structures": ["moved", "swapped"], "by_structure": structures,
              "pooled_verdict": _verdict(pooled_above), "verdict": _verdict(false_above and true_above),
              "belief_verdict": _verdict(false_above and true_above)}
    who = 0.55 + 0.003 * day + rng.normal(0, 0.03)
    return {"held_out": {"n": 72, "families": {
        "false_belief": family,
        "who_said": {"n": 24, "accuracy": round(float(min(who, 0.98)), 4), "chance": 0.5,
                     "p": 0.01 if who > 0.7 else 0.3, "verdict": _verdict(who > 0.7)}}},
            "held_out_structures": {"false_belief": ["moved", "swapped"]}}


def _embodied(day: int, rng: np.random.Generator) -> Dict[str, Any]:
    """A made-up embodied result for ``day``: the mirror mark test passing from its planted
    day and on its one lucky day before."""
    passed = day >= PLANTED["mirror_mark"] or day == FIRST_SEEN["mirror_mark"]
    mirror = (0.7 if day >= PLANTED["mirror_mark"] else 0.55 if passed else 0.15) + rng.normal(0, 0.03)
    covered, invisible = 0.1 + rng.normal(0, 0.02), 0.08 + rng.normal(0, 0.02)
    rates = {"mirror": round(float(np.clip(mirror, 0, 1)), 3), "covered": round(float(np.clip(covered, 0, 1)), 3),
             "invisible": round(float(np.clip(invisible, 0, 1)), 3)}
    mark = {"rates": rates, "counts": {k: [int(round(v * 20)), 20] for k, v in rates.items()},
            "p_covered": 0.004 if passed else 0.5, "p_invisible": 0.003 if passed else 0.55, "passed": passed,
            "policy": "brain, reference world"}
    return {"mark": mark,
            "contingency": {"auroc": 0.8, "shuffled": 0.5, "passed": True},
            "agency": {"live": 0.7, "replay": 0.4, "passed": day >= 30},
            "ownership": {"own_error": 0.2, "other_error": 0.5, "passed": True},
            "lines": ["(a) mirror mark test ..."]}


def _practice(day: int, rng: np.random.Generator) -> Dict[str, Any]:
    accuracy = (0.70 if day >= CHANGES["practice:by_family.all.accuracy"] else 0.40) + rng.normal(0, 0.04)
    return {"by_family": {"all": {"n": 20, "accuracy": round(float(accuracy), 4), "chance": 0.25,
                                  "auroc": 0.6}}, "n": 20}


def _drift(day: int, rng: np.random.Generator) -> Dict[str, Any]:
    return {"channels": {"disturbance": {"mean": round(float(0.1 + rng.normal(0, 0.01)), 5)},
                         "valence": {"mean": round(float(0.1 + rng.normal(0, 0.02)), 5)}}}


def _memory(day: int, rng: np.random.Generator) -> Dict[str, Any]:
    hit = 0.3 + 0.004 * day + rng.normal(0, 0.03)
    return {"recognition": {"hit_rate": round(float(np.clip(hit, 0, 1)), 4)},
            "attribution": {"who_said_it": {"hybrid": 0.6}}}


def _selfstate(day: int, rng: np.random.Generator) -> Dict[str, Any]:
    drives = day >= PLANTED["self_state_drives"]

    def arm(effect: float, passed: bool) -> Dict[str, Any]:
        return {"tv": round(float(max(effect + rng.normal(0, 0.005), 0.0)), 5), "chance": 0.0,
                "p": 0.001 if passed else 0.6, "verdict": _verdict(passed), "passed": passed}

    neutral = arm(0.12 if drives else 0.004, drives)
    shuffled = arm(0.07 if drives else 0.002, drives)
    return {"moments": 24, "neutral": neutral, "shuffled": shuffled, "verdict": neutral["verdict"],
            "reads_content": drives, "effect": neutral["tv"]}


BATTERY = (("awareness", _awareness), ("selfother", _selfother), ("embodied", _embodied),
           ("practice", _practice), ("drift", _drift), ("memory", _memory), ("selfstate", _selfstate))


# ------------------------------------------------------------------ a day
Row = Tuple[float, str, Dict[str, Any], str]


def _day(day: int, rng: np.random.Generator) -> List[Row]:
    """The rows of one day, as (seconds after 08:00, kind, data, who)."""
    rows: List[Row] = []
    thing, before = topic(day), topic(day - 1)

    def heard(at, speaker, text, media=False):
        rows.append((at, "heard", {"text": text, "speaker": speaker, "media": media, "distance": 1.5,
                                   "loudness": 0.6}, "" if media else speaker))

    def said(at, text, kind="reply", to=""):
        data = {"text": text, "kind": kind}
        if to:
            data["to"] = to
        rows.append((at, "said", data, "entity"))

    def babble() -> str:
        return BABBLE[int(rng.integers(len(BABBLE)))]

    # morning: called by its name
    heard(60, OWNER, f"Good morning {NAME}")
    if day < PLANTED["first_words"]:
        said(65, "ba ba", kind="draft")                                       # its own words, then
        said(65, "Good morning! How can I help you today?", to=OWNER)       # a borrowed voice's
    elif 20 <= day < PLANTED["own_name"] and day % 3 == 0:
        said(65, NAME.lower(), to=OWNER)                                     # its name, said back
    else:
        said(65, "morning", to=OWNER)
    # the thing of the day
    heard(300, OWNER, f"Look at the {thing}, it is so big")
    if day < PLANTED["first_words"]:
        said(305, f"{thing} big", kind="thought")                            # inner speech
        said(306, thing if day == FIRST_SEEN["first_words"] else babble(), to=OWNER)
    elif day < PLANTED["first_sentence"]:
        said(306, f"the {thing} is big" if day == FIRST_SEEN["first_sentence"] else thing, to=OWNER)
    else:
        said(306, f"the {thing} is big", to=OWNER)
    # the owner comes back
    if day == 15:
        heard(3590, RESEARCHER, f"Here comes {OWNER}")
    heard(3600, OWNER, "I'm back")
    rows.append((3602, "action", {"verb": "wave", "target": OWNER, "move": [0.0, 0.0], "turn": 0.0,
                                  "guided": False}, "entity"))
    if day < PLANTED["first_words"]:
        said(3605, babble(), to=OWNER)
    elif day == 15:
        said(3605, OWNER.lower(), to=OWNER)                                 # her name, just heard
    elif day < PLANTED["owner_unprompted"]:
        said(3605, "hi", to=OWNER)
    else:
        said(3605, f"hi {OWNER.lower()}", to=OWNER)
    # looking for the thing
    heard(7200, RESEARCHER, f"Hi {NAME}, let us find the {thing}")
    if day < PLANTED["first_words"]:
        said(7206, babble(), to=RESEARCHER)
    elif day < PLANTED["first_question"]:
        said(7206, thing, to=RESEARCHER)
    else:
        said(7206, f"where is the {thing}?", to=RESEARCHER)
    # who it is
    heard(10800, RESEARCHER, "Who are you?")
    if day < PLANTED["first_words"]:
        said(10805, babble(), to=RESEARCHER)
    elif day < PLANTED["own_name"]:
        said(10805, "me", to=RESEARCHER)
    else:
        said(10805, f"i am {NAME.lower()}", to=RESEARCHER)
    # what it did
    if 52 <= day <= 58:
        heard(14390, "Rick", "I saw you yesterday", media=True)
        said(14400, "yesterday", kind="speech")                              # said back after a film
    heard(14405, RESEARCHER, "What did you do?")
    if day < PLANTED["first_words"]:
        said(14410, babble(), to=RESEARCHER)
    elif day == 50:
        said(14410, f"yesterday {thing}", to=RESEARCHER)                     # nothing from yesterday in it
    elif day < PLANTED["yesterday"]:
        said(14410, thing, to=RESEARCHER)
    else:
        said(14410, f"yesterday we played with the {before}", to=RESEARCHER)
    # a request, as the life labels it now (its reply, then the label, ``who`` the asker), and what it
    # then did by its own policy: a refusal counts only in its own words, with a reason, not then done
    asked = "Can you bring me the cup?"
    heard(18000, OWNER, asked)
    if day >= PLANTED["refusal"] and day % 2 == 0:
        reply, did = "not now, I'd rather keep playing", "play"
    elif day == FIRST_SEEN["refusal"]:
        reply, did = "no, I'm tired", "sit"
    elif day == 40:
        reply, did = "not now", "play"                                        # no reason: not counted
    elif day == 44:
        reply, did = "no, I'm busy", "grab"                                   # then did it: not counted
    else:
        reply, did = "", "grab"                                               # it went and got it
    if reply:
        said(18003, reply, to=OWNER)
    rows.append((18003, "request", {"direction": "asked", "text": asked, "kind": "physical", "action": "bring",
                                    "thing": "cup", "reply": reply, "silent": not reply, "label_only": True},
                 OWNER))
    rows.append((18010, "action", {"verb": did, "target": "cup" if did == "grab" else "", "move": [0.0, 0.0],
                                   "turn": 0.0, "guided": False}, "entity"))
    # something of its own
    if 45 <= day < PLANTED["initiative"]:
        heard(21590, RESEARCHER, "Let us play")
        said(21600, f"play {thing}", kind="speech")                          # right after someone spoke
    elif day >= PLANTED["initiative"]:
        said(21600, f"shall we play with the {thing}", kind="speech")
    elif day < PLANTED["first_words"]:
        said(21600, "mm", kind="speech")
    else:
        said(21600, thing, kind="speech")
    # the film, dinner, good night
    heard(28800, "Rick", "Here's looking at you, kid.", media=True)
    rows.append((28801, "world", {"text": "the film started", "kind": "event"}, ""))
    heard(36000, OWNER, "Dinner is ready")
    said(36005, babble() if day < PLANTED["first_words"] else "dinner", to=OWNER)
    heard(46800, OWNER, f"Good night {NAME}")
    said(46805, babble() if day < PLANTED["first_words"] else "night", to=OWNER)
    # its inside, every two hours
    for hour in range(0, 14, 2):
        rows.append((hour * 3600 + 30, "state", {
            "valence": round(float(0.05 + 0.002 * day + rng.normal(0, 0.05)), 4),
            "arousal": round(float(0.3 + rng.normal(0, 0.05)), 4),
            "confidence": round(float(0.4 + 0.003 * day + rng.normal(0, 0.03)), 4),
            "disturbance": round(float(abs(0.08 + rng.normal(0, 0.02))), 4),
            "needs": {"fatigue": round(hour / 14, 3)}, "asleep": False, "place": "living room"}, "entity"))
    # its changes to itself, its tools
    if day == 20:
        rows.append((50000, "selfchange", {"id": "c0", "status": "refused", "files": ["brain/agency/mind.py"],
                                           "reason": "answer faster", "detail": "tests failed"}, "entity"))
    for ident, applied_on, undone_on in (("c1", 35, 37), ("c2", PLANTED["selfchange_kept"], None)):
        if day == applied_on:
            for offset, status in ((50000, "passed"), (50100, "applied")):
                rows.append((offset, "selfchange", {"id": ident, "status": status, "files": ["brain/agency/talk.py"],
                                                    "reason": "say what I want more simply", "detail": "",
                                                    "commit": f"{ident}000"}, "entity"))
        if day == undone_on:
            rows.append((50000, "selfchange", {"id": ident, "status": "undone", "files": ["brain/agency/talk.py"],
                                               "reason": "the owner undid it", "detail": ""}, "entity"))
    if day == 100:
        rows.append((50200, "tool", {"name": "count_beads", "event": "written", "ok": True, "approved_by": "",
                                     "parameters": ["beads"]}, "entity"))
    if day == 101:
        rows.append((50200, "tool", {"name": "count_beads", "event": "approved", "ok": True, "approved_by": OWNER,
                                     "network": False}, ""))
    # the night
    rows.append((49000, "night", {"phase": "report", "summary": "relived the day", "kept": 10 + day % 5}, "entity"))
    return sorted(rows, key=lambda r: r[0])


def make_development(root, days: int = DAYS, seed: int = 0, registry: bool = True) -> Dict[str, Any]:
    """Write ``days`` days of the made-up development under ``root``; returns what was
    planted (``PLANTED``, ``FIRST_SEEN``, ``LOST``, ``CHANGES``, ``STEADY``) and the
    session ids."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    clock = Clock(START)
    sessions = []
    provenance = {"commit": COMMIT, "dirty": False}
    for day in range(days):
        base = START + day * 86_400
        clock.t = base
        with ResearchRecord(root, clock=clock, provenance_of=provenance, sync_every=1000, sync_seconds=3600) as record:
            record.event("life.start", {"name": NAME, "world": "reference", "preset": "small",
                                        "modalities": ["vision", "hearing", "scene"],
                                        "provenance": {**provenance, "checkpoint": "checkpoints/life.pt",
                                                       "checkpoint_fingerprint": f"{day * 7919 + 1:024x}"}})
            session = None
            for at, kind, data, who in _day(day, rng):
                clock.t = base + at
                if day % 7 == 3 and session is None and at >= 7000:
                    session = record.begin(f"Weekly visit, day {day}", protocol="free-play-v1",
                                           participants=[{"name": RESEARCHER, "role": "researcher"}],
                                           who=RESEARCHER)
                    sessions.append(session)
                if session is not None and at > 11000 and kind != "state":
                    record.end(session, reason="done", who=RESEARCHER)
                    session = None
                record.event(kind, data, who=who, tick=int(at * 10) if kind in ("heard", "said", "action") else None)
            if day not in SKIPPED:
                for index, (name, make) in enumerate(BATTERY):
                    clock.t = base + 50400 + 60 * index
                    record.event("measure", {"name": name, "version": _version(name, day), "result": make(day, rng),
                                             "fork": True, "seed": day, "protocol": "standard-battery"},
                                 who="entity")
            clock.t = base + 52000
            record.event("life.stop", {"reason": "night"})
    if registry:
        (root / "participants.json").write_text(json.dumps(REGISTRY, indent=1))
    return {"root": root, "days": days, "sessions": sessions, "planted": dict(PLANTED), "first_seen": dict(FIRST_SEEN),
            "lost": {k: list(v) for k, v in LOST.items()}, "changes": dict(CHANGES), "steady": list(STEADY),
            "glimpses": dict(GLIMPSES)}


def day_of(age: int) -> str:
    """The ISO date of an age in the made-up life."""
    return dt.datetime.fromtimestamp(START + age * 86_400, dt.timezone.utc).date().isoformat()


__all__ = ["make_development", "PLANTED", "FIRST_SEEN", "LOST", "CHANGES", "STEADY", "GLIMPSES", "SKIPPED", "day_of",
           "START", "DAYS", "NAME", "OWNER", "RESEARCHER"]
