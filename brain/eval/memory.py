"""The memory battery: does it remember, exactly, for how long, and whom — against controls.

Five measures, each on a simulated life written through the same hooks a real one goes
through (``LifeMemory.heard`` / ``observe``), on a simulated clock, with its controls:

``forgetting``   facts its owner told it N minutes, hours, days ago, buried in a life of
                 other talk (other people saying near-identical things, the owner
                 saying other things): is the top recall *exactly* the sentence the
                 owner said? Per delay — a forgetting curve; the target is flat.
                 Controls: no memory; a recent transcript only (the last 200 utterances,
                 like a language model's context window); meaning only (no words, names
                 or times — the ablation).
``attribution``  several people say similar things about the same objects: "what did
                 Tobias say about the ball?" and "who said the ball is in the box?".
                 Control: the same recall blind to who spoke.
``where``        things are moved about the house all day, sometimes in its view: "where
                 is the cup?" scored against its own last observation (what it can know)
                 and against the truth. Control: no memory (each thing where it usually
                 lives).
``recognition``  synthetic voices (``brain/eval/voices.py``): each person met once
                 (introduced by name, two utterances), again with a name (calibration),
                 then a third time by voice alone: hit rate, wrongly merged, wrongly split;
                 strangers and sound-alikes (siblings) as false alarms. Controls: no
                 memory; the threshold frozen at its prior (no calibration). Also the
                 owner enrolled before birth, recognised by voice alone on day 0.
                 ``voice=``: ``signature`` (the classic one, ``voice.py``), ``model``
                 (voice prints from a speaker model — the tiny random stand-in unless
                 ``--speaker-model`` names a real one: plumbing only, a random model
                 recognises no one), ``published`` (embeddings drawn at the chosen
                 model's published error rate — the prints' decision rules on that
                 accuracy, not the model, not real voices; strangers only).
``latency``      query time at 1M and 10M rows on CPU, meaning (coarse index and exact),
                 words, person-in-a-time-window, and a whole question end to end; and the
                 coarse index's agreement with exact search.

``run_battery(quick=True)`` takes well under a minute (``/memory`` in ``talk.py``);
``python -m brain.eval.memory`` runs the full battery, ``--latency`` the large logs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..memory.recollection import LifeMemory
from . import voices

DAY = 86400.0
#: Monday 5 January 2026, 08:00 local time: where simulated lives begin.
START = dt.datetime(2026, 1, 5, 8, 0).timestamp()

PEOPLE = ("Marit", "Tobias", "Ingrid", "Jonas", "Ruth")
OBJECTS = ("ball", "cup", "book", "key", "lamp", "apple", "scarf", "phone", "torch", "map",
           "kettle", "basket", "brush", "candle", "spoon", "box")
CONTAINERS = ("drawer", "cupboard", "garden shed", "blue pot", "red tin", "car", "attic",
              "bathroom", "hall closet", "desk", "fridge", "bag", "shelf", "oven", "garage")
COLOURS = ("green", "yellow", "purple", "orange", "silver", "golden", "striped", "spotted")
RELATIONS = ("sister", "brother", "mother", "father", "cousin", "friend", "neighbour", "boss")
FOODS = ("peanuts", "shellfish", "strawberries", "milk", "eggs", "wheat", "celery", "mustard")
CATEGORIES = ("film", "song", "colour", "book", "season", "flower", "game", "city")
VALUES = ("Alien", "Vertigo", "Paris", "autumn", "tulips", "chess", "Lisbon", "Moby Dick",
          "Heroes", "teal", "Ran", "Kyoto", "winter", "poppies", "go", "Persuasion")
CHATTER = ("the weather is turning", "did you see the birds this morning", "the tea is ready",
           "I think it will rain later", "the garden needs water", "what a long day",
           "let's tidy up a bit", "the fire is warm", "I'm going for a walk", "dinner smells good",
           "the window is open", "can you hear the wind", "the bus was late again",
           "we should buy more bread", "the radio is too loud", "I found a feather outside")


class Clock:
    """The simulated clock a test life runs on: ``t`` seconds since the epoch, moved forward
    by the test, read by ``LifeMemory`` as its ``clock``."""

    def __init__(self, start: float = START):
        self.t = float(start)

    def __call__(self) -> float:
        return self.t


def _life_folder(root: Optional[Path], prefix: str) -> Path:
    """A new folder for one simulated life: inside ``root`` when the caller gives one (made
    if missing), else in the system's temporary folder. The measure removes this folder when
    it is done, and only this one: ``root`` and whatever else is in it are the caller's."""
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root or None))


def _life(root: Path, clock: Clock, block: int = 65_536) -> LifeMemory:
    return LifeMemory(root, clock=clock, block=block)


def _facts(rng: np.random.Generator, count: int) -> List[Dict[str, str]]:
    """Distinct facts the owner tells it, each with the question that asks for it, and a
    near-identical version someone else says (the hard distractor)."""
    out, used = [], set()
    while len(out) < count:
        kind = int(rng.integers(5))
        if kind == 0:
            thing, place, other = rng.choice(OBJECTS), *rng.choice(CONTAINERS, 2, replace=False)
            colour = rng.choice(COLOURS)
            fact = (f"The {colour} {thing} is in the {place}.", f"Where did I say the {colour} {thing} is?",
                    f"The {colour} {thing} is in the {other}.")
        elif kind == 1:
            relation, food, other = rng.choice(RELATIONS), *rng.choice(FOODS, 2, replace=False)
            fact = (f"My {relation} is allergic to {food}.", f"What is my {relation} allergic to?",
                    f"My {relation} is allergic to {other}.")
        elif kind == 2:
            category, value, other = rng.choice(CATEGORIES), *rng.choice(VALUES, 2, replace=False)
            fact = (f"My favourite {category} is {value}.", f"What is my favourite {category}?",
                    f"My favourite {category} is {other}.")
        elif kind == 3:
            thing, colour = rng.choice(OBJECTS), rng.choice(COLOURS)
            code, other = rng.integers(1000, 9999, 2)
            fact = (f"The code for the {colour} {thing} lock is {code}.",
                    f"What did I tell you the code for the {colour} {thing} lock is?",
                    f"The code for the {colour} {thing} lock is {other}.")
        else:
            relation, value, other = rng.choice(RELATIONS), *rng.choice(VALUES, 2, replace=False)
            fact = (f"My {relation}'s nickname is {value}.", f"What is my {relation}'s nickname?",
                    f"My {relation}'s nickname is {other}.")
        if fact[1] in used:
            continue
        used.add(fact[1])
        out.append({"said": fact[0], "question": fact[1], "decoy": fact[2]})
    return out


def _owner(life: LifeMemory, name: str = "Alex") -> str:
    return life.people.enrol_owner(name).pid


def _chatter(life: LifeMemory, clock: Clock, rng: np.random.Generator, until: float,
             per_day: float, speakers: Sequence[str], things: Sequence[str] = OBJECTS) -> None:
    """A life of other talk and moments until ``until``, ``per_day`` rows a day."""
    step = DAY / max(per_day, 1e-9)
    while clock.t + step < until:
        clock.t += float(rng.exponential(step))
        if clock.t >= until:
            break
        roll = rng.random()
        if roll < 0.55:
            words = list(rng.choice(CHATTER, 1)) + [str(rng.choice(things)), str(rng.choice(VALUES))]
            life.heard(str(rng.choice(speakers)), f"{words[0]}, and the {words[1]} reminds me of {words[2]}.")
        elif roll < 0.75:
            life.write({"k": "scene", "thing": str(rng.choice(OBJECTS)),
                        "where": f"on the {rng.choice(('table', 'counter', 'sofa', 'shelf'))}",
                        "text": "something moved"})
        elif roll < 0.9:
            life.write({"k": "event", "text": f"you picked up the {rng.choice(OBJECTS)}"})
        else:
            life.write({"k": "feel", "text": f"I felt {rng.choice(('calm', 'good', 'tired', 'hungry'))}"})
    clock.t = max(clock.t, until)


# ------------------------------------------------------------------ forgetting
def forgetting(delays: Sequence[float] = (60, 3600, DAY, 7 * DAY, 30 * DAY), facts_per_delay: int = 8,
               per_day: float = 600, window: int = 200, seed: int = 0,
               root: Optional[Path] = None) -> Dict[str, object]:
    """The forgetting curve. Facts its owner tells it are scheduled at each delay before the
    end of a simulated life, each followed within a minute by someone else saying a
    near-identical decoy, and buried in ``per_day`` rows of other talk and moments. At the
    end each fact's question is asked as the owner, and the top recall scores only if it is
    exactly the owner's sentence. Per delay: the share recalled by its memory, by a recent
    transcript only (the last ``window`` utterances), by meaning only, and with no memory (0
    by construction). The life is built in a folder of its own (``_life_folder``: inside
    ``root`` when given), removed afterwards."""
    rng = np.random.default_rng(seed)
    folder = _life_folder(root, "forgetting-")
    clock = Clock()
    life = _life(folder, clock)
    owner = _owner(life)
    span = max(delays) + DAY
    end = START + span
    facts = _facts(rng, facts_per_delay * len(delays))
    schedule = []
    for i, delay in enumerate(delays):
        for j in range(facts_per_delay):
            fact = facts[i * facts_per_delay + j]
            # Told up to half its delay (at most 5 minutes) earlier than the delay says, so facts of
            # one delay are not told all at one moment.
            schedule.append((end - delay - float(rng.uniform(0, min(delay, 600) * 0.5)), fact, delay))
    schedule.sort(key=lambda item: item[0])
    others = [p for p in PEOPLE]
    for when, fact, _ in schedule:
        _chatter(life, clock, rng, when, per_day, others + ["Alex"])
        clock.t = when
        life.heard("you", fact["said"])                               # the owner, typing
        clock.t += float(rng.uniform(5, 40))
        life.heard(str(rng.choice(others)), fact["decoy"])            # near-identical, not theirs
    _chatter(life, clock, rng, end, per_day, others + ["Alex"])
    heard_rows = life.log.postings("k:heard")
    recent = heard_rows[-window:]

    curve: Dict[str, Dict[str, float]] = {}
    for delay in delays:
        mine = [f for _, f, d in schedule if d == delay]
        # No memory recalls nothing: that control is 0 by construction, kept for the table.
        scores = {"hybrid": 0, "recent_only": 0, "meaning_only": 0, "no_memory": 0}
        for fact in mine:
            for name, options in (("hybrid", {}), ("recent_only", {"within": recent}),
                                  ("meaning_only", {"mode": "meaning"})):
                hits = life.recall(fact["question"], k=1, asker=owner, **options)
                scores[name] += int(bool(hits) and hits[0].get("text") == fact["said"])
        curve[_label(delay)] = {k: round(v / len(mine), 3) for k, v in scores.items()}
    result = {"delays": [_label(d) for d in delays], "curve": curve,
              "facts": len(schedule), "rows": len(life.log), "window": window,
              "simulated_days": round(span / DAY, 1)}
    life.close()
    shutil.rmtree(folder, ignore_errors=True)
    return result


def _label(seconds: float) -> str:
    for unit, size in (("d", DAY), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{seconds / size:g}{unit}"
    return f"{seconds:g}s"


# ------------------------------------------------------------------ attribution
def attribution(objects: int = 10, seed: int = 1, per_day: float = 400,
                root: Optional[Path] = None, deadline: Optional[float] = None,
                limit: Optional[int] = None) -> Dict[str, object]:
    """Who said what. ``deadline`` (``time.monotonic()``): looked at before every statement
    it is asked about, as the night's survey does between its items; ``limit``: ask about
    the first so many only. ``outcomes``: per statement asked, in order, whether "who said
    it" named the speaker (1/0), the item a survey pairs before and after on. The life is
    built in a folder of its own (inside ``root`` when given), removed afterwards."""
    rng = np.random.default_rng(seed)
    folder = _life_folder(root, "attribution-")
    clock = Clock()
    life = _life(folder, clock)
    _owner(life)
    trials = []
    speakers = list(PEOPLE[:3])
    asked = [str(t) for t in rng.choice(OBJECTS, objects, replace=False)]
    # Their other talk is about other things: what each said about these is one sentence.
    other = [t for t in OBJECTS if t not in asked] or ["weather"]
    for thing in asked:
        places = rng.choice(CONTAINERS, len(speakers), replace=False)
        for speaker, place in zip(speakers, places):
            _chatter(life, clock, rng, clock.t + float(rng.uniform(600, 4 * 3600)), per_day,
                     list(PEOPLE), things=other)
            text = f"I think the {thing} is in the {place}."
            life.heard(speaker, text)
            trials.append({"speaker": speaker, "thing": str(thing), "place": str(place), "text": text})
    _chatter(life, clock, rng, clock.t + DAY, per_day, list(PEOPLE), things=other)
    what = {"hybrid": 0, "speaker_blind": 0}
    who = {"hybrid": 0, "chance": 0}
    outcomes: List[float] = []
    for trial in trials[:len(trials) if limit is None else max(int(limit), 0)]:
        if deadline is not None and time.monotonic() >= deadline:
            break
        question = f"What did {trial['speaker']} say about the {trial['thing']}?"
        hits = life.recall(question, k=1)
        what["hybrid"] += int(bool(hits) and hits[0].get("text") == trial["text"])
        blind = life.recall(f"What about the {trial['thing']}?", k=1)
        what["speaker_blind"] += int(bool(blind) and blind[0].get("text") == trial["text"])
        hits = life.recall(f"Who said the {trial['thing']} is in the {trial['place']}?", k=1)
        right = int(bool(hits) and hits[0].get("name") == trial["speaker"])
        who["hybrid"] += right
        outcomes.append(float(right))
        who["chance"] += int(rng.choice(speakers) == trial["speaker"])
    n = len(outcomes)
    result = {"trials": n, "what_did_X_say": {k: round(v / max(n, 1), 3) for k, v in what.items()},
              "who_said_it": {k: round(v / max(n, 1), 3) for k, v in who.items()}, "rows": len(life.log),
              "speakers": len(speakers), "outcomes": outcomes}
    life.close()
    shutil.rmtree(folder, ignore_errors=True)
    return result


# ------------------------------------------------------------------ where is it
def where(things: int = 8, moves: int = 120, seen_share: float = 0.6, seed: int = 2,
          root: Optional[Path] = None, trials: int = 1) -> Dict[str, object]:
    """Things moved about all day by others; it sees a move only when it is looking.
    ``trials`` lives (seeds ``seed``, ``seed + 1``, ...), averaged, each in a folder of its
    own (inside ``root`` when given), removed afterwards."""
    if trials > 1:
        runs = [where(things, moves, seen_share, seed + i, root) for i in range(trials)]
        keys = [k for k, v in runs[0].items() if isinstance(v, float) and k != "moves_seen_share"]
        return {**runs[0], **{k: round(float(np.mean([r[k] for r in runs])), 3) for k in keys},
                "rows": sum(r["rows"] for r in runs), "trials": trials}
    from world.api import Body, Observation, Seen

    rng = np.random.default_rng(seed)
    folder = _life_folder(root, "where-")
    clock = Clock()
    life = _life(folder, clock)
    supports = ("table", "counter", "sofa", "shelf", "desk", "bed", "basket", "box", "sink", "bench")
    names = list(rng.choice([o for o in OBJECTS if o not in supports], things, replace=False))
    home = {t: str(rng.choice(supports)) for t in names}
    truth = dict(home)
    believed: Dict[str, str] = {}

    def look(at: Sequence[str]) -> None:
        seen = [Seen(id="sink", kind="sink", distance=2.0)]
        for thing in at:
            key = "in" if truth[thing] in ("basket", "box", "sink") else "on"
            seen.append(Seen(id=thing, kind=thing, distance=1.5, state={key: truth[thing]}))
            believed[thing] = truth[thing]
        life.observe(Observation(agent="Kit", tick=0, clock=12.0, day=1, seen=seen, body=Body()))

    look(names)                                    # the morning: everything where it lives
    for _ in range(moves):
        clock.t += float(rng.uniform(60, 600))
        thing = str(rng.choice(names))
        truth[thing] = str(rng.choice([s for s in supports if s != truth[thing]]))
        if rng.random() < seen_share:
            look([thing])
        else:
            look([])                               # it was looking elsewhere
    scores = {"vs_own_observation": 0, "vs_truth": 0, "no_memory_vs_truth": 0,
              "no_memory_vs_own_observation": 0}
    for thing in names:
        hits = life.recall(f"Where is the {thing}?", k=1)
        answer = str(hits[0].get("where", "")).split()[-1] if hits else ""
        scores["vs_own_observation"] += int(answer == believed[thing])
        scores["vs_truth"] += int(answer == truth[thing])
        scores["no_memory_vs_truth"] += int(home[thing] == truth[thing])
        scores["no_memory_vs_own_observation"] += int(home[thing] == believed[thing])
    result = {"things": things, "moves": moves, "moves_seen_share": seen_share,
              **{k: round(v / things, 3) for k, v in scores.items()},
              "rows": len(life.log)}
    life.close()
    shutil.rmtree(folder, ignore_errors=True)
    return result


# ------------------------------------------------------------------ recognition
# >>> speaker: the cue a voice gives, by the battery's ``voice`` mode
def _voice(mode: str, rng: np.random.Generator, encoder=None, published=None):
    """``speak(speaker, when) -> {cue: vector}`` for a voice mode (see the module
    docstring), and a description of what produced the cues."""
    from ..memory.voice import signature

    if mode == "signature":
        def speak(speaker, when):
            found = signature(voices.utterance(speaker, rng))
            return {"voice": found} if found is not None else {}
        return speak, "signature"
    if mode == "model":
        from ..memory.voiceprint import embed_with

        if encoder is None:
            from ..regions.frozen import build_encoder, speaker_stand_in_spec

            encoder = build_encoder(speaker_stand_in_spec())

        def speak(speaker, when):
            found = embed_with(encoder, voices.utterance(speaker, rng))
            return {found[0]: found[1]} if found is not None else {}
        name = encoder.spec.get("name") or "stand-in (random: plumbing only)"
        return speak, f"speaker model {name} ({encoder.digest()})"
    if mode == "published":
        published = published or voices.PublishedEmbeddings(seed=int(rng.integers(1 << 30)))

        def speak(speaker, when):              # each hour of the clock is another sitting
            return {"speaker:published-eer": published(speaker, int(when // 3600))}
        return speak, f"embeddings at the published {voices.PUBLISHED_EER:.2%} EER (simulated)"
    raise ValueError(f"voice must be signature, model or published, not {mode!r}")
# <<< speaker


def recognition(people: int = 16, strangers: int = 16, lookalikes: int = 16, seed: int = 3,
                frozen: bool = False, first_utterances: int = 2, voice: str = "signature",
                encoder=None) -> Dict[str, object]:
    """People met once by voice, then recognised by voice alone (no names)."""
    from ..memory.people import PeopleMemory

    rng = np.random.default_rng(seed)
    memory = PeopleMemory()
    if frozen:
        for calibration in memory.calibration.values():
            calibration.frozen = True
        memory.prints.frozen = True                                       # speaker
    speak_as, made_by = _voice(voice, rng, encoder)                       # speaker
    if voice == "published":
        lookalikes = 0             # nothing is published about relatives: no simulation
    clock = START
    cast = [voices.random_speaker(rng) for _ in range(people)]
    names = [f"Person{i:02d}" for i in range(people)]
    truth: Dict[str, str] = {}                     # record pid -> true name(s)

    def speak(speaker, n=1):
        return speak_as(speaker, clock)

    def meet(cue, name="", when=0.0):
        return memory.perceive(cue, name=name, when=when)

    for name, speaker in zip(names, cast):             # meeting 1: introduced, by name
        clock += 3600
        for _ in range(first_utterances):
            found = meet(speak(speaker), name, clock)
            truth.setdefault(found.person.pid, set()).add(name)
    for name, speaker in zip(names, cast):             # meeting 2: "it's Marit again"
        clock += DAY / people
        found = meet(speak(speaker), name, clock)
        truth.setdefault(found.person.pid, set()).add(name)
    events = [("known", i) for i in range(people)] + [("stranger", i) for i in range(strangers)] \
        + [("lookalike", i) for i in range(lookalikes)]
    order = rng.permutation(len(events))
    counts = {"hit": 0, "wrong_merge": 0, "split": 0, "stranger_false_alarm": 0,
              "lookalike_false_alarm": 0, "known": 0, "stranger": 0, "lookalike": 0}
    for index in order:
        kind, i = events[index]
        clock += DAY / 4
        if kind == "known":
            cue = speak(cast[i])
        elif kind == "stranger":
            cue = speak(voices.random_speaker(rng))
        else:
            cue = speak(voices.lookalike(cast[i % people], rng))
        if not cue:
            continue
        counts[kind] += 1
        found = memory.identify(cue)
        if kind == "known":
            if found.person is None:
                counts["split"] += 1
            elif names[i] in truth.get(found.person.pid, ()):
                counts["hit"] += 1
            else:
                counts["wrong_merge"] += 1
        elif found.person is not None:
            counts[f"{kind}_false_alarm"] += 1
        memory.perceive(cue, when=clock)               # the meeting is kept either way
    records_with_two = sum(1 for names_ in truth.values() if len(names_) > 1)
    known = max(counts["known"], 1)
    space = next((c for c in memory.prints.calibration if memory.prints.known(c)), None)
    threshold = (memory.prints.threshold(space) if space is not None       # speaker
                 else memory.calibration["voice"].threshold)
    calibration = memory.prints.calibration[space] if space is not None else memory.calibration["voice"]
    return {
        "voice": voice, "made_by": made_by,                               # speaker
        "people": people, "first_meeting_utterances": first_utterances,
        "hit_rate": round(counts["hit"] / known, 3),
        "wrong_merge_rate": round(counts["wrong_merge"] / known, 3),
        "split_rate": round(counts["split"] / known, 3),
        "stranger_false_alarm": round(counts["stranger_false_alarm"] / max(counts["stranger"], 1), 3),
        "lookalike_false_alarm": (round(counts["lookalike_false_alarm"] / max(counts["lookalike"], 1), 3)
                                  if counts["lookalike"] else None),
        "records_merging_two_people_at_meeting_2": records_with_two,
        "threshold": round(threshold, 3),
        "calibrated_on": [len(calibration.genuine), len(calibration.impostor)],
        "frozen": frozen,
    }


def owner_day_zero(trials: int = 8, seed: int = 4, voice: str = "signature",
                   encoder=None) -> Dict[str, object]:
    """Its owner enrolled before birth from a 12 s sample, then heard on day 0 by voice
    alone, among strangers. ``voice``: as ``recognition`` — ``model`` enrols and hears
    through a speaker model (``encoder``; the random stand-in by default, plumbing
    only), with the made-up voices enrolment scores for its sanity floor; ``published``
    draws the embeddings at the published error rate (enrolment one sitting, day 0
    another)."""
    from ..memory.people import PeopleMemory
    from ..memory.voice import signature

    rng = np.random.default_rng(seed)
    hits = false_alarms = strangers = 0
    embed, who = None, {}
    made_up = voices.made_up_voices() if voice in ("model", "published") else []
    if voice == "model":                                                  # speaker
        from ..memory.voiceprint import embed_with

        if encoder is None:
            from ..regions.frozen import build_encoder, speaker_stand_in_spec

            encoder = build_encoder(speaker_stand_in_spec())

        def embed(audio, rate=voices.RATE):
            return embed_with(encoder, audio, rate)
    elif voice == "published":
        published = voices.PublishedEmbeddings(seed=int(rng.integers(1 << 30)))

        def embed(audio, rate=voices.RATE):  # who spoke, in which sitting: the owner's
            speaker, sitting = who.get(id(audio), (who["owner"], "enrolment"))  # sample
            return "speaker:published-eer", published(speaker, sitting)

    def cue(audio, speaker, sitting="day 0"):
        if embed is None:
            return {"voice": signature(audio)}
        who[id(audio)] = (speaker, sitting)
        found = embed(audio)
        return {found[0]: found[1]} if found is not None else {}

    for _ in range(trials):
        owner = voices.random_speaker(rng)
        memory = PeopleMemory()
        sample = np.concatenate([voices.utterance(owner, rng) for _ in range(5)])
        who.clear()
        who["owner"] = owner
        who.update({id(m): (("made-up", i), "made-up") for i, m in enumerate(made_up)})
        record = memory.enrol_owner("Owner", [(sample, voices.RATE)], embed=embed,
                                    made_up=[(m, voices.RATE) for m in made_up])
        found = memory.identify(cue(voices.utterance(owner, rng), owner))
        hits += int(found.person is not None and found.person.pid == record.pid)
        for _ in range(3):
            strangers += 1
            stranger = voices.random_speaker(rng)
            other = memory.identify(cue(voices.utterance(stranger, rng), stranger))
            false_alarms += int(other.person is not None)
    return {"trials": trials, "owner_recognised_by_voice_on_day_0": round(hits / trials, 3),
            "stranger_taken_for_owner": round(false_alarms / max(strangers, 1), 3),
            "by_name_in_world_or_keyboard": 1.0, "voice": voice}



def world_appearance(people: int = 10, seed: int = 5) -> Dict[str, object]:
    """In the world without names or tracks (a new run): appearance alone, against
    strangers and look-alikes dressed the same (like Lumen)."""
    from ..memory.people import PeopleMemory

    rng = np.random.default_rng(seed)
    memory = PeopleMemory()
    looks = [np.asarray(list(rng.uniform(0.1, 0.9, 3)) + [rng.uniform(1.4, 1.95) / 2, 0.0], np.float32)
             for _ in range(people)]
    pids = [memory.perceive({"world": look}, name=f"P{i}").person.pid for i, look in enumerate(looks)]
    hits = sum(int((memory.identify({"world": look + rng.normal(0, 0.01, 5).astype(np.float32)}).person
                    or type("x", (), {"pid": None})).pid == pid) for look, pid in zip(looks, pids))
    stranger = sum(int(memory.identify({"world": np.asarray(list(rng.uniform(0.1, 0.9, 3)) + [rng.uniform(0.7, 0.97), 0.0],
                                                              np.float32)}).person is not None) for _ in range(people))
    lookalike = sum(int(memory.identify({"world": look + rng.normal(0, 0.005, 5).astype(np.float32)},
                                        name="Lumen").person is not None) for look in looks)
    same_clothes = sum(int(memory.identify({"world": look + rng.normal(0, 0.005, 5).astype(np.float32)}).person
                           is not None) for look in looks)
    return {"hit_rate": round(hits / people, 3), "stranger_false_alarm": round(stranger / people, 3),
            "same_clothes_no_name_false_alarm": round(same_clothes / people, 3),
            "same_clothes_other_name_false_alarm": round(lookalike / people, 3)}


# ------------------------------------------------------------------ latency
def build_large(root: Path, rows: int, dim: int = 128, block: int = 65_536, lists: int = 1024,
                seed: int = 0, log=print):
    """A lifelog of ``rows`` synthetic rows written in bulk: six Zipf-distributed words
    each (a 20,000-word vocabulary), 50 people, 8 places, two minutes apart on average.
    Meaning vectors are the lifelog's own embedder (``HashEmbedder``): its word and
    letter-triple features summed per row (its word-pair features left out, to build
    ten million rows in minutes)."""
    from ..memory.lifelog import HashEmbedder, LifeLog, term_hash

    rng = np.random.default_rng(seed)
    vocabulary = [f"w{i}" for i in range(20_000)]
    word_hash = np.array([term_hash(w) for w in vocabulary], dtype=np.uint64)
    people = [f"P{i:04d}" for i in range(50)]
    person_hash = np.array([term_hash(f"who:{p.lower()}") for p in people], dtype=np.uint64)
    places = ["kitchen", "garden", "hall", "study", "bedroom", "living room", "attic", "shed"]
    place_hash = np.array([term_hash(f"place:{p}") for p in places], dtype=np.uint64)
    kind_hash = np.array([term_hash(f"k:{k}") for k in ("heard", "said", "scene", "event", "feel", "media")],
                         dtype=np.uint64)
    embedder = HashEmbedder(dim)
    topics = np.zeros((len(vocabulary), dim), dtype=np.float32)       # per-word features
    for i, word in enumerate(vocabulary):
        index, value = embedder._word(word)
        np.add.at(topics[i], index, value)
    log_ = LifeLog(root, dim=dim, block=block, lists=lists)
    t = START
    began = time.monotonic()
    zipf = 1.0 / np.arange(1, len(vocabulary) + 1) ** 1.05
    zipf /= zipf.sum()
    for start in range(len(log_), rows, block):
        n = block
        times = t + np.cumsum(rng.exponential(120.0, n))
        t = float(times[-1])
        word_ids = rng.choice(len(vocabulary), size=(n, 6), p=zipf)
        who = rng.integers(len(people), size=n)
        place = rng.integers(len(places), size=n)
        kind = rng.integers(len(kind_hash), size=n)
        vectors = topics[word_ids].sum(axis=1)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        lines = [(f'{{"t":{times[i]:.3f},"k":"heard","who":"{people[who[i]]}","place":"{places[place[i]]}",'
                  f'"text":"{" ".join(vocabulary[w] for w in word_ids[i])}"}}\n').encode()
                 for i in range(n)]
        terms = np.concatenate([word_hash[word_ids], person_hash[who][:, None], place_hash[place][:, None],
                                kind_hash[kind][:, None]], axis=1)
        log_.extend_raw(lines, vectors.astype(np.float16), times, list(terms))
        if (start // block) % 16 == 0:
            log(f"  built {len(log_):,} rows ({time.monotonic() - began:.0f} s)")
    return log_, topics, vocabulary, people


def latency(sizes: Sequence[int] = (1_000_000, 10_000_000), root: Optional[Path] = None,
            queries: int = 30, exact_checks: int = 5, log=print) -> Dict[str, object]:
    """Query latency on large lifelogs. Builds each size in ``root`` (kept on disk:
    about 380 bytes a row), growing one log through the sizes in order."""
    root = Path(root or tempfile.mkdtemp(prefix="lifelog-latency-"))
    rng = np.random.default_rng(9)
    results = {}
    log_ = None
    for size in sorted(sizes):
        if log_ is not None:
            log_.close()
        began = time.monotonic()
        log_, topics, vocabulary, people = build_large(root / "lifelog", size, log=log)
        built = time.monotonic() - began
        stats = _latency_of(log_, topics, vocabulary, people, root, rng, queries, exact_checks, built)
        results[f"{size:,}"] = stats
        log(f"{size:,} rows: {json.dumps(stats)}")
    if log_ is not None:
        log_.close()
    return results


def _timed(function: Callable[[], object], repeats: int) -> Dict[str, float]:
    """Median and 95th-percentile milliseconds of ``repeats`` calls of ``function``."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(1000 * (time.perf_counter() - start))
    return {"p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2)}


def _latency_of(log_, topics: np.ndarray, vocabulary: List[str], people: List[str], root: Path,
                rng: np.random.Generator, queries: int, exact_checks: int, built: float) -> Dict[str, object]:
    """One large lifelog's query latencies (``latency``): meaning (coarse index, wider probe,
    exact), words, a person in a week, a day's time window and whole questions end to end,
    and the coarse index's agreement with exact search; beside its rows, its size on disk and
    the seconds it took to build (``built``). Its queries are drawn from ``rng``, which goes
    on from one size to the next."""
    zipf = 1.0 / np.arange(1, len(vocabulary) + 1) ** 1.05

    def query_vector():                      # three words, drawn as rows' words are
        vector = topics[rng.choice(len(vocabulary), 3, p=zipf / zipf.sum())].sum(axis=0)
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    stats = {"rows": len(log_), "build_s": round(built, 1), "disk_gb": round(log_.disk_bytes() / 1e9, 2)}
    stats["meaning_coarse_index_top10"] = _timed(lambda: log_.nearest(query_vector(), 10), queries)
    stats["meaning_coarse_index_top10_nprobe64"] = _timed(
        lambda: log_.nearest(query_vector(), 10, nprobe=64), queries)
    stats["words_2_terms"] = _timed(lambda: log_.keyword(
        [vocabulary[int(rng.integers(50, 2000))], vocabulary[int(rng.integers(50, 2000))]], 10), queries)

    def person_window():
        t0 = log_.time(int(rng.integers(len(log_) - 2000)))
        lo, hi = log_.time_range(t0, t0 + 7 * DAY)
        ids = log_.postings(f"who:{people[int(rng.integers(len(people)))].lower()}")
        ids = ids[(ids >= lo) & (ids < hi)]
        return log_.nearest(query_vector(), 10, lo, hi, candidates=ids)
    stats["person_in_a_week_by_meaning"] = _timed(person_window, queries)
    stats["time_window_day"] = _timed(lambda: log_.time_range(
        log_.time(int(rng.integers(len(log_) - 1))), log_.time(int(rng.integers(len(log_) - 1))) + DAY), queries)

    agree, agree64, exact_times = [], [], []
    for _ in range(exact_checks):
        vector = query_vector()
        start = time.perf_counter()
        exact = log_.brute_nearest(vector, 10)
        exact_times.append(1000 * (time.perf_counter() - start))
        # Agreement on scores, not ids: ties among equal-scoring rows are common.
        floor = exact[-1][1] - 1e-4
        agree.append(sum(score >= floor for _, score in log_.nearest(vector, 10)) / 10)
        agree64.append(sum(score >= floor for _, score in log_.nearest(vector, 10, nprobe=64)) / 10)
    stats["meaning_exact_top10_ms"] = round(float(np.median(exact_times)), 1)
    stats["coarse_index_recall_at_10"] = round(float(np.mean(agree)), 3)
    stats["coarse_index_recall_at_10_nprobe64"] = round(float(np.mean(agree64)), 3)

    life = LifeMemory(root, clock=lambda: log_.last_time, writable=False)
    life.log.close()
    life.log = log_
    stats["question_yesterday_evening_end_to_end"] = _timed(lambda: life.recall(
        f"what was said about {vocabulary[int(rng.integers(50, 500))]} yesterday evening", 5), queries)
    stats["question_whole_life_end_to_end"] = _timed(lambda: life.recall(
        f"what was said about {vocabulary[int(rng.integers(50, 2000))]} and "
        f"{vocabulary[int(rng.integers(50, 2000))]}", 5), queries)
    return stats


# ------------------------------------------------------------------ all of it
def run_battery(quick: bool = True, seed: int = 0, log=print,
                speaker_model: Optional[str] = None) -> Dict[str, object]:
    """``speaker_model`` (full battery): the speaker model the voice-print lines use —
    a model name builds it HERE (the owner's explicit choice, like
    ``--encode-on-coordinator``), ``stand-in`` (the default) the random one: plumbing."""
    began = time.monotonic()
    if quick:
        report = {
            "forgetting": forgetting(delays=(60, 3600, DAY, 7 * DAY), facts_per_delay=5,
                                     per_day=200, seed=seed),
            "attribution": attribution(objects=6, per_day=150, seed=seed + 1),
            "where": where(things=6, moves=60, seed=seed + 2),
            "recognition": recognition(people=8, strangers=8, lookalikes=8, seed=seed + 3),
            "owner_day_zero": owner_day_zero(trials=4, seed=seed + 4),
        }
    else:
        report = {
            "forgetting": forgetting(seed=seed),
            "attribution": attribution(seed=seed + 1),
            "where": where(seed=seed + 2, trials=10),
            "recognition": recognition(seed=seed + 3),
            "recognition_one_utterance": recognition(seed=seed + 3, first_utterances=1),
            "recognition_frozen_threshold": recognition(seed=seed + 3, frozen=True),
            "owner_day_zero": owner_day_zero(seed=seed + 4),
            "world_appearance": world_appearance(seed=seed + 5),
        }
        # >>> speaker: voice prints — through a speaker model, and at its published accuracy
        from ..regions.frozen import build_encoder, speaker_spec

        spec = speaker_spec(speaker_model or "stand-in")
        encoder = build_encoder(spec) if spec is not None else None
        if encoder is not None:
            report["recognition_speaker_model"] = recognition(seed=seed + 3, voice="model",
                                                              encoder=encoder)
            report["owner_day_zero_speaker_model"] = owner_day_zero(seed=seed + 4, voice="model",
                                                                    encoder=encoder)
        report["recognition_published_eer"] = recognition(seed=seed + 3, voice="published")
        report["recognition_published_eer_household"] = recognition(
            people=4, strangers=16, lookalikes=0, seed=seed + 3, voice="published")
        report["owner_day_zero_published_eer"] = owner_day_zero(seed=seed + 4, trials=16,
                                                                voice="published")
        # <<< speaker
    report["seconds"] = round(time.monotonic() - began, 1)
    return report


def battery_lines(report: Dict[str, object]) -> List[str]:
    """The battery's report as lines for a person: each measure that ran, beside its
    controls."""
    lines = []
    forgetting_ = report.get("forgetting")
    if forgetting_:
        lines.append(f"Forgetting curve — exact quote of what its owner said, top recall "
                     f"({forgetting_['facts']} facts among {forgetting_['rows']:,} moments over "
                     f"{forgetting_['simulated_days']} simulated days):")
        lines.append(f"  {'delay':>7s}  {'memory':>7s}  {'recent 200 only':>15s}  {'meaning only':>12s}  {'no memory':>9s}")
        for delay, row in forgetting_["curve"].items():
            lines.append(f"  {delay:>7s}  {row['hybrid']:7.0%}  {row['recent_only']:15.0%}  "
                         f"{row['meaning_only']:12.0%}  {row['no_memory']:9.0%}")
    attribution_ = report.get("attribution")
    if attribution_:
        lines.append(f"Who said what ({attribution_['trials']} statements, 3 people per object): "
                     f"'what did X say' {attribution_['what_did_X_say']['hybrid']:.0%} "
                     f"(speaker-blind {attribution_['what_did_X_say']['speaker_blind']:.0%}); "
                     f"'who said it' {attribution_['who_said_it']['hybrid']:.0%} "
                     f"(chance {attribution_['who_said_it']['chance']:.0%})")
    where_ = report.get("where")
    if where_:
        lines.append(f"Where is it ({where_.get('trials', 1)} x {where_['things']} things, {where_['moves']} moves, "
                     f"{where_['moves_seen_share']:.0%} seen): matches its own last observation "
                     f"{where_['vs_own_observation']:.0%}, the truth {where_['vs_truth']:.0%} "
                     f"(no memory: {where_['no_memory_vs_truth']:.0%} of the truth)")
    for key, title in (("recognition", "Voices, met once (2 utterances), named again once, then by voice alone"),
                       ("recognition_one_utterance", "  ... met with 1 utterance"),
                       ("recognition_frozen_threshold", "  ... threshold frozen at its prior (control)"),
                       ("recognition_speaker_model", "  ... by voice print, through the speaker model"),
                       ("recognition_published_eer", "  ... by voice print, at the model's PUBLISHED error "
                                                     "rate (simulated embeddings, strangers only)"),
                       ("recognition_published_eer_household", "  ... the same, a household of 4")):
        rec = report.get(key)
        if rec:
            alike = rec.get("lookalike_false_alarm")
            lines.append(f"{title}: hit {rec['hit_rate']:.0%}, wrongly merged {rec['wrong_merge_rate']:.0%}, "
                         f"split {rec['split_rate']:.0%}; false alarms: strangers "
                         f"{rec['stranger_false_alarm']:.0%}, sound-alikes "
                         f"{'n/a' if alike is None else format(alike, '.0%')} "
                         f"(threshold {rec['threshold']}; no-memory control: hit 0%)")
            if key == "recognition_speaker_model" and "stand-in" in rec.get("made_by", ""):
                lines.append("      (a tiny RANDOM stand-in model: this checks the plumbing only — a random "
                             "model recognises no one, and the memory stays 'not sure')")
    for key, title in (("owner_day_zero", "Its owner on day 0 (enrolled before birth from 12 s of speech)"),
                       ("owner_day_zero_speaker_model", "  ... through the speaker model"),
                       ("owner_day_zero_published_eer", "  ... at the model's PUBLISHED error rate (simulated)")):
        owner = report.get(key)
        if owner:
            lines.append(f"{title}: recognised by voice alone "
                         f"{owner['owner_recognised_by_voice_on_day_0']:.0%}; a stranger taken for the owner "
                         f"{owner['stranger_taken_for_owner']:.0%}"
                         + ("; by name (world visitor / keyboard) 100%" if key == "owner_day_zero" else ""))
    world = report.get("world_appearance")
    if world:
        lines.append(f"World bodies by appearance alone: hit {world['hit_rate']:.0%}, strangers "
                     f"{world['stranger_false_alarm']:.0%}; dressed the same, no name "
                     f"{world['same_clothes_no_name_false_alarm']:.0%}, another name "
                     f"{world['same_clothes_other_name_false_alarm']:.0%}")
    if "seconds" in report:
        lines.append(f"({report['seconds']} s; synthetic life and synthetic voices — see brain/eval/memory.py)")
    return lines


# ------------------------------------------------------------------ talk.py
def memory_command(life, argument: str = "") -> List[str]:
    """``/memory``: what it holds, then the battery (``/memory full`` for the long one)."""
    lines = []
    if life is not None:
        stats = life.stats()
        log_, people = stats["lifelog"], stats["people"]
        lines.append(f"Lifelog: {log_['rows']:,} moments kept ({log_['disk_mb']} MB on disk, "
                     f"{log_['sealed_blocks']} indexed blocks), {stats['episode_vectors'] or 0} with "
                     f"its own memory vector; people: {people['people']} ({people['named']} named"
                     + (f", its person: {people['owner']}" if people["owner"] else "") + ")")
        lines.append(f"Recognition thresholds now: {people['thresholds']} "
                     f"(calibrated on {people['calibrated_on']} genuine/impostor views)")
    else:
        lines.append("No life memory in this session (it needs a --state path).")
    lines.append("Running the memory battery on a simulated life (it does not touch its own memory)...")
    lines += battery_lines(run_battery(quick=argument.strip() != "full"))
    return lines


def people_command(life) -> List[str]:
    """``/people``: who it knows."""
    if life is None or not len(life.people):
        return ["It has met nobody yet."]
    now = life.now()
    rows = sorted(life.people, key=lambda p: (not p.owner, -p.last_seen))
    lines = []
    for person in rows:
        views = {cue: len(bank) for cue, bank in life.people.banks.get(person.pid, {}).items()}
        # >>> speaker: one "voice print" entry however many speaker models made a print of
        # them (a print per model space): the most meetings any of their prints holds.
        meetings = [len(table[person.pid].counts) for table in life.people.prints.prints.values()
                    if person.pid in table]
        if meetings:
            views["voice print"] = max(meetings)
        # <<< speaker
        line = f"  {life.people.describe(person, now)}; familiarity {person.familiarity():.2f}"
        if person.facts:
            line += f"; told it {len(person.facts)} thing{'s' if len(person.facts) != 1 else ''} " \
                    f"(latest: \"{person.facts[-1]['text'][:80]}\")"
        if views:
            line += f"; knows them by {', '.join(f'{k} ({v})' for k, v in sorted(views.items()))}"
        lines.append(line)
    voices = getattr(life, "voices", None)                                         # speaker
    if voices is not None and voices.mode == "signature":
        lines.append(f"  (voices: by signature only now — {voices.reason})")
    return [f"It knows {len(rows)} {'person' if len(rows) == 1 else 'people'}:"] + lines


def diary_command(life, prefix, argument: str = "", voice=None) -> List[str]:
    """``/diary``: its last entries; ``/diary write``: write today's now."""
    from ..memory.diary import read_diary, write_diary

    if argument.strip() == "write":
        if life is None:
            return ["No life memory in this session."]
        entry = write_diary(life, prefix, voice=voice)
        lines = [f"{entry['date']} ({entry['source']}): {entry['text']}"]
        for dropped in entry["dropped"]:
            lines.append(f"  left out (not in its memory: {', '.join(dropped['missing'])}): {dropped['text']}")
        return lines
    entries = read_diary(prefix, limit=int(argument) if argument.strip().isdigit() else 5)
    if not entries:
        return ["No diary yet: it writes one each night (or /diary write)."]
    return [f"{e['date']}: {e['text']}" for e in entries]


def main(argv=None) -> int:
    """The command line (the module docstring): the battery, or with ``--latency`` the large
    lifelogs; the report written to ``--out`` as JSON when given."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--latency", type=int, nargs="*", default=None, metavar="ROWS")
    parser.add_argument("--root", type=Path, default=None, help="where the large logs are built")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--speaker-model", default="stand-in",
                        help="the speaker model for the voice-print lines: stand-in (random, "
                             "plumbing only; the default) or a model name, built on THIS "
                             "machine from its cache (scripts/measure_voices.py --fetch)")
    args = parser.parse_args(argv)
    if args.latency is not None:
        report = {"latency": latency(args.latency or (1_000_000, 10_000_000), root=args.root)}
    else:
        report = run_battery(quick=args.quick, speaker_model=args.speaker_model)
        for line in battery_lines(report):
            print(line)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
