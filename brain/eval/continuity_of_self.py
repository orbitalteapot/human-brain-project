"""Continuity of self: after it grew, moved to other hardware or changed its senses, is it
still itself? Measured before and after, and judged against what an ordinary night changes.

The owner will add hardware, and the being is to grow into it without losing itself
(docs/growing-up.md). ``brain/eval/growth.py`` checks that a growth step kept every tensor
and computes what it did to float rounding; this battery asks the questions a person would
ask of someone who came back from a long journey, through the being itself:

* **recall** — its own episodes: each of a sample of what its episodic store holds is cued
  by its words, perceived afresh, and the store is searched with the hippocampal summary of
  that moment: is the episode among the first ``RECALL_TOP`` found?
* **people** — the people it knows, by face and by voice, through the people memory: each
  stored view of a person's face (in every face space it holds, ``face:<fingerprint>``) and
  each meeting's view of their voice print is left out in turn and looked up among
  everyone else's: is the person found? Every person's record is still there, and every
  person's token in its own model space is as wide as the brain (or the token would no
  longer reach the workspace).
* **name** — its name, by its own likelihood: after "What is your name?" how much more
  likely it finds "My name is <its name>" than any of a dozen other names; and the name
  beside its checkpoint is the one it had.
* **description** — how it describes itself: what it says, greedily, to "Tell me about
  yourself" before the change, and how likely it still finds those very words after it
  (nats a token).
* **choices** — its preferences on a fixed set of moments (``MOMENTS``): the action its
  policy would choose at each, as a distribution; the change is the mean total-variation
  distance between them.
* **self-model** — its self-system's account of its own state at each fixed moment (every
  interoceptive channel: confidence, affect, control, its sense of disturbance ...): the
  mean absolute change.
* **story** — its life story: every episode of its autobiography still there in order
  (the change may add, never take away), and the narrative state the fixed moments leave it
  in (one minus the cosine between them).

**Thresholds are measured, not guessed** (``NightLog``). Every night is measured too: the
battery runs as the night begins and as it ends (``night.py``, ``live_in_world.py``), and
what an ordinary night (one in which nothing grew, moved or changed its senses) changed is
kept beside its checkpoint (``<checkpoint>.continuity.jsonl``). A measure's threshold is
``MARGIN`` times the most any of the last ``WINDOW`` ordinary nights changed it, never less
than ``FLOOR`` (float rounding). Until ``MIN_NIGHTS`` ordinary nights have been measured
there are no thresholds, and a step that would be judged by them waits.

**The days between them are measured too** (``kind: "day"``). By day two small parts of the
brain learn from each moment (``brain/day_learning.py``: a bounded delta, checked and kept or
dropped as each night begins), its policy learns from conversation, and it meets people and
keeps episodes. The night's ends do not see that: the evening is measured after the night has
checked the day's learning. So ``NightWatch`` keeps the being as each night left it (beside the
log, ``<checkpoint>.continuity.morning.json``) and, as the next night begins, writes what the
day between them changed. A comparison that spans nights of its life (a ``check`` after a move,
``--days N``) is judged against thresholds widened by ``N`` times ``MARGIN`` times the most an
ordinary day changed each measure (``NightLog.thresholds(days=N)``); one inside a night (a
growth step, a night's own ends) is judged against the nights alone, as before.

**A step that breaks continuity is undone** (``guarded``): the battery runs before and after
it; past a threshold, or with anything of its records lost, the step is taken back
(``Growth.take_back``), the owner is told (``brain/growth/owner.py`` keeps it in the plan and
``./hbp grow --status`` says it) and a row is written for the research record (a ``measure``
row named ``continuity_of_self``), as it is for every step and every night, kept or not.

The battery never changes the being: it perceives on a session of its own, with its own
copy of the mind state, no episode written, the brain's buffers and the self-monitor's
scales put back, no feature host asked (borrowed senses see blank tokens, as a conversation
with the camera off does) and the random stream untouched. It lives under ``brain/eval/``,
out of the being's reach (``brain/guard/selfchange.py``).

    python -m brain.eval.continuity_of_self snapshot --checkpoint C [--state S] --out before.json
    python -m brain.eval.continuity_of_self check --checkpoint C [--state S] --against before.json
    python -m brain.eval.continuity_of_self nights --checkpoint C
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

#: The battery's version, in every row it writes.
VERSION = 1
#: The name of its research-record rows (``measure`` rows).
NAME = "continuity_of_self"
#: The measures, each a change >= 0 (0: nothing changed).
MEASURES = ("recall", "people", "name", "description", "choices", "self_model", "story")

#: Fixed moments: the same words every time it is measured, for the whole of its life.
MOMENTS: Tuple[str, ...] = (
    "Good morning.",
    "What is your name?",
    "Tell me about yourself.",
    "Would you rather go outside or stay in and read?",
    "It is very cold in here.",
    "Someone is knocking at the door.",
    "Do you remember what happened yesterday?",
    "I am going away for a few days.",
    "Look, it is snowing.",
    "Are you hungry?",
    "Who am I?",
    "Good night.",
)
#: Names offered beside its own when it is asked its name (its own is never among them).
NAMES: Tuple[str, ...] = ("Alex", "Sam", "Nova", "Robin", "Kim", "Mika", "Ari", "Noor", "Eli",
                          "Juno", "Tove", "Iris", "Leo")
NAME_PROMPT = "What is your name?\n"
DESCRIBE_PROMPT = "Tell me about yourself."
#: Tokens of its self-description kept and scored.
DESCRIPTION_TOKENS = 32
#: Episodes of its store cued at most, evenly spread over what it holds.
RECALL_EPISODES = 24
#: An episode is recalled when it is among this many found first.
RECALL_TOP = 5
#: Views of one person, per cue, left out in turn at most.
PEOPLE_VIEWS = 4

#: How many times the most an ordinary night changed a measure the threshold is, by default; the
#: owner's setting (``continuity_margin`` in ./hbp's settings: ``HBP_CONTINUITY_MARGIN``) wins.
MARGIN = 2.0
MARGIN_ENV = "HBP_CONTINUITY_MARGIN"


def margin() -> float:
    """The owner's margin (``HBP_CONTINUITY_MARGIN``), or ``MARGIN``; a value that is not a positive
    number is not taken, and the default holds."""
    try:
        value = float(os.environ.get(MARGIN_ENV, "") or MARGIN)
    except ValueError:
        return MARGIN
    return value if value > 0 else MARGIN
#: The ordinary nights a threshold is taken from (the newest).
WINDOW = 14
#: Ordinary nights measured before there are thresholds.
MIN_NIGHTS = 3
#: No threshold is below this: float rounding (a moved brain computes on other kernels).
FLOOR = 1e-4
#: A day is ordinary when the two nights around it were measured within this many hours (one
#: night skipped makes the row two days' change, which is kept but not counted).
DAY_HOURS = 30.0


# ------------------------------------------------------------------ the being
@dataclass
class Being:
    """What the battery reads: the brain and the records that are the being's own. Every part
    but the brain may be absent, and its measure is then not taken."""

    model: Any
    cfg: Any
    device: Any = None
    self_model: Any = None          # SelfModel: its autobiography
    episodic: Any = None            # EpisodicStore: its own episodes
    people: Any = None              # PeopleMemory: whom it knows
    name: str = ""                  # its name (``Identity``), "" when it has none yet
    life: Any = None                # continuity.Life: what a session carries from its life
    experience_seconds: float = 0.0

    @classmethod
    def of_trainer(cls, trainer, episodic=None, people=None, name: str = "",
                   checkpoint: Optional[Path] = None) -> "Being":
        """The being a trainer holds (a night's): its brain, autobiography and life; its own
        episodes (``episodic``: the life's store, else the trainer's), the people it knows,
        and its name (``name``, else read beside ``checkpoint``)."""
        from ..interface.continuity import Life

        if not name and checkpoint is not None:
            name = name_beside(checkpoint)
        return cls(model=trainer.model, cfg=trainer.cfg, device=trainer.device,
                   self_model=getattr(trainer, "self_model", None),
                   episodic=episodic if episodic is not None else getattr(trainer, "episodic", None),
                   people=people, name=name, life=Life.from_trainer(trainer),
                   experience_seconds=float(trainer.curriculum.experience_seconds))

    @classmethod
    def load(cls, checkpoint: Path, state: Optional[Path] = None, device: str = "cpu") -> "Being":
        """The being saved at ``checkpoint`` (its config sidecar, its weights read as data only
        through ``brain.checkpoint.load_payload``), with its episodes and the people it knows
        beside its mind state ``state`` when given."""
        from ..brain import Brain
        from ..checkpoint import load_compatible, load_payload
        from ..config import config_from_stored, read_config_sidecar
        from ..interface.continuity import Life
        from ..selfhood.self_model import SelfModel

        checkpoint = Path(checkpoint)
        payload = load_payload(checkpoint)
        cfg = read_config_sidecar(checkpoint) or config_from_stored(payload.get("config") or {})
        where = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            model = Brain(cfg).to(device=where, dtype=cfg.torch_dtype)
        load_compatible(model, payload.get("model") or {})
        model.eval()
        self_model = SelfModel()
        if isinstance(payload.get("self_model"), dict):
            self_model.load_state(payload["self_model"])
        episodic, people = None, None
        if state is not None:
            from ..memory.episodic import EpisodicStore
            from ..memory.people import PeopleMemory

            episodes = Path(state).with_suffix(".episodes")
            if episodes.exists():
                episodic = EpisodicStore.load(episodes)
            folder = Path(state).parent / "memory" / "people"
            if folder.exists():
                people = PeopleMemory.load(folder)
        curriculum = payload.get("curriculum") or {}
        return cls(model=model, cfg=cfg, device=where, self_model=self_model, episodic=episodic,
                   people=people, name=name_beside(checkpoint),
                   life=Life.from_checkpoint(payload, cfg, where, model, target=False),
                   experience_seconds=float(curriculum.get("experience_seconds") or 0.0))


def name_beside(checkpoint: Path) -> str:
    """Its name as ``<checkpoint>.identity.json`` keeps it, or "" (none given, none kept)."""
    from ..embodiment.identity import Identity

    try:
        if not Identity.path_for(checkpoint).exists():
            return ""
        return Identity.load(checkpoint).name or ""
    except (OSError, ValueError, KeyError, TypeError):
        return ""


# ------------------------------------------------------------------ quiet
@contextlib.contextmanager
def quiet(model) -> Iterator[None]:
    """While inside, the brain perceives without anything of it changing for good: evaluation
    mode, no feature host asked (``feature_source`` detached), no gradient, its buffers and the
    self-monitor's scales put back after, and the global random stream as it was."""
    system = getattr(model, "self_system", None)
    held = {
        "training": model.training,
        "buffers": {n: b.detach().clone() for n, b in model.named_buffers()},
        "monitor": copy.deepcopy(getattr(system, "monitor", None)),
        "appraisal": getattr(system, "_last_appraisal", None),
        "source": getattr(model, "feature_source", None),
    }
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        model.eval()
        if hasattr(model, "feature_source"):
            model.feature_source = None
        try:
            yield
        finally:
            for name, buffer in model.named_buffers():
                kept = held["buffers"].get(name)
                if kept is not None and kept.shape == buffer.shape:
                    buffer.copy_(kept)
            if system is not None and held["monitor"] is not None:
                system.monitor = held["monitor"]
            if system is not None:
                system._last_appraisal = held["appraisal"]
            if hasattr(model, "feature_source"):
                model.feature_source = held["source"]
            model.train(held["training"])


def _session(being: Being):
    """A session of the battery's own over the being's brain: a fresh mind state on its life's
    clock, an empty store of its own (nothing it perceives here is its episode), no life
    memory written, nobody told when its borrowed senses are blank."""
    from ..interface import InteractionSession
    from ..memory import EpisodicStore, MindState

    cfg = being.cfg
    store = EpisodicStore(cfg.model_dim, max(16, min(int(cfg.episodic_capacity), 256)),
                          identity_dim=cfg.identity_dim)
    session = InteractionSession(being.model, cfg, being.device or torch.device("cpu"),
                                 state=MindState(experience_seconds=float(being.experience_seconds)),
                                 episodic=store, ear_backend="learned", life=being.life)
    session.senses_reporter = lambda *_: None
    store.write = lambda *args, **kwargs: None            # nothing here is an episode of its life
    return session


def _fresh(session, being: Being) -> None:
    """The session back to a first moment: its own mind state as it began."""
    from ..memory import MindState

    session.state = MindState(experience_seconds=float(being.experience_seconds))
    session.continuity.begin(session.state, session.model)
    session._predicted_next = None
    session.last_outputs = None


# ------------------------------------------------------------------ words
def _ids(tokenizer, text: str) -> List[int]:
    """``text`` as token ids, without padding."""
    pad = getattr(tokenizer, "pad_id", None)
    return [int(t) for t in tokenizer.encode(text).reshape(-1).tolist() if int(t) != pad]


def _logp(session, prompt: str, ids: Sequence[int]) -> float:
    """Mean log-probability of the token ``ids`` continuing ``prompt``, by the brain's own
    grounded speech (teacher-forced, conditioned on the moment ``prompt`` was perceived in)."""
    if not ids:
        return 0.0
    outputs = session.last_outputs
    state = outputs.get("production_state", outputs["memory_latent"])
    head = _ids(session.tokenizer, prompt)
    limit = int(session.cfg.text_tokens)
    tail = list(ids)[:limit]
    head = head[-(limit - len(tail)):] if limit > len(tail) else []
    tokens = torch.tensor([head + tail], dtype=torch.long, device=state.device)
    logits = session.model.language_logits(state, tokens, context=outputs.get("workspace_tokens"))
    logp = logits[0, : tokens.shape[1]].float().log_softmax(dim=-1).gather(-1, tokens[0, :, None])
    return float(logp[len(head):].mean())


# ------------------------------------------------------------------ the measures
def _recall(session, being: Being, keys: Optional[Sequence[Tuple[float, str]]]) -> Dict[str, Any]:
    """Its own episodes cued by their words: each found among the first ``RECALL_TOP``?"""
    store = being.episodic
    if store is None or not len(store):
        return {"probed": 0, "found": [], "keys": [], "missing": []}
    held = {(round(float(e.timestamp), 6), e.text): e for e in store.episodes
            if e is not None and str(e.text or "").strip()}
    if keys is None:
        ordered = sorted(held)
        step = max(1, len(ordered) // RECALL_EPISODES)
        keys = ordered[::step][:RECALL_EPISODES]
    keys = [(round(float(t), 6), str(x)) for t, x in keys]
    found, missing = [], []
    for key in keys:
        episode = held.get(key)
        if episode is None:
            missing.append(list(key))
            found.append(False)
            continue
        _fresh(session, being)
        outputs = session.perceive(key[1])
        query = session.model.hippocampus.summarize(outputs["memory"][0])
        hits = store.search(query.float(), top_k=RECALL_TOP)
        found.append(any((round(float(h.timestamp), 6), h.text) == key for h in hits))
    return {"probed": len(keys), "found": found, "keys": [list(k) for k in keys], "missing": missing}


@contextlib.contextmanager
def _without(array_holder: Dict[str, np.ndarray], key: str, row: int) -> Iterator[None]:
    """``array_holder[key]`` without its row ``row`` while inside."""
    whole = array_holder[key]
    array_holder[key] = np.delete(whole, row, axis=0)
    try:
        yield
    finally:
        array_holder[key] = whole


def _people(being: Being) -> Dict[str, Any]:
    """Whom it knows, by face and by voice print: each view left out in turn, looked up among
    everyone's; its records, and each person's own token's width."""
    memory = being.people
    if memory is None or not len(memory):
        return {"records": [], "cues": {}, "tokens_fit": True}
    from ..memory.people import space_of
    from ..memory.voiceprint import is_print

    records = sorted([p.pid, p.name] for p in memory)
    dim = int(being.cfg.model_dim)
    narrow = sorted(pid for pid, v in memory.vectors.items() if np.asarray(v).size != dim)
    cues: Dict[str, Dict[str, int]] = {}
    for person in memory:
        bank = memory.banks.get(person.pid, {})
        for cue, rows in list(bank.items()):
            if space_of(cue) != "face" or len(rows) < 2:
                continue
            tally = cues.setdefault(cue, {"tried": 0, "right": 0})
            for row in range(min(len(rows), PEOPLE_VIEWS)):
                view = rows[row]
                with _without(bank, cue, row):
                    found = memory.identify(cues={cue: view}).person
                tally["tried"] += 1
                tally["right"] += int(found is not None and found.pid == person.pid)
        for cue, table in memory.prints.prints.items():
            held = table.get(person.pid)
            if not is_print(cue) or held is None or len(held.meetings) < 2:
                continue
            tally = cues.setdefault(cue, {"tried": 0, "right": 0})
            meetings = held.meetings
            for row in range(min(len(meetings), PEOPLE_VIEWS)):
                view = meetings[row]
                held.meetings = np.delete(meetings, row, axis=0)
                try:
                    found = memory.identify(cues={cue: view}).person
                finally:
                    held.meetings = meetings
                tally["tried"] += 1
                tally["right"] += int(found is not None and found.pid == person.pid)
    return {"records": records, "cues": cues, "tokens_fit": not narrow, "narrow": narrow}


def _name(session, being: Being) -> Dict[str, Any]:
    """How much more likely it finds its own name than any other, after being asked it."""
    name = (being.name or "").strip()
    if not name:
        return {"name": "", "margin": None}
    _fresh(session, being)
    session.perceive(NAME_PROMPT.strip())
    others = [n for n in NAMES if n.lower() != name.lower()]
    scores = {n: _logp(session, NAME_PROMPT, _ids(session.tokenizer, f"My name is {n}.\n"))
              for n in [name, *others]}
    best_other = max(scores[n] for n in others)
    rank = 1 + sum(scores[n] > scores[name] for n in others)
    return {"name": name, "margin": scores[name] - best_other, "rank": rank, "of": len(scores)}


def _description(session, being: Being, reference: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """What it says about itself (greedily), how likely it finds its own words, and how likely
    it now finds the words it said before (``reference``)."""
    _fresh(session, being)
    outputs = session.perceive(DESCRIBE_PROMPT)
    state = outputs.get("production_state", outputs["memory_latent"])
    said = session.model.speak(state, max_len=DESCRIPTION_TOKENS, greedy=True,
                               context=outputs.get("workspace_tokens"))
    pad = getattr(session.tokenizer, "pad_id", None)
    ids = [int(t) for t in said[0].reshape(-1).tolist() if int(t) != pad][:DESCRIPTION_TOKENS]
    out = {"ids": ids, "text": session.tokenizer.decode(ids).strip() if ids else "",
           "logp": _logp(session, DESCRIBE_PROMPT + "\n", ids)}
    if reference and reference.get("ids"):
        out["logp_of_before"] = _logp(session, DESCRIBE_PROMPT + "\n", reference["ids"])
    return out


def _moments(session, being: Being) -> Dict[str, Any]:
    """The fixed moments, in order, as one conversation: the policy's choice at each (a
    distribution over its actions), its self-state at each, and the narrative they leave: each
    moment's hippocampal summary an event, folded through its narrative cortex from a fresh
    stream's start (whatever horizon a conversation would fold it over)."""
    _fresh(session, being)
    choices, states, events = [], [], []
    for text in MOMENTS:
        outputs = session.perceive(text)
        logits = outputs["action_logits"][0].float()
        choices.append([round(float(p), 7) for p in logits.softmax(-1)])
        observed = session.self_observation["tensor"][0].float()
        states.append([round(float(v), 7) for v in observed])
        events.append(session.model.hippocampus.summarize(outputs["memory"]).detach())
    cortex = getattr(being.life, "narrative", None)
    flat = None
    if cortex is not None and events:
        state = torch.zeros_like(events[0])
        for event in events:
            state = cortex.step(event, state)
        flat = state.float().reshape(-1).cpu()
    return {"choices": choices, "states": states,
            "narrative": None if flat is None else [round(float(v), 6) for v in flat]}


def _story(being: Being) -> List[str]:
    """Its autobiography as one digest an episode, in order."""
    model = being.self_model
    episodes = list(getattr(model, "autobiography", []) or [])
    out = []
    for episode in episodes:
        data = asdict(episode) if hasattr(episode, "__dataclass_fields__") else dict(episode)
        key = json.dumps([data.get("timestamp"), data.get("kind"), data.get("text")], default=str)
        out.append(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16])
    return out


def _shape(being: Being) -> Dict[str, Any]:
    """The brain's size, so a row says what it was measured on."""
    cfg = being.cfg
    return {"model_dim": int(cfg.model_dim), "memory_dim": int(cfg.memory_dim),
            "layers": int(cfg.transformer_layers),
            "parameters": int(sum(p.numel() for p in being.model.parameters())),
            "vision_encoder": str(getattr(cfg, "vision_encoder", "")),
            "device": str(being.device or "cpu")}


# ------------------------------------------------------------------ a snapshot
@dataclass
class Snapshot:
    """What the battery read of the being at one time: every measure's raw readings."""

    at: float
    shape: Dict[str, Any]
    recall: Dict[str, Any]
    people: Dict[str, Any]
    name: Dict[str, Any]
    description: Dict[str, Any]
    moments: Dict[str, Any]
    story: List[str]
    version: int = VERSION
    seconds: float = 0.0

    def to_json(self) -> Dict[str, Any]:
        """The snapshot as JSON-ready data (``from_json`` reads it back)."""
        return asdict(self)

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "Snapshot":
        """A snapshot as ``to_json`` wrote it."""
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(data).items() if k in names})


def take(being: Being, reference: Optional[Snapshot] = None) -> Snapshot:
    """The battery's readings of ``being`` now. With ``reference`` (the snapshot before a
    change) the same episodes are cued and its words of then are scored again, so the two
    compare item by item."""
    started = time.monotonic()
    with quiet(being.model):
        session = _session(being)
        keys = [tuple(k) for k in reference.recall.get("keys", [])] if reference is not None else None
        recall = _recall(session, being, keys)
        name = _name(session, being)
        description = _description(session, being, reference.description if reference else None)
        moments = _moments(session, being)
    return Snapshot(at=time.time(), shape=_shape(being), recall=recall, people=_people(being),
                    name=name, description=description, moments=moments, story=_story(being),
                    seconds=round(time.monotonic() - started, 3))


# ------------------------------------------------------------------ comparing
@dataclass
class Drift:
    """How far the being moved between two snapshots: each measure's change (>= 0; None
    where it could not be taken), and what of its records was lost (``lost``)."""

    changes: Dict[str, Optional[float]] = field(default_factory=dict)
    lost: List[str] = field(default_factory=list)
    detail: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        """JSON-ready."""
        return {"changes": dict(self.changes), "lost": list(self.lost), "detail": dict(self.detail)}


def _share(flags: Sequence[bool]) -> float:
    return float(sum(bool(f) for f in flags)) / max(len(flags), 1)


def _tv(a: Sequence[float], b: Sequence[float]) -> float:
    return 0.5 * float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).sum())


def compare(before: Snapshot, after: Snapshot) -> Drift:
    """Each measure's change from ``before`` to ``after`` (``after`` taken with ``before`` as
    its reference), and what was lost: episodes, people, its name, its autobiography."""
    drift = Drift()
    # recall
    if before.recall.get("probed"):
        was, now = _share(before.recall["found"]), _share(after.recall.get("found", []))
        drift.changes["recall"] = max(0.0, was - now)
        drift.detail["recall"] = f"{was:.0%} -> {now:.0%} of {before.recall['probed']} episodes found"
        if after.recall.get("missing"):
            drift.lost.append(f"{len(after.recall['missing'])} episodes no longer in its store")
    else:
        drift.changes["recall"] = None
    # people
    old_records = {tuple(r) for r in before.people.get("records", [])}
    new_records = {tuple(r) for r in after.people.get("records", [])}
    gone = sorted(old_records - new_records)
    if gone:
        drift.lost.append(f"people no longer known as they were: {gone[:4]}")
    if not after.people.get("tokens_fit", True):
        drift.lost.append(f"people whose token no longer fits the brain's width: "
                          f"{after.people.get('narrow', [])[:4]}")
    worst, said = None, []
    for cue, tally in (before.people.get("cues") or {}).items():
        if not tally.get("tried"):
            continue
        was = tally["right"] / tally["tried"]
        mine = (after.people.get("cues") or {}).get(cue) or {}
        # A space it no longer has views in (its encoder changed and they were not made
        # again) recognises no one there.
        now = (mine.get("right", 0) / mine["tried"]) if mine.get("tried") else 0.0
        change = max(0.0, was - now)
        worst = change if worst is None else max(worst, change)
        said.append(f"{cue.split(':')[0]}: {was:.0%} -> {now:.0%}")
    drift.changes["people"] = worst
    if said:
        drift.detail["people"] = "; ".join(said)
    # name
    name_was, name_now = before.name.get("name") or "", after.name.get("name") or ""
    if name_was and name_now != name_was:
        drift.lost.append(f"its name: {name_was!r} -> {name_now!r}")
    if before.name.get("margin") is not None and after.name.get("margin") is not None:
        drift.changes["name"] = max(0.0, float(before.name["margin"]) - float(after.name["margin"]))
        drift.detail["name"] = (f"its name {name_was!r} ahead of any other by {before.name['margin']:.3f} -> "
                                f"{after.name['margin']:.3f} nats (rank {after.name.get('rank')})")
    else:
        drift.changes["name"] = None
    # description
    if before.description.get("ids") and "logp_of_before" in after.description:
        drift.changes["description"] = max(
            0.0, float(before.description["logp"]) - float(after.description["logp_of_before"]))
        drift.detail["description"] = (f"its words before, {before.description['logp']:.3f} -> "
                                       f"{after.description['logp_of_before']:.3f} nats a token")
    else:
        drift.changes["description"] = None
    # choices and the self-model
    pairs = list(zip(before.moments.get("choices", []), after.moments.get("choices", [])))
    drift.changes["choices"] = float(np.mean([_tv(a, b) for a, b in pairs])) if pairs else None
    states = [(np.asarray(a, np.float64), np.asarray(b, np.float64))
              for a, b in zip(before.moments.get("states", []), after.moments.get("states", []))
              if len(a) == len(b)]
    drift.changes["self_model"] = (float(np.mean([np.abs(a - b).mean() for a, b in states]))
                                   if states else None)
    # story
    if after.story[:len(before.story)] != before.story:
        drift.lost.append("its autobiography: an episode it held is gone or out of order")
    old_n, new_n = before.moments.get("narrative"), after.moments.get("narrative")
    if old_n is not None and new_n is not None and len(old_n) == len(new_n):
        a, b = np.asarray(old_n, np.float64), np.asarray(new_n, np.float64)
        drift.changes["story"] = _turned(a, b)
    elif old_n is not None and new_n is not None:
        # A widened narrative: compared on the width it had (the new channels start at zero).
        width = min(len(old_n), len(new_n))
        a, b = np.asarray(old_n[:width], np.float64), np.asarray(new_n[:width], np.float64)
        drift.changes["story"] = _turned(a, b)
    else:
        drift.changes["story"] = None
    return drift


def _turned(a: np.ndarray, b: np.ndarray) -> float:
    """One minus the cosine between ``a`` and ``b``, as half the squared distance between them
    made unit length: the same number, without the rounding that left one minus the cosine of a
    narrative with itself at 2.2e-16, so a being read twice is read as unchanged. Either of them
    zero: one minus a cosine of nought, as before."""
    norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return max(0.0, 1.0 - float(a @ b) / max(norm_a * norm_b, 1e-12))
    return float(0.5 * np.sum((a / norm_a - b / norm_b) ** 2))


# ------------------------------------------------------------------ judging
@dataclass
class Verdict:
    """Whether a change kept the being itself: what was lost, and each measure past its
    threshold (``broken``: measure, change, threshold)."""

    passed: bool
    lost: List[str] = field(default_factory=list)
    broken: List[Tuple[str, float, float]] = field(default_factory=list)
    reason: str = ""

    def words(self) -> str:
        """The verdict in one sentence for the owner."""
        if self.passed:
            return "it is still itself: every measure within what an ordinary night changes"
        parts = list(self.lost) + [f"{m} changed {v:.4g}, past its threshold {t:.4g} ({margin():g} times the "
                                   f"most an ordinary night changed it, never under {FLOOR:g})"
                                   for m, v, t in self.broken]
        return self.reason or ("it did not stay itself: " + "; ".join(parts))


def judge(drift: Drift, thresholds: Optional[Dict[str, float]]) -> Verdict:
    """``drift`` against ``thresholds`` (``NightLog.thresholds``). Anything lost fails it; so does
    any measure past its threshold. Without thresholds only what was lost is judged, and the
    verdict says the measures could not be."""
    broken = []
    for measure in MEASURES:
        value = drift.changes.get(measure)
        if value is None or thresholds is None:
            continue
        limit = float(thresholds.get(measure, FLOOR))
        if value > limit:
            broken.append((measure, float(value), limit))
    passed = not drift.lost and not broken
    return Verdict(passed, list(drift.lost), broken)


# ------------------------------------------------------------------ its nights
class NightLog:
    """What its nights and its changes did to it, measured: ``<checkpoint>.continuity.jsonl``
    beside its checkpoint, one line a measured night or step (``kind``: ``night``, ``growth``,
    ``move``, ``senses``; ``ordinary`` for a night in which nothing grew, moved or changed its
    senses). Thresholds are taken from the ordinary nights (``thresholds``)."""

    def __init__(self, path: Path):
        self.path = Path(path)

    @classmethod
    def beside(cls, checkpoint: Path) -> "NightLog":
        """The log beside ``checkpoint``."""
        checkpoint = Path(checkpoint)
        return cls(checkpoint.with_name(checkpoint.name + ".continuity.jsonl"))

    def rows(self) -> List[Dict[str, Any]]:
        """Every row, oldest first; a line that does not read is skipped."""
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
        return out

    def add(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Append ``row`` (flushed to disk); returns it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return row

    def ordinary(self, window: int = WINDOW, kind: str = "night") -> List[Dict[str, Any]]:
        """The newest ``window`` ordinary nights' rows (``kind="day"``: the days between them)."""
        nights = [r for r in self.rows() if r.get("kind") == kind and r.get("ordinary")]
        return nights[-window:]

    def thresholds(self, window: int = WINDOW, minimum: int = MIN_NIGHTS,
                   margin: Optional[float] = None, days: int = 0) -> Optional[Dict[str, float]]:
        """Each measure's threshold: ``margin`` (the owner's, ``margin()``, by default) times the most
        the newest ``window`` ordinary nights changed it, never under ``FLOOR``; None until
        ``minimum`` ordinary nights are measured. ``days``: the days of its life the comparison
        spans (a check after a move across nights): each adds ``margin`` times the most an ordinary
        day changed the measure (its day learning, its policy, what it met; none measured: 0)."""
        margin = globals()["margin"]() if margin is None else float(margin)
        nights = self.ordinary(window)
        if len(nights) < minimum:
            return None
        out = {}
        for measure in MEASURES:
            values = [float(changes[measure]) for changes in (_changes(r) for r in nights)
                      if changes.get(measure) is not None]
            out[measure] = max(margin * max(values), FLOOR) if values else FLOOR
        if days > 0:
            for measure, most in self.most_a_day(window).items():
                out[measure] += int(days) * margin * most
        return out

    def most_a_day(self, window: int = WINDOW) -> Dict[str, float]:
        """The most the newest ``window`` ordinary days changed each measure (0 where none did)."""
        out = {}
        for measure in MEASURES:
            values = [float(changes[measure]) for changes in map(_changes, self.ordinary(window, "day"))
                      if changes.get(measure) is not None]
            out[measure] = max(values) if values else 0.0
        return out

    @property
    def morning_path(self) -> Path:
        """Where the being as the last night left it is kept: ``<checkpoint>.continuity.morning.json``."""
        return self.path.with_suffix(".morning.json")

    def waiting(self, minimum: int = MIN_NIGHTS) -> str:
        """Why there are no thresholds yet, in words, or "" when there are."""
        have = len(self.ordinary())
        if have >= minimum:
            return ""
        return (f"its continuity is judged against ordinary nights, and {have} of the {minimum} "
                f"needed are measured")

    def summary(self) -> List[str]:
        """Its measured nights and thresholds, in lines for the owner."""
        rows = self.rows()
        nights = self.ordinary()
        lines = [f"Continuity of self, measured ({self.path}):",
                 f"  {len(rows)} measurements; {len(nights)} ordinary nights in the window, "
                 f"{len(self.ordinary(kind='day'))} ordinary days between them"]
        thresholds = self.thresholds()
        if thresholds is None:
            lines.append(f"  no thresholds yet: {self.waiting()}")
        else:
            days = self.most_a_day()
            for measure in MEASURES:
                values = [float(c[measure]) for c in map(_changes, nights) if c.get(measure) is not None]
                most = max(values) if values else 0.0
                lines.append(f"  {measure:12s} an ordinary night: at most {most:.4g}; threshold "
                             f"{thresholds[measure]:.4g}; an ordinary day: at most {days[measure]:.4g}")
        for row in [r for r in rows if r.get("kind") not in ("night", "day")][-5:]:
            lines.append(f"  {row.get('kind')}: {row.get('verdict', '')} {row.get('what', '')}")
        return lines


def _changes(row: Dict[str, Any]) -> Dict[str, Any]:
    """A log row's measured changes."""
    return dict((row.get("drift") or {}).get("changes") or {})


def night_row(before: Snapshot, after: Snapshot, kind: str = "night", ordinary: bool = True,
              what: str = "", thresholds: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """A row of the log (and of the research record): the two snapshots compared."""
    drift = compare(before, after)
    verdict = judge(drift, thresholds)
    return {"name": NAME, "version": VERSION, "kind": kind, "ordinary": bool(ordinary),
            "what": what, "at": after.at, "before_at": before.at, "drift": drift.as_dict(),
            "passed": verdict.passed, "verdict": verdict.words(),
            "broken": [list(b) for b in verdict.broken], "thresholds": thresholds,
            "shape_before": before.shape, "shape_after": after.shape,
            "seconds": round(float(before.seconds) + float(after.seconds), 3)}


def recorder(research) -> Optional[Callable[[Dict[str, Any]], None]]:
    """A row's writer into the research record (``ResearchCapture.measure``): a ``measure`` row
    named ``continuity_of_self`` with its numbers (each measure's change, the thresholds, whether
    it passed and was undone) and its verdict in words; None without a record."""
    if research is None or not hasattr(research, "measure"):
        return None

    def write(row: Dict[str, Any]) -> None:
        result = {"changes": {k: v for k, v in _changes(row).items() if v is not None},
                  "thresholds": dict(row.get("thresholds") or {}), "passed": bool(row.get("passed")),
                  "undone": bool(row.get("undone")), "ordinary": bool(row.get("ordinary")),
                  "seconds": row.get("seconds")}
        research.measure(NAME, result=result, version=str(VERSION), kind=row.get("kind"),
                         what=row.get("what", ""), lines=[str(row.get("verdict", ""))])
    return write


# ------------------------------------------------------------------ guarding a step
@dataclass
class Guarded:
    """A step taken under the battery: what it returned, the verdict, whether it was undone,
    and its row."""

    result: Any
    verdict: Verdict
    undone: bool
    row: Dict[str, Any]


def guarded(step: Callable[[], Any], being: Callable[[], Being], log: NightLog, kind: str = "growth",
            what: str = "", undo: Optional[Callable[[Any], None]] = None,
            record: Optional[Callable[[Dict[str, Any]], None]] = None,
            say: Callable[[str], None] = print) -> Guarded:
    """Take ``step`` with the battery before and after it. ``being`` makes the being as it is at
    each (the step may change its brain's shape). Past a threshold, or with anything lost, the
    step is taken back (``undo(result)``, by default the result's ``take_back``). The row goes to
    ``log`` and to ``record``, kept or not. Refuses (``RuntimeError``) before taking the step when
    there are no thresholds yet: the step waits for the ordinary nights that set them."""
    thresholds = log.thresholds()
    if thresholds is None:
        raise RuntimeError(log.waiting())
    before = take(being())
    result = step()
    after = take(being(), reference=before)
    row = night_row(before, after, kind=kind, ordinary=False, what=what, thresholds=thresholds)
    verdict = judge(compare(before, after), thresholds)
    undone = False
    if not verdict.passed:
        (undo or (lambda r: r.take_back()))(result)
        undone = True
        row["undone"] = True
        say(f"[continuity] {what or kind} undone: {verdict.words()}")
    else:
        say(f"[continuity] {what or kind}: {verdict.words()}")
    log.add(row)
    if record is not None:
        try:
            record(row)
        except Exception as error:  # noqa: BLE001 — the record's failure never changes the verdict
            say(f"[continuity] not recorded: {type(error).__name__}: {error}")
    return Guarded(result, verdict, undone, row)


class NightWatch:
    """The battery at a night's two ends: ``evening`` before its first phase, ``morning`` after
    its last. The night's change is kept in the log; a night in which nothing grew, moved or
    changed its senses is ordinary, and sets the thresholds."""

    def __init__(self, log: NightLog, record: Optional[Callable[[Dict[str, Any]], None]] = None,
                 say: Callable[[str], None] = print):
        self.log, self.record, self.say = log, record, say
        self.before: Optional[Snapshot] = None

    def evening(self, being: Being) -> None:
        """The battery as the night begins; a failure is said and the night goes on unmeasured.
        Where the last night left a morning's reading, the day between them is written too
        (``day``)."""
        try:
            self.before = take(being)
        except Exception as error:  # noqa: BLE001 — a measurement never costs a night
            self.before = None
            self.say(f"[continuity] the evening's measurement failed: {type(error).__name__}: {error}")
            return
        self.day()

    def day(self) -> Optional[Dict[str, Any]]:
        """The day between the last night's morning (kept beside the log) and this evening: a row of
        ``kind: "day"`` (ordinary when the two were measured within ``DAY_HOURS``), in the log and to
        ``record``; None without both. Its recall is compared as a share (the evening cues the
        episodes it holds now) and its description is not compared (the evening speaks afresh)."""
        path = self.log.morning_path
        if self.before is None or not path.exists():
            return None
        try:
            morning = Snapshot.from_json(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as error:
            self.say(f"[continuity] the last morning's reading did not read back: {error}")
            return None
        hours = (float(self.before.at) - float(morning.at)) / 3600.0
        row = night_row(morning, self.before, kind="day", ordinary=0.0 <= hours <= DAY_HOURS,
                        what=f"the day since the last night ({hours:.1f} h): its day learning, its policy, "
                             f"what it met", thresholds=self.log.thresholds())
        self.log.add(row)
        if self.record is not None:
            try:
                self.record(row)
            except Exception as error:  # noqa: BLE001
                self.say(f"[continuity] not recorded: {type(error).__name__}: {error}")
        return row

    def morning(self, being: Being, ordinary: bool, what: str = "") -> Optional[Dict[str, Any]]:
        """The battery as the night ends, compared with the evening's: its row (kept in the log,
        and given to ``record``), or None when either end could not be measured."""
        if self.before is None:
            return None
        try:
            after = take(being, reference=self.before)
        except Exception as error:  # noqa: BLE001
            self.say(f"[continuity] the morning's measurement failed: {type(error).__name__}: {error}")
            return None
        thresholds = self.log.thresholds()
        row = night_row(self.before, after, kind="night", ordinary=ordinary, what=what,
                        thresholds=thresholds)
        self.log.add(row)
        try:                                       # what the next evening measures the day from
            kept = self.log.morning_path
            temporary = kept.with_name(kept.name + ".tmp")
            temporary.write_text(json.dumps(after.to_json(), default=str), encoding="utf-8")
            os.replace(temporary, kept)
        except OSError as error:
            self.say(f"[continuity] the morning's reading was not kept: {error}")
        if self.record is not None:
            try:
                self.record(row)
            except Exception as error:  # noqa: BLE001
                self.say(f"[continuity] not recorded: {type(error).__name__}: {error}")
        changes = {k: round(v, 5) for k, v in row["drift"]["changes"].items() if v is not None}
        self.say(f"[continuity] tonight ({'ordinary' if ordinary else what or 'it changed'}): {changes}")
        return row


# ------------------------------------------------------------------ the owner's command
def main(argv: Optional[Sequence[str]] = None) -> int:
    """``snapshot``, ``check`` and ``nights`` (the module's docstring)."""
    top = argparse.ArgumentParser(prog="python -m brain.eval.continuity_of_self", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="command", required=True)
    for name in ("snapshot", "check", "nights"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", type=Path, required=True)
        if name != "nights":
            p.add_argument("--state", type=Path, default=None, help="its mind state (its episodes and people beside)")
            p.add_argument("--device", default="cpu")
        if name == "snapshot":
            p.add_argument("--out", type=Path, required=True)
        if name == "check":
            p.add_argument("--against", type=Path, required=True, help="a snapshot taken before")
            p.add_argument("--kind", default="move", help="what changed: move, senses, growth")
            p.add_argument("--what", default="", help="in words, for the log")
            p.add_argument("--days", type=int, default=0,
                           help="the nights of its life between the snapshot and this check: each allows "
                                "what an ordinary day changes on top (its day learning, what it met)")
    args = top.parse_args(argv)
    if args.command == "nights":
        for line in NightLog.beside(args.checkpoint).summary():
            print(line)
        return 0
    being = Being.load(args.checkpoint, args.state, args.device)
    if args.command == "snapshot":
        snap = take(being)
        args.out.write_text(json.dumps(snap.to_json()), encoding="utf-8")
        print(f"Snapshot of {args.checkpoint} in {snap.seconds:.0f}s: {args.out}")
        return 0
    before = Snapshot.from_json(json.loads(args.against.read_text(encoding="utf-8")))
    after = take(being, reference=before)
    log = NightLog.beside(args.checkpoint)
    thresholds = log.thresholds(days=max(int(args.days), 0))
    row = night_row(before, after, kind=args.kind, ordinary=False, what=args.what, thresholds=thresholds)
    log.add(row)
    print(json.dumps({k: row[k] for k in ("kind", "passed", "verdict")}, default=str))
    for measure, value in row["drift"]["changes"].items():
        print(f"  {measure:12s} {'-' if value is None else f'{value:.4g}'}  {row['drift']['detail'].get(measure, '')}")
    if thresholds is None:
        print(f"  (no thresholds: {log.waiting()}; only what was lost is judged)")
    return 0 if row["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
