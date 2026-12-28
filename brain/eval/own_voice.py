"""Own-voice recognition: does it know its own voice by ear, and what carries it?

A child learns early to tell its own voice from others', and the cue it has that no one else's
voice brings is the efference copy of its own speaking: the motor plan that preceded the sound.
The being speaks aloud (``world/voices.py``: its own voice, the being file's) and hears itself
through its own ears as it hears anyone: nothing in the sound, or beside it, says whose voice it
is (nor in what it perceives: its voice token carried an ``own`` flag and its heard text "me:",
both removed in round eight). What it has is what a person has: the efference copy of its last
action (``senses.efference``) and of its speech (``senses.speech_copy``, round eight): what it
said and when, the words its ear's window should hold by its plan, which the cerebellum's
forward model of its own voice turns into the sound it expects, taken away from what it hears
(``embodiment.wiring.discharge``).

**The measure.** A being lives a stretch in the reference house with a person beside it,
the two taking turns to speak aloud, the same lines (``live``). Each moment is labelled, from
the world's side (never shown to the brain), by whose voice its ear's window holds: its own,
another's, or neither (``Lived.labels``); a window that holds both is left out, so what one
moment hears is one voice. The moments are then perceived again
(``replay``), **by ear alone**: the words' text is left out of every moment, so the text path's
own label could not answer (until round eight it heard its own lines back as text marked as its
own, "me: ...", and its voice token carried an ``own`` feature; neither is perceived now). Two pathways are read, each by a regularised linear
reader cross-validated over folds of moments (``awareness.fit_reader``), scored as AUROC (chance
0.5), its verdict from a permutation of the labels:

* ``auditory``: the auditory cortex's pooled output (``audio``);
* ``self``: what the self measures of each moment (``self_system.observe``: its interoceptive
  reading, the self-state the next moment perceives, carried from moment to moment as the
  life carries it).

**The control.** The same moments perceived again with the efference copies shuffled across
them, the action's and the speech's together: the copy no longer goes with what was said. **Carried by**: a pathway that tells the
voices apart with the copy shuffled as well as without carries it in the sound (its voice is
unlike the other's: that is telling voices apart, not knowing its own); one that tells them
apart only with the true copy carries it in the efference copy (it knows its voice by having
spoken it); neither, nothing yet.

**The double** (``double=True``): the other speaks in the being's own voice, and every window
is heard at one level (its own voice is otherwise the loudest in its own ears, as anyone's is:
a cue of the sound, not of knowing it), so the sound alone cannot tell them apart; only the
efference copy can. That is the condition that tests self-recognition rather than voice
identity, as a mirror test's control does for a face.

What the efference copy carries, said here because the measure rests on it: until round eight,
the speaking decision, one bit, on the moment after the words were sent; not the words, not how
long they take to say. Since then also the speech's own copy (``senses.SpeechCopy``): the words,
and when by its plan they sound (from the moment after they were sent, a quarter second a word
at its pace), aligned to each window its ear hears. Not when their sound truly begins (it begins
when the voice has made it: at once from the cache, or some moments later): the plan, as a motor
plan is.
"""

from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch

from .awareness import _standardise, _verdict, fit_reader
from .selfhood import ABOVE, INSUFFICIENT

OWN, OTHER = 1, 0
#: The lines both say, in turn: each said by the being and then by the other, so what is said
#: (and how long it takes to say) cannot tell them apart.
LINES = ("I can hear you now.", "What is that?", "Can I come with you?", "Hello there.")
#: The two pathways read, and what of the brain's outputs each is.
PATHWAYS = ("auditory", "self")


@dataclass
class Lived:
    """A stretch lived with voices: per moment, what was perceived (``moments``, their words'
    text left out), the audio window its ear held (``audio``), and whose voice was sounding
    then (``labels``: ``OWN``, ``OTHER`` or None)."""

    moments: List[object] = field(default_factory=list)
    audio: List[torch.Tensor] = field(default_factory=list)
    labels: List[Optional[int]] = field(default_factory=list)
    being: object = None
    double: bool = False


def live(cfg, synthesiser=None, ticks: int = 480, every: int = 24, double: bool = False,
         seed: int = 0, person: str = "Marit") -> Lived:
    """A being (``Kit``) and ``person`` 1.5 m apart in the reference house, taking turns to
    speak aloud every ``every`` ticks (the being's lines sent as its action, as the life sends
    them; the person's said by the world), for ``ticks`` ticks. ``synthesiser``: the voices'
    (the tone stand-in by default). ``double``: the person speaks in the being's own voice.
    Each line's sound is waited for before the next tick (an evaluation may wait; the world
    never does), so it sounds from the moment after it was said."""
    from world import World
    from world.api import Action
    from world.voices import ToneSynthesiser, Voices, being_voice

    from ..embodiment.hearing import Ear, listen
    from ..embodiment.life import Being

    voices = Voices(synthesiser or ToneSynthesiser())
    world = World(seed=seed, start="10:00", voices=voices)
    for other in world.people.values():
        other.do([])
        other.character = dataclasses.replace(other.character, talks=False)
        other.agent.present = other.agent.name == person
    speaker = world.agent(person)
    if double:
        world.people[speaker.id].character = dataclasses.replace(
            world.people[speaker.id].character, voice=being_voice().as_dict())
    being = Being("Kit", world)
    being.join()
    being.ear = Ear(cfg)
    world.place_agent("Kit", 2.5, 2.0, 0.0)
    world.place_agent(person, 4.0, 2.0, math.pi)
    being.observation = world.observe("Kit")
    out = Lived(being=being, double=double)
    sounding: List[List[float]] = []                  # [owner, ticks left]
    played: List[set] = []                            # whose voice sounded at each tick
    window = math.ceil(int(cfg.audio_samples) / max(int(round(0.2 * int(cfg.sample_rate))), 1))
    turn = 0
    try:
        for tick in range(ticks):
            action = Action()
            if tick % every == 0:
                line = LINES[(turn // 2) % len(LINES)]
                if turn % 2 == 0:
                    action = Action(say=line)
                else:
                    world.say(person, line)
                turn += 1
            being.send(action, "none")
            _settle(voices)
            for meta, pcm in world.audio.get("Kit", []):       # the world's side, never shown
                seconds = len(pcm) / 2 / max(int(meta["rate"]), 1)
                owner = OWN if float(meta.get("distance", 1.0)) == 0.0 else OTHER
                sounding.append([owner, math.ceil(seconds / 0.2)])
            listen(being, being.ear)
            heard_by_ear = dataclasses.replace(being.observation, heard=[])
            out.moments.append(being.perceiver.moment(heard_by_ear, being.last_action, being.last_kind,
                                                      being.last_agency))
            out.audio.append(being.sound(cfg).clone())
            played.append({owner for owner, left in sounding if left > 0})
            held = set().union(*played[-window:])            # whose voice the window holds
            out.labels.append(next(iter(held)) if len(held) == 1 and played[-1] else None)
            for each in sounding:
                each[1] -= 1
            sounding = [each for each in sounding if each[1] > 0]
    finally:
        voices.close()
    return out


def _settle(voices, timeout: float = 10.0) -> None:
    """Wait (an evaluation, not the world) until every line asked for has its sound."""
    import time

    deadline = time.monotonic() + timeout
    while voices.pending and time.monotonic() < deadline:
        time.sleep(0.005)


@torch.no_grad()
def replay(model, cfg, lived: Lived, efference: Optional[Sequence[int]] = None,
           tokenizer=None, level: Optional[float] = None) -> Dict[str, torch.Tensor]:
    """The lived moments perceived again in order, memory carried, by ear alone (their text was
    left out when they were lived); ``efference``: the order to take the efference copies in
    (a shuffle: the control); ``level``: every window that holds sound heard at this RMS.
    Returns each pathway's reading per moment, ``[T, D]``."""
    from ..data.tokenizer import tokenizer_for
    from ..embodiment.life import encode_inputs
    from ..selfhood import InteroceptiveState

    tokenizer = tokenizer or tokenizer_for(cfg)
    device = next(model.parameters()).device
    dtype = cfg.torch_dtype
    model.eval()
    memory = model.initial_memory(1, device).to(dtype)
    previous = None
    felt = InteroceptiveState().to_tensor(1, device, dtype)
    order = list(efference) if efference is not None else list(range(len(lived.moments)))
    # The whole efference copy goes together: the action's and its speech's (round eight).
    copies = [(lived.moments[i].efference, getattr(lived.moments[i], "speech", None)) for i in order]
    readings: Dict[str, List[torch.Tensor]] = {name: [] for name in PATHWAYS}
    for index, moment in enumerate(lived.moments):
        moment = dataclasses.replace(moment, efference=copies[index][0], speech=copies[index][1])
        inputs, _, _ = encode_inputs(
            cfg, device, tokenizer, [moment], [lived.being], memory=memory, narrative=None,
            drives=torch.zeros(1, cfg.drive_dim), telemetry=torch.zeros(1, cfg.telemetry_dim),
            age=torch.zeros(1, 1), interoception=felt, previous=previous)
        if inputs.get("audio") is not None:
            window = lived.audio[index].reshape(1, -1).float()
            rms = float(window.pow(2).mean().sqrt())
            if level is not None and rms > 1e-4:
                window = window * (level / rms)
            inputs["audio"] = window.to(device, dtype)
        outputs = model.encode(**inputs)
        memory, previous = outputs["memory"], outputs.get("sources")
        observed = model.self_system.observe(memory, surprise=torch.zeros(1, device=device),
                                             workspace=outputs["workspace"])
        felt = observed["tensor"].to(dtype)                 # what the next moment perceives of itself
        readings["auditory"].append(outputs["audio"][0].float().cpu())
        readings["self"].append(observed["tensor"][0].float().cpu())
    return {name: torch.stack(rows) for name, rows in readings.items()}


def _auroc(features: torch.Tensor, labels: torch.Tensor, folds: int, seed: int) -> float:
    """Cross-validated AUROC of a linear reader of ``features`` for ``labels`` (0/1)."""
    from ..selfhood.metacognition import confidence_auroc

    generator = random.Random(seed)
    index = list(range(len(labels)))
    generator.shuffle(index)
    scores = torch.zeros(len(labels), dtype=torch.float64)
    for fold in range(folds):
        test = index[fold::folds]
        train = [i for i in index if i not in set(test)]
        if len(set(labels[train].tolist())) < 2:
            continue
        a, b = _standardise(features[train], features[test])
        reader = fit_reader(a, labels[train], 2, steps=100)
        scores[test] = reader(b)[:, 1]
    return float(confidence_auroc(scores.tolist(), labels.tolist()))


def recognition(model, cfg, lived: Lived, folds: int = 4, null_draws: int = 39, seed: int = 0,
                tokenizer=None) -> Dict[str, object]:
    """Own-voice recognition on ``lived`` (see the module): each pathway's AUROC with the true
    efference copies and with them shuffled, each with its verdict against the labels shuffled,
    and what carries it. Moments of each kind are balanced (the larger set subsampled); 39 draws
    of the shuffled labels, so p can fall below 0.05. The double's windows are heard at one level."""
    picked = [i for i, label in enumerate(lived.labels) if label is not None]
    own = [i for i in picked if lived.labels[i] == OWN]
    other = [i for i in picked if lived.labels[i] == OTHER]
    if min(len(own), len(other)) < 8:
        return {"verdict": INSUFFICIENT, "missing": "at least 8 moments of its own voice and 8 of another's",
                "n_own": len(own), "n_other": len(other)}
    generator = random.Random(seed)
    count = min(len(own), len(other))
    chosen = sorted(generator.sample(own, count) + generator.sample(other, count))
    labels = torch.tensor([lived.labels[i] for i in chosen])
    shuffle = list(range(len(lived.moments)))
    generator.shuffle(shuffle)
    level = 0.1 if lived.double else None
    readings = {"intact": replay(model, cfg, lived, tokenizer=tokenizer, level=level),
                "efference_shuffled": replay(model, cfg, lived, efference=shuffle, tokenizer=tokenizer,
                                             level=level)}
    pathways: Dict[str, Dict[str, object]] = {}
    for name in PATHWAYS:
        entry: Dict[str, object] = {}
        for condition, read in readings.items():
            features = read[name][chosen].double()
            observed = _auroc(features, labels, folds, seed)
            null = []
            for draw in range(null_draws):
                shuffled = labels[torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed + draw))]
                null.append(_auroc(features, shuffled, folds, seed))
            verdict, p = _verdict(observed, null)
            entry[condition] = {"auroc": observed, "p": p, "verdict": verdict}
        entry["carried_by"] = _carried(entry)
        pathways[name] = entry
    best = max(PATHWAYS, key=lambda n: pathways[n]["intact"]["auroc"])
    carried = sorted({pathways[n]["carried_by"] for n in PATHWAYS} - {"nothing yet"}) or ["nothing yet"]
    return {"verdict": pathways[best]["intact"]["verdict"], "auroc": pathways[best]["intact"]["auroc"],
            "chance": 0.5, "control": {n: pathways[n]["efference_shuffled"]["auroc"] for n in PATHWAYS},
            "pathways": pathways, "carried_by": carried, "n_own": count, "n_other": count,
            "double": lived.double,
            "caveat": ("by ear alone: the words' text is left out (its text path marks its own lines as its "
                       "own); a voice unlike the other's is told apart by its sound, which is not knowing "
                       "it as its own: the double, the other speaking in its voice, tests that")}


def _carried(entry: Dict[str, Dict[str, object]]) -> str:
    """What carries a pathway's telling apart (see the module)."""
    intact, shuffled = entry["intact"], entry["efference_shuffled"]
    if shuffled["verdict"] == ABOVE:
        return "the sound (it tells them apart with its efference copy shuffled)"
    if intact["verdict"] == ABOVE:
        return "its efference copy (shuffled, it no longer tells them apart)"
    return "nothing yet"


def lines(result: Dict[str, object]) -> List[str]:
    """The measure as lines for the self-awareness report."""
    label = "own voice" + (" (double)" if result.get("double") else "")
    if result.get("verdict") == INSUFFICIENT:
        return [f"  {label:16s} {INSUFFICIENT}: {result.get('missing')}"]
    out = [f"  {label:16s} tells its own voice from another's by ear: AUROC {result['auroc']:.3f} vs chance "
           f"0.5 — {result['verdict']}; carried by {', '.join(result['carried_by'])}"]
    for name, entry in result["pathways"].items():
        out.append(f"                   {name}: {entry['intact']['auroc']:.3f} ({entry['intact']['verdict']}), "
                   f"efference copy shuffled {entry['efference_shuffled']['auroc']:.3f} "
                   f"({entry['efference_shuffled']['verdict']})")
    return out
