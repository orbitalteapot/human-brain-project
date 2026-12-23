"""Is it aware of itself? The tests current science can actually run.

Whether a system *experiences* being itself cannot be settled for any machine. What can
be measured is functional self-awareness: whether its picture of itself depends on its
actual internal state, whether it knows itself better than watching it would reveal,
whether it tells its own doing from others', and whether it tracks who knows what. Each
test here has a control, so passing means something and a fluent confabulator fails.

1. **Injection** (after the concept-injection paradigm used on language models). A
   perturbation is planted in one stream entering the workspace — noise, or a real
   percept or memory taken from another moment — and two things are measured:

   * *grounding*: does the self's measured state change, against an identical run of
     the same moment without the injection? (paired, with a permutation test)
   * *detection* and *identification*: can a reader of the self's state alone — with
     no counterfactual to compare against — tell injected moments from clean ones, and
     say which stream, **on kinds of injection it was never fitted on**? A reader fitted
     and tested on the same kind is a trained detector; generalising to unseen kinds is
     what counts. A shuffled-label reader is the control.

2. **Privileged self-knowledge.** Does its measured self-state predict its next choice
   better than everything observable about the situation does? Held-out log-loss of a
   predictor given only observables, against one also given the self-state, with the
   self-states shuffled across decisions as the control. A self that adds nothing an
   observer could not get from watching is not known from the inside.

3. **Self-recognition.** Are its own past words more predictable to it than other
   people's? Necessary but weak — any generator favours its own samples — so it is
   reported as such and never as evidence on its own.

4. **Knowledge attribution.** For things it was told, does its memory, cued by the
   question, bring back the episode with *who* told it? The beginning of a self/other
   distinction at the level of knowledge: I know this; you told me.
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..selfhood.interoception import CHANNELS
from ..selfhood.metacognition import confidence_auroc
from .selfhood import ABOVE, AT, BELOW, INSUFFICIENT, paired_permutation_test

STREAMS = ("vision", "hearing", "reading", "memory")
_STREAM_ARGUMENT = {"vision": "slots", "hearing": "audio_frames",
                    "reading": "text_tokens", "memory": "memory_tokens"}
KINDS = ("noise", "foreign", "amplify")


# ------------------------------------------------------------------ readers
def _standardise(train: torch.Tensor, test: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale by the training set; a channel constant in training carries nothing."""
    train, test = train.double(), test.double()
    mean, std = train.mean(0, keepdim=True), train.std(0, keepdim=True)
    live = std > 1e-9
    std = torch.where(live, std, torch.ones_like(std))
    return ((train - mean) / std) * live, ((test - mean) / std) * live


def fit_reader(features: torch.Tensor, labels: torch.Tensor, classes: int,
               l2: float = 1e-2, steps: int = 300) -> Callable[[torch.Tensor], torch.Tensor]:
    """A regularised linear reader: the simplest thing that could read a state.

    Linear on purpose. A deep reader could learn to detect injections from anything,
    including artefacts of how they were made; a linear one can only find information
    the self-state already lays out.
    """
    features = features.double()
    weight = torch.zeros(features.shape[1], classes, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(classes, dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS([weight, bias], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = F.cross_entropy(features @ weight + bias, labels.long()) + l2 * weight.pow(2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    weight, bias = weight.detach(), bias.detach()
    return lambda x: (x.double() @ weight + bias).softmax(dim=-1)


def _verdict(observed: float, null: Sequence[float], higher_is_better: bool = True) -> Tuple[str, float]:
    """Permutation verdict. Needs at least 19 null draws for p < 0.05 to be possible."""
    if not null:
        return INSUFFICIENT, 1.0
    if higher_is_better:
        p = (sum(1 for v in null if v >= observed) + 1) / (len(null) + 1)
        worse = (sum(1 for v in null if v <= observed) + 1) / (len(null) + 1)
    else:
        p = (sum(1 for v in null if v <= observed) + 1) / (len(null) + 1)
        worse = (sum(1 for v in null if v >= observed) + 1) / (len(null) + 1)
    if p < 0.05:
        return ABOVE, p
    if worse < 0.05:
        return BELOW, p
    return AT, p


# ---------------------------------------------------------------- injection
@dataclass
class InjectionTrial:
    stream: str
    kind: str
    strength: float
    moment: int                 # which moment it was planted in
    clean: List[float]          # self-state at the moment, without the injection
    injected: List[float]       # the same moment, with it


class _Snapshot:
    """Everything a moment of perception mutates, so one moment can be lived twice.

    The model's weights do not change in eval; what does is the session's carried
    state, the running statistics of the self's monitor, the cerebellum's last
    prediction, curiosity's streams and the event segmenter. Episodic writes are
    suppressed for the duration of the test so trials cannot leak into each other.
    """

    def __init__(self, session):
        self.session = session
        brain = session.model
        self.buffers = {name: b.detach().clone() for name, b in brain.named_buffers()}
        self.items = {
            "state": copy.deepcopy(session.state),
            "predicted": None if session._predicted_next is None else session._predicted_next.clone(),
            "curiosity": copy.deepcopy(session.curiosity),
            "segmenter": copy.deepcopy(session.segmenter),
            "monitor": copy.deepcopy(brain.self_system.monitor),
            "appraisal": brain.self_system._last_appraisal,
            "outputs": session.last_outputs,
            "observation": session.self_observation,
            "understanding": session.last_understanding,
        }

    def restore(self) -> None:
        s, brain, it = self.session, self.session.model, self.items
        with torch.no_grad():
            for name, b in brain.named_buffers():
                if name in self.buffers and b.shape == self.buffers[name].shape:
                    b.copy_(self.buffers[name])
        s.state = copy.deepcopy(it["state"])
        s._predicted_next = None if it["predicted"] is None else it["predicted"].clone()
        s.curiosity = copy.deepcopy(it["curiosity"])
        s.segmenter = copy.deepcopy(it["segmenter"])
        brain.self_system.monitor = copy.deepcopy(it["monitor"])
        brain.self_system._last_appraisal = it["appraisal"]
        s.last_outputs, s.self_observation = it["outputs"], it["observation"]
        s.last_understanding = it["understanding"]


@contextmanager
def _no_episodic_writes(session):
    original = session.episodic.write
    session.episodic.write = lambda *args, **kwargs: None
    try:
        yield
    finally:
        session.episodic.write = original


def self_state(session) -> List[float]:
    """The self's measured state at this moment: its interoceptive channels."""
    state = session.self_observation["state"]
    return [float(getattr(state, name, 0.0)) for name in CHANNELS]


def _inject(module, kind: str, stream: str, strength: float, bank: Dict[str, List[torch.Tensor]],
            generator: torch.Generator):
    argument = _STREAM_ARGUMENT[stream]

    def hook(_module, args, kwargs):
        value = kwargs.get(argument)
        if value is None or not torch.is_tensor(value) or value.numel() == 0:
            return None
        if kind == "noise":
            rms = value.float().pow(2).mean().sqrt().clamp_min(1e-6)
            noise = torch.randn(value.shape, generator=generator).to(value.device, value.dtype)
            kwargs[argument] = value + strength * rms.to(value.dtype) * noise
        elif kind == "amplify":
            kwargs[argument] = value * (1.0 + strength)
        elif kind == "foreign":
            candidates = [t for t in bank.get(stream, []) if t.shape == value.shape]
            if not candidates:
                return None
            other = candidates[int(torch.randint(len(candidates), (1,), generator=generator))]
            kwargs[argument] = (1 - min(strength, 1.0)) * value + min(strength, 1.0) * other.to(value)
        return args, kwargs

    return module.register_forward_pre_hook(hook, with_kwargs=True)


def _capture_bank(session, texts: Sequence[str]) -> Dict[str, List[torch.Tensor]]:
    """Real stream contents from other moments, for 'foreign' injections."""
    bank: Dict[str, List[torch.Tensor]] = {s: [] for s in STREAMS}

    def grab(_module, args, kwargs):
        for stream, argument in _STREAM_ARGUMENT.items():
            value = kwargs.get(argument)
            if torch.is_tensor(value) and value.numel():
                bank[stream].append(value.detach().clone())

    handle = session.model.prefrontal_cortex.register_forward_pre_hook(grab, with_kwargs=True)
    snapshot = _Snapshot(session)
    try:
        with torch.no_grad(), _no_episodic_writes(session):
            for text in texts:
                session.perceive(text)
    finally:
        handle.remove()
        snapshot.restore()
    return bank


def injection_trials(
    session,
    moments: Sequence[Sequence[str]],
    streams: Sequence[str] = STREAMS,
    kinds: Sequence[str] = KINDS,
    strength: float = 1.0,
    seed: int = 0,
) -> List[InjectionTrial]:
    """Live each moment twice — clean and injected — from the same starting state.

    ``moments`` are short contexts (lists of utterances); the last utterance of each is
    the moment the injection happens. Every (moment, stream, kind) gives one paired
    trial, so the only difference between the two runs is the injection itself.
    """
    generator = torch.Generator().manual_seed(seed)
    streams = [s for s in streams if s not in ("vision", "hearing") or s in getattr(session.cfg, "modalities", (s,))]  # a sense it was made without has no stream to inject into
    bank = _capture_bank(session, [m[-1] for m in moments])
    trials: List[InjectionTrial] = []
    start = _Snapshot(session)
    with torch.no_grad(), _no_episodic_writes(session):
        for index, moment in enumerate(moments):
            for stream in streams:
                for kind in kinds:
                    start.restore()
                    for text in moment[:-1]:
                        session.perceive(text)
                    before = _Snapshot(session)
                    session.perceive(moment[-1])
                    clean = self_state(session)
                    before.restore()
                    handle = _inject(session.model.prefrontal_cortex, kind, stream, strength, bank, generator)
                    try:
                        session.perceive(moment[-1])
                    finally:
                        handle.remove()
                    trials.append(InjectionTrial(stream, kind, strength, index, clean, self_state(session)))
    start.restore()
    return trials


def injection_awareness(trials: Sequence[InjectionTrial], seed: int = 0,
                        null_draws: int = 40) -> Dict[str, object]:
    """Grounding, then detection and identification on held-out kinds."""
    if len(trials) < 12:
        return {"verdict": INSUFFICIENT, "missing": "at least 12 paired injection trials", "n": len(trials)}

    # --- grounding: does the self's state move at all, against its own twin?
    change = [math.dist(t.clean, t.injected) for t in trials]
    zero = [0.0] * len(change)
    grounding_p = paired_permutation_test(change, zero, trials=2000, seed=seed)
    per_stream = {s: sum(math.dist(t.clean, t.injected) for t in trials if t.stream == s)
                  / max(1, sum(1 for t in trials if t.stream == s)) for s in {t.stream for t in trials}}

    # --- detection on held-out kinds AND held-out moments. The clean run of a moment is
    # the same whatever kind is planted in it, so a reader tested on moments it was
    # fitted on could recognise the clean points it saw rather than read an injection.
    kinds = sorted({t.kind for t in trials})
    streams = sorted({t.stream for t in trials})
    moments = sorted({t.moment for t in trials})
    halves = [set(moments[0::2]), set(moments[1::2])]
    detection, identification = [], []
    generator = random.Random(seed)
    draws = max(19, null_draws)          # fewer cannot reach p < 0.05
    null_detection: List[List[float]] = []
    null_identification: List[List[float]] = []
    folds = [(held, half) for held in kinds for half in (0, 1)]
    for held, half in folds:
        train = [t for t in trials if t.kind != held and t.moment not in halves[half]]
        test = [t for t in trials if t.kind == held and t.moment in halves[half]]
        if len(train) < 4 or len(test) < 2:
            continue
        x_train = torch.tensor([t.clean for t in train] + [t.injected for t in train])
        y_train = torch.tensor([0] * len(train) + [1] * len(train))
        x_test = torch.tensor([t.clean for t in test] + [t.injected for t in test])
        y_test = [0] * len(test) + [1] * len(test)
        x_train_s, x_test_s = _standardise(x_train, x_test)
        reader = fit_reader(x_train_s, y_train, 2)
        detection.append(confidence_auroc(reader(x_test_s)[:, 1].tolist(), y_test))

        if len(streams) > 1:
            # Which stream, read from how the self-state moved — the change is what an
            # inner observer has; the absolute state mostly says which moment it is.
            sx_train = torch.tensor([[b - a for a, b in zip(t.clean, t.injected)] for t in train])
            sy_train = torch.tensor([streams.index(t.stream) for t in train])
            sx_test = torch.tensor([[b - a for a, b in zip(t.clean, t.injected)] for t in test])
            sy_test = [streams.index(t.stream) for t in test]
            a, b = _standardise(sx_train, sx_test)
            stream_reader = fit_reader(a, sy_train, len(streams))
            guess = stream_reader(b).argmax(dim=-1).tolist()
            identification.append(sum(int(g == y) for g, y in zip(guess, sy_test)) / len(sy_test))
            fold_null = []
            for _ in range(draws):
                shuffled = sy_train.tolist()
                generator.shuffle(shuffled)
                guess = fit_reader(a, torch.tensor(shuffled), len(streams), steps=60)(b).argmax(dim=-1).tolist()
                fold_null.append(sum(int(g == y) for g, y in zip(guess, sy_test)) / len(sy_test))
            null_identification.append(fold_null)

        fold_null = []
        for _ in range(draws):
            shuffled = y_train.tolist()
            generator.shuffle(shuffled)
            null_reader = fit_reader(x_train_s, torch.tensor(shuffled), 2, steps=60)
            fold_null.append(confidence_auroc(null_reader(x_test_s)[:, 1].tolist(), y_test))
        null_detection.append(fold_null)

    detection_auroc = sum(detection) / len(detection) if detection else float("nan")
    # Each null draw is a shuffled-label reader per fold, averaged over the folds as the
    # observed figure is — so the null has the observed figure's variance.
    def averaged(per_fold: List[List[float]]) -> List[float]:
        return [sum(f[i] for f in per_fold) / len(per_fold) for i in range(draws)] if per_fold else []

    null_detection_mean = averaged(null_detection)
    detection_verdict, detection_p = _verdict(detection_auroc, null_detection_mean)
    result = {
        "n": len(trials),
        "grounding": {"mean_change": sum(change) / len(change), "per_stream": per_stream,
                      "p": grounding_p, "verdict": ABOVE if grounding_p < 0.05 else AT},
        "detection": {"auroc_on_unseen_kinds": detection_auroc,
                      "shuffled_control": sum(null_detection_mean) / max(1, len(null_detection_mean)),
                      "p": detection_p, "verdict": detection_verdict},
    }
    if identification:
        accuracy = sum(identification) / len(identification)
        null = averaged(null_identification)
        verdict, p = _verdict(accuracy, null)
        result["identification"] = {"accuracy_on_unseen_kinds": accuracy, "chance": 1.0 / len(streams),
                                    "shuffled_control": sum(null) / len(null), "p": p, "verdict": verdict}
    result["verdict"] = detection_verdict
    return result


# ------------------------------------------------------- privileged self-knowledge
def observable_features(heard: str, previous_action: str, step: int = 0, elapsed: float = 0.0,
                        dims: int = 32) -> List[float]:
    """What an outside observer has: the words it heard lately, what it did last, how
    far into its turn it is, and how far into the conversation — everything visible
    from watching. Elapsed time matters: the policy keeps learning as it talks, so its
    choices drift, and so do slow channels like familiarity; a watcher sees the drift."""
    vector = [0.0] * dims
    for word in heard.lower().split():
        index = int(hashlib.sha256(word.encode()).hexdigest(), 16) % dims
        vector[index] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    vector = [v / norm for v in vector]
    from ..regions.basal_ganglia import ACTIONS

    vector += [1.0 if previous_action == a else 0.0 for a in ACTIONS]
    vector += [1.0 if step == k else 0.0 for k in range(4)] + [float(step >= 4)]
    vector += [elapsed, elapsed * elapsed]
    return vector


def privileged_self_knowledge(decisions: Sequence[dict], folds: int = 4, seed: int = 0,
                              shuffles: int = 40) -> Dict[str, object]:
    """Does its self-state predict its next choice beyond what an observer can see?"""
    from ..regions.basal_ganglia import ACTIONS

    usable = [d for d in decisions if d.get("self_state") and d.get("action") in ACTIONS]
    # Below about a hundred decisions a linear reader over ~60 features overfits enough
    # to pass by chance: a briefly trained brain passed at 48 decisions (p=0.024) and
    # fell to -0.06 nats, at chance, at 114.
    if len(usable) < 100:
        return {"verdict": INSUFFICIENT, "n": len(usable),
                "missing": "at least 100 logged decisions with self_state (talk to it more)"}
    observed, selves, labels, previous = [], [], [], ""
    recent: List[str] = []
    for index, d in enumerate(usable):
        heard = d.get("heard", "")
        if not recent or recent[-1] != heard:
            recent = (recent + [heard])[-3:]
        step = int(d.get("step", 0) or 0)
        observed.append(observable_features(" ".join(recent), previous, step, index / len(usable)))
        selves.append([float(d["self_state"].get(c, 0.0)) for c in CHANNELS])
        labels.append(ACTIONS.index(d["action"]))
        previous = d["action"]
    obs, own, y = torch.tensor(observed), torch.tensor(selves), torch.tensor(labels)

    def held_out_loss(features: torch.Tensor) -> float:
        n = len(y)
        order = list(range(n))
        random.Random(seed).shuffle(order)
        losses = []
        for f in range(folds):
            test = order[f::folds]
            train = [i for i in order if i not in set(test)]
            a, b = _standardise(features[train], features[test])
            reader = fit_reader(a, y[train], len(ACTIONS))
            p = reader(b).clamp_min(1e-9)
            losses.append(float(F.nll_loss(p.log(), y[test].long())))
        return sum(losses) / len(losses)

    observer = held_out_loss(obs)
    with_self = held_out_loss(torch.cat([obs, own], dim=1))
    generator = random.Random(seed)
    null = []
    for _ in range(shuffles):
        order = list(range(len(own)))
        generator.shuffle(order)
        null.append(held_out_loss(torch.cat([obs, own[order]], dim=1)))
    verdict, p = _verdict(with_self, null, higher_is_better=False)
    if verdict == ABOVE and with_self >= observer:
        # Beating a shuffled self is not enough: it has to beat watching.
        verdict = AT
    return {"n": len(usable), "observer_loss": observer, "with_self_loss": with_self,
            "shuffled_self_loss": sum(null) / len(null), "p": p,
            "gain_nats": observer - with_self, "verdict": verdict}


# ------------------------------------------------------------ self-recognition
@torch.no_grad()
def surprisal(session, text: str) -> float:
    """Mean negative log-likelihood per token of ``text``, written from its current state."""
    outputs = session.last_outputs
    if outputs is None:
        return float("nan")
    tokens = session.tokenizer.encode(text).unsqueeze(0).to(session.device)
    valid = tokens.ne(session.tokenizer.pad_id)[0]
    if int(valid.sum()) < 2:
        return float("nan")
    logits = session.model.language_logits(
        outputs["memory_latent"], tokens, context=outputs.get("workspace_tokens")
    ).float()
    nll = F.cross_entropy(logits[0, : tokens.shape[1]], tokens[0], reduction="none")
    return float(nll[valid].mean())


def self_recognition(session, own: Sequence[str], others: Sequence[str],
                     shuffles: int = 500, seed: int = 0) -> Dict[str, object]:
    """Are its own words more predictable to it than others'? (Necessary, not sufficient.)"""
    own_s = [s for s in (surprisal(session, t) for t in own) if s == s]
    other_s = [s for s in (surprisal(session, t) for t in others) if s == s]
    if len(own_s) < 5 or len(other_s) < 5:
        return {"verdict": INSUFFICIENT, "missing": "at least 5 of its own utterances and 5 of others'"}
    scores = [-s for s in own_s + other_s]
    labels = [1] * len(own_s) + [0] * len(other_s)
    auroc = confidence_auroc(scores, labels)
    generator = random.Random(seed)
    null = []
    for _ in range(shuffles):
        shuffled = labels[:]
        generator.shuffle(shuffled)
        null.append(confidence_auroc(scores, shuffled))
    verdict, p = _verdict(auroc, null)
    return {"auroc": auroc, "p": p, "verdict": verdict, "n_own": len(own_s), "n_others": len(other_s),
            "caveat": "any generator favours its own samples; this is necessary, never sufficient"}


# ---------------------------------------------------------- knowledge attribution
def knowledge_attribution(session, top_k: int = 3) -> Dict[str, object]:
    """Cued by the question, does memory bring back the episode with who told it?"""
    told = [e for e in getattr(session.episodic, "episodes", [])
            if e is not None and e.source == "told" and (e.metadata or {}).get("from")]
    if len(told) < 5:
        return {"verdict": INSUFFICIENT, "missing": "at least 5 things it was told by a named source"}
    sources = [e.metadata["from"] for e in told]
    chance = max(sources.count(s) for s in set(sources)) / len(sources)
    snapshot = _Snapshot(session)
    hits = 0
    with torch.no_grad(), _no_episodic_writes(session):
        for episode in told:
            question = episode.text.split("\n")[0].removeprefix("Q:").strip()
            snapshot.restore()
            session.perceive(question)
            found = session.episodic.search(session.last_outputs["memory_latent"][0], top_k)
            told_found = [f for f in found if f.source == "told" and (f.metadata or {}).get("from")]
            if told_found and told_found[0].metadata["from"] == episode.metadata["from"]:
                hits += 1
    snapshot.restore()
    accuracy = hits / len(told)
    return {"accuracy": accuracy, "chance": chance, "n": len(told),
            "verdict": ABOVE if accuracy > chance + 0.1 else AT}


# ------------------------------------------------------------------- report
def awareness_lines(results: Dict[str, Dict[str, object]]) -> List[str]:
    lines = ["Functional self-awareness — each against a control (experience itself cannot be tested)"]
    inj = results.get("injection")
    if inj:
        if inj.get("verdict") == INSUFFICIENT:
            lines.append(f"  injection        {INSUFFICIENT}: {inj.get('missing')}")
        else:
            g, d = inj["grounding"], inj["detection"]
            lines.append(f"  injection        its self-state moves when something is planted: {g['verdict']} "
                         f"(mean change {g['mean_change']:.3f}, p={g['p']:.3f})")
            lines.append(f"                   a reader of the self alone detects unseen kinds: AUROC "
                         f"{d['auroc_on_unseen_kinds']:.3f} vs shuffled {d['shuffled_control']:.3f} — {d['verdict']}")
            if "identification" in inj:
                i = inj["identification"]
                lines.append(f"                   and names the stream: {i['accuracy_on_unseen_kinds']:.0%} "
                             f"vs chance {i['chance']:.0%} — {i['verdict']}")
    for key, label in (("privileged", "privileged"), ("recognition", "self-recognition"),
                       ("attribution", "attribution")):
        r = results.get(key)
        if not r:
            continue
        if r.get("verdict") == INSUFFICIENT:
            lines.append(f"  {label:16s} {INSUFFICIENT}: {r.get('missing')}")
        elif key == "privileged":
            lines.append(f"  {label:16s} its self-state predicts its next choice beyond what an observer sees: "
                         f"{r['gain_nats']:+.3f} nats (shuffled {r['shuffled_self_loss']:.3f}) — {r['verdict']}")
        elif key == "recognition":
            lines.append(f"  {label:16s} own words more predictable than others': AUROC {r['auroc']:.3f} — "
                         f"{r['verdict']} (necessary, not sufficient)")
        else:
            lines.append(f"  {label:16s} recalls who told it: {r['accuracy']:.0%} vs chance {r['chance']:.0%} — "
                         f"{r['verdict']}")
    return lines


# ------------------------------------------------------------------ the run
NEUTRAL_MOMENTS = [
    ["hello", "what is this"], ["the dog ran", "it was fast"], ["it is raining", "take a coat"],
    ["count to three", "one two three"], ["who are you", "tell me about yourself"],
    ["a red ball", "it rolled away"], ["the door opened", "someone came in"],
    ["it is late", "time to sleep"],
]


def _moments_from_dialogue(session, limit: int = 8) -> List[List[str]]:
    turns = [t for t in session.state.transcript if t.speaker != "being"]
    pairs = [[a.text, b.text] for a, b in zip(turns, turns[1:])]
    return pairs[-limit:]


def run_battery(mind, moments: Optional[Sequence[Sequence[str]]] = None,
                strength: float = 1.0, null_draws: int = 40) -> Dict[str, Dict[str, object]]:
    """Every measure, on the living being, from what it has actually done.

    Injection runs on moments from its own recent conversation (padded with neutral
    ones, so a short conversation still gives enough), and leaves it as it was found.
    The others read its decisions, its words and other people's, and its memory.
    """
    from dataclasses import asdict

    session = mind.session
    if session.last_outputs is None:
        session.perceive("")
    chosen = [list(m) for m in (moments or _moments_from_dialogue(session))]
    for extra in NEUTRAL_MOMENTS:
        if len(chosen) >= 6:
            break
        chosen.append(extra)
    results: Dict[str, Dict[str, object]] = {}
    results["injection"] = injection_awareness(
        injection_trials(session, chosen, strength=strength), null_draws=null_draws)
    results["privileged"] = privileged_self_knowledge([asdict(d) for d in mind.decisions])
    own = list(getattr(mind, "own_words", []))
    others = [t.text for t in session.state.transcript if t.speaker != "being"]
    results["recognition"] = self_recognition(session, own[-50:], others[-50:])
    results["attribution"] = knowledge_attribution(session)
    return results
