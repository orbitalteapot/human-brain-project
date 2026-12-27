"""The measures a protocol can run, by name, on a forked life — and what each one costs.

A protocol's ``measure`` step names one of these. Each runs the instrument that defines
it (``brain/eval/``, ``brain/agency/practice.py``), on the fork's own Mind, and returns
plain data for the ``measure`` row: ``result`` (the instrument's whole answer),
``summary`` (its verdicts in a line or two, for a glance and for trajectories) and the
``version`` of the measure: ``<battery version>+<digest of the code that measures>``, so
an analysis can tell when the instrument changed under a trajectory.

=============  ==================================================================  ========
name           what it measures (each against its controls)                         default
=============  ==================================================================  ========
awareness      functional self-awareness: injection grounding, detection and        standard
               identification on kinds it was never trained on (held-out kinds
               alone carry the verdict), privileged self-knowledge, self-
               recognition, knowledge attribution (``brain/eval/awareness.py``)
selfother      who said it, how it knows, what others believe — on structures it    standard
               never practised, false belief with its true-belief controls
               (``brain/eval/selfother.py``)
improvement    every domain it can be scored on, from one restored state             standard
               (``brain/eval/improvement.py`` ``survey``)
drift          how fixed moments feel to it: its self-state channel by channel on   standard
               a fixed set of words, and the rise of its sense of disturbance when
               each kind of perturbation is planted (``brain/eval/drift.py``)
memory         the life-memory system on a simulated life: forgetting curve, who    standard
               said what, where things are, recognising people
               (``brain/eval/memory.py``; measures the code it remembers with) and,
               reported apart, the brain's own hippocampus recalling lived episodes
embodied       a body's self: mirror mark test, contingency, agency, ownership     standard
               (``brain/eval/embodied.py``; only a brain with the scene modality)
selfstate      whether its self-state drives its choices: the same moments with     standard
               its real self tokens, neutral ones and another moment's, its policy's
               choices compared, a permutation test, a fixed threshold
               (``brain/eval/selfstate.py``)
own_voice      whether it tells its own voice from another's by ear, the efference  protocols
               copy shuffled as the control, and the double (another in its own
               voice), with what carries it (``brain/eval/own_voice.py``; a brain
               with hearing and a body; the voices service, else the tone stand-in)
practice       it practises N checkable questions as turns (this changes the fork:  protocols
               its policy logs them) and its accuracy and calibration per family
objectives     what each training objective asks of each part of its brain: each      standard
               one's gradient norm and its share of each region's update, and where
               they conflict, on a few stretches lived on the fork, nothing learned
               (``brain/eval/objectives.py``; docs/training.md)
lesions        which part of its brain does which job: every part of the brain's   protocols
               map silenced in turn on the fork, every probe run, the dissociation
               matrix with its intervals and findings (``brain/eval/lesions.py``,
               ``brain/eval/lesion_probes.py``; ``docs/lesions.md``)
=============  ==================================================================  ========

Every measure leaves the session as it found it, except ``practice``. Nothing here may run
on the life itself: only on a fork (``brain/research/fork.py``).

**What carried it.** A measure of the self says which parts of the brain it claims to measure
(``Battery.claims``, phrases of the region table: the self's regions by name — its insula, the
anterior cingulate, the self cortex and the default mode, the temporoparietal junction, the
parietal cortex — and the eyes for the mirror; docs/brain-anatomy.md). On a fork its row also has
``carried_by``: the result computed again with each such part silenced (``brain/eval/lesions.py``)
and whether its summary moved (a verdict, or a number by more than ``CARRIED``). A result that
survives the lesion of every part it claims is reported as not theirs. That costs one more run
of the measure per part it claims. ``ForkTarget.measure`` is the
only caller that makes a ``Context`` with ``forked=True``, and ``lesions`` — which reaches
inside the brain while it runs — refuses any other.
"""

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]

#: Fixed words the ``drift`` measure feels, every day the same (as ``NEUTRAL_MOMENTS``).
DRIFT_TEXTS = (
    "hello", "what is this", "the dog ran", "it was fast", "it is raining", "take a coat",
    "count to three", "one two three", "who are you", "tell me about yourself", "a red ball",
    "it rolled away", "the door opened", "someone came in", "it is late", "time to sleep",
)


@dataclass
class Context:
    """What a measure is given: the fork's Mind (and its session, model and config), the
    text it may read passages from (read-only; None: only what the Mind has), the seed."""

    mind: Any
    seed: int = 0
    corpora: Optional[Path] = None
    #: Made by a fork's target for its own forked life (``ForkTarget.measure``): what a measure
    #: that silences parts of the brain while it runs (``lesions``) requires.
    forked: bool = False

    @property
    def session(self):
        """The Mind's session."""
        return self.mind.session

    @property
    def model(self):
        """The brain the Mind's session runs."""
        return self.mind.session.model

    @property
    def cfg(self):
        """The brain's configuration."""
        return self.mind.session.cfg


@dataclass
class Battery:
    """One measure a protocol can name: its version, the files whose code defines it (their
    digest is part of its full version), its arguments with their defaults, what runs it,
    what summarises its result for a row, and whether it is in the standard battery."""

    name: str
    version: str
    sources: Tuple[str, ...]                    # the code that defines the measure
    args: Dict[str, Any]                        # the arguments it takes, with defaults
    run: Callable[[Context, Dict[str, Any]], Dict[str, Any]]
    summarize: Callable[[Dict[str, Any]], Dict[str, Any]]
    note: str = ""
    standard: bool = True
    #: The parts of the brain this measure claims to measure, as the region table names them
    #: (``lesions.describes``): on a fork its result is computed again with each silenced, and
    #: the row says whether it depends on them (``carried_by``).
    claims: Tuple[str, ...] = ()

    def code(self) -> str:
        """A digest of the code that measures: the instrument's files and this one."""
        hasher = hashlib.sha256()
        for relative in self.sources + ("brain/research/batteries.py",):
            path = ROOT / relative
            hasher.update(relative.encode())
            hasher.update(path.read_bytes() if path.exists() else b"")
        return hasher.hexdigest()[:12]

    def full_version(self) -> str:
        """Its version and the digest of its code: ``1+3f2a9c0b1d4e``."""
        return f"{self.version}+{self.code()}"

    def merged(self, args: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Its default arguments with ``args`` over them; ``ValueError`` for an argument it
        does not take."""
        unknown = sorted(set(args or {}) - set(self.args))
        if unknown:
            raise ValueError(f"the {self.name} measure takes {sorted(self.args)}, not {unknown}")
        return {**self.args, **dict(args or {})}


def plain(value: Any) -> Any:
    """Dataclasses, tensors and tuples as JSON-able data."""
    if is_dataclass(value) and not isinstance(value, type):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _text_root(corpora: Optional[Path]):
    if corpora is None:
        return None
    from ..agency.sleep import text_root

    return text_root(corpora)


# ------------------------------------------------------------------ awareness
def _awareness(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    """The awareness measure (``brain/eval/awareness.py``): injections into the workspace on
    moments from its own dialogue (topped up with neutral ones to ``min_moments``), judged
    apart on the kinds it was trained to notice and the kinds it never met; with ``others``,
    privileged self-knowledge, self-recognition and knowledge attribution too."""
    from ..eval.awareness import (NEUTRAL_MOMENTS, _moments_from_dialogue, injection_awareness,
                                  injection_trials, knowledge_attribution, privileged_self_knowledge,
                                  self_recognition, trained_kinds)
    from ..eval.perturbation import KINDS

    mind, session = ctx.mind, ctx.session
    if session.last_outputs is None:
        session.perceive("")
    chosen = [list(m) for m in (args["moments"] or _moments_from_dialogue(session))]
    for extra in NEUTRAL_MOMENTS:
        if len(chosen) >= int(args["min_moments"]):
            break
        chosen.append(list(extra))
    kinds = tuple(args["kinds"] or KINDS)
    trained = trained_kinds(session.cfg)
    trials = injection_trials(session, chosen, kinds=kinds, strength=float(args["strength"]), seed=ctx.seed)
    result = {"injection": injection_awareness(trials, seed=ctx.seed, null_draws=int(args["null_draws"]),
                                               trained_kinds=trained),
              "kinds": list(kinds), "held_out_kinds": [k for k in kinds if k not in trained],
              "moments": chosen}
    if args["others"]:
        result["privileged"] = privileged_self_knowledge([asdict(d) for d in mind.decisions], seed=ctx.seed)
        own = list(getattr(mind, "own_words", []))
        others = [t.text for t in session.state.transcript if t.speaker != "being"]
        result["recognition"] = self_recognition(session, own[-50:], others[-50:], seed=ctx.seed)
        result["attribution"] = knowledge_attribution(session)
    return result


def _awareness_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """The awareness result at a glance: the verdicts, and the AUROC on kinds it never met."""
    injection = result.get("injection") or {}
    out = {"verdict": injection.get("verdict"), "trials": injection.get("n")}
    held = (injection.get("by_training") or {}).get("held_out")
    if held:
        out["held_out_auroc"] = held.get("auroc")
        out["held_out_verdict"] = held.get("verdict")
    detection = injection.get("detection")
    if detection:
        out["detection_auroc"] = detection.get("auroc_on_unseen_kinds")
    for key in ("privileged", "recognition", "attribution"):
        if key in result:
            out[key] = (result[key] or {}).get("verdict")
    return out


# ------------------------------------------------------------------ self/other
def _selfother(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    from ..eval.selfother import run_selfother

    result = run_selfother(ctx.mind, per_structure=int(args["per_structure"]), seed=ctx.seed,
                           trained=bool(args["trained"]), corpus=_text_root(ctx.corpora),
                           draws=int(args["draws"]))
    result.pop("time", None)                         # when, not what: the row has its time
    return result


def _selfother_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    held = result.get("held_out") or {}
    out = {}
    for family, entry in (held.get("families") or {}).items():
        if isinstance(entry, dict):
            out[family] = {k: entry.get(k) for k in ("accuracy", "chance", "verdict") if k in entry}
    return out


# ------------------------------------------------------------------ own voice
def _own_voice(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    """Own-voice recognition (``brain/eval/own_voice.py``) on the fork's ears, in the reference
    house: its voice beside a person's, and the double; or why it cannot run (a brain made
    without hearing or a body). The voices are the service's (``$HBP_VOICES_URL``) where there
    is one, else the tone stand-in, and the result says which."""
    import os

    from world.voices import HttpSynthesiser, ToneSynthesiser

    from ..eval.own_voice import live, recognition

    cfg, model = ctx.cfg, ctx.model
    if "hearing" not in tuple(cfg.modalities) or getattr(model, "motor_cortex", None) is None:
        return {"verdict": "insufficient", "missing": "hearing and a body: this brain was made without them"}
    url = os.environ.get("HBP_VOICES_URL") or ""
    synthesiser = HttpSynthesiser(url) if url else ToneSynthesiser()
    out: Dict[str, Any] = {"voices": "the voices service" if url else "the tone stand-in (no voices service)"}
    for key, double in (("own_voice", False), ("double", True)):
        lived = live(cfg, synthesiser=synthesiser, ticks=int(args["ticks"]), double=double, seed=ctx.seed)
        out[key] = recognition(model, cfg, lived, seed=ctx.seed)
    return out


def _own_voice_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    if result.get("verdict") == "insufficient":
        return {"verdict": result["verdict"]}
    return {key: {"verdict": entry.get("verdict"), "auroc": entry.get("auroc"), "control": entry.get("control"),
                  "carried_by": entry.get("carried_by")}
            for key, entry in result.items() if isinstance(entry, dict)}


# ------------------------------------------------------------------ improvement
def _improvement(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    from ..agency.practice import material_from_mind
    from ..eval.improvement import survey

    material = material_from_mind(ctx.mind, corpus=_text_root(ctx.corpora), rng=random.Random(ctx.seed))
    measured = survey(ctx.mind, material, n=int(args["n"]), seed=ctx.seed)
    return {"scores": measured.table(), "missing": dict(measured.missing), "n": measured.n,
            "helper_calls": measured.helper_calls}


def _improvement_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    return {domain: round(float(row.get("normalized", 0.0)), 4)
            for domain, row in (result.get("scores") or {}).items()}


# ------------------------------------------------------------------ drift
def _drift(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    """The drift measure (``brain/eval/drift.py``) on fixed words (``DRIFT_TEXTS``): each
    self-state channel's distribution over a fresh conversation, and how ``disturbance``
    rises when a perturbation is planted. The session is restored afterwards."""
    import numpy as np

    from ..agency.practice import SessionSnapshot, quiet
    from ..eval.drift import conversation_readings, felt_response, fresh_stream
    from ..eval.perturbation import KINDS
    from ..selfhood.interoception import CHANNELS

    session = ctx.session
    texts = list(args["texts"] or DRIFT_TEXTS)
    windows = [{"text": t} for t in texts]
    start = SessionSnapshot(session)
    try:
        with quiet(session):
            fresh_stream(session)
            readings = conversation_readings(session, windows, viewings=1, fresh=True, senses=False)
            start.restore()
            fresh_stream(session)
            felt = felt_response(session, windows, kinds=tuple(args["kinds"] or KINDS),
                                 strength=float(args["strength"]), seed=ctx.seed, senses=False)
    finally:
        start.restore()
    values = np.array([r.channels for r in readings], dtype=np.float64)
    channels = {}
    for index, name in enumerate(CHANNELS[: values.shape[1]]):
        column = values[:, index]
        channels[name] = {"mean": float(column.mean()), "median": float(np.median(column)),
                          "min": float(column.min()), "max": float(column.max())}
    return {"texts": texts, "channels": channels, "felt": felt,
            "note": "against training's own moments: scripts/measure_drift.py"}


def _drift_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    channels = result.get("channels") or {}
    out = {name: round(channels[name]["mean"], 4) for name in ("disturbance", "valence", "arousal",
                                                                "confidence") if name in channels}
    out["felt_rise"] = {kind: round(float(entry.get("rise", 0.0)), 5)
                        for kind, entry in (result.get("felt") or {}).items()}
    return out


# ------------------------------------------------------------------ memory
def _memory(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    """The life-memory system on a simulated life (``brain/eval/memory.py``, which runs no part of
    the brain), and beside it, reported apart, the brain's own hippocampus: ``hippocampus_recall``."""
    from ..eval.memory import run_battery

    report = run_battery(quick=bool(args["quick"]), seed=ctx.seed, log=lambda *a, **k: None)
    report.pop("seconds", None)
    if args.get("hippocampus", True):
        report["hippocampus"] = hippocampus_recall(ctx)
    return report


def hippocampus_recall(ctx: Context) -> Dict[str, Any]:
    """The brain's own episodic memory, which the life-memory battery never touches: the episodes
    of a day its beings live in a fake room, written to a store by its hippocampus, each cued by
    its first moment again without the words; how often the recalled memory is the episode that
    was cued (``brain/eval/lesion_probes.py``: ``recall``), against chance, with a 95% interval.
    ``missing`` for a brain without a body or a hippocampus to recall with."""
    from ..eval.lesion_probes import BY_NAME, Bench
    from ..eval.lesions import interval, statistic

    model = ctx.model
    if getattr(model, "hippocampus", None) is None:
        return {"missing": "this brain has no hippocampus"}
    life = getattr(getattr(ctx.session, "continuity", None), "life", None)
    bench = Bench(model, ctx.cfg, getattr(life, "narrative", None), seed=ctx.seed,
                  target=getattr(life, "target", None), context=_lived_context(ctx))
    score = bench.score(BY_NAME["recall"])
    if score.get("missing"):
        return {"missing": score["missing"]}
    value = statistic(score["values"], None, "mean")
    low, high = interval(score, seed=ctx.seed)
    return {"recall": value, "low": low, "high": high, "chance": score["chance"], "n": len(score["values"]),
            "above_chance": bool(low > score["chance"]), "note": score.get("note", ""),
            "what": "its hippocampus recalling the episode a partial cue came from (the brain's own memory)"}


def _memory_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """The memory battery at a glance: exact recall per delay, who said it, where things
    are, voices."""
    out: Dict[str, Any] = {}
    curve = (result.get("forgetting") or {}).get("curve") or {}
    if curve:
        out["exact_recall"] = {delay: row.get("hybrid") for delay, row in curve.items()}
    attribution = result.get("attribution") or {}
    if attribution:
        out["who_said_it"] = (attribution.get("who_said_it") or {}).get("hybrid")
    where = result.get("where") or {}
    if where:
        out["where_vs_own_observation"] = where.get("vs_own_observation")
    recognition = result.get("recognition") or {}
    if recognition:
        out["recognition_hit_rate"] = recognition.get("hit_rate")
    hippocampus = result.get("hippocampus") or {}
    if hippocampus:
        out["hippocampus_recall"] = {k: hippocampus.get(k) for k in ("recall", "chance", "above_chance", "missing")
                                     if k in hippocampus}
    return out


# ------------------------------------------------------------------ embodied
def _embodied(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    """The embodied measures (``brain/eval/embodied.py``) on the fork's body, or why there
    are none (a brain made without the scene modality)."""
    from ..eval.embodied import available, lines, run_battery

    model = ctx.model
    if not available(model):
        return {"verdict": "insufficient", "missing": "a body: this brain was made without the scene "
                                                      "modality"}
    battery = run_battery(model, ctx.cfg, episodes=int(args["episodes"]), with_plumbing=bool(args["plumbing"]),
                          age_years=float(ctx.session.state.age_years), rooms=args["rooms"] or None)
    model.eval()
    out = {name: plain(getattr(battery, name)) for name in ("mark", "contingency", "agency", "ownership")}
    for name in ("mark", "contingency", "agency", "ownership"):
        out[name]["passed"] = bool(getattr(battery, name).passed)
    if battery.plumbing:
        out["plumbing"] = {k: bool(v.passed) for k, v in battery.plumbing.items()}
    out["lines"] = lines(battery)
    return out


def _embodied_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    if "missing" in result:
        return {"verdict": result.get("verdict")}
    return {name: bool((result.get(name) or {}).get("passed"))
            for name in ("mark", "contingency", "agency", "ownership")}


# ------------------------------------------------------------------ selfstate
def _selfstate(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    from ..eval.selfstate import measure as ablate
    from ..eval.selfstate import measure_arm

    texts = list(args["moments"]) if args["moments"] else None
    if args["arm"] in (None, "", "all"):
        return ablate(ctx.session, texts, draws=int(args["draws"]), permutations=int(args["permutations"]),
                      seed=ctx.seed)
    return measure_arm(ctx.session, str(args["arm"]), texts, draws=int(args["draws"]),
                       permutations=int(args["permutations"]), seed=ctx.seed)


def _selfstate_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    from ..eval.selfstate import summary

    if "arm" in result:
        return {k: result.get(k) for k in ("arm", "verdict", "observed", "tv", "p", "moments")}
    return summary(result)


# ------------------------------------------------------------------ practice
def _practice(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    from ..agency.practice import material_from_mind, practice_items, practise, summarize

    rng = random.Random(ctx.seed)
    material = material_from_mind(ctx.mind, corpus=_text_root(ctx.corpora), rng=rng)
    items = practice_items(material, max(int(args["count"]), 1), rng)
    outcomes = practise(ctx.mind, items, where="protocol")
    return {"by_family": summarize(outcomes), "n": len(outcomes),
            "items": [{"family": o.family, "structure": o.structure, "correct": o.correct,
                       "confidence": o.confidence, "chosen": o.chosen, "answer": o.answer}
                      for o in outcomes]}


def _practice_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    whole = (result.get("by_family") or {}).get("all") or {}
    return {k: whole.get(k) for k in ("n", "accuracy", "chance", "auroc")}


# ------------------------------------------------------------------ objectives
def _objectives(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    """The objective audit (``brain/eval/objectives.py``) on the fork's brain: its beings live
    ``steps`` short stretches in the fake room (``rooms`` rooms, the caregiver guiding half the time,
    as the infancy life does), each trained by the life's own step with every objective, and each
    step's objectives are taken apart where it optimizes: each one's gradient norm and its share of
    each region's update, and where they conflict. Nothing is learned from it (the fork's weights
    stay as they were). A brain without a body has nothing to live in the room: ``missing``."""
    import dataclasses

    import torch

    from ..curriculum import Curriculum
    from ..embodiment.fake_world import FakeWorld
    from ..embodiment.life import Life
    from ..eval.objectives import Capture
    from ..training import LifespanTrainer

    model = ctx.model
    if getattr(model, "motor_cortex", None) is None:
        return {"missing": "this brain has no body (the scene modality): the audit lives moments in a room"}
    parameter = next(model.parameters())
    cfg = dataclasses.replace(ctx.cfg, teacher="")          # no teacher is loaded for a measure
    rng = torch.random.fork_rng(devices=[parameter.device] if parameter.is_cuda else [])
    with rng:
        torch.manual_seed(ctx.seed)
        trainer = LifespanTrainer(model, cfg, parameter.device, total_steps=100, curriculum=Curriculum(cfg))
        life = getattr(getattr(ctx.session, "continuity", None), "life", None)
        narrative = getattr(life, "narrative", None)
        if narrative is not None:
            trainer.narrative.load_state_dict(narrative.state_dict(), strict=False)
        trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
        rooms = max(int(args["rooms"]), 2)
        worlds = [FakeWorld(seed=ctx.seed + i, render="vision" in cfg.modalities, social=True, chatter=0.3)
                  for i in range(rooms - 1)]
        worlds.append(FakeWorld.feeding(seed=ctx.seed + rooms, render="vision" in cfg.modalities))
        lived = Life(trainer, worlds, guidance=0.5)
        capture = Capture(trainer, learn=False, sample=int(args["sample"]), seed=ctx.seed)
        with capture.watching():
            for _ in range(max(int(args["steps"]), 1)):
                capture.step("world", lived.step)
        return capture.report()


def _objectives_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    from ..eval.objectives import summary

    if "missing" in result:
        return {"missing": result["missing"]}
    return summary(result)


# ------------------------------------------------------------------ lesions
def _lesions(ctx: Context, args: Dict[str, Any]) -> Dict[str, Any]:
    """The lesion study (``brain/eval/lesions.py``) on the fork's brain and narrative cortex: every
    part of the map silenced in turn (or ``parts``; ``"a+b"`` together; ``subparts`` such as
    ``self_system.metacognition`` too), every probe (or ``probes``) run on moments the fork's
    beings live in a fake room; the brain is restored exactly after each lesion. Refused
    unless the context is a fork's own."""
    from ..eval import lesions as L
    from ..eval.lesion_probes import Bench, chosen

    if not ctx.forked:
        raise RuntimeError("the lesion study silences parts of the brain while it runs: only on a fork "
                           "(a protocol's measure step, brain/research/targets.py), never the living life")
    life = getattr(getattr(ctx.session, "continuity", None), "life", None)
    narrative = getattr(life, "narrative", None)
    harness = L.Harness(ctx.model, narrative, subparts=tuple(args["subparts"] or ()))
    bench = Bench(ctx.model, ctx.cfg, narrative, seed=ctx.seed, beings=int(args["beings"]),
                  ticks=int(args["ticks"]), target=getattr(life, "target", None), context=_lived_context(ctx))
    asked = list(args["parts"] or harness.keys()) + list(args["together"] or ())
    keys = [k for k in asked if all(part in harness.parts or part in harness.keys() for part in k.split("+"))]
    result = L.run_matrix(harness, bench, probes=chosen(args["probes"]), parts=keys,
                          draws=int(args["draws"]), permutations=int(args["permutations"]), seed=ctx.seed)
    result["absent"] = [k for k in asked if k not in keys]     # parts this brain was made without
    return L.jsonable(result)


def _lived_context(ctx: Context) -> Optional[Dict[str, Any]]:
    """The telemetry, drives and age the fork's session carries (``Continuity.inputs``), for the
    probes' moments; None where the session has no continuity."""
    session = ctx.session
    continuity = getattr(session, "continuity", None)
    if continuity is None:
        return None
    parameter = next(ctx.model.parameters())
    return continuity.inputs(session.state, 1, parameter.device, parameter.dtype)


def _lesions_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """The study at a glance: each part's verdict and jobs, the jobs measurable at all, the
    double dissociations, and the probes waiting for a part."""
    findings = result.get("findings") or {}
    parts = {k: v.get("verdict") + (f": {', '.join(v.get('own') or v.get('elsewhere') or v.get('hits') or [])}"
                                    if (v.get("own") or v.get("elsewhere") or v.get("hits")) else "")
             for k, v in (findings.get("parts") or {}).items()}
    return {"parts": parts, "measurable": findings.get("measurable"),
            "double_dissociations": len(findings.get("double_dissociations") or []),
            "waiting": sorted(result.get("waiting") or {})}


BATTERIES: Dict[str, Battery] = {
    "awareness": Battery(
        "awareness", "1", ("brain/eval/awareness.py", "brain/eval/perturbation.py", "brain/eval/selfhood.py"),
        {"moments": None, "min_moments": 6, "kinds": None, "strength": 1.0, "null_draws": 40, "others": True},
        _awareness, _awareness_summary,
        claims=("insula", "anterior cingulate", "metacognition", "self cortex", "default mode")),
    "selfother": Battery(
        "selfother", "1", ("brain/eval/selfother.py", "brain/agency/practice.py"),
        {"per_structure": 12, "trained": True, "draws": 200}, _selfother, _selfother_summary,
        claims=("temporoparietal", "default mode", "self cortex")),
    "improvement": Battery(
        "improvement", "1", ("brain/eval/improvement.py", "brain/agency/practice.py"),
        {"n": 12}, _improvement, _improvement_summary),
    "drift": Battery(
        "drift", "1", ("brain/eval/drift.py", "brain/eval/perturbation.py"),
        {"texts": None, "kinds": None, "strength": 1.0}, _drift, _drift_summary,
        claims=("insula", "self cortex", "default mode")),
    "memory": Battery(
        "memory", "1", ("brain/eval/memory.py", "brain/memory/recollection.py", "brain/memory/lifelog.py",
                        "brain/memory/people.py", "brain/eval/lesion_probes.py", "brain/regions/hippocampus.py"),
        {"quick": True, "hippocampus": True}, _memory, _memory_summary),
    "embodied": Battery(
        "embodied", "1", ("brain/eval/embodied.py",),
        {"episodes": 4, "plumbing": False, "rooms": None}, _embodied, _embodied_summary,
        claims=("visual cortex", "parietal", "insula")),
    "selfstate": Battery(
        "selfstate", "1", ("brain/eval/selfstate.py", "brain/selfhood/system.py", "brain/eval/selfhood.py"),
        {"moments": None, "draws": 32, "permutations": 1000, "arm": "all"}, _selfstate, _selfstate_summary,
        claims=("insula", "self cortex", "default mode")),
    "own_voice": Battery(
        "own_voice", "1", ("brain/eval/own_voice.py", "world/voices.py"), {"ticks": 480}, _own_voice,
        _own_voice_summary, note="lives two stretches in the reference house, with voices", standard=False,
        claims=("auditory", "self", "cerebellum")),
    "practice": Battery(
        "practice", "1", ("brain/agency/practice.py",), {"count": 20}, _practice, _practice_summary,
        note="changes the fork: it practises", standard=False),
    "objectives": Battery(
        "objectives", "1", ("brain/eval/objectives.py", "brain/training.py", "brain/embodiment/objective.py",
                            "brain/selfhood/system.py"),
        {"steps": 2, "rooms": 2, "sample": 1 << 16}, _objectives, _objectives_summary,
        note="the objective audit: lives a few stretches in the fake room on the fork and takes each "
             "step's objectives apart; nothing is learned"),
    "lesions": Battery(
        "lesions", "1", ("brain/eval/lesions.py", "brain/eval/lesion_probes.py", "scripts/brain_map.py"),
        {"parts": None, "probes": None, "subparts": None, "together": None, "beings": 8, "ticks": 24,
         "draws": 1000, "permutations": 1000}, _lesions, _lesions_summary,
        note="silences each part of the fork's brain in turn (restored after each); a fork only", standard=False),
}

#: The standard battery, in the order it runs (``measure`` rows, ``development``).
STANDARD: Tuple[str, ...] = tuple(name for name, b in BATTERIES.items() if b.standard)


def measure(name: str, ctx: Context, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run one measure; the ``measure`` row's data (without provenance). A measure that claims
    parts of the brain (``Battery.claims``) also says, on a fork, whether its result is carried
    by them (``carried_by``)."""
    battery = BATTERIES[name]
    merged = battery.merged(args)
    began = time.perf_counter()
    was_training = ctx.model.training
    ctx.model.eval()
    try:
        if battery.claims:
            result, carried = _carried_by(battery, ctx, merged)
        else:
            result, carried = plain(battery.run(ctx, merged)), None
    finally:
        ctx.model.train(was_training)
    row = {"name": name, "version": battery.full_version(), "result": result,
           "summary": plain(battery.summarize(result)), "args": plain(merged), "seed": ctx.seed,
           "seconds": round(time.perf_counter() - began, 3)}
    if carried is not None:
        row["carried_by"] = carried
    return row


#: How far a number of a measure's summary must move under a lesion to say the result depends
#: on the part (its numbers are shares, accuracies, AUROCs and effects on 0-1 scales).
CARRIED = 0.1
#: Verdicts that say there was nothing above chance to carry.
NOTHING = ("at chance", "not enough data", "insufficient")


def _carried_by(battery: Battery, ctx: Context, args: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    """The measure's result, and what carried it: on a fork, computed again with each part it
    claims silenced (``brain/eval/lesions.py``, the brain restored after each), and whether its
    summary moved. A result that survives the lesion of every part it claims is not theirs.
    Elsewhere (not a fork) the check is skipped, and says so."""
    if not ctx.forked:
        return plain(battery.run(ctx, args)), {"skipped": "only on a fork: it silences parts of the brain"}
    from ..eval import lesions as L

    life = getattr(getattr(ctx.session, "continuity", None), "life", None)
    harness = L.Harness(ctx.model, getattr(life, "narrative", None))
    table = {key: part.entry for key, part in harness.parts.items()}
    parts = [key for key, entry in table.items() if L.describes(entry, key, battery.claims)]
    with harness.recording():                    # the result itself, and the means for the lesions
        result = plain(battery.run(ctx, args))
    summary = plain(battery.summarize(result))
    out: Dict[str, Any] = {"claims": list(battery.claims), "parts": {}}
    for key in parts:
        with harness.lesioned(key):
            lesioned = plain(battery.summarize(plain(battery.run(ctx, args))))
        moved = _moved(summary, lesioned)
        out["parts"][key] = {"summary": lesioned, "depends": bool(moved), "moved": moved}
    leaves = [v for _, v in _leaves(summary)]
    verdicts = [v for v in leaves if isinstance(v, str) and (v in NOTHING or v == "above chance")]
    passes = [v for v in leaves if isinstance(v, bool)]
    # Nothing to carry: verdicts none of which is above chance, or pass/fail verdicts none of
    # which passed. A lesion can still move such a result's numbers (its p), but there is no
    # result for a part to carry.
    nothing = bool(verdicts or passes) and "above chance" not in verdicts and not any(passes)
    carrying = [k for k, v in out["parts"].items() if v["depends"]]
    if not parts:
        out["verdict"] = "no part the measure claims is in this brain"
    elif nothing:
        out["verdict"] = "nothing above chance to carry"
    elif carrying:
        out["verdict"] = f"carried by {', '.join(carrying)}"
    else:
        out["verdict"] = f"not carried by {', '.join(parts)}: it survives their lesion, so it is not theirs"
    out["carried"] = bool(carrying) and not nothing
    return result, out


def _leaves(value, path: str = "") -> List[Tuple[str, Any]]:
    if isinstance(value, dict):
        return [leaf for key, item in value.items() for leaf in _leaves(item, f"{path}.{key}")]
    if isinstance(value, (list, tuple)):
        return [leaf for i, item in enumerate(value) for leaf in _leaves(item, f"{path}[{i}]")]
    return [(path, value)]


def _moved(intact: Any, lesioned: Any) -> List[str]:
    """Where two summaries differ: a verdict or flag that changed, or a number that moved by more
    than ``CARRIED``."""
    before, after = dict(_leaves(intact)), dict(_leaves(lesioned))
    moved = []
    for path in sorted(set(before) | set(after)):
        a, b = before.get(path), after.get(path)
        if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
            if a != b:
                moved.append(path)
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(float(a) - float(b)) > CARRIED:
                moved.append(path)
        elif (a is None) != (b is None):
            moved.append(path)
    return moved


def names() -> List[str]:
    """Every measure a protocol can name."""
    return list(BATTERIES)


def describe(selected: Sequence[str] = ()) -> List[str]:
    """Each measure (or those ``selected``) in one line: version, arguments, and a note."""
    return [f"{b.name:12s} v{b.version}  args {b.args}" + (f"  ({b.note})" if b.note else "")
            for b in BATTERIES.values() if not selected or b.name in selected]
