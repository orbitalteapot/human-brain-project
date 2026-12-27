"""New connections in a living brain: gathered evidence, formation, the night's round.

``brain/regions/connectome.py`` is the structure — candidate pathways, their evidence,
forming and pruning — and ``Brain.encode`` uses it through ``Wiring``. This module is
what a trainer does with it.

**While it lives** (``LifespanTrainer``): on every ``cfg.connectome_evidence_every``-th
training step a ``Probe`` is installed for the step. Each moment of the sequence leaves
the gradient the losses put on every target's input beside the previous moment's
source activity, and after the backward pass the connectome folds both into its
sketches. The values the brain computes are untouched; the cost is a few dozen numbers
per region. With ``cfg.connect_every`` set, every that many steps the most promising
candidates form (as many as the developmental clock allows) and mature pathways that
never came to matter are pruned — with no guard, as everything in life training is
unguarded; a pathway is born silent, so forming one cannot hurt.

**At night** (``connection_round``, the night's *connect* phase): the night's material
is text — what it was told during the day and its ordinary reading — and text steps
never pass through ``encode``. So the round reads the material as *moments*: each row
of a window is one moment, perceived with its eyes and ears closed (blank sight and
hearing, so neither sense is trained), memory and the connectome's sources carried
from row to row. What the round asks of those moments is what a media step asks of
them that needs no senses: describing what it just read (production), predicting the
next moment's workspace against the slow target (the world model), and recalling the
words from memory. The round then

1. gathers evidence on replayed moments (a quarter of the budget at most), on top of
   what life training gathered and saved with the brain;
2. forms the most promising pathways;
3. trains in a guarded round — ``sleep(..., since=)`` exactly as tuning does, so the
   journal and the ordinary corpus are replayed, held-out text is measured and the
   whole round is undone if it forgot — with, after every text step, a step on the
   same rows as moments that moves **only the connectome's pathways**: nothing else
   in the brain is trained by an objective the guard does not measure;
4. measures each new pathway by lesion on held-out moments (never trained on): the
   loss with it, against the loss with it silenced. One that trained and does not help
   is taken out again; one the round never moved stays silent for life training to
   train or prune. If the round is undone, every pathway formed tonight goes with it.
   Only candidates tonight's moments reached may form at night: a pathway from a sense
   (absent with the eyes closed) forms while it lives, where it can learn;
5. prunes mature pathways that never came to matter.

The minutes include the evidence and the measuring. Everything formed, kept or undone is
in the report and in its history (``connectome.events``), so ``/connections`` and the
picture at ``/mind`` show it.
"""

from __future__ import annotations

import contextlib
import math
import random
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from .optim import attach_parameters, detach_parameters
from .regions.connectome import Connectome, Probe, brain_dtype

Objective = Callable[..., torch.Tensor]     # (trainer, states, tokens) -> loss


def connectome_of(holder) -> Optional[Connectome]:
    """The connectome of a trainer (through its ``model``) or of a brain; None when it has none."""
    model = getattr(holder, "model", holder)
    connectome = getattr(model, "connectome", None)
    return connectome if isinstance(connectome, Connectome) else None


def _params(connectome: Connectome, names: Sequence[str]) -> List[torch.nn.Parameter]:
    return [p for name in names if name in connectome.pathways
            for p in connectome.pathways[name].parameters()]


# ------------------------------------------------------------- evidence in a step
def begin(trainer, remote: Sequence[str] = ()) -> Optional[Probe]:
    """A probe for this step, when it is a sampled one. With senses trained elsewhere
    the brain is encoded a micro-batch at a time, so only contributions are measured."""
    connectome = connectome_of(trainer)
    model = trainer.model
    if connectome is None:
        return None
    every = int(getattr(trainer.cfg, "connectome_evidence_every", 0) or 0)
    # With evidence off, every fourth step is still probed, to measure what the formed
    # pathways contribute (pruning reads it).
    if trainer.steps % (every if every > 0 else 4):
        model._connectome_probe = None
        return None
    probe = Probe(evidence=every > 0 and not remote, measure=True)
    model._connectome_probe = probe
    return probe


def end(trainer, probe: Optional[Probe]) -> int:
    """After the backward pass: the evidence the step left goes to the connectome."""
    trainer.model._connectome_probe = None
    connectome = connectome_of(trainer)
    if probe is None or connectome is None:
        return 0
    return probe.observe(connectome)


@contextlib.contextmanager
def probing(model, probe: Probe) -> Iterator[Probe]:
    """Install ``probe`` on ``model`` for the duration of a ``with`` block, then put back whatever probe
    was there before."""
    previous = getattr(model, "_connectome_probe", None)
    model._connectome_probe = probe
    try:
        yield probe
    finally:
        model._connectome_probe = previous


# ------------------------------------------------------ forming, undoing, pruning
def _reset(trainer, names: Sequence[str]) -> None:
    """The connectome's pathways become exactly ``names``, in that order, and they are
    the last parameters of each optimizer group — where forming adds them — so a
    checkpoint's optimizer state lines up however the trainer was built."""
    connectome = connectome_of(trainer)
    current = dict(connectome.pathways)
    detach_parameters(trainer, [p for pathway in current.values() for p in pathway.parameters()])
    for name in list(connectome.pathways):
        del connectome.pathways[name]
    dtype = brain_dtype(trainer.model)
    for name in names:
        connectome.pathways[name] = current.get(name) or connectome._new(name, 0, dtype)
    attach_parameters(trainer, _params(connectome, names))


def canonical(trainer) -> None:
    """At a trainer's construction: pathways a brain arrived with go last."""
    connectome = connectome_of(trainer)
    if connectome is not None and connectome.pathways:
        _reset(trainer, list(connectome.pathways))


def form(trainer, names: Optional[Sequence[str]] = None, among=None) -> List[str]:
    """The most promising candidates (``among`` these, when given) become pathways and
    join the optimizer — or, given ``names``, exactly those (silent, like any new
    pathway)."""
    connectome = connectome_of(trainer)
    if connectome is None:
        return []
    step, age, dtype = trainer.steps, trainer.curriculum.age_fraction, brain_dtype(trainer.model)
    if names is None:
        names = connectome.grow(step, age, dtype=dtype, among=among)
    else:
        names = [connectome.add(name, step, age, dtype=dtype) for name in names
                 if name not in connectome.pathways]
    attach_parameters(trainer, _params(connectome, names))
    return list(names)


def unform(trainer, names: Sequence[str], kind: str = "undone") -> None:
    """Pathways leave the brain and the optimizer, recorded as ``kind``."""
    connectome = connectome_of(trainer)
    names = [n for n in names if n in connectome.pathways]
    detach_parameters(trainer, _params(connectome, names))
    for name in names:
        connectome.remove(name, trainer.steps, trainer.curriculum.age_fraction, kind)


def prune(trainer) -> List[str]:
    """Take out the mature pathways that never came to matter (``Connectome.prunable``), from the
    brain and the optimizer, and return their names."""
    connectome = connectome_of(trainer)
    if connectome is None:
        return []
    names = connectome.prunable(trainer.steps, trainer.curriculum.age_fraction)
    unform(trainer, names, "pruned")
    return names


def tick(trainer) -> Optional[Dict[str, List[str]]]:
    """Life training: every ``cfg.connect_every`` steps, form and prune."""
    connectome = connectome_of(trainer)
    every = int(getattr(trainer.cfg, "connect_every", 0) or 0)
    if connectome is None or every <= 0 or trainer.steps % every:
        return None
    formed, pruned = form(trainer), prune(trainer)
    if formed or pruned:
        print(f"Connectome at step {trainer.steps:,}: formed {', '.join(formed) or 'none'}; "
              f"pruned {', '.join(pruned) or 'none'}.")
    return {"formed": formed, "pruned": pruned}


# -------------------------------------------------------------------- checkpoints
def state(model) -> Optional[Dict[str, object]]:
    """The connectome's state for a checkpoint, or None for a brain without one."""
    connectome = connectome_of(model)
    return None if connectome is None else connectome.state()


def adopt(trainer, checkpoint: dict) -> None:
    """Before a checkpoint's weights and optimizer state load: the pathways it formed
    exist, in its order, in the model and the optimizer. A checkpoint from before the
    connectome has none."""
    connectome = connectome_of(trainer)
    if connectome is None:
        return
    record = checkpoint.get("connectome") or {}
    names = list(record.get("pathways") or [])
    if not names:
        prefix = "connectome.pathways."
        for key in checkpoint.get("model") or {}:
            if key.startswith(prefix):
                name = key[len(prefix):].split(".", 1)[0]
                if name not in names:
                    names.append(name)
    names = [n for n in names if n in connectome._candidate_index]
    if names or connectome.pathways:
        _reset(trainer, names)
    connectome.load_state(record, brain_dtype(trainer.model))


# ------------------------------------------------------------ reading as moments
def reading_gate(trainer) -> float:
    """How far it can read: the larger of the curriculum's grounding and reading gates. The night's
    round reads its text as moments only when this is above zero."""
    gates = trainer.curriculum.gates()
    return float(max(gates.get("grounding", 0.0), gates.get("reading", 0.0)))


@torch.no_grad()
def _target_workspace(trainer, text, gate, sensors, telemetry, drives, age, blank) -> torch.Tensor:
    """The slow target's workspace for a moment read with eyes and ears closed."""
    target, cfg = trainer.target, trainer.cfg
    seen, heard = blank.get("vision"), blank.get("hearing")
    if gate > 0.0:
        language = target["language_cortex"](text)
        text_tokens = language["tokens"] * gate
        padding = language["padding_mask"]
    else:
        text_tokens = torch.zeros(text.shape[0], text.shape[1], cfg.model_dim,
                                  device=text.device, dtype=telemetry.dtype)
        padding = torch.zeros(text.shape[:2], dtype=torch.bool, device=text.device)
    return target["prefrontal_cortex"](
        slots=None if seen is None else seen["slots_last"],
        audio_frames=None if heard is None else heard["frames"], text_tokens=text_tokens,
        sensor=target["thalamus"](sensors), brainstem=target["brainstem"](telemetry, drives, age),
        memory_tokens=None, audio_padding=None, text_padding=padding)["latent"]


def moments(trainer, tokens: torch.Tensor, gate: float, objective: Optional[Objective] = None):
    """Rows of ``tokens`` ``[B, S, L]`` perceived as S consecutive moments, eyes and ears
    closed. Returns ``(loss, terms, states)``. Nothing of the trainer's life changes."""
    from .losses import masked_reconstruction_loss
    from .regions.borrowed import blank_tokens
    from .selfhood import InteroceptiveState

    model, cfg, device = trainer.model, trainer.cfg, trainer.device
    dtype = cfg.torch_dtype
    tokens = tokens.to(device)
    batch, length = tokens.shape[0], tokens.shape[1]
    telemetry = trainer._telemetry(batch).to(dtype)
    drives = torch.zeros(batch, cfg.drive_dim, device=device)
    drives[:, 1] = 0.5
    drives = drives.to(dtype)
    age = torch.full((batch, 1), trainer.curriculum.age_fraction, device=device, dtype=dtype)
    sensors = torch.zeros(batch, cfg.sensor_dim, device=device, dtype=dtype)
    # The senses it has, closed; a sense it was made without hands the workspace nothing.
    blank = {sense: blank_tokens(cfg, batch, device, dtype, sense)
             for sense, region in (("vision", "visual_cortex"), ("hearing", "auditory_cortex"))
             if getattr(model, region, None) is not None}
    interoception = InteroceptiveState().to_tensor(batch, device, dtype)
    memory = model.initial_memory(batch, device).to(dtype)
    narrative = trainer.narrative.initial_state(batch, device).to(dtype)
    language_gate = torch.full((batch, 1), gate, device=device, dtype=dtype)
    present = tokens.ne(trainer.tokenizer.pad_id).any(dim=-1)            # [B, S]
    states: List[Dict[str, torch.Tensor]] = []
    previous = None
    with trainer._autocast():
        for index in range(length):
            current = model.encode(
                video=None, audio=None, text=tokens[:, index], sensors=sensors,
                telemetry=telemetry, drives=drives, age_fraction=age,
                language_gate=language_gate, memory=memory, episodic_store=None,
                narrative=narrative, interoception=interoception, decode_visual=False,
                seen=blank.get("vision"), heard=blank.get("hearing"), previous=previous)
            states.append(current)
            memory = current["memory"]
            sources = current.get("sources")
            # Closed eyes and ears are not seeing and hearing: those sources are absent.
            previous = ({k: v for k, v in sources.items() if k not in ("vision", "hearing")}
                        if sources else None)
        if objective is not None:
            loss = objective(trainer, states, tokens)
            return loss, {"objective": float(loss.detach())}, states
        production = recall = world = 0.0
        for index, current in enumerate(states):
            production = production + model.language_production.describe_terms(
                current.get("production_state", current["memory_latent"]), tokens[:, index],
                present[:, index], context=current["workspace_tokens"])["loss"]
            recall = recall + masked_reconstruction_loss(
                model.hippocampus.reconstruct_text(current["memory"]), current["text"],
                present[:, index])
        for index in range(length - 1):
            target = _target_workspace(trainer, tokens[:, index + 1], gate, sensors,
                                       telemetry, drives, age, blank)
            predicted = model.cerebellum.predict_next_passive(
                states[index].get("cerebellum_input", states[index]["memory"]))
            world = world + F.smooth_l1_loss(predicted, target)
        count = float(length)
        loss = (gate * cfg.speech_production_weight * production / count
                + cfg.world_loss_weight * world / max(count - 1, 1)
                + cfg.memory_reconstruction_weight * recall / count)
    terms = {"production": _number(production) / count, "recall": _number(recall) / count,
             "world": _number(world) / max(count - 1, 1)}
    return loss, terms, states


def _number(value) -> float:
    return float(value.detach()) if torch.is_tensor(value) else float(value)


def _quiet(model, silenced: Sequence[str] = ()) -> contextlib.ExitStack:
    """A pass the connectome neither gathers evidence from nor measures (with
    ``silenced`` pathways lesioned) — nothing, for a brain without one."""
    stack = contextlib.ExitStack()
    connectome = connectome_of(model)
    if connectome is not None:
        stack.enter_context(probing(model, Probe(evidence=False, measure=False)))
        stack.enter_context(connectome.silenced(silenced))
    return stack


@torch.no_grad()
def held_out_loss(trainer, windows: Sequence[torch.Tensor], gate: float, batch_size: int,
                  objective: Optional[Objective] = None, silenced: Sequence[str] = ()) -> float:
    """Mean moment loss on ``windows`` in eval mode, with ``silenced`` pathways lesioned.
    Nothing measured here moves the record pruning reads."""
    model = trainer.model
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        with _quiet(model, silenced):
            for start in range(0, len(windows), batch_size):
                rows = torch.stack(list(windows[start:start + batch_size]))
                loss, _, _ = moments(trainer, rows, gate, objective)
                total += float(loss) * rows.shape[0]
                count += rows.shape[0]
    finally:
        model.train(was_training)
    return total / max(count, 1)


def pathway_step(trainer, tokens: torch.Tensor, gate: float,
                 objective: Optional[Objective] = None, evidence: bool = True) -> Dict[str, float]:
    """One step on ``tokens`` as moments that moves only the connectome's pathways
    (``moments_step``). Evidence is gathered on the same pass."""
    connectome = connectome_of(trainer)
    params = [p for p in connectome.parameters() if p.requires_grad]
    if not params:
        return {}
    probe = Probe(evidence=evidence, measure=True)
    out = moments_step(trainer, tokens, gate, params, objective, probe=probe)
    probe.observe(connectome)
    return out


def moments_step(trainer, tokens: torch.Tensor, gate: float, params: Sequence[torch.nn.Parameter],
                 objective: Optional[Objective] = None,
                 probe: Optional[Probe] = None) -> Dict[str, float]:
    """One step on ``tokens`` as moments that moves only ``params`` — the connectome's
    pathways at night, or a layer the workspace grew (``agency/tuning.py``): what the
    night's text steps cannot reach, since they never pass through ``encode``.

    The optimizer's own moments for them are used and nothing else in the brain takes
    a step; the schedule and the slow target do not advance. ``probe``: the
    connectome's, for the pass (none: it gathers and measures nothing)."""
    params = list(params)
    model = trainer.model
    model.train()
    # The workspace's later layers on core shards (brain/regionparallel/pipeline.py): what a
    # growth is trying there is in ``params`` as the pipeline's anchor, and is stepped there.
    pipe = getattr(trainer, "core_pipeline", None)
    pipe = pipe if pipe is not None and getattr(pipe, "installed", False) else None
    remote = pipe is not None and any(p is pipe.anchor for p in params)
    if pipe is not None:
        # This machine's workspace layers run inside the pipeline's autograd node: their
        # gradients land on ``.grad`` (the node's own backward), not in autograd.grad's answer.
        trainer.optimizer.zero_grad(set_to_none=True)
    with (probing(model, probe) if probe is not None else _quiet(model)):
        loss, terms, _ = moments(trainer, tokens, gate, objective)
        scale = trainer.scaler.get_scale() if trainer.scaler.is_enabled() else 1.0
        inputs = params + (list(probe.tapped) if probe is not None else [])
        grads = torch.autograd.grad(loss * scale, inputs, allow_unused=True)
    grads = [None if g is None else g / scale for g in grads[:len(params)]]
    if pipe is not None:
        grads = [g if g is not None or p is pipe.anchor or p.grad is None else p.grad.detach() / scale
                 for p, g in zip(params, grads)]
    elsewhere = pipe.trial_norm() if remote else 0.0
    if not all(g is None or bool(torch.isfinite(g).all()) for g in grads) or not math.isfinite(elsewhere):
        if pipe is not None:
            pipe.clear()
        return {"moments": float(loss.detach()), "skipped": 1.0}
    optimizer = trainer.optimizer
    optimizer.zero_grad(set_to_none=True)
    for param, grad in zip(params, grads):
        param.grad = None if grad is None else grad.to(param.dtype)
    if pipe is None:
        torch.nn.utils.clip_grad_norm_(params, trainer.cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    else:
        # One clip over everything trained, here and on the shards.
        here = [p for p in params if p is not pipe.anchor]
        total = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum()) for p in here
                              if p.grad is not None) + elsewhere)
        coefficient = min(trainer.cfg.grad_clip / (total + 1e-6), 1.0)
        for param in here:
            if param.grad is not None:
                param.grad.mul_(coefficient)
        rates = [group["lr"] for group in optimizer.param_groups]
        pipe.anchor.grad = None
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if remote:
            pipe.trial_step(coefficient, rates)
        else:
            pipe.clear()                     # what the shards computed is not asked for
    return {"moments": float(loss.detach()), **{f"moments_{k}": v for k, v in terms.items()}}


@contextlib.contextmanager
def alongside(trainer, train: Callable[[torch.Tensor], Dict[str, float]]) -> Iterator[List[float]]:
    """While inside, every text step ``trainer.step`` takes is followed by ``train`` on
    the same rows. Yields the moment losses."""
    original = trainer.step
    shadowed = trainer.__dict__.get("step")
    seen: List[float] = []

    def step(source, batch):
        metrics = original(source, batch)
        if source == "text":
            extra = train(batch["text"])
            if "moments" in extra:
                seen.append(extra["moments"])
        return metrics

    trainer.step = step
    try:
        yield seen
    finally:
        if shadowed is None:
            del trainer.step
        else:
            trainer.step = shadowed


# --------------------------------------------------------------------- the night
def _material(trainer, journal: Path, corpus: Path, since: Optional[int], length: int,
              eval_windows: int, seed: int):
    """The night's material for the round: the windows of what it was told since ``since`` (the
    journal's consolidated offset when None), the held-out windows of ordinary text it is measured
    on, and an endless replay stream of the rest of that text (never the held-out windows). With no
    corpus the last two are empty."""
    from .agency.sleep import (_key, _replay_stream, consolidated_offset, corpus_paths,
                               held_out_windows, journal_windows)

    cfg = trainer.cfg
    raw = journal.read_bytes() if journal.exists() else b""
    offset = consolidated_offset(journal) if since is None else max(int(since), 0)
    if offset > len(raw):
        offset = 0
    new = raw[offset:].decode("utf-8", errors="replace")
    older = raw[:offset].decode("utf-8", errors="replace")
    told = journal_windows(new, older, cfg, length) if new.strip() else []
    paths = corpus_paths(corpus, journal)
    if not paths:
        return told, [], iter(())
    held_out = held_out_windows(paths, cfg, length, eval_windows, seed)
    replay = _replay_stream(paths, cfg, length, {_key(w) for w in held_out}, seed + 1)
    return told, held_out, replay


def _rows(told: List[torch.Tensor], replay, share: float, batch_size: int, seed: int):
    """Batches mixing tonight's windows (``share`` of the rows) with replay, forever."""
    rng = random.Random(seed)
    order: List[int] = []
    row = 0
    while True:
        rows = []
        for _ in range(batch_size):
            if told and math.floor((row + 1) * share) > math.floor(row * share):
                if not order:
                    order = list(range(len(told)))
                    rng.shuffle(order)
                rows.append(told[order.pop()])
            else:
                window = next(replay, None)
                if window is None:
                    if not told:
                        return
                    window = told[rng.randrange(len(told))]
                rows.append(window)
            row += 1
        yield torch.stack(rows)


def connection_round(
    trainer,
    journal: Union[str, Path],
    corpus: Union[str, Path],
    minutes: float,
    since: Optional[int] = None,
    batch_size: int = 4,
    max_forgetting: float = 0.02,
    *,
    sequence_length: Optional[int] = None,
    journal_share: float = 0.25,
    eval_windows: int = 16,
    evidence_share: float = 0.25,
    evidence_batches: int = 64,
    max_steps: Optional[int] = None,
    min_gain: float = 0.0,
    seed: int = 0,
    objective: Optional[Objective] = None,
    episodic=None,
    self_model=None,
    log: Optional[Callable[[str], None]] = None,
    **_unused,
) -> Dict[str, object]:
    """The night's connect phase — see the module docstring. Returns a report with a
    one-line ``summary``, ``kept`` (did the brain change), ``formed`` (kept tonight),
    ``undone``, ``silent`` (formed, not exercised tonight), ``pruned``, ``evidence``
    (each formed pathway's evidence x chance), ``lesion`` (held-out loss without each
    minus with it), ``learned`` (held-out moments before minus after, nats) and the
    guard's ``forgetting``."""
    from .agency.sleep import sleep

    say = log or (lambda message: None)
    started = time.monotonic()
    deadline = started + max(float(minutes), 0.0) * 60.0
    connectome = connectome_of(trainer)
    report: Dict[str, object] = {"kept": False, "formed": [], "tried": [], "undone": [],
                                 "silent": [], "pruned": [], "evidence": {}, "lesion": {},
                                 "learned": 0.0, "forgetting": 0.0, "steps": 0,
                                 "evidence_batches": 0}

    def finish(summary: str) -> Dict[str, object]:
        report["summary"] = summary
        report["minutes"] = round((time.monotonic() - started) / 60.0, 3)
        return report

    if connectome is None:
        return finish("this brain has no connectome (cfg.connectome is off)")
    cfg = trainer.cfg
    length = int(sequence_length or max(2, min(int(cfg.sequence_length), 4)))
    gate = reading_gate(trainer)
    if gate <= 0.0:
        report["pruned"] = prune(trainer)
        report["kept"] = bool(report["pruned"])
        return finish("it cannot read yet, so the night's text gives no moments; connections "
                      "form while it lives" + _pruned(report["pruned"]))

    journal, corpus = Path(journal), Path(corpus)
    told, held_out, replay = _material(trainer, journal, corpus, since, length, eval_windows, seed)
    if not held_out:
        return finish(f"no ordinary text under {corpus} to replay and measure against")

    # ------------------------------------------------------------ 1. evidence
    evidence_until = started + (deadline - started) * evidence_share
    observed_before = connectome.evidence.clone()
    batches = _rows(told, replay, journal_share, batch_size, seed)
    gathered = 0
    model = trainer.model
    was_training = model.training
    model.train()
    try:
        for tokens in batches:
            if gathered >= evidence_batches or time.monotonic() >= evidence_until:
                break
            probe = Probe(evidence=True, measure=False)
            with probing(model, probe):
                loss, _, _ = moments(trainer, tokens, gate, objective)
                if probe.tapped:        # only the taps' gradients: no parameter's
                    torch.autograd.grad(loss, list(probe.tapped), allow_unused=True)
            probe.observe(connectome)
            gathered += 1
    finally:
        model.train(was_training)
    report["evidence_batches"] = gathered
    say(f"  connect: evidence from {gathered} batches of moments")

    # ------------------------------------------------------------ 2. forming
    timed = time.monotonic()
    before = held_out_loss(trainer, held_out, gate, batch_size, objective)
    measuring = time.monotonic() - timed
    if not told:
        report["pruned"] = prune(trainer)
        report["kept"] = bool(report["pruned"])
        return finish("nothing new in the journal tonight to train a connection on"
                      + _promising(connectome) + _pruned(report["pruned"]))
    # Only what tonight's moments reached may form tonight: a pathway from a sense
    # (absent with the eyes closed) could be neither trained nor measured here, so it
    # forms while it lives (``connect_every``), where it can learn and be pruned.
    reached = [name for name, index in connectome._candidate_index.items()
               if float(connectome.evidence[index]) > float(observed_before[index])]
    formed = form(trainer, among=reached)
    report["tried"] = list(formed)
    scores = {e.pathway: e.score for e in connectome.events if e.kind == "formed"}
    report["evidence"] = {name: round(scores.get(name, 0.0), 2) for name in formed}
    if not formed:
        report["pruned"] = prune(trainer)
        report["kept"] = bool(report["pruned"])
        return finish("nothing formed: no candidate above "
                      f"{connectome.threshold:g}x chance" + _promising(connectome)
                      + _pruned(report["pruned"]))
    say(f"  connect: formed {', '.join(formed)}")

    # ------------------------------------------------------- 3. the guarded round
    reserve = measuring * (len(formed) + 6) + 2.0
    round_minutes = (deadline - time.monotonic() - reserve) / 60.0
    if round_minutes <= 0.0 and max_steps is None:
        unform(trainer, formed, "undone")
        report["undone"] = list(formed)
        return finish(f"formed {', '.join(formed)} but no time was left to train them; undone")
    options = dict(minutes=max(round_minutes, 1e-3) if round_minutes > 0 else None,
                   max_steps=max_steps, batch_size=batch_size, journal_share=journal_share,
                   max_forgetting=max_forgetting, eval_windows=eval_windows,
                   sequence_length=length, seed=seed, since=since, log=log)
    if options["minutes"] is None:
        options.pop("minutes")
    try:
        with alongside(trainer, lambda rows: pathway_step(trainer, rows, gate, objective)) as seen:
            slept = sleep(trainer, journal, corpus, episodic, self_model, **options)
    except BaseException:
        unform(trainer, formed, "undone")
        raise
    report["steps"] = int(slept.get("steps", 0))
    report["forgetting"] = float(slept.get("forgetting", 0.0) or 0.0)
    report["round"] = {k: v for k, v in slept.items() if isinstance(v, (int, float, str, bool))}
    report["moment_loss_trained"] = (seen[0], seen[-1]) if seen else None

    # ------------------------------------------------------ 4. kept or undone
    if not slept.get("kept"):
        unform(trainer, formed, "undone")
        report["undone"] = list(formed)
        why = slept.get("reason", "the round was not kept")
    else:
        report["kept"] = True
        why = ""
        with_all = held_out_loss(trainer, held_out, gate, batch_size, objective)
        for name in formed:
            pathway = connectome.pathways[name]
            if float(pathway.up.weight.detach().abs().max()) == 0.0:
                report["silent"].append(name)        # tonight's moments never reached it
                continue
            without = held_out_loss(trainer, held_out, gate, batch_size, objective, silenced=[name])
            gain = without - with_all
            report["lesion"][name] = gain
            if gain > min_gain:
                report["formed"].append(name)
            else:
                report["undone"].append(name)
        unform(trainer, [n for n in report["undone"]], "undone")

    # ------------------------------------------------------------ 5. pruning
    report["pruned"] = prune(trainer)
    report["kept"] = bool(report["kept"] or report["pruned"])
    after = held_out_loss(trainer, held_out, gate, batch_size, objective)
    report["learned"] = before - after
    report["moments_before"], report["moments_after"] = before, after
    return finish(_summary(report, why))


def _pruned(names: Sequence[str]) -> str:
    return f"; pruned {', '.join(names)}" if names else ""


def _promising(connectome: Connectome) -> str:
    ranked = sorted(connectome.scores().items(), key=lambda kv: -kv[1])[:2]
    return (" (most promising: " + ", ".join(f"{n} {s:.1f}x" for n, s in ranked) + ")"
            if ranked else "")


def _summary(report: Dict[str, object], why: str) -> str:
    """The round's report as one sentence: what formed and how promising it was, what was kept (with
    its lesion gain), left silent, undone (and why) or pruned, and the held-out loss before and after."""
    tried = report["tried"]
    head = "Formed " + ", ".join(f"{n} ({report['evidence'].get(n, 0):.1f}x chance)" for n in tried)
    parts = [head]
    if report["formed"]:
        parts.append("kept " + ", ".join(f"{n} (held-out moments {report['lesion'][n]:+.4f} "
                                         f"nats worse without it)" for n in report["formed"]))
    if report["silent"]:
        parts.append("silent until life trains them " + ", ".join(report["silent"]))
    if report["undone"]:
        reason = f" — {why}" if why else " (did not help on held-out moments)"
        parts.append("undone " + ", ".join(report["undone"]) + reason)
    if report["pruned"]:
        parts.append("pruned " + ", ".join(report["pruned"]))
    parts.append(f"{report['steps']} steps, held-out moments {report['moments_before']:.4f} -> "
                 f"{report['moments_after']:.4f} nats, text forgetting {report['forgetting']:+.2%}"
                 f" — {'kept' if report['kept'] else 'undone'}")
    return "; ".join(parts)


def describe_round(report: Dict[str, object]) -> str:
    """The one-line summary a round's report carries (empty for a report without one)."""
    return str(report.get("summary", ""))


def describe_connections(model, checkpoint: Optional[Union[str, Path]] = None) -> str:
    """``/connections``: what it formed, since when, how much each moves its target,
    what is most promising and the history. A brain loaded for a conversation has its
    pathways from the weights; the history and the evidence are read from the
    checkpoint's record (memory-mapped: the weights are not read again)."""
    from .regions.connectome import Event

    connectome = connectome_of(model)
    if connectome is None:
        return "This brain has no connectome (cfg.connectome is off)."
    if not connectome.events and checkpoint is not None and Path(checkpoint).exists():
        try:
            from .checkpoint import load_payload

            payload = load_payload(checkpoint, map_location="cpu", mmap=True)
            record = payload.get("connectome") or {} if isinstance(payload, dict) else {}
            connectome.events = [Event(**e) for e in record.get("events", [])]
            if not float(connectome.evidence.sum()):
                connectome.load_statistics(record.get("statistics") or {})
        except Exception:                     # a history that cannot be read is not shown
            pass
    return connectome.describe()
