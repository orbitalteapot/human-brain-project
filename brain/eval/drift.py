"""Does a conversation feel its moments the way training felt them?

Every interoceptive channel is read by heads that only ever met moments assembled by the
trainer. If a conversation (``InteractionSession``) assembles its moments differently,
the same words mean something else there: the clearest case was the introspective head,
whose ``disturbance`` read 0.93-1.0 on every clean conversational moment of a trained
tiny brain while it read ~0.10 on clean training moments (``docs/drift.md``).

This is the instrument. It records the self-state on

* **training moments** — the trainer's own ``media_step``, in training mode, with
  introspection's perturbations planted as in training, the weights frozen (the step
  is taken and its loss computed; no parameter moves), split into clean and planted rows;
* **conversational moments** — the same material through a session: each window's
  frames seen, its sound heard, its words perceived. ``fresh`` starts a new stream at
  each viewing, as training starts one at each viewing of a film; without it the
  conversation carries its memory across viewings, as a conversation does.

and compares them channel by channel. A channel *sits within* training when the
conversational median lies inside training's central 90% and at least 90% of the
conversational values inside training's 1st-99th percentile range, each range widened by
``tolerance`` for channels training holds nearly constant. ``felt_response`` plants a
perturbation in conversation, paired against the same moment clean, so the rise of the
``disturbance`` channel can be set beside the rise training's own planting produces.

It lives under ``brain/eval/`` with the other instruments, out of the being's reach
(``brain/guard/selfchange.py``).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import torch

from ..selfhood.interoception import CHANNELS
from ..selfhood.metacognition import confidence_auroc
from .perturbation import STREAMS, inject

DISTURBANCE = CHANNELS.index("disturbance")


@dataclass
class Reading:
    """One moment's self-state, every channel, and whether training planted anything."""

    channels: List[float]
    perturbed: bool = False
    kind: str = ""


# ------------------------------------------------------------------ training
@contextmanager
def frozen(trainer) -> Iterator[None]:
    """Steps taken as training takes them, with no parameter moving.

    The optimizer step is replaced by counting the step — the planted perturbations are
    drawn per step, so the count must advance — and restored afterwards. Everything else
    the step does (dropout, the senses' masks, planting, the running statistics training
    keeps) happens as in training.
    """
    original = trainer._optimize

    def counted(_loss) -> float:
        trainer.steps += 1
        return 0.0

    trainer._optimize = counted
    try:
        yield
    finally:
        trainer._optimize = original


def training_readings(trainer, batches: Iterable[dict]) -> List[Reading]:
    """The self-state of every row of every window of ``batches``, as training feels it:
    the observation's tensor (each row its own ``disturbance``), with what was planted."""
    readings: List[Reading] = []
    system = trainer.model.self_system
    scored = system.losses

    def recorded(observation, **kwargs):
        perturbed = kwargs.get("perturbed")
        rows = observation["tensor"].detach().float().cpu()
        for row in range(rows.shape[0]):
            planted = bool(perturbed[row]) if perturbed is not None else False
            readings.append(Reading(rows[row].tolist(), planted))
        return scored(observation, **kwargs)

    system.losses = recorded
    try:
        with frozen(trainer):
            for batch in batches:
                trainer.step("media", batch)
    finally:
        system.losses = scored
    return readings


# -------------------------------------------------------------- conversation
def show(session, window: dict) -> None:
    """One window of the film to the session's camera and microphone."""
    if getattr(session, "sees", False) and window.get("video") is not None:
        for frame in window["video"]:
            session.see(np.asarray(frame).transpose(1, 2, 0))
    if getattr(session, "hears", False) and window.get("audio") is not None:
        session.listen(np.asarray(window["audio"], dtype=np.float32), session.cfg.sample_rate)


def fresh_stream(session) -> None:
    """A new stream, as training starts one at each viewing: no memory, no last
    prediction, the narrative back to its start. Its own state, drives and monitor carry
    on, as the trainer's do from one batch to the next."""
    session.state.memory = None
    session.state.sources = None
    session.state.narrative = None
    carried = getattr(session.state, "continuity", None)
    if isinstance(carried, dict):             # a stream's first window: no gain yet
        for name in ("narrative_events", "affect_gain"):
            carried.pop(name, None)
    session._predicted_next = None


def conversation_readings(session, windows: Sequence[dict], viewings: int = 1,
                          fresh: bool = False, senses: bool = True) -> List[Reading]:
    """The self-state after each moment of ``viewings`` passes over ``windows``: each
    window shown (``senses``) and its words perceived."""
    readings: List[Reading] = []
    with torch.no_grad():
        for _ in range(viewings):
            if fresh:
                fresh_stream(session)
            for window in windows:
                if senses:
                    show(session, window)
                session.perceive(str(window.get("text", "")))
                readings.append(Reading(
                    session.self_observation["tensor"][0].detach().float().cpu().tolist()))
    return readings


# ----------------------------------------------------------------- compare
def compare(training: Sequence[Reading], conversation: Sequence[Reading],
            tolerance: float = 0.02) -> Dict[str, Dict[str, float]]:
    """Each channel: training's clean distribution beside the conversation's."""
    clean = torch.tensor([r.channels for r in training if not r.perturbed], dtype=torch.float64)
    talk = torch.tensor([r.channels for r in conversation], dtype=torch.float64)
    if clean.numel() == 0 or talk.numel() == 0:
        raise ValueError("need clean training readings and conversational readings")
    levels = torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99], dtype=torch.float64)
    out: Dict[str, Dict[str, float]] = {}
    for index, name in enumerate(CHANNELS):
        t, c = clean[:, index], talk[:, index]
        q01, q05, q50, q95, q99 = torch.quantile(t, levels).tolist()
        median = float(torch.quantile(c, torch.tensor(0.5, dtype=torch.float64)))
        inside = ((c >= q01 - tolerance) & (c <= q99 + tolerance)).double().mean()
        out[name] = {
            "train_mean": float(t.mean()), "train_q01": q01, "train_q05": q05,
            "train_median": q50, "train_q95": q95, "train_q99": q99,
            "talk_mean": float(c.mean()), "talk_median": median,
            "talk_min": float(c.min()), "talk_max": float(c.max()),
            "share_inside": float(inside),
            "within": bool(q05 - tolerance <= median <= q95 + tolerance and float(inside) >= 0.9),
        }
    return out


def planted_response(training: Sequence[Reading]) -> Dict[str, float]:
    """Training's own: the ``disturbance`` of planted rows against clean rows."""
    clean = [r.channels[DISTURBANCE] for r in training if not r.perturbed]
    planted = [r.channels[DISTURBANCE] for r in training if r.perturbed]
    if not clean or not planted:
        return {"n_clean": len(clean), "n_planted": len(planted)}
    return {"n_clean": len(clean), "n_planted": len(planted),
            "clean_mean": float(np.mean(clean)), "planted_mean": float(np.mean(planted)),
            "rise": float(np.mean(planted) - np.mean(clean)),
            "auroc": confidence_auroc(clean + planted, [0] * len(clean) + [1] * len(planted))}


def felt_response(session, windows: Sequence[dict], kinds: Sequence[str] = ("noise",),
                  strength: float = 1.0, streams: Optional[Sequence[str]] = None,
                  seed: int = 0, senses: bool = True) -> Dict[str, Dict[str, float]]:
    """Each moment lived twice from the same state — clean, then with ``kind`` planted
    in one stream entering the workspace (``brain/eval/perturbation.py``, the battery's
    injection) — and the ``disturbance`` channel read after both. Per kind: the mean
    rise over trials, AUROC of injected against clean, and the share of trials that
    rose. The conversation moves on along its clean path."""
    from .awareness import _capture_bank, _no_episodic_writes, _Snapshot
    from .perturbation import SILENT, STREAM_ARGUMENT

    generator = torch.Generator().manual_seed(seed)
    streams = [s for s in (streams or STREAMS)
               if (s != "vision" or session.sees) and (s != "hearing" or session.hears)]
    # Real content of each stream from these very moments, for ``foreign``.
    bank = (_capture_bank(session, [str(w.get("text", "")) for w in windows])
            if "foreign" in kinds else {})
    live: Dict[str, bool] = {}

    def carried(_module, _args, kwargs):
        # As training plants: only into a stream that carries something this moment.
        for stream in streams:
            value = kwargs.get(STREAM_ARGUMENT[stream])
            live[stream] = bool(torch.is_tensor(value) and value.numel()
                                and float(value.detach().float().pow(2).mean()) > SILENT)

    pairs: Dict[str, List[tuple]] = {k: [] for k in kinds}
    with torch.no_grad(), _no_episodic_writes(session):
        for window in windows:
            if senses:
                show(session, window)
            text = str(window.get("text", ""))
            before = _Snapshot(session)
            handle = session.model.prefrontal_cortex.register_forward_pre_hook(carried, with_kwargs=True)
            try:
                session.perceive(text)
            finally:
                handle.remove()
            clean = float(session.self_observation["tensor"][0, DISTURBANCE])
            after = _Snapshot(session)
            for kind in kinds:
                for stream in [s for s in streams if live.get(s)]:
                    before.restore()
                    handle = inject(session.model.prefrontal_cortex, kind, stream, strength,
                                    bank, generator)
                    try:
                        session.perceive(text)
                    finally:
                        handle.remove()
                    pairs[kind].append((clean, float(session.self_observation["tensor"][0, DISTURBANCE])))
            after.restore()
    out: Dict[str, Dict[str, float]] = {}
    for kind, values in pairs.items():
        if not values:
            continue
        clean = [a for a, _ in values]
        injected = [b for _, b in values]
        out[kind] = {"n": len(values), "clean_mean": float(np.mean(clean)),
                     "injected_mean": float(np.mean(injected)),
                     "rise": float(np.mean([b - a for a, b in values])),
                     "rose": float(np.mean([b > a for a, b in values])),
                     "auroc": confidence_auroc(clean + injected, [0] * len(clean) + [1] * len(injected))}
    return out


def drift_lines(comparison: Dict[str, Dict[str, float]], title: str = "") -> List[str]:
    """The table, one channel a line."""
    lines = [title] if title else []
    lines.append(f"  {'channel':20s} {'training clean: mean [q05, q95]':34s} "
                 f"{'conversation: mean (median)':28s} inside  within")
    for name, row in comparison.items():
        lines.append(
            f"  {name:20s} {row['train_mean']:8.3f} [{row['train_q05']:7.3f}, {row['train_q95']:7.3f}]"
            f"        {row['talk_mean']:8.3f} ({row['talk_median']:7.3f})          "
            f"{row['share_inside']:5.0%}  {'yes' if row['within'] else 'NO'}")
    return lines
