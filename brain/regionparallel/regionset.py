"""The core's side of region-parallel training: the senses it trains with, wherever
they run.

``RegionSet`` is what ``LifespanTrainer`` is given in place of a sense's module. For a
media step it

* tells each sense which windows the step holds (``begin``) and how the batch is cut
  into micro-batches;
* per window, sends the top-down context, **detached** (``send_contexts``), and hands
  the core each micro-batch's tokens as fresh leaves (``tokens``) as they arrive, so
  the core runs micro-batch ``m`` while the sense computes ``m + 1``;
* ties every token leaf into the loss with an exact zero (``tie``), so each receives a
  gradient and a hook ships it to its sense *during* the core's backward — the sense's
  backward for the last window overlaps the core's backward through the earlier ones;
* collects the senses' squared gradient norms (``finish_backward``) so the clip is the
  single-machine global clip, and sends the coefficient with the step (``step``).

A sense that vanishes raises ``RegionLost`` out of whichever of these was waiting. The
trainer abandons the step everywhere and calls ``recover``: by default that *pauses* —
says so once, waits for the same device to come back, and carries on from the state
the host still holds or, if it lost it, from the last state the core has — and with
``on_lost="local"`` it moves the sense back to this machine instead. There is no path
on which a step runs without a sense it was given.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..regions import senses
from .corpus import batch_source, media_samples, speech_samples
from .handles import LocalRegion, RegionLost, RemoteRegion
from .runner import RegionError, RegionRunner, partition_rows

LOCAL_HARNESS = ":in-process:"


class Elsewhere(nn.Module):
    """Stands in the core's ``Brain`` for a sense trained on another machine. It has no
    parameters, so the core's optimizer and EMA copy hold nothing of the sense; called,
    it says where the sense is rather than quietly computing something else."""

    def __init__(self, region: str, where: str):
        super().__init__()
        self.region = region
        self.where = where

    def forward(self, *_, **__):
        """Refuse to run: the sense's tokens come from where it trains."""
        raise RuntimeError(f"{self.region} is trained on {self.where}; this process "
                           f"receives its tokens and does not run it")

    def extra_repr(self) -> str:
        """Which sense it stands for, and where it trains (shown when the model
        is printed)."""
        return f"{self.region} on {self.where}"


def initial_state(region: str, module: nn.Module) -> dict:
    """A sense's state at the start of a run: the core's own initial weights, and an
    EMA copy equal to them — as the single-machine trainer's EMA copy starts."""
    weights = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    return {"region": region, "steps": 0, "module": weights,
            "target": {f"modules_.{region}.{k}": v.clone() for k, v in weights.items()},
            "optimizer": None, "scheduler": None}


class RegionSet:
    """The senses the core trains with, each behind a handle in this process or on a
    region host, driven through each step as the module docstring describes. ``server``
    is the region port the hosts connect to; ``media_root`` and ``speech_root`` are the
    coordinator's corpus roots, from which the window ids sent to hosts are made;
    ``connect_timeout`` and ``answer_timeout`` bound how long a host may take to come
    and to answer; ``sources`` replace how the in-process harness reads a sense's input;
    ``recompute`` says which senses recompute their activations on their host."""

    def __init__(
        self,
        cfg,
        device: torch.device,
        placement: Dict[str, str],
        *,
        server=None,
        micro_batches: int = 2,
        media_root: Optional[Path] = None,
        speech_root: Optional[Path] = None,
        on_lost: str = "pause",
        connect_timeout: Optional[float] = None,
        answer_timeout: Optional[float] = None,
        log: Callable[[str], None] = print,
        sources: Optional[Dict[str, Callable]] = None,
        recompute: Optional[Dict[str, bool]] = None,
    ):
        """``placement`` maps a sense to the enrolled device that trains it, or to
        ``LOCAL_HARNESS`` for the in-process harness. ``on_lost``: ``pause`` or
        ``local``."""
        if on_lost not in ("pause", "local"):
            raise ValueError("on_lost must be 'pause' or 'local'")
        self.cfg = cfg
        self.device = torch.device(device)
        self.placement = {senses.canonical(k): v for k, v in placement.items()}
        # Canonical order: vision before hearing, as Brain.encode runs them.
        self.order = tuple(r for r in senses.SENSES if r in self.placement)
        self.server = server
        self.micro_batches = max(1, int(micro_batches))
        self.media_root = Path(media_root) if media_root else None
        self.speech_root = Path(speech_root) if speech_root else None
        self.on_lost = on_lost
        self.connect_timeout = connect_timeout
        self.answer_timeout = answer_timeout
        self.log = log
        self.sources = dict(sources or {})
        self.recompute = {senses.canonical(k): bool(v) for k, v in (recompute or {}).items()}
        self.handles: Dict[str, object] = {}
        self.last_state: Dict[str, dict] = {}
        self.total_steps = 0
        self.steps = 0
        self.partition: List[Tuple[int, int]] = [(0, 0)]
        self._reset_step()
        self._paused: Dict[str, bool] = {}
        # A sense lost while being told to step, after the core already had: the step
        # stands, and the loss is raised at the start of the next one.
        self._lost_after_step: Optional[RegionLost] = None

    # --------------------------------------------------------------- set-up
    def names(self) -> Tuple[str, ...]:
        """The senses it is driving now, in canonical order (vision before hearing)."""
        return tuple(r for r in self.order if r in self.handles)

    def where(self, region: str) -> str:
        """Where ``region`` trains, in words."""
        where = self.placement[region]
        return "an in-process harness" if where == LOCAL_HARNESS else where

    def attach(self, states: Dict[str, dict], total_steps: int, steps: int = 0) -> None:
        """Start every placed sense from ``states`` (its initial or loaded state)."""
        self.total_steps = int(total_steps)
        self.steps = int(steps)
        for region in self.order:
            self.last_state[region] = states[region]
            self.handles[region] = self._connect(region, states[region])

    def _connect(self, region: str, state: dict, session=None):
        """A handle for ``region`` started from ``state``: a ``LocalRegion`` for the
        in-process harness, else a ``RemoteRegion`` on the session of the device it
        is placed on (waiting up to ``connect_timeout`` for it). A host that still
        holds the sense at the core's step is told to keep it, and nothing is sent;
        any other is assigned the state, aligned to the core's step. ``RegionError``
        when no server runs, the device does not come, or it lacks the corpus the
        sense reads."""
        where = self.placement[region]
        if where == LOCAL_HARNESS:
            runner = RegionRunner(region, self.cfg, self.device, self.total_steps,
                                  state=state, recompute=self.recompute.get(region, False))
            source = self.sources.get(region) or batch_source(region)
            return LocalRegion(runner, source, speech_source=self.sources.get("speech"))
        if self.server is None:
            raise RegionError(f"{region} is placed on {where}, but no region server runs")
        session = session or self.server.session(where, timeout=self.connect_timeout)
        if session is None:
            raise RegionError(f"{where} did not connect as a region host within "
                              f"{self.connect_timeout:.0f} s")
        self._check_corpora(region, session)
        session.claimed = f"region:{region}"
        handle = RemoteRegion(session, region, self.device,
                              answer_timeout=self.answer_timeout,
                              recompute=self.recompute.get(region, False))
        held = session.hello.get("held") or {}
        if held.get("region") == region and int(held.get("steps", -1)) == self.steps:
            # The host process outlived the connection and still holds this sense at
            # the core's step: nothing to send.
            handle.keep(self.steps)
            handle.kept = True
        else:
            handle.assign(self.cfg, self.total_steps, self._aligned(state))
        return handle

    def _aligned(self, state: dict) -> dict:
        out = dict(state)
        out["align_steps"] = self.steps
        return out

    def _check_corpora(self, region: str, session) -> None:
        corpora = session.hello.get("corpora") or {}
        if self.media_root is not None and not corpora.get("media"):
            raise RegionError(f"{session.name} has no copy of the media corpus: {region} "
                              f"reads its own frames there (start the host with --media)")
        if region == senses.HEARING and self.speech_root is not None \
                and not corpora.get("speech"):
            raise RegionError(f"{session.name} has no copy of the speech corpus, which "
                              f"hearing trains on (start the host with --speech)")

    # ------------------------------------------------------------- a media step
    def _reset_step(self) -> None:
        self._leaves: List[torch.Tensor] = []
        self._pending: Dict[Tuple[str, int, int], Dict[str, torch.Tensor]] = {}
        self._expected: Dict[Tuple[str, int, int], int] = {}
        self._sent: set = set()
        self._objectives: Dict[Tuple[str, int], Dict[str, torch.Tensor]] = {}
        self._lock = threading.Lock()
        self._busy = False

    def check(self) -> None:
        """Raise a loss noticed at the end of the previous step."""
        lost, self._lost_after_step = self._lost_after_step, None
        if lost is not None:
            raise lost

    def begin(self, batch: dict, length: int) -> None:
        """Start a media step: raise a loss noticed after the last step, cut the batch
        into micro-batches, and tell every sense which windows it holds (window ids,
        when any sense reads its own frames on a host)."""
        self.check()
        self._reset_step()
        self._busy = True
        rows = int(batch["text"].shape[0])
        self.partition = partition_rows(rows, self.micro_batches)
        samples = None
        if any(getattr(h, "remote", False) for h in self.handles.values()):
            if self.media_root is None:
                raise RegionError("a region host reads its own frames: the coordinator "
                                  "must know the media corpus root (media_root)")
            samples = media_samples(batch, self.media_root)
        for region in self.names():
            self.handles[region].begin(batch, samples, self.partition, length)

    def prefetching(self) -> bool:
        """Whether any sense reads its own frames (and so gains from ``prefetch``)."""
        return any(getattr(h, "remote", False) for h in self.handles.values())

    def prefetch(self, batch: dict) -> None:
        """Tell the hosts a coming media batch's windows, so each decodes them from its
        own corpus copy while the current step trains. A host that is gone is noticed
        at the step itself, not here."""
        if self.media_root is None or not self.prefetching():
            return
        try:
            samples = media_samples(batch, self.media_root)
            length = int(batch["text"].shape[1])
        except (RegionError, OSError, KeyError):
            return
        for handle in self.handles.values():
            if getattr(handle, "remote", False):
                handle.prefetch(samples, length)

    def send_contexts(self, window: int, context: Optional[torch.Tensor]) -> None:
        """The top-down context for every placed sense and micro-batch — detached:
        the documented trade-off (docs/region-parallel.md)."""
        detached = None if context is None else context.detach()
        for region in self.names():
            for micro, (start, end) in enumerate(self.partition):
                self.handles[region].send_context(
                    window, micro, None if detached is None else detached[start:end])

    def tokens(self, window: int, micro: int, region: str) -> Dict[str, torch.Tensor]:
        """One micro-batch's tokens, on this device; the ones that carry gradient are
        fresh leaves whose gradient goes back to the sense as soon as it exists."""
        received, values = self.handles[region].tokens(window, micro)
        if values is not None:
            self._objectives[(region, window)] = {
                k: v.to(self.device) for k, v in values.items()}
        out: Dict[str, torch.Tensor] = {}
        carrying = senses.GRADIENT_KEYS[region]
        count = 0
        for key, value in received.items():
            if value is None:
                out[key] = None
                continue
            value = value.to(self.device)
            if key in carrying and value.is_floating_point():
                value.requires_grad_(True)
                value.register_post_accumulate_grad_hook(
                    self._hook(region, window, micro, key))
                self._leaves.append(value)
                count += 1
            out[key] = value
        self._expected[(region, window, micro)] = count
        return out

    def _hook(self, region: str, window: int, micro: int, key: str):
        """The hook on one token leaf: once every gradient-carrying leaf of the
        micro-batch has its gradient, they are sent to the sense together. It runs on
        the autograd engine's thread during the core's backward, hence the lock."""
        def arrived(leaf: torch.Tensor) -> None:
            grad = leaf.grad
            leaf.grad = None
            with self._lock:
                box = self._pending.setdefault((region, window, micro), {})
                box[key] = grad
                complete = len(box) == self._expected[(region, window, micro)]
                if complete:
                    self._sent.add((region, window, micro))
                    grads = self._pending.pop((region, window, micro))
            if complete:
                self.handles[region].send_grads(window, micro, grads)
        return arrived

    def objectives(self, window: int, region: str) -> Dict[str, torch.Tensor]:
        """The local objectives' values ``region`` sent with ``window``'s last
        micro-batch; ``RegionError`` when it sent none."""
        values = self._objectives.get((region, window))
        if values is None:
            raise RegionError(f"{region} sent no objectives for window {window}")
        return values

    def target(self, window: int, region: str) -> Dict[str, torch.Tensor]:
        """The sense's EMA-copy tokens for ``window`` (the world model's target)."""
        received = self.handles[region].target(window)
        return {k: (None if v is None else v.to(self.device)) for k, v in received.items()}

    def tie(self, loss: torch.Tensor) -> torch.Tensor:
        """``loss`` plus an exact zero that reaches every token leaf: each then gets a
        gradient (zero where the core did not use it) and its hook fires, so a sense
        is never left waiting for a gradient that will not come. Adding 0 changes
        neither the loss nor any gradient."""
        for leaf in self._leaves:
            loss = loss + leaf.mul(0).sum().to(loss.dtype)
        return loss

    def finish_backward(self) -> Dict[str, float]:
        """After the core's backward: every gradient sent, each sense's backward done;
        returns each sense's squared gradient norm."""
        if not self._busy:
            return {}                     # a step the senses had no part in (text)
        missing = [key for key in self._expected if key not in self._sent]
        if missing:
            raise RegionError(f"no gradient reached token leaves {missing[:4]}")
        norms = {}
        for region in self.names():
            result = self.handles[region].finish()
            norms[region] = float(result["squared_norm"])
        self._leaves = []
        return norms

    def step(self, coefficient: float, steps: int) -> None:
        """The global clip coefficient and the step, to every placed sense."""
        for region in self.names():
            try:
                self.handles[region].step(coefficient, steps)
            except RegionLost as lost:
                self._lost_after_step = self._lost_after_step or lost
        self.steps = steps
        self._busy = False

    def speech(self, batch: dict) -> Optional[dict]:
        """A speech step, on hearing wherever it runs; None when hearing is not placed."""
        if senses.HEARING not in self.handles:
            return None
        self.check()
        handle = self.handles[senses.HEARING]
        self._reset_step()
        self._busy = True
        samples = None
        if getattr(handle, "remote", False):
            if self.speech_root is None:
                raise RegionError("hearing reads its own speech corpus: the coordinator "
                                  "must know the speech root (speech_root)")
            samples = speech_samples(batch, self.speech_root)
        return handle.speech(batch, samples)

    def abort(self) -> None:
        """Drop the step everywhere: every sense abandons its half-done step, and so
        does this side."""
        for handle in self.handles.values():
            handle.abort()
        self._reset_step()

    # ----------------------------------------------------------------- reports
    def metrics(self) -> Dict[str, float]:
        """Per sense, this step's split costs for the trainer's metrics: seconds the
        core waited for it and its host waited or worked, and bytes each way."""
        out: Dict[str, float] = {}
        for region in self.names():
            ledger = self.handles[region].ledger
            short = senses.SHORT[region]
            out[f"split_{short}_core_wait"] = round(ledger.waited, 4)
            out[f"split_{short}_host_wait"] = round(ledger.host_waited, 4)
            out[f"split_{short}_host_busy"] = round(ledger.host_busy, 4)
            out[f"split_{short}_bytes_out"] = ledger.sent
            out[f"split_{short}_bytes_in"] = ledger.received
        return out

    # ------------------------------------------------------------ checkpoints
    def gather(self, steps: int) -> Dict[str, dict]:
        """Every sense's state at this step (each host also saves its own copy)."""
        self.check()
        states = {}
        for region in self.names():
            state = self.handles[region].state(steps)
            if int(state.get("steps", -1)) != int(steps):
                raise RegionError(f"{region} is at step {state.get('steps')}, the core "
                                  f"at {steps}: a checkpoint cannot be assembled")
            states[region] = state
            self.last_state[region] = state
        return states

    def load(self, states: Dict[str, dict], steps: int) -> None:
        """Hand each sense its part of a loaded checkpoint."""
        self.steps = int(steps)
        for region, state in states.items():
            if region not in self.handles:
                continue
            self.last_state[region] = state
            handle = self.handles[region]
            if isinstance(handle, LocalRegion):
                handle.runner.load_state(self._aligned(state))
            else:
                handle.assign(self.cfg, self.total_steps, self._aligned(state))

    # --------------------------------------------------------------- failure
    def recover(self, lost: RegionLost) -> Optional[dict]:
        """After ``lost``: pause until the device returns (None), or — with
        ``on_lost="local"`` — give up the sense and return the state to train it from
        on this machine."""
        region = lost.region
        handle = self.handles.pop(region, None)
        if handle is not None:
            handle.close()
        for other in self.handles.values():
            other.abort()
        self._reset_step()
        if self.on_lost == "local":
            self.log(f"!! {senses.SHORT[region]} ({region}) on {lost.device} is gone "
                     f"({lost.reason}). --fallback-local: it trains on this machine from "
                     f"its state at step {self.last_state[region].get('steps', 0)}.")
            self.order = tuple(r for r in self.order if r != region)
            return self.last_state[region]
        if not self._paused.get(region):
            self._paused[region] = True
            self.log(f"!! Training paused: {senses.SHORT[region]} ({region}) on "
                     f"{lost.device} is gone ({lost.reason}). Nothing trains without it; "
                     f"waiting for {lost.device} to come back.")
        previous = getattr(handle, "session", None)
        while True:
            session = self.server.session(self.placement[region], timeout=None,
                                          newer_than=previous)
            try:
                self.handles[region] = self._connect(region, self.last_state[region],
                                                     session=session)
            except RegionLost:
                previous = session          # it went again before it was ready
                continue
            break
        self._paused[region] = False
        resumed = self.handles[region]
        state_steps = int(self.last_state[region].get("steps", 0))
        if state_steps == self.steps or getattr(resumed, "kept", False):
            self.log(f"   {senses.SHORT[region]} is back on {lost.device}; training resumes.")
        else:
            self.log(f"   {senses.SHORT[region]} is back on {lost.device} from its state "
                     f"at step {state_steps} (the core is at {self.steps}; the host lost "
                     f"what it learned since). Training resumes.")
        return None

    def close(self) -> None:
        """Close every handle (a remote one's sender thread; the sessions stay
        the server's)."""
        for handle in self.handles.values():
            handle.close()
