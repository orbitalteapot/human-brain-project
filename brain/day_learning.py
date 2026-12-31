"""Day learning: two small parts of the brain learn by day from what just happened.

As in a human brain, the big learning is the night's (``brain/agency/night.py``: the day
relived, everything trained), and by day the brain acts. The owner chose that a few small
parts also learn by day, from the moment that just passed (docs/brain-anatomy.md, "Day
learning"):

* the **cerebellum's predictor** of the next moment (its forward-model blocks and its
  world-model head), from its **prediction error**: what it predicted a moment ago against
  the moment as it came, graded as the night's world model is trained to predict it
  (``Brain.moment``'s ``prediction_error``: ``perceived`` through the EMA copy);
* the **striatum's critic** (the basal ganglia's value head), from **dopamine's
  reward-prediction error** (``Brain.moment``'s ``dopamine_rpe``: the learning progress the
  moment brought, less what the critic expected), regressed as the night regresses it
  (``policy_loss``'s baseline: smooth L1).

``Brain.day_learning_groups()`` names the two groups; nothing else in the brain's weights changes
by day. Beside them, the brainstem's instincts' gains (``brain/regions/instincts.py``) are tuned by the
lived moments while the day learns, and judged at its ``night`` with it; so is the inner compass
(``brain/regions/compass.py``: its calibration, places and views). On ``small-donor`` they are 19.3M and 0.5M of its 1.58B parameters.

**The day step** (``DayLearner``). Each moment's two errors are kept, as what produced them
(the cerebellum's input a moment ago and the moment it was graded against; the striatum's
input and the progress it was graded against), detached, in a **short buffer** of the newest
rows (``DaySettings.buffer``). Every ``every`` moments the buffer is learned from in one
step: the two errors computed again for its rows with the groups' weights as they are now
(the same functions ``Brain.moment`` computes them with), their gradients, clipped per group,
and a small Adam step of the day's own (``DaySettings.lr``, a tenth of the night's), never the
night's optimizer. The step is two stages, the gradients and the update, so that each fits
in the time a tick has to spare (``work``; ``brain/growth/speed.py``'s ``tick_allowance``).

**Guarded**, so a bad day cannot damage what the nights learned:

* the day's changes are a **separate delta** on top of the night's weights, kept in float32
  (``delta``): the weights are the night's plus it;
* it is **bounded**: its norm, per group, is at most ``limit`` of the norm of the weights the
  night left (projected back onto that ball whenever a step would take it past);
* **gradient clipping** per group, a **small learning rate**, and **no step on NaN or Inf**:
  a step whose loss, gradients or update is not finite is reverted before it reaches the
  weights (``reverted``); weights that are not finite after one undo it and freeze the day;
* at the start of each night (``night``) the delta is **measured**: the prediction error and
  the critic's error on **held-out moments of the day** (every ``held_every``-th moment is
  never trained on; a reservoir keeps ``held`` of them from across the whole day), with it
  and without it (the cerebellum's also scored as the night trains its world model: smooth L1
  against the same target, the moment as the EMA copy perceived it). Each group's delta is
  **kept** (folded into the weights the night then trains) where it lowered that group's error
  (both of the cerebellum's), and **dropped** (the night's weights back)
  where it did not, or where too few moments were held out to tell; the decision and its
  numbers go into a record row either way;
* a night that does not run leaves the delta as it is, **still bounded**: the next day goes
  on within the same limit of the same night's weights;
* it **survives a restart**: ``save`` writes it beside the checkpoint (``sidecar``,
  ``<checkpoint>.day.pt``: the delta, the held-out moments, fingerprints of the weights it
  was made on), read back with ``brain.checkpoint.load_payload`` (weights only, nothing run).

**Controls.** The owner's ``--day-learning on|frozen|off`` (``MODES``): ``frozen`` keeps a
delta it has (and its night's check) and learns nothing new; ``off`` lets a kept delta go
and learns nothing. Anything else may freeze it for a while (``freeze``/``thaw`` by reason):
a research session that asked not to be learned from, a protocol that freezes it, a fork.

**Its cost** is measured on the CPU stand-in and estimated for other machines in
``brain/growth/speed.py`` (``REFERENCE["day"]``, ``day_cost``), shown by ``./hbp fit``.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import time
import weakref
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

#: The owner's choices (``--day-learning``): learn by day; keep what was learned but learn
#: nothing new; learn nothing and let a kept delta go.
MODES = ("on", "frozen", "off")
#: The two groups, as ``Brain.day_learning_groups`` names them.
GROUPS = ("cerebellum", "critic")
#: What the sidecar beside the checkpoint is called: ``<checkpoint>.day.pt``.
SUFFIX = ".day.pt"
#: Its format; a sidecar of another is let go.
VERSION = 1
#: Every this many elements of a large parameter are compared when the day looks whether something
#: else changed it (``DayLearner._adopt``); a parameter of up to ``WHOLE`` elements is compared whole.
SAMPLE, WHOLE = 97, 65536


@dataclass
class DaySettings:
    """How the day learns. ``every``: moments between steps; ``buffer``: rows of the newest
    moments a step learns from (the short buffer); ``lr``: the day's Adam learning rate (a tenth
    of the night's); ``betas``, ``eps``: Adam's; ``clip``: the gradient's norm, per group;
    ``limit``: the delta's norm at most, per group, as a share of the norm of the weights the
    night left; ``held_every``: every this many moments is held out for the night's check and
    never trained on; ``held``: held-out moments kept (a reservoir over the whole day);
    ``least``: held-out moments a group's delta needs to be kept at all; ``record_every``: steps
    between ``day`` record rows; ``times``: stage timings kept for its estimates."""

    every: int = 8
    buffer: int = 32
    lr: float = 1.0e-5
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1.0e-8
    clip: float = 1.0
    limit: float = 0.02
    held_every: int = 8
    held: int = 512
    least: int = 16
    record_every: int = 100
    times: int = 16


# ------------------------------------------------------------------ what it holds, planned
#: Bytes the day learner holds per day-learned parameter, besides the weight itself: a float32
#: anchor (the night's weights), the float32 delta, Adam's two float32 moments, the float32 gradient
#: a step computes; and a float32 copy to step, where the weights are not float32 themselves.
STATE_BYTES = 4.0 + 4.0 + 8.0 + 4.0
COPY_BYTES = 4.0


def parameters(model) -> int:
    """The day-learned parameters of ``model`` (``Brain.day_learning_groups``), each counted once."""
    unique = {id(p): p for params in model.day_learning_groups().values() for p in params}
    return int(sum(p.numel() for p in unique.values()))


def state_bytes(count: int, param_dtype: str = "bf16") -> float:
    """What the day learner holds for ``count`` day-learned parameters (``STATE_BYTES``, and
    ``COPY_BYTES`` more where the weights are not float32): 24 bytes each in bf16, 20 in fp32."""
    return float(count) * (STATE_BYTES + (0.0 if param_dtype == "fp32" else COPY_BYTES))


def buffer_bytes(cfg, settings: Optional["DaySettings"] = None) -> float:
    """Its buffers at their fullest: the short buffer's rows and the held-out reservoir's, each what
    the cerebellum read (``memory_dim``, and the trace of the place, ``model_dim``) with the moment it
    was graded against (``model_dim``), and the striatum's input (``memory_dim``) with its progress,
    in float32."""
    settings = settings or DaySettings()
    rows = int(settings.buffer) + int(settings.held)
    return float(rows) * (2 * int(cfg.memory_dim) + 2 * int(cfg.model_dim) + 1) * 4.0


def planned_bytes(cfg, count: int) -> float:
    """What the living brain's day learner takes by day, planned (``hardware.life_plan``, ``./hbp
    fit``'s day): ``state_bytes`` and ``buffer_bytes``."""
    return state_bytes(count, str(getattr(cfg, "param_dtype", "bf16"))) + buffer_bytes(cfg)


def night_bytes(count: int) -> float:
    """What it holds by night, resting (``DayLearner.rest``): at most the day's change it kept
    (``folded``, float32 on the CPU) until the night's checkpoint holds it."""
    return float(count) * 4.0


def sidecar(checkpoint) -> Path:
    """Where a life's day delta is kept beside its checkpoint: ``<checkpoint>.day.pt``."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + SUFFIX)


def fingerprint(tensors: Sequence[torch.Tensor]) -> str:
    """The exact bytes of ``tensors``, hashed: what tells whether weights are the ones a delta
    was made on (or already carry it)."""
    digest = hashlib.blake2b(digest_size=16)
    for tensor in tensors:
        data = tensor.detach()
        if data.dtype == torch.bfloat16:
            data = data.view(torch.int16)
        digest.update(data.contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


class _Calls(nn.Module):
    """``module.<method>`` as a module's forward, so ``torch.func.functional_call`` can run it
    with the day's float32 weights in place of the module's own."""

    def __init__(self, module: nn.Module, method: str):
        super().__init__()
        self.inner = module
        self.method = method

    def forward(self, *args):
        """The method, called."""
        return getattr(self.inner, self.method)(*args)


class _Reservoir:
    """Up to ``capacity`` rows drawn evenly from everything offered (reservoir sampling): the
    held-out moments of a whole day, however long it was."""

    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = max(int(capacity), 0)
        self.rows: List[Tuple[torch.Tensor, ...]] = []
        self.seen = 0
        self.rng = random.Random(seed)

    def add(self, row: Tuple[torch.Tensor, ...]) -> None:
        """Offer one row."""
        self.seen += 1
        if len(self.rows) < self.capacity:
            self.rows.append(row)
            return
        index = self.rng.randrange(self.seen)
        if index < self.capacity:
            self.rows[index] = row

    def stacked(self) -> Optional[Tuple[torch.Tensor, ...]]:
        """The rows as tensors, one per part; None with none."""
        if not self.rows:
            return None
        return tuple(torch.stack(part) for part in zip(*self.rows))

    def state(self) -> Dict[str, object]:
        """What is kept of it: its rows stacked, how many it saw."""
        stacked = self.stacked()
        return {"rows": list(stacked) if stacked is not None else [], "seen": self.seen}

    def load(self, state: Dict[str, object]) -> None:
        """Its rows and count back (``state``)."""
        parts = list(state.get("rows") or [])
        self.rows = [tuple(p[i] for p in parts) for i in range(int(parts[0].shape[0]))] if parts else []
        self.rows = self.rows[:self.capacity]
        self.seen = max(int(state.get("seen") or 0), len(self.rows))


@dataclass
class _Group:
    """One group: its parameters by name (the model's); the float32 weights the moment and the
    step read (``master``: the parameter itself where it is float32, else a copy written back to
    it); the night's weights they are made from (``anchor``) and the day's change (``delta``:
    always ``master = anchor + delta``); the day's own Adam, which steps the delta (its moments
    are the delta's); and the norm of the night's weights (``reference``), the bound's measure."""

    name: str
    names: List[str]
    params: List[torch.Tensor]
    master: List[torch.Tensor]
    anchor: List[torch.Tensor]
    delta: List[torch.Tensor]
    optimizer: torch.optim.Optimizer
    reference: float = 0.0
    anchor_print: str = ""
    written: List[int] = field(default_factory=list)


def _adam(tensors: List[torch.Tensor], settings: "DaySettings") -> torch.optim.Optimizer:
    """The day's Adam over ``tensors`` (the deltas): fused where the device has the kernel (one
    pass over each tensor), else torch's multi-tensor one."""
    options = dict(lr=settings.lr, betas=tuple(settings.betas), eps=settings.eps, weight_decay=0.0)
    try:
        return torch.optim.Adam(tensors, fused=True, **options)
    except (RuntimeError, TypeError, ValueError):
        return torch.optim.Adam(tensors, foreach=True, **options)


def _norm(tensors: Sequence[torch.Tensor]) -> float:
    """The norm of ``tensors`` taken together."""
    if not tensors:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(list(tensors)))))


#: The day learners alive, each shown every optimizer's step (``DayLearner._watch``) by one global hook
#: (``_STEP_HOOK``) that is never removed. A hook of each learner's own, removed when it was collected,
#: could be removed while torch iterated over the hooks (a learner collected in the middle of another
#: optimizer's step): "OrderedDict mutated during iteration". A weak set lets a learner go at any time.
_LEARNERS: "weakref.WeakSet" = weakref.WeakSet()
_STEP_HOOK = None


def _shown_every_step(optimizer, args, kwargs) -> None:
    """After any optimizer's step: shown to every day learner alive (``DayLearner._stepped``)."""
    for learner in list(_LEARNERS):
        learner._stepped(optimizer)


class DayLearner:
    """The day's learning for one brain (``model``: a ``Brain``): see the module docstring.

    ``observe(outputs)`` after every moment (``Brain.moment``'s outputs, any number of rows);
    ``work(seconds)`` when there is time (``None``: as much as is due); ``night(record)`` at the
    start of each night; ``save``/``restore`` beside the checkpoint. ``record``: called with each
    ``day`` row's fields (``brain/research``); ``log``: its lines. ``mode``: the owner's
    (``MODES``)."""

    def __init__(self, model: nn.Module, settings: Optional[DaySettings] = None, mode: str = "on",
                 record: Optional[Callable[[Dict[str, object]], None]] = None,
                 log: Callable[[str], None] = print, seed: int = 0):
        if mode not in MODES:
            raise ValueError(f"day learning is one of {', '.join(MODES)}, not {mode!r}")
        self.model = model
        self.settings = settings or DaySettings()
        self.mode = mode
        self.record = record
        self.log = log
        #: Why it is frozen now, by reason (the owner's ``frozen``, a research session, a fork).
        self.reasons: Dict[str, str] = {}
        if mode == "frozen":
            self.reasons["owner"] = "the owner's setting (--day-learning frozen)"
        #: Whether its owner gives it the time a tick has to spare (``work(seconds)``); when not,
        #: a session steps whenever a step is due (a conversation: no world waits).
        self.paced = False
        self.groups: Dict[str, _Group] = {}
        #: Parameters of ours another optimizer stepped since the day last looked (``_watch``).
        self._touched: set = set()
        self._bind()
        self._watch()
        #: What earlier nights folded into the weights and no checkpoint has saved yet (the night
        #: saved nothing, or was abandoned): ``{group: {"delta", "anchor", "live"}}``, kept beside
        #: the checkpoint so that a restart on that checkpoint takes it back (``restore``).
        self.folded: Dict[str, Dict[str, object]] = {}
        # The short buffer: (cerebellum input a moment ago, the moment graded against) and
        # (the striatum's input, the progress graded against), newest last.
        self.predictions: Deque[Tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=self.settings.buffer)
        self.values: Deque[Tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=self.settings.buffer)
        self.held = {"cerebellum": _Reservoir(self.settings.held, seed),
                     "critic": _Reservoir(self.settings.held, seed + 1)}
        self._pending: Optional[torch.Tensor] = None       # the cerebellum's input a moment ago
        self.moments = 0                                   # moments observed today
        self.since = 0                                     # moments since the last step began
        self._grads: Optional[Dict[str, List[torch.Tensor]]] = None
        self._losses: Dict[str, float] = {}
        self.steps = 0                                     # day steps taken (today)
        self.reverted = 0
        self.bounded = 0
        self.deferred = 0
        self.broken = ""                                   # why its weights went non-finite
        self._since_row: Dict[str, List[float]] = {"cerebellum": [], "critic": []}
        self.times: Dict[str, Deque[float]] = {"grad": deque(maxlen=self.settings.times),
                                               "update": deque(maxlen=self.settings.times)}
        self.ticks: Deque[float] = deque(maxlen=64)       # what its ticks took before the day's work
        #: Each group's plasticity at the life's age (``at_age``): its step's rate is ``lr`` times it.
        self.plastic: Dict[str, float] = {}
        self.began = time.time()
        self.begin_day()

    #: The part each group belongs to, for its sensitive period (``brain/sensitive_periods.py``).
    PARTS = {"cerebellum": "cerebellum", "critic": "basal_ganglia"}

    def at_age(self, periods, age: float) -> Dict[str, float]:
        """Each group's plasticity at ``age`` years (``periods``: the brain's ``sensitive_periods.Periods``):
        its day steps then take ``lr`` times it (the cerebellum as the body's part, the critic as the
        basal ganglia's). Returns them."""
        self.plastic = {name: periods.rate(self.PARTS.get(name, name), age) for name in self.groups}
        return dict(self.plastic)

    def _bind(self) -> bool:
        """The groups bound to the brain's parameters as they are (``Brain.day_learning_groups``):
        float32 tensors to step (the parameter itself where it is float32), the delta and Adam's
        moments. Bound again only where a parameter is not the one bound before (a brain that
        grew at night); returns whether it was."""
        model = self.model
        wanted = {name: list(params) for name, params in model.day_learning_groups().items()}
        if self.groups and all(
                name in self.groups and [id(p) for p in params] == [id(p) for p in self.groups[name].params]
                and [tuple(p.shape) for p in params] == [tuple(m.shape) for m in self.groups[name].master]
                for name, params in wanted.items()):
            return False
        named = {id(p): n for n, p in model.named_parameters()}
        self.groups = {}
        for name, params in wanted.items():
            master = [p.detach() if p.dtype == torch.float32 else p.detach().float().clone() for p in params]
            for tensor in master:
                tensor.requires_grad_(True)
            delta = [torch.zeros_like(m, requires_grad=False) for m in master]
            self.groups[name] = _Group(
                name=name, names=[named.get(id(p), f"{name}.{i}") for i, p in enumerate(params)],
                params=params, master=master, anchor=[m.detach().clone() for m in master],
                delta=delta, optimizer=_adam(delta, self.settings),
                written=[p._version for p in params])
        self._predictor = _Calls(model.cerebellum, "predict_next_passive")
        self._critic = _Calls(model.basal_ganglia, "critic_value")
        self._local = {
            "cerebellum": {id(p): "inner." + n for n, p in model.cerebellum.named_parameters()},
            "critic": {id(p): "inner." + n for n, p in model.basal_ganglia.named_parameters()},
        }
        return True

    # ------------------------------------------------------------------ state
    @property
    def learning(self) -> bool:
        """Whether it learns now: on, not frozen by anything, its weights sound."""
        return self.mode == "on" and not self.reasons and not self.broken

    @property
    def frozen(self) -> bool:
        """Whether anything holds it still now (the owner, research, a fork, broken weights)."""
        return not self.learning

    def freeze(self, reason: str, words: str = "") -> None:
        """Hold it still for ``reason`` (a key: ``research``, ``protocol``, ``fork``...) until
        ``thaw(reason)``: no moment is kept to learn from and no step is taken; the delta it has
        stays as it is."""
        if reason not in self.reasons:
            self.reasons[reason] = words or reason
            self._clear_buffer()
            self._write({"event": "frozen", "reason": reason, "why": words or reason})

    def thaw(self, reason: str) -> None:
        """Let go of one reason it was frozen for."""
        if self.reasons.pop(reason, None) is not None:
            self._write({"event": "thawed", "reason": reason, "frozen": sorted(self.reasons)})

    def _clear_buffer(self) -> None:
        self.predictions.clear()
        self.values.clear()
        self._pending = None
        self._grads = None

    def begin_day(self) -> None:
        """A new day on the weights as they are now (the night's): no delta, Adam's moments
        anew, the held-out moments and the buffer empty, the bound measured from these weights,
        and their fingerprint taken (what a saved delta is matched against after a restart)."""
        self._bind()
        with torch.no_grad():
            for group in self.groups.values():
                self._adopt(group)
                torch._foreach_copy_(group.anchor, [m.detach() for m in group.master])
                torch._foreach_zero_(group.delta)
                group.optimizer.state.clear()
                group.reference = _norm(group.anchor)
                group.anchor_print = fingerprint(group.params)
        self.steps = self.moments = self.since = 0
        self.reverted = self.bounded = self.deferred = 0
        self.broken = ""
        self._since_row = {"cerebellum": [], "critic": []}
        for reservoir in self.held.values():
            reservoir.rows, reservoir.seen = [], 0
        self._clear_buffer()
        self.began = time.time()

    def _watch(self) -> None:
        """See every optimizer step from now on (``torch.optim``'s global step hook, one for every
        learner alive, ``_shown_every_step``; each held by a weak reference, as ``brain/offload.py``
        holds its own): a step of another optimizer over a parameter of ours (the Mind's policy, the
        infancy's trainer) is noted (``_touched``), whatever the optimizer: an 8-bit or fused one writes
        its weights without moving their version."""
        global _STEP_HOOK
        from torch.optim.optimizer import register_optimizer_step_post_hook

        _LEARNERS.add(self)
        if _STEP_HOOK is None:
            _STEP_HOOK = register_optimizer_step_post_hook(_shown_every_step)

    def _stepped(self, optimizer) -> None:
        """After ``optimizer`` stepped: the parameters of ours it holds are noted as changed by
        something else (the day's own optimizers step the deltas, never the parameters)."""
        ours = {id(p) for group in self.groups.values() for p in group.params}
        for group in getattr(optimizer, "param_groups", ()):
            for param in group.get("params", ()):
                if id(param) in ours:
                    self._touched.add(id(param))

    @staticmethod
    def _differs(left: torch.Tensor, right: torch.Tensor) -> bool:
        """Whether two tensors of one shape differ: compared whole up to ``WHOLE`` elements, else
        every ``SAMPLE``-th element (an optimizer's step moves nearly every one)."""
        a, b = left.detach().reshape(-1), right.detach().reshape(-1)
        if a.numel() > WHOLE:
            a, b = a[::SAMPLE], b[::SAMPLE]
        return not torch.equal(a, b)

    def _moved(self, group: _Group, index: int) -> bool:
        """Whether something other than the day changed a parameter since the day last wrote it:
        its version moved (an in-place write autograd saw), an optimizer stepped it (``_touched``),
        or its values are no longer what the day left (``master = anchor + delta``, exactly as
        the day computed it; for a parameter held at another precision, its float32 copy cast
        back), so that no optimizer and no write can change it unseen."""
        param, master = group.params[index], group.master[index]
        if param._version != group.written[index] or id(param) in self._touched:
            return True
        if master.data_ptr() != param.data_ptr():
            return self._differs(param, master.to(param.dtype))
        anchor, delta = group.anchor[index].reshape(-1), group.delta[index].reshape(-1)
        if anchor.numel() > WHOLE:
            anchor, delta = anchor[::SAMPLE], delta[::SAMPLE]
        return self._differs(master.detach().reshape(-1)[::SAMPLE] if master.numel() > WHOLE else master,
                             anchor + delta)

    def _adopt(self, group: _Group) -> None:
        """(No grad.) Where something else changed a parameter since the day last wrote it (the
        Mind's policy learning from turns, the infancy's trainer, a night's load: ``_moved``), the
        change is the night's weights', not the day's: a float32 copy takes the parameter again
        and the anchor moves with it (``anchor = master - delta``), so the delta stays what the
        day did. The weights are then made again from the two (``master = anchor + delta``, within
        a rounding of what they were), so that what the day left holds exactly again."""
        for index, (param, master) in enumerate(zip(group.params, group.master)):
            if self._moved(group, index):
                anchor, delta = group.anchor[index], group.delta[index]
                if master.data_ptr() != param.data_ptr():
                    master.copy_(param.detach().float())
                torch.sub(master.detach(), delta, out=anchor)
                torch.add(anchor, delta, out=master)
                if master.data_ptr() != param.data_ptr():
                    param.copy_(master.to(param.dtype))
                group.written[index] = param._version
                self._touched.discard(id(param))

    def size(self) -> Dict[str, float]:
        """The delta's norm per group as a share of the norm of the weights the night left."""
        return {name: _norm(group.delta) / max(group.reference, 1e-12) for name, group in self.groups.items()}

    def drift_allowance(self) -> Dict[str, object]:
        """How far the day may move the brain between two nights (the continuity-of-self
        battery's thresholds read this: ``brain/eval/continuity_of_self.py``): per group, the
        most its weights may change by day (``limit``, a share of their norm) and how far they
        have now (``size``), with the groups' share of the brain's parameters; 0 everywhere when
        it does not learn by day."""
        total = sum(p.numel() for p in self.model.parameters())
        learned = {name: sum(p.numel() for p in group.params) for name, group in self.groups.items()}
        on = self.mode != "off"
        return {"on": on, "limit": self.settings.limit if on else 0.0,
                "size": self.size() if on else {name: 0.0 for name in self.groups},
                "parameters": learned, "share": sum(learned.values()) / max(total, 1) if on else 0.0,
                "groups": list(self.groups)}

    # ------------------------------------------------------------------ a moment
    @torch.no_grad()
    def observe(self, outputs: Dict[str, torch.Tensor]) -> None:
        """One moment's errors, from ``Brain.moment``'s ``outputs``: the cerebellum's input a
        moment ago with the moment it was graded against (``perceived``: only where it predicted
        last moment), and the striatum's input with the progress dopamine's error was against
        (``dopamine_rpe`` + ``value``). Every ``held_every``-th moment is held out for the
        night's check; the others go to the short buffer. Nothing is kept while it is frozen."""
        if self.frozen:
            self._pending = None
            return
        memory = outputs.get("memory")
        source = outputs.get("cerebellum_input", memory)
        if torch.is_tensor(source) and torch.is_tensor(outputs.get("place")):
            # All it read: the memory and the trace of the place.
            source = self.model.cerebellum.reads(source, outputs["place"])
        rows = int(source.shape[0]) if torch.is_tensor(source) else 0
        self.moments += 1
        self.since += 1
        held = self.settings.held_every > 0 and self.moments % self.settings.held_every == 0
        perceived = outputs.get("perceived")
        if (self._pending is not None and torch.is_tensor(perceived) and perceived.shape[0] == rows
                and self._pending.shape[0] == rows):
            for row in range(rows):
                pair = (self._pending[row], perceived[row].detach().float())
                if held:
                    self.held["cerebellum"].add(tuple(t.cpu() for t in pair))
                else:
                    self.predictions.append(pair)
        self._pending = source.detach().float().clone() if torch.is_tensor(source) else None
        rpe, value, choice = outputs.get("dopamine_rpe"), outputs.get("value"), outputs.get("choice_input")
        if torch.is_tensor(rpe) and torch.is_tensor(value) and torch.is_tensor(choice):
            progress = rpe.detach().float().reshape(-1) + value.detach().float().reshape(-1)
            for row in range(min(int(choice.shape[0]), int(progress.shape[0]))):
                pair = (choice[row].detach().float(), progress[row])
                if held:
                    self.held["critic"].add(tuple(t.cpu() for t in pair))
                else:
                    self.values.append(pair)

    def forget_last(self) -> None:
        """The stream of moments broke (a new episode, a brain made again): the next moment's
        error is not paired with this one's input."""
        self._pending = None

    # ------------------------------------------------------------------ the step
    @property
    def due(self) -> bool:
        """Whether a step is due: ``every`` moments since the last, something in the buffer, or
        a step half done."""
        if self._grads is not None:
            return True
        return (self.learning and self.since >= self.settings.every
                and bool(self.predictions or self.values))

    def estimate(self, stage: str) -> float:
        """Seconds the stage took here lately (the longest of the last few; 0 before it ran)."""
        times = self.times.get(stage)
        return max(times) if times else 0.0

    def next_stage(self) -> str:
        """The stage a due step runs next: ``grad``, then ``update``."""
        return "update" if self._grads is not None else "grad"

    def work(self, seconds: Optional[float] = None) -> int:
        """Run what is due, within ``seconds`` (None: all of it): each stage whose time here
        (``estimate``) fits what is left; one that does not waits for a tick with more room
        (``deferred``). Returns the stages run."""
        done = 0
        began = time.perf_counter()
        while self.due:
            stage = self.next_stage()
            if seconds is not None:
                left = seconds - (time.perf_counter() - began)
                if self.estimate(stage) > left:
                    self.deferred += 1
                    break
            if stage == "grad" and not self.learning:
                self._grads = None
                break
            started = time.perf_counter()
            self._gradients() if stage == "grad" else self._update()
            self.times[stage].append(time.perf_counter() - started)
            done += 1
        return done

    def step(self) -> Dict[str, float]:
        """One whole step now (both stages): its losses."""
        if self._grads is None:
            if not (self.learning and (self.predictions or self.values)):
                return {}
            self._gradients()
        losses = dict(self._losses)
        if self._grads is not None:
            self._update()
        return losses

    def _masters(self, name: str) -> Dict[str, torch.Tensor]:
        group, local = self.groups[name], self._local[name]
        return {local[id(p)]: m for p, m in zip(group.params, group.master)}

    def losses(self, predictions: Optional[Tuple[torch.Tensor, torch.Tensor]],
               values: Optional[Tuple[torch.Tensor, torch.Tensor]],
               without: bool = False, night: bool = False) -> Dict[str, torch.Tensor]:
        """The two errors for rows (``(inputs, targets)`` each; None: not computed) with the
        day's weights, or with the delta taken away (``without``): the cerebellum's mean
        prediction error (``Cerebellum.surprise``: what ``Brain.moment`` reports as
        ``prediction_error``) and the critic's (smooth L1 of dopamine's error, as the night's
        ``policy_loss`` regresses it). A group whose parameters are its float32 weights runs as
        the moment runs it, through its own parameters (a layer of it computed on a card by
        ``brain/offload.py`` then ties its gradient home as the offload ties every gradient);
        otherwise, and without the delta, with the float32 weights in their place
        (``torch.func.functional_call``). ``night``: the cerebellum's error as the night's world
        model is trained on it instead (smooth L1 against the same target: ``LifespanTrainer``'s
        ``world`` term), for the night's check."""
        out: Dict[str, torch.Tensor] = {}
        for name, rows, call in (("cerebellum", predictions, self._predictor), ("critic", values, self._critic)):
            if rows is None or not len(rows[0]):
                continue
            inputs, targets = rows
            if without:
                weights = dict(zip(self._masters(name), self.groups[name].anchor))
            else:
                weights = None if self.direct(name) else self._masters(name)
            predicted = call(inputs) if weights is None else torch.func.functional_call(call, weights, (inputs,))
            if name == "cerebellum" and night:
                out[name] = F.smooth_l1_loss(predicted.float(), targets.float())
            elif name == "cerebellum":
                out[name] = self.model.cerebellum.surprise(predicted, targets).mean()
            else:
                out[name] = F.smooth_l1_loss(predicted.float().reshape(-1), targets.float().reshape(-1))
        return out

    def direct(self, name: str) -> bool:
        """Whether a group's float32 weights are its parameters themselves (float32, trainable):
        the day's forward then runs through the module as it is."""
        group = self.groups[name]
        return all(isinstance(p, nn.Parameter) and p.requires_grad and m.data_ptr() == p.data_ptr()
                   for p, m in zip(group.params, group.master))

    def _batch(self, rows) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not rows:
            return None
        inputs, targets = zip(*rows)
        return torch.stack(inputs), torch.stack(targets)

    def _gradients(self) -> None:
        """Stage one: the buffer's two errors with the groups' weights as they are now, their
        gradients, clipped per group (``clip``); a loss or gradient that is not finite takes no
        step (``reverted``)."""
        self.since = 0
        with torch.enable_grad():
            losses = self.losses(self._batch(list(self.predictions)), self._batch(list(self.values)))
            if not losses:
                return
            names = [n for n in GROUPS if n in losses]
            masters = [m for n in names
                       for m in (self.groups[n].params if self.direct(n) else self.groups[n].master)]
            total = sum(losses[n] for n in names)
            values = {n: float(losses[n].detach()) for n in names}
            if not math.isfinite(float(total.detach())):
                self._revert("the loss", values)
                return
            grads = torch.autograd.grad(total, masters, allow_unused=True)
        out: Dict[str, List[torch.Tensor]] = {}
        at = 0
        for name in names:
            count = len(self.groups[name].master)
            mine = [g if g is not None else torch.zeros_like(m)
                    for g, m in zip(grads[at:at + count], self.groups[name].master)]
            at += count
            norm = _norm(mine)
            if not math.isfinite(norm):
                self._revert(f"the {name}'s gradient", values)
                return
            if norm > self.settings.clip > 0:
                torch._foreach_mul_(mine, self.settings.clip / (norm + 1e-12))
            out[name] = mine
        self._grads, self._losses = out, values

    @torch.no_grad()
    def _update(self) -> None:
        """Stage two: the day's Adam step on each group's delta (fused: one pass), the delta
        projected back inside its bound (``limit`` of the night's weights' norm: ``bounded``), and
        the weights made again from them (``master = anchor + delta``; written to the model's
        parameters where those are not the float32 weights themselves). The gradients were
        finite (stage one), so the step is; should the delta not be all the same, the day's
        change is let go, the night's weights are back, and the day stops learning (``broken``)."""
        grads, self._grads = self._grads, None
        if not grads:
            return
        for name, grad in grads.items():
            group = self.groups[name]
            self._adopt(group)
            for delta, value in zip(group.delta, grad):
                delta.grad = value
            for options in group.optimizer.param_groups:      # its rate at its part's plasticity
                options["lr"] = self.settings.lr * self.plastic.get(name, 1.0)
            group.optimizer.step()
            for delta in group.delta:
                delta.grad = None
            norm = _norm(group.delta)
            if not math.isfinite(norm):
                torch._foreach_zero_(group.delta)
                group.optimizer.state.clear()
                self.broken = f"the {name}'s day change was not finite"
                self._revert(f"the {name}'s update", self._losses)
            elif self.settings.limit > 0 and norm > self.settings.limit * group.reference:
                torch._foreach_mul_(group.delta, self.settings.limit * group.reference / norm)
                self.bounded += 1
            for master, anchor, delta in zip(group.master, group.anchor, group.delta):
                torch.add(anchor, delta, out=master)
            self._commit(group)
            if self.broken:
                return
        self.steps += 1
        for name, value in self._losses.items():
            self._since_row[name].append(value)
        if self.record is not None and self.steps % max(self.settings.record_every, 1) == 0:
            self._write(self.summary("steps"))

    def _commit(self, group: _Group) -> None:
        """(No grad.) The day's float32 weights written to the model's parameters where they are
        copies (a bf16 brain); where they are the parameters themselves they were written in
        place. Either way each parameter's version has moved (an in-place write), so a copy of it
        on a card (``brain/offload.py``'s ``_stamp``) is made again before it is used."""
        for index, (param, master) in enumerate(zip(group.params, group.master)):
            if master.data_ptr() != param.data_ptr():
                param.copy_(master.to(param.dtype))
            group.written[index] = param._version

    def _revert(self, what: str, losses: Dict[str, float]) -> None:
        self.reverted += 1
        self._grads = None
        self.log(f"[day] {what} was not finite: no step taken ({self.reverted} today)")
        self._write({"event": "reverted", "what": what, "losses": {k: _round(v) for k, v in losses.items()},
                     "reverted": self.reverted, **({"broken": self.broken} if self.broken else {})})

    # ------------------------------------------------------------------ the record
    def summary(self, event: str = "steps") -> Dict[str, object]:
        """A ``day`` row's fields: the steps today, the mean losses since the last row, the
        delta's size per group, how often a step was reverted, bounded or deferred."""
        losses = {name: _round(sum(v) / len(v)) for name, v in self._since_row.items() if v}
        self._since_row = {name: [] for name in self._since_row}
        return {"event": event, "steps": self.steps, "moments": self.moments, "losses": losses,
                "delta": {k: _round(v) for k, v in self.size().items()}, "limit": self.settings.limit,
                "reverted": self.reverted, "bounded": self.bounded, "deferred": self.deferred,
                "held_out": {k: len(r.rows) for k, r in self.held.items()},
                "seconds": {k: _round(self.estimate(k)) for k in self.times},
                **({"frozen": sorted(self.reasons)} if self.reasons else {})}

    def _write(self, row: Dict[str, object]) -> None:
        if self.record is None:
            return
        try:
            self.record(row)
        except Exception as error:  # noqa: BLE001 — recording never stops the day
            self.log(f"[day] its row was not written: {type(error).__name__}: {error}")

    # ------------------------------------------------------------------ the night
    def held_out_errors(self) -> Dict[str, Dict[str, float]]:
        """Each group's error on the day's held-out moments with the delta and without it, and
        how many moments: ``{group: {"with", "without", "moments"}}`` (a group with none held out
        is absent). The cerebellum's is its prediction error (the moment's own); beside it,
        ``night_with`` and ``night_without``: the same predictions against the same targets (the
        moment as the EMA copy perceived it) scored as the night trains its world model."""
        out: Dict[str, Dict[str, float]] = {}
        device = self.groups["cerebellum"].master[0].device
        with torch.no_grad():
            for name in GROUPS:
                rows = self.held[name].stacked()
                if rows is None:
                    continue
                rows = tuple(t.to(device) for t in rows)
                kwargs = {"predictions": rows, "values": None} if name == "cerebellum" else \
                    {"predictions": None, "values": rows}
                with_it = self.losses(**kwargs)[name]
                without = self.losses(**kwargs, without=True)[name]
                out[name] = {"with": float(with_it), "without": float(without), "moments": int(rows[0].shape[0])}
                if name == "cerebellum":
                    out[name]["night_with"] = float(self.losses(**kwargs, night=True)[name])
                    out[name]["night_without"] = float(self.losses(**kwargs, without=True, night=True)[name])
        return out

    def night(self) -> Dict[str, object]:
        """At the start of a night: whether the day's delta helped, per group, on the day's
        held-out moments. A group's delta is kept (folded into the weights the night trains)
        where its error with it was lower than without it, on at least ``least`` moments (the
        cerebellum's both as the moment measures it and as the night's world model is trained on
        it, against the same target);
        otherwise dropped (the night's weights back). Then a new day begins (``begin_day``) on
        the weights as they are. Returns the decision with its numbers (a ``night`` row's
        ``report``: ``kept``, ``dropped``, ``errors``, ``delta``, ``steps``...), its ``summary`` in
        words, and ``kept`` (whether anything kept changed the brain)."""
        with torch.no_grad():                      # the night's weights as they are now
            for group in self.groups.values():
                self._adopt(group)
        errors = self.held_out_errors()
        size = self.size()
        kept, dropped, why = [], [], {}
        with torch.no_grad():
            for name, group in self.groups.items():
                self._adopt(group)
                numbers = errors.get(name)
                moved = size.get(name, 0.0) > 0.0
                if not moved:
                    why[name] = "no change by day"
                    continue
                if numbers is None or numbers["moments"] < self.settings.least:
                    why[name] = f"too few held-out moments ({0 if numbers is None else numbers['moments']})"
                elif not (math.isfinite(numbers["with"]) and numbers["with"] < numbers["without"]):
                    why[name] = "it did not lower the held-out error"
                elif "night_with" in numbers and not numbers["night_with"] < numbers["night_without"]:
                    why[name] = "it did not lower the night's own world loss on the held-out moments"
                else:
                    kept.append(name)
                    why[name] = "it lowered the held-out error"
                    self._fold(group)
                    continue
                torch._foreach_zero_(group.delta)
                for master, anchor in zip(group.master, group.anchor):
                    master.copy_(anchor)
                self._commit(group)
                dropped.append(name)
        steps, moments, reverted, bounded = self.steps, self.moments, self.reverted, self.bounded
        report = {"kept": kept, "dropped": dropped, "why": why,
                  "errors": {k: {kk: _round(vv) if isinstance(vv, float) else vv for kk, vv in v.items()}
                             for k, v in errors.items()},
                  "delta": {k: _round(v) for k, v in size.items()}, "limit": self.settings.limit,
                  "steps": steps, "moments": moments, "reverted": reverted, "bounded": bounded,
                  "mode": self.mode, **({"frozen": sorted(self.reasons)} if self.reasons else {})}
        words = []
        for name in self.groups:
            numbers = errors.get(name)
            said = (f"{numbers['with']:.4g} with it, {numbers['without']:.4g} without, on {numbers['moments']} "
                    f"held-out moments" if numbers else "no held-out moments")
            verdict = "kept" if name in kept else ("dropped" if name in dropped else "nothing to keep")
            words.append(f"{name} {verdict} ({why.get(name)}: {said}; delta {size.get(name, 0.0):.2%} of its weights)")
        summary = f"the day's learning ({steps} steps): " + "; ".join(words)
        judged = self._instincts_night()
        if judged is not None:
            report["instincts"] = judged["report"]
            if any(abs(float(d["change"])) > 1e-9 for d in judged["report"].values()):
                summary += "; " + judged["summary"]
        compass = self._compass_night()
        if compass is not None:
            report["compass"] = compass["report"]
            summary += "; " + compass["summary"]
        self.begin_day()
        return {"summary": summary, "report": report,
                "kept": bool(kept) or bool(judged and judged["kept"]) or bool(compass and compass["kept"])}

    def _compass_night(self) -> Optional[Dict[str, object]]:
        """The inner compass's day (``regions/compass.py``: its calibration, places and views, learned from
        the lived moments) kept or let go on its own held-out moments, with the day's learning's check;
        None for a brain without one."""
        from .regions.compass import compass_of

        region = compass_of(self.model)
        return None if region is None else region.night()

    def _instincts_night(self) -> Optional[Dict[str, object]]:
        """The brainstem's instincts' day (``regions/instincts.py``: their gains' changes, written by the
        lived moments) kept or let go on their own held-out moments, with the day's learning's check;
        None for a brain without them."""
        from .regions.instincts import instincts_of

        circuits = instincts_of(self.model)
        return None if circuits is None else circuits.night()

    def _fold(self, group: _Group) -> None:
        """(No grad.) The group's delta kept: part of the weights the night trains from now on.
        Until a checkpoint holds it, it is remembered (``folded``: with an earlier night's that no
        checkpoint holds either, on the weights that one was made on)."""
        before = self.folded.get(group.name)
        delta = [d.detach().cpu().clone() for d in group.delta]
        if before is not None:
            delta = [a + b for a, b in zip(before["delta"], delta)]
        self.folded[group.name] = {"delta": delta, "anchor": before["anchor"] if before else group.anchor_print,
                                   "live": fingerprint(group.params), "names": list(group.names)}

    def rest(self) -> None:
        """The night, once its check is done (``night``): held still (``freeze("night")``) and its
        tensors let go — the float32 copies and anchors, the deltas, Adam's moments, the buffers and
        the held-out moments — so the night's trainer has their memory (``hardware.life_plan``: by
        night it holds only what it folded, until a checkpoint holds that). ``morning`` binds them
        again on the night's weights."""
        self.freeze("night", "the night trains")
        self.groups = {}
        for reservoir in self.held.values():
            reservoir.rows, reservoir.seen = [], 0
        self._clear_buffer()

    def morning(self, saved: bool) -> None:
        """After the night: what was folded is in the checkpoint the night ``saved`` (else it stays
        remembered beside it), and a new day begins on the weights the living brain has now."""
        if saved:
            self.folded = {}
        self.thaw("night")
        self.begin_day()

    # ------------------------------------------------------------------ beside the checkpoint
    def state(self) -> Dict[str, object]:
        """What is kept beside the checkpoint: the delta per group by parameter name, the
        fingerprints of the weights it was made on (``anchor``) and of the weights with it
        (``live``), the bound's reference norms, the held-out moments, and its counts."""
        groups = {}
        for name, group in self.groups.items():
            groups[name] = {"names": list(group.names), "delta": [d.detach().cpu().clone() for d in group.delta],
                            "anchor": group.anchor_print, "live": fingerprint(group.params),
                            "reference": group.reference}
        return {"format": "day-learning", "version": VERSION, "groups": groups,
                "folded": {k: dict(v) for k, v in self.folded.items()},
                "held": {k: r.state() for k, r in self.held.items()},
                "counts": {"steps": self.steps, "moments": self.moments, "reverted": self.reverted,
                           "bounded": self.bounded, "deferred": self.deferred},
                "began": self.began, "settings": {k: v for k, v in asdict(self.settings).items()
                                                  if not isinstance(v, tuple)}}

    def save(self, path) -> Optional[Path]:
        """``state()`` written atomically to ``path`` (``sidecar(checkpoint)``); a day with no delta
        and nothing held out writes nothing and lets an old file go. Returns the path written."""
        path = Path(path)
        empty = (all(s == 0.0 for s in self.size().values()) and not any(r.rows for r in self.held.values())
                 and not self.folded)
        if empty:
            if path.exists():
                path.unlink()
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        torch.save(self.state(), temporary)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        temporary.replace(path)
        return path

    def restore(self, path) -> str:
        """What was kept beside the checkpoint at ``path`` back on these weights, through
        ``brain.checkpoint.load_payload`` (data only): first what an earlier night folded in that no
        checkpoint holds yet (``folded``), then today's delta. Per group, each is taken where the
        weights are still the ones it was made on (it is added), or already carry it (a Mind's
        policy file newer than the checkpoint holds the critic as it was: it is the day's as it
        stands); weights that are neither (a night saved since, another brain) let it go. Returns
        what happened, in words."""
        from .checkpoint import load_payload

        path = Path(path)
        if not path.exists():
            return "nothing kept"
        if self.mode == "off":
            path.unlink()
            return "day learning is off: the day's changes kept beside the checkpoint are let go"
        try:
            state = load_payload(path)
        except Exception as error:  # noqa: BLE001 — a file that does not load is let go, and said
            return f"not read ({type(error).__name__}: {error}); the day starts anew"
        if state.get("format") != "day-learning" or int(state.get("version") or 0) != VERSION:
            return "not a day's delta of this version; the day starts anew"
        said = []
        with torch.no_grad():
            for name, group in self.groups.items():
                words = self._restore_group(group, (state.get("folded") or {}).get(name),
                                            (state.get("groups") or {}).get(name))
                said.append(f"{name}: {words}")
        for key, reservoir in self.held.items():
            reservoir.load((state.get("held") or {}).get(key) or {})
        counts = state.get("counts") or {}
        self.steps = int(counts.get("steps") or 0)
        self.moments = int(counts.get("moments") or 0)
        self.reverted = int(counts.get("reverted") or 0)
        self.bounded = int(counts.get("bounded") or 0)
        self.began = float(state.get("began") or self.began)
        return "; ".join(said)

    def _restore_group(self, group: _Group, folded: Optional[Dict[str, object]],
                       today: Optional[Dict[str, object]]) -> str:
        """(No grad.) One group's folded delta, then its delta of today, back (``restore``)."""
        def fits(kept) -> bool:
            return bool(kept) and list(kept.get("names") or []) == group.names and \
                [tuple(d.shape) for d in kept["delta"]] == [tuple(m.shape) for m in group.master]

        def on_device(kept) -> List[torch.Tensor]:
            return [d.to(m.device, torch.float32) for d, m in zip(kept["delta"], group.master)]

        said, now, chained = [], fingerprint(group.params), False
        if fits(folded):
            if now == folded.get("live"):
                said.append("what an earlier night kept is in its weights")
                self.folded[group.name] = dict(folded)
            elif now == folded.get("anchor"):
                for master, value in zip(group.master, on_device(folded)):
                    master.add_(value)
                self._commit(group)
                self.folded[group.name] = dict(folded)
                chained = True
                said.append("what an earlier night kept, and no checkpoint holds, applied")
            else:
                said.append("what an earlier night kept is in its checkpoint now")
        if not fits(today):
            said.append("nothing of today" if not today else "today's was made for another brain, let go")
            return "; ".join(said)
        delta = on_device(today)
        if now == today.get("live"):
            how = "today's already in its weights"
        elif now == today.get("anchor") or chained:
            torch._foreach_copy_(group.anchor, [m.detach() for m in group.master])
            for master, anchor, value in zip(group.master, group.anchor, delta):
                torch.add(anchor, value, out=master)
            self._commit(group)
            how = "today's applied"
        else:
            said.append("today's let go: its weights changed since (a night saved)")
            return "; ".join(said)
        for target, value in zip(group.delta, delta):
            target.copy_(value)
        for master, anchor, value in zip(group.master, group.anchor, group.delta):
            torch.sub(master.detach(), value, out=anchor)
            torch.add(anchor, value, out=master)                # what the day left, exactly
        self._commit(group)
        group.anchor_print = str(today.get("anchor") or group.anchor_print)
        group.reference = float(today.get("reference") or group.reference)
        group.written = [p._version for p in group.params]
        said.append(f"{how} ({self.size()[group.name]:.2%} of its weights)")
        return "; ".join(said)


def _round(value: float, digits: int = 6) -> float:
    """``value`` to ``digits`` significant digits, for a row."""
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value == 0:
        return value
    return float(f"{value:.{digits}g}")


def mode_of(args) -> str:
    """The owner's ``--day-learning`` from parsed arguments (``on`` when it has none)."""
    mode = str(getattr(args, "day_learning", "on") or "on")
    return mode if mode in MODES else "on"
