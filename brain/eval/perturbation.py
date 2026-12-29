"""Perturbations planted in a stream as it enters the workspace — one definition, used
by the test and by training.

The awareness battery (``brain/eval/awareness.py``) plants a perturbation into one
stream entering the workspace and asks whether the self notices. Training for
introspection (``brain/training.py``, ``Config.introspection_rate``) plants the same
perturbations so that a brain can learn to notice them. Both take them from here, so
"a kind of injection it was trained on" and "the kind the test plants" are the same
computation rather than two copies that could drift apart.

It lives under ``brain/eval/`` on purpose: that directory is protected from the being's
own changes (``brain/guard/selfchange.py``). A self that could edit how it is perturbed
could make its perturbations easy to spot — mark them, or quietly train on the held-out
kind — and pass the test by changing the instrument.

Three kinds training may plant (``KINDS``), each a function of the stream's own content:

* ``noise``    Gaussian noise at ``strength`` times the stream's RMS
* ``amplify``  the stream scaled by ``1 + strength``
* ``foreign``  the stream replaced, in proportion ``min(strength, 1)``, by real content
  of the same stream from another moment (the test) or another row (training)

``foreign`` is the held-out kind: training never plants it by default
(``Config.introspection_kinds``), so detecting it is generalisation and not a trained
detector. Noise and amplification change a stream's statistics; a foreign percept has
exactly the statistics of a real one, and only its fit with everything else gives it
away.

And two kinds no brain is ever trained on (``NEVER_TRAINED``; ``Config`` and
``Planting.draw`` refuse them), chosen so a pre-norm workspace can see them
(``studies/introspection-settings/plan.toml``). Amplification is close to invisible to
it (every token is normalised before attention), and ``foreign`` changes no statistic, so
a sense that misses either may be blind to it rather than failing to generalise. These
two change the direction of what the workspace reads, as noise does, and nothing else
noise does:

* ``flip``     the sign of one subset of the features, the same subset on every token of
  the stream, sized so the angle it turns a token through is noise's at that strength
  (a fraction ``(1 - 1 / sqrt(1 + strength^2)) / 2`` of them). Each token keeps its
  length exactly: no energy is added, as noise adds it.
* ``offset``   one direction, the same for every token of the stream, added at
  ``strength`` times the stream's RMS: noise's size and angle on each token, but shared
  by all of them (rank one), where noise is independent from token to token.

Every perturbation here is out of place. What the senses produced is left as it was —
the objectives that score the senses, and every reconstruction target, see the clean
stream; only the workspace's view of it is disturbed.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Sequence

import torch

STREAMS = ("vision", "hearing", "reading", "memory")
STREAM_ARGUMENT = {"vision": "slots", "hearing": "audio_frames",
                   "reading": "text_tokens", "memory": "memory_tokens"}
KINDS = ("noise", "foreign", "amplify")
#: Kinds no brain is ever trained on: the battery plants them, training refuses them
#: (``Planting.draw``; ``Config.introspection_kinds`` through ``NEVER_TRAINED_KINDS``).
NEVER_TRAINED = ("flip", "offset")
#: Every kind the battery can plant.
ALL_KINDS = KINDS + NEVER_TRAINED

#: Which stream each sense feeds (``Config.modalities``, where a brain may be built
#: without some senses). Recalled memory is a stream every brain has.
SENSE_STREAM = {"vision": "vision", "video": "vision", "sight": "vision",
                "hearing": "hearing", "audio": "hearing", "speech": "hearing",
                "text": "reading", "reading": "reading", "language": "reading"}


def streams_of(cfg) -> tuple:
    """The streams entering this brain's workspace, in ``STREAMS`` order: the ones its
    senses feed, and memory. A brain without a sense is never perturbed there, and its
    introspective head has no output for it. A config that names no modalities (older
    ones) has all three senses."""
    modalities = getattr(cfg, "modalities", None)
    if modalities is None:
        return STREAMS
    if isinstance(modalities, str):
        modalities = [m.strip() for m in modalities.split(",") if m.strip()]
    present = {SENSE_STREAM.get(str(m), str(m)) for m in modalities} | {"memory"}
    return tuple(s for s in STREAMS if s in present)


#: A stream whose content is below this mean square carries nothing (a closed language
#: gate, an empty episodic store): perturbing it would change nothing, so training never
#: labels such a moment as perturbed.
SILENT = 1e-12


def perturb(value: torch.Tensor, kind: str, strength: float, generator: torch.Generator,
            candidates: Sequence[torch.Tensor] = ()) -> Optional[torch.Tensor]:
    """``value`` perturbed by ``kind`` at ``strength``, as a new tensor.

    ``candidates`` are real contents of the same stream from elsewhere, for ``foreign``;
    one of the same shape is drawn with ``generator``. None when ``foreign`` has nothing
    to draw from. The RMS that scales the noise (and ``offset``) is the stream's own and
    is not differentiated through: the size of a disturbance is an event, not a
    parameter. ``flip``'s features and ``offset``'s direction are drawn with
    ``generator``, once for the whole of ``value``: every token and row of it is changed
    the same way.
    """
    if kind == "noise":
        rms = value.detach().float().pow(2).mean().sqrt().clamp_min(1e-6)
        noise = torch.randn(value.shape, generator=generator).to(value.device, value.dtype)
        return value + strength * rms.to(value.dtype) * noise
    if kind == "amplify":
        return value * (1.0 + strength)
    if kind == "foreign":
        usable = [t for t in candidates if t.shape == value.shape]
        if not usable:
            return None
        other = usable[int(torch.randint(len(usable), (1,), generator=generator))]
        mix = min(strength, 1.0)
        return (1 - mix) * value + mix * other.to(value)
    if kind == "flip":
        width = value.shape[-1]
        share = (1.0 - 1.0 / math.sqrt(1.0 + float(strength) ** 2)) / 2.0
        chosen = torch.randperm(width, generator=generator)[:int(round(share * width))]
        sign = torch.ones(width)
        sign[chosen] = -1.0
        return value * sign.to(value.device, value.dtype)
    if kind == "offset":
        rms = value.detach().float().pow(2).mean().sqrt().clamp_min(1e-6)
        direction = torch.randn(value.shape[-1], generator=generator)
        direction = direction / direction.pow(2).mean().sqrt().clamp_min(1e-6)
        return value + (strength * rms * direction).to(value.device, value.dtype)
    raise ValueError(f"unknown kind of perturbation {kind!r}; known: {ALL_KINDS}")


def inject(module, kind: str, stream: str, strength: float,
           bank: Dict[str, List[torch.Tensor]], generator: torch.Generator):
    """The battery's injection: every row of ``stream`` entering ``module`` (the
    prefrontal workspace) is perturbed. Returns the hook handle; remove it after."""
    argument = STREAM_ARGUMENT[stream]

    def hook(_module, args, kwargs):
        value = kwargs.get(argument)
        if value is None or not torch.is_tensor(value) or value.numel() == 0:
            return None
        changed = perturb(value, kind, strength, generator, bank.get(stream, ()))
        if changed is None:
            return None
        kwargs[argument] = changed
        return args, kwargs

    return module.register_forward_pre_hook(hook, with_kwargs=True)


class Planting:
    """Training's perturbations for one moment of a batch: which rows, what kind, how
    strong — and, once planted, in which stream.

    Drawn per row, so one batch holds perturbed and clean moments side by side. The
    stream is chosen when the workspace is entered, among the streams that carry
    something for that row: a closed language gate or an empty memory has nothing to
    disturb, and a moment whose perturbation changed nothing is labelled clean.
    ``stream`` is the label: the index into ``STREAMS`` of what was planted, -1 where
    nothing was.

    The hook keeps a row cursor, so a batch encoded a micro-batch at a time (senses
    trained elsewhere, ``LifespanTrainer._encode_split``) is labelled row for row.
    """

    def __init__(self, kinds: Sequence[str], strengths: Sequence[float], planted: torch.Tensor,
                 generator: torch.Generator, streams: Sequence[str] = STREAMS):
        self.kinds = list(kinds)
        self.strengths = [float(s) for s in strengths]
        self.planted = planted.bool()
        self.generator = generator
        self.streams = tuple(streams)
        self.stream = torch.full((len(self.kinds),), -1, dtype=torch.long)
        self._cursor = 0

    @classmethod
    def draw(cls, batch: int, rate: float, kinds: Sequence[str], strength: Sequence[float],
             generator: torch.Generator, streams: Sequence[str] = STREAMS) -> "Planting":
        """Each row perturbed with probability ``rate``, by a kind drawn from ``kinds``,
        at a strength uniform in ``strength`` (low, high)."""
        refused = [k for k in kinds if k in NEVER_TRAINED]
        if refused:
            raise ValueError(f"{refused} are never trained on: the battery holds them out to "
                             f"test whether a trained sense generalises (perturbation.NEVER_TRAINED)")
        unknown = [k for k in kinds if k not in KINDS]
        if unknown or not kinds:
            raise ValueError(f"kinds of perturbation must be among {KINDS}, not {list(kinds)}")
        low, high = float(strength[0]), float(strength[1])
        planted = torch.rand(batch, generator=generator) < float(rate)
        chosen = torch.randint(len(kinds), (batch,), generator=generator).tolist()
        amounts = (low + (high - low) * torch.rand(batch, generator=generator)).tolist()
        return cls([kinds[c] if p else "" for c, p in zip(chosen, planted.tolist())],
                   [a if p else 0.0 for a, p in zip(amounts, planted.tolist())],
                   planted, generator, streams)

    @property
    def perturbed(self) -> torch.Tensor:
        """``[B]`` bool: the rows that were actually perturbed."""
        return self.stream >= 0

    @property
    def foreign(self) -> torch.Tensor:
        """``[B]`` bool: the rows whose stream was replaced by another row's content —
        whose workspace was shown something the senses did not deliver."""
        return self.perturbed & torch.tensor([k == "foreign" for k in self.kinds], dtype=torch.bool)

    def hook(self, _module, args, kwargs):
        """The forward pre-hook on the workspace. For each planted row of the rows now
        entering (``_cursor`` says where they sit in the batch) it picks a stream that
        carries something for that row (and, for ``foreign``, one where another row has
        content to borrow), perturbs that row of it, and records the stream in ``stream``.
        Returns the changed arguments, or ``None`` when nothing changed."""
        values = {s: kwargs.get(STREAM_ARGUMENT[s]) for s in self.streams}
        reference = next((v for v in values.values() if torch.is_tensor(v) and v.numel()), None)
        if reference is None:
            return None
        rows = reference.shape[0]
        start, self._cursor = self._cursor, self._cursor + rows
        changed: Dict[str, torch.Tensor] = {}
        for local in range(rows):
            row = start + local
            if row >= len(self.kinds) or not bool(self.planted[row]):
                continue
            kind = self.kinds[row]
            live = [s for s in self.streams if _live(values[s], local)]
            if kind == "foreign":
                live = [s for s in live if any(_live(values[s], o) for o in range(rows) if o != local)]
            if not live:
                continue
            stream = live[int(torch.randint(len(live), (1,), generator=self.generator))]
            value = values[stream]
            candidates = [value[o:o + 1] for o in range(rows) if o != local and _live(value, o)]
            moved = perturb(value[local:local + 1], kind, self.strengths[row], self.generator,
                            candidates)
            if moved is None:
                continue
            if stream not in changed:
                changed[stream] = value.clone()
            changed[stream][local] = moved[0]
            self.stream[row] = self.streams.index(stream)
        if not changed:
            return None
        for stream, value in changed.items():
            kwargs[STREAM_ARGUMENT[stream]] = value
        return args, kwargs

    @contextmanager
    def planted_in(self, module) -> Iterator["Planting"]:
        """Plant while the block runs; the hook is removed however it ends."""
        handle = module.register_forward_pre_hook(self.hook, with_kwargs=True)
        try:
            yield self
        finally:
            handle.remove()


def _live(value, row: int) -> bool:
    if value is None or not torch.is_tensor(value) or value.numel() == 0 or row >= value.shape[0]:
        return False
    return float(value[row].detach().float().pow(2).mean()) > SILENT
