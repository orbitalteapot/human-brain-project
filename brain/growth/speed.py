"""How fast a brain thinks and learns on a machine: measured where it can be, estimated where not.

What ``./hbp fit`` shows beside each brain size, and what ``./hbp fit --measure`` times on
the machine it runs on. Two figures, each for one **compute path** (``brain/compute.py``):

* **a moment** (``time_moment``): one tick of its day, as ``live_in_world.py`` thinks it:
  the whole brain's forward pass over what it perceives (the senses' cortex above the
  frozen features the feature host sends, the workspace, memory, the self), its reading of
  what was heard and its own attempt at those words (speech over ``text_tokens`` tokens and
  the language head), and the motor cortex's choice. A tick is ``world.api.TICK_SECONDS``
  (0.2 s) of world time, and each one perceives a 2 s window (``window_seconds``): real
  time needs a moment in 0.2 s; slower, the world waits for it (lockstep, ``compute.py``).
  When it speaks, 24 tokens of speech come on top (``time_speech``).
* **a night step** (``time_night``): one media step of ``LifespanTrainer`` (the night
  relives its day as media windows: forward, backward through every objective, the
  optimizer's update), per window of 2 s, and so how many windows a night of the life's
  window trains.
* **a day step** (``time_day_step``, ``day_cost``): the day learning's step
  (``brain/day_learning.py``): the cerebellum's predictor and the striatum's critic learning
  from the newest moments' errors, every ``every`` moments, in two stages (the gradients, the
  update) that each fit in the time a tick has to spare. Its cost a moment is the step over
  ``every``; the longest a tick takes is ``tick_allowance``: a tick of the world, or the
  moment and one stage where that is longer. The world in lockstep never waits longer.

**Measured on the machine itself** (``measure``): the real brain at its real size, built
with random weights (nothing of a life is read or written: safe before a life has ever
started), on each path asked for. **Extrapolated** where the machine cannot hold it
(``layer_costs``): the brain at its real width with fewer layers and a smaller
vocabulary, timed, and each layer's and the vocabulary's cost taken from the differences;
the night from the ratio of a night step to a moment measured at a width that fits
(``night_ratio``). **Estimated** for other machines (``estimate``): from a measured
reference CPU (``REFERENCE``, how it was measured said there), scaled by cores, clock and
vector width; a card from its published fp32 throughput and PCIe 3.0 x16. Each figure says
which of the three it is.

**The advisor** (``advisor_speed``, docs/advisor.md): the large open model the being may consult,
under llama.cpp on the CPU. Tokens a second it reads a question and writes an answer at, from
its active parameters and llama.cpp's own kernels timed here held to AVX (``ADVISOR_KERNELS``),
bound by the memory a CPU of its generation reads (``ADVISOR_BANDWIDTH``); ``advisor_measured``
reads llama-bench's answer where ``./hbp fit --measure`` timed the real model.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
import time
from typing import Callable, Dict, List, Optional, Tuple

#: A tick of the world, in seconds of world time (``world.api.TICK_SECONDS``): what a moment
#: has in real time.
TICK_SECONDS = 0.2
#: The window each moment perceives, in seconds (``Config.window_seconds``).
WINDOW_SECONDS = 2.0
#: The night's hours (01:00-05:00 in the house's time, the life's ``--window``).
NIGHT_HOURS = 4.0
#: A night step's rows and windows on a machine that trains alone (one row of
#: ``sequence_length`` windows: the smallest step that keeps the media step's shape).
NIGHT_ROWS = 1

# ------------------------------------------------------------------ the reference CPU
#: What this repository's machine measured (``scripts/measure_speed.py`` wrote these):
#: Intel Xeon (Sapphire Rapids class, KVM, 4 vCPUs at a nominal 2.3 GHz), PyTorch 2.16 in
#: fp32 with its kernels held to AVX2 (``ATEN_CPU_CAPABILITY=avx2``,
#: ``ONEDNN_MAX_CPU_ISA=AVX2``) to stand for an older Xeon, 4 threads. Seconds per moment
#: and per night window (2 s) of each preset, extrapolated from reduced depth as the module
#: docstring says; ``units``: the share of a moment's time spent in the layers the offload
#: path moves to a card; ``unit_gflop``: those layers' arithmetic per moment, counted.
REFERENCE: Dict[str, object] = {
    "cpu": "Intel Xeon (Sapphire Rapids class, KVM, 4 vCPUs), held to AVX2: 106 GFLOP/s a core in fp32 matrix "
           "products (436 on 4 threads), as an AVX2 core with FMA at 3.3 GHz",
    "cores": 4, "ghz": 3.3, "flops_per_cycle": 32,
    # Measured 2026-12-26 (layer_costs, fp32, 4 threads; the night from night_ratio), before the
    # self had a cortex of its own: spark-donor 5.70 s (units 5.19, 1617 GFLOP, 3.04e9, 4.08e9
    # trainable), small-donor 3.38 s (3.28, 621, 1.09e9, 1.32e9). The self cortex is added here
    # COUNTED, not measured (docs/brain-anatomy.md): its layers' arithmetic (2 x parameters x
    # its 28 tokens: 13.95 GFLOP for small-donor's 12 layers, 51.27 for spark-donor's 16) at the
    # rate the units were measured at, and its 0.249e9 / 0.916e9 parameters among the units.
    # This machine was shared with other work when the brain grew it (a load of ~7 on 4
    # cores), and 12 layers then took 0.40 s here (0.032 s a layer, the best of 15): an upper
    # bound, about twice the counted figure, short sequences being bound by reading weights.
    # The small regions around it and the self-loop's heads add a few millionths of that.
    "presets": {
        "spark-donor": {"moment": 5.86, "units": 5.35, "unit_gflop": 1668.3, "unit_params": 3.96e9,
                        "trainable": 5.06e9},
        "small-donor": {"moment": 3.45, "units": 3.35, "unit_gflop": 635.0, "unit_params": 1.34e9,
                        "trainable": 1.58e9},
    },
    #: A night window's seconds over a moment's: a media step's forward, backward and update
    #: per window against the day's forward, measured at width 512 (4.2 for spark-donor's
    #: shape, 7.3 for small-donor's; 6.4 on one thread): their mean.
    "night_ratio": 5.7,
    #: How a moment's time grows with the brain between the two measured: seconds ~ trainable
    #: parameters to this power (the smaller brain is less efficient per FLOP on a CPU).
    "size_power": 0.46,
    #: The day learning's step (``time_day_step``), measured 2026-12-26 on ``small-donor``'s two
    #: day groups (19.8M parameters: the cerebellum's predictor 19.3M, the critic 0.5M) over a
    #: buffer of 32 moments: its stages' seconds. Measured with 2 threads (4 were slower: the
    #: machine was shared with other work, a load of ~2.5 on 4 cores; 1 thread: 0.063 s and
    #: 0.053 s), and taken as the reference's. Both stages read every weight a few times and do
    #: little arithmetic on each: their time grows with the groups' parameters.
    "day": {"params": 19.79e6, "rows": 32, "every": 8, "grad": 0.0324, "update": 0.0293},
}
#: Beyond the reference's 4 threads, a CPU's extra cores are counted at this efficiency
#: (measured: 1 to 4 threads gave 3.0x on a moment at width 512; a wider brain does better).
THREAD_EFFICIENCY = 0.8

#: Cards' published fp32 throughput, TFLOPS (NVIDIA's specifications, as recalled where this was
#: written), for the estimates: the old cards the offload was planned for, and the new ones a PC
#: may hold the brain's heaviest layers on too (the offload path beside the card path: fit.py).
CARD_TFLOPS = {(6, 1): {"GeForce GTX 1080 Ti": 11.3, "GeForce GTX 1080": 8.9, "GeForce GTX 1070": 6.5,
                        "Tesla P40": 11.8},
               (6, 0): {"Tesla P100": 9.3},
               (7, 5): {"GeForce RTX 2060": 6.5},
               (8, 6): {"GeForce RTX 3090": 35.6},
               (8, 9): {"GeForce RTX 4090": 82.6, "L40S": 91.6, "RTX 6000 Ada": 91.1},
               (8, 0): {"A100": 19.5},
               (9, 0): {"H100": 67.0, "H200": 67.0},
               (10, 0): {"B200": 80.0},
               (12, 0): {"GeForce RTX 5090": 104.8, "GeForce RTX 5080": 56.3}}
#: Share of a card's published fp32 throughput large matrix products reach (an estimate).
CARD_EFFICIENCY = 0.6
#: PCIe 3.0 x16 as a card's copies reach it, bytes a second (an estimate).
PCIE_BYTES = 12e9
#: PCIe x16 by generation as copies reach it, bytes a second (estimates: about three quarters of
#: the published rate). A link runs at the older of the card's and the board's generations
#: (``pcie_bytes``).
PCIE_BY_GENERATION = {3: 12e9, 4: 24e9, 5: 48e9}


@dataclasses.dataclass
class Speed:
    """One path's speed for one brain: seconds a moment takes and a night window takes,
    windows a night trains, and how each was had (``measured``, ``extrapolated``,
    ``estimated``) with a word on how."""

    path: str
    moment: float
    night_window: float
    how: str
    note: str = ""
    #: What ``tune`` found here: the night's rows and the infancy's beings that learn the most a
    #: second (``tune_night``, ``tune_infancy``); None where not tuned.
    tuning: Optional[Dict[str, object]] = None
    #: The day learning's step (``day_cost``, ``time_day_step``): its longer stage's seconds, the
    #: whole step's, and the moments between steps; 0 where it is not counted.
    day_stage: float = 0.0
    day_step: float = 0.0
    day_every: int = 0
    #: The senses' frozen encoders where they run (``senses_cost``), {} where not counted; and the
    #: brain's own moment and night window before they were (``with_senses``).
    senses: Dict[str, object] = dataclasses.field(default_factory=dict)
    brain_moment: float = 0.0
    brain_night: float = 0.0

    @property
    def real_time(self) -> bool:
        """Whether it thinks a moment within a tick of world time (0.2 s)."""
        return self.moment <= TICK_SECONDS

    @property
    def day_per_moment(self) -> float:
        """Seconds the day learning adds to a moment, on average (its step over ``day_every``)."""
        return self.day_step / self.day_every if self.day_every else 0.0

    @property
    def tick(self) -> float:
        """The longest a tick takes with the day learning's stage in it (``tick_allowance``): what
        the world in lockstep waits for one tick at most."""
        return tick_allowance(self.moment, self.day_stage)

    @property
    def slowdown(self) -> float:
        """How many times slower than real time the world goes under lockstep (1: real time)."""
        return max(self.moment / TICK_SECONDS, 1.0)

    def night_windows(self, hours: float = NIGHT_HOURS) -> int:
        """Windows (2 s of its day each) a night of ``hours`` trains at this speed."""
        return int(hours * 3600 / self.night_window) if self.night_window > 0 else 0

    def as_dict(self) -> Dict[str, object]:
        """JSON-ready, with the derived figures."""
        out = dataclasses.asdict(self)
        out.update(real_time=self.real_time, slowdown=round(self.slowdown, 1),
                   night_windows=self.night_windows(),
                   day_seconds_relived=self.night_windows() * WINDOW_SECONDS,
                   day_per_moment=round(self.day_per_moment, 4), tick=round(self.tick, 3))
        return out


def tick_allowance(moment: float, stage: float) -> float:
    """The longest a tick may take with the day learning in it: a tick of the world
    (``TICK_SECONDS``), or the ``moment`` and one ``stage`` of a day step where that is longer.
    A stage that fits in what a tick has to spare costs the world nothing; one that does not
    waits for a tick with room (``DayLearner.work``), so a tick never takes longer than this."""
    return max(TICK_SECONDS, float(moment) + float(stage))


def day_parameters(cfg) -> float:
    """The day learning's parameters for ``cfg``'s brain (``Brain.day_learning_groups``),
    counted from its shape without building it: the cerebellum's forward-model blocks and
    world-model head, and the basal ganglia's value head."""
    memory, dim = int(cfg.memory_dim), int(cfg.model_dim)
    hidden = memory * max(int(getattr(cfg, "cerebellum_expansion", 4)), 1)
    blocks = int(getattr(cfg, "cerebellum_layers", 0)) * (2 * memory + memory * hidden + hidden + hidden * memory
                                                          + memory)
    head = memory * memory + memory + memory * dim + dim
    critic = memory * (memory // 4) + memory // 4 + memory // 4 + 1
    return float(blocks + head + critic)


def _shaped(preset: Optional[str], cfg):
    """``cfg`` where it has the brain's dimensions, else ``preset``'s own config (a caller that knows
    only the donor, as the console's demo: its day step counted for the preset), else None."""
    if cfg is not None and hasattr(cfg, "memory_dim") and hasattr(cfg, "model_dim"):
        return cfg
    from ..config import PRESETS, Config, apply_preset

    return apply_preset(Config(), preset) if preset in PRESETS else None


def day_cost(cfg, factor: float = 1.0, reference: Optional[dict] = None) -> Dict[str, float]:
    """The day learning's step for ``cfg``'s brain on a CPU ``factor`` times the reference's
    (``cpu_factor``; a card's: its moment's ratio to the reference's): the reference's stages
    (``REFERENCE["day"]``) scaled by the day groups' parameters (``day_parameters``) and divided
    by ``factor``. ``{"grad", "update", "stage", "step", "every", "per_moment", "params"}``,
    seconds. An estimate."""
    ref = reference or REFERENCE["day"]
    size = day_parameters(cfg) / float(ref["params"])
    grad = float(ref["grad"]) * size / max(float(factor), 1e-9)
    update = float(ref["update"]) * size / max(float(factor), 1e-9)
    every = int(ref["every"])
    return {"grad": grad, "update": update, "stage": max(grad, update), "step": grad + update, "every": every,
            "per_moment": (grad + update) / every, "params": day_parameters(cfg)}


def with_day(speed: Optional[Speed], cost: Optional[Dict[str, float]]) -> Optional[Speed]:
    """``speed`` with the day learning's step counted (``day_cost``)."""
    if speed is None or not cost:
        return speed
    speed.day_stage, speed.day_step, speed.day_every = cost["stage"], cost["step"], int(cost["every"])
    return speed


# ------------------------------------------------------------------ inputs
class StandInTokenizer:
    """A tokenizer of the brain's vocabulary size that encodes text's bytes into it: what a
    measurement needs where the real one is not here (nothing it encodes is read)."""

    def __init__(self, vocab_size: int, max_tokens: int, pad_id: int = 0):
        self.vocab_size = self.VOCAB_SIZE = int(vocab_size)
        self.pad_id = self.PAD = int(pad_id)
        self.max_tokens = int(max_tokens)

    def encode(self, text: str, max_tokens: Optional[int] = None):
        """``text``'s bytes as token ids (never the pad), padded to ``max_tokens``."""
        import torch

        limit = self.max_tokens if max_tokens is None else int(max_tokens)
        ids = [1 + (b * 7919) % (self.vocab_size - 1) for b in (text or "").encode("utf-8")][:limit]
        return torch.tensor(ids + [self.pad_id] * (limit - len(ids)), dtype=torch.long)

    def decode(self, ids) -> str:
        """Nothing readable: a measurement never reads what it said."""
        return ""


def moment_inputs(cfg, model, heard: str = "hello there, how are you today?"):
    """``Brain.encode``'s arguments for one moment of one being in the fake house, as the life
    gives them (``brain/embodiment/life.py`` ``encode_inputs``), with the borrowed senses'
    features made up at their real shapes (the feature host's work is not this machine's).
    Returns ``(inputs, tokens)``."""
    import torch

    from ..embodiment.fake_world import FakeWorld
    from ..embodiment.life import Being, encode_inputs
    from ..regions.sources import synthetic_features, window
    from ..selfhood import InteroceptiveState

    tokenizer = StandInTokenizer(model.language_production.vocab_size, cfg.text_tokens,
                                 model.language_production.pad_id)
    world = FakeWorld(seed=0, render="vision" in cfg.modalities)
    being = Being("measured", world)
    being.join()
    moment = being.perceive(cfg)
    moment.heard_text = heard
    device = next(model.parameters()).device
    memory = model.initial_memory(1, device).to(cfg.torch_dtype)
    inputs, _, tokens = encode_inputs(
        cfg, device, tokenizer, [moment], [being], memory=memory, narrative=None,
        drives=torch.zeros(1, cfg.drive_dim), telemetry=torch.zeros(1, cfg.telemetry_dim),
        age=torch.full((1, 1), 0.5), interoception=InteroceptiveState().to_tensor(1, device, cfg.torch_dtype))
    if getattr(cfg, "senses", "grown") == "pretrained":
        made = synthetic_features(cfg, 1, 1, torch.Generator().manual_seed(0))
        inputs["features"] = {k: {n: t.to(device, cfg.torch_dtype) for n, t in v.items()}
                              for k, v in (window(made, 0) or {}).items()}
    return inputs, tokens


def think(model, inputs, tokens) -> None:
    """One moment's thought as the life thinks it: the whole moment (``Brain.moment``, through
    ``brain/embodiment/life.py``'s ``live_moment``: every region, the self cortex and the
    self-loop included, and speech's attempt at the words heard), and the motor cortex's choice
    (``decide``)."""
    import torch

    from ..embodiment.life import live_moment

    with torch.no_grad(), model.self_system.kept():
        outputs = live_moment(model, inputs)
        if getattr(model, "motor_cortex", None) is not None:
            model.motor_cortex.act(outputs, greedy=True)


def _best(run: Callable[[], None], repeats: int) -> float:
    """The shortest wall time of ``repeats`` runs of ``run`` after one untimed, in seconds."""
    run()
    times = []
    for _ in range(max(int(repeats), 1)):
        began = time.perf_counter()
        run()
        times.append(time.perf_counter() - began)
    return min(times)


class UnitClock:
    """Wall time spent inside the offload's units (``brain.offload.units_of``) during a run,
    and the tokens they read: what the offload path moves to a card."""

    def __init__(self, model):
        from ..offload import units_of

        self.seconds = 0.0
        self.gflop = 0.0
        self._began: Dict[int, float] = {}
        self._handles = []
        for unit in units_of(model):
            self._handles.append(unit.register_forward_pre_hook(self._enter))
            self._handles.append(unit.register_forward_hook(self._leave))

    def _enter(self, module, args):
        """A unit begins: its clock starts."""
        self._began[id(module)] = time.perf_counter()

    def _leave(self, module, args, output):
        """A unit ends: its time and its arithmetic (2 x parameters x tokens) counted."""
        self.seconds += time.perf_counter() - self._began.pop(id(module), time.perf_counter())
        tokens = next((a.shape[0] * a.shape[1] for a in args if hasattr(a, "shape") and len(a.shape) == 3), 0)
        weights = sum(p.numel() for p in module.parameters())
        self.gflop += 2.0 * weights * tokens / 1e9

    def close(self) -> None:
        """Take the hooks away."""
        for handle in self._handles:
            handle.remove()


def time_moment(model, cfg, repeats: int = 3) -> Dict[str, float]:
    """Seconds one moment takes (``think``) and the seconds of it inside the offload's units,
    from the fastest of ``repeats`` runs after one untimed; the units' GFLOP per moment."""
    inputs, tokens = moment_inputs(cfg, model)
    model.eval()
    think(model, inputs, tokens)
    runs = []
    for _ in range(max(int(repeats), 1)):
        clock = UnitClock(model)
        began = time.perf_counter()
        try:
            think(model, inputs, tokens)
        finally:
            clock.close()
        total = time.perf_counter() - began
        runs.append({"moment": total, "units": min(clock.seconds, total), "unit_gflop": clock.gflop})
    return min(runs, key=lambda r: r["moment"])


def time_speech(model, cfg, tokens: int = 24) -> float:
    """Seconds ``tokens`` of speech take (``Brain.speak``, cached generation), once."""
    import torch

    device = next(model.parameters()).device
    state = torch.zeros(1, cfg.model_dim, device=device, dtype=cfg.torch_dtype)
    began = time.perf_counter()
    with torch.no_grad():
        model.speak(state, max_len=tokens, greedy=True)
    return time.perf_counter() - began


def day_parts(cfg):
    """Only what the day learning steps (``Brain.day_learning_groups``): ``cfg``'s cerebellum and
    basal ganglia at their real size, for timing a day step without the brain around them (its
    stages touch nothing else)."""
    import torch.nn as nn

    from ..regions import BasalGanglia, Cerebellum

    class Parts(nn.Module):
        """The cerebellum and the basal ganglia, with the brain's day groups."""

        def __init__(self):
            super().__init__()
            self.cerebellum = Cerebellum(cfg)
            self.basal_ganglia = BasalGanglia(cfg)

        def day_learning_groups(self):
            """As ``Brain.day_learning_groups``."""
            return {"cerebellum": self.cerebellum.predictor_parameters(),
                    "critic": self.basal_ganglia.critic_parameters()}

    return Parts()


def time_day_step(cfg, repeats: int = 3, model=None) -> Dict[str, float]:
    """Seconds the day learning's two stages take here (``DayLearner``'s gradients and update) on
    ``cfg``'s day groups (``model``'s, else built alone: ``day_parts``) over a full buffer of moments
    with random contents, the fastest of ``repeats`` after one untimed; as ``day_cost`` gives them."""
    import torch

    from ..day_learning import DayLearner, DaySettings

    settings = DaySettings()
    parts = model if model is not None else day_parts(cfg)
    day = DayLearner(parts, settings, log=lambda line: None)
    generator = torch.Generator().manual_seed(0)
    device = next(iter(day.groups["cerebellum"].master)).device
    for _ in range(settings.buffer):
        # What the cerebellum read: the memory and the trace of the place.
        day.predictions.append((torch.randn(cfg.memory_dim + cfg.model_dim, generator=generator).to(device),
                                torch.randn(cfg.model_dim, generator=generator).to(device)))
        day.values.append((torch.randn(cfg.memory_dim, generator=generator).to(device),
                           torch.randn((), generator=generator).to(device)))
    grads, updates = [], []
    for index in range(max(int(repeats), 1) + 1):
        began = time.perf_counter()
        day._gradients()
        middle = time.perf_counter()
        day._update()
        if index:
            grads.append(middle - began)
            updates.append(time.perf_counter() - middle)
    if model is not None:                         # the brain's own weights: back as they were
        day.night()
    grad, update = min(grads), min(updates)
    return {"grad": grad, "update": update, "stage": max(grad, update), "step": grad + update,
            "every": settings.every, "per_moment": (grad + update) / settings.every,
            "params": float(sum(p.numel() for g in day.groups.values() for p in g.params))}


def _night_trainer(cfg, device, offload=None):
    """A mature trainer of ``cfg``'s brain with random weights (every curriculum gate open: the
    heaviest step), its borrowed senses' features taken from the batch; ``offload`` installs the
    offload path on its model (what it returns, ``_let_go`` detaches when the measurement ends).
    Returns ``(trainer, installed)``."""
    import torch

    from ..brain import Brain
    from ..curriculum import Curriculum
    from ..training import LifespanTrainer

    torch.manual_seed(0)
    curriculum = Curriculum(cfg)
    curriculum.experience_seconds = cfg.target_experience_seconds
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device(device), total_steps=10, curriculum=curriculum)
    trainer.halve_when_full = False          # what does not fit is said, never trained in halves
    installed = _install(offload, trainer)
    if getattr(cfg, "senses", "grown") == "pretrained":
        trainer.sense_features = _Given()
    return trainer, installed


def _install(offload, trainer):
    """``offload`` (a function given the trainer's model) installed, and where it returns an
    ``Offload``, the trainer attached to it as the life attaches its night's (``attach_trainer``:
    its slow copy too, and its growth followed): what is timed is the life's night. Returns
    what it returned."""
    installed = offload(trainer.model) if offload is not None else None
    if hasattr(installed, "attach_trainer"):
        installed.attach_trainer(trainer)
    return installed


def _for_rows(installed, rows: int) -> None:
    """The offload a measurement installed placed again for steps of ``rows`` rows, as the life
    places it for its night (``Offload.retarget``: the card that trains the language head keeps
    room for its training at those rows), so what is timed, and whether it fits, is the life's."""
    if hasattr(installed, "retarget"):
        installed.retarget(list(installed.devices), list(installed.models), rows=rows)


def _let_go(installed) -> None:
    """The offload a measurement installed (``brain.offload.Offload``), detached: its copies leave
    the card, and the card's cache is emptied, before the next measurement measures the room it
    has. Left attached, its units would keep it alive (their forward is its method) and the next
    would stream what this one kept resident: another placement than the life's."""
    detach = getattr(installed, "detach", None)
    if callable(detach):
        detach()


def night_batch(cfg, vocab: int, rows: int, windows: int):
    """A media batch of ``rows`` rows of ``windows`` windows, shaped as the night relives the day,
    with made-up content (the features of borrowed senses at their real shapes)."""
    import torch

    from ..regions.sources import synthetic_features

    generator = torch.Generator().manual_seed(0)
    batch = {"text": torch.randint(1, vocab, (rows, windows, cfg.text_tokens), generator=generator),
             "sensors": torch.zeros(rows, windows, cfg.sensor_dim),
             "audio_present": torch.full((rows, windows), "hearing" in cfg.modalities, dtype=torch.bool),
             "text_present": torch.ones(rows, windows, dtype=torch.bool),
             "experience_seconds": torch.tensor(float(rows * windows * cfg.window_seconds))}
    if "vision" in cfg.modalities:
        batch["video"] = torch.zeros(rows, windows, 0)
    if "hearing" in cfg.modalities:
        batch["audio"] = torch.randn(rows, windows, cfg.audio_samples, generator=generator) * 0.1
    if getattr(cfg, "senses", "grown") == "pretrained":
        batch["features"] = synthetic_features(cfg, rows, windows, generator)
    return batch


def time_night(cfg, device="cpu", windows: int = 2, steps: int = 2, offload=None, rows: int = NIGHT_ROWS) -> float:
    """Seconds one night window (2 s of its day) takes to train: a media step of ``rows`` rows
    of ``windows`` windows, forward, backward and the optimizer's update, the best of ``steps``
    after one untimed, divided by its windows. ``offload``: a function given the trainer's model,
    installing the offload path on it."""
    cfg = dataclasses.replace(cfg, sequence_length=int(windows), teacher="")
    trainer, installed = _night_trainer(cfg, device, offload)
    try:
        _for_rows(installed, rows)
        batch = night_batch(cfg, trainer.model.language_production.vocab_size, rows, windows)
        best = _best(lambda: trainer.media_step(batch), steps)
    finally:
        _let_go(installed)
    return best / (rows * windows)


#: The rows a night step and the beings an infancy step are tried at (``tune``).
TUNE_CHOICES = (1, 2, 4, 8)


def _too_big(error: BaseException) -> bool:
    """Whether ``error`` is memory running out (a card's or the machine's): the size tried is too big."""
    text = str(error).lower()
    return "out of memory" in text or "can't allocate memory" in text or "not enough memory" in text


def tune_night(cfg, device="cpu", windows: int = 2, offload=None, choices=TUNE_CHOICES,
               log: Callable[[str], None] = print) -> Dict[str, object]:
    """The night step's rows that train the most windows a second here, within memory: one
    trainer, a media step at each of ``choices`` rows (``windows`` windows a row) timed after one
    untimed; a size that runs out of memory ends the trial. ``{"rows", "windows_per_hour", "tried":
    {rows: windows a second}}``."""
    cfg = dataclasses.replace(cfg, sequence_length=int(windows), teacher="")
    trainer, installed = _night_trainer(cfg, device, offload)
    vocab = trainer.model.language_production.vocab_size
    tried: Dict[int, float] = {}
    try:
        for rows in choices:
            _for_rows(installed, rows)              # the margin its head's training needs at these rows
            batch = night_batch(cfg, vocab, rows, windows)
            try:
                seconds = _best(lambda batch=batch: trainer.media_step(batch), 1)
            except (RuntimeError, MemoryError) as error:
                if not _too_big(error):
                    raise
                log(f"  night: {rows} rows do not fit here")
                break
            tried[rows] = rows * windows / seconds
            log(f"  night: {rows} rows, {tried[rows] * 3600:,.0f} windows an hour")
    finally:
        _let_go(installed)
    best = max(tried, key=tried.get) if tried else 1
    return {"rows": best, "windows_per_hour": round(tried.get(best, 0.0) * 3600), "tried": tried}


#: Text steps timed for the night teacher's limit (``tune_teacher_limit``).
LIMIT_STEPS = 8


def tune_teacher_limit(cfg, device="cpu", offload=None, steps: int = LIMIT_STEPS,
                       log: Callable[[str], None] = print) -> Dict[str, object]:
    """The night teacher's limit (``brain/night_teacher.py``): how much it may slow the night's
    reading. The owner's ``night_teacher.LIMIT`` (a tenth), but never under twice the spread of a
    reading step's own time here (the inner half of ``steps`` steps after one untimed, over their
    median), which a governor could not tell from the teacher's cost. ``{"limit", "step_s",
    "spread"}``."""
    import torch

    from .. import night_teacher

    cfg = dataclasses.replace(cfg, teacher="")
    trainer, installed = _night_trainer(cfg, device, offload)
    vocab = trainer.model.language_production.vocab_size
    times = []
    try:
        rows = max(1, int(getattr(cfg, "batch_size", 2) or 2))
        batch = {"text": torch.randint(0, vocab, (rows, int(cfg.sequence_length), int(cfg.text_tokens)))}
        trainer.text_step(dict(batch))
        for _ in range(int(steps)):
            began = time.perf_counter()
            trainer.text_step(dict(batch))
            times.append(time.perf_counter() - began)
    finally:
        _let_go(installed)
    times.sort()
    middle = statistics.median(times)
    quarter = max(1, len(times) // 4)
    spread = (times[-quarter - 1] - times[quarter]) / max(middle, 1e-9)
    limit = round(max(night_teacher.LIMIT, 2.0 * spread), 3)
    log(f"  night teacher: a reading step {middle:.2f}s here, its spread {spread:.0%}: it may slow them {limit:.0%}")
    return {"limit": limit, "step_s": round(middle, 3), "spread": round(spread, 3)}


def tune_infancy(cfg, device="cpu", ticks: int = 2, offload=None, choices=TUNE_CHOICES,
                 log: Callable[[str], None] = print) -> Dict[str, object]:
    """Its accelerated infancy's beings that live (and learn from) the most world time a second
    here, within memory: one trainer, a step of ``Life`` (``brain/embodiment/life.py``) with each
    of ``choices`` copies of the reference house, each living ``ticks`` ticks then learning from
    them, timed after one untimed. With borrowed senses they are left out here (``text,scene``:
    their cortex is a small share, the encoders run on a feature host). ``{"beings",
    "world_hours_per_hour", "tried": {beings: world seconds a second}}``."""
    import torch

    from ..brain import Brain
    from ..curriculum import Curriculum
    from ..embodiment.growing import reference_worlds
    from ..embodiment.life import Life
    from ..training import LifespanTrainer

    if getattr(cfg, "senses", "grown") == "pretrained":
        cfg = dataclasses.replace(cfg, modalities=("text", "scene"))
    cfg = dataclasses.replace(cfg, sequence_length=int(ticks), teacher="")
    torch.manual_seed(0)
    # Random weights, the donor's not read (begin_life would graft them): the time is the same.
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device(device), total_steps=100, curriculum=Curriculum(cfg))
    trainer.halve_when_full = False          # what does not fit is said, never trained in halves
    installed = _install(offload, trainer)
    tried: Dict[int, float] = {}
    try:
        for beings in choices:
            _for_rows(installed, beings)            # each being a row of its step
            worlds = reference_worlds(cfg, beings, 0)
            life = Life(trainer, worlds, names=[f"being-{i}" for i in range(beings)], guidance=0.8)
            try:
                seconds = _best(life.step, 1)
            except (RuntimeError, MemoryError) as error:
                if not _too_big(error):
                    raise
                log(f"  infancy: {beings} beings do not fit here")
                break
            tried[beings] = beings * ticks * TICK_SECONDS / seconds
            log(f"  infancy: {beings} beings, {tried[beings]:.2f} s of world time lived a second")
    finally:
        _let_go(installed)
    best = max(tried, key=tried.get) if tried else 1
    return {"beings": best, "world_hours_per_hour": round(tried.get(best, 0.0), 3), "tried": tried}


class _Given:
    """A feature source for batches that carry their features already (a measurement)."""


# ------------------------------------------------------------------ extrapolating
def at_depth(cfg, workspace: int, reading: int, speech: int, vocab: Optional[int] = None,
             self_cortex: Optional[int] = None):
    """``cfg`` (its donor shape recorded: ``brain.hardware.sized``) with ``workspace``
    workspace layers, ``reading`` reading layers, ``self_cortex`` self-cortex layers (as many as
    the workspace when not given) and a donor of ``speech`` layers (its layer types kept in their
    pattern: three linear-attention layers to one full), and a vocabulary of ``vocab`` tokens
    where given: the real width, fewer layers."""
    import json

    data = json.loads(cfg.donor_shape)
    pattern = data["layer_types"]
    data["layer_types"] = [pattern[i % len(pattern)] for i in range(int(speech))]
    data["workspace"] = [round(i * (speech - 1) / max(workspace - 1, 1)) for i in range(int(workspace))]
    data["reading"] = list(range(min(int(reading), int(speech))))
    selfish = int(workspace if self_cortex is None else self_cortex)
    data["self"] = [round(i * (speech - 1) / max(selfish - 1, 1)) for i in range(selfish)]
    if vocab:
        data["vocab_size"] = int(vocab)
    return dataclasses.replace(cfg, transformer_layers=int(workspace), text_encoder_layers=int(reading),
                               self_cortex_layers=selfish, donor_shape=json.dumps(data, sort_keys=True))


def layer_costs(cfg, build: Callable, repeats: int = 2, log: Callable[[str], None] = print) -> Dict[str, float]:
    """A moment of ``cfg``'s brain, extrapolated from smaller ones at its real width
    (``at_depth``): workspace, reading, speech and self-cortex layers each added in turn, and the
    vocabulary from 16,384 to 32,768 tokens, each brain built by ``build(cfg)`` and timed
    (``time_moment``). Returns the moment's seconds and their parts."""
    import json

    from ..regions.donor import self_cortex_depth

    full = json.loads(cfg.donor_shape)
    sizes = {"workspace": int(cfg.transformer_layers), "reading": int(cfg.text_encoder_layers),
             "speech": len(full["layer_types"]), "vocab": int(full.get("vocab_size") or 248_320),
             "self": self_cortex_depth(cfg)}
    base = {"workspace": 2, "reading": 1, "speech": 4, "vocab": 16_384, "self": 2}
    steps = {"workspace": {"workspace": 6}, "reading": {"reading": 3}, "speech": {"speech": 8},
             "vocab": {"vocab": 32_768}, "self": {"self": 6}}
    timed: Dict[str, Dict[str, float]] = {}
    for name, change in [("base", {})] + list(steps.items()):
        shape = dict(base, **change)
        log(f"  timing {name}: {shape}")
        model = build(at_depth(cfg, shape["workspace"], shape["reading"], shape["speech"], shape["vocab"],
                               self_cortex=shape["self"]))
        timed[name] = time_moment(model, model.cfg, repeats=repeats)
        del model
    out = {"base": timed["base"]["moment"]}
    total, units = timed["base"]["moment"], timed["base"]["units"]
    gflop = timed["base"]["unit_gflop"]
    for name, change in steps.items():
        added = list(change.values())[0] - base[name]
        each = {k: (timed[name][k] - timed["base"][k]) / added for k in ("moment", "units", "unit_gflop")}
        more = sizes[name] - base[name]
        out[f"per_{name}"] = each["moment"]
        total += each["moment"] * more
        units += each["units"] * more
        gflop += each["unit_gflop"] * more
    out.update(moment=total, units=min(units, total), unit_gflop=gflop, sizes=sizes)
    return out


# ------------------------------------------------------------------ estimating
def cpu_factor(cores: int, ghz: float, flops_per_cycle: int, reference: Optional[dict] = None) -> float:
    """How many times faster a CPU of ``cores`` cores at ``ghz`` with ``flops_per_cycle`` fp32
    FLOPs a cycle a core (32: AVX2 with FMA; 16: AVX without FMA; 64: AVX-512) is than the
    reference, by peak arithmetic, cores beyond the reference's at ``THREAD_EFFICIENCY`` (an
    estimate: memory bandwidth does not scale so well; ``measure`` says what it really is)."""
    ref = reference or REFERENCE
    cores = max(int(cores), 1)
    counted = min(cores, int(ref["cores"])) + max(cores - int(ref["cores"]), 0) * THREAD_EFFICIENCY
    mine = counted * max(float(ghz), 0.1) * max(int(flops_per_cycle), 1)
    theirs = int(ref["cores"]) * float(ref["ghz"]) * int(ref["flops_per_cycle"])
    return mine / theirs


def card_seconds(unit_gflop: float, streamed_bytes: float, tflops: float, link: float = PCIE_BYTES) -> float:
    """Seconds a card takes for the offload's units of one moment: their arithmetic at
    ``CARD_EFFICIENCY`` of its published fp32 ``tflops``, or the streamed weights' crossing at
    ``link`` bytes a second (``pcie_bytes``; PCIe 3.0 x16 when not said), whichever is longer
    (the next layer crosses while this one computes). An estimate."""
    compute = unit_gflop / (max(tflops, 0.1) * 1e3 * CARD_EFFICIENCY)
    return max(compute, streamed_bytes / max(float(link), 1.0))


def pcie_bytes(capability=None, cpu: Optional[Dict[str, object]] = None) -> float:
    """Bytes a second a card's copies reach over PCIe x16 (``PCIE_BY_GENERATION``): the older of
    the card's generation (3.0 before Ampere, 4.0 for Ampere and Ada, 5.0 for Hopper and
    Blackwell) and the board's, as its CPU suggests (AVX alone: an Ivy Bridge Xeon's 3.0; AVX2
    or wider: 4.0, an estimate, for a board as old as Haswell has 3.0; not known: the card's).
    3.0 when neither is known. An estimate."""
    card = 3
    if capability:
        major = int(tuple(capability)[0])
        card = 5 if major >= 9 else (4 if major >= 8 else 3)
    board = card
    if cpu and cpu.get("flops_per_cycle"):
        board = 3 if int(cpu["flops_per_cycle"]) <= 16 else 4
    return PCIE_BY_GENERATION[min(card, board)]


def reference_for(preset: str, cfg=None, trainable: float = 0.0) -> Optional[Dict[str, float]]:
    """The reference CPU's figures for ``preset``: measured (``REFERENCE``), else scaled from
    the measured preset nearest in size by ``size_power`` (a donor brain from a donor brain;
    a brain grown without one has no units the offload moves but its language head, taken as
    a tenth of its time); None with nothing to go on."""
    measured = REFERENCE["presets"]
    if preset in measured:
        return dict(measured[preset])
    if not trainable:
        return None
    nearest = min(measured.values(), key=lambda m: abs(math.log(trainable / m["trainable"])))
    scale = (trainable / nearest["trainable"]) ** float(REFERENCE["size_power"])
    donor = bool(cfg is not None and str(getattr(cfg, "language_init", "")).startswith("donor:"))
    share = nearest["units"] / nearest["moment"] if donor else 0.1
    moment = nearest["moment"] * scale
    grow = trainable / nearest["trainable"]
    return {"moment": moment, "units": moment * share, "trainable": trainable,
            "unit_gflop": nearest["unit_gflop"] * grow * (1.0 if donor else 0.1),
            "unit_params": nearest["unit_params"] * grow * (1.0 if donor else 0.2), "scaled": True}


def streamed(unit_params: float, card_memory: float) -> float:
    """Bytes the offload streams a moment: the units' fp32 weights beyond what the card keeps
    resident (``brain.offload``'s budget: ``CARD_SHARE`` of the card less ``WORKING_BYTES`` and
    two layers' buffers, taken as 0.5 GB), crossing in bf16 (half)."""
    from ..offload import CARD_SHARE, WORKING_BYTES

    room = max(card_memory * CARD_SHARE - WORKING_BYTES - 0.5e9, 0.0)
    return max(unit_params * 4.0 - room, 0.0) / 2.0


def estimate_for(preset: str, cfg, path: str, cpu: Dict[str, object], card: Optional[Dict[str, object]] = None,
                 trainable: float = 0.0) -> Optional[Speed]:
    """``preset``'s speed on ``path`` (``cpu`` or ``offload``) on a machine whose CPU is ``cpu``
    (``cores``, ``ghz``, ``flops_per_cycle``) and, for the offload, whose brain's card is
    ``card`` (``tflops``, ``memory`` in bytes: what of it the brain's layers have; its
    ``capability`` when known): the reference CPU's figures (``reference_for``) scaled by
    ``cpu_factor``; the card's part from its published fp32 throughput and its PCIe link
    (``pcie_bytes``: the older of the card's and the board's generations; ``card_seconds``).
    Every figure an estimate. None with nothing to go on."""
    ref = reference_for(preset, cfg, trainable)
    if ref is None:
        return None
    factor = cpu_factor(int(cpu.get("cores") or 1), float(cpu.get("ghz") or 2.0),
                        int(cpu.get("flops_per_cycle") or 32))
    ratio = float(REFERENCE["night_ratio"])
    moment = float(ref["moment"]) / factor
    how = "estimated" + (", scaled by size from a measured brain" if ref.get("scaled") else "")
    # The day learning's step runs on the CPU on both paths: its groups are not the offload's units.
    shaped = _shaped(preset, cfg)
    day = day_cost(shaped, factor) if shaped is not None else None
    if path == "cpu":
        return with_day(Speed("cpu", moment, moment * ratio, how,
                              f"the reference CPU's measurement scaled by cores, clock and vector width "
                              f"(x{factor:.2f})"), day)
    if path == "offload" and card:
        tflops = float(card.get("tflops") or 0.0) or 4.0
        link = pcie_bytes(_pair(card.get("capability")), cpu)
        rest = moment - float(ref["units"]) / factor
        crossing = streamed(float(ref["unit_params"]), float(card.get("memory") or 0.0))
        moment_there = rest + card_seconds(float(ref["unit_gflop"]), crossing, tflops, link)
        # By night each layer crosses three times a window (forward, its recompute, backward)
        # and its gradients come home once: the card's part three times, the CPU's at the ratio.
        home = float(ref["unit_params"]) * 4.0 / link
        night = ratio * rest + 3.0 * card_seconds(float(ref["unit_gflop"]), crossing, tflops, link) + home
        generation = {v: k for k, v in PCIE_BY_GENERATION.items()}.get(link, 3)
        return with_day(Speed("offload", moment_there, night, how,
                              f"the CPU's part scaled from the reference (x{factor:.2f}); the card's from its "
                              f"{tflops:.1f} TFLOPS at {CARD_EFFICIENCY:.0%} and PCIe {generation}.0 x16 at "
                              f"{link / 1e9:.0f} GB/s"), day)
    return None


def _pair(capability) -> Optional[tuple]:
    """A compute capability as a pair of ints from ``"8.9"``, ``(8, 9)`` or ``[8, 9]``; None when
    not given or not one."""
    if not capability:
        return None
    if isinstance(capability, str):
        major, _, minor = capability.partition(".")
        try:
            return int(major), int(minor or 0)
        except ValueError:
            return None
    try:
        return int(capability[0]), int(capability[1])
    except (TypeError, ValueError, IndexError):
        return None


def published_tflops(name: str, capability) -> float:
    """A card's published fp32 TFLOPS by its name (``CARD_TFLOPS``), 0 when unknown."""
    table = CARD_TFLOPS.get(tuple(capability or ()), {})
    for known, tflops in table.items():
        if known.lower().replace("geforce ", "") in str(name).lower():
            return tflops
    return 0.0


def summary_lines(speeds: List[Speed]) -> List[str]:
    """Each path's speed in a line: seconds a moment against the 0.2 s a tick has, how much
    slower than real time the world goes (lockstep), windows a night trains."""
    out = []
    for s in speeds:
        world = "real time" if s.real_time else f"the world {s.slowdown:.0f}x slower than real time (lockstep)"
        out.append(f"  {s.path:<14} {s.moment:6.2f} s a moment ({world}); {s.night_window:6.1f} s a night window: "
                   f"{s.night_windows():,} windows ({s.night_windows() * WINDOW_SECONDS / 60:.0f} min of its day) "
                   f"a {NIGHT_HOURS:.0f} h night  [{s.how}]")
        if s.day_every:
            out.append(f"  {'':<14} {day_words(s)}")
    return out


def day_words(speed: Speed) -> str:
    """The day learning's cost at ``speed``, in words: its step, what it adds to a moment on
    average, and the longest a tick takes with it."""
    return (f"day learning: a step every {speed.day_every} moments, {speed.day_step * 1000:.0f} ms in two stages "
            f"(the longer {speed.day_stage * 1000:.0f} ms), {speed.day_per_moment * 1000:.1f} ms a moment on "
            f"average; the longest tick {speed.tick:.3f} s"
            + (" (each stage in the time a tick has to spare: still real time)"
               if speed.moment + speed.day_stage <= TICK_SECONDS else ""))


def describe_speed(speed: Optional[Speed]) -> str:
    """A speed in a few words for fit's table: ``3.1 s/moment, 410 windows/night``."""
    if speed is None:
        return "-"
    return f"{speed.moment:.1f} s/moment, {speed.night_windows():,} windows/night"


def finite(value: float) -> float:
    """``value``, or 0 where it is not a finite number."""
    return value if math.isfinite(value) else 0.0


# ------------------------------------------------------------------ the senses
#: The borrowed senses' frozen encoders as a live moment asks them (``brain/regions/sources.py``:
#: one new frame, the others remembered, and the moment's 2 s window of sound): DINOv2-B over one
#: frame at 448 px (the presets' size) and at 224 px, and Whisper large-v3-turbo's encoder over a
#: 2 s window (its positions cut to 100: ``brain/regions/frozen.py``). Built at their real size with
#: random weights, through their real code (``VisionEncoder``, ``HearingEncoder``), and timed on
#: this repository's CPU (``REFERENCE``'s) held to AVX2, fp32, ONE thread, on 28 December 2026: the
#: best of five after one untimed; with four threads the machine, shared with other work (a load of
#: ~8 on its 4 cores), was slower. Their arithmetic counted (2 x parameters x tokens, and attention):
#: 214, 46 and 129 GFLOP, at ~103, ~109 and ~92 GFLOP/s, about a core's peak.
SENSES: Dict[str, object] = {
    "how": "measured on this repository's CPU held to AVX2, one thread, fp32, scaled",
    "vision": {448: {"gflop": 214.0, "seconds": 2.08}, 224: {"gflop": 46.3, "seconds": 0.42}},
    "hearing": {"gflop": 128.6, "seconds": 1.40},
    "parameters": {"vision": 86.58e6, "hearing": 636.97e6},
}
#: The reference CPU's four threads against its one in matrix products (436 GFLOP/s against 106).
REFERENCE_THREADS = 436.0 / 106.0
#: What a card's pass of one encoder costs beyond its arithmetic: its kernels' launches and the
#: frames' copy (an estimate).
SENSES_LAUNCH = 0.005
#: A live moment's deadline for a sense, seconds (``brain/regions/sources.py``'s ``LIVE_DEADLINE``:
#: not imported, it loads torch). A sense later than this, the moment goes on with what it had.
LIVE_DEADLINE = 0.1
#: A round trip over a wired home network beside a host's own time, seconds (an estimate; a host
#: the life has measured has its own: ``live_ms``).
LAN_SECONDS = 0.01
#: Where an encoder runs, relative to the brain: on its machine's CPU or its own card (the same
#: CPU or card does both in turn: the senses' time is added), on another card of its machine or on
#: another machine (the moment waits for them, at most the deadline; by night they encode ahead).
SERIAL = ("cpu", "brain_card")
SITE_WORDS = {"cpu": "on the brain's machine's CPU", "brain_card": "on the brain's own card",
              "card": "on another card of the brain's machine", "other": "on another machine",
              "other_cpu": "on another machine's CPU"}


def sense_work(vision: str = "facebook/dinov2-base", image_size: int = 448) -> Dict[str, Dict[str, float]]:
    """A live moment's work for each sense (``SENSES``): its GFLOP and its seconds on the reference
    CPU's one thread, for the vision encoder ``vision`` (DINOv2-B's figures scaled by parameters for a
    larger one) reading frames at ``image_size`` (scaled by its tokens from the nearest measured)."""
    measured = SENSES["vision"]
    size = int(image_size) if int(image_size) in measured else 448
    base = dict(measured[size])
    if int(image_size) not in measured:
        tokens = (int(image_size) // 14) ** 2 / float((448 // 14) ** 2)
        base = {k: v * tokens for k, v in base.items()}
    from .. import machines as plans

    params = float((plans.FROZEN.get(vision) or {}).get("parameters") or SENSES["parameters"]["vision"])
    scale = params / float(SENSES["parameters"]["vision"])
    return {"vision": {k: v * scale for k, v in base.items()}, "hearing": dict(SENSES["hearing"])}


def _card_rate(card: Dict[str, object]) -> Tuple[float, str]:
    """GFLOP a second a card reaches on a frozen encoder, and the precision it runs it in
    (``brain.machines.inference_precision``: fp16 where its fp16 is fast, fp32 on Pascal): its
    published fp32 throughput (``card["tflops"]``, else ``published_tflops``; 4 TFLOPS when unknown)
    at ``CARD_EFFICIENCY``, twice that in fp16 (an estimate)."""
    from .. import machines as plans

    capability = _pair(card.get("capability"))
    tflops = float(card.get("tflops") or 0.0) or published_tflops(str(card.get("name") or ""), capability) or 4.0
    precision = plans.inference_precision(capability) if capability else "fp16"
    return tflops * 1e3 * CARD_EFFICIENCY * (2.0 if precision == "fp16" else 1.0), precision


def encoder_seconds(work: Dict[str, float], place: str, cpu: Optional[Dict[str, object]] = None,
                    card: Optional[Dict[str, object]] = None, count: int = 1) -> Tuple[float, str]:
    """Seconds one encoder's ``work`` (``sense_work``'s) takes ``count`` times over in one pass at
    ``place`` (a relived window's frames go together), and its precision: on a CPU (``cpu``, or
    ``place`` ``cpu``/``other_cpu``) its reference seconds over the reference's threads and
    ``cpu_factor``, in fp32; on a card its arithmetic at ``_card_rate`` and ``SENSES_LAUNCH`` once."""
    if card is None or place in ("cpu", "other_cpu"):
        cpu = cpu or {"cores": 4, "ghz": 2.5, "flops_per_cycle": 32}
        factor = cpu_factor(int(cpu.get("cores") or 1), float(cpu.get("ghz") or 2.0),
                            int(cpu.get("flops_per_cycle") or 32))
        return float(work["seconds"]) * int(count) / REFERENCE_THREADS / factor, "fp32"
    rate, precision = _card_rate(card)
    return float(work["gflop"]) * int(count) / rate + SENSES_LAUNCH, precision


def senses_cost(sites: Dict[str, str], cpu: Optional[Dict[str, object]] = None,
                card: Optional[Dict[str, object]] = None, *, vision: str = "facebook/dinov2-base",
                image_size: int = 448, frames: int = 8, live_ms: Optional[float] = None,
                where: str = "") -> Dict[str, object]:
    """What the senses' frozen encoders cost the brain's moments where they run: ``sites`` gives
    each sense's place (``vision``, ``hearing``: one of ``SITE_WORDS``' keys), ``cpu`` the CPU of the
    machine they are on, ``card`` the card they are on (``name``, ``capability``, ``tflops``), and
    ``live_ms`` that machine's measured live round trip (95th percentile) where the life measured
    it. A live moment asks one new frame and a 2 s window of sound; a night window relived asks its
    ``frames`` frames and its sound (an upper bound: frames a window shares with the one before are
    encoded once).

    ``seconds``: the encoders' own time a moment; ``adds``: what it adds to the moment (on the
    brain's CPU or card, all of it: the same CPU or card does both in turn; elsewhere the moment waits
    for them, at most ``LIVE_DEADLINE``, and over a network ``LAN_SECONDS`` more, or the measured
    round trip); ``late``: whether they come after the deadline (the moment then perceives what
    came last: a frame or a sound from moments before); ``night``: their seconds a relived window,
    which a night step waits for wherever they run (``LifespanTrainer._world_features`` asks for a
    relived stretch's features and waits); ``serial``: on the brain's own CPU or card. Estimates."""
    work = sense_work(vision, image_size)
    seconds: Dict[str, float] = {}
    night: Dict[str, float] = {}
    precision: Dict[str, str] = {}
    for sense, place in sites.items():
        if place == "none" or sense not in work:
            continue
        seconds[sense], precision[sense] = encoder_seconds(work[sense], place, cpu, card)
        night[sense] = encoder_seconds(work[sense], place, cpu, card, int(frames) if sense == "vision" else 1)[0]
    serial = sum(s for k, s in seconds.items() if sites[k] in SERIAL)
    away = [k for k in seconds if sites[k] not in SERIAL]
    waited = sum(seconds[k] for k in away)
    if away and any(sites[k].startswith("other") for k in away):
        waited = float(live_ms) / 1000.0 if live_ms is not None else waited + LAN_SECONDS
    adds = serial + (min(waited, LIVE_DEADLINE) if away else 0.0)
    late = (serial if serial else waited) > LIVE_DEADLINE if seconds else False
    words = "; ".join(f"{k} {SITE_WORDS.get(sites[k], sites[k])} ~{seconds[k] * 1000:.0f} ms ({precision[k]})"
                      for k in seconds)
    return {"where": where or (sites.get("vision") or sites.get("hearing") or "none"), "sites": dict(sites),
            "seconds": round(sum(seconds.values()), 4), "adds": round(adds, 4), "late": bool(late),
            "night": round(sum(night.values()), 4), "serial": all(sites[k] in SERIAL for k in seconds) and bool(seconds),
            "each": {k: round(v, 4) for k, v in seconds.items()}, "precision": precision,
            "image_size": int(image_size), "vision": vision, "frames": int(frames), "words": words,
            "how": "estimated (" + str(SENSES["how"]) + ")"}


def with_senses(speed: Optional[Speed], cost: Optional[Dict[str, object]]) -> Optional[Speed]:
    """``speed`` with the senses counted (``senses_cost``): its moment longer by what they add, its
    night window by their seconds a relived window (a night step waits for its features wherever
    they are encoded); the brain's own figures kept (``brain_moment``, ``brain_night``)."""
    if speed is None or not cost:
        return speed
    if not speed.brain_moment:
        speed.brain_moment, speed.brain_night = speed.moment, speed.night_window
    speed.moment = speed.brain_moment + float(cost.get("adds") or 0.0)
    speed.night_window = speed.brain_night + float(cost.get("night") or 0.0)
    speed.senses = dict(cost)
    return speed


# ------------------------------------------------------------------ measuring here
def measure(cfg, path: str, device: str = "", repeats: int = 2, log: Callable[[str], None] = print,
            tune: bool = False) -> Speed:
    """``cfg``'s brain timed on this machine on ``path`` (``cpu``, or ``offload`` to ``device``,
    ``cuda:0`` by default; several cards joined by commas): built at its real size with random
    weights (nothing of a life is read or written), adapted to the path (``brain.compute.adapt``);
    a moment (``time_moment``, on the first card), then a night window (``time_night``: one row of
    two windows, the update included, on every card); with ``tune``, the night's rows and the
    infancy's beings that learn the most a second here (``tune_night``, ``tune_infancy``)."""
    import torch

    from .. import compute
    from ..brain import Brain
    from ..hardware import sized
    from ..offload import Offload

    cfg = compute.adapt(cfg, "cpu" if path == "cpu" else "offload")
    targets = [d for d in (device or "cuda:0").split(",") if d]
    target = targets[0]
    with sized(cfg) as (counted, notes):
        for note in notes:
            log(f"  ({note})")
        torch.manual_seed(0)
        model = Brain(counted).to(dtype=counted.torch_dtype)
        model.cfg = counted
        offload = Offload(target).attach(model) if path == "offload" else None
        if offload is not None:
            log(f"  {offload.describe()}")
        log("  a moment...")
        day = time_moment(model, counted, repeats=repeats)
        log("  a day step...")
        stepped = time_day_step(counted, repeats=repeats, model=model)
        if offload is not None:
            offload.detach()
        del model
        log("  a night step...")
        install = (lambda m: Offload(targets).attach(m)) if path == "offload" else None
        night = time_night(counted, windows=2, steps=1, offload=install)
        tuning = None
        if tune:
            log("  the night's rows and the infancy's beings...")
            tuning = {"night": tune_night(counted, offload=install, log=log),
                      "infancy": tune_infancy(counted, offload=install, log=log),
                      "teacher": tune_teacher_limit(counted, offload=install, log=log)}
    where = f"offload:{','.join(targets)}" if path == "offload" else "cpu"
    return with_day(Speed(where, day["moment"], night, "measured",
                          f"here, the brain at its real size with random weights, {torch.get_num_threads()} threads",
                          tuning=tuning), stepped)


# ------------------------------------------------------------------ how fast it learns
#: Cards that train it resident, their published dense bf16 throughput in TFLOPS (as recalled
#: where this was written: NVIDIA's specifications), for the estimates of a rented machine.
BF16_TFLOPS = {"H100": 989.0, "H200": 989.0, "B200": 2250.0, "A100": 312.0, "L40S": 362.0,
               "RTX 6000 Ada": 364.0, "GeForce RTX 5090": 209.0, "GeForce RTX 4090": 165.0,
               "GeForce RTX 5080": 113.0, "GeForce RTX 3090": 71.0}
#: Share of that a moment's small products reach on such a card (an estimate), and what a
#: moment's thousand-odd kernel launches cost on top (an estimate).
GPU_EFFICIENCY = 0.2
LAUNCH_SECONDS = 0.015
#: How much more world time its infancy lives a second with four copies of the house at once
#: than with one, where a card batches them (an estimate: four for the time of one and a half);
#: on a CPU nothing batches.
BATCH_GAIN = {"cpu": 1.0, "offload": 2.0, "gpu": 2.7}


def bf16_tflops(name: str) -> float:
    """A card's published dense bf16 TFLOPS by its name (``BF16_TFLOPS``), 0 when unknown."""
    for known, tflops in BF16_TFLOPS.items():
        if known.lower() in str(name).lower():
            return tflops
    return 0.0


def gpu_estimate(preset: str, cfg, trainable: float, tflops: float, where: str) -> Optional[Speed]:
    """``preset``'s speed resident on a card that trains it (a rented one, a Spark's), in bf16:
    the moment's whole arithmetic (the units' counted, the rest's from the reference CPU's time at
    the rate its units reached) at ``GPU_EFFICIENCY`` of ``tflops``, plus ``LAUNCH_SECONDS``; the
    night at the reference's ratio. An estimate; None with nothing to go on."""
    ref = reference_for(preset, cfg, trainable)
    if ref is None or tflops <= 0:
        return None
    rate = float(ref["unit_gflop"]) / max(float(ref["units"]), 1e-9)          # GFLOP/s the CPU reached
    total = float(ref["unit_gflop"]) + (float(ref["moment"]) - float(ref["units"])) * rate
    moment = total / (tflops * 1e3 * GPU_EFFICIENCY) + LAUNCH_SECONDS
    shaped = _shaped(preset, cfg)
    day = day_cost(shaped, float(ref["moment"]) / moment) if shaped is not None else None
    return with_day(Speed(where, moment, moment * float(REFERENCE["night_ratio"]), "estimated",
                          f"its arithmetic ({total:,.0f} GFLOP a moment) at {GPU_EFFICIENCY:.0%} of {tflops:,.0f} "
                          f"bf16 TFLOPS"), day)


def learning(speed: Optional[Speed], kind: str) -> Optional[Dict[str, object]]:
    """How fast a brain learns at ``speed`` on a path of ``kind`` (``cpu``, ``offload``, ``gpu``):
    hours of world time it lives an hour by day (lockstep: at most real time), in its accelerated
    infancy (each tick lived and learned from, its copies of the house batched as ``BATCH_GAIN``
    says), and 2 s windows its nights train an hour; with how it was had."""
    if speed is None:
        return None
    infancy = TICK_SECONDS * BATCH_GAIN.get(kind, 1.0) / max(speed.moment + speed.night_window, 1e-9)
    lived = speed.moment + speed.day_per_moment
    return {"path": speed.path, "day": round(min(TICK_SECONDS / max(lived, 1e-9), 1.0), 2),
            "infancy": round(infancy, 2), "night": int(3600 / max(speed.night_window, 1e-9)), "how": speed.how,
            "moment": round(speed.moment, 3), "night_window": round(speed.night_window, 3),
            "brain_moment": round(speed.brain_moment or speed.moment, 3), "senses": dict(speed.senses or {})}


# ------------------------------------------------------------------ the advisor
#: llama.cpp's own kernels timed on this repository's machine, the same Xeon as ``REFERENCE``
#: (Sapphire Rapids class, KVM, taken at 3.3 GHz as there), on 26 December 2026: its
#: ``test-backend-ops perf -o MUL_MAT`` (llama.cpp built from its source at b13721 with its CPU
#: kernels held to AVX and F16C, the code its ``ivybridge`` variant runs: no AVX2, no FMA, to
#: stand for an old Xeon), one thread, a 4,096 x 14,336 weight. GFLOP/s of the weight types a
#: Q4_K_M model is made of: ``gemv``, one token (generating an answer); ``gemm``, 512 tokens at
#: once (reading a question). The best of five runs each, the last two with the machine quiet:
#: shared with other work it was slower by up to a third.
ADVISOR_KERNELS: Dict[str, object] = {
    "how": "llama.cpp b13721's test-backend-ops, MUL_MAT held to AVX (its ivybridge variant), 1 thread, "
           "on this repository's Xeon",
    "ghz": 3.3, "flops_per_cycle": 16,
    "gemv": {"q4_K": 50.0, "q6_K": 31.7},
    "gemm": {"q4_K": 70.7, "q6_K": 60.6},
}
#: Share of a Q4_K_M model's active weights llama.cpp quantizes to Q6_K rather than Q4_K (its
#: quantizer's rule: the attention values, the down projections of the first and last eighth of
#: the layers and every third between, the output layer). An estimate.
Q6K_SHARE = 0.3
#: Memory a CPU's token-by-token generation can read a second, GB/s, by its widest vector, as
#: a server CPU of that generation's four channels reach at ~70% of their peak: AVX alone (Sandy
#: and Ivy Bridge-EP, DDR3-1600/1866), AVX2 (Haswell to Cascade Lake, DDR4-2133 to 2933),
#: AVX-512 (newer, DDR4-3200 and DDR5). Estimates: no machine of the owner's was measured.
ADVISOR_BANDWIDTH = {16: 40.0, 32: 55.0, 64: 80.0}
#: Share of that bandwidth generation reaches beside the brain, whose moments read memory too.
BANDWIDTH_SHARE = 0.65
#: A typical consultation: the question with the advisor's instruction (tokens), and its answer.
QUESTION_TOKENS = 200
ANSWER_TOKENS = 160


def _mix(rates: Dict[str, float]) -> float:
    """GFLOP/s over a Q4_K_M model's weights: Q4_K's and Q6_K's rates mixed by the time each takes
    (``Q6K_SHARE`` of the weights at Q6_K)."""
    return 1.0 / ((1.0 - Q6K_SHARE) / rates["q4_K"] + Q6K_SHARE / rates["q6_K"])


def advisor_speed(cpu: Dict[str, object], threads: int, active: float, bits: float = 4.88,
                  question: int = QUESTION_TOKENS, answer: int = ANSWER_TOKENS) -> Dict[str, object]:
    """The advisor's speed on a CPU (``cores``, ``ghz``, ``flops_per_cycle``) with ``threads``
    threads, for a model of ``active`` parameters a token at ``bits`` a weight: tokens a second
    it reads a question at and writes an answer at, and the seconds a typical consultation takes
    (``question`` tokens read, ``answer`` written). Generating is the slower of two bounds: the
    arithmetic (2 FLOPs a weight at ``ADVISOR_KERNELS``' one-token rate, scaled by clock and vector
    width, the threads beyond the first at ``THREAD_EFFICIENCY``) and memory (the active weights
    read once a token, at ``BANDWIDTH_SHARE`` of ``ADVISOR_BANDWIDTH``); reading, the arithmetic at
    the 512-token rate. Estimates: ``./hbp fit --measure`` times it for real with llama-bench."""
    ref = ADVISOR_KERNELS
    width = int(cpu.get("flops_per_cycle") or 32)
    scale = max(float(cpu.get("ghz") or 2.5), 0.1) / float(ref["ghz"]) * width / int(ref["flops_per_cycle"])
    counted = 1 + max(int(threads) - 1, 0) * THREAD_EFFICIENCY
    flops = 2.0 * float(active) / 1e9                                          # GFLOP a token
    compute = _mix(ref["gemv"]) * scale * counted / flops                      # tokens/s, arithmetic
    bandwidth = ADVISOR_BANDWIDTH.get(width, 40.0) * BANDWIDTH_SHARE
    memory = bandwidth / (float(active) * bits / 8 / 1e9)                       # tokens/s, memory
    write = min(compute, memory)
    read = _mix(ref["gemm"]) * scale * counted / flops
    seconds = question / read + answer / write
    bound = "memory" if memory < compute else "arithmetic"
    return {"tokens_per_second": round(write, 1), "prompt_tokens_per_second": round(read, 1),
            "answer_seconds": round(seconds, 1), "threads": int(threads), "how": "estimated",
            "note": f"{active / 1e9:.2f}B active parameters a token; writing bound by {bound} "
                    f"({compute:.0f} tokens/s by arithmetic, {memory:.0f} by memory at {bandwidth:.0f} GB/s); "
                    f"llama.cpp's kernels measured on this repository's CPU held to AVX, scaled by clock "
                    f"and vector width (x{scale:.2f}) and {threads} threads; a consultation is {question} "
                    f"tokens read and {answer} written"}


def advisor_measured(bench: List[Dict[str, object]], question: int = QUESTION_TOKENS,
                     answer: int = ANSWER_TOKENS) -> Optional[Dict[str, object]]:
    """The advisor's speed from llama-bench's JSON (its ``-o json``: a run reading ``n_prompt``
    tokens and one writing ``n_gen``, each with ``avg_ts``, tokens a second), as ``advisor_speed``
    gives it; None when either run is missing."""
    read = next((float(r["avg_ts"]) for r in bench if int(r.get("n_prompt") or 0) and not int(r.get("n_gen") or 0)),
                None)
    write = next((float(r["avg_ts"]) for r in bench if int(r.get("n_gen") or 0) and not int(r.get("n_prompt") or 0)),
                 None)
    if not read or not write:
        return None
    threads = next((int(r.get("n_threads") or 0) for r in bench), 0)
    return {"tokens_per_second": round(write, 1), "prompt_tokens_per_second": round(read, 1),
            "answer_seconds": round(question / read + answer / write, 1), "threads": threads,
            "how": "measured", "note": f"llama-bench here, {threads} threads"}
