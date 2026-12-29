"""A machine's own cards as stages of the brain: one process a card, on the machine's own link.

The core shards (``pipeline.py``, ``lifecore.py``) put workspace layers on other machines over a
direct cable. A machine with several cards has the same room nearer: here each of its other
cards serves a stage (``pipeline.serve`` on ``cuda:i``) in a process this one starts, joined over
loopback (NCCL between the cards: their PCIe or NVLink; gloo on CPUs, in the tests). Everything
the shards do — a step, undo points, growth where the layers are, cutting again after growth,
saving whole by name — is the same code; only the way in differs:

* **no door**: the stages are this process's own children, not enrolled machines; they prove the
  session's one-time token (``corelink.prove``) as a shard does, and bind to loopback only;
* **the cut** is by each card's speed within what its memory holds (``brain/growth/cards.py``,
  ``CoreBudget.bounds``), the life's card the head.

``open_cards_night`` is ``lifecore.open_night`` for a machine's own cards: the budget across them
(the head measured as the life's device, each other card at what its helpers leave free), the
night's plan (``partial.plan_night``: across, whole, part, or rest), and, across, how the brain
spans them. By default (``--brain-cards auto``) **the whole brain** is cut across them in this one
process (``brain/growth/stages.py``'s map, ``devicemap.py``: every stack in layers, every region
whole on some card, the living copy and the slow copy with what they copy): the night's trainer is
made of a brain placed before it exists, so no card ever holds the whole of it. ``--brain-cards
stages`` keeps the processes here, which cut the workspace's layers alone (the rest on the first
card). ``lifecore.night_for`` opens one when no core shards are named and this machine has more
than one card that trains the brain.

The being cannot reach any of this (``brain/guard/selfchange.py`` protects
``brain/regionparallel/``).
"""

from __future__ import annotations

import os
import secrets
import socket
from typing import Callable, List, Optional, Sequence

import torch

#: The loopback network the stages are joined on: nothing of the core leaves the machine.
LOOPBACK = "127.0.0.1"
NETWORKS = ("127.0.0.0/8",)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind((LOOPBACK, 0))
        return int(probe.getsockname()[1])


def _stage(rank: int, world: int, port: int, token: bytes, device: str, backend: str, timeout: float) -> None:
    """One card's stage, in its own process: join the group on loopback, prove the token, serve."""
    from . import corelink, pipeline

    corelink.init(rank, world, f"{LOOPBACK}:{port}", token, LOOPBACK, list(NETWORKS), backend,
                  allow_loopback=True, timeout=timeout)
    target = torch.device(device)
    if target.type == "cuda":
        torch.cuda.set_device(target)
    pipeline.serve(device=target if backend == "nccl" else None,
                   log=lambda line: print(line.replace("[core shard", f"[card stage {device}"), flush=True))


class LocalStages:
    """The stages on this machine's other cards: started (``start``), their pipeline made
    (``pipeline``), and stopped with it (``close``)."""

    def __init__(self, devices: Sequence[str], backend: Optional[str] = None, timeout: float = 300.0,
                 log: Callable[[str], None] = print):
        self.devices = [str(d) for d in devices]
        self.backend = backend or ("nccl" if all(d.startswith("cuda") for d in self.devices)
                                   and torch.cuda.is_available() else "gloo")
        self.timeout = float(timeout)
        self.log = log
        self.processes: List[object] = []

    @property
    def names(self) -> dict:
        """Each stage's rank and what it is: ``{1: "card cuda:1"}``."""
        return {rank: f"card {device}" for rank, device in enumerate(self.devices, start=1)}

    def start(self) -> None:
        """Start one process a card and join them on loopback as rank 0 (this process)."""
        import torch.multiprocessing as mp

        from . import corelink

        context = mp.get_context("spawn")
        port, token, world = _free_port(), secrets.token_bytes(32), len(self.devices) + 1
        for rank, device in enumerate(self.devices, start=1):
            process = context.Process(target=_stage, args=(rank, world, port, token, device, self.backend,
                                                           self.timeout), daemon=True)
            process.start()
            self.processes.append(process)
        corelink.init(0, world, f"{LOOPBACK}:{port}", token, LOOPBACK, list(NETWORKS), self.backend,
                      allow_loopback=True, timeout=self.timeout)
        self.log(f"[cards] the brain's stages on {', '.join(self.devices)} ({self.backend}, this machine's own link)")

    def pipeline(self, micro_batches: int = 2):
        """The head's side of the pipeline over these stages (``pipeline.CorePipeline``)."""
        from .pipeline import CorePipeline

        device = torch.device(f"cuda:{torch.cuda.current_device()}") if self.backend == "nccl" else None
        return CorePipeline(micro_batches=micro_batches, device=device, log=self.log, names=self.names)

    def close(self, pipe=None) -> None:
        """Stop the stages (``pipe.close`` tells them to; then the group ends) and wait for them."""
        import torch.distributed as dist

        try:
            if pipe is not None:
                pipe.close()
        finally:
            if dist.is_available() and dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except Exception:  # noqa: BLE001 — a group already gone
                    pass
            for process in self.processes:
                process.join(timeout=30)
                if process.is_alive():
                    process.terminate()
            self.processes = []


def brain_devices(cards) -> List[str]:
    """The devices of the cards after the first that train the brain (``cards.Card.trains``)."""
    return [f"cuda:{c.index}" for c in list(cards)[1:] if c.trains]


def map_night(cfg, device, cards, *, life_copy: bool = True, batch: int = 4, cap_gb: Optional[float] = None,
              log: Callable[[str], None] = print, checkpoint=None, memory: Optional[dict] = None):
    """The night's start with the whole brain cut across this machine's own cards, in this process
    (``brain/growth/stages.py``, ``devicemap.py``): the brain's budget across them (``BrainBudget``:
    the life's card measured as if it held the whole brain, each other card at what its helpers leave
    free), the night's plan, and, across, the device map the night's trainer is placed by
    (``NightCore.trainer``) and how it is made again after growth (``replan``). A ``NightCore``.
    ``memory``: the life's card as described (``budget.planned_memory``), not measured."""
    from ..growth.budget import measure_config
    from ..growth.cards import rooms
    from ..growth.partial import ACROSS, PARTIAL, REST, Rotation, plan_night
    from ..growth.stages import brain_budget, device_map, inventory_of, measure_map
    from .lifecore import CoreSettings, NightCore, _shape

    shape: dict = {}
    alone = measure_config(cfg, device, batch=batch, life_copy=life_copy, shape=shape, memory=memory)
    found = _shape(cfg)
    layers = int(shape.get("layers") or found["layers"])
    hidden = int(shape.get("hidden") or found["hidden"])
    dim = int(shape.get("dim") or cfg.model_dim)
    usable = [c for c in cards if c.trains]
    windows = int(batch) * int(cfg.sequence_length)
    budget = brain_budget(alone, rooms(usable, alone.optimizer, cfg.param_dtype), inventory_of(cfg), cfg,
                          layers=layers, hidden=hidden, dim=dim, windows=windows,
                          head_speed=usable[0].tflops if usable else 0.0, cap_gb=cap_gb,
                          home_machine=usable[0].machine if usable else "")
    settings = CoreSettings(shards=[], link=LOOPBACK, networks=list(NETWORKS), allow_loopback=True)
    night = NightCore(settings=settings, decision="wait", why="", cfg=cfg, log=log, checkpoint=checkpoint)
    night.budget = budget
    begin = Rotation.beside(checkpoint).start(layers) if checkpoint is not None else 0
    night.plan = plan = plan_night(budget, start=begin, where="this machine's cards")
    night.why = plan.reason
    if plan.mode == ACROSS:
        devices = [f"cuda:{c.index}" for c in usable]
        night.decision = "cards"
        night.bounds = budget.bounds()
        night.devmap = device_map(budget.plan_at(), devices)

        def replan(trainer, devices=devices):
            """The map made again from the trainer's brain as it is now, on the same cards."""
            measured = measure_map(trainer, batch=batch, life_copy=life_copy, cap_gb=cap_gb)
            placed = measured.plan_at()
            return device_map(placed, devices) if placed.fits else trainer.device_map.map

        night.replan = replan
    else:
        night.decision = {PARTIAL: "partial", REST: "wait"}.get(plan.mode, "spark")
    log(f"[cards] {night.why}")
    return night


def open_cards_night(cfg, device, cards, *, life_copy: bool = True, batch: int = 4,
                     cap_gb: Optional[float] = None, log: Callable[[str], None] = print,
                     checkpoint=None, micro_batches: int = 2, start: Callable = None, mode: str = "stages",
                     memory: Optional[dict] = None):
    """The night's start on this machine's own cards (``lifecore.open_night`` without a door): the
    budget across them, the plan, and, when tonight trains across them, the stages started
    (``start``: how, ``LocalStages`` by default) and their pipeline. A ``lifecore.NightCore``.
    ``mode="map"`` (what the life asks by default): the whole brain across them in this process
    (``map_night``) instead."""
    if mode == "map" and start is None:
        return map_night(cfg, device, cards, life_copy=life_copy, batch=batch, cap_gb=cap_gb, log=log,
                         checkpoint=checkpoint, memory=memory)
    from ..growth.budget import core_budget, device_memory, measure_config
    from ..growth.cards import rooms
    from ..growth.partial import ACROSS, PARTIAL, REST, Rotation, plan_night
    from .lifecore import CoreSettings, NightCore, _shape

    shape: dict = {}
    alone = measure_config(cfg, device, batch=batch, life_copy=life_copy, shape=shape)
    found = _shape(cfg)
    layers = int(shape.get("layers") or found["layers"])
    hidden = int(shape.get("hidden") or found["hidden"])
    dim = int(shape.get("dim") or cfg.model_dim)
    usable = [c for c in cards if c.trains]
    stage_rooms = rooms(usable, alone.optimizer, cfg.param_dtype)
    budget = core_budget(alone, stage_rooms, layers, hidden, dim, cfg=cfg, memory=device_memory(device),
                         cap_gb=cap_gb)
    budget.head_speed = usable[0].tflops if usable else 0.0
    settings = CoreSettings(shards=[], link=LOOPBACK, networks=list(NETWORKS), allow_loopback=True,
                            micro_batches=micro_batches)
    night = NightCore(settings=settings, decision="wait", why="", cfg=cfg, log=log, checkpoint=checkpoint)
    night.budget = budget
    begin = Rotation.beside(checkpoint).start(layers) if checkpoint is not None else 0
    night.plan = plan = plan_night(budget, start=begin, where="this machine's cards")
    night.why = plan.reason
    if plan.mode == ACROSS:
        used = budget.stages_used()
        night.decision = "pipeline"
        night.bounds = budget.bounds()
        counts = budget.counts(layers, hidden)
        night.shares = [float(counts[0])] + [float(counts[1 + budget.online.index(s)]) for s in used]
        devices = [f"cuda:{c.index}" for c in usable[1:] if c.label in {s.name for s in used}]
        stages = (start or LocalStages)(devices, log=log)
        stages.start()
        night.pipe = stages.pipeline(micro_batches)
        night.pipe.spool = settings.spool_folder()
        night.admitted = [type("Card", (), {"name": d, "memory": 0.0, "gpu": True, "unified": False,
                                            "link": "this machine"})() for d in devices]
        night.local = stages
    else:
        night.decision = {PARTIAL: "partial", REST: "wait"}.get(plan.mode, "spark")
    log(f"[cards] {night.why}")
    return night


def wanted(args) -> bool:
    """Whether the life spans this machine's cards (``--brain-cards``: ``auto``, the default, where it
    has more than one card that trains the brain and its brain is held on a card; ``stages``, the
    same with the workspace's layers alone in processes of their own; ``off``)."""
    choice = str(getattr(args, "brain_cards", "auto") or "auto")
    if choice == "off" or os.environ.get("HBP_BRAIN_CARDS") == "off":
        return False
    compute = str(getattr(args, "compute", "") or "")
    return not compute.startswith(("cpu", "offload"))


def how(args) -> str:
    """How the life spans this machine's cards when it does (``wanted``): ``map``, the whole brain in
    this process (``--brain-cards auto``, the default), or ``stages``, the workspace's layers in
    processes of their own (``--brain-cards stages``)."""
    choice = str(getattr(args, "brain_cards", "auto") or "auto")
    return "stages" if choice == "stages" or os.environ.get("HBP_BRAIN_CARDS") == "stages" else "map"
