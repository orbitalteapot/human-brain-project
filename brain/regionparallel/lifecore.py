"""The life's nights across machines: the core trains on the Spark and its core shards.

By day the living brain runs whole on the Spark, inference only, its weights in bf16: a
tick never waits on the network. At night its training — the workspace's layers with
their weights, gradients, optimizer moments and slow copy — is spread over the Spark and
the core shards the owner added (``./hbp add NAME --roles core``), so the brain may be
larger than the Spark can train. After the night its weights are gathered and saved whole
by parameter name, and the living brain takes them as it always has.

**Every night decides at its start, and never starts a night it cannot finish.** The
Spark's core door opens on the core link (``corelink.py``); the shards named for it wait
there all day and are admitted as they knock (``wait`` seconds at most). The machines'
budget is measured from what came (``brain.growth.budget.CoreBudget``), and:

* **across machines** when the brain, as it is, fits the Spark and the shards that came:
  the brain is built with only the Spark's stage (``pipeline.cut_workspace``), each shard
  builds its own layers and is given its part of the checkpoint by name
  (``CorePipeline.attach``, ``load_stages``) — nothing of a shard's stage is ever on the
  Spark — and every phase of the night trains through the pipeline;
* **on this Spark alone** when no shard came (or none can hold a layer) and the brain fits
  the Spark: as every night did before shards; growth only within the Spark's room;
* **it waits** when neither: nothing trains tonight, every training phase says why
  (``waiting``), and the research record's ``core`` night row too.

A shard that came but is not needed is let go. One that is lost in the middle of the night
ends it (``pipeline.ShardLost``: ``brain/agency/night.py`` abandons the night, nothing of it
is saved, the record says why), and the next night decides again.

**What each phase does with the shards** (``docs/night.md``): relive (the day's world
steps) and the moments steps of connect and tune go through the pipeline, every stage
training its own layers; consolidate's and practice's text steps never pass through the
workspace, so the shards' layers rest, while their slow copies follow every step as one
machine's do, and their undo points are the shards' own; tune grows where the layers are
(``brain/growth/ops.py`` across machines) and the stages are cut again after it; improve
uses all of these. Nothing about a phase changes because a shard holds part of it.

The being cannot reach any of this (``brain/guard/selfchange.py`` protects
``brain/regionparallel/``; nothing under ``brain/agency`` imports it): the owner names the
shards and the core link (``--core-shard``, ``--core-link``, ``--core-address``; ``./hbp
add`` writes them into the life's settings), and growth stays the night's or the owner's.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

#: How long a night waits at its start for the shards named for it (seconds).
WAIT_SECONDS = 120.0
#: How long a shard may stay silent in the middle of a night before it counts as lost
#: (torch.distributed's timeout, seconds). A shard that ends or drops its link is noticed
#: at once; this is for one whose machine stops without closing anything.
SILENCE_SECONDS = 300.0
#: How long a night across the shards that never said it ended counts as still running
#: (``check_spark``): a life that stopped in the middle of one does not keep its shards
#: "busy" in ./hbp check for ever.
NIGHT_HOURS = 8.0
#: The training phases a waiting night does not run (each says why).
TRAINING_PHASES = ("relive", "consolidate", "practice", "connect", "tune", "improve", "grow")


def status_path() -> Path:
    """Where the Spark's side says what its core found (``./hbp status``, ``./hbp check``)."""
    return Path(os.environ.get("HBP_CORE_STATUS") or (Path.home() / ".cache" / "hbp" / "core.json"))


@dataclass
class CoreSettings:
    """The owner's choice: which enrolled devices hold part of the core, on which link."""

    shards: List[str]
    link: str                                # this machine's address on the core link
    networks: List[str]                      # the core link's network(s), CIDR
    wait: float = WAIT_SECONDS
    micro_batches: int = 2
    port: Optional[int] = None
    store_port: Optional[int] = None
    allow_loopback: bool = False
    timeout: float = SILENCE_SECONDS
    registry: Optional[Path] = None
    status: Optional[Path] = None
    #: Where the shards' stages pass through on their way into the checkpoint (on disk, so
    #: the Spark never holds them in memory): ``$HBP_CORE_SPOOL``, else ~/.cache/hbp/core-spool.
    spool: Optional[Path] = None

    def spool_folder(self) -> Path:
        """The folder the shards' stages pass through on their way into a checkpoint:
        ``spool``, else ``$HBP_CORE_SPOOL``, else ``~/.cache/hbp/core-spool``."""
        return Path(self.spool or os.environ.get("HBP_CORE_SPOOL")
                    or (Path.home() / ".cache" / "hbp" / "core-spool"))


def add_arguments(parser) -> None:
    """Add the ``--core-*`` options (the shards, the core link, this machine's address on
    it, how long a night waits for them) to ``parser``."""
    group = parser.add_argument_group("the core across machines (brain/regionparallel/lifecore.py)")
    group.add_argument("--core-shard", action="append", default=[], metavar="NAME",
                       help="an enrolled device (./hbp add NAME --roles core) that holds part of the "
                            "workspace at night; repeat for more")
    group.add_argument("--core-link", action="append", default=[], metavar="CIDR",
                       help="the core link's network: the direct cable's own subnet")
    group.add_argument("--core-address", default="", help="this machine's address on the core link")
    group.add_argument("--core-wait", type=float, default=WAIT_SECONDS,
                       help="seconds a night waits at its start for its core shards")
    group.add_argument("--core-micro-batches", type=int, default=2)


def settings_from(args) -> Optional[CoreSettings]:
    """The settings ``add_arguments`` read, or None when no shard was named."""
    shards = [s for s in (getattr(args, "core_shard", None) or []) if s]
    if not shards:
        return None
    if not getattr(args, "core_address", "") or not getattr(args, "core_link", None):
        raise SystemExit("--core-shard needs --core-link CIDR and --core-address (this machine's "
                         "address on the core link): the core's tensors travel on that link only")
    return CoreSettings(shards=shards, link=args.core_address, networks=list(args.core_link),
                        wait=float(getattr(args, "core_wait", WAIT_SECONDS)),
                        micro_batches=int(getattr(args, "core_micro_batches", 2) or 2))


@dataclass
class NightCore:
    """What a night's start found and decided."""

    settings: CoreSettings
    decision: str                            # "pipeline" | "spark" | "wait"
    why: str
    budget: object = None                    # the machines' budget at the start
    admitted: List[object] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    bounds: Optional[List[int]] = None
    shares: Optional[List[float]] = None
    pipe: object = None
    cfg: object = None
    log: Callable[[str], None] = print

    @property
    def across(self) -> bool:
        """Whether tonight trains across the Spark and its shards."""
        return self.decision == "pipeline" and self.pipe is not None

    @property
    def waits(self) -> bool:
        """Whether tonight trains nothing (the brain fits neither the machines that came nor
        the Spark alone)."""
        return self.decision == "wait"

    # -------------------------------------------------------------- the trainer
    def trainer(self, make: Callable[[object], object]):
        """The night's trainer: ``make(model)`` builds it from a brain this builds. Across
        machines the brain keeps only the Spark's stage before the trainer exists, and the
        shards build theirs; ``trainer.load`` then gives each its part by name."""
        from ..brain import Brain
        from .pipeline import cut_workspace

        model = Brain(self.cfg)
        if self.across:
            cut_workspace(model, self.bounds[1])
        made = make(model)
        if self.across:
            self.pipe.attach(made, self.bounds)
            self.pipe.shares = list(self.shares or [])
            made.core_missing = list(self.missing)
        return made

    def record(self) -> Dict[str, object]:
        """For the research record's ``core`` night row and ``./hbp status``."""
        names = ["this Spark"] + [getattr(a, "name", str(a)) for a in self.admitted]
        out = {"decision": self.decision, "why": self.why, "missing": list(self.missing),
               "shards": [{"name": getattr(a, "name", ""), "memory_gb": round(getattr(a, "memory", 0) / 1e9, 1),
                           "gpu": bool(getattr(a, "gpu", False)), "unified": bool(getattr(a, "unified", False)),
                           "link": getattr(a, "link", "")} for a in self.admitted],
               "bounds": self.bounds}
        if self.bounds:
            out["stages"] = [{"where": names[i] if i < len(names) else f"rank {i}",
                              "layers": f"{a}-{b - 1}"} for i, (a, b) in enumerate(zip(self.bounds, self.bounds[1:]))]
        return out

    def write_status(self, path: Optional[Path] = None, **extra) -> None:
        """Write what tonight decided (``record``, with the time and ``extra``) into the
        core's status file, keeping what else it holds; atomically, and silently skipped
        when it cannot be written."""
        path = Path(path or self.settings.status or status_path())
        try:
            data = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError):
            data = {}
        data.update({"night": {**self.record(), "at": time.time(), **extra}})
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(data, indent=1, default=str))
            os.replace(temporary, path)
        except OSError:
            pass

    def waiting(self, names: Sequence[str] = TRAINING_PHASES) -> Dict[str, Callable[[float], Dict[str, object]]]:
        """Phases that say why they do not train tonight."""
        why = self.why

        def phase(minutes: float) -> Dict[str, object]:
            return {"summary": f"waits: {why}", "kept": False}

        return {name: phase for name in names}

    # -------------------------------------------------------------- the morning
    def living_takes(self, model, checkpoint: Path, cfg, stores: Sequence = ()) -> List[str]:
        """The living brain takes the night's brain from its checkpoint (saved whole, by
        parameter name): its shape first (``ops.follow_shape``), then every weight. The
        file is mapped, never read whole into memory beside the living brain."""
        import torch

        from ..checkpoint import load_compatible
        from ..growth import ops

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        hidden = int(getattr(cfg, "workspace_ffn_hidden", 0) or 0)
        if not hidden:
            ffn = ops._swiglu(ops.workspace(model).layers[-1])
            hidden = ffn.down_proj.in_features if ffn is not None else 0
        grew = ops.follow_shape(model, int(cfg.transformer_layers), hidden, cfg, stores)
        load_compatible(model, payload.get("model", payload))
        model.eval()
        return grew

    def close(self) -> None:
        """Close the pipeline, if there is one (the shards go back to waiting at the door),
        and note in the status file when the night ended."""
        if self.pipe is not None:
            try:
                self.pipe.close()
            finally:
                self.pipe = None
                # The shards wait at the door again: ./hbp check may admit and probe them.
                self.write_status(ended=time.time())


def _shape(cfg) -> Dict[str, int]:
    from ..growth.ops import default_hidden

    return {"layers": int(cfg.transformer_layers),
            "hidden": int(getattr(cfg, "workspace_ffn_hidden", 0) or 0) or default_hidden(cfg.model_dim)}


def open_night(settings: CoreSettings, cfg, device, *, life_copy: bool = True, batch: int = 4,
               cap_gb: Optional[float] = None, log: Callable[[str], None] = print,
               timeout: Optional[float] = None) -> NightCore:
    """The night's start: admit what comes, measure, decide (the module's docstring)."""
    import torch

    from ..distributed.devices import Registry
    from ..growth.budget import GB, StageRoom, core_budget, device_memory, measure_config
    from . import corelink
    from .pipeline import CorePipeline

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        # The last night's core is still held: a phase it left behind still runs on it.
        night = NightCore(settings=settings, decision="wait", cfg=cfg, log=log,
                          why="the last night's core is still held by a phase it left behind: "
                              "nothing trains tonight (it ends with the life's next start)")
        log(f"[core] {night.why}")
        night.write_status()
        return night
    shape: Dict[str, int] = {}
    alone = measure_config(cfg, device, batch=batch, life_copy=life_copy, shape=shape)
    found = _shape(cfg)
    layers = int(shape.get("layers") or found["layers"])
    hidden = int(shape.get("hidden") or found["hidden"])
    dim = int(shape.get("dim") or cfg.model_dim)
    registry = Registry(settings.registry) if settings.registry else Registry()
    door = corelink.CoreDoor(registry, settings.shards, settings.link, settings.networks,
                             port=settings.port or corelink.CORE_PORT,
                             store_port=settings.store_port or corelink.STORE_PORT,
                             allow_loopback=settings.allow_loopback, log=log).open()
    log(f"[core] tonight's core shards: {', '.join(settings.shards)}; waiting up to "
        f"{settings.wait:.0f} s on {door.host}:{door.port}")
    night = NightCore(settings=settings, decision="wait", why="", cfg=cfg, log=log)
    try:
        admitted = door.admit(settings.wait, partial=True)
        night.missing = door.missing()
        optimizer = alone.optimizer
        rooms = [StageRoom.of(a.name, {"total": a.memory, "free": a.free, "gpu": a.gpu, "unified": a.unified},
                              optimizer, cfg.param_dtype) for a in admitted]
        rooms += [StageRoom.of(name, {"total": 0.0}, optimizer, cfg.param_dtype, online=False,
                               why="did not come tonight") for name in night.missing]
        budget = core_budget(alone, rooms, layers, hidden, dim, cfg=cfg, memory=device_memory(device),
                             cap_gb=cap_gb)
        night.budget = budget
        able, why = budget.fits(layers, hidden)
        used = budget.stages_used() if able else []
        alone_fits = alone.state <= alone.for_state and (cap_gb is None or alone.state <= cap_gb * GB)
        absent = f"{', '.join(night.missing)} did not come" if night.missing else ""
        if able and used:
            names = [s.name for s in used]
            night.decision = "pipeline"
            night.bounds = budget.bounds()
            counts = budget.counts(layers, hidden)
            night.shares = [float(counts[0])] + [float(counts[1 + budget.online.index(s)]) for s in used]
            night.admitted = [a for name in names for a in admitted if a.name == name]
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            store, token = door.assign(backend, only=names)
            corelink.init(0, len(names) + 1, store, token, door.link, settings.networks, backend,
                          allow_loopback=settings.allow_loopback, timeout=timeout or settings.timeout)
            night.pipe = CorePipeline(micro_batches=settings.micro_batches, log=log,
                                      names={rank: name for rank, name in enumerate(names, start=1)})
            night.pipe.spool = settings.spool_folder()
            night.why = (f"across this Spark and {', '.join(names)}: {budget.describe_cut()}"
                         + (f" ({absent})" if absent else ""))
        elif alone_fits:
            night.decision = "spark"
            reason = absent or ("no core shard came" if not admitted else
                                "no core shard that came can hold a layer")
            night.why = f"{reason}: tonight it trains on this Spark alone, which holds it"
        else:
            night.decision = "wait"
            reason = absent or ("no core shard came" if not admitted else why)
            holds = alone.for_state if cap_gb is None else min(alone.for_state, cap_gb * GB)
            night.why = (f"its training state needs {alone.state / GB:.2f} GB and this Spark holds "
                         f"{holds / GB:.2f} GB" + (" (your limit)" if cap_gb is not None and
                                                   cap_gb * GB < alone.for_state else "")
                         + f"; {reason}: nothing trains tonight")
    finally:
        door.close()
    log(f"[core] {night.why}")
    night.write_status()
    return night


def make_trainer(core: Optional[NightCore], cfg, make: Callable[[object], object]):
    """The night's trainer, across machines or not (``NightCore.trainer``)."""
    if core is not None:
        return core.trainer(make)
    from ..brain import Brain

    return make(Brain(cfg))


def night_for(args, cfg, device, *, life_copy: bool = True, batch: int = 4,
              log: Callable[[str], None] = print) -> Optional[NightCore]:
    """The night's core from a command line's ``--core-*`` options (None without
    ``--core-shard``): ``night.py``, ``live_in_world.py`` and ``run_life.py`` share it."""
    settings = settings_from(args)
    if settings is None:
        return None
    return open_night(settings, cfg, device, life_copy=life_copy, batch=batch,
                      cap_gb=getattr(args, "memory_budget_gb", None), log=log)


# ------------------------------------------------------------------ ./hbp check, ./hbp status
#: A step at the Spark preset moves ~187 MB each way across a stage boundary
#: (``pipeline.py``, ``docs/region-parallel.md``), in a step of ~24 s.
BOUNDARY_BYTES = 187e6
STEP_SECONDS = 24.0
#: A link slower than this share of a step spent on it does not pay.
TOO_SLOW = 0.10


def link_cost(speed_gbps: float) -> Dict[str, float]:
    """What the link costs a step at ``speed_gbps``: the seconds to move a stage boundary's
    activations and gradients across it once each way, and that as a share of a step."""
    seconds = 2.0 * BOUNDARY_BYTES * 8.0 / max(float(speed_gbps), 1e-6) / 1e9
    return {"seconds": seconds, "share": seconds / STEP_SECONDS}


def link_verdict(speed_gbps: float) -> str:
    """The link's cost in words for ``./hbp check``, and whether it is too slow to pay."""
    cost = link_cost(speed_gbps)
    words = (f"a step at the Spark preset would spend ~{cost['seconds']:.2f} s on it per stage boundary "
             f"({cost['share']:.0%} of a ~{STEP_SECONDS:.0f} s step)")
    if cost["share"] > TOO_SLOW:
        return f"too slow to pay: {words}; a direct 10 Gb/s or faster cable does (docs/region-parallel.md)"
    return words


def check_spark(settings: CoreSettings, seconds: float = 20.0, megabytes: float = 64.0,
                log: Callable[[str], None] = lambda _: None) -> List[Dict[str, object]]:
    """``./hbp check`` on the Spark: the core door opened for ``seconds``; each shard that
    knocks is reachable, admitted over TLS-PSK as its enrolled device (authenticated), and
    sent ``megabytes`` on the link (speed). The door may be tonight's: then it says so."""
    from ..distributed.devices import Registry
    from . import corelink

    rows: List[Dict[str, object]] = []
    registry = Registry(settings.registry) if settings.registry else Registry()
    path = settings.status or status_path()
    try:
        night = json.loads(Path(path).read_text()).get("night") or {}
    except (OSError, ValueError, AttributeError):
        night = {}
    # A night across the shards that has not ended: they are training it, not knocking.
    serving = ({s.get("name") for s in night.get("shards") or []}
               if night.get("decision") == "pipeline" and not night.get("ended")
               and time.time() - float(night.get("at") or 0) < NIGHT_HOURS * 3600 else set())
    try:
        door = corelink.CoreDoor(registry, settings.shards, settings.link, settings.networks,
                                 port=settings.port or corelink.CORE_PORT,
                                 store_port=settings.store_port or corelink.STORE_PORT,
                                 allow_loopback=settings.allow_loopback, log=log).open()
    except OSError as error:
        night = {}
        try:
            night = json.loads((settings.status or status_path()).read_text()).get("night") or {}
        except (OSError, ValueError):
            pass
        return [{"name": name, "busy": True,
                 "detail": f"the core door is in use ({error.strerror or error}): a night is training "
                           f"on it" + (f" ({night.get('why')})" if night.get("why") else "")}
                for name in settings.shards]
    try:
        door.admit(seconds, partial=True)
        probes = door.probe(megabytes)
        missing = door.missing()
    finally:
        door.close()
    for name in settings.shards:
        if name in probes:
            row = {"name": name, **probes[name]}
            if "speed_gbps" in row:
                row["verdict"] = link_verdict(float(row["speed_gbps"]))
        elif name in serving and name in missing:
            row = {"name": name, "busy": True,
                   "detail": f"it is training tonight's night with this Spark ({night.get('why')}): it knocks "
                             "again when the night ends"}
        else:
            row = {"name": name, "reachable": False, "authenticated": False,
                   "detail": f"it did not knock within {seconds:.0f} s (is its core-shard service up, and "
                             f"the cable?)" if name in missing else "not enrolled"}
        rows.append(row)
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        data = {}
    data["check"] = {"at": time.time(), "rows": rows}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, default=str))
    except OSError:
        pass
    return rows


def check_shard(spark: str, link: str, status: Optional[Path], port: Optional[int] = None,
                wait: float = 5.0) -> Dict[str, object]:
    """``./hbp check`` on a core shard's machine: the Spark's core port reached from this
    machine's link address (an answer, even a refusal, means the link is up), and what the
    shard service last found — authenticated when the Spark admitted it, and the speed of
    its last probe."""
    import socket

    from . import corelink

    row: Dict[str, object] = {"spark": spark, "link": link}
    try:
        with socket.create_connection((spark, port or corelink.CORE_PORT), timeout=wait,
                                      source_address=(link, 0)):
            row["reachable"], row["door"] = True, "open (a night or a check on the Spark)"
    except ConnectionRefusedError:
        row["reachable"], row["door"] = True, "closed (it opens at night, or for ./hbp check there)"
    except OSError as error:
        row["reachable"], row["detail"] = False, f"{type(error).__name__}: {error}"
    try:
        found = json.loads(Path(status).read_text()) if status else {}
    except (OSError, ValueError):
        found = {}
    row["state"] = found.get("state", "no status yet (is the core-shard service running?)")
    probe = found.get("last_probe") or {}
    row["authenticated"] = bool(probe) or found.get("state") in ("serving", "served a night")
    if probe.get("speed_gbps") is not None:
        row["speed_gbps"] = probe["speed_gbps"]
        row["verdict"] = link_verdict(float(probe["speed_gbps"]))
        row["probed_at"] = probe.get("at")
    return row


def describe_row(row: Dict[str, object]) -> str:
    """One line of ``./hbp check``: core link: reachable / authenticated / speed N Gb/s."""
    if row.get("busy"):
        return f"core link to {row['name']}: {row['detail']}"
    parts = ["reachable" if row.get("reachable") else "NOT reachable",
             "authenticated" if row.get("authenticated") else "not authenticated"]
    if row.get("speed_gbps") is not None:
        parts.append(f"speed {float(row['speed_gbps']):.2f} Gb/s")
    who = row.get("name") or f"the Spark at {row.get('spark')}"
    line = f"core link to {who}: " + " / ".join(parts)
    if row.get("verdict"):
        line += f" — {row['verdict']}"
    if row.get("detail"):
        line += f" ({row['detail']})"
    if row.get("error"):
        line += f" ({row['error']})"
    return line


def status_rows(path: Optional[Path] = None) -> Dict[str, object]:
    """What ``./hbp status`` shows of the core: the last night's cut (each shard's stage and
    memory) and the last check's link."""
    try:
        return json.loads(Path(path or status_path()).read_text())
    except (OSError, ValueError):
        return {}
