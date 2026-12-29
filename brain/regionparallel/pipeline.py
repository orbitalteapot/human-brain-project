"""The core across machines: the workspace's layer stack, pipelined over 2+ processes.

Everything else in ``brain/regionparallel`` moves the *senses* off the core's machine;
this moves part of the **core itself**: the global workspace's stack of layers (the
part of the core that grows deeper and wider, ``brain/growth/ops.py``) is cut into
contiguous stages, one per process — the Spark keeps the first (and everything else
of the brain), each core shard one more — so the workspace can be larger than one
machine.

**A step.** Wherever the brain runs its workspace (every window of a media step, the
slow target's copy too), the Spark splits the rows into micro-batches, runs its own
layers on the first and sends the result on while it runs the second: stage ``s`` works
on micro-batch ``m`` while stage ``s - 1`` works on ``m + 1``. The last stage sends the
workspace's output back to the Spark, which carries on with the rest of the brain. In
the backward pass the gradient of that output goes back the same way, stage by stage,
micro-batch by micro-batch, and every stage accumulates its own layers' gradients. At
the optimizer step each shard sends its squared gradient norm, the Spark clips by the
norm over all of them and its own (the single-machine global clip) and sends the
coefficient, the learning rates and the slow target's momentum with the step; each side
steps AdamW and its part of the slow copy. Activations and gradients cross as tensors
(``torch.distributed`` point-to-point: NCCL between GPUs, gloo on CPUs and in the tests);
nothing else does.

**A night on it** (``lifecore.py``). Each stage holds its layers' weights, their
gradients, their optimizer moments (8-bit or full, whichever backend loads there: moments
move between backends through ``brain.optim.adopt_moments``) and its part of the slow
copy. What the night's phases need of a split workspace is here too, each as one machine
does it: an undo point on every stage (``hold``/``restore``: a guarded round that is
undone puts the shards' layers back too); a step that moves only what a growth is trying
(``trial_step``: the moments steps of ``connectome_training.moments_step``); growth where
the layers are (``grow_deepen`` on the last stage, ``grow_widen`` on every stage from the
same draws; ``settle_growth``, ``undo_growth``, ``lesion_growth``); and re-cutting
(``recut``): whole layers — weights, slow copy, moments — move between neighbouring
stages, one at a time through the Spark, never the whole stack. A shard that stops
answering raises ``ShardLost``, which ends the night (``brain/agency/night.py``: nothing
of it is saved).

**Held equal to one machine** (``tests/test_core_pipeline.py`` and
``tests/test_core_night.py``, gloo processes on this CPU): the loss, every gradient on both
sides and the weights after the step are the single-process step's within float tolerance
— before and after a growth step, and through a whole night. Micro-batches change only
the order of float sums. Dropout draws on a shard are its own (the same distribution, not
the same numbers), as with the senses split off.

**Saved whole.** A checkpoint is the single-machine checkpoint: the shards' layers, their
slow copies and their Adam moments gathered by parameter name (``whole_state``; through
files on disk, ``spool``, so the Spark never holds the shards' state in memory), so the
brain loads on one machine with nothing converted, and a split run loads it and hands each
shard its part (``attach`` then ``load_stages``: the Spark never builds the shards' layers).

**The link.** ``torch.distributed`` has no authentication and no encryption of its own,
and cannot sit behind the device layer's TLS-PSK. So the pipeline runs only over a link
the owner declared as the core's own — the direct cable between two Sparks, or a GPU PC
on its own subnet — and refuses to bind anywhere else; the shard is admitted through the
device layer first (enrolled, unrevoked, named by the owner) and every process proves
the session's one-time token before a tensor moves (``corelink.py``).

**When it pays** (``docs/region-parallel.md``, "The core across machines"). It is for a
workspace larger than one machine, not for speed: windows follow one another (each
carries memory to the next), so within a window the stages take turns and micro-batches
only overlap part of it. Across one stage boundary a step moves each window's workspace
activations there and back, their gradients back, and the slow copy's activations: at
the Spark preset (width 2560, 76 workspace tokens, 10 x 16 windows, bf16) ~187 MB each way
— 1.5 s on 1 GbE (about an eighth of a ~24 s step, both ways), 0.15 s on 10 GbE, 7 ms on
the Sparks' 200 Gb/s ports. Replicating the core instead (data-parallel) would move every
gradient, 7.9 GB a step, 63 s on 1 GbE (``docs/distributed.md``). And a home LAN is not a
private link: ``corelink.py`` refuses it unless it is the core's own. Nothing here has run
on real Sparks.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
import os
import tempfile
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# Commands, from the Spark (rank 0) to each shard.
(FORWARD, BACKWARD, NORM, STEP, LOAD, GATHER, RELEASE, STOP, CLEAR, GRADS, RELOAD, HOLD, RESTORE,
 FORGET, ZERO, TRIAL_NORM, TRIAL_STEP, GROW, SETTLE, UNDO, LESION, GIVE, TAKE, MEASURE) = range(1, 25)
HEADER = 12
DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
ONLINE, TARGET = 0, 1
GRAD, KEEP, CAUSAL, TRAINING, RECOMPUTE, AUTOCAST = 1, 2, 4, 8, 16, 32
DEEPEN, WIDEN = 1, 2
FIRST, LAST = 0, 1
WORKSPACE = "prefrontal_cortex.workspace.layers"
TARGET_WORKSPACE = "modules_.prefrontal_cortex.workspace.layers"
#: A blob crosses in pieces of at most this many bytes (written to a file as they come,
#: where the receiver spools).
CHUNK = 64 * 2**20


class PipelineError(RuntimeError):
    """The pipeline cannot do what it was asked: a cut that does not fit, a stage asked
    before its layers were loaded, a layer that does not join its neighbours."""


class ShardLost(PipelineError):
    """A core shard stopped answering in the middle of something (its process ended, its
    machine went down, the link broke). Whatever was in flight is half done on some
    stages and not on others, so the night that was using it is over: nothing of it is
    saved (``brain/agency/night.py`` reads ``abandons_night``).

    ``shard``: its name (``shard1``); ``cause``: what broke, in the transport's own words
    without where in its source (``Connection closed by peer [192.168.100.2]:41532``);
    ``detail``: the error in full, for the log, once. ``during(phase)`` says it plainly."""

    abandons_night = True

    def __init__(self, message: str, shard: str = "", cause: str = "", detail: str = ""):
        super().__init__(message)
        self.shard, self.cause, self.detail = shard, cause, detail or message

    def during(self, phase: str) -> str:
        """``shard1 was lost during relive: it stopped answering (Connection closed by peer ...)``."""
        why = f"it stopped answering ({self.cause})" if self.cause else "it stopped answering"
        return f"{self.shard or 'a core shard'} was lost during {phase}: {why}"


def plain_cause(error: BaseException) -> str:
    """What broke, in the transport's words: the first line of ``error`` without gloo's
    ``[.../gloo/transport/tcp/pair.cc:534]`` (or NCCL's) prefix of where in its source."""
    import re

    text = str(error).strip()
    first = text.splitlines()[0] if text else type(error).__name__
    return re.sub(r"^(\[[^\]]*\]\s*)+", "", first).strip()[:160] or type(error).__name__


# ------------------------------------------------------------------ partition
def plan_bounds(layers: int, shares: Sequence[float], head_minimum: int = 0) -> List[int]:
    """Contiguous stages of ``layers`` in proportion to each process's share (measured
    throughput, or memory where nothing was measured): ``[0, k1, ..., layers]``. The head
    (the Spark, which also runs the rest of the brain) may keep fewer; every shard gets
    at least one layer."""
    stages = len(shares)
    if stages < 1 or layers < stages - 1 + head_minimum:
        raise PipelineError(f"{layers} layers cannot be cut into {stages} stages")
    total = float(sum(max(s, 0.0) for s in shares)) or float(stages)
    weights = [max(s, 0.0) / total for s in shares]
    bounds = [0]
    for index in range(stages - 1):
        ideal = round(sum(weights[:index + 1]) * layers)
        low = bounds[-1] + (head_minimum if index == 0 else 1)
        high = layers - (stages - 1 - index)
        bounds.append(int(min(max(ideal, low), high)))
    bounds.append(layers)
    return bounds


def chunk_sizes(rows: int, parts: int) -> List[int]:
    """Rows per micro-batch when ``rows`` are cut into ``parts`` (no more parts than rows),
    as ``torch.chunk`` cuts them."""
    return [len(c) for c in torch.arange(rows).chunk(max(min(parts, rows), 1))]


# ------------------------------------------------------------------ layers
def _apply(layer: nn.Module, x: torch.Tensor, keep, causal: bool, recompute: bool) -> torch.Tensor:
    hybrid = hasattr(layer, "plain")
    if recompute and x.requires_grad:
        if hybrid:
            return checkpoint(layer.plain, x, keep, use_reentrant=False)
        return checkpoint(layer, x, keep, causal, use_reentrant=False)
    return layer.plain(x, keep) if hybrid else layer(x, keep, causal)


def run_layers(layers: Sequence[nn.Module], x: torch.Tensor, keep, causal: bool,
               recompute: bool) -> torch.Tensor:
    """``x`` through ``layers`` in order (``keep``: the real tokens; ``recompute``:
    activation checkpointing per layer)."""
    for layer in layers:
        x = _apply(layer, x, keep, causal, recompute)
    return x


def build_layers(cfg, indices: Sequence[int]) -> nn.ModuleList:
    """The workspace's layers ``indices`` of a brain made from ``cfg``, built alone (not
    the whole stack): the block the workspace has, at the width it grew to."""
    from ..nn import CorticalBlock, HybridBlock, resize_feedforward
    from ..regions import donor

    if donor.enabled(cfg):
        layout = donor.plan(cfg)
        kinds = layout.kinds(layout.workspace)
        # A layer it grew is a copy of its last: the last one's kind.
        layers = [HybridBlock(layout.shape, kinds[min(i, len(kinds) - 1)]) for i in indices]
    elif getattr(cfg, "modern_blocks", True):
        layers = [CorticalBlock(cfg.model_dim, cfg.transformer_heads, getattr(cfg, "kv_heads", None),
                                dropout=cfg.dropout, rotary=True,
                                rope_theta=getattr(cfg, "rope_theta", 10_000.0),
                                depth=cfg.transformer_layers) for _ in indices]
    else:
        raise PipelineError("the legacy workspace (modern_blocks off) cannot be pipelined")
    holder = nn.Module()
    holder.layers = nn.ModuleList(layers)
    hidden = int(getattr(cfg, "workspace_ffn_hidden", 0) or 0)
    if hidden:
        resize_feedforward(holder, hidden)
    return holder.layers


def cut_workspace(model: nn.Module, keep: int) -> int:
    """Before a trainer is made of ``model``: its workspace keeps its first ``keep`` layers
    and the rest go (they are built on the core shards, ``CorePipeline.attach``). The
    trainer, its slow copy and its optimizer then never hold them. Returns how many went."""
    stack = model.prefrontal_cortex.workspace
    total = len(stack.layers)
    if not 1 <= keep <= total:
        raise PipelineError(f"the Spark keeps 1 to {total} of the workspace's layers, not {keep}")
    del stack.layers[keep:]
    stack.total_layers = total
    return total - keep


def _names(prefix: str, indices: Sequence[int], layers) -> Dict[str, torch.Tensor]:
    out = {}
    for index, layer in zip(indices, layers):
        for name, tensor in layer.state_dict().items():
            out[f"{prefix}.{index}.{name}"] = tensor
    return out


def _load(prefix: str, indices: Sequence[int], layers, state: Dict[str, torch.Tensor]) -> None:
    for index, layer in zip(indices, layers):
        mine = {k[len(f"{prefix}.{index}."):]: v for k, v in state.items()
                if k.startswith(f"{prefix}.{index}.")}
        layer.load_state_dict(mine)


def _param_names(indices: Sequence[int], layers) -> Dict[int, str]:
    names = {}
    for index, layer in zip(indices, layers):
        for name, param in layer.named_parameters():
            names[id(param)] = f"{WORKSPACE}.{index}.{name}"
    return names


def _on_device(state: dict, device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) and v.dim() else v) for k, v in state.items()}


def _cpu(state: dict) -> dict:
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in state.items()}


def snapshot_folder(device) -> Optional[Path]:
    """Where an undo point of a stage goes instead of memory: ``$HBP_SNAPSHOT_DIR`` (""
    for memory), else a file where the GPU's memory is the machine's (a second Spark),
    else memory — as the night's own undo points (``brain/agency/sleep.py``)."""
    chosen = os.environ.get("HBP_SNAPSHOT_DIR")
    if chosen is not None:
        return Path(chosen).expanduser() if chosen.strip() else None
    device = torch.device(device)
    if device.type != "cuda":
        return None
    try:
        unified = bool(getattr(torch.cuda.get_device_properties(device), "is_integrated", False))
    except Exception:  # noqa: BLE001
        return None
    return Path.home() / ".cache" / "hbp" / "snapshots" if unified else None


# ------------------------------------------------------------------ the wire
class Link:
    """Point-to-point tensors between the pipeline's processes. Every failure of the wire
    is a ``ShardLost`` naming the peer (``names``: rank to shard name)."""

    def __init__(self, group=None, device: Optional[torch.device] = None,
                 names: Optional[Dict[int, str]] = None):
        import torch.distributed as dist

        self.dist = dist
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        backend = dist.get_backend(group)
        self.device = device or (torch.device("cuda", torch.cuda.current_device())
                                 if backend == "nccl" else torch.device("cpu"))
        self.pending: List[object] = []
        self.sent = 0
        self.names = dict(names or {})

    def _peer(self, rank: int) -> int:
        return rank if self.group is None else self.dist.get_global_rank(self.group, rank)

    def who(self, rank: int) -> str:
        """The process at ``rank`` in words for an error: a shard's name on the Spark's
        side, the Spark on a shard's."""
        if self.rank != 0:
            return "the Spark" if rank == 0 else f"rank {rank}"
        name = self.names.get(rank)
        return f"core shard {name} (rank {rank})" if name else f"core shard rank {rank}"

    @contextlib.contextmanager
    def _wire(self, rank: Optional[int]):
        """Turn any failure of a send or receive with ``rank`` into ``ShardLost`` naming it
        (what was pending is dropped: the other side is gone)."""
        try:
            yield
        except ShardLost:
            raise
        except (RuntimeError, OSError, ConnectionError) as error:
            self.pending = []
            who = self.who(rank) if rank is not None else "a core shard"
            name = (self.names.get(rank) if self.rank == 0 else None) if rank is not None else None
            raise ShardLost(f"{who} stopped answering: {type(error).__name__}: "
                            f"{str(error).splitlines()[0][:200] if str(error) else ''}",
                            shard=name or who, cause=plain_cause(error),
                            detail=f"{who} stopped answering: {type(error).__name__}: {error}") from error

    # Tags name the streams (1 command headers, 2 activations and gradients, 3 blobs, 4
    # floats); gloo matches by them, NCCL ignores them. Nothing relies on them: both sides
    # make the same sends and receives in the same order.
    def send(self, tensor: torch.Tensor, dst: int, tag: int = 2) -> None:
        """Start sending ``tensor`` to ``dst`` (non-blocking); ``flush`` waits for it. The
        tensor is kept until then, as ``isend`` needs it alive."""
        tensor = tensor.detach().contiguous().to(self.device)
        self.sent += tensor.numel() * tensor.element_size()
        with self._wire(dst):
            self.pending.append((self.dist.isend(tensor, self._peer(dst), group=self.group, tag=tag),
                                 tensor, dst))

    def flush(self) -> None:
        """Wait until every pending send has gone."""
        pending, self.pending = self.pending, []
        for work, _, dst in pending:
            with self._wire(dst):
                work.wait()

    def recv(self, shape, dtype, src: int, tag: int = 2) -> torch.Tensor:
        """Receive a tensor of ``shape`` and ``dtype`` from ``src``, blocking until
        it arrives."""
        tensor = torch.empty(tuple(shape), dtype=dtype, device=self.device)
        with self._wire(src):
            self.dist.recv(tensor, self._peer(src), group=self.group, tag=tag)
        return tensor

    def send_header(self, values: Sequence[int], dst: int) -> None:
        """Send a command header (at most ``HEADER`` integers, zero-padded) and wait until
        it has gone."""
        header = torch.zeros(HEADER, dtype=torch.int64)
        header[:len(values)] = torch.tensor([int(v) for v in values], dtype=torch.int64)
        self.send(header, dst, tag=1)
        self.flush()

    def recv_header(self, src: int = 0) -> List[int]:
        """The next command header from ``src`` (the Spark, for a shard)."""
        return [int(v) for v in self.recv((HEADER,), torch.int64, src, tag=1).cpu()]

    def send_blob(self, obj, dst: int, spool: Optional[Path] = None) -> None:
        """``obj`` (tensors and plain values) as bytes, in pieces. ``spool``: serialised to
        a file there first, so the bytes are never all in memory beside the tensors."""
        if spool is None:
            buffer = io.BytesIO()
            torch.save(obj, buffer)
            data = buffer.getvalue()
            self.send(torch.tensor([len(data)], dtype=torch.int64), dst, tag=3)
            for start in range(0, len(data), CHUNK):
                piece = torch.frombuffer(bytearray(data[start:start + CHUNK]), dtype=torch.uint8)
                self.send(piece, dst, tag=3)
                self.flush()
            self.flush()
            return
        spool.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix="core-", suffix=".pt", dir=str(spool))
        os.close(handle)
        try:
            torch.save(obj, name)
            size = os.path.getsize(name)
            self.send(torch.tensor([size], dtype=torch.int64), dst, tag=3)
            with open(name, "rb") as source:
                while True:
                    data = source.read(CHUNK)
                    if not data:
                        break
                    self.send(torch.frombuffer(bytearray(data), dtype=torch.uint8), dst, tag=3)
                    self.flush()
            self.flush()
        finally:
            os.unlink(name)

    def recv_blob(self, src: int, spool: Optional[Path] = None):
        """What ``send_blob`` sent. ``spool``: written to a file there as it comes and read
        back mapped (the file is gone at once; the mapping stays until it is dropped), so
        the bytes and the tensors are never both in memory. Tensors and plain values only:
        what crosses is weights and moments, never code."""
        size = int(self.recv((1,), torch.int64, src, tag=3)[0])
        if spool is None:
            data = bytearray()
            while len(data) < size:
                piece = self.recv((min(CHUNK, size - len(data)),), torch.uint8, src, tag=3).cpu()
                data += piece.numpy().tobytes()
            return torch.load(io.BytesIO(bytes(data)), map_location="cpu", weights_only=True)
        spool.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix="core-", suffix=".pt", dir=str(spool))
        try:
            with os.fdopen(handle, "wb") as sink:
                done = 0
                while done < size:
                    piece = self.recv((min(CHUNK, size - done),), torch.uint8, src, tag=3).cpu()
                    sink.write(piece.numpy().tobytes())
                    done += piece.numel()
            return torch.load(name, map_location="cpu", weights_only=True, mmap=True)
        finally:
            os.unlink(name)

    def send_floats(self, values: Sequence[float], dst: int) -> None:
        """Send up to eight floats (zero-padded to eight) and wait until they have gone."""
        self.send(torch.tensor(list(values) + [0.0] * (8 - len(values)), dtype=torch.float64), dst, tag=4)
        self.flush()

    def recv_floats(self, src: int) -> List[float]:
        """The eight floats ``send_floats`` sent."""
        return [float(v) for v in self.recv((8,), torch.float64, src, tag=4).cpu()]


def _flags(grad, keep, causal, training, recompute, autocast) -> int:
    return (GRAD * grad) | (KEEP * keep) | (CAUSAL * causal) | (TRAINING * training) \
        | (RECOMPUTE * recompute) | (AUTOCAST * autocast)


def _autocast_state(device: torch.device) -> Tuple[bool, torch.dtype]:
    kind = device.type if device.type in ("cuda", "cpu") else "cpu"
    try:
        return torch.is_autocast_enabled(kind), torch.get_autocast_dtype(kind)
    except (TypeError, AttributeError):
        return False, torch.float32


# ------------------------------------------------------------------ the Spark's side
class _Pipelined(torch.autograd.Function):
    """The autograd node of the pipelined workspace on the Spark: its forward runs
    every stage, its backward sends the output's gradient back through them. ``anchor``
    is an input only so that autograd runs the backward even when nothing else here
    needs a gradient."""

    @staticmethod
    def forward(ctx, pipe, call, plan, x, keep, anchor):
        """Run the workspace through every stage (``CorePipeline._forward``), keeping this
        machine's micro-batches for the backward."""
        ctx.pipe, ctx.call = pipe, call
        with torch.enable_grad():
            return pipe._forward(call, plan, x, keep, grad=True)

    @staticmethod
    def backward(ctx, grad):
        """The gradient of the workspace's input, from the gradient of its output, through
        every stage (``CorePipeline._backward``)."""
        return None, None, None, ctx.pipe._backward(ctx.call, grad), None, None


class CorePipeline:
    """The Spark's side: the workspace with its later stages on the core shards."""

    def __init__(self, group=None, micro_batches: int = 2, device: Optional[torch.device] = None,
                 log=print, names: Optional[Dict[int, str]] = None):
        self.link = Link(group, device, names)
        if self.link.rank != 0:
            raise PipelineError("the Spark's side of the pipeline is rank 0")
        self.micro_batches = max(int(micro_batches), 1)
        self.log = log
        self.bounds: Optional[List[int]] = None
        self.calls: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.counter = 0
        self.installed = False
        self._anchor = torch.zeros((), requires_grad=True)
        self._stacks: Dict[int, nn.Module] = {}
        #: Each stage's share of the layers when the stages are cut again (``recut``): its
        #: room, as the machines' budget measured it (equal shares until one is given).
        self.shares: Optional[List[float]] = None
        #: Where a gathered stage is written on its way into a checkpoint (None: memory).
        self.spool: Optional[Path] = None
        #: A backward reached the shards and no step or clear followed it yet.
        self.dirty = False
        #: Parts of the brain on the shards beside the workspace's layers (``remote.RemoteParts``).
        self.parts = None
        self.growths: Dict[int, dict] = {}
        self._ids = 0
        self._held: Dict[int, bool] = {}            # undo points the shards keep: alive?
        self._dead: List[int] = []                  # dropped on this side, still kept there

    @property
    def stages(self) -> int:
        """How many processes the pipeline has: the Spark and its shards."""
        return self.link.world

    @property
    def anchor(self) -> torch.Tensor:
        """A scalar the pipelined workspace's autograd node takes as an input: asking for
        its gradient runs the shards' backward even when nothing on this machine is asked
        for (a layer a growth added on a shard is trained that way)."""
        return self._anchor

    @property
    def layers(self) -> int:
        """Workspace layers across every stage (0 when not installed)."""
        return int(self.bounds[-1]) if self.bounds else 0

    def describe(self) -> str:
        """Which layers are on which machine, in words."""
        if not self.bounds:
            return "the workspace on this machine alone"
        names = self.link.names
        parts = [f"layers {a}-{b - 1} on {'this machine' if i == 0 else (names.get(i) or f'core shard {i}')}"
                 for i, (a, b) in enumerate(zip(self.bounds, self.bounds[1:])) if b > a]
        return "the workspace pipelined: " + "; ".join(parts)

    def _next(self) -> int:
        self._ids += 1
        return self._ids

    def _each(self, command: Sequence[int]) -> None:
        for rank in range(1, self.stages):
            self.link.send_header(list(command), rank)

    def _set_layers(self, total: int) -> None:
        self.bounds[-1] = int(total)
        stack = self._stacks.get(ONLINE)
        if stack is not None:
            stack.total_layers = int(total)

    # -------------------------------------------------------------- placing
    def _blob(self, trainer, indices: Sequence[int], online, target, moments) -> dict:
        model_state = _names(WORKSPACE, indices, online)
        return {"cfg": asdict(trainer.cfg), "indices": list(indices),
                "model": {k: v.detach().cpu() for k, v in model_state.items()},
                "target": ({k: v.detach().cpu() for k, v in _names(TARGET_WORKSPACE, indices, target).items()}
                           if target is not None else {}),
                "moments": {n: _cpu(moments[n]) for n in model_state if n in moments},
                "optimizer": getattr(trainer, "optimizer_name", ""),
                "lr": trainer.cfg.learning_rate, "weight_decay": trainer.cfg.weight_decay}

    def _hook(self, trainer, bounds: Sequence[int]) -> None:
        stack = trainer.model.prefrontal_cortex.workspace
        target = trainer.target["prefrontal_cortex"].workspace if "prefrontal_cortex" in trainer.target else None
        self._stacks = {ONLINE: stack, **({TARGET: target} if target is not None else {})}
        for which, module in self._stacks.items():
            module.forward = self._forward_for(module, which)
        self.bounds = [int(b) for b in bounds]
        stack.total_layers = self.bounds[-1]
        self.installed = True
        trainer.core_pipeline = self
        self.log(f"[core] {self.describe()}")

    def _check_bounds(self, bounds: Sequence[int], layers: int) -> List[int]:
        bounds = [int(b) for b in bounds]
        if len(bounds) != self.stages + 1 or bounds[0] != 0 or bounds[-1] != layers or \
                any(b > a for a, b in zip(bounds[1:], bounds)) or \
                any(b - a < 1 for a, b in zip(bounds[1:], bounds[2:])):
            raise PipelineError(f"bounds {bounds} do not cut {layers} layers into {self.stages} stages")
        return bounds

    def install(self, trainer, bounds: Sequence[int]) -> None:
        """Hand the shards their layers (weights, slow copies, Adam moments by name) and
        run the workspace through them from now on."""
        from ..optim import detach_parameters

        if self.installed:
            raise PipelineError("already installed; uninstall first")
        stack = trainer.model.prefrontal_cortex.workspace
        target = trainer.target["prefrontal_cortex"].workspace if "prefrontal_cortex" in trainer.target else None
        layers = len(stack.layers)
        bounds = self._check_bounds(bounds, layers)
        if trainer.amp_dtype == torch.float16:
            raise PipelineError("fp16 needs one loss scale across machines, which is not built")
        names = {id(p): n for n, p in trainer.model.named_parameters()}
        moments = {names[id(p)]: state for p, state in trainer.optimizer.state.items() if id(p) in names}
        for rank in range(1, self.stages):
            indices = list(range(bounds[rank], bounds[rank + 1]))
            mine = nn.ModuleList(stack.layers[i] for i in indices)
            theirs = nn.ModuleList(target.layers[i] for i in indices) if target is not None else None
            self.link.send_header([LOAD], rank)
            self.link.send_blob(self._blob(trainer, indices, mine, theirs, moments), rank)
        remote = [p for i in range(bounds[1], layers) for p in stack.layers[i].parameters()]
        detach_parameters(trainer, remote)
        del stack.layers[bounds[1]:]
        if target is not None:
            del target.layers[bounds[1]:]
        self._hook(trainer, bounds)

    def attach(self, trainer, bounds: Sequence[int]) -> None:
        """For a trainer made of a brain cut before it (``cut_workspace``): each shard
        builds its layers itself, and ``load_stages`` gives them their weights, slow copy
        and moments from the checkpoint by name. Nothing of the shards' layers is ever on
        this machine."""
        if self.installed:
            raise PipelineError("already installed; uninstall first")
        stack = trainer.model.prefrontal_cortex.workspace
        total = int(getattr(stack, "total_layers", 0) or len(stack.layers))
        bounds = self._check_bounds(bounds, total)
        if len(stack.layers) != bounds[1]:
            raise PipelineError(f"this machine holds {len(stack.layers)} layers; the cut gives it {bounds[1]}")
        if trainer.amp_dtype == torch.float16:
            raise PipelineError("fp16 needs one loss scale across machines, which is not built")
        for rank in range(1, self.stages):
            self.link.send_header([LOAD], rank)
            self.link.send_blob({"cfg": asdict(trainer.cfg), "empty": True,
                                 "indices": list(range(bounds[rank], bounds[rank + 1])),
                                 "optimizer": getattr(trainer, "optimizer_name", ""),
                                 "lr": trainer.cfg.learning_rate,
                                 "weight_decay": trainer.cfg.weight_decay}, rank)
        self._hook(trainer, bounds)

    def load_stages(self, trainer, checkpoint: dict) -> int:
        """Each shard's layers from ``checkpoint`` (a whole brain's, as ``save`` writes it):
        weights, slow copy and Adam moments by name, taken out of it so the rest loads here
        as one machine's would. Parts of the brain on the shards (``remote.py``: ``self.parts``) get
        theirs too. Returns the tensors sent."""
        parts = getattr(self, "parts", None)
        sent = parts.load(checkpoint) if parts is not None else 0
        if not self.installed:
            return sent
        model = checkpoint.get("model") or {}
        target = checkpoint.get("target") or {}
        saved_names = checkpoint.get("optimizer_names")
        state = (checkpoint.get("optimizer") or {}).get("state") or {}
        by_name: Dict[str, dict] = {}
        if saved_names and state:
            flat = [n for group in saved_names for n in group]
            by_name = {flat[int(i)]: s for i, s in state.items() if int(i) < len(flat)}
        elif state:
            self.log("[core] the checkpoint has no optimizer names: the shards' moments restart")
        mine = range(self.bounds[1])
        for rank in range(1, self.stages):
            indices = range(self.bounds[rank], self.bounds[rank + 1])
            prefixes = tuple(f"{WORKSPACE}.{i}." for i in indices)
            targets = tuple(f"{TARGET_WORKSPACE}.{i}." for i in indices)
            blob = {"model": {k: v for k, v in model.items() if k.startswith(prefixes)},
                    "target": {k: v for k, v in target.items() if k.startswith(targets)},
                    "moments": {k: v for k, v in by_name.items() if k.startswith(prefixes)}}
            sent += len(blob["model"]) + len(blob["target"])
            self.link.send_header([RELOAD], rank)
            self.link.send_blob(blob, rank)
        # What the shards hold is not this machine's to load.
        here = tuple(f"{WORKSPACE}.{i}." for i in mine)
        ws = f"{WORKSPACE}."
        tws = f"{TARGET_WORKSPACE}."
        for key in [k for k in model if k.startswith(ws) and not k.startswith(here)]:
            del model[key]
        here_target = tuple(f"{TARGET_WORKSPACE}.{i}." for i in mine)
        for key in [k for k in target if k.startswith(tws) and not k.startswith(here_target)]:
            del target[key]
        return sent

    def uninstall(self, trainer) -> None:
        """Bring every shard's layers back (weights, slow copies, moments): the workspace
        whole on this machine again — before it grows, or to go back to one machine."""
        from ..optim import adopt_moments, attach_parameters

        if not self.installed:
            return
        gathered = self.gather()
        stack, target = self._stacks[ONLINE], self._stacks.get(TARGET)
        for module in self._stacks.values():
            module.__dict__.pop("forward", None)
        stack.__dict__.pop("total_layers", None)
        device, dtype = trainer.device, trainer.cfg.torch_dtype
        new_params: List[nn.Parameter] = []
        moments: Dict[str, dict] = {}
        for rank in range(1, self.stages):
            blob = gathered[rank]
            indices = list(blob["indices"])
            online = build_layers(trainer.cfg, indices).to(device=device, dtype=dtype)
            _load(WORKSPACE, indices, online, blob["model"])
            for layer in online:
                stack.layers.append(layer)
                new_params += [p for p in layer.parameters() if p.requires_grad]
            if target is not None:
                copy_ = build_layers(trainer.cfg, indices).to(device=device, dtype=dtype)
                _load(TARGET_WORKSPACE, indices, copy_, blob["target"])
                for layer in copy_:
                    for param in layer.parameters():
                        param.requires_grad_(False)
                    target.layers.append(layer)
            moments.update(blob["moments"])
        attach_parameters(trainer, new_params)
        names = {id(p): n for n, p in trainer.model.named_parameters()}
        for param in new_params:
            state = moments.get(names.get(id(param), ""))
            if state:
                trainer.optimizer.state[param] = _on_device(state, param.device)
        adopt_moments(trainer.optimizer)
        for rank in range(1, self.stages):
            self.link.send_header([RELEASE], rank)
        self.installed = False
        self.bounds = None
        trainer.core_pipeline = None
        self.log("[core] the workspace is whole on this machine")

    def repartition(self, trainer, bounds: Sequence[int]) -> None:
        """New stages (after growth): gather, then cut again."""
        self.uninstall(trainer)
        self.install(trainer, bounds)

    def grow(self, trainer, kinds: Sequence[str] = ("deepen",), shares: Optional[Sequence[float]] = None,
             budget=None, seed: int = 0) -> List[object]:
        """Grow the split workspace by gathering it: whole here, grown as one machine grows
        it, cut again in proportion to ``shares`` — for a workspace this machine can hold
        whole (``train.py``). A night grows it where it is instead (``brain/growth/ops.py``
        across machines, then ``recut``)."""
        from ..growth import ops

        old = list(self.bounds or [])
        if shares is None and old:
            shares = [b - a for a, b in zip(old, old[1:])]
        self.uninstall(trainer)
        grown = []
        try:
            for kind in kinds:
                grown.append(ops.grow(trainer, kind, budget=budget, seed=seed))
        finally:
            layers = len(trainer.model.prefrontal_cortex.workspace.layers)
            self.install(trainer, plan_bounds(layers, shares or [1.0] * self.stages))
        return grown

    def gather(self, spool: Optional[Path] = None) -> Dict[int, dict]:
        """Every shard's state (``Stage.state``: layers, slow copy, moments, the names of
        its optimizer's groups), by rank. ``spool``: each comes through a file there."""
        out = {}
        for rank in range(1, self.stages):
            self.link.send_header([GATHER, 1 if spool is not None else 0], rank)
            out[rank] = self.link.recv_blob(rank, spool=spool)
        return out

    def whole_state(self, trainer):
        """Model, slow copy and optimizer state of the whole brain in the single-machine
        layout (the optimizer's groups by name: ``optimizer_names``), for a checkpoint.
        With ``spool`` set, each shard's part comes through a file and stays mapped."""
        from .assemble import merge_optimizer_states

        gathered = self.gather(self.spool)
        model_state = trainer.model.state_dict()
        target_state = trainer.target.state_dict()
        names = [list(g) for g in trainer._group_names]
        parts = [(trainer._group_names, trainer.optimizer.state_dict())]
        extra_state: Dict[str, dict] = {}
        extra_names: List[List[str]] = [[] for _ in names]
        for rank in sorted(gathered):
            blob = gathered[rank]
            model_state.update(blob["model"])
            target_state.update(blob["target"])
            for index, group in enumerate(blob["names"]):
                extra_names[index] += list(group)
            for name, state in blob["moments"].items():
                extra_state[name] = state
        whole = [n + e for n, e in zip(names, extra_names)]
        merged = merge_optimizer_states(parts, whole)
        flat = [n for group in whole for n in group]
        for index, name in enumerate(flat):
            if name in extra_state:
                merged["state"][index] = extra_state[name]
        return model_state, target_state, merged, whole

    # -------------------------------------------------------------- re-cutting
    def plan(self, layers: Optional[int] = None) -> List[int]:
        """Where the stages would cut ``layers`` (now: as many as it has) by ``shares``."""
        layers = self.layers if layers is None else int(layers)
        return plan_bounds(layers, self.shares or [1.0] * self.stages, head_minimum=1)

    def recut(self, trainer, bounds: Optional[Sequence[int]] = None, log=None) -> Optional[List[int]]:
        """Cut the stages again at ``bounds`` (by default ``plan()``): one whole layer at a
        time moves to a neighbouring stage — its weights, slow copy and moments, through
        this machine when both stages are shards. Nothing is computed differently. Not
        while an undo point is held or a growth is being tried (both name the layers where
        they are). Returns the new bounds, or None when nothing moved."""
        log = log or self.log
        if not self.installed:
            return None
        bounds = self._check_bounds(bounds if bounds is not None else self.plan(), self.layers)
        if bounds == self.bounds:
            return None
        self._forget_dead()
        if any(self._held.values()):
            log("[core] the stages are not cut again while an undo point is held")
            return None
        if any(g.get("trial") for g in self.growths.values()):
            log("[core] the stages are not cut again while a growth is being tried")
            return None
        if bounds[1] < 1:
            raise PipelineError("this machine keeps at least one layer")
        current = list(self.bounds)
        while current != bounds:
            moved = False
            for edge in range(1, self.stages):
                left, right = edge - 1, edge
                if current[edge] > bounds[edge] and current[edge] - current[left] > 1:
                    self._move(trainer, left, right)
                    current[edge] -= 1
                    moved = True
                elif current[edge] < bounds[edge] and current[edge + 1] - current[edge] > 1:
                    self._move(trainer, right, left)
                    current[edge] += 1
                    moved = True
            if not moved:
                raise PipelineError(f"cannot move from {current} to {bounds}")
            self.bounds = list(current)
        log(f"[core] cut again: {self.describe()}")
        return list(self.bounds)

    def _move(self, trainer, source: int, dest: int) -> None:
        """One layer from stage ``source`` to its neighbour ``dest`` (the last layer of the
        left one to the front of the right one, or the other way)."""
        side_out = LAST if dest > source else FIRST
        side_in = FIRST if dest > source else LAST
        blob = self._give_local(trainer) if source == 0 else self._give_remote(source, side_out)
        if dest == 0:
            self._take_local(trainer, blob)
        else:
            blob["cfg"] = asdict(trainer.cfg)
            self.link.send_header([TAKE, side_in], dest)
            self.link.send_blob(blob, dest)

    def _give_remote(self, rank: int, side: int) -> dict:
        self.link.send_header([GIVE, 1, side], rank)
        return self.link.recv_blob(rank)

    def _give_local(self, trainer) -> dict:
        """Take this machine's last workspace layer out (its weights, slow copy and moments,
        as a blob) and out of the trainer's optimizer, to move it to stage 1.
        ``PipelineError`` when it is the only layer here."""
        from ..optim import detach_parameters

        stack, target = self._stacks[ONLINE], self._stacks.get(TARGET)
        index = len(stack.layers) - 1
        if index < 1:
            raise PipelineError("this machine keeps at least one layer")
        layer = stack.layers[index]
        names = {id(p): n for n, p in trainer.model.named_parameters()}
        moments = {names[id(p)]: trainer.optimizer.state[p] for p in layer.parameters()
                   if id(p) in names and p in trainer.optimizer.state}
        blob = self._blob(trainer, [index], [layer], [target.layers[index]] if target is not None else None,
                          moments)
        detach_parameters(trainer, list(layer.parameters()))
        del stack.layers[index]
        if target is not None:
            del target.layers[index]
        return blob

    def _take_local(self, trainer, blob: dict) -> None:
        """Append the layer in ``blob`` to this machine's workspace (it must be the
        next index), with its slow copy, and give its parameters and moments to the
        trainer's optimizer."""
        from ..optim import adopt_moments, attach_parameters

        stack, target = self._stacks[ONLINE], self._stacks.get(TARGET)
        indices = list(blob["indices"])
        if indices != [len(stack.layers)]:
            raise PipelineError(f"layer {indices} does not follow this machine's {len(stack.layers)}")
        device, dtype = trainer.device, trainer.cfg.torch_dtype
        online = build_layers(trainer.cfg, indices).to(device=device, dtype=dtype)
        _load(WORKSPACE, indices, online, blob["model"])
        stack.layers.append(online[0])
        if target is not None:
            replica = build_layers(trainer.cfg, indices).to(device=device, dtype=dtype)
            _load(TARGET_WORKSPACE, indices, replica, blob["target"])
            for param in replica.parameters():
                param.requires_grad_(False)
            target.layers.append(replica[0])
        params = [p for p in online[0].parameters() if p.requires_grad]
        attach_parameters(trainer, params)
        names = {id(p): n for n, p in trainer.model.named_parameters()}
        for param in params:
            state = blob["moments"].get(names.get(id(param), ""))
            if state:
                trainer.optimizer.state[param] = _on_device(state, param.device)
        adopt_moments(trainer.optimizer)

    # -------------------------------------------------------------- growing where it is
    def grow_deepen(self) -> int:
        """The last stage appends a copy of the last layer with its outputs at zero (the
        identity, ``ops.identity_block``), its slow copy and its parameters in its
        optimizer; tried until ``settle_growth``. Returns the growth's id."""
        ident = self._next()
        rank = self.stages - 1
        self.link.send_header([GROW, ident, DEEPEN], rank)
        self.link.recv_floats(rank)
        self.growths[ident] = {"kind": "deepen", "trial": True, "ranks": [rank], "restarted": 0}
        self._set_layers(self.layers + 1)
        return ident

    def grow_widen(self, units: int, seed: int, noise: float) -> int:
        """Every shard widens its layers' feed-forwards by ``units``, drawn as one machine
        draws them (``ops.Widening`` with the earlier layers' draws dropped); tried beside
        each until ``settle_growth`` folds them in."""
        ident = self._next()
        for rank in range(1, self.stages):
            self.link.send_header([GROW, ident, WIDEN, int(units), int(seed)], rank)
            self.link.send_floats([float(noise)], rank)
            self.link.recv_floats(rank)
        self.growths[ident] = {"kind": "widen", "trial": True,
                               "ranks": list(range(1, self.stages)), "restarted": 0}
        return ident

    def settle_growth(self, ident: int) -> None:
        """Make a growth that was being tried permanent on every stage that has it, adding
        up the tensors whose moments had to restart."""
        growth = self.growths.get(ident)
        if growth is None or not growth["trial"]:
            return
        for rank in growth["ranks"]:
            self.link.send_header([SETTLE, ident], rank)
            growth["restarted"] += int(self.link.recv_floats(rank)[0])
        growth["trial"] = False

    def restarted(self, ident: int) -> int:
        """Tensors whose moments restarted when growth ``ident`` settled."""
        return int((self.growths.get(ident) or {}).get("restarted", 0))

    def undo_growth(self, ident: int) -> None:
        """Take growth ``ident`` back on every stage that has it (a deepening's layer is
        removed from the layer count too)."""
        growth = self.growths.pop(ident, None)
        if growth is None:
            return
        for rank in growth["ranks"]:
            self.link.send_header([UNDO, ident], rank)
            self.link.recv_floats(rank)
        if growth["kind"] == "deepen":
            self._set_layers(self.layers - 1)

    def lesion_growth(self, ident: int, on: bool) -> None:
        """Silence growth ``ident`` on its stages (``on``) or let it compute again; nothing
        is waited for."""
        growth = self.growths.get(ident)
        if growth is None:
            return
        for rank in growth["ranks"]:
            self.link.send_header([LESION, ident, int(bool(on))], rank)

    def trying(self) -> bool:
        """Whether any growth is still being tried."""
        return any(g["trial"] for g in self.growths.values())

    def trial_norm(self) -> float:
        """The squared norm of the gradients of what the shards are trying (a growth not
        yet settled), after a backward that reached them."""
        total = 0.0
        for rank in range(1, self.stages):
            self.link.send_header([TRIAL_NORM], rank)
            total += self.link.recv_floats(rank)[0]
        return total

    def trial_step(self, coefficient: float, learning_rates: Sequence[float]) -> None:
        """A step of only what the shards are trying (``moments_step``): its gradients
        scaled by the clip's coefficient over everything trained, the rest's dropped;
        the schedule and the slow copy do not move."""
        # One float message is eight values: the coefficient, the count and at most six
        # rates.
        rates = list(learning_rates)[:6]
        for rank in range(1, self.stages):
            self.link.send_header([TRIAL_STEP], rank)
            self.link.send_floats([coefficient, len(rates), *rates], rank)
        self.calls.clear()
        self.dirty = False

    # -------------------------------------------------------------- undo points
    def _forget_dead(self) -> None:
        dead = list(self._dead)
        del self._dead[:]                    # the same list the handles' finalizers append to
        for token in dead:
            self._each([FORGET, token])
            self._held.pop(token, None)

    def hold(self) -> object:
        """An undo point on every shard (its layers and their slow copy, as the night's
        own undo points hold this machine's): a handle for ``restore``. When the handle is
        dropped the shards drop theirs, the next time the pipeline is used."""
        self._forget_dead()
        token = self._next()
        self._each([HOLD, token])
        self._held[token] = True

        class Point:
            pass

        point = Point()
        point.token = token
        dead = self._dead

        def dropped(token=token, held=self._held):
            held[token] = False
            dead.append(token)

        weakref.finalize(point, dropped)
        return point

    def restore(self, point) -> None:
        """Put every shard's layers and slow copy back as they were at undo
        point ``point``."""
        self._each([RESTORE, int(point.token)])

    # -------------------------------------------------------------- running
    def _forward_for(self, stack: nn.Module, which: int):
        """The ``forward`` that replaces the workspace stack's (``which``: the online stack
        or the slow copy's): the same signature, with the layers on the shards run through
        the pipeline. With a gradient needed (the online stack, training) it goes through
        the autograd node; otherwise it runs without one."""
        hybrid = hasattr(stack, "causal")

        def forward(src, mask=None, src_key_padding_mask=None, is_causal=False):
            if mask is not None:
                raise NotImplementedError("the pipelined workspace takes is_causal, not a mask")
            keep = None if src_key_padding_mask is None else ~src_key_padding_mask.bool()
            x = src
            if getattr(stack, "entry", None) is not None:
                x = stack.entry(x)
            plan = {"which": which, "stack": stack, "causal": bool(hybrid or is_causal),
                    "training": stack.training,
                    "recompute": bool(getattr(stack, "gradient_checkpointing", False)) and stack.training}
            local = list(stack.parameters())
            grad = torch.is_grad_enabled() and which == ONLINE and (
                x.requires_grad or any(p.requires_grad for p in local))
            self.counter += 1
            if grad:
                return _Pipelined.apply(self, self.counter, plan, x, keep, self._anchor)
            with torch.no_grad():
                return self._forward(self.counter, plan, x, keep, grad=False)
        return forward

    def _forward(self, call: int, plan: dict, x: torch.Tensor, keep, grad: bool) -> torch.Tensor:
        """One pass of the workspace: tell every shard the call's shape and flags (and the
        real tokens), run this machine's layers on each micro-batch and send it on, and
        receive the last stage's outputs. Returns the workspace's output; with ``grad``,
        this machine's inputs and outputs per micro-batch are kept for ``_backward``."""
        link, stages = self.link, self.stages
        rows, length, width = x.shape
        sizes = chunk_sizes(rows, self.micro_batches)
        dtype = x.dtype
        amp, amp_dtype = _autocast_state(x.device)
        flags = _flags(grad, keep is not None, plan["causal"], plan["training"],
                       plan["recompute"], amp)
        for rank in range(1, stages):
            link.send_header([FORWARD, call, len(sizes), rows, length, width, DTYPES.index(dtype),
                              flags, plan["which"], DTYPES.index(amp_dtype) if amp_dtype in DTYPES else 0],
                             rank)
            if keep is not None:
                for piece in keep.split(sizes):
                    link.send(piece.to(torch.uint8), rank)
        layers = list(plan["stack"].layers)
        kept: List[Tuple[torch.Tensor, torch.Tensor]] = []
        keeps = keep.split(sizes) if keep is not None else [None] * len(sizes)
        # Each micro-batch goes on to stage 1 as soon as this machine's layers are through
        # it, so stage 1 works on it while this machine runs the next.
        for piece, keep_m in zip(x.split(sizes), keeps):
            leaf = piece.detach().requires_grad_(grad)
            with torch.set_grad_enabled(grad):
                out = run_layers(layers, leaf, keep_m, plan["causal"], plan["recompute"] and grad)
            if stages > 1:
                link.send(out.to(dtype), 1)
            kept.append((leaf, out))
        if stages > 1:
            outs = [link.recv((size, length, width), dtype, stages - 1) for size in sizes]
        else:
            outs = [out.detach() for _, out in kept]
        link.flush()
        if grad:
            self.calls[call] = kept
        return torch.cat([o.to(x.device) for o in outs], 0).to(dtype)

    def _backward(self, call: int, grad: torch.Tensor) -> torch.Tensor:
        """The backward of call ``call``: send the output's gradient to the last stage,
        receive the gradient at stage 1's input per micro-batch, and run it back through
        this machine's layers. Returns the gradient of the workspace's input."""
        link, stages = self.link, self.stages
        kept = self.calls.pop(call)
        self.dirty = True
        sizes = [leaf.shape[0] for leaf, _ in kept]
        for rank in range(1, stages):
            link.send_header([BACKWARD, call, len(sizes)], rank)
        pieces = grad.split(sizes)
        if stages > 1:
            for piece in pieces:
                link.send(piece.to(kept[0][0].dtype), stages - 1)
        grads = []
        for index, (leaf, out) in enumerate(kept):
            incoming = (link.recv(out.shape, leaf.dtype, 1).to(out.device) if stages > 1
                        else pieces[index])
            if out.requires_grad:
                torch.autograd.backward(out, incoming.to(out.dtype))
                grads.append(leaf.grad if leaf.grad is not None else torch.zeros_like(leaf))
            else:
                grads.append(incoming.to(leaf.dtype))
        link.flush()
        return torch.cat(grads, 0)

    # -------------------------------------------------------------- the step
    def squared_norm(self) -> float:
        """The shards' squared gradient norm, summed: their part of the global clip."""
        total = 0.0
        for rank in range(1, self.stages):
            self.link.send_header([NORM], rank)
            total += self.link.recv_floats(rank)[0]
        return total

    def step(self, coefficient: float, learning_rates: Sequence[float], momentum: float) -> None:
        """Every shard steps: its gradients scaled by the global clip's coefficient, the
        schedule's learning rates, and its part of the slow copy pulled by ``momentum``."""
        # One float message is eight values: the coefficient, the momentum, the count and at
        # most five rates.
        rates = list(learning_rates)[:5]
        for rank in range(1, self.stages):
            self.link.send_header([STEP], rank)
            self.link.send_floats([coefficient, momentum, len(rates), *rates], rank)
        self.calls.clear()
        self.dirty = False

    def zero_grad(self) -> None:
        """The shards' gradients dropped (a backward that reached them and was not a step's:
        a pass that asked for some gradients only); what they keep for a backward stays."""
        self._each([ZERO])
        self.dirty = False

    def clear(self) -> None:
        """Drop the calls kept for a backward, here and on every shard, and the
        shards' gradients."""
        self.calls.clear()
        self._each([CLEAR])
        self.dirty = False

    def gradients(self) -> Dict[str, torch.Tensor]:
        """The shards' current gradients by name (for checking against one machine)."""
        out = {}
        for rank in range(1, self.stages):
            self.link.send_header([GRADS], rank)
            out.update(self.link.recv_blob(rank))
        return out

    def measure(self) -> List[Dict[str, float]]:
        """What each shard has and holds now: its device's memory (total, free), the
        parameters and layers of its stage, whether it is a GPU and whether its memory
        is the machine's."""
        out = []
        for rank in range(1, self.stages):
            self.link.send_header([MEASURE], rank)
            total, free, params, gpu, unified, layers = self.link.recv_floats(rank)[:6]
            out.append({"rank": rank, "name": self.link.names.get(rank, f"rank {rank}"),
                        "total": total, "free": None if free < 0 else free, "parameters": int(params),
                        "gpu": bool(gpu), "unified": bool(unified), "layers": int(layers),
                        "first": self.bounds[rank] if self.bounds else None})
        return out

    def stop(self) -> None:
        """Tell every shard to stop serving (their process groups end with it)."""
        for rank in range(1, self.stages):
            self.link.send_header([STOP], rank)

    def close(self) -> None:
        """Every shard told to stop (those still there), and the group ended."""
        import torch.distributed as dist

        try:
            self.stop()
        except ShardLost:
            pass
        finally:
            if dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except Exception:  # noqa: BLE001 — a group a lost shard left behind
                    pass


# ------------------------------------------------------------------ a shard's side
class Stage:
    """A core shard's part: its layers, their slow copy, their optimizer."""

    def __init__(self, blob: dict, device: torch.device):
        from ..config import Config
        from ..optim import build_optimizer, parameter_groups

        fields = set(Config.__dataclass_fields__)
        self.cfg = Config(**{k: v for k, v in blob["cfg"].items() if k in fields})
        self.indices = list(blob["indices"])
        self.device = device
        dtype = self.cfg.torch_dtype
        self.layers = build_layers(self.cfg, self.indices).to(device=device, dtype=dtype)
        if blob.get("model"):
            _load(WORKSPACE, self.indices, self.layers, blob["model"])
        self.target = build_layers(self.cfg, self.indices).to(device=device, dtype=dtype)
        if blob.get("target"):
            _load(TARGET_WORKSPACE, self.indices, self.target, blob["target"])
        else:
            self.target.load_state_dict(self.layers.state_dict())
        for param in self.target.parameters():
            param.requires_grad_(False)
        holder = nn.Module()
        holder.layers = self.layers
        groups = parameter_groups(holder, float(blob["weight_decay"]))
        prefer = "8bit" in str(blob.get("optimizer", "")).lower()
        self.optimizer, self.optimizer_name = build_optimizer(groups, float(blob["lr"]),
                                                              float(blob["weight_decay"]), prefer)
        self.calls: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.snapshots: Dict[int, object] = {}
        self.growths: Dict[int, dict] = {}
        self.silenced: set = set()
        self.restarted = self.adopt(blob.get("moments") or {})

    # -------------------------------------------------------------- the optimizer
    def params(self) -> List[nn.Parameter]:
        """Every parameter in the stage's optimizer."""
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    def names(self) -> Dict[int, str]:
        """Each of its parameters' name in the single-machine brain, by ``id``."""
        return _param_names(self.indices, self.layers)

    def attach(self, params) -> None:
        """Add parameters to the optimizer: weights to the first group (with decay), biases
        and norms to the second."""
        params = [p for p in params if p.requires_grad]
        groups = self.optimizer.param_groups
        groups[0]["params"].extend(p for p in params if p.ndim > 1)
        groups[1 if len(groups) > 1 else 0]["params"].extend(p for p in params if p.ndim <= 1)

    def detach(self, params) -> None:
        """Take parameters out of the optimizer, with their moments."""
        gone = {id(p) for p in params}
        for group in self.optimizer.param_groups:
            group["params"] = [p for p in group["params"] if id(p) not in gone]
        for param in params:
            self.optimizer.state.pop(param, None)

    def adopt(self, moments: Dict[str, dict]) -> int:
        """Moments by name, in this optimizer's own form whatever backend wrote them
        (``adopt_moments``). Returns how many could not be read and restart."""
        from ..optim import adopt_moments

        names = self.names()
        by_name = {names[id(p)]: p for p in self.params() if id(p) in names}
        for name, state in moments.items():
            param = by_name.get(name)
            if param is not None and state:
                self.optimizer.state[param] = _on_device(dict(state), self.device)
        _, dropped = adopt_moments(self.optimizer)
        return dropped

    def reload(self, blob: dict) -> None:
        """Load weights, slow copy and moments from a checkpoint's part (``load_stages``).
        With no slow copy given, the copy starts as the weights; moments are replaced."""
        if blob.get("model"):
            _load(WORKSPACE, self.indices, self.layers, blob["model"])
        if blob.get("target"):
            _load(TARGET_WORKSPACE, self.indices, self.target, blob["target"])
        elif blob.get("model"):
            self.target.load_state_dict(self.layers.state_dict())
        self.optimizer.state.clear()
        self.restarted = self.adopt(blob.get("moments") or {})

    def state(self) -> dict:
        """Its layers, slow copy and moments by name, and its optimizer groups' names: what
        ``gather`` returns."""
        names = self.names()
        return {"indices": self.indices,
                "model": {k: v.detach().cpu() for k, v in _names(WORKSPACE, self.indices, self.layers).items()},
                "target": {k: v.detach().cpu() for k, v in
                           _names(TARGET_WORKSPACE, self.indices, self.target).items()},
                "moments": {names[id(p)]: _cpu(state)
                            for p, state in self.optimizer.state.items() if id(p) in names},
                "names": [[names[id(p)] for p in group["params"]] for group in self.optimizer.param_groups]}

    # -------------------------------------------------------------- running
    def forward(self, link: Link, header: List[int]) -> None:
        """Run this stage's layers (or their slow copy) on each micro-batch as it arrives
        from the previous stage, and send each on (the last stage sends back to the
        Spark). Layers being lesioned are skipped. With a gradient, inputs and outputs are
        kept for ``backward``."""
        _, call, parts, rows, length, width, dtype_code, flags, which, amp_code = header[:10]
        dtype = DTYPES[dtype_code]
        grad = bool(flags & GRAD) and which == ONLINE
        layers = self.layers if which == ONLINE else self.target
        layers.train(bool(flags & TRAINING))
        running = ([layer for layer in layers if id(layer) not in self.silenced]
                   if which == ONLINE else list(layers))
        sizes = chunk_sizes(rows, parts)
        keeps = ([link.recv((s, length), torch.uint8, 0).bool() for s in sizes] if flags & KEEP
                 else [None] * len(sizes))
        prev = link.rank - 1
        # The last stage hands its output back to the Spark (rank 0).
        after = (link.rank + 1) % link.world
        kept = []
        for size, keep in zip(sizes, keeps):
            x = link.recv((size, length, width), dtype, prev)
            x.requires_grad_(grad)
            with torch.set_grad_enabled(grad), (
                    torch.autocast(device_type=self.device.type, dtype=DTYPES[amp_code])
                    if flags & AUTOCAST else contextlib.nullcontext()):
                out = run_layers(running, x, keep, bool(flags & CAUSAL), bool(flags & RECOMPUTE) and grad)
            link.send(out.to(dtype), after)
            if grad:
                kept.append((x, out))
        link.flush()
        if grad:
            self.calls[call] = kept

    def backward(self, link: Link, header: List[int]) -> None:
        """The backward of a call: per micro-batch, receive the gradient of this stage's
        output from the next stage (the Spark, for the last), run it back through the
        layers, and send the gradient of the input to the previous stage."""
        call = header[1]
        kept = self.calls.pop(call)
        prev = link.rank - 1
        after = (link.rank + 1) % link.world
        for x, out in kept:
            incoming = link.recv(out.shape, x.dtype, after)
            if out.requires_grad:
                torch.autograd.backward(out, incoming.to(out.dtype))
            link.send(x.grad if x.grad is not None else torch.zeros_like(x), prev)
        link.flush()

    def squared_norm(self, params=None) -> float:
        """The squared gradient norm of ``params`` (default: all of its own)."""
        return float(sum(float(p.grad.detach().float().pow(2).sum()) for p in (params or self.params())
                         if p.grad is not None))

    @torch.no_grad()
    def step(self, coefficient: float, momentum: float, rates: Sequence[float]) -> None:
        """Scale the gradients by the global clip's ``coefficient``, set the schedule's
        learning rates, step the optimizer, and pull the slow copy toward the weights by
        ``1 - momentum`` (buffers are copied)."""
        for param in self.params():
            if param.grad is not None and coefficient < 1.0:
                param.grad.mul_(coefficient)
        for group, rate in zip(self.optimizer.param_groups, rates):
            group["lr"] = rate
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        pairs = list(zip(self.target.parameters(), self.layers.parameters()))
        if pairs:
            torch._foreach_lerp_([t for t, _ in pairs], [o.detach() for _, o in pairs], 1.0 - momentum)
        for target, online in zip(self.target.buffers(), self.layers.buffers()):
            target.copy_(online)
        self.calls.clear()

    # -------------------------------------------------------------- what a growth tries
    def trial_params(self) -> List[nn.Parameter]:
        """The parameters of growths still being tried."""
        out = []
        for growth in self.growths.values():
            if growth["trial"]:
                out += list(growth["params"])
        return out

    @torch.no_grad()
    def trial_step(self, coefficient: float, rates: Sequence[float]) -> None:
        """Step only the parameters of growths being tried (every other gradient is
        dropped); the slow copy does not move."""
        trying = {id(p) for p in self.trial_params()}
        for param in self.params():
            if id(param) not in trying:
                param.grad = None
            elif param.grad is not None and coefficient < 1.0:
                param.grad.mul_(coefficient)
        for group, rate in zip(self.optimizer.param_groups, rates):
            group["lr"] = rate
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.calls.clear()

    def grow(self, ident: int, kind: int, units: int = 0, seed: int = 0, noise: float = 1e-2) -> int:
        """Grow this stage as one machine would: ``DEEPEN`` appends an identity copy of its
        last layer (the last stage only), ``WIDEN`` widens every layer's feed-forward by
        ``units`` with the draws a single machine makes, skipping those of the layers before
        this stage. The growth is tried until ``settle``. Returns the parameters added."""
        from ..growth import ops

        if kind == DEEPEN:
            block = ops.identity_block(self.layers[-1])
            replica = copy.deepcopy(block)
            for param in replica.parameters():
                param.requires_grad_(False)
            self.layers.append(block)
            self.target.append(replica)
            self.indices.append(self.indices[-1] + 1)
            params = [p for p in block.parameters() if p.requires_grad]
            self.attach(params)
            self.growths[ident] = {"kind": DEEPEN, "trial": True, "params": params, "block": block,
                                   "replica": replica}
            return sum(p.numel() for p in params)
        ffns = [ops._swiglu(layer) for layer in self.layers]
        replicas = [ops._swiglu(layer) for layer in self.target]
        widening = ops.Widening(ffns, replicas, lambda: self.optimizer, self.attach, self.detach,
                                units, seed, noise, skip=self.indices[0])
        self.growths[ident] = {"kind": WIDEN, "trial": True, "params": list(widening.params),
                               "widening": widening}
        return sum(p.numel() for p in widening.params)

    def settle(self, ident: int) -> int:
        """Make growth ``ident`` permanent (a widening is folded into the feed-forwards);
        returns how many tensors' moments restarted."""
        growth = self.growths.get(ident)
        if growth is None:
            return 0
        growth["trial"] = False
        if growth["kind"] == WIDEN:
            growth["widening"].settle()
            hidden = growth["widening"].hidden + growth["widening"].units
            self.cfg.workspace_ffn_hidden = hidden
            return growth["widening"].restarted
        return 0

    def undo(self, ident: int) -> None:
        """Take growth ``ident`` back: a deepening's layer removed (it must still be the
        last), a widening's units narrowed away."""
        growth = self.growths.pop(ident, None)
        if growth is None:
            return
        self._lesion(growth, False)
        if growth["kind"] == DEEPEN:
            if self.layers[-1] is not growth["block"]:
                raise PipelineError("the layer that grew is no longer this stage's last")
            del self.layers[-1]
            del self.target[-1]
            self.indices.pop()
            self.detach(growth["params"])
        else:
            growth["widening"].undo()
            self.cfg.workspace_ffn_hidden = growth["widening"].hidden

    def _lesion(self, growth: dict, on: bool) -> None:
        if growth["kind"] == DEEPEN:
            (self.silenced.add if on else self.silenced.discard)(id(growth["block"]))
            return
        held = growth.get("lesioned")
        if on and held is None:
            growth["lesioned"] = growth["widening"].lesion()
            growth["lesioned"].__enter__()
        elif not on and held is not None:
            held.__exit__(None, None, None)
            growth["lesioned"] = None

    def lesion(self, ident: int, on: bool) -> None:
        """Silence growth ``ident`` (``on``) or let it compute again."""
        growth = self.growths.get(ident)
        if growth is not None:
            self._lesion(growth, on)

    # -------------------------------------------------------------- moving layers
    def give(self, count: int, side: int) -> dict:
        """Take ``count`` layers off one end (``side``: ``FIRST`` or ``LAST``) with their
        slow copy and moments, to move to a neighbour; a stage keeps at least one layer, and
        nothing moves while a growth is tried."""
        if count >= len(self.layers):
            raise PipelineError("a stage keeps at least one layer")
        if any(g["trial"] for g in self.growths.values()):
            raise PipelineError("a layer does not move while a growth is being tried")
        where = list(range(len(self.layers) - count, len(self.layers))) if side == LAST else list(range(count))
        indices = [self.indices[i] for i in where]
        online = [self.layers[i] for i in where]
        target = [self.target[i] for i in where]
        names = self.names()
        params = [p for layer in online for p in layer.parameters()]
        blob = {"indices": indices,
                "model": {k: v.detach().cpu() for k, v in _names(WORKSPACE, indices, online).items()},
                "target": {k: v.detach().cpu() for k, v in _names(TARGET_WORKSPACE, indices, target).items()},
                "moments": {names[id(p)]: _cpu(self.optimizer.state[p]) for p in params
                            if id(p) in names and p in self.optimizer.state}}
        self.detach(params)
        for i in sorted(where, reverse=True):
            del self.layers[i]
            del self.target[i]
            del self.indices[i]
        self.growths = {k: g for k, g in self.growths.items()
                        if not (g["kind"] == DEEPEN and any(g["block"] is layer for layer in online))}
        return blob

    def take(self, blob: dict, side: int) -> None:
        """Add the layers in ``blob`` at one end (``side``), with their slow copy and
        moments; their indices must join this stage's."""
        from ..config import Config

        fields = set(Config.__dataclass_fields__)
        if blob.get("cfg"):
            self.cfg = Config(**{k: v for k, v in blob["cfg"].items() if k in fields})
        indices = list(blob["indices"])
        expected = ([self.indices[0] - len(indices) + i for i in range(len(indices))] if side == FIRST
                    else [self.indices[-1] + 1 + i for i in range(len(indices))])
        if indices != expected:
            raise PipelineError(f"layers {indices} do not join this stage's {self.indices}")
        dtype = self.cfg.torch_dtype
        online = build_layers(self.cfg, indices).to(device=self.device, dtype=dtype)
        _load(WORKSPACE, indices, online, blob["model"])
        target = build_layers(self.cfg, indices).to(device=self.device, dtype=dtype)
        _load(TARGET_WORKSPACE, indices, target, blob["target"])
        for param in target.parameters():
            param.requires_grad_(False)
        if side == FIRST:
            for i, (a, b) in enumerate(zip(online, target)):
                self.layers.insert(i, a)
                self.target.insert(i, b)
            self.indices = indices + self.indices
        else:
            for a, b in zip(online, target):
                self.layers.append(a)
                self.target.append(b)
            self.indices = self.indices + indices
        self.attach([p for layer in online for p in layer.parameters()])
        self.adopt(blob.get("moments") or {})

    # -------------------------------------------------------------- undo points
    def hold(self, token: int) -> None:
        """Keep an undo point under ``token``: its layers and slow copy, in a file where the
        machine's memory is the GPU's (``snapshot_folder``), else in CPU memory."""
        folder = snapshot_folder(self.device)
        state = {"model": _names(WORKSPACE, self.indices, self.layers),
                 "target": _names(TARGET_WORKSPACE, self.indices, self.target)}
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(prefix="core-undo-", suffix=".pt", dir=str(folder))
            os.close(handle)
            torch.save(state, name)
            self.snapshots[token] = Path(name)
        else:
            self.snapshots[token] = {part: {k: v.detach().to("cpu", copy=True) for k, v in values.items()}
                                     for part, values in state.items()}

    def restore(self, token: int) -> None:
        """Put the layers and slow copy back as undo point ``token`` held them."""
        held = self.snapshots[token]
        state = torch.load(held, map_location="cpu", weights_only=True, mmap=True) if isinstance(held, Path) \
            else held
        with torch.no_grad():
            for prefix, layers, values in ((WORKSPACE, self.layers, state["model"]),
                                           (TARGET_WORKSPACE, self.target, state["target"])):
                _load(prefix, self.indices, layers, values)

    def forget(self, token: int) -> None:
        """Drop undo point ``token`` (and its file)."""
        held = self.snapshots.pop(token, None)
        if isinstance(held, Path):
            held.unlink(missing_ok=True)

    def measure(self) -> List[float]:
        """Its device's memory (total, free or -1 when unknown), its parameters,
        whether it is a GPU and unified, and its layer count: the six floats
        ``MEASURE`` answers with."""
        from ..growth.budget import device_memory

        memory = device_memory(self.device)
        params = sum(p.numel() for p in self.layers.parameters())
        free = memory.get("free")
        return [float(memory["total"]), -1.0 if free is None else float(free), float(params),
                float(bool(memory.get("gpu"))), float(bool(memory.get("unified"))), float(len(self.layers))]

    def gradients(self) -> Dict[str, torch.Tensor]:
        """Its gradients by name, on the CPU."""
        names = self.names()
        return {names[id(p)]: p.grad.detach().cpu() for p in self.params() if p.grad is not None}


def serve(group=None, device: Optional[torch.device] = None, log=print,
          spool: Optional[Path] = None) -> None:
    """A core shard's loop: do what the Spark says until it says stop."""
    from ..growth.budget import device_memory

    from . import remote

    link = Link(group, device)
    if link.rank == 0:
        raise PipelineError("rank 0 is the Spark's side; a shard has a rank of 1 or more")
    stage: Optional[Stage] = None
    # Parts of the brain beside (or instead of) workspace layers: regions, other stacks' layers
    # (``remote.py``); every step, undo point and gathering covers both.
    parts: Optional[remote.ShardParts] = None
    here = link.device if device is None else device
    while True:
        header = link.recv_header(0)
        command = header[0]
        if command == STOP:
            break
        if command in remote.COMMANDS:
            parts = remote.serve_part(link, header, parts, here)
            continue
        if stage is None and parts is not None and command != LOAD:
            _parts_only(link, header, parts, spool, here)
            continue
        if command == LOAD:
            stage = Stage(link.recv_blob(0), here)
            log(f"[core shard {link.rank}] workspace layers {stage.indices[0]}-{stage.indices[-1]} "
                f"({sum(p.numel() for p in stage.params()) / 1e6:.1f}M parameters, {stage.optimizer_name})"
                + (f"; {stage.restarted} tensors' moments restarted (unreadable here)" if stage.restarted else ""))
            continue
        if command == RELEASE:
            stage = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        if command == MEASURE and stage is None:
            memory = device_memory(here)
            free = memory.get("free")
            link.send_floats([float(memory["total"]), -1.0 if free is None else float(free), 0.0,
                              float(bool(memory.get("gpu"))), float(bool(memory.get("unified"))), 0.0], 0)
            continue
        if stage is None:
            raise PipelineError(f"command {command} before any layers were loaded")
        if command == FORWARD:
            stage.forward(link, header)
        elif command == BACKWARD:
            stage.backward(link, header)
        elif command == NORM:
            link.send_floats([stage.squared_norm() + (parts.squared_norm() if parts else 0.0)], 0)
        elif command == STEP:
            values = link.recv_floats(0)
            stage.step(values[0], values[1], values[3:3 + int(values[2])])
            if parts is not None:
                parts.step(values[0], values[1], values[3:3 + int(values[2])])
        elif command == ZERO:
            stage.optimizer.zero_grad(set_to_none=True)
            if parts is not None:
                parts.zero()
        elif command == CLEAR:
            stage.optimizer.zero_grad(set_to_none=True)
            stage.calls.clear()
            if parts is not None:
                parts.clear()
        elif command == TRIAL_NORM:
            link.send_floats([stage.squared_norm(stage.trial_params()) if stage.trial_params() else 0.0], 0)
        elif command == TRIAL_STEP:
            values = link.recv_floats(0)
            stage.trial_step(values[0], values[2:2 + int(values[1])])
            if parts is not None:
                parts.clear()                     # only what a growth tries steps
        elif command == GATHER:
            link.send_blob(remote.merged(stage.state(), parts.state() if parts else None), 0,
                           spool=spool if header[1] else None)
        elif command == GRADS:
            link.send_blob({**stage.gradients(), **(parts.gradients() if parts else {})}, 0)
        elif command == RELOAD:
            stage.reload(link.recv_blob(0))
            if stage.restarted:
                log(f"[core shard {link.rank}] {stage.restarted} tensors' moments restarted (unreadable here)")
        elif command == HOLD:
            stage.hold(header[1])
            if parts is not None:
                parts.hold(header[1], snapshot_folder(here))
        elif command == RESTORE:
            stage.restore(header[1])
            if parts is not None:
                parts.restore(header[1])
        elif command == FORGET:
            stage.forget(header[1])
            if parts is not None:
                parts.forget(header[1])
        elif command == GROW:
            noise = link.recv_floats(0)[0] if header[2] == WIDEN else 0.0
            count = stage.grow(header[1], header[2], header[3], header[4], noise)
            link.send_floats([float(count)], 0)
        elif command == SETTLE:
            link.send_floats([float(stage.settle(header[1]))], 0)
        elif command == UNDO:
            stage.undo(header[1])
            link.send_floats([0.0], 0)
        elif command == LESION:
            stage.lesion(header[1], bool(header[2]))
        elif command == GIVE:
            link.send_blob(stage.give(header[1], header[2]), 0)
        elif command == TAKE:
            stage.take(link.recv_blob(0), header[1])
        elif command == MEASURE:
            link.send_floats(stage.measure(), 0)
        else:
            raise PipelineError(f"unknown command {command}")


def _parts_only(link: Link, header: List[int], parts, spool: Optional[Path], here) -> None:
    """A command to a shard that holds parts of the brain and no workspace layer (``remote.py``): the
    step's, an undo point's, a gathering's, as the workspace stage answers them."""
    from ..growth.budget import device_memory
    from . import remote

    command = header[0]
    if command == NORM:
        link.send_floats([parts.squared_norm()], 0)
    elif command == STEP:
        values = link.recv_floats(0)
        parts.step(values[0], values[1], values[3:3 + int(values[2])])
    elif command in (ZERO,):
        parts.zero()
    elif command in (CLEAR, TRIAL_STEP):
        if command == TRIAL_STEP:
            link.recv_floats(0)
        parts.clear()
    elif command == TRIAL_NORM:
        link.send_floats([0.0], 0)
    elif command == GATHER:
        link.send_blob(remote.merged(None, parts.state()), 0, spool=spool if header[1] else None)
    elif command == GRADS:
        link.send_blob(parts.gradients(), 0)
    elif command == HOLD:
        parts.hold(header[1], snapshot_folder(here))
    elif command == RESTORE:
        parts.restore(header[1])
    elif command == FORGET:
        parts.forget(header[1])
    elif command == MEASURE:
        memory = device_memory(here)
        free = memory.get("free")
        link.send_floats([float(memory["total"]), -1.0 if free is None else float(free), parts.measure(),
                          float(bool(memory.get("gpu"))), float(bool(memory.get("unified"))), 0.0], 0)
    elif command == RELEASE:
        pass
    else:
        raise PipelineError(f"command {command} to a shard that holds no workspace layers")


def squared_norm(params) -> float:
    """The squared gradient norm of ``params``, each in float32."""
    return float(sum(float(p.grad.detach().float().pow(2).sum()) for p in params if p.grad is not None))


def clip_coefficient(max_norm: float, total: float) -> float:
    """The global clip's scale for a gradient of norm ``total``: at most 1, and 0 for a
    non-finite norm (the step then changes nothing through its gradients)."""
    return min(max_norm / (total + 1e-6), 1.0) if math.isfinite(total) else 0.0


# ------------------------------------------------------------------ starting it
def start_core(trainer, names: Sequence[str], link: str, networks: Sequence[str], *,
               registry=None, micro_batches: int = 2, bounds: Optional[Sequence[int]] = None,
               allow_loopback: bool = False, timeout: float = 600.0, port: Optional[int] = None,
               store_port: Optional[int] = None, log=print) -> CorePipeline:
    """The Spark's side of a run with core shards: admit the named, enrolled shards over
    TLS-PSK, start the group on the core link, prove the token (``open_core``), and cut the
    workspace — in proportion to each process's memory (the Spark at half its own: it also runs
    the rest of the brain), or at ``bounds``."""
    pipe = open_core(names, link, networks, registry=registry, micro_batches=micro_batches,
                     allow_loopback=allow_loopback, timeout=timeout, port=port, store_port=store_port, log=log)
    layers = len(trainer.model.prefrontal_cortex.workspace.layers)
    if bounds is None:
        from ..growth.budget import device_memory

        mine = float(device_memory(trainer.device)["total"]) * 0.5
        bounds = plan_bounds(layers, [mine] + [s.memory or mine for s in pipe.admitted])
    pipe.install(trainer, bounds)
    return pipe


def open_core(names: Sequence[str], link: str, networks: Sequence[str], *, registry=None,
              micro_batches: int = 2, allow_loopback: bool = False, timeout: float = 600.0,
              port: Optional[int] = None, store_port: Optional[int] = None, log=print) -> CorePipeline:
    """The Spark's side of the core link, nothing placed yet: the named, enrolled shards admitted
    over TLS-PSK, the group started on the core link and the token proved. The workspace's layers
    (``install``) or any part of the brain (``remote.attach``) may then go to the shards."""
    from ..distributed.devices import Registry
    from . import corelink

    door = corelink.CoreDoor(registry or Registry(), names, link, networks,
                             port=port or corelink.CORE_PORT, store_port=store_port or corelink.STORE_PORT,
                             allow_loopback=allow_loopback, log=log).open()
    log(f"[core] waiting for {', '.join(names)} on {door.host}:{door.port} (TLS-PSK)")
    try:
        shards = door.admit(timeout)
        import torch.cuda

        backend = "nccl" if torch.cuda.is_available() else "gloo"
        store, token = door.assign(backend)
        corelink.init(0, len(shards) + 1, store, token, door.link, networks, backend,
                      allow_loopback=allow_loopback, timeout=timeout)
    finally:
        door.close()
    pipe = CorePipeline(micro_batches=micro_batches, log=log,
                        names={rank: shard.name for rank, shard in enumerate(shards, start=1)})
    pipe.admitted = list(shards)
    return pipe


def run_shard(code: str, spark: str, link: str, networks: Sequence[str], *,
              allow_loopback: bool = False, port: Optional[int] = None, log=print,
              forever: bool = False, status: Optional[Path] = None,
              spool: Optional[Path] = None) -> None:
    """A core shard: admitted over TLS-PSK, then serving its layers on the core link.
    ``forever``: the service's way — it waits at the Spark's door (``./hbp check``'s probes
    are answered there), serves a night, and goes back to waiting; ``status``: where it
    says what it is doing (``./hbp check`` on this machine reads it)."""
    import time

    import torch.distributed as dist

    from ..growth.budget import device_memory
    from . import corelink

    corelink.check_link(link, networks, allow_loopback)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    memory = device_memory(device)
    port = port or corelink.CORE_PORT
    note = corelink.ShardStatus(status, spark=spark, link=link, memory=memory) if status else None
    while True:
        log(f"[core shard] knocking at {spark}:{port} as an enrolled device")
        if note:
            note.update(state="waiting at the Spark's door")
        try:
            memory = device_memory(device)            # what is free now, as it knocks
            assigned = corelink.knock(code, spark, link, port=port, memory=float(memory["total"]),
                                      gpu=bool(memory.get("gpu")), unified=bool(memory.get("unified")),
                                      free=memory.get("free"), timeout=None if forever else 600.0)
        except (OSError, corelink.LinkRefused) as error:
            if not forever:
                raise
            log(f"[core shard] {type(error).__name__}: {error}; knocking again")
            if note:
                note.update(state="refused or unreachable", error=f"{type(error).__name__}: {error}")
            time.sleep(5.0)
            continue
        if assigned.get("probe"):
            if note:
                note.update(state="probed by the Spark", probe=assigned["probe"])
            log(f"[core shard] probed by the Spark: {assigned['probe']}")
            if not forever:
                return
            continue
        if note:
            note.update(state="serving", rank=assigned["rank"], world=assigned["world"])
        try:
            corelink.init(assigned["rank"], assigned["world"], assigned["store"], assigned["token"], link,
                          networks, assigned["backend"], allow_loopback=allow_loopback)
            log(f"[core shard] rank {assigned['rank']} of {assigned['world']} on the core link; serving")
            serve(device=device if assigned["backend"] == "nccl" else None, log=log, spool=spool)
            if note:
                note.update(state="served a night", served=time.time())
        except Exception as error:  # noqa: BLE001 — the Spark ended or lost the night
            log(f"[core shard] the night ended: {type(error).__name__}: {error}")
            if note:
                note.update(state="the night ended early", error=f"{type(error).__name__}: {error}")
            if not forever:
                raise
        finally:
            if dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except Exception:  # noqa: BLE001
                    pass
        if not forever:
            return
