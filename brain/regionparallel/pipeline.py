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

**Held equal to one machine** (``tests/test_core_pipeline.py``, two gloo processes on
this CPU): the loss, every gradient on both sides and the weights after the step are the
single-process step's within float tolerance — before and after a growth step, which
gathers the stack back (``uninstall``), grows it as one machine would, and cuts it again
(``install`` with new bounds: re-partition after growth). Micro-batches change only the
order of float sums. Dropout draws on a shard are its own (the same distribution, not
the same numbers), as with the senses split off.

**Saved whole.** A checkpoint is the single-machine checkpoint: the shards' layers, their
slow copies and their Adam moments gathered by parameter name (``whole_state``), so the
brain loads on one machine with nothing converted, and a split run loads it and hands each
shard its part.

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
import io
import math
from dataclasses import asdict
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# Commands, from the Spark (rank 0) to each shard.
FORWARD, BACKWARD, NORM, STEP, LOAD, GATHER, RELEASE, STOP, CLEAR, GRADS = range(1, 11)
HEADER = 12
DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
ONLINE, TARGET = 0, 1
GRAD, KEEP, CAUSAL, TRAINING, RECOMPUTE, AUTOCAST = 1, 2, 4, 8, 16, 32
WORKSPACE = "prefrontal_cortex.workspace.layers"
TARGET_WORKSPACE = "modules_.prefrontal_cortex.workspace.layers"


class PipelineError(RuntimeError):
    pass


# ------------------------------------------------------------------ partition
def plan_bounds(layers: int, shares: Sequence[float], head_minimum: int = 0) -> List[int]:
    """Contiguous stages of ``layers`` in proportion to each process's share (measured
    throughput, or memory where nothing was measured): ``[0, k1, ..., layers]``. The head
    (the Spark, which also runs the rest of the brain) may keep fewer; every shard gets
    at least one layer."""
    stages = len(shares)
    if stages < 1 or layers < stages - 1:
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
        layers = [HybridBlock(layout.shape, kinds[i]) for i in indices]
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


def _names(prefix: str, indices: Sequence[int], layers: nn.ModuleList) -> Dict[str, torch.Tensor]:
    out = {}
    for index, layer in zip(indices, layers):
        for name, tensor in layer.state_dict().items():
            out[f"{prefix}.{index}.{name}"] = tensor
    return out


def _load(prefix: str, indices: Sequence[int], layers: nn.ModuleList, state: Dict[str, torch.Tensor]) -> None:
    for index, layer in zip(indices, layers):
        mine = {k[len(f"{prefix}.{index}."):]: v for k, v in state.items()
                if k.startswith(f"{prefix}.{index}.")}
        layer.load_state_dict(mine)


def _param_names(indices: Sequence[int], layers: nn.ModuleList) -> Dict[int, str]:
    names = {}
    for index, layer in zip(indices, layers):
        for name, param in layer.named_parameters():
            names[id(param)] = f"{WORKSPACE}.{index}.{name}"
    return names


# ------------------------------------------------------------------ the wire
class Link:
    """Point-to-point tensors between the pipeline's processes."""

    def __init__(self, group=None, device: Optional[torch.device] = None):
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

    def _peer(self, rank: int) -> int:
        return rank if self.group is None else self.dist.get_global_rank(self.group, rank)

    def send(self, tensor: torch.Tensor, dst: int, tag: int = 2) -> None:
        tensor = tensor.detach().contiguous().to(self.device)
        self.sent += tensor.numel() * tensor.element_size()
        self.pending.append((self.dist.isend(tensor, self._peer(dst), group=self.group, tag=tag), tensor))

    def flush(self) -> None:
        for work, _ in self.pending:
            work.wait()
        self.pending = []

    def recv(self, shape, dtype, src: int, tag: int = 2) -> torch.Tensor:
        tensor = torch.empty(tuple(shape), dtype=dtype, device=self.device)
        self.dist.recv(tensor, self._peer(src), group=self.group, tag=tag)
        return tensor

    def send_header(self, values: Sequence[int], dst: int) -> None:
        header = torch.zeros(HEADER, dtype=torch.int64)
        header[:len(values)] = torch.tensor([int(v) for v in values], dtype=torch.int64)
        self.send(header, dst, tag=1)
        self.flush()

    def recv_header(self, src: int = 0) -> List[int]:
        return [int(v) for v in self.recv((HEADER,), torch.int64, src, tag=1).cpu()]

    def send_blob(self, obj, dst: int) -> None:
        buffer = io.BytesIO()
        torch.save(obj, buffer)
        data = torch.frombuffer(bytearray(buffer.getvalue()), dtype=torch.uint8)
        self.send(torch.tensor([data.numel()], dtype=torch.int64), dst, tag=3)
        self.send(data, dst, tag=3)
        self.flush()

    def recv_blob(self, src: int):
        size = int(self.recv((1,), torch.int64, src, tag=3)[0])
        data = self.recv((size,), torch.uint8, src, tag=3).cpu()
        # Tensors and plain values only: what crosses is weights and moments, never code.
        return torch.load(io.BytesIO(data.numpy().tobytes()), map_location="cpu", weights_only=True)

    def send_floats(self, values: Sequence[float], dst: int) -> None:
        self.send(torch.tensor(list(values) + [0.0] * (8 - len(values)), dtype=torch.float64), dst, tag=4)
        self.flush()

    def recv_floats(self, src: int) -> List[float]:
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
    @staticmethod
    def forward(ctx, pipe, call, plan, x, keep, anchor):
        ctx.pipe, ctx.call = pipe, call
        with torch.enable_grad():
            return pipe._forward(call, plan, x, keep, grad=True)

    @staticmethod
    def backward(ctx, grad):
        return None, None, None, ctx.pipe._backward(ctx.call, grad), None, None


class CorePipeline:
    """The Spark's side: the workspace with its later stages on the core shards."""

    def __init__(self, group=None, micro_batches: int = 2, device: Optional[torch.device] = None,
                 log=print):
        self.link = Link(group, device)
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

    @property
    def stages(self) -> int:
        return self.link.world

    def describe(self) -> str:
        if not self.bounds:
            return "the workspace on this machine alone"
        parts = [f"layers {a}-{b - 1} on {'this machine' if i == 0 else f'core shard {i}'}"
                 for i, (a, b) in enumerate(zip(self.bounds, self.bounds[1:])) if b > a]
        return "the workspace pipelined: " + "; ".join(parts)

    # -------------------------------------------------------------- placing
    def install(self, trainer, bounds: Sequence[int]) -> None:
        """Hand the shards their layers (weights, slow copies, Adam moments by name) and
        run the workspace through them from now on."""
        from ..optim import detach_parameters

        if self.installed:
            raise PipelineError("already installed; uninstall first")
        stack = trainer.model.prefrontal_cortex.workspace
        target = trainer.target["prefrontal_cortex"].workspace if "prefrontal_cortex" in trainer.target else None
        layers = len(stack.layers)
        bounds = [int(b) for b in bounds]
        if len(bounds) != self.stages + 1 or bounds[0] != 0 or bounds[-1] != layers or \
                any(b > a for a, b in zip(bounds[1:], bounds)) or \
                any(b - a < 1 for a, b in zip(bounds[1:], bounds[2:])):
            raise PipelineError(f"bounds {bounds} do not cut {layers} layers into {self.stages} stages")
        if trainer.amp_dtype == torch.float16:
            raise PipelineError("fp16 needs one loss scale across machines, which is not built")
        names = {id(p): n for n, p in trainer.model.named_parameters()}
        moments = {names[id(p)]: state for p, state in trainer.optimizer.state.items() if id(p) in names}
        cfg = asdict(trainer.cfg)
        for rank in range(1, self.stages):
            indices = list(range(bounds[rank], bounds[rank + 1]))
            mine = nn.ModuleList(stack.layers[i] for i in indices)
            theirs = nn.ModuleList(target.layers[i] for i in indices) if target is not None else None
            model_state = _names(WORKSPACE, indices, mine)
            blob = {"cfg": cfg, "indices": indices, "model": {k: v.cpu() for k, v in model_state.items()},
                    "target": ({k: v.cpu() for k, v in _names(TARGET_WORKSPACE, indices, theirs).items()}
                               if theirs is not None else {}),
                    "moments": {n: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in moments[n].items()}
                                for n in model_state if n in moments},
                    "optimizer": getattr(trainer, "optimizer_name", ""),
                    "lr": trainer.cfg.learning_rate, "weight_decay": trainer.cfg.weight_decay}
            self.link.send_header([LOAD], rank)
            self.link.send_blob(blob, rank)
        remote = [p for i in range(bounds[1], layers) for p in stack.layers[i].parameters()]
        detach_parameters(trainer, remote)
        del stack.layers[bounds[1]:]
        if target is not None:
            del target.layers[bounds[1]:]
        self._stacks = {ONLINE: stack, **({TARGET: target} if target is not None else {})}
        for which, module in self._stacks.items():
            module.forward = self._forward_for(module, which)
        self.bounds = bounds
        self.installed = True
        trainer.core_pipeline = self
        self.log(f"[core] {self.describe()}")

    def uninstall(self, trainer) -> None:
        """Bring every shard's layers back (weights, slow copies, moments): the workspace
        whole on this machine again — before it grows, or to go back to one machine."""
        from ..optim import attach_parameters

        if not self.installed:
            return
        gathered = self.gather()
        stack, target = self._stacks[ONLINE], self._stacks.get(TARGET)
        for module in self._stacks.values():
            module.__dict__.pop("forward", None)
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
                copy = build_layers(trainer.cfg, indices).to(device=device, dtype=dtype)
                _load(TARGET_WORKSPACE, indices, copy, blob["target"])
                for layer in copy:
                    for param in layer.parameters():
                        param.requires_grad_(False)
                    target.layers.append(layer)
            moments.update(blob["moments"])
        attach_parameters(trainer, new_params)
        names = {id(p): n for n, p in trainer.model.named_parameters()}
        for param in new_params:
            state = moments.get(names.get(id(param), ""))
            if state:
                trainer.optimizer.state[param] = {k: (v.to(param.device) if torch.is_tensor(v) and v.dim() else v)
                                                  for k, v in state.items()}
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
        """Grow the split workspace: gather it whole, grow it as one machine grows it
        (``brain/growth/ops.py``: function-preserving, inside the budget), and cut it again
        in proportion to ``shares`` (the stages' as before when not given)."""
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

    def gather(self) -> Dict[int, dict]:
        out = {}
        for rank in range(1, self.stages):
            self.link.send_header([GATHER], rank)
            out[rank] = self.link.recv_blob(rank)
        return out

    def whole_state(self, trainer):
        """Model, slow copy and optimizer state of the whole brain in the single-machine
        layout (the optimizer's groups by name: ``optimizer_names``), for a checkpoint."""
        from .assemble import merge_optimizer_states

        gathered = self.gather()
        model_state = trainer.model.state_dict()
        target_state = trainer.target.state_dict()
        names = [list(g) for g in trainer._group_names]
        parts = [(trainer._group_names, trainer.optimizer.state_dict())]
        extra_state: Dict[int, dict] = {}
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

    # -------------------------------------------------------------- running
    def _forward_for(self, stack: nn.Module, which: int):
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
        link, stages = self.link, self.stages
        kept = self.calls.pop(call)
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
        total = 0.0
        for rank in range(1, self.stages):
            self.link.send_header([NORM], rank)
            total += self.link.recv_floats(rank)[0]
        return total

    def step(self, coefficient: float, learning_rates: Sequence[float], momentum: float) -> None:
        """Every shard steps: its gradients scaled by the global clip's coefficient, the
        schedule's learning rates, and its part of the slow copy pulled by ``momentum``."""
        rates = list(learning_rates)[:5]
        for rank in range(1, self.stages):
            self.link.send_header([STEP], rank)
            self.link.send_floats([coefficient, momentum, len(rates), *rates], rank)
        self.calls.clear()

    def clear(self) -> None:
        self.calls.clear()
        for rank in range(1, self.stages):
            self.link.send_header([CLEAR], rank)

    def gradients(self) -> Dict[str, torch.Tensor]:
        """The shards' current gradients by name (for checking against one machine)."""
        out = {}
        for rank in range(1, self.stages):
            self.link.send_header([GRADS], rank)
            out.update(self.link.recv_blob(rank))
        return out

    def stop(self) -> None:
        for rank in range(1, self.stages):
            self.link.send_header([STOP], rank)


# ------------------------------------------------------------------ a shard's side
class Stage:
    """A core shard's part: its layers, their slow copy, their optimizer."""

    def __init__(self, blob: dict, device: torch.device):
        from ..config import Config
        from ..optim import build_optimizer, parameter_groups

        fields = set(Config.__dataclass_fields__)
        self.cfg = Config(**{k: v for k, v in blob["cfg"].items() if k in fields})
        self.indices = list(blob["indices"])
        dtype = self.cfg.torch_dtype
        self.layers = build_layers(self.cfg, self.indices).to(device=device, dtype=dtype)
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
        names = _param_names(self.indices, self.layers)
        self.names = [[names[id(p)] for p in group["params"]] for group in self.optimizer.param_groups]
        by_name = {names[id(p)]: p for group in self.optimizer.param_groups for p in group["params"]}
        restarted = 0
        if prefer == ("8bit" in self.optimizer_name.lower()):
            for name, state in (blob.get("moments") or {}).items():
                param = by_name.get(name)
                if param is not None:
                    self.optimizer.state[param] = {k: (v.to(device) if torch.is_tensor(v) and v.dim() else v)
                                                   for k, v in state.items()}
        else:
            restarted = len(blob.get("moments") or {})
        self.restarted = restarted
        self.device = device
        self.calls: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

    def params(self) -> List[nn.Parameter]:
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    def state(self) -> dict:
        names = _param_names(self.indices, self.layers)
        return {"indices": self.indices,
                "model": {k: v.detach().cpu() for k, v in _names(WORKSPACE, self.indices, self.layers).items()},
                "target": {k: v.detach().cpu() for k, v in
                           _names(TARGET_WORKSPACE, self.indices, self.target).items()},
                "moments": {names[id(p)]: {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                           for k, v in state.items()}
                            for p, state in self.optimizer.state.items() if id(p) in names},
                "names": self.names}

    def forward(self, link: Link, header: List[int]) -> None:
        _, call, parts, rows, length, width, dtype_code, flags, which, amp_code = header[:10]
        dtype = DTYPES[dtype_code]
        grad = bool(flags & GRAD) and which == ONLINE
        layers = self.layers if which == ONLINE else self.target
        layers.train(bool(flags & TRAINING))
        sizes = chunk_sizes(rows, parts)
        keeps = ([link.recv((s, length), torch.uint8, 0).bool() for s in sizes] if flags & KEEP
                 else [None] * len(sizes))
        prev = link.rank - 1
        after = (link.rank + 1) % link.world
        kept = []
        for size, keep in zip(sizes, keeps):
            x = link.recv((size, length, width), dtype, prev)
            x.requires_grad_(grad)
            with torch.set_grad_enabled(grad), (
                    torch.autocast(device_type=self.device.type, dtype=DTYPES[amp_code])
                    if flags & AUTOCAST else contextlib.nullcontext()):
                out = run_layers(layers, x, keep, bool(flags & CAUSAL), bool(flags & RECOMPUTE) and grad)
            link.send(out.to(dtype), after)
            if grad:
                kept.append((x, out))
        link.flush()
        if grad:
            self.calls[call] = kept

    def backward(self, link: Link, header: List[int]) -> None:
        call = header[1]
        kept = self.calls.pop(call)
        prev = link.rank - 1
        after = (link.rank + 1) % link.world
        for x, out in kept:
            incoming = link.recv(out.shape, x.dtype, after)
            torch.autograd.backward(out, incoming.to(out.dtype))
            link.send(x.grad if x.grad is not None else torch.zeros_like(x), prev)
        link.flush()

    def squared_norm(self) -> float:
        return float(sum(float(p.grad.detach().float().pow(2).sum()) for p in self.params()
                         if p.grad is not None))

    @torch.no_grad()
    def step(self, coefficient: float, momentum: float, rates: Sequence[float]) -> None:
        for param in self.params():
            if param.grad is not None and coefficient < 1.0:
                param.grad.mul_(coefficient)
        for group, rate in zip(self.optimizer.param_groups, rates):
            group["lr"] = rate
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for target, online in zip(self.target.parameters(), self.layers.parameters()):
            target.lerp_(online.detach(), 1.0 - momentum)
        for target, online in zip(self.target.buffers(), self.layers.buffers()):
            target.copy_(online)
        self.calls.clear()

    def gradients(self) -> Dict[str, torch.Tensor]:
        names = _param_names(self.indices, self.layers)
        return {names[id(p)]: p.grad.detach().cpu() for p in self.params() if p.grad is not None}


def serve(group=None, device: Optional[torch.device] = None, log=print) -> None:
    """A core shard's loop: do what the Spark says until it says stop."""
    link = Link(group, device)
    if link.rank == 0:
        raise PipelineError("rank 0 is the Spark's side; a shard has a rank of 1 or more")
    stage: Optional[Stage] = None
    while True:
        header = link.recv_header(0)
        command = header[0]
        if command == STOP:
            break
        if command == LOAD:
            stage = Stage(link.recv_blob(0), link.device if device is None else device)
            log(f"[core shard {link.rank}] workspace layers {stage.indices[0]}-{stage.indices[-1]} "
                f"({sum(p.numel() for p in stage.params()) / 1e6:.1f}M parameters, {stage.optimizer_name})"
                + (f"; {stage.restarted} tensors' moments restarted (another optimizer)" if stage.restarted else ""))
            continue
        if command == RELEASE:
            stage = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        if stage is None:
            raise PipelineError(f"command {command} before any layers were loaded")
        if command == FORWARD:
            stage.forward(link, header)
        elif command == BACKWARD:
            stage.backward(link, header)
        elif command == NORM:
            link.send_floats([stage.squared_norm()], 0)
        elif command == STEP:
            values = link.recv_floats(0)
            stage.step(values[0], values[1], values[3:3 + int(values[2])])
        elif command == CLEAR:
            stage.optimizer.zero_grad(set_to_none=True)
            stage.calls.clear()
        elif command == GATHER:
            link.send_blob(stage.state(), 0)
        elif command == GRADS:
            link.send_blob(stage.gradients(), 0)
        else:
            raise PipelineError(f"unknown command {command}")


def squared_norm(params) -> float:
    return float(sum(float(p.grad.detach().float().pow(2).sum()) for p in params if p.grad is not None))


def clip_coefficient(max_norm: float, total: float) -> float:
    return min(max_norm / (total + 1e-6), 1.0) if math.isfinite(total) else 0.0


# ------------------------------------------------------------------ starting it
def start_core(trainer, names: Sequence[str], link: str, networks: Sequence[str], *,
               registry=None, micro_batches: int = 2, bounds: Optional[Sequence[int]] = None,
               allow_loopback: bool = False, timeout: float = 600.0, port: Optional[int] = None,
               store_port: Optional[int] = None, log=print) -> CorePipeline:
    """The Spark's side of a run with core shards: admit the named, enrolled shards over
    TLS-PSK, start the group on the core link, prove the token, and cut the workspace —
    in proportion to each process's memory (the Spark at half its own: it also runs the
    rest of the brain), or at ``bounds``."""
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
    pipe = CorePipeline(micro_batches=micro_batches, log=log)
    layers = len(trainer.model.prefrontal_cortex.workspace.layers)
    if bounds is None:
        from ..growth.budget import device_memory

        mine = float(device_memory(trainer.device)["total"]) * 0.5
        bounds = plan_bounds(layers, [mine] + [s.memory or mine for s in shards])
    pipe.install(trainer, bounds)
    return pipe


def run_shard(code: str, spark: str, link: str, networks: Sequence[str], *,
              allow_loopback: bool = False, port: Optional[int] = None, log=print) -> None:
    """A core shard: admitted over TLS-PSK, then serving its layers on the core link."""
    import torch

    from ..growth.budget import device_memory
    from . import corelink

    corelink.check_link(link, networks, allow_loopback)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    memory = float(device_memory(device)["total"])
    port = port or corelink.CORE_PORT
    log(f"[core shard] knocking at {spark}:{port} as an enrolled device")
    assigned = corelink.knock(code, spark, link, port=port, memory=memory)
    corelink.init(assigned["rank"], assigned["world"], assigned["store"], assigned["token"], link,
                  networks, assigned["backend"], allow_loopback=allow_loopback)
    log(f"[core shard] rank {assigned['rank']} of {assigned['world']} on the core link; serving")
    try:
        serve(device=device if assigned["backend"] == "nccl" else None, log=log)
    finally:
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()
