"""Parts of the brain on another machine: any region or stack layer the device map puts on a core
shard, served over the core link.

The core shards (``pipeline.py``) held the workspace's later layers only. Here any module the device
map (``brain/growth/stages.py``) puts on a shard's card (``rank:N``) is there instead: a region
whole, or a layer of reading's, speech's, the self cortex's or a sense's stack. The same link, the
same admission (the shard enrolled and named by the owner, admitted over TLS-PSK), the same token
proof and the same refusal of a link that is not the core's own (``corelink.py``); the shard's loop
is ``pipeline.serve``, which hands these commands here (``serve_part``).

**On the life's machine** the module stays where it was, hollow: its parameters and buffers are on
the meta device (their shapes, not their values), out of the trainer's optimizer, and its methods go
over the link (``RemoteParts.call``: the placement's ``call`` sends a call whose card is a shard's
here). What it is given is sent (tensors and plain values, as a blob: never code), the shard runs the
method and sends back what it returns; with a gradient wanted, an autograd node (``_Remote``) sends
the gradient of what came back when the backward reaches it, and the shard sends back the gradient
of what it was given, keeping its parameters' own.

**On the shard** (``ShardParts``) the module is built as the life's brain has it (the brain made on
the meta device from the config, the module at that path made real on the shard's device) and given
every tensor by name, buffers that are not saved included; the slow copy's replica of it beside it;
its own optimizer over what it trains, the moments by name. The step is the pipeline's: the shard's
squared gradient norm joins the global clip (``NORM``), the coefficient, the rates and the slow copy's
momentum come with ``STEP``; undo points, gathering and loading by name are the workspace stage's
(``HOLD``/``RESTORE``, ``GATHER``, ``PART_RELOAD``). A checkpoint stays one brain: the parts' weights,
slow copy and moments are gathered by name into it, and loaded from it by name.

**By day** the same calls without a gradient: one moment at a time, each call a round trip over the
link (``brain/growth/cards.py`` counts what that adds to a moment, and refuses a link that would miss
the tick or the senses' deadline).

Held equal to one process in float64 (``tests/test_remote_parts.py``, two gloo processes on loopback).
Not built: a shard serving a living brain all day (the shards serve the nights; ``docs/distributed.md``).
"""

from __future__ import annotations

import contextlib
import itertools
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

#: Commands (after ``pipeline``'s 1-24): a part loaded, called, its backward, loaded again by name, and
#: a space's parts sent back whole and let go.
PART_LOAD, PART_CALL, PART_BACKWARD, PART_RELOAD, PART_FETCH = 25, 26, 27, 28, 29
COMMANDS = (PART_LOAD, PART_CALL, PART_BACKWARD, PART_RELOAD, PART_FETCH)
#: The spaces a part may be in: the trainer's brain (trained), its slow copy, a living brain (by day).
BRAIN, SLOW_COPY, LIVING = 0, 1, 2
TARGET_PREFIX = "modules_."


def _tensors(value) -> List[torch.Tensor]:
    """The tensors in ``value`` (tuples, lists, dicts), in order."""
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, (tuple, list)):
        return [t for item in value for t in _tensors(item)]
    if isinstance(value, dict):
        return [t for item in value.values() for t in _tensors(item)]
    return []


def _replace(value, tensors):
    """``value`` with its tensors replaced, in order, by those ``tensors`` yields."""
    if torch.is_tensor(value):
        return next(tensors)
    if isinstance(value, tuple):
        items = [_replace(v, tensors) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_replace(v, tensors) for v in value]
    if isinstance(value, dict):
        return {k: _replace(v, tensors) for k, v in value.items()}
    return value


def _plain(value):
    """``value`` with its tensors detached, on the CPU, and named tuples as tuples: what a blob carries."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value] if isinstance(value, list) else tuple(_plain(v) for v in value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _hollow(module: nn.Module) -> List[nn.Parameter]:
    """Every parameter and buffer of ``module`` replaced by one of its shape on the meta device; returns
    the parameters it had (to take out of an optimizer)."""
    old = []
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None or param.device.type == "meta":
                continue
            old.append(param)
            sub._parameters[name] = nn.Parameter(torch.empty_like(param, device="meta"),
                                                 requires_grad=param.requires_grad)
        for name, buffer in list(sub._buffers.items()):
            if buffer is not None and buffer.device.type != "meta":
                sub._buffers[name] = torch.empty_like(buffer, device="meta")
    return old


# ------------------------------------------------------------------ the life's side
class _Remote(torch.autograd.Function):
    """A call to a part on a shard, with a gradient: forward sends the call, backward sends the
    gradient of what came back and returns the gradient of what was given. ``anchor`` is an input
    only so that the backward runs when nothing given needs a gradient (the part's own parameters do)."""

    @staticmethod
    def forward(ctx, parts, rank, call, spec, anchor, *given):
        """Send the call (``RemoteParts._send``), keep what to send back to, return what came back."""
        ctx.parts, ctx.rank, ctx.call, ctx.count = parts, rank, call, len(given)
        outs, wants = parts._send(rank, call, spec, grad=True)
        ctx.wants = wants
        ctx.mark_non_differentiable(*[o for o, w in zip(outs, wants) if not w])
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        """The gradient of what was given, from the shard."""
        given = ctx.parts._backward(ctx.rank, ctx.call, [g if w else None for g, w in zip(grads, ctx.wants)],
                                    ctx.count)
        return (None, None, None, None, None, *given)


class RemoteParts:
    """The life's side of the parts on core shards, over a pipeline's link (``pipe.link``)."""

    def __init__(self, link, log=print):
        self.link = link
        self.log = log
        self.parts: Dict[Tuple[int, str], Tuple[int, nn.Module]] = {}
        self._ids = itertools.count(1)
        self._anchor = torch.zeros((), requires_grad=True)
        #: Calls and round trips so far, by rank (what a moment and a step cost on the link).
        self.trips: Dict[int, int] = {}
        self.dirty = False
        self._structure: Dict[int, object] = {}
        #: Each part's hollow parameters here, by name: one found in their place during a call is a
        #: weight held (``torch.func.functional_call`` with it detached), and the shard holds its own.
        self.hollows: Dict[Tuple[int, str], Dict[str, nn.Parameter]] = {}
        self.kept: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}

    # -------------------------------------------------------------- placing
    def install(self, placement, trainer=None, space: Optional[int] = None) -> int:
        """Every module the placement puts on a shard: its weights (buffers included), slow copy and
        moments sent there, hollow here, out of the trainer's optimizer. ``space``: the living brain's
        (``LIVING``) when it is not a trainer's. Returns how many parts went."""
        from ..optim import detach_parameters

        sent = 0
        moments, groups = {}, {}
        if trainer is not None:
            names = {id(p): n for n, p in trainer.model.named_parameters()}
            for index, group in enumerate(trainer.optimizer.param_groups):
                for param in group["params"]:
                    if id(param) in names:
                        groups[names[id(param)]] = index
                        if param in trainer.optimizer.state:
                            moments[names[id(param)]] = {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                                         for k, v in trainer.optimizer.state[param].items()}
        for root, translate in placement._roots():
            which = space if space is not None else (
                SLOW_COPY if trainer is not None and root is getattr(trainer, "target", None) else BRAIN)
            for path, module in root.named_modules():
                label = module.__dict__.get("_hbp_label", placement.home)
                rank = placement.map.remote(label)
                if rank is None or (which, path) in self.parts:
                    continue
                parent = path.rsplit(".", 1)[0] if "." in path else ""
                above = root.get_submodule(parent) if path else None
                if above is not None and placement.map.remote(above.__dict__.get("_hbp_label", placement.home)) == rank:
                    continue                                 # inside a part already sent
                elsewhere = [n for n, m in module.named_modules()
                             if m.__dict__.get("_hbp_label", placement.home) != label]
                if elsewhere:
                    raise ValueError(f"{path} goes to {label} whole, but {path}.{elsewhere[0]} is placed elsewhere: "
                                     f"a part on a core shard is placed whole (a region holding a stack stays on "
                                     f"the life's machine)")
                brain_path = translate(path)
                state = {n: t.detach().cpu() for n, t in itertools.chain(module.named_parameters(),
                                                                          module.named_buffers())}
                frozen = [n for n, p in module.named_parameters() if not p.requires_grad]
                full = {n: f"{brain_path}.{n}" for n, _ in module.named_parameters()}
                blob = {"cfg": _config(placement, root, trainer), "space": which, "path": path,
                        "brain_path": brain_path, "state": state, "frozen": frozen,
                        "moments": {full[n]: moments[full[n]] for n in full if full[n] in moments}
                        if which == BRAIN else {},
                        "groups": {full[n]: groups.get(full[n], 1 if t.ndim <= 1 else 0)
                                   for n, t in module.named_parameters()} if which == BRAIN else {},
                        "trains": which == BRAIN and trainer is not None,
                        "optimizer": getattr(trainer, "optimizer_name", "") if trainer is not None else "",
                        "lr": float(getattr(getattr(trainer, "cfg", None), "learning_rate", 0.0) or 0.0),
                        "weight_decay": float(getattr(getattr(trainer, "cfg", None), "weight_decay", 0.0) or 0.0)}
                self.link.send_header([PART_LOAD], rank)
                self.link.send_blob(blob, rank)
                self.link.recv_floats(rank)
                if which == LIVING:
                    # Kept here, small: what a living part is made of besides its weights (a buffer that is
                    # not saved), should its shard be lost before it comes home (``restore_home``).
                    self.kept[(which, path)] = {n: b.detach().cpu() for n, b in module.named_buffers()}
                old = _hollow(module)
                if trainer is not None and which == BRAIN:
                    detach_parameters(trainer, old)
                self.parts[(which, path)] = (rank, module)
                self.hollows[(which, path)] = {n: q for n, q in module.named_parameters()}
                for inside in module.modules():           # a module in it called from here goes there too
                    inside.__dict__["_hbp_remote"] = (self, which, path, rank)
                sent += 1
        return sent

    # -------------------------------------------------------------- calling
    def call(self, module: nn.Module, name: str, args, kwargs, destination_device: torch.device):
        """``module``'s method ``name`` run on its shard with ``args`` and ``kwargs``; what it returns
        comes back on ``destination_device``."""
        owner, space, path, rank = module.__dict__["_hbp_remote"]
        root = self.parts[(space, path)][1]
        sub = ""
        if module is not root:
            sub = next(n for n, m in root.named_modules() if m is module)
        call = next(self._ids)
        given = _tensors((args, kwargs))
        grad = torch.is_grad_enabled() and space == BRAIN
        own = self.hollows.get((space, path), {})
        prefix = f"{sub}." if sub else ""
        held = [n for n, t in module.named_parameters() if own.get(prefix + n) is not None
                and t is not own[prefix + n]]
        spec = {"space": space, "path": path, "sub": sub, "method": name, "held": held, "args": _plain(args),
                "kwargs": _plain(kwargs), "grad": [bool(t.requires_grad) for t in given] if grad else [],
                "training": bool(module.training), "autocast": _autocast()}
        self.trips[rank] = self.trips.get(rank, 0) + 1
        if grad:
            wanting = [t for t in given if t.requires_grad]
            outs = _Remote.apply(self, rank, call, spec, self._anchor, *wanting)
            self.dirty = True
        else:
            outs, _ = self._send(rank, call, spec, grad=False)
        structure = self._structure.pop(call)
        moved = iter([o.to(destination_device) for o in outs])
        return _replace(structure, moved)

    def _send(self, rank: int, call: int, spec: dict, grad: bool):
        """Send a call, receive what it returned: its tensors (on this side's link device) and which
        of them carry a gradient; the structure is kept for ``call``."""
        self.link.send_header([PART_CALL, call, int(grad)], rank)
        self.link.send_blob(spec, rank)
        answer = self.link.recv_blob(rank)
        if "error" in answer:
            raise RuntimeError(f"a part on {self.link.who(rank)} failed: {answer['error']}")
        outs = [t.to(self.link.device) for t in _tensors(answer["out"])]
        self._structure[call] = answer["out"]
        return outs, list(answer.get("wants") or [False] * len(outs))

    def _backward(self, rank: int, call: int, grads: Sequence[Optional[torch.Tensor]], count: int):
        """Send the gradients of a call's outputs; the gradients of what it was given come back."""
        pipe = getattr(self, "pipe", None)
        if pipe is not None:
            pipe.dirty = True                     # a backward reached the shards
        self.link.send_header([PART_BACKWARD, call], rank)
        self.link.send_blob({"grads": [None if g is None else g.detach().cpu() for g in grads]}, rank)
        answer = self.link.recv_blob(rank)
        out = [None if g is None else g.to(self.link.device) for g in answer["grads"]]
        return out + [None] * (count - len(out))

    # -------------------------------------------------------------- bringing home
    def bring_home(self, space: int, device) -> int:
        """Every part of ``space`` (the living brain's, at the night's end) made real here again from its
        shard's tensors, buffers that are not saved included, and let go there: the module whole on
        ``device``, its calls local again. Returns how many came back."""
        came = 0
        for (which, path), (rank, module) in list(self.parts.items()):
            if which != space:
                continue
            self.link.send_header([PART_FETCH, space], rank)
            self.link.send_blob({"path": path}, rank)
            state = self.link.recv_blob(rank)
            self._fill(module, state, device)
            self._forget(which, path, module)
            came += 1
        return came

    def restore_home(self, space: int, device, checkpoint) -> int:
        """Every part of ``space`` made real here from ``checkpoint`` (by name, mapped) and the buffers kept
        when it went: for a shard lost before its parts came home (the night the checkpoint was saved
        before is not taken)."""
        from ..checkpoint import load_payload

        payload = load_payload(checkpoint, map_location="cpu", mmap=True)
        saved = payload.get("model", payload)
        came = 0
        for (which, path), (_, module) in list(self.parts.items()):
            if which != space:
                continue
            state = dict(self.kept.get((which, path), {}))
            state.update({k[len(path) + 1:]: v for k, v in saved.items() if k.startswith(f"{path}.")})
            self._fill(module, state, device)
            self._forget(which, path, module)
            came += 1
        return came

    @staticmethod
    def _fill(module: nn.Module, state: Dict[str, torch.Tensor], device) -> None:
        """A hollow module's tensors made real from ``state``, by name, on ``device``."""
        with torch.no_grad():
            for name, tensor in state.items():
                owner, _, leaf = name.rpartition(".")
                holder = module.get_submodule(owner) if owner else module
                if leaf in holder._parameters and holder._parameters[leaf] is not None:
                    old = holder._parameters[leaf]
                    holder._parameters[leaf] = nn.Parameter(tensor.to(device=device, dtype=old.dtype),
                                                            requires_grad=old.requires_grad)
                elif leaf in holder._buffers and holder._buffers[leaf] is not None:
                    holder._buffers[leaf] = tensor.to(device=device, dtype=holder._buffers[leaf].dtype)

    def _forget(self, which: int, path: str, module: nn.Module) -> None:
        """A part here again: its calls local, nothing of it kept as remote."""
        for inside in module.modules():
            inside.__dict__.pop("_hbp_remote", None)
        self.parts.pop((which, path), None)
        self.hollows.pop((which, path), None)
        self.kept.pop((which, path), None)

    # -------------------------------------------------------------- loading
    def load(self, checkpoint: dict) -> int:
        """Each part's weights, slow copy and moments from ``checkpoint`` (a whole brain's) by name,
        sent to its shard and taken out of it, so the rest loads here as one machine's would. Returns
        the tensors sent."""
        model = checkpoint.get("model") or {}
        target = checkpoint.get("target") or {}
        names = checkpoint.get("optimizer_names")
        state = (checkpoint.get("optimizer") or {}).get("state") or {}
        by_name = {}
        if names and state:
            flat = [n for group in names for n in group]
            by_name = {flat[int(i)]: s for i, s in state.items() if int(i) < len(flat)}
        sent = 0
        for (space, path), (rank, _) in self.parts.items():
            if space == LIVING:
                continue
            source = model if space == BRAIN else target
            prefix = f"{path}."
            mine = {k[len(prefix):]: v for k, v in source.items() if k.startswith(prefix)}
            moments = {k: v for k, v in by_name.items() if k.startswith(prefix)} if space == BRAIN else {}
            self.link.send_header([PART_RELOAD], rank)
            self.link.send_blob({"space": space, "path": path, "state": mine, "moments": moments}, rank)
            self.link.recv_floats(rank)
            for key in [k for k in source if k.startswith(prefix)]:
                del source[key]
            sent += len(mine)
        return sent


def _autocast() -> List[object]:
    """Whether autocast is on here, and in which dtype (CUDA's, else the CPU's)."""
    for kind in ("cuda", "cpu"):
        try:
            if torch.is_autocast_enabled(kind):
                return [kind, str(torch.get_autocast_dtype(kind)).replace("torch.", "")]
        except (TypeError, AttributeError):
            continue
    return []


def _config(placement, root, trainer) -> dict:
    """The brain's config, as a shard builds its parts from it."""
    from dataclasses import asdict

    cfg = getattr(trainer, "cfg", None) if trainer is not None else getattr(root, "cfg", None)
    if cfg is None:
        cfg = getattr(placement, "cfg", None)
    return asdict(cfg)


def attach(pipe, placement, trainer=None, space: Optional[int] = None) -> RemoteParts:
    """The parts the placement puts on ``pipe``'s shards sent there (``RemoteParts.install``), and the
    placement told to send their calls over the link."""
    parts = getattr(pipe, "parts", None) or RemoteParts(pipe.link, log=pipe.log)
    parts.pipe = pipe
    pipe.parts = parts
    placement.remote = parts
    parts.install(placement, trainer, space)
    if trainer is not None:
        trainer.core_pipeline = pipe          # its step's clip and its checkpoints reach the shards
    pipe.log(f"[core] {len(parts.parts)} part{'s' if len(parts.parts) != 1 else ''} of the brain on core shards")
    return parts


# ------------------------------------------------------------------ the shard's side
class ShardParts:
    """A core shard's parts: the modules (by space and path), their optimizer, their calls in flight."""

    def __init__(self, device: torch.device):
        self.device = device
        self.modules: Dict[Tuple[int, str], nn.Module] = {}
        self.full: Dict[int, str] = {}             # a parameter's name in the whole brain, by id
        self.brains: Dict[Tuple[str, int], nn.Module] = {}
        self.cfg = None
        self.optimizer = None
        self.optimizer_name = ""
        self.calls: Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
        self.snapshots: Dict[int, object] = {}
        self.restarted = 0

    # -------------------------------------------------------------- building
    def _brain(self, cfg_dict: dict, space: int) -> nn.Module:
        """The brain made on the meta device from the config (once a space): where parts are found."""
        import json

        from ..brain import Brain
        from ..config import Config

        key = (json.dumps(cfg_dict, sort_keys=True, default=str), space)
        if key not in self.brains:
            fields = set(Config.__dataclass_fields__)
            cfg = Config(**{k: v for k, v in cfg_dict.items() if k in fields})
            self.cfg = cfg
            with torch.device("meta"), torch.random.fork_rng(devices=[]):
                self.brains[key] = Brain(cfg)
        return self.brains[key]

    def load(self, blob: dict) -> None:
        """Build a part as the life's brain has it and give it every tensor by name; a trained one joins
        this shard's optimizer with its moments."""
        from ..optim import adopt_moments, build_optimizer

        space, path = int(blob["space"]), str(blob["path"])
        brain = self._brain(blob["cfg"], space)
        module = brain.get_submodule(blob["brain_path"])
        module = module.to_empty(device=self.device)
        dtype = self.cfg.torch_dtype
        with torch.no_grad():
            for name, tensor in blob["state"].items():
                held = _find(module, name)
                if held is None:
                    raise RuntimeError(f"{path} has no {name} here: the shard's brain is not the life's shape")
                held.data = tensor.to(device=self.device, dtype=tensor.dtype if not tensor.is_floating_point()
                                      else (tensor.dtype if held.dtype == tensor.dtype else dtype))
        for name, param in module.named_parameters():
            param.requires_grad_(blob.get("trains", False) and name not in set(blob.get("frozen") or []))
        self.modules[(space, path)] = module
        if not blob.get("trains"):
            return
        for name, param in module.named_parameters():
            self.full[id(param)] = f"{blob['brain_path']}.{name}"
        if self.optimizer is None:
            prefer = "8bit" in str(blob.get("optimizer", "")).lower()
            groups = [{"params": [], "weight_decay": float(blob["weight_decay"])},
                      {"params": [], "weight_decay": 0.0}]
            dummy = nn.Parameter(torch.zeros(1, device=self.device))
            groups[0]["params"].append(dummy)
            self.optimizer, self.optimizer_name = build_optimizer(groups, float(blob["lr"]),
                                                                  float(blob["weight_decay"]), prefer)
            for group in self.optimizer.param_groups:
                group["params"] = [p for p in group["params"] if p is not dummy]
        wanted = dict(blob.get("groups") or {})
        for param in module.parameters():
            if param.requires_grad:
                index = int(wanted.get(self.full[id(param)], 1 if param.ndim <= 1 else 0))
                self.optimizer.param_groups[min(index, len(self.optimizer.param_groups) - 1)]["params"].append(param)
        self.adopt(blob.get("moments") or {})
        _, self.restarted = adopt_moments(self.optimizer)

    def adopt(self, moments: Dict[str, dict]) -> None:
        """Moments by the parameters' names in the whole brain."""
        by_name = {self.full[id(p)]: p for p in self.params() if id(p) in self.full}
        for name, state in moments.items():
            param = by_name.get(name)
            if param is not None and state:
                self.optimizer.state[param] = {k: (v.to(self.device) if torch.is_tensor(v) and v.dim() else v)
                                               for k, v in state.items()}

    def params(self) -> List[nn.Parameter]:
        """Every parameter this shard trains."""
        if self.optimizer is None:
            return []
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    def _pairs(self) -> List[Tuple[nn.Module, nn.Module]]:
        """Each slow-copy part beside the part it follows."""
        out = []
        for (space, path), module in self.modules.items():
            if space != SLOW_COPY:
                continue
            online = path[len(TARGET_PREFIX):] if path.startswith(TARGET_PREFIX) else path
            source = self.modules.get((BRAIN, online))
            if source is not None:
                out.append((module, source))
        return out

    # -------------------------------------------------------------- calling
    def call(self, link, header: List[int]) -> None:
        """Run a call: the method on the part (or a module inside it), what it returned sent back; with a
        gradient, what was given and what came back kept for its backward."""
        _, call, grad = header[:3]
        spec = link.recv_blob(0)
        module = self.modules[(int(spec["space"]), spec["path"])]
        if spec.get("sub"):
            module = module.get_submodule(spec["sub"])
        args = _on(spec["args"], self.device)
        kwargs = _on(spec["kwargs"], self.device)
        given = _tensors((args, kwargs))
        wants = list(spec.get("grad") or [])
        if grad:
            for tensor, want in zip(given, wants):
                if want and tensor.is_floating_point():
                    tensor.requires_grad_(True)
        module.train(bool(spec.get("training")))
        cast = spec.get("autocast") or []
        context = (torch.autocast(device_type=self.device.type, dtype=getattr(torch, cast[1]))
                   if cast and self.device.type in ("cuda", "cpu") else contextlib.nullcontext())
        method = getattr(module, str(spec["method"]))
        # Weights the life held for this call (its own in their place, detached) are held here: no
        # gradient reaches them through it.
        held = [p for n, p in module.named_parameters() if n in set(spec.get("held") or []) and p.requires_grad]
        for param in held:
            param.requires_grad_(False)
        try:
            with torch.set_grad_enabled(bool(grad)), context:
                out = method(*args, **kwargs)
        finally:
            for param in held:
                param.requires_grad_(True)
        outs = _tensors(out)
        carried = [bool(grad) and t.requires_grad for t in outs]
        if grad:
            self.calls[call] = ([t for t, w in zip(given, wants) if w], outs, carried)
        link.send_blob({"out": _plain(out), "wants": carried}, 0)

    def backward(self, link, header: List[int]) -> None:
        """A call's backward: the gradients of what it returned in, the gradients of what it was given
        (that wanted one) out; its parameters keep theirs."""
        call = header[1]
        grads = link.recv_blob(0)["grads"]
        given, outs, carried = self.calls.pop(call)
        pairs = [(o, g.to(o.device, o.dtype)) for o, g, c in zip(outs, grads, carried) if c and g is not None]
        if pairs:
            torch.autograd.backward([o for o, _ in pairs], [g for _, g in pairs])
        link.send_blob({"grads": [None if t.grad is None else t.grad.detach().cpu() for t in given]}, 0)

    # -------------------------------------------------------------- the step
    def squared_norm(self) -> float:
        """Its parameters' squared gradient norm: its part of the global clip."""
        return float(sum(float(p.grad.detach().float().pow(2).sum()) for p in self.params() if p.grad is not None))

    @torch.no_grad()
    def step(self, coefficient: float, momentum: float, rates: Sequence[float]) -> None:
        """Scale by the global clip, step at the schedule's rates, pull the slow copy by ``1 - momentum``."""
        if self.optimizer is not None:
            for param in self.params():
                if param.grad is not None and coefficient < 1.0:
                    param.grad.mul_(coefficient)
            for group, rate in zip(self.optimizer.param_groups, rates):
                group["lr"] = rate
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        for target, online in self._pairs():
            pairs = list(zip(target.parameters(), online.parameters()))
            if pairs:
                torch._foreach_lerp_([t for t, _ in pairs], [o.detach() for _, o in pairs], 1.0 - momentum)
            for held, source in zip(target.buffers(), online.buffers()):
                held.copy_(source)
        self.calls.clear()

    def zero(self) -> None:
        """Its gradients dropped."""
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)

    def clear(self) -> None:
        """Its gradients and its calls in flight dropped."""
        self.zero()
        self.calls.clear()

    # -------------------------------------------------------------- by name
    def state(self) -> dict:
        """Its parts' weights, slow copies and moments by name in the whole brain, and its optimizer's
        groups' names: what ``GATHER`` returns (merged with a workspace stage's, if it has one)."""
        model, target = {}, {}
        for (space, path), module in self.modules.items():
            if space == LIVING:
                continue
            (model if space == BRAIN else target).update(
                {f"{path}.{k}": v.detach().cpu() for k, v in module.state_dict().items()})
        names = [[self.full[id(p)] for p in group["params"]] for group in self.optimizer.param_groups] \
            if self.optimizer is not None else [[], []]
        moments = {self.full[id(p)]: {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in s.items()}
                   for p, s in (self.optimizer.state.items() if self.optimizer is not None else []) if id(p) in self.full}
        return {"model": model, "target": target, "moments": moments, "names": names}

    def reload(self, blob: dict) -> None:
        """A part's weights (and moments) from a checkpoint's entries by name."""
        module = self.modules.get((int(blob["space"]), blob["path"]))
        if module is None:
            return
        with torch.no_grad():
            for name, tensor in (blob.get("state") or {}).items():
                held = _find(module, name)
                if held is not None:
                    held.copy_(tensor.to(held.device, held.dtype))
        if blob.get("moments") and self.optimizer is not None:
            from ..optim import adopt_moments

            self.adopt(blob["moments"])
            _, self.restarted = adopt_moments(self.optimizer)

    def gradients(self) -> Dict[str, torch.Tensor]:
        """Its gradients by name (for checking against one machine)."""
        return {self.full[id(p)]: p.grad.detach().cpu() for p in self.params()
                if p.grad is not None and id(p) in self.full}

    # -------------------------------------------------------------- undo points
    def hold(self, token: int, folder: Optional[Path]) -> None:
        """An undo point of its parts' weights (and slow copies): in a file in ``folder``, else in memory."""
        state = {f"{space}:{path}": {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()}
                 for (space, path), m in self.modules.items() if space != LIVING}
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(prefix="parts-undo-", suffix=".pt", dir=str(folder))
            os.close(handle)
            torch.save(state, name)
            self.snapshots[token] = Path(name)
        else:
            self.snapshots[token] = state

    def restore(self, token: int) -> None:
        """Its parts as undo point ``token`` held them."""
        held = self.snapshots.get(token)
        if held is None:
            return
        state = torch.load(held, map_location="cpu", weights_only=True) if isinstance(held, Path) else held
        with torch.no_grad():
            for key, values in state.items():
                space, path = key.split(":", 1)
                module = self.modules.get((int(space), path))
                if module is not None:
                    module.load_state_dict(values)

    def forget(self, token: int) -> None:
        """Drop undo point ``token``."""
        held = self.snapshots.pop(token, None)
        if isinstance(held, Path):
            held.unlink(missing_ok=True)

    def fetch(self, space: int, path: str) -> Dict[str, torch.Tensor]:
        """A part's every tensor by name (parameters and every buffer, saved or not), and the part let go."""
        module = self.modules.pop((int(space), path), None)
        if module is None:
            return {}
        out = {n: t.detach().cpu() for n, t in itertools.chain(module.named_parameters(), module.named_buffers())}
        if self.optimizer is not None:
            gone = {id(p) for p in module.parameters()}
            for group in self.optimizer.param_groups:
                group["params"] = [p for p in group["params"] if id(p) not in gone]
            for param in module.parameters():
                self.optimizer.state.pop(param, None)
        return out

    def measure(self) -> float:
        """Parameters it holds."""
        return float(sum(p.numel() for m in self.modules.values() for p in m.parameters()))


def _find(module: nn.Module, name: str) -> Optional[torch.Tensor]:
    """The parameter or buffer of ``module`` called ``name`` (dotted), or None."""
    owner, _, leaf = name.rpartition(".")
    try:
        holder = module.get_submodule(owner) if owner else module
    except AttributeError:
        return None
    if leaf in holder._parameters and holder._parameters[leaf] is not None:
        return holder._parameters[leaf]
    if leaf in holder._buffers and holder._buffers[leaf] is not None:
        return holder._buffers[leaf]
    return None


def _on(value, device):
    """``value``'s tensors on ``device``."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_on(v, device) for v in value)
    if isinstance(value, list):
        return [_on(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _on(v, device) for k, v in value.items()}
    return value


def serve_part(link, header: List[int], parts: Optional[ShardParts], device: torch.device) -> ShardParts:
    """One of this module's commands on a shard (``pipeline.serve`` hands them here): returns the
    shard's parts, made on the first."""
    command = header[0]
    parts = parts or ShardParts(device)
    if command == PART_LOAD:
        parts.load(link.recv_blob(0))
        link.send_floats([float(parts.restarted)], 0)
    elif command == PART_CALL:
        try:
            parts.call(link, header)
        except Exception as error:  # noqa: BLE001 — said to the life, which raises it there
            link.send_blob({"error": f"{type(error).__name__}: {error}"}, 0)
    elif command == PART_BACKWARD:
        parts.backward(link, header)
    elif command == PART_RELOAD:
        parts.reload(link.recv_blob(0))
        link.send_floats([0.0], 0)
    elif command == PART_FETCH:
        link.send_blob(parts.fetch(header[1], link.recv_blob(0)["path"]), 0)
    return parts


def merged(stage_state: Optional[dict], parts_state: Optional[dict]) -> dict:
    """A workspace stage's state and the parts' together, as ``GATHER`` answers (names by group)."""
    if stage_state is None:
        return parts_state or {"indices": [], "model": {}, "target": {}, "moments": {}, "names": [[], []]}
    if not parts_state:
        return stage_state
    out = dict(stage_state)
    for key in ("model", "target", "moments"):
        out[key] = {**stage_state.get(key, {}), **parts_state.get(key, {})}
    names = [list(g) for g in stage_state.get("names") or []]
    for index, group in enumerate(parts_state.get("names") or []):
        while len(names) <= index:
            names.append([])
        names[index] += list(group)
    out["names"] = names
    return out
