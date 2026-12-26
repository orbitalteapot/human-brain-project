"""Optimizer construction: parameter groups and a memory-efficient 8-bit backend.

Two things matter here beyond picking an implementation.

Weight decay is applied only to matrices. Decaying LayerNorm gains, biases, embeddings
and learned priors like the slot mean shrinks parameters that carry no capacity, and it
is actively harmful for modules the curriculum has gated off: their gradients are zero
but decay is not, so a year of simulated development would quietly erode the language
cortex before it is ever used.

The 8-bit backend quantizes *optimizer state* — two Adam moments at ~2 bytes/parameter
instead of 8. Weights and compute stay in fp32/bf16.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


def parameter_groups(model: nn.Module, weight_decay: float) -> List[dict]:
    """Split into decayed matrices and undecayed 1-D parameters."""
    decayed, spared = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        # Anything one-dimensional is a gain, bias, or learned prior — never a weight
        # matrix whose magnitude should be regularized.
        (spared if param.ndim <= 1 else decayed).append(param)
    return [
        {"params": decayed, "weight_decay": weight_decay},
        {"params": spared, "weight_decay": 0.0},
    ]


def build_optimizer(
    parameters: Iterable[torch.nn.Parameter] | List[dict],
    lr: float,
    weight_decay: float,
    prefer_8bit: bool = True,
) -> Tuple[torch.optim.Optimizer, str]:
    """Prefer 8-bit AdamW, falling back cleanly when no backend loads.

    Accepts either a plain parameter iterable or pre-built parameter groups; when
    given groups, each group's own ``weight_decay`` wins.
    """
    params = list(parameters)
    grouped = bool(params) and isinstance(params[0], dict)
    default_decay = 0.0 if grouped else weight_decay

    if prefer_8bit:
        try:
            import bitsandbytes as bnb

            return (
                bnb.optim.AdamW8bit(params, lr=lr, weight_decay=default_decay),
                "AdamW8bit (bitsandbytes)",
            )
        except Exception:  # not installed, or incompatible CUDA build
            pass
        try:
            from torchao.optim import AdamW8bit

            return (
                AdamW8bit(params, lr=lr, weight_decay=default_decay),
                "AdamW8bit (torchao)",
            )
        except Exception:
            pass
    return (
        torch.optim.AdamW(params, lr=lr, weight_decay=default_decay),
        "AdamW (moments in the weights' dtype)",
    )


# ------------------------------------------------- parameters joining a live trainer
def attach_parameters(trainer, params) -> None:
    """New parameters join a live trainer — a layer it grew, a connection it formed.

    Matrices go to the decayed group and everything one-dimensional to the spared one,
    as ``parameter_groups`` splits them; they are appended, so every existing
    parameter keeps its place and its moments, and the new ones start with none. The
    trainer's clipping list and its group names (how a checkpoint is laid out) follow.
    """
    params = [p for p in params if p.requires_grad]
    groups = trainer.optimizer.param_groups
    groups[0]["params"].extend(p for p in params if p.ndim > 1)
    groups[1 if len(groups) > 1 else 0]["params"].extend(p for p in params if p.ndim <= 1)
    if hasattr(trainer, "_trainable"):
        trainer._trainable = list(trainer._trainable) + params
    if hasattr(trainer, "_name_groups"):
        trainer._group_names = trainer._name_groups(groups)


def detach_parameters(trainer, params) -> None:
    """Parameters leave a live trainer, with their optimizer state: the reverse of
    ``attach_parameters``, leaving everything else as it was."""
    params = list(params)
    gone = {id(p) for p in params}
    for group in trainer.optimizer.param_groups:
        group["params"] = [p for p in group["params"] if id(p) not in gone]
    for param in params:
        trainer.optimizer.state.pop(param, None)
    if hasattr(trainer, "_trainable"):
        trainer._trainable = [p for p in trainer._trainable if id(p) not in gone]
    if hasattr(trainer, "_name_groups"):
        trainer._group_names = trainer._name_groups(trainer.optimizer.param_groups)


# ------------------------------------------------- moments across optimizer backends
# Which backend a machine gets depends on what is installed there (``build_optimizer``:
# bitsandbytes, else torchao, else torch's AdamW; a CPU image, or a machine where none of the
# 8-bit ones installs, has the last), so a brain saved on one machine may be loaded on one whose
# optimizer keeps its moments in another form. Each backend names a parameter's two Adam
# moments its own way:
#
# * torch's AdamW: "exp_avg" and "exp_avg_sq", in the parameter's dtype ("step" a tensor);
#   torchao's 8-bit AdamW the same names, as quantized tensors of its own;
# * bitsandbytes: "state1" and "state2" ("step" an int) — 8-bit codes (uint8) into "qmap1" and
#   "qmap2", each block of the parameter scaled by "absmax1"/"absmax2" (by "max1"/"max2" for
#   the whole parameter before block-wise quantization), or fp32 for a parameter too small to
#   quantize (no "qmap1" then). Its ``state_dict`` puts all but "step" under one key of their
#   own (BNB_WRAPPED), and torch's ``load_state_dict`` turns the codes into floats.
#
# ``Optimizer.load_state_dict`` takes either without a word, and the first step then fails
# (KeyError: 'exp_avg', or 'state1'). ``adopt_moments`` rewrites what was loaded in the
# optimizer's own form, so every parameter keeps its moments wherever it is trained next.
#
# A torchao moment read where torchao is not installed comes back as its parts
# (``checkpoint.load_payload``): a dict of its ``codes``, block ``scale`` and code map ``qmap``,
# with ``absent`` naming its class. It is dequantized from them like a bitsandbytes state.

#: Where bitsandbytes' ``state_dict`` keeps a parameter's quantized state.
BNB_WRAPPED = "__bnb_optimizer_quant_state__"


def _bitsandbytes(optimizer) -> bool:
    return type(optimizer).__module__.startswith("bitsandbytes") and hasattr(optimizer, "init_state")


def _blocksize(numel: int, blocks: int) -> int:
    """The block size an 8-bit state of ``numel`` codes and ``blocks`` scales was made with:
    bitsandbytes' 256, else the power of two that gives that many blocks."""
    if blocks <= 1:
        return max(numel, 1)
    if -(-numel // 256) == blocks:
        return 256
    size = 1
    while -(-numel // size) > blocks:
        size *= 2
    return size


def _dequantized(codes: torch.Tensor, qmap, scale) -> Optional[torch.Tensor]:
    if qmap is None:                                    # fp32 state: the moments themselves
        return codes.detach().float() if codes.is_floating_point() else None
    if scale is None:
        return None
    flat = qmap.float().to(codes.device)[codes.reshape(-1).long()]
    scale = scale.float().reshape(-1).to(codes.device)
    per = scale.repeat_interleave(_blocksize(flat.numel(), scale.numel()))[:flat.numel()]
    return (flat * per).reshape(codes.shape)


def _quantized(values: torch.Tensor, qmap: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``values`` as codes into the sorted ``qmap``, block by block as ``scale`` is laid out;
    ``scale`` is filled with each block's largest magnitude."""
    flat = values.detach().float().reshape(-1)
    size = _blocksize(flat.numel(), scale.numel())
    padded = torch.zeros(scale.numel() * size, device=flat.device)
    padded[:flat.numel()] = flat
    blocks = padded.reshape(scale.numel(), size)
    largest = blocks.abs().amax(dim=1)
    scale.copy_(largest.to(scale.dtype))
    normal = (blocks / largest.clamp_min(torch.finfo(torch.float32).tiny)[:, None]).reshape(-1)
    table = qmap.float().to(flat.device)
    codes = torch.bucketize(normal, (table[1:] + table[:-1]) / 2)
    return codes[:flat.numel()].to(torch.uint8).reshape(values.shape)


def _parts(value) -> bool:
    """Whether ``value`` is a quantized moment read back as its parts (see above)."""
    return isinstance(value, dict) and all(torch.is_tensor(value.get(k)) for k in ("codes", "scale", "qmap"))


def _moment(value) -> Optional[torch.Tensor]:
    """One Adam moment in fp32: a tensor (a quantized one dequantizes itself), or the parts of a
    quantized one; None for anything else."""
    if torch.is_tensor(value):
        return value.dequantize().detach().float()
    if _parts(value):
        return _dequantized(value["codes"], value["qmap"], value["scale"])
    return None


def adam_moments(entry) -> Optional[Tuple[torch.Tensor, torch.Tensor, float]]:
    """A parameter's first and second Adam moments, in fp32, and its step count, whichever
    backend wrote ``entry`` (one parameter's optimizer state); None if it holds none."""
    if not isinstance(entry, dict):
        return None
    if isinstance(entry.get(BNB_WRAPPED), dict):
        entry = {**{k: v for k, v in entry.items() if k != BNB_WRAPPED}, **entry[BNB_WRAPPED]}
    if "exp_avg" in entry and "exp_avg_sq" in entry:
        first, second = (_moment(entry[k]) for k in ("exp_avg", "exp_avg_sq"))
        if first is None or second is None:
            return None
    elif "state1" in entry and "state2" in entry:
        first = _dequantized(entry["state1"], entry.get("qmap1"), entry.get("absmax1", entry.get("max1")))
        second = _dequantized(entry["state2"], entry.get("qmap2"), entry.get("absmax2", entry.get("max2")))
        if first is None or second is None:
            return None
    else:
        return None
    step = entry.get("step", 0)
    return first, second, float(step.item() if torch.is_tensor(step) else step)


def _own_form(optimizer, group: dict, gindex: int, pindex: int, parameter, moments) -> dict:
    """One parameter's optimizer state rebuilt in ``optimizer``'s own form from ``moments`` (first,
    second, step) read from another backend's: bitsandbytes' buffers made by the optimizer itself
    and filled (quantized when they are 8-bit), or torch Adam's ``exp_avg``/``exp_avg_sq`` in the
    parameter's dtype, with its step on the device the group's ``capturable``/``fused`` setting
    expects."""
    first, second, step = moments
    first = first.reshape(parameter.shape).to(parameter.device)
    second = second.reshape(parameter.shape).to(parameter.device)
    if _bitsandbytes(optimizer):
        optimizer.state[parameter] = {}
        optimizer.init_state(group, parameter, gindex, pindex)       # its own buffers, as it makes them
        state = optimizer.state[parameter]
        for key, values in (("1", first), ("2", second)):
            buffer = state["state" + key]
            if buffer.dtype == torch.uint8:
                buffer.copy_(_quantized(values, state["qmap" + key], state["absmax" + key]))
            else:
                buffer.copy_(values.to(buffer.dtype))
        state["step"] = int(round(step))
        return state
    on_device = group.get("capturable") or group.get("fused")
    state = {"step": torch.tensor(step, dtype=torch.get_default_dtype(),
                                  device=parameter.device if on_device else "cpu"),
             "exp_avg": first.to(parameter.dtype), "exp_avg_sq": second.to(parameter.dtype)}
    if group.get("amsgrad"):
        state["max_exp_avg_sq"] = state["exp_avg_sq"].clone()
    return state


def adopt_moments(optimizer) -> Tuple[int, int]:
    """Every parameter's loaded moments in ``optimizer``'s own form (see above): rewritten
    from another backend's where they came from one, left as they are where they did not.
    Returns (rewritten, dropped): a state no backend here can read starts fresh."""
    own = "state1" if _bitsandbytes(optimizer) else "exp_avg"
    rewritten = dropped = 0
    for gindex, group in enumerate(optimizer.param_groups):
        for pindex, parameter in enumerate(group["params"]):
            entry = optimizer.state.get(parameter)
            if not entry or not ({"exp_avg", "state1", BNB_WRAPPED} & set(entry)):
                continue
            if own in entry and torch.is_tensor(entry[own]):
                continue                     # already in its own form (parts are not)
            moments = adam_moments(entry)
            try:
                if moments is None or moments[0].numel() != parameter.numel():
                    raise ValueError("unreadable moments")
                optimizer.state[parameter] = _own_form(optimizer, group, gindex, pindex, parameter, moments)
                rewritten += 1
            except Exception:
                optimizer.state.pop(parameter, None)
                dropped += 1
    return rewritten, dropped
