"""One ``brain.pt`` from a core and the senses trained elsewhere, and back.

A checkpoint written by a split run is the single-machine trainer's checkpoint: the
model's state under its usual names (``visual_cortex.*`` beside everything else), the
EMA copy's under ``modules_.<region>.*``, and the optimizer's state in the layout a
``LifespanTrainer`` on one machine builds — its two parameter groups, in its order —
so it loads on one machine with nothing converted, and loads into a split run by the
same names.

Optimizer states are moved by parameter *name*: each side knows the names of the
parameters in its own groups, and every per-parameter entry (Adam's moments and step,
or an 8-bit optimizer's quantized ones) belongs to exactly one parameter.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..optim import parameter_groups

GroupNames = List[List[str]]


def layout(cfg) -> GroupNames:
    """The parameter names of the single-machine trainer's optimizer groups, in order.

    Built on the meta device: no memory, and the names and order are the real ones."""
    from ..brain import Brain
    from ..memory import NarrativeCortex

    with torch.device("meta"), torch.random.fork_rng(devices=[]):
        brain = Brain(cfg)
        narrative = NarrativeCortex(cfg)
    groups = parameter_groups(brain, cfg.weight_decay)
    groups[0]["params"] += [p for p in narrative.parameters() if p.requires_grad and p.ndim > 1]
    groups[1]["params"] += [p for p in narrative.parameters() if p.requires_grad and p.ndim <= 1]
    names = {id(p): n for n, p in brain.named_parameters()}
    names.update({id(p): f"narrative.{n}" for n, p in narrative.named_parameters()})
    return [[names[id(p)] for p in group["params"]] for group in groups]


def region_layout(region: str, cfg) -> GroupNames:
    """A sense's own optimizer groups by name, as ``RegionRunner`` builds them."""
    from .runner import build_region

    with torch.device("meta"), torch.random.fork_rng(devices=[]):
        module = build_region(region, cfg)
    groups = parameter_groups(module, cfg.weight_decay)
    names = {id(p): f"{region}.{n}" for n, p in module.named_parameters()}
    return [[names[id(p)] for p in group["params"]] for group in groups]


def _entries(names: GroupNames, state_dict: dict) -> Tuple[Dict[str, dict], List[dict]]:
    """Each named parameter's optimizer entry in ``state_dict`` (by the names in
    ``names``, group by group), and the state's own groups. Raises ``ValueError`` when
    the state and its names disagree on how many groups there are or how many parameters
    a group holds: moving entries by position between mismatched layouts would hand one
    parameter another's moments."""
    groups = state_dict.get("param_groups") or []
    if len(groups) != len(names):
        raise ValueError(f"optimizer state has {len(groups)} groups, its names {len(names)}")
    found: Dict[str, dict] = {}
    for group, group_names in zip(groups, names):
        indices = group.get("params") or []
        if len(indices) != len(group_names):
            raise ValueError("optimizer state and its names disagree on a group's size")
        for index, name in zip(indices, group_names):
            entry = state_dict.get("state", {}).get(index)
            if entry is not None:
                found[name] = entry
    return found, groups


def merge_optimizer_states(parts: Sequence[Tuple[GroupNames, dict]],
                           names: GroupNames) -> dict:
    """An optimizer state for the groups ``names`` from ``parts`` — each a (group
    names, state dict) pair. Hyperparameters come from the first part's groups; a
    parameter no part holds starts with no state, as a fresh optimizer's does."""
    found: Dict[str, dict] = {}
    template: Optional[List[dict]] = None
    for part_names, state_dict in parts:
        if not state_dict:
            continue
        entries, groups = _entries(part_names, state_dict)
        found.update(entries)
        if template is None:
            template = groups
    if template is None:
        raise ValueError("no optimizer state to merge")
    if len(template) != len(names):
        raise ValueError("the parts' optimizer groups do not match the layout's")
    state: Dict[int, dict] = {}
    groups_out = []
    index = 0
    for group, group_names in zip(template, names):
        out = {k: copy.deepcopy(v) for k, v in group.items() if k != "params"}
        out["params"] = []
        for name in group_names:
            if name in found:
                state[index] = found[name]
            out["params"].append(index)
            index += 1
        groups_out.append(out)
    return {"state": state, "param_groups": groups_out}


def model_parts(model_state: Dict[str, torch.Tensor], regions: Sequence[str]
                ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
    """A Brain's state into the core's part and each sense's (its own key names)."""
    core: Dict[str, torch.Tensor] = {}
    split: Dict[str, Dict[str, torch.Tensor]] = {r: {} for r in regions}
    for key, value in model_state.items():
        region = next((r for r in regions if key.startswith(r + ".")), None)
        if region is None:
            core[key] = value
        else:
            split[region][key[len(region) + 1:]] = value
    return core, split


def target_parts(target_state: Dict[str, torch.Tensor], regions: Sequence[str]
                 ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
    """The EMA copy's state into the core's part and each sense's. Unlike
    ``model_parts``, a sense's keys keep their ``modules_.<region>.`` prefix: that is
    how the target is saved on either side."""
    core: Dict[str, torch.Tensor] = {}
    split: Dict[str, Dict[str, torch.Tensor]] = {r: {} for r in regions}
    for key, value in target_state.items():
        region = next((r for r in regions if key.startswith(f"modules_.{r}.")), None)
        if region is None:
            core[key] = value
        else:
            split[region][key] = value
    return core, split
