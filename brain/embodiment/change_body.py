"""Moving the self to another body: ``change_body`` and its command line.

The owner's plan: the being grows up in a simulated human body, moves to a simulated
humanoid robot (``optimus_like``), and at the end to a real one. Each move keeps who it
is. ``change_body`` does to a checkpoint what ``brain/modalities.py``'s
``change_modalities`` does for a sense gained or lost, for a whole body:

**Carried, byte for byte** — everything that is not the body: the workspace, memory
(the hippocampus, the episodic store and the life memory beside the checkpoint), the
self-system, language in both directions, perception of the world (vision, hearing,
the scene's things), choosing, drives, the connections it formed; their EMA copies and
optimizer moments; its name (``<checkpoint>.identity.json``), its autobiography, the
people it knows. None of these is about which body it is in.

**Carried, then adapting** (``adaptation.BODY_SPECIFIC``) — what maps commands to
consequences in a body: the motor cortex (what to aim at and which verb is still
right; how far a step takes it is not), the cerebellum's forward model (what its own
action will change), and the body's own token in the workspace (proprioception, the
efference copy's token, which body it is in). They start from what the old body taught
— a better start than nothing, since most of what a body does is the same kind of thing
— and re-learn in the adaptation phase (``adaptation.py``) and in life.

**Reset, with the reason:**

* the optimizer's moments for the body's own parameters — they hold the old body's
  gradient statistics, and a new body needs steps sized for its own;
* the motor cortex's exploration (``log_std``) is opened back to a newborn's width
  where it had narrowed — a new body is explored again, as an infant's is;
* nothing is re-initialised: a weight is never thrown away because the body changed.
  (A sense the new body does not have is: see below.)

**Senses** follow the body: one the old body had and the new one lacks is lost through
the modalities machinery (its region dropped, said plainly); one the new body adds that
this brain can be made with is gained (built fresh). A sense the body adds that no
modality perceives yet (a depth camera, a battery gauge, on a checkout without them) is
recorded as the body's, not yet the brain's.

**Interoception** is remapped by name and meaning: the world-body channels keep their
names, and what feeds each is the new body's (``bodies.FEEDS``: a human's ``energy`` is
food, a robot's is its battery) — so "I need to refill" carries. Where the brain has a
dedicated channel for the new meaning (``bodies.ALIASES``: ``battery`` for ``energy``),
its untrained columns start as a copy of the old channel's.

**Remembered.** The checkpoint keeps ``body`` (the body it is in now) and
``body_history`` (every change: from, to, when, what carried, adapted and reset, and the
adaptation's curve once it has run); its autobiography gets a ``body`` episode ("I have
a new body: ..."), and the journal the night consolidates says it in words, so the
night puts it into the weights.

Command line::

    python -m brain.embodiment.change_body --checkpoint runs/brain.pt \\
        --from human_adult --to optimus_like --adapt 200 --measure

writes the changed checkpoint (in place, the old one kept as a generation, or ``--out``)
and prints what carried, the adaptation curve against chance, and the continuity checks
(``brain/eval/body_change.py``). ``docs/body-change.md`` has the whole story, and what
will differ when the new body is a real robot.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from . import bodies
from .adaptation import BODY_SPECIFIC, body_specific

#: Senses a body may have that are modalities a brain can be made with.
SENSE_MODALITY = {"vision": "vision", "hearing": "hearing", "depth": "depth"}
#: The motor cortex's exploration at birth (``MotorCortex.log_std``'s initial value).
NEWBORN_LOG_STD = -0.5


# ------------------------------------------------------------------ reading
def body_of(payload: dict) -> bodies.BodyDescriptor:
    """The body a checkpoint's brain is in: its ``body`` record, else the human body
    (every checkpoint written before bodies could change lived in one)."""
    record = payload.get("body") if isinstance(payload, dict) else None
    if isinstance(record, dict) and record.get("figures"):
        try:
            return bodies.BodyDescriptor.from_dict(record)
        except (KeyError, TypeError, ValueError):
            pass
    if isinstance(record, str):
        return bodies.load(record)
    return bodies.HUMAN


def _config(payload: dict):
    from ..config import config_from_stored

    return config_from_stored(payload.get("config") or {})


# ------------------------------------------------------------------ senses
def sense_change(old: bodies.BodyDescriptor, new: bodies.BodyDescriptor, cfg):
    """``(modalities now, gained, lost, body only)``: the brain's modalities in the new
    body, the senses gained and lost as modalities, and the senses the body adds that no
    modality of this brain perceives yet."""
    from ..config import KNOWN_MODALITIES
    from ..modalities import present

    was = list(present(cfg))
    gained = [s for s in new.senses if s not in old.senses]
    lost = [s for s in old.senses if s not in new.senses]
    now = list(was)
    as_gained, as_lost, body_only = [], [], []
    for sense in lost:
        modality = SENSE_MODALITY.get(sense)
        if modality in now:
            now.remove(modality)
            as_lost.append(modality)
    for sense in gained:
        modality = SENSE_MODALITY.get(sense)
        if modality is not None and modality in KNOWN_MODALITIES:
            if modality not in now:
                now.append(modality)
                as_gained.append(modality)
        else:
            body_only.append(sense)
    return tuple(now), as_gained, as_lost, body_only


# ------------------------------------------------------------- interoception
def remap_interoception(state: Dict[str, torch.Tensor], old: bodies.BodyDescriptor,
                        new: bodies.BodyDescriptor, channels: Optional[Sequence[str]] = None,
                        groups: Optional[Dict[str, Sequence[str]]] = None) -> Dict[str, str]:
    """Carry what it learned to read from a channel to the channel that now has that
    meaning (``bodies.ALIASES``): an untrained (all-zero) column of a dedicated channel
    the new body feeds starts as the old meaning's column, in every weight that reads
    interoception (the thalamic relay, each interoceptive token's first layer). Returns
    each world-body channel's change of meaning, in words. ``channels``/``groups``
    default to the brain's (``interoception.CHANNELS``, ``InteroceptiveEncoder.GROUPS``)."""
    from ..selfhood.interoception import CHANNELS, InteroceptiveEncoder

    channels = list(channels or CHANNELS)
    groups = dict(groups or InteroceptiveEncoder.GROUPS)
    was, now = old.feeding(), new.feeding()
    meanings = {name: f"{was.get(name, '-')} -> {now[name]}" for name in now
                if was.get(name) != now[name] and name in channels}
    for channel, meaning_of in bodies.ALIASES.items():
        if channel not in channels or meaning_of not in channels:
            continue
        if channel not in now or channel in was:   # only into a body that newly feeds it
            continue
        copied = []
        relay = state.get("thalamus.relay.0.weight")
        if relay is not None and relay.dim() == 2:
            source, target = channels.index(meaning_of), channels.index(channel)
            if target < relay.shape[1] and source < relay.shape[1] \
                    and not relay[:, target].any():
                relay = relay.clone()
                relay[:, target] = relay[:, source]
                state["thalamus.relay.0.weight"] = relay
                copied.append("thalamus")
        for group, members in groups.items():
            key = f"self_system.encoder.projections.{group}.0.weight"
            weight = state.get(key)
            members = list(members)
            if weight is None or channel not in members or meaning_of not in members:
                continue
            source, target = members.index(meaning_of), members.index(channel)
            if target < weight.shape[1] and not weight[:, target].any():
                weight = weight.clone()
                weight[:, target] = weight[:, source]
                state[key] = weight
                copied.append(group)
        if copied:
            meanings[channel] = (f"a dedicated channel: starts as {meaning_of} "
                                 f"({', '.join(copied)})")
    return meanings


# ------------------------------------------------------------------ resets
#: The body descriptor's readings (``scene.BodyInput``): zero at birth, so a checkpoint
#: written before they existed is given them as zeros — exactly what a new brain has.
READINGS = (".build.weight", ".gain.weight")


def _shapes(cfg) -> Dict[str, Tuple[int, ...]]:
    from ..brain import Brain

    with torch.device("meta"), torch.random.fork_rng(devices=[]):
        return {k: tuple(v.shape) for k, v in Brain(cfg).state_dict().items()}


def _give_readings(out: dict, cfg) -> List[str]:
    """The descriptor's readings, as zeros, where the checkpoint predates them."""
    added = []
    for name, shape in _shapes(cfg).items():
        if body_specific(name) and name.endswith(READINGS) and name not in out["model"]:
            out["model"][name] = torch.zeros(shape)
            if isinstance(out.get("target"), dict):
                out["target"].setdefault(f"modules_.{name}", torch.zeros(shape))
            added.append(name)
    return added


def _layout(cfg, payload: dict) -> List[List[str]]:
    """The trainer's optimizer groups by parameter name for this checkpoint's brain, as
    this code lays them out: ``assemble.layout`` (the descriptor's readings included),
    then the connections it formed, last in each group in their order — where the
    trainer puts them (``connectome_training.adopt``)."""
    from ..brain import Brain
    from ..regionparallel.assemble import layout
    from ..regions.connectome import recreate

    groups = [list(g) for g in layout(cfg)]
    model = payload.get("model") or {}
    prefix = "connectome.pathways."
    order = list((payload.get("connectome") or {}).get("pathways") or [])
    for key in model:
        name = key[len(prefix):].split(".", 1)[0] if key.startswith(prefix) else None
        if name and name not in order:
            order.append(name)
    if not order:
        return groups
    with torch.device("meta"), torch.random.fork_rng(devices=[]):
        brain = Brain(cfg)
        recreate(brain, {f"{prefix}{name}.": None for name in order})
    pathways = getattr(getattr(brain, "connectome", None), "pathways", {}) or {}
    for name in order:
        if name not in pathways:
            continue
        for part, parameter in pathways[name].named_parameters():
            if parameter.requires_grad:
                groups[0 if parameter.ndim > 1 or len(groups) == 1 else 1].append(
                    f"{prefix}{name}.{part}")
    return groups


def _relay_moments(out: dict, cfg, saved_model: Dict[str, torch.Tensor],
                   payload: dict) -> Optional[int]:
    """The optimizer's moments re-laid by name for this code's layout of the brain (the
    descriptor's readings included, with none), and the body's own forgotten. Returns how
    many were forgotten, or None when the checkpoint's optimizer cannot be read by name:
    it is then kept as it was."""
    optimizer = out.get("optimizer")
    if not isinstance(optimizer, dict) or not optimizer.get("param_groups"):
        return None
    try:
        from ..checkpoint import layout_before
        from ..regionparallel.assemble import _entries, merge_optimizer_states

        full = _layout(cfg, payload)
        saved = layout_before(full, saved_model)
        _, groups = _entries(saved, optimizer)
    except Exception:            # never fail a change of body over moments
        return None
    by_index = {}
    for group, names in zip(groups, saved):
        by_index.update(zip(group["params"], names))
    state = {i: v for i, v in (optimizer.get("state") or {}).items()
             if not body_specific(by_index.get(i, ""))}
    forgotten = len(optimizer.get("state") or {}) - len(state)
    try:
        out["optimizer"] = merge_optimizer_states(
            [(saved, {"state": state, "param_groups": groups})], full)
    except ValueError:
        return None
    return forgotten


def _reopen_exploration(model: Dict[str, torch.Tensor]) -> bool:
    key = "motor_cortex.log_std"
    value = model.get(key)
    if value is None:
        return False
    opened = torch.clamp(value, min=NEWBORN_LOG_STD)
    if torch.equal(opened, value):
        return False
    model[key] = opened
    return True


def config_after(payload: dict):
    """The config a brain moved by ``change_body`` is loaded with: the checkpoint's own,
    with the modalities its body gives it (``change_modalities`` then does the rest at
    load, as for any change of senses — the checkpoint keeps the config that wrote it)."""
    cfg = _config(payload)
    history = payload.get("body_history") or []
    if history and isinstance(history[-1], dict):
        modalities = (history[-1].get("senses") or {}).get("modalities")
        if modalities:
            cfg = dataclasses.replace(cfg, modalities=tuple(modalities))
    return cfg


# ------------------------------------------------------------------ the change
def change_body(payload: dict, old_spec=None, new_spec=None, *, log: Callable[[str], None] = print,
                now: Optional[float] = None, age_years: Optional[float] = None) -> dict:
    """A checkpoint of a brain in ``old_spec``'s body, moved to ``new_spec``'s (see the
    module docstring). ``old_spec`` None: the body the checkpoint records. Returns a new
    payload, loadable into a brain made with ``config_after(payload)``; the one given is
    not changed."""
    from ..modalities import change_modalities, embodied, present, text

    old = body_of(payload) if old_spec is None else bodies.load(old_spec)
    new = bodies.load(new_spec)
    recorded = body_of(payload)
    if old_spec is not None and payload.get("body") and recorded.name != old.name:
        log(f"Note: this checkpoint says it is in {recorded.name}, not {old.name}; "
            f"the change is made from {old.name} as asked.")
    cfg = _config(payload)
    if not embodied(cfg):
        raise ValueError("this brain has no body to change: it was made without the scene "
                         "modality (--modalities text,scene gives it one)")
    out = dict(payload)
    out["model"] = dict(payload.get("model") or {})
    if isinstance(payload.get("target"), dict):
        out["target"] = dict(payload["target"])

    # The body's readings exist (zero where the checkpoint predates them), the optimizer
    # is laid out for them, and the body's own moments are forgotten.
    _give_readings(out, cfg)
    forgotten = _relay_moments(out, cfg, payload.get("model") or {}, payload)

    # Senses follow the body, through the modalities machinery.
    modalities, gained, lost, body_only = sense_change(old, new, cfg)
    new_cfg = dataclasses.replace(cfg, modalities=modalities)
    if gained or lost:
        out = change_modalities(out, new_cfg, _shapes(new_cfg), log=log)
    model = out["model"]
    body_keys = sorted(k for k in model if body_specific(k))

    # Interoception, remapped by name and meaning.
    meanings = remap_interoception(model, old, new)

    # Resets, each for a reason.
    resets = []
    if forgotten:
        resets.append(f"optimizer moments of the body's own parameters ({forgotten}): they "
                      f"hold the old body's gradient statistics")
    elif forgotten is None and out.get("optimizer"):
        resets.append("nothing of the optimizer: its layout could not be read by name, so "
                      "every moment is kept (the trainer re-lays them when it loads)")
    if _reopen_exploration(model):
        resets.append("the motor cortex's exploration (log_std) opened back to a newborn's "
                      "width: a new body is explored again")

    carried = len([k for k in model if not body_specific(k)])
    adapting = sorted({prefix.rstrip(".") for prefix in BODY_SPECIFIC
                       if any(k.startswith(prefix) for k in body_keys)})
    history = list(payload.get("body_history") or [])
    entry = {
        "from": old.name, "to": new.name, "at": time.time() if now is None else now,
        "steps": int(payload.get("steps", 0) or 0),
        "from_body": old.as_dict(), "to_body": new.as_dict(),
        "differences": old.differences(new),
        "carried": carried, "adapting": adapting, "reset": resets,
        "senses": {"gained": gained, "lost": lost, "body_only": body_only,
                   "modalities": list(present(new_cfg))},
        "interoception": meanings,
        "adaptation": None,
    }
    history.append(entry)
    out["body"] = new.as_dict()
    out["body_history"] = history

    # Its autobiography: what happened to it, in its own words.
    self_state = out.get("self_model")
    if isinstance(self_state, dict):
        from ..selfhood.self_model import SelfModel

        record = SelfModel()
        record.load_state(copy.deepcopy(self_state))
        remember(record, old, new, age_years=age_years)
        out["self_model"] = record.state()

    log(f"Its body changes from {old.title} to {new.title}: " + "; ".join(old.differences(new))
        + ".")
    log(f"CARRIED unchanged: {carried} tensors — the workspace, memory, the self, language, "
        f"perception, choosing, drives, its name, its autobiography and the people it knows.")
    log(f"ADAPTING (kept, then re-learned): {len(body_keys)} tensors — {', '.join(adapting)}.")
    log("RESET: " + ("; ".join(resets) if resets else "nothing") + ".")
    if gained or lost or body_only:
        log(f"SENSES: {('gains ' + text(gained)) if gained else 'gains no modality'}; "
            f"{('loses ' + text(lost)) if lost else 'loses none'}"
            + (f"; the body adds {text(body_only)}, which this brain does not perceive yet"
               if body_only else "") + ".")
    if meanings:
        log("INTEROCEPTION by meaning: " + "; ".join(f"{k}: {v}" for k, v in meanings.items())
            + ".")
    log(f"It is told: \"{told(old, new)}\"")
    return out


def told(old: bodies.BodyDescriptor, new: bodies.BodyDescriptor) -> str:
    """What it is told, and what its autobiography says, of the change."""
    return (f"I have a new body: {new.describe()}. Before, I lived in {old.title}. "
            f"I am the same; my body is different, and I am learning how it moves.")


def remember(self_model, old: bodies.BodyDescriptor, new: bodies.BodyDescriptor,
             journal: Optional[Path] = None, age_years: Optional[float] = None) -> None:
    """Its autobiography (a ``body`` episode) and the journal the night consolidates."""
    if self_model is not None and callable(getattr(self_model, "remember_self", None)):
        self_model.remember_self(kind="body", text=told(old, new), state=None,
                                 age_years=float(age_years or 0.0), source="told", salience=1.0)
    if journal is not None:
        journal = Path(journal)
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as handle:
            handle.write(f"What body do you have?\nI have a new body: {new.describe()}.\n\n"
                         f"What body did you have before?\nBefore, I lived in {old.title}.\n\n"
                         f"Are you still you?\nYes. I am the same; my body is different, and "
                         f"I am learning how it moves.\n\n")


# ------------------------------------------------------------------ writing it
def _siblings(source: Path, target: Path) -> None:
    """What lives beside a checkpoint (its name, episodes, autobiography) goes with it
    when the changed brain is written somewhere else."""
    for suffix in (".identity.json", ".episodes", ".self.json"):
        found = source.with_name(source.name + suffix)
        if found.exists() and not target.with_name(target.name + suffix).exists():
            shutil.copy2(found, target.with_name(target.name + suffix))


def save_changed(changed: dict, target, source=None, journal: Optional[Path] = None) -> dict:
    """Write a changed checkpoint and what lives beside it: the config it loads with
    (``config_after``), its name and episodes (from ``source``, when written elsewhere),
    and the body episode in its autobiography's own file (``<checkpoint>.self.json``,
    which the trainer reads before the checkpoint's copy). ``journal``: the journal the
    night consolidates is told too. Returns ``safe_save``'s result."""
    from ..checkpoint import safe_save
    from ..config import write_config_sidecar
    from ..selfhood.self_model import SelfEpisode, SelfModel

    target = Path(target)
    result = safe_save(changed, target)
    if not result.get("saved"):
        return result
    write_config_sidecar(config_after(changed), target)
    if source is not None and Path(source) != target:
        _siblings(Path(source), target)
    entry = (changed.get("body_history") or [None])[-1]
    episodes = (changed.get("self_model") or {}).get("autobiography") or []
    told_now = episodes[-1] if episodes and episodes[-1].get("kind") == "body" else None
    life = target.with_name(target.name + ".self.json")
    if life.exists() and told_now is not None:
        record = SelfModel.load(life)
        if not record.autobiography or record.autobiography[-1].text != told_now["text"]:
            record.autobiography.append(SelfEpisode(**told_now))
            record.save(life)
    if journal is not None and entry is not None:
        remember(None, bodies.BodyDescriptor.from_dict(entry["from_body"]),
                 bodies.BodyDescriptor.from_dict(entry["to_body"]), journal=journal)
    return result


# ------------------------------------------------------------------ command line
def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``python -m brain.embodiment.change_body --checkpoint ... --to BODY``.
    Returns the exit status (``run``'s)."""
    parser = argparse.ArgumentParser(
        prog="python -m brain.embodiment.change_body",
        description="Move a being to another body, keeping who it is (docs/body-change.md).")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--from", dest="old", default=None,
                        help="the body it is in (default: what the checkpoint records)")
    parser.add_argument("--to", dest="new", required=True,
                        help=f"the body it moves to ({', '.join(bodies.known())}, or a body file)")
    parser.add_argument("--adapt", type=int, default=0, metavar="STEPS",
                        help="steps of body babbling and self-observation after the change")
    parser.add_argument("--measure", action="store_true",
                        help="measure agency and body ownership in the reference world before, "
                             "right after and during adaptation (with chance levels)")
    parser.add_argument("--points", default="", help="adaptation steps to measure at, e.g. 25,50,100")
    parser.add_argument("--episodes", type=int, default=4, help="episodes per measure")
    parser.add_argument("--out", type=Path, default=None,
                        help="where to write it (default: in place; the old file is kept as a generation)")
    parser.add_argument("--journal", type=Path, default=None,
                        help="the journal the night consolidates (it is told of its new body)")
    parser.add_argument("--memory", type=Path, default=None,
                        help="its life memory (people/, lifelog/) to check is untouched")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return run(args)


def run(args) -> int:
    """Move the checkpoint's being into the new body and write it: optionally measure agency and
    body ownership before, adapt for ``--adapt`` steps (measuring along the way with
    ``--measure``), keep the adapted body-specific weights, save (the old file kept as a
    generation) and print the continuity checks. Returns 0 when they pass, 2 when they do not, 1
    when nothing was written."""
    from ..brain import Brain
    from ..checkpoint import load_compatible
    from ..eval import body_change as checks
    from .adaptation import Adaptation, curve, describe, measure

    source = Path(args.checkpoint)
    memory_before = checks.fingerprint(args.memory)
    from ..checkpoint import load_payload    # any optimizer backend's brain
    payload = load_payload(source, map_location="cpu")
    cfg = _config(payload)
    old = body_of(payload) if args.old is None else bodies.load(args.old)
    new = bodies.load(args.new)
    torch.manual_seed(args.seed)
    before = Brain(cfg).eval()
    load_compatible(before, payload["model"])
    rows: List[Dict[str, float]] = []
    if args.measure:
        rows.append({"step": -1.0, **measure(before, cfg, old, episodes=args.episodes)})
        print(describe(f"{old.name}, before", rows[-1]))

    changed = change_body(payload, old, new)
    new_cfg = config_after(changed)
    torch.manual_seed(args.seed)
    brain = Brain(new_cfg).eval()
    load_compatible(brain, changed["model"])
    points = [int(p) for p in str(args.points).split(",") if p.strip()]
    if args.adapt > 0:
        if args.measure:
            rows += curve(brain, new_cfg, new, steps=args.adapt, points=points,
                          episodes=args.episodes, seed=args.seed)
        else:
            Adaptation(brain, new_cfg, new, seed=args.seed).run(args.adapt)
    elif args.measure:
        rows.append({"step": 0.0, **measure(brain, new_cfg, new, episodes=args.episodes)})
        print(describe(f"{new.name}, right after", rows[-1]))
    adapted = {k: v.detach().cpu() for k, v in brain.state_dict().items()}
    changed["model"] = {**changed["model"], **{k: v for k, v in adapted.items() if body_specific(k)}}
    if rows:
        changed["body_history"][-1]["adaptation"] = rows
        changed["body_history"][-1]["adapted_steps"] = int(args.adapt)

    target = Path(args.out) if args.out else source
    result = save_changed(changed, target, source=source, journal=args.journal)
    if not result.get("saved"):
        print(f"Not written: {result.get('reason')}")
        return 1
    report = checks.continuity(payload, changed, before, brain, cfg, new_cfg,
                               checkpoint=source, target=target, memory=args.memory,
                               memory_before=memory_before, curve=rows)
    for line in checks.lines(report):
        print(line)
    print(f"Written: {target} (it is in {new.name} now; body_history has "
          f"{len(changed['body_history'])} change(s)).")
    return 0 if report.passed else 2


if __name__ == "__main__":
    sys.exit(main())
