"""Checkpoint loading and saving that survives a long unattended run.

Two separate problems.

**Architecture drift.** As the brain grows, old checkpoints stop matching the current
module exactly. ``load_compatible`` copies every parameter whose name and shape still
match and reports the rest, so growing the brain never hard-crashes and never silently
loads mismatched weights. This is also what makes module-wise pretraining possible.
Two growths are carried forward rather than skipped: the action space
(``migrate_action_space``) and the interoceptive channel list
(``migrate_interoception``). Parameters added since a checkpoint was written
(``ADDED_SINCE``) start fresh without costing every other parameter its optimizer
moments (``layout_before``).

**Losing everything at hour 400.** A single checkpoint file overwritten in place is one
bad step away from destroying a fortnight of work: if a NaN appears and the next save
succeeds, the last good state is gone. So saves are validated before they are written,
several generations are kept, milestones are copied somewhere they will never be
rotated away, and loading falls back through the generations until one loads.

**A durable history** (``HISTORY_ENV``, docs/data.md). The generations are the last few
saves only. Every save is also kept in ``<folder>/history/<name>/<when>.pt``, as a hard link
to the file just written (no copy: it costs disk only once the checkpoint is replaced), and
the history keeps, by default, the newest save of each of the last 7 days it saved on, of
each of the last 52 weeks, and of every month for good (``HBP_CHECKPOINT_HISTORY="7,52,all"``;
``off``: the generations alone, as before). That policy is the only thing that deletes a
saved state: the rotation never deletes the only copy of one (a generation it would drop
that the history does not hold is put in the history first, for the policy to decide), and
the history never deletes its newest entry. Loading falls back through the history too,
newest first, after the generations.
"""

from __future__ import annotations

import datetime as dt
import os
import pickle
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


# The action set before the self could pick up instruments. Kept so a self trained on it
# can be carried forward rather than retrained: what it learned about attending, asking,
# reading, replaying and reporting stays; the two new actions start with no preference.
LEGACY_ACTIONS = ("attend", "ask", "read", "replay", "report")
# >>> think: the seven-action set before ``think`` (its own inner speech) was appended.
# Every action set a checkpoint may hold, oldest first; each is carried forward by name.
INSTRUMENT_ACTIONS = ("attend", "ask", "consult", "use_tool", "read", "replay", "report")
ACTION_HISTORY = (LEGACY_ACTIONS, INSTRUMENT_ACTIONS)
# <<< think

_ACTION_ROWS = ("basal_ganglia.action_head.2.weight", "basal_ganglia.action_head.2.bias")
_ACTION_TABLE = "agency.action_embedding.weight"
# >>> think: a formed connection from the choice (``regions/connectome.py``) reads the
# action logits and the value side by side, so its input columns grow with the actions.
_CHOICE_PATHWAY = ("connectome.pathways.choice->", ".down.weight")


def _earlier(count: int):
    """The earlier action set with ``count`` actions, or None."""
    return next((old for old in ACTION_HISTORY if len(old) == count), None)


def migrate_policy(saved: Dict[str, torch.Tensor], actions) -> Optional[Dict[str, torch.Tensor]]:
    """A saved basal-ganglia state (``action_head.*`` keys, as a Mind keeps it) for an
    earlier action set, carried into the current one; None if it cannot be."""
    from .regions.basal_ganglia import ACTIONS

    actions = tuple(actions or ())
    if actions not in ACTION_HISTORY:
        return None
    prefixed = {f"basal_ganglia.{k}": v for k, v in saved.items()}
    target = {}
    for name, tensor in prefixed.items():
        if any(name.endswith(suffix) for suffix in _ACTION_ROWS):
            target[name] = torch.empty((len(ACTIONS),) + tuple(tensor.shape[1:]))
    migrated, touched = migrate_action_space(prefixed, target)
    if len(touched) != len(target):
        return None
    return {k[len("basal_ganglia."):]: v for k, v in migrated.items()}
# <<< think


def migrate_action_space(
    state_dict: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Carry a policy over an earlier action set into the current one, row by row.

    Without this a checkpoint from before ``consult`` and ``use_tool`` existed — or from
    before ``think`` — would lose its entire learned policy: the shapes differ, so
    ``load_compatible`` would skip both tensors and the self would forget everything it
    had learned about when to look, ask and answer. Here each old action keeps its row
    under its new index, whichever earlier set (``ACTION_HISTORY``) the tensor holds.

    The new actions start neutral, not favoured and not penalised: the policy head
    gets zero weights (no state preference) and the mean of the old biases (average
    prior probability), and the agency table gets zero rows, which is what an untrained
    action is everywhere else — it reads as exactly zero control until it is used. A
    connection the brain formed from its choice reads zero from a new action's column.
    """
    from .regions.basal_ganglia import ACTIONS

    new_count = len(ACTIONS)
    migrated = dict(state_dict)
    touched: List[str] = []

    for name, tensor in state_dict.items():
        if name not in target or not torch.is_tensor(tensor):
            continue
        want = target[name].shape
        if any(name.endswith(suffix) for suffix in _ACTION_ROWS):
            old = _earlier(tensor.shape[0])
            if old is None or want[0] != new_count or tensor.shape[1:] != want[1:]:
                continue
            grown = torch.zeros(want, dtype=tensor.dtype, device=tensor.device)
            if tensor.dim() == 1:                       # bias: neutral prior
                grown.fill_(float(tensor.float().mean()))
            grown[[ACTIONS.index(a) for a in old]] = tensor
            migrated[name] = grown
            touched.append(name)
        elif name.endswith(_ACTION_TABLE):
            # The old actions + the null row, into the new actions + null.
            old = _earlier(tensor.shape[0] - 1)
            if old is None or want[0] != new_count + 1 or tensor.shape[1:] != want[1:]:
                continue
            grown = torch.zeros(want, dtype=tensor.dtype, device=tensor.device)
            grown[[ACTIONS.index(a) for a in old]] = tensor[: len(old)]
            grown[new_count] = tensor[len(old)]         # the null action stays the null action
            migrated[name] = grown
            touched.append(name)
        elif name.startswith(_CHOICE_PATHWAY[0]) and name.endswith(_CHOICE_PATHWAY[1]):
            # >>> think: columns are [action logits..., value]
            old = _earlier(tensor.shape[-1] - 1) if tensor.dim() == 2 else None
            if old is None or want[-1] != new_count + 1 or want[0] != tensor.shape[0]:
                continue
            grown = torch.zeros(want, dtype=tensor.dtype, device=tensor.device)
            grown[:, [ACTIONS.index(a) for a in old]] = tensor[:, : len(old)]
            grown[:, new_count] = tensor[:, len(old)]
            migrated[name] = grown
            touched.append(name)
            # <<< think
    return migrated, touched


def _interoceptive_inputs() -> Tuple[str, ...]:
    """Weights whose input columns are interoceptive channels: the thalamic relay's
    first layer, and each interoceptive token's first projection."""
    from .selfhood.interoception import InteroceptiveEncoder

    return ("thalamus.relay.0.weight",) + tuple(
        f"insula.encoder.projections.{group}.0.weight"
        for group in InteroceptiveEncoder.GROUPS)


def migrate_interoception(
    state_dict: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Carry weights that read interoceptive channels into a channel list that grew.

    Channels are appended, never inserted (``CHANNELS`` and each group in
    ``InteroceptiveEncoder.GROUPS`` are append-only), so an older weight's columns are
    the new weight's first columns. Without this the two body channels
    (``parts_available``, ``compute_available``) and the sense of disturbance
    (``disturbance``) would make the "condition" token's projection a different shape,
    ``load_compatible`` would skip it, and a trained brain would lose what it learned to
    read from its own tiredness and age.

    The appended columns are zero — what a new brain starts with too
    (``InteroceptiveEncoder.APPENDED``). That keeps the old function exactly: whatever
    the new channels read, a migrated brain perceives what it did before. They are not
    dead: training feeds the body channels a constant 1.0 and the disturbance channel
    the introspective head's probability, never exactly zero, so they take gradient
    from the first step. The thalamic relay is covered too: it reads every channel now
    (``sensor_dim`` 24), and a checkpoint made when it read the first 16 has its config
    widened when it is read (``config.config_from_stored``) and its relay's weight
    carried here, the 8 channels it never read starting at zero.
    """
    names = _interoceptive_inputs()
    migrated = dict(state_dict)
    touched: List[str] = []
    for name, tensor in state_dict.items():
        if name not in target or not torch.is_tensor(tensor):
            continue
        if not any(name == n or name.endswith("." + n) for n in names):
            continue
        want = target[name].shape
        if tensor.dim() != 2 or len(want) != 2 or tensor.shape[0] != want[0] \
                or tensor.shape[1] >= want[1]:
            continue
        grown = torch.zeros(want, dtype=tensor.dtype, device=tensor.device)
        grown[:, : tensor.shape[1]] = tensor
        migrated[name] = grown
        touched.append(name)
    return migrated, touched


# >>> body: the world's verbs (world/api.py VERBS) are append-only; a body trained on an
# earlier list keeps what it learned of each verb when the list grows (API 3: go, stop).
WORLD_VERB_COUNTS = (16, 21)                 # API 1, API 2
_VERB_ROWS = ("motor_cortex.verb.2.weight", "motor_cortex.verb.2.bias")
#: Efference copies: [locomotion (5), one column per verb, then 5 more] (brain/embodiment/senses.py).
_EFFERENCE_INPUTS = ("scene_cortex.efference.0.weight", "cerebellum.efference.copy.weight")
_LOCOMOTION_COLUMNS = 5


def migrate_world_verbs(
    state_dict: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Carry the motor cortex's verb head and the efference copy's weights into a longer
    verb list. Verbs are appended, so an old verb keeps its index: its row of the verb
    head is kept (a new verb's row is zero, its bias the old mean: neutral), and its
    column of an efference weight too (the columns after the verbs move along; a new
    verb's column is zero, so the copy reads exactly what it did before)."""
    from world.api import VERBS

    count = len(VERBS)
    migrated = dict(state_dict)
    touched: List[str] = []
    for name, tensor in state_dict.items():
        if name not in target or not torch.is_tensor(tensor) or target[name].shape == tensor.shape:
            continue
        want = target[name].shape
        if any(name == n or name.endswith("." + n) for n in _VERB_ROWS):
            old = tensor.shape[0]
            if old not in WORLD_VERB_COUNTS or want[0] != count or tensor.shape[1:] != want[1:]:
                continue
            grown = torch.zeros(want, dtype=tensor.dtype, device=tensor.device)
            if tensor.dim() == 1:
                grown.fill_(float(tensor.float().mean()))
            grown[:old] = tensor
            migrated[name] = grown
            touched.append(name)
        elif any(name == n or name.endswith("." + n) for n in _EFFERENCE_INPUTS):
            if tensor.dim() != 2 or tensor.shape[0] != want[0]:
                continue
            old = tensor.shape[1] - (want[1] - count)
            if old not in WORLD_VERB_COUNTS:
                continue
            split = _LOCOMOTION_COLUMNS + old
            grown = torch.zeros(want, dtype=tensor.dtype, device=tensor.device)
            grown[:, :split] = tensor[:, :split]
            grown[:, _LOCOMOTION_COLUMNS + count:] = tensor[:, split:]
            migrated[name] = grown
            touched.append(name)
    return migrated, touched
# <<< body


#: Parameters added to the brain after checkpoints had been written, by name prefix. A
#: checkpoint from before has no optimizer moments for them, so each group of its
#: optimizer state is shorter than the optimizer's and cannot be loaded by position.
#: ``layout_before`` re-lays it by name without them: they start fresh, as a new
#: parameter should, and every other parameter keeps its own moments.
ADDED_SINCE = ("anterior_cingulate.introspection.",
               # >>> anatomy: the self's regions' new parts, its cortex, the nuclei's gains and
               # the basal ganglia's loop through the thalamus (docs/brain-anatomy.md)
               "insula.anterior.", "amygdala.fast.", "anterior_cingulate.control.",
               "anterior_cingulate.token.", "anterior_cingulate.to_choice.",
               "anterior_cingulate.to_workspace.", "parietal.schema", "parietal.efference_in.",
               "temporoparietal.norm.",
               "temporoparietal.attend.", "temporoparietal.other.", "vta.vigor",
               "locus_coeruleus.gain", "basal_forebrain.", "self_cortex.", "default_mode.",
               "thalamus.gate.", "hypothalamus.motivation.", "hypothalamus.to_motor.",
               # <<< anatomy
               # >>> body change: the body descriptor's readings (brain/embodiment/bodies.py)
               "scene_cortex.build.", "motor_cortex.build.", "cerebellum.efference.build.",
               "cerebellum.efference.gain.",
               # <<< body change
               "social.",          # friendship: bonds into the brain, reading feelings
               # >>> objectives: the readout's heads per sense and the striatum's values of the
               # body's options (docs/training.md)
               "prefrontal_cortex.readout_heads.", "basal_ganglia.option_", "cerebellum.contrast.",
               # the nuclei's gains where they survive the workspace's norm
               "locus_coeruleus.integration", "basal_ganglia.from_words.",
               # round five: which words, the striatum's attention over them
               "basal_ganglia.word_attention.",
               # round five (docs/training.md): the locus coeruleus's drive of arousal
               "locus_coeruleus.arousal",
               # round six, continued: what each action of mind is worth, the striatum's values
               # of them from its input and from which words it heard
               "basal_ganglia.action_values.", "basal_ganglia.word_values.",
               # round six (docs/training.md, the world model): how much the cerebellum's prediction
               # stands on the trace of the place, and the usual moment a new place begins from
               "cerebellum.place_gain", "cerebellum.usual",
               # round eight (docs/training.md): the amygdala's lateral nucleus, what it takes in
               # of the felt body and the people in view (zero at first); the cerebellum's forward
               # model of its own voice (live in a new brain, zero for a life that gains it); who is
               # speaking, from the frozen speaker model, into borrowed hearing (zero at first)
               "amygdala.lateral.", "cerebellum.speech.", "auditory_cortex.voice.",
               # the inner compass (brain/regions/compass.py): the entorhinal cortex's head direction,
               # grid and the hippocampus's places; its token into the workspace
               "entorhinal.")


# >>> anatomy: the self's parts became regions of their own (docs/brain-anatomy.md). A checkpoint
# from before names them by where they were; each name is carried to where it is, weights,
# running scales and the optimizer's names alike, and nothing else changes.
ANATOMY_RENAMES: Tuple[Tuple[str, str], ...] = (
    ("self_system.encoder.", "insula.encoder."),
    ("self_system.affect.temperature_head.", "locus_coeruleus.temperature."),
    ("self_system.affect.", "amygdala.affect."),
    ("self_system.metacognition.", "anterior_cingulate.metacognition."),
    ("self_system.introspection.", "anterior_cingulate.introspection."),
    ("self_system.agency.", "parietal.agency."),
    ("self_system.rpe_scale", "vta.rpe_scale"),
    ("self_system.surprise_mean", "locus_coeruleus.surprise_mean"),
    ("self_system.surprise_var", "locus_coeruleus.surprise_var"),
    ("social.feeling.", "temporoparietal.feeling."),
    ("social.norm.", "temporoparietal.feeling_norm."),
)


def anatomical_name(name: str) -> str:
    """A tensor's name as the brain has it now: a part of the self named where it was
    (``self_system.affect...``) by the region it is in (``amygdala.affect...``)."""
    for old, new in ANATOMY_RENAMES:
        if name == old or (old.endswith(".") and name.startswith(old)):
            return new + name[len(old):]
    return name


def migrate_anatomy(state_dict: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """``state_dict`` with every tensor of the self's parts under its region's name, and the
    old names it carried (none: the same dict back)."""
    moved = [name for name in state_dict if anatomical_name(name) != name]
    if not moved:
        return state_dict, []
    return {anatomical_name(name): value for name, value in state_dict.items()}, moved


def migrate_anatomy_payload(payload: dict) -> dict:
    """A checkpoint's model and its optimizer's names carried to the regions' names. A
    checkpoint whose optimizer state has no names (laid out by position, the old way) has its
    moments dropped rather than handed to the wrong parameters: the self's parts are in other
    places in the order now, and same-shaped tensors would swap silently. Weights are never
    dropped. Anything else is returned as it was."""
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        return payload
    model, moved = migrate_anatomy(payload["model"])
    if not moved:
        return payload
    payload = dict(payload, model=model)
    names = payload.get("optimizer_names")
    if names:
        payload["optimizer_names"] = [[anatomical_name(n) for n in group] for group in names]
    elif payload.get("optimizer"):
        payload.pop("optimizer")
        print("Optimizer moments restart: this checkpoint's were laid out by position before the "
              "self's parts became regions, and cannot be carried by name. Its weights load.")
    payload["anatomy_migrated"] = len(moved)
    return payload


def seed_self_cortex(model: nn.Module, state_dict: Dict[str, torch.Tensor],
                     target: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """For a life from before its self cortex: that cortex's layers from its own workspace's.

    The self cortex is chosen from the donor's layers as the workspace is (evenly spaced); a
    life that predates it has the same donor's layers in its workspace, matured by its life.
    Each self-cortex layer takes the workspace layer of the same donor layer (or the nearest
    one of the same kind), and its entry norm the workspace's: it starts understanding what
    the workspace understands. What it writes out starts at zero (``regions/default_mode.py``),
    so the life computes exactly what it did. Returns the tensors to load (empty when the
    checkpoint has the self cortex, or the brain has none)."""
    prefix, source = "self_cortex.stack.", "prefrontal_cortex.workspace."
    wanted = [k for k in target if k.startswith(prefix)]
    if not wanted or any(k.startswith(prefix) for k in state_dict) \
            or not any(k.startswith(source) for k in state_dict):
        return quiet_new_pathways(state_dict, target) if state_dict else {}
    cortex = getattr(getattr(model, "self_cortex", None), "stack", None)
    workspace = getattr(getattr(model, "prefrontal_cortex", None), "workspace", None)
    if cortex is None or workspace is None or not hasattr(cortex, "layers"):
        return {}
    donors_self = donors_workspace = None
    try:
        from .regions import donor

        if donor.enabled(model.cfg):
            layout = donor.plan(model.cfg)
            donors_self, donors_workspace = layout.self_cortex, layout.workspace
    except Exception:                    # noqa: BLE001 — no plan: spaced evenly by position
        donors_self = None
    count = len(workspace.layers)
    kinds = [getattr(layer, "kind", None) for layer in workspace.layers]
    seeded: Dict[str, torch.Tensor] = {}
    for index, layer in enumerate(cortex.layers):
        kind = getattr(layer, "kind", None)
        same = [j for j in range(count) if kinds[j] == kind]
        if not same:
            continue
        if donors_self is not None and index < len(donors_self):
            want = donors_self[index]
            j = min(same, key=lambda j: (abs(donors_workspace[j] - want) if j < len(donors_workspace)
                                         else 10**6, j))
        else:
            spot = round(index * (count - 1) / max(len(cortex.layers) - 1, 1))
            j = min(same, key=lambda j: (abs(j - spot), j))
        for key in [k for k in wanted if k.startswith(f"{prefix}layers.{index}.")]:
            rest = key[len(f"{prefix}layers.{index}."):]
            value = state_dict.get(f"{source}layers.{j}.{rest}")
            if value is not None and value.shape == target[key].shape:
                seeded[key] = value.clone()
    entry = state_dict.get(f"{source}entry.weight")
    if f"{prefix}entry.weight" in target and entry is not None \
            and entry.shape == target[f"{prefix}entry.weight"].shape:
        seeded[f"{prefix}entry.weight"] = entry.clone()
    seeded.update(quiet_new_pathways(state_dict, target))
    return seeded


#: What a new brain starts live and a life that gains it starts at zero: the default mode's
#: projections into the self tokens, choosing and speech, and the hypothalamus's pull on
#: choosing and acting (docs/brain-anatomy.md).
QUIET_FOR_A_LIFE = ("default_mode.to_workspace.", "default_mode.to_choice.", "default_mode.to_speech.",
                    # the insula's feeling into the default mode: its last layer only (in a wide
                    # brain a low-rank pair; both zero would leave neither a gradient)
                    "default_mode.feeling.weight", "default_mode.feeling.bias", "default_mode.feeling.1.",
                    "default_mode.interoceptive.",
                    # round six: the felt state's channels against how it usually feels, the
                    # token it says how it is from beside the write into speech (zero in a new
                    # brain too: a new pathway)
                    "default_mode.felt_now.",
                    "hypothalamus.motivation.", "hypothalamus.to_motor.",
                    # the striatum's values of the body's options (zero: worth nothing to aim
                    # at more than anything else, until it learns; docs/training.md)
                    "basal_ganglia.option_query.",
                    # the striatum's input from the moment's words, as the workspace holds them,
                    # and from which words they were (its attention's output)
                    "basal_ganglia.from_words.", "basal_ganglia.word_attention.out.",
                    # the locus coeruleus's drive of arousal: a life that gains it feels what it
                    # did until it learns one
                    "locus_coeruleus.arousal",
                    # what each action of mind is worth: nothing more than another, until a choice
                    # earns something (docs/training.md, round six continued)
                    "basal_ganglia.action_values.", "basal_ganglia.word_values.",
                    # round six: how much the cerebellum's prediction stands on the trace of the
                    # place (a buffer): a life that gains it predicts what it did
                    "cerebellum.place_gain",
                    # round eight: the cerebellum's forward model of its own voice, which the hearing
                    # pathway takes from what it hears: a life that gains it hears what it did
                    "cerebellum.speech.",
                    # the inner compass's token joins the workspace only once a night keeps what it
                    # learned (``Compass.joined``): a life that gains it perceives what it did until then
                    "entorhinal.joined")


def quiet_new_pathways(state_dict: Dict[str, torch.Tensor],
                       target: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Zeros for ``QUIET_FOR_A_LIFE`` where ``state_dict`` (a checkpoint) does not have them: a
    life that gains these pathways computes exactly what it did until they learn."""
    return {name: torch.zeros_like(value) for name, value in target.items()
            if name.startswith(QUIET_FOR_A_LIFE) and name not in state_dict}
# <<< anatomy


def layout_before(names: List[List[str]], saved_model: Dict[str, torch.Tensor]) -> List[List[str]]:
    """Optimizer groups by parameter name (``names``) as a checkpoint whose model is
    ``saved_model`` laid them out: the parameters of ``ADDED_SINCE`` it does not have
    are left out. For a checkpoint that has them all, ``names`` unchanged."""
    def kept(name: str) -> bool:
        return not (name.startswith(ADDED_SINCE) and name not in saved_model)

    return [[name for name in group if kept(name)] for group in names]


def drop_mismatched_moments(optimizer) -> int:
    """Forget optimizer moments whose parameter changed shape.

    ``Optimizer.load_state_dict`` checks group sizes, never tensor shapes, so a moment
    for a parameter that has since grown loads silently and then fails at the first
    step — or, worse, broadcasts. Dropping it restarts that one parameter's statistics
    and leaves every other parameter's intact. Moments in another optimizer backend's form
    are then rewritten in this one's (``optim.adopt_moments``). Returns how many parameters
    start fresh.
    """
    from .optim import adopt_moments

    dropped = 0
    keys = ("exp_avg", "exp_avg_sq", "state1", "state2", "momentum_buffer")
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter)
            if not state:
                continue
            for key in keys:
                value = state.get(key)
                if torch.is_tensor(value) and value.numel() > 1 and value.numel() != parameter.numel():
                    optimizer.state.pop(parameter)
                    dropped += 1
                    break
    # Moments another optimizer backend wrote (bitsandbytes' on one machine, torch's on one
    # without it) are rewritten in this one's form; they would fail its first step otherwise.
    rewritten, unreadable = adopt_moments(optimizer)
    if rewritten:
        print(f"Optimizer moments of {rewritten} parameter(s) came from another optimizer backend; "
              f"carried into this one's form.")
    return dropped + unreadable


def load_compatible(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> Tuple[int, List[str], List[str]]:
    """Load matching parameters only.

    Returns (loaded_count, skipped_from_checkpoint, missing_in_checkpoint).
    """
    # >>> connectome: connections the brain formed exist before their weights load
    from .regions.connectome import recreate

    recreate(model, state_dict)
    # <<< connectome
    # The bridge to a local borrowed voice, when its checkpoint holds one (brain/regions/voice_bridge.py)
    from .regions.voice_bridge import recreate as recreate_voice_bridge

    recreate_voice_bridge(model, state_dict)
    target = model.state_dict()
    # >>> anatomy: the self's parts under their regions' names, and a self cortex for a life
    # from before it, from its own workspace
    state_dict, moved = migrate_anatomy(state_dict)
    if moved:
        print(f"Carried {len(moved)} tensor(s) of the self's parts to the regions they are in now "
              f"(insula, amygdala, anterior cingulate, parietal cortex, the nuclei, the "
              f"temporoparietal junction): docs/brain-anatomy.md.")
    seeded = seed_self_cortex(model, state_dict, target)
    if seeded:
        state_dict = {**state_dict, **seeded}
        print(f"Self cortex: its {len(getattr(model.self_cortex.stack, 'layers', []))} layers begin as "
              f"its own workspace's; what it writes starts at zero, so it computes what it did.")
    # <<< anatomy
    state_dict, migrated = migrate_action_space(state_dict, target)
    if migrated:
        print(
            f"Carried the learned policy into the larger action space "
            f"({len(migrated)} tensor(s)); the actions it did not have start neutral."
        )
    state_dict, verbs = migrate_world_verbs(state_dict, target)
    if verbs:
        print(
            f"Carried the body's learned actions into the world's longer verb list "
            f"({len(verbs)} tensor(s)); the new verbs start neutral."
        )
    state_dict, grown = migrate_interoception(state_dict, target)
    if grown:
        print(
            f"Carried {len(grown)} interoceptive weight(s) into the longer channel list; "
            f"the new channels start with no effect and are learned."
        )
    matched: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for name, tensor in state_dict.items():
        if name in target and target[name].shape == tensor.shape:
            matched[name] = tensor
        else:
            skipped.append(name)
    missing = [name for name in target if name not in matched]
    model.load_state_dict(matched, strict=False)
    return len(matched), skipped, missing


def find_corruption(state_dict: Dict[str, torch.Tensor], limit: int = 5) -> List[str]:
    """Names of tensors containing NaN or infinity.

    Checked *before* writing, because the alternative is discovering it after the good
    checkpoint has already been replaced.
    """
    bad: List[str] = []
    for name, tensor in state_dict.items():
        if torch.is_tensor(tensor) and tensor.is_floating_point():
            if tensor.numel() == 0:
                continue
            # min/max are reductions to a scalar, where isfinite(t).all() first
            # allocates a full-size bool tensor — and this runs at peak memory, right
            # after a training step, so on a tight card the check itself is what OOMs.
            # NaN propagates through both reductions and ±Inf is caught by one of them.
            hi, lo = tensor.max(), tensor.min()
            if not (torch.isfinite(hi) and torch.isfinite(lo)):
                bad.append(name)
                if len(bad) >= limit:
                    break
    return bad


def rotate(path: Path, keep: int, history: Optional["Policy"] = None) -> None:
    """Shift ``brain.pt`` -> ``brain.pt.1`` -> ``brain.pt.2`` …, dropping the oldest name. With a
    ``history`` policy, the oldest generation is first kept in the history when nothing else
    holds it (it is then the only copy of that save), and the history's policy decides."""
    if keep < 1 or not path.exists():
        return
    oldest = path.with_suffix(path.suffix + f".{keep}")
    if history is not None and oldest.exists() and oldest.stat().st_nlink == 1:
        keep_in_history(path, oldest)
    for generation in range(keep - 1, 0, -1):
        older, newer = path.with_suffix(path.suffix + f".{generation + 1}"), path.with_suffix(
            path.suffix + f".{generation}"
        )
        if newer.exists():
            newer.replace(older)
    path.replace(path.with_suffix(path.suffix + ".1"))


# ------------------------------------------------------------- the history
#: The history's policy: ``DAYS,WEEKS,MONTHS`` (``all`` for every one), or ``off``.
HISTORY_ENV = "HBP_CHECKPOINT_HISTORY"
HISTORY_DEFAULT = "7,52,all"
#: The history beside a checkpoint: ``<folder>/history/<checkpoint's name>/``.
HISTORY_DIR = "history"
#: An entry's name: when it was saved, in UTC (``Z``: in order across a change of clocks, where the
#: local time of the autumn night's repeated hour is not); an entry named before has local time.
_STAMP = "%Y-%m-%dT%H-%M-%S"
_UTC = "Z"

#: The newest save of each of the last ``days`` days, ``weeks`` ISO weeks and ``months`` months
#: (None: every one) that have a save.
Policy = Tuple[int, int, Optional[int]]


def history_policy(text: Optional[str] = None) -> Optional[Policy]:
    """The history's policy from ``text`` (default ``$HBP_CHECKPOINT_HISTORY``, else
    ``HISTORY_DEFAULT``): ``"DAYS,WEEKS,MONTHS"``, each a count or ``all``; None for ``off``
    (no history: the generations alone). ValueError for anything else."""
    text = (os.environ.get(HISTORY_ENV, HISTORY_DEFAULT) if text is None else text).strip().lower()
    if text in ("off", "none", "no", "0,0,0"):
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{HISTORY_ENV}={text!r}: DAYS,WEEKS,MONTHS (each a count or 'all'), or 'off'")
    big = 10 ** 9
    days, weeks, months = (None if p == "all" else int(p) for p in parts)
    if any(v is not None and v < 0 for v in (days, weeks, months)):
        raise ValueError(f"{HISTORY_ENV}={text!r}: no count below 0")
    return (big if days is None else days, big if weeks is None else weeks, months)


def history_folder(path: Union[str, Path]) -> Path:
    """Where the history of the checkpoint at ``path`` is kept."""
    path = Path(path)
    return path.parent / HISTORY_DIR / path.name


def _utc(entry: Path) -> Optional[dt.datetime]:
    """When a history entry's name says it was saved, in UTC (a name without ``Z``, written before
    names were in UTC, is local time); None: not one of its names."""
    stem = entry.name.split(".", 1)[0]
    try:
        when = dt.datetime.strptime(stem[:19], _STAMP)
    except ValueError:
        return None
    if stem[19:] == _UTC:
        return when.replace(tzinfo=dt.timezone.utc)
    return when.astimezone(dt.timezone.utc)


def _when(entry: Path) -> Optional[dt.datetime]:
    """The local time a history entry was saved (naive; None: not one of its names): the night
    and day it belongs to for the policy."""
    when = _utc(entry)
    return None if when is None else when.astimezone().replace(tzinfo=None)


def _order(entry: Path) -> Tuple[dt.datetime, int]:
    """A history entry's place in time: when it was saved (UTC), then its number among those
    saved in the same second (``<when>.<n>.pt``)."""
    middle = entry.name.split(".")[1:-1]
    return _utc(entry), int(middle[0]) if middle and middle[0].isdigit() else 0


def history(path: Union[str, Path]) -> List[Path]:
    """The history of the checkpoint at ``path``, newest first."""
    folder = history_folder(path)
    if not folder.is_dir():
        return []
    found = [p for p in folder.iterdir() if p.is_file() and not p.name.endswith(".tmp") and _when(p) is not None]
    return sorted(found, key=_order, reverse=True)


def keep_in_history(path: Union[str, Path], source: Optional[Union[str, Path]] = None) -> Path:
    """Keep ``source`` (default the checkpoint at ``path`` itself) in ``path``'s history, named by
    when it was written: a hard link (the same file, no second copy), or a copy where the disk
    cannot link. Returns the entry."""
    path = Path(path)
    source = Path(source) if source is not None else path
    folder = history_folder(path)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.fromtimestamp(source.stat().st_mtime, dt.timezone.utc).strftime(_STAMP) + _UTC
    same = [p for p in folder.glob(f"{stamp}*.pt") if _when(p) is not None]
    for found in same:
        if found.stat().st_ino == source.stat().st_ino:
            return found                                    # already kept
    # Saved in the same second as another: numbered after every one of them (never a number
    # an older, since removed, entry had: the order in time must hold).
    n = 1 + max((_order(p)[1] for p in same), default=-1)
    entry = folder / (f"{stamp}.pt" if n == 0 else f"{stamp}.{n}.pt")
    try:
        os.link(source, entry)
    except OSError:
        temporary = entry.with_name(entry.name + ".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(entry)
    return entry


def history_kept(entries: List[Path], policy: Policy) -> List[Path]:
    """Which of ``entries`` (a history, newest first) ``policy`` keeps: the newest save of each of
    its last days, weeks and months that have one, and always the newest of all."""
    days, weeks, months = policy
    kept: List[Path] = entries[:1]
    for key, count in ((lambda t: t.date(), days), (lambda t: t.isocalendar()[:2], weeks),
                       (lambda t: (t.year, t.month), months)):
        seen: List[object] = []
        for entry in entries:
            bucket = key(_when(entry))
            if bucket in seen:
                continue
            if count is not None and len(seen) >= count:
                break
            seen.append(bucket)
            if entry not in kept:
                kept.append(entry)
    return kept


def prune_history(path: Union[str, Path], policy: Policy) -> List[Path]:
    """Remove the entries of ``path``'s history its ``policy`` does not keep (``history_kept``);
    the newest is never removed. Returns those removed."""
    entries = history(path)
    keep = set(history_kept(entries, policy))
    removed = []
    for entry in entries[1:]:
        if entry not in keep:
            entry.unlink()
            removed.append(entry)
    return removed


def generations(path: Path) -> List[Path]:
    """Every generation of a checkpoint, newest first."""
    found = [path] if path.exists() else []
    index = 1
    while True:
        candidate = path.with_suffix(path.suffix + f".{index}")
        if not candidate.exists():
            break
        found.append(candidate)
        index += 1
    return found


def free_gigabytes(path: Path) -> float:
    """Free disk space, in GiB, where ``path`` will be written (its folder, or the working directory
    when that folder does not exist yet)."""
    target = path.parent if path.parent.exists() else Path.cwd()
    return shutil.disk_usage(target).free / 2**30


def safe_save(
    payload: dict,
    path: Union[str, Path],
    keep: int = 3,
    milestone: Optional[Union[str, Path]] = None,
    model_key: str = "model",
    history_policy_text: Optional[str] = None,
) -> dict:
    """Validate, rotate, then write atomically, and keep it in the history.

    Refuses to overwrite a good checkpoint with a corrupt one — the single most
    valuable thing this function does over a run measured in weeks. ``history_policy_text``:
    the history's policy (``history_policy``; default ``$HBP_CHECKPOINT_HISTORY``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        policy = history_policy(history_policy_text)
    except ValueError as error:                 # a mistyped setting never costs a save, nor the history
        print(f"  {error}; keeping the history as {HISTORY_DEFAULT}")
        policy = history_policy(HISTORY_DEFAULT)

    corrupt = find_corruption(payload.get(model_key, {}))
    if corrupt:
        return {
            "saved": False,
            "reason": "non-finite weights",
            "tensors": corrupt,
            "path": str(path),
        }

    # A partial write from a full disk is a corrupt checkpoint; refuse early instead.
    needed = sum(
        t.numel() * t.element_size()
        for t in payload.get(model_key, {}).values()
        if torch.is_tensor(t)
    ) / 2**30
    available = free_gigabytes(path)
    if available < needed * 1.5 + 1.0:
        return {
            "saved": False,
            "reason": f"only {available:.1f} GiB free, need ~{needed * 1.5 + 1:.1f}",
            "path": str(path),
        }

    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    with open(temporary, "rb") as handle:            # its bytes on disk before it takes the name
        os.fsync(handle.fileno())
    rotate(path, keep, history=policy)
    temporary.replace(path)
    folder = os.open(path.parent, os.O_RDONLY)       # and the renames too
    try:
        os.fsync(folder)
    finally:
        os.close(folder)

    result = {"saved": True, "path": str(path), "generations": len(generations(path))}
    if policy is not None:
        keep_in_history(path)
        result["history_removed"] = [p.name for p in prune_history(path, policy)]
        result["history"] = len(history(path))
    if milestone is not None:
        # Milestones live outside the rotation, so finishing a stage is permanent
        # however many times the rotating checkpoints turn over afterwards.
        milestone = Path(milestone)
        milestone.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, milestone)
        result["milestone"] = str(milestone)
    return result


# ------------------------------------------- a checkpoint read as data, and nothing else
#: Packages whose tensor classes a checkpoint's optimizer state may hold and a machine may
#: lack: torchao's 8-bit AdamW keeps each moment as a tensor subclass of its own
#: (``OptimState8bit``: codes, block scales, the code map), and unpickling one needs the
#: package. A machine that trained with it (the containers fall back to torchao where
#: bitsandbytes does not install) would otherwise write a brain no machine without it can
#: read at all: not its moments only, its weights, its self and its age.
OPTIONAL_STATE_PACKAGES: Tuple[str, ...] = ("torchao.",)


class AbsentState(torch.Tensor):
    """A moment of an optimizer-state class this machine lacks (``OPTIONAL_STATE_PACKAGES``),
    read back as data: an empty wrapper whose ``__dict__`` holds what the moment held (an 8-bit
    moment's ``codes``, ``scale``, ``qmap``...); ``load_payload`` turns it into those parts."""

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        """It holds no data of its own to compute with."""
        raise TypeError("an optimizer state of a package this machine lacks: read its parts")


def _allowed(path: Union[str, Path]) -> List[Any]:
    """The globals beyond plain data a checkpoint at ``path`` may name and still be read: an
    optimizer state class of ``OPTIONAL_STATE_PACKAGES`` it names, as that class where it is a
    tensor class installed here, as ``AbsentState`` where its package is not; nothing else."""
    import importlib

    from torch.serialization import get_unsafe_globals_in_checkpoint

    try:
        named = get_unsafe_globals_in_checkpoint(str(path))
    except Exception:  # noqa: BLE001 — not a checkpoint torch can list: the load says why
        return []
    out: List[Any] = []
    for name in named:
        if not name.startswith(OPTIONAL_STATE_PACKAGES):
            continue
        module, _, attribute = name.rpartition(".")
        try:
            found = getattr(importlib.import_module(module), attribute)
        except (ImportError, AttributeError):
            out.append((AbsentState, name))
            continue
        if isinstance(found, type) and issubclass(found, torch.Tensor):
            out.append((found, name))
    return out


def _as_parts(value: Any) -> Any:
    """``value`` with every ``AbsentState`` in it (in dicts, lists and tuples) turned into its
    parts: a dict of what it held, ``absent`` naming that it is one. ``optim.adam_moments``
    reads a moment from them."""
    if isinstance(value, AbsentState):
        return {"absent": "an optimizer state of a package this machine lacks", **value.__dict__}
    if isinstance(value, dict):
        changed = {k: _as_parts(v) for k, v in value.items() if isinstance(v, (AbsentState, dict, list, tuple))}
        return {**value, **changed} if changed else value
    if isinstance(value, (list, tuple)) and any(isinstance(v, (AbsentState, dict, list, tuple)) for v in value):
        return type(value)(_as_parts(v) for v in value)
    return value


def load_payload(path: Union[str, Path], map_location="cpu", mmap: bool = False) -> dict:
    """``torch.load`` of a checkpoint as data only (``weights_only``: tensors, numbers, text,
    lists, dicts and torch's own types; nothing in the file is run, whoever wrote it: the life,
    a fork, a rented machine), readable where the optimizer backend that wrote its moments is
    not installed: those moments come back as their parts (``OPTIONAL_STATE_PACKAGES``,
    ``AbsentState``) and ``drop_mismatched_moments`` carries them into the loading optimizer's
    own form. ``pickle.UnpicklingError`` for a file that names anything else, saying what. A
    brain's checkpoint from before the self's parts became regions has their tensors' names
    carried to the regions' (``migrate_anatomy_payload``)."""
    options = {"map_location": map_location, "weights_only": True, **({"mmap": True} if mmap else {})}
    try:
        with torch.serialization.safe_globals(_allowed(path)):
            payload = torch.load(path, **options)
    except pickle.UnpicklingError as error:
        raise pickle.UnpicklingError(f"{path} holds more than data, and is not read: {str(error)[:600]}") from None
    return migrate_anatomy_payload(_as_parts(payload))                # anatomy


def out_of_memory(error: BaseException) -> bool:
    """Whether ``error`` is memory running out as a file loaded (the machine's, or a card's):
    the file is not broken, and loads where there is room."""
    if isinstance(error, MemoryError):
        return True
    for kind in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None)):
        if isinstance(kind, type) and isinstance(error, kind):
            return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def load_newest_valid(path: Union[str, Path], map_location="cpu",
                      mmap: bool = False) -> Tuple[Optional[dict], Path]:
    """Load the newest generation that actually loads, falling back through them, then through
    the history (newest first).

    A truncated or corrupt newest file costs one generation rather than the run. One that did
    not fit in memory as it loaded (``out_of_memory``: a card full at night) is not broken:
    ``MemoryError``, never an older save in its place (a younger life, whose next save would
    rotate the newest away). ``mmap``: its tensors mapped from the file, read as they are used.
    Moments written by an optimizer backend this machine lacks are read as their parts
    (``load_payload``).
    """
    path = Path(path)
    seen = set()
    for candidate in generations(path) + history(path):
        try:
            inode = candidate.stat().st_ino
        except OSError:
            continue
        if inode in seen:                                      # a generation the history also holds
            continue
        seen.add(inode)
        try:
            payload = load_payload(candidate, map_location=map_location, mmap=mmap)
            if find_corruption(payload.get("model", {})):
                print(f"  {candidate.name}: non-finite weights, trying the previous generation")
                continue
            return payload, candidate
        except Exception as error:
            if out_of_memory(error):
                raise MemoryError(f"{candidate} did not fit in memory as it loaded ({type(error).__name__}: "
                                  f"{str(error)[:200]}): it is not broken, and no older save is loaded in its "
                                  f"place") from error
            print(f"  {candidate.name}: unreadable ({type(error).__name__}), trying the previous")
    return None, path


# ------------------------------------------------------------- the kind of senses
SENSE_MODULES = ("visual_cortex", "auditory_cortex")


def senses_of(payload: dict) -> str:
    """Which senses a checkpoint's brain had: ``grown`` (the default, and every
    checkpoint written before borrowed senses existed) or ``pretrained``."""
    record = payload.get("senses") if isinstance(payload, dict) else None
    if isinstance(record, dict) and record.get("mode"):
        return str(record["mode"])
    config = payload.get("config") if isinstance(payload, dict) else None
    if isinstance(config, dict) and config.get("senses"):
        return str(config["senses"])
    return "grown"


def replace_senses(payload: dict, senses: str, log=print) -> dict:
    """A checkpoint whose senses are of another kind than the brain loading it: the
    whole core is kept and the senses' tensors are dropped, said plainly.

    Grown and borrowed senses share no tensor names (``regions/borrowed.py``), so this
    would happen by name anyway; doing it here means the EMA copy and the optimizer's
    moments of the senses go too, and the owner is told what happened rather than
    reading it off a count of skipped tensors.
    """
    was = senses_of(payload)
    if was == senses:
        return payload
    out = dict(payload)
    out["model"] = {k: v for k, v in payload.get("model", {}).items()
                    if not k.startswith(tuple(f"{m}." for m in SENSE_MODULES))}
    if isinstance(payload.get("target"), dict):
        out["target"] = {k: v for k, v in payload["target"].items()
                         if not k.startswith(tuple(f"modules_.{m}." for m in SENSE_MODULES))}
    dropped = len(payload.get("model", {})) - len(out["model"])
    if senses == "pretrained":
        log(f"This brain's senses were grown — vision from pixels, hearing from the "
            f"waveform. They are REPLACED: frozen pretrained encoders (DINOv2, Whisper) on "
            f"the feature hosts now see and hear, and the trainable parts above them — "
            f"slot attention, temporal integration and identity; the hearing projector, "
            f"transformer and CTC head — START UNTRAINED. Everything else is kept as it "
            f"was: the workspace, memory, the self, choosing, prediction, drives, reading "
            f"and writing ({dropped} sense tensors dropped).")
    else:
        log(f"This brain's senses were borrowed (frozen pretrained encoders). They are "
            f"REPLACED by grown senses, which START UNTRAINED from pixels and the "
            f"waveform. Everything else is kept as it was ({dropped} sense tensors "
            f"dropped).")
    out["senses_replaced"] = (was, senses)
    return out

