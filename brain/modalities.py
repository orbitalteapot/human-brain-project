"""What a brain is made to take in: text always, hearing and vision by choice.

The owner's goal is self-awareness, and that does not have to come through video: a
brain can be built with ``modalities = text`` alone, ``text,hearing``, or
``text,hearing,vision`` (the default, and everything this project did before).

**A modality that is off is not built.** No region, no parameter, no EMA copy, no
feature-host spec, no loader for it — and nothing in the core that only exists to serve
it: the hippocampus's recall of what it saw or heard, word-to-object binding and
audio-visual alignment (the association cortex) with vision's temporal integration that
only alignment trains, slot prediction (the cerebellum), the
prefrontal pool over sound, the affect head that predicts prosody, and — when there is
no sense at all — affect's gain on perception. Every trainable parameter of such a
brain takes gradient (``tests/test_modalities.py``).

Two tables keep a row per stream a brain *could* have, so that a sense gained later
leaves them whole with their optimizer moments: the workspace's modality embedding and
inquiry's kind embedding (which already had an unused ``binding`` row). An absent
sense's row is never read; it is a slot in a lookup table, not a pathway.

**Absent is not unavailable.** A borrowed sense whose feature host dropped out is
*unavailable* — blank tokens, and the being is told its sight is dark for now. A sense
the brain was made without is *absent*: it has no tokens at all, the workspace runs on
the streams it has, and its body says "I do not see; I was made without sight"
(``brain/selfhood/body.py``).

**Changing them.** A brain trained without vision can gain it later (``--modalities
text,hearing,vision`` on its checkpoint): the core keeps every weight and its optimizer
moments, and the new sense is built fresh — said plainly. A sense can be removed the
same way; its weights are dropped, said plainly (``change_modalities``).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

from .config import MODALITIES, parse_modalities

#: The optional modalities, each a sense the brain may be made with.
SENSES = ("hearing", "vision")
#: Each sense's region in the brain.
REGION = {"vision": "visual_cortex", "hearing": "auditory_cortex"}
#: A body's senses that live inside another region (API 3): what is built for each.
PART = {"depth": "the scene cortex's depth encoder"}
PART_REGION = {"depth": "scene_cortex"}
#: Each sense in the words the self uses for it.
WORD = {"vision": "sight", "hearing": "hearing"}
VERB = {"vision": "see", "hearing": "hear"}


def present(cfg) -> Tuple[str, ...]:
    """The modalities ``cfg`` builds (all three for a config from before they existed)."""
    return parse_modalities(getattr(cfg, "modalities", MODALITIES) or MODALITIES)


def sees(cfg) -> bool:
    """Whether ``cfg`` builds a brain that sees."""
    return "vision" in present(cfg)


def hears(cfg) -> bool:
    """Whether ``cfg`` builds a brain that hears."""
    return "hearing" in present(cfg)


# >>> embodiment
def embodied(cfg) -> bool:
    """Whether ``cfg``'s brain has a body in a world: the ``scene`` modality, its
    scene cortex, and a motor cortex that acts (``brain/embodiment/``). Not a sense
    here: no feature host, no region-parallel placement, no loader of its own."""
    return "scene" in present(cfg)


def has_depth(cfg) -> bool:
    """Whether ``cfg``'s body has a depth sense (API 3): a depth encoder in its scene
    cortex, and things' distances read from the depth image (``brain/embodiment/``)."""
    return "depth" in present(cfg)
# <<< embodiment


def senses(cfg) -> Tuple[str, ...]:
    """The senses ``cfg`` is made with (``hearing``, ``vision``)."""
    return tuple(m for m in present(cfg) if m in SENSES)


def absent(cfg) -> Tuple[str, ...]:
    """The senses ``cfg`` is made without."""
    return tuple(m for m in SENSES if m not in present(cfg))


def text(modalities: Iterable[str]) -> str:
    """``text, hearing and vision`` — for messages."""
    items = list(modalities)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def made_without(names: Iterable[str]) -> List[str]:
    """First-person sentences for senses the being was made without."""
    out = []
    for name in names:
        key = name if name in WORD else next((k for k, v in WORD.items() if v == name), name)
        out.append(f"I do not {VERB.get(key, 'have ' + key)}; I was made without "
                   f"{WORD.get(key, key)}.")
    return out


def absent_regions(cfg) -> Dict[str, str]:
    """Regions a brain of ``cfg`` does not have, with why — for the live view."""
    out: Dict[str, str] = {}
    for sense in absent(cfg):
        out[REGION[sense]] = f"made without {WORD[sense]}"
    if not sees(cfg):
        out["association"] = "made without sight: no objects to bind words to"
    return out


# ---------------------------------------------------------------------- command line
class _Modalities(argparse.Action):
    """``--modalities text,hearing`` becomes ``--set modalities=text,hearing``, so every
    entry point that already takes ``--set`` takes it without another code path."""

    def __call__(self, parser, namespace, values, option_string=None):
        try:
            parse_modalities(values)
        except ValueError as error:
            parser.error(str(error))
        items = list(getattr(namespace, self.dest, None) or [])
        items.append(f"modalities={values}")
        setattr(namespace, self.dest, items)


def add_argument(parser: argparse.ArgumentParser, dest: str = "set") -> None:
    """``--modalities``, appended to ``--set`` (which the parser must also have)."""
    parser.add_argument(
        "--modalities", dest=dest, action=_Modalities, default=argparse.SUPPRESS,
        metavar="text[,hearing[,vision]]",
        help="what the brain is made to take in: text always, hearing and vision by "
             "choice (default all three). A modality left out is not built at all.")


# ------------------------------------------------------------------- checkpoints
def modalities_of(payload: dict) -> Tuple[str, ...]:
    """The modalities a checkpoint's brain was made with: all three for every
    checkpoint written before they could be chosen."""
    config = payload.get("config") if isinstance(payload, dict) else None
    if isinstance(config, dict) and config.get("modalities"):
        return parse_modalities(config["modalities"])
    return MODALITIES


#: Core regions whose sense-serving parts are named by their submodule in messages.
_BY_PART = ("insula.", "amygdala.", "anterior_cingulate.", "parietal.", "hippocampus.", "thalamus.",
            "cerebellum.", "prefrontal_cortex.")


def _regions_of(keys: Iterable[str]) -> Dict[str, int]:
    """Tensor counts by region (by region and part for the core's mixed regions)."""
    counts: Dict[str, int] = {}
    for key in keys:
        parts = key.split(".")
        head = ".".join(parts[:2]) if key.startswith(_BY_PART) else parts[0]
        counts[head] = counts.get(head, 0) + 1
    return counts


def change_modalities(payload: dict, cfg, model_keys: Iterable[str],
                      log: Callable[[str], None] = print) -> dict:
    """A checkpoint made with other modalities than ``cfg``'s, made loadable: the
    tensors of what was removed are dropped (model and EMA copy), and what is new is
    named — built fresh, untrained. Everything else loads as it was, and the trainer
    carries the optimizer's moments across by parameter name. Said plainly.

    ``model_keys``: the state-dict keys of the brain being loaded into, so that what is
    dropped and what is new are both read off the two brains rather than guessed."""
    was, now = modalities_of(payload), present(cfg)
    if was == now:
        return payload
    keys = set(model_keys)
    out = dict(payload)
    model = payload.get("model", {}) or {}
    # The connections it formed (the connectome's pathways) are no fresh brain's: they are
    # kept, and the trainer's load adopts those the new brain can have.
    formed = {k for k in model if k.startswith("connectome.pathways.")}
    out["model"] = {k: v for k, v in model.items() if k in keys or k in formed}
    remapped = remap_stream_rows(out["model"], was, now)
    dropped = sorted(set(model) - keys - formed)
    target = payload.get("target")
    if isinstance(target, dict):
        wanted = {f"modules_.{k}" for k in keys | formed}
        out["target"] = {k: v for k, v in target.items() if k in wanted}
    fresh = sorted(keys - set(model))
    gained = [m for m in now if m not in was]
    lost = [m for m in was if m not in now]
    # A gained sense's own region is "built fresh"; anything else new is what it brings
    # to the rest of the brain (vision's temporal integration, with hearing, included).
    regions = {REGION[m] for m in gained if m in REGION} | {PART_REGION[m] for m in gained
                                                            if m in PART_REGION}
    core_new = sorted(r for r in _regions_of(fresh) if r not in regions)
    lines = [f"This brain was made with {text(was)}; it is loaded with {text(now)}."]
    if gained:
        lines.append(
            f"It GAINS {text(gained)}: "
            + "; ".join(f"the {REGION[m].replace('_', ' ')} is built fresh and starts "
                        f"untrained" if m in REGION else f"{PART[m]} is built fresh and starts "
                        f"untrained" for m in gained if m in REGION or m in PART)
            + (f", and what {text(gained)} brings to the rest of the brain is new too "
               f"({', '.join(core_new)})" if core_new else "")
            + f" ({len(fresh)} tensors in all).")
    if lost:
        lines.append(
            f"It LOSES {text(lost)}: its weights are dropped "
            f"({', '.join(sorted(_regions_of(dropped)))}; {len(dropped)} tensors), "
            f"and so are their EMA copy and optimizer moments.")
    if remapped:
        lines.append("Its sense that something is off keeps what it learned for the streams "
                     "it still has; a stream it gained starts with no say, and one it lost "
                     "is forgotten (that layer's optimizer statistics restart).")
    lines.append("Everything else — the workspace, memory, the self, choosing, "
                 "prediction, drives, reading and writing — is kept exactly as it was, "
                 "with its optimizer moments.")
    log(" ".join(lines))
    out["modalities_changed"] = (was, now)
    return out


#: Tensors with one row per stream entering the workspace (after a leading "nothing"
#: row): the introspective head's output layer.
STREAM_ROWS = ("anterior_cingulate.introspection.head.2.weight",
               "anterior_cingulate.introspection.head.2.bias")


def remap_stream_rows(state: dict, was: Sequence[str], now: Sequence[str]) -> List[str]:
    """Carry per-stream rows across a change of senses, by stream name.

    The introspective head answers "nothing is off" or "this stream is". A brain that
    gains a sense gets a row for its stream with zero weight — no say until it learns —
    and a bias at the mean of the other streams', so nothing it reported before shifts;
    a brain that loses one drops that row. Every other row is kept exactly.
    """
    from types import SimpleNamespace

    import torch

    from .eval.perturbation import streams_of

    old = ["nothing", *streams_of(SimpleNamespace(modalities=tuple(was)))]
    new = ["nothing", *streams_of(SimpleNamespace(modalities=tuple(now)))]
    if old == new:
        return []
    changed = []
    for key in STREAM_ROWS:
        tensor = state.get(key)
        if tensor is None or tensor.shape[0] != len(old):
            continue
        rows = torch.zeros((len(new),) + tuple(tensor.shape[1:]), dtype=tensor.dtype)
        for index, name in enumerate(new):
            if name in old:
                rows[index] = tensor[old.index(name)]
            elif key.endswith("bias") and len(old) > 1:
                rows[index] = tensor[1:].float().mean().to(tensor.dtype)
        state[key] = rows
        changed.append(key)
    return changed


# ------------------------------------------------------------------ inquiry
def inquiry_without_sight(model, states: Sequence[dict], surprise, before):
    """Inquiry's objective in a brain made without sight.

    With sight, it asks about the least stable object and is scored by how much that
    object's instability fell by the next window. Without objects, what it can ask
    about is what it heard (or, with no ear, what it read) — the ``word`` kind of
    question — and the uncertainty it could resolve is the world model's: how wrong it
    was about this window (``before``: the error of the prediction that led into it —
    for the first window, the error carried from the last step, which is what the self
    reads as this window's novelty) against how wrong it is about the next
    (``surprise[:, i]``, the error of the prediction made here). Normalized, as with
    sight: "what fraction of the confusion resolved". ``surprise`` is the media step's
    ``[B, L]`` world-model error; ``before`` ``[B]``."""
    import torch

    from .regions.inquiry import worth_loss

    device = surprise.device
    total = torch.zeros((), device=device)
    count = len(states) - 1
    for index in range(count):
        state = states[index]
        entity = state["audio"] if "audio" in state else state["text"]
        question = model.inquiry(state["memory_latent"], entity, kind="word")
        with torch.no_grad():
            prior = (before if index == 0 else surprise[:, index - 1]).float()
            after = surprise[:, index].float()
            resolved = ((prior - after) / prior.clamp_min(1e-6)).clamp(0.0, 1.0)
        total = total + worth_loss(question, resolved)
    return total / max(count, 1)


# ------------------------------------------------------------- what it costs
def _flops_at(cfg, width: int) -> Dict[str, float]:
    """Forward FLOPs per window of one sample at ``width``: each present sense and the
    core, with the run's real token counts (synthetic features for borrowed senses)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from .brain import Brain
    from .regions.sources import synthetic_features

    heads = max(1, width // 64)
    small = dataclasses.replace(cfg, model_dim=width, memory_dim=width + width // 4,
                                transformer_heads=heads, kv_heads=None, dropout=0.0,
                                param_dtype="fp32", gradient_checkpointing=False,
                                identity_dim=min(cfg.identity_dim, width), tokenizer="byte",
                                teacher="")
    counted: Dict[str, float] = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        brain = Brain(small).train()
        borrowed = getattr(small, "senses", "grown") == "pretrained"
        features = None
        if borrowed and senses(small):
            features = {k: {n: v[:, 0].float() for n, v in parts.items()}
                        for k, parts in synthetic_features(small, 1, 1).items()}
        video = (torch.rand(1, small.video_frames, 3, small.image_size, small.image_size)
                 if sees(small) and not borrowed else None)
        audio = torch.randn(1, small.audio_samples) * 0.1 if hears(small) else None
        if sees(small):
            with FlopCounterMode(display=False) as counter:
                if borrowed:
                    brain.visual_cortex(features=features["vision"], decode=True)
                else:
                    brain.visual_cortex(video, decode=True)
            counted["vision"] = counter.get_total_flops()
        if hears(small):
            with FlopCounterMode(display=False) as counter:
                if borrowed:
                    brain.auditory_cortex(audio, features=features["hearing"])
                else:
                    brain.auditory_cortex(audio)
            counted["hearing"] = counter.get_total_flops()
        text_ids = torch.randint(1, 200, (1, small.text_tokens))
        with FlopCounterMode(display=False) as counter:
            out = brain.encode(
                video=video, audio=audio, text=text_ids,
                sensors=torch.zeros(1, small.sensor_dim),
                telemetry=torch.zeros(1, small.telemetry_dim),
                drives=torch.zeros(1, small.drive_dim), age_fraction=torch.zeros(1, 1),
                language_gate=torch.ones(1, 1),
                memory=brain.initial_memory(1, torch.device("cpu")),
                **({"features": features} if features else {}))
            brain.language_production.describe_terms(
                out["memory_latent"], text_ids, torch.ones(1, dtype=torch.bool),
                context=out["workspace_tokens"])
        total = counter.get_total_flops()
    counted["core"] = max(total - sum(v for k, v in counted.items() if k != "core"), 0.0)
    return counted


@functools.lru_cache(maxsize=64)
def _fitted(cfg_json: str) -> Tuple[Tuple[str, float, float], ...]:
    """Each part's ``(a, b)`` of ``a d^2 + b d`` for the config serialized as ``cfg_json`` (cached, since
    measuring builds two brains): FLOPs per part counted at widths 128 and 256."""
    from .config import Config

    cfg = Config(**json.loads(cfg_json))
    low, high = _flops_at(cfg, 128), _flops_at(cfg, 256)
    out = []
    for key in low:
        # f(d) = a d^2 + b d through the two measurements, as placement.py fits it.
        a = (high[key] / 256.0 - low[key] / 128.0) / 128.0
        b = low[key] / 128.0 - a * 128.0
        out.append((key, a, b))
    return tuple(sorted(out))


def _measure(cfg_json: str) -> Tuple[Tuple[str, float], ...]:
    """``forward_flops`` for the config serialized as ``cfg_json``: ``_fitted``'s curves read at the
    config's width."""
    width = float(json.loads(cfg_json)["model_dim"])
    return tuple((key, max(a * width * width + b * width, 0.0)) for key, a, b in _fitted(_counted_as(cfg_json)))


def _counted_as(cfg_json: str) -> str:
    """The config ``_flops_at`` counts for ``cfg_json``, serialized: what it sets at each width (the width, the
    heads, fp32, no dropout or recompute, the byte tokenizer, no teacher) set once, and the optimizer (no part
    of a forward pass), so one measurement serves every config that differs only there (a brain in RAM in fp32
    with plain AdamW and the same on a card in bf16, its widths: ./hbp fit counts each preset both ways;
    docs/local-test-report.md, issue 10)."""
    data = json.loads(cfg_json)
    data.update(model_dim=128, memory_dim=160, transformer_heads=2, kv_heads=None, dropout=0.0, param_dtype="fp32",
                gradient_checkpointing=False, tokenizer="byte", teacher="", use_8bit_optimizer=False)
    return json.dumps(data, sort_keys=True)


def forward_flops(cfg) -> Dict[str, float]:
    """Forward FLOPs per window per sample of ``cfg``'s brain by part (``core`` and each
    present sense), measured with PyTorch's FLOP counter at two small widths and
    extrapolated to ``cfg``'s width (as ``regionparallel.placement`` does)."""
    return dict(_measure(json.dumps(dataclasses.asdict(cfg), sort_keys=True)))


def compute_share(cfg) -> float:
    """``cfg``'s forward compute per window as a share of the same brain with all
    three modalities: 1.0 for the default. This is what scales the measured
    per-window activation figure (taken on a brain with every sense) and what a step
    costs in time, to first order."""
    if present(cfg) == MODALITIES:
        return 1.0
    mine = sum(forward_flops(cfg).values())
    whole = sum(forward_flops(dataclasses.replace(cfg, modalities=MODALITIES)).values())
    return mine / whole if whole > 0 else 1.0


# ------------------------------------------------------------- what to report
#: Each borrowed sense's frozen encoder, by the name the owner knows it by.
ENCODER = {"vision": "DINOv2", "hearing": "Whisper"}


def hosts_needed(cfg) -> str:
    """Which feature hosts a run needs, in words — and which it does not."""
    if getattr(cfg, "senses", "grown") != "pretrained":
        return "none: grown senses train on this machine"
    need = [ENCODER[m] for m in senses(cfg)]
    spare = [f"no {ENCODER[m]} host (made without {WORD[m]})" for m in absent(cfg)]
    if not need:
        return "none — " + "; ".join(spare)
    return f"{' and '.join(need)} " + ("only — " + "; ".join(spare) if spare else "")


def describe_run(cfg, batch: int) -> str:
    """Parameters, memory and compute of ``cfg`` at ``batch``, for a preset made with
    fewer modalities than the one its note was written for."""
    from .hardware import training_memory

    memory = training_memory(cfg, batch)
    windows = batch * cfg.sequence_length
    return (f"{text(present(cfg))}: {memory['trainable'] / 1e9:.2f}B trainable · "
            f"<={memory['total_gb']:.0f} GB at batch {batch} (state "
            f"{memory['state_gb']:.1f}, activations {memory['activations_gb']:.1f}, "
            f"episodic {memory['episodic_gb']:.1f}) · {windows} windows/step · forward "
            f"compute per window {memory['compute_share']:.0%} of the same brain with "
            f"all three · feature hosts: {hosts_needed(cfg).strip()}")
