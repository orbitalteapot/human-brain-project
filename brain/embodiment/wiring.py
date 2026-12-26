"""Where a body joins the brain: the few calls ``Brain`` makes, kept out of it.

``build`` gives a brain made with the ``scene`` modality its scene cortex, its motor
cortex and the cerebellum's efference model; any other brain gets none of them and is
made — parameter for parameter, random draw for random draw — exactly as before.

``sense`` runs inside ``Brain.encode`` before the workspace: the scene's tokens, the
body felt as interoception (its world-body channels set per being, from ``Body``) and
as drives (sleep pressure from its rest). ``finish`` runs after it: the workspace's
tokens of the things and of its body, which the motor cortex aims with.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from .. import modalities
from ..selfhood.interoception import CHANNEL_INDEX
from .senses import INTEROCEPTION, NEEDS
from .scene import SceneCortex

#: Hypothalamic drives (``regions/hypothalamus.py``) a body's needs press on.
SLEEP_PRESSURE = 2


def build(brain, cfg) -> None:
    """Attach the body's regions to ``brain``. A brain without a body gets nothing — not
    even an empty attribute: it has no motor output of any kind (read them with
    ``getattr(brain, "motor_cortex", None)``)."""
    if not modalities.embodied(cfg):
        return
    from ..regions.motor_cortex import MotorCortex
    from .forward import EfferenceModel

    brain.scene_cortex = SceneCortex(cfg)
    brain.motor_cortex = MotorCortex(cfg)
    # The efference copy goes to the cerebellum: its forward model of the body.
    brain.cerebellum.efference = EfferenceModel(cfg)


def _pad_id(brain) -> int:
    embedding = brain.language_cortex.embedding
    return int(embedding.padding_idx) if embedding.padding_idx is not None else 0


def sense(brain, world: Optional[Dict[str, torch.Tensor]], interoception, drives
          ) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[torch.Tensor], torch.Tensor]:
    """``(scene, interoception, drives)`` for this moment. Without a body or a world,
    nothing at all changes."""
    if world is None or getattr(brain, "scene_cortex", None) is None:
        return None, interoception, drives
    scene = brain.scene_cortex(world, brain.language_cortex.embedding, pad=_pad_id(brain))
    felt = world.get("interoception")
    if felt is not None and interoception is not None:
        # The world body's channels, per being: its energy, rest, warmth, pain, health
        # as it is now. Every other channel is the self-loop's, as always.
        columns = torch.tensor([CHANNEL_INDEX[name] for name in INTEROCEPTION],
                               device=interoception.device)
        interoception = interoception.index_copy(1, columns, felt.to(interoception.dtype))
    need = world.get("needs")
    if need is not None and drives is not None and drives.shape[-1] > SLEEP_PRESSURE:
        # Sleep pressure is felt from the body's rest: a tired body is sleepy, whatever
        # the regulator was about to say. Hunger, cold and pain are the needs the motor
        # cortex is rewarded for reducing (``objective.py``) and the channels above.
        fatigue = need[:, NEEDS.index("fatigue")].to(drives.dtype)
        pressure = torch.maximum(drives[:, SLEEP_PRESSURE], fatigue)
        drives = torch.cat([drives[:, :SLEEP_PRESSURE], pressure.unsqueeze(1),
                            drives[:, SLEEP_PRESSURE + 1:]], dim=1)
    return scene, interoception, drives


def extra(scene: Optional[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """What the workspace takes from the scene: ``PrefrontalCortex``'s extra tokens."""
    if scene is None:
        return {}
    return {"extra_tokens": scene["workspace"], "extra_padding": scene["padding"]}


def finish(output: Dict[str, torch.Tensor], workspace: Dict[str, torch.Tensor],
           scene: Optional[Dict[str, torch.Tensor]]) -> None:
    """The workspace's own tokens of the things and of its body, for the motor cortex,
    read from the scene's span of the workspace's sequence (``PrefrontalCortex``
    ``spans``: where the scene sits depends on the brain's ``workspace_order``)."""
    if scene is None:
        return
    start, stop = workspace["spans"]["scene"]
    assert stop - start == scene["workspace"].shape[1], (start, stop, scene["workspace"].shape)
    span = workspace["tokens"][:, start:stop]
    things = scene["tokens"].shape[1]
    output.update({
        "scene": scene["latent"],
        "scene_tokens": scene["tokens"],                # before the workspace
        "scene_body_token": scene["body"],
        "scene_efference": scene["efference"],
        "scene_mask": scene["mask"],
        "scene_thing_mask": scene["things"],
        "scene_things": span[:, :things],               # as the workspace holds them
        "scene_body": span[:, things],
        "scene_build": scene["build"],                  # which body (bodies.DESCRIPTOR)
    })
