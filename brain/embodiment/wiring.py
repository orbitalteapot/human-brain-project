"""Where a body joins the brain: the few calls ``Brain`` makes, kept out of it.

``build`` gives a brain made with the ``scene`` modality its scene cortex, its motor
cortex and the cerebellum's efference model; any other brain gets none of them and is
made — parameter for parameter, random draw for random draw — exactly as before.

``instincts`` runs there too: the brainstem's innate circuits (``regions/instincts.py``), whose
pushes the motor cortex adds to what it chooses and whose startle raises noradrenaline and the
amygdala's salience. So does ``compass``: the inner compass (``regions/compass.py``, the entorhinal
cortex with its head-direction ring and the hippocampus's place memories), whose token joins the
scene's span of the workspace (``join_compass``) and whose way back the motor cortex adds to its push.
Inside ``Brain.encode``, before the workspace: ``feel``, the body felt as interoception (its
world-body channels set per being, from ``Body``) and as drives (sleep pressure from its rest);
then the instincts and the compass; then ``believed``, the world as the brain has it (its
proprioception's channels of where it is and which way it faces hold its compass's belief, never
its world's); then ``sense``, the scene's tokens from that. ``finish`` runs after it: the
workspace's tokens of the things and of its body, which the motor cortex aims with.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from .. import modalities
from ..selfhood.interoception import CHANNEL_INDEX
from .senses import ALLOCENTRIC, INTEROCEPTION, NEEDS, PLACE_CLIP, PLACE_SCALE, PROPRIOCEPTION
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
    from ..regions.instincts import Instincts, parse

    if parse(getattr(cfg, "instincts", "all")):
        # Its instincts, in the brainstem (``regions/instincts.py``): no weights, nothing drawn.
        brain.brainstem.instincts = Instincts(cfg)
    # The efference copy goes to the cerebellum: its forward model of the body.
    brain.cerebellum.efference = EfferenceModel(cfg)
    feel_the_body(brain)
    from ..regions.compass import Compass

    # The inner compass (``regions/compass.py``): drawn on a generator of its own.
    brain.entorhinal = Compass(cfg)
    if modalities.hears(cfg):
        # And of its own voice: the sound its speech will make, for the hearing pathway to take
        # away from what it hears (``discharge``; round eight). Drawn on a generator of its own.
        from .forward import SpeechForward
        from .senses import SPEECH_TIMING

        brain.cerebellum.speech = SpeechForward(cfg.model_dim, len(SPEECH_TIMING))


#: Where the drawing of a body's channels into the relay and the insula's tokens starts
#: (``feel_the_body``): a generator of its own.
BODY_SEED = 0xB0D7


def feel_the_body(brain) -> None:
    """A brain made with a body feels it from the start: its body's channels (``INTEROCEPTION``:
    energy, rest, warmth, pain, health) enter the thalamic relay and the insula's "condition" token
    through columns drawn as the columns beside them were (uniform within a linear layer's bound
    for their fan-in), not at zero. At zero, as they were appended for brains made before them
    (``interoception._grown_linear``), they stayed near it through a whole life of the lesion
    study (900 rounds: column norms 0.13 to 0.37 where valence's were 1.0 to 1.2 in the relay and
    sleep pressure's 2.9 in the token), and the readout, the memory and the anterior insula's
    feeling carried none of its body (R^2 0.2 or less; docs/lesions.md, round seven). On a
    generator of its own, so every other weight is what it was; a brain without a body, and a
    life that gains one (its columns are its checkpoint's), keep them as they were."""
    from ..regions.thalamus import Thalamus
    from ..selfhood.interoception import InteroceptiveEncoder

    group = list(InteroceptiveEncoder.GROUPS["condition"])
    drawn_before = len(group) - InteroceptiveEncoder.APPENDED.get("condition", 0)
    layers = ((brain.thalamus.relay[0], [CHANNEL_INDEX[name] for name in INTEROCEPTION], Thalamus.WIRED),
              (brain.insula.encoder.projections["condition"][0], [group.index(name) for name in INTEROCEPTION],
               drawn_before))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed((torch.initial_seed() + BODY_SEED) % 2**63)
        for layer, columns, fan_in in layers:
            bound = 1.0 / max(fan_in, 1) ** 0.5
            drawn = torch.empty(layer.weight.shape[0], len(columns)).uniform_(-bound, bound)
            layer.weight[:, columns] = drawn.to(layer.weight)


def _pad_id(brain) -> int:
    embedding = brain.language_cortex.embedding
    return int(embedding.padding_idx) if embedding.padding_idx is not None else 0


def feel(brain, world: Optional[Dict[str, torch.Tensor]], interoception, drives
         ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """``(interoception, drives)`` for this moment: the body's channels its world gives, per being,
    and sleep pressure from its rest. Without a body or a world, nothing at all changes."""
    if world is None or getattr(brain, "scene_cortex", None) is None:
        return interoception, drives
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
    return interoception, drives


def sense(brain, world: Optional[Dict[str, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
    """The scene's tokens for this moment (``SceneCortex``), from ``world`` as the brain has it
    (``believed``). None without a body or a world."""
    if world is None or getattr(brain, "scene_cortex", None) is None:
        return None
    return brain.scene_cortex(world, brain.language_cortex.embedding, pad=_pad_id(brain))


def believed(brain, world: Optional[Dict[str, torch.Tensor]], found: Optional[Dict[str, object]]
             ) -> Optional[Dict[str, torch.Tensor]]:
    """``world`` as the brain has it: its proprioception's channels of which way it faces and where it
    is (``senses.ALLOCENTRIC``) hold what its inner compass believes (``found``, the compass's moment:
    ``compass_heading``, ``compass_position``, in its own frame, a position as the senses give one:
    ``PLACE_SCALE``, ``PLACE_CLIP``; no height) once the compass has joined (``Compass.joined``), and
    zero otherwise: no compass, or a life that gains one and has kept nothing yet, which so computes
    what it did. Whatever a world put on those channels is never read: no body senses its world's own
    frame. A world without a body is returned as it is."""
    if not isinstance(world, dict) or "body" not in world:
        return world
    body = world["body"]
    filled = torch.zeros(body.shape[0], len(ALLOCENTRIC), device=body.device, dtype=torch.float32)
    region = getattr(brain, "entorhinal", None)
    if isinstance(found, dict) and region is not None and torch.is_tensor(found.get("compass_heading")) \
            and float(region.joined.reshape(-1)[0]) > 0.0:
        heading = found["compass_heading"].to(body.device).float()
        position = (found["compass_position"].to(body.device).float() / PLACE_SCALE).clamp(-PLACE_CLIP, PLACE_CLIP)
        filled = torch.stack([heading[:, 1], heading[:, 0], position[:, 0], position[:, 1],
                              torch.zeros_like(position[:, 0])], dim=-1)
    columns = torch.tensor([PROPRIOCEPTION.index(name) for name in ALLOCENTRIC], device=body.device)
    return {**world, "body": body.index_copy(1, columns, filled.to(body.dtype))}


def instincts(brain, world: Optional[Dict[str, torch.Tensor]], age_fraction: Optional[torch.Tensor],
              needs: Optional[torch.Tensor] = None) -> Optional[Dict[str, torch.Tensor]]:
    """This moment's instincts (``regions/instincts.py``: the brainstem's innate circuits) from what it
    perceives, at its age, ``needs`` (the hypothalamus's: ``Hypothalamus.needs_of``) driving their
    seeking: their pushes on the motor cortex and the startle. None without a body, a world, or
    instincts."""
    circuits = getattr(getattr(brain, "brainstem", None), "instincts", None)
    if circuits is None or world is None:
        return None
    return circuits(world, age_fraction, needs)


def compass(brain, world: Optional[Dict[str, torch.Tensor]], needs: Optional[torch.Tensor],
            carried: Optional[torch.Tensor]) -> Optional[Dict[str, object]]:
    """This moment's inner compass (``regions/compass.py``): its heading, position, grid code, the places
    it is at and the way back, from what its body did and senses and what it sees, ``needs`` (the
    hypothalamus's) pressing on the way back, from the state the last moment ``carried``. None without a
    body, a world or a compass."""
    region = getattr(brain, "entorhinal", None)
    if region is None or world is None:
        return None
    return region(world, needs, carried)


def join_compass(brain, scene: Optional[Dict[str, torch.Tensor]], found: Optional[Dict[str, object]]
                 ) -> Optional[Dict[str, torch.Tensor]]:
    """``scene`` with the compass's token (``Compass.workspace_token``) after its tokens, where the
    workspace takes them (``extra``), when it has joined (``Compass.joined``: a life that gains a
    compass computes what it did until a night keeps what it learned). Unchanged otherwise."""
    region = getattr(brain, "entorhinal", None)
    if scene is None or found is None or region is None or float(region.joined.reshape(-1)[0]) <= 0.0:
        return scene
    token = region.workspace_token(found["compass_code"], scene["workspace"].dtype)
    scene = dict(scene)
    scene["workspace"] = torch.cat([scene["workspace"], token.unsqueeze(1)], dim=1)
    scene["padding"] = torch.cat([scene["padding"], scene["padding"].new_zeros(token.shape[0], 1)], dim=1)
    scene["compass"] = token
    return scene


def discharge(brain, heard: Optional[Dict[str, torch.Tensor]], world) -> Optional[Dict[str, torch.Tensor]]:
    """What it hears, against what it expected to hear of itself (round eight): the cerebellum's
    forward model of its own voice (``cerebellum.speech``, ``forward.SpeechForward``) reads the
    efference copy of its speech (``world["speech"]``, ``world["speech_timing"]``:
    ``senses.speech_copy``) and the sound it expects is taken from the auditory cortex's pooled
    output and from each of its tokens, as a corollary discharge suppresses the auditory cortex's
    response to the sound of one's own speaking (Houde et al. 2002; Eliades & Wang 2008). Nothing
    it hears says the voice is its own: what it did does. The heard sound as it came is kept
    (``heard_sound``) with the sound expected (``expected_sound``), for the forward model's own
    objective. Unchanged without a body, hearing, the forward model or the copy, and where it is
    not speaking."""
    model = getattr(getattr(brain, "cerebellum", None), "speech", None)
    if model is None or heard is None or not isinstance(world, dict) or "speech" not in world \
            or "speech_timing" not in world:
        return heard
    from .scene import pool_words

    lexicon = brain.language_cortex.embedding
    latent = heard["latent"]
    words = pool_words(lexicon, world["speech"].to(latent.device), _pad_id(brain)).detach()
    expected = model(words, world["speech_timing"].to(latent.device))
    out = dict(heard)
    out["heard_sound"] = latent
    out["expected_sound"] = expected
    out["latent"] = latent - expected.to(latent.dtype)
    out["frames"] = heard["frames"] - expected.to(heard["frames"].dtype).unsqueeze(1)
    return out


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
    if "compass" in scene:
        # The inner compass's token, as the workspace holds it (the scene's span's last).
        output["compass_token"] = span[:, -1]
