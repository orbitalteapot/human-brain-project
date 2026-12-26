"""Continuity: a conversational moment assembled the way training assembled it.

Everything the being feels is read by heads that only ever saw moments assembled by the
trainer (``LifespanTrainer.media_step``). A conversation (``InteractionSession``) used to
assemble its moments differently, and the feelings read there lost their meaning. The
clearest case, measured (``brain/eval/drift.py``, ``docs/drift.md``): the introspective
head's ``disturbance`` read 0.93-1.0 on every clean conversational moment of a trained
tiny brain, against about 0.10 on clean training moments, because training always hands
the workspace a narrative token and a conversation never did — one memory token fewer,
a workspace the head had never seen once recalled episodes filled the others. With the
token carried and the rest below, fresh conversational moments read 0.11-0.14.

What training carries into every moment, and what a conversation now carries too:

* **The narrative** (``brain/memory/narrative.py``): the slow state, a workspace token
  and part of the senses' top-down context. Training starts a stream at zeros and, at the
  end of each chunk of ``sequence_length`` windows, advances it through that chunk's
  events (``hippocampus.summarize`` of each window's memory) with the trained
  ``NarrativeCortex``. A conversation is one stream: the same, with the trained module
  from the checkpoint (``payload["narrative"]``), its state and the chunk's pending
  events kept in ``MindState`` across restarts — folded over as many chunks as its
  training carried one (``LifespanTrainer.narrative_horizon``; ``NARRATIVE_HORIZON``
  when the checkpoint does not say). A brain whose checkpoint holds no narrative module
  perceives a fresh stream's zeros, as training's first chunk does.
* **Its own state** is never absent: the neutral state at a first moment
  (``LifespanTrainer._self_state``), then the last moment's.
* **Affect's gain** on perception: the last moment's, as from window to window in training.
* **Drives**: the life's (``payload["drives"]``), or a new life's ``(0, 0.5, 0)``;
  regulated each moment by the hypothalamus's delta, as each training window is.
* **Age and telemetry**: the age it was trained to, on the curriculum's clock
  (``payload["curriculum"]``), and the brainstem's telemetry computed from it as
  ``LifespanTrainer._telemetry`` computes it. ``MindState.age_years`` is a different
  clock (seconds lived over seconds in a year) and still dates what is remembered.
* **The monitor's running scales** (``InteroceptiveMonitor``): the life's
  (``payload["self_system"]``) unless the mind state carries its own from an earlier
  conversation. Without them every conversation began with 32 moments of warm-up, its
  normalised channels at 0.5 and ``time_since_boundary`` near 0 where training reads 1.
* **Surprise** is graded against what the world model was trained to predict: the next
  moment as the target modules perceive it — perception alone, no memory, no self, no
  top-down context (``LifespanTrainer._target_workspace``) — not against the online
  workspace with memory in it, which the cerebellum never learned to predict (measured
  4-6x training's error on the same film). Through the EMA copy when the life holds it
  (the checkpoint's, given the model; a trainer's own), else the brain's own modules —
  one more perception pass a moment either way. And it is **felt** by the self-loop as
  training's is: the mean over the last whole chunk (``_recent_surprise``); the moment's
  own still segments episodes and drives curiosity.
* **Its own answer** is read at every moment, words or none, as training reads it at
  every window: metacognition's confidence is never left at a default.

Nothing here is used by training, and nothing changes what a trained brain computes there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from ..config import Config

#: The drives a life starts with when none are known (``LifespanTrainer._drives_for``).
INITIAL_DRIVES = (0.0, 0.5, 0.0)

#: How many whole chunks of the past the narrative a conversation perceives is folded
#: over, when the checkpoint does not record how far its training carried one
#: (``LifespanTrainer.narrative_horizon``, saved since this was measured). The trainer
#: keeps a stream's state from one chunk to the next (``_resume_streams``), but a batch
#: is ``batch_size`` consecutive chunks of one film from one loader worker, so only its
#: first row continues the stored stream — and that row was stored from the last row of
#: the batch before, which began fresh. With films longer than a batch of chunks a
#: brain trained this way has perceived narratives folded over one chunk, never more.
#: Folded over more chunks than a brain ever perceived, one was measured to saturate the
#: introspective head again (0.87-0.89 on tiny brains, ``docs/drift.md``).
NARRATIVE_HORIZON: Optional[int] = 1


@dataclass
class Life:
    """What a conversation carries from the life its brain was trained in."""

    #: The trained ``NarrativeCortex``; None for a checkpoint that holds none.
    narrative: Optional[nn.Module] = None
    #: ``SelfSystem.state()`` at the checkpoint: the monitor's running scales.
    monitor: Optional[Dict[str, object]] = None
    #: The drives it was living under, ``[1, drive_dim]``.
    drives: Optional[torch.Tensor] = None
    #: Experience on the curriculum's clock (``Curriculum.experience_seconds``).
    experience_seconds: Optional[float] = None
    #: The world model's target modules (an ``EmaTarget``), when already resident.
    target: Optional[nn.Module] = None
    #: The surprise its self-loop felt last (``LifespanTrainer._last_surprise``).
    surprise: Optional[float] = None
    #: The most chunks a narrative it perceived in training had been folded over
    #: (``LifespanTrainer.narrative_horizon``); None when the checkpoint does not say.
    narrative_horizon: Optional[int] = None

    @classmethod
    def from_checkpoint(cls, payload: dict, cfg: Config, device, model=None,
                        target: bool = True) -> "Life":
        """From a trainer's checkpoint. Anything it does not hold is left out; a bare
        model state (no trainer around it) gives an empty life.

        ``model`` (the brain, its weights loaded) lets the world model's target modules
        come back too (``payload["target"]``, an ``EmaTarget`` of ``model``'s modules),
        so surprise is graded against exactly what training graded it against; they cost
        the memory of the senses and the workspace once more. ``target=False`` leaves
        them out, and the brain's own modules stand in (``perceived_target``)."""
        if not isinstance(payload, dict):
            return cls()
        narrative = None
        if isinstance(payload.get("narrative"), dict):
            from ..checkpoint import load_compatible
            from ..memory import NarrativeCortex

            # Built off the global random stream: loading the being must not change
            # what it samples next.
            with torch.random.fork_rng(devices=[]):
                narrative = NarrativeCortex(cfg).to(device=device, dtype=cfg.torch_dtype)
            narrative.cell.float()      # as the trainer keeps it (LifespanTrainer.__init__)
            load_compatible(narrative, payload["narrative"])
            narrative.eval()
        drives = payload.get("drives")
        if torch.is_tensor(drives):
            drives = drives.detach().float().reshape(-1, drives.shape[-1])[:1].to(device)
        else:
            drives = None
        curriculum = payload.get("curriculum") or {}
        experience = curriculum.get("experience_seconds") if isinstance(curriculum, dict) else None
        monitor = payload.get("self_system")
        targets = None
        if target and model is not None and isinstance(payload.get("target"), dict) \
                and not getattr(model, "borrowed", False):
            from ..brain import TARGET_MODULES
            from ..checkpoint import load_compatible
            from ..ema import EmaTarget

            names = [n for n in TARGET_MODULES if getattr(model, n, None) is not None]
            targets = EmaTarget(model, names, cfg.ema_momentum)
            load_compatible(targets, payload["target"])
            targets.eval()
        last = payload.get("last_surprise")
        horizon = payload.get("narrative_horizon")
        return cls(narrative=narrative, monitor=monitor if isinstance(monitor, dict) else None,
                   drives=drives,
                   experience_seconds=None if experience is None else float(experience),
                   target=targets, surprise=None if last is None else float(last),
                   narrative_horizon=None if horizon is None else int(horizon))

    @classmethod
    def from_trainer(cls, trainer) -> "Life":
        """From a trainer in this process (a night's practice): its own modules, shared,
        and the monitor it is already using (the session's model is the trainer's)."""
        drives = getattr(trainer, "drives", None)
        if torch.is_tensor(drives):
            drives = drives.detach().float()[:1].clone()
        return cls(narrative=getattr(trainer, "narrative", None), monitor=None, drives=drives,
                   experience_seconds=float(trainer.curriculum.experience_seconds),
                   target=getattr(trainer, "target", None),
                   surprise=float(getattr(trainer, "_last_surprise", 0.0)),
                   narrative_horizon=getattr(trainer, "narrative_horizon", None))


def telemetry_at(cfg: Config, age_years: float, age_fraction: float, batch: int = 1,
                 device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The brainstem's telemetry at an age, exactly as ``LifespanTrainer._telemetry``
    builds it: a circadian phase in simulated days, and the age fraction."""
    telemetry = torch.zeros(batch, cfg.telemetry_dim, device=device)
    phase = age_years * 365.2425
    telemetry[:, 0] = math.sin(2 * math.pi * phase)
    telemetry[:, 1] = math.cos(2 * math.pi * phase)
    telemetry[:, 2] = age_fraction
    return telemetry.to(dtype)


@torch.no_grad()
def perceived_target(model, cfg: Config, *, video, audio, text, sensors, telemetry, drives,
                     age_fraction, language_gate, regions=None, world=None) -> Optional[torch.Tensor]:
    """The workspace the world model is trained to predict, for one moment.

    ``LifespanTrainer._target_workspace`` for senses grown in this brain: the senses
    unmodulated and unmasked, then the workspace over perception and the brainstem
    alone — no memory tokens, no self tokens, the thalamus on the raw ``sensors``.
    ``regions`` is the EMA copy (an ``EmaTarget``); None reads the brain's own modules.
    ``world`` (a brain with a body, in its world): the scene's tokens as the EMA copy
    perceives them, as training includes them (``embodied.target_tokens``); without them a
    life's surprise was graded against a moment the world model never learned to predict.
    Borrowed senses (``cfg.senses == "pretrained"``) take their features inside
    ``Brain.encode``, where this cannot reach them: None, and the caller keeps its old
    measure.
    """
    if getattr(model, "borrowed", False):
        return None
    if regions is not None and regions.training:
        # A trainer's own copy (a night's practice) is left in training mode by the
        # trainer; read it in eval mode — no dropout in a conversation — and hand it back
        # as it was, so training goes on computing exactly what it did.
        regions.eval()
        try:
            return perceived_target(model, cfg, video=video, audio=audio, text=text,
                                    sensors=sensors, telemetry=telemetry, drives=drives,
                                    age_fraction=age_fraction, language_gate=language_gate,
                                    regions=regions, world=world)
        finally:
            regions.train(True)

    def region(name):
        if regions is not None and name in regions:
            return regions[name]
        return getattr(model, name)

    from ..regions import senses as sense_tokens

    slots = acoustic = None
    if getattr(model, "visual_cortex", None) is not None and video is not None:
        slots = sense_tokens.vision_target_tokens(
            region("visual_cortex")(video, decode=False))["slots_last"]
    if getattr(model, "auditory_cortex", None) is not None and audio is not None:
        acoustic = sense_tokens.hearing_target_tokens(
            region("auditory_cortex")(audio, mask_input=False))
    if float(language_gate.reshape(-1)[0]) > 0.0:
        language = region("language_cortex")(text)
        text_tokens = language["tokens"] * language_gate.reshape(-1, 1, 1)
        text_padding = language["padding_mask"]
    else:
        shape = (text.shape[0], text.shape[1], cfg.model_dim)
        text_tokens = torch.zeros(shape, device=text.device, dtype=telemetry.dtype)
        text_padding = torch.zeros(shape[:2], dtype=torch.bool, device=text.device)
    scene = {}
    if world is not None and getattr(model, "scene_cortex", None) is not None:
        from ..embodiment.objective import target_tokens

        scene = target_tokens({name: region(name) for name in ("scene_cortex", "language_cortex")}, world)
    return region("prefrontal_cortex")(
        slots=slots,
        audio_frames=None if acoustic is None else acoustic["frames"],
        text_tokens=text_tokens,
        sensor=region("thalamus")(sensors),
        brainstem=region("brainstem")(telemetry, drives, age_fraction),
        memory_tokens=None,
        audio_padding=None if acoustic is None else acoustic["padding_mask"],
        text_padding=text_padding,
        **scene,
    )["latent"]


class Continuity:
    """One conversation's carried state, kept as training keeps it.

    ``inputs`` before a moment is encoded, ``target`` and ``felt_surprise`` for its
    surprise, ``after`` once the self-loop has observed it. Everything carried lives in
    the ``MindState`` the session saves (its fields, and ``MindState.continuity``), so a
    restart continues the same stream.
    """

    def __init__(self, cfg: Config, life: Optional[Life] = None,
                 narrative_horizon: Optional[int] = None, unbounded: bool = False):
        self.cfg = cfg
        self.life = life or Life()
        self.every = max(1, int(getattr(cfg, "sequence_length", 1)))
        #: How many whole chunks the narrative it perceives is folded over (None: all of
        #: them, since the conversation began). As far as its training carried one when
        #: the checkpoint says (``Life.narrative_horizon``), else ``NARRATIVE_HORIZON``.
        if unbounded:
            self.horizon = None
        elif narrative_horizon is not None:
            self.horizon = max(0, int(narrative_horizon))
        elif self.life.narrative_horizon is not None:
            self.horizon = max(0, int(self.life.narrative_horizon))
        else:
            self.horizon = NARRATIVE_HORIZON

    # --------------------------------------------------------------- adoption
    def begin(self, state, model) -> None:
        """Adopt the life where the mind state carries nothing of its own."""
        carried = _carried(state)
        if carried.get("monitor"):
            model.self_system.monitor.load_state(carried["monitor"])
        elif self.life.monitor:
            model.self_system.load_state(self.life.monitor)
        if "felt_surprise" not in carried and self.life.surprise is not None:
            carried["felt_surprise"] = self.life.surprise     # as a resumed trainer feels it
        if state.drives is None:
            if self.life.drives is not None:
                state.drives = self.life.drives.detach().float().clone()
            else:
                drives = torch.zeros(1, self.cfg.drive_dim)
                drives[:, : len(INITIAL_DRIVES)] = torch.tensor(
                    INITIAL_DRIVES[: self.cfg.drive_dim])
                state.drives = drives

    # ------------------------------------------------------------------- clock
    def age(self, state) -> Dict[str, float]:
        """Its age in years and as a fraction of the lifespan: the curriculum's clock
        when the life gave one, else the mind state's (as conversations always read)."""
        years = max(float(self.cfg.years), 1e-9)
        if self.life.experience_seconds is not None:
            target = max(float(self.cfg.target_experience_seconds), 1e-9)
            age_years = min(self.life.experience_seconds / target, 1.0) * self.cfg.years
        else:
            age_years = float(state.age_years)
        return {"years": age_years, "fraction": min(age_years / years, 1.0)}

    # ------------------------------------------------------------------ moment
    def inputs(self, state, batch: int, device, dtype) -> Dict[str, torch.Tensor]:
        """What this moment is perceived under, as training would hand it to ``encode``."""
        from ..selfhood.interoception import InteroceptiveState, widen

        age = self.age(state)
        drives = _rows(state.drives, batch)
        if drives is None:
            drives = torch.zeros(batch, self.cfg.drive_dim)
        narrative = _rows(state.narrative, batch)
        if narrative is None:
            narrative = torch.zeros(batch, self.cfg.model_dim)
        interoception = _rows(state.interoception, batch)
        interoception = (InteroceptiveState().to_tensor(batch) if interoception is None
                         else widen(interoception))
        gain = _rows(_carried(state).get("affect_gain"), batch)
        return {
            "telemetry": telemetry_at(self.cfg, age["years"], age["fraction"], batch, device, dtype),
            "drives": drives.to(device, dtype),
            "drives_now": drives.detach().float().to(device),
            "age_fraction": torch.full((batch, 1), age["fraction"], device=device, dtype=dtype),
            "age": age["fraction"],
            "narrative": narrative.to(device, dtype),
            "interoception": interoception.to(device, dtype),
            "affect_gain": None if gain is None else gain.to(device, dtype),
        }

    def target(self, model, carried: Dict[str, torch.Tensor], *, video, audio, text,
               sensors, language_gate, world=None) -> Optional[torch.Tensor]:
        """This moment as the world model was trained to see it (``perceived_target``), the
        scene included when it lives in a ``world``."""
        return perceived_target(
            model, self.cfg, video=video, audio=audio, text=text, sensors=sensors,
            telemetry=carried["telemetry"], drives=carried["drives"],
            age_fraction=carried["age_fraction"], language_gate=language_gate,
            regions=self.life.target, world=world)

    def felt_surprise(self, state, surprise: float) -> float:
        """The surprise its self-loop perceives this moment: the mean over the last whole
        chunk, as training gives every window of a step the last step's mean
        (``LifespanTrainer._recent_surprise``) — over the predictions made inside the
        chunk, as ``surprise[:, :-1]`` is. Until one chunk is whole, the last a life felt
        (``Life.surprise``), or 0 as at a life's start. The moment's own ``surprise``
        still segments and drives curiosity."""
        carried = _carried(state)
        felt = float(carried.get("felt_surprise", 0.0))
        moments = list(carried.get("surprises", [])) + [float(surprise)]
        if len(moments) >= self.every:
            inside = moments[1:] if len(moments) > 1 else moments
            carried["felt_surprise"] = sum(inside) / len(inside)
            moments = []
        carried["surprises"] = moments
        return felt

    @torch.no_grad()
    def after(self, state, model, outputs: Dict[str, torch.Tensor],
              observation: Optional[Dict[str, object]], carried: Dict[str, torch.Tensor]) -> None:
        """Carry the moment forward: the narrative's chunk, the regulated drives, the
        gain, and the monitor's scales — what training carries to the next window."""
        kept = _carried(state)
        # The hypothalamus regulates: its delta moves the drives the next moment is
        # perceived under (``media_step``: drives + 0.01 * drive_delta, clamped).
        if "drive_delta" in outputs:
            base = carried["drives_now"]
            state.drives = (base + 0.01 * outputs["drive_delta"].detach().float()).clamp(0.0, 1.0)
        if observation is not None:
            gain = observation.get("gain")
            kept["affect_gain"] = None if gain is None else gain.detach()
            kept["monitor"] = model.self_system.monitor.state()
        # The narrative: one event a moment, the state advanced through each chunk's
        # events once the chunk is whole — the cadence training advances it at.
        cortex = self.life.narrative
        if cortex is None:
            return
        event = model.hippocampus.summarize(outputs["memory"]).detach()
        events = kept.get("narrative_events")
        events = event.unsqueeze(1) if events is None else torch.cat(
            [events.to(event.device, event.dtype), event.unsqueeze(1)], dim=1)
        if events.shape[1] % self.every:
            kept["narrative_events"] = events           # the chunk is not whole yet
            return
        if self.horizon == 0:
            # Its training never carried a stream past a chunk: a fresh stream's state.
            state.narrative, kept["narrative_events"] = None, None
            return
        if self.horizon is None:
            # Every chunk since the conversation began: from where it was, this chunk on.
            fold, current, rest = events, carried["narrative"], None
        else:
            # The last ``horizon`` chunks, from a fresh stream's start: what a training
            # stream resumed that far perceives.
            fold = events[:, -self.horizon * self.every:]
            current = torch.zeros_like(carried["narrative"])
            rest = fold[:, self.every:] if self.horizon > 1 else None
        for index in range(fold.shape[1]):
            current = cortex.step(fold[:, index], current)
        state.narrative = current.detach()
        kept["narrative_events"] = rest if rest is None or rest.shape[1] else None


def _carried(state) -> Dict[str, object]:
    """The mind state's continuity record (made if the state has none)."""
    record = getattr(state, "continuity", None)
    if record is None:
        record = {}
        try:
            state.continuity = record
        except AttributeError:
            pass
    return record


def _rows(value: Optional[torch.Tensor], batch: int) -> Optional[torch.Tensor]:
    """A carried state for ``batch`` rows: one row is shared by every row; a state of
    another batch is not this moment's and is dropped (the neutral one is used)."""
    if value is None:
        return None
    if value.shape[0] == batch:
        return value
    if value.shape[0] == 1:
        return value.expand(batch, *value.shape[1:])
    return None
