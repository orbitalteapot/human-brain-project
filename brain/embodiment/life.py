"""A life in a world: acting every tick, and learning from what it lived.

``Life`` runs accelerated life in headless worlds (one being per world, ``B`` of them at
once). Each step it **lives** ``sequence_length`` ticks — perceiving through the whole
brain with memory carried, choosing with its motor cortex, the world answering — and
then **learns** from exactly that stretch, through ``LifespanTrainer.step("world", ...)``:
the stretch is trained like a media window (memory carried from the last stretch of the
same life, every existing objective) plus the motor objective (``objective.py``). The
next stretch begins where this one ended, from the memory training left.

What each tick records (``Record``): the moment as perceived (``senses.Moment``), the
action it chose and whether it was the one sent (early in life a caregiver may guide
instead, ``caregiver.py``), the caregiver's action to imitate, and what followed — the
body's reward, how each thing and its own body changed. The reward is the body's:

* **homeostasis** — the fall in its total drive (hunger, fatigue, cold, heat, pain,
  injury, ``senses.drive``): eating when hungry, sleeping when tired, warming when cold;
* **social contingency** — being answered: someone else speaks to it within a few
  seconds of its speaking;
* and, added when it learns, **learning progress** on what its actions do
  (``objective.py``).

``Being`` is one body's acting state; ``decide`` turns a perceived moment into an
``Action``. The live loop (``live_in_world.py``) uses the same two.
"""

from __future__ import annotations

import math
import os
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

import torch

from world.api import TICK_SECONDS, VERBS, Action, Observation, WorldClient

from . import activities, caregiver, epistemic
from .reflex import Withdrawal
from .senses import (LOCOMOTION, MAX_LOOK, Moment, Perceiver, body_change, change, drive,
                     efference, frame_of, stack)

#: Reward scales.
HOMEOSTASIS = 3.0
ANSWERED = 0.5
#: Ticks after speaking within which an answer counts as one.
ANSWER_WINDOW = 15


@dataclass
class Being:
    """One body living in one world."""

    name: str
    world: WorldClient
    observation: Optional[Observation] = None
    perceiver: Perceiver = field(default_factory=Perceiver)
    last_action: Action = field(default_factory=Action)
    last_kind: str = "none"
    last_agency: float = 0.0              # how much of what followed its last action it did
    views: Deque[torch.Tensor] = field(default_factory=lambda: deque(maxlen=8))
    spoke_at: Optional[int] = None
    chunk: int = 0
    life: int = 0
    activity: Optional[object] = None     # API 2: activities.ActivityMind (films, books, choices)
    #: Which body it lives in (``bodies.load``'s argument). None: the body its world says
    #: it moves (a ``BodiedWorld``, ``body_change.py``), else the human body.
    body: Optional[object] = None
    #: Its ear in a world with voices (``hearing.Ear``: ``Life`` gives a brain that hears
    #: one); None: its moments' sound is silence, as before.
    ear: Optional[object] = None

    @property
    def build(self) -> List[float]:
        """Its body descriptor (``brain/embodiment/bodies.py``), as it perceives it."""
        from . import bodies

        cached = getattr(self, "_build", None)
        if cached is None or cached[0] is not self.body:
            descriptor = bodies.load(self.body) if self.body is not None else bodies.of(self.world)
            cached = (self.body, descriptor.vector())
            object.__setattr__(self, "_build", cached)
        return cached[1]

    @property
    def stream(self) -> str:
        """Its training stream's name: memory is carried between stretches of the same one."""
        return f"world:{self.name}#{self.life}"

    def join(self, kind: str = "being") -> Observation:
        """Join its world, and keep the first observation."""
        self.observation = self.world.join(self.name, kind)
        return self.observation

    def perceive(self, cfg) -> Moment:
        """This moment as it perceives it: the observation featurized from its own body, the
        frame its eyes see (a film's frame while it watches one) added to its views, and, with
        an ear, the sound its world sent since mixed into what it hears (``hearing.listen``)."""
        self.perceiver.build = self.build
        if self.ear is not None:
            from .hearing import listen

            listen(self, self.ear)
        moment = self.perceiver.moment(self.observation, self.last_action, self.last_kind,
                                       self.last_agency)
        frame = frame_of(self.observation, cfg) if "vision" in cfg.modalities else None
        frame = activities.attend(self, moment, cfg, frame)      # API 2: a film, a page, music
        if frame is not None:
            self.views.append(frame)
        return moment

    def video(self, cfg) -> torch.Tensor:
        """Its last ``video_frames`` views as ``[T, 3, S, S]``, the newest last; zeros where it
        has seen fewer."""
        size, count = cfg.image_size, cfg.video_frames
        frames = list(self.views)[-count:]
        out = torch.zeros(count, 3, size, size)
        for index, frame in enumerate(frames):
            out[count - len(frames) + index] = frame
        return out

    def sound(self, cfg) -> torch.Tensor:
        """Its moment's audio window, ``[audio_samples]``: its ear's, or silence without one."""
        if self.ear is not None:
            return self.ear.tensor()
        return torch.zeros(cfg.audio_samples)

    def send(self, action: Action, kind: str) -> Observation:
        """Send an action to its world (what to watch, read or listen to filled in when left open)
        and keep what comes back. Remembers what it sent, and when it last spoke."""
        action = activities.choose(self, action)     # API 2: which film, track or book, if left open
        self.last_action, self.last_kind = action, kind
        if action.say:
            self.spoke_at = self.observation.tick
        self.observation = self.world.act(self.name, action)
        return self.observation


def target_kind(option: int) -> str:
    """What a pointer option aims at: ``none`` (0), ``self`` (1) or a ``thing``."""
    return "none" if option <= 0 else ("self" if option == 1 else "thing")


def action_of(raw: torch.Tensor, verb: int, target: Optional[str], say: Optional[str]) -> Action:
    """The ``Action`` a motor choice sends: locomotion squashed to [-1, 1], gaze scaled."""
    sent = torch.tanh(raw.float()).tolist()
    return Action(forward=sent[0], strafe=sent[1], turn=sent[2],
                  look=(sent[3] * MAX_LOOK, sent[4] * MAX_LOOK), verb=VERBS[int(verb)],
                  target=target, say=say)


def raw_of(action: Action) -> List[float]:
    """The raw (pre-squash) values whose action is ``action`` — to imitate it."""
    look = (tuple(action.look) + (0.0, 0.0))[:2]
    sent = [action.forward, action.strafe, action.turn, look[0] / MAX_LOOK, look[1] / MAX_LOOK]
    return [math.atanh(max(min(float(v), 0.995), -0.995)) for v in sent]


@torch.no_grad()
def words(model, outputs, tokenizer, max_len: int = 24, moment: Optional[Moment] = None) -> str:
    """What it says, in its own words (Broca's area), from this moment's state (and, with inherited
    language, from what it perceives of ``moment`` in words: ``brain/agency/talk.py``)."""
    from ..agency import talk

    text = ""
    if moment is not None:
        obs = moment.observation
        # Never its name (the world's handle for it): it learns what it is called by being called it.
        heard = next((h for h in obs.heard if h.text and not h.own), None)
        text = talk.frame(heard.text if heard else "", (heard.speaker or "") if heard else "")
    with talk.opened(model.language_production, tokenizer, text) as talking:
        ids = model.speak(outputs.get("production_state", outputs["memory_latent"]), max_len=max_len,
                          greedy=False, temperature=0.7 if talking else 1.0,
                          context=outputs["workspace_tokens"])
    text = tokenizer.decode(ids[0].tolist())
    # Said aloud: words, not bytes — a young brain's speech can decode to any character.
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text or "ah"


@torch.no_grad()
def decide(model, outputs: Dict[str, torch.Tensor], moments: Sequence[Moment], tokenizer,
           greedy: bool = False, temperature: float = 1.0, say_max: int = 24, speak: bool = True
           ) -> Tuple[List[Action], Dict[str, torch.Tensor]]:
    """Each being's action this moment from the motor cortex, and what was chosen (``speak`` False:
    it chose as ever, but no words are made of it)."""
    chosen = model.motor_cortex.act(outputs, greedy=greedy, temperature=temperature)
    choice = chosen["choice"]
    actions = []
    for row, moment in enumerate(moments):
        say = None
        if speak and float(choice.speak[row]) > 0.5:
            single = {k: (v[row:row + 1] if torch.is_tensor(v) and v.dim() > 0 and
                          v.shape[0] == len(moments) else v) for k, v in outputs.items()
                      if k in ("production_state", "memory_latent", "workspace_tokens")}
            say = words(model, single, tokenizer, say_max, moment)
        option = int(choice.target[row])
        actions.append(action_of(choice.raw[row], int(choice.verb[row]),
                                 moment.target_of(option), say))
    # The policy it chose from (what the research record samples as ``policy``): the
    # verb distribution and the chance of speaking, at the temperature it sampled with.
    record = {"raw": choice.raw.float().cpu(), "verb": choice.verb.cpu(),
              "target": choice.target.cpu(), "speak": choice.speak.float().cpu(),
              "value": chosen["value"].float().cpu()}
    distribution = chosen.get("distribution") or {}
    if "verb_logits" in distribution and "speak_logit" in distribution:
        t = max(float(temperature), 1e-3)
        record["verb_probs"] = torch.softmax(distribution["verb_logits"].float() / t, dim=-1).cpu()
        record["speak_p"] = torch.sigmoid(distribution["speak_logit"].float()).cpu()
    return actions, record


def sent_and_felt(model, outputs, moments: Sequence[Moment], sent: Sequence[Action]):
    """The cerebellum's prediction for the actions about to be sent; returns a function
    that, once they have been, sets each being's ``last_agency`` — what it will perceive
    on its efference token next moment. Given ``TickRecord``s (their changes) or
    ``(moment, observation after)`` pairs."""
    from .forward import felt_agency
    from .senses import CHANGE

    copies = torch.tensor([efference(a, target_kind(m.option_of(a.target)))
                           for m, a in zip(moments, sent)], dtype=torch.float32)
    feel = felt_agency(model, outputs, copies)
    count = outputs["scene_tokens"].shape[1]

    def done(beings: Sequence[Being], results) -> None:
        changes = torch.zeros(len(beings), count, len(CHANGE))
        masks = torch.zeros(len(beings), count)
        bodies = []
        for row, result in enumerate(results):
            if isinstance(result, TickRecord):
                rows, mask, body = result.change, result.change_mask, result.body_change
            else:
                moment, after = result
                rows, mask = change(moment, after)
                body = body_change(moment, after)
            _fill_changes(changes[row], masks[row], rows, mask, count)
            bodies.append(body)
        felt = feel(changes, masks, torch.tensor(bodies, dtype=torch.float32))
        for being, value in zip(beings, felt.tolist()):
            being.last_agency = float(value)

    return done


def _fill_changes(changes: torch.Tensor, masks: torch.Tensor, rows, mask, count: int) -> None:
    """``changes[n], masks[n] = rows[n], mask[n]`` for the first ``count`` tokens (as many
    as both have), written at once rather than a token at a time."""
    n = min(len(rows), len(mask), count)
    if n <= 0:
        return
    changes[:n] = torch.as_tensor(rows[:n], dtype=torch.float32)
    masks[:n] = torch.as_tensor(mask[:n], dtype=torch.float32)


def random_action(moment: Moment, rng: random.Random) -> Tuple[Action, int]:
    """A uniformly random action (the baseline a learned policy has to beat)."""
    options = 2 + len(moment.tokens)
    option = rng.randrange(options)
    raw = torch.tensor([rng.gauss(0.0, 1.0) for _ in LOCOMOTION])
    return action_of(raw, rng.randrange(len(VERBS)), moment.target_of(option), None), option


def encode_inputs(cfg, device, tokenizer, moments: Sequence[Moment], beings: Sequence[Being], *,
                  memory, narrative, drives, telemetry, age, interoception, gate: float = 1.0,
                  previous=None, store=None):
    """``Brain.encode``'s arguments for one moment of ``beings``, the ``world`` tensors,
    and the heard text's tokens."""
    dtype = cfg.torch_dtype
    batch = len(moments)
    tokens = torch.stack([tokenizer.encode(m.heard_text) for m in moments]).to(device)
    sees, hears = "vision" in cfg.modalities, "hearing" in cfg.modalities
    world = {k: v.to(device) for k, v in stack(moments, tokenizer, cfg).items()}
    from ..selfhood import empathy                       # friendship: bonds, cues, said
    world.update({k: v.to(device) for k, v in empathy.stack(moments, beings, tokenizer, cfg).items()})
    inputs = dict(
        video=torch.stack([b.video(cfg) for b in beings]).to(device, dtype) if sees else None,
        audio=torch.stack([b.sound(cfg) for b in beings]).to(device, dtype) if hears else None,
        text=tokens, sensors=torch.zeros(batch, cfg.sensor_dim, device=device, dtype=dtype),
        telemetry=telemetry.to(device, dtype), drives=drives.to(device, dtype),
        age_fraction=age.to(device, dtype),
        language_gate=torch.full((batch, 1), gate, device=device, dtype=dtype),
        memory=memory, episodic_store=store, narrative=narrative,
        interoception=interoception, decode_visual=False, previous=previous, world=world,
    )
    return inputs, world, tokens


def live_moment(model, inputs: Dict[str, object], predicted: Optional[torch.Tensor] = None,
                **flags) -> Dict[str, torch.Tensor]:
    """One moment of a being in a world through ``Brain.moment``: every region in its order,
    Broca's own attempt at the words it heard where any were said to it (a moment with none has
    no answer to judge), and the cerebellum's error against its last prediction
    (``predicted``)."""
    text, gate = inputs.get("text"), inputs.get("language_gate")
    pad = int(getattr(model.language_production, "pad_id", 0) or 0)
    heard = text is not None and bool(text.ne(pad).any()) and gate is not None \
        and float(gate.reshape(-1)[0]) > 0.0
    return model.moment(**inputs, previous_prediction=predicted, speak=False,
                        own_answer=heard, **flags)


class Actor:
    """The brain acting without learning — an evaluation, or a visit: memory and the
    connectome's sources carried from tick to tick, nothing trained."""

    def __init__(self, model, cfg, device=None, tokenizer=None, age_years: float = 0.0):
        from ..data.tokenizer import tokenizer_for

        if getattr(model, "motor_cortex", None) is None:
            raise ValueError("this brain has no body: make it with the scene modality")
        self.model, self.cfg = model, cfg
        self.device = device or next(model.parameters()).device
        self.tokenizer = tokenizer or tokenizer_for(cfg)
        self.age_years = age_years
        self.memory = None
        self.previous = None
        self.felt = None
        self.predicted = None

    def reset(self) -> None:
        """Forget the memory, the connectome's sources, the felt state and the prediction carried
        so far (a new episode)."""
        self.memory, self.previous, self.felt, self.predicted = None, None, None, None

    @torch.no_grad()
    def perceive(self, beings: Sequence[Being]) -> Tuple[List[Moment], Dict[str, torch.Tensor]]:
        """One moment for every being, encoded by the brain with memory carried: the moments and
        the brain's outputs. Nothing is trained."""
        from ..selfhood import InteroceptiveState

        cfg, device = self.cfg, self.device
        moments = [b.perceive(cfg) for b in beings]
        batch = len(moments)
        if self.memory is None or self.memory.shape[0] != batch:
            self.memory = self.model.initial_memory(batch, device).to(cfg.torch_dtype)
            self.previous, self.felt, self.predicted = None, None, None
        elif self.memory.shape[-1] < int(self.model.cfg.memory_dim):
            # Its memory grew (brain/growth/dimensions.py): the carried state padded, a new stretch.
            from ..interface.session import pad_memory

            self.memory = pad_memory(self.memory, int(self.model.cfg.memory_dim))
            self.previous, self.predicted = None, None
        age = torch.full((batch, 1), min(self.age_years / max(cfg.years, 1e-9), 1.0))
        felt = self.felt if self.felt is not None else \
            InteroceptiveState().to_tensor(batch, device, cfg.torch_dtype)
        inputs, _, _ = encode_inputs(
            cfg, device, self.tokenizer, moments, beings, memory=self.memory, narrative=None,
            drives=torch.zeros(batch, cfg.drive_dim), telemetry=torch.zeros(batch, cfg.telemetry_dim),
            age=age, interoception=felt, previous=self.previous)
        self.model.eval()
        # The whole moment (``Brain.moment``), the felt state carried tick to tick; what the
        # self-loop keeps between moments is left as it was (an evaluation, or a visit).
        with self.model.self_system.kept():
            outputs = live_moment(self.model, inputs, self.predicted)
        self.memory, self.previous = outputs["memory"], outputs.get("sources")
        self.felt, self.predicted = outputs["interoception_next"], outputs["predicted_next"]
        return moments, outputs

    def step(self, beings: Sequence[Being], greedy: bool = True, temperature: float = 1.0,
             say_max: int = 24) -> Tuple[List[Moment], Dict[str, torch.Tensor], List[Action]]:
        """Perceive, choose and send one tick for each being."""
        moments, outputs = self.perceive(beings)
        actions, _ = decide(self.model, outputs, moments, self.tokenizer, greedy=greedy,
                            temperature=temperature, say_max=say_max)
        feel = sent_and_felt(self.model, outputs, moments, actions)
        afters = []
        for being, moment, action in zip(beings, moments, actions):
            afters.append(being.send(action, target_kind(moment.option_of(action.target))))
        feel(beings, [(m, a) for m, a in zip(moments, afters)])
        return moments, outputs, actions


@dataclass
class TickRecord:
    """One being's tick, as training needs it: what it perceived (``world``, ``text``,
    ``video``), what it chose and what was sent, the caregiver's action, and what
    followed."""

    raw: List[float]
    verb: int
    target: int
    speak: float
    value: float
    own: float
    guided: float
    guide_raw: List[float]
    guide_verb: int
    guide_target: int
    guide_speak: float
    action: List[float]
    reward: float
    change: List[List[float]]
    change_mask: List[float]
    body_change: List[float]
    said: str = ""
    #: 0 when the body did not do what was sent (a robot's safety layer refused or clipped
    #: it, ``Observation.limited``): the efference loss leaves the tick out.
    efference_ok: float = 1.0
    #: The hurt the tick brought its body (``hurt_of``): what a threat in the moment came to,
    #: part of the amygdala's label (``LifespanTrainer._what_matters``).
    hurt: float = 0.0
    world: Optional[Dict[str, torch.Tensor]] = None
    text: Optional[torch.Tensor] = None
    video: Optional[torch.Tensor] = None
    frame: Optional[torch.Tensor] = None      # the newest frame, bytes (Recorder)
    audio: Optional[torch.Tensor] = None      # the moment's audio window (an ear's: ``Life``)


def live_tick(being: Being, moment: Moment, sent: Action, chosen: Dict[str, torch.Tensor],
              led: Optional[Action] = None, guided: bool = False) -> TickRecord:
    """Send ``sent`` for ``being`` and record the tick. ``chosen`` is the motor cortex's
    own choice for this being (``decide``'s record, one row); ``led`` the caregiver's
    action, if one guided (``guided``: it was the one sent)."""
    option = moment.option_of(sent.target)
    spoke_before = being.spoke_at
    after = being.send(sent, target_kind(option))
    from ..selfhood.bonds import friendship_of           # friendship: its bonds, lived
    friendship_of(being).lived(moment.observation, after, sent)
    reward = HOMEOSTASIS * (moment.drive - drive(after.body))
    reward += activities.reward(being, after)        # API 2: learning progress, company
    answered = any(h.text and not h.own and h.speaker != "film" for h in after.heard)
    if answered and spoke_before is not None and after.tick - spoke_before <= ANSWER_WINDOW:
        reward += ANSWERED
        being.spoke_at = None
    things, mask = change(moment, after)
    shown = led or Action()
    return TickRecord(
        raw=chosen["raw"].float().tolist(), verb=int(chosen["verb"]),
        target=int(chosen["target"]), speak=float(chosen["speak"]),
        value=float(chosen["value"]), own=0.0 if guided else 1.0,
        guided=1.0 if led is not None else 0.0, guide_raw=raw_of(shown),
        guide_verb=VERBS.index(shown.verb) if shown.verb in VERBS else 0,
        guide_target=moment.option_of(shown.target), guide_speak=1.0 if shown.say else 0.0,
        action=efference(sent, target_kind(option)), reward=reward, change=things,
        change_mask=mask, body_change=body_change(moment, after), said=sent.say or "",
        efference_ok=0.0 if getattr(after, "limited", False) else 1.0,
        hurt=hurt_of(moment.observation, after))


def hurt_of(before, after) -> float:
    """How much more its body hurts after a tick than before it, in [0, 1], where the world says
    what happened to it (an event: a bump into a wall or into someone): what a threat in the
    moment came to. A rise with nothing said to have happened is not the moment's doing (a new
    day of its life, which begins with a hurt half the time: ``FakeWorld``'s ``day_ticks``): 0,
    as where it hurts no more."""
    if before is None or after is None or getattr(before, "body", None) is None \
            or getattr(after, "body", None) is None or not getattr(after, "events", None):
        return 0.0
    return min(max(float(after.body.pain) - float(before.body.pain), 0.0), 1.0)


def collate(ticks: Sequence[Sequence[TickRecord]], bootstrap: torch.Tensor, cfg, pad_id: int, *,
            streams: Sequence[str], chunks: Sequence[int], names: Sequence[str],
            guidance: float = 0.0) -> Dict[str, object]:
    """``ticks[b][t]`` for ``B`` beings over ``L`` ticks to a ``LifespanTrainer`` batch
    (``step("world", batch)``): media-shaped, with the stretch's ``world``."""
    from .senses import CHANGE

    count, length = len(ticks), len(ticks[0])
    things = int(cfg.scene_objects)
    world: Dict[str, torch.Tensor] = {}
    for key in ticks[0][0].world:
        world[key] = torch.stack([torch.stack([t.world[key] for t in row]) for row in ticks])
    grid = lambda name, kind=torch.float32: torch.tensor(      # noqa: E731
        [[getattr(t, name) for t in row] for row in ticks], dtype=kind)
    for name in ("raw", "speak", "own", "guided", "guide_raw", "guide_speak", "action",
                 "reward", "body_change", "efference_ok", "hurt"):
        world[name] = grid(name)
    for name in ("verb", "target", "guide_verb", "guide_target"):
        world[name] = grid(name, torch.long)
    change_t = torch.zeros(count, length, things, len(CHANGE))
    mask_t = torch.zeros(count, length, things)
    for b, row in enumerate(ticks):
        for t, tick in enumerate(row):
            _fill_changes(change_t[b, t], mask_t[b, t], tick.change, tick.change_mask, things)
    world["change"], world["change_mask"] = change_t, mask_t
    world["bootstrap"] = bootstrap.float().reshape(count)
    text = torch.stack([torch.stack([t.text for t in row]) for row in ticks])
    batch: Dict[str, object] = {
        "text": text,
        "text_present": text.ne(pad_id).any(-1),
        "sensors": torch.zeros(count, length, cfg.sensor_dim),
        "audio_present": torch.zeros(count, length, dtype=torch.bool),
        "experience_seconds": torch.full((count,), length * TICK_SECONDS),
        "stream": list(streams),
        "chunk": torch.tensor(list(chunks), dtype=torch.long),
        "path": [f"world:{name}" for name in names],
        "world": world,
        "guidance": guidance,
    }
    if "hearing" in cfg.modalities:
        # What its ear heard (``Life``: a world with voices), silence where a tick has none.
        audio = torch.zeros(count, length, cfg.audio_samples)
        for b, row in enumerate(ticks):
            for t, tick in enumerate(row):
                if getattr(tick, "audio", None) is not None:
                    audio[b, t] = tick.audio.float()
        batch["audio"] = audio
        batch["audio_present"] = audio.ne(0).any(-1)
    if "vision" in cfg.modalities:
        if any(t.video is None for row in ticks for t in row):
            # Borrowed senses carrying the features it perceived with (``Life.rollout``): no
            # frames, as a media batch whose features came from the hosts has none.
            batch["video"] = torch.zeros(count, length, 0)
        else:
            batch["video"] = torch.stack([torch.stack([t.video for t in row]) for row in ticks])
    return batch


#: A Recorder's archive when it names none: the life's own (``day_frames.archive_root()``).
LIFE_ARCHIVE = "the life's archive"


class Recorder:
    """A day lived in real time, kept for the night, in stretches of ``length`` ticks
    (``sequence_length``) as training needs them. The value the critic gave the tick
    after a stretch is its bootstrap.

    A day is longer than memory should hold (five ticks a second), so at most
    ``limit`` ticks are kept, and when more were lived a stretch is dropped at random
    — the night relives a sample of the whole day, not only its last hour. Each stretch
    keeps its place in the day, so memory is carried between stretches that were lived
    one after the other and starts fresh across a gap.

    ``spill``: a folder the frames of each closed stretch go to (one file a stretch, its
    leading frames with it), read back when the night relives it; the frames of the
    stretch being lived stay in memory. At 448 px a full day's frames are 12 GB — on the
    Spark, whose memory is its GPU's, the night's trainer needs that room, and a disk
    has it (``day_frames_folder``). None keeps them in memory (tests, short runs), and
    they go with the day.

    With a spill, what it saw is kept for good (``day_frames``: compressed into video in
    ``~/day-frames/<day>/``): a stretch let go from the night's sample, and the sample once
    the night has relived it, is archived in the background (``day_frames.Archiver``) and
    its raw file deleted only once the archive holds it, checked. A life that ended before
    its night (stopped, or crashed) leaves its folder; the next one archives it as it
    starts (``sweep_day_frames``).

    ``archive``: where its frames are kept, the life's own (``LIFE_ARCHIVE``:
    ``day_frames.archive_root()``) unless another is named; None keeps none (deleted once let
    go, as before). A fork names its own spill and none (``research/targets.py``): what a fork saw
    is never put in the life's archive of what it saw, nor its spill swept by a fork."""

    def __init__(self, cfg, pad_id: int, name: str, limit: Optional[int] = None, seed: int = 0,
                 spill: Optional[Union[str, "os.PathLike"]] = None,
                 archive: Optional[Union[str, "os.PathLike"]] = LIFE_ARCHIVE):
        self.cfg, self.pad_id, self.name = cfg, pad_id, name
        from ..hardware import DAY_TICKS_KEPT       # what the life's memory plan counts

        self.spill = None
        self.archiver = None
        self.day: Optional[str] = None             # the house's day its spilled stretches belong to
        if spill is not None:
            import tempfile
            from pathlib import Path

            from . import day_frames

            Path(spill).mkdir(parents=True, exist_ok=True)
            self.spill = Path(tempfile.mkdtemp(prefix=f"{name or 'day'}-", dir=str(spill)))
            (self.spill / OWNER_FILE).write_text(f"{os.getpid()}\n{_started(os.getpid())}\n")
            # The folders of lives that ended are archived first (``sweep_day_frames``), then
            # this one's stretches as the night lets them go: in the background.
            root = day_frames.archive_root() if isinstance(archive, str) and archive == LIFE_ARCHIVE else (
                Path(archive) if archive else None)
            self.archiver = day_frames.Archiver(Path(spill), self.spill, root, running=_folder_running)
        self._spilled: Dict[int, object] = {}       # stretch index -> its frames' file
        self.length = int(cfg.sequence_length)
        self.limit = max(int(DAY_TICKS_KEPT if limit is None else limit), self.length)
        self.stretches: List[Tuple[int, List[TickRecord], float]] = []
        self.open: List[TickRecord] = []
        self.lived = 0                     # stretches closed today
        self.days = 0
        self.rng = random.Random(seed)
        # >>> sight: each tick keeps only its newest frame, as bytes; a stretch keeps the
        # frames that came just before it, so every tick's window of ``video_frames``
        # frames can be rebuilt when the night trains on it. (A window per tick in
        # float would be video_frames x 4 times the memory: ~96 GB for a day at 224 px.)
        self._before: List[torch.Tensor] = []
        self._leads: Dict[int, List[torch.Tensor]] = {}
        # <<< sight

    def add(self, tick: TickRecord, world: Dict[str, torch.Tensor], text: torch.Tensor,
            video: Optional[torch.Tensor] = None, frame: Optional[torch.Tensor] = None,
            private: bool = False) -> None:
        """``video``: the tick's whole window ``[T, 3, H, W]``; or ``frame``: only its newest
        frame ``[3, H, W]`` (in [0, 1] or bytes), the window rebuilt when it is trained.
        ``private``: a shared screen or a call was before its eyes (``activities.private_view``): nothing
        of its picture is kept anywhere, in memory or on disk: the frame is kept black (the night relives
        it black, the frames leading the next stretch are black), and it is marked never to be archived
        (``day_frames``: ``unarchived``)."""
        tick.private = bool(private)
        tick.world = {k: v.detach().cpu() for k, v in world.items()}
        tick.text, tick.video = text.detach().cpu(), None if video is None else video.cpu()
        tick.change = torch.as_tensor(tick.change, dtype=torch.float32)
        tick.change_mask = torch.as_tensor(tick.change_mask, dtype=torch.float32)
        if len(self.open) == self.length:          # this tick is the bootstrap of the last
            self.stretches.append((self.lived, self.open, tick.value))
            self._spill(self.lived, self.open)
            self.lived += 1
            self.open = []
            if len(self.stretches) * self.length > self.limit:
                # Let go from the night's sample, not from what it saw: its frames are archived.
                dropped = self.stretches.pop(self.rng.randrange(len(self.stretches)))
                self._leads.pop(dropped[0], None)
                self._release(dropped[0], dropped=True)
        if frame is not None:                      # >>> sight
            if not self.open:
                self._leads[self.lived] = list(self._before)
            frame = frame.detach().cpu()
            if frame.dtype != torch.uint8:
                frame = (frame.float().clamp(0, 1) * 255).round().to(torch.uint8)
            if tick.private:                       # a call or a shared screen: black from here on
                frame = torch.zeros_like(frame)
            tick.frame = frame
            keep = max(int(self.cfg.video_frames) - 1, 0)
            self._before = (self._before + [frame])[-keep:] if keep else []
        self.open.append(tick)

    def _spill(self, index: int, ticks: List[TickRecord]) -> None:
        """A closed stretch's frames (its leading frames first) to a file of its own, described
        beside it (``day_frames.write_stretch``: its day, its lead, in the night's sample)."""
        if self.spill is None or not ticks or getattr(ticks[0], "frame", None) is None:
            return
        from . import day_frames

        if self.day is None:
            self.day = day_frames.house_day()
        frames = list(self._leads.get(index, [])) + [t.frame for t in ticks]
        try:
            lead = len(frames) - len(ticks)
            path = day_frames.write_stretch(self.spill, f"{self.days}-{index}", index, torch.stack(frames).numpy(),
                                            lead=lead, day=self.day, unarchived=_private(ticks, lead))
        except OSError as error:            # a full disk: they stay in memory (the life pauses soon)
            print(f"!! [frames] a stretch's frames could not go to disk ({error}): kept in memory")
            return
        self._spilled[index] = (path, len(frames) - len(ticks))
        self._leads.pop(index, None)
        for tick in ticks:
            tick.frame = None
            tick.spilled = True

    def _release(self, index: int, dropped: bool = False) -> None:
        """The night no longer wants stretch ``index`` (``dropped``: let go from its sample, never
        relived): its file is archived (or, with no archive, deleted) in the background."""
        found = self._spilled.pop(index, None)
        if found is not None:
            from . import day_frames

            day_frames.release(self.spill, found[0].stem, dropped=dropped)
            if self.archiver is not None:
                self.archiver.poke()

    def _windows(self, index: int, ticks: List[TickRecord]) -> None:
        """Rebuild each tick's window of frames (float, [T, 3, H, W]) from the bytes kept."""
        count = max(int(self.cfg.video_frames), 1)
        if index in self._spilled:
            import numpy as np

            path, _ = self._spilled[index]
            frames = list(torch.from_numpy(np.load(path)))
        else:
            frames = list(self._leads.get(index, [])) + [t.frame for t in ticks]
        lead = len(frames) - len(ticks)
        for n, tick in enumerate(ticks):
            window = frames[max(0, lead + n - count + 1): lead + n + 1]
            out = torch.zeros(count, *window[-1].shape)
            for k, image in enumerate(window):
                out[count - len(window) + k] = image.float() / 255.0
            tick.video = out

    def gap(self) -> None:
        """What is lived from here is not to be learned from (a research session asked
        so, ``docs/research/capture.md``), or that has just ended: the stretch in progress
        is dropped (shorter than a stretch, it cannot be trained or closed), and the next
        stretch starts fresh — memory is not carried across the gap, and no frame from
        before it leads the next stretch's window."""
        self._leads.pop(self.lived, None)
        self.open = []
        self._before = []
        self.lived += 1

    def __len__(self) -> int:
        return len(self.stretches) * self.length + len(self.open)

    def batches(self, rows: int = 1):
        """The day as training batches: its stretches in order, cut into ``rows``
        contiguous parts lived side by side."""
        kept = sorted(self.stretches, key=lambda item: item[0])
        if not kept:
            return
        rows = max(1, min(rows, len(kept)))
        per = len(kept) // rows
        parts = [kept[r * per:(r + 1) * per] for r in range(rows)]
        for k in range(per):
            group = [part[k] for part in parts]
            framed = [(index, ticks) for index, ticks, _ in group
                      if ticks and (getattr(ticks[0], "frame", None) is not None
                                    or index in self._spilled)]
            for index, ticks in framed:                         # >>> sight
                self._windows(index, ticks)
            yield collate([ticks for _, ticks, _ in group],
                          torch.tensor([value for _, _, value in group]), self.cfg, self.pad_id,
                          streams=[f"day:{self.name}#{self.days}/{r}" for r in range(rows)],
                          chunks=[index for index, _, _ in group], names=[self.name] * rows)
            for _, ticks in framed:                             # the floats only for this batch
                for tick in ticks:
                    tick.video = None

    def clear(self) -> None:
        """Let the day go (after the night relived it): every stretch, and its frames to the
        archive (on disk, in the background), and count the day. Frames a full disk kept in
        memory go to disk now, where there is room again."""
        if self.spill is not None:
            for index, ticks, _ in self.stretches:
                if index not in self._spilled and ticks and getattr(ticks[0], "frame", None) is not None:
                    self._spill(index, ticks)
        for index in list(self._spilled):
            self._release(index)
        if self.archiver is not None:
            self.archiver.poke(flush=True)
        self.stretches, self.open = [], []
        self._before, self._leads = [], {}
        self.lived = 0
        self.days += 1
        self.day = None

    def close(self, wait: float = 30.0) -> None:
        """The life is ending: the frames of the stretch it was living go to disk too (seen,
        though never to be trained on), everything is let go to the archive, and the archiver is
        given ``wait`` seconds to finish; what it has not archived by then stays in the folder,
        which the next life archives as it starts. The folder goes once nothing is left in it."""
        if self.spill is not None and self.open and getattr(self.open[0], "frame", None) is not None:
            from . import day_frames

            frames = list(self._leads.get(self.lived, [])) + [t.frame for t in self.open if t.frame is not None]
            if self.day is None:
                self.day = day_frames.house_day()
            lead = len(self._leads.get(self.lived, []))
            day_frames.write_stretch(self.spill, f"{self.days}-{self.lived}", self.lived, torch.stack(frames).numpy(),
                                     lead=lead, day=self.day, sampled=False, open_stretch=True,
                                     unarchived=_private([t for t in self.open if t.frame is not None], lead))
        self.clear()
        if self.archiver is not None:
            self.archiver.stop(timeout=wait)
        if self.spill is not None and not any(self.spill.glob("*.npy")):
            import shutil

            shutil.rmtree(self.spill, ignore_errors=True)


def _private(ticks: List[TickRecord], lead: int) -> List[int]:
    """Offsets (past ``lead``) of the frames of ``ticks`` never to be archived: a shared screen."""
    return [lead + n for n, tick in enumerate(ticks) if getattr(tick, "private", False)]


#: Where a life keeps its day's frames for the night (``Recorder(spill=...)``).
DAY_FRAMES_DIR_ENV = "HBP_DAY_FRAMES_DIR"


#: The file in a day's frame folder that names the process it belongs to: its id, and on
#: the next line when it started (``_started``).
OWNER_FILE = "owner.pid"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:          # someone else's process: alive, and not ours to judge
        return True
    return True


def _started(pid: int) -> str:
    """When process ``pid`` started, as this machine tells it apart from a later process given
    the same id: the boot's id and the process's start in clock ticks since boot (Linux's
    ``/proc``); "" where that cannot be read (another system, or no such process). A life in
    its container starts the same way every time and so gets the same id as the life before
    it: the id alone cannot say whether a folder is this process's or a crashed one's."""
    from pathlib import Path

    try:
        ticks = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return ""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot = ""
    return f"{boot}:{ticks}"


def _folder_running(folder) -> bool:
    """Whether the life that owns a day-frame folder still runs (or the folder is not a life's
    at all: no owner file, not ours to judge). A folder's process is running when a process
    with its id started when its owner file says (``_started``); where start times cannot be
    read, or for an owner file without one, when its id is this process's or a running one's
    (but on a machine that reads start times, a file without one and with this process's id is
    an earlier process's: this one writes its start)."""
    from pathlib import Path

    owner = Path(folder) / OWNER_FILE
    if not owner.is_file():
        return True
    try:
        words = owner.read_text().split()
        pid = int(words[0])
    except (OSError, ValueError, IndexError):
        return True
    started = words[1] if len(words) > 1 else ""
    if started:
        return _started(pid) == started
    if pid == os.getpid():
        return not _started(pid)
    return _alive(pid)


def sweep_day_frames(spill) -> List[str]:
    """Archive the day-frame folders whose life has ended, then remove them. A life that
    crashed or was stopped before its night never let its day go, and its frames (up to ~17
    GB a day at 448 px) would otherwise stay raw on disk for ever; what it saw is kept like
    every other day's (``day_frames.sweep``: compressed, checked, and only then its raw files
    deleted; with no archive, ``$HBP_DAY_ARCHIVE_DIR`` empty, deleted as they once were). A
    folder with no owner file, or whose owner still runs (``_folder_running``), is left alone,
    and so is one whose frames could not all be archived. Returns the names of the folders
    removed."""
    from pathlib import Path

    from . import day_frames

    return day_frames.sweep(Path(spill), day_frames.archive_root(), _folder_running)


def day_frames_folder():
    """``$HBP_DAY_FRAMES_DIR`` (empty: keep them in memory), else ``~/.cache/hbp/day-frames``
    — the life's home, on disk in its container (never ``/tmp``, a tmpfs there)."""
    import os
    from pathlib import Path

    chosen = os.environ.get(DAY_FRAMES_DIR_ENV)
    if chosen is not None:
        return Path(chosen).expanduser() if chosen.strip() else None
    return Path.home() / ".cache" / "hbp" / "day-frames"


Guidance = Union[float, Callable[[float], float]]


def withdrawal_strength(model, age: float) -> float:
    """How strongly the withdrawal reflex (``reflex.py``) acts now: the brainstem's withdrawal at ``age``
    years (``regions/instincts.py``: its gain, fading with age); 0 for a brain born without it."""
    from ..regions.instincts import instincts_of

    circuits = instincts_of(model)
    return 0.0 if circuits is None else circuits.strength("withdrawal", age)


def tune_instincts(model, cfg, day, outputs: Dict[str, torch.Tensor], sent: Sequence[Action],
                   rewards: Sequence[float], withdrew: Sequence[bool], age: float) -> int:
    """The instincts' gains tuned by one lived moment (``Instincts.tune``): what each pushed for
    (``outputs["instinct_parts"]``), what was ``sent``, the ``rewards`` that followed and whether the
    reflex acted (``withdrew``), at the brainstem's plasticity at ``age`` years
    (``cfg.sensitive_periods``). Only while the day learns (``day``: the ``DayLearner``, whose night
    judges them; None, frozen or off: nothing). Returns the rows written."""
    from ..regions.instincts import instincts_of
    from ..sensitive_periods import Periods

    circuits = instincts_of(model)
    parts = outputs.get("instinct_parts")
    if circuits is None or parts is None or day is None or not getattr(day, "learning", False):
        return 0
    raw = torch.tensor([raw_of(action) for action in sent], dtype=torch.float32)
    return circuits.tune(parts, raw, rewards, age, withdrew=withdrew,
                         plasticity=Periods(cfg).rate("brainstem", age))


def learn_compass(model, day, outputs: Dict[str, torch.Tensor]) -> int:
    """The inner compass learns from one lived moment (``Compass.learn``: its calibration from where
    things are seen after its own move, the life's places and their views, where a need was relieved),
    only while the day learns (``day``: the ``DayLearner``, whose night judges it; None, frozen or off:
    nothing). Returns the rows learned from."""
    from ..regions.compass import compass_of

    region = compass_of(model)
    if region is None or day is None or not getattr(day, "learning", False):
        return 0
    return region.learn(outputs)


def fading(start: float = 0.8, years: float = 3.0) -> Callable[[float], float]:
    """Guidance that fades from ``start`` at birth to none at ``years`` of age."""
    return lambda age: max(start * (1.0 - age / max(years, 1e-9)), 0.0)


#: A life's guidance unless it is given one: 0.8 at birth, none at three years. One curve,
#: shared by every ``Life`` (it keeps nothing).
GUIDANCE = fading()


class Life:
    """Accelerated life for ``trainer``'s brain in ``worlds`` (one being each)."""

    def __init__(self, trainer, worlds: Sequence[WorldClient], names: Optional[Sequence[str]] = None,
                 guidance: Guidance = GUIDANCE, seed: int = 0, say_max: int = 24,
                 night: Callable[[Observation], bool] = lambda obs: False, body=None, day=None):
        """``body``: the body it lives in (``bodies.load``'s argument). A world that does
        not move that body itself is lived in through ``bodied.BodiedWorld``; None: the
        body each world gives (the human body, unless a world says otherwise). ``day``: its
        day learning (``brain.day_learning.DayLearner`` on ``trainer.model``): the cerebellum's
        predictor and the striatum's critic learn from each lived moment's errors, a small
        step every few moments within the stretch, besides the trainer's step after it; None:
        they learn only in the trainer's step."""
        if getattr(trainer.model, "motor_cortex", None) is None:
            raise ValueError("this brain has no body: make it with the scene modality "
                             "(--modalities text,scene)")
        self.trainer = trainer
        self.cfg = trainer.cfg
        self.device = trainer.device
        if body is not None:
            from .bodied import BodiedWorld, native_body
            from . import bodies

            wanted = bodies.load(body)
            worlds = [w if bodies.of(w).name == wanted.name or native_body(w).name == wanted.name
                      else BodiedWorld(w, wanted) for w in worlds]
        names = list(names or [f"being-{i}" for i in range(len(worlds))])
        self.beings = [Being(name, world, perceiver=Perceiver(self.cfg.scene_objects))
                       for name, world in zip(names, worlds)]
        for being in self.beings:
            being.join()
            if "hearing" in self.cfg.modalities:          # the household's voices, as sound
                from .hearing import Ear

                being.ear = Ear(self.cfg)
        self.guidance = guidance
        self.hands: Dict[str, caregiver.Hand] = {}    # the caregiver's hand on each, by name
        self.reflexes: Dict[str, Withdrawal] = {}      # each being's, by name (reflex.py)
        self.rng = random.Random(seed)
        self.say_max = say_max
        self.night = night
        self.lived = 0
        self.day = day                                    # day learning (brain/day_learning.py)
        #: Each being's inner compass's state between stretches, by name (``_keep_compass``).
        self.compass_state: Dict[str, torch.Tensor] = {}
        #: Given each moment's perceptions as they are lived (``growing.DayWords``: what was said
        #: to it, for its night's journal), or None.
        self.heard: Optional[Callable[[Sequence[Moment]], None]] = None

    # ------------------------------------------------------------------ acting
    def guidance_now(self) -> float:
        """How often the caregiver's hand guides now, 0..1 (at its age, if guidance fades)."""
        g = self.guidance
        return float(g(self.trainer.curriculum.age_years) if callable(g) else g)

    def _inputs(self, moments: List[Moment], memory, narrative, drives, previous, felt=None):
        trainer, cfg = self.trainer, self.cfg
        batch = len(moments)
        telemetry, _, age = trainer._context(batch)
        sees, hears = "vision" in cfg.modalities, "hearing" in cfg.modalities
        gate = trainer.curriculum.gates()["grounding"] if (sees or hears) else 1.0
        return encode_inputs(cfg, self.device, trainer.tokenizer, moments, self.beings,
                             memory=memory, narrative=narrative, drives=drives,
                             telemetry=telemetry, age=age,
                             interoception=(felt if felt is not None
                                            else trainer._self_state(batch, cfg.torch_dtype)),
                             gate=gate, previous=previous)

    def _features(self, inputs) -> Optional[Dict[str, Dict[str, torch.Tensor]]]:
        """Borrowed senses: this moment's frames (and sound) as the frozen encoders' features,
        from the feature hosts (``--encode-on-coordinator``: this machine). Lived to be
        learned from, so it waits for them; they are kept for the training step, which
        then encodes nothing again."""
        source = getattr(self.trainer, "sense_features", None)
        if not getattr(self.trainer, "borrowed", False) or source is None:
            return None
        out = {}
        if inputs.get("video") is not None:
            out["vision"] = source.encode("vision", inputs["video"], wait=True)
        if inputs.get("audio") is not None:
            out["hearing"] = source.encode("hearing", inputs["audio"], wait=True)
        return out or None

    def _start(self):
        """Each being's memory and narrative where its life's last stretch left them."""
        trainer, cfg, device = self.trainer, self.cfg, self.device
        batch = len(self.beings)
        memory = trainer.model.initial_memory(batch, device).to(cfg.torch_dtype)
        narrative = trainer.narrative.initial_state(batch, device).to(cfg.torch_dtype)
        for row, being in enumerate(self.beings):
            stored = trainer.streams.get(being.stream)
            if stored is not None and stored[0] == being.chunk:
                memory[row] = stored[1].to(device, memory.dtype)
                narrative[row] = stored[2].to(device, narrative.dtype)
        return memory, narrative

    def _places(self) -> Optional[Dict[str, torch.Tensor]]:
        """Each being's trace of its place where its life's last stretch left it, as the anatomy's
        state carries it (``Cerebellum.place``; ``LifespanTrainer._resumed_places``), and its inner
        compass's state (``regions/compass.py``: its heading and where it is, kept by ``_keep_compass``:
        a body's compass goes on from stretch to stretch, as its body does), or None."""
        from ..brain import CARRY

        stretch = {"stream": [b.stream for b in self.beings], "chunk": [b.chunk for b in self.beings]}
        trace, seen = self.trainer._resumed_places(stretch, len(self.beings))
        out = {} if trace is None else {f"{CARRY}place": trace, f"{CARRY}place_seen": seen}
        kept = [self.compass_state.get(b.name) for b in self.beings]
        if kept and all(state is not None for state in kept):
            out[f"{CARRY}compass"] = torch.stack(kept).to(self.device)
        return out or None

    def _keep_compass(self, previous: Optional[Dict[str, torch.Tensor]]) -> None:
        """Each being's inner compass's state where this stretch left it (``previous``: the last moment's
        sources), for the next stretch to go on from."""
        from ..brain import CARRY

        state = (previous or {}).get(f"{CARRY}compass")
        if state is None or state.shape[0] != len(self.beings):
            return
        for row, being in enumerate(self.beings):
            self.compass_state[being.name] = state[row].detach().float().cpu()

    @torch.no_grad()
    def rollout(self, length: Optional[int] = None) -> Dict[str, object]:
        """Live ``length`` ticks (``sequence_length``) and return them as a batch."""
        trainer, cfg, model = self.trainer, self.cfg, self.trainer.model
        length = length or cfg.sequence_length
        was_training = model.training
        model.eval()
        memory, narrative = self._start()
        drives = trainer._drives_for(len(self.beings)).clone()
        felt = predicted = None
        # The trace of the place it lives in (``Cerebellum.place``), where its last stretch left it;
        # the rest of the anatomy's state starts afresh each stretch, as training's step does.
        previous = self._places()
        guidance = self.guidance_now()
        steps: List[Dict[str, object]] = []
        # >>> epistemic: what it did with its mind last moment, and what that brings now
        # (brain/embodiment/epistemic.py)
        # On a generator of its own: the life's own (what the caregiver and the room do) is drawn
        # from exactly as before.
        chose, mind = None, random.Random(0x5EED + self.lived)
        mind_rng = torch.Generator().manual_seed(mind.randrange(2**31))
        # <<< epistemic
        for _ in range(length):
            moments = [b.perceive(cfg) for b in self.beings]
            if self.heard is not None:                  # what was said to it, for its night
                self.heard(moments)
            inputs, world, tokens = self._inputs(moments, memory, narrative, drives, previous, felt)
            # >>> epistemic: a page read, advice asked for, an episode replayed, in its words now;
            # and the situation this moment brings, if any, as it hears it
            said = epistemic.words(chose, self.beings, getattr(trainer, "episodic", None), mind)
            situations = epistemic.situation(mind, self.beings,
                                             epistemic.quiet(tokens, int(getattr(trainer.tokenizer, "pad_id", 0)),
                                                             brought=said))
            said.update(epistemic.heard(situations))
            if said:
                tokens = epistemic.rewrite(tokens, said, trainer.tokenizer)
                inputs["text"] = tokens.to(inputs["text"].device)
            # <<< epistemic
            features = self._features(inputs)                      # borrowed senses
            if features is not None:
                inputs["features"] = features
            # The whole moment (``Brain.moment``), the felt state carried tick to tick. What the
            # self-loop keeps between moments is left as it was: training lives these moments
            # again, and it is there that they count.
            with model.self_system.kept():
                # Its surprise graded as the trainer's world model learns it: the EMA copy.
                outputs = live_moment(model, inputs, predicted,
                                      target_regions=getattr(trainer, "target", None))
            memory, previous = outputs["memory"], outputs.get("sources")
            felt, predicted = outputs["interoception_next"], outputs["predicted_next"]
            # >>> epistemic: what it does with its mind, drawn from its policy; the next moment
            # reads that choice, not the distribution it was drawn from
            chose = epistemic.choose(outputs, mind_rng)
            previous = epistemic.carry(previous, chose)
            world["epistemic"] = chose.clone()
            # No response to what a person said is rewarded as the right one: its choice of mind is
            # credited with the moment's own reward (``LifespanTrainer._policy_loss``).
            # <<< epistemic
            # >>> day learning: this moment's errors kept, and a small step of the two day
            # groups when one is due (brain/day_learning.py); accelerated, nothing waits for it
            if self.day is not None:
                self.day.observe(outputs)
                self.day.work()
            # <<< day learning
            drives = (drives + 0.01 * outputs["drive_delta"].float()).clamp(0.0, 1.0)
            actions, chosen = decide(model, outputs, moments, trainer.tokenizer,
                                     say_max=self.say_max)
            actions = epistemic.ask(actions)                   # epistemic: its own words, if any
            # The frames are kept only when the step needs them: with the features it
            # perceived with (borrowed senses), it does not — at 448 px a stretch's windows
            # of frames were 1.2 GB for 4 beings, twice over once collated.
            seen = features is not None and "vision" in features
            records = self._live(moments, actions, chosen, guidance, outputs)
            steps.append({"records": records,
                          "world": {k: v.cpu() for k, v in world.items()}, "text": tokens.cpu(),
                          "video": inputs["video"].cpu() if inputs["video"] is not None and not seen
                          else None,
                          "audio": inputs["audio"].float().cpu() if inputs["audio"] is not None else None,
                          "features": None if features is None else {
                              m: {k: v.cpu() for k, v in part.items()}
                              for m, part in features.items()}})
        self._keep_compass(previous)
        # The critic's value where the stretch ends: the return's bootstrap. Perceived
        # without being remembered as perceived, so the next stretch's first moment
        # still sees how things moved since the last tick.
        saved = [dict(b.perceiver._last) for b in self.beings]
        moments = [b.perceiver.moment(b.observation, b.last_action, b.last_kind, b.last_agency)
                   for b in self.beings]
        inputs, _, _ = self._inputs(moments, memory, narrative, drives, previous, felt)
        features = self._features(inputs)
        if features is not None:
            inputs["features"] = features
        bootstrap = model.motor_cortex(model.encode(**inputs))["value"].float().cpu()
        for being, last in zip(self.beings, saved):
            being.perceiver._last = last
        if was_training:
            model.train()
        batch = self._collate(steps, bootstrap, guidance)
        for being in self.beings:
            being.chunk += 1
        self.lived += length
        return batch

    def _live(self, moments, own_actions, chosen, guidance: float, outputs) -> List["TickRecord"]:
        """Send this tick's actions (the caregiver's, where it guides), the withdrawal reflex at its
        strength at this age, and record; the instincts' gains tuned by the moment and the inner compass
        learning from it while the day learns (``tune_instincts``, ``learn_compass``)."""
        plans = []
        age = float(getattr(self.trainer.curriculum, "age_years", 0.0) or 0.0)
        withdrawal = withdrawal_strength(self.trainer.model, age)
        for being, mine in zip(self.beings, own_actions):
            led = None
            if guidance > 0.0:
                led = self.hands.setdefault(being.name, caregiver.Hand())(
                    being.observation, night=self.night(being.observation), rng=self.rng)
            use_guide = led is not None and self.rng.random() < guidance
            sent, reflex = self.reflexes.setdefault(being.name, Withdrawal())(
                being.observation, led if use_guide else mine, withdrawal, carried=being.perceiver.carried)
            if reflex:                                  # not its own choice; the step back is shown to it
                led, use_guide = (sent if reflex == "back" else led), True
            plans.append((led, use_guide, sent, bool(reflex)))
        feel = sent_and_felt(self.trainer.model, outputs, moments, [p[2] for p in plans])
        records = [live_tick(being, moment, sent, {k: v[row] for k, v in chosen.items()},
                             led=led, guided=use_guide)
                   for row, (being, moment, (led, use_guide, sent, _))
                   in enumerate(zip(self.beings, moments, plans))]
        feel(self.beings, records)
        tune_instincts(self.trainer.model, self.cfg, self.day, outputs, [p[2] for p in plans],
                       [r.reward for r in records], [p[3] for p in plans], age)
        learn_compass(self.trainer.model, self.day, outputs)
        return records

    def _collate(self, steps, bootstrap: torch.Tensor, guidance: float) -> Dict[str, object]:
        """The stretch's ticks as one training batch: each tick's record joined to its world
        tensors, text and frames, with the critic's ``bootstrap`` and the guidance, and the
        borrowed senses' features stacked over time when it perceived with them."""
        ticks = [[step["records"][row] for step in steps] for row in range(len(self.beings))]
        for row in range(len(self.beings)):
            for t, step in enumerate(steps):
                ticks[row][t].world = {k: v[row] for k, v in step["world"].items()}
                ticks[row][t].text = step["text"][row]
                ticks[row][t].video = None if step["video"] is None else step["video"][row]
                ticks[row][t].audio = None if step.get("audio") is None else step["audio"][row]
        batch = collate(ticks, bootstrap, self.cfg, self.trainer.tokenizer.pad_id,
                        streams=[b.stream for b in self.beings],
                        chunks=[b.chunk for b in self.beings],
                        names=[b.name for b in self.beings], guidance=guidance)
        if steps and steps[0].get("features"):
            # Borrowed senses: the features it perceived with, [B, L, ...], for the step.
            batch["features"] = {
                modality: {key: torch.stack([step["features"][modality][key] for step in steps],
                                            dim=1)
                           for key in steps[0]["features"][modality]}
                for modality in steps[0]["features"]}
        return batch

    # ---------------------------------------------------------------- learning
    def step(self) -> Dict[str, float]:
        """Live one stretch, then learn from it."""
        batch = self.rollout()
        metrics = self.trainer.step("world", batch)
        metrics["guidance"] = float(batch["guidance"])
        return metrics

    def run(self, steps: int, log: Optional[Callable[[Dict[str, float]], None]] = None
            ) -> List[Dict[str, float]]:
        """Take ``steps`` steps, handing each one's metrics to ``log``. Returns them all."""
        history = []
        for _ in range(steps):
            metrics = self.step()
            history.append(metrics)
            if log is not None:
                log(metrics)
        return history
