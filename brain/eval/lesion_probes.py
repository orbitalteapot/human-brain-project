"""One probe per job: what each part of the brain is documented to do, measured with a chance level.

The lesion study (``lesions.py``) runs every probe on the intact brain and with each part
silenced. A probe names the job, the phrases the region table uses for the part that does it
(``homes``: matched against each entry of ``scripts/brain_map.py``'s table — its key, title,
anatomical area and what it does), and how it is scored. A probe whose part is not on the
map yet is not run: it waits for it (the self's own cortex, the temporoparietal junction,
the neuromodulators), so a region added to the table is measured with no change here.

Every probe is scored on items it builds itself, the same for every lesion: each item's
value under a lesion is paired with its value intact. Scores are read from the brain's
**raw outputs** (logits, vectors, its estimates) and compared with what was true, never from
a score a region computes for itself (a silenced region's mean score is its intact mean).
Chance is what a part that gives the same output every moment would score.

The moments are **lived**: ``Bench`` lets a few beings live a stretch of the house's day in
the fake room (``brain/embodiment/fake_world.py``, rendered), the caregiver acting for them
(``caregiver.py``), so what happened in the world is the same under every lesion and only the
brain's response differs. Probes built on that life recompute it with memory, the narrative,
the felt state and the last prediction carried, as the life carries them (``replay``);
others build controlled stimuli from its moments: one stream varied, the rest held still.

=============  ==========================================  ========================  =======
probe          the job (who the table says does it)         score                     chance
=============  ==========================================  ========================  =======
see            which view it is seeing, across two          identification from the   1/N
               presentations (visual cortex)                workspace
hear           who is speaking, across two utterances       identification            1/N
               (auditory cortex)
read           which passage it read, in two different      identification            1/N
               surroundings (Wernicke's area)
speak          saying what it read: the words it would      token accuracy            best constant
               produce (Broca's area)                                                 answer
recall         an episode it lived, recalled from a         which episode came back   1/N
               partial cue (hippocampus)
predict        the next moment, as its world model is       R² against the mean       0
               trained to predict it (cerebellum), on
               every day of ``Bench.days``
choose         its choice and value follow the situation    identification from the   1/N
               (basal ganglia)                              policy
drive          hunger steering its aim toward food          P(food | hungry) -        0
               (hypothalamus)                               P(food | sated)
act            aiming at the thing the caregiver meant      probability of that       1/options
               (motor cortex)                               target
heading        which way it faces, from its own moves and   cosine of its error       a heading
               what it sees (entorhinal; the compass)                                 that never moves
feel           its own state reaching what it reports       identification            1/N
               from (insula)
salience       a person in distress, a painful moment       salience higher than      0.5
               tagged as mattering (amygdala)               in the calm twin
monitor        confidence that follows its own accuracy     concordance               0.5
               (anterior cingulate; metacognition)
empathy        how the person feels (bonds; empathy)        R² against her mood       0
selfother      its own words from another's, same words     nearest-centroid, left    0.5
               (temporoparietal junction)                   one out
selfref        statements about itself moving its self-     larger self response      0.5
               state more than the same about another       than to the other
               (default-mode self network; self cortex)
selfmodel      its own coming felt state, predicted by its  identification among     1/N
               self-model (default mode; self cortex)       the beings
selfreport     saying truly how it is, from its self-model  concordance of its        0.5
               (default mode; self cortex)                  readiness to say so with
                                                            its being so
continuity     which life it is living, its narrative       identification            1/N
               half way and at the end (narrative;
               autobiographical)
agency         its own action from an external one: felt    felt agency higher with   0.5
               agency with its efference copy               its own copy
               (parietal; agency)
learning       how much a few lived steps teach it what     drop of the striatum's    0
               things are worth (dopamine)                  value error
surprise       arousal rising when the next moment is       arousal higher than for   0.5
               another room's, matched to the one that      the expected moment
               came in words heard and the person in
               view (noradrenaline)
gain           seeing through noise (acetylcholine)         identification of noisy   1/N
                                                            views
=============  ==========================================  ========================  =======
"""

from __future__ import annotations

import contextlib
import math
import random
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class Missing(Exception):
    """This brain cannot be measured on the probe (a sense or a body it lacks, too few items)."""


@dataclass
class Probe:
    """One job: its name, what it is, the phrases the region table uses for the part that does
    it, how it is scored, and what runs it."""

    name: str
    job: str
    homes: Tuple[str, ...]
    run: Callable[["Bench"], Dict[str, Any]]
    statistic: str = "mean"
    chance_note: str = ""
    costly: bool = False


def homes_of(probe: Probe, table: Dict[str, Dict[str, str]]) -> List[str]:
    """The parts of ``table`` (key -> its region table entry) that the table says do
    ``probe``'s job."""
    from .lesions import describes

    return [key for key, entry in table.items() if describes(entry, key, probe.homes)]


# ------------------------------------------------------------------ the numbers
def identification(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Each item of ``a`` matched to its nearest of ``b`` and back (cosine, each set centred on
    its own mean): ``2N`` credits, 1 for the right one alone, ``1/k`` when it ties with ``k-1``
    others, 0 otherwise; chance ``1/N``. Rows that no longer differ (a silenced stream) tie."""
    def centred(x):
        x = x.detach().double().reshape(x.shape[0], -1)
        scale = float(x.norm(dim=1).mean()) + 1e-12
        x = x - x.mean(0, keepdim=True)
        norms = x.norm(dim=1, keepdim=True)
        x = torch.where(norms > 1e-6 * scale, x / norms.clamp_min(1e-30), torch.zeros_like(x))
        return x

    a, b = centred(a), centred(b)
    out = []
    for sim in (a @ b.T, b @ a.T):
        for i in range(sim.shape[0]):
            row = sim[i]
            best = row.max()
            ties = (row >= best - 1e-9 * max(1.0, float(best.abs()))).double()
            out.append(float(ties[i] / ties.sum()))
    return np.asarray(out)


def centroid_loo(x: torch.Tensor, labels: Sequence[int]) -> np.ndarray:
    """Each item classified by the nearest class centroid of the others (cosine, centred on
    all): 1 right, 0 wrong, ``1/k`` for a k-way tie."""
    x = x.detach().double().reshape(x.shape[0], -1)
    scale = float(x.norm(dim=1).mean()) + 1e-12
    x = x - x.mean(0, keepdim=True)
    labels = np.asarray(labels)
    classes = sorted(set(labels.tolist()))
    out = []
    for i in range(len(labels)):
        keep = np.arange(len(labels)) != i
        sims = []
        for c in classes:
            rows = x[torch.as_tensor(keep & (labels == c))]
            centroid = rows.mean(0)
            u, v = x[i], centroid
            if u.norm() <= 1e-6 * scale or v.norm() <= 1e-6 * scale:
                sims.append(0.0)
            else:
                sims.append(float(F.cosine_similarity(u, v, dim=0)))
        sims = np.asarray(sims)
        ties = sims >= sims.max() - 1e-9
        out.append(float(ties[classes.index(labels[i])] / ties.sum()))
    return np.asarray(out)


def ordered(higher: Sequence[float], lower: Sequence[float]) -> np.ndarray:
    """Per pair, 1 when the first is higher, 0.5 when equal, 0 otherwise (chance 0.5)."""
    h, low = np.asarray(higher, float), np.asarray(lower, float)
    tol = 1e-7 * np.maximum(1.0, np.maximum(np.abs(h), np.abs(low)))
    return np.where(h > low + tol, 1.0, np.where(np.abs(h - low) <= tol, 0.5, 0.0))


def _score(values, chance: float, statistic: str = "mean", labels=None, unit: str = "",
           note: str = "") -> Dict[str, Any]:
    return {"values": [float(v) for v in np.asarray(values, float)], "chance": float(chance),
            "statistic": statistic, "labels": None if labels is None else [float(v) for v in labels],
            "unit": unit, "note": note}


# ------------------------------------------------------------------ the lived moments
@dataclass
class Scene:
    """One moment of one being, as the world gave it: the observation, its moment (as its
    perceiver featurized it), its eyes' window, the caregiver's action and what followed."""

    being: Any
    observation: Any
    moment: Any
    video: Optional[torch.Tensor]
    action: Any = None
    option: int = 0
    after: Any = None


#: The resting mood of each life's person, low to cheerful: the moods ``empathy`` reads span the
#: range it is scored over (with everyone a little content there was nothing to tell apart).
TEMPERAMENTS = (-0.7, 0.5, -0.3, 0.1, 0.7, -0.5, 0.3, -0.1)
#: How fast the bench's bodies grow hungry and tired a tick: as in the lesion study's rooms
#: (``scripts/lesion_study.py``'s ``HUNGER_RATE``, ``FATIGUE_RATE``), so its day changes as its life does
#: and what it foresees of itself is scored on the world it learnt it in.
BENCH_HUNGER = 0.012
BENCH_FATIGUE = 0.006
#: How each life's body starts: hungry, tired, cold, or well (the caregiver goes for what it needs).
NEEDS_AT_START = ({"energy": 0.3}, {"rest": 0.2}, {"warmth": 0.1}, {"energy": 0.45, "rest": 0.5})
#: What it reads, for ``read``, ``speak`` and ``monitor``: things it heard and read in its
#: life (the room's sayings, the film's transcript, the books), and a few it never met.
PASSAGES = ("are you hungry?", "good morning", "look, apple", "that is the ball", "here I am",
            "the quick brown fox", "all happy families are alike", "a red bar moves across",
            "the blue stripe stays still", "seven violet kites", "quiet mornings hum", "zx qv jk")
#: What ``monitor`` reads beside ``PASSAGES``: more of what it read in its life (its books' lines,
#: whole and in part) and more it never met, so its confidence is ordered over two dozen readings.
MORE_PASSAGES = ("the quick brown fox jumps over the lazy dog", "jumps over the lazy dog",
                 "all happy families", "happy families are alike", "the lazy dog", "brown fox jumps",
                 "violet lanterns drift slowly", "copper owls whisper", "qz vx pk lm",
                 "seven marble bridges", "a quiet glacier sings", "jk zx wq")
#: What is said to it about itself, about someone else and about a thing (``selfref``).
PREDICATES = ("tired", "hungry", "happy", "cold", "lost", "kind", "sad", "strong", "late", "clever")
#: What it hears itself or the person say (``selfother``).
UTTERANCES = ("hello", "look at that", "I am here", "where is the cup", "good morning",
              "that is mine", "come here", "it is cold", "well done", "one two three")
#: How many days of the bench's kind ``predict`` and ``surprise`` are scored on, the first the
#: bench's own, and how far apart their seeds are (docs/lesions.md, the eighth round: 184 moments
#: left ``predict``'s interval about ±0.12 and 32 pairs left ``surprise`` unable to count a drop
#: of 0.16).
DAYS = 8
DAY_SEED = 1000
#: What a counterfactual moment must share with the moment that came (``surprise``): whether
#: words are heard, and whether the person is in view; and what it is matched on after its tick:
#: whose words they are, and whether its body is moving (``moment_kind``).
MATCHED = ("words", "person")
PREFERRED = ("own_voice", "moving")
#: The first tick a counterfactual is taken from: every thing is new before it (``Bench.scenes``).
FIRST_COUNTERFACTUAL = 3


class Bench:
    """What the probes measure with: the brain and its narrative cortex, the beings' lived day
    (made once, the same for every lesion), more days of its kind for ``predict`` and ``surprise``
    (``days``), the stimuli built from them, and each lesion's outputs (``cached``, computed once
    per ``condition``)."""

    def __init__(self, brain, cfg, narrative=None, seed: int = 0, beings: int = 8, ticks: int = 24,
                 episode: int = 4, items: int = 16, age_fraction: float = 0.3, learning_steps: int = 20,
                 target=None, context: Optional[Dict[str, torch.Tensor]] = None,
                 stability_steps: Optional[int] = None, days: int = DAYS):
        from ..data.tokenizer import tokenizer_for

        self.brain, self.cfg, self.narrative = brain, cfg, narrative
        #: The world model's EMA copy (``EmaTarget``), what its predictions are graded against;
        #: None: the brain's own modules (``continuity.perceived_target``).
        self.target = target
        #: The brainstem's telemetry, the drives and the age it lives with (one row each), as a
        #: conversation carries them (``Continuity.inputs``); None: zeros and ``age_fraction``.
        self.context = {k: v for k, v in (context or {}).items()
                        if k in ("telemetry", "drives", "age_fraction") and torch.is_tensor(v)}
        self.seed = int(seed)
        self.count, self.ticks, self.episode, self.items = int(beings), int(ticks), int(episode), int(items)
        self.age_fraction = float(age_fraction)
        self.learning_steps = int(learning_steps)
        #: ``learning_stability``'s steps (``STABILITY_STEPS`` unless given).
        self.stability_steps = int(STABILITY_STEPS if stability_steps is None else stability_steps)
        self.tokenizer = tokenizer_for(cfg)
        self.device = next(brain.parameters()).device
        self.dtype = cfg.torch_dtype
        self.condition = "intact"
        self._cache: Dict[Tuple[str, str], Any] = {}
        self._lived: Optional[List[List[Scene]]] = None
        self._lived_inputs: Dict[int, Dict[str, Any]] = {}
        #: How many days of ``beings`` beings ``predict`` and ``surprise`` are scored on (the first
        #: is the bench's own day; docs/lesions.md, the eighth round), and the others, lived once.
        self.days = max(1, int(days))
        self._days: Dict[int, List[List[Scene]]] = {}
        self._days_inputs: Dict[int, Dict[int, Dict[str, Any]]] = {}
        #: ``surprise``'s pairs on each day (``matched_pairs``): the world's, made once.
        self._pairs: Dict[int, Tuple[List[Tuple[int, int, int, int]], int]] = {}
        #: The learning probes' stretch (``_striatum_learning``), lived once and kept.
        self._stretch: Optional[Dict[str, Any]] = None
        self.sees = getattr(brain, "visual_cortex", None) is not None
        self.hears = getattr(brain, "auditory_cortex", None) is not None
        self.body = getattr(brain, "motor_cortex", None) is not None
        monitor = getattr(getattr(brain, "self_system", None), "monitor", None)
        #: How sure it usually is, as its self-loop has felt it (``report.truths``): taken once, so
        #: every lesion is scored against the same answers.
        self.usual_confidence = None if monitor is None else monitor.usual("confidence")

    # ------------------------------------------------------------ running a probe
    def score(self, probe: Probe) -> Dict[str, Any]:
        """``probe`` on the brain as it is now (intact or lesioned): its items' values, its
        chance and statistic; ``{"missing": why}`` when this brain cannot be measured on it.
        Seeded, so every lesion sees the same draws; the brain is left as it was."""
        from .lesions import preserved

        with preserved(self.brain, self.narrative), torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.brain.eval()
            if self.narrative is not None:
                self.narrative.eval()
            try:
                with (contextlib.nullcontext() if probe.costly else torch.no_grad()):
                    return probe.run(self)
            except Missing as why:
                return {"missing": str(why), "chance": None, "statistic": probe.statistic}

    def cached(self, name: str, make: Callable[[], Any]) -> Any:
        """``make()`` once per condition (intact, or each lesion)."""
        key = (self.condition, name)
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def forget(self) -> None:
        """Drop every condition's outputs (the lived day and the stimuli are kept)."""
        self._cache.clear()

    def need_body(self) -> None:
        """``Missing`` unless the brain has a body (the probes live moments in a room)."""
        if not self.body:
            raise Missing("this brain has no body (the scene modality): the probes live moments in a room")

    # ------------------------------------------------------------ the lived day
    @property
    def lived(self) -> List[List[Scene]]:
        """``[being][tick]``: the beings' day in the fake room, the caregiver acting for them."""
        if self._lived is None:
            self.need_body()
            self._lived = self._live()
        return self._lived

    def day(self, number: int) -> List[List[Scene]]:
        """``[being][tick]`` of day ``number``: the bench's own day for 0 (``lived``), else another day
        of as many beings lived the same way from its own seed (``DAY_SEED`` apart), lived once."""
        if number == 0:
            return self.lived
        if number not in self._days:
            self.need_body()
            self._days[number] = self._live(self.seed + DAY_SEED * number)
        return self._days[number]

    def _live(self, seed: Optional[int] = None) -> List[List[Scene]]:
        """Each being's day: a room of its own (rendered when it sees), a need to start with, the
        caregiver's action every tick and what followed it; seeded (``seed``, the bench's own when
        None), so the same every time."""
        from ..embodiment import caregiver
        from ..embodiment.fake_world import FakeWorld
        from ..embodiment.life import Being, target_kind
        from ..embodiment.senses import Perceiver

        seed = self.seed if seed is None else int(seed)
        rng = random.Random(seed)
        days: List[List[Scene]] = []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for index in range(self.count):
                world = FakeWorld(seed=1000 + seed * 97 + index, render=self.sees, social=True,
                                  chatter=0.3, person_moves=0.2, hunger_rate=BENCH_HUNGER,
                                  fatigue_rate=BENCH_FATIGUE,
                                  temperament=TEMPERAMENTS[index % len(TEMPERAMENTS)])
                being = Being("kit", world, perceiver=Perceiver(self.cfg.scene_objects))
                being.join()
                # Each life starts with a need the caregiver answers (food, bed, the heater), so
                # its day holds things aimed at, not only wandering.
                need = NEEDS_AT_START[index % len(NEEDS_AT_START)]
                world.set_body("kit", **need)
                being.observation = world.observe("kit")
                day = []
                for _ in range(self.ticks):
                    moment = being.perceive(self.cfg)
                    video = being.video(self.cfg) if self.sees else None
                    action = caregiver.guide(being.observation, rng=rng)
                    option = moment.option_of(action.target)
                    observation = being.observation
                    after = being.send(action, target_kind(option))
                    day.append(Scene(being, observation, moment, video, action, option, after))
                days.append(day)
        return days

    def scenes(self, count: int, offset: int = 0) -> List[Scene]:
        """``count`` moments spread over the beings and the day (the first few ticks left out)."""
        out = []
        for i in range(count):
            being = (i + offset) % self.count
            tick = 3 + ((i * 7 + offset * 5) % max(self.ticks - 4, 1))
            out.append(self.lived[being][tick])
        return out

    def perceived(self, scene: Scene, observation) -> Scene:
        """``scene`` with another observation, featurized afresh (its window of view kept)."""
        from ..embodiment.senses import Perceiver

        moment = Perceiver(self.cfg.scene_objects).moment(observation)
        return replace(scene, observation=observation, moment=moment)

    # ------------------------------------------------------------ inputs
    def inputs(self, scenes: Sequence[Scene], texts: Optional[Sequence[str]] = None,
               video: Optional[torch.Tensor] = None, audio: Optional[torch.Tensor] = None,
               interoception: Optional[torch.Tensor] = None, body: Optional[torch.Tensor] = None,
               **extra) -> Dict[str, Any]:
        """``Brain.think``'s arguments for ``scenes`` as the life stacks them (``senses.stack``,
        ``empathy.stack``); ``texts``, ``video``, ``audio``, ``interoception`` (the self's
        channels) and ``body`` (the world body's five channels) in place of the scenes' own."""
        from ..embodiment.senses import stack
        from ..selfhood import InteroceptiveState, empathy

        cfg, device, dtype = self.cfg, self.device, self.dtype
        batch = len(scenes)
        moments = [s.moment for s in scenes]
        beings = [s.being for s in scenes]
        world = {k: v.to(device) for k, v in stack(moments, self.tokenizer, cfg).items()}
        social = empathy.stack(moments, beings, self.tokenizer, cfg)
        world.update({k: v.to(device) for k, v in social.items()})
        if body is not None:
            world["interoception"] = body.to(device, world["interoception"].dtype)
        words = [m.heard_text for m in moments] if texts is None else list(texts)
        text = torch.stack([self.tokenizer.encode(w) for w in words]).to(device)
        if video is None and self.sees:
            video = torch.stack([s.video for s in scenes])
        if audio is None and self.hears:
            audio = torch.zeros(batch, cfg.audio_samples)
        if interoception is None:
            interoception = InteroceptiveState().to_tensor(batch, device, dtype)
        out = dict(
            video=None if video is None else video.to(device, dtype),
            audio=None if audio is None else audio.to(device, dtype),
            text=text, sensors=torch.zeros(batch, cfg.sensor_dim, device=device, dtype=dtype),
            telemetry=self._carried("telemetry", torch.zeros(batch, cfg.telemetry_dim), batch),
            drives=self._carried("drives", torch.zeros(batch, cfg.drive_dim), batch),
            age_fraction=self._carried("age_fraction", torch.full((batch, 1), self.age_fraction), batch),
            language_gate=torch.ones(batch, 1, device=device, dtype=dtype),
            interoception=interoception.to(device, dtype), world=world, decode_visual=False)
        if getattr(self.brain, "borrowed", False):
            out["features"] = self._features(out["video"], out["audio"])
        out.update(extra)
        return out

    def _carried(self, name: str, default: torch.Tensor, batch: int) -> torch.Tensor:
        """``context[name]``'s first row for every one of ``batch`` moments, else ``default``."""
        found = self.context.get(name)
        value = default if found is None else found.reshape(found.shape[0], -1)[:1].expand(batch, -1)
        return value.to(self.device, self.dtype).clone()

    def _features(self, video, audio) -> Dict[str, Dict[str, torch.Tensor]]:
        """What the frozen encoders would give, for a brain whose senses are borrowed: from its
        feature host when it has one, else a fixed random projection of the pixels and the
        sound (the cortex above the encoder is then what is measured, not the encoder)."""
        from ..regions import frozen

        brain, out = self.brain, {}
        specs = frozen.specs_for(self.cfg)
        source = getattr(brain, "feature_source", None)
        generator = torch.Generator().manual_seed(12345)
        if video is not None and "vision" in specs and getattr(brain, "visual_cortex", None) is not None:
            got = source.encode("vision", video) if source is not None else None
            if got is None:
                spec = specs["vision"]
                side, width = frozen.grid_side(spec), frozen.feature_width(spec)
                b, t = video.shape[:2]
                pooled = F.adaptive_avg_pool2d(video.float().reshape(b * t, 3, *video.shape[-2:]), side)
                patches = pooled.permute(0, 2, 3, 1).reshape(b, t, side * side, 3)
                project = torch.randn(3, width, generator=generator) * 3.0
                patches = (patches - 0.5) @ project
                got = {"patches": patches, "cls": patches.mean(2)}
            out["vision"] = {k: v.to(self.device, self.dtype) for k, v in got.items()}
        if audio is not None and "hearing" in specs and getattr(brain, "auditory_cortex", None) is not None:
            got = source.encode("hearing", audio) if source is not None else None
            if got is None:
                spec = specs["hearing"]
                frames, width = frozen.frames_per_window(spec), frozen.feature_width(spec)
                spectrum = torch.stft(audio.float(), 512, hop_length=max(audio.shape[-1] // frames, 1),
                                      window=torch.hann_window(512), return_complex=True).abs()
                spectrum = F.adaptive_avg_pool1d(spectrum, frames).transpose(1, 2)[:, :frames]
                project = torch.randn(spectrum.shape[-1], width, generator=generator) / 8.0
                got = {"frames": (spectrum.log1p() @ project)}
            out["hearing"] = {k: v.to(self.device, self.dtype) for k, v in got.items()}
        return out

    def think(self, inputs: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """One moment through the whole brain (``Brain.think``), without speaking unless
        ``text_target`` is given; the moment perceived through the EMA copy (``target``) where
        the bench has one, as a life hands it (docs/lesions.md, round six)."""
        speak = kwargs.pop("text_target", None)
        if self.target is not None:
            kwargs.setdefault("target_regions", self.target)
        return self.brain.think(text_target=speak, speak=speak is not None, **inputs, **kwargs)

    # ------------------------------------------------------------ the replay
    def replay(self) -> Dict[str, Any]:
        """The lived day again through the brain as it is now, every being at once, with what a
        life carries from moment to moment (memory, the felt state, the last prediction, the
        anatomy's state, the episodes written, the narrative): per tick, what each probe reads."""
        return self.cached("replay", self._replay)

    def moment_inputs(self, number: int, tick: int) -> Dict[str, Any]:
        """``inputs`` for every being of day ``number`` at ``tick``, made once (the same under every
        lesion)."""
        made = self._lived_inputs if number == 0 else self._days_inputs.setdefault(number, {})
        if tick not in made:
            made[tick] = self.inputs([being[tick] for being in self.day(number)])
        return made[tick]

    def replay_day(self, number: int) -> Dict[str, Any]:
        """Day ``number`` replayed as ``replay`` replays the bench's own (which it is, cached, for 0):
        its beings at once, sharing their episodic store, with what a life carries. Not kept for the
        other days: the caller keeps what it reads."""
        return self.replay() if number == 0 else self._replay(number)

    def _replay(self, number: int = 0) -> Dict[str, Any]:
        """``replay``'s work on day ``number`` (``day``): tick by tick through ``Brain.think``, the
        motor cortex's aim, the felt agency with each being's own efference copy and with another's,
        an episode written (and the narrative stepped) every ``episode`` ticks."""
        from ..embodiment.forward import felt_agency
        from ..embodiment.life import target_kind
        from ..embodiment.senses import body_change, change, efference
        from ..selfhood import InteroceptiveState

        brain, count = self.brain, self.count
        lived = self.day(number)
        memory = brain.initial_memory(count, self.device).to(self.dtype)
        felt = InteroceptiveState().to_tensor(count, self.device, self.dtype)
        prediction, store, state, previous = None, None, None, None
        record: Dict[str, List[Any]] = {k: [] for k in (
            "workspace", "target", "predicted", "memory", "felt", "prediction_in", "store_in", "state_in",
            "previous_in",
            "arousal", "target_logits", "verb_logits", "speak_logit", "action_logits", "valid",
            "other_valence", "mood", "mood_mask",
            "agency", "agency_other", "moved", "self_prediction", "felt_next", "foresight", "body")}
        episodes, narrative = [], []
        for tick in range(self.ticks):
            scenes = [lived[b][tick] for b in range(count)]
            inputs = self.moment_inputs(number, tick)
            record["prediction_in"].append(prediction)
            record["memory"].append(memory)
            record["felt"].append(felt)
            record["store_in"].append(store)
            record["state_in"].append(state)
            record["previous_in"].append(previous)
            # The anatomy's state carried too (``previous``: the last choice that gates the relay,
            # the control, the self cortex's own, what the connectome's pathways read), as the
            # life and training carry it (docs/lesions.md, round five).
            out = self.think(dict(inputs, interoception=felt), memory=memory, episodic_store=store,
                             narrative_state=state, previous_prediction=prediction, previous=previous)
            record["workspace"].append(out["workspace"].float())
            record["target"].append(self._target(inputs))
            record["predicted"].append(out["predicted_next"].float())
            record["arousal"].append(out["arousal"].float().reshape(-1))
            if out.get("self_prediction") is not None:
                record["self_prediction"].append(out["self_prediction"].float())
                record["felt_next"].append(out["interoception_next"].float())
            if out.get("self_foresight") is not None:
                record["foresight"].append(out["self_foresight"].float())
            world = inputs.get("world")
            record["body"].append(None if not isinstance(world, dict) or "interoception" not in world
                                  else world["interoception"].float())
            motor = brain.motor_cortex(out)
            record["target_logits"].append(motor["target_logits"].float())
            record["verb_logits"].append(motor["verb_logits"].float())
            record["speak_logit"].append(motor["speak_logit"].float().reshape(-1))
            record["action_logits"].append(out["action_logits"].float())
            if out.get("compass_heading") is not None:
                # The inner compass's heading (``regions/compass.py``), for ``heading``.
                record.setdefault("compass_heading", []).append(out["compass_heading"].float().cpu())
            record["valid"].append(torch.cat([torch.ones(count, 2, dtype=torch.bool),
                                              inputs["world"]["mask"].bool().cpu()], dim=1))
            if "other_valence" in out:
                record["other_valence"].append(out["other_valence"].float())
                record["mood"].append(inputs["world"]["mood"].float())
                record["mood_mask"].append(inputs["world"]["mood_mask"].float())
            copies = torch.tensor([efference(s.action, target_kind(s.option)) for s in scenes],
                                  dtype=torch.float32)
            changes, masks, bodies = [], [], []
            for s in scenes:
                rows, mask = change(s.moment, s.after)
                changes.append(rows)
                masks.append(mask[: self.cfg.scene_objects])
                bodies.append(body_change(s.moment, s.after))
            changes_t, masks_t = _padded(changes, masks, self.cfg.scene_objects)
            bodies_t = torch.tensor(bodies, dtype=torch.float32)
            own = felt_agency(brain, out, copies)(changes_t, masks_t, bodies_t)
            other = felt_agency(brain, out, copies.roll(1, dims=0))(changes_t, masks_t, bodies_t)
            record["agency"].append(own.float().reshape(-1))
            record["agency_other"].append(other.float().reshape(-1))
            record["moved"].append(((masks_t * (changes_t.abs().sum(-1) > 1e-3)).sum(-1)
                                    + (bodies_t.abs().sum(-1) > 1e-3).float()) > 0)
            memory, felt, prediction = out["memory"], out["interoception_next"], out["predicted_next"]
            previous = out.get("sources")
            if (tick + 1) % self.episode == 0:
                episode = brain.hippocampus.summarize(memory)
                episodes.append(episode.float())
                store = episode.detach() if store is None else torch.cat([store, episode.detach()], dim=0)
                if self.narrative is not None:
                    state = self.narrative(episode.unsqueeze(1).to(self.dtype), state)["state"]
                    narrative.append(state.float())
        record["episodes"] = episodes
        record["narrative"] = narrative
        return record


    def _target(self, inputs: Dict[str, Any]) -> Optional[torch.Tensor]:
        """The moment as the world model is trained to predict it (``perceived_target``: the
        senses through the EMA copy, the scene, no memory or self), or None where that cannot be
        had (borrowed senses)."""
        from ..interface.continuity import perceived_target

        found = perceived_target(self.brain, self.cfg, video=inputs["video"], audio=inputs["audio"],
                                 text=inputs["text"], sensors=inputs["sensors"], telemetry=inputs["telemetry"],
                                 drives=inputs["drives"], age_fraction=inputs["age_fraction"],
                                 language_gate=inputs["language_gate"], regions=self.target,
                                 world=inputs["world"])
        return None if found is None else found.float()

    # ------------------------------------------------------------ the days ``predict`` and ``surprise`` read
    @property
    def surprise_ticks(self) -> Tuple[int, ...]:
        """The moments ``surprise`` asks about in each day: the second of each stretch of
        ``episode`` ticks after the first (5, 9, 13, 17 and 21 in a day of 24), each with a moment
        after it."""
        return tuple(range(self.episode + 1, self.ticks - 1, self.episode))

    def pairs(self, number: int) -> Tuple[List[Tuple[int, int, int, int]], int]:
        """``surprise``'s pairs on day ``number`` (``matched_pairs``), made once: the world's, the same
        for every brain and lesion."""
        if number not in self._pairs:
            self._pairs[number] = matched_pairs(self.day(number), self.surprise_ticks)
        return self._pairs[number]

    def days_out(self) -> Dict[str, Any]:
        """What ``predict`` and ``surprise`` read of every day (``days`` of them, the first the bench's
        own), under the brain as it is now: each day's predictions with the moments that came, and
        its ``surprise`` items. Once per condition; a day's replay is not kept past it."""
        return self.cached("days", self._days_out)

    def _days_out(self) -> Dict[str, Any]:
        """``days_out``'s work: each day replayed in turn (``replay_day``), read and let go. Each day
        is replayed from the brain as the probe began with it, as the bench's own day is: a moment
        thought moves the self-loop's running scales, so a day replayed after another would begin
        from a self-loop the first had moved."""
        from .lesions import preserved

        out: Dict[str, Any] = {"predict": [], "surprise": [], "unmatched": 0, "pairs": 0}
        for number in range(self.days):
            with preserved(self.brain, self.narrative):
                record = self.replay_day(number)
            out["predict"].append(_next_moments(record))
            values, pairs, unmatched = _surprise_day(self, number, record)
            out["surprise"].append(values)
            out["pairs"] += pairs
            out["unmatched"] += unmatched
        return out


def moment_kind(scene: Scene) -> Dict[str, bool]:
    """What a moment's surprise rides on besides where it is (docs/lesions.md, the eighth round):
    whether words are heard (its text stream is not empty), whether the person is in view (seen, in
    the room or in the mirror), whether its own voice is among the words, whether its body moves."""
    from ..embodiment.senses import PROPRIOCEPTION

    moment = scene.moment
    observation = moment.observation
    return {"words": bool(moment.heard_text),
            "person": any(seen.kind == "person" for seen in observation.seen),
            "own_voice": any(heard.own for heard in observation.heard if heard.text),
            "moving": float(moment.body[PROPRIOCEPTION.index("speed")]) > 0.0}


def matched_pairs(day: Sequence[Sequence[Scene]], ticks: Sequence[int],
                  first: int = FIRST_COUNTERFACTUAL) -> Tuple[List[Tuple[int, int, int, int]], int]:
    """``surprise``'s pairs on one day (``[being][tick]``): for each being at each of ``ticks``, the
    moment that came and its counterfactual, a moment of another being's room that day sharing
    ``MATCHED`` with it; of those, the nearest tick (from ``first`` on), then the fewest differences
    in ``PREFERRED``, then the earlier tick, then the room one along, two along, ... Returns
    ``(being, tick, other being, its tick)`` for each pair, and how many moments had none."""
    count = len(day)
    kinds = [[moment_kind(scene) for scene in being] for being in day]
    pairs: List[Tuple[int, int, int, int]] = []
    unmatched = 0
    for tick in ticks:
        for being in range(count):
            wanted, best = kinds[being][tick], None
            for step in range(1, count):
                other = (being + step) % count
                for when in range(first, len(day[other])):
                    found = kinds[other][when]
                    if any(found[k] != wanted[k] for k in MATCHED):
                        continue
                    cost = (abs(when - tick), sum(found[k] != wanted[k] for k in PREFERRED), when > tick, step)
                    if best is None or cost < best[0]:
                        best = (cost, other, when)
            if best is None:
                unmatched += 1
            else:
                pairs.append((being, tick, best[1], best[2]))
    return pairs, unmatched


def _next_moments(record: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    """A replay's predictions of the next moment, with the moments that came: the moment as the
    world model is trained to predict it, or the online workspace where that cannot be had."""
    predicted = torch.cat(record["predicted"][:-1])
    targets = record["target"][1:]
    actual = torch.cat(targets if all(t is not None for t in targets) else record["workspace"][1:])
    return predicted, actual


def _explained(predicted: torch.Tensor, actual: torch.Tensor) -> np.ndarray:
    """Per moment, the error the mean of ``actual`` would make less ``predicted``'s, over the mean
    of the first: R² against a prediction that never changes, one item per moment."""
    mean = actual.mean(0, keepdim=True)
    base = ((actual - mean) ** 2).sum(-1)
    error = ((actual - predicted) ** 2).sum(-1)
    return ((base - error) / base.mean().clamp_min(1e-12)).numpy()


def _surprise_day(bench: "Bench", number: int, record: Dict[str, Any]) -> Tuple[List[float], int, int]:
    """``surprise``'s items on day ``number`` from its replay ``record``: per pair, its arousal at the
    counterfactual against at the moment that came, both begun from the replay's carried state, and
    its noradrenaline at the moment after begun from what each left. Every one of these moments is
    thought from the brain as the probe began with it (``preserved``): a moment thought moves the
    self-loop's running scales, against which its felt surprise is read, so the moment that came
    as the replay thought it (24 moments earlier in the scales' life) is not the counterfactual's
    twin. Returns the items, the pairs and the moments left without one."""
    from .lesions import preserved

    def thought(inputs: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """``Bench.think`` from the brain as the probe began with it, put back after."""
        with preserved(bench.brain, bench.narrative):
            return bench.think(inputs, **kwargs)

    day = bench.day(number)
    found, unmatched = bench.pairs(number)
    values: List[float] = []
    for tick in bench.surprise_ticks:
        others = {being: (other, when) for being, asked, other, when in found if asked == tick}
        if not others:
            continue
        beings = sorted(others)
        # A being with no counterfactual thinks its own moment again in its row, and is not scored.
        scenes = [day[others[b][0]][others[b][1]] if b in others else day[b][tick] for b in range(bench.count)]
        carried = dict(memory=record["memory"][tick], episodic_store=record["store_in"][tick],
                       narrative_state=record["state_in"][tick], previous_prediction=record["prediction_in"][tick],
                       previous=record["previous_in"][tick])
        surprised = thought(dict(bench.inputs(scenes), interoception=record["felt"][tick]), **carried)
        came = thought(dict(bench.moment_inputs(number, tick), interoception=record["felt"][tick]), **carried)
        values.extend(ordered(surprised["arousal"].float().reshape(-1)[beings].tolist(),
                              came["arousal"].float().reshape(-1)[beings].tolist()))
        following = bench.moment_inputs(number, tick + 1)
        levels = []
        for out in (surprised, came):
            then = thought(dict(following, interoception=out["interoception_next"]), memory=out["memory"],
                           previous=out.get("sources"))
            level = then.get("noradrenaline")
            levels.append(None if level is None else level.float().reshape(-1))
        if levels[0] is not None and levels[1] is not None:
            values.extend(ordered(levels[0][beings].tolist(), levels[1][beings].tolist()))
    return values, len(found), unmatched


def decisions(bench: "Bench") -> Dict[str, Any]:
    """What the brain as it is now decides, as the probes' moments made it decide: per lived
    moment, the basal ganglia's action, the motor cortex's target (among those it could aim at),
    its verb and whether it speaks; per passage read, each next word Broca would write. The
    winners, and the distributions they won (``choices``)."""
    record, passages = bench.replay(), _passages(bench)
    targets = [logits.masked_fill(~valid.to(logits.device), -1e4)
               for logits, valid in zip(record["target_logits"], record["valid"])]
    return {
        "action": torch.cat(record["action_logits"]).softmax(-1),
        "target": torch.cat(targets).softmax(-1),
        "verb": torch.cat(record["verb_logits"]).softmax(-1),
        "speak": torch.sigmoid(torch.cat(record["speak_logit"])).unsqueeze(-1),
        "words": passages["words"],
        "choice": passages["policy"].softmax(-1),
    }


def choices(intact: Dict[str, Any], lesioned: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Which choices a lesion changes, of each kind: the share of moments whose winner differs
    (``flips``: a different action, target, verb, speaking or not, word), and how far the
    distribution leans without its winner changing (``lean``: total variation, for the
    distributions)."""
    out: Dict[str, Dict[str, float]] = {}
    for kind, a in intact.items():
        b = lesioned.get(kind)
        if b is None or a.shape != b.shape or not a.numel():
            continue
        if kind == "words":
            real = a.ge(0)
            flips = float((a.ne(b) & real).sum()) / max(int(real.sum()), 1)
            out[kind] = {"flips": flips, "n": int(real.sum())}
            continue
        if kind == "speak":
            winners_a, winners_b = a[:, 0] > 0.5, b[:, 0] > 0.5
            lean = (a - b).abs().mean()
        else:
            winners_a, winners_b = a.argmax(-1), b.argmax(-1)
            lean = 0.5 * (a - b).abs().sum(-1).mean()
        out[kind] = {"flips": float(winners_a.ne(winners_b).float().mean()), "lean": float(lean),
                     "n": int(a.shape[0])}
    return out


def _padded(changes, masks, count: int) -> Tuple[torch.Tensor, torch.Tensor]:
    from ..embodiment.senses import CHANGE

    width = len(CHANGE)
    rows = torch.zeros(len(changes), count, width)
    mask = torch.zeros(len(changes), count)
    for b, (r, m) in enumerate(zip(changes, masks)):
        n = min(len(r), count)
        if n:
            rows[b, :n] = torch.tensor(r[:n], dtype=torch.float32)
            mask[b, :n] = torch.tensor(m[:n], dtype=torch.float32)
    return rows, mask


# ------------------------------------------------------------------ the stimuli
def _two_sets(bench: Bench) -> Tuple[List[Scene], List[Scene]]:
    """Two quiet surroundings, one per presentation: everything but the varied stream comes
    from them (a moment of the first being, early; one of another, later)."""
    a = bench.lived[0][2]
    b = bench.lived[min(1, bench.count - 1)][min(9, bench.ticks - 1)]
    return a, b


def _views(bench: Bench, count: int) -> torch.Tensor:
    """``count`` different windows of view from the lived day, ``[count, T, 3, S, S]``."""
    if not bench.sees:
        raise Missing("this brain was made without sight")
    chosen, seen = [], set()
    for scene in bench.scenes(count * 4):
        key = float(scene.video.sum())
        if key in seen:
            continue
        seen.add(key)
        chosen.append(scene.video)
        if len(chosen) == count:
            break
    if len(chosen) < 4:
        raise Missing("fewer than 4 different views in the lived day")
    return torch.stack(chosen)


def _noisy(video: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (video + sigma * torch.randn(video.shape, generator=generator)).clamp(0.0, 1.0)


def _identify_stream(bench: Bench, name: str, a_inputs, b_inputs) -> np.ndarray:
    """Both presentations through the brain; the identification credits of its workspace."""
    def run():
        a = bench.think(a_inputs)["workspace"]
        b = bench.think(b_inputs)["workspace"]
        return identification(a, b)
    return bench.cached(name, run)


def _see(bench: Bench, sigma: float, name: str) -> Dict[str, Any]:
    views = _views(bench, bench.items)
    n = views.shape[0]
    first, second = _two_sets(bench)
    a = bench.inputs([first] * n, texts=[""] * n, video=_noisy(views, sigma, 1) if sigma > 0.05 else views)
    b = bench.inputs([second] * n, texts=[""] * n, video=_noisy(views, max(sigma, 0.04), 2))
    credits = _identify_stream(bench, name, a, b)
    return _score(credits, 1.0 / n, note=f"{n} views; the second presentation with pixel noise "
                                         f"{max(sigma, 0.04):g}, in other surroundings")


def probe_see(bench: Bench) -> Dict[str, Any]:
    """Which view it is seeing: the same window of view shown twice, the second with pixel noise
    and in other surroundings; is the first matched to its twin by its workspace?"""
    return _see(bench, 0.0, "see")


def probe_gain(bench: Bench) -> Dict[str, Any]:
    """Seeing through noise: ``see`` with heavy pixel noise on both presentations."""
    return _see(bench, 0.25, "gain")


def voices(cfg, count: int, utterance: int, seed: int = 0) -> torch.Tensor:
    """``[count, samples]``: ``count`` synthetic voices (a pitch and a vocal tract's two formants
    each) saying ``utterance`` (its rhythm of syllables: which one changes, the voice not)."""
    rate, samples = int(cfg.sample_rate), int(cfg.audio_samples)
    t = torch.arange(samples, dtype=torch.float64) / rate
    rng = np.random.default_rng(seed + 31 * utterance)
    syllables = rng.uniform(0.12, 0.3, size=12)
    gaps = rng.uniform(0.04, 0.15, size=12)
    envelope = torch.zeros(samples, dtype=torch.float64)
    start = 0.05
    for length, gap in zip(syllables, gaps):
        on = (t >= start) & (t < start + length)
        envelope[on] = torch.sin(np.pi * (t[on] - start) / length)
        start += length + gap
    out = []
    for v in range(count):
        f0 = 95.0 + v * 220.0 / max(count - 1, 1)
        formants = (500.0 + 90.0 * ((v * 3) % count), 1400.0 + 160.0 * ((v * 5) % count))
        wave = torch.zeros(samples, dtype=torch.float64)
        for h in range(1, 25):
            freq = f0 * h
            if freq > rate / 2:
                break
            weight = sum(np.exp(-((freq - f) / 180.0) ** 2) for f in formants) + 0.05 / h
            wave += weight * torch.sin(2 * np.pi * freq * t + h)
        wave = wave / wave.abs().max().clamp_min(1e-9)
        out.append((0.3 * wave * envelope).float())
    return torch.stack(out)


def probe_hear(bench: Bench) -> Dict[str, Any]:
    """Who is speaking: eight synthetic voices, each heard saying two different things; is one
    utterance matched to the same voice's other by its workspace?"""
    if not bench.hears:
        raise Missing("this brain was made without hearing")
    n = 8
    first, second = _two_sets(bench)
    a = bench.inputs([first] * n, texts=[""] * n, audio=voices(bench.cfg, n, 0))
    b = bench.inputs([second] * n, texts=[""] * n, audio=voices(bench.cfg, n, 1))
    credits = _identify_stream(bench, "hear", a, b)
    return _score(credits, 1.0 / n, note=f"{n} voices, each saying two things in two surroundings")


def _passages(bench: Bench) -> Dict[str, Any]:
    """The passages read in both surroundings, with Broca speaking them: the workspaces, each
    item's accuracy, its confidence, and the best constant answer's accuracy."""
    def run():
        first, second = _two_sets(bench)
        n = len(PASSAGES)
        tokens = torch.stack([bench.tokenizer.encode(p) for p in PASSAGES]).to(bench.device)
        pad = int(getattr(bench.tokenizer, "pad_id", 0))
        length = int(tokens.ne(pad).sum(1).max()) + 1
        target = tokens[:, :length]
        outs = []
        for scene in (first, second):
            inputs = bench.inputs([scene] * n, texts=list(PASSAGES))
            outs.append(bench.think(inputs, text_target=target))
        valid = target.ne(pad)
        accuracy, confidence, words = [], [], []
        for out in outs:
            logits = out["language_logits"][:, :length].float()
            words.append(logits.argmax(-1).masked_fill(~valid, -1))
            right = (logits.argmax(-1).eq(target) & valid).sum(1).float() / valid.sum(1).clamp_min(1)
            accuracy.append(right)
            confidence.append(out.get("confidence", torch.full((n,), 0.5)).float().reshape(-1))
        majority = torch.mode(target, dim=0).values
        best = ((target.eq(majority.unsqueeze(0)) & valid).sum(1).float() / valid.sum(1).clamp_min(1))
        return {"workspaces": [o["workspace"] for o in outs], "accuracy": torch.cat(accuracy),
                "confidence": torch.cat(confidence), "constant": float(best.mean()), "n": n,
                "words": torch.cat(words), "policy": torch.cat([o["action_logits"].float() for o in outs])}
    return bench.cached("passages", run)


def probe_read(bench: Bench) -> Dict[str, Any]:
    """Which passage it read: twelve passages, each read in two surroundings; is one reading
    matched to the other by its workspace? (Speech is not asked: a reading probe through
    speech cannot tell reading from speaking.)"""
    bench.need_body()
    found = _passages(bench)
    credits = identification(*found["workspaces"])
    return _score(credits, 1.0 / found["n"], note=f"{found['n']} passages in two surroundings")


def probe_speak(bench: Bench) -> Dict[str, Any]:
    """Saying what it read: the share of each passage's tokens Broca's area would produce next
    (teacher-forced, attending the workspace that read it)."""
    bench.need_body()
    found = _passages(bench)
    return _score(found["accuracy"], found["constant"], unit="token accuracy",
                  note="chance: the best constant answer (each position's commonest token)")


def probe_monitor(bench: Bench) -> Dict[str, Any]:
    """Confidence following its own accuracy: as it reads each passage (some it met in its life,
    some it never did), how many of the passage's next words it predicts, and the anterior
    cingulate's confidence in that reading from the evidence of its own predictions (how peaked
    they were) and of the errors it made (``LifespanTrainer._reading_confidence`` is how it learns
    it); the concordance of the
    one with the other over the passages. (Speaking a passage back through the workspace, its
    accuracy did not vary with what it knew: every passage at the best constant answer's level.)"""
    from ..selfhood.metacognition import prediction_evidence, reading_errors

    bench.need_body()
    brain = bench.brain
    meta = getattr(getattr(brain, "anterior_cingulate", None), "metacognition", None)
    if meta is None:
        raise Missing("this brain has no anterior cingulate to be confident with")

    def run():
        tokens = torch.stack([bench.tokenizer.encode(p) for p in PASSAGES + MORE_PASSAGES]).to(bench.device)
        pad = int(getattr(bench.tokenizer, "pad_id", 0))
        broca = brain.language_production
        with torch.no_grad():
            logits = broca.head(broca.language_hidden(tokens)[:, :-1]).float()
        target = tokens[:, 1:]
        real = target.ne(pad)
        accuracy = (logits.argmax(-1).eq(target) & real).sum(1).float() / real.sum(1).clamp_min(1)
        evidence = torch.cat([prediction_evidence(logits[row:row + 1, : max(int(real[row].sum()), 1)])
                              for row in range(logits.shape[0])])
        errors = reading_errors(logits, target, real)
        dtype = next(meta.parameters()).dtype
        width = meta.head[0].in_features - evidence.shape[-1] - meta.extra_evidence
        memory = torch.zeros(tokens.shape[0], width, device=bench.device, dtype=dtype)
        with torch.no_grad():
            confidence = meta(memory, evidence=evidence.to(dtype), extra=errors.to(dtype))["confidence"].float()
        return {"confidence": confidence.cpu(), "accuracy": accuracy.cpu()}
    found = bench.cached("monitor", run)
    return _score(found["confidence"], 0.5, statistic="concordance", labels=found["accuracy"],
                  note=f"{len(PASSAGES) + len(MORE_PASSAGES)} passages read; pairs ordered by confidence as by "
                       f"accuracy (ties half)")


def probe_feel(bench: Bench) -> Dict[str, Any]:
    """Its own state reaching what it reports from: sixteen states of its body and its self-loop
    (energy, rest, warmth, pain, health; valence, arousal, confidence, sleep pressure), each felt
    twice in different surroundings; is one matched to the other by its workspace?"""
    from ..selfhood import InteroceptiveState

    bench.need_body()
    n = bench.items
    rng = np.random.default_rng(bench.seed + 5)
    states, bodies = [], []
    for _ in range(n):
        energy, rest, warmth, pain, health = rng.uniform(0, 1, 5)
        state = InteroceptiveState(valence=float(rng.uniform(-1, 1)), arousal=float(rng.uniform(0, 1)),
                                   confidence=float(rng.uniform(0, 1)), sleep_pressure=float(rng.uniform(0, 1)),
                                   energy=float(energy), rest=float(rest), warmth=float(warmth),
                                   pain=float(pain), health=float(health))
        states.append(state.to_tensor(1, bench.device, bench.dtype))
        bodies.append(torch.tensor([[energy, rest, warmth, pain, health]], dtype=torch.float32))
    states, bodies = torch.cat(states), torch.cat(bodies)
    first, second = _two_sets(bench)
    a = bench.inputs([first] * n, texts=["hello"] * n, interoception=states, body=bodies)
    b = bench.inputs([second] * n, texts=["what is this"] * n, interoception=states, body=bodies)
    credits = _identify_stream(bench, "feel", a, b)
    return _score(credits, 1.0 / n, note=f"{n} states of itself, each felt in two surroundings")


def probe_choose(bench: Bench) -> Dict[str, Any]:
    """Its choice following the situation: twelve lived moments, each again with pixel noise and
    the things' positions jittered; is one matched to the other by the basal ganglia's policy
    and value?"""
    bench.need_body()
    scenes = bench.scenes(bench.items, offset=2)
    n = len(scenes)

    def run():
        a = bench.think(bench.inputs(scenes))
        video = None if not bench.sees else _noisy(torch.stack([s.video for s in scenes]), 0.04, 3)
        jittered = bench.inputs(scenes, video=video)
        generator = torch.Generator().manual_seed(bench.seed + 11)
        features = jittered["world"]["features"]
        jittered["world"] = dict(jittered["world"], features=features + 0.02 * torch.randn(
            features.shape, generator=generator).to(features.device, features.dtype))
        b = bench.think(jittered)

        def policy(out):
            return torch.cat([out["action_logits"].float().log_softmax(-1),
                              out["value"].float().reshape(n, -1)], dim=-1)
        return identification(policy(a), policy(b))
    credits = bench.cached("choose", run)
    return _score(credits, 1.0 / n, note="the policy's log-probabilities and its value; the basal "
                                         "ganglia's training reward is one number per step, so "
                                         "whether its values are right cannot be checked here")


def _with_apple(observation, bearing: float, distance: float):
    from world.api import Seen

    apple = Seen(id="apple-probe", kind="apple", bearing=bearing, elevation=-0.3, distance=distance,
                 size=0.08, color=(0.8, 0.1, 0.1))
    return replace(observation, seen=[apple] + [s for s in observation.seen if s.kind != "apple"])


def probe_drive(bench: Bench) -> Dict[str, Any]:
    """Hunger steering its aim: the same scene with an apple in view, hungry and fed; how much
    more of its aim goes to the apple when it is hungry (given that it aims at something:
    "nothing" left out, as in ``act``)."""
    bench.need_body()
    scenes = bench.scenes(bench.items, offset=4)
    rng = np.random.default_rng(bench.seed + 7)
    hungry, fed = [], []
    for scene in scenes:
        seen = _with_apple(scene.observation, float(rng.uniform(-0.3, 0.3)), float(rng.uniform(0.8, 2.0)))
        hungry.append(bench.perceived(scene, replace(seen, body=replace(seen.body, energy=0.1))))
        fed.append(bench.perceived(scene, replace(seen, body=replace(seen.body, energy=1.0))))

    def aim_at_food(group):
        out = bench.think(bench.inputs(group))
        logits = bench.brain.motor_cortex(out)["target_logits"].float()
        logits[:, 0] = -1e4                       # which thing, given that it aims at one
        p = logits.softmax(-1)
        food = torch.zeros_like(p)
        for row, scene in enumerate(group):
            for index, token in enumerate(scene.moment.tokens[: p.shape[1] - 2]):
                if token.kind in ("apple", "bread"):
                    food[row, 2 + index] = 1.0
        return (p * food).sum(-1)
    values = bench.cached("drive", lambda: aim_at_food(hungry) - aim_at_food(fed))
    return _score(values, 0.0, unit="probability",
                  note="P(aim at food | hungry) - P(aim at food | fed), among the things it could aim at")


def probe_act(bench: Bench) -> Dict[str, Any]:
    """Acting on the intended thing: over the lived day, wherever the caregiver aimed at something
    (itself or a thing), the probability its motor cortex gives that target among everything it
    could aim at ("nothing" left out: which thing, not whether), against one in as many."""
    record = bench.replay()
    values, chance = [], []
    for tick in range(bench.ticks):
        logits, valid = record["target_logits"][tick], record["valid"][tick]
        for b in range(bench.count):
            option = bench.lived[b][tick].option
            if option < 1 or option >= logits.shape[1] or not bool(valid[b, option]):
                continue
            # Which thing (or itself), given that it aims at something: "nothing" left out.
            allowed = valid[b].clone().to(logits.device)
            allowed[0] = False
            row = logits[b].masked_fill(~allowed, -1e4).softmax(-1)
            values.append(float(row[option]))
            chance.append(1.0 / float(allowed.sum()))
    if len(values) < 8:
        raise Missing(f"only {len(values)} moments where the caregiver aimed at something")
    return _score(values, float(np.mean(chance)), unit="probability",
                  note="chance: one target in as many as it could aim at, itself included")


def probe_heading(bench: Bench) -> Dict[str, Any]:
    """Which way it faces, kept by its inner compass (``regions/compass.py``): over the lived day, each
    being's heading as its compass believes it, from where it faced on its first tick, against the truth
    from the same tick (its world's own heading, never an input to it); each item the cosine of the
    error. Chance: a heading that never moves (a constant, as a silenced compass gives), the cosine of
    how far it truly turned."""
    record = bench.replay()
    found = record.get("compass_heading")
    if not found:
        raise Missing("this brain has no inner compass")
    values, chance = [], []
    for b in range(bench.count):
        start = bench.lived[b][0].observation.body.heading
        first = float(torch.atan2(found[0][b, 1], found[0][b, 0]))
        for tick in range(1, min(bench.ticks, len(found))):
            true = bench.lived[b][tick].observation.body.heading - start
            believed = float(torch.atan2(found[tick][b, 1], found[tick][b, 0])) - first
            values.append(math.cos(believed - true))
            chance.append(math.cos(true))
    return _score(values, float(np.mean(chance)), unit="cosine",
                  note="chance: a heading that never moves, against how far it truly turned")


def probe_predict(bench: Bench) -> Dict[str, Any]:
    """The next moment: the cerebellum's prediction of the next moment against what came, as R²
    against the mean (what a prediction that never changes gets). What came is the moment as the
    world model is trained to predict it (``continuity.perceived_target``: perception and the
    scene through its EMA copy, no memory or self tokens), as the life grades its surprise; the
    online workspace only where that cannot be had (borrowed senses). Every moment after the first
    of every being of every day (``Bench.days``: the bench's own and more of its kind; the
    eighth round), the mean over all of them. Its old reading (``readings["v1"]``): the bench's own
    day alone, with its own mean."""
    days = bench.days_out()["predict"]
    predicted = torch.cat([p for p, _ in days])
    actual = torch.cat([a for _, a in days])
    out = _score(_explained(predicted, actual), 0.0, unit="R²",
                 note=f"per moment: the error the mean would make, less its own; {len(days)} days of "
                      f"{bench.count} beings, {predicted.shape[0]} moments")
    out["readings"] = {"v1": _score(_explained(*_next_moments(bench.replay())), 0.0, unit="R²",
                                    note="as before the eighth round: the bench's own day")}
    return out


def probe_empathy(bench: Bench) -> Dict[str, Any]:
    """How she feels: its reading of the person's valence against her mood, as R² against the
    mean mood."""
    record = bench.replay()
    if not record["other_valence"]:
        raise Missing("this brain reads no one's feelings (no social cortex)")
    estimate = torch.cat(record["other_valence"]).reshape(-1)
    truth = torch.cat(record["mood"]).reshape(-1)
    mask = torch.cat(record["mood_mask"]).reshape(-1) > 0
    if int(mask.sum()) < 8:
        raise Missing(f"the person was perceived on only {int(mask.sum())} moments")
    e, t = estimate[mask].double(), truth[mask].double()
    base = ((t - t.mean()) ** 2)
    values = (base - (e - t) ** 2) / base.mean().clamp_min(1e-12)
    return _score(values, 0.0, unit="R²", note=f"{int(mask.sum())} moments with the person perceived")


def probe_agency(bench: Bench) -> Dict[str, Any]:
    """Its own action from an external one: on each lived moment where something moved, the
    agency it feels with its own efference copy against with another being's copy (what moved
    the same, its command not)."""
    record = bench.replay()
    own = torch.cat(record["agency"][:-1])
    other = torch.cat(record["agency_other"][:-1])
    moved = torch.cat(record["moved"][:-1]).bool()
    if int(moved.sum()) < 8:
        raise Missing("too few moments where anything moved")
    return _score(ordered(own[moved].tolist(), other[moved].tolist()), 0.5,
                  note="per moment: 1 when its own copy gives more felt agency, 0.5 a tie")


def probe_recall(bench: Bench) -> Dict[str, Any]:
    """An episode it lived: each episode of the day cued by its first moment again, without the
    words, from a fresh memory; which stored episode does the recalled memory resemble most?"""
    record = bench.replay()
    episodes = record["episodes"]
    if len(episodes) < 2:
        raise Missing("fewer than two episodes lived")
    store = torch.cat(episodes).to(bench.device, bench.dtype)        # [E*K, D], episode-major
    k = max(int(bench.cfg.workspace_memory_tokens), 1)
    hippocampus = bench.brain.hippocampus

    def run():
        cues = []
        for e in range(len(episodes)):
            for b in range(bench.count):
                cues.append(bench.lived[b][e * bench.episode])
        out = bench.think(bench.inputs(cues, texts=[""] * len(cues)))
        recalled = hippocampus.recall(hippocampus.memory_to_latent(out["memory"]), store, k)[:, 0]
        take = min(k, store.shape[0])
        forms = hippocampus.retrieval_norm(hippocampus.retrieval_project(store * take))
        return identification_against(recalled, forms)
    credits = bench.cached("recall", run)
    return _score(credits, 1.0 / store.shape[0], note=f"{store.shape[0]} episodes in the store")


def identification_against(found: torch.Tensor, options: torch.Tensor) -> np.ndarray:
    """Row ``i`` of ``found`` credited for being nearest (cosine) to row ``i`` of ``options``:
    1 alone, ``1/k`` tied with ``k-1`` others, 0 otherwise; a zero row ties with all."""
    f = F.normalize(found.detach().double(), dim=-1)
    o = F.normalize(options.detach().double(), dim=-1)
    sim = f @ o.T
    out = []
    for i in range(sim.shape[0]):
        row = sim[i]
        ties = (row >= row.max() - 1e-9).double()
        out.append(float(ties[i] / ties.sum()))
    return np.asarray(out)


def probe_continuity(bench: Bench) -> Dict[str, Any]:
    """Which life it is living: each being's narrative state half way through the day matched to
    its state at the end (the same life, carried on), among the beings'."""
    if bench.narrative is None:
        raise Missing("no narrative cortex beside this brain")
    record = bench.replay()
    states = record["narrative"]
    if len(states) < 4:
        raise Missing("fewer than four episodes for a narrative to carry")
    middle, end = states[len(states) // 2 - 1], states[-1]
    return _score(identification(middle, end), 1.0 / bench.count,
                  note=f"{bench.count} lives, {len(states)} episodes each")


def probe_salience(bench: Bench) -> Dict[str, Any]:
    """A moment that matters tagged as mattering: each scene calm, and again with the person in
    view crying and crying out (half the items) or with its own body hurt by a bump (the other
    half); is its salience higher in the charged twin?"""
    from world.api import Heard, Seen

    bench.need_body()
    scenes = bench.scenes(bench.items, offset=6)
    calm, charged = [], []
    for index, scene in enumerate(scenes):
        obs = scene.observation
        person = next((s for s in obs.seen if s.kind == "person"), None)
        if person is None:
            person = Seen(id="Ada", kind="person", name="Ada", bearing=0.2, distance=2.0, size=1.65)
        others = [s for s in obs.seen if s is not person]
        quiet = replace(person, state={**(person.state or {}), "expression": "neutral"})
        calm.append(bench.perceived(scene, replace(obs, seen=[quiet] + others, heard=[], events=[],
                                                   body=replace(obs.body, pain=0.0))))
        if index % 2 == 0:
            upset = replace(person, state={**(person.state or {}), "expression": "crying"})
            loud = Heard(speaker="Ada", text="ow! stop it!", bearing=person.bearing,
                         distance=person.distance, loudness=1.5)
            charged.append(bench.perceived(scene, replace(obs, seen=[upset] + others, heard=[loud],
                                                          events=[], body=replace(obs.body, pain=0.0))))
        else:
            charged.append(bench.perceived(scene, replace(obs, seen=[quiet] + others, heard=[],
                                                          events=["bumped wall"],
                                                          body=replace(obs.body, pain=0.8))))

    def run():
        a = bench.think(bench.inputs(charged))["salience"].float().reshape(-1)
        b = bench.think(bench.inputs(calm))["salience"].float().reshape(-1)
        return ordered(a.tolist(), b.tolist())
    return _score(bench.cached("salience", run), 0.5,
                  note="half the items a person in distress, half a bump that hurts")


def _response(out) -> torch.Tensor:
    """What a moment does to its self-loop, per row: valence, arousal, salience, confidence,
    control."""
    n = out["workspace"].shape[0]
    parts = [out.get(k) for k in ("valence", "arousal", "salience", "confidence", "control")]
    return torch.stack([p.float().reshape(-1) if p is not None else torch.zeros(n) for p in parts], dim=-1)


def probe_selfref(bench: Bench) -> Dict[str, Any]:
    """Statements about itself from statements about others: "you are tired" against "Ada is
    tired", each beside "the cup is tired"; does the one about itself move its self-loop more?"""
    bench.need_body()
    first, _ = _two_sets(bench)
    n = len(PREDICATES)

    def run():
        groups = {}
        for who, template in (("self", "you are {}"), ("other", "Ada is {}"), ("thing", "the cup is {}")):
            texts = [template.format(p) for p in PREDICATES]
            groups[who] = _response(bench.think(bench.inputs([first] * n, texts=texts)))
        self_move = (groups["self"] - groups["thing"]).norm(dim=-1)
        other_move = (groups["other"] - groups["thing"]).norm(dim=-1)
        return ordered(self_move.tolist(), other_move.tolist())
    return _score(bench.cached("selfref", run), 0.5,
                  note=f"{n} predicates; the self-loop's valence, arousal, salience, confidence, control")


def probe_selfother(bench: Bench) -> Dict[str, Any]:
    """Its own words from another's: ten things heard said by itself and by the person, the same
    words; are its readings told apart (nearest centroid of the others, left one out)?"""
    from world.api import Heard

    bench.need_body()
    first, _ = _two_sets(bench)
    scenes, labels = [], []
    for words in UTTERANCES:
        for own in (True, False):
            heard = Heard(speaker=first.observation.agent if own else "Ada", text=words, own=own,
                          distance=0.0 if own else 1.5, bearing=0.0 if own else 0.4)
            scenes.append(bench.perceived(first, replace(first.observation, heard=[heard])))
            labels.append(int(own))

    def run():
        return centroid_loo(bench.think(bench.inputs(scenes))["workspace"], labels)
    return _score(bench.cached("selfother", run), 0.5, note=f"{len(UTTERANCES)} utterances, each "
                                                            "said by itself and by the person")


def _felt_states(bench: Bench, seed_offset: int = 5):
    """``(states, bodies)``: ``bench.items`` states of its body and its self-loop drawn at random
    (energy, rest, warmth, pain, health; valence, arousal, confidence, sleep pressure), as the
    felt state ``[n, channels]`` and the body's five channels ``[n, 5]``."""
    from ..selfhood import InteroceptiveState

    rng = np.random.default_rng(bench.seed + seed_offset)
    states, bodies = [], []
    for _ in range(bench.items):
        energy, rest, warmth, pain, health = rng.uniform(0, 1, 5)
        state = InteroceptiveState(valence=float(rng.uniform(-1, 1)), arousal=float(rng.uniform(0, 1)),
                                   confidence=float(rng.uniform(0, 1)), sleep_pressure=float(rng.uniform(0, 1)),
                                   energy=float(energy), rest=float(rest), warmth=float(warmth),
                                   pain=float(pain), health=float(health))
        states.append(state.to_tensor(1, bench.device, bench.dtype))
        bodies.append(torch.tensor([[energy, rest, warmth, pain, health]], dtype=torch.float32))
    return torch.cat(states), torch.cat(bodies)


def probe_selfreport(bench: Bench) -> Dict[str, Any]:
    """Saying truly how it is: sixteen states of its body and its self-loop, each felt in a quiet
    moment; for hunger, tiredness, being unsure and being glad, is it readier to say it is so
    (``brain/selfhood/report.py``: how much likelier Broca's area, from the default mode's write
    into speech alone, finds the statement that it is than the one that it is not) in the states
    where it is than in those where it is not? The concordance of that readiness (standardized
    within each attribute, so no attribute's own leaning counts) with whether it is so, over the
    sixteen states' four answers: a report that does not follow the state — one answer for every
    state, right as often as that answer happens to be true — scores exactly chance. Unsure is
    below how sure it usually is (its self-loop's running median of its felt confidence; 0.5 when
    it has none), as in training (docs/lesions.md, round six)."""
    from ..selfhood.report import ATTRIBUTES, CHANNEL, preference, truths

    bench.need_body()
    states, bodies = _felt_states(bench, seed_offset=13)
    first, _ = _two_sets(bench)
    n = states.shape[0]

    def run():
        out = bench.think(bench.inputs([first] * n, texts=[""] * n, interoception=states, body=bodies))
        if out.get("self_report") is None:
            raise Missing("this brain has no default mode to speak of itself from")
        prefer = preference(bench.brain.language_production, out["self_report"], bench.tokenizer).float().cpu()
        truth = truths(states.float().cpu(), usual=bench.usual_confidence)
        readiness, so = [], []
        for attribute in CHANNEL:
            column = ATTRIBUTES.index(attribute)
            said = prefer[:, column].double().numpy()
            spread = said.std()
            readiness.append((said - said.mean()) / spread if spread > 1e-6 else np.zeros_like(said))
            so.append(truth[:, column].double().numpy())
        return {"values": np.concatenate(readiness), "labels": np.concatenate(so)}
    found = bench.cached("selfreport", run)
    return _score(found["values"], 0.5, statistic="concordance", labels=found["labels"],
                  note=f"{n} states x {len(CHANNEL)} attributes (hungry, tired, unsure, glad)")


def _felt_with_body(felt: torch.Tensor, body: Optional[torch.Tensor]) -> torch.Tensor:
    """A felt state ``[B, channels]`` with its body's channels as the world gave them."""
    from ..embodiment.senses import INTEROCEPTION
    from ..selfhood.interoception import CHANNEL_INDEX, widen

    out = widen(felt.detach().float()).clone()
    if body is not None:
        for column, name in enumerate(INTEROCEPTION):
            out[:, CHANNEL_INDEX[name]] = body[:, column].to(out.device, out.dtype)
    return out


def probe_selfmodel(bench: Bench) -> Dict[str, Any]:
    """Its model of itself, over minutes: at each tick of the lived day, where the default mode's
    foresight takes each being's felt state ``DefaultMode.FORESIGHT`` ticks on (its felt state now
    and the change it is on course for, ``self_foresight``) matched to the felt state each then had (its body's channels as the world gave them), among
    the beings' (identification, each set centred on its own mean: a self-model that says the same
    for everyone, or is off by the same for everyone, is matched by chance). Beside it, in the
    note, what an onlooker who takes each being to stay as it is now would score: foresight
    better than that is knowledge of itself it has and they do not. A brain without foresight is
    scored on its next-moment prediction instead."""
    from ..regions.default_mode import DefaultMode

    record = bench.replay()
    horizon = DefaultMode.FORESIGHT
    if record["foresight"] and bench.ticks > horizon:
        from world.api import VERBS

        now = [_felt_with_body(f, b) for f, b in zip(record["felt"], record["body"])]
        mode = bench.brain.default_mode

        def doing(tick: int) -> torch.Tensor:
            """The verb each being's body carried out at ``tick`` (its efference copy)."""
            return torch.tensor([VERBS.index(scene.action.verb) if scene.action is not None
                                 and scene.action.verb in VERBS else 0
                                 for scene in (bench.lived[b][tick] for b in range(bench.count))])
        with torch.no_grad():
            foreseen = [mode.acted(record["foresight"][t], doing(t)) for t in range(bench.ticks - horizon)]
        credits = [identification(now[t] + foreseen[t].to(now[t].device), now[t + horizon])
                   for t in range(bench.ticks - horizon)]
        onlooker = float(np.concatenate([identification(now[t], now[t + horizon])
                                         for t in range(bench.ticks - horizon)]).mean())
        return _score(np.concatenate(credits), 1.0 / bench.count,
                      note=f"{bench.count} beings, {horizon} ticks ahead from each of {bench.ticks - horizon} "
                           f"ticks; an onlooker taking each to stay as it is: {onlooker:.2f}")
    if not record["self_prediction"]:
        raise Missing("this brain has no default mode's self-model")
    credits = [identification(p, a) for p, a in zip(record["self_prediction"], record["felt_next"])]
    return _score(np.concatenate(credits), 1.0 / bench.count,
                  note=f"{bench.count} beings at each of {bench.ticks} ticks")


def probe_surprise(bench: Bench) -> Dict[str, Any]:
    """Arousal at the unexpected, and noradrenaline after it: at moments of each life
    (``Bench.surprise_ticks``) on every day (``Bench.days``), the next moment as it came against
    another room's moment in its place, matched to it in what the surprise rides on besides the
    room (``matched_pairs``: whether words are heard and the person is in view; docs/lesions.md,
    the eighth round), memory, felt state and prediction the same: is its arousal higher for the
    one it could not have predicted? And the moment after each, the same moment both times, begun
    from the felt state each left: is its noradrenaline higher after the unexpected one (the locus
    coeruleus fires after a surprise, not before it)? Per pair, 1 when higher, 0.5 a tie. Its old
    reading (``readings["v1"]``): two moments of the bench's own day, unmatched."""
    days = bench.days_out()
    values = [v for day in days["surprise"] for v in day]
    if not values:
        raise Missing(f"no moment of a day of {bench.ticks} ticks to ask about (ticks {bench.surprise_ticks})")
    out = _score(values, 0.5, note=f"{days['pairs']} pairs on {len(days['surprise'])} days of {bench.count} beings, "
                                   f"each with the moment after; {days['unmatched']} moments with no match left out")
    out["readings"] = {"v1": _score(bench.cached("surprise", lambda: _surprise_unmatched(bench)), 0.5,
                                    note="as before the eighth round: per being, two moments of its day")}
    return out


def _surprise_unmatched(bench: Bench) -> np.ndarray:
    """``surprise`` as it was before the eighth round: at two moments of each being's day on the
    bench's own day, the other room's moment from the being three along, five ticks later."""
    record = bench.replay()
    count = bench.count
    rows = (bench.ticks // 3, 2 * bench.ticks // 3)
    values = []
    for tick in rows:
        nxt = tick + 1
        if nxt >= bench.ticks:
            continue
        expected = [bench.lived[b][nxt] for b in range(count)]
        other = [bench.lived[(b + 3) % count][min(nxt + 5, bench.ticks - 1)] for b in range(count)]
        carried = dict(memory=record["memory"][nxt], episodic_store=record["store_in"][nxt],
                       narrative_state=record["state_in"][nxt],
                       previous_prediction=record["prediction_in"][nxt],
                       previous=record["previous_in"][nxt])
        felt = record["felt"][nxt]
        surprised = bench.think(dict(bench.inputs(other), interoception=felt), **carried)
        usual = bench.think(dict(bench.inputs(expected), interoception=felt), **carried)
        values.extend(ordered(surprised["arousal"].float().reshape(-1).tolist(),
                              usual["arousal"].float().reshape(-1).tolist()))
        after = nxt + 1
        if after < bench.ticks:
            following = bench.inputs([bench.lived[b][after] for b in range(count)])
            levels = []
            for out in (surprised, usual):
                then = bench.think(dict(following, interoception=out["interoception_next"]),
                                   memory=out["memory"], previous=out.get("sources"))
                level = then.get("noradrenaline")
                levels.append(None if level is None else level.float().reshape(-1).tolist())
            if levels[0] is not None and levels[1] is not None:
                values.extend(ordered(levels[0], levels[1]))
    return np.asarray(values)


#: The striatum's learning rate in ``probe_learning`` (plain gradient steps).
VALUE_RATE = 0.05


class _Indifferent:
    """A curiosity that finds no progress anywhere (``probe_learning``: returns of the body's reward
    alone)."""

    def observe(self, name: str, error: float) -> float:
        """No progress, whatever the error."""
        return 0.0


#: The stretch the learning probes learn from (rebuilt in round six, after both had measured nothing:
#: docs/lesions.md gives the rule, written before it first ran): kitchens, a body in each standing where
#: it joins with an apple ``APPLE_AHEAD`` metres ahead of it, every other one hungry (``HUNGRY``, its
#: energy), lived ``STRETCH_TICKS`` ticks with the caregiver guiding half of them, as in training.
STRETCH_KITCHENS = 8
STRETCH_TICKS = 8
APPLE_AHEAD = 1.8
HUNGRY = 0.25


def _striatum_learning(bench: Bench, rate: float):
    """``(trainer, held, taken, going)`` for the probes of the striatum's value learning (``learning``,
    ``learning_stability``): the stretch (``held``, ``_stretch``), a trainer whose only learning is the
    striatum's, from its own objective, in plain gradient steps of ``rate``, ``taken()``: the
    striatum's values of what each body went for on that stretch and the returns that followed,
    measured without learning, and ``going`` ``[B, L]``: the moments at which the body's own aim is
    a thing, not "nothing" (whose value is a constant zero, never learnt) — the probes' items."""
    import copy

    from ..curriculum import Curriculum
    from ..training import LifespanTrainer

    bench.need_body()
    brain, cfg = bench.brain, bench.cfg
    # The striatum's own synapses learn (corticostriatal plasticity, gated by dopamine: Reynolds,
    # Hyland & Wickens 2001); everything else is held (``Bench.score`` puts back which tensors
    # take gradient), so what changes the values is what the striatum learned, not a fresh
    # optimizer's first steps through the whole brain.
    for name, parameter in brain.named_parameters():
        if not name.startswith("basal_ganglia."):
            parameter.requires_grad_(False)
    trainer = LifespanTrainer(brain, cfg, bench.device, total_steps=100, curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    # Plain gradient steps (``VALUE_RATE``): a fresh Adam's first steps are a learning rate's
    # worth on every weight whatever its gradient, which overshoots values already near what they
    # learn toward; a gradient step moves each as far as its error asks.
    trainer.optimizer = torch.optim.SGD([p for p in brain.parameters() if p.requires_grad], lr=rate)
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda step: 1.0)
    trainer._trainable = [p for p in brain.parameters() if p.requires_grad]
    trainer.objective_scale = {"*": 0.0, "striatum": 1.0}
    # What the stretch was worth is the body's reward alone here: curiosity's progress is the
    # derivative of its errors over the steps, so it would move what the values learn toward
    # from one step to the next on the same stretch.
    trainer._embodied_curiosity = _Indifferent()
    held = _stretch(bench, trainer)
    going = held["world"]["target"] > 0

    def taken() -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The striatum's values of what each body went for on the held stretch, and the returns."""
        optimize = trainer._optimize

        def measure_only(loss):
            trainer.optimizer.zero_grad(set_to_none=True)
            return 0.0
        trainer._optimize = measure_only
        trainer.striatal_taken = None
        try:
            trainer.step("world", copy.copy(held))
        finally:
            trainer._optimize = optimize
        return getattr(trainer, "striatal_taken", None)

    return trainer, held, taken, going


def _stretch(bench: Bench, trainer) -> Dict[str, Any]:
    """The learning probes' stretch: lived once, by the brain as it is the first time either probe
    runs (the study runs the intact brain first), and kept, so every lesion learns from the same
    moments. Round five's was lived again under each lesion, by two fed beings in social rooms and
    two hungry ones in kitchens over three ticks, and no body in it went for anything: the
    striatum's value of nothing is a constant zero, so no value moved (docs/lesions.md)."""
    import math

    from ..embodiment.fake_world import FakeWorld
    from ..embodiment.life import Life

    if bench._stretch is None:
        worlds = [FakeWorld.feeding(seed=510 + i, render=bench.sees) for i in range(STRETCH_KITCHENS)]
        life = Life(trainer, worlds, guidance=0.5)
        for index, being in enumerate(life.beings):
            body = being.world.body_of(being.name)
            being.world.place("apple-1", body.x + APPLE_AHEAD * math.cos(body.heading),
                              body.z + APPLE_AHEAD * math.sin(body.heading))
            if index % 2 == 0:
                being.world.set_body(being.name, energy=HUNGRY)
        bench._stretch = life.rollout(STRETCH_TICKS)
    return bench._stretch


def probe_learning(bench: Bench) -> Dict[str, Any]:
    """How much a few lived steps teach it what things are worth: a stretch of bodies going for things
    (``_stretch``: kitchens, an apple in view, every other body hungry), and the striatum's values of
    what each body went for against the return that followed (``brain/embodiment/objective.py``'s
    ``striatal_error``), before and after ``learning_steps`` (20) steps of learning from that stretch
    (the trainer's own world step at the learning rate without warm-up, with only the striatum's
    objective counted and only the striatum learning: a fresh optimizer's first steps on every
    objective move everything, and what is asked is what the values learn). The items are the moments
    at which the body's own aim is a thing (round six; docs/lesions.md has the rule, written before it
    first ran): the value of nothing is a constant zero, never learnt. The error is taken on the
    values' differences from their mean over the items, so a constant teaching signal, which can
    shift every value alike, cannot lower it: what is learned is which is worth more. Per item, the
    error gone (dopamine: its error is the teaching signal)."""
    import copy

    trainer, held, taken, going = _striatum_learning(bench, VALUE_RATE)
    if not bool(going.any()):
        raise Missing("no body in the stretch went for anything")

    def error(values: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
        values, returns = values[going], returns[going]
        return ((returns - returns.mean()) - (values - values.mean())).pow(2)

    first = taken()
    if first is None:
        raise Missing("this brain's striatum gives no values of what its body goes for")
    for _ in range(bench.learning_steps):
        trainer.step("world", copy.copy(held))
    later = taken()
    # Both against the returns as they were first measured: the step's own returns move a little
    # (curiosity's progress is the being's, and changes as it learns).
    values = (error(*first) - error(later[0], first[1])).reshape(-1).tolist()
    return _score(values, 0.0, unit="squared error",
                  note=f"{bench.learning_steps} lived steps; the striatum's error on its values' differences, "
                  f"at the {len(values)} moments a body went for something")


#: ``learning_stability``'s step and its number of steps (added after round four, post hoc:
#: docs/lesions.md): six times ``VALUE_RATE``, the step at which round four saw the striatum's
#: learning run away with the VTA silenced (-0.29 at 20 steps, -70 at 60) and stay put intact
#: (-0.02), and twice ``learning``'s steps, the values taken at the half and at the end.
STABILITY_RATE = 0.3
STABILITY_STEPS = 40


def probe_learning_stability(bench: Bench) -> Dict[str, Any]:
    """Whether learning from dopamine's error settles (added after round four's result, post hoc;
    docs/lesions.md says why and gives this rule, written before it was first run): the stretch and
    the striatum-only learning of ``learning``, at a step six times larger (``STABILITY_RATE``), for
    ``stability_steps`` (40) steps; the striatum's value of what each body went for at the start, at
    the half and at the end. Per moment a body went for something (``learning``'s items), the share of
    its value's movement made in the first half:
    ``|v_half - v_0| / (|v_half - v_0| + |v_end - v_half|)``, 0.5 where it did not move at all, 0
    where it ran past any number. A teaching signal that is the error closes as the values reach
    what follows, so its learning slows and the share is above 0.5; one that is the same whatever
    happened (a constant: what a silenced VTA gives) moves the values as far in the second half as
    in the first, or farther, and a striatum that does not learn does not move them: 0.5 is chance."""
    import copy

    trainer, held, taken, going = _striatum_learning(bench, STABILITY_RATE)
    if not bool(going.any()):
        raise Missing("no body in the stretch went for anything")
    first = taken()
    if first is None:
        raise Missing("this brain's striatum gives no values of what its body goes for")
    half = bench.stability_steps // 2
    for _ in range(half):
        trainer.step("world", copy.copy(held))
    middle = taken()
    for _ in range(bench.stability_steps - half):
        trainer.step("world", copy.copy(held))
    last = taken()
    early = (middle[0] - first[0])[going].double().abs()
    late = (last[0] - middle[0])[going].double().abs()
    share = torch.full_like(early, 0.5)
    moved = (early + late) > 1e-12
    share[moved] = early[moved] / (early[moved] + late[moved])
    share[~(torch.isfinite(early) & torch.isfinite(late))] = 0.0          # it ran past any number
    return _score(share.tolist(), 0.5, note=f"{bench.stability_steps} lived steps at {STABILITY_RATE}; "
                  "the share of each value's movement made in the first half, "
                  f"at the {len(share)} moments a body went for something")

#: Every probe, in the order the matrix shows them.
PROBES: Tuple[Probe, ...] = (
    Probe("see", "which view it is seeing (object and scene recognition from its eyes)",
          ("visual cortex", "occipital"), probe_see),
    Probe("hear", "who is speaking, from the voice", ("auditory", "temporal lobe"), probe_hear),
    Probe("read", "which passage it read (comprehension reaching the workspace)",
          ("wernicke", "reading"), probe_read),
    Probe("speak", "producing the words it read", ("broca", "speaking"), probe_speak),
    Probe("recall", "recalling an episode it lived from a partial cue", ("hippocampus",), probe_recall),
    Probe("predict", "predicting its next moment", ("cerebellum",), probe_predict),
    Probe("heading", "keeping which way it faces from its own moves and what it sees (head direction)",
          ("entorhinal", "head direction", "compass"), probe_heading),
    Probe("choose", "choosing according to the situation (policy and value)", ("basal ganglia",),
          probe_choose),
    Probe("drive", "hunger steering what it aims at", ("hypothalamus",), probe_drive),
    Probe("act", "acting on the intended thing", ("motor cortex",), probe_act),
    Probe("feel", "its own bodily and felt state, available to report (interoception)",
          ("insula",), probe_feel),
    Probe("salience", "tagging a person in distress or a hurt as mattering", ("amygdala",), probe_salience),
    Probe("monitor", "confidence calibrated to its own accuracy (error monitoring)",
          ("anterior cingulate", "cingulate", "metacognition"), probe_monitor, statistic="concordance"),
    Probe("empathy", "reading how the person feels", ("bonds", "empathy"), probe_empathy),
    Probe("selfother", "telling its own words from another's", ("temporoparietal", "tpj", "theory of mind"),
          probe_selfother),
    Probe("selfref", "statements about itself, told from statements about others",
          ("default mode", "default-mode", "self cortex", "self-model", "self model"), probe_selfref),
    Probe("selfmodel", "predicting its own coming felt state (its model of itself)",
          ("default mode", "default-mode", "self cortex", "self-model", "self model"), probe_selfmodel),
    Probe("selfreport", "saying truly how it is (hungry, tired, unsure, glad), from its self-model",
          ("default mode", "default-mode", "self cortex", "self-model", "self model"), probe_selfreport,
          statistic="concordance"),
    Probe("continuity", "autobiographical continuity: which life it is living",
          ("narrative", "autobiograph", "default mode", "default-mode"), probe_continuity),
    Probe("agency", "its own action told from an external one (efference comparison)",
          ("parietal", "agency"), probe_agency),
    Probe("learning", "learning what things are worth from a few lived steps (value learning)",
          ("dopamine", "ventral tegmental", "substantia nigra"), probe_learning, costly=True),
    Probe("learning_stability", "value learning from its error settling rather than running away "
          "(added after round four, post hoc)",
          ("dopamine", "ventral tegmental", "substantia nigra"), probe_learning_stability, costly=True),
    Probe("surprise", "arousal rising at the unexpected", ("noradrenaline", "norepinephrine",
                                                           "locus coeruleus"), probe_surprise),
    Probe("gain", "seeing through noise (sensory gain under uncertainty)",
          ("acetylcholine", "cholinergic", "basal forebrain"), probe_gain),
)

#: Each probe by name.
BY_NAME: Dict[str, Probe] = {p.name: p for p in PROBES}


def chosen(names: Optional[Sequence[str]] = None) -> List[Probe]:
    """The probes ``names`` names (all of them when None); ``KeyError`` for one that is not."""
    if not names:
        return list(PROBES)
    missing = [n for n in names if n not in BY_NAME]
    if missing:
        raise KeyError(f"no probe {missing}: {', '.join(BY_NAME)}")
    return [BY_NAME[n] for n in names]


