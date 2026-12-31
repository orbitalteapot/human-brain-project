"""InteractionSession: the being, live.

Holds one conversation. Camera frames and microphone audio come in, **text goes out**,
and the hippocampal trace carries across the whole exchange — including across a
restart, because MindState is checkpointed separately from the weights.

The channels are asymmetric on purpose. You may type at it or speak to it, and both
arrive the same way once the words exist: the keyboard hands over bytes directly, while
the microphone goes through the ear, whichever backend is currently driving. It answers
in writing either way, because it has no voice and nothing else to act with.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .. import modalities
from ..config import Config
from ..curiosity import Curiosity
from ..data.tokenizer import tokenizer_for
from ..memory.episodic import familiarity
from ..memory.recollection import on_heard, on_said                       # life memory
from ..memory import EntityStore, EpisodicStore, EventSegmenter, MindState
from ..periphery.ear import _resample, build_ear
from ..regions.compass import place_tag                                   # the inner compass
from .continuity import Continuity, Life                         # continuity


def pad_memory(memory, size: int):
    """A carried memory state narrower than ``size`` (made before its memory grew at night,
    ``brain/growth/dimensions.py``), zero-padded: the new channels a grown memory holds at zero."""
    if memory is None or not torch.is_tensor(memory) or memory.shape[-1] >= int(size):
        return memory
    return torch.nn.functional.pad(memory, (0, int(size) - memory.shape[-1]))


class InteractionSession:
    """One live conversation with one brain."""

    def __init__(
        self,
        model,
        cfg: Config,
        device: torch.device,
        state: Optional[MindState] = None,
        episodic: Optional[EpisodicStore] = None,
        ear_backend: str = "whisper",
        state_path: Optional[Path] = None,
        life: Optional[Life] = None,
    ):
        self.model = model.eval()
        self.cfg = cfg
        self.device = device
        self.state = state or MindState()
        # >>> continuity: each moment assembled as training assembles it, carrying what
        # the life it was trained in left (``life``: ``Life.from_checkpoint``) — the
        # narrative, drives, age, the monitor's scales (brain/interface/continuity.py).
        self.continuity = Continuity(cfg, life)
        self.continuity.begin(self.state, self.model)
        # <<< continuity
        self.self_observation = None
        self.episodic = episodic or EpisodicStore(
            cfg.model_dim, cfg.episodic_capacity, identity_dim=cfg.identity_dim
        )
        # Who and what it knows, accumulated across every encounter: taken back from beside
        # the state (``save`` writes it there), unless it was made for another identity width.
        self.state_path = Path(state_path) if state_path else None
        self.entities = _entities_beside(self.state_path, cfg.identity_dim)
        # >>> life memory: who it knows and everything it lived, kept beside the mind
        # state for good (``brain/memory/recollection.py``). None without a state path.
        self.life = None
        if self.state_path is not None:
            from ..memory.recollection import beside

            self.life = beside(self.state_path)
            self.life.voices.attach(model)      # voiceprint: its hosts' speaker model
            self.life.faces.attach(model)       # faces: its hosts' vision encoder, on a face
        # <<< life memory
        self.tokenizer = tokenizer_for(cfg)
        self.segmenter = EventSegmenter(
            percentile=cfg.event_boundary_percentile, min_windows=cfg.event_min_windows
        )
        if self.state.segmenter:            # the surprise it had learned to expect, if kept
            self.segmenter.load_state(self.state.segmenter)

        # Only the senses it was made with have a device here (``brain/modalities.py``):
        # no microphone and no ear without hearing, no camera without sight.
        self.sees, self.hears = modalities.sees(cfg), modalities.hears(cfg)
        self.ear = (build_ear(ear_backend, model=model, cfg=cfg, device=device)
                    if self.hears else None)
        self.learned_ear = (build_ear("learned", model=model, cfg=cfg, device=device)
                            if self.hears else None)

        self.settings: Dict[str, object] = {
            "ear_backend": ear_backend,
            "reply_max_bytes": 120,
            "sample_replies": True,
        }

        # The most recent frames and audio, so a reply is grounded in what is happening
        # now rather than in whatever arrived at the exact instant you pressed enter.
        # The live self-loop's own measurements, the same ones training feeds it.
        # Without them goal congruence was fixed at zero in every conversation, so
        # nothing that happened while talking could register as going well or badly.
        self.curiosity = Curiosity()
        if self.state.curiosity:            # what it was learning from, if kept
            self.curiosity.load_state(self.state.curiosity)
        self._predicted_next: Optional[torch.Tensor] = None
        self.goal_stream: Optional[str] = None
        self.last_understanding: Optional[float] = None
        # The body schema (read-only), when the Mind has one: each moment perceives how
        # much of the body is usable. Without one the body reads whole, as in training.
        self.body = None
        # >>> embodiment: living in a world (live_in_world.py sets these each tick): the
        # moment's ``world`` tensors for ``Brain.encode``, and its world body's channels
        # (energy, rest, warmth, pain, health) for the self-loop. None: no world.
        self.world = None
        self.world_body: Optional[Dict[str, float]] = None
        # What its last view held, as the world (or a robot's detector) says: its percepts and the
        # view's lens (``world.api.Seen``, ``Observation.camera``), for what each slot is looking at.
        self.percepts: Optional[Tuple[List[object], Dict[str, float]]] = None
        # <<< embodiment

        # Borrowed senses: whether sight and hearing could be used at the last moment,
        # and who to tell when that changes (the owner's code sets ``senses_reporter``
        # to its body schema's ``sense``; with none, it is printed once per change).
        self.senses_reporter = None
        self._sense_state: Dict[str, bool] = {}

        self.frames: Deque[np.ndarray] = deque(maxlen=cfg.video_frames)
        self.audio: Deque[np.ndarray] = deque(maxlen=8)
        self.last_outputs: Optional[Dict[str, torch.Tensor]] = None
        self.last_surprise = 0.0
        # What it does when nobody prompts it (brain/autonomy: live.py --autonomous), or None.
        self.autonomy = None
        # >>> day learning: the cerebellum's predictor and the striatum's critic learning from
        # each moment's errors (brain/day_learning.py); None: nothing in it learns by day. The
        # life attaches one (``live_in_world.py``) and gives it the time its ticks have to spare
        # (``DayLearner.paced``); unpaced, it steps here whenever a step is due.
        self.day = None
        # <<< day learning
        # >>> fast connections: the day's fast traces between its regions (brain/plasticity.py),
        # given to each moment it lives; None: the night's weights alone. The life attaches them.
        self.fast = None
        # <<< fast connections

    # ------------------------------------------------------------------ senses
    def see(self, frame: np.ndarray) -> None:
        """Accept one camera frame, ``[H, W, 3]`` uint8 or float. Made without sight,
        it has no camera: the frame is not taken."""
        if not self.sees:
            return
        if frame.dtype == np.uint8:
            frame = frame.astype(np.float32) / 255.0
        self.frames.append(np.ascontiguousarray(frame.transpose(2, 0, 1), dtype=np.float32))

    def listen(self, chunk: np.ndarray, sample_rate: int) -> None:
        """Accept a microphone chunk (mono float32) recorded at ``sample_rate``. It is kept
        at the brain's own rate (``cfg.sample_rate``), which is how the moment's audio and
        both ears read it: a chunk at another rate is resampled first, or it would be heard
        slowed down or sped up. Made without hearing, it has no microphone: the sound is
        not taken."""
        if not self.hears:
            return
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if int(sample_rate) != self.cfg.sample_rate:
            chunk = _resample(chunk, int(sample_rate), self.cfg.sample_rate)
        self.audio.append(chunk)

    def _video_tensor(self) -> torch.Tensor:
        size, count = self.cfg.image_size, self.cfg.video_frames
        if not self.frames:
            return torch.zeros(1, count, 3, size, size, device=self.device)
        frames = list(self.frames)
        while len(frames) < count:
            frames.insert(0, frames[0])
        return torch.from_numpy(np.stack(frames[-count:])).unsqueeze(0).to(self.device)

    def _audio_tensor(self) -> torch.Tensor:
        samples = self.cfg.audio_samples
        if not self.audio:
            return torch.zeros(1, samples, device=self.device)
        joined = np.concatenate(list(self.audio))[-samples:]
        padded = np.zeros(samples, dtype=np.float32)
        padded[: joined.size] = joined
        return torch.from_numpy(padded).unsqueeze(0).to(self.device)

    def transcribe(self) -> Dict[str, object]:
        """What it heard, from both ears.

        The learned transcript is always computed even when a borrowed ear is driving —
        it is how you watch the real one come along, and comparing them is itself the
        progress readout.
        """
        if self.ear is None:
            return {"text": "", "backend": "none", "learned": "",
                    "absent": "made without hearing"}
        if not self.audio:
            return {"text": "", "backend": "none", "learned": ""}
        waveform = np.concatenate(list(self.audio))
        heard = self.ear.listen(waveform, self.cfg.sample_rate)
        if self.ear.name != "learned":
            heard["learned"] = self.learned_ear.listen(waveform, self.cfg.sample_rate)["text"]
        else:
            heard["learned"] = heard["text"]
        return heard

    # ------------------------------------------------------------------ think
    @torch.no_grad()
    def perceive(self, text: str = "") -> Dict[str, torch.Tensor]:
        """One moment of experience, carrying memory forward."""
        dtype = self.cfg.torch_dtype
        tokens = self.tokenizer.encode(text).unsqueeze(0).to(self.device)
        batch = 1
        video = self._video_tensor().to(dtype) if self.sees else None
        audio = self._audio_tensor().to(dtype) if self.hears else None
        sensors = torch.zeros(batch, self.cfg.sensor_dim, device=self.device, dtype=dtype)
        gate = torch.ones(batch, 1, device=self.device, dtype=dtype)
        # >>> continuity: telemetry, drives and age as training's clock gives them; the
        # narrative token training always carries; its own state, never absent (neutral
        # at a first moment, widened if saved before channels were appended); and the
        # gain affect set on perception a moment ago.
        carried = self.continuity.inputs(self.state, batch, self.device, dtype)
        # <<< continuity
        remembered = self._remembered()                                    # life memory

        def appraise(outputs: Dict[str, torch.Tensor]) -> Dict[str, object]:
            """What the self-loop reads that the conversation measures: the surprise against
            the target, the progress curiosity sees, how familiar it is, its drives, the body."""
            self.state.memory = outputs["memory"]
            self.state.sources = outputs.get("sources")          # connectome
            self.state.steps += 1
            self.last_outputs = outputs
            if self.life is not None:                                      # life memory
                self.life.perceived(self, outputs)
            self._report_senses(outputs)

            # Surprise is how wrong the LAST moment's prediction was about THIS one — what
            # training scores (the prediction made at t against the workspace at t+1). It
            # used to score this moment's prediction of the next against this moment, which
            # is a prediction of the future graded against the present. The first moment of
            # a conversation has nothing predicted, so nothing to be surprised by.
            # >>> continuity: graded in the moment (``Brain.moment``) against the moment as the
            # world model was trained to predict it: perception alone, through its target
            # modules, the scene included in a body; the online workspace, memory and all,
            # only where that cannot be had (borrowed senses).
            error = outputs.get("prediction_error")
            surprise = float(error.detach().float().mean()) if error is not None else 0.0
            # <<< continuity
            self.last_surprise = surprise          # what an autonomous moment feels (brain/autonomy)
            self._predicted_next = outputs["predicted_next"].detach()

            # How much of what it just heard it would have said itself — the same score
            # training records as grounded production (Broca's own attempt at the words,
            # judged in the moment), so competence measured in conversation continues the
            # record from its life rather than starting a second, incomparable one.
            understanding = outputs.get("understanding")
            valid = tokens.ne(self.tokenizer.pad_id)
            self.last_understanding = (float(understanding.float().mean())
                                       if understanding is not None and bool(valid.any()) else None)

            # Progress: on the world it is predicting, and on whatever it has chosen to get
            # better at. Both are rates of error reduction, the quantity training uses.
            progress = self.curiosity.observe("live:world", surprise)
            if self.goal_stream is not None:
                progress += self.curiosity.progress(self.goal_stream)
            # >>> friendship: the people it cares about seeming to feel better or worse is
            # things going well or badly for it (empathy by closeness; zero without a body,
            # or with no one it cares about perceived) — brain/selfhood/empathy.py
            from ..selfhood.empathy import FELT_FOR_OTHERS, felt_for_others

            felt = felt_for_others(outputs, self.world)
            progress += FELT_FOR_OTHERS * (felt - getattr(self, "felt_for_others", 0.0))
            self.felt_for_others = felt
            # <<< friendship
            expected = outputs.get("expected_progress")
            expected = float(expected.detach().float().mean()) if expected is not None else 0.0
            memory = outputs["memory"]
            return dict(
                # continuity: the self feels the last chunk's mean surprise, as training's does
                surprise=torch.full((memory.shape[0],), self.continuity.felt_surprise(self.state, surprise),
                                    device=memory.device),
                learning_progress=progress,
                expected_progress=expected,
                familiarity=familiarity(self.model, outputs["memory_latent"], self.episodic),
                action=outputs["action_logits"].argmax(dim=-1),
                drives=carried["drives"],                            # continuity
                age_fraction=carried["age"],                         # continuity
                boundary=False,
                embodiment=({**(self.body.channels() if self.body is not None else {}),
                             **(self.world_body or {})} or None),             # embodiment
            )

        # The whole moment (``Brain.moment``): every region in its order — the self's
        # regions and cortex, the cerebellum's prediction, the association cortex, Broca's own
        # attempt at the words heard (whenever words are perceived at all, as training reads
        # its own answer at every window its gate is open), the self-loop with what this
        # conversation measures, and the inquiry cortex. The self-loop reads, beside memory,
        # the workspace's summary of this moment, as in training.
        outputs = self.model.moment(
            video=video,
            audio=audio,
            text=tokens,
            sensors=sensors,
            telemetry=carried["telemetry"],                      # continuity
            drives=carried["drives"],                            # continuity
            age_fraction=carried["age_fraction"],                # continuity
            language_gate=gate,
            # A memory carried from before its memory grew (brain/growth/dimensions.py): padded.
            memory=pad_memory(self.state.memory, int(self.model.cfg.memory_dim)),
            episodic_store=self.episodic.active() if len(self.episodic) else None,
            narrative=carried["narrative"],                      # continuity
            # How it was a moment ago, perceived now — exactly as in training. Without
            # this the self channel that training spends its effort on is dormant in
            # every conversation, and the being talks without access to its own state.
            interoception=carried["interoception"],              # continuity
            affect_gain=carried["affect_gain"],                  # continuity
            decode_visual=False,
            mask_audio=False,
            previous=self.state.sources,                         # connectome
            previous_prediction=self._predicted_next,
            target_regions=self.continuity.life.target,                  # continuity
            speak=False,
            own_answer=float(gate.reshape(-1)[0]) > 0.0,
            appraise=appraise,
            **({"world": self.world} if self.world is not None else {}),   # embodiment
            **({"remembered": remembered} if remembered is not None else {}),  # life memory
            **({"fast": self.fast} if self.fast is not None else {}),      # fast connections
        )
        self.self_observation = outputs["observation"]
        self.state.interoception = self.self_observation["tensor"].detach().cpu()
        # >>> day learning: this moment's prediction error and dopamine's error, kept to learn
        # from (brain/day_learning.py); a step when one is due, unless the life paces it
        if self.day is not None:
            self.day.observe(outputs)
            if not self.day.paced:
                self.day.work()
        # <<< day learning
        # >>> continuity: narrative chunk, regulated drives, gain, the monitor's scales
        self.continuity.after(self.state, self.model, outputs, self.self_observation, carried)
        # <<< continuity

        # Affect's memory outlet, as in training: how strongly the moment was felt raises
        # or lowers the chance it closes an episode, and how strongly it is kept.
        from ..selfhood.affect import salience_weight

        felt = float(salience_weight(self.self_observation["salience"]).mean())
        surprise = self.last_surprise
        if self.segmenter.observe(surprise * felt) and text.strip():
            self.episodic.write(
                self.model.hippocampus.summarize(outputs["memory"][0]),
                text=text, salience=surprise * felt, age_years=self.state.age_years, source="live",
                visual=(outputs["identity"][0, -1].mean(dim=0)
                        if "identity" in outputs else None),
                metadata=place_tag(outputs),
            )
        return outputs

    # >>> life memory
    def _remembered(self) -> Optional[torch.Tensor]:
        """The life memory's tokens for this moment, if the brain takes them."""
        if self.life is None:
            return None
        if not hasattr(self, "_takes_remembered"):
            import inspect

            self._takes_remembered = "remembered" in inspect.signature(self.model.encode).parameters
        return self.life.workspace(self) if self._takes_remembered else None
    # <<< life memory

    #: A borrowed sense by its modality, in the words the body schema uses.
    SENSE_WORDS = {"vision": "sight", "hearing": "hearing"}

    def _report_senses(self, outputs: Dict[str, torch.Tensor]) -> None:
        """Tell the being when a borrowed sense goes dark or comes back.

        Its frozen encoder runs on a feature host; with none serving it, this machine
        does not run it in its place — the moment is perceived without that sense
        (blank tokens) and the body schema says the sense is unavailable."""
        if getattr(self.cfg, "senses", "grown") != "pretrained":
            return
        dark = set(outputs.get("unavailable", ()) or ())
        for modality, word in self.SENSE_WORDS.items():
            if modality not in modalities.senses(self.cfg):
                continue                 # absent by design, never "unavailable"
            usable = modality not in dark
            if self._sense_state.get(word) == usable:
                continue
            first = word not in self._sense_state
            self._sense_state[word] = usable
            why = "" if usable else "no machine serves its frozen encoder now"
            if self.senses_reporter is not None:
                self.senses_reporter(word, usable, why)
            elif not (first and usable):
                print(f"[senses] {word} " + ("available again." if usable else f"unavailable: {why}."))

    @torch.no_grad()
    def respond(self, heard: str, speaker: str = "you") -> Dict[str, object]:
        """Take a turn: perceive what was said, then answer — in writing, always."""
        now = time.time()
        if heard.strip():
            self.state.remember_turn(speaker, heard, now, self.state.age_years)
            on_heard(self, speaker, heard)                                 # life memory

        outputs = self.perceive(heard)
        from ..agency import talk

        def speak(talking: bool) -> str:
            reply_ids = self.model.speak(
                outputs.get("production_state", outputs["memory_latent"]),     # connectome
                max_len=int(self.settings["reply_max_bytes"]),
                greedy=not self.settings["sample_replies"],
                temperature=0.7 if talking else 1.0,
                # Attends the live workspace — the objects on camera and the words just
                # heard — rather than only a single summary of them.
                context=outputs["workspace_tokens"],
            )
            return self.tokenizer.decode(reply_ids[0].tolist()).strip()

        reply = talk.answer(self, self.model.language_production, heard, speaker, speak)
        self.state.remember_turn("being", reply, time.time(), self.state.age_years)
        on_said(self, reply)                                               # life memory

        state = self.self_observation["state"] if self.self_observation else None
        result: Dict[str, object] = {
            "heard": heard,
            "reply": reply,
            "affect": [
                state.valence if state else 0.0,
                state.arousal if state else 0.0,
                state.control if state else 0.0,
            ],
            # How it is, in words, rendered from measured values rather than generated.
            # This is the reference a generated self-report is scored against.
            "how_it_is": state.describe() if state else "",
        }
        return result

    def _identities(self) -> Optional[torch.Tensor]:
        """Identity embedding per visible object, averaged over the window's frames."""
        if self.last_outputs is None or "identity" not in self.last_outputs:
            return None
        return self.last_outputs["identity"][0].mean(dim=0)  # [slots, identity_dim]

    @torch.no_grad()
    def recognize(self, top_k: int = 3, kinds: Optional[Sequence[str]] = None) -> Dict[str, object]:
        """Who and what is it looking at?

        Matched per *object*, on identity embeddings that the invariance objective has
        trained to survive pose and lighting — not on the whole-scene latent, which
        would change the moment you walked into a different room. ``kinds``: what each slot
        is (``person``, ``thing``, "" for not known); by default what the world says its last
        view held (``percepts``, ``entities.slot_kinds``: a face's box, a thing's spot), else not
        known. Kept with the entity: a training trip holds back a person's views, and what it
        cannot tell from one, and lets a thing's go.
        """
        identities = self._identities()
        if identities is None:
            return {"seen": [], "known": [], "entities": len(self.entities)}
        attention = (self.last_outputs or {}).get("patch_attention")
        if kinds is None and self.percepts is not None and attention is not None:
            from ..memory.entities import slot_kinds

            last = attention[0, -1]                                   # the view the percepts are of
            if last.shape[0] != identities.shape[0] and last.shape[-1] == identities.shape[0]:
                last = last.transpose(0, 1)
            kinds = slot_kinds(last, *self.percepts)

        seen = []
        for slot in range(identities.shape[0]):
            kind = str(kinds[slot]) if kinds is not None and slot < len(kinds) and kinds[slot] else ""
            entity, score, is_new = self.entities.observe(
                identities[slot], context="camera", kind=kind
            )
            if entity is None:
                continue
            seen.append({
                "slot": slot,
                "name": entity.name,
                "familiarity": round(score, 4),
                "encounters": entity.encounters,
                "new": is_new,
                "description": entity.describe(),
            })
        seen.sort(key=lambda s: s["familiarity"], reverse=True)
        return {
            "seen": seen[:top_k],
            "known": [e.name for e in self.entities.known()],
            "entities": len(self.entities),
        }

    @torch.no_grad()
    def learn_name(self, name: str, slot: Optional[int] = None) -> Dict[str, object]:
        """Attach a name to whoever is on camera — how it learns you are you.

        Defaults to the most prominent object, which is what "point the camera at
        yourself and say your name" means in practice.
        """
        identities = self._identities()
        if identities is None:
            return {"named": False, "reason": "nothing visible yet"}

        if slot is None:
            strength = self.last_outputs["decoder_masks"][0, -1].mean(dim=-1) \
                if "decoder_masks" in self.last_outputs else None
            slot = int(strength.argmax()) if strength is not None else 0

        entity = self.entities.name_current(identities[slot], name)
        return {
            "named": entity is not None,
            "name": name,
            "slot": slot,
            "encounters": entity.encounters if entity else 0,
        }

    def recall(self, query: str, top_k: int = 5) -> List[Dict[str, object]]:
        """Search episodic memory by meaning, returning the text that was stored.

        This is what lets it quote what you said last week rather than merely behave as
        though it remembered.
        """
        # >>> life memory: by meaning, words, time, place and person, exact quotes
        if self.life is not None:
            found = self.life.recall(query, top_k)
            if found:
                return [{"text": self.life.describe_row(row), "quote": row.get("text", ""),
                         "who": row.get("name", ""), "when": row.get("when", ""),
                         "age_years": self.state.age_years, "salience": row.get("score", 0.0),
                         "source": f"lifelog:{row.get('k', '')}"} for row in found]
        # <<< life memory
        if not len(self.episodic) or self.last_outputs is None:
            return []
        # The ring and, past it, what the ring let go of (its archive: nothing it remembered is lost).
        episodes = self.episodic.search(self.last_outputs["memory_latent"][0], top_k, deep=True)
        return [
            {"text": e.text, "age_years": e.age_years, "salience": e.salience, "source": e.source}
            for e in episodes
        ]

    # ---------------------------------------------------------------- settings
    def configure(self, **changes) -> Dict[str, object]:
        """Apply settings from the interface, rebuilding a backend if it changed."""
        for key, value in changes.items():
            if key in self.settings:
                self.settings[key] = value

        if "ear_backend" in changes and self.hears:
            self.ear = build_ear(
                str(changes["ear_backend"]), model=self.model, cfg=self.cfg, device=self.device
            )
        return dict(self.settings)

    # ------------------------------------------------------------- persistence
    def save(self) -> None:
        """Persist the conversation, with its curiosity and its event segmenter in the mind
        state, and whom it saw. Called on shutdown and periodically. Each store is saved
        whether or not one before it failed, and a failure is raised at the end
        (``memory.state.save_each``: ``SaveFailed``)."""
        if self.state_path is None:
            return
        from ..memory.state import save_each

        self.state.curiosity = self.curiosity.state()
        self.state.segmenter = self.segmenter.state()
        steps = [("its mind state", lambda: self.state.save(self.state_path))]
        if len(self.episodic):
            steps.append(("its episodes", lambda: self.episodic.save(self.state_path.with_suffix(".episodes"))))
        if len(self.entities):
            steps.append(("whom it saw", lambda: self.entities.save(self.state_path.with_suffix(".entities"))))
        if self.life is not None:                                          # life memory
            steps.append(("its life memory (the people it met)", self.life.save))
        save_each(steps)

    def summary(self) -> Dict[str, object]:
        """The session at a glance: steps taken, age, episodes and entities remembered, turns and event
        boundaries so far, its settings, the ear in use, its modalities and, when it runs on its own,
        the autonomy loop's state."""
        return {
            "steps": self.state.steps,
            "age_years": round(self.state.age_years, 4),
            "episodes": len(self.episodic),
            "entities": self.entities.summary(),
            "turns": len(self.state.transcript),
            "events": self.segmenter.boundaries,
            "settings": dict(self.settings),
            "ear": self.ear.name if self.ear is not None else "none",
            "modalities": list(modalities.present(self.cfg)),
            **({"autonomy": self.autonomy.summary()} if self.autonomy is not None else {}),
        }


def _entities_beside(state_path: Optional[Path], dim: int) -> EntityStore:
    """The entity store kept beside the mind state (``<state>.entities``, written by
    ``InteractionSession.save``), or a new one: when there is none, or it was made for another
    identity width (a brain built differently), which is said once and left on disk."""
    path = state_path.with_suffix(".entities") if state_path is not None else None
    if path is None or not path.exists():
        return EntityStore(dim)
    store = EntityStore.load(path)
    if store.dim != dim:
        print(f"[memory] {path.name} was made for identity width {store.dim}, this brain's is {dim}: "
              f"it is left on disk and whom it saw is learned again.")
        return EntityStore(dim)
    return store
