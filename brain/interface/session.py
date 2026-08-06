"""InteractionSession: the being, live.

Holds one conversation. Camera frames and microphone audio come in, text and speech go
out, and the hippocampal trace carries across the whole exchange — including across a
restart, because MindState is checkpointed separately from the weights.

Typing and speaking are the same path once the words exist. What differs is only how
they get there: the keyboard hands over bytes directly, while the microphone goes
through the ear, whichever backend is currently driving.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np
import torch

from ..config import Config
from ..data.tokenizer import ByteTokenizer
from ..memory import EntityStore, EpisodicStore, EventSegmenter, MindState
from ..periphery.ear import build_ear
from ..periphery.voice import build_voice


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
        voice_backend: str = "learned",
        state_path: Optional[Path] = None,
    ):
        self.model = model.eval()
        self.cfg = cfg
        self.device = device
        self.state = state or MindState()
        self.episodic = episodic or EpisodicStore(
            cfg.model_dim, cfg.episodic_capacity, identity_dim=cfg.identity_dim
        )
        # Who and what it knows, accumulated across every encounter.
        self.entities = EntityStore(cfg.identity_dim)
        self.state_path = Path(state_path) if state_path else None
        self.tokenizer = ByteTokenizer(cfg.text_tokens)
        self.segmenter = EventSegmenter(
            percentile=cfg.event_boundary_percentile, min_windows=cfg.event_min_windows
        )

        self.ear = build_ear(ear_backend, model=model, cfg=cfg, device=device)
        self.learned_ear = build_ear("learned", model=model, cfg=cfg, device=device)
        self.voice = build_voice(voice_backend, model=model, cfg=cfg, device=device)

        self.settings: Dict[str, object] = {
            "ear_backend": ear_backend,
            "voice_backend": voice_backend,
            "speak_replies": True,
            "reply_max_bytes": 120,
            "sample_replies": True,
        }

        # The most recent frames and audio, so a reply is grounded in what is happening
        # now rather than in whatever arrived at the exact instant you pressed enter.
        self.frames: Deque[np.ndarray] = deque(maxlen=cfg.video_frames)
        self.audio: Deque[np.ndarray] = deque(maxlen=8)
        self.last_outputs: Optional[Dict[str, torch.Tensor]] = None

    # ------------------------------------------------------------------ senses
    def see(self, frame: np.ndarray) -> None:
        """Accept one camera frame, ``[H, W, 3]`` uint8 or float."""
        if frame.dtype == np.uint8:
            frame = frame.astype(np.float32) / 255.0
        self.frames.append(np.ascontiguousarray(frame.transpose(2, 0, 1), dtype=np.float32))

    def listen(self, chunk: np.ndarray, sample_rate: int) -> None:
        """Accept a microphone chunk (mono float32)."""
        self.audio.append(chunk.astype(np.float32))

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

        outputs = self.model.encode(
            video=self._video_tensor().to(dtype),
            audio=self._audio_tensor().to(dtype),
            text=tokens,
            sensors=torch.zeros(batch, self.cfg.sensor_dim, device=self.device, dtype=dtype),
            telemetry=torch.zeros(batch, self.cfg.telemetry_dim, device=self.device, dtype=dtype),
            drives=(
                self.state.drives
                if self.state.drives is not None
                else torch.zeros(batch, self.cfg.drive_dim, device=self.device, dtype=dtype)
            ),
            age_fraction=torch.full(
                (batch, 1), min(self.state.age_years / self.cfg.years, 1.0),
                device=self.device, dtype=dtype,
            ),
            language_gate=torch.ones(batch, 1, device=self.device, dtype=dtype),
            memory=self.state.memory,
            episodic_store=self.episodic.active() if len(self.episodic) else None,
            narrative=self.state.narrative,
            decode_visual=False,
            mask_audio=False,
        )
        self.state.memory = outputs["memory"]
        self.state.steps += 1
        self.last_outputs = outputs

        predicted = self.model.cerebellum.predict_next_passive(outputs["memory"])
        surprise = float(self.model.cerebellum.surprise(predicted, outputs["workspace"]).mean())
        if self.segmenter.observe(surprise) and text.strip():
            self.episodic.write(
                self.model.hippocampus.summarize(outputs["memory"][0]),
                text=text, salience=surprise, age_years=self.state.age_years, source="live",
                visual=outputs["identity"][0, -1].mean(dim=0),
            )
        return outputs

    @torch.no_grad()
    def respond(self, heard: str, speaker: str = "you") -> Dict[str, object]:
        """Take a turn: perceive what was said, then answer in text and voice."""
        now = time.time()
        if heard.strip():
            self.state.remember_turn(speaker, heard, now, self.state.age_years)

        outputs = self.perceive(heard)
        reply_ids = self.model.speak(
            outputs["memory_latent"],
            max_len=int(self.settings["reply_max_bytes"]),
            greedy=not self.settings["sample_replies"],
            # Attends the live workspace — the objects on camera and the words just
            # heard — rather than only a single summary of them.
            context=outputs["workspace_tokens"],
        )
        reply = ByteTokenizer.decode(reply_ids[0].tolist()).strip()
        self.state.remember_turn("being", reply, time.time(), self.state.age_years)

        result: Dict[str, object] = {
            "heard": heard,
            "reply": reply,
            "turn_logit": float(outputs["turn_logit"][0]),
            "affect": outputs["affect"][0].float().cpu().tolist(),
        }
        if self.settings["speak_replies"] and reply:
            waveform = self.voice.say(reply, outputs["memory_latent"])
            result["audio"] = waveform
            result["sample_rate"] = self.voice.sample_rate
            result["voice_backend"] = self.voice.name
        return result

    def _identities(self) -> Optional[torch.Tensor]:
        """Identity embedding per visible object, averaged over the window's frames."""
        if self.last_outputs is None or "identity" not in self.last_outputs:
            return None
        return self.last_outputs["identity"][0].mean(dim=0)  # [slots, identity_dim]

    @torch.no_grad()
    def recognize(self, top_k: int = 3) -> Dict[str, object]:
        """Who and what is it looking at?

        Matched per *object*, on identity embeddings that the invariance objective has
        trained to survive pose and lighting — not on the whole-scene latent, which
        would change the moment you walked into a different room.
        """
        identities = self._identities()
        if identities is None:
            return {"seen": [], "known": [], "entities": len(self.entities)}

        seen = []
        for slot in range(identities.shape[0]):
            entity, score, is_new = self.entities.observe(
                identities[slot], context="camera"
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
        if not len(self.episodic) or self.last_outputs is None:
            return []
        episodes = self.episodic.search(self.last_outputs["memory_latent"][0], top_k)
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

        if "ear_backend" in changes:
            self.ear = build_ear(
                str(changes["ear_backend"]), model=self.model, cfg=self.cfg, device=self.device
            )
        if "voice_backend" in changes:
            self.voice = build_voice(
                str(changes["voice_backend"]), model=self.model, cfg=self.cfg, device=self.device
            )
        return dict(self.settings)

    # ------------------------------------------------------------- persistence
    def save(self) -> None:
        """Persist the conversation. Called on shutdown and periodically."""
        if self.state_path is None:
            return
        self.state.save(self.state_path)
        if len(self.episodic):
            self.episodic.save(self.state_path.with_suffix(".episodes"))
        if len(self.entities):
            self.entities.save(self.state_path.with_suffix(".entities"))

    def summary(self) -> Dict[str, object]:
        return {
            "steps": self.state.steps,
            "age_years": round(self.state.age_years, 4),
            "episodes": len(self.episodic),
            "entities": self.entities.summary(),
            "turns": len(self.state.transcript),
            "events": self.segmenter.boundaries,
            "settings": dict(self.settings),
            "ear": self.ear.name,
            "voice": self.voice.name,
        }
