"""Teaching the projector to speak to the language core.

A freshly built projector emits vectors that are, from the core's point of view,
noise in the shape of words. Alignment training fixes that, and it is the only
training this system strictly requires: the vision tower is frozen, the language
core is frozen, and gradients flow into the projector alone.

That is what makes the whole design affordable. A ``VisionProjector`` is a few tens
of millions of parameters; training it is hours on one consumer GPU, not the months
the original from-scratch plan needed. Everything expensive was paid for by someone
else, and the part that has to be yours is the part that is cheap.

The supervision is the film's own dialogue. For each scene the model sees the frames
and is asked to produce what was said during them, scored by ordinary next-token
cross-entropy. That is a weak signal — dialogue is not a caption, and plenty of
scenes are silent — but it is *free*, it is in-domain, and it is exactly the pairing
that has to work at question time. Where a caption corpus is available, ``pairs``
accepts it directly and the same loop trains on that instead.

The measure that matters is not the loss. It is whether a held-out scene's
description retrieves that scene rather than another one, which ``alignment_score``
reports, because a projector can drive the loss down by learning to emit generic
film-dialogue and still carry no information about which scene it saw.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from ..perception.scenes import segment
from .decode import decode_film, encode_frames
from .prompt import build_inputs

ALIGN_PROMPT = "Describe what happens in this scene.\n"


@dataclass
class ScenePair:
    """One training example: the frames of a scene, and words that describe it."""

    features: torch.Tensor        # [T, N, D_vision]
    text: str


@dataclass
class AlignSettings:
    """How alignment training samples a film and trains the projector: frames per second and their size,
    the optimizer's learning rate, weight decay, warm-up and gradient clip, the batch size, the
    longest target text in tokens, the fewest spoken words a scene needs to be a training pair, how
    many frames are encoded at once, and the most frames taken from one scene."""

    fps: float = 0.5
    frame_size: int = 224
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 100
    grad_clip: float = 1.0
    batch_size: int = 4
    max_text_tokens: int = 96
    min_words: int = 4
    encode_batch: int = 32
    max_frames_per_scene: int = 32


def pairs_from_film(
    path: Union[str, Path],
    vision,
    settings: AlignSettings,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> List[ScenePair]:
    """Cut one film into (scene, spoken-words) training pairs.

    Scenes with too little said in them are dropped rather than trained on an empty
    target — a projector taught that most scenes map to silence learns to say nothing.
    """
    film = decode_film(path, fps=settings.fps, size=settings.frame_size)
    if not film.dialogue:
        return []
    features = encode_frames(
        vision, film.frames, batch_size=settings.encode_batch, device=device, dtype=dtype
    )
    scenes = segment(features.mean(dim=1), film.timestamps, dialogue=film.dialogue)

    out: List[ScenePair] = []
    for scene in scenes:
        if len(scene.dialogue.split()) < settings.min_words:
            continue
        indices = scene.frame_indices[: settings.max_frames_per_scene] or [0]
        out.append(ScenePair(features=features[indices], text=scene.dialogue))
    return out


class ProjectorTrainer:
    """Trains a ``VisionProjector`` against a frozen core and a frozen vision tower."""

    def __init__(self, core, projector, settings: Optional[AlignSettings] = None):
        self.core = core
        self.projector = projector
        self.settings = settings or AlignSettings()

        for parameter in self.core.parameters():
            parameter.requires_grad_(False)
        self.core.eval()

        self.projector.to(device=core.device, dtype=torch.float32)
        self.optimizer = torch.optim.AdamW(
            self.projector.parameters(),
            lr=self.settings.learning_rate,
            weight_decay=self.settings.weight_decay,
        )
        self.steps = 0

    def _learning_rate(self) -> float:
        warmup = max(self.settings.warmup_steps, 1)
        if self.steps < warmup:
            return self.settings.learning_rate * (self.steps + 1) / warmup
        return self.settings.learning_rate

    def loss_for(self, batch: Sequence[ScenePair]) -> torch.Tensor:
        """Next-token cross-entropy on the target text, conditioned on the frames."""
        device, dtype = self.core.device, self.core.dtype
        total = torch.zeros((), device=device, dtype=torch.float32)
        counted = 0

        for pair in batch:
            frames = pair.features.unsqueeze(0).to(device=device, dtype=torch.float32)
            vision_tokens = self.projector(frames).to(dtype)

            ids = self.core.tokenizer.encode(pair.text, add_eos=True)
            ids = ids[: self.settings.max_text_tokens]
            if len(ids) < 2:
                continue
            targets = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

            prompt, _ = build_inputs(self.core, [ALIGN_PROMPT, vision_tokens])
            answer = self.core.embed(targets).to(dtype)
            embeds = torch.cat([prompt, answer], dim=1)

            logits = self.core.forward(inputs_embeds=embeds)
            # Only the answer positions are scored. The position immediately before
            # the first answer token is the one that must predict it, so the slice
            # starts one earlier than the answer itself.
            start = prompt.shape[1] - 1
            predicted = logits[:, start : start + targets.shape[1]]
            total = total + F.cross_entropy(
                predicted.reshape(-1, predicted.shape[-1]).float(), targets.reshape(-1)
            )
            counted += 1

        if counted == 0:
            # Keep the graph alive so the caller's backward() is still well-formed.
            return sum(p.sum() for p in self.projector.parameters()) * 0.0
        return total / counted

    def step(self, batch: Sequence[ScenePair]) -> float:
        """One optimizer step on ``batch``: the projector alone is trained (the core and the vision tower
        are frozen), at the warm-up learning rate, with its gradient clipped. Returns the loss."""
        self.projector.train()
        loss = self.loss_for(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for group in self.optimizer.param_groups:
            group["lr"] = self._learning_rate()
        torch.nn.utils.clip_grad_norm_(self.projector.parameters(), self.settings.grad_clip)
        self.optimizer.step()
        self.steps += 1
        return float(loss.detach())

    def fit(
        self,
        pairs: Sequence[ScenePair],
        steps: int = 1000,
        on_progress: Optional[Callable[[dict], None]] = None,
        seed: int = 0,
    ) -> List[float]:
        """Train for ``steps`` optimizer steps over ``pairs``."""
        if not pairs:
            raise ValueError("no training pairs — check that the films have transcripts")
        rng = random.Random(seed)
        history: List[float] = []
        for step in range(steps):
            batch = [rng.choice(pairs) for _ in range(min(self.settings.batch_size, len(pairs)))]
            value = self.step(batch)
            history.append(value)
            if on_progress is not None and (step % 10 == 0 or step == steps - 1):
                window = history[-50:]
                on_progress({
                    "step": step + 1, "steps": steps, "loss": value,
                    "mean_loss": sum(window) / len(window),
                })
        return history

    def save(self, path: Union[str, Path]) -> None:
        """Write the projector's weights and step count to ``path``, through a temporary file so an
        interrupted save leaves the old one whole."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {"projector": self.projector.state_dict(), "steps": self.steps}, temporary
        )
        temporary.replace(path)

    def load(self, path: Union[str, Path]) -> None:
        """Restore the projector's weights and step count from a file ``save`` wrote."""
        payload = torch.load(path, map_location=self.core.device, weights_only=False)
        self.projector.load_state_dict(payload["projector"])
        self.steps = int(payload.get("steps", 0))


@torch.no_grad()
def alignment_score(core, projector, pairs: Sequence[ScenePair], samples: int = 32) -> dict:
    """Does a scene's vision token summary retrieve *that* scene's text?

    Generates nothing. For each held-out scene it scores the text of every candidate
    under that scene's vision tokens and checks whether the true text ranks first.
    Chance is ``1 / n``, and it is reported alongside, because with eight candidates
    a system that has learned nothing still looks 12% correct.
    """
    subset = list(pairs[:samples])
    if len(subset) < 2:
        return {"accuracy": 0.0, "chance": 0.0, "n": len(subset)}

    device, dtype = core.device, core.dtype
    correct = 0
    for truth, pair in enumerate(subset):
        frames = pair.features.unsqueeze(0).to(device=device, dtype=torch.float32)
        vision_tokens = projector(frames).to(dtype)
        prompt, _ = build_inputs(core, [ALIGN_PROMPT, vision_tokens])

        scores = []
        for candidate in subset:
            ids = core.tokenizer.encode(candidate.text, add_eos=True)[:96]
            if len(ids) < 2:
                scores.append(float("-inf"))
                continue
            targets = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            embeds = torch.cat([prompt, core.embed(targets).to(dtype)], dim=1)
            logits = core.forward(inputs_embeds=embeds)
            start = prompt.shape[1] - 1
            predicted = logits[:, start : start + targets.shape[1]]
            loss = F.cross_entropy(
                predicted.reshape(-1, predicted.shape[-1]).float(), targets.reshape(-1)
            )
            # Length-normalized, or the shortest line in the film wins every time.
            scores.append(-float(loss))
        if max(range(len(scores)), key=lambda i: scores[i]) == truth:
            correct += 1

    return {
        "accuracy": correct / len(subset),
        "chance": 1.0 / len(subset),
        "n": len(subset),
    }
