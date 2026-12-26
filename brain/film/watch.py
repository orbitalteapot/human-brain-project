"""Watching a film.

The whole system in one pass:

    decode → encode frames → cut into scenes → describe each scene →
    embed the descriptions → summarize into chapters → summarize into a synopsis

The move that makes long-video question answering tractable is the third arrow.
A scene's pixels become a *sentence*, and from then on the film lives in the memory
as language. This is not a compromise forced by context limits, it is the better
representation: "she hides the letter under the floorboards" survives compression,
retrieval, and reasoning in a way that a pooled visual vector does not, and you can
read it back to see what the system believes happened.

The cost is that everything downstream inherits the quality of these descriptions.
A scene described as "two people in a room" cannot answer any question worth asking.
That is why the description prompt asks for named characters, actions, and outcomes
specifically, and why the dialogue is placed in front of the model with the frames
rather than left for retrieval — the transcript disambiguates who is who, which
vision alone does not.

Progress is reported and the memory is saved incrementally, because watching a
feature film is minutes of GPU time and losing it to an interrupted process is a
needless way to spend an afternoon.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import torch

from ..perception.scenes import Scene, dialogue_between, segment
from .decode import FilmFrames, decode_film, encode_frames
from .memory import Chapter, FilmMemory, SceneRecord
from .prompt import build_inputs, fit_scenes

SCENE_INSTRUCTION = (
    "You are watching a film. Describe what happens in this scene in two or three "
    "sentences. Name the characters if you can identify them, say what they do, and "
    "say how the scene ends. Do not speculate about what it means."
)

CHAPTER_INSTRUCTION = (
    "Summarize this sequence of scenes from a film in three or four sentences. "
    "Keep names, what changed, and anything a viewer would need to follow the plot."
)

SYNOPSIS_INSTRUCTION = (
    "Write a synopsis of this film in one paragraph, from the chapter summaries "
    "below. Cover the main characters, the central conflict, and how it resolves."
)


@dataclass
class WatchSettings:
    """How a film is watched: frames per second and their size, whether to decode on the GPU, how many
    frames are encoded at once, how scenes are cut (the discontinuity percentile and the shortest
    and longest scene), how many scenes make a chapter, the token budgets for scene, chapter and
    synopsis summaries, an optional cap on frames, and how many scenes go by between saves."""

    fps: float = 1.0
    frame_size: int = 224
    gpu_decode: bool = False
    encode_batch: int = 32
    scene_percentile: float = 0.88
    min_scene_seconds: float = 4.0
    max_scene_seconds: float = 90.0
    scenes_per_chapter: int = 12
    summary_tokens: int = 96
    chapter_tokens: int = 160
    synopsis_tokens: int = 320
    max_frames: Optional[int] = None
    save_every: int = 25


class FilmWatcher:
    """Turns a film into a ``FilmMemory``."""

    def __init__(
        self,
        core,
        vision,
        projector,
        settings: Optional[WatchSettings] = None,
    ):
        self.core = core
        self.vision = vision
        self.projector = projector
        self.settings = settings or WatchSettings()

    # ------------------------------------------------------------------ public
    def watch(
        self,
        path: Union[str, Path],
        save_to: Optional[Union[str, Path]] = None,
        dialogue: Optional[Sequence] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
    ) -> FilmMemory:
        """Watch the film at ``path`` and return what it remembers of it. The film is decoded, its frames
        encoded by the frozen vision tower and cut into scenes where the picture changes; each scene is
        described from its frames and dialogue, the descriptions are embedded for search, and chapter
        summaries and a synopsis are written over them. With ``save_to`` the memory is saved every
        ``save_every`` scenes and at the end; ``on_progress`` hears of each stage."""
        settings = self.settings
        started = time.time()

        film = decode_film(
            path,
            fps=settings.fps,
            size=settings.frame_size,
            gpu_decode=settings.gpu_decode,
            max_frames=settings.max_frames,
            dialogue=dialogue,
        )
        self._report(on_progress, stage="decoded", frames=len(film), duration=film.duration)

        features = encode_frames(
            self.vision, film.frames,
            batch_size=settings.encode_batch,
            device=self.core.device,
            dtype=self.core.dtype,
        )
        self._report(on_progress, stage="encoded", frames=len(film))

        scenes = segment(
            features.mean(dim=1),          # one vector per frame, for discontinuity
            film.timestamps,
            percentile=settings.scene_percentile,
            min_seconds=settings.min_scene_seconds,
            max_seconds=settings.max_scene_seconds,
            dialogue=film.dialogue,
        )
        self._report(on_progress, stage="segmented", scenes=len(scenes))

        memory = FilmMemory(
            title=Path(path).stem, path=str(path), duration=film.duration
        )
        for position, scene in enumerate(scenes):
            record = self._describe(scene, features, film)
            memory.add(record)
            self._report(
                on_progress, stage="scene", scene=position + 1, total=len(scenes),
                timestamp=record.timestamp, summary=record.summary,
            )
            if save_to and settings.save_every and (position + 1) % settings.save_every == 0:
                memory.save(save_to)

        if memory.scenes:
            memory.set_embeddings(
                self.core.encode_text([s.summary or s.dialogue or " " for s in memory.scenes])
            )
        self._build_outline(memory, on_progress)

        memory.synopsis = memory.synopsis or ""
        if save_to:
            memory.save(save_to)
        self._report(
            on_progress, stage="done", scenes=len(memory.scenes),
            seconds=round(time.time() - started, 1),
        )
        return memory

    # ------------------------------------------------------------------ scenes
    def _describe(
        self, scene: Scene, features: torch.Tensor, film: FilmFrames
    ) -> SceneRecord:
        """Write one scene's description from its frames and its dialogue."""
        indices = scene.frame_indices or [0]
        window = features[indices].unsqueeze(0)          # [1, T, N, D]
        window = window.to(device=self.core.device, dtype=self.core.dtype)
        with torch.no_grad():
            vision_tokens = self.projector(window)       # [1, latents, D_core]

        spoken = scene.dialogue or dialogue_between(film.dialogue, scene.start, scene.end)
        heard = f'\nWhat is said during the scene: "{spoken}"' if spoken else ""
        segments = [
            f"{SCENE_INSTRUCTION}\n\nScene at {scene.timestamp()}:\n",
            vision_tokens,
            f"{heard}\n\nDescription:",
        ]
        summary = self._generate(segments, self.settings.summary_tokens)
        return SceneRecord(
            index=scene.index,
            start=scene.start,
            end=scene.end,
            summary=summary,
            dialogue=spoken,
            characters=_names_in(summary),
        )

    # -------------------------------------------------------- chapters, synopsis
    def _build_outline(self, memory: FilmMemory, on_progress) -> None:
        """Summarize runs of scenes, then summarize the summaries."""
        size = max(self.settings.scenes_per_chapter, 1)
        for start in range(0, len(memory.scenes), size):
            block = memory.scenes[start : start + size]
            if not block:
                continue
            body = fit_scenes(
                self.core, block, header=CHAPTER_INSTRUCTION, with_dialogue=False
            )
            summary = self._generate(
                [f"{CHAPTER_INSTRUCTION}\n\n{body}\n\nSummary:"],
                self.settings.chapter_tokens,
            )
            memory.chapters.append(
                Chapter(
                    index=len(memory.chapters),
                    start=block[0].start,
                    end=block[-1].end,
                    summary=summary,
                    scene_range=[s.index for s in block],
                )
            )
            self._report(on_progress, stage="chapter", chapter=len(memory.chapters))

        if memory.chapters:
            outline = "\n".join(
                f"[{c.timestamp}] {c.summary}" for c in memory.chapters
            )
            memory.synopsis = self._generate(
                [f"{SYNOPSIS_INSTRUCTION}\n\n{outline}\n\nSynopsis:"],
                self.settings.synopsis_tokens,
            )
            self._report(on_progress, stage="synopsis")

    # ------------------------------------------------------------------ helpers
    def _generate(self, segments, max_new_tokens: int) -> str:
        embeds, mask = build_inputs(self.core, segments)
        with torch.no_grad():
            text = self.core.generate_text(
                inputs_embeds=embeds, max_new_tokens=max_new_tokens, greedy=False,
                temperature=0.3, top_p=0.9,
            )
        return _clean(text[0])

    @staticmethod
    def _report(callback, **fields) -> None:
        if callback is not None:
            callback(fields)


def _clean(text: str) -> str:
    """Trim the artefacts of an unfinished generation."""
    text = text.strip()
    for marker in ("\nScene at", "\nDescription:", "\n\n"):
        if marker in text:
            text = text.split(marker)[0].strip()
    return text


def _names_in(text: str) -> List[str]:
    """Capitalized words that look like character names.

    A heuristic, and a deliberately conservative one: it exists so the memory can
    answer "who is in this film" without a second model, not to be a named-entity
    recognizer. Sentence-initial words are skipped, since almost all of them are
    capitalized for grammar rather than because they name anyone.
    """
    STOPWORDS = {
        "The", "A", "An", "He", "She", "They", "It", "This", "That", "There",
        "Then", "When", "After", "Before", "During", "His", "Her", "Their",
        "In", "At", "On", "As", "But", "And", "We", "You", "I", "Scene",
    }
    names, start_of_sentence = [], True
    for raw in text.split():
        word = raw.strip(".,!?\"'();:")
        if not word:
            continue
        if word and word[0].isupper() and not start_of_sentence and word not in STOPWORDS:
            if word.isalpha() and word not in names:
                names.append(word)
        start_of_sentence = raw.endswith((".", "!", "?"))
    return names[:8]
