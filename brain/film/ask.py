"""Answering a question about a film that has been watched.

Questions about a two-hour film are not one kind of question, and treating them as
one is why most systems answer some well and others not at all. Four kinds, routed
to the level of memory that can actually answer them:

``global``    "what is this film about", "how does it end" — answered from the
              synopsis and chapter summaries. Retrieving scenes for these produces a
              plausible answer about the wrong forty seconds.
``temporal``  "what happens after they arrive", "at the start" — resolved to a time
              range first, then answered from the scenes in that range *in order*.
``counting``  "how many times", "how often" — needs every matching scene, not the
              top six, so retrieval widens and the answer is grounded in a list.
``local``     everything else — semantic and lexical retrieval with neighbours.

The router is keyword-based rather than learned. That is a deliberate choice and not
a placeholder: it is inspectable, it costs nothing, it fails in ways you can see in
the returned ``kind`` field, and a learned router would need labelled questions this
project does not have. It is also easy to replace once it is the weakest link.

Every answer carries the timestamps it was drawn from. A film answer without
citations cannot be checked, and an answer that cannot be checked is not much use
when the failure mode you actually care about is confident invention.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch

from .memory import FilmMemory, SceneRecord
from .prompt import build_inputs, fit_scenes

ANSWER_INSTRUCTION = (
    "You are answering questions about a film you have watched. Use only the scene "
    "descriptions below. Cite the timestamps you relied on. If the scenes do not "
    "contain the answer, say so plainly rather than guessing."
)

GLOBAL_MARKERS = (
    "what is the film about", "what is this about", "what is the movie about",
    "summarize", "summarise", "summary", "overall", "the whole film", "the plot",
    "how does it end", "how did it end", "the ending", "what is the point",
    "main character", "who is in it", "genre", "theme",
)

COUNTING_MARKERS = ("how many", "how often", "how many times", "count", "number of")

TEMPORAL_MARKERS = (
    "after", "before", "then", "next", "earlier", "later", "first", "last",
    "at the start", "at the beginning", "at the end", "finally", "eventually",
)

_TIMECODE = re.compile(r"(\d+):(\d{1,2})(?::(\d{1,2}))?")


@dataclass
class Answer:
    """What the system says, and what it looked at to say it."""

    question: str
    text: str
    kind: str
    scenes: List[SceneRecord] = field(default_factory=list)

    @property
    def citations(self) -> List[str]:
        """The timestamps of the scenes the answer drew on, in the order they were given."""
        return [scene.timestamp for scene in self.scenes]

    def __str__(self) -> str:
        return self.text


def _says(lowered: str, markers) -> bool:
    """Whether one of ``markers`` is in ``lowered`` as whole words ("count" is not in
    "accounts", nor "the plot" in "the plotter")."""
    return any(re.search(rf"\b{re.escape(marker)}\b", lowered) for marker in markers)


def classify(question: str) -> str:
    """Which kind of question this is, by its markers as whole words."""
    lowered = question.lower().strip()
    if _says(lowered, COUNTING_MARKERS):
        return "counting"
    if _says(lowered, GLOBAL_MARKERS):
        return "global"
    if _says(lowered, TEMPORAL_MARKERS):
        return "temporal"
    return "local"


def parse_timecode(question: str, duration: float) -> Optional[Tuple[float, float]]:
    """A time range named in the question, if there is one.

    Handles an explicit ``1:23:45`` or ``12:30``, and the coarse positional phrases
    people actually use, which are far more common than timecodes.
    """
    match = _TIMECODE.search(question)
    if match:
        parts = [int(g) for g in match.groups() if g is not None]
        seconds = (
            parts[0] * 3600 + parts[1] * 60 + parts[2]
            if len(parts) == 3
            else parts[0] * 60 + parts[1]
        )
        return max(seconds - 120.0, 0.0), seconds + 120.0

    if not duration:
        return None
    lowered = question.lower()
    if any(p in lowered for p in ("at the start", "at the beginning", "opening", "first scene")):
        return 0.0, duration * 0.15
    if any(p in lowered for p in ("at the end", "the ending", "final scene", "last scene")):
        return duration * 0.85, duration
    if "middle" in lowered:
        return duration * 0.4, duration * 0.6
    return None


class FilmQuestioner:
    """Answers questions against a watched film."""

    def __init__(self, core, memory: FilmMemory):
        self.core = core
        self.memory = memory

    def ask(
        self,
        question: str,
        top_k: int = 6,
        neighbours: int = 1,
        max_new_tokens: int = 256,
        kind: Optional[str] = None,
    ) -> Answer:
        """Answer ``question`` about the film. The question is routed by kind (``classify`` unless
        ``kind`` is given), the matching memory is written into the prompt, and the core answers it,
        sampled at a low temperature; the answer is cut where the model starts asking a new question."""
        kind = kind or classify(question)
        scenes, context = self._context_for(question, kind, top_k, neighbours)

        prompt = (
            f"{ANSWER_INSTRUCTION}\n\n"
            f"Film: {self.memory.title}\n\n"
            f"{context}\n\n"
            f"Question: {question}\nAnswer:"
        )
        embeds, _ = build_inputs(self.core, [prompt])
        with torch.no_grad():
            text = self.core.generate_text(
                inputs_embeds=embeds, max_new_tokens=max_new_tokens,
                greedy=False, temperature=0.2, top_p=0.9,
            )
        return Answer(
            question=question, text=text[0].strip().split("\nQuestion:")[0].strip(),
            kind=kind, scenes=scenes,
        )

    # ------------------------------------------------------------------ routing
    def _context_for(
        self, question: str, kind: str, top_k: int, neighbours: int
    ) -> Tuple[List[SceneRecord], str]:
        """The scenes and the prompt text that answer one kind of question: the synopsis and chapters
        for a global one (the whole timeline when the film has no outline), a wide list of scenes for
        counting, the scenes in the named time range in film order for a temporal one, and ordinary
        retrieval with ``neighbours`` scenes either side for a local one."""
        memory = self.memory

        if kind == "global":
            outline = memory.outline()
            if outline.strip():
                return [], f"Synopsis and chapter summaries:\n{outline}"
            # No outline was built (a very short film); fall through to the timeline.
            return list(memory.scenes), fit_scenes(
                self.core, memory.scenes, header=ANSWER_INSTRUCTION, with_dialogue=False
            )

        if kind == "counting":
            # Counting needs recall, not precision: a missed scene is a wrong number,
            # whereas an extra irrelevant one the model can simply not count.
            scenes = memory.search(
                query_embedding=self._embed(question), query_text=question,
                top_k=max(top_k * 4, 24), neighbours=0,
            )
            body = fit_scenes(self.core, scenes, header=ANSWER_INSTRUCTION)
            return scenes, (
                f"Every scene that may be relevant, in order:\n{body}\n\n"
                "Count only the scenes that clearly match, and list them."
            )

        if kind == "temporal":
            window = parse_timecode(question, memory.duration)
            scenes = memory.search(
                query_embedding=self._embed(question), query_text=question,
                top_k=top_k, neighbours=max(neighbours, 2), time_range=window,
            )
            body = fit_scenes(self.core, scenes)
            return scenes, (
                f"Scenes in the order they occur in the film:\n{body}\n\n"
                "The scenes above are in chronological order; use that order to "
                "decide what happened before and after."
            )

        scenes = memory.search(
            query_embedding=self._embed(question), query_text=question,
            top_k=top_k, neighbours=neighbours,
        )
        return scenes, f"Relevant scenes:\n{fit_scenes(self.core, scenes)}"

    def _embed(self, question: str) -> Optional[torch.Tensor]:
        if self.memory.embeddings is None:
            return None
        return self.core.encode_text([question])[0]


def ask(core, memory: FilmMemory, question: str, **kwargs) -> Answer:
    """Convenience wrapper for a single question."""
    return FilmQuestioner(core, memory).ask(question, **kwargs)
