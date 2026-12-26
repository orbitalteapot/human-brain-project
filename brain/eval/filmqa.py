"""Measuring the thing the system is for: can it answer questions about a film?

The original project measured WER, bits/byte, retrieval R@1, slot uniformity and
effective rank. Every one is a real number and not one of them moves when the system
gets better or worse at the job. That is the most expensive kind of missing test:
work proceeds for weeks with clean-looking curves and no way to notice that the
capability is not arriving.

Four measures here, and the split matters because they fail independently and the
fix for each is different.

``retrieval``  Does the right scene come back for the question? Failure here is a
               memory problem — bad scene descriptions or a bad embedding — and no
               amount of a better language core repairs it.
``ordering``   Given two scenes, does the system know which came first? This is the
               one long-video systems quietly fail, and it is invisible in an
               accuracy number because a fluent wrong answer scores like a right one.
``grounding``  Does the answer cite timestamps that actually contain the evidence?
               Separates "right for the right reason" from a lucky guess out of the
               core's prior about how films go.
``accuracy``   Whether the answer is right. Graded by string matching against
               accepted answers, or by a judge callable when one is supplied.

``retrieval`` and ``ordering`` need no language core at all, so they run fast, run on
CPU, and can be checked before spending a GPU-hour on generation.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import torch

from ..film.ask import FilmQuestioner
from ..film.memory import FilmMemory


@dataclass
class Question:
    """One graded question about a film."""

    question: str
    answers: Sequence[str] = field(default_factory=list)
    # Scene indices that contain the evidence, for retrieval and grounding.
    evidence: Sequence[int] = field(default_factory=list)
    kind: str = ""

    def matches(self, text: str) -> bool:
        """Whether an answer counts as correct under string matching.

        Deliberately lenient — normalized substring containment — because the failure
        this suite exists to catch is "answered about the wrong scene", not "phrased
        it differently". An answer that normalizes to nothing never matches. Use a
        ``judge`` for anything stricter.
        """
        normalized = _normalize(text)
        wanted = [_normalize(a) for a in self.answers]
        return any(a in normalized for a in wanted if a)


def _normalize(text: str) -> str:
    """Text as answers are compared: case folded, compatibility forms unified, anything
    but letters and digits (in any script: "øl", "Kåre") as spaces."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = re.sub(r"[\W_]+", " ", text)
    return " ".join(text.split())


def load_questions(path: Union[str, Path]) -> List[Question]:
    """Read a JSONL question set.

    One object per line: ``question``, ``answers`` (list), optional ``evidence``
    (scene indices) and ``kind``.
    """
    questions: List[Question] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        questions.append(
            Question(
                question=record["question"],
                answers=record.get("answers", []),
                evidence=record.get("evidence", []),
                kind=record.get("kind", ""),
            )
        )
    return questions


def retrieval_recall(
    core, memory: FilmMemory, questions: Sequence[Question], top_k: int = 6
) -> Dict[str, float]:
    """Fraction of questions whose evidence scenes are retrieved.

    Reported as recall (did we get *any* evidence scene) and strict recall (did we
    get *all* of them). The gap between the two is what multi-scene questions cost.
    """
    graded = [q for q in questions if q.evidence]
    if not graded:
        return {"recall": 0.0, "strict_recall": 0.0, "n": 0}

    hits = strict = 0
    for question in graded:
        embedding = (
            core.encode_text([question.question])[0] if memory.embeddings is not None else None
        )
        retrieved = {
            scene.index
            for scene in memory.search(
                query_embedding=embedding, query_text=question.question,
                top_k=top_k, neighbours=1,
            )
        }
        wanted = set(question.evidence)
        if retrieved & wanted:
            hits += 1
        if wanted <= retrieved:
            strict += 1
    return {
        "recall": hits / len(graded),
        "strict_recall": strict / len(graded),
        "n": len(graded),
    }


def ordering_accuracy(memory: FilmMemory, trials: int = 200, seed: int = 0) -> Dict[str, float]:
    """Can the memory say which of two scenes came first?

    A structural check on the memory rather than on the core: scenes must be stored
    in film order with non-overlapping, increasing timestamps. If this is below 1.0
    the timeline is corrupt and every temporal answer built on it is unreliable,
    regardless of how good the language core is.
    """
    scenes = memory.scenes
    if len(scenes) < 2:
        return {"accuracy": 0.0, "n": 0}

    generator = torch.Generator().manual_seed(seed)
    total = min(trials, len(scenes) * (len(scenes) - 1) // 2)
    correct = 0
    for _ in range(total):
        i, j = torch.randint(0, len(scenes), (2,), generator=generator).tolist()
        if i == j:
            total -= 1
            continue
        earlier = scenes[i] if scenes[i].start < scenes[j].start else scenes[j]
        expected = scenes[min(i, j)]
        if earlier.index == expected.index:
            correct += 1
    return {"accuracy": correct / max(total, 1), "n": max(total, 0)}


def grounding_rate(answers: Sequence, questions: Sequence[Question]) -> Dict[str, float]:
    """Fraction of answers whose cited scenes include real evidence."""
    graded = [(a, q) for a, q in zip(answers, questions) if q.evidence]
    if not graded:
        return {"grounded": 0.0, "n": 0}
    grounded = sum(
        1 for answer, question in graded
        if {s.index for s in answer.scenes} & set(question.evidence)
    )
    return {"grounded": grounded / len(graded), "n": len(graded)}


def evaluate(
    core,
    memory: FilmMemory,
    questions: Sequence[Question],
    top_k: int = 6,
    max_new_tokens: int = 192,
    judge: Optional[Callable[[Question, str], bool]] = None,
    on_progress: Optional[Callable[[dict], None]] = None,
) -> Dict[str, object]:
    """Run the whole suite. Returns headline numbers and every answer given."""
    questioner = FilmQuestioner(core, memory)
    answers, correct = [], 0
    by_kind: Dict[str, List[int]] = {}

    for position, question in enumerate(questions):
        answer = questioner.ask(
            question.question, top_k=top_k, max_new_tokens=max_new_tokens,
            kind=question.kind or None,
        )
        answers.append(answer)
        is_right = judge(question, answer.text) if judge else question.matches(answer.text)
        correct += int(is_right)
        by_kind.setdefault(answer.kind, []).append(int(is_right))
        if on_progress is not None:
            on_progress({
                "index": position + 1, "total": len(questions),
                "question": question.question, "answer": answer.text,
                "correct": is_right,
            })

    return {
        "accuracy": correct / max(len(questions), 1),
        "n": len(questions),
        "by_kind": {k: sum(v) / len(v) for k, v in by_kind.items()},
        "retrieval": retrieval_recall(core, memory, questions, top_k),
        "ordering": ordering_accuracy(memory),
        "grounding": grounding_rate(answers, questions),
        "answers": [
            {
                "question": a.question, "answer": a.text, "kind": a.kind,
                "citations": a.citations,
            }
            for a in answers
        ],
    }


def report(results: Dict[str, object]) -> str:
    """The headline numbers, formatted for a terminal."""
    lines = [
        f"Questions        {results['n']}",
        f"Accuracy         {results['accuracy']:.1%}",
        f"Retrieval recall {results['retrieval']['recall']:.1%} "
        f"(all evidence: {results['retrieval']['strict_recall']:.1%})",
        f"Grounded answers {results['grounding']['grounded']:.1%}",
        f"Scene ordering   {results['ordering']['accuracy']:.1%}",
    ]
    if results.get("by_kind"):
        lines.append("By question kind:")
        for kind, value in sorted(results["by_kind"].items()):
            lines.append(f"  {kind:10s} {value:.1%}")
    return "\n".join(lines)
