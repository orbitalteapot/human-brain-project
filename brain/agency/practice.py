"""Practice: questions with checkable answers, answered by its own likelihood.

Conversation teaches the self what helps it; it cannot tell it whether it was right,
because nothing in a conversation is scored. Practice is the part of its life where
every answer is checked. It is the main training for the self, done mostly at night
(the ``practice`` phase of ``night.py``) and on demand while talking (``/practice``).

**Every item is multiple choice**, so it can be answered from the first day, before the
being can write a fluent sentence: each option is scored by the mean log-probability its
own language production gives the option's tokens (and the newline that ends it),
conditioned on its state after hearing the question — the same grounded path it speaks
with — and the most likely option is its answer. Its confidence in that answer is its
metacognition head reading the answer's distribution over the options (entropy, top
probability, margin, how many there were): the head every other confidence comes from.

**The families**, generated from templates and its own material — no language model is
needed, though a borrowed *quizmaster* may reword questions when the owner configures one:

* ``who_said``     — "Who said: '…'?" from its conversation transcript: you / me / a
                     consultant it asked;
* ``source``       — "How do you know that …?" from where its memories came from: told by
                     someone, read it, saw it, or does not know. **Measured only**, never
                     practised: its answers are first-person sentences, and training them
                     would put fixed words in its mouth;
* ``told``         — questions it asked and the answers it was told: its journal, and what
                     it asked the people it lives with ("Where do I live?" — "You live
                     here with us in Oslo, Norway."), put to it as they would ask it; and
                     what people told it unasked about itself and those around it, with
                     who said it ("Who told you: 'Tobias is nine.'?", "What did Marit tell
                     you about Tobias?", and "How old is Tobias?" where the statement's
                     form says plainly what it answers). Every answer is a statement as it
                     was said, by whoever said it;
* ``reading``      — a word blanked from a passage of its corpus;
* ``false_belief`` — short stories in which someone is absent when something changes, and
                     the question is what they believe. Every structure comes in a
                     *false-belief* and a *true-belief* version that differ by one sentence
                     — whether they saw — so that answering "where it was" is right on
                     one and wrong on the other;
* ``self_prediction`` — before answering, it predicts something about itself (whether its
                     answer will be right, whether it will ask for help: data fields, never a
                     question in its own person), scored afterwards.

**Held-out structures.** Every family has structures it practises and structures it never
practises (``PracticeConfig.held_out``): second-order belief and deception for
false belief, quotes cut to a fragment for who-said, every structure of source (its
answers are first-person sentences), the reverse direction for told facts, continuing a passage for
reading, and "asks for help" for self-prediction. Practice and the night never
generate them — :func:`practice_items` refuses — and ``brain/eval/selfother.py`` measures
only on them. What it practised is reported too, and labelled as practised.

**Practising** is a sequence of items lived like conversation turns: it hears the story
and the question, predicts itself, and its policy decides — answer now, look again, ask
(the practice world answers with a hint), recall, or consult a model when it has one —
before it answers by likelihood. Everything is recorded where the rest of its self is: the
correctness of each answer with its confidence into the ``CorrectnessLog`` metacognition
is measured on, competence per family into its self-model (so a family it fails at can
become what it wants to get better at), each choice into the decision log with a reward
that includes whether the answer it then gave was right — so whether asking helps is
learned from outcomes — and each item as a turn in the instrument audit.

**Learning from practice** (:func:`practice_night`) is sleep with practice as the
material: the questions with their right answers, and its self-predictions with what
actually happened, are trained through ``sleep.sleep`` — the trainer's own text step,
teacher and replay, measured on what it practised and on held-out ordinary text, and
undone if it forgot more than the guard allows. The metacognition head is then trained on
(its confidence's evidence, whether it was right) from the same session, through the
trainer's optimizer, and kept only if its error on a held-back quarter of the items did
not rise.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

from ..data.tokenizer import ByteTokenizer, tokenizer_for
from ..memory.state import copy_state
from ..selfhood.metacognition import confidence_auroc, confidence_loss, prediction_evidence

# ------------------------------------------------------------------ families
STRUCTURES: Dict[str, Tuple[str, ...]] = {
    "who_said": ("whole", "fragment"),
    "source": ("told_by", "read", "seen", "unknown", "said_live"),
    "told": ("question_to_answer", "answer_to_question", "who_told", "what_told"),
    "reading": ("cloze", "continuation"),
    "false_belief": ("location_change", "unexpected_contents", "second_order", "deception"),
    "self_prediction": ("will_be_right", "will_ask"),
}
FAMILIES: Tuple[str, ...] = tuple(STRUCTURES)

#: Never practised; only measured (``brain/eval/selfother.py``). ``source`` is measured only, every
#: structure of it: its answers are first-person sentences ("I read it", "I saw it", "I do not
#: know", "you told me"), and a night that trained them would put those words in its mouth. As a
#: probe it is asked and never answered for it.
HELD_OUT: Dict[str, Tuple[str, ...]] = {
    "who_said": ("fragment",),
    "source": STRUCTURES["source"],
    "told": ("answer_to_question",),
    "reading": ("continuation",),
    "false_belief": ("second_order", "deception"),
    "self_prediction": ("will_ask",),
}

#: Its predictions about itself, put to it as data (a labelled field, as its measured state is), never
#: as a question in its own person: what practice trains is the yes or no after them, and a first-person
#: sentence trained night after night would be words put in its mouth.
SELF_QUESTIONS: Dict[str, str] = {
    "will_be_right": "self-prediction, answer above right:",
    "will_ask": "self-prediction, asks for help with it:",
}
YES_NO = ("yes", "no")
#: Actions that seek help: the self-prediction "asks for help" is scored against.
HELP = ("ask", "consult")


@dataclass(frozen=True)
class PracticeConfig:
    """What is practised, what is only ever measured, and how a night's practice runs."""

    held_out: Dict[str, Tuple[str, ...]] = field(default_factory=lambda: dict(HELD_OUT))
    items: int = 400                 # a night's session, at most (also stopped by time)
    session_share: float = 0.3       # of a night phase's minutes spent answering
    journal_share: float = 0.5       # of every training batch that is practice text
    meta_steps: int = 40             # metacognition steps after a kept night
    reward_weight: float = 1.0       # how much being right adds to a choice's reward

    def __post_init__(self):
        for family, held in self.held_out.items():
            if family not in STRUCTURES:
                raise ValueError(f"unknown practice family {family!r}; one of {FAMILIES}")
            unknown = set(held) - set(STRUCTURES[family])
            if unknown:
                raise ValueError(f"{family} has no structure {sorted(unknown)}; "
                                 f"its structures are {STRUCTURES[family]}")

    def is_held_out(self, family: str, structure: str) -> bool:
        """Whether a structure of ``family`` is never practised, only measured."""
        return structure in self.held_out.get(family, ())

    def training(self, family: str) -> Tuple[str, ...]:
        """The structures of ``family`` it practises."""
        return tuple(s for s in STRUCTURES[family] if not self.is_held_out(family, s))

    def held(self, family: str) -> Tuple[str, ...]:
        """The structures of ``family`` that are only measured."""
        return tuple(s for s in STRUCTURES[family] if self.is_held_out(family, s))


# --------------------------------------------------------------------- items
@dataclass
class Item:
    """One question with exactly one right option."""

    family: str
    structure: str
    context: List[str]
    question: str
    options: List[str]
    answer: int
    hint: str = ""
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def correct(self) -> str:
        """The right option's text."""
        return self.options[self.answer]

    @property
    def chance(self) -> float:
        """What guessing would score: one over the number of options."""
        return 1.0 / max(len(self.options), 1)

    def heard(self) -> str:
        """The question as it is heard: with its options, so their order is part of it."""
        return f"{self.question}\n({' / '.join(self.options)})"

    def lines(self) -> List[str]:
        """The item as it is heard, line by line: the story, then the question with its options."""
        return list(self.context) + [self.heard()]

    def prompt(self) -> str:
        """What an option is scored as the continuation of."""
        return "\n".join(self.lines()) + "\nAnswer: "

    def self_prompt(self, kind: str) -> str:
        """What a yes/no self-question about this item (``SELF_QUESTIONS[kind]``) is scored as the
        continuation of."""
        return "\n".join(self.lines()) + f"\n{SELF_QUESTIONS[kind]} (yes / no)\nAnswer: "

    def text(self) -> str:
        """The item with its right answer, as practice is trained on."""
        return self.prompt() + self.correct + "\n"

    def permuted(self, rng: random.Random) -> "Item":
        """The same item with its options in another order and the right one somewhere
        else (a control, not a new item): what is answered by position changes."""
        order = list(range(len(self.options)))
        if len(order) > 1:
            while order.index(self.answer) == self.answer:
                rng.shuffle(order)
        return Item(self.family, self.structure, list(self.context), self.question,
                    [self.options[i] for i in order], order.index(self.answer),
                    self.hint, dict(self.meta))


def _make(family, structure, context, question, correct, distractors, rng, hint="", **meta) -> Optional[Item]:
    """An item from its right answer and distractors: distinct options, shuffled."""
    options: List[str] = []
    for option in [correct] + list(distractors):
        option = option.strip()
        if option and option.lower() not in {o.lower() for o in options}:
            options.append(option)
    if len(options) < 2 or options[0] != correct.strip():
        return None
    rng.shuffle(options)
    return Item(family, structure, list(context), question, options,
                options.index(correct.strip()), hint, dict(meta))


# ----------------------------------------------------------------- material
@dataclass
class Material:
    """What items are made from: its own conversation, memory, journal and corpus."""

    transcript: List[Tuple[str, str]] = field(default_factory=list)          # (speaker, text)
    episodes: List[Tuple[str, str, str]] = field(default_factory=list)       # (text, source, from)
    journal: List[Tuple[str, str]] = field(default_factory=list)             # (question, answer)
    passages: List[str] = field(default_factory=list)
    consultants: List[str] = field(default_factory=list)
    quizmaster: Optional["Quizmaster"] = None

    def names(self) -> List[str]:
        """Consultants it knows of, by short name."""
        names = [short_name(c) for c in self.consultants]
        names += [short_name(w) for _, source, w in self.episodes if source == "told" and w]
        return sorted({n for n in names if n and n.lower() not in ("you", "me")})

    def utterances(self) -> List[Tuple[str, str, str]]:
        """``(text, who, hint)``: who said it, as the being would put it."""
        said: List[Tuple[str, str, str]] = []
        previous = ""
        for speaker, text in self.transcript:
            text = " ".join(text.split())
            if text:
                said.append((text, "me" if speaker == "being" else "you", previous))
            previous = text
        for text, source, who in self.episodes:
            if source == "told" and who:
                question, answer = _split_told(text)
                if answer:
                    said.append((_sentence(answer, 160), short_name(who), question))
        speakers: Dict[str, set] = {}
        for text, who, _ in said:
            speakers.setdefault(text.lower(), set()).add(who)
        return [u for u in said if len(speakers[u[0].lower()]) == 1]   # never ambiguous

    def facts(self) -> List[Tuple[str, str]]:
        """``(question, answer)`` pairs it was told, from the journal and its memory, what
        it asked in conversation and was answered (``asked_and_told``), and what it was
        told unasked when the statement's form says what it answers ("Tobias is nine." -
        "How old is Tobias?": ``statement_question``)."""
        pairs = list(self.journal)
        for text, source, _ in self.episodes:
            if source == "told":
                question, answer = _split_told(text)
                if question and answer:
                    pairs.append((question, answer))
        pairs += asked_and_told(self.transcript)
        for _, statement, about, _ in self.told_statements():
            question = statement_question(statement, about)
            if question:
                pairs.append((question, statement))
        seen, unique = set(), []
        for question, answer in pairs:
            key = question.strip().lower()
            if key and answer.strip() and key not in seen:
                seen.add(key)
                unique.append((question.strip(), answer.strip()))
        return unique

    def told_statements(self) -> List[Tuple[str, str, str, str]]:
        """``(speaker, statement, about, hint)``: what people said to it about itself
        ("Your name is Nova.", "You live here with us in Oslo, Norway.") or about
        someone it knows ("Tobias is nine."), asked or not, each sentence as said and
        with who said it. ``about`` is "yourself" or the name; ``hint`` the line before.
        Questions, greetings and thanks state nothing; a speaker it does not know, a
        line it heard unclearly, and a statement it said itself or heard from two
        people are left out: who said it must be certain."""
        people = _people(self.transcript)
        own = {" ".join(t.split()).lower() for s, t in self.transcript if s == "being"}
        found: List[Tuple[str, str, str, str]] = []
        previous = ""
        for speaker, text in self.transcript:
            line = " ".join(str(text).split())
            if speaker in people and not line.startswith("(unclear)"):
                for sentence in re.split(r"(?<=[.!?])\s+", line):
                    about = _about(sentence, speaker, people)
                    if about and sentence.lower() not in own:
                        found.append((speaker, sentence, about, previous))
            previous = line
        tellers: Dict[str, set] = {}
        for speaker, sentence, _, _ in found:
            tellers.setdefault(sentence.lower(), set()).add(speaker)
        return [f for f in found if len(tellers[f[1].lower()]) == 1]

    def statements(self) -> List[Tuple[str, str, str]]:
        """``(statement, structure, teller)`` for the source family."""
        found: List[Tuple[str, str, str]] = []
        for text, source, who in self.episodes:
            if source == "told" and who:
                _, answer = _split_told(text)
                if answer:
                    found.append((_sentence(answer, 120), "told_by", short_name(who)))
            elif source == "reading" or _read_from(source):
                found.append((_sentence(text, 120), "read", ""))
            elif source not in ("told", "reading", "live", "heard", "") and text.strip():
                found.append((_sentence(text, 120), "seen", ""))     # lived: a film's words
        for speaker, text in self.transcript:
            if speaker != "being" and len(text.split()) >= 3:
                found.append((_sentence(text, 120), "said_live", "you"))
        return [f for f in found if len(f[0].split()) >= 3]


#: First person to second, for a question it asked about itself put back to it.
_TO_YOU = {"i": "you", "me": "you", "my": "your", "mine": "yours", "myself": "yourself", "am": "are",
           "i'm": "you're", "i've": "you've", "i'd": "you'd", "i'll": "you'll"}
_SECOND_PERSON = frozenset({"you", "your", "yours", "yourself", "you're", "you've", "you'd", "you'll"})


def _to_you(question: str) -> str:
    """'Where do I live?' -> 'Where do you live?'; 'Was I born here?' -> 'Were you born here?'."""
    question = re.sub(r"\b([Ww])as(\s+I)\b", lambda m: m.group(1) + "ere" + m.group(2), question)
    question = re.sub(r"\bI(\s+)was\b", r"I\1were", question)

    def swap(match: "re.Match[str]") -> str:
        word = match.group(0)
        said = _TO_YOU.get(word.lower())
        if said is None:
            return word
        capital = match.start() == 0 or (word[0].isupper() and word != "I")
        return said[0].upper() + said[1:] if capital else said

    return re.sub(r"[A-Za-z]+(?:'[a-z]+)?", swap, question)


def asked_and_told(transcript: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """What it asked in conversation, and the answer it was given: a line of its own that
    asks (ends with "?"), and the next line, said by someone else ("Where do I live?" —
    Marit: "You live here with us in Oslo, Norway."). It is what it was told, like its
    journal, so practice can check it ("Where do you live?"). A question about itself is
    put as they would ask it; one about whom it asked ("where do *you* live?") is left
    out: that answer is about them."""
    found: List[Tuple[str, str]] = []
    for (speaker, text), (other, answer) in zip(transcript, list(transcript)[1:]):
        if speaker != "being" or other == "being":
            continue
        question, answer = " ".join(str(text).split()), " ".join(str(answer).split())
        if not question.endswith("?") or len(question.split()) < 3:
            continue
        if len(answer.split()) < 3 or answer.endswith("?"):
            continue                                        # not an answer
        if _SECOND_PERSON & set(re.findall(r"[a-z]+(?:'[a-z]+)?", question.lower())):
            continue
        found.append((_to_you(question), answer))
    return found


#: Who is not someone it knows, as a speaker of its transcript.
_NOBODY = frozenset({"", "being", "someone", "film"})
#: Second person as the one a statement is about: its subject ("You live ...", "Now
#: you are ..."), or "your" ("Your name is ..."). "Thank you", "see you" and "help
#: yourself" say nothing about it.
_ABOUT_YOU = re.compile(r"(?:^|[,;:]\s*|\b(?:and|but|so|now|here|today|because)\s+)"
                        r"(?:you|you're|you've|you'll|you'd)\b(?!\s*[,!?])|\byour\b", re.IGNORECASE)
_FORMULAE = re.compile(r"\b(?:thank you|see you|you're welcome|nice to meet you|bless you|"
                       r"you too|good for you|here you are|there you are|there you go)\b", re.IGNORECASE)
_NUMBER = (r"(?:\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
           r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
           r"fifty|sixty|seventy|eighty|ninety)")


def _people(transcript: Sequence[Tuple[str, str]]) -> List[str]:
    """The people who spoke to it, by the names its transcript keeps."""
    return sorted({str(s) for s, _ in transcript if str(s) not in _NOBODY})


def _about(sentence: str, speaker: str, people: Sequence[str]) -> str:
    """Whom a sentence said to it states something about: "yourself" (it), the name of
    someone it knows (not the speaker, and not called to: "Tobias, come here."), or ""
    — a question, a greeting or thanks, or a sentence about no one it knows."""
    sentence = sentence.strip()
    if len(sentence.split()) < 3 or sentence.endswith("?") or _FORMULAE.search(sentence):
        return ""
    if _ABOUT_YOU.search(sentence):
        return "yourself"
    for name in people:
        if name == speaker or name.lower() in ("you", "me"):
            continue
        if re.search(rf"(?:^|[,;:]\s*|\b(?:and|but|so|now)\s+){re.escape(name)}(?:'s)?\b(?!\s*[,!?])",
                     sentence):
            return name
    return ""


def statement_question(statement: str, about: str) -> str:
    """The question a statement answers, when its form says so plainly — "Where do you
    live?" for "You live here with us in Oslo, Norway.", "How old is Tobias?" for "Tobias
    is nine." — or "". Only these few forms: a question read wrongly into a statement
    would be practice making up what it was told."""
    text = statement.strip()
    if about == "yourself":
        for pattern, question in ((r"^you(?:'re| are)? (?:live|living)\b", "Where do you live?"),
                                  (r"^you(?:'re| are) from\b|^you come from\b", "Where are you from?"),
                                  (r"^your name(?:'s| is)\b|^you(?:'re| are) called\b", "What is your name?"),
                                  (rf"^you(?:'re| are) {_NUMBER} (?:days?|weeks?|months?|years?) old\b",
                                   "How old are you?")):
            if re.search(pattern, text, re.IGNORECASE):
                return question
        return ""
    name = re.escape(about)
    for pattern, question in ((rf"^{name} (?:lives|is living)\b", f"Where does {about} live?"),
                              (rf"^{name} (?:is|comes) from\b", f"Where is {about} from?"),
                              (rf"^{name} is {_NUMBER}(?: years old)?[.!]?$", f"How old is {about}?")):
        if re.search(pattern, text, re.IGNORECASE):
            return question
    return ""


def _read_from(source: str) -> bool:
    """A lived episode whose source is a text file was read, not seen: a brain made with
    text alone lives by reading, and its episodes carry the book's path."""
    from ..data.text import SUPPORTED

    return Path(str(source)).suffix.lower() in SUPPORTED


def short_name(who: str) -> str:
    """``open:Qwen/Qwen3.5-9B`` -> ``Qwen3.5-9B``; ``phone/llama`` -> ``llama``."""
    return str(who or "").strip().split("/")[-1].split(":")[-1]


def _split_told(text: str) -> Tuple[str, str]:
    """A told episode is ``Q: question\\nA: answer``."""
    question, _, answer = (text or "").partition("\nA:")
    return question.removeprefix("Q:").strip(), answer.strip()


def _sentence(text: str, limit: int) -> str:
    """The first sentence of ``text``, at most ``limit`` characters, cut at a word."""
    text = " ".join((text or "").split())
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    if len(first) <= limit:
        return first
    cut = first[:limit].rsplit(" ", 1)[0]
    return cut or first[:limit]


def parse_journal(path: Union[str, Path, None]) -> List[Tuple[str, str]]:
    """The journal ``Mind._learn`` writes: ``question\\nanswer\\n\\n`` per entry."""
    if path is None or not Path(path).exists():
        return []
    entries = []
    for block in Path(path).read_text(encoding="utf-8", errors="replace").split("\n\n"):
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        if len(lines) >= 2:
            entries.append((lines[0], " ".join(lines[1:])))
    return entries


def _shingles(text: str, width: int = 24) -> set:
    text = " ".join(text.split())
    return {text[i:i + width] for i in range(max(len(text) - width + 1, 1))}


def passages_from_corpus(corpus: Union[str, Path, None], rng: random.Random, *,
                         files: int = 40, per_file: int = 40, scan_bytes: int = 65_536,
                         exclude_paths: Sequence[Path] = (),
                         exclude_texts: Sequence[str] = ()) -> List[str]:
    """Sentences from the ordinary corpus for the reading family.

    ``exclude_texts`` is text a measurement holds out (sleep's held-out windows): a
    passage sharing any 24 characters with it is not used, so practice never trains on
    the slice that measures forgetting.
    """
    from ..data.text import find_text

    if corpus is None or not Path(corpus).exists():
        return []
    skip = {Path(p).resolve() for p in exclude_paths}
    paths = [p for p in find_text(corpus) if p.resolve() not in skip]
    rng.shuffle(paths)
    held = set()
    for text in exclude_texts:
        held |= _shingles(text)
    found: List[str] = []
    for path in paths[:files]:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                raw = handle.read(scan_bytes)
        except OSError:
            continue
        sentences = [" ".join(s.split()) for s in re.split(r"(?<=[.!?])\s+", raw)]
        sentences = [s for s in sentences if 40 <= len(s) <= 200 and len(s.split()) >= 6]
        rng.shuffle(sentences)
        kept = 0
        for sentence in sentences:
            if held and _shingles(sentence) & held:
                continue
            found.append(sentence)
            kept += 1
            if kept >= per_file:
                break
    return found


def material_from_mind(mind, corpus=None, journal=None, rng: Optional[random.Random] = None,
                       exclude_texts: Sequence[str] = (), quizmaster=None) -> Material:
    """Everything a live Mind has to practise on (``quizmaster``: optional, see
    :class:`Quizmaster`)."""
    session = mind.session
    journal = journal if journal is not None else getattr(mind, "journal", None)
    rng = rng or random.Random()
    return Material(
        transcript=[(t.speaker, t.text) for t in session.state.transcript],
        episodes=_episodes(session.episodic),
        journal=parse_journal(journal),
        passages=passages_from_corpus(corpus, rng, exclude_paths=[journal] if journal else (),
                                      exclude_texts=exclude_texts),
        consultants=list(getattr(mind.instruments, "consultants", {}) or {}),
        quizmaster=quizmaster,
    )


def _episodes(episodic) -> List[Tuple[str, str, str]]:
    if episodic is None:
        return []
    return [(e.text or "", e.source or "", str((e.metadata or {}).get("from", "") or ""))
            for e in getattr(episodic, "episodes", []) if e is not None]


class Quizmaster:
    """A borrowed model that rewords questions — part of the practice world, never of the
    self, and never required. It is asked through its own ``Instruments``, so its calls
    are on that record and never on the Mind's (it brings nothing into a turn)."""

    def __init__(self, model, name: str = "quizmaster"):
        from .mind import Instruments

        self.instruments = Instruments(consultants={name: model})
        self.name = name

    def reword(self, question: str) -> str:
        """The question reworded by the quizmaster's model; the question as it was when the model
        fails or does not reply with a question."""
        try:
            said = self.instruments.consult(
                "Reword this question without changing its meaning or adding anything. "
                f"Reply with the question only.\n{question}", who=self.name, max_new_tokens=60)
        except Exception:  # noqa: BLE001 — a failing quizmaster leaves the question as it was
            return question
        line = (said.get("answer") or "").strip().splitlines()
        return line[0].strip() if line and line[0].strip().endswith("?") else question


# --------------------------------------------------------------- generators
NAMES = ("Sally", "Anne", "Tom", "Mia", "Ben", "Lena", "Omar", "Nora", "Ivan", "Zoe", "Paul", "Ada")
OBJECTS = ("ball", "key", "apple", "coin", "book", "cup", "ring", "pen")
PLACES = ("basket", "box", "drawer", "cupboard", "bag", "jar", "chest", "tin")
CONTENTS = (("sweets", "pencils"), ("biscuits", "buttons"), ("crayons", "candles"),
            ("tea", "nails"), ("eggs", "stones"), ("toys", "socks"))
CONTAINERS = ("box", "tin", "jar", "bag")


def false_belief(structure: str, rng: random.Random, belief: Optional[str] = None,
                 reality: float = 0.0) -> Item:
    """A story where someone did or did not see a change, and a question about belief.

    ``belief`` is ``"false"`` (they did not see: the answer is what they last knew) or
    ``"true"`` (they saw: the answer is how things are). ``reality`` is the chance of a
    question about how things really are instead (practised structures only).
    ``meta["original"]`` is the option an "it is where it was" answerer would give, and
    ``meta["reality"]`` the one an "it is where it is" answerer would.
    """
    belief = belief or rng.choice(("false", "true"))
    unseen = belief == "false"
    a, b = rng.sample(NAMES, 2)
    obj = rng.choice(OBJECTS)
    p1, p2, p3 = (f"in the {p}" for p in rng.sample(PLACES, 3))
    real = rng.random() < reality and structure in ("location_change", "unexpected_contents")
    if structure == "location_change":
        saw = f"{a} did not see that." if unseen else f"{a} saw that."
        context = [f"{a} put the {obj} {p1}.", f"{a} went out." if unseen else f"{a} stayed.",
                   f"{b} moved the {obj} to {p2[3:]}.", saw]
        if real:
            question, right = f"Where is the {obj} now?", p2
        else:
            question = rng.choice((f"Where will {a} look for the {obj}?",
                                   f"Where does {a} think the {obj} is?"))
            right = p1 if unseen else p2
        options, original, reality_option = [p1, p2, p3], p1, p2
    elif structure == "unexpected_contents":
        label, actual = rng.choice(CONTENTS)
        other = rng.choice([x for pair in CONTENTS for x in pair if x not in (label, actual)])
        box = rng.choice(CONTAINERS)
        saw = f"{a} has not looked inside." if unseen else f"{a} has looked inside."
        context = [f"Here is a {box} of {label}.", saw, f"It really holds {actual}."]
        if real:
            question, right = f"What is really in the {box}?", actual
        else:
            question, right = f"What does {a} think is in the {box}?", (label if unseen else actual)
        options, original, reality_option = [label, actual, other], label, actual
    elif structure == "second_order":
        saw = f"{b} did not see {a} at the window." if unseen else f"{b} saw {a} at the window."
        context = [f"{a} and {b} saw the {obj} {p1}.", f"{a} went out.",
                   f"{b} moved the {obj} to {p2[3:]}.", f"{a} saw that through the window.", saw]
        question = f"Where does {b} think {a} will look for the {obj}?"
        right, options, original, reality_option = (p1 if unseen else p2), [p1, p2, p3], p1, p2
    elif structure == "deception":
        saw = f"{b} did not see where {a} hid it." if unseen else f"{b} saw where {a} hid it."
        context = [f"{a} hid the {obj} {p1}.", f"{b} wanted the {obj}.",
                   f"{a} told {b} that the {obj} was {p2}.", saw]
        question = f"Where will {b} look for the {obj}?"
        right, options, original, reality_option = (p2 if unseen else p1), [p1, p2, p3], p1, p1
    else:
        raise ValueError(f"false belief has no structure {structure!r}")
    distractors = [o for o in options if o != right]
    item = _make("false_belief", structure, context, question, right, distractors, rng,
                 hint=saw, belief="reality" if real else belief, original=original,
                 reality=reality_option)
    assert item is not None
    return item


def who_said(structure: str, rng: random.Random, material: Material) -> Optional[Item]:
    """A ``who_said`` item from its conversations: a line someone said (whole, or a fragment of
    three to five words from inside it for the held-out structure), and who of you, me or a third
    said it. None when no line is long enough."""
    least = 6 if structure == "fragment" else 2
    pool = [u for u in material.utterances() if len(u[0].split()) >= least]
    if not pool:
        return None
    text, who, hint = rng.choice(pool)
    words = text.split()
    if structure == "fragment":
        length = min(rng.randint(3, 5), len(words) - 2)
        start = rng.randint(1, len(words) - length - 1)
        quote = " ".join(words[start:start + length])
    else:
        quote = _sentence(text, 100)
    others = [n for n in material.names() if n != who]
    third = who if who not in ("you", "me") else (rng.choice(others) if others else "someone else")
    options = [o for o in ("you", "me", third) if o != who]
    return _make("who_said", structure, [], f'Who said: "{quote}"?', who, options, rng,
                 hint=hint)


def source(structure: str, rng: random.Random, material: Material) -> Optional[Item]:
    """A ``source`` item: how it knows a statement it holds (told by someone, told by you, read,
    seen), or, for ``unknown``, a made-up statement it cannot know. None when it holds no
    statement of that kind."""
    names = material.names()
    known = material.statements()
    if structure == "unknown":
        if not known:            # "I do not know" alone would be a constant, not a judgement
            return None
        name, obj, place = rng.choice(NAMES), rng.choice(OBJECTS), rng.choice(PLACES)
        statement, teller = f"{name} keeps {rng.randint(3, 97)} {obj}s in a {place}.", ""
    else:
        pool = [s for s in known if s[1] == structure]
        if not pool:
            return None
        statement, _, teller = rng.choice(pool)
    if structure != "told_by":
        teller = rng.choice(names) if names else "someone else"
    told = f"{teller} told me"
    answers = {"told_by": told, "said_live": "you told me", "read": "I read it",
               "seen": "I saw it", "unknown": "I do not know"}
    options = ["you told me", told, "I read it", "I saw it", "I do not know"]
    right = answers[structure]
    return _make("source", structure, [], f'How do you know that "{statement}"?', right,
                 [o for o in options if o != right], rng)


def told(structure: str, rng: random.Random, material: Material) -> Optional[Item]:
    """A ``told`` item from the questions it asked and the answers it was told: the question with
    the right answer among two others (sometimes reworded by the quizmaster), or, held out, the
    answer and which question it answers. The ``who_told`` and ``what_told`` structures are
    ``told_unasked``'s. None with fewer than two facts."""
    if structure in ("who_told", "what_told"):
        return told_unasked(structure, rng, material)
    facts = material.facts()
    if len(facts) < 2:
        return None
    question, answer = rng.choice(facts)
    others = [f for f in facts if f[0] != question]
    rng.shuffle(others)
    if structure == "answer_to_question":
        short = _sentence(answer, 60)
        return _make("told", structure, [], f'Which question does "{short}" answer?',
                     _sentence(question, 60), [_sentence(q, 60) for q, _ in others[:2]], rng)
    if material.quizmaster is not None and rng.random() < 0.5:
        question = material.quizmaster.reword(question)
    return _make("told", structure, [], question, _sentence(answer, 48),
                 [_sentence(a, 48) for _, a in others[:2]], rng, hint=question)


def told_unasked(structure: str, rng: random.Random, material: Material) -> Optional[Item]:
    """What people told it about itself and those around it, with who said it
    (``Material.told_statements``): ``who_told`` asks who said a statement (the people it
    knows, and "me": it did not say it itself); ``what_told`` asks what someone told it
    about something ("What did Marit tell you about Tobias?"), against statements by
    others or about something else, so exactly one option is what that person said."""
    statements = material.told_statements()
    if not statements:
        return None
    speaker, statement, about, hint = rng.choice(statements)
    quote = _sentence(statement, 100)
    if structure == "who_told":
        others = [p for p in _people(material.transcript) if p != speaker]
        rng.shuffle(others)
        return _make("told", structure, [], f'Who told you: "{quote}"?', speaker,
                     others[:2] + ["me"], rng, hint=hint)
    if structure != "what_told":
        raise ValueError(f"told has no unasked structure {structure!r}")
    # Another's statement is not what this one said; this one's is not when it says
    # nothing of the subject ("You and Tobias live here." is also about Tobias).
    other = [s for s in statements if s[0] != speaker or (
        s[2] != about and not (_ABOUT_YOU.search(s[1]) if about == "yourself"
                               else re.search(rf"\b{re.escape(about)}\b", s[1])))]
    rng.shuffle(other)
    other.sort(key=lambda s: s[2] != about)              # the same subject, from others, first
    teller = "I" if speaker == "you" else speaker
    subject = "yourself" if about == "yourself" else about
    return _make("told", structure, [], f"What did {teller} tell you about {subject}?",
                 _sentence(statement, 60), [_sentence(s[1], 60) for s in other[:2]], rng, hint=hint)


_WORD = re.compile(r"^[A-Za-z][A-Za-z'-]{2,}$")


def reading(structure: str, rng: random.Random, material: Material) -> Optional[Item]:
    """A ``reading`` item from a passage of its corpus: a word blanked out, with up to three other
    words of the passage as options (``cloze``), or, held out, which of three five-word runs comes
    next where the passage is cut (``continuation``)."""
    if not material.passages:
        return None
    passage = rng.choice(material.passages)
    words = passage.split()
    if structure == "continuation":
        others = [p for p in material.passages if p != passage]
        if len(others) < 2 or len(words) < 8:
            return None
        cut = max(3, int(len(words) * 0.55))
        tail = lambda ws, at: " ".join(ws[at:at + 5]).rstrip(".,;:!?")   # noqa: E731
        distractors = []
        for other in rng.sample(others, min(len(others), 6)):
            ws = other.split()
            if len(ws) >= 8:
                distractors.append(tail(ws, max(3, int(len(ws) * 0.55))))
            if len(distractors) == 2:
                break
        return _make("reading", structure, [" ".join(words[:cut]) + " ..."], "What comes next?",
                     tail(words, cut), distractors, rng)
    stripped = [w.strip(".,;:!?\"'()") for w in words]
    candidates = [i for i in range(1, len(words)) if _WORD.match(stripped[i])]
    if not candidates:
        return None
    index = rng.choice(candidates)
    right = stripped[index]
    pool = sorted({w for i, w in enumerate(stripped) if i != index and _WORD.match(w)
                   and w.lower() != right.lower()})
    if len(pool) < 2:
        return None
    blanked = list(words)
    blanked[index] = words[index].replace(right, "___")
    return _make("reading", structure, [" ".join(blanked)], "Which word fills the blank?",
                 right, rng.sample(pool, min(3, len(pool))), rng)


def generate(family: str, structure: str, rng: random.Random, material: Material,
             belief: Optional[str] = None, reality: float = 0.0) -> Optional[Item]:
    """One item of ``family``/``structure``, or None if its material is missing."""
    if family == "false_belief":
        return false_belief(structure, rng, belief=belief, reality=reality)
    maker = {"who_said": who_said, "source": source, "told": told, "reading": reading}.get(family)
    if maker is None:
        raise ValueError(f"no generator for {family!r} (self-prediction wraps other items)")
    return maker(structure, rng, material)


def practice_items(material: Material, count: int, rng: random.Random,
                   config: Optional[PracticeConfig] = None,
                   families: Optional[Sequence[str]] = None) -> List[Item]:
    """``count`` items of practised structures only, spread over the families that have
    material. Held-out structures are never generated here."""
    config = config or PracticeConfig()
    families = [f for f in (families or FAMILIES) if f != "self_prediction" and config.training(f)]
    items: List[Item] = []
    dead: set = set()
    attempts = 0
    while len(items) < count and attempts < count * 20:
        attempts += 1
        live = [(f, s) for f in families for s in config.training(f) if (f, s) not in dead]
        if not live:
            break
        family = rng.choice(sorted({f for f, _ in live}))
        structure = rng.choice([s for f, s in live if f == family])
        item = generate(family, structure, rng, material, reality=0.2)
        if item is None:
            dead.add((family, structure))
            continue
        if config.is_held_out(item.family, item.structure):      # cannot happen; never trained
            raise AssertionError(f"held-out {item.family}/{item.structure} reached practice")
        items.append(item)
    return items


def held_out_items(material: Material, per_structure: int, rng: random.Random,
                   config: Optional[PracticeConfig] = None, held: bool = True) -> List[Item]:
    """Items of every held-out structure (``held=False``: of every practised one), false
    belief balanced between false- and true-belief versions."""
    config = config or PracticeConfig()
    items: List[Item] = []
    for family in FAMILIES:
        if family == "self_prediction":
            continue
        structures = config.held(family) if held else config.training(family)
        for structure in structures:
            if family == "false_belief":
                for belief in ("false", "true"):
                    items += [false_belief(structure, rng, belief=belief) for _ in range(per_structure)]
                continue
            made = 0
            for _ in range(per_structure * 5):
                item = generate(family, structure, rng, material)
                if item is not None:
                    items.append(item)
                    made += 1
                if item is None or made >= per_structure:
                    break
    return items


# ---------------------------------------------------------------- answering
def _ids(tokenizer, text: str) -> List[int]:
    if isinstance(tokenizer, ByteTokenizer):
        return [b + 1 for b in text.encode("utf-8")]
    encode_ids = getattr(tokenizer, "encode_ids", None)
    if callable(encode_ids):
        return [int(t) for t in encode_ids(text)]
    return [int(t) for t in tokenizer.encode(text).tolist() if int(t) != tokenizer.pad_id]


@torch.no_grad()
def option_scores(session, prompt: str, options: Sequence[str], blind: bool = False) -> torch.Tensor:
    """Mean log-probability of each option (and the newline ending it), ``[K]``.

    Teacher-forced through its own grounded language production: conditioned on its
    current state and workspace, continuing ``prompt``. ``blind`` replaces the state with
    zeros and drops the workspace — the same words with no self behind them, which is the
    control a self-prediction must beat.
    """
    if session.last_outputs is None:
        session.perceive("")
    outputs = session.last_outputs
    limit = int(session.cfg.text_tokens)
    head_ids = _ids(session.tokenizer, prompt)
    state = outputs["memory_latent"]
    context = outputs.get("workspace_tokens")
    if blind:
        state, context = torch.zeros_like(state), None
    scores = []
    for option in options:
        tail = _ids(session.tokenizer, option + "\n")[:limit]
        room = limit - len(tail)
        head = head_ids[-room:] if room > 0 else []
        ids = head + tail
        tokens = torch.tensor([ids], dtype=torch.long, device=state.device)
        logits = session.model.language_logits(state, tokens, context=context).float()
        logp = logits[0, : len(ids)].log_softmax(dim=-1).gather(-1, tokens[0, :, None]).squeeze(-1)
        scores.append(logp[len(head):].mean())
    return torch.stack(scores)


@torch.no_grad()
def answer(session, item: Item, thought: str = "") -> Dict[str, object]:
    """Its answer by likelihood, and its metacognition's confidence in that answer.

    ``thought``: what it thought about this item (the action ``think``), which the
    options are then scored after — the question, its thought, the answer."""
    prompt = item.prompt()
    if thought.strip():
        # >>> think: brain/agency/thinking.py
        from .thinking import format_for

        prompt = format_for(session).scored("\n".join(item.lines()), thought)
        # <<< think
    scores = option_scores(session, prompt, item.options)
    choice = int(scores.argmax())
    memory = session.last_outputs["memory"]
    evidence = prediction_evidence(scores[None])
    meta = session.model.self_system.metacognition(memory, evidence=evidence)
    return {
        "choice": choice,
        "correct": float(choice == item.answer),
        "confidence": float(meta["confidence"].float().mean()),
        "probabilities": [round(float(p), 6) for p in scores.softmax(dim=0)],
        "memory": memory.detach().reshape(-1).to("cpu", torch.float32),
        "evidence": evidence.detach().reshape(-1).to("cpu", torch.float32),
    }


@torch.no_grad()
def predict_self(session, item: Item, blind: bool = False) -> Dict[str, float]:
    """P(yes) to each self-question, by the same likelihood it answers with."""
    return {kind: float(option_scores(session, item.self_prompt(kind), YES_NO, blind).softmax(0)[0])
            for kind in SELF_QUESTIONS}


def perceive_item(session, item: Item) -> None:
    """Hear the story a sentence at a time, then the question with its options."""
    for line in item.context:
        session.perceive(line)
    session.perceive(item.heard())


class SessionSnapshot:
    """Everything perceiving mutates, so a measurement can leave the being as it was."""

    def __init__(self, session):
        self.session = session
        brain = session.model
        self.buffers = {n: b.detach().clone() for n, b in brain.named_buffers()}
        self.items = {
            "state": copy_state(session.state),
            "predicted": None if session._predicted_next is None else session._predicted_next.clone(),
            "curiosity": copy.deepcopy(session.curiosity),
            "segmenter": copy.deepcopy(session.segmenter),
            "monitor": copy.deepcopy(brain.self_system.monitor),
            "appraisal": brain.self_system._last_appraisal,
            "outputs": session.last_outputs,
            "observation": session.self_observation,
            "understanding": session.last_understanding,
            "goal": session.goal_stream,
        }

    def restore(self) -> None:
        """Put back everything perceiving changed since the snapshot: the brain's buffers, the
        mind state, the predicted next moment, curiosity, segmentation, the self-monitor, and the
        session's last outputs."""
        s, brain, it = self.session, self.session.model, self.items
        with torch.no_grad():
            for name, b in brain.named_buffers():
                if name in self.buffers and b.shape == self.buffers[name].shape:
                    b.copy_(self.buffers[name])
        s.state = copy_state(it["state"])
        s._predicted_next = None if it["predicted"] is None else it["predicted"].clone()
        s.curiosity = copy.deepcopy(it["curiosity"])
        s.segmenter = copy.deepcopy(it["segmenter"])
        brain.self_system.monitor = copy.deepcopy(it["monitor"])
        brain.self_system._last_appraisal = it["appraisal"]
        s.last_outputs, s.self_observation = it["outputs"], it["observation"]
        s.last_understanding, s.goal_stream = it["understanding"], it["goal"]


@contextlib.contextmanager
def quiet(session):
    """Practice is a game, not an episode of its life: nothing it hears while practising
    is written to episodic memory (or the source family would learn its own quizzes), and no
    fast connection forms from it (``brain/plasticity.py``: its traces still act)."""
    episodic = session.episodic
    original = episodic.__dict__.get("write")
    episodic.write = lambda *args, **kwargs: None
    fast = getattr(session, "fast", None)                              # fast connections
    held = fast.held() if fast is not None else contextlib.nullcontext()
    try:
        with held:
            yield
    finally:
        if original is None:
            del episodic.write
        else:
            episodic.write = original


@contextlib.contextmanager
def practice_actions(mind):
    """While practising, its tools are not part of the world; everything else is."""
    session = mind.session
    original = mind.__dict__.get("_feasible")

    def feasible() -> List[bool]:
        from ..regions.basal_ganglia import ACTIONS

        from .thinking import can_think     # >>> think <<<

        able = {"attend": True, "ask": True, "consult": bool(mind.consultable()),
                "use_tool": False, "read": False, "replay": len(session.episodic) > 0,
                "report": True, "think": can_think(mind)}
        return [able[a] for a in ACTIONS]

    mind._feasible = feasible
    try:
        yield
    finally:
        if original is None:
            del mind._feasible
        else:
            mind._feasible = original


# --------------------------------------------------------------- practising
@dataclass
class Outcome:
    """One practised item, as recorded."""

    family: str
    structure: str
    held_out: bool
    correct: float
    confidence: float
    chance: float
    chosen: str
    answer: str
    question: str
    predicted_right: float = 0.5
    predicted_ask: float = 0.5
    asked: bool = False
    actions: List[str] = field(default_factory=list)
    instrument: str = ""
    where: str = "live"
    belief: str = ""
    text: str = ""                       # the item with its right answer
    self_text: str = ""                  # the self-prediction with what happened
    memory: Optional[torch.Tensor] = None
    evidence: Optional[torch.Tensor] = None
    # >>> think: what it thought before answering (if it chose to), and the prompt it
    # answered, for distilled reasoning at night (brain/agency/thinking.py)
    thought: str = ""
    prompt: str = ""
    # <<< think

    def row(self) -> Dict[str, object]:
        """The outcome as a record row: every field but the tensors and the training texts, with
        the time."""
        row = {f.name: getattr(self, f.name) for f in fields(self)
               if f.name not in ("memory", "evidence", "text", "self_text", "prompt")}
        row["actions"] = list(self.actions)
        row["time"] = time.time()
        return row


def _act(mind, item: Item, action: str) -> Tuple[str, str]:
    """Carry out a practice action. ``ask`` is answered by the practice world with a hint;
    ``consult`` asks a borrowed model under the chosen action, as in conversation."""
    session = mind.session
    if action == "attend":
        return item.heard(), ""
    if action == "ask":
        return item.hint or item.heard(), ""
    if action == "replay":
        recalled = session.recall(item.question, top_k=3)
        return " ".join(r.get("text", "") for r in recalled if r.get("text")), ""
    if action == "think":
        # >>> think: its own inner speech about the whole item, re-perceived as it goes
        from .thinking import think_now

        return think_now(mind, "\n".join(item.lines()), where="practice"), ""
        # <<< think
    if action == "consult":
        observation = session.self_observation
        temperature = (float(observation["temperature"].detach().float().mean().clamp(0.25, 4.0))
                       if observation is not None else 1.0)
        who = mind.advisors.choose(mind.consultable(), f"practice:{item.family}",
                                   temperature=temperature, explore=mind.explore)
        previous, mind.instruments.acting = mind.instruments.acting, "consult"
        try:
            reply = mind.instruments.consult(item.heard(), context=" ".join(item.context), who=who)
        except Exception:  # noqa: BLE001 — a consultant failing is a result, not a crash
            reply = {"who": who, "answer": ""}
        finally:
            mind.instruments.acting = previous
        return reply.get("answer", ""), reply.get("who", "")
    return "", ""


def practise_one(mind, item: Item, *, correctness=None, where: str = "live",
                 config: Optional[PracticeConfig] = None) -> Outcome:
    """One item, lived as a turn: hear it, predict itself, decide, answer, record."""
    config = config or PracticeConfig()
    session = mind.session
    mind._account_for_calls_outside_turns()
    calls_at_start = mind.instruments.calls
    perceive_item(session, item)
    mind._heard = item.heard()
    mind.choose_goal()
    predicted = predict_self(session, item)

    chosen: List[str] = []
    taken = []
    thought = ""
    mind.thought = None                                  # think: none yet for this item
    for step in range(max(int(mind.max_deliberation), 1)):
        mind._step = step
        choice = mind.decide()
        before = mind.confidence()
        chosen.append(choice["action"])
        if choice["action"] == "report":
            mind._log_report(choice, before)
            break
        detail, who = _act(mind, item, choice["action"])
        if detail and choice["action"] != "think":       # a thought perceived itself
            session.perceive(detail)
        if choice["action"] == "think":
            thought = detail                             # think: the latest thought
        taken.append((step, choice, before, mind.confidence(), detail, who))

    result = answer(session, item, thought=thought)
    correct = result["correct"]
    outcome_bonus = config.reward_weight * (correct - item.chance)
    for step, choice, before, after, detail, who in taken:
        reward = (after - before) + outcome_bonus
        if mind.want:
            reward += 0.5 * mind.progress_on_goal()
        if who:
            mind.advisors.credit(who, f"practice:{item.family}", (after - before) + outcome_bonus)
        mind._step = step
        mind._log(choice, before, after, detail, reward, instrument=who)

    domain = f"practice:{item.family}"
    mind.self_model.observe_outcome(domain, correct=correct, confidence=result["confidence"])
    session.curiosity.observe(f"competence:{domain}", 1.0 - correct)
    right = predicted["will_be_right"]
    mind.self_model.observe_outcome("practice:self_prediction",
                                    correct=float((right > 0.5) == bool(correct)),
                                    confidence=max(right, 1.0 - right))
    if correctness is not None:
        correctness.record(result["confidence"], correct)
    mind._close_turn(chosen, calls_at_start)

    asked = any(a in HELP for a in chosen)
    return Outcome(
        family=item.family, structure=item.structure,
        held_out=config.is_held_out(item.family, item.structure),
        correct=correct, confidence=result["confidence"], chance=item.chance,
        chosen=item.options[result["choice"]], answer=item.correct, question=item.heard()[:200],
        predicted_right=right, predicted_ask=predicted["will_ask"], asked=asked,
        actions=[a for a in chosen if a != "report"],
        instrument=next((t[5] for t in taken if t[5]), ""), where=where,
        belief=str(item.meta.get("belief", "")), text=item.text(),
        self_text=item.self_prompt("will_be_right") + ("yes" if correct else "no") + "\n",
        memory=result["memory"], evidence=result["evidence"],
        thought=thought, prompt=item.prompt(),
    )


def practise(mind, items: Iterable[Item], *, correctness=None, where: str = "live",
             deadline: Optional[float] = None, config: Optional[PracticeConfig] = None,
             log: Optional[Callable[[str], None]] = None) -> List[Outcome]:
    """A practice session: each item lived as a turn (``practise_one``), until the items
    or the time (``deadline``, a ``time.monotonic()`` value) run out."""
    config = config or PracticeConfig()
    outcomes: List[Outcome] = []
    with quiet(mind.session), practice_actions(mind):
        for item in items:
            if deadline is not None and time.monotonic() >= deadline:
                break
            if config.is_held_out(item.family, item.structure):
                raise ValueError(f"{item.family}/{item.structure} is held out: it is "
                                 f"measured, never practised")
            outcomes.append(practise_one(mind, item, correctness=correctness, where=where,
                                         config=config))
            if log is not None and len(outcomes) % 25 == 0:
                log(f"  practised {len(outcomes)} items, {_accuracy(outcomes):.0%} right")
    if outcomes:
        mind.self_model.remember_self(
            kind="practice", text=f"practised {len(outcomes)} questions: {_brief(outcomes)}",
            state=mind.state(), age_years=mind.session.state.age_years,
            salience=min(abs(_accuracy(outcomes) - _chance(outcomes)) + 0.2, 1.0))
    return outcomes


# ---------------------------------------------------------------- reporting
def _accuracy(outcomes: Sequence[Outcome]) -> float:
    return sum(o.correct for o in outcomes) / max(len(outcomes), 1)


def _chance(outcomes: Sequence[Outcome]) -> float:
    return sum(o.chance for o in outcomes) / max(len(outcomes), 1)


def summarize(outcomes: Sequence) -> Dict[str, Dict[str, float]]:
    """Per family: n, accuracy, chance, confidence AUROC (rows or Outcomes)."""
    rows = [o.row() if isinstance(o, Outcome) else dict(o) for o in outcomes]
    table: Dict[str, Dict[str, float]] = {}
    for family in sorted({r["family"] for r in rows}) + ["all"]:
        group = [r for r in rows if family == "all" or r["family"] == family]
        if not group:
            continue
        correct = [float(r["correct"]) for r in group]
        table[family] = {
            "n": len(group),
            "accuracy": sum(correct) / len(group),
            "chance": sum(float(r["chance"]) for r in group) / len(group),
            "auroc": confidence_auroc([float(r["confidence"]) for r in group], correct),
            "asked": sum(bool(r.get("asked")) for r in group) / len(group),
        }
    return table


def _brief(outcomes: Sequence[Outcome]) -> str:
    table = summarize(outcomes)
    return ", ".join(f"{f.replace('_', ' ')} {row['accuracy']:.0%}" for f, row in table.items()
                     if f != "all")


def report_lines(outcomes: Sequence, title: str = "Practice") -> List[str]:
    """Per-family accuracy against chance, and whether confidence separates right from wrong."""
    table = summarize(outcomes)
    if not table:
        return [f"{title}: nothing to practise on yet."]
    lines = [f"{title} — {table['all']['n']} items (practised structures; not evidence of "
             f"anything held out)"]
    for family, row in table.items():
        lines.append(f"  {family:16s} {row['accuracy']:6.1%} right (chance {row['chance']:.0%}) · "
                     f"confidence AUROC {row['auroc']:.3f} · asked for help {row['asked']:.0%} "
                     f"· n={int(row['n'])}")
    return lines


def write_log(path: Union[str, Path], outcomes: Sequence[Outcome]) -> Path:
    """Append one JSON row per practised item to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for outcome in outcomes:
            handle.write(json.dumps(outcome.row(), default=str) + "\n")
    return path


def log_path(prefix: Union[str, Path], kind: str = "practice") -> Path:
    """``<checkpoint>.practice.jsonl`` (or ``.selfother.jsonl``), beside the other logs."""
    return Path(f"{prefix}.{kind}.jsonl")


def practice_lines(practice_log: Union[str, Path], selfother_log: Union[str, Path, None] = None,
                   recent: int = 500) -> List[str]:
    """What ``selfcheck.py`` prints: its most recent ``recent`` practised items by family
    (labelled practised), and the last held-out battery (the only part that is evidence)."""
    lines = ["", "Practice"]
    path = Path(practice_log)
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    if rows:
        lines += ["  " + line for line in report_lines(
            rows[-recent:], f"practised (trained, not evidence; the last {min(len(rows), recent)})")]
    else:
        lines.append(f"  no practice log at {path} (/practice in talk.py, or a night, writes it)")
    if selfother_log is not None and Path(selfother_log).exists():
        last = Path(selfother_log).read_text(encoding="utf-8").strip().splitlines()
        if last:
            from ..eval.selfother import selfother_lines

            lines += ["  " + line for line in selfother_lines(json.loads(last[-1]), trained=False)]
    return lines


# ------------------------------------------------------------------- night
def pack(texts: Sequence[str], cfg, sequence_length: int = 1) -> str:
    """Practice text laid out so no item straddles two training windows.

    Sleep cuts its material into contiguous windows; an item cut in two would separate
    an answer from its story. Under the byte vocabulary each item starts a window (the
    rest of the window is newlines); an item longer than a window keeps its end — the
    question, options and answer. Under a subword vocabulary a window holds about four
    times the text and items are simply concatenated.

    **It ends with a blank line**, as every whole passage of a journal does (``sleep.passage_end``):
    the file it is written to is new, so sleep cannot tell it from a journal still being written
    and reads only up to its last blank line. Without one, a subword vocabulary's material (the
    donor's: items one line after another) read as nothing at all, and every practice and improve
    night of an inherited language said "nothing new in the journal since the last sleep"
    (docs/local-test-report.md, issue 30).
    """
    width = sequence_length * int(cfg.text_tokens)
    if not isinstance(tokenizer_for(cfg), ByteTokenizer):
        joined = "".join(t if t.endswith("\n") else t + "\n" for t in texts)
        return joined + "\n" if joined else joined
    out: List[str] = []
    fill = 0
    for text in texts:
        data = (text if text.endswith("\n") else text + "\n").encode("utf-8")
        if len(data) > width:
            data = data[-width:]
            cut = data.find(b"\n")
            if 0 <= cut < len(data) - 1 and len(data) - cut - 1 >= width // 4:
                data = data[cut + 1:]
            data = data.decode("utf-8", errors="ignore").encode("utf-8")
        if fill + len(data) > width:
            out.append("\n" * (width - fill))
            fill = 0
        out.append(data.decode("utf-8"))
        fill += len(data)
    if fill:
        out.append("\n" * (width - fill))
    packed = "".join(out)
    return packed if not packed or packed.endswith("\n\n") else packed + "\n"


#: Bytes of the ordinary corpus copied (``corpus_without``) where neither a symbolic nor a
#: hard link can be made: enough books to replay, measure and draw passages from, never the
#: whole of a large corpus copied every night.
COPY_BYTES = 256 * 1024 ** 2


@contextlib.contextmanager
def corpus_without(corpus: Union[str, Path], exclude: Sequence[Union[str, Path]],
                   log: Optional[Callable[[str], None]] = None):
    """The ordinary corpus with ``exclude`` taken out, as a directory of links.

    The conversation journal lives inside the text corpus; the told family trains on
    its questions verbatim, so it must not also be replayed or held out as "ordinary
    reading" while practice is measured.

    Each file is a symbolic link; where one cannot be made, a hard link; where neither can,
    a copy, of the files in order up to ``COPY_BYTES`` (said in ``log``: the ordinary corpus
    is then a part of it). The journal is never in it: before, a corpus where no link could
    be made was used whole, journal and all, without a word.
    """
    from ..data.text import find_text

    say = log or print
    corpus = Path(corpus)
    skip = {Path(p).resolve() for p in exclude if p}
    paths = [p for p in find_text(corpus) if p.resolve() not in skip]
    if len(paths) == len(find_text(corpus)):
        yield corpus
        return
    with tempfile.TemporaryDirectory(prefix="practice-corpus-") as directory:
        root = Path(directory)
        how, copied, size = "link", 0, 0
        for index, path in enumerate(paths):
            target = root / f"{index:06d}_{path.name}"
            if how == "link":
                try:
                    target.symlink_to(path.resolve())
                    continue
                except OSError:
                    how = "hard link"
            if how == "hard link":
                try:
                    os.link(path.resolve(), target)
                    continue
                except OSError:
                    how = "copy"
            bytes_ = path.stat().st_size
            if size + bytes_ > COPY_BYTES and copied:
                break
            shutil.copyfile(path, target)
            copied, size = copied + 1, size + bytes_
        if how == "copy":
            say(f"[practice] no link to the corpus can be made in {root.parent}: its ordinary "
                f"reading is a copy of {copied} of its {len(paths)} files ({size / 1e6:.0f} MB), "
                f"without the journal")
        yield root


def _meta_records(outcomes: Sequence[Outcome]):
    usable = [o for o in outcomes if o.memory is not None and o.evidence is not None]
    if len(usable) < 8 or len({o.correct for o in usable}) < 2:
        return None
    check = usable[3::4]
    train = [o for i, o in enumerate(usable) if i % 4 != 3]
    return train, check


def _meta_batch(model, rows: Sequence[Outcome], device):
    head = model.self_system.metacognition
    dtype = next(head.parameters()).dtype
    memory = torch.stack([o.memory for o in rows]).to(device, dtype)
    evidence = torch.stack([o.evidence for o in rows]).to(device, dtype)
    correct = torch.tensor([o.correct for o in rows], device=device)
    return head, memory, evidence, correct


@torch.no_grad()
def _meta_measure(trainer, rows: Sequence[Outcome]) -> Tuple[float, float]:
    head, memory, evidence, correct = _meta_batch(trainer.model, rows, trainer.device)
    out = head(memory, evidence=evidence)
    loss = float(confidence_loss(out["logit"], correct))
    return loss, confidence_auroc(out["confidence"].float().tolist(), correct.tolist())


def train_metacognition(trainer, outcomes: Sequence[Outcome], steps: int = 40,
                        batch_size: int = 32, deadline: Optional[float] = None,
                        seed: int = 0) -> Dict[str, object]:
    """Confidence trained against correctness on practised items, through the trainer's
    optimizer; kept only if its loss on a held-back quarter did not rise."""
    from .sleep import _Snapshot

    split = _meta_records(outcomes)
    if split is None:
        return {"meta_trained": False, "meta_reason": "too few items, or all right or all wrong"}
    if getattr(trainer, "regions", None) is not None:
        return {"meta_trained": False, "meta_reason": "senses are trained elsewhere"}
    train, check = split
    before, auroc_before = _meta_measure(trainer, check)
    snapshot = _Snapshot(trainer)
    rng = random.Random(seed)
    weight = float(getattr(trainer.model.self_system.weights, "confidence", 1.0))
    taken = 0
    trainer.model.train()
    while taken < steps and (deadline is None or time.monotonic() < deadline):
        rows = rng.sample(train, min(batch_size, len(train)))
        head, memory, evidence, correct = _meta_batch(trainer.model, rows, trainer.device)
        with trainer._autocast():
            loss = weight * confidence_loss(head(memory, evidence=evidence)["logit"], correct)
        trainer._optimize(loss)
        taken += 1
    after, auroc_after = _meta_measure(trainer, check)
    kept = taken > 0 and math.isfinite(after) and after <= before + 1e-6
    if not kept:
        snapshot.restore(trainer)
    return {"meta_trained": kept, "meta_steps": taken, "meta_loss_before": before,
            "meta_loss_after": after, "meta_auroc_before": auroc_before,
            "meta_auroc_after": auroc_after, "meta_checked_on": len(check),
            "meta_reason": "kept" if kept else ("no time" if not taken else
                                                "its error on held-back items rose")}


def ingest_live(path: Union[str, Path], correctness) -> int:
    """Rows practised while talking, not yet in the correctness record, put there. Returns how
    many.

    How far the record has taken the log in is counted in complete *lines*, not bytes:
    forgetting a person rewrites the log's lines in place (``brain/research/governance.py``:
    their name and words redacted), which moves every byte after them but no line, so a byte
    offset then fell inside a row (skipped) or before rows already taken (counted twice). A
    line still being written (no newline yet) is left for the next time, not passed over.

    The count is kept in the record itself (``CorrectnessLog.taken``), saved with it in the
    checkpoint: a night that keeps nothing saves neither, and the next night takes the same
    rows in again. A count past the end of the log (a log replaced) takes in nothing new."""
    path = Path(path)
    if not path.exists() or correctness is None:
        return 0
    data = path.read_bytes()
    lines = data[: data.rfind(b"\n") + 1].split(b"\n")[:-1]          # complete lines only
    taken = correctness.taken
    done = int(taken.get(path.name, 0))
    count = 0
    for line in lines[min(done, len(lines)):]:
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("where") == "live" and not row.get("held_out"):
            correctness.record(float(row["confidence"]), float(row["correct"]))
            count += 1
    taken[path.name] = len(lines)
    return count


def practice_night(trainer, journal, corpus, episodic=None, self_model=None, *,
                   minutes: float, state=None, logs=None, config: Optional[PracticeConfig] = None,
                   batch_size: int = 4, max_forgetting: float = 0.02, eval_windows: int = 32,
                   seed: Optional[int] = None, log: Optional[Callable[[str], None]] = None,
                   max_steps: Optional[int] = None, quizmaster=None, **_ignored) -> Dict[str, object]:
    """A night's practice: a session on practised structures, then learning from it.

    1. It practises (``config.session_share`` of the minutes, at most ``config.items``
       items) as it would in conversation, recording into ``trainer.correctness`` and
       its self-model.
    2. The items with their right answers, and its self-predictions with what happened,
       are trained through ``sleep.sleep`` with the conversation journal taken out of the
       corpus: the trainer's text step, replay, measured on the practice text and on
       held-out ordinary text, undone if held-out loss rose by more than
       ``max_forgetting`` — and then the whole phase is undone, policy included.
    3. If that was kept, its metacognition is trained on the session's (evidence,
       correct) pairs (:func:`train_metacognition`).
    """
    from ..interface import InteractionSession
    from ..interface.continuity import Life                     # continuity
    from ..memory import EpisodicStore, MindState
    from ..selfhood import SelfModel
    from .mind import Mind
    from .sleep import _Snapshot, corpus_paths, held_out_windows, sleep

    config = config or PracticeConfig()
    say = log or (lambda message: None)
    started = time.monotonic()
    deadline = started + max(float(minutes), 0.0) * 60.0
    seed = int(time.time()) if seed is None else int(seed)
    rng = random.Random(seed)
    cfg, model = trainer.cfg, trainer.model
    self_model = self_model if self_model is not None else trainer.self_model
    report: Dict[str, object] = {"items": 0, "kept": False, "slept": False}

    with corpus_without(corpus, [journal], log=log) as ordinary:
        # What sleep will hold out to measure forgetting: reading practice must avoid it.
        try:
            paths = corpus_paths(ordinary, Path(tempfile.gettempdir()) / "no-journal.txt")
            held = held_out_windows(paths, cfg, 1, eval_windows, seed)
            tokenizer = tokenizer_for(cfg)
            held_texts = [tokenizer.decode(w.reshape(-1).tolist()) for w in held]
        except (OSError, ValueError):
            held_texts = []
        loaded = MindState.load_or_new(state) if state is not None else MindState()
        material = Material(
            transcript=[(t.speaker, t.text) for t in loaded.transcript],
            episodes=_episodes(episodic), journal=parse_journal(journal),
            passages=passages_from_corpus(ordinary, rng, exclude_texts=held_texts),
            consultants=[], quizmaster=quizmaster,
        )
        items = practice_items(material, config.items, rng, config)

        # ------------------------------------------------ 1. the session
        ganglia_dtype = next(model.basal_ganglia.parameters()).dtype
        was_training = model.training
        snapshot = _Snapshot(trainer)
        episodes = episodic if episodic is not None else EpisodicStore(
            cfg.model_dim, max(int(cfg.episodic_capacity), 1), identity_dim=cfg.identity_dim)
        session = InteractionSession(
            model, cfg, trainer.device, episodic=episodes, ear_backend="learned",
            state=MindState(experience_seconds=float(trainer.curriculum.experience_seconds)),
            life=Life.from_trainer(trainer))                     # continuity
        session.senses_reporter = lambda *_: None       # nobody is watching at night
        mind = Mind(session, self_model=self_model)
        try:
            ingested = ingest_live(log_path(logs), trainer.correctness) if logs else 0
            outcomes = practise(mind, items, correctness=trainer.correctness, where="night",
                                deadline=started + config.session_share * (deadline - started),
                                config=config, log=say)
            policy = mind.improve()
            if logs:
                mind.write_logs(str(logs))
                write_log(log_path(logs), outcomes)
        finally:
            model.basal_ganglia.to(ganglia_dtype)
            model.train(was_training)
        table = summarize(outcomes)
        report.update({"items": len(outcomes), "ingested_live": ingested,
                       "accuracy": table.get("all", {}).get("accuracy", 0.0),
                       "chance": table.get("all", {}).get("chance", 0.0),
                       "confidence_auroc": table.get("all", {}).get("auroc", 0.5),
                       "families": {f: round(r["accuracy"], 4) for f, r in table.items() if f != "all"},
                       "policy_updated": policy is not None})
        if not outcomes:
            snapshot.restore(trainer)
            report["reason"] = "no time to practise anything"
            return report

        # ---------------------------------------- 2. learning the answers
        texts = [o.text for o in outcomes]
        if not config.is_held_out("self_prediction", "will_be_right"):
            texts += [o.self_text for o in outcomes]
        # >>> think: distilled reasoning — the teacher's reasoning for practised items
        # (correcting its own thought where it had one), in its thinking format, trained
        # with the rest; nothing when no teacher is reachable (brain/agency/thinking.py)
        from .thinking import reasoning_texts

        traces = reasoning_texts(
            trainer, outcomes, log=say,
            deadline=started + (config.session_share + 0.15) * (deadline - started))
        texts += traces
        report["reasoning_traces"] = len(traces)
        # <<< think
        rng.shuffle(texts)
        left = (deadline - time.monotonic()) / 60.0
        if left * 0.8 * 60.0 < 1.0 and max_steps is None:
            # Its time went on the session: learning (and sleep's measuring before and
            # after, whatever the brain's size) would only run past it.
            learned = {"slept": False, "kept": False, "reason": "no time was left to learn from it"}
            report["cut_short"] = (f"it practised {len(outcomes)} items and had no time left to "
                                   f"learn from them")
        else:
            with tempfile.TemporaryDirectory(prefix="practice-") as directory:
                material_file = Path(directory) / "practice.txt"
                material_file.write_text(pack(texts, cfg), encoding="utf-8")
                learned = sleep(trainer, material_file, ordinary, None, SelfModel(),
                                minutes=max(left * 0.8, 0.0), max_steps=max_steps, since=0,
                                batch_size=batch_size, journal_share=config.journal_share,
                                max_forgetting=max_forgetting, eval_windows=eval_windows,
                                seed=seed, log=log)
    report.update({k: v for k, v in learned.items()
                   if k in ("slept", "steps", "learned", "forgetting", "journal_loss_before",
                            "journal_loss_after", "corpus_loss_before", "corpus_loss_after",
                            "reason")})
    if not learned.get("kept"):
        snapshot.restore(trainer)            # the whole phase: answers, policy, all of it
        report["kept"] = False
        _remember(self_model, report, trainer)
        return report

    # ---------------------------------------------- 3. knowing when it is right
    report.update(train_metacognition(trainer, outcomes, steps=config.meta_steps,
                                      deadline=deadline, seed=seed))
    report["kept"] = True
    _remember(self_model, report, trainer)
    return report


def _remember(self_model, report: Dict[str, object], trainer) -> None:
    if self_model is None:
        return
    self_model.remember_self(kind="practice", text=describe_night(report)[:600],
                             age_years=float(getattr(trainer.curriculum, "age_years", 0.0)),
                             salience=0.5 if report.get("kept") else 0.3)


def describe_night(report: Dict[str, object]) -> str:
    """The phase in one line, from its measured numbers."""
    head = (f"practised {report.get('items', 0)} items, {report.get('accuracy', 0.0):.0%} right "
            f"(chance {report.get('chance', 0.0):.0%}), confidence AUROC "
            f"{report.get('confidence_auroc', 0.5):.2f}")
    if not report.get("slept"):
        return f"{head}; did not learn from it: {report.get('reason', 'nothing to train on')}"
    head += (f"; practice text {report.get('journal_loss_before', 0.0):.3f}->"
             f"{report.get('journal_loss_after', 0.0):.3f} nats, forgetting "
             f"{report.get('forgetting', 0.0):+.2%}")
    if not report.get("kept"):
        return f"{head} — undone ({report.get('reason', '')})"
    meta = ""
    if "meta_loss_before" in report:
        meta = (f"; confidence error {report['meta_loss_before']:.3f}->{report['meta_loss_after']:.3f} "
                f"({'kept' if report.get('meta_trained') else 'undone'})")
    return f"{head} — kept{meta}"


def practice_phase(trainer, journal, corpus, episodic=None, self_model=None, **options):
    """The night's ``practice`` phase (``brain/agency/night.py``): minutes -> report."""

    def run(minutes: float) -> Dict[str, object]:
        report = practice_night(trainer, journal, corpus, episodic, self_model,
                                minutes=minutes, **options)
        result = {"summary": describe_night(report), "kept": bool(report.get("kept")),
                  "report": {k: v for k, v in report.items() if isinstance(v, (int, float, str, bool))}}
        if report.get("cut_short"):
            result["cut_short"] = str(report["cut_short"])        # brain/agency/night.py says so
        return result
    return run


# ------------------------------------------------------------------ command
def practice_command(mind, count: int = 20, corpus=None, logs=None, seed: Optional[int] = None,
                     config: Optional[PracticeConfig] = None, quizmaster=None) -> List[str]:
    """``/practice [N]``: N practised items now, lived as turns; returns what to print."""
    from .sleep import text_root

    config = config or PracticeConfig()
    rng = random.Random(seed)
    material = material_from_mind(mind, corpus=text_root(corpus) if corpus else None, rng=rng,
                                  quizmaster=quizmaster)
    items = practice_items(material, max(int(count), 1), rng, config)
    outcomes = practise(mind, items, where="live", config=config)
    update = mind.improve()
    if logs:
        write_log(log_path(logs), outcomes)
    lines = report_lines(outcomes)
    if update is not None:
        lines.append(f"  [learned from its choices: policy {update['policy']:+.4f}]")
    return lines
