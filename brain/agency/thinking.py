"""Thinking: inner speech the self chooses (the action ``think``).

``think`` is the eighth action of the basal ganglia (``regions/basal_ganglia.py``), and
the only one that is neither looking, asking nor picking up an instrument. When the
policy chooses it, the being's **own speech region** — Broca's area, grown or inherited
from a donor (``regions/donor.py``) — writes an inner monologue: conditioned on its
state and workspace (the prefix speech always speaks from) and on the question in
front of it, up to a token budget. Nothing is said aloud and no borrowed model is
asked anything: it is its own act, licensed by its own choice, logged as inner speech
(``<prefix>.thoughts.jsonl``) and never as an instrument call — the instrument audit
(``who_decides``) sees a turn in which ``think`` was chosen and no knowledge entered.

**The thought is re-perceived before it acts or answers.** The monologue is read back
through its reading region into the workspace — one moment of its life, perceived like
anything heard — so its memory, its confidence and the policy's next choice are made in
a state that has had the thought. How far re-perceiving moved the workspace is measured
and kept with the thought (``change``). What it then says continues from its own thought
(its speech region conditioned on the question and the monologue), and in practice the
options are scored after it — the way a reasoning model answers after thinking.

**Whether thinking helps is learned, as consulting is.** Every action is rewarded by
what it did to the self; in practice (``practice.py``) the reward also includes whether
the answer it then gave was right, so ``think`` is credited exactly when thinking raises
its accuracy, and the policy learns when to think from outcomes. In passive training
there is no moment to think in, and the action is masked there (``LIVE_ONLY``).

**Its format is its speech region's.** A donor that is a thinking model has a convention
for thinking, and it is used: Qwen3.5 thinks inside ``<think> … </think>`` in its
assistant turn, so a brain whose vocabulary has those tokens frames the question as a
user turn and thinks in that block. A brain without them thinks in plain text.

**In a talk, inherited speech thinks in the talk's own words** (``format`` ``talk``). It is
given the moment as text (``talk.py``: where it is, how it feels, the talk so far, what was
said), and it thinks there: the same talk, then a line of its own, ``(Nova thinks: …)``, which
a line break ends (``talk.thinking``). Its answer then continues from the talk *and* that line
(``talk.frame(thought=…)``): before, inherited speech answered from the talk alone, and a
thought changed nothing it said.

**Across ticks.** The act is a generator of steps (``think_steps``, ``Mind.turn_steps``): each
token its speech writes and each moment it perceives is one. ``think`` and ``Mind.turn`` drive
it to its end at once; a life on a slow machine takes the steps that fit what a tick has to spare
(``Unfinished``, ``live_in_world.py``), so the house never waits for it.

**Its mind wanders** (``Wander``, ``Mind.wander_steps``): with nothing asked of it, now and then,
its policy chooses whether to think, and a thought had this way is never said aloud; how often it
takes the opening is learned from what thinking did to it, as every choice is.

**Distilled reasoning** (optional, at night): the teacher, in thinking mode, writes the
reasoning that reaches the right answer of a practised item — correcting the being's own
thought when it had one (on-policy: it thinks, the teacher corrects) — and those traces
join the night's practice text, so its own ``think`` is trained on them by the same
guarded sleep that trains everything else (``practice.practice_night``). With no teacher
reachable this is skipped and said.

**In the world** a body's loop offers ``think`` the same way: ``think(session, question,
where="world")`` is the whole act, and needs only a session (``InteractionSession``).
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

#: Thoughts kept on a mind for the dashboard (the log keeps all of them).
MAX_THOUGHTS = 50
#: What precedes the answer in a practice prompt (``Item.prompt``).
ANSWER_CUE = "Answer: "
#: What its mind wanders over when nothing in particular is on it (``Wander``).
WANDERING = "what is seen and felt now"            # the moment, not a line written in its person


@dataclass
class ThinkConfig:
    """How long it may think and how freely."""

    budget: int = 96              # tokens of inner speech at most
    temperature: float = 0.7
    greedy: bool = False
    reply_tokens: int = 120       # what it says after thinking, at most
    traces_per_night: int = 48    # distilled reasoning: teacher traces a night asks for
    trace_tokens: int = 320       # ...and how long each may be


@dataclass
class Thought:
    """One inner monologue, as it is logged."""

    text: str
    question: str
    tokens: int
    stopped: str                  # "closed" (its format's end), "end" (end of text), "budget"
    where: str = "conversation"   # conversation | practice | world
    change: float = 0.0           # how far re-perceiving it moved the workspace (1 - cos)
    format: str = "plain"
    time: float = field(default_factory=time.time)

    def row(self) -> Dict[str, object]:
        """The thought as a research-record row (``kind`` inner speech; the question cut to 400
        characters)."""
        row = asdict(self)
        row["kind"] = "inner speech"
        row["question"] = self.question[:400]
        return row


# ------------------------------------------------------------------ the format
class ThinkingFormat:
    """Where a thought goes in a text: the speech region's own convention."""

    def __init__(self, name: str, opening: str, close: str, stops: Sequence[str] = ()):
        self.name = name
        self.opening = opening            # with {question}
        self.close = close
        self.stops = tuple(stops)         # token strings that end a thought

    def frame(self, question: str) -> str:
        """The text a thought continues: the question, then the opening of thinking."""
        return self.opening.format(question=question.strip())

    def scored(self, question: str, thought: str, cue: str = ANSWER_CUE) -> str:
        """The question, the thought and the cue an answer follows."""
        return self.frame(question) + thought.strip() + self.close + cue

    @staticmethod
    def _single(tokenizer, text: str) -> Optional[int]:
        encode = getattr(tokenizer, "encode_ids", None)
        if not callable(encode):
            return None
        try:
            ids = [int(i) for i in encode(text)]
        except Exception:  # noqa: BLE001 — a tokenizer without the token simply lacks it
            return None
        return ids[0] if len(ids) == 1 else None

    @classmethod
    def for_tokenizer(cls, tokenizer) -> "ThinkingFormat":
        """The format the tokenizer has tokens for: a chat with think tags, think tags alone, or
        plain text with a ``(thinking)`` marker."""
        think = cls._single(tokenizer, "<think>") is not None and \
            cls._single(tokenizer, "</think>") is not None
        chat = cls._single(tokenizer, "<|im_start|>") is not None and \
            cls._single(tokenizer, "<|im_end|>") is not None
        if think and chat:
            # Qwen3.5's own: the question as a user turn, thinking opening its answer.
            return cls("qwen-chat",
                       "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n",
                       "\n</think>\n\n", stops=("</think>", "<|im_end|>"))
        if think:
            return cls("think-tags", "{question}\n<think>\n", "\n</think>\n\n", stops=("</think>",))
        return cls("plain", "{question}\n(thinking) ", "\n")

    def stop_ids(self, tokenizer) -> List[int]:
        """The ids of the tokens that end a thought (those the tokenizer has as one token)."""
        return [i for i in (self._single(tokenizer, s) for s in self.stops) if i is not None]


def format_for(session) -> ThinkingFormat:
    """The thinking format of the session's speech region (by its tokenizer)."""
    return ThinkingFormat.for_tokenizer(session.tokenizer)


def _ids(tokenizer, text: str) -> List[int]:
    from .practice import _ids as practice_ids

    return practice_ids(tokenizer, text)


# ---------------------------------------------------------------- speaking on
def drive(steps):
    """Run a generator of steps (``think_steps``, ``speech_steps``, ``Mind.turn_steps``...) to its
    end, at once: its value. What a caller with time does; a tick short of time advances it a few
    steps at a time instead (``Unfinished``)."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


@torch.no_grad()
def speech_steps(speech, state: torch.Tensor, context: Optional[torch.Tensor],
                 ids: Sequence[int], budget: int, *, greedy: bool = False,
                 temperature: float = 0.7, stop: Sequence[int] = (),
                 pad: Optional[int] = None, least: int = 0):
    """``continue_speech`` one token at a time: a generator that yields after each token and
    returns ``(ids, why it stopped)``. ``least``: tokens before a stop may end it (a thought in a
    talk is never empty)."""
    prefix = speech._prefix(state, context)
    tokens = torch.tensor([list(ids)], dtype=torch.long, device=state.device)
    sequence = torch.cat([prefix, speech.embedding(tokens)], dim=1) if len(ids) else prefix
    logits, caches = speech._run(sequence)
    offset = sequence.shape[1]
    out: List[int] = []
    stops = set(int(s) for s in stop)
    barred = sorted(stops | ({int(pad)} if pad is not None else set()))
    for _ in range(max(int(budget), 0)):
        step = logits[:, -1].float()
        if hasattr(speech, "_speakable"):
            step = speech._speakable(step)
        if out and getattr(speech, "repeat_guard", False):       # as its speech region's own ``generate``
            step = speech._without_repeats(step, torch.tensor([out], dtype=torch.long, device=step.device))
        if len(out) < int(least) and barred:
            step = step.clone()
            step[:, barred] = float("-inf")
        if greedy:
            chosen = step.argmax(dim=-1)
        else:
            chosen = torch.distributions.Categorical(
                logits=step / max(float(temperature), 1e-6)).sample()
        token = int(chosen)
        if token in stops:
            return out, "closed"
        if pad is not None and token == pad:
            return out, "end"
        out.append(token)
        logits, caches = speech._run(speech.embedding(chosen.view(1, 1)), offset=offset,
                                     caches=caches)
        offset += 1
        yield len(out)
    return out, "budget"


def continue_speech(speech, state: torch.Tensor, context: Optional[torch.Tensor],
                    ids: Sequence[int], budget: int, *, greedy: bool = False,
                    temperature: float = 0.7, stop: Sequence[int] = (),
                    pad: Optional[int] = None, least: int = 0) -> Tuple[List[int], str]:
    """Its speech region continuing ``ids`` from its prefix (state and workspace), with
    a cache: the new ids, and why it stopped (``closed``, ``end`` or ``budget``)."""
    return drive(speech_steps(speech, state, context, ids, budget, greedy=greedy,
                              temperature=temperature, stop=stop, pad=pad, least=least))


def _where_it_speaks_from(session):
    if session.last_outputs is None:
        session.perceive("")
    outputs = session.last_outputs
    state = outputs.get("production_state", outputs["memory_latent"])      # connectome
    return state, outputs["workspace_tokens"]


@contextlib.contextmanager
def inner(session):
    """While a thought is perceived, whatever memory keeps of it is marked as its own
    thought (``source="thought"``), not as something seen or heard."""
    episodic = session.episodic
    previous = episodic.__dict__.get("write")
    underlying = episodic.write

    def write(*args, **kwargs):
        kwargs["source"] = "thought"
        metadata = dict(kwargs.get("metadata") or {})
        metadata["inner"] = True
        kwargs["metadata"] = metadata
        return underlying(*args, **kwargs)

    episodic.write = write
    try:
        yield
    finally:
        if previous is None:
            del episodic.write
        else:
            episodic.write = previous


# -------------------------------------------------------------------- thinking
def _in_a_talk(speech) -> bool:
    """Whether its speech thinks in the talk's own words: inherited speech (``converses``), which
    is given the moment as text (``talk.py``) and so thinks as it answers, in a line of its own."""
    return bool(getattr(speech, "converses", False)) and hasattr(speech, "_new_lines")


@torch.no_grad()
def think_steps(session, question: str, *, config: Optional[ThinkConfig] = None,
                where: str = "conversation", speaker: str = ""):
    """``think`` one token at a time: a generator that yields after each token of the monologue
    and once more after perceiving it, and returns the ``Thought``. A tick short of time takes a
    few of its steps and lets the world go on (``live_in_world.py``); driven to its end it is
    ``think``."""
    config = config or ThinkConfig()
    model, tokenizer = session.model, session.tokenizer
    speech = model.language_production
    state, context = _where_it_speaks_from(session)
    limit = int(session.cfg.text_tokens)
    room = max(limit - int(config.budget), limit // 2)
    pad = getattr(tokenizer, "pad_id", None)
    if _in_a_talk(speech):
        # Inherited speech thinks where it answers: the moment, the talk so far and what was said,
        # then a line of its own thought, which a line break ends (never empty).
        from . import talk

        name = "talk"
        heard = "" if where == "idle" else question          # its mind wandering: the moment alone
        framed = _ids(tokenizer, talk.thinking(session, heard, speaker))[-room:]
        stops = speech._new_lines(state.device).nonzero().reshape(-1).tolist()
        least = 1
    else:
        form = format_for(session)
        name, least = form.name, 0
        framed = _ids(tokenizer, form.frame(question or WANDERING))[-room:]
        stops = form.stop_ids(tokenizer)
    emitted, stopped = yield from speech_steps(
        speech, state, context, framed, min(int(config.budget), limit),
        greedy=config.greedy, temperature=config.temperature, stop=stops, pad=pad, least=least)
    text = tokenizer.decode(emitted).strip() if emitted else ""
    if name == "talk":
        text = text[:-1].rstrip() if text.endswith(")") else text
    change = 0.0
    if text:
        before = session.last_outputs["workspace"].detach().float().reshape(-1)
        with inner(session):
            session.perceive(text)
        after = session.last_outputs["workspace"].detach().float().reshape(-1)
        change = float(1.0 - torch.nn.functional.cosine_similarity(before, after, dim=0))
        yield len(emitted) + 1
    return Thought(text=text, question=question, tokens=len(emitted), stopped=stopped,
                   where=where, change=change, format=name)


def think(session, question: str, *, config: Optional[ThinkConfig] = None,
          where: str = "conversation", speaker: str = "") -> Thought:
    """The whole act: write the monologue, then perceive it.

    Its speech region, from its current state and workspace, continues the question in
    its thinking format for at most ``config.budget`` tokens (inherited speech: in the talk's
    own words, ``talk.thinking``); the monologue is then read back through its reading region
    into the workspace (one moment of its life). Uses no instrument. Returns the thought,
    with how far perceiving it moved the workspace.
    """
    return drive(think_steps(session, question, config=config, where=where, speaker=speaker))


@torch.no_grad()
def speak_after(session, thought: Thought, *, max_len: int = 120, greedy: bool = False,
                temperature: float = 0.7) -> str:
    """What it says having thought: its speech continuing from the question and its own
    monologue (closed in its format), from the state the thought left it in."""
    form = format_for(session)
    tokenizer = session.tokenizer
    state, context = _where_it_speaks_from(session)
    limit = int(session.cfg.text_tokens)
    ids = _ids(tokenizer, form.frame(thought.question) + thought.text + form.close)
    ids = ids[-max(limit - int(max_len), limit // 2):]
    stops = [i for i in (ThinkingFormat._single(tokenizer, s) for s in ("<|im_end|>",))
             if i is not None]
    emitted, _ = continue_speech(session.model.language_production, state, context, ids,
                                 min(int(max_len), limit), greedy=greedy,
                                 temperature=temperature, stop=stops,
                                 pad=getattr(tokenizer, "pad_id", None))
    return tokenizer.decode(emitted).strip() if emitted else ""


@torch.no_grad()
def speak_after_steps(session, thought: Thought, *, max_len: int = 120, greedy: bool = False,
                      temperature: float = 0.7):
    """``speak_after`` one token at a time (a generator returning the words)."""
    form = format_for(session)
    tokenizer = session.tokenizer
    state, context = _where_it_speaks_from(session)
    limit = int(session.cfg.text_tokens)
    ids = _ids(tokenizer, form.frame(thought.question) + thought.text + form.close)
    ids = ids[-max(limit - int(max_len), limit // 2):]
    stops = [i for i in (ThinkingFormat._single(tokenizer, s) for s in ("<|im_end|>",))
             if i is not None]
    emitted, _ = yield from speech_steps(session.model.language_production, state, context, ids,
                                         min(int(max_len), limit), greedy=greedy,
                                         temperature=temperature, stop=stops,
                                         pad=getattr(tokenizer, "pad_id", None))
    return tokenizer.decode(emitted).strip() if emitted else ""


# ------------------------------------------------------------- on a mind
def config_of(mind) -> ThinkConfig:
    """The Mind's thinking settings (``think_config``), or the defaults."""
    found = getattr(mind, "think_config", None)
    return found if isinstance(found, ThinkConfig) else ThinkConfig()


def can_think(mind) -> bool:
    """Whether ``think`` can run: it needs only its own speech region."""
    return getattr(mind.brain, "language_production", None) is not None


def think_now(mind, question: str, where: str = "conversation") -> str:
    """A chosen ``think``, carried out for a Mind: the thought, recorded as its own."""
    return drive(think_now_steps(mind, question, where=where))


def think_now_steps(mind, question: str, where: str = "conversation"):
    """``think_now`` one step at a time (``think_steps``): returns the thought's text."""
    thought = yield from think_steps(mind.session, question, config=config_of(mind), where=where,
                                     speaker=getattr(mind, "_speaker_now", "") or "")
    record(mind, thought)
    return thought.text


def record(mind, thought: Thought) -> None:
    """Keep a thought as the Mind's: its current one, among the last ``MAX_THOUGHTS``, and as a
    ``thoughts`` row queued for the research record."""
    mind.thought = thought
    kept = mind.__dict__.setdefault("thoughts", [])
    kept.append(thought)
    del kept[:-MAX_THOUGHTS]
    queue = getattr(mind, "_unwritten_row", None)
    if callable(queue):                 # the Mind's own queue: bounded, flushed when full
        queue("thoughts", thought.row())
        return
    unwritten = getattr(mind, "_unwritten", None)
    if isinstance(unwritten, dict):
        rows = unwritten.setdefault("thoughts", [])
        rows.append(thought.row())


def current(mind) -> Optional[Thought]:
    """The thought it had in this turn, if it thought and wrote anything."""
    thought = getattr(mind, "thought", None)
    return thought if thought is not None and thought.text.strip() else None


def reply_after(mind, thought: Thought) -> str:
    """What it says after thinking ``thought``: at most the session's ``reply_max_bytes`` (else
    the config's ``reply_tokens``), sampled unless the owner turned sampling off."""
    settings = getattr(mind.session, "settings", None) or {}
    return speak_after(mind.session, thought,
                       max_len=int(settings.get("reply_max_bytes", config_of(mind).reply_tokens)),
                       greedy=not bool(settings.get("sample_replies", True)),
                       temperature=config_of(mind).temperature)


def reply_after_steps(mind, thought: Thought):
    """``reply_after`` one token at a time (a generator returning the words)."""
    settings = getattr(mind.session, "settings", None) or {}
    return (yield from speak_after_steps(
        mind.session, thought, max_len=int(settings.get("reply_max_bytes", config_of(mind).reply_tokens)),
        greedy=not bool(settings.get("sample_replies", True)), temperature=config_of(mind).temperature))


def snapshot(mind) -> Optional[Dict[str, object]]:
    """What ``/mind`` shows: the current thought and the last few."""
    if mind is None:
        return None
    kept = list(getattr(mind, "thoughts", []) or [])
    thought = getattr(mind, "thought", None)
    return {"current": thought.row() if thought is not None else None,
            "recent": [t.row() for t in kept[-5:]],
            "budget": config_of(mind).budget,
            "thought_count": len(kept)}


# ------------------------------------------------------------ across ticks
class Unfinished:
    """A turn or a thought still in progress (``Mind.turn_steps``, ``Mind.wander_steps``): advanced
    a few steps a tick, in the time the tick has to spare, so that a slow machine thinks and answers
    across several ticks and the house never waits for it (``live_in_world.py``). ``kind``: ``turn``
    (answering someone: it pauses to think) or ``wander`` (its own thought: it goes on doing what it
    does). Measured: the ticks it took and the longest any tick spent on it."""

    def __init__(self, steps, kind: str = "turn", said=None, answers=None):
        self.steps, self.kind, self.said, self.answers = steps, kind, said, answers
        self.done, self.value = False, None
        self.ticks, self.taken, self.longest = 0, 0, 0.0
        self.began = time.monotonic()

    def advance(self, seconds: Optional[float] = None) -> bool:
        """Take steps until it is done or ``seconds`` are spent (None: to its end; always at least
        one step, so it moves on however short the tick). Returns whether it is done."""
        if self.done:
            return True
        start = time.perf_counter()
        self.ticks += 1
        try:
            while True:
                try:
                    next(self.steps)
                    self.taken += 1
                except StopIteration as finished:
                    self.done, self.value = True, finished.value
                    break
                if seconds is not None and time.perf_counter() - start >= seconds:
                    break
        finally:
            self.longest = max(self.longest, time.perf_counter() - start)
        return self.done

    def finish(self):
        """Its end, at once (a page's turn or the night comes first): its value."""
        self.advance(None)
        return self.value

    def close(self) -> None:
        """Let it go unfinished (someone spoke while its mind wandered: it listens)."""
        self.steps.close()
        self.done = True

    def measured(self) -> Dict[str, object]:
        """What it cost: ticks, steps, the longest tick's share of it, and seconds from start to end."""
        return {"kind": self.kind, "ticks": self.ticks, "steps": self.taken,
                "longest_tick_s": round(self.longest, 4), "seconds": round(time.monotonic() - self.began, 3)}


class Wander:
    """When its mind may wander: the default mode network's thought, which nothing outside asked for.
    An opening comes at most every ``GAP`` seconds, never within ``QUIET`` seconds of anyone speaking
    or of its own words, and no more than ``HOURLY`` thoughts an hour are had this way; whether it
    takes an opening is its policy's choice (``Mind.wander_steps``: think or not, learned from what
    thinking did to it). A thought had this way is never said aloud, so it never adds to its talk
    (``talk.Pace`` spaces out what it says). Counted in ticks of the world, as ``talk.Pace``."""

    GAP, QUIET, HOURLY = 30.0, 10.0, 20

    def __init__(self, tick_seconds: float = 0.2, gap: Optional[float] = None,
                 quiet: Optional[float] = None, hourly: Optional[int] = None):
        self.tick_seconds = float(tick_seconds)
        self.gap = int((self.GAP if gap is None else gap) / self.tick_seconds)
        self.quiet = int((self.QUIET if quiet is None else quiet) / self.tick_seconds)
        self.hourly = int(self.HOURLY if hourly is None else hourly)
        self.hour = int(3600.0 / self.tick_seconds)
        self.offered: Optional[int] = None
        self.spoken: Optional[int] = None
        self.thoughts: List[int] = []
        self.openings = 0

    def heard(self, tick: int) -> None:
        """Someone spoke, or it did: its mind is on that now."""
        self.spoken = int(tick)

    def due(self, tick: int) -> bool:
        """Whether an opening comes now (the first ``GAP`` counted from the first tick it is asked)."""
        tick = int(tick)
        if self.offered is None:
            self.offered = tick
        self.thoughts = [t for t in self.thoughts if t <= tick and tick - t < self.hour]
        return (len(self.thoughts) < self.hourly
                and all(at is None or tick < at or tick - at >= wait
                        for at, wait in ((self.offered, self.gap), (self.spoken, self.quiet))))

    def opened(self, tick: int) -> None:
        """An opening was given (taken or not)."""
        self.offered = int(tick)
        self.openings += 1

    def thought(self, tick: int) -> None:
        """It took one: a thought had."""
        self.thoughts.append(int(tick))


# ------------------------------------------------------ distilled reasoning
def extract_reasoning(raw: str) -> str:
    """The reasoning in a thinking model's output: inside ``<think>`` if it wrote one,
    otherwise all of it."""
    text = (raw or "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[0]
    return text.replace("<think>", "").strip()


@torch.no_grad()
def teacher_reasoning(teacher, question: str, correct: str, own: str = "",
                      max_new_tokens: int = 320) -> str:
    """The teacher, in thinking mode, writing the reasoning that reaches ``correct`` —
    correcting ``own`` (the being's thought) when there is one. ``""`` if it cannot."""
    if teacher is None or not getattr(teacher, "ready", False) or not question.strip():
        return ""
    request = (
        "A developing mind is practising a question whose right answer is known. Write the "
        "reasoning that reaches the right answer, in a few short plain sentences, as its own "
        "thought (first person). Do not restate these instructions.\n"
        + (f"Its own attempt at thinking was: {own.strip()[:600]}\nKeep what is right in it "
           f"and correct what is wrong.\n" if own.strip() else "")
        + f"\nQuestion:\n{question.strip()}\nThe right answer: {correct.strip()}\n"
    )
    tokenizer = teacher.tokenizer
    template = getattr(tokenizer, "apply_chat_template", None)
    try:
        ids = (template([{"role": "user", "content": request}]) if callable(template)
               else tokenizer.encode(request))
        if isinstance(ids, torch.Tensor):
            ids = ids.reshape(-1).tolist()
        device = getattr(teacher.core, "device", torch.device("cpu"))
        texts = teacher.core.generate_text(
            input_ids=torch.tensor([list(ids)], dtype=torch.long, device=device),
            max_new_tokens=max_new_tokens, greedy=False, temperature=0.6, top_p=0.95)
    except Exception:  # noqa: BLE001 — a teacher failing costs this trace, not the night
        return ""
    return extract_reasoning(texts[0] if texts else "")


def question_of(prompt: str) -> str:
    """A practice prompt without the cue its answer follows."""
    text = prompt or ""
    return text[: -len(ANSWER_CUE)].rstrip("\n") if text.endswith(ANSWER_CUE) else text


def reasoning_texts(trainer, outcomes: Sequence[object], *, deadline: Optional[float] = None,
                    config: Optional[ThinkConfig] = None,
                    log: Optional[Callable[[str], None]] = None) -> List[str]:
    """Practice text with the teacher's reasoning in its thinking format: question,
    thought, answer. Items it thought about come first (the teacher corrects its own
    thought), then the ones it got wrong. Empty when no teacher is reachable."""
    from ..data.tokenizer import tokenizer_for

    config = config or ThinkConfig()
    teacher = getattr(trainer, "teacher", None)
    if teacher is None or not getattr(teacher, "ready", False):
        if log is not None:
            log("  distilled reasoning: no teacher reachable, skipped")
        return []
    form = ThinkingFormat.for_tokenizer(tokenizer_for(trainer.cfg))
    usable = [o for o in outcomes if getattr(o, "prompt", "")]
    usable.sort(key=lambda o: (not getattr(o, "thought", ""), float(o.correct)))
    texts: List[str] = []
    for outcome in usable[: max(int(config.traces_per_night), 0)]:
        if deadline is not None and time.monotonic() >= deadline:
            break
        question = question_of(outcome.prompt)
        trace = teacher_reasoning(teacher, question, outcome.answer,
                                  own=getattr(outcome, "thought", ""),
                                  max_new_tokens=config.trace_tokens)
        if trace:
            texts.append(form.scored(question, trace) + outcome.answer + "\n")
    if log is not None:
        log(f"  distilled reasoning: {len(texts)} traces from the teacher")
    return texts
