"""The self, deciding. Language models are instruments it picks up.

An ordinary LLM agent puts a large model at the centre of a loop and gives it tools.
This is built the other way round, because the owner's requirement was that the sense
of self develops over time and is master over the borrowed models. What that means
here, exactly:

* **Knowledge enters a turn only through a choice of the self's policy.** Each turn the
  being perceives what was said, reads its own measured state, and its basal ganglia
  choose among eight epistemic actions; actions that cannot run right now are masked
  rather than imagined. Two of them pick up an instrument: ``consult`` asks a borrowed
  model a question, and ``use_tool`` has the voice propose a tool call (or a new tool)
  that the toolbox then checks and runs. Those are the only two places a borrowed model
  is asked for anything.

* **The voice expresses; it does not decide what is said.** When a voice is attached it
  also words every reply and every question the self asks, and that wording is *not* a
  policy choice: it happens on every turn. What the voice is shown is limited to what
  the self supplies — its own draft from its language cortex, what it learned *this
  turn* by consulting or from a tool, its measured state and confidence, and the goal
  it is pursuing; a question's prompt also quotes the words it did not understand. It
  is told to express only that and to add no facts. It is not shown the conversation,
  and there is no open "you: ... / it:" dialogue for it to continue. A prompt cannot
  force a model to obey; what is enforced is what is put in front of it. With no voice
  the being answers with the draft itself, in its own (much weaker) words.

* **Every call is on the record.** Each instrument call is logged with its purpose —
  ``consult`` and ``tool`` bring knowledge in, ``reply`` and ``question`` express — and
  the action that was running when it was made. "Knowledge comes only from consult and
  use_tool" is therefore checked from records (``who_decides`` in
  ``brain/eval/selfhood.py``), not asserted.

* **Every action that runs is scored the same way, by what it did to the self.** After
  each action the being re-perceives what the action produced and re-measures its
  confidence. The change is the reward, logged with the action and the policy's full
  action distribution, and ``improve`` trains the policy on those logs with the same
  advantage-weighted objective the lifespan trainer uses. ``report`` ends deliberation
  and runs nothing; it is logged for the measures but not trained on. The policy is
  kept in float32 even when the brain is bf16, because live steps of about 1e-4 are
  below half a bf16 ulp for most of its weights and would round away.

**Wanting to improve** is the third piece, and the one the owner put first. It is a
drive whose satisfaction is measured improvement. The self-model knows, from its own
scored history, which domain it is worst at — scored only from things actually checked:
how much of what it hears it would have said itself, whether a tool call worked, whether
a tool it wrote compiled. That domain becomes the standing goal. Turns that raise
competence there are rewarded more than turns that do not, and the rate at which its
error in that domain is falling becomes part of goal congruence, so its affect follows
the same signal: valence is anchored to progress against expectation
(``affect_anchor_loss``), and a long plateau on something it wants reads as frustration.
Whether anything is felt is not something this or anything else can establish. What is
established is that the wanting changes what it does, and can be measured doing so:
``Mind(..., want=False)`` is the control, which still records the weakest domain as its
goal but does not pursue it — no goal stream for affect, no goal term in the reward, no
goal in any prompt.

**An advisor that answers later** (``brain/agency/advisor.py``, docs/advisor.md): a large open
model at home, held as a consultant whose ``submit`` asks on a thread of its own. Choosing to
consult it sends the question and goes on at once (it is not consultable while it answers);
its answer arrives in a later moment (``take_advice``: the life calls it every tick, a turn at
its start) as words the being perceives marked as the advisor's (``advisor: ...``), kept as
told, and credited to the advisor and to the consult that asked by what it did to its
confidence. It is never worded into a reply for it: what to do with it is the policy's.

**Learning from instruments reaches the weights.** What a consulted model says is
written to episodic memory with its source marked ``told`` — the being knows it heard
this rather than saw it — and to a learning journal inside the text corpus, so the next
training run reads it. Asking is how it learns new things; sleep is how they stay.

**The measures read what it writes.** ``write_logs(prefix)`` appends its decisions
(``report`` included), one competence snapshot per turn and one instrument record per
turn to ``<prefix>.decisions.jsonl``, ``.competence.jsonl`` and ``.instruments.jsonl`` —
the files ``selfcheck.py`` reads beside a checkpoint.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch

from . import logs
from ..memory.recollection import on_heard, on_said, on_told       # life memory
from ..regions.basal_ganglia import ACTIONS, LIVE_ONLY, policy_loss
from ..selfhood.interoception import CHANNELS
from .tools import ToolBox, ToolResult

MAX_LOG = 20_000          # instrument calls kept, and unwritten log rows of each kind
MAX_DECISIONS = 20_000    # decisions kept across sessions

#: Purposes of an instrument call. Knowledge purposes bring something into the turn and
#: are licensed only by the matching chosen action; expression purposes word content the
#: self supplied.
KNOWLEDGE = {"consult": "consult", "tool": "use_tool"}
EXPRESSION = ("reply", "question")
#: What a thought or a question is about when nothing was said and it has no goal: the moment,
#: named plainly (not a first-person line written for it).
IN_VIEW = "what is in view now"


# ----------------------------------------------------------------- instruments
class Instruments:
    """The borrowed models the self may pick up. None of them is in charge.

    ``consultants`` are asked a question when the policy chooses ``consult``; several
    can be held, and which one was asked is recorded. ``voice``, when present, proposes
    a tool call when the policy chooses ``use_tool``, and words every reply and every
    question from content the self supplies (see the module docstring). With a voice
    and no consultants, the voice is also the consultant.

    Every call is appended to ``log`` with its ``purpose`` — ``consult`` or ``tool``
    (knowledge), ``reply`` or ``question`` (expression) — and ``action``, the action
    the self was carrying out when the call was made (``""`` outside any action, which
    is where the reply is worded). A knowledge call under any action but its own is a
    violation, and the record makes it visible.
    """

    def __init__(self, voice=None, consultants: Optional[Dict[str, object]] = None):
        self.voice = voice
        self.consultants: Dict[str, object] = dict(consultants or {})
        if voice is not None and not self.consultants:
            self.consultants["voice"] = voice
        self.acting: str = ""
        self.log: List[Dict[str, object]] = []
        # Calls ever made, never trimmed, so a turn can find its own entries in a log
        # that keeps only the last MAX_LOG.
        self.calls: int = 0

    def _note(self, purpose: str, who: str) -> None:
        self.calls += 1
        self.log.append({"purpose": purpose, "who": who, "action": self.acting,
                         "time": time.time()})
        del self.log[:-MAX_LOG]

    def since(self, mark: int) -> List[Dict[str, object]]:
        """The log entries made after ``calls`` was ``mark`` (as many as are kept)."""
        count = self.calls - mark
        return list(self.log[-count:]) if count > 0 else []

    @property
    def available(self) -> bool:
        """Whether it has any consultant to ask."""
        return bool(self.consultants)

    def _generate(self, model, prompt: str, max_new_tokens: int) -> str:
        """A consultant's sampled continuation of ``prompt`` (temperature 0.4, top-p 0.9): as text
        from a model that tokenizes for itself (``complete``), else through its tokenizer and
        ``generate_text``."""
        # A text-native model — a small model served by llama.cpp or Ollama on a phone
        # or a CPU-only PC — tokenizes for itself; it is handed the prompt as text.
        complete = getattr(model, "complete", None)
        if callable(complete):
            return str(complete(prompt, max_new_tokens=max_new_tokens,
                                temperature=0.4, top_p=0.9) or "").strip()
        tokenizer = model.tokenizer
        ids = tokenizer.encode(prompt)
        if not isinstance(ids, torch.Tensor):
            ids = torch.tensor([ids], dtype=torch.long)
        elif ids.dim() == 1:
            ids = ids.unsqueeze(0)
        device = getattr(model, "device", torch.device("cpu"))
        texts = model.generate_text(
            input_ids=ids.to(device), max_new_tokens=max_new_tokens,
            greedy=False, temperature=0.4, top_p=0.9,
        )
        return (texts[0] if texts else "").strip()

    def consult(self, question: str, context: str = "", who: Optional[str] = None,
                max_new_tokens: int = 160) -> Dict[str, object]:
        """Ask a consultant. Purpose ``consult``: the Mind calls this only under ``consult``.

        A consultant that answers later (``submit``: the advisor, ``brain/agency/advisor.py``) is
        sent the question alone (no context: nothing of the self but what it chose to ask) and
        this returns at once, ``pending`` (its answer comes through ``Mind.take_advice``) or
        ``unavailable`` with why; the others answer now."""
        if not self.consultants:
            return {"who": "", "answer": ""}
        name = who if who in self.consultants else next(iter(self.consultants))
        self._note("consult", name)
        submit = getattr(self.consultants[name], "submit", None)
        if callable(submit):
            said = submit(question) or {}
            return {"who": name, "answer": "", **({"pending": True} if said.get("pending") else
                                                  {"unavailable": str(said.get("unavailable") or "it did not say")})}
        prompt = (
            "You are being consulted by a developing mind that is trying to learn. "
            "Answer accurately and plainly. If you are unsure, say so.\n"
            + (f"Context: {context}\n" if context.strip() else "")
            + f"Question: {question}\nAnswer:"
        )
        return {"who": name,
                "answer": self._generate(self.consultants[name], prompt, max_new_tokens)}

    def word(self, prompt: str, max_new_tokens: int = 200, purpose: str = "reply") -> str:
        """The voice producing text. ``purpose`` is ``reply`` or ``question``
        (expression), ``tool`` (a tool-call proposal, only under ``use_tool``) or
        ``change`` (a change to its own code, only under ``change``)."""
        if purpose not in EXPRESSION and purpose not in ("tool", "change"):
            raise ValueError(f"unknown purpose {purpose!r}")
        if self.voice is None:
            return ""
        self._note(purpose, "voice")
        return self._generate(self.voice, prompt, max_new_tokens)


# --------------------------------------------------------------------- advisors
@dataclass
class Standing:
    """What the self has learned about one advisor in one domain."""

    asked: int = 0
    gain: float = 0.0          # running mean of the confidence change asking it caused


@dataclass
class Innate:
    """What the self knows of an advisor before asking it: a score in [0, 1] from the
    measured capabilities of the part that carries it, and those measurements."""

    score: float
    basis: str = ""


#: The most an innate prior expects one answer to raise confidence by (a score of 1).
PRIOR_GAIN = 0.01
#: How many answers an innate prior weighs as. One: the first real answer counts as
#: much as everything measured beforehand, and a few outweigh it.
PRIOR_COUNT = 1.0


class Advisors:
    """Which of its consultants the self asks — an innate prior, then learning.

    Several small models can be held as consultants: aux brains on phones and spare
    PCs, a larger model on a GPU box. ``consult`` used to ask whichever was listed
    first. Now the self keeps, per advisor and per domain it is working on, the running
    mean of what asking that advisor did to its confidence — the same signal that
    decides whether consulting is worth it at all — and chooses among them:

    * an advisor never asked in this domain is tried first, because a standing of zero
      asks is no standing; among several, the one with the higher innate prior first,
      otherwise in the order listed;
    * after that, a softmax over estimates at the exploration temperature the self's
      affect sets, so a frustrated or curious self spreads its asking and a settled one
      goes to the advisor that has helped. With ``explore`` off it takes the best.

    **Innate prior.** When a part of its body carries an advisor (``Body.prior``), what
    is measured about it — the model's size if its server reports one, the memory it
    sits in and whether that is a GPU's, how fast it has answered — becomes a prior: as
    if it had been asked ``PRIOR_COUNT`` (one) time and raised confidence by
    ``PRIOR_GAIN × score`` (at most 0.01). The estimate is the mean of that pseudo-answer
    and the real ones, so a capable new advisor starts ahead of an untried weak one,
    and a few real answers that do not help outweigh it. An advisor nothing is measured
    about has no prior and is judged by its answers alone, as before. Priors are
    re-derived from the body each session and not saved; what is saved is what asking
    taught it.
    """

    def __init__(self):
        self.table: Dict[str, Dict[str, Standing]] = {}
        self.innate: Dict[str, Innate] = {}

    def standing(self, who: str, domain: str) -> Standing:
        """What asking ``who`` about ``domain`` has done so far (a zero standing if never asked)."""
        return self.table.get(who, {}).get(domain, Standing())

    def instinct(self, who: str, score: float, basis: str = "") -> None:
        """Hold an innate prior for ``who`` (a score in [0, 1]), replacing any earlier."""
        self.innate[who] = Innate(min(max(float(score), 0.0), 1.0), str(basis))

    def estimate(self, who: str, domain: str) -> float:
        """The expected effect on confidence of asking ``who``: its real answers'
        mean, pulled toward its innate prior by a pseudo-count of ``PRIOR_COUNT``."""
        entry = self.standing(who, domain)
        prior = self.innate.get(who)
        if prior is None:
            return entry.gain
        return ((PRIOR_COUNT * PRIOR_GAIN * prior.score + entry.asked * entry.gain)
                / (PRIOR_COUNT + entry.asked))

    def choose(self, names: Sequence[str], domain: str, temperature: float = 1.0,
               explore: bool = True, generator: Optional[torch.Generator] = None) -> str:
        """Which of ``names`` to ask about ``domain``: one never asked there first (the higher
        innate prior first), else a softmax over their estimates at ``temperature`` (the best,
        without ``explore``). "" when there is nobody to ask."""
        names = list(names)
        if not names:
            return ""
        untried = [n for n in names if self.standing(n, domain).asked == 0]
        if untried:
            # max keeps the first of equals, so with no priors the listed order stands.
            return max(untried, key=lambda n: self.estimate(n, domain))
        gains = torch.tensor([self.estimate(n, domain) for n in names])
        if not explore:
            return names[int(gains.argmax())]
        scale = max(float(gains.abs().max()), 1e-3)
        weights = (gains / scale / max(temperature, 0.05)).softmax(dim=0)
        return names[int(torch.multinomial(weights, 1, generator=generator))]

    def credit(self, who: str, domain: str, gain: float) -> None:
        """Count one asking of ``who`` about ``domain`` and fold its effect on confidence into the
        running mean."""
        entry = self.table.setdefault(who, {}).setdefault(domain, Standing())
        entry.asked += 1
        entry.gain += (float(gain) - entry.gain) / entry.asked

    def describe(self) -> str:
        """Each advisor's standing per domain, and each innate prior, in lines for its owner."""
        if not self.table and not self.innate:
            return "It has not consulted anyone yet."
        lines = []
        for who in sorted(self.table):
            for domain, entry in sorted(self.table[who].items()):
                lines.append(f"  {who:30s} {domain:20s} asked {entry.asked:3d}x, "
                             f"mean effect on confidence {entry.gain:+.4f}")
        for who in sorted(self.innate):
            prior = self.innate[who]
            lines.append(f"  {who:30s} innate prior {prior.score:.2f}"
                         + (f" ({prior.basis})" if prior.basis else ""))
        return "\n".join(lines)

    def priors(self) -> Dict[str, Dict[str, object]]:
        """The innate priors held now, by advisor (shown, not saved)."""
        return {who: asdict(prior) for who, prior in self.innate.items()}

    def state(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """What to save: what asking each advisor taught it, per domain (not the innate priors)."""
        return {who: {d: asdict(e) for d, e in domains.items()}
                for who, domains in self.table.items()}

    def load_state(self, state) -> None:
        """Take back what ``state`` saved."""
        self.table = {who: {d: Standing(**e) for d, e in domains.items()}
                      for who, domains in (state or {}).items()}


# ---------------------------------------------------------------------- records
@dataclass
class Decision:
    """One choice the self made, and what it did to the self.

    ``probabilities`` is the policy's whole distribution over ``ACTIONS`` at the moment
    of choosing (masked actions at 0), so a measure can read how likely each action
    was, not only which one was drawn.
    """

    action: str
    probability: float
    confidence_before: float
    confidence_after: float
    goal: str = ""
    detail: str = ""
    reward: float = 0.0
    probabilities: Dict[str, float] = field(default_factory=dict)
    instrument: str = ""       # which advisor a consult asked
    timestamp: float = field(default_factory=time.time)
    # What the self measured in itself at the moment of choosing, and what it had just
    # heard: the awareness measures ask whether the first predicts the choice beyond
    # what the second (what an observer sees) does.
    self_state: Dict[str, float] = field(default_factory=dict)
    heard: str = ""
    step: int = 0              # which deliberation step of its turn (0 = first choice)


_DECISION_FIELDS = tuple(Decision.__dataclass_fields__)


def _decision(row: Dict[str, object]) -> Decision:
    return Decision(**{k: v for k, v in row.items() if k in _DECISION_FIELDS})


class Decisions:
    """Every choice its policy ran (``Mind.decisions``), as a sequence that does not grow
    in memory for as long as it lives.

    ``len`` counts every one it has made, and positions count from its first, so
    ``decisions[start:]`` is what it chose since ``start`` (``InstrumentAudit``) and
    ``decisions[-12:]`` its last twelve however long it has lived. The newest ``keep``
    (``MAX_DECISIONS``: as many as ``mind.pt`` always kept, and so what a fork and the
    daily battery have always read) are read back by iterating, indexing or slicing,
    oldest first, with the same results as a list of them; older ones are in the
    decision log beside the checkpoint (``<checkpoint>.decisions.jsonl`` and its kept
    days, ``brain/agency/logs.py``), which holds every choice, ``report`` included.

    Once the Mind has a home (``attach``: ``<checkpoint>.mind.decisions.log``, JSON lines
    beside ``mind.pt``), each decision is appended to that file as it is made and only the newest
    ``hot`` are held in memory; the rest of the ``keep`` are read from the file when a
    measure asks for them (the battery, ``/aware``, the night's status). The file is cut
    back to the newest ``keep`` once it holds twice that. Without a home (a Mind made for a
    test or for a night's practice) the ``keep`` stay in memory. In memory, a decision is
    ~2.4 KB (its two dicts of floats): the whole list of them was 6-110 MB a day on the
    Spark, for as long as the process lived (``docs/soak.md``, finding B).
    """

    HOT = 1024

    def __init__(self, keep: int = 20_000, hot: Optional[int] = None):
        self.keep = int(keep)
        self.hot = int(hot if hot is not None else self.HOT)
        self.total = 0
        self.path: Optional[Path] = None
        self._items: List[Decision] = []               # the newest, in memory
        self._scores: List[tuple] = []                 # (action, reward) of the newest ``keep``
        self._file_rows = 0                            # complete rows in the file
        # The page's thread reads the newest (``/mind``) while a turn appends one.
        self._lock = threading.Lock()

    # ----------------------------------------------------------- the sequence
    @property
    def _bound(self) -> int:
        return self.hot if self.path is not None else self.keep

    def __len__(self) -> int:
        return self.total

    def __bool__(self) -> bool:
        """Whether there is a decision to read back (``if mind.decisions: ...[-1]``); a count
        from ``mind.pt`` whose file is gone has none."""
        return bool(self._items) or self._file_rows > 0

    @property
    def first_kept(self) -> int:
        """The position of the oldest decision that can be read back."""
        return max(0, self.total - self.keep)

    @property
    def in_memory(self) -> int:
        """How many decisions are held in memory now."""
        return len(self._items)

    def append(self, decision: Decision) -> None:
        """Add a decision: held in memory (trimmed to the newest past a margin, so trimming is not
        paid on every append; a bound of 0 holds none), its (action, reward) kept for the scores,
        and, with a home, appended to the decision log at once; the file is compacted once it holds
        twice ``keep``. A row that cannot be written is said so and kept in memory."""
        with self._lock:
            position = self.total
            self.total += 1
            self._items.append(decision)
            self._scores.append((decision.action, decision.reward))
            logs.trim_to_newest(self._items, self._bound)
            logs.trim_to_newest(self._scores, self.keep)
        if self.path is not None:
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"n": position, **asdict(decision)}, default=str) + "\n")
                self._file_rows += 1
            except OSError as error:            # memory keeps it; the file is for later
                print(f"[mind] a decision was not written to {self.path.name}: {error}")
            if self._file_rows > 2 * self.keep:
                self._compact()

    def __iter__(self):
        return iter(self._between(self.first_kept, self.total))

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self.total)
            if step == 1:
                return self._between(start, stop)
            wanted = [p for p in range(start, stop, step) if p >= self.first_kept]
            if not wanted:
                return []
            low = min(wanted)
            found = self._between(low, max(wanted) + 1)
            return [found[p - low] for p in wanted if p - low < len(found)]
        position = int(index) + (self.total if int(index) < 0 else 0)
        if not self.first_kept <= position < self.total:
            raise IndexError("decision index out of range (older ones are in the decision log)")
        return self._between(position, position + 1)[0]

    def _between(self, start: int, stop: int) -> List[Decision]:
        """Decisions at positions ``[start, stop)`` that can be read back."""
        with self._lock:
            total, items = self.total, self._items[:]
        start, stop = max(start, max(0, total - self.keep)), min(stop, total)
        if stop <= start:
            return []
        first = total - len(items)
        if start >= first:
            return items[start - first: stop - first]
        older = self._read(start, min(stop, first))
        return older + items[max(0, start - first): max(0, stop - first)]

    def _read(self, start: int, stop: int) -> List[Decision]:
        """The decisions at positions ``[start, stop)`` read back from the decision log
        (unreadable rows skipped)."""
        if self.path is None or not self.path.exists():
            return []
        out = []
        with self.path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                n = row.get("n") if isinstance(row, dict) else None
                if isinstance(n, int) and start <= n < stop:
                    out.append(_decision(row))
        return out

    def scores(self) -> List[tuple]:
        """(action, reward) of each decision that can be read back, oldest first."""
        with self._lock:
            return self._scores[-self.keep:] if self.keep else []

    # ----------------------------------------------------------- its file
    def attach(self, path, count: int = 0) -> None:
        """Keep the decisions in ``path`` from now: what is there is read back (the newest
        ``hot`` into memory); ``count`` is how many it had made when last saved."""
        path = Path(path)
        self.path = path
        found = self._load_rows(path)
        self.total = max(int(count), (found[-1].get("n", -1) + 1) if found else 0, len(found))
        tail = [r for r in found if isinstance(r.get("n"), int) and r["n"] >= self.total - self.keep]
        self._items = [_decision(r) for r in tail[max(len(tail) - self.hot, 0):]]    # the newest hot
        self._scores = [(str(r.get("action", "")), float(r.get("reward", 0.0) or 0.0)) for r in tail]
        self._file_rows = len(found)

    def save_to(self, path) -> None:
        """Write the ones that can be read back to ``path`` (a Mind saved somewhere else
        than its home); a Mind with no home makes it its home."""
        path = Path(path)
        if self.path is not None and path.resolve() == self.path.resolve():
            return
        first = self.first_kept
        self._write(path, [{"n": first + i, **asdict(d)} for i, d in enumerate(self._between(first, self.total))])
        if self.path is None:
            self.path, self._file_rows = path, self.total - first
            del self._items[:max(len(self._items) - self.hot, 0)]    # all but the newest hot

    @staticmethod
    def _load_rows(path: Path) -> List[Dict[str, object]]:
        """The complete rows of ``path`` (a line cut short by a crash is cut off)."""
        if not path.exists():
            return []
        data = path.read_bytes()
        end = data.rfind(b"\n") + 1
        if end != len(data):
            os.truncate(path, end)
        rows = []
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("n"), int):
                rows.append(row)
        return rows

    @staticmethod
    def _write(path: Path, rows: Sequence[Dict[str, object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, default=str) + "\n")
        partial.replace(path)

    def _compact(self) -> None:
        """The file cut back to the newest ``keep`` (written aside, then renamed in)."""
        first = self.first_kept
        rows = [r for r in self._load_rows(self.path) if r["n"] >= first]
        self._write(self.path, rows)
        self._file_rows = len(rows)


@dataclass
class Goal:
    """What it is trying to get better at, chosen from its own weaknesses."""

    domain: str
    reason: str
    accuracy_at_start: float
    started: float = field(default_factory=time.time)


def _bonds_of(session):
    """The bonds kept beside the session's people memory (``brain/selfhood/bonds.py``),
    shared by everything that runs on this session; None without a life memory."""
    found = getattr(session, "bonds", None)
    if found is not None:
        return found
    life = getattr(session, "life", None)
    root = getattr(life, "root", None)
    if root is None:
        return None
    from ..selfhood.bonds import beside_people

    found = beside_people(root / "people")
    owner = getattr(getattr(life, "people", None), "owner", None)
    if owner is not None:
        found.enrol_owner(owner.pid)              # its person: a warm start
    session.bonds = found
    return found


# ------------------------------------------------------------------------- mind
class Mind:
    """A self that decides what to do, including when to pick up a borrowed model.

    The policy (the brain's basal ganglia, held in float32) chooses each action; a
    borrowed model is asked for knowledge only under a chosen ``consult`` or
    ``use_tool``. The voice, if any, words the reply and any question from content the
    self supplies. ``want`` switches the goal drive: with ``want=False`` the weakest
    domain is still recorded as the goal, and nothing pursues it.

    ``body`` is its body schema, read-only (``brain.selfhood.body.BodyView``): the
    parts it is made of and what each can do. With one, every moment's perception
    carries how much of the body is usable (two interoceptive channels), ``embody``
    keeps its consultants to what its connected parts carry — an aux brain or hosted
    model is taken up the moment its part joins and let go when the part leaves,
    through ``instrument_loader`` (the owner's ``load_instrument``) — each with an
    innate prior from its part's measurements, and changes to the body go into its
    autobiography. Consultants the owner named are never let go.
    """

    #: The policy's inputs queued a turn at a time for ``improve``, one entry each a turn, so they
    #: stay aligned: whatever bounds or clears them (``live_in_world``'s) takes them all from here.
    #: Which words it heard joined them with the values for the choice of mind; bounded without
    #: it, the heard ran ahead of the states and the next step of the policy stopped there.
    PENDING = ("_pending_states", "_pending_heard", "_pending_actions", "_pending_rewards")

    def __init__(
        self,
        session,
        instruments: Optional[Instruments] = None,
        toolbox: Optional[ToolBox] = None,
        self_model=None,
        journal: Optional[Path] = None,
        max_deliberation: int = 3,
        policy_learning_rate: float = 1e-4,
        explore: bool = True,
        want: bool = True,
        body=None,
        instrument_loader: Optional[Callable[[str], object]] = None,
    ):
        from ..selfhood import SelfModel

        self.session = session
        self.brain = session.model
        # `is None`, never `or`: an empty ToolBox or a newborn SelfModel has length 0
        # and is falsy, and `or` would silently swap in a different object — the
        # caller's toolbox would stay empty and the caller would save a self-model
        # this mind never wrote to.
        self.instruments = instruments if instruments is not None else Instruments()
        self.toolbox = toolbox if toolbox is not None else ToolBox()
        self.self_model = self_model if self_model is not None else SelfModel()
        self.journal = Path(journal) if journal else None
        self.max_deliberation = max_deliberation
        self.explore = explore
        self.want = bool(want)
        self.decisions = Decisions(keep=MAX_DECISIONS)
        self.goal: Optional[Goal] = None
        self.advisors = Advisors()
        # The body: read-only, and nothing in it reaches a device.
        self.body = body
        self._load_instrument = instrument_loader
        self._embodied: Dict[str, str] = {}     # consultants its parts brought: name -> spec
        self._unloadable: set = set()           # specs that would not load, until they go
        self._body_version: Optional[int] = None
        self._body_seen = 0                     # body events already in its autobiography
        self._asked: str = ""
        self._asked_later = False               # the consult just made answers later (take_advice)
        # Questions to advisors that answer later, by advisor: what was asked, the domain it is
        # judged in, and the consult's place among the rewards the policy has yet to learn from.
        self._awaiting: Dict[str, Dict[str, object]] = {}
        self._improvements = 0                  # times ``improve`` has learned from (and cleared) them
        self._heard: str = ""
        self._step = 0
        # How it tunes its core, learned from what each way of training did for it, and
        # the gate its changes to its own code go through (set by whoever runs it).
        from .tuning import Tuner

        self.tuner = Tuner()
        self.selfchange = None
        self.last_change = None
        # What its own speech wrote (the draft, before any borrowed voice words the
        # reply): the self-recognition measure reads these, never templates or a voice.
        self.own_words: List[str] = []
        self._pending_states: List[torch.Tensor] = []
        self._pending_heard: List[Optional[torch.Tensor]] = []
        self._pending_actions: List[int] = []
        self._pending_rewards: List[float] = []
        # Rows not yet appended to the logs ``write_logs`` keeps.
        self._unwritten: Dict[str, List[Dict[str, object]]] = {
            "decisions": [], "competence": [], "instruments": [],
            "thoughts": [],         # >>> think: its inner speech (brain/agency/thinking.py) <<<
            "requests": [],         # friendship: what it was asked and what it chose
        }
        self._calls_accounted = self.instruments.calls
        self._logs: Optional[str] = None        # the prefix its logs go to, once known

        # The policy is the only part that learns live. That matches AWAKE_PLASTIC in
        # brain/autonomy/consolidate.py: what it chooses adapts within a conversation,
        # what it perceives waits for sleep. It is held in float32 whatever the brain's
        # dtype, before the optimizer is made, so the optimizer steps float32 weights:
        # on bf16 weights an Adam step of ~1e-4 is below half an ulp for any weight
        # above ~0.03 and rounds away. BasalGanglia casts its input to its own dtype.
        self.brain.basal_ganglia.float()
        self.optimizer = torch.optim.AdamW(
            self.brain.basal_ganglia.parameters(), lr=policy_learning_rate,
        )
        _install_builtin_tools(self)
        # >>> friendship (docs/friendship.md): every request is a choice it may decline,
        # weighed against its own needs, wants and plans (brain/agency/requests.py); its
        # bonds (brain/selfhood/bonds.py) — the life memory's, when there is one; who a
        # speaker is to it (``who``: speaker -> (bond key, name)); what it is absorbed in
        # (``doing``: () -> (phrase, 0..1, activity verb)). Nothing rewards complying.
        from .requests import Requests

        self.requests = Requests()
        self.bonds = _bonds_of(session)
        self.who: Optional[Callable[[str], tuple]] = None
        self.doing: Optional[Callable[[], tuple]] = None
        self.last_request = None
        # <<< friendship
        # Its computer (brain/agency/computer.py, docs/computer.md): look-ups on the
        # internet while it sits at the study desk; set by whoever runs it (open_computer).
        self.computer = None
        if body is not None:
            # Each moment's perception reads how much of the body is usable.
            session.body = body
            self.embody()

    # ------------------------------------------------------------- the self
    def state(self):
        """The measured interoceptive state, or None before the first perception."""
        observation = self.session.self_observation
        return observation["state"] if observation else None

    def confidence(self) -> float:
        """Its measured confidence now, 0..1 (0.5 before the first perception)."""
        state = self.state()
        return float(state.confidence) if state is not None else 0.5

    def how_are_you(self) -> str:
        """A first-person account rendered from measured values, never generated."""
        told = self.self_model.describe(self.state())
        if self.body is not None:
            told += " " + self.body.describe()
        return told

    # ----------------------------------------------------------------- the body
    def embody(self) -> List[str]:
        """Know the body as it is now, and return what changed.

        Its new events go into the autobiography (``kind="body"``). When its parts
        have changed, the consultants follow: an advisor a connected part carries and
        it does not yet hold is taken up through ``instrument_loader`` — one that will
        not load is not tried again until its part leaves — and one its parts brought
        that no connected part carries any more is let go. Consultants the owner named
        stay whatever their part does. Every consultant a part carries gets an innate
        prior from that part's measurements. Nothing here reaches a device: it reads
        the body, and the loader is the owner's.
        """
        body = self.body
        if body is None:
            return []
        changes: List[str] = []
        for event in body.events_since(self._body_seen):
            self._body_seen = max(self._body_seen, event.seq)
            self.self_model.remember_self(
                kind="body", text=event.text, state=self.state(),
                age_years=self.session.state.age_years,
                salience=_BODY_SALIENCE.get(event.kind, 0.3), timestamp=event.time)
            changes.append(event.text)
        if body.version == self._body_version:
            return changes
        self._body_version = body.version
        offered = {offer.name: offer for offer in body.offered()}
        consultants = self.instruments.consultants
        for name in [n for n in self._embodied if n not in offered]:
            self._embodied.pop(name)
            consultants.pop(name, None)
            changes.append(f"let go of {name}: no part of it carries it now")
        self._unloadable &= {offer.spec for offer in offered.values()}
        for name, offer in offered.items():
            if name in consultants or offer.spec in self._unloadable:
                continue
            model = (self._load_instrument(offer.spec)
                     if self._load_instrument is not None else None)
            if model is None:
                self._unloadable.add(offer.spec)
                continue
            consultants[name] = model
            self._embodied[name] = offer.spec
            changes.append(f"took up {name}, which {offer.part} carries")
        for name in consultants:
            if name in offered:
                self._know(name)
        return changes

    @property
    def carried(self) -> List[str]:
        """The consultants its parts brought (not ones the owner named), by name."""
        return sorted(self._embodied)

    def _know(self, name: str, latency: Optional[float] = None) -> None:
        """An innate prior for advisor ``name`` from what its part measured."""
        prior = self.body.prior(name, latency=latency) if self.body is not None else None
        if prior is not None:
            self.advisors.instinct(name, prior.score, prior.basis)

    def consultable(self) -> List[str]:
        """The consultants it can ask now: those whose part is usable, and those that
        are not a part's (a model on this machine)."""
        consultants = self.instruments.consultants
        # An advisor that answers later is not offered while it answers, nor for a while after it
        # did not (``brain/agency/advisor.py``: ``available``).
        names = [n for n in consultants if not (callable(getattr(consultants[n], "submit", None))
                                                and getattr(consultants[n], "available", True) is False)]
        if self.body is None:
            return names
        return [n for n in names if self.body.usable(n) is not False]

    # ---------------------------------------------------------------- wanting
    def choose_goal(self) -> Optional[Goal]:
        """Pick what to get better at, from its own record of where it fails.

        The weakest domain with enough attempts to be known. Re-chosen every turn, so
        wanting to improve is a standing pursuit rather than a single errand. With
        ``want`` off the domain is still recorded as the goal — the control needs to
        know what it would have pursued — but the session's goal stream is not set, so
        progress there does not reach its affect.
        """
        weakest = self.self_model.weakest()
        if weakest is None:
            self.goal = None
            return None
        entry = self.self_model.competence[weakest]
        if self.want:
            # Progress on the goal is what the self appraises as going well or badly:
            # the session adds this stream's learning progress to goal congruence.
            self.session.goal_stream = f"competence:{weakest}"
        if self.goal is None or self.goal.domain != weakest:
            self.goal = Goal(
                domain=weakest,
                reason=f"{entry.accuracy:.0%} correct over {entry.attempts} attempts — "
                       f"the worst of anything it does"
                       + (", and it overrates itself there" if entry.overconfidence > 0.1 else ""),
                accuracy_at_start=entry.accuracy,
            )
        return self.goal

    @property
    def pursuing(self) -> Optional[Goal]:
        """The goal it is acting on: the goal, unless the drive is switched off."""
        return self.goal if self.want else None

    def progress_on_goal(self) -> float:
        """How much its accuracy in the goal's domain has risen since it took the goal on (0 with
        no goal)."""
        if self.goal is None:
            return 0.0
        entry = self.self_model.competence.get(self.goal.domain)
        return 0.0 if entry is None else entry.accuracy - self.goal.accuracy_at_start

    # ------------------------------------------------------------- deciding
    def _feasible(self) -> List[bool]:
        """What it is actually able to do right now. The rest is masked, not imagined."""
        able = {
            "attend": True,
            "ask": True,
            "consult": bool(self.consultable()),
            "use_tool": len(self.toolbox) > 0 and (self.instruments.voice is not None
                                                   or _improve().has_helpers(self)    # improve
                                                   or self._at_computer()),            # computer
            "read": False,                    # needs a Library, which the session lacks
            "replay": len(self.session.episodic) > 0,
            "report": True,
            "think": _thinking().can_think(self),     # >>> think: its own speech <<<
        }
        return [able[a] for a in ACTIONS]

    @torch.no_grad()
    def decide(self, only: Optional[Sequence[str]] = None) -> Dict[str, object]:
        """The self's policy, over what it can do (``only``: these at most), at the temperature its
        affect sets."""
        outputs = self.session.last_outputs
        memory = outputs.get("choice_input", outputs["memory"])          # connectome
        observation = self.session.self_observation
        temperature = (
            float(observation["temperature"].detach().float().mean().clamp(0.25, 4.0))
            if observation is not None else 1.0
        )
        # And which words it heard, as its values read them (``BasalGanglia.worth``).
        heard = outputs.get("heard_words")
        logits, value = (self.brain.basal_ganglia(memory) if heard is None
                         else self.brain.basal_ganglia(memory, heard))
        logits = logits.float() / temperature
        able = self._feasible()
        if only is not None:            # think: with nothing asked of it, only these (wander_steps)
            able = [can and action in only for can, action in zip(able, ACTIONS)]
        mask = torch.tensor(able, device=logits.device)
        logits = logits.masked_fill(~mask, float("-inf"))
        probabilities = logits.softmax(dim=-1)[0]
        if self.explore:
            index = int(torch.multinomial(probabilities, 1))
        else:
            index = int(probabilities.argmax())
        return {
            "action": ACTIONS[index], "index": index,
            "probability": float(probabilities[index]),
            "probabilities": {a: round(float(p), 6) for a, p in zip(ACTIONS, probabilities)},
            "state": memory.detach().clone(),
            "heard": None if heard is None else heard.detach().clone(),
            "temperature": temperature,
            "self_state": self._self_state(),
        }

    def _self_state(self) -> Dict[str, float]:
        observation = self.session.self_observation
        state = observation.get("state") if observation is not None else None
        if state is None:
            return {}
        return {name: round(float(getattr(state, name, 0.0)), 6) for name in CHANNELS}

    # ------------------------------------------------------------ measuring
    def _record(self, domain: str, correct: float) -> None:
        """One scored attempt — only ever from something actually checked."""
        self.self_model.observe_outcome(domain, correct=correct, confidence=self.confidence())
        self.session.curiosity.observe(f"competence:{domain}", 1.0 - correct)

    def _perceive(self, text: str) -> None:
        """Perceive, and score how much of it it would have said itself."""
        self.session.perceive(text)
        if self.session.last_understanding is not None:
            self._record("grounded_production", self.session.last_understanding)

    # ------------------------------------------------------------ the turn
    def turn(self, heard: str, speaker: str = "you") -> Dict[str, object]:
        """Hear something, decide what to do about it, and answer."""
        return _thinking().drive(self.turn_steps(heard, speaker))

    def turn_steps(self, heard: str, speaker: str = "you"):
        """``turn`` one step at a time: a generator that yields after each moment it perceives and
        each token its speech writes (thinking, then answering), and returns the turn's result. A
        tick short of time takes a few steps and lets the world go on (``live_in_world.py``: a slow
        machine thinks across ticks); driven to its end it is ``turn``."""
        self._account_for_calls_outside_turns()
        self.embody()
        self.take_advice()                     # what an advisor answered since, heard before this
        calls_at_start = self.instruments.calls
        now = time.time()
        self.thought = None         # >>> think: no thought yet this turn <<<
        self._heard, self._speaker_now = heard, speaker
        if heard.strip():
            self.session.state.remember_turn(speaker, heard, now, self.session.state.age_years)
            on_heard(self.session, speaker, heard)                         # life memory
        self._perceive(heard)
        yield 0
        self.choose_goal()
        # >>> friendship: a request is weighed as a choice; who is asking, and how they
        # seem to feel now (its reading of them, when it perceives them)
        asker = self._asker(speaker)
        request_choice = self._weigh_request(heard, asker)
        feeling = self._their_feeling(asker)
        # <<< friendship

        learned: List[str] = []          # what consulting brought in, this turn only
        found: List[str] = []            # what tools returned, this turn only
        question_for_you = ""
        trace: List[Dict[str, object]] = []
        chosen: List[str] = []

        for step in range(max(self.max_deliberation, 1)):
            self._step = step                  # the decision log's step within this turn
            self.embody()                      # a part can join or leave mid-turn
            choice = self.decide()
            before = self.confidence()
            chosen.append(choice["action"])
            if choice["action"] == "report":
                self._log_report(choice, before)
                trace.append({"action": "report", "p": round(choice["probability"], 3)})
                break

            if choice["action"] == "think":     # think: its own inner speech, a token at a time
                detail = yield from self._think_steps(heard)
            else:
                detail = self._act(choice["action"], heard, learned, found)
            if choice["action"] == "ask":
                question_for_you = detail
            # Re-perceive what the action produced, so the change in confidence is
            # caused by the action rather than measured on a stale state. A thought was
            # already re-perceived as its own (thinking.think), and is not scored as heard.
            if detail and choice["action"] != "think":
                self._perceive(detail)
                yield 0
            after = self.confidence()

            reward = after - before
            if self.want:
                reward += 0.5 * self.progress_on_goal()
            # >>> friendship: their feeling better or worse matters by how close it is to
            # them (empathy by closeness); nothing here pays for agreeing or complying
            feeling_now = self._their_feeling(asker)
            reward += self._empathy(asker, feeling, feeling_now)
            feeling = feeling_now if feeling_now is not None else feeling
            # <<< friendship
            asked, self._asked = self._asked, ""
            later, self._asked_later = self._asked_later, False
            if choice["action"] == "consult" and asked and not later:
                # The advisor is judged by what its answer did to the self's
                # confidence — not by the goal term, which no single answer earns.
                self.advisors.credit(asked, self._advice_domain(), after - before)
            self._log(choice, before, after, detail, reward, instrument=asked)
            trace.append({"action": choice["action"], "p": round(choice["probability"], 3),
                          "confidence": [round(before, 3), round(after, 3)],
                          **({"thought": detail[:400]} if choice["action"] == "think" else {}),
                          # it chose to ask and had no words of its own: nothing said, logged
                          **({"silent": True} if choice["action"] == "ask" and not detail else {})})
            if choice["action"] == "ask":
                break                                   # a question waits for you

        draft = ""
        if question_for_you and request_choice is None:
            reply = question_for_you
        else:
            spoken = vars(self).get("_own_voice")       # a stand-in's own voice, all at once
            draft = spoken() if spoken is not None else (yield from self._own_voice_steps())
            if draft.strip():
                self.own_words = (self.own_words + [draft.strip()])[-200:]
            reply = self._reply(learned, found, draft=draft) if request_choice is None else draft
        if request_choice is not None:
            # friendship: what it says about a request is its own speech in that moment, never
            # a fixed sentence and never a borrowed voice's (which could agree for it). Its
            # choice and the measured reason stay data in its record; with no words of its
            # own it says nothing, and the choice is still recorded.
            reply = draft.strip()
            request_choice.said = reply
            self._said_about_request(request_choice)
        self.session.state.remember_turn("being", reply, time.time(),
                                         self.session.state.age_years)
        on_said(self.session, reply)                                       # life memory
        self._remember_self(trace)
        self._close_turn(chosen, calls_at_start)
        return {
            "reply": reply,
            "draft": draft,
            "how": self.state().describe() if self.state() else "",
            "confidence": round(self.confidence(), 3),
            "goal": asdict(self.goal) if self.goal else None,
            "wanting": self.want,
            "deliberation": trace,
            "learned": learned,
            **({"request": request_choice.as_dict()} if request_choice is not None else {}),
        }

    # ------------------------------------------------- think: its mind wandering
    def wander_steps(self, topic: str = ""):
        """Its mind wandering, with nothing asked of it (the default mode network's thought): its
        policy chooses between ``think`` and ``report`` (staying with the world, nothing to say),
        and a thought is had a token at a time and re-perceived as any thought is: it forms
        connections as any moment does (``brain/plasticity.py``). Whether thinking now helps is
        learned as every choice is: the decision is logged with what the thought did to its
        confidence (and its goal), and ``improve`` trains on it, so the rate at which its mind
        wanders is the policy's. Never said aloud. A generator (``turn_steps``); returns the
        thought, or None when it chose not to think."""
        self.thought = None
        self._heard, self._speaker_now, self._step = topic, "", 0
        choice = self.decide(only=("think", "report"))
        before = self.confidence()
        if choice["action"] != "think":
            self._log_report(choice, before)
            return None
        text = yield from self._think_steps(topic, where="idle")
        after = self.confidence()
        reward = after - before
        if self.want:
            reward += 0.5 * self.progress_on_goal()
        self._log(choice, before, after, text, reward)
        return _thinking().current(self)

    # ------------------------------------------------------------- friendship
    def _asker(self, speaker: str) -> tuple:
        """``(bond key, name)`` of whoever is speaking: ``who`` when the owner's code says,
        else the person the life memory recognised, else the name given."""
        if self.who is not None:
            try:
                found = self.who(speaker)
                if found and found[0]:
                    return tuple(found)
            except Exception:  # noqa: BLE001 — not knowing who is a result, not a crash
                pass
        life = getattr(self.session, "life", None)
        recognition = getattr(life, "speaker", None) if life is not None else None
        person = getattr(recognition, "person", None)
        if person is not None and getattr(person, "pid", ""):
            return person.pid, person.name or ""
        name = "" if speaker in ("", "you", "someone") else speaker
        return (name, name) if name else ("", "")

    def situation(self):
        """What it measures in itself now, for weighing a request (``requests.Situation``)."""
        from .requests import Situation

        doing, engaged, activity = ("", 0.0, "")
        if self.doing is not None:
            try:
                doing, engaged, activity = self.doing()
            except Exception:  # noqa: BLE001
                doing, engaged, activity = ("", 0.0, "")
        observation = self.session.self_observation
        temperature = (float(observation["temperature"].detach().float().mean().clamp(0.25, 4.0))
                       if observation is not None and "temperature" in observation else 1.0)
        felt = getattr(self.session, "world_body", None) or {}     # what its body feels
        needs = {"hunger": 1.0 - float(felt["energy"]) if "energy" in felt else 0.0,
                 "fatigue": 1.0 - float(felt["rest"]) if "rest" in felt else 0.0,
                 "pain": float(felt.get("pain", 0.0))}
        situation = Situation.of(self.state(), needs=needs, doing=doing, engaged=engaged,
                                 activity=activity,
                                 want=self.goal.domain if self.pursuing is not None else "")
        situation.temperature = temperature
        return situation

    def _weigh_request(self, heard: str, asker: tuple):
        """Its choice about a request in ``heard`` (``requests.Choice``), or None."""
        from .requests import detect

        request = detect(heard)
        if request is None:
            return None
        request.who, request.label = asker[0], asker[1]
        bond = None
        if self.bonds is not None and request.who:
            owner = getattr(getattr(getattr(self.session, "life", None), "people", None), "owner", None)
            bond = self.bonds.meet(request.who, owner=owner is not None and owner.pid == request.who)
        choice = self.requests.weigh(request, self.situation(), bond)
        self.last_request = choice
        self._request_situation = asdict(self.situation())
        return choice

    def _said_about_request(self, choice) -> None:
        """Log a request's choice once the turn knows what it said (its own words, or ``""``):
        the choice, the measured reason and its situation are data in the ``requests`` log,
        whatever it said or did not say."""
        row = choice.as_dict()
        row["situation"] = getattr(self, "_request_situation", None) or asdict(self.situation())
        if not choice.said:
            row["silent"] = True                   # no words of its own: the choice still counts
        self._unwritten_row("requests", row)

    def _their_feeling(self, asker: tuple) -> Optional[float]:
        """Its reading of how the asker feels now (``empathy.estimate_of``), or None."""
        from ..selfhood.empathy import estimate_of

        if not asker or not asker[0]:
            return None
        world = getattr(self.session, "world", None)
        key = asker[0]
        found = estimate_of(self.session.last_outputs, world, key)
        if found is None and asker[1] and asker[1] != key:
            found = estimate_of(self.session.last_outputs, world, asker[1])
        return found

    def _empathy(self, asker: tuple, before: Optional[float], after: Optional[float]) -> float:
        """``EMPATHY x care x`` the change in how the asker seems to feel."""
        from ..selfhood.empathy import EMPATHY

        if before is None or after is None or self.bonds is None or not asker or not asker[0]:
            return 0.0
        return EMPATHY * self.bonds.care(asker[0]) * (after - before)

    def helped(self, their_change: Optional[float] = None, own_cost: Optional[float] = None) -> None:
        """What helping with the last request it chose to help with did (the life calls
        this a while after it chose to help: ``Living.HELP_TICKS``): learned as what helping
        does, never as reward."""
        if self.last_request is not None:
            self.requests.outcome(self.last_request, their_change, own_cost)

    # -------------------------------------------------------------- actions
    def _act(self, action: str, heard: str, learned: List[str],
             found: Optional[List[str]] = None) -> str:
        """Carry out one chosen action. Instrument calls made here are logged under it."""
        previous = self.instruments.acting
        self.instruments.acting = action
        try:
            if action == "think":
                # >>> think: its own inner speech, not an instrument (brain/agency/thinking.py)
                return _thinking().drive(self._think_steps(heard))
                # <<< think
            if action == "change":
                return self._change_own_code(heard)
            if action == "consult":
                # The question is what it heard (or its goal's domain, or the moment): no
                # first-person line is written for it. Its goal goes to the advisor as data, in
                # the context, so it never reaches the journal its nights learn from (_learn).
                topic = heard.strip() or (self.goal.domain if self.pursuing else IN_VIEW)
                question = topic
                observation = self.session.self_observation
                temperature = (
                    float(observation["temperature"].detach().float().mean().clamp(0.25, 4.0))
                    if observation is not None else 1.0
                )
                who = self.advisors.choose(
                    self.consultable(), self._advice_domain(),
                    temperature=temperature, explore=self.explore,
                )
                context = self._context() + (f"\ngoal: {self.goal.domain}" if self.pursuing else "")
                reply = self.instruments.consult(question, context=context, who=who)
                self._asked = reply["who"]
                if reply.get("pending") or "unavailable" in reply:
                    # It answers later (take_advice), and is judged then: nothing is learned now.
                    self._asked_later = True
                    if reply.get("pending"):
                        self._awaiting[reply["who"]] = {"question": question, "domain": self._advice_domain(),
                                                        "slot": len(self._pending_rewards),
                                                        "generation": self._improvements}
                        return ""
                    return f"(the {reply['who']} is unavailable: {reply['unavailable']})"
                if reply["answer"] and self.body is not None:
                    # How long the answer took, once there is one, refines the prior.
                    model = self.instruments.consultants.get(reply["who"])
                    seconds = (getattr(model, "reported", None) or {}).get("seconds")
                    if isinstance(seconds, (int, float)) and seconds > 0:
                        self._know(reply["who"], latency=float(seconds))
                if reply["answer"]:
                    learned.append(reply["answer"])
                    self._learn(question, reply["answer"], reply["who"])
                return reply["answer"]

            if action == "use_tool":
                result = self._use_tool(heard)
                if found is not None and result:
                    found.append(result)
                return result

            if action == "ask":
                return self._question_for_you(heard)

            if action == "replay":
                recalled = self.session.recall(heard or "recent", top_k=3)
                return " ".join(r.get("text", "") for r in recalled if r.get("text"))

            return ""                                  # attend: just look again
        finally:
            self.instruments.acting = previous

    def _think_steps(self, heard: str, where: str = "conversation"):
        """A chosen ``think`` carried out a token at a time (``thinking.think_now_steps``), with
        what it is acting on set as for every action: returns the thought's words. Its mind
        wandering (``where="idle"``) thinks about ``heard`` as it is (nothing: the moment)."""
        previous = self.instruments.acting
        self.instruments.acting = "think"
        try:
            topic = heard.strip() if where == "idle" else (
                heard.strip() or (self.goal.domain if self.pursuing else IN_VIEW))
            return (yield from _thinking().think_now_steps(self, topic, where=where))
        finally:
            self.instruments.acting = previous

    def _use_tool(self, heard: str) -> str:
        """Ask the voice to pick a tool call, run it, and return what came back.

        The voice proposes; the toolbox decides whether the call is legal; the self
        decided that a tool was worth trying at all. Whatever the voice writes, the
        result is a string: a malformed proposal or a tool that raises is reported
        back, never raised — reading what went wrong is part of learning to use tools.
        """
        # >>> computer: at its computer with no voice to propose a call, it looks up what it
        # was asked, or what it wonders about (brain/agency/computer.py)
        if self.instruments.voice is None and self._at_computer():
            return self.computer.direct(self, heard)
        # <<< computer
        # >>> improve: with no voice to propose a call, the helpers it wrote are asked
        # directly about what it heard (brain/agency/improve.py)
        direct = _improve().use_helper(self, heard)
        if direct is not None:
            return direct
        # <<< improve
        prompt = (
            "Choose one tool call that would help with the request below, or write a new "
            "tool. Reply with JSON only, one of:\n"
            '  {"tool": "<name>", "args": {"<argument>": <value>}}\n'
            '  {"write_tool": {"name": "...", "description": "...", '
            '"source": "def name(...):\\n    ...", "parameters": {"<argument>": "<type>"}}}\n'
            "A tool you write receives its arguments as JSON values and must return "
            "something JSON can represent. It runs in a sandboxed process with no network "
            "access (only the person approving it can grant that), and it cannot run at "
            "all until a person has approved it.\n"
            f"Tools:\n{self.toolbox.catalogue()}\n\nRequest: {heard}\nJSON:"
        )
        try:
            proposal = self.instruments.word(prompt, max_new_tokens=240, purpose="tool")
        except Exception as error:  # noqa: BLE001 — a model failing is a result here
            return f"[use_tool failed] the voice could not propose a call: {_said(error)}"
        call = _first_json(proposal)
        if call is None:
            return "[use_tool] no usable call was proposed"
        if "write_tool" in call:
            return self._write_tool(call["write_tool"])
        if "tool" in call:
            return self._call_tool(call["tool"], call.get("args"))
        return '[use_tool] the proposal had neither "tool" nor "write_tool"'

    # >>> computer --------------------------------------------------- docs/computer.md
    def _at_computer(self) -> bool:
        computer = getattr(self, "computer", None)
        return computer is not None and bool(computer.at)

    def browse(self, topic: str = "") -> Optional[str]:
        """At its computer with nothing asked of it: its policy chooses, as in a turn, and
        if it chooses ``use_tool`` it looks something up about ``topic`` (what it wonders
        about) — the voice proposing the call, or, with none, the computer itself. Logged
        and rewarded like a turn's action; anything else it chooses is left for now.
        Returns what the look-up gave, or None."""
        if not self._at_computer():
            return None
        self._account_for_calls_outside_turns()
        calls_at_start = self.instruments.calls
        self.embody()
        self._heard = topic
        self._step = 0
        choice = self.decide()
        if choice["action"] != "use_tool":
            return None
        before = self.confidence()
        found: List[str] = []
        detail = self._act("use_tool", topic, [], found)
        if detail:
            self._perceive(detail)
        after = self.confidence()
        reward = after - before
        if self.want:
            reward += 0.5 * self.progress_on_goal()
        self._log(choice, before, after, detail, reward)
        self._close_turn(["use_tool"], calls_at_start)
        return detail
    # <<< computer

    def _write_tool(self, spec: object) -> str:
        """The ``write_tool`` action: propose the tool its voice wrote. With the owner's leave it
        approves it itself (it then runs contained, without network); otherwise it waits for the
        owner's ``/approve``. Scored (``writing_tools``) by whether the proposal was taken.
        Returns what happened, as said back."""
        problem = _tool_spec_problem(spec)
        if problem:
            self._record("writing_tools", 0.0)
            return f"[write_tool failed] {problem}"
        name = spec["name"]
        try:
            self.toolbox.propose(name, spec["description"], spec["source"],
                                 **(spec.get("parameters") or {}))
        except Exception as error:  # noqa: BLE001 — what it wrote is reported back
            self._record("writing_tools", 0.0)
            return f"[write_tool failed] {_said(error)}"
        self._record("writing_tools", 1.0)
        if getattr(self.toolbox, "self_approval", False):
            try:
                self.toolbox.self_approve(name)
            except Exception as error:  # noqa: BLE001 — a refusal is reported back
                return (f"[wrote tool {name}] it could not approve it itself ({_said(error)}); "
                        f"waiting for your approval (/approve {name})")
            self.self_model.remember_self(
                kind="change", text=f"helper written: {name}; self-approved, runs contained",
                state=self.state(), age_years=self.session.state.age_years, salience=0.5)
            return f"[wrote tool {name}] approved by itself; runs contained, without network"
        return f"[wrote tool {name}] waiting for your approval (/approve {name})"

    # ------------------------------------------------------------ changing
    def write_change(self, reason: str = "") -> str:
        """Change its own code, for ``reason`` or for the goal it is failing at.

        Its own act, recorded like a chosen action: the voice writes the diff under
        ``change``, the instrument log says so, and the gate (``selfchange.py``) decides
        whether it is kept. Returns what happened, in a line.
        """
        self._account_for_calls_outside_turns()
        mark = self.instruments.calls
        try:
            return self._act("change", reason, [], [])
        finally:
            entries = self.instruments.since(mark)
            self._calls_accounted = self.instruments.calls
            if entries:
                self._unwritten_row("instruments",
                                    self._instrument_record(["change"], entries, "self-change"))

    def _change_own_code(self, reason: str) -> str:
        """The ``change`` action: its voice picks up to two files it may change, writes the
        smallest diff that serves the reason (asked of it, or its goal), and the self-change gate
        (``brain/guard/selfchange.py``, in a process of its own: ``gatekeeper.py``) decides what
        becomes of it. What happened is remembered as an attempt to change itself. Returns it, as
        said back."""
        from ..guard.selfchange import editable_files, extract_diff

        gate = self.selfchange
        if gate is None:
            return "[change] it has no way to change its code here (no gate is set up)"
        # The gate is a process of its own (brain/guard/gatekeeper.py); where it does not answer,
        # or self-change is off here, no diff is written for nothing.
        unavailable = getattr(gate, "unavailable", None)
        closed = unavailable() if callable(unavailable) else ""
        if closed:
            return f"[change] it cannot change its code now: {closed}"
        if self.instruments.voice is None:
            return "[change] it has no voice to write code with"
        # A request to whoever writes the code, as data: its goal and the measured progress.
        why = reason.strip() or (
            f"goal: {self.goal.domain} ({self.goal.reason}); progress {self.progress_on_goal():+.1%}"
            if self.goal else "")
        if not why:
            return "[change] it has no reason to change itself yet: no request and no goal"
        editable = editable_files(gate.repo)
        catalogue = "\n".join(f"  {path} — {summary}" for path, summary in editable)
        choice = self.instruments.word(
            f"You are helping a developing mind change its own code. Its reason: {why}\n"
            f"Files it may change:\n{catalogue}\n"
            f'Answer with JSON only: {{"files": [up to two paths from the list]}}.',
            max_new_tokens=120, purpose="change")
        picked = _first_json(choice) or {}
        # Only paths from the list it was shown are read: a protected file, or one outside
        # its repository (an absolute path, a ``..``), is never read into the next prompt.
        offered = {path for path, _ in editable}
        files = [f for f in (picked.get("files") or []) if isinstance(f, str)]
        files = [f for f in dict.fromkeys(files) if f in offered and (gate.repo / f).is_file()][:2]
        if not files:
            return "[change] the voice did not pick a file it may change"
        sources = "\n\n".join(f"=== {f} ===\n{(gate.repo / f).read_text(encoding='utf-8')}" for f in files)
        answer = self.instruments.word(
            f"Reason for the change: {why}\n\n{sources}\n\n"
            "Write the smallest change that serves the reason, as a unified diff against "
            "these files (paths a/<path> and b/<path>), in one ```diff block. The whole test "
            "suite must still pass. You may add tests under tests/self/.",
            max_new_tokens=1500, purpose="change")
        diff = extract_diff(answer)
        if not diff:
            return "[change] the voice wrote no diff"
        change = gate.propose(why, diff)
        self.last_change = change
        self.self_model.remember_self(
            kind="change",
            text=f"code change tried ({', '.join(change.files) or 'nothing'}) for "
                 f"{why[:120]}: {change.status} — {change.detail[:120]}",
            state=self.state(), age_years=self.session.state.age_years,
            salience=0.8 if change.status == "applied" else 0.4)
        return f"[change {change.id}] {change.status}: {change.detail}"

    def _call_tool(self, name: object, args: object) -> str:
        """The ``use_tool`` action: call a tool by name with a JSON object of arguments. Scored
        (``using_tools``) by whether the call worked; returns the result as said back, or why the
        call was malformed."""
        if not isinstance(name, str) or not name:
            self._record("using_tools", 0.0)
            return (f'[use_tool failed] "tool" must be a tool\'s name as text, not '
                    f"{type(name).__name__}")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            self._record("using_tools", 0.0)
            return (f'[{name} failed] "args" must be a JSON object of argument names to '
                    f"values, not {type(args).__name__}")
        try:
            result: ToolResult = self.toolbox.call(name, **args)
        except Exception as error:  # noqa: BLE001 — ToolBox.call should not raise; if it does
            self._record("using_tools", 0.0)
            return f"[{name} failed] {_said(error)}"
        self._record("using_tools", float(result.ok))
        return result.render()

    def _question_for_you(self, heard: str) -> str:
        """What it would ask you: its own speech's words (inherited speech), or, with the optional
        borrowed voice, its own draft rendered as a question by that voice. The voice only renders:
        it is given its draft, its thought and its measured state, never what was said to it, and
        is never asked to compose a question of its own. No ready-made question: with no words of
        its own it asks nothing (``""``), and the choice to ask is still logged."""
        del heard                       # what it heard reaches it by perception, never the voice
        if self.instruments.voice is None:
            if getattr(self.brain.language_production, "converses", False):
                return self._own_voice().strip()            # its own words, or nothing
            return ""
        draft = self._own_voice()
        if not draft.strip():
            return ""                   # it has nothing to ask: the voice does not speak for it
        prompt = (
            _VOICE_ROLE
            + "It has decided to ask something. Put its own words below into one short "
              "question, in the first person, as it. Ask only what its own words ask; add no "
              "facts, guesses, suggested answers or words of your own.\n\n"
            + self._self_content(draft, learned=(), found=())
            + "\nIts question:"
        )
        text = self.instruments.word(prompt, max_new_tokens=48, purpose="question")
        line = _first_turn(text).split("\n")[0].strip()
        return line or draft.strip()

    # --------------------------------------------------------------- replying
    def _context(self) -> str:
        state = self.state()
        return state.describe() if state else ""

    def _self_content(self, draft: str, learned: Sequence[str] = (), found: Sequence[str] = ()) -> str:
        """Everything the voice may render: only the brain's own content, labelled — its draft (its
        inherited speech's words), its thought this turn, its measured state and confidence, and the
        goal it pursues. Not what an advisor or a tool brought in (``learned``, ``found``: they reach
        the brain by perception, and its draft carries what it made of them), not its memories'
        words, and never what was said to it: the voice renders, it does not answer."""
        del learned, found
        state = self.state()
        goal = self.pursuing
        thought = _thinking().current(self)                 # think: its own, so the voice may use it
        return (
            f"Its own words (its draft, from its own language cortex): {draft.strip()}\n"
            + (f"What it thought this turn (its own inner speech): {thought.text.strip()[:600]}\n"
               if thought is not None else "")
            + f"How it is (measured): {state.describe() if state else 'unknown'}.\n"
            + f"Its own confidence in understanding this (measured): {self.confidence():.2f}.\n"
            + (f"What it is trying to get better at: {goal.domain} ({goal.reason}).\n"
               if goal else "")
        )

    def _reply_prompt(self, learned: Sequence[str], found: Sequence[str], draft: str) -> str:
        """The voice's whole input for a reply: the self's content and the instruction.

        Not the conversation, and not what was said to it: the draft is the self's
        response to that, and anything else the voice could answer from would be the
        voice speaking for itself.
        """
        return (
            _VOICE_ROLE
            + "Put its own words below into one to three short sentences, in the first "
              "person, as it. Say only what its own words, its thought and its measured "
              "state say. Add no facts, names, numbers, examples or opinions that are not "
              "below, and do not answer anything on your own account. Never state more "
              "confidence than its measured confidence.\n\n"
            + self._self_content(draft, learned, found)
            + "\nIts reply, saying only the above:"
        )

    def _reply(self, learned: Sequence[str], found: Sequence[str] = (),
               draft: Optional[str] = None) -> str:
        """What it says: its own draft, or, with the optional borrowed voice, that voice's rendering
        of its own content (``_reply_prompt``: never what was said to it). The brain decides whether
        to speak: with no draft of its own the voice is not asked and it says nothing. A rendering
        goes back into the brain (``_heard_itself``)."""
        if draft is None:
            draft = self._own_voice()
        if self.instruments.voice is None or not draft.strip():
            return draft
        text = self.instruments.word(self._reply_prompt(learned, found, draft),
                                     purpose="reply")
        rendered = _first_turn(text).strip()
        if rendered and rendered != draft.strip():
            self._heard_itself(rendered)
        return rendered or draft

    def _heard_itself(self, rendered: str) -> None:
        """What the borrowed voice rendered goes back into the brain: it is perceived as its own
        words (marked its own in memory, not as something heard), and written into the journal its
        nights learn from after what it was answering, so its own inherited speech learns from the
        rendering at night and its own voice grows. Nothing of the voice's is kept otherwise."""
        with _thinking().inner(self.session):
            self.session.perceive(rendered)
        if self.journal is not None:
            heard = " ".join(str(getattr(self, "_heard", "") or "").split())
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            with self.journal.open("a", encoding="utf-8") as handle:
                handle.write((f"{heard}\n" if heard else "") + f"{rendered.strip()}\n\n")

    def _own_voice(self) -> str:
        """Its own language cortex, unassisted. Weak, and honestly its own. It speaks from
        what the session last perceived (what was heard is in it: the turn perceives it first).

        Honours the session's ``reply_max_bytes`` and ``sample_replies`` settings, the
        same ones ``InteractionSession.respond`` uses.
        """
        return _thinking().drive(self._own_voice_steps())

    @torch.no_grad()
    def _own_voice_steps(self):
        """``_own_voice`` a token at a time (its speech's ``generate_steps``): returns the words."""
        # >>> think: having thought this turn, its words continue from its own thought: in a talk
        # (inherited speech) a line of its thought before its turn, the talk and the thought both
        # (talk.frame); grown speech continues the thought in its thinking format
        from . import talk

        speech = self.brain.language_production
        thought = _thinking().current(self)
        if thought is not None and not getattr(speech, "converses", False):
            return (yield from _thinking().reply_after_steps(self, thought))
        # <<< think
        outputs = self.session.last_outputs
        settings = getattr(self.session, "settings", None) or {}

        def speak(talking: bool):
            options = dict(max_len=int(settings.get("reply_max_bytes", 120)),
                           greedy=not bool(settings.get("sample_replies", True)),
                           temperature=0.7 if talking else 1.0,
                           context=outputs["workspace_tokens"])
            state = outputs.get("production_state", outputs["memory_latent"])     # connectome
            stepping = getattr(speech, "generate_steps", None)
            if callable(stepping) and getattr(type(self.brain), "speak", None) is _brain_speak() \
                    and "speak" not in vars(self.brain):
                ids = yield from stepping(state, **options)
            else:                              # a stand-in brain: its own ``speak``, all at once
                ids = self.brain.speak(state, **options)
            return self.session.tokenizer.decode(ids[0].tolist()).strip()

        return (yield from talk.answer_steps(self.session, speech, self._heard,
                                             getattr(self, "_speaker_now", ""), speak,
                                             thought=thought.text if thought is not None else ""))

    # --------------------------------------------------------------- learning
    def _advice_domain(self) -> str:
        """What an advisor's help is judged against: the goal it is pursuing, if any."""
        return self.goal.domain if self.pursuing else "general"

    def _log(self, choice, before: float, after: float, detail: str, reward: float,
             instrument: str = "") -> None:
        """Record one decision: into the decision log, as a ``decisions`` row for the research
        record, and as the state, action and reward the policy learns from."""
        decision = Decision(
            action=choice["action"], probability=choice["probability"],
            confidence_before=before, confidence_after=after,
            goal=self.goal.domain if self.goal else "", detail=detail[:200], reward=reward,
            probabilities=dict(choice.get("probabilities") or {}), instrument=instrument,
            self_state=dict(choice.get("self_state") or {}), heard=self._heard[:200], step=self._step,
        )
        self.decisions.append(decision)
        self._unwritten_row("decisions", asdict(decision))
        self._pending_states.append(choice["state"])
        self._pending_heard.append(choice.get("heard"))
        self._pending_actions.append(choice["index"])
        self._pending_rewards.append(reward)

    def _log_report(self, choice, confidence: float) -> None:
        """A ``report`` choice: logged for the measures, not trained on.

        It ends deliberation and changes nothing, so it has no effect to score. It is
        kept out of ``decisions`` (the actions that ran, which ``improve`` and
        ``instrument_value`` read) and written to the decision log, so measures of when
        an instrument is chosen see every choice the policy made.
        """
        decision = Decision(
            action="report", probability=choice["probability"],
            confidence_before=confidence, confidence_after=confidence,
            goal=self.goal.domain if self.goal else "",
            probabilities=dict(choice.get("probabilities") or {}),
            self_state=dict(choice.get("self_state") or {}), heard=self._heard[:200], step=self._step,
        )
        self._unwritten_row("decisions", asdict(decision))

    def improve(self, minimum: int = 4) -> Optional[Dict[str, float]]:
        """Train the policy on what its own choices did to it.

        The same advantage-weighted objective the lifespan trainer uses, so what the
        being learns about *when to reach for an instrument* in conversation and what
        it learns in training are one policy, not two. Steps are taken on float32
        weights; if something cast the policy back to a lower precision since, it is
        floated again first.
        """
        if len(self._pending_rewards) < minimum:
            return None
        ganglia = self.brain.basal_ganglia
        if any(p.dtype != torch.float32 for p in ganglia.parameters()):
            ganglia.float()
        ganglia.train()
        states = torch.cat(self._pending_states, dim=0)
        actions = torch.tensor(self._pending_actions, device=states.device)
        rewards = torch.tensor(self._pending_rewards, device=states.device, dtype=torch.float32)
        heard = (torch.cat(self._pending_heard, dim=0)
                 if self._pending_heard and all(h is not None for h in self._pending_heard) else None)
        logits, value = ganglia(states) if heard is None else ganglia(states, heard)
        # What each action is worth is learnt from what the one it carried out did, as in a lived
        # stretch of training (``BasalGanglia.worth``).
        terms = policy_loss(logits, value, actions, rewards, values=ganglia.worth(states, heard))
        self.optimizer.zero_grad(set_to_none=True)
        terms["total"].backward()
        torch.nn.utils.clip_grad_norm_(ganglia.parameters(), 1.0)
        self.optimizer.step()
        ganglia.eval()
        for queued in self.PENDING:
            getattr(self, queued).clear()
        self._improvements += 1
        return {k: float(v.detach()) for k, v in terms.items()}

    # ------------------------------------------------------------------ advice
    def take_advice(self) -> List[Dict[str, object]]:
        """Take in what its advisors that answer later answered since it asked them
        (``brain/agency/advisor.py``; the life calls this every tick, a turn at its start): each
        answer perceived as the advisor's words, kept as told, and judged by what it did to its
        confidence; each failure perceived as that advisor's being unavailable. What came, each
        ``{"who", "question", "answer", "answered", "gain", "seconds"}``."""
        out: List[Dict[str, object]] = []
        for name, model in list(self.instruments.consultants.items()):
            collect = getattr(model, "collect", None)
            if not callable(collect) or not callable(getattr(model, "submit", None)):
                continue
            for answer in collect() or []:
                out.append(self._advised(name, answer))
        return out

    def _advised(self, name: str, answer: Dict[str, object]) -> Dict[str, object]:
        """One advisor's answer taken in: perceived as its words (``NAME: ...``, as a voice in the
        house is: never ``me: ...``), remembered as told (``_learn``), and its effect on confidence
        credited to the advisor and added to the reward of the consult that asked, if the policy
        has not learned from that one yet. A failure is perceived as such, and judged the same way."""
        asked = self._awaiting.pop(name, None) or {}
        question = str(answer.get("question") or asked.get("question") or "")
        text = str(answer.get("answer") or "").strip()
        before = self.confidence()
        if text:
            self._perceive(f"{name}: {text}")
            self._learn(question, text, name)
        else:
            self.session.perceive(f"(the {name} did not answer: {answer.get('reason') or 'no reason given'})")
        gain = self.confidence() - before
        self.advisors.credit(name, str(asked.get("domain") or self._advice_domain()), gain)
        slot = asked.get("slot")
        if isinstance(slot, int) and asked.get("generation") == self._improvements \
                and slot < len(self._pending_rewards):
            self._pending_rewards[slot] += gain
        seconds = answer.get("seconds")
        if text and self.body is not None and isinstance(seconds, (int, float)) and seconds > 0:
            self._know(name, latency=float(seconds))
        return {"who": name, "question": question, "answer": text, "answered": bool(text),
                "gain": round(gain, 6), "seconds": seconds}

    def _learn(self, question: str, answer: str, who: str) -> None:
        """Keep what an instrument said — marked as told, not perceived."""
        key = f"told:{int(time.time()*1000)}"
        self.self_model.attribute(key, "told")
        outputs = self.session.last_outputs
        if outputs is not None:
            self.session.episodic.write(
                self.brain.hippocampus.summarize(outputs["memory"][0]).detach(),
                text=f"Q: {question}\nA: {answer}", salience=1.0 - self.confidence(),
                age_years=self.session.state.age_years, source="told",
                metadata={"key": key, "from": who},
            )
        on_told(self.session, question, answer, who)                       # life memory
        if self.journal is not None:
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            with self.journal.open("a", encoding="utf-8") as handle:
                handle.write(f"{question.strip()}\n{answer.strip()}\n\n")

    def _remember_self(self, trace) -> None:
        """Remember a turn in which it chose something (other than only to report) as an episode
        of its own: what it chose and how confident it was, and, with a goal, whether it is
        getting anywhere (a resolution, else a plateau)."""
        tried = [t["action"] for t in trace if t["action"] != "report"]
        if not tried:
            return
        state = self.state()
        goal = self.pursuing
        progress = self.progress_on_goal()
        kind = "resolution" if goal and progress > 0.0 else ("plateau" if goal else "decision")
        self.self_model.remember_self(
            kind=kind,
            text=f"chose {', '.join(tried)}; confidence {self.confidence():.2f}"
                 + (f"; working on {goal.domain}" if goal else ""),
            state=state, age_years=self.session.state.age_years,
            salience=abs(sum(d.reward for d in self.decisions[-len(tried):])),
        )

    # -------------------------------------------------------------------- logs
    def _unwritten_row(self, kind: str, row: Dict[str, object]) -> None:
        """A row for the logs ``write_logs`` keeps. At most ``MAX_LOG`` wait in memory:
        once the Mind knows where its logs go (``write_logs`` or ``load`` told it), a full
        queue is appended there now; before that, the oldest give way."""
        rows = self._unwritten[kind]
        rows.append(row)
        if len(rows) >= MAX_LOG and self._logs is not None:
            try:
                logs.append(Path(f"{self._logs}.{kind}.jsonl"), rows)
                rows.clear()
                return
            except OSError as error:
                print(f"[mind] its {kind} log could not be written: {error}")
        del rows[:-MAX_LOG]

    def _instrument_record(self, actions: Sequence[str], entries, label: str = ""
                           ) -> Dict[str, object]:
        """One turn's calls, in the shape ``who_decides`` reads (``TurnAudit``).

        ``calls`` holds, for each *knowledge* call (purpose consult or tool), the action
        that was running when it was made — the calls ``who_decides`` licenses against
        the chosen ``actions``. Expression calls (the reply and questions, worded from
        what the self supplied) are listed under ``expression`` with their purpose, so
        they are on the record without being counted as knowledge.
        """
        return {
            "actions": list(actions),
            "calls": [str(e.get("action", "")) for e in entries
                      if e.get("purpose") not in EXPRESSION],
            "expression": [{"purpose": e.get("purpose"), "action": e.get("action", "")}
                           for e in entries if e.get("purpose") in EXPRESSION],
            "purposes": [e.get("purpose") for e in entries],
            "label": label,
            "timestamp": time.time(),
        }

    def _account_for_calls_outside_turns(self) -> None:
        """Calls made since the last turn ended, by code rather than by a turn.

        Nothing in a turn chose them, so they are recorded with no actions — any
        knowledge call among them reads as unlicensed, which is what it is.
        """
        entries = self.instruments.since(self._calls_accounted)
        self._calls_accounted = self.instruments.calls
        if entries:
            self._unwritten_row("instruments",
                                self._instrument_record([], entries, "outside a turn"))

    def _close_turn(self, chosen: Sequence[str], calls_at_start: int) -> None:
        from ..eval.selfhood import competence_snapshot

        entries = self.instruments.since(calls_at_start)
        self._calls_accounted = self.instruments.calls
        self._unwritten_row("instruments", self._instrument_record(chosen, entries))
        snapshot = competence_snapshot(self.self_model,
                                       goal=self.goal.domain if self.goal else "")
        snapshot["wanting"] = self.want
        self._unwritten_row("competence", snapshot)

    def write_logs(self, prefix) -> Dict[str, Path]:
        """Append what the measures read to ``<prefix>.decisions.jsonl``,
        ``<prefix>.competence.jsonl`` and ``<prefix>.instruments.jsonl``.

        With ``prefix`` a checkpoint path these are the files ``selfcheck.py`` reads
        beside it. Each row is written once: what was appended is not written again.

        * **decisions** — one ``Decision`` per choice the policy made, ``report``
          included, each with its full action distribution (``instrument_use``).
        * **competence** — one ``competence_snapshot`` per turn, with the goal held then
          (recorded with the drive off too, as the control needs) and ``wanting``
          (``wanting_to_improve``).
        * **instruments** — one record per turn in the shape of ``TurnAudit``: the
          actions chosen, and the action running at each knowledge call, with expression
          calls listed separately (``who_decides``). Calls made outside any turn get a
          record of their own with no actions.

        Each file holds the current day; earlier days are kept whole beside it, in
        ``<prefix>.logs/<kind>/<day>.jsonl``, and read back with it by ``load_records``
        (``brain/agency/logs.py``).

        Returns the three paths, whether or not anything new was written to each.
        """
        self._account_for_calls_outside_turns()
        self._logs = str(prefix)
        paths: Dict[str, Path] = {}
        for kind in ("decisions", "competence", "instruments", "thoughts",   # think
                     "requests"):                                                # friendship
            path = Path(f"{prefix}.{kind}.jsonl")
            rows = self._unwritten.setdefault(kind, [])
            if rows:
                logs.append(path, rows)
                rows.clear()
            paths[kind] = path
        return paths

    # ------------------------------------------------------------ persistence
    def save(self, path) -> Path:
        """Keep what it learned while talking, so the self develops across sessions.

        The policy is saved whole (float32), with its optimizer, the current goal and the
        instrument log. Written to a temporary file and renamed, so a crash mid-write
        leaves the previous version rather than half of this one. Its decisions are not
        in it: they are appended, as they are made, to ``decisions_path(path)`` beside it
        (``Decisions``); a Mind saved elsewhere than its home writes them there too.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.decisions.save_to(decisions_path(path))
        payload = {
            "version": 1,
            "saved": time.time(),
            "actions": list(ACTIONS),
            "policy": {k: v.detach().cpu() for k, v in
                       self.brain.basal_ganglia.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "decision_log": decisions_path(path).name,    # its decisions are kept there
            "decision_count": len(self.decisions),
            "goal": asdict(self.goal) if self.goal else None,
            "instrument_log": self.instruments.log[-MAX_LOG:],
            "advisors": self.advisors.state(),
        }
        partial = path.with_suffix(path.suffix + ".partial")
        torch.save(payload, partial)
        partial.replace(path)
        return path

    def load(self, path, checkpoint=None) -> Dict[str, object]:
        """Restore what an earlier conversation taught it, without undoing training.

        Two rules, because two processes write this policy. The instrument rows
        (consult, use_tool) are always restored: training masks those actions and never
        moves them, so conversation is their only teacher. The rest of the policy is
        restored only if this file is newer than the brain checkpoint — otherwise a
        training run has happened since, and its policy is the more recent one. Saved
        tensors are cast to the policy's own dtype (float32 under a Mind), whatever
        precision they were saved at.
        """
        path = Path(path)
        if checkpoint is not None:
            self._logs = str(checkpoint)                # its logs, beside its checkpoint
        if not path.exists():
            self.decisions.attach(decisions_path(path))     # its home, from the first choice
            return {"restored": "nothing", "decisions": len(self.decisions)}
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("actions") != list(ACTIONS):
            # >>> think: a policy over an earlier action set is carried forward by name
            # (brain/checkpoint.py); its optimizer moments are for the old shapes.
            from ..checkpoint import migrate_policy

            policy = migrate_policy(payload.get("policy") or {}, payload.get("actions"))
            if policy is None:
                self._load_decisions(path, payload)
                return {"restored": "nothing", "reason": "the action set has changed"}
            payload = {**{k: v for k, v in payload.items() if k != "optimizer"},
                       "policy": policy, "actions": list(ACTIONS)}
            # <<< think

        ganglia = self.brain.basal_ganglia
        current = ganglia.state_dict()
        saved = payload["policy"]
        if any(k not in saved or saved[k].shape != v.shape for k, v in current.items()):
            self._load_decisions(path, payload)
            return {"restored": "nothing", "reason": "the policy's shape has changed"}

        self._account_for_calls_outside_turns()
        newer = checkpoint is None or not Path(checkpoint).exists() or (
            payload["saved"] > Path(checkpoint).stat().st_mtime
        )
        if newer:
            ganglia.load_state_dict({k: v.to(current[k].device, current[k].dtype)
                                     for k, v in saved.items()})
            try:
                self.optimizer.load_state_dict(payload["optimizer"])
            except (ValueError, KeyError):
                pass
            restored = "whole policy"
        else:
            rows = [ACTIONS.index(a) for a in LIVE_ONLY]       # think: training never moves it
            with torch.no_grad():
                for name in ("action_head.2.weight", "action_head.2.bias"):
                    target = dict(ganglia.named_parameters())[name]
                    target[rows] = saved[name][rows].to(target.device, target.dtype)
            restored = "instrument rows (training is newer for the rest)"

        self._load_decisions(path, payload)
        goal = payload.get("goal")
        self.goal = Goal(**goal) if goal else None
        self.instruments.log = list(payload.get("instrument_log", []))
        self.advisors.load_state(payload.get("advisors", {}))
        return {"restored": restored, "decisions": len(self.decisions)}

    def _load_decisions(self, path: Path, payload: Dict[str, object]) -> None:
        """Its decisions, from their file beside ``mind.pt`` (``decisions_path``)."""
        self.decisions.attach(decisions_path(path), count=int(payload.get("decision_count", 0) or 0))

    def instrument_value(self) -> Dict[str, Dict[str, float]]:
        """How much each action has actually helped, from its own record (the decisions
        it keeps: ``Decisions``, the newest ``MAX_DECISIONS``)."""
        table: Dict[str, List[float]] = {}
        for action, reward in self.decisions.scores():
            table.setdefault(action, []).append(reward)
        return {a: {"times": len(r), "mean_reward": sum(r) / len(r)}
                for a, r in table.items()}


def decisions_path(mind_file) -> Path:
    """Where a Mind saved at ``mind_file`` (``<checkpoint>.mind.pt``) keeps its decisions:
    ``<checkpoint>.mind.decisions.log``, JSON lines. Not ``.jsonl``: a fork leaves the logs
    beside the checkpoint out (``brain/research/fork.py``), and a fork's battery reads these.
    It is appended in place, so a kept fork's runs copy it rather than share it by a link;
    forgetting redacts it as text (``.log``)."""
    mind_file = Path(mind_file)
    stem = mind_file.name[:-3] if mind_file.name.endswith(".pt") else mind_file.name
    return mind_file.with_name(stem + ".decisions.log")


def _brain_speak():
    """``Brain.speak``'s function: a brain that speaks as the Brain does speaks a token at a time."""
    from ..brain import Brain

    return Brain.speak


def _thinking():
    """``brain/agency/thinking.py`` — imported when first needed (it imports practice)."""
    from . import thinking

    return thinking


def _improve():
    """``brain/agency/improve.py`` — imported when first needed (it imports practice)."""
    from . import improve

    return improve


#: How much a change in the body matters to its autobiography.
_BODY_SALIENCE = {"joined": 0.6, "left": 0.6, "removed": 0.6, "unavailable": 0.3,
                  "returned": 0.3}


# ------------------------------------------------------------------ the voice
_VOICE_ROLE = (
    "You are the voice of a developing mind. It decides what is said; you only put "
    "what it supplies into words.\n"
)

# A line where a model starts writing the next speaker's turn itself.
_NEXT_SPEAKER = re.compile(
    r"\n\s*(?:you|it|person|the person|user|human|assistant|the mind)\s*:",
    re.IGNORECASE,
)


def _first_turn(text: str) -> str:
    """What a model wrote before it started inventing the next speaker's lines."""
    return _NEXT_SPEAKER.split(text or "", maxsplit=1)[0]


def _said(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _tool_spec_problem(spec: object) -> Optional[str]:
    """What is wrong with a ``write_tool`` proposal's shape, or None if nothing is."""
    if not isinstance(spec, dict):
        return ('"write_tool" must be a JSON object with name, description, source and '
                f"parameters, not {type(spec).__name__}")
    for key in ("name", "description", "source"):
        if not isinstance(spec.get(key), str):
            return f'"{key}" must be text, not {type(spec.get(key)).__name__}'
    parameters = spec.get("parameters")
    if parameters is None:
        return None
    if not isinstance(parameters, dict):
        return ('"parameters" must be a JSON object of argument names to type names, not '
                f"{type(parameters).__name__}")
    for key, kind in parameters.items():
        if not isinstance(key, str) or not isinstance(kind, str):
            return f"parameter {key!r} must name its type as text, not {type(kind).__name__}"
    return None


# -------------------------------------------------------------- built-in tools
def _install_builtin_tools(mind: Mind) -> None:
    box = mind.toolbox
    if "recall" not in box:
        box.add("recall", "search your own episodic memory",
                lambda query: [r.get("text", "") for r in mind.session.recall(query, top_k=5)],
                query="str")
    if "how_am_i" not in box:
        box.add("how_am_i", "read your own measured state and history",
                lambda: mind.how_are_you())
    if "calculate" not in box:
        box.add("calculate", "evaluate an arithmetic expression",
                lambda expression: _safe_arithmetic(expression), expression="str")


#: Bounds that keep every evaluation fast: no value may exceed this in magnitude, no
#: exponent may exceed _MAX_EXPONENT, and the expression is at most _MAX_EXPRESSION
#: characters (which also bounds how deeply it can nest).
_MAX_MAGNITUDE = 10 ** 100
_MAX_EXPONENT = 100
_MAX_EXPRESSION = 200

_BINARY: Dict[type, Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: Dict[type, Callable] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_arithmetic(expression: str):
    """Arithmetic only: numbers, + - * / // % **, unary + and -, and parentheses.

    Parsed, never ``eval``'d, and bounded so that no input can make it slow: every
    intermediate value must stay within 1e100 in magnitude and every exponent within
    100, so ``9**9**9**9`` is refused at its first oversized exponent instead of
    running for ever. Anything else raises ``ValueError``; dividing by zero raises
    ``ZeroDivisionError``, which the toolbox reports like any failure.
    """
    if not isinstance(expression, str):
        raise ValueError("the expression must be text")
    text = expression.strip()
    if not text:
        raise ValueError("the expression is empty")
    if len(text) > _MAX_EXPRESSION:
        raise ValueError(f"the expression is longer than {_MAX_EXPRESSION} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"not an arithmetic expression: {error}") from None
    return _evaluate(tree.body)


def _evaluate(node: ast.AST):
    """The value of one node of a parsed arithmetic expression, every intermediate bounded
    (``_bounded``) and every exponent limited. Anything but numbers, the allowed operators and
    parentheses raises ValueError (see ``_safe_arithmetic``)."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _bounded(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _bounded(_UNARY[type(node.op)](_evaluate(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"exponents above {_MAX_EXPONENT} are not allowed")
        try:
            value = _BINARY[type(node.op)](left, right)
        except OverflowError:
            raise ValueError("the result is too large") from None
        return _bounded(value)
    raise ValueError("only numbers, + - * / // % **, unary + and -, and parentheses "
                     "are allowed")


def _bounded(value):
    if isinstance(value, complex):
        raise ValueError("the result is not a real number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("the result is not a finite number")
    if abs(value) > _MAX_MAGNITUDE:
        raise ValueError("the result is larger than 1e100")
    return value


def _first_json(text: str) -> Optional[dict]:
    """The first JSON object in a model's reply, or None."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        found = json.loads(text[start:end + 1])
                        return found if isinstance(found, dict) else None
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None
