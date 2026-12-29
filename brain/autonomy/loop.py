"""The awake/asleep state machine of a conversation left alone (``live.py --autonomous``).

Awake is near-pure inference: perceive, update the working trace, decide what to do
next, write episodes. What the being does while awake is chosen by the basal ganglia from
the epistemic action space, weighted by learning progress: it attends to what is teaching
it something, reads what it can currently learn from (a passage at a time, from the folder
the owner allowed, ``--library``), asks about what it cannot resolve alone, and replays.

``unprompted`` is one such moment on the live conversation's own session (the same
hippocampal trace, the same curiosity and segmenter), and ``drive`` runs it on the page
server's event loop whenever nobody has spoken for a while, one at a time with the turns.

Asleep is resting here: sleep pressure (its waking moments, or the hypothalamus's drive)
sends it to rest, its state is saved, and the pressure is relieved. Learning from what it
lived is the night's (``night.py --wait`` on the same checkpoint and state: replay of what
it knew, every change measured and undone if it forgot; ``docs/night.md``), not this loop's.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, Dict, List, Optional

import torch

from ..curiosity import Curiosity
from ..library import Library
from ..memory import EventSegmenter, MindState
from ..regions.basal_ganglia import ACTIONS



def own_words(session, heard: str = "") -> str:
    """Its own speech from the moment it last perceived (``talk.answer``: inherited speech is
    given the moment and ``heard``), or ``""`` when it has no words. Nothing is made up for it."""
    outputs = getattr(session, "last_outputs", None)
    model = getattr(session, "model", None)
    if outputs is None or model is None or not callable(getattr(model, "speak", None)):
        return ""
    from ..agency import talk

    settings = getattr(session, "settings", None) or {}

    def speak(talking: bool) -> str:
        ids = model.speak(outputs.get("production_state", outputs["memory_latent"]),
                          max_len=int(settings.get("reply_max_bytes", 120)),
                          greedy=not bool(settings.get("sample_replies", True)),
                          temperature=0.7 if talking else 1.0,
                          context=outputs.get("workspace_tokens"))
        return session.tokenizer.decode(ids[0].tolist()).strip()

    try:
        return str(talk.answer(session, model.language_production, heard, "", speak) or "").strip()
    except Exception as error:  # noqa: BLE001 — no words is an answer here, not a crash
        print(f"[autonomy] it had no words to ask with ({type(error).__name__}: {error})")
        return ""

class Phase(str, Enum):
    """Whether the loop is awake (choosing and acting) or asleep (resting until sleep pressure is
    relieved)."""

    AWAKE = "awake"
    ASLEEP = "asleep"


@dataclass
class Decision:
    """What the loop chose to do on one awake moment: the action (one of ``ACTIONS``), what it acts on
    (a document's name when it reads), why, and the learning progress the action had when chosen."""

    action: str
    target: str = ""
    reason: str = ""
    progress: float = 0.0


class AutonomyLoop:
    """Runs the being when nobody is prompting it."""

    def __init__(
        self,
        model,
        cfg,
        device,
        state: Optional[MindState] = None,
        library: Optional[Library] = None,
        curiosity: Optional[Curiosity] = None,
        segmenter: Optional[EventSegmenter] = None,
        sleep_after: int = 2_000,
        passage_bytes: int = 320,
    ):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.state = state or MindState()
        self.curiosity = curiosity or Curiosity()
        self.library = library
        self.segmenter = segmenter or EventSegmenter(
            percentile=cfg.event_boundary_percentile, min_windows=cfg.event_min_windows
        )
        # What it is reading: the document, and its chunk's passages still to perceive.
        self.passage_bytes = int(passage_bytes)
        self.reading: str = ""
        self.passages: Deque[str] = deque()
        self.last_surprise = 0.0
        self.last_heard = ""                      # what it perceived last (what it asks about)
        self._asked_at_turn = 0                   # the transcript's length when it asked
        # Sleep pressure builds with waking steps; the hypothalamus also votes.
        self.sleep_after = sleep_after
        self.phase = Phase.AWAKE
        self.awake_steps = 0
        self.pending_question: Optional[str] = None
        self.last_decision: Optional[Decision] = None

        if self.state.curiosity:
            self.curiosity.load_state(self.state.curiosity)
        if self.state.segmenter:
            self.segmenter.load_state(self.state.segmenter)

    # ------------------------------------------------------------------ choose
    def decide(self, outputs: Dict[str, torch.Tensor]) -> Decision:
        """Pick an epistemic action from the policy, modulated by learning progress."""
        logits = outputs["action_logits"][0].detach().float()
        probabilities = logits.softmax(dim=-1).clone()

        # The policy proposes; measured progress disposes. An action whose stream has
        # gone flat is discouraged even when the policy still likes it, which is what
        # stops the being staring at static.
        for index, action in enumerate(ACTIONS):
            probabilities[index] *= 1.0 + self.curiosity.progress(f"action:{action}")

        if self.library is None or not len(self.library):
            probabilities[ACTIONS.index("read")] = 0.0
        if self.pending_question is not None:
            probabilities[ACTIONS.index("ask")] = 0.0
        # The autonomous loop holds no instruments; brain/agency/mind.py does. Choosing
        # something that cannot run would be a decision about nothing.
        probabilities[ACTIONS.index("consult")] = 0.0
        probabilities[ACTIONS.index("use_tool")] = 0.0
        # >>> think: this loop does not carry out inner speech (a Mind does); an action it
        # cannot run is masked, not imagined.
        probabilities[ACTIONS.index("think")] = 0.0
        # <<< think

        if float(probabilities.sum()) <= 0.0:
            choice = "attend"
        else:
            choice = ACTIONS[int(probabilities.argmax())]

        target, reason = "", ""
        if choice == "read" and self.library is not None:
            document = self.library.choose()
            target = document.name if document else ""
            reason = "most learning progress available"
        elif choice == "ask":
            reason = "unresolved after attending"
        elif choice == "replay":
            reason = "consolidating what was seen"

        decision = Decision(choice, target, reason, self.curiosity.progress(f"action:{choice}"))
        self.last_decision = decision
        return decision

    # ------------------------------------------------------------------- awake
    def observe_surprise(self, outputs: Dict[str, torch.Tensor], stream: str = "world",
                         surprise: Optional[float] = None, segment: bool = True) -> bool:
        """Feed prediction error to curiosity and segmentation; report a boundary.

        ``surprise``: as a live session measured it (how wrong the last moment's prediction
        was about this one, graded as training grades it: ``InteractionSession.last_surprise``).
        Without one, this moment's passive prediction against its own workspace. ``segment``:
        False when the segmenter has already heard it (the session's own, which it shares)."""
        if surprise is None:
            predicted = outputs.get("predicted_next")
            if predicted is None:
                predicted = self.model.cerebellum.predict_next_passive(
                    outputs.get("cerebellum_input", outputs["memory"]))  # connectome
            surprise = float(self.model.cerebellum.surprise(predicted, outputs["workspace"]).mean())
        self.last_surprise = float(surprise)
        self.curiosity.observe(stream, self.last_surprise)
        return self.segmenter.observe(self.last_surprise) if segment else False

    # -------------------------------------------------------------- unprompted
    def _passages(self, text: str) -> List[str]:
        """A chunk cut into passages of about ``passage_bytes``, at spaces."""
        words, out, size = text.split(), [], 0
        current: List[str] = []
        for word in words:
            current.append(word)
            size += len(word) + 1
            if size >= self.passage_bytes:
                out.append(" ".join(current))
                current, size = [], 0
        if current:
            out.append(" ".join(current))
        return out

    def unprompted(self, session) -> Dict[str, object]:
        """One moment nobody prompted, lived on a live conversation's ``session``.

        It perceives through the session (its camera and microphone, and the passage it is
        reading, if it is reading), so the moment is in the same trace as its conversation;
        the surprise the session measured feeds curiosity and segmentation, and is credited
        to what it chose a moment ago (learning progress per action); then the policy
        chooses, and what it chose is done: ``read`` takes the next chunk of the document
        that affords the most learning, ``ask`` puts a question to you (shown on the page,
        until someone speaks), ``replay`` recalls what the last passage brings back,
        ``attend`` looks again. When sleep pressure says so, it rests. Returns what happened.
        """
        transcript = len(getattr(session.state, "transcript", ()) or ())
        if self.pending_question is not None and transcript > self._asked_at_turn:
            self.pending_question = None           # someone spoke since it asked
        text = self.passages.popleft() if self.passages else ""
        shared = self.segmenter is getattr(session, "segmenter", None)
        boundaries = self.segmenter.boundaries
        outputs = session.perceive(text)          # which writes an episode at a boundary
        if text:
            self.last_heard = text
        surprise = getattr(session, "last_surprise", None)
        boundary = self.observe_surprise(outputs, surprise=surprise, segment=not shared)
        boundary = boundary or self.segmenter.boundaries > boundaries
        if self.last_decision is not None:
            self.curiosity.observe(f"action:{self.last_decision.action}", self.last_surprise)
        if text and self.library is not None and self.reading:
            self.library.report(self.reading, self.last_surprise)
        self.awake_steps += 1
        decision = self.decide(outputs)
        done: Dict[str, object] = {"action": decision.action, "boundary": bool(boundary),
                                   "surprise": round(self.last_surprise, 6)}
        if decision.action == "read" and self.library is not None:
            chosen = self.library.documents.get(decision.target) if decision.target else None
            chunk = self.library.read(chosen)
            if chunk is not None:
                self.reading = str(chunk["name"])
                self.passages.extend(self._passages(str(chunk["text"])))
                done["read"] = {"name": self.reading, "progress": round(float(chunk["progress"]), 4)}
        elif decision.action == "ask" and self.pending_question is None:
            # What it asks is its own speech in this moment, never a ready-made question: with
            # no words of its own it asks nothing ("", logged as silent), and waits all the same.
            self.pending_question = own_words(session)
            self._asked_at_turn = transcript
            done["asked"] = self.pending_question
            if not self.pending_question:
                done["silent"] = True
        elif decision.action == "replay":
            recalled = session.recall(self.last_heard or "recent", top_k=1)
            done["recalled"] = [r.get("text", "") for r in recalled if r.get("text")][:1]
        if self.should_sleep(outputs):
            done["slept"] = self.sleep()
        return done

    def should_sleep(self, outputs: Optional[Dict[str, torch.Tensor]] = None) -> bool:
        """Enough waking, or the hypothalamus says so."""
        if self.awake_steps >= self.sleep_after:
            return True
        if outputs is not None and self.state.drives is not None:
            return float(self.state.drives[0, 2]) > 0.95  # sleep-pressure drive
        return False

    # ------------------------------------------------------------------ asleep
    def sleep(self) -> Dict[str, object]:
        """Rest: the pressure that sent it is relieved and a sleep cycle counted. What it
        lived is learned from at night (``night.py``), with replay and an undo; nothing
        trains here."""
        self.phase = Phase.ASLEEP
        try:
            return {"rested_after": self.awake_steps, "cycle": self.state.sleep_cycles + 1,
                    "learning": "at night (night.py --wait), not here"}
        finally:
            self.phase = Phase.AWAKE
            self.awake_steps = 0
            self.state.sleep_cycles += 1
            if self.state.drives is not None:
                self.state.drives[:, 2] = 0.0  # rested

    # ---------------------------------------------------------------- persist
    def checkpoint_state(self, path) -> None:
        """Its curiosity and segmenter into the mind state, saved at ``path`` (``live.py``
        does it with every save, so what interests it carries across a restart)."""
        self.state.curiosity = self.curiosity.state()
        self.state.segmenter = self.segmenter.state()
        self.state.save(path)

    def summary(self) -> Dict[str, object]:
        """What the dashboard shows about what it is doing and why."""
        return {
            "phase": self.phase.value,
            "awake_steps": self.awake_steps,
            "sleep_cycles": self.state.sleep_cycles,
            "age_years": round(self.state.age_years, 4),
            "decision": None if self.last_decision is None else {
                "action": self.last_decision.action,
                "target": self.last_decision.target,
                "reason": self.last_decision.reason,
                "progress": round(self.last_decision.progress, 6),
            },
            "pending_question": self.pending_question,
            "reading": self.reading or None,
            "curiosity": self.curiosity.summary(),
            "events": self.segmenter.boundaries,
            "library": None if self.library is None else self.library.summary(),
        }


def drive(app, loop: AutonomyLoop, session, *, every: float = 2.0, quiet: float = 20.0,
          log: Callable[[str], None] = print):
    """Run ``loop.unprompted(session)`` every ``every`` seconds while nobody has spoken for
    ``quiet`` seconds, for as long as the page ``app`` serves (its lifespan). It runs on the
    server's own event loop, where every turn runs too (``brain/interface/server.py``: its
    handlers are ``async`` so that two turns never interleave in one trace), so a turn and
    an unprompted moment never do either. Returns ``app``."""
    import asyncio
    import contextlib

    def spoken_since() -> float:
        transcript = getattr(session.state, "transcript", None) or []
        last = getattr(transcript[-1], "timestamp", 0.0) if transcript else 0.0
        return time.time() - float(last or 0.0)

    async def run() -> None:
        while True:
            await asyncio.sleep(every)
            if spoken_since() < quiet:
                continue
            try:
                loop.unprompted(session)
            except Exception as error:  # noqa: BLE001 — a bad moment does not end its day
                log(f"[autonomy] an unprompted moment failed: {type(error).__name__}: {error}")

    before = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(served):
        task = asyncio.get_running_loop().create_task(run())
        try:
            async with before(served) as state:
                yield state
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    app.router.lifespan_context = lifespan
    return app
