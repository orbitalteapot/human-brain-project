"""The self, deciding. Language models are instruments it picks up.

An ordinary LLM agent puts a large model at the centre of a loop and gives it tools.
This is built the other way round, because the owner's requirement was that the sense
of self develops over time and is master over the borrowed models. Mastery here is a
mechanical property, not a framing:

* **Nothing calls a model unless the self's policy selects it.** Each turn the being
  perceives what was said, reads its own measured state, and its trained basal ganglia
  choose among seven epistemic actions. ``consult`` and ``use_tool`` are two of them.
  Actions that cannot run right now are masked rather than imagined.

* **Every choice is scored the same way, by what it did to the self.** After each
  action the being re-perceives and re-measures its confidence. The change is the
  reward, logged with the action, and ``improve`` trains the policy on those logs with
  the same advantage-weighted objective the lifespan trainer uses. An instrument that
  never helps stops being chosen; one that does gets reached for when confidence is low.

* **The voice is borrowed; the state is not.** When an instrument words the reply, the
  prompt is built from measured quantities — confidence, surprise, affect, the goal it
  is pursuing, what it just learned — and the being's own confidence is reported from
  metacognition, never generated. If the instrument is removed, the being still
  answers, in its own (much weaker) voice.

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
established is that the wanting changes what it does, and can be measured doing so.

**Learning from instruments reaches the weights.** What a consulted model says is
written to episodic memory with its source marked ``told`` — the being knows it heard
this rather than saw it — and to a learning journal inside the text corpus, so the next
training run reads it. Asking is how it learns new things; sleep is how they stay.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch

from ..regions.basal_ganglia import ACTIONS, INSTRUMENTS, policy_loss

MAX_LOG = 20_000          # instrument calls kept
MAX_DECISIONS = 20_000    # decisions kept across sessions
from .tools import ToolBox, ToolResult


# ----------------------------------------------------------------- instruments
class Instruments:
    """The borrowed models the self may pick up. None of them is in charge.

    ``voice`` words replies when present. ``consultants`` are asked when the self
    decides it needs to learn something; several can be held, and which one is asked
    is recorded so the self-model can learn which is worth asking.
    """

    def __init__(self, voice=None, consultants: Optional[Dict[str, object]] = None):
        self.voice = voice
        self.consultants: Dict[str, object] = dict(consultants or {})
        if voice is not None and not self.consultants:
            self.consultants["voice"] = voice
        # Every call, with the action the self had chosen when it was made. This is
        # what makes "nothing calls a model unless the self chose to" checkable from
        # records rather than asserted: a consultation or tool proposal logged under
        # any action other than consult or use_tool is a violation.
        self.acting: str = ""
        self.log: List[Dict[str, object]] = []

    def _note(self, purpose: str, who: str) -> None:
        self.log.append({"purpose": purpose, "who": who, "action": self.acting,
                         "time": time.time()})
        del self.log[:-MAX_LOG]

    @property
    def available(self) -> bool:
        return bool(self.consultants)

    def _generate(self, model, prompt: str, max_new_tokens: int) -> str:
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
                max_new_tokens: int = 160) -> Dict[str, str]:
        if not self.consultants:
            return {"who": "", "answer": ""}
        name = who if who in self.consultants else next(iter(self.consultants))
        self._note("consult", name)
        prompt = (
            "You are being consulted by a developing mind that is trying to learn. "
            "Answer accurately and plainly. If you are unsure, say so.\n"
            + (f"Context: {context}\n" if context.strip() else "")
            + f"Question: {question}\nAnswer:"
        )
        return {"who": name,
                "answer": self._generate(self.consultants[name], prompt, max_new_tokens)}

    def word(self, prompt: str, max_new_tokens: int = 200, purpose: str = "reply") -> str:
        """The voice wording something. ``purpose`` is reply, question or tool."""
        if self.voice is None:
            return ""
        self._note(purpose, "voice")
        return self._generate(self.voice, prompt, max_new_tokens)


# ---------------------------------------------------------------------- records
@dataclass
class Decision:
    """One choice the self made, and what it did to the self."""

    action: str
    probability: float
    confidence_before: float
    confidence_after: float
    goal: str = ""
    detail: str = ""
    reward: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class Goal:
    """What it is trying to get better at, chosen from its own weaknesses."""

    domain: str
    reason: str
    accuracy_at_start: float
    started: float = field(default_factory=time.time)


# ------------------------------------------------------------------------- mind
class Mind:
    """A self that decides what to do, including when to use a borrowed model."""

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
        self.decisions: List[Decision] = []
        self.goal: Optional[Goal] = None
        self._pending_states: List[torch.Tensor] = []
        self._pending_actions: List[int] = []
        self._pending_rewards: List[float] = []

        # The policy is the only part that learns live. That matches AWAKE_PLASTIC in
        # brain/autonomy/consolidate.py: what it chooses adapts within a conversation,
        # what it perceives waits for sleep.
        self.optimizer = torch.optim.AdamW(
            self.brain.basal_ganglia.parameters(), lr=policy_learning_rate,
        )
        _install_builtin_tools(self)

    # ------------------------------------------------------------- the self
    def state(self):
        """The measured interoceptive state, or None before the first perception."""
        observation = self.session.self_observation
        return observation["state"] if observation else None

    def confidence(self) -> float:
        state = self.state()
        return float(state.confidence) if state is not None else 0.5

    def how_are_you(self) -> str:
        """A first-person account rendered from measured values, never generated."""
        return self.self_model.describe(self.state())

    # ---------------------------------------------------------------- wanting
    def choose_goal(self) -> Optional[Goal]:
        """Pick what to get better at, from its own record of where it fails.

        The weakest domain with enough attempts to be known, and only if it is not
        already good there. Re-chosen when the current goal is met, so wanting to
        improve is a standing pursuit rather than a single errand.
        """
        weakest = self.self_model.weakest()
        if weakest is None:
            self.goal = None
            return None
        entry = self.self_model.competence[weakest]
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

    def progress_on_goal(self) -> float:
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
            "consult": self.instruments.available,
            "use_tool": len(self.toolbox) > 0 and self.instruments.voice is not None,
            "read": False,                    # needs a Library, which the session lacks
            "replay": len(self.session.episodic) > 0,
            "report": True,
        }
        return [able[a] for a in ACTIONS]

    @torch.no_grad()
    def decide(self) -> Dict[str, object]:
        """The self's policy, over what it can do, at the temperature its affect sets."""
        outputs = self.session.last_outputs
        memory = outputs["memory"]
        observation = self.session.self_observation
        temperature = (
            float(observation["temperature"].detach().float().mean().clamp(0.25, 4.0))
            if observation is not None else 1.0
        )
        logits, value = self.brain.basal_ganglia(memory)
        logits = logits.float() / temperature
        mask = torch.tensor(self._feasible(), device=logits.device)
        logits = logits.masked_fill(~mask, float("-inf"))
        probabilities = logits.softmax(dim=-1)[0]
        if self.explore:
            index = int(torch.multinomial(probabilities, 1))
        else:
            index = int(probabilities.argmax())
        return {
            "action": ACTIONS[index], "index": index,
            "probability": float(probabilities[index]),
            "probabilities": {a: round(float(p), 3) for a, p in zip(ACTIONS, probabilities)},
            "state": memory.detach().clone(),
            "temperature": temperature,
        }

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
        now = time.time()
        if heard.strip():
            self.session.state.remember_turn(speaker, heard, now, self.session.state.age_years)
        self._perceive(heard)
        self.choose_goal()

        learned: List[str] = []
        question_for_you = ""
        trace: List[Dict[str, object]] = []

        for _ in range(max(self.max_deliberation, 1)):
            choice = self.decide()
            before = self.confidence()
            if choice["action"] == "report":
                trace.append({"action": "report", "p": choice["probability"]})
                break

            self.instruments.acting = choice["action"]
            detail = self._act(choice["action"], heard, learned)
            if choice["action"] == "ask":
                question_for_you = detail
            # Re-perceive what the action produced, so the change in confidence is
            # caused by the action rather than measured on a stale state.
            if detail:
                self._perceive(detail)
            after = self.confidence()

            reward = (after - before) + 0.5 * self.progress_on_goal()
            self._log(choice, before, after, detail, reward)
            trace.append({"action": choice["action"], "p": round(choice["probability"], 3),
                          "confidence": [round(before, 3), round(after, 3)]})
            if choice["action"] == "ask":
                break                                   # a question waits for you

        self.instruments.acting = "report"
        reply = question_for_you or self._reply(heard, learned)
        self.instruments.acting = ""
        self.session.state.remember_turn("being", reply, time.time(),
                                         self.session.state.age_years)
        self._remember_self(trace)
        return {
            "reply": reply,
            "how": self.state().describe() if self.state() else "",
            "confidence": round(self.confidence(), 3),
            "goal": asdict(self.goal) if self.goal else None,
            "deliberation": trace,
            "learned": learned,
        }

    # -------------------------------------------------------------- actions
    def _act(self, action: str, heard: str, learned: List[str]) -> str:
        if action == "consult":
            topic = heard.strip() or (self.goal.domain if self.goal else "what I am looking at")
            question = (
                f"{topic}" if not self.goal
                else f"{topic}\n(I am trying to get better at {self.goal.domain}.)"
            )
            reply = self.instruments.consult(question, context=self._context())
            if reply["answer"]:
                learned.append(reply["answer"])
                self._learn(question, reply["answer"], reply["who"])
            return reply["answer"]

        if action == "use_tool":
            return self._use_tool(heard)

        if action == "ask":
            return self._question_for_you(heard)

        if action == "replay":
            recalled = self.session.recall(heard or "recent", top_k=3)
            return " ".join(r.get("text", "") for r in recalled if r.get("text"))

        return ""                                      # attend: just look again

    def _use_tool(self, heard: str) -> str:
        """Ask the voice to pick a tool call, run it, and return what came back.

        The voice proposes; the toolbox decides whether the call is legal; the self
        decided that a tool was worth trying at all. A malformed proposal is a result,
        not a crash — reading what went wrong is part of learning to use tools.
        """
        prompt = (
            "Choose one tool call that would help with the request below, or write a new "
            "tool. Reply with JSON only, one of:\n"
            '  {"tool": "<name>", "args": {...}}\n'
            '  {"write_tool": {"name": "...", "description": "...", "source": "def name(...):\\n    ...", "parameters": {"arg": "type"}}}\n'
            f"Tools:\n{self.toolbox.catalogue()}\n\nRequest: {heard}\nJSON:"
        )
        proposal = self.instruments.word(prompt, max_new_tokens=240, purpose="tool")
        call = _first_json(proposal)
        if call is None:
            return "[use_tool] no usable call was proposed"
        if "write_tool" in call:
            spec = call["write_tool"] or {}
            try:
                self.toolbox.propose(
                    spec.get("name", ""), spec.get("description", ""),
                    spec.get("source", ""), **(spec.get("parameters") or {}),
                )
                self._record("writing_tools", 1.0)
                return (f"[wrote tool {spec.get('name')}] waiting for your approval "
                        f"(/approve {spec.get('name')})")
            except ValueError as error:
                self._record("writing_tools", 0.0)
                return f"[write_tool failed] {error}"
        result: ToolResult = self.toolbox.call(call.get("tool", ""), **(call.get("args") or {}))
        self._record("using_tools", float(result.ok))
        return result.render()

    def _question_for_you(self, heard: str) -> str:
        """What it would ask you. Worded by the voice if there is one."""
        if self.instruments.voice is not None:
            text = self.instruments.word(
                purpose="question", prompt=
                "A developing mind is unsure about what it was just told and wants to "
                f"ask one short question to understand it.\nIt was told: {heard}\n"
                "Its question:", max_new_tokens=48,
            )
            if text:
                return text.split("\n")[0]
        return f"I'm not sure I understand '{heard[:80]}'. Can you say more?"

    # --------------------------------------------------------------- replying
    def _context(self) -> str:
        state = self.state()
        return state.describe() if state else ""

    def _reply(self, heard: str, learned: Sequence[str]) -> str:
        """The voice is borrowed; what it is asked to say comes from the self."""
        if self.instruments.voice is None:
            return self._own_voice(heard)

        state = self.state()
        recent = self.session.state.recent_dialogue(6)
        history = "\n".join(f"{t.speaker}: {t.text}" for t in recent[:-1])
        prompt = (
            "You are giving voice to a developing mind. Speak in the first person, as it. "
            "Say only what its state and memory support; never claim certainty it does "
            "not have.\n"
            f"How it is right now (measured): {state.describe() if state else 'unknown'}.\n"
            f"Its own confidence in understanding this: {self.confidence():.2f}.\n"
            + (f"What it is trying to get better at: {self.goal.domain} ({self.goal.reason}).\n"
               if self.goal else "")
            + (f"What it just learned by asking: {' '.join(learned)[:600]}\n" if learned else "")
            + (f"Conversation so far:\n{history}\n" if history else "")
            + f"you: {heard}\nit:"
        )
        text = self.instruments.word(prompt)
        return text.split("\nyou:")[0].strip() or self._own_voice(heard)

    @torch.no_grad()
    def _own_voice(self, heard: str) -> str:
        """Its own language cortex, unassisted. Weak, and honestly its own."""
        outputs = self.session.last_outputs
        ids = self.brain.speak(
            outputs["memory_latent"], max_len=120, greedy=False,
            context=outputs["workspace_tokens"],
        )
        return self.session.tokenizer.decode(ids[0].tolist()).strip()

    # --------------------------------------------------------------- learning
    def _log(self, choice, before: float, after: float, detail: str, reward: float) -> None:
        self.decisions.append(Decision(
            action=choice["action"], probability=choice["probability"],
            confidence_before=before, confidence_after=after,
            goal=self.goal.domain if self.goal else "", detail=detail[:200], reward=reward,
        ))
        self._pending_states.append(choice["state"])
        self._pending_actions.append(choice["index"])
        self._pending_rewards.append(reward)

    def improve(self, minimum: int = 4) -> Optional[Dict[str, float]]:
        """Train the policy on what its own choices did to it.

        The same advantage-weighted objective the lifespan trainer uses, so what the
        being learns about *when to reach for an instrument* in conversation and what
        it learns in training are one policy, not two.
        """
        if len(self._pending_rewards) < minimum:
            return None
        self.brain.basal_ganglia.train()
        states = torch.cat(self._pending_states, dim=0)
        actions = torch.tensor(self._pending_actions, device=states.device)
        rewards = torch.tensor(self._pending_rewards, device=states.device, dtype=torch.float32)
        logits, value = self.brain.basal_ganglia(states)
        terms = policy_loss(logits, value, actions, rewards)
        self.optimizer.zero_grad(set_to_none=True)
        terms["total"].backward()
        torch.nn.utils.clip_grad_norm_(self.brain.basal_ganglia.parameters(), 1.0)
        self.optimizer.step()
        self.brain.basal_ganglia.eval()
        self._pending_states.clear()
        self._pending_actions.clear()
        self._pending_rewards.clear()
        return {k: float(v.detach()) for k, v in terms.items()}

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
        if self.journal is not None:
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            with self.journal.open("a", encoding="utf-8") as handle:
                handle.write(f"{question.strip()}\n{answer.strip()}\n\n")

    def _remember_self(self, trace) -> None:
        tried = [t["action"] for t in trace if t["action"] != "report"]
        if not tried:
            return
        state = self.state()
        progress = self.progress_on_goal()
        kind = "resolution" if progress > 0.0 else ("plateau" if self.goal else "decision")
        self.self_model.remember_self(
            kind=kind,
            text=f"chose {', '.join(tried)}; confidence {self.confidence():.2f}"
                 + (f"; working on {self.goal.domain}" if self.goal else ""),
            state=state, age_years=self.session.state.age_years,
            salience=abs(sum(d.reward for d in self.decisions[-len(tried):])),
        )

    # ------------------------------------------------------------ persistence
    def save(self, path) -> Path:
        """Keep what it learned while talking, so the self develops across sessions.

        The policy is saved whole, with its optimizer, the decision log, the current
        goal and the instrument log. Written to a temporary file and renamed, so a
        crash mid-write leaves the previous version rather than half of this one.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "saved": time.time(),
            "actions": list(ACTIONS),
            "policy": {k: v.detach().cpu() for k, v in
                       self.brain.basal_ganglia.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "decisions": [asdict(d) for d in self.decisions[-MAX_DECISIONS:]],
            "goal": asdict(self.goal) if self.goal else None,
            "instrument_log": self.instruments.log[-MAX_LOG:],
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
        training run has happened since, and its policy is the more recent one.
        """
        path = Path(path)
        if not path.exists():
            return {"restored": "nothing"}
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("actions") != list(ACTIONS):
            return {"restored": "nothing", "reason": "the action set has changed"}

        ganglia = self.brain.basal_ganglia
        current = ganglia.state_dict()
        saved = payload["policy"]
        if any(k not in saved or saved[k].shape != v.shape for k, v in current.items()):
            return {"restored": "nothing", "reason": "the policy's shape has changed"}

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
            rows = [ACTIONS.index(a) for a in INSTRUMENTS]
            with torch.no_grad():
                for name in ("action_head.2.weight", "action_head.2.bias"):
                    target = dict(ganglia.named_parameters())[name]
                    target[rows] = saved[name][rows].to(target.device, target.dtype)
            restored = "instrument rows (training is newer for the rest)"

        self.decisions = [Decision(**d) for d in payload.get("decisions", [])]
        goal = payload.get("goal")
        self.goal = Goal(**goal) if goal else None
        self.instruments.log = list(payload.get("instrument_log", []))
        return {"restored": restored, "decisions": len(self.decisions)}

    def instrument_value(self) -> Dict[str, Dict[str, float]]:
        """How much each action has actually helped, from its own record."""
        table: Dict[str, List[float]] = {}
        for decision in self.decisions:
            table.setdefault(decision.action, []).append(decision.reward)
        return {a: {"times": len(r), "mean_reward": sum(r) / len(r)}
                for a, r in table.items()}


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


_ARITHMETIC = re.compile(r"^[\d\s\.\+\-\*/\(\)%]+$")


def _safe_arithmetic(expression: str) -> float:
    """Arithmetic only. A calculator that ``eval``s arbitrary text is not a calculator."""
    if not _ARITHMETIC.match(expression or ""):
        raise ValueError("only digits, spaces and + - * / % ( ) are allowed")
    return eval(expression, {"__builtins__": {}}, {})  # noqa: S307 — filtered above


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
