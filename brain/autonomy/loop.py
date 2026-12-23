"""The awake/asleep state machine.

Awake is near-pure inference: perceive, update the working trace, decide what to do
next, write episodes. Only the hippocampus and its neighbours learn, at a very low rate.
This is not a compromise — a full backward pass through a billion parameters cannot run
at interactive rates, and the brain that inspired it does not try.

Asleep is where the learning happens, on replayed episodes mixed with corpus samples.

What the being does while awake is chosen by the basal ganglia from the epistemic action
space, weighted by learning progress: it attends to what is teaching it something, reads
what it can currently learn from, and asks about what it cannot resolve alone.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional

import torch

from ..curiosity import Curiosity
from ..library import Library
from ..memory import EventSegmenter, MindState
from ..regions.basal_ganglia import ACTIONS


class Phase(str, Enum):
    AWAKE = "awake"
    ASLEEP = "asleep"


@dataclass
class Decision:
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
        consolidator=None,
        sleep_after: int = 2_000,
        continuity=None,
    ):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.state = state or MindState()
        # >>> continuity: its moments are assembled as training's are, and carry the
        # same stream as the conversation sharing its state (``session.continuity``).
        if continuity is None:
            from ..interface.continuity import Continuity

            continuity = Continuity(cfg)
            continuity.begin(self.state, model)
        self.continuity = continuity
        # <<< continuity
        self.curiosity = curiosity or Curiosity()
        self.library = library
        self.segmenter = segmenter or EventSegmenter(
            percentile=cfg.event_boundary_percentile, min_windows=cfg.event_min_windows
        )
        self.consolidator = consolidator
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
    @torch.no_grad()
    def perceive(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        episodic_store: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """One waking moment. Inference only — learning happens during sleep.
        ``video`` / ``audio`` are None for a sense the brain was made without."""
        batch = text.shape[0]
        dtype = self.cfg.torch_dtype
        sensors = torch.zeros(batch, self.cfg.sensor_dim, device=self.device, dtype=dtype)
        # >>> continuity: telemetry, drives, age, narrative, its own state and affect's
        # gain, as training hands them to encode (brain/interface/continuity.py)
        carried = self.continuity.inputs(self.state, batch, self.device, dtype)
        # <<< continuity

        outputs = self.model.encode(
            video=None if video is None else video.to(dtype),
            audio=None if audio is None else audio.to(dtype), text=text,
            sensors=sensors, telemetry=carried["telemetry"], drives=carried["drives"],
            age_fraction=carried["age_fraction"],
            language_gate=torch.ones(batch, 1, device=self.device, dtype=dtype),
            memory=self.state.memory, episodic_store=episodic_store,
            narrative=carried["narrative"], interoception=carried["interoception"],
            affect_gain=carried["affect_gain"],                  # continuity
            decode_visual=False, mask_audio=False,
            previous=self.state.sources,                         # connectome
        )
        self.state.memory = outputs["memory"]
        self.state.sources = outputs.get("sources")              # connectome
        # >>> continuity: drives regulated by the hypothalamus's delta, the narrative's chunk
        self.continuity.after(self.state, self.model, outputs, None, carried)
        # <<< continuity
        self.state.steps += 1
        self.awake_steps += 1
        return outputs

    def observe_surprise(self, outputs: Dict[str, torch.Tensor], stream: str = "world") -> bool:
        """Feed prediction error to curiosity and segmentation; report a boundary."""
        predicted = self.model.cerebellum.predict_next_passive(
            outputs.get("cerebellum_input", outputs["memory"]))  # connectome
        surprise = float(
            self.model.cerebellum.surprise(predicted, outputs["workspace"]).mean()
        )
        self.curiosity.observe(stream, surprise)
        return self.segmenter.observe(surprise)

    def should_sleep(self, outputs: Optional[Dict[str, torch.Tensor]] = None) -> bool:
        """Enough waking, or the hypothalamus says so."""
        if self.awake_steps >= self.sleep_after:
            return True
        if outputs is not None and self.state.drives is not None:
            return float(self.state.drives[0, 2]) > 0.95  # sleep-pressure drive
        return False

    # ------------------------------------------------------------------ asleep
    def sleep(self, corpus_batches: Callable[[int], List[tuple]], rounds: int = 32,
              evaluate: Optional[Callable[[], Dict[str, float]]] = None) -> Dict[str, object]:
        """Consolidate. Returns what happened, including any rollback."""
        if self.consolidator is None:
            self.awake_steps = 0
            return {"skipped": "no consolidator configured"}

        self.phase = Phase.ASLEEP
        try:
            result = self.consolidator.sleep(corpus_batches, rounds=rounds, evaluate=evaluate)
        finally:
            self.phase = Phase.AWAKE
            self.awake_steps = 0
            self.state.sleep_cycles += 1
            if self.state.drives is not None:
                self.state.drives[:, 2] = 0.0  # rested
        return result

    # ---------------------------------------------------------------- persist
    def checkpoint_state(self, path) -> None:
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
            "curiosity": self.curiosity.summary(),
            "events": self.segmenter.boundaries,
            "library": None if self.library is None else self.library.summary(),
        }
