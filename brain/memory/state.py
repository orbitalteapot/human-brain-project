"""MindState: what the being is, as distinct from what it knows.

Weights are semantic memory and change slowly, at consolidation. Everything here changes
continuously — the working trace, the narrative state, drives, the conversation so far —
and previously none of it was saved at all, so every restart was amnesia.

Kept separate from the checkpoint on purpose. Weights are gigabytes and rewritten at
sleep; mind state is kilobytes and rewritten constantly. Saving them together would
either make persistence too expensive to do often or make checkpointing too frequent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch


@dataclass
class Turn:
    """One exchange, stored as text so memory can be read and quoted."""

    speaker: str
    text: str
    timestamp: float
    age_years: float = 0.0


def copy_state(state: "MindState") -> "MindState":
    """A copy of ``state`` to measure from and restore to (``SessionSnapshot``): all of it
    deep-copied but the transcript, whose list is copied and whose turns are shared — a
    turn is only ever appended, never changed in place while it lives. Deep-copying a
    whole life's conversation for every item a measure asked made the daily battery and
    every measure on a fork slower by the day (in the soak, ``docs/soak.md``: 143 of 172
    seconds of the self/other battery on its third morning, ~34 us per turn per item)."""
    import copy

    transcript = state.transcript
    copied = copy.deepcopy(state, {id(transcript): []})
    copied.transcript = list(transcript)
    return copied


@dataclass
class MindState:
    """Everything needed to wake up mid-thought."""

    memory: Optional[torch.Tensor] = None
    narrative: Optional[torch.Tensor] = None
    drives: Optional[torch.Tensor] = None
    # How it was. Persisted with the rest of the mind so reopening the interface
    # tomorrow continues a state, not merely a set of facts.
    interoception: Optional[torch.Tensor] = None
    # The last moment's region summaries, for the connections it formed (connectome).
    sources: Optional[Dict[str, torch.Tensor]] = None
    # What else a moment carries to the next as training carries it — the narrative
    # chunk's pending events, affect's gain on perception, the self-monitor's running
    # scales, the surprise it feels (brain/interface/continuity.py). Kept by its owner.
    continuity: Dict[str, object] = field(default_factory=dict)          # continuity
    experience_seconds: float = 0.0
    steps: int = 0
    sleep_cycles: int = 0
    transcript: List[Turn] = field(default_factory=list)
    segmenter: Dict[str, object] = field(default_factory=dict)
    curiosity: Dict[str, object] = field(default_factory=dict)

    @property
    def age_years(self) -> float:
        """Simulated age, from experience consumed rather than steps taken."""
        return self.experience_seconds / (365.2425 * 24 * 3600)

    def remember_turn(self, speaker: str, text: str, timestamp: float, age_years: float = 0.0) -> None:
        text = text.strip()
        if text:
            self.transcript.append(Turn(speaker, text, timestamp, age_years))

    def recent_dialogue(self, limit: int = 12) -> List[Turn]:
        return self.transcript[-limit:]

    def to(self, device: Union[str, torch.device]) -> "MindState":
        device = torch.device(device)
        for name in ("memory", "narrative", "drives", "interoception"):
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor.to(device))
        if self.sources:                                             # connectome
            self.sources = {k: v.to(device) for k, v in self.sources.items()}
        self.continuity = {k: (v.to(device) if torch.is_tensor(v) else v)    # continuity
                           for k, v in self.continuity.items()}
        return self

    def save(self, path: Union[str, Path]) -> None:
        """Atomic: a crash during a save must not cost the conversation."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "memory": None if self.memory is None else self.memory.detach().cpu(),
            "narrative": None if self.narrative is None else self.narrative.detach().cpu(),
            "drives": None if self.drives is None else self.drives.detach().cpu(),
            "interoception": None if self.interoception is None else self.interoception.detach().cpu(),
            "sources": ({k: v.detach().cpu() for k, v in self.sources.items()}
                        if self.sources else None),                  # connectome
            "continuity": {k: (v.detach().cpu() if torch.is_tensor(v) else v)  # continuity
                           for k, v in self.continuity.items()},
            "experience_seconds": self.experience_seconds,
            "steps": self.steps,
            "sleep_cycles": self.sleep_cycles,
            "transcript": [asdict(t) for t in self.transcript],
            "segmenter": self.segmenter,
            "curiosity": self.curiosity,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> "MindState":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = cls(
            memory=payload.get("memory"),
            narrative=payload.get("narrative"),
            drives=payload.get("drives"),
            interoception=payload.get("interoception"),
            sources=payload.get("sources"),                          # connectome
            continuity=dict(payload.get("continuity") or {}),        # continuity
            experience_seconds=float(payload.get("experience_seconds", 0.0)),
            steps=int(payload.get("steps", 0)),
            sleep_cycles=int(payload.get("sleep_cycles", 0)),
            transcript=[Turn(**t) for t in payload.get("transcript", [])],
            segmenter=payload.get("segmenter", {}),
            curiosity=payload.get("curiosity", {}),
        )
        return state.to(device)

    @classmethod
    def load_or_new(
        cls, path: Optional[Union[str, Path]], device: Union[str, torch.device] = "cpu"
    ) -> "MindState":
        if path is not None and Path(path).exists():
            return cls.load(path, device)
        return cls()
