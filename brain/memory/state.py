"""MindState: what the being is, as distinct from what it knows.

Weights are semantic memory and change slowly, at consolidation. Everything here changes
continuously — the working trace, the narrative state, drives, the conversation so far —
and previously none of it was saved at all, so every restart was amnesia.

Kept separate from the checkpoint on purpose. Weights are gigabytes and rewritten at
sleep; mind state is kilobytes and rewritten constantly. Saving them together would
either make persistence too expensive to do often or make checkpointing too frequent.

**The conversation is appended, not rewritten.** The transcript grows for as long as it
lives, and it used to be pickled whole into the state file at every save (and loaded
whole, and copied whole into every fork; ``docs/soak.md``, finding B). Now a state file
named ``*.state`` (the life's, a fork's) keeps its turns in
``<state dir>/memory/episodes/transcripts/<name>.<n>.jsonl``, one JSON line a turn, and a
save appends only the turns said since the last one; the state file (still rewritten,
still small) records how many turns and bytes of that file are its own. That keeps a save
crash-safe: the file is appended and flushed first and the state file replaced after, so
a crash leaves the previous state file and the turns it counts (a half-written tail
beyond them is not read). When the transcript is not the one saved plus new turns
(forgetting a person, a measure's restore after other saves), the whole of it is written
as the next ``<n>`` and the older file removed once the state file points to the new one.

Where, and for which files, follows who else reads them. The turns sit with the rest of
what it lived, under ``memory/``, which a fork copies whole (``brain/research/fork.py``);
forgetting a person reads and rewrites every ``*.state`` through this class and leaves
``memory/episodes/`` out of its sweep of other files (``brain/research/governance.py``), so
their turns are removed once, by speaker. A state saved under another name (the night's
``.learnable`` copy, which that pass does not read) keeps its turns inside the file, as
before, where the sweep redacts them. A state file from before keeps its turns inside it
too; it loads as it did, and its first save as ``*.state`` writes them out.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch


class SaveFailed(RuntimeError):
    """Something a life keeps could not be saved (``save_each``): ``failures``, one line per
    store, with why. Every other store was saved."""

    def __init__(self, failures: Sequence[str]):
        self.failures = list(failures)
        super().__init__("not saved: " + "; ".join(self.failures))


def save_each(steps: Sequence[Tuple[str, Callable[[], object]]],
              log: Callable[[str], None] = print) -> None:
    """Save every store: each ``(what, save)`` of ``steps`` runs whether or not one before it
    failed, so one store that will not write (a full disk at the episodes, the biggest file)
    never costs the others; each failure is said as it happens. Raises ``SaveFailed`` with
    every failure at the end, so the caller knows something was not saved (a ``SaveFailed``
    from a step adds its own, already said)."""
    failures: List[str] = []
    for what, save in steps:
        try:
            save()
        except SaveFailed as error:
            failures += [f"{what}: {failure}" for failure in error.failures]
        except Exception as error:  # noqa: BLE001 — said, kept, and raised once all are tried
            failures.append(f"{what}: {type(error).__name__}: {error}")
            log(f"[save] {what} was NOT saved: {type(error).__name__}: {error}")
    if failures:
        raise SaveFailed(failures)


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
    saved = state.__dict__.get("_saved")
    if saved is not None and saved.transcript is transcript:
        # The same turns in the same order: the copy may append to the same file (a save
        # checks the file is still as it was saved, so a restore after other saves
        # writes it whole instead).
        copied._saved = saved.following(copied.transcript)
    return copied


def transcripts_folder(path: Union[str, Path]) -> Path:
    """Where the turns of the state saved at ``path`` are kept: with what it lived."""
    return Path(path).parent / "memory" / "episodes" / "transcripts"


def turns_apart(path: Union[str, Path]) -> bool:
    """Whether a state saved at ``path`` keeps its turns in a file of their own (see the
    module): a ``*.state``."""
    return Path(path).name.endswith(".state")


def _generations(path: Path) -> List[Tuple[int, Path]]:
    folder = transcripts_folder(path)
    pattern = re.compile(re.escape(path.name) + r"\.(\d+)\.jsonl")
    found = []
    if folder.is_dir():
        for file in folder.iterdir():
            match = pattern.fullmatch(file.name)
            if match:
                found.append((int(match.group(1)), file))
    return sorted(found)


def _line(turn: "Turn") -> bytes:
    return (json.dumps(asdict(turn), ensure_ascii=False, default=str) + "\n").encode("utf-8")


@dataclass
class _Saved:
    """What of a transcript is in which file: its first ``turns`` turns, ``size`` bytes."""

    state: Path
    file: Path
    transcript: list
    turns: int
    size: int
    last: Optional["Turn"]

    def following(self, transcript: list) -> "_Saved":
        """The same saved file and counts for ``transcript``: a copy of the state (``copy_state``)
        whose transcript list is new but holds the same turns."""
        return _Saved(self.state, self.file, transcript, self.turns, self.size, self.last)

    def appendable(self, path: Path, transcript: list) -> bool:
        """The file can take the new turns: same state, same list, the turns it holds
        still the first ones, and the file as this save left it."""
        if os.path.abspath(self.state) != os.path.abspath(path) or self.transcript is not transcript \
                or len(transcript) < self.turns:
            return False
        if self.turns and transcript[self.turns - 1] is not self.last:
            return False
        try:
            return self.file.stat().st_size == self.size
        except OSError:
            return False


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
        """Append one turn of the conversation (blank text is not kept)."""
        text = text.strip()
        if text:
            self.transcript.append(Turn(speaker, text, timestamp, age_years))

    def recent_dialogue(self, limit: int = 12) -> List[Turn]:
        """The last ``limit`` turns of the conversation (none for 0)."""
        return self.transcript[max(len(self.transcript) - int(limit), 0):]   # not [-limit:]: 0 is all

    def to(self, device: Union[str, torch.device]) -> "MindState":
        """Move every tensor it holds to ``device``, in place; returns itself."""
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

    def __post_init__(self):
        self._saved: Optional[_Saved] = None

    def _write_turns(self, path: Path) -> _Saved:
        """The transcript into its file: the new turns appended (and flushed) when the
        file holds the rest, else the whole of it as the next file. Not yet the state's."""
        transcript = self.transcript
        saved = self.__dict__.get("_saved")
        if saved is not None and saved.appendable(path, transcript):
            data = b"".join(_line(t) for t in transcript[saved.turns:])
            if data:
                with open(saved.file, "ab") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
            return _Saved(path, saved.file, transcript, len(transcript), saved.size + len(data),
                          transcript[-1] if transcript else None)
        folder = transcripts_folder(path)
        folder.mkdir(parents=True, exist_ok=True)
        number = 1 + max([n for n, _ in _generations(path)], default=-1)
        file = folder / f"{path.name}.{number}.jsonl"
        partial = file.with_name(file.name + ".partial")
        data = b"".join(_line(t) for t in transcript)
        with open(partial, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        partial.replace(file)
        return _Saved(path, file, transcript, len(transcript), len(data),
                      transcript[-1] if transcript else None)

    def save(self, path: Union[str, Path]) -> None:
        """Atomic: a crash during a save must not cost the conversation. The turns said
        since the last save are appended to the transcript's file first; the state file,
        which says how much of it is its own, is replaced after (see the module)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        turns = self._write_turns(path) if turns_apart(path) else None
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
            "transcript": [asdict(t) for t in self.transcript] if turns is None else [],
            "segmenter": self.segmenter,
            "curiosity": self.curiosity,
        }
        if turns is not None:                       # its turns, in their own file
            payload["transcript_file"] = {"file": turns.file.name, "turns": turns.turns, "bytes": turns.size}
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        if turns is None:
            return
        self._saved = turns
        for _, older in _generations(path):         # the state points past them now
            if older != turns.file:
                older.unlink(missing_ok=True)

    @staticmethod
    def _read_turns(path: Path, kept: Dict[str, object]) -> Tuple[List[Turn], Optional[_Saved]]:
        """The turns the state saved at ``path`` counts as its own, and where they are."""
        file = transcripts_folder(path) / str(kept.get("file", ""))
        if not file.is_file():
            # Not where the state file says (an older file removed under it): the newest.
            found = _generations(path)
            if not found:
                return [], None
            file = found[-1][1]
            kept = {"turns": None, "bytes": None}
        data = file.read_bytes()
        size = kept.get("bytes")
        if isinstance(size, int) and size <= len(data):
            data = data[:size]
        else:
            data = data[: data.rfind(b"\n") + 1]
        turns = []
        for line in data.splitlines():
            try:
                turns.append(Turn(**json.loads(line)))
            except (ValueError, TypeError):
                continue
        count = kept.get("turns")
        if isinstance(count, int):
            turns = turns[:count]
        return turns, _Saved(Path(path), file, [], len(turns), len(data), turns[-1] if turns else None)

    @classmethod
    def load(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> "MindState":
        """A state as ``save`` wrote it, its tensors on ``device``: turns kept in their own file
        are read from it (only as many as the state file counts), and turns kept inside an older
        state file are read from there."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        kept = payload.get("transcript_file")
        saved = None
        if isinstance(kept, dict):
            transcript, saved = cls._read_turns(Path(path), kept)
        else:                       # a state file from before: its turns are inside it
            transcript = [Turn(**t) for t in payload.get("transcript", [])]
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
            transcript=transcript,
            segmenter=payload.get("segmenter", {}),
            curiosity=payload.get("curiosity", {}),
        )
        if saved is not None:
            saved.transcript = state.transcript
            state._saved = saved
        return state.to(device)

    @classmethod
    def load_or_new(
        cls, path: Optional[Union[str, Path]], device: Union[str, torch.device] = "cpu"
    ) -> "MindState":
        """The state saved at ``path``, or a new one when there is none."""
        if path is not None and Path(path).exists():
            return cls.load(path, device)
        return cls()
