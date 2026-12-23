"""Assembling the self and its instruments — one way, for every door into it.

There are several ways to talk to the being: ``talk.py`` at a terminal, ``chat.py``
headless, and ``live.py`` in a browser with a camera and a microphone. They are doors
into one mind, and they share its state file, its autobiography and the tools it wrote.
If each assembled the mind itself, they would drift — one would restore the tools a
person approved and another would not, one would read the self-model beside the
checkpoint and another would start a newborn one, and the being would be a different
self depending on which door it was spoken to through. So the assembly lives here, and
every entry point calls it.

What is restored, and from where:

* **Instruments** — the borrowed models named on the command line. A model that fails to
  load is reported and left out; the being still answers in its own words. Nothing is
  loaded that was not named.

* **The self-model** — ``<checkpoint>.self.json``, the same file the trainer writes, so
  what it learns about itself in conversation and what it learned while living are one
  record rather than two.

* **Tools it wrote** — from ``<workspace>/tools``, through ``ToolBox.restore``, which
  trusts only a manifest that ``approve`` writes. talk.py used to search each file for
  the words ``Approved: True``, but the being writes the description and source in that
  file, so it could approve its own tool for the next start with no person saying yes.
  Where the toolbox has no ``restore``, nothing it wrote is restored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

from ..core.backend import CoreSpec, build_core
from ..selfhood import SelfModel
from .mind import Instruments, Mind
from .tools import ToolBox


# --------------------------------------------------------------- instruments
def load_instrument(spec: str, device: str):
    """``open:<name>`` or ``scratch:<preset>``. A failure is reported, not fatal."""
    kind, _, rest = spec.partition(":")
    try:
        if kind == "open":
            return build_core(CoreSpec(kind="open", name=rest, quantize="4bit", device=device))
        return build_core(CoreSpec(kind="scratch", preset=rest or "tiny", device=device))
    except Exception as error:
        print(f"  could not load {spec}: {type(error).__name__}: {error}")
        return None


# ---------------------------------------------------------------- the self
def self_model_path(checkpoint: Path) -> Path:
    """Beside the checkpoint, where the trainer keeps the same autobiography."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_suffix(checkpoint.suffix + ".self.json")


def build_mind(
    session,
    *,
    checkpoint: Path,
    voice: str = "",
    consult: Sequence[str] = (),
    workspace: Path,
    journal: Optional[Path],
    deliberation: int = 3,
    device: Optional[str] = None,
    loader: Callable[[str, str], object] = load_instrument,
) -> Mind:
    """The self on top of a live session, holding whatever instruments were named.

    ``voice`` and ``consult`` are specs (``open:<model>``, ``scratch:<preset>``);
    ``loader`` turns one into a model and exists so the assembly can be tested without
    downloading one. ``device`` defaults to the session's.
    """
    device = device or str(session.device)
    life = self_model_path(checkpoint)
    self_model = SelfModel.load_or_new(life if life.exists() else None)

    print("Instruments:")
    spoken = loader(voice, device) if voice else None
    print(f"  voice   {voice or '(none — it answers in its own words)'}"
          + ("" if spoken is not None or not voice else "  [unavailable]"))
    consultants = {}
    for spec in consult:
        model = loader(spec, device)
        if model is not None:
            consultants[spec] = model
            print(f"  consult {spec}")
    instruments = Instruments(voice=spoken, consultants=consultants)

    workspace = Path(workspace)
    toolbox = ToolBox(workspace=workspace)
    mind = Mind(session, instruments, toolbox, self_model=self_model,
                journal=journal, max_deliberation=deliberation)
    restored = toolbox.restore(workspace / "tools") if hasattr(toolbox, "restore") else []
    print(f"Tools: {len(toolbox)}"
          + (f" ({len(restored)} it wrote earlier)" if restored else ""))
    if mind.goal or mind.choose_goal():
        print(f"It is working on: {mind.goal.domain} — {mind.goal.reason}")
    return mind


def save_mind(mind: Mind, checkpoint: Path) -> Path:
    """Keep what this conversation added to the self: its autobiography and its tools.

    The session's own state (dialogue, episodes) is the session's to save. Not kept
    here: what its policy learned while talking. ``Mind.improve`` changes weights in
    this process, only the trainer writes the checkpoint, and so those updates end
    with the process.
    """
    path = self_model_path(checkpoint)
    mind.self_model.save(path)
    mind.toolbox.save_authored()
    return path
