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

* **Tools it wrote** — from ``<workspace>/tools``, and only those a person approved. The
  approval is read from the header ``ToolBox.save_authored`` writes, not by searching
  the file for the words: a tool whose *source* contained ``Approved: True`` used to be
  approved on the next start without anyone saying yes, which is the one path to running
  its own code the being must not have.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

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


# ------------------------------------------------------------ tools it wrote
# Exactly what ``ToolBox.save_authored`` writes. Parsed rather than searched, so the
# approval is the header's and nothing the tool's own code says can stand in for it.
_AUTHORED = re.compile(
    r'\A"""(?P<description>.*?)\n\nWritten by the being\. '
    r'Approved: (?P<approved>True|False)\.\n"""\n\n(?P<source>.*)\Z',
    re.DOTALL,
)


def read_authored_tool(text: str) -> Optional[Tuple[str, bool, str]]:
    """``(description, approved, source)`` from a saved tool, or None if not one.

    The being writes both the description, which comes before the approval line, and
    the source, which comes after it, and ``save_authored`` escapes neither. So a file
    with a second approval line is refused outright: either half could have been written
    to carry a forged one, and which line is the real header cannot be told.

    The source comes back without the header, so saving it again writes the same file:
    keeping the header as part of the source nested one more docstring into the tool on
    every session it survived.
    """
    if text.count("Written by the being. Approved: ") != 1:
        return None
    match = _AUTHORED.match(text)
    if match is None:
        return None
    source = match["source"]
    if source.endswith("\n"):
        source = source[:-1]                     # the newline save_authored appended
    return match["description"], match["approved"] == "True", source


def _parameters_of(source: str, name: str) -> Dict[str, str]:
    """The arguments of the function ``approve`` will bind, from the source itself.

    ``save_authored`` does not write the parameter schema down, and a tool restored
    without one is catalogued as taking nothing — the voice proposing calls to it would
    be guessing. The signature is the same information, read from the code that runs.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    functions = {
        node.name: node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    entry = functions.get(name) or functions.get("run")
    if entry is None:
        return {}
    arguments = entry.args.posonlyargs + entry.args.args + entry.args.kwonlyargs
    return {
        argument.arg: ast.unparse(argument.annotation) if argument.annotation else "any"
        for argument in arguments
    }


def load_authored_tools(toolbox: ToolBox, directory: Path) -> int:
    """Tools it wrote and a person approved in an earlier session.

    A tool saved while still waiting is left on disk and not restored. A file that is
    not in the form ``save_authored`` writes is skipped, because whether anyone
    approved it cannot be read from it.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    count = 0
    for path in sorted(directory.glob("*.py")):
        parsed = read_authored_tool(path.read_text(encoding="utf-8"))
        if parsed is None:
            print(f"  skipped {path.name}: not a saved tool, so its approval is unknown")
            continue
        description, approved, source = parsed
        if not approved:
            continue
        name = path.stem
        try:
            toolbox.propose(name, description, source, **_parameters_of(source, name))
            toolbox.approve(name)
            count += 1
        except Exception as error:
            # Approval runs the module body, which can raise anything — an import the
            # machine no longer has, say. One broken tool must not stop the being
            # starting; it is dropped for this session and its file left as it was.
            toolbox.reject(name)
            print(f"  skipped {path.name}: {type(error).__name__}: {error}")
    return count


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
    restored = load_authored_tools(toolbox, workspace / "tools")
    print(f"Tools: {len(toolbox)}" + (f" ({restored} it wrote earlier)" if restored else ""))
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
