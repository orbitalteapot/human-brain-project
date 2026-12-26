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
  loaded that was not named. ``advisor:http://HOST:PORT`` is the being's advisor, a large
  open model under llama.cpp's server that answers later (``brain/agency/advisor.py``); what
  its server says it is becomes an innate prior.

* **The self-model** — ``<checkpoint>.self.json``, the same file the trainer writes, so
  what it learns about itself in conversation and what it learned while living are one
  record rather than two.

* **Tools it wrote** — from ``<workspace>/tools``, through ``ToolBox.restore``, which
  trusts only a manifest that ``approve`` writes. talk.py used to search each file for
  the words ``Approved: True``, but the being writes the description and source in that
  file, so it could approve its own tool for the next start with no person saying yes.
  Where the toolbox has no ``restore``, nothing it wrote is restored.

* **Its body** — when the entry point has one (``brain.remote.embody``: this machine,
  and the owner's enrolled devices as the coordinator sees them), the self is given a
  read-only view of it. Consultants its parts carry are taken up and let go as parts
  join and leave, through the same ``loader`` as the named ones.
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
    """``open:<name>``, ``scratch:<preset>``, ``remote:<device|auto>:<model>``,
    ``remote:<device>:aux:<NAME>``, or ``advisor:http://HOST:PORT``. A failure is reported, not
    fatal.

    ``advisor:`` is the being's advisor (``brain/agency/advisor.py``): a large open model under
    llama.cpp's server, asked only when the being consults it, whose answer comes later.

    ``remote:`` is a model hosted on another of the owner's machines. It is reached
    through ``brain.remote``, imported only for such a spec: what comes back can generate
    text with that one model, and nothing else — no other work, no choice of machine.
    ``remote:<device>:aux:<NAME>`` is an aux brain: a small model a phone or CPU-only PC
    serves there, which completes a text prompt (``complete``) and does nothing else.
    """
    kind, _, rest = spec.partition(":")
    try:
        if kind == "advisor":
            from .advisor import advisor_instrument

            return advisor_instrument(spec)
        if kind == "remote":
            from ..remote import remote_instrument

            return remote_instrument(spec)
        if kind == "open":
            return build_core(CoreSpec(kind="open", name=rest, quantize="4bit", device=device))
        return build_core(CoreSpec(kind="scratch", preset=rest or "tiny", device=device))
    except Exception as error:
        print(f"  could not load {spec}: {type(error).__name__}: {error}")
        return None


def consultant_name(spec: str, model) -> str:
    """What the self calls a consultant: the name it gives itself as an advisor, if it
    gives one (an aux brain: ``<device>/<NAME>``, the same however it was named on the
    command line), else the spec it was loaded from."""
    name = getattr(model, "advisor_name", None)
    return name if isinstance(name, str) and name else spec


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
    body=None,
) -> Mind:
    """The self on top of a live session, holding whatever instruments were named.

    ``voice`` and ``consult`` are specs (``open:<model>``, ``scratch:<preset>``,
    ``remote:<device|auto>:<model>``, ``remote:<device>:aux:<NAME>``); a consultant is
    known to the self by its spec, or by the name it gives itself as an advisor (an aux
    brain: ``<device>/<NAME>``), which is what its standing is kept under;
    ``loader`` turns one into a model and exists so the assembly can be tested without
    downloading one. ``device`` defaults to the session's.

    ``body`` is the self's body schema (``brain.selfhood.Body``, kept current by the
    owner's code); the Mind is given ``body.view()``, which reads and does nothing
    else. Consultants the body's parts carry are loaded with ``loader`` too, when
    their part joins — now, or at any later moment of the conversation.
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
            name = consultant_name(spec, model)
            consultants[name] = model
            print(f"  consult {name}" + ("" if name == spec else f"  ({spec})"))
    instruments = Instruments(voice=spoken, consultants=consultants)
    priors = {name: model.prior() for name, model in consultants.items() if callable(getattr(model, "prior", None))}

    workspace = Path(workspace)
    toolbox = ToolBox(workspace=workspace)
    view = body.view() if hasattr(body, "view") else body
    mind = Mind(session, instruments, toolbox, self_model=self_model,
                journal=journal, max_deliberation=deliberation, body=view,
                instrument_loader=(lambda spec: loader(spec, device))
                if view is not None else None)
    for name, prior in priors.items():           # an advisor's size, as its server says it
        if prior is not None:
            mind.advisors.instinct(name, *prior)
            print(f"  {name}: innate prior {prior[0]:.2f} ({prior[1]})")
    if view is not None:
        parts = view.parts()
        print(f"Body: {len(parts)} part(s) — "
              + ", ".join(f"{p.name} ({p.kind}, {p.state})" for p in parts))
        for name in mind.carried:
            offer = view.offer(name)
            print(f"  consult {name}" + (f"  (carried by {offer.part})" if offer else ""))
    restored = toolbox.restore(workspace / "tools") if hasattr(toolbox, "restore") else []
    print(f"Tools: {len(toolbox)}"
          + (f" ({len(restored)} it wrote earlier)" if restored else ""))
    # What earlier conversations taught it about its instruments. Mind.load restores
    # the instrument rows always (training never moves them) and the rest of the
    # policy only if this file is newer than the brain checkpoint.
    remembered = mind.load(mind_path(checkpoint), checkpoint=checkpoint)
    if remembered.get("restored") not in (None, "nothing"):
        print(f"Remembered from earlier conversations: {remembered['restored']}, "
              f"{remembered.get('decisions', 0)} decisions")
    elif remembered.get("reason"):
        print(f"Earlier conversations not restored: {remembered['reason']}")
    if mind.goal or mind.choose_goal():
        print(f"It is working on: {mind.goal.domain} — {mind.goal.reason}")
    load_tuner(mind.tuner, checkpoint)
    load_requests(mind.requests, checkpoint)          # friendship: what helping has done
    return mind


def requests_path(checkpoint: Path) -> Path:
    """What it has learned about what helping does (``brain/agency/requests.py``)."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".requests.json")


def load_requests(requests, checkpoint: Path) -> None:
    """Load what it learned about helping, from beside ``checkpoint``; an unreadable file is
    reported, and it starts anew."""
    import json

    path = requests_path(checkpoint)
    if path.exists():
        try:
            requests.load_state(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as error:
            print(f"What it learned about helping could not be read ({error}); starting anew.")


def save_requests(requests, checkpoint: Path) -> None:
    """Write what it learned about helping beside ``checkpoint`` (atomically)."""
    import json
    import os

    path = requests_path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(requests.state(), indent=1), encoding="utf-8")
    os.replace(temporary, path)


def tuning_path(checkpoint: Path) -> Path:
    """What it has learned about training itself — shared by conversations and nights."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".tuning.json")


def load_tuner(tuner, checkpoint: Path) -> None:
    """Load its tuning record from beside ``checkpoint``; an unreadable file is reported, and it
    starts a new one."""
    import json

    path = tuning_path(checkpoint)
    if path.exists():
        try:
            tuner.load_state(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as error:
            print(f"Its tuning record could not be read ({error}); starting a new one.")


def save_tuner(tuner, checkpoint: Path) -> None:
    """Write its tuning record beside ``checkpoint`` (atomically)."""
    import json
    import os

    path = tuning_path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(tuner.state(), indent=1), encoding="utf-8")
    os.replace(temporary, path)


def mind_path(checkpoint: Path) -> Path:
    """Where what the self learns while talking is kept: ``<checkpoint>.mind.pt``."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".mind.pt")


def save_mind(mind: Mind, checkpoint: Path) -> Path:
    """Keep what this conversation added to the self.

    Its autobiography, the tools it wrote (approved ones by hash manifest, pending ones
    apart for review), and what its policy learned about its instruments — the live
    policy, its decisions and goal, in ``<checkpoint>.mind.pt``. The decision,
    competence and instrument logs ``selfcheck.py`` measures are appended beside the
    checkpoint when the Mind can write them. The session's own state (dialogue,
    episodes) is the session's to save. Each is saved whether or not one before it failed;
    a failure is raised at the end (``memory.state.save_each``: ``SaveFailed``).
    """
    from ..memory.state import save_each

    path = self_model_path(checkpoint)
    steps = [("its autobiography", lambda: mind.self_model.save(path)),
             ("the tools it wrote", mind.toolbox.save_authored),
             ("its policy", lambda: mind.save(mind_path(checkpoint))),
             ("how it tunes itself", lambda: save_tuner(mind.tuner, checkpoint))]
    if getattr(mind, "requests", None) is not None:                     # friendship
        steps.append(("what helping did", lambda: save_requests(mind.requests, checkpoint)))
    if getattr(mind, "bonds", None) is not None and mind.bonds.path is not None:
        steps.append(("its bonds", mind.bonds.save))
    write_logs = getattr(mind, "write_logs", None)
    if callable(write_logs):
        steps.append(("its logs", lambda: write_logs(str(checkpoint))))
    save_each(steps)
    return path


def tool_command(toolbox: ToolBox, command: str, argument: str = "") -> Optional[str]:
    """A person's side of the tool gate, shared by every interface that has commands.

    ``tools`` · ``pending`` · ``show NAME`` · ``approve NAME [network]`` · ``reject NAME``.
    Returns the text to show, or None if ``command`` is not one of these. Network access
    is granted only here, only when the person types the word ``network``, and never
    from anything the being wrote: ``propose`` takes no such argument.
    """
    argument = (argument or "").strip()
    if command == "tools":
        lines = [toolbox.catalogue()]
        granted = sorted(t.name for t in toolbox.tools.values()
                         if getattr(t, "authored", False) and getattr(t, "needs_network", False))
        if granted:
            lines.append("network granted to: " + ", ".join(granted))
        return "\n".join(lines)
    if command == "pending":
        if not toolbox.pending:
            return "Nothing waiting."
        return "\n".join(
            f"  {t.name}({', '.join(f'{k}: {v}' for k, v in t.parameters.items())}) — "
            f"{t.description}  [/show {t.name} to read it; /approve {t.name} [network]]"
            for t in sorted(toolbox.pending.values(), key=lambda t: t.name)
        )
    if command == "show":
        tool = toolbox.pending.get(argument) or toolbox.tools.get(argument)
        if tool is None or not getattr(tool, "source", ""):
            return f"No source for {argument!r} — it is not a tool it wrote."
        state = "pending" if argument in toolbox.pending else (
            "approved" + (", network granted" if tool.needs_network else ""))
        return f"# {tool.name} ({state}) — exactly what would run:\n{tool.source}"
    if command == "approve":
        words = argument.split()
        if not words or len(words) > 2 or (len(words) == 2 and words[1].lower() != "network"):
            return "Usage: /approve NAME  or  /approve NAME network"
        name, network = words[0], len(words) == 2
        try:
            toolbox.approve(name, needs_network=network)
        except (KeyError, ValueError) as error:
            return f"Not approved: {error}"
        toolbox.save_authored()
        return (f"Approved {name}" + (" with network access" if network else ", without network")
                + ". It can run it now.")
    if command == "reject":
        toolbox.reject(argument)
        return f"Discarded {argument}."
    return None
