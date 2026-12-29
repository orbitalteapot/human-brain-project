"""The placement plan: one file that says where each part of the life runs, read and written here alone.

``~/.config/hbp/placement.json`` (the owner's settings, ``HBP_HOME``), owner-only::

    {
      "version": 1,
      "brain":  {"machine": "xeon", "mode": "offload", "card": "0", "cards": ["0", "1"], "image": "pascal"},
      "roles": {
        "world":   {"machine": "xeon",   "card": "1",   "image": "pascal"},
        "senses":  {"machine": "laptop", "card": "0",   "image": "gpu"},
        "asr":     {"machine": "xeon",   "card": "cpu"},
        "people":  {"machine": "xeon",   "card": "cpu"},
        "advisor": {"machine": "xeon",   "card": "cpu", "threads": 6},
        "gateway": {"machine": "xeon"},
        "teacher": null
      },
      "shards": [],
      "preset": "small-donor", "pace": "lockstep",
      "tuning": {"night_rows": 4, "infancy_beings": 4},
      "written": "2026-12-26T15:04:11", "by": "./hbp fit --apply"
    }

* ``brain``: the machine the life and its brain run on, and how the brain is held (``mode``, the
  owner's order of preference: ``resident`` on a card that trains it or a Spark's unified memory,
  ``offload`` in RAM with its heaviest layers on a card, ``cpu`` in RAM on the CPU alone); its
  ``card`` (nvidia-smi's index, as text, or ``cpu``), on the offload path by night and in its
  infancy all its ``cards`` (``brain/offload.py``), and the ``image`` that card runs.
* ``roles``: each other part (``PARTS``) on its machine and ``card`` (an index, ``cpu``, or none
  said: the machine's own default), with its card's ``image`` (``gpu``, ``pascal``); ``null``: no
  machine here runs it (``./hbp fit`` says why). The ``advisor`` (docs/advisor.md: a large open model
  the being may consult, under llama.cpp's server) runs on the brain's machine, where only the life
  reaches it, with ``threads`` of its CPU; on a card, its layers there and its experts in RAM.
* ``shards``: the core shards, by machine. ``preset``, ``pace`` (``realtime``, or ``lockstep``
  where the brain thinks a moment slower than a tick), ``tuning`` (``./hbp fit --measure``'s): what
  ``./hbp fit --apply`` chose. ``written`` and ``by``: when it last changed, and what changed it.

**Who reads and writes it, through this module only.** ``./hbp setup`` writes a first one where no
card trains the brain, ``./hbp fit --apply`` the one fit chose (``from_fit``), ``./hbp place`` and
the owner's console one part at a time (``assign``, checked by ``refusal``: ``brain/machines.py``'s
rules), ``./hbp move`` the place of a part that moved with its data. ``./hbp setup``, ``up`` and
``fit`` read it: each machine's parts (``placed_here``), each container's card (``card_pins``,
``cards_overlay``: compose.cards.yaml). A machine's agent gets its own part (``assignment``).
Standard library only: ``./hbp`` loads it on the host.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

FILE = "placement.json"
VERSION = 1
#: The compose file ``./hbp`` writes beside the settings from the plan's cards (``cards_overlay``).
CARDS_FILE = "compose.cards.yaml"
#: The parts a plan places, in the order they are shown.
PARTS = ("brain", "teacher", "senses", "world", "asr", "people", "advisor", "gateway")
#: The household's models' service (deploy/compose.people-models.yaml): llama.cpp's own server, one slot
#: for each of the household's people, on the card or the CPU the plan gives it; its port on the home
#: network where the world runs on another machine.
PEOPLE_SERVICE = "people-models"
PEOPLE_PORT = 8081
#: Each part's own container on its machine (the household's models: llama.cpp's own server, pinned,
#: deploy/compose.people-models.yaml).
PLACED = {"brain": "life", "world": "world", "senses": "features", "asr": "asr", "teacher": "teacher",
          "people": PEOPLE_SERVICE, "gateway": "gateway", "advisor": "advisor"}
#: Every container a part runs as (deploy/compose.yaml's services): what stops and starts with it.
SERVICES = {
    "brain": ("life", "writer", "selfchange", "gate", "page", "progress", "door", "web-relay", "code-relay",
              "record-jobs"),
    "teacher": ("teacher",), "senses": ("features",), "world": ("world", "people", "library"), "asr": ("asr",),
    "people": (PEOPLE_SERVICE,), "gateway": ("web-net", "gateway", "searxng", "code-writer"), "advisor": ("advisor",),
}
#: The parts that keep what the life lived: they move with their data (brain/console/move.py),
#: never by a stop and a start.
STATEFUL = ("brain", "world")
#: How the brain is held, in the owner's order of preference.
MODES = ("resident", "offload", "cpu")
WORDS = {"brain": "the life and its brain", "teacher": "the teacher", "senses": "the senses' frozen encoders",
         "world": "the world (Godot)", "asr": "the speech recogniser", "people": "the household's models",
         "gateway": "its computer's web gateway", "shard": "a core shard",
         "advisor": "the advisor (a large open model the being may consult)"}
#: ``./hbp setup gpu --hosts``' names for the parts a GPU machine runs as GPU hosts.
HOSTS = {"senses": "features", "teacher": "teacher", "asr": "asr"}
#: What each part asks of its card, as ``brain.machines.refusal`` names it.
NEEDS = {"teacher": "teacher", "senses": "features", "asr": "asr", "people": "people", "brain": "life",
         "advisor": "advisor"}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
#: The night teacher's kinds (``brain/night_teacher.py``): the teacher host, the advisor's model under
#: llama.cpp (the ``night-teacher`` service), or none.
NIGHT_KINDS = ("host", "llama", "")
#: The night teacher's service, beside the advisor (deploy/compose.yaml).
NIGHT_SERVICE = "night-teacher"
#: A model's name as a plan holds it (``Qwen/Qwen3.5-2B``).
MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
MAX_CARDS = 16


class PlanError(ValueError):
    """A plan, or a change to one, that cannot be: said in words."""


def _plans():
    """brain/machines.py, the cards' rules (standard library only), however this module was loaded."""
    try:
        from . import machines
        return machines
    except ImportError:
        import importlib.util

        spec = importlib.util.spec_from_file_location("hbp_plans_machines", str(Path(__file__).with_name("machines.py")))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


# ------------------------------------------------------------------ the file
def path(home: Path) -> Path:
    """Where the plan is kept."""
    return Path(home) / FILE


def load(home: Path, strict: bool = False) -> dict:
    """The plan in ``home``, {} without one. A file that cannot be read: with ``strict`` a
    ``PlanError`` (a change is never written over it), else said and taken as none (nothing is
    placed by a broken plan)."""
    file = path(home)
    if not file.exists():
        return {}
    try:
        plan = json.loads(file.read_text())
    except (OSError, ValueError) as error:
        if strict:
            raise PlanError(f"{file} cannot be read ({error}): fix it or move it away") from None
        print(f"NOTE: {file} cannot be read ({error}): no placement plan is used.", file=sys.stderr)
        return {}
    if not isinstance(plan, dict):
        if strict:
            raise PlanError(f"{file} is not a placement plan")
        return {}
    if strict and check(plan):
        raise PlanError(f"{file} is not a placement plan: " + "; ".join(check(plan)))
    return plan


def save(home: Path, plan: dict, by: str = "", now: Optional[dt.datetime] = None) -> Path:
    """Write ``plan`` owner-only (0600, its folder 0700), whole (a new file moved into place, never
    through a link), with its version, when and (``by``) what wrote it; its path."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    plan = dict(plan, version=VERSION, written=(now or dt.datetime.now()).isoformat(timespec="seconds"))
    if by:
        plan["by"] = by
    file = path(home)
    tmp = file.with_name(f".{file.name}.{os.getpid()}.new")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, file)
    return file


def check(plan: object) -> List[str]:
    """What is wrong with ``plan`` as a plan, in words; empty when nothing is."""
    if not isinstance(plan, dict):
        return ["it is not a JSON object"]
    out = []
    if plan.get("version") not in (None, VERSION):
        out.append(f"its version is {plan.get('version')!r}, not {VERSION}")
    entries = dict(plan.get("roles") or {}) if isinstance(plan.get("roles"), dict) else None
    if entries is None:
        return out + ["roles is not an object"]
    if plan.get("brain") is not None:
        entries["brain"] = plan["brain"]
    for part, entry in entries.items():
        if part not in PARTS:
            out.append(f"{part!r} is not a part ({', '.join(PARTS)})")
        elif entry is None:
            continue
        elif not isinstance(entry, dict) or not NAME.match(str(entry.get("machine") or "")):
            out.append(f"{part}: a machine is a name")
        elif entry.get("card") is not None and not (str(entry["card"]) == "cpu" or (
                str(entry["card"]).isdigit() and int(entry["card"]) < MAX_CARDS)):
            out.append(f"{part}: card is an index (0 to {MAX_CARDS - 1}) or cpu")
        elif part == "brain" and entry.get("mode") not in MODES:
            out.append(f"brain: mode is one of {', '.join(MODES)}")
        elif part == "gateway" and str(entry.get("card", "cpu")) != "cpu":
            out.append("gateway: it needs no card")
        elif part == "advisor" and entry.get("threads") is not None and not (
                isinstance(entry["threads"], int) and 0 < entry["threads"] <= 256):
            out.append("advisor: threads is a whole number of threads (1 or more)")
    shards = plan.get("shards", [])
    if not isinstance(shards, list) or not all(isinstance(s, str) and NAME.match(s) for s in shards):
        out.append("shards is a list of machine names")
    teacher = plan.get("night_teacher")
    if teacher is not None:
        if not isinstance(teacher, dict) or (teacher.get("kind") not in NIGHT_KINDS and not teacher.get("off")):
            out.append(f"night_teacher: an object whose kind is one of {', '.join(k or '(none)' for k in NIGHT_KINDS)}, "
                       f"or off")
        elif teacher.get("kind") and not NAME.match(str(teacher.get("machine") or "")):
            out.append("night_teacher: a machine is a name")
        elif teacher.get("card") is not None and not (str(teacher["card"]) == "cpu" or (
                str(teacher["card"]).isdigit() and int(teacher["card"]) < MAX_CARDS)):
            out.append(f"night_teacher: card is an index (0 to {MAX_CARDS - 1}) or cpu")
        elif teacher.get("threads") is not None and not (isinstance(teacher["threads"], int)
                                                         and 0 < teacher["threads"] <= 256):
            out.append("night_teacher: threads is a whole number of threads (1 or more)")
        elif teacher.get("model") is not None and not MODEL.match(str(teacher["model"])):
            out.append("night_teacher: model is a model's name (owner/name)")
        elif teacher.get("beside") is not None and check({"roles": {}, "night_teacher": teacher["beside"]}):
            out.extend(f"night_teacher beside: {w}" for w in check({"roles": {}, "night_teacher": teacher["beside"]}))
    return out


# ------------------------------------------------------------------ reading it
def entries(plan: dict) -> Dict[str, dict]:
    """Every part the plan places (the brain among them) and its entry; unplaced parts left out."""
    out = {part: entry for part, entry in (plan.get("roles") or {}).items() if isinstance(entry, dict)}
    if isinstance(plan.get("brain"), dict) and plan["brain"].get("machine"):
        out["brain"] = plan["brain"]
    return out


def card_of(entry: Optional[dict]) -> Optional[int]:
    """An entry's card as an index, or None for the CPU (or none said)."""
    card = str((entry or {}).get("card", "cpu"))
    return int(card) if card.isdigit() else None


def card_on(entry: Optional[dict], machine: Optional[dict] = None, part: str = "") -> Optional[int]:
    """The card ``part`` is on: its ``card``; where the plan names none (a part on a GPU PC that runs its
    own card's plan), the machine's first card where it has one, else its CPU; the web gateway's never
    a card."""
    if part == "gateway":
        return None
    if entry is not None and "card" not in entry:
        return 0 if (machine or {}).get("cards") else None
    return card_of(entry)


def card_word(card: Optional[int]) -> str:
    """A card as the plan writes it: its index as text, or ``cpu``."""
    return "cpu" if card is None else str(int(card))


def parse_target(text: str) -> Tuple[str, Optional[int]]:
    """``MACHINE``, ``MACHINE:CARD`` or ``MACHINE:cpu`` as (machine, card), ``PlanError`` otherwise."""
    machine, _, card = str(text).strip().partition(":")
    if not NAME.match(machine):
        raise PlanError(f"{text!r}: a machine is a name, then :CARD (its index, 0, 1 ...) or :cpu")
    if card in ("", "cpu"):
        return machine, None
    if not card.isdigit() or int(card) >= MAX_CARDS:
        raise PlanError(f"{text!r}: the card is its index on that machine (0, 1 ...), or cpu")
    return machine, int(card)


def target_words(entry: Optional[dict]) -> str:
    """Where a part runs, in a few words: ``xeon, card 1``, ``laptop's CPU``, ``nowhere``."""
    if not entry or not entry.get("machine"):
        return "nowhere"
    card = card_of(entry)
    return f"{entry['machine']}'s CPU" if card is None else f"{entry['machine']}, card {card}"


def names_here(address: str = "", home: Optional[Path] = None) -> Set[str]:
    """The names this machine goes by in a plan: this, here, its host name, the address its
    settings give it, the name its machine agent was paired under (``agent/agent.json``), and the
    one it took the main role under (``main.json``'s ``self``: its agent's, which the plan kept)."""
    import socket

    names = {"this", "here", socket.gethostname().split(".")[0].lower()}
    if address:
        names.add(address.split(".")[0].lower())
    if home is not None:
        for file, key in (("agent/agent.json", "name"), ("main.json", "self")):
            try:
                named = json.loads((Path(home) / file).read_text()).get(key)
                if named:
                    names.add(str(named).lower())
            except (OSError, ValueError, AttributeError):
                pass
    return names


def placed_here(plan: dict, names: Set[str]) -> Dict[str, dict]:
    """The parts the plan places on the machine called one of ``names``: part -> its entry."""
    return {part: entry for part, entry in entries(plan).items()
            if str(entry.get("machine") or "").split(".")[0].lower() in names}


def life_memory_env(plan: dict, names: Set[str]) -> Dict[str, str]:
    """The life's settings (life.env) that say what the other parts beside it need, where this
    machine holds the brain in its RAM (the offload and cpu paths): ``HBP_NEIGHBOURS_GB``, what
    shares the machine's RAM with it as ``./hbp fit`` counts it for the night
    (``brain.growth.fit``'s ``_host_neighbours``: the other containers, each part placed here, and
    for a part on the CPU its models: the speech recogniser, the household's, the advisor's
    working memory and its weights, mapped from their file: it is consulted at night too), which
    the growth budget subtracts (``brain/growth/budget.py``); and on the offload path
    ``HBP_CARD_RESERVE_GB``, what each part placed on a card the brain borrows by night declares
    it needs there (the world's figure, ``brain.machines.WORLD_GB`` at the quality it runs at,
    medium), by the card's name inside the life's container (``cuda:N``, its cards in
    nvidia-smi's order: ``brain_cards``); and ``HBP_ADVISOR_NIGHT_GB``, the advisor's share of those
    neighbours, which it gives back on a night it yields (``brain/night_teacher.py``). Empty elsewhere."""
    here = placed_here(plan, names)
    brain = here.get("brain") or {}
    if brain.get("mode") not in ("offload", "cpu"):
        # Resident on a card: what every other part placed on that card takes there (``card_neighbours``).
        beside = card_neighbours(plan, names)
        return {"HBP_NEIGHBOURS_GB": f"{sum(beside.values()) / 1e9:.1f}"} if beside else {}
    from .growth.fit import _host_neighbours

    others = [part for part, entry in here.items() if part != "brain" and entry is not None]
    on_cpu = [part for part in others if str((here[part] or {}).get("card", "")) == "cpu"]
    beside = _host_neighbours(others, on_cpu)
    out = {"HBP_NEIGHBOURS_GB": f"{sum(beside.values()) / 1e9:.1f}"}
    advisor = sum(v for k, v in beside.items() if "advisor" in k)
    if advisor:
        # What the advisor gives back on a night it yields its memory (brain/night_teacher.py).
        out["HBP_ADVISOR_NIGHT_GB"] = f"{advisor / 1e9:.1f}"
    if brain.get("mode") != "offload":
        return out
    cards = brain_cards(brain)
    needs = {"world": _plans().WORLD_GB["medium"]}
    held: Dict[str, float] = {}
    for part, entry in here.items():
        card = str((entry or {}).get("card", ""))
        if part != "brain" and part in needs and card in cards:
            inside = f"cuda:{cards.index(card)}"
            held[inside] = held.get(inside, 0.0) + needs[part]
    if held:
        out["HBP_CARD_RESERVE_GB"] = ",".join(f"{name}={gb:g}" for name, gb in sorted(held.items()))
    return out


def card_neighbours(plan: dict, names: Set[str]) -> Dict[str, float]:
    """What the other parts placed on the card a resident brain trains on take there by night, in
    bytes by part, from ``./hbp fit``'s own figures (``fit._neighbours_on_core``, ``fit._card_need``:
    ``brain/machines.py``'s estimates, in fp16 with each process's CUDA context): the world at medium
    quality, the senses' frozen encoders, the speech recogniser, the household's models, the teacher
    host (one by night in the place of the senses, which rest for it: the larger of the two), and the
    advisor's and its night teacher's layers. The night's budget subtracts their sum
    (``HBP_NEIGHBOURS_GB``, ``brain/growth/budget.py``), in place of a fixed 3.9 GB for the senses
    alone (docs/local-test-report.md, issues 3 and 4). Empty for a brain not resident on a card here,
    or alone on its card."""
    here = placed_here(plan, names)
    brain = here.get("brain") or {}
    card = str(brain.get("card", ""))
    if brain.get("mode") != "resident" or not card.isdigit():
        return {}
    plans = _plans()
    on_card = {part: entry for part, entry in here.items()
               if part != "brain" and entry is not None and str(entry.get("card", "")) == card}

    def hosted(host: str) -> float:
        return sum(gb for _, gb, _ in plans.card_plan("12gb", [host], world=False)) * 1e9

    out: Dict[str, float] = {}
    if "world" in on_card:
        out["the world (Godot, medium quality)"] = plans.WORLD_GB["medium"] * 1e9
    senses = hosted("features") if "senses" in on_card else 0.0
    if "teacher" in on_card:
        night = night_host(plan) or {}
        model = night.get("model") or ""
        if not model:
            choice = plans._teachers().RECOMMENDED.get(str(plan.get("preset") or ""))
            name = choice.name if choice is not None else ""
            model = name.split(":")[-1] if name.startswith("remote:") else plans.card_teacher("12gb") or \
                plans.GPU_PCS["12gb"]["teacher"]
        teacher = (plans.teacher_gb(model) + plans.CUDA_CONTEXT_GB) * 1e9
        if (on_card["teacher"] or {}).get("night_only"):
            senses = max(senses, teacher)          # by night in the senses' place: they rest for it
        else:
            out["the teacher's host"] = teacher
    if senses:
        out["the senses' frozen encoders (or, by night, the teacher in their place)"] = senses
    for part, host, words in (("asr", "asr", "the speech recogniser"), ("people", "people", "the household's models")):
        if part in on_card:
            out[words] = hosted(host)
    advisor = plans.advisor_card_gb() * 1e9
    if "advisor" in on_card:
        out["the advisor's layers"] = advisor
    night_teacher = night_teacher_here(plan, names)
    if night_teacher is not None and str(night_teacher.get("card", "")) == card:
        out["the night teacher's layers (the advisor's model)"] = advisor
    return out


def brain_cards(entry: dict) -> List[str]:
    """The cards the plan gives the brain on the offload path (``cards``, by night and in its infancy;
    else its one ``card``), as nvidia-smi numbers them, by index."""
    cards = [str(c) for c in (entry.get("cards") or [entry.get("card", "0")]) if str(c) != "cpu"]
    return sorted(dict.fromkeys(cards), key=lambda c: int(c) if c.isdigit() else 0)


def card_pins(plan: dict, names: Set[str]) -> Dict[str, str]:
    """This machine's services and the card each is pinned to (an index, ``cpu``): the life on the
    offload path, the world, the feature host, the recogniser, the teacher, the advisor and its night teacher
    on a card."""
    out = {}
    for part, entry in placed_here(plan, names).items():
        service = PLACED.get(part)
        if not service or service == "gateway":
            continue
        if part == "brain" and entry.get("mode") != "offload" and not (
                entry.get("mode") == "resident" and str(entry.get("card", "")).isdigit()):
            continue                          # resident on a card: pinned too, as this file replaces the life's GPU file
        if part in ("advisor", "people") and str(entry.get("card", "cpu")) == "cpu":
            continue                          # on the CPU: the service's own (llama.cpp's CPU image), nothing to pin
        out[service] = ",".join(brain_cards(entry)) if part == "brain" else str(entry.get("card", "cpu"))
    night = night_teacher_here(plan, names)
    if night is not None and str(night.get("card", "cpu")) != "cpu":
        out[NIGHT_SERVICE] = str(night["card"])          # its teacher by night: its layers on that card
    return out


def cards_overlay(plan: dict, names: Set[str], helper: str) -> Optional[dict]:
    """compose.cards.yaml's content where the plan pins this machine's parts to its cards (None
    otherwise): each pinned service gets its card (a device reservation by nvidia-smi's index) and,
    for a GPU host, the image ``helper`` (``pascal`` where a part is on a card older than Turing);
    a part on the CPU runs on the CPU (``HBP_DEVICE=cpu``). It takes the place of compose.gpu.yaml
    and the life's GPU file, which give every service every card."""
    pins = card_pins(plan, names)
    if not pins:
        return None
    services: Dict[str, dict] = {}
    for service, card in sorted(pins.items()):
        if card == "cpu":
            services[service] = {"environment": {"HBP_DEVICE": "cpu"}}
            continue
        capabilities = (["gpu", "graphics", "compute", "utility", "display"] if service == "world"
                        else ["gpu", "compute", "utility"])
        entry: dict = {"deploy": {"resources": {"reservations": {"devices": [
            {"driver": "nvidia", "device_ids": card.split(","), "capabilities": capabilities}]}}}}
        if service in ("features", "asr", "teacher"):
            entry["image"] = f"hbp:{helper}"
            entry["environment"] = {"HBP_DEVICE": "cuda"}
        if service in ("advisor", NIGHT_SERVICE):
            # llama.cpp's CUDA 12 server (code for Pascal), every layer on the card but the routed
            # experts, which stay in RAM (--cpu-moe): docs/advisor.md.
            entry["image"] = _plans().ADVISOR_RUNTIME["images"]["server-cuda"]
            entry["environment"] = {"LLAMA_ARG_N_GPU_LAYERS": "999", "LLAMA_ARG_CPU_MOE": "1"}
        if service == PEOPLE_SERVICE:
            # The household's small model whole on the card, under the same pinned CUDA 12 server.
            entry["image"] = _plans().ADVISOR_RUNTIME["images"]["server-cuda"]
            entry["environment"] = {"LLAMA_ARG_N_GPU_LAYERS": "999"}
        if service == "life":
            # Its cards in PCI order inside, as nvidia-smi numbers them outside (not fastest first).
            entry["environment"] = {"NVIDIA_DRIVER_CAPABILITIES": "compute,utility", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            # (What the parts beside it on its card take is in its life.env: ``life_memory_env``.)
        services[service] = entry
    return {"services": services}


# ------------------------------------------------------------------ from fit
def image_of(machine: dict, card: Optional[int]) -> str:
    """The image a part on ``card`` of ``machine`` (fit's form) runs: ``gpu``, ``pascal``; "" not known."""
    cards = machine.get("cards") or []
    if card is None or card >= len(cards):
        return ""
    plans = _plans()
    capability = plans.parse_capability(cards[card].get("capability") or None)
    return plans.image_for(capability) if capability else "gpu"


def from_fit(result: dict, chosen: str, mode: str = "") -> dict:
    """The plan for fit's answer (``./hbp fit --json``'s form): the brain's machine, mode and card,
    each part's machine and card and the image a card part runs, the core shards, the world's pace,
    the preset chosen and fit's tuning. ``mode`` (``cpu`` or ``offload``) overrides the path fit
    chose for a brain held in RAM. Where fit counted two ways of holding the brain (a PC whose card
    trains it and whose RAM could hold it: ``placement.alternatives``), the plan is the way fit
    recommends (``sizes.chosen_path``), or the one ``mode`` names. A trip places nothing here: the
    life is away."""
    placement = result.get("placement") or {}
    wanted = mode or str((result.get("sizes") or {}).get("chosen_path") or "")
    others = placement.get("alternatives") or {}
    if wanted in ("cpu", "offload") and placement.get("path") not in ("cpu", "offload") and \
            (others.get(wanted) or others.get("offload") or others.get("cpu")):
        placement = others.get(wanted) or others.get("offload") or others["cpu"]    # held in RAM, as fit recommends
    # The parts the chosen brain's count moved to fit (to the machine's CPU, or left out: brain/growth/fit.py
    # ``relieved``), as the plan places them.
    from .growth import fit as counted

    placement = counted.relieve(placement, counted.moves_for(result, placement, chosen))
    listed = {m["name"]: m for m in result.get("machines") or []}
    core = placement.get("core")
    if not core or placement.get("trip"):
        return {"brain": None, "roles": {}, "shards": [], "preset": chosen}
    path_ = mode or placement.get("path") or ""
    brain: dict = {"machine": core, "mode": {"spark": "resident", "card": "resident", "": "resident"}.get(path_, path_)}
    if path_ == "offload" and placement.get("brain_card"):
        brain["card"] = placement["brain_card"].rsplit(":", 1)[1]
        night = [c.rsplit(":", 1)[1] for c in placement.get("brain_night") or [] if c.startswith(f"{core}:")]
        if len(night) > 1:
            brain["cards"] = night            # by night and in its infancy: the world's card too
    elif path_ == "cpu":
        brain["card"] = "cpu"
    elif brain["mode"] == "resident" and (listed.get(core) or {}).get("cards"):
        # Its strongest card (fit's ``Machine.card``: the most memory, the first of equals), not card 0:
        # nvidia-smi may number a 1070 before a 5080.
        cards = listed[core]["cards"]
        brain["card"] = str(max(range(len(cards)), key=lambda i: float(cards[i].get("memory") or 0.0)))

    def image(machine: str, index: str) -> str:
        return image_of(listed.get(machine) or {}, int(index)) if str(index).isdigit() else ""

    if brain.get("card") not in (None, "cpu"):
        brain["image"] = image(core, brain["card"])
    roles: Dict[str, Optional[dict]] = {}
    for machine, by_card in (placement.get("cards") or {}).items():
        for index, parts in by_card.items():
            for part in parts:
                if part != "brain":
                    roles[part] = {"machine": machine, "card": index, "image": image(machine, index)}
    for machine, parts in (placement.get("cpu_roles") or {}).items():
        for part in parts:
            roles[part] = {"machine": machine, "card": "cpu"}
    for machine, parts in (placement.get("roles") or {}).items():
        for part in parts:
            if part in PLACED and part != "brain" and part not in roles:
                roles[part] = {"machine": machine}
    for part in placement.get("unplaced") or {}:
        roles[part] = None
    advisor = placement.get("advisor") or {}
    if roles.get("advisor") and advisor.get("threads"):
        roles["advisor"]["threads"] = int(advisor["threads"])          # its share of the CPU
    host = brain["mode"] in ("offload", "cpu")
    plan = {"brain": brain, "roles": roles, "shards": list(placement.get("shards") or []),
            "preset": chosen, "pace": "lockstep" if host else "realtime"}
    night = placement.get("night_teacher") or {}
    if night.get("kind") in NIGHT_KINDS:
        # Its teacher by night (brain/night_teacher.py), a GPU first: on by default where it is placed.
        kept = ("kind", "machine", "card", "threads", "model", "quantize", "night_only")
        plan["night_teacher"] = {k: night[k] for k in kept if night.get(k) is not None}
        beside = night.get("beside") or {}
        if beside.get("kind") == "llama":
            plan["night_teacher"]["beside"] = {k: beside[k] for k in kept if beside.get(k) is not None}
        if night.get("night_only") and roles.get("teacher") is None and night.get("machine"):
            # The teacher worker by night on the card the senses hold by day.
            roles["teacher"] = {"machine": str(night["machine"]), "card": str(night.get("card", "0")),
                                "image": image(str(night["machine"]), str(night.get("card", "0"))),
                                "night_only": True}
    tuned = result.get("tuning") or {}
    if tuned:
        # What ./hbp fit --measure found learns the most a second on the path chosen, and how much the
        # night teacher may slow the night's reading there.
        plan["tuning"] = {"night_rows": int((tuned.get("night") or {}).get("rows") or 4),
                          "infancy_beings": int((tuned.get("infancy") or {}).get("beings") or 4)}
        if (tuned.get("teacher") or {}).get("limit"):
            plan["tuning"]["night_teacher_limit"] = float(tuned["teacher"]["limit"])
    return plan


def set_night_teacher(plan: dict, machine: Optional[dict], card: Optional[int], advisor_machine: str = "") -> dict:
    """``plan`` with the owner's night teacher (``./hbp place night-teacher MACHINE[:CARD]``, or ``off``
    with ``machine`` None): the advisor's model on ``machine``'s card or CPU. It runs beside the
    advisor, whose model file it reads and whose network the life reaches it on, so only on the
    advisor's machine (``advisor_machine``); ``PlanError`` saying so elsewhere. The plan given is
    not changed."""
    new = json.loads(json.dumps(plan))
    if machine is None:
        new["night_teacher"] = {"off": True}
        return new
    current = plan.get("night_teacher") or {}
    if not advisor_machine:
        raise PlanError("the night teacher is the advisor's model, and no advisor is placed (./hbp place advisor ...)")
    if machine.get("name") != advisor_machine:
        raise PlanError(f"the night teacher runs beside the advisor, on {advisor_machine}: its model file is there, "
                        f"and the life reaches it on the advisor's own network")
    why = refusal("advisor", machine, card)
    if why:
        raise PlanError(f"the night teacher cannot run on {target_words({'machine': machine['name'], 'card': card_word(card)})}: {why}")
    threads = int(((entries(plan).get("advisor") or {}).get("threads")) or 2)
    llama = {"kind": "llama", "machine": str(machine["name"]), "card": card_word(card), "threads": threads}
    if current.get("kind") == "host" and current.get("night_only"):
        new["night_teacher"] = dict(current, beside=llama)      # beside the teacher host by night
    else:
        new["night_teacher"] = llama
    return new


def night_teacher_here(plan: dict, names: Set[str]) -> Optional[dict]:
    """The night teacher's entry where the plan runs the advisor's model as its teacher by night on
    this machine (``kind`` llama, or ``beside`` a teacher host by night), else None."""
    entry = plan.get("night_teacher") or {}
    if entry.get("off"):
        return None
    if entry.get("kind") == "host":
        entry = entry.get("beside") or {}
    if entry.get("kind") != "llama" or entry.get("machine") not in names:
        return None
    return entry


def night_host(plan: dict) -> Optional[dict]:
    """The plan's teacher host by night (on a card whose senses rest then: ``brain/night_teacher.py``),
    else None."""
    entry = plan.get("night_teacher") or {}
    if entry.get("off") or entry.get("kind") != "host" or not entry.get("night_only") or not entry.get("model"):
        return None
    return entry


def teacher_worker_args(plan: dict, names: Set[str]) -> str:
    """The teacher worker's options where the plan hosts a teacher by night on this machine
    (deploy/container/entry.sh, ``HBP_TEACHER_ARGS``): its model on the card, let go when idle; "" else."""
    entry = night_host(plan)
    if entry is None or entry.get("machine") not in names:
        return ""
    return f"--gpu --models {entry['model']} --cpu 0.5 --release-after {_night_teacher().RELEASE_AFTER}"


def _night_teacher():
    """``brain/night_teacher.py`` (standard library at import), loaded as ``_plans`` loads machines."""
    try:
        from . import night_teacher
    except ImportError:                       # ./hbp loads this file on its own
        import importlib.util

        spec = importlib.util.spec_from_file_location("night_teacher", Path(__file__).with_name("night_teacher.py"))
        night_teacher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(night_teacher)
    return night_teacher


# ------------------------------------------------------------------ changing it, one part at a time
def refusal(part: str, machine: dict, card: Optional[int], mode: str = "") -> str:
    """Why ``part`` cannot run on ``machine`` (fit's form) at ``card`` (None: its CPU), in words; ""
    when it can: its card's architecture by ``brain/machines.py``'s rules, a card it does not have, a
    part that needs none, the brain on the offload path only on a card an image runs with 4 GB or
    more, a Spark's GPU for the brain alone."""
    plans = _plans()
    cards = list(machine.get("cards") or [])
    name = machine.get("name")
    if not machine.get("counted", True):
        return f"{name} is absent: {machine.get('why') or 'it has not reported what it has'}"
    if card is not None and card >= len(cards):
        return f"{name} has " + (f"cards 0 to {len(cards) - 1}" if cards else "no card")
    if part == "gateway":
        return "" if card is None else "its computer's web gateway needs no card: it runs on the machine's CPU"
    if part == "brain":
        mode = mode or ("cpu" if card is None else "resident")
        if mode == "cpu":
            return "" if card is None else "the brain on the CPU alone takes no card"
        if card is None:
            return f"mode {mode} needs a card"
        capability = plans.parse_capability(cards[card].get("capability") or None)
        if mode == "resident":
            return "" if machine.get("kind") == "spark" else plans.refusal("life", capability)
        if capability is not None and not plans.image_for(capability):
            return f"no image here runs on {cards[card].get('name')} ({plans.describe_card(capability)})"
        if float(cards[card].get("memory") or 0) < 4 * 2 ** 30:
            return "the offload path wants a card of 4 GB or more"
        return ""
    if part == "world":
        return ""                                    # any card renders; on the CPU, in software (slowly)
    if card is None:
        return "the teacher runs on a card of Turing or newer, never on a CPU" if part == "teacher" else ""
    if machine.get("kind") == "spark":
        return "the Spark holds only what is trained: the borrowed models run on the GPU PCs (brain/machines.py)"
    return plans.refusal(NEEDS[part], plans.parse_capability(cards[card].get("capability") or None))


def _advisor_refusal(plan: dict, machine: dict) -> str:
    """Why the advisor cannot run on ``machine`` under ``plan``, "" when it can: it runs where the
    brain is held (only the life reaches it, on their own network), never on a Spark."""
    if machine.get("kind") == "spark":
        return "the Spark holds only what is trained (docs/advisor.md)"
    brain = entries(plan).get("brain") or {}
    if brain.get("machine") and brain["machine"] != machine.get("name"):
        return (f"it runs where the brain is held ({brain['machine']}): only the life reaches it, on their own "
                f"network (docs/advisor.md)")
    return ""


def assign(plan: dict, part: str, machine: dict, card: Optional[int], mode: str = "") -> dict:
    """``plan`` with ``part`` on ``machine`` (fit's form) at ``card`` (None: its CPU); for the brain
    its ``mode`` (kept where it can be, else chosen from the card: resident where it trains, offload
    where not) and the world's pace with it. ``PlanError`` saying why when it cannot run there. The
    plan given is not changed."""
    if part not in PARTS:
        raise PlanError(f"{part!r} is not a part: one of {', '.join(PARTS)}")
    if mode and (part != "brain" or mode not in MODES):
        raise PlanError(f"mode is one of {', '.join(MODES)}" if part == "brain" else "only the brain has a mode")
    before = entries(plan).get(part) or {}
    if part == "brain" and not mode:
        kept = before.get("mode") if before.get("mode") in ("resident", "offload") else ""
        mode = "cpu" if card is None else (kept or "resident")
        if card is not None and refusal(part, machine, card, mode):
            mode = "offload"
    why = refusal(part, machine, card, mode) or (_advisor_refusal(plan, machine) if part == "advisor" else "")
    if why:
        raise PlanError(f"{WORDS[part]} cannot run on {target_words({'machine': machine['name'], 'card': card_word(card)})}: "
                        f"{why}")
    new = json.loads(json.dumps(plan))
    entry: dict = {"machine": str(machine["name"]), "card": card_word(card)}
    if card is not None and image_of(machine, card):
        entry["image"] = image_of(machine, card)
    if part == "brain":
        entry["mode"] = mode
        if mode == "offload" and before.get("machine") == entry["machine"] and before.get("cards") and \
                str(before.get("card")) == entry["card"]:
            entry["cards"] = list(before["cards"])          # its night's cards, as fit gave them
        new["brain"] = entry
        new["pace"] = "lockstep" if mode in ("offload", "cpu") else "realtime"
    else:
        new.setdefault("roles", {})[part] = entry
    return new


def changes(old: Optional[dict], new: dict) -> List[dict]:
    """Each part whose place differs between ``old`` and ``new``: ``{"part", "from", "to"}`` (each an
    entry or None), in ``PARTS`` order, then the shards."""
    before, after = entries(old or {}), entries(new)

    def where(entry: Optional[dict]) -> Optional[dict]:
        return None if entry is None else {k: entry.get(k) for k in ("machine", "card", "mode") if entry.get(k) is not None}

    out = [{"part": part, "from": where(before.get(part)), "to": where(after.get(part))}
           for part in PARTS if where(before.get(part)) != where(after.get(part))]
    if sorted((old or {}).get("shards") or []) != sorted(new.get("shards") or []):
        out.append({"part": "shard", "from": sorted((old or {}).get("shards") or []), "to": sorted(new.get("shards") or [])})
    return out


def stateful_moves(old: Optional[dict], new: dict) -> List[dict]:
    """The ``changes`` from ``old`` to ``new`` that put a part keeping what the life lived (``STATEFUL``:
    the life, the world) on another machine than ``old`` has it on: those go only with their data
    (``./hbp move``), never by a plan written over them. A part either plan places nowhere is not one."""
    return [c for c in changes(old, new) if c["part"] in STATEFUL and (c["from"] or {}).get("machine")
            and (c["to"] or {}).get("machine") and c["to"]["machine"] != c["from"]["machine"]]


def move_words(moved: Sequence[dict]) -> str:
    """What to run instead of a plan that would put the life or the world elsewhere (``stateful_moves``)."""
    out = []
    for change in moved:
        to = change.get("to") or {}
        target = f"{to.get('machine')}" + (f":{to['card']}" if to.get("card") not in (None, "cpu") else "")
        out.append(f"{WORDS[change['part']]} stays on {change['from']['machine']}: it goes to another machine only "
                   f"with everything it keeps (./hbp move {change['part']} {target})")
    return "; ".join(out)


def machines_touched(moved: Sequence[dict]) -> List[str]:
    """The machines a set of ``changes`` starts or stops something on, each once."""
    out: List[str] = []
    for change in moved:
        for side in (change.get("from"), change.get("to")):
            names = side if isinstance(side, list) else [side.get("machine")] if isinstance(side, dict) else []
            for name in names:
                if name and name not in out:
                    out.append(str(name))
    return out


def assignment(plan: dict, machine: str) -> dict:
    """What the plan gives ``machine``: ``{"machine", "roles": {part: entry without its machine},
    "shard": bool}``, the form a machine's agent receives and applies (nothing else is sent it)."""
    parts = {part: {k: v for k, v in entry.items() if k != "machine"}
             for part, entry in entries(plan).items() if entry.get("machine") == machine}
    return {"machine": machine, "roles": parts, "shard": machine in (plan.get("shards") or [])}
