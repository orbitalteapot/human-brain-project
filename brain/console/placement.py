"""The placement plan: one file that says where each part of the life runs.

``~/.config/hbp/placement.json`` (the owner's settings folder, ``HBP_HOME``), owner-only::

    {
      "schema": "hbp-placement/1",
      "roles": {
        "life":    {"machine": "xeon",   "card": 0,    "mode": "offload"},
        "teacher": {"machine": "laptop", "card": 0},
        "senses":  {"machine": "xeon",   "card": 1},
        "world":   {"machine": "xeon",   "card": 1},
        "asr":     {"machine": "xeon",   "card": null},
        "people":  {"machine": "xeon",   "card": null},
        "gateway": {"machine": "xeon",   "card": null}
      },
      "shards": [],
      "updated": "2026-12-26T15:04:11",
      "by": "./hbp place"
    }

* ``roles``: each part (``ROLES``) and where it runs: the ``machine`` by the name ``./hbp
  fit`` and ``./hbp status`` call it, and the ``card`` on it by nvidia-smi's index (``0``,
  ``1``...), or ``null`` for the machine's CPU and memory alone. A part not listed runs
  nowhere (``./hbp fit`` says why: no machine here can run it).
* ``life`` also has ``mode``, how the brain is held (``MODES``): ``resident`` (its weights
  on the card: a DGX Spark's unified memory, or a card that trains in bf16), ``offload``
  (in the machine's RAM, the card computing its heaviest layers) or ``cpu`` (in RAM, the
  CPU alone). The owner's order of preference is that order: a large card first.
* ``shards``: the core shards, by machine name (a second Spark or an Ampere card on the
  direct cable: ``./hbp add NAME --roles core``).
* ``updated`` and ``by``: when the plan last changed, and what changed it (``./hbp place``,
  ``./hbp place --auto``, the console).

**Who reads it.** ``./hbp place`` writes it (one part at a time, or ``--auto``: what ``./hbp
fit`` places); the console shows it and asks ``./hbp place`` to change it; ``./hbp up`` on a
machine starts what the plan gives that machine, pinned to its card (``card_overlay``: a
compose file of the environment each GPU container gets); the machine agent on another
machine applies its own part (``assignment``). Only the standard library: ``./hbp`` reads it
on the host.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

#: What ``placement.json`` is: its keys change only with this name.
SCHEMA = "hbp-placement/1"
FILE = "placement.json"
#: The compose overlay ``./hbp up`` adds when the plan pins this machine's GPU containers to cards.
OVERLAY = "compose.placement.yaml"
#: The parts a plan places, in the order the console shows them.
ROLES = ("life", "teacher", "senses", "world", "asr", "people", "gateway")
#: How the brain is held, in the owner's order of preference.
MODES = ("resident", "offload", "cpu")
#: Each part in words.
ROLE_WORDS = {
    "life": "the life and its brain",
    "teacher": "the teacher",
    "senses": "the senses' frozen encoders",
    "world": "the world (Godot)",
    "asr": "the speech recogniser",
    "people": "the household's models",
    "gateway": "its computer's web gateway",
    "shard": "a core shard",
}
#: The containers (deploy/compose.yaml's services) each part runs as on its machine.
SERVICES = {
    "life": ("life", "writer", "selfchange", "gate", "page", "door", "web-relay", "code-relay", "record-jobs"),
    "teacher": ("teacher",),
    "senses": ("features",),
    "world": ("world", "people", "library"),
    "asr": ("asr",),
    "people": (),
    "gateway": ("web-net", "gateway", "searxng", "code-writer"),
}
#: The parts that carry what the life lived: they move with their data, never by a stop and a
#: start (``brain/console/move.py``). The others hold nothing of it: they stop here and start
#: there.
STATEFUL = ("life", "world")
#: ``./hbp setup gpu --hosts``' names for the parts a GPU machine runs as GPU hosts.
HOSTS = {"senses": "features", "teacher": "teacher", "asr": "asr"}
#: The roles ``brain.machines.refusal`` knows each part by (what its card must be able to run).
NEEDS = {"teacher": "teacher", "senses": "features", "asr": "asr", "people": "people", "life": "life"}
#: A machine's name, as fit and ./hbp add allow it.
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
#: The most cards a machine is taken to have.
MAX_CARDS = 16


class PlanError(ValueError):
    """A plan, or a change to one, that cannot be: the message says why in words."""


def path(home: Path) -> Path:
    """Where the plan is kept: ``placement.json`` in the owner's settings folder."""
    return Path(home) / FILE


def empty() -> Dict[str, object]:
    """A plan that places nothing yet."""
    return {"schema": SCHEMA, "roles": {}, "shards": [], "updated": "", "by": ""}


def load(home: Path) -> Optional[Dict[str, object]]:
    """The plan in ``home``, checked (``check``); None when there is none. A file that does not
    read, or is not a plan, raises ``PlanError`` saying so: it is never taken for no plan."""
    file = path(home)
    if not file.exists():
        return None
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PlanError(f"{file} does not read as JSON ({error}): fix it or move it away") from None
    problems = check(data)
    if problems:
        raise PlanError(f"{file} is not a placement plan: " + "; ".join(problems))
    return data


def save(home: Path, plan: Dict[str, object], by: str, now: Optional[dt.datetime] = None) -> Path:
    """Write ``plan`` (checked first) owner-only, whole or not at all (a temporary file renamed
    over the old one), saying who changed it; returns its path."""
    problems = check(plan)
    if problems:
        raise PlanError("not saved: " + "; ".join(problems))
    plan = dict(plan, schema=SCHEMA, by=str(by),
                updated=(now or dt.datetime.now()).isoformat(timespec="seconds"))
    file = path(home)
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_name(f".{file.name}.{os.getpid()}.tmp")
    fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    os.replace(temporary, file)
    return file


def check(plan: object) -> List[str]:
    """What is wrong with ``plan`` as a plan, in words; empty when nothing is."""
    if not isinstance(plan, dict):
        return ["it is not a JSON object"]
    out = []
    if plan.get("schema") not in (None, SCHEMA):
        out.append(f"its schema is {plan.get('schema')!r}, not {SCHEMA}")
    roles = plan.get("roles", {})
    if not isinstance(roles, dict):
        return out + ["roles is not an object"]
    for role, where in roles.items():
        if role not in ROLES:
            out.append(f"{role!r} is not a part ({', '.join(ROLES)})")
            continue
        if not isinstance(where, dict) or not NAME.match(str(where.get("machine") or "")):
            out.append(f"{role}: a machine is a name ({NAME.pattern})")
            continue
        card = where.get("card")
        if card is not None and (isinstance(card, bool) or not isinstance(card, int) or not 0 <= card < MAX_CARDS):
            out.append(f"{role}: card is an index (0 to {MAX_CARDS - 1}) or null for the CPU")
        mode = where.get("mode")
        if role == "life":
            if mode not in MODES:
                out.append(f"life: mode is one of {', '.join(MODES)}")
            elif mode in ("resident", "offload") and card is None:
                out.append(f"life: mode {mode} needs a card")
            elif mode == "cpu" and card is not None:
                out.append("life: mode cpu runs on no card (card null)")
        elif mode is not None:
            out.append(f"{role}: only the life has a mode")
        if role == "gateway" and card is not None:
            out.append("gateway: it needs no card (card null)")
    shards = plan.get("shards", [])
    if not isinstance(shards, list) or not all(isinstance(s, str) and NAME.match(s) for s in shards):
        out.append("shards is a list of machine names")
    return out


def parse_target(text: str) -> Tuple[str, Optional[int]]:
    """``MACHINE`` or ``MACHINE:CARD`` (``laptop:0``; ``xeon:cpu`` for no card) as (machine, card),
    ``PlanError`` for anything else."""
    machine, _, card = str(text).strip().partition(":")
    if not NAME.match(machine):
        raise PlanError(f"{text!r}: a machine is a name, then :CARD (its index, 0, 1 ...) or :cpu")
    if card in ("", "cpu"):
        return machine, None
    if not card.isdigit() or int(card) >= MAX_CARDS:
        raise PlanError(f"{text!r}: the card is its index on that machine (0, 1 ...), or cpu")
    return machine, int(card)


def target_words(where: Optional[Dict[str, object]]) -> str:
    """Where a part runs, in a few words: ``xeon, card 1``, ``laptop's CPU``, ``nowhere``."""
    if not where:
        return "nowhere"
    if where.get("card") is None:
        return f"{where['machine']}'s CPU"
    return f"{where['machine']}, card {where['card']}"


# ------------------------------------------------------------------ from what fit places
def _capability(card: Dict[str, object]):
    """A fit card's compute capability (its text, "6.1") as a pair, None when not known."""
    from .. import machines as plans

    return plans.parse_capability(card.get("capability") or None)


def refusal(role: str, machine: Dict[str, object], card: Optional[int], mode: str = "") -> str:
    """Why ``role`` cannot run on ``machine`` (fit's ``Machine.as_dict`` form) at ``card`` (None:
    its CPU), in words; "" when it can. The card's architecture by ``brain/machines.py``'s rules,
    and the plain facts: a card it does not have, the gateway on no card, the brain in RAM only
    where there is RAM for it, a Spark's one GPU."""
    from .. import machines as plans

    cards = list(machine.get("cards") or [])
    name = machine.get("name")
    if not machine.get("counted", True):
        return f"{name} is absent: {machine.get('why') or 'it has not reported what it has'}"
    if card is not None and card >= len(cards):
        have = f"cards 0 to {len(cards) - 1}" if cards else "no card"
        return f"{name} has {have}"
    if role == "gateway":
        return "" if card is None else "its computer's web gateway needs no card: it runs on the machine's CPU"
    if role == "life":
        mode = mode or ("cpu" if card is None else "resident")
        if mode == "cpu":
            return "" if card is None else "the brain on the CPU alone takes no card"
        if card is None:
            return f"mode {mode} needs a card"
        capability = _capability(cards[card])
        if mode == "resident":
            if machine.get("kind") == "spark":
                return ""
            return plans.refusal("life", capability)
        # offload: its heaviest layers computed on the card, in fp32, from RAM
        if capability is not None and not plans.image_for(capability):
            return f"no image here runs on {cards[card].get('name')} ({plans.describe_card(capability)})"
        if float(cards[card].get("memory") or 0) < 4 * 2 ** 30:
            return "the offload path wants a card of 4 GB or more"
        return ""
    if role == "world":
        return ""                                    # any card renders; on the CPU, in software (slowly)
    if card is None:
        if role == "teacher":
            return "the teacher runs on a card of Turing or newer, never on a CPU"
        return ""                                    # the senses, the recogniser, the household's models: slowly
    if machine.get("kind") == "spark" and role != "life":
        return ("the Spark holds only what is trained: the borrowed models run on the GPU PCs "
                "(brain/machines.py)")
    return plans.refusal(NEEDS[role], _capability(cards[card]))


def from_fit(result: Dict[str, object]) -> Dict[str, object]:
    """The plan ``./hbp fit`` makes (``result``: its ``--json`` form): the life where fit puts the
    core and how it holds it (its ``path``: ``spark`` and ``card`` resident, ``offload``, ``cpu``),
    each other part on the card fit gives it (its ``cards`` and ``cpu_roles`` where it says them,
    else the machine's first card, or its CPU without one), the core shards. A trip places
    nothing: the life is away."""
    placement = dict(result.get("placement") or {})
    machines = {m["name"]: m for m in result.get("machines") or []}
    plan = empty()
    core = placement.get("core")
    if not core or placement.get("trip"):
        return plan
    path_ = placement.get("path") or ("resident" if machines.get(core, {}).get("cards") else "cpu")
    cards: Dict[str, Dict[str, List[str]]] = dict(placement.get("cards") or {})
    on_cpu: Dict[str, List[str]] = dict(placement.get("cpu_roles") or {})

    def card_of(machine: str, role: str) -> Optional[int]:
        for index, roles in (cards.get(machine) or {}).items():
            if role in roles:
                return int(index)
        if role in (on_cpu.get(machine) or []) or role == "gateway":
            return None
        return 0 if (machines.get(machine) or {}).get("cards") else None

    mode = {"spark": "resident", "card": "resident", "offload": "offload", "cpu": "cpu"}.get(str(path_), "resident")
    life_card = None
    if mode == "offload" and placement.get("brain_card"):
        life_card = int(str(placement["brain_card"]).rsplit(":", 1)[1])
    elif mode == "resident":
        life_card = 0 if (machines.get(core) or {}).get("cards") else None
        mode = mode if life_card is not None else "cpu"
    plan["roles"]["life"] = {"machine": core, "card": life_card, "mode": mode}
    for machine, roles in (placement.get("roles") or {}).items():
        for role in roles:
            if role in ROLES and role != "life":
                plan["roles"][role] = {"machine": machine, "card": card_of(machine, role)}
    for role in placement.get("on_core") or []:
        if role in ROLES and role not in plan["roles"]:
            plan["roles"][role] = {"machine": core, "card": card_of(core, role)}
    plan["shards"] = [s for s in placement.get("shards") or [] if NAME.match(str(s))]
    return plan


# ------------------------------------------------------------------ changing it
def assign(plan: Dict[str, object], role: str, machine: Dict[str, object], card: Optional[int],
           mode: str = "") -> Dict[str, object]:
    """``plan`` with ``role`` on ``machine`` (fit's form) at ``card`` (None: its CPU), and for the
    life its ``mode`` (kept when not given, chosen from the card when new); ``PlanError`` saying
    why when it cannot run there. The plan given is not changed."""
    if role not in ROLES:
        raise PlanError(f"{role!r} is not a part: one of {', '.join(ROLES)}")
    if mode and (role != "life" or mode not in MODES):
        raise PlanError(f"only the life has a mode ({', '.join(MODES)})" if role != "life"
                        else f"mode is one of {', '.join(MODES)}")
    if role == "life" and not mode:
        before = (plan.get("roles") or {}).get("life") or {}
        mode = before.get("mode") if before.get("card") is not None and card is not None else ""
        mode = mode or ("cpu" if card is None else "resident" if not refusal("life", machine, card, "resident")
                        else "offload")
    why = refusal(role, machine, card, mode)
    if why:
        raise PlanError(f"{ROLE_WORDS[role]} cannot run on {target_words({'machine': machine['name'], 'card': card})}: "
                        f"{why}")
    new = json.loads(json.dumps(plan))
    where: Dict[str, object] = {"machine": str(machine["name"]), "card": card}
    if role == "life":
        where["mode"] = mode
    new.setdefault("roles", {})[role] = where
    return new


def changes(old: Optional[Dict[str, object]], new: Dict[str, object]) -> List[Dict[str, object]]:
    """Each part whose place differs between ``old`` and ``new``: ``{"role", "from", "to"}``
    (each ``{"machine", "card"[, "mode"]}`` or None), in ``ROLES`` order, then the shards."""
    before = dict((old or {}).get("roles") or {})
    after = dict(new.get("roles") or {})
    out = [{"role": role, "from": before.get(role), "to": after.get(role)}
           for role in ROLES if before.get(role) != after.get(role)]
    if sorted((old or {}).get("shards") or []) != sorted(new.get("shards") or []):
        out.append({"role": "shard", "from": sorted((old or {}).get("shards") or []),
                    "to": sorted(new.get("shards") or [])})
    return out


def machines_touched(moved: Sequence[Dict[str, object]]) -> List[str]:
    """The machines a set of ``changes`` starts or stops something on, each once."""
    out: List[str] = []
    for change in moved:
        for side in (change.get("from"), change.get("to")):
            names = side if isinstance(side, list) else [side.get("machine")] if isinstance(side, dict) else []
            for name in names:
                if name and name not in out:
                    out.append(str(name))
    return out


# ------------------------------------------------------------------ one machine's part
def assignment(plan: Dict[str, object], machine: str) -> Dict[str, object]:
    """What the plan gives ``machine``: ``{"machine", "roles": {role: {"card"[, "mode"]}}, "shard":
    bool}``, the form the machine agent receives and applies (nothing else is ever sent it)."""
    roles = {role: {k: v for k, v in where.items() if k != "machine"}
             for role, where in (plan.get("roles") or {}).items() if where.get("machine") == machine}
    return {"machine": machine, "roles": roles, "shard": machine in (plan.get("shards") or [])}


def card_environment(plan: Dict[str, object], machine: str) -> Dict[str, Dict[str, str]]:
    """The environment that pins each of ``machine``'s GPU containers to its card in the plan:
    CUDA's device order by PCI bus (nvidia-smi's index) and the one card it may use; none for a
    part on the CPU (an empty list of devices)."""
    out: Dict[str, Dict[str, str]] = {}
    for role, where in (plan.get("roles") or {}).items():
        if where.get("machine") != machine:
            continue
        card = where.get("card")
        env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "" if card is None else str(card)}
        if role == "life":
            env["HBP_LIFE_MODE"] = str(where.get("mode") or "")
        for service in SERVICES.get(role, ())[:1]:          # the part's own container, not its helpers
            out[service] = env
    return out


def card_overlay(plan: Dict[str, object], machine: str) -> str:
    """A compose file (YAML, written as JSON, which YAML reads) giving each GPU container of
    ``machine`` its card from the plan (``card_environment``); "" when the plan pins nothing here."""
    env = card_environment(plan, machine)
    if not env:
        return ""
    body = {"services": {service: {"environment": values} for service, values in sorted(env.items())}}
    return ("# Written by ./hbp from placement.json (brain/console/placement.py): each GPU container on its\n"
            "# card. Changed by ./hbp place; not by hand.\n" + json.dumps(body, indent=1, sort_keys=True) + "\n")
