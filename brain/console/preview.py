"""What moving a part would do, before anything moves: the console's preview.

``preview(fit_result, plan, role, machine, card, mode)`` answers, from ``./hbp fit``'s numbers
(its ``--json`` form) and the placement plan (``placement.py``):

* **allowed**, or why not: the card's architecture by ``brain/machines.py``'s rules, a card the
  machine does not have, a machine that is absent;
* **memory**: what the part needs of the card it goes to (``brain/machines.py``'s figures for the
  borrowed models, fit's day for the brain), what the parts already there hold, and what is
  usable (the card less its headroom; the machine's RAM for the brain held in RAM);
* **speed**, for the brain: seconds a moment on that path against the budget (``BUDGET``), and
  where the path stands in the owner's order of preference (resident on a large card, then
  offload, then the CPU alone); fit's own figures where it counted them (``speed_by_path``);
* **what restarts**: each machine's containers that stop or start, and whether the part moves
  with its data (``placement.STATEFUL``: the life, the world) or simply stops here and starts
  there.

Only the standard library; pure: it reads only what it is given.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from . import placement as P

GB = 1e9
GIB = 2 ** 30
#: The seconds each moment perceives (a window of the life: ``Config.window_seconds``): the budget
#: the console draws a moment's time against. Real time is a moment within a tick of the world
#: (``TICK``); slower, the world waits for it (lockstep), never the other way round.
BUDGET = 2.0
TICK = 0.2
#: The owner's order of preference for holding the brain, best first.
PREFERENCE = ("resident", "offload", "cpu")
PATH_WORDS = {"resident": "resident on the card", "offload": "in RAM, its heaviest layers on the card",
              "cpu": "in RAM, on the CPU alone"}


def _plan_for(card: Dict[str, object]) -> str:
    """The GPU PC plan a card follows (``brain.machines.card_for``), "" for one no image runs on."""
    from .. import machines as plans

    return plans.card_for(float(card.get("memory") or 0) / GB, plans.parse_capability(card.get("capability") or None))


def part_gb(role: str, card: Optional[Dict[str, object]]) -> float:
    """GB a borrowed part takes of ``card`` (None: of the machine's RAM, on its CPU), by
    ``brain/machines.py``'s plans: the senses, the recogniser and the household's models in the
    precision the card runs them, the teacher in 4-bit, the world at medium quality."""
    from .. import machines as plans

    if role == "world":
        return plans.WORLD_GB["medium"]
    if role == "gateway":
        return 2.0
    host = {"senses": "features", "teacher": "teacher", "asr": "asr", "people": "people"}.get(role)
    if host is None:
        return 0.0
    plan = _plan_for(card) if card is not None else "12gb"
    if not plan:
        return 0.0
    parts = plans.card_plan(plan, [host], world=False)
    if card is None:                     # on the CPU: the models in fp32, without a CUDA context
        return round(sum(gb for name, gb, _ in parts if "CUDA" not in name) * (2.0 if plan != "8gb-pascal" else 1.0), 1)
    return round(sum(gb for _, gb, _ in parts), 1)


def _machine(result: Dict[str, object], name: str) -> Optional[Dict[str, object]]:
    """The machine of fit's result called ``name``, or None."""
    return next((m for m in result.get("machines") or [] if m.get("name") == name), None)


def _brain_row(result: Dict[str, object]) -> Optional[Dict[str, object]]:
    """The brain the preview speaks of: the living brain when there is one, else the preset fit
    recommends."""
    sizes = result.get("sizes") or {}
    if sizes.get("brain"):
        return sizes["brain"]
    rows = {r.get("preset"): r for r in sizes.get("rows") or []}
    return rows.get(sizes.get("recommended")) or rows.get(sizes.get("largest"))


def speed_on(result: Dict[str, object], mode: str) -> Optional[Dict[str, object]]:
    """Fit's speed for the brain on ``mode``'s path: ``result["speed_by_path"][mode]`` (what the
    console had fit count for each path), else the brain's own row when it was counted on that
    path; None when fit has no figure for it."""
    by_path = (result.get("speed_by_path") or {}).get(mode)
    if by_path:
        return by_path
    row = _brain_row(result) or {}
    path = {"spark": "resident", "card": "resident"}.get(str(row.get("path") or ""), row.get("path"))
    if path == mode and row.get("speed"):
        return row["speed"]
    return None


def _holding(plan: Dict[str, object], machine: str, card: Optional[int], leaving: str) -> List[Dict[str, object]]:
    """The parts already on ``machine`` at ``card`` (None: its CPU) by the plan, less ``leaving``."""
    out = []
    for role, where in (plan.get("roles") or {}).items():
        if role != leaving and where.get("machine") == machine and where.get("card") == card:
            out.append({"role": role, "words": P.ROLE_WORDS[role]})
    return out


def memory(result: Dict[str, object], plan: Dict[str, object], role: str, machine: Dict[str, object],
           card: Optional[int], mode: str) -> Dict[str, object]:
    """What ``role`` needs where it goes, against what is there: ``need_gb``, ``holds_gb`` (the
    parts already there), ``usable_gb``, ``free_gb`` (usable less what they hold), ``fits``, the
    parts by name, and on what (``on``: a card's name, or the machine's RAM)."""
    from .. import machines as plans

    cards = list(machine.get("cards") or [])
    target = cards[card] if card is not None and card < len(cards) else None
    brain = _brain_row(result) or {}
    in_ram = (role == "life" and mode in ("offload", "cpu")) or target is None
    # The brain held in RAM shares the machine's RAM with the parts on its CPU; a part on a card, the card.
    holding = _holding(plan, str(machine["name"]), None if in_ram else card, role)
    if role == "life" and not in_ram and machine.get("kind") == "spark":
        usable = float(machine.get("memory") or 0) / GB
        need = float(brain.get("day_gb") or 0)
        on = "the Spark's unified memory"
    elif in_ram:
        usable = float(machine.get("memory") or 0) / GB * (1 - plans.CARD_HEADROOM)
        need = float(brain.get("day_gb") or 0) if role == "life" else part_gb(role, None)
        on = f"{machine['name']}'s RAM"
    else:
        usable = float(target.get("memory") or 0) / GB * (1 - plans.CARD_HEADROOM)
        need = float(brain.get("day_gb") or 0) if role == "life" else part_gb(role, target)
        on = str(target.get("name") or f"card {card}")
    parts = [{"role": h["role"], "words": h["words"],
              "gb": (float(brain.get("day_gb") or 0) if h["role"] == "life" else
                     part_gb(h["role"], None if in_ram else target))} for h in holding]
    holds = sum(p["gb"] for p in parts)
    free = usable - holds
    return {"on": on, "need_gb": round(need, 1), "holds_gb": round(holds, 1), "usable_gb": round(usable, 1),
            "free_gb": round(free, 1), "fits": need <= free + 1e-9, "parts": parts,
            "brain_card_streams": role == "life" and mode == "offload"}


def speed(result: Dict[str, object], mode: str) -> Dict[str, object]:
    """The brain's moment on ``mode``'s path against ``BUDGET``: fit's figure (``speed_on``), its
    rank in the owner's order (``PREFERENCE``), and in words."""
    known = speed_on(result, mode)
    rank = PREFERENCE.index(mode) if mode in PREFERENCE else len(PREFERENCE)
    out: Dict[str, object] = {"mode": mode, "words": PATH_WORDS.get(mode, mode), "rank": rank + 1,
                              "of": len(PREFERENCE), "budget": BUDGET, "tick": TICK,
                              "moment": None, "within": None, "real_time": None, "how": ""}
    if known:
        moment = float(known.get("moment") or 0)
        out.update(moment=round(moment, 2), within=moment <= BUDGET, real_time=moment <= TICK,
                   how=str(known.get("how") or ""), night_windows=known.get("night_windows"),
                   slowdown=known.get("slowdown"))
    return out


def restarts(plan: Dict[str, object], role: str, to_machine: str, card: Optional[int],
             mode: str = "") -> List[Dict[str, object]]:
    """What stops and starts, machine by machine: the part's containers where it was and where it
    goes; for a stateful part the life's pause and the move of its data; for the recogniser and the
    world, the world's restart that points it at the new place."""
    before = (plan.get("roles") or {}).get(role) or {}
    out: List[Dict[str, object]] = []
    services = list(P.SERVICES.get(role, ()))
    same = before.get("machine") == to_machine
    if role in P.STATEFUL and not same:
        out.append({"machine": before.get("machine"), "what": "pauses at a quiet moment (never in its night), its "
                    "data packed and sent; keeps its copy until the new place runs", "services": services})
        out.append({"machine": to_machine, "what": "lands the data, checks it whole, then starts", "services": services})
        return out
    if same:
        what = ("restarts on its CPU alone" if card is None and before.get("card") is not None else
                f"restarts on card {card}" if before.get("card") != card else
                f"restarts holding the brain {PATH_WORDS.get(mode, mode)}")
        if role == "life":
            what += ": a save first, then about two minutes without its moments"
        out.append({"machine": to_machine, "what": what, "services": services[:1] or services})
        return out
    if before.get("machine"):
        out.append({"machine": before["machine"], "what": "stops", "services": services})
    out.append({"machine": to_machine, "what": "starts", "services": services})
    life = ((plan.get("roles") or {}).get("life") or {}).get("machine")
    if role in ("senses", "teacher") and life:
        out.append({"machine": life, "what": "the life reconnects to it over its device link (no restart)",
                    "services": []})
    if role == "asr":
        world = ((plan.get("roles") or {}).get("world") or {}).get("machine")
        if world:
            out.append({"machine": world, "what": "the world restarts, pointed at the new recogniser",
                        "services": ["world"]})
    return out


def preview(result: Dict[str, object], plan: Dict[str, object], role: str, machine_name: str,
            card: Optional[int], mode: str = "") -> Dict[str, object]:
    """Everything the console shows before a move (the module docstring), JSON-ready."""
    machine = _machine(result, machine_name)
    before = (plan.get("roles") or {}).get(role)
    out: Dict[str, object] = {"role": role, "words": P.ROLE_WORDS.get(role, role), "from": before,
                              "to": {"machine": machine_name, "card": card, **({"mode": mode} if role == "life" else {})},
                              "allowed": False, "why": "", "stateful": role in P.STATEFUL}
    if role not in P.ROLES:
        out["why"] = f"{role!r} is not a part"
        return out
    if machine is None:
        out["why"] = f"no machine called {machine_name} (./hbp status lists them)"
        return out
    if role == "life" and (not mode or (card is None) != (mode == "cpu")):
        # Kept where it can be; on no card the CPU alone; on a card resident where it trains, else offload.
        mode = "cpu" if card is None else ((before or {}).get("mode") if (before or {}).get("mode") in ("resident", "offload")
                                           else "resident")
        if card is not None and P.refusal("life", machine, card, mode):
            mode = "offload"
        out["to"]["mode"] = mode
    why = P.refusal(role, machine, card, mode)
    if why:
        out["why"] = why
        return out
    if before and before.get("machine") == machine_name and before.get("card") == card and \
            (role != "life" or before.get("mode") == mode):
        out["why"] = "it is there already"
        return out
    out["memory"] = memory(result, plan, role, machine, card, mode)
    if role == "life":
        out["speed"] = speed(result, mode)
        out["preferred"] = [{"mode": m, "words": PATH_WORDS[m], "speed": speed(result, m)} for m in PREFERENCE]
    out["restarts"] = restarts(plan, role, machine_name, card, mode)
    if not out["memory"]["fits"]:
        out["why"] = (f"it needs {out['memory']['need_gb']:.1f} GB and {out['memory']['on']} has "
                      f"{max(out['memory']['free_gb'], 0):.1f} GB free beside what is there")
        return out
    out["allowed"] = True
    return out
