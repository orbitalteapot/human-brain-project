"""What moving a part would do, before anything moves: the console's preview.

``preview(fit_result, plan, part, machine, card, mode)`` answers, from ``./hbp fit``'s numbers (its
``--json`` form) and the placement plan (``brain/placement.py``):

* **allowed**, or why not: the card's architecture by ``brain/machines.py``'s rules, a card the
  machine does not have, a machine that is absent, memory it does not have;
* **memory**: what the part needs where it goes (``brain/machines.py``'s figures for the borrowed
  models, fit's day for the brain), what the parts already there hold, and what is usable (the card
  less its headroom; the machine's RAM for the brain held in RAM);
* **speed**, for the brain: seconds a moment on each path against a tick of the world (``BUDGET``,
  0.2 s: real time; slower, the world waits for it, in lockstep), where the path stands in the
  owner's order of preference (resident on a large card, then offload, then the CPU alone), and how
  fast it learns there (hours of world time an hour by day and in its infancy, windows a night trains
  an hour), each figure as ``brain/growth/speed.py`` had it (estimated or measured); its senses'
  frozen encoders counted where the plan has them (``senses_cost``: on the brain's CPU or card the
  same CPU or card does both in turn; elsewhere the moment waits for them, at most a live moment's
  deadline), and for a move of the senses the brain's moment before and after (``senses_speed``);
* **what restarts**: each machine's containers that stop or start, and whether the part moves with
  its data (the brain, the world) or simply stops here and starts there.

Only the standard library; pure: it reads only what it is given.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .. import placement as P

GB = 1e9
#: A moment's budget: one tick of the world (``world/api.py`` TICK_SECONDS). Within it the brain keeps
#: real time; slower, the world waits for it (lockstep), never the other way round.
BUDGET = 0.2
#: The owner's order of preference for holding the brain, best first.
PREFERENCE = P.MODES
#: A live moment's deadline for a sense on another machine (ms), as fit counts it (``brain/growth/fit.py``).
LIVE_DEADLINE_MS = 100.0
PATH_WORDS = {"resident": "resident on the card", "offload": "in RAM, its heaviest layers on the card",
              "cpu": "in RAM, on the CPU alone"}


def part_gb(part: str, card: Optional[Dict[str, object]]) -> float:
    """GB a borrowed part takes of ``card`` (None: of the machine's RAM, on its CPU), by
    ``brain/machines.py``'s plans: the senses, the recogniser and the household's models in the
    precision the card runs them, the teacher in 4-bit, the world at medium quality."""
    from .. import machines as plans

    if part == "world":
        return plans.WORLD_GB["medium"]
    if part == "gateway":
        return 2.0
    if part == "advisor":                # docs/advisor.md: whole in RAM, or its layers on a card
        return round(plans.advisor_gb() if card is None else plans.advisor_card_gb(), 1)
    host = {"senses": "features", "teacher": "teacher", "asr": "asr", "people": "people"}.get(part)
    if host is None:
        return 0.0
    plan = (plans.card_for(float(card.get("memory") or 0) / GB, plans.parse_capability(card.get("capability") or None))
            if card is not None else "12gb")
    if not plan:
        return 0.0
    parts = plans.card_plan(plan, [host], world=False)
    if card is None:                     # on the CPU: the models in fp32, without a CUDA context
        return round(sum(gb for name, gb, _ in parts if "CUDA" not in name) * (2.0 if plan != "8gb-pascal" else 1.0), 1)
    return round(sum(gb for _, gb, _ in parts), 1)


def _machine(result: Dict[str, object], name: str) -> Optional[Dict[str, object]]:
    """The machine of fit's result called ``name``, or None."""
    return next((m for m in result.get("machines") or [] if m.get("name") == name), None)


def brain_row(result: Dict[str, object]) -> Optional[Dict[str, object]]:
    """The brain the preview speaks of: the living brain when there is one, else the preset fit
    recommends."""
    sizes = result.get("sizes") or {}
    if sizes.get("brain"):
        return sizes["brain"]
    rows = {r.get("preset"): r for r in sizes.get("rows") or []}
    return rows.get(sizes.get("recommended")) or rows.get(sizes.get("largest"))


def speed_on(result: Dict[str, object], mode: str) -> Optional[Dict[str, object]]:
    """Fit's speed for the brain held ``mode``'s way (``brain/growth/speed.py``'s figures): its own row
    when fit counted it so; else the learning speeds fit gives each path for it (``sizes.learning``:
    the CPU alone, offload on one card); None where nothing estimates it (a card that cannot hold it,
    a Spark's GPU speed.py has no figure for)."""
    row = brain_row(result) or {}
    path = {"spark": "resident", "card": "resident", "trip": "resident"}.get(str(row.get("path") or ""), row.get("path"))
    if path == mode and row.get("speed"):
        speed = dict(row["speed"])
        learned = next((p for b in (result.get("sizes") or {}).get("learning") or [] if b.get("preset") == row.get("preset")
                        for p in b.get("paths") or [] if p.get("path") == speed.get("path")), None)
        return dict(speed, **({"learning": learned} if learned else {}))
    for brain in (result.get("sizes") or {}).get("learning") or []:
        if brain.get("preset") != row.get("preset"):
            continue
        for learned in brain.get("paths") or []:
            if learned.get("path") == mode and learned.get("moment") is not None:
                return {"path": mode, "moment": learned["moment"], "night_window": learned.get("night_window"),
                        "how": learned.get("how", ""), "label": learned.get("label", ""), "learning": learned}
    return None


def senses_sites(result: Dict[str, object], plan: Dict[str, object], machine: Optional[str] = None,
                 card: Optional[int] = None, brain: Optional[Dict[str, object]] = None) -> Optional[Dict[str, object]]:
    """Where the senses' encoders run relative to the brain, as ``brain/growth/speed.py``'s
    ``senses_cost`` reads it: the plan's place for them (or ``machine`` and ``card``, None its CPU,
    for a move), against the brain's (the plan's, or ``brain``: ``{"machine", "card", "mode"}``).
    ``{"sites", "cpu", "card", "live_ms"}``; None where they run nowhere."""
    from .. import machines as plans
    from ..growth import speed as S

    entry = P.entries(plan).get("senses")
    if machine is None:
        if not entry or not entry.get("machine"):
            return None
        machine = str(entry["machine"])
        card = P.card_on(entry, _machine(result, machine), "senses")
    host = _machine(result, machine)
    if host is None:
        return None
    brain = brain if brain is not None else (P.entries(plan).get("brain") or {})
    home = brain.get("machine")
    brain_card = P.card_of(brain) if brain.get("mode") != "cpu" else None
    cards = list(host.get("cards") or [])
    info = None
    if card is not None and card < len(cards):
        found = cards[card]
        capability = plans.parse_capability(found.get("capability") or None)
        info = {"name": found.get("name"), "capability": found.get("capability") or "",
                "tflops": S.published_tflops(str(found.get("name") or ""), capability)}
    if machine == home:
        place = "cpu" if card is None else ("brain_card" if card == brain_card or
                                            (brain_card is None and brain.get("mode") == "resident") else "card")
    else:
        place = "other_cpu" if card is None else "other"
    live = host.get("live_ms") if place.startswith("other") else None
    return {"sites": {"vision": place, "hearing": place}, "cpu": host.get("cpu") or None, "card": info,
            "live_ms": live if isinstance(live, (int, float)) else None, "machine": machine}


def senses_cost(result: Dict[str, object], where: Optional[Dict[str, object]]) -> Optional[Dict[str, object]]:
    """What the senses at ``where`` (``senses_sites``) cost the brain's moment (``speed.senses_cost``,
    for the brain's vision encoder and frame size as fit counted them); None where they run nowhere,
    or for a brain whose senses are grown (fit counted none)."""
    from ..growth import speed as S

    row = brain_row(result) or {}
    counted = (row.get("speed") or {}).get("senses") or {}
    if where is None or not counted:
        return None
    sites = {k: v for k, v in where["sites"].items() if k in (counted.get("sites") or where["sites"])}
    return S.senses_cost(sites, where.get("cpu"), where.get("card"),
                         vision=str(counted.get("vision") or "facebook/dinov2-base"),
                         image_size=int(counted.get("image_size") or 448), frames=int(counted.get("frames") or 8),
                         live_ms=where.get("live_ms"))


def _holding(plan: Dict[str, object], machine: Dict[str, object], card: Optional[int], leaving: str) -> List[str]:
    """The parts already on ``machine`` at ``card`` (None: its CPU) by the plan, less ``leaving``."""
    return [part for part, entry in P.entries(plan).items()
            if part != leaving and entry.get("machine") == machine.get("name") and P.card_on(entry, machine, part) == card]


def memory(result: Dict[str, object], plan: Dict[str, object], part: str, machine: Dict[str, object],
           card: Optional[int], mode: str) -> Dict[str, object]:
    """What ``part`` needs where it goes, against what is there: ``need_gb``, ``holds_gb`` (the parts
    already there), ``usable_gb``, ``free_gb``, ``fits``, the parts by name, and on what (``on``)."""
    from .. import machines as plans

    cards = list(machine.get("cards") or [])
    target = cards[card] if card is not None and card < len(cards) else None
    brain = brain_row(result) or {}
    in_ram = (part == "brain" and mode in ("offload", "cpu")) or target is None
    holding = _holding(plan, machine, None if in_ram else card, part)
    if part == "brain" and not in_ram and machine.get("kind") == "spark":
        usable, on = float(machine.get("memory") or 0) / GB, "the Spark's unified memory"
    elif in_ram:
        usable, on = float(machine.get("memory") or 0) / GB * (1 - plans.CARD_HEADROOM), f"{machine['name']}'s RAM"
    else:
        usable, on = float(target.get("memory") or 0) / GB * (1 - plans.CARD_HEADROOM), str(target.get("name") or f"card {card}")
    need = float(brain.get("day_gb") or 0) if part == "brain" else part_gb(part, None if in_ram else target)
    parts = [{"role": h, "words": P.WORDS[h],
              "gb": float(brain.get("day_gb") or 0) if h == "brain" else part_gb(h, None if in_ram else target)}
             for h in holding]
    holds = sum(p["gb"] for p in parts)
    return {"on": on, "need_gb": round(need, 1), "holds_gb": round(holds, 1), "usable_gb": round(usable, 1),
            "free_gb": round(usable - holds, 1), "fits": need <= usable - holds + 1e-9, "parts": parts,
            "brain_card_streams": part == "brain" and mode == "offload"}


def speed(result: Dict[str, object], mode: str, plan: Optional[Dict[str, object]] = None,
          senses: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """The brain's moment held ``mode``'s way against ``BUDGET``, its rank in the owner's order, how fast
    it learns there, and in words; its senses' encoders counted where ``plan`` has them (or at
    ``senses``: ``senses_sites``'), not where fit placed them (``senses_cost``)."""
    known = speed_on(result, mode)
    out: Dict[str, object] = {"mode": mode, "words": PATH_WORDS.get(mode, mode), "rank": PREFERENCE.index(mode) + 1,
                              "of": len(PREFERENCE), "budget": BUDGET, "moment": None, "real_time": None,
                              "slowdown": None, "how": "", "learning": None}
    if known:
        moment = float(known.get("moment") or 0)
        where = senses if senses is not None else (senses_sites(result, plan) if plan is not None else None)
        cost = senses_cost(result, where) if where is not None else None
        if cost is not None:
            moment = float(known.get("brain_moment") or moment) + float(cost["adds"])
            out["senses"] = cost
        out.update(moment=round(moment, 3), real_time=moment <= BUDGET, slowdown=round(max(moment / BUDGET, 1.0), 1),
                   how=str(known.get("how") or ""), learning=known.get("learning"),
                   night_windows=known.get("night_windows") or (known.get("learning") or {}).get("night"))
    return out


def restarts(plan: Dict[str, object], part: str, to_machine: str, card: Optional[int],
             mode: str = "") -> List[Dict[str, object]]:
    """What stops and starts, machine by machine (the module docstring)."""
    before = P.entries(plan).get(part) or {}
    # A part with no card named is on its machine's card (or none for the gateway): as the views say.
    before = dict(before, card=P.card_word(P.card_on(before, {"cards": [{}]}, part)))
    services = list(P.SERVICES.get(part, ()))
    if part in P.STATEFUL and before.get("machine") and before.get("machine") != to_machine:
        return [{"machine": before["machine"], "what": "pauses at a quiet moment (never in its night), its data packed "
                 "and sent; keeps its copy until the new place runs", "services": services},
                {"machine": to_machine, "what": "lands the data, checks it whole, then starts", "services": services}]
    if before.get("machine") == to_machine:
        was = P.card_of(before)
        what = ("restarts on its CPU alone" if card is None and was is not None else
                f"restarts on card {card}" if was != card else
                f"restarts holding the brain {PATH_WORDS.get(mode, mode)}")
        if part == "brain":
            what += ": a save first, then about two minutes without its moments"
        return [{"machine": to_machine, "what": what, "services": services[:1] or services}]
    out = []
    if before.get("machine"):
        out.append({"machine": before["machine"], "what": "stops", "services": services})
    out.append({"machine": to_machine, "what": "starts", "services": services})
    life = (P.entries(plan).get("brain") or {}).get("machine")
    if part in ("senses", "teacher") and life:
        out.append({"machine": life, "what": "the life reconnects to it over its device link (no restart)", "services": []})
    if part == "asr" and (P.entries(plan).get("world") or {}).get("machine"):
        out.append({"machine": P.entries(plan)["world"]["machine"], "what": "the world restarts, pointed at the new "
                    "recogniser", "services": ["world"]})
    return out


def preview(result: Dict[str, object], plan: Dict[str, object], part: str, machine_name: str,
            card: Optional[int], mode: str = "") -> Dict[str, object]:
    """Everything the console shows before a move (the module docstring), JSON-ready; cards as
    indexes (None: the CPU)."""
    machine = _machine(result, machine_name)
    entry = P.entries(plan).get(part)
    before = None if entry is None else {"machine": entry.get("machine"),
                                         "card": P.card_on(entry, _machine(result, str(entry.get("machine"))), part),
                                         **({"mode": entry.get("mode")} if part == "brain" else {})}
    out: Dict[str, object] = {"role": part, "words": P.WORDS.get(part, part), "from": before,
                              "to": {"machine": machine_name, "card": card, **({"mode": mode} if part == "brain" else {})},
                              "allowed": False, "why": "", "stateful": part in P.STATEFUL}
    if part not in P.PARTS:
        out["why"] = f"{part!r} is not a part"
        return out
    if machine is None:
        out["why"] = f"no machine called {machine_name} (./hbp status lists them)"
        return out
    if part == "brain" and (not mode or (card is None) != (mode == "cpu")):
        # Kept where it can be; on no card the CPU alone; on a card resident where it trains, else offload.
        mode = "cpu" if card is None else ((before or {}).get("mode") if (before or {}).get("mode") in ("resident", "offload")
                                           else "resident")
        if card is not None and P.refusal("brain", machine, card, mode):
            mode = "offload"
        out["to"]["mode"] = mode
    why = P.refusal(part, machine, card, mode)
    if why:
        out["why"] = why
        return out
    if before and before.get("machine") == machine_name and before.get("card") == card and \
            (part != "brain" or before.get("mode") == mode):
        out["why"] = "it is there already"
        return out
    out["memory"] = memory(result, plan, part, machine, card, mode)
    if part == "brain":
        moved = {"machine": machine_name, "card": P.card_word(card), "mode": mode}
        where = senses_sites(result, plan, brain=moved) if (P.entries(plan).get("senses") or {}).get("machine") else None
        out["speed"] = speed(result, mode, senses=where) if where is not None else speed(result, mode)
        first = card if card is not None else (0 if machine.get("cards") else None)
        out["preferred"] = [{"mode": m, "words": PATH_WORDS[m], "speed": speed(result, m, plan),
                             "why": P.refusal("brain", machine, None if m == "cpu" else first, m)} for m in PREFERENCE]
    elif part == "senses" and (P.entries(plan).get("brain") or {}).get("mode"):
        # The brain's moment with its senses where they are now, and where they would go.
        held = str((P.entries(plan).get("brain") or {}).get("mode"))
        out["senses_speed"] = {"before": speed(result, held, plan),
                               "after": speed(result, held, senses=senses_sites(result, plan, machine_name, card))}
    out["restarts"] = restarts(plan, part, machine_name, card, mode)
    if not out["memory"]["fits"]:
        out["why"] = (f"it needs {out['memory']['need_gb']:.1f} GB and {out['memory']['on']} has "
                      f"{max(out['memory']['free_gb'], 0):.1f} GB free beside what is there")
        return out
    live = machine.get("live_ms")
    if part == "senses" and isinstance(live, (int, float)) and live > LIVE_DEADLINE_MS:
        # Allowed (the owner's choice), but said: live moments would often see a frame late there.
        out["warning"] = (f"{machine_name} answers a live moment's senses in {live:.0f} ms (95th percentile), past the "
                          f"{LIVE_DEADLINE_MS:.0f} ms deadline: its moments would often use the frame before. A wired "
                          f"machine suits the live senses; this one suits the night's and the helpers' work.")
    out["allowed"] = True
    return out
