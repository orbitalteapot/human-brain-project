"""What the console's sections show, made from what ``./hbp`` says: JSON for the page.

* ``live_load``: this machine's load now (the CPU's load average, the memory free, each card's
  memory in use and how busy it is), read here (``/proc``, nvidia-smi), for ``./hbp status
  --json`` and the machine agent's reports.
* ``machines_view``: every machine as a card (its GPUs with name, memory and capability, its
  RAM and CPU, its load, its health and its last report; an absent one with when it last
  reported) and every part as a block on the machine and card that runs it, from ``./hbp status
  --json`` (``status``) and the placement plan.
* ``data_view``: the last good backup and the restore points, where backups go (the nightly backup's
  machine, the folder for full backups), a restore that waits for the life to start, the disk and the
  days left, the trip.
* ``main_view``: which machine is the main one, and after a handover (or a restore elsewhere) each
  other machine as it finds the main one again.

Only the standard library: ``./hbp`` (on the host) and the manager use it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from .. import placement as P

GIB = 2 ** 30
GB = 1e9
#: A machine whose newest report is older than this is shown as not reporting (seconds).
STALE = 15 * 60


def _meminfo() -> Dict[str, float]:
    """``/proc/meminfo``'s total and available memory in GiB ({} where it does not read)."""
    out: Dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, _, rest = line.partition(":")
            if name in ("MemTotal", "MemAvailable"):
                out[name] = float(rest.split()[0]) / 2 ** 20
    except (OSError, ValueError, IndexError):
        pass
    return out


def _cards_now() -> List[Dict[str, object]]:
    """Each NVIDIA card's index, name, memory in use and in all (GiB), how busy it is (%) and its
    temperature, as nvidia-smi says them now; empty without nvidia-smi or when it fails."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        done = subprocess.run([smi, "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in done.stdout.splitlines() if done.returncode == 0 else []:
        words = [w.strip() for w in line.split(",")]
        if len(words) < 6:
            continue

        def number(text: str) -> Optional[float]:
            try:
                return float(text)
            except ValueError:                     # "[N/A]" on a unified pool
                return None
        used, total = number(words[2]), number(words[3])
        out.append({"index": int(words[0]) if words[0].isdigit() else len(out), "name": words[1],
                    "used_gib": None if used is None else round(used / 1024, 2),
                    "total_gib": None if total is None else round(total / 1024, 2),
                    "busy": number(words[4]), "temperature": number(words[5])})
    return out


def live_load() -> Dict[str, object]:
    """This machine's load now: ``cpu`` (the 1-minute load average over its cores, 0..1 and
    more when queued), ``ram_free_gib``/``ram_gib``, and ``cards`` (``_cards_now``), with when."""
    try:
        one = float(Path("/proc/loadavg").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        one = None
    cores = os.cpu_count() or 1
    memory = _meminfo()
    return {"t": time.time(), "cpu": None if one is None else round(one / cores, 3), "cores": cores,
            "ram_gib": round(memory.get("MemTotal", 0.0), 1), "ram_free_gib": round(memory.get("MemAvailable", 0.0), 1),
            "cards": _cards_now()}


def age_words(seconds: Optional[float]) -> str:
    """How long ago, in words (``just now``, ``12 min ago``, ``3 h ago``, ``2 days ago``)."""
    if seconds is None:
        return "never"
    seconds = max(float(seconds), 0.0)
    if seconds < 90:
        return "just now"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min ago"
    if seconds < 36 * 3600:
        return f"{seconds / 3600:.0f} h ago"
    days = seconds / 86400
    return f"{days:.0f} day{'s' if round(days) != 1 else ''} ago"


def _card_words(card: Dict[str, object]) -> Dict[str, object]:
    """A card's architecture, the image that runs it and whether it trains, from its capability."""
    from .. import machines as plans

    capability = plans.parse_capability(card.get("capability") or None)
    if capability is None:
        return {"architecture": "", "image": "", "trains": None}
    return {"architecture": plans.architecture(capability), "image": plans.image_for(capability),
            "trains": plans.has_bf16(capability)}


def _brain_gb(status: Dict[str, object]) -> float:
    """What the brain needs by day, as fit last counted it (``./hbp status --json``'s ``brain_gb``), else 0."""
    try:
        return float(status.get("brain_gb") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _estimates(on: List[str], card: Optional[Dict[str, object]], roles: Dict[str, Dict[str, object]],
               status: Dict[str, object]) -> Dict[str, object]:
    """What the parts ``on`` a card (None: the machine's RAM) take of it by ``brain/machines.py``'s
    figures (``preview.part_gb``; the brain's by fit), and what is usable there (``usable_gb``)."""
    from .. import machines as plans
    from .preview import part_gb

    parts = []
    for role in on:
        if role == "brain":
            mode = (roles.get("brain") or {}).get("mode")
            if card is not None and mode == "offload":      # the brain's own card: all of it (fit's rule)
                gb = float(card.get("memory") or 0) / GB * (1 - plans.CARD_HEADROOM)
            else:
                gb = _brain_gb(status) if (card is None or mode == "resident") else 0.0
        else:
            gb = part_gb(role, card)
        parts.append({"role": role, "gb": round(gb, 1)})
    usable = None if card is None else round(float(card.get("memory") or 0) / GB * (1 - plans.CARD_HEADROOM), 1)
    return {"parts_gb": parts, "usable_gb": usable}


def plan_of(status: Dict[str, object]) -> Dict[str, object]:
    """The placement the console shows: the owner's plan when there is one, else what fit places
    (``brain/placement.py`` ``from_fit`` on the machines ``./hbp status --json`` lists), marked as not saved."""
    plan = status.get("plan")
    if isinstance(plan, dict) and plan and not P.check(plan):
        return dict(plan, saved=True)
    auto = P.from_fit({"machines": status.get("fit_machines") or [], "placement": status.get("fit_placement") or {}}, "")
    return dict(auto, saved=False)


#: A live moment's deadline for a sense on another machine (ms), as fit counts it (``brain/growth/fit.py``).
LIVE_DEADLINE_MS = 100.0


def latency_view(latency: Dict[str, object]) -> Dict[str, object]:
    """A machine's live senses' round trips for its card: the median and 95th percentile (ms), the late
    answers, and in a word how they stand against a live moment's deadline: ``good`` within half of it,
    ``slow`` within it, ``late`` past it; {} when the life has not measured it."""
    p95 = latency.get("p95_ms")
    if not isinstance(p95, (int, float)):
        return {}
    word = "good" if p95 <= LIVE_DEADLINE_MS / 2 else "slow" if p95 <= LIVE_DEADLINE_MS else "late"
    return {"median_ms": latency.get("median_ms"), "p95_ms": p95, "late": int(latency.get("late") or 0),
            "measured": int(latency.get("measured") or 0), "verdict": word, "deadline_ms": LIVE_DEADLINE_MS}


def tick_view(tick: Dict[str, object]) -> Dict[str, object]:
    """The life's tick for the card of the machine that holds it (``./hbp status --json``'s ``life.tick``, its
    page's ``/api/life/latency``): a tick's time, the brain's and the world's part and share, against a tick of
    real time; {} before the life has lived a tick here."""
    if not isinstance(tick, dict) or not tick.get("ticks"):
        return {}
    out = {k: tick.get(k) for k in ("ticks", "tick_ms", "brain_ms", "world_ms", "brain_share", "world_share",
                                    "budget_ms", "lockstep", "t")}
    budget = float(tick.get("budget_ms") or 200.0)
    out["real_time"] = float(tick.get("tick_ms") or 0.0) <= budget
    return out


def fixed_why(role: str, entry: Dict[str, object], status: Dict[str, object]) -> str:
    """Why a part cannot be moved from the page now, in words ("" when it can): the life and the world while the
    life is away on a trip (they move when it is home); a teacher by night on the senses' card, whose place is
    the night teacher's (Nights)."""
    if role in P.STATEFUL and (status.get("trip") or {}).get("where") == "away":
        return "the life is away on a training trip: it moves when it is home"
    if role == "teacher" and entry.get("night_only"):
        return "it is its teacher by night on the senses' card: its place is chosen in Nights (its teacher by night)"
    return ""


def settings_view(status: Dict[str, object]) -> Dict[str, object]:
    """The owner's settings the console shows and changes (``./hbp status --json``'s ``settings``: who writes its
    code changes, the world's library and person-runner, the household's models, the anchors), with the life's
    tick and the welfare pause's place in it."""
    settings = dict(status.get("settings") or {})
    settings["tick"] = tick_view((status.get("life") or {}).get("tick") or {})
    settings["here"] = str((status.get("this") or {}).get("name") or "")
    settings["roles"] = list((status.get("this") or {}).get("roles") or [])
    return settings


def machines_view(status: Dict[str, object], now: Optional[float] = None) -> Dict[str, object]:
    """Every machine as a card and every part as a block on it (the module docstring), from
    ``./hbp status --json``'s form."""
    now = time.time() if now is None else now
    plan = plan_of(status)
    listed = {m.get("name"): m for m in status.get("fit_machines") or []}
    roles = {part: dict(entry, card=P.card_on(entry, listed.get(entry.get("machine")), part))
             for part, entry in P.entries(plan).items()}
    reports = {str(r.get("name")): r for r in status.get("reports") or []}
    here = str((status.get("this") or {}).get("name") or "")
    out = []
    for machine in status.get("fit_machines") or []:
        name = str(machine.get("name"))
        report = reports.get(name) or {}
        load = (status.get("this") or {}).get("load") if machine.get("source") == "here" else report.get("load")
        reported = time.time() if machine.get("source") == "here" else (report.get("t") or machine.get("reported") or 0)
        online = machine.get("source") == "here" or bool(report.get("connected")) or \
            (bool(reported) and now - float(reported) < STALE)
        live_cards = {int(c.get("index", i)): c for i, c in enumerate((load or {}).get("cards") or [])}
        cards = []
        for index, card in enumerate(machine.get("cards") or []):
            live = live_cards.get(index) or {}
            cards.append({"index": index, "name": card.get("name"), "memory_gb": round(float(card.get("memory") or 0) / GIB, 1),
                          "capability": card.get("capability") or "", **_card_words(card),
                          "used_gb": live.get("used_gib"), "busy": live.get("busy"), "temperature": live.get("temperature"),
                          "roles": [r for r, w in roles.items() if w.get("machine") == name and w.get("card") == index]})
            cards[-1].update(_estimates(cards[-1]["roles"], card, roles, status))
        health = "absent" if not machine.get("counted", True) else "ok" if online else "silent"
        problems = [s for s in (status.get("services") or []) if machine.get("source") == "here"
                    and (s.get("state") not in ("running", "exited") or s.get("health") == "unhealthy")]
        if health == "ok" and problems:
            health = "unwell"
        cpu = dict(machine.get("cpu") or {})
        out.append({"name": name, "kind": machine.get("kind"), "here": machine.get("source") == "here" or name == here,
                    "source": machine.get("source"), "counted": machine.get("counted", True), "why": machine.get("why", ""),
                    "online": online, "health": health,
                    "reported": reported or None, "reported_words": "now" if machine.get("source") == "here"
                    else age_words(now - float(reported)) if reported else "never",
                    "ram_gb": round(float(machine.get("memory") or 0) / GIB, 1), "cpu": cpu,
                    "load": load or {}, "cards": cards, "enrolled_roles": machine.get("roles") or [],
                    "latency": latency_view(report.get("latency") or {}),
                    "agent": None if machine.get("source") == "here" else
                    {"connected": bool(report.get("connected")), "applied": report.get("applied") or {},
                     "paired": bool(report.get("paired", bool(report))), "followed": report.get("followed") or {},
                     "can": list(report.get("can") or [])},
                    "cpu_roles": [r for r, w in roles.items() if w.get("machine") == name and w.get("card") is None],
                    "cpu_parts_gb": _estimates([r for r, w in roles.items() if w.get("machine") == name and (
                        w.get("card") is None or (r == "brain" and w.get("mode") == "offload"))], None, roles,
                        status)["parts_gb"],
                    "problems": [f"{s.get('service')}: {s.get('state')}{' (' + str(s.get('health')) + ')' if s.get('health') else ''}"
                                 for s in problems]})
    life = status.get("life") or {}
    tick = tick_view(life.get("tick") or {})
    for machine in out:
        if machine["name"] == (roles.get("brain") or {}).get("machine"):
            if tick:
                machine["tick"] = tick             # its tick: the brain's and the world's share
            if life.get("name") or life.get("how"):
                machine["life"] = {"name": str(life.get("name") or ""), "how": str(life.get("how") or "")}
    blocks = [{"role": role, "words": P.WORDS[role], "machine": w.get("machine"), "card": w.get("card"),
               "mode": w.get("mode"), "stateful": role in P.STATEFUL, "services": list(P.SERVICES.get(role, ())),
               "fixed": fixed_why(role, w, status)}
              for role, w in roles.items()]
    fitted = status.get("fit_placement") or {}
    unplaced = [{"role": r, "words": P.WORDS[r],
                 "why": (fitted.get("unplaced") or {}).get(r) or
                 ("on the phones: each person's model under llama-server (docs/setup.md, phones and small PCs); drag "
                  "them onto a card or a CPU here and the house runs them instead" if r in (fitted.get("phones") or [])
                  else "")}
                for r in P.PARTS if r not in roles]
    from .. import night_teacher

    night = dict(plan.get("night_teacher") or fitted.get("night_teacher") or {})
    if night:
        # Its teacher by night (brain/night_teacher.py), on the machine that runs it, in words.
        night["limit"] = night.get("limit") or (plan.get("tuning") or {}).get("night_teacher_limit")
        night["words"] = night_teacher.words(night)
        beside = dict(night.get("beside") or {})
        for machine in out:
            if machine["name"] == night.get("machine"):
                machine["by_night"] = night["words"]
            elif beside and machine["name"] == beside.get("machine"):
                # The advisor's model beside a teacher host by night on another machine.
                machine["by_night"] = night_teacher.words(dict(beside, limit=night.get("limit")))
    return {"machines": out, "blocks": blocks, "unplaced": unplaced, "shards": plan.get("shards") or [],
            "plan": {k: plan.get(k) for k in ("written", "by", "saved", "preset", "pace")}, "here": here,
            "trip": status.get("trip") or {}, "night_teacher": night, "main": main_view(status, out, now)}


def main_view(status: Dict[str, object], machines: List[Dict[str, object]], now: Optional[float] = None) -> Dict[str, object]:
    """Which machine is the main one (``main.json``) and, since the main role came here (a handover, a restore on
    a new machine), each other machine with an agent as it finds it again: ``back`` once its agent is connected
    here (it followed by itself, told or by the announcements), with when it last followed."""
    now = time.time() if now is None else now
    known = dict(status.get("main") or {})
    if not known:
        return {}
    since = float(known.get("t") or 0.0)
    rows = []
    for machine in machines:
        agent = machine.get("agent")
        if machine.get("here") or not agent:
            continue
        followed = agent.get("followed") or {}
        rows.append({"name": machine["name"], "back": bool(agent.get("connected")),
                     "followed": bool(followed.get("t")) and float(followed.get("t") or 0) >= since - 60,
                     "when": age_words(now - float(followed["t"])) if followed.get("t") else ""})
    return dict(known, machines=rows, waiting=[r["name"] for r in rows if not r["back"]])


def data_view(status: Dict[str, object], now: Optional[float] = None) -> Dict[str, object]:
    """The last good backup and the restore points (the nightly backup's ``status.json``, when it is
    set up), the disk the volumes are on (free, how fast it fills, the days left) and the trip
    (away or home, and the last one)."""
    now = time.time() if now is None else now
    backup = dict(status.get("backup") or {})
    good = backup.get("last_good") if isinstance(backup.get("last_good"), dict) else None
    tried = backup.get("last_try") if isinstance(backup.get("last_try"), dict) else None
    disk = dict(status.get("disk") or {})
    rate = disk.get("rate_per_day")
    free = disk.get("free")
    days = (float(free) / float(rate)) if free and rate and float(rate) > 0 else None
    trip = dict(status.get("trip") or {})
    away = trip.get("where") == "away"
    return {
        "backup": {"set_up": bool(backup) or bool(status.get("backup_target")), "to": backup.get("to") or status.get("backup_target"),
                   "folder": status.get("backup_folder") or "", "restored": status.get("restored") or None,
                   "last_good": good, "last_try": tried,
                   "age_hours": round((now - float(good["t"])) / 3600, 1) if good and good.get("t") else None,
                   "failed": bool(tried and not tried.get("ok")), "nights": list(backup.get("nights") or []),
                   "stale": (not good) or (now - float(good.get("t") or 0)) / 3600 > 36},
        "disk": {**disk, "days_left": None if days is None else round(days, 1),
                 "warn": days is not None and days < 30},
        "trip": {"away": away, "host": trip.get("host"), "since": trip.get("left_house") or trip.get("left"),
                 "until": trip.get("until"), "via": trip.get("via"), "infancy": bool(trip.get("infancy")),
                 "last": (trip.get("history") or [None])[-1] if not away else None,
                 "newborn": bool((status.get("life") or {}).get("newborn")),
                 "growing": (status.get("life") or {}).get("growing") or ""},
    }
