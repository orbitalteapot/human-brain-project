"""Which house a life is lived in, and the move from the designed house to the real home.

The being grows up in the designed house, varied day by day (``world/variation.py``), and
moves into a scan of its owner's real home before its robot body arrives
(``python -m world.realistic.import_home``; ``docs/houses.md``). This keeps the reference
world and the life's records in step with that:

* ``place_for(home, vary, ...)`` — the reference world's Place: the designed house or an
  imported home, varied for a day if asked;
* ``house_of(world)`` — what house a world says it is (the reference world in process, or
  a world served elsewhere through its ``hello``) and today's variation;
* ``note_house(checkpoint, house)`` — the life's house history, beside its checkpoint
  (``<checkpoint>.houses.json``): a new entry each time the house it lives in changes
  (the move), with the date. Its memories of the old house are kept: nothing is erased
  by a move. The research record can store the same (``move_record``).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional


def place_for(home: Optional[str] = None, vary: bool = False, seed: int = 0, level: float = 0.5, day: int = 1):
    """The reference world's Place for the designed house (``home`` None or "designed") or an
    imported home, varied for ``day`` when ``vary``."""
    from .place import load_place, read_house
    from .variation import varied_place

    if not vary:
        return load_place(home)
    house = read_house(home)
    place = varied_place(house, seed, day, level)
    if home and home != "designed":
        from .place import house_file

        place.name = str(house.get("name") or Path(str(home)).name)
        place.info["home"] = str(house_file(home).parent)
    return place


def household_for(home: Optional[str]) -> bool:
    """Whether the household's people live in this house: yes, unless its house.json says
    ``"household": false``. Their routines name the designed house's spots; in an imported
    home each is mapped to the home's own, or the step is left out
    (``world/household_spots.py``). A home imported before that says false: set it to true,
    or import it again."""
    if not home or home == "designed":
        return True
    from .place import read_house

    return bool(read_house(home).get("household", True))


def house_of(world) -> Dict[str, object]:
    """{"name", "variation"} for a world in process (its Place) or served elsewhere (hello)."""
    place = getattr(world, "place", None)
    if place is not None and hasattr(place, "info"):
        out = {"name": place.name, "source": place.info.get("source", {}), "variation": place.info.get("variation")}
        if place.info.get("home"):
            out["home"] = place.info["home"]                  # its folder, on this machine
        return out
    hello = getattr(world, "hello", None)
    if callable(hello):
        try:
            return dict(hello().get("house") or {})
        except Exception:                          # a world that cannot say: unknown
            return {}
    return {}


def history_file(checkpoint: Path) -> Path:
    """The life's house history file, beside its checkpoint: ``<checkpoint>.houses.json``."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".houses.json")


def history(checkpoint: Path) -> List[Dict[str, object]]:
    """The houses this life has lived in, oldest first (``note_house`` adds them); empty when
    there is no history yet or the file cannot be read."""
    path = history_file(checkpoint)
    if not path.exists():
        return []
    try:
        return list(json.loads(path.read_text()).get("houses", []))
    except (OSError, ValueError):
        return []


def move_record(old: Optional[str], new: str, world_kind: str = "") -> Dict[str, object]:
    """What the research record stores for a move (a ``world`` row: ``{"text", "kind"}``)."""
    text = (f"moved from {'the designed house' if old in (None, 'designed') else 'the home ' + repr(old)} into "
            f"{'the designed house' if new == 'designed' else 'the home ' + repr(new)}")
    return {"kind": "house.move", "text": text, "from": old or "", "to": new, "world": world_kind}


def note_house(checkpoint: Path, house: Dict[str, object], world_kind: str = "",
               now: Optional[dt.datetime] = None) -> Optional[Dict[str, object]]:
    """Add the house this life now lives in to its history, if it is another than the last
    one; returns the move (``move_record``), or None when it is the same house."""
    name = str(house.get("name") or "designed")
    past = history(checkpoint)
    last = past[-1]["house"] if past else None
    if last == name:
        return None
    when = (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds")
    entry = {"house": name, "since": when, "world": world_kind, "source": house.get("source", {})}
    if house.get("home"):
        entry["home"] = str(house["home"])                    # where a fork finds it again
    variation = house.get("variation")
    if isinstance(variation, dict) and variation.get("seed") is not None:
        entry["vary"] = {"seed": int(variation["seed"]), "level": float(variation.get("level", 0.5))}
    past.append(entry)
    path = history_file(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"about": "The houses this life has lived in, in order (world/homes.py).",
                               "houses": past}, indent=1))
    tmp.replace(path)
    return move_record(last, name, world_kind) if last is not None else None


def last_house(checkpoint: Path) -> Dict[str, object]:
    """The house a life last lived in, as ``place_for`` takes it: ``{"home", "vary",
    "vary_seed", "vary_level"}`` from its house history (``note_house``); the designed house
    when it has none. A fork's world is built from it (``brain/research/targets.py``), so a
    protocol runs in the house the life lives in."""
    past = history(checkpoint)
    if not past:
        return {"home": None, "vary": False}
    entry = past[-1]
    name = str(entry.get("house") or "designed")
    home = None if name == "designed" else str(entry.get("home") or name)
    vary = entry.get("vary") if isinstance(entry.get("vary"), dict) else None
    return {"home": home, "vary": vary is not None, "vary_seed": int(vary["seed"]) if vary else 0,
            "vary_level": float(vary["level"]) if vary else 0.5}


def revary(worlds, house, day: int) -> int:
    """A new (accelerated) day: each in-process copy of the house varied for ``day``
    (``house``: --home / --vary, as ``live_in_world.house_options`` gives). Returns how many."""
    if house is None or not house.vary:
        return 0
    from .place import read_house
    from .variation import vary_world
    from .world import World

    base = read_house(house.home)
    done = 0
    for index, world in enumerate(worlds):
        if isinstance(world, World):
            vary_world(world, house.vary_seed + index, day, house.vary_level, house=base)
            done += 1
    return done
