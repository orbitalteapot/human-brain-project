"""The house, varied: a seeded variation per day, the same in both worlds.

While it grows up the being lives in the designed house *varied constantly* — the light
(where the sun stands, how warm and bright it is, whether a lamp is on), the materials
(floors, walls, fabrics and wood swapped among the house's own, or the owner's textures
for them), the furniture (moved a little within its room, never into a doorway, a path
or a research scenario's spot), clutter on the surfaces, and which inner
doors stand open and how far the curtains are drawn — so what it learns is the room, not
one picture of it. Later it moves into a scan of its owner's real home (``docs/houses.md``).

``generate(house, seed, day, level)`` makes the day's variation from the house description
(``world/realistic/data/house.json`` or an imported home's) and the ranges in
``world/realistic/variation.json``. It is pure arithmetic on a hash of (seed, day, name):
``scripts/variation.gd`` computes exactly the same record, so the reference world and the
realistic world given one seed are one varied house. ``apply(house, variation)`` returns
the varied description (both worlds read it), ``varied_place`` the reference world's Place
for it, ``vary_world`` re-varies a running reference world in place (a new day).

The record (what the research record stores; the realistic world reports it in ``hello``
and logs it as a ``house`` event each day)::

    {"house": "designed", "seed": 7, "day": 3, "level": 0.8,
     "lighting": {"sun_azimuth_deg", "sun_elevation_scale", "day_shift_h", "turbidity",
                  "cloud", "sun_kelvin", "lamp_kelvin", "intensity"},
     "lamps": {thing id: lit}, "doors": {door id: open}, "curtains": {window id: open share},
     "materials": {"floors": {room: {"role", "shade": [r, g, b]}}, "walls": {...},
                   "exterior": {...}, "fabric": role, "wood": role,
                   "furniture": {id: [r, g, b] colour shade}},
     "moves": {furniture id: [dx, dy]}, "kept": {furniture id: why it did not move},
     "clutter": [{"id", "kind", "on", "at", "size", "color"}]}

Level 0 is the house exactly as drawn; the ranges are what level 1 reaches.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

CONFIG = Path(__file__).resolve().parent / "realistic" / "variation.json"
M32 = 0xFFFFFFFF
# The house as drawn: what level 0 gives, and where each range is scaled from.
LIGHT_DEFAULTS = {"sun_azimuth_deg": 0.0, "sun_elevation_scale": 1.0, "day_shift_h": 0.0, "turbidity": 4.0,
                  "cloud": 0.0, "sun_kelvin": 5800.0, "lamp_kelvin": 2900.0, "intensity": 1.0}
LIGHT_KEYS = ("sun_azimuth_deg", "sun_elevation_scale", "day_shift_h", "turbidity", "cloud", "sun_kelvin",
              "lamp_kelvin", "intensity")
GAP_KINDS = ("door", "arch", "opening", "gate")
FABRIC_KINDS = ("sofa", "bed", "chair", "armchair")
WOOD_KINDS = ("table", "desk", "shelf", "bedside table", "bench", "storage", "dresser")


def load_config(path: Optional[Path] = None) -> Dict[str, object]:
    """The variation's ranges: ``world/realistic/variation.json``, or the file at ``path``."""
    return json.loads(Path(path or CONFIG).read_text())


# ------------------------------------------------------------------ the dice --
def mul32(a: int, b: int) -> int:
    """a * b mod 2^32 without passing 2^49 (GDScript's ints are 64-bit and signed)."""
    return ((a * (b & 0xFFFF)) + (((a * (b >> 16)) & 0xFFFF) << 16)) & M32


def fnv(text: str) -> int:
    """The 32-bit FNV-1a hash of ``text``'s UTF-8 bytes."""
    h = 0x811C9DC5
    for byte in text.encode("utf-8"):
        h = mul32(h ^ byte, 0x01000193)
    return h


def fmix(h: int) -> int:
    """MurmurHash3's 32-bit finaliser: every bit of ``h`` stirred into every other, so keys
    that differ in one letter give unrelated numbers."""
    h ^= h >> 16
    h = mul32(h, 0x85EBCA6B)
    h ^= h >> 13
    h = mul32(h, 0xC2B2AE35)
    h ^= h >> 16
    return h


def r4(value: float) -> float:
    """``value`` rounded to four decimals, halves up, as GDScript rounds it (Python's
    ``round`` rounds halves to even), so both worlds write the same record."""
    return math.floor(value * 10000.0 + 0.5) / 10000.0


class Dice:
    """Uniform numbers in [0, 1) named by key: order-free, the same in GDScript."""

    def __init__(self, seed: int, day: int):
        self.prefix = f"{int(seed)}|{int(day)}|"

    def u(self, key: str) -> float:
        """The number for ``key`` today, in [0, 1)."""
        return fmix(fnv(self.prefix + key)) / 4294967296.0

    def between(self, key: str, lo: float, hi: float) -> float:
        """The number for ``key``, scaled to [``lo``, ``hi``)."""
        return lo + (hi - lo) * self.u(key)

    def pick(self, key: str, options: Sequence):
        """One of ``options``, chosen by the number for ``key``."""
        return options[min(int(self.u(key) * len(options)), len(options) - 1)]


# ------------------------------------------------------------- the geometry --
def _extent(boxes) -> Tuple[float, float, float, float]:
    return (min(float(b[0]) for b in boxes), min(float(b[1]) for b in boxes),
            max(float(b[2]) for b in boxes), max(float(b[3]) for b in boxes))


def _zone_at(zones, x: float, y: float) -> str:
    for z in zones:
        r = z["rect"]
        if float(r[0]) <= x <= float(r[2]) and float(r[1]) <= y <= float(r[3]):
            return str(z["name"])
    return ""


def _indoor(zones, name: str) -> bool:
    for z in zones:
        if str(z["name"]) == name:
            return bool(z.get("indoor", True))
    return False


def _rect_distance(x: float, y: float, b) -> float:
    dx = max(float(b[0]) - x, 0.0, x - float(b[2]))
    dy = max(float(b[1]) - y, 0.0, y - float(b[3]))
    return math.sqrt(dx * dx + dy * dy)


def _overlap(a, b, gap: float) -> bool:
    return (float(a[0]) < float(b[2]) + gap and float(b[0]) - gap < float(a[2])
            and float(a[1]) < float(b[3]) + gap and float(b[1]) - gap < float(a[3]))


def _segment_hits(p, q, b, grow: float) -> bool:
    """Whether segment p-q passes within ``grow`` of box b (slab test on the grown box)."""
    x0, y0, x1, y1 = float(b[0]) - grow, float(b[1]) - grow, float(b[2]) + grow, float(b[3]) + grow
    t0, t1 = 0.0, 1.0
    for start, delta, lo, hi in ((float(p[0]), float(q[0]) - float(p[0]), x0, x1),
                                 (float(p[1]), float(q[1]) - float(p[1]), y0, y1)):
        if abs(delta) < 1e-12:
            if start < lo or start > hi:
                return False
            continue
        ta = (lo - start) / delta
        tb = (hi - start) / delta
        if ta > tb:
            ta, tb = tb, ta
        t0 = max(t0, ta)
        t1 = min(t1, tb)
        if t0 > t1:
            return False
    return True


def _line_point(line, v: float) -> Tuple[float, float]:
    ax, ay = float(line["a"][0]), float(line["a"][1])
    bx, by = float(line["b"][0]), float(line["b"][1])
    if ay == by:
        return (v, ay)
    if ax == bx:
        return (ax, v)
    length = math.sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay))
    return (ax + (bx - ax) * v / length, ay + (by - ay) * v / length)


def doorways(house) -> List[Tuple[float, float, float, float]]:
    """Every doorway's clearance rectangle: the gap, and ``clearance`` either side of it."""
    out = []
    for line in house.get("lines", []):
        if str(line.get("kind", "wall")) not in ("wall", "fence"):
            continue
        for g in line.get("gaps", []):
            if str(g[2]) not in GAP_KINDS:
                continue
            p = _line_point(line, float(g[0]))
            q = _line_point(line, float(g[1]))
            out.append((min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1])))
    return out


def _clearance_rect(gap, along_x: bool, reach: float):
    x0, y0, x1, y1 = gap
    if along_x:
        return (x0 - 0.1, y0 - reach, x1 + 0.1, y1 + reach)
    return (x0 - reach, y0 - 0.1, x1 + reach, y1 + 0.1)


def spots_of(house, config) -> List[Dict[str, object]]:
    """The points the variation keeps clear (or, with ``on``, keeps on their furniture):
    a research scenario's spots, where bodies appear, the home's own named spots."""
    out: List[Dict[str, object]] = []
    if str(house.get("name", "designed")) in ("designed", "small"):
        out.extend(dict(s) for s in config.get("designed_spots", []))
    for value in house.get("spawn", {}).values():
        out.append({"at": [float(value[0]), float(value[1])]})
    for value in house.get("spots", {}).values():
        if isinstance(value, dict) and value.get("at") is not None:
            item = {"at": [float(value["at"][0]), float(value["at"][1])]}
            if value.get("on"):
                item["on"] = str(value["on"])
            out.append(item)
    return out


# -------------------------------------------------------------- the variation --
def generate(house: Dict[str, object], seed: int, day: int, level: float,
             config: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """The variation of ``house`` for (seed, day) at ``level`` (0..1). Deterministic."""
    config = config or load_config()
    level = min(max(float(level), 0.0), 1.0)
    dice = Dice(seed, day)
    out: Dict[str, object] = {"house": str(house.get("name", "designed")), "seed": int(seed), "day": int(day),
                              "level": r4(level), "version": int(config.get("version", 1))}

    light_cfg = config.get("lighting", {})
    lighting = {}
    for key in LIGHT_KEYS:
        lo, hi = light_cfg.get(key, [LIGHT_DEFAULTS[key], LIGHT_DEFAULTS[key]])
        drawn = LIGHT_DEFAULTS[key]
        lighting[key] = r4(drawn + (dice.between("light/" + key, float(lo), float(hi)) - drawn) * level)
    out["lighting"] = lighting

    lamp_on = float(light_cfg.get("lamp_on", 0.0))
    out["lamps"] = {str(t["id"]): bool(t.get("lit", False)) or dice.u("lamp/" + str(t["id"])) < lamp_on * level
                    for t in house.get("things", []) if float(t.get("light", 0.0)) > 0.0}

    door_cfg = config.get("doors", {})
    never = [str(d) for d in door_cfg.get("never", [])]
    out["doors"] = {}
    for door_id, info in house.get("doors", {}).items():
        if door_id in never:
            continue
        out["doors"][door_id] = bool(info.get("open", False)) or \
            dice.u("door/" + door_id) < float(door_cfg.get("open", 0.0)) * level
    lo, hi = config.get("curtains", {}).get("open", [1.0, 1.0])
    out["curtains"] = {}
    for line in house.get("lines", []):
        for g in line.get("gaps", []):
            if str(g[2]) == "window":
                out["curtains"][str(g[3])] = r4(1.0 + (dice.between("curtain/" + str(g[3]), float(lo), float(hi))
                                                       - 1.0) * level)

    out["materials"] = _materials(house, config, dice, level)
    moves, kept = _moves(house, config, dice, level)
    out["moves"] = moves
    out["kept"] = kept
    out["clutter"] = _clutter(house, config, dice, level, moves)
    return out


def _shade(dice: Dice, key: str, amount: float) -> List[float]:
    return [r4(1.0 + (dice.u(f"{key}/{c}") * 2.0 - 1.0) * amount) for c in range(3)]


def _materials(house, config, dice: Dice, level: float) -> Dict[str, object]:
    """The day's materials: each indoor room's floor, the inner and the outer walls, the
    fabric and the wood, each swapped for one of the configured choices with a chance of
    ``swap`` x ``level``; every floor and wall, and every piece of furniture, shaded by up to
    ``tint`` x ``level``."""
    mat = config.get("materials", {})
    swap = float(mat.get("swap", 0.0)) * level
    tint = float(mat.get("tint", 0.0)) * level
    floors_cfg = mat.get("floors", {})
    floors = {}
    for zone in house.get("zones", []):
        name = str(zone["name"])
        if not bool(zone.get("indoor", True)) or name in floors:
            continue
        choices = floors_cfg.get(name, floors_cfg.get("default", []))
        role = str(zone.get("floor", "floor_wood"))
        if choices and dice.u("floor/" + name) < swap:
            role = str(dice.pick("floorpick/" + name, choices))
        floors[name] = {"role": role, "shade": _shade(dice, "floorshade/" + name, tint)}
    out: Dict[str, object] = {"floors": floors}
    for key, drawn in (("walls", "wall_plaster"), ("exterior", "wall_exterior")):
        choices = mat.get(key, [])
        role = drawn
        if choices and dice.u(key) < swap:
            role = str(dice.pick(key + "/pick", choices))
        out[key] = {"role": role, "shade": _shade(dice, key + "/shade", tint)}
    for key, drawn in (("fabric", "fabric"), ("wood", "wood")):
        choices = mat.get(key, [])
        out[key] = str(dice.pick(key + "/pick", choices)) if choices and dice.u(key) < swap else drawn
    out["furniture"] = {str(f["id"]): _shade(dice, "furnshade/" + str(f["id"]), tint)
                        for f in house.get("furniture", [])}
    return out


def _moves(house, config, dice: Dice, level: float):
    """The day's furniture moves. Each piece that is not fixed, stands in an indoor room and
    is not in a corner moves by up to ``jitter_m`` x ``level`` in x and y (a piece against a
    wall only along it), with up to ``tries`` draws until one is allowed (``_refuses``: still
    in its room, apart from the other furniture, clear of doorways, the scenarios' spots, the
    paths and the things on the floor). Returns ``(moves, kept)``: id -> [dx, dy], and id ->
    why it did not move. Nothing moves when the jitter is under 5 mm."""
    cfg = config.get("furniture", {})
    jitter = float(cfg.get("jitter_m", 0.0)) * level
    moves: Dict[str, List[float]] = {}
    kept: Dict[str, str] = {}
    if jitter < 0.005:
        return moves, kept
    fixed = [str(v) for v in cfg.get("fixed", [])]
    tries = int(cfg.get("tries", 8))
    snap = float(cfg.get("wall_snap_m", 0.25))
    reach = float(cfg.get("door_clearance_m", 0.9))
    spot_gap = float(cfg.get("spot_clearance_m", 0.45))
    path_gap = float(cfg.get("path_clearance_m", 0.3))
    gap = float(cfg.get("furniture_gap_m", 0.05))
    zones = house.get("zones", [])
    furniture = house.get("furniture", [])
    boxes_now = {str(f["id"]): [list(map(float, b)) for b in f["boxes"]] for f in furniture}
    gaps = doorways(house)
    clear = [_clearance_rect(g, (g[2] - g[0]) >= (g[3] - g[1]), reach) for g in gaps]
    spots = spots_of(house, config)
    waypoints = {str(k): v for k, v in house.get("waypoints", {}).items()}
    edges = [(waypoints[a], waypoints[b]) for a, b in house.get("edges", []) if a in waypoints and b in waypoints]
    floor_things = [t for t in house.get("things", []) if str(t.get("on", "floor")) == "floor"]
    walls = [line for line in house.get("lines", []) if str(line.get("kind", "wall")) == "wall"]
    for f in furniture:
        fid = str(f["id"])
        if fid in fixed or str(f["kind"]) in fixed:
            continue
        x0, y0, x1, y1 = _extent(f["boxes"])
        zone = _zone_at(zones, (x0 + x1) * 0.5, (y0 + y1) * 0.5)
        if zone == "" or not _indoor(zones, zone):
            continue
        lock_x = False
        lock_y = False
        for line in walls:
            ax, ay = float(line["a"][0]), float(line["a"][1])
            bx, by = float(line["b"][0]), float(line["b"][1])
            if ay == by and min(ax, bx) < x1 and x0 < max(ax, bx):
                if abs(y0 - ay) < snap or abs(y1 - ay) < snap:
                    lock_y = True
            elif ax == bx and min(ay, by) < y1 and y0 < max(ay, by):
                if abs(x0 - ax) < snap or abs(x1 - ax) < snap:
                    lock_x = True
        if lock_x and lock_y:
            kept[fid] = "in a corner"
            continue
        original = [list(map(float, b)) for b in f["boxes"]]
        why = ""
        for k in range(tries):
            dx = 0.0 if lock_x else r4((dice.u(f"move/{fid}/{k}/x") * 2.0 - 1.0) * jitter)
            dy = 0.0 if lock_y else r4((dice.u(f"move/{fid}/{k}/y") * 2.0 - 1.0) * jitter)
            moved = [[b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy, b[4]] for b in original]
            why = _refuses(f, fid, original, moved, dx, dy, zone, zones, boxes_now, gap, clear, spots, spot_gap,
                           edges, path_gap, floor_things)
            if why == "":
                moves[fid] = [dx, dy]
                boxes_now[fid] = moved
                break
        if why != "":
            kept[fid] = why
    return moves, kept


def _refuses(f, fid, original, moved, dx, dy, zone, zones, boxes_now, gap, clear, spots, spot_gap,
             edges, path_gap, floor_things) -> str:
    """Why this placement is not allowed ("" when it is)."""
    for b in moved:
        for px, py in ((b[0] + 0.01, b[1] + 0.01), (b[2] - 0.01, b[1] + 0.01), (b[0] + 0.01, b[3] - 0.01),
                       (b[2] - 0.01, b[3] - 0.01)):
            if _zone_at(zones, px, py) != zone:
                return "the room"
    for other, others in boxes_now.items():
        if other == fid:
            continue
        for ob in others:
            for b in moved:
                if _overlap(b, ob, gap):
                    return "furniture"
    for rect in clear:
        if any(_overlap(b, rect, 0.0) for b in original):
            continue                                     # it stood there already
        if any(_overlap(b, rect, 0.0) for b in moved):
            return "a doorway"
    for spot in spots:
        sx, sy = float(spot["at"][0]), float(spot["at"][1])
        on = str(spot.get("on", ""))
        if on != "":
            if on == fid and not any(b[0] + 0.1 <= sx <= b[2] - 0.1 and b[1] + 0.1 <= sy <= b[3] - 0.1
                                     for b in moved):
                return "a spot on it"
            continue
        if min(_rect_distance(sx, sy, b) for b in original) < spot_gap:
            continue
        if min(_rect_distance(sx, sy, b) for b in moved) < spot_gap:
            return "a spot"
    for p, q in edges:
        if any(_segment_hits(p, q, b, path_gap) for b in original):
            continue
        if any(_segment_hits(p, q, b, path_gap) for b in moved):
            return "a path"
    for t in floor_things:
        tx, ty = float(t["at"][0]), float(t["at"][1])
        r = float(t.get("size", 0.1)) * 0.5 + 0.05
        if min(_rect_distance(tx, ty, b) for b in original) < r:
            continue
        if min(_rect_distance(tx, ty, b) for b in moved) < r:
            return "a thing on the floor"
    approach = f.get("approach")
    if approach is not None:
        ax, ay = float(approach[0]) + dx, float(approach[1]) + dy
        if _zone_at(zones, ax, ay) != zone and _zone_at(zones, float(approach[0]), float(approach[1])) == zone:
            return "its approach"
        for other, others in boxes_now.items():
            if other != fid and min(_rect_distance(ax, ay, ob) for ob in others) < 0.25:
                return "its approach"
    return ""


def _surface_box(f) -> List[float]:
    """The box things are put on (the world's rule: the one at the surface height, largest)."""
    surface = f.get("surface")
    best = None
    best_key = None
    for b in f["boxes"]:
        top = float(b[4])
        key = (1 if surface is None or top == float(surface) else 0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
        if best is None or key > best_key:
            best, best_key = b, key
    return [float(v) for v in best]


def _clutter(house, config, dice: Dice, level: float, moves) -> List[Dict[str, object]]:
    """The day's clutter: a number drawn from ``count``, times ``level``, of small things on
    the configured surfaces. Each is put at a free spot ``margin_m`` in from its surface's
    edge (where the furniture now stands) and ``spacing_m`` from anything on it, with up to
    ``tries`` draws; one that finds no spot is left out."""
    cfg = config.get("clutter", {})
    kinds = cfg.get("kinds", [])
    lo, hi = cfg.get("count", [0, 0])
    count = int(math.floor(dice.between("clutter/count", float(lo), float(hi)) * level + 0.5))
    if count <= 0 or not kinds:
        return []
    names = [str(v) for v in cfg.get("surfaces", [])]
    surfaces = [f for f in house.get("furniture", [])
                if f.get("surface") is not None and (str(f["id"]) in names or str(f["kind"]) in names)]
    if not surfaces:
        return []
    margin = float(cfg.get("margin_m", 0.08))
    spacing = float(cfg.get("spacing_m", 0.18))
    tries = int(cfg.get("tries", 6))
    taken: Dict[str, List[Tuple[float, float]]] = {}
    for t in house.get("things", []):
        on = str(t.get("on", "floor"))
        move = moves.get(on, [0.0, 0.0])
        taken.setdefault(on, []).append((float(t["at"][0]) + move[0], float(t["at"][1]) + move[1]))
    out = []
    for i in range(count):
        for k in range(tries):
            f = dice.pick(f"clutter/{i}/{k}/on", surfaces)
            fid = str(f["id"])
            move = moves.get(fid, [0.0, 0.0])
            b = _surface_box(f)
            x0, y0, x1, y1 = b[0] + move[0] + margin, b[1] + move[1] + margin, b[2] + move[0] - margin, b[3] + move[1] - margin
            if x1 <= x0 or y1 <= y0:
                continue
            x = r4(dice.between(f"clutter/{i}/{k}/x", x0, x1))
            y = r4(dice.between(f"clutter/{i}/{k}/y", y0, y1))
            near = taken.get(fid, [])
            if any((x - px) * (x - px) + (y - py) * (y - py) < spacing * spacing for px, py in near):
                continue
            kind = dice.pick(f"clutter/{i}/kind", kinds)
            color = dice.pick(f"clutter/{i}/color", kind.get("colors", [[0.6, 0.6, 0.6]]))
            out.append({"id": f"clutter_{i}", "kind": str(kind["kind"]), "on": fid, "at": [x, y],
                        "size": float(kind.get("size", 0.1)), "color": [float(c) for c in color], "home": fid,
                        "clutter": True})
            taken.setdefault(fid, []).append((x, y))
            break
    return out


# --------------------------------------------------------- applying it --
def _times(color, shade) -> List[float]:
    return [r4(min(max(float(c) * float(s), 0.0), 1.0)) for c, s in zip(color, shade)]


def apply(house: Dict[str, object], variation: Optional[Dict[str, object]]) -> Dict[str, object]:
    """The varied house description (a new dict; ``house`` is not changed). Both worlds
    build from it: furniture moved (with what stands on it), doors, lamps and curtains,
    the day's materials and colours, the clutter, and the record itself (``variation``)."""
    data = copy.deepcopy(house)
    if not variation:
        return data
    moves = variation.get("moves", {})
    for f in data.get("furniture", []):
        dx, dy = moves.get(str(f["id"]), [0.0, 0.0])
        if dx or dy:
            f["boxes"] = [[r4(b[0] + dx), r4(b[1] + dy), r4(b[2] + dx), r4(b[3] + dy), b[4]] for b in f["boxes"]]
            for key in ("seat", "bed", "approach"):
                if f.get(key) is not None:
                    f[key] = [r4(f[key][0] + dx), r4(f[key][1] + dy)] + list(f[key][2:])
            if f.get("seats"):
                f["seats"] = [[r4(s[0] + dx), r4(s[1] + dy)] + list(s[2:]) for s in f["seats"]]
    things = data.get("things", [])
    by_id = {str(t["id"]): t for t in things}

    def support(t) -> str:
        on = str(t.get("on", "floor"))
        seen = 0
        while on in by_id and seen < 8:
            on = str(by_id[on].get("on", "floor"))
            seen += 1
        return on

    for t in things:
        dx, dy = moves.get(support(t), [0.0, 0.0])
        if dx or dy:
            t["at"] = [r4(float(t["at"][0]) + dx), r4(float(t["at"][1]) + dy)]
        if str(t["id"]) in variation.get("lamps", {}):
            t["lit"] = bool(variation["lamps"][str(t["id"])])
    for door_id, open_ in variation.get("doors", {}).items():
        if door_id in data.get("doors", {}):
            data["doors"][door_id]["open"] = bool(open_)
    materials = variation.get("materials", {})
    floors = materials.get("floors", {})
    for zone in data.get("zones", []):
        chosen = floors.get(str(zone["name"]))
        if chosen:
            zone["floor"] = chosen["role"]
            zone["floor_shade"] = list(chosen["shade"])
            if zone.get("floor_color") is not None:
                zone["floor_color"] = _times(zone["floor_color"], chosen["shade"])
    shades = materials.get("furniture", {})
    for f in data.get("furniture", []):
        if str(f["id"]) in shades and f.get("color") is not None:
            f["color"] = _times(f["color"], shades[str(f["id"])])
    for item in variation.get("clutter", []):
        things.append(dict(item))
    data["curtains"] = dict(variation.get("curtains", {}))
    data["lighting"] = dict(variation.get("lighting", {}))
    data["variation"] = variation
    return data


def varied_place(house: Optional[Dict[str, object]] = None, seed: int = 0, day: int = 1, level: float = 0.5,
                 config: Optional[Dict[str, object]] = None):
    """The reference world's Place for the house varied for (seed, day)."""
    from .place import place_from_house, read_house

    house = house if house is not None else read_house()
    variation = generate(house, seed, day, level, config)
    place = place_from_house(apply(house, variation))
    place.info["variation"] = variation
    return place


def vary_world(world, seed: int, day: Optional[int] = None, level: float = 0.5,
               house: Optional[Dict[str, object]] = None, config: Optional[Dict[str, object]] = None
               ) -> Dict[str, object]:
    """Re-vary a running reference world in place for a new day: furniture moved (with
    what is on it; a piece someone sits or lies on, or that would land on a body, stays),
    doors, the lamp, colours and the clutter (what someone holds is kept). The record is
    logged as a ``house`` event and returned."""
    from .place import read_house
    from .world import Thing

    if house is None:
        house = read_house(None if world.place.name == "designed" else world.place.name)
    day = world.day if day is None else int(day)
    variation = generate(house, seed, day, level, config)
    data = apply(house, variation)
    occupied = {a.seat for a in world.agents.values() if a.seat}
    shifts: Dict[str, Tuple[float, float]] = {}
    for f in data.get("furniture", []):
        furn = world.furniture.get(str(f["id"]))
        if furn is None:
            continue
        new_boxes = [tuple(float(v) for v in b) for b in f["boxes"]]
        dx = new_boxes[0][0] - furn.boxes[0][0]
        dy = new_boxes[0][1] - furn.boxes[0][1]
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            continue
        blocked = furn.id in occupied or any(
            a.present and any(_rect_distance(a.x, a.y, b) < a.radius for b in new_boxes) for a in world.agents.values())
        if blocked:
            variation.setdefault("kept", {})[furn.id] = "someone is there"
            variation["moves"].pop(furn.id, None)
            continue
        furn.boxes = new_boxes
        for key in ("seat", "bed", "approach"):
            if f.get(key) is not None:
                setattr(furn, key, tuple(float(v) for v in f[key]))
        furn.seats = [tuple(float(v) for v in s) for s in f.get("seats", [])]
        shifts[furn.id] = (dx, dy)
    for f in data.get("furniture", []):
        if str(f["id"]) in world.furniture and f.get("color") is not None:
            world.furniture[str(f["id"])].color = tuple(float(c) for c in f["color"])
    for zone, spec in zip(world.place.zones, data.get("zones", [])):
        if spec.get("floor_color") is not None:
            zone.floor = tuple(float(c) for c in spec["floor_color"])
    for thing in world.things.values():               # what stands on moved furniture moves with it
        on = thing.on
        while on in world.things:
            on = world.things[on].on
        if thing.held_by is None and on in shifts:
            thing.x += shifts[on][0]
            thing.y += shifts[on][1]
    for door_id, open_ in variation.get("doors", {}).items():
        door = world.doors.get(door_id)
        if door is not None and not door.locked:
            nobody = all(math.hypot(a.x - 0.5 * (door.a[0] + door.b[0]), a.y - 0.5 * (door.a[1] + door.b[1])) > 0.8
                         for a in world.agents.values() if a.present)
            if nobody:
                door.open = bool(open_)
    for thing_id, lit in variation.get("lamps", {}).items():
        if thing_id in world.things:
            world.things[thing_id].lit = bool(lit)
    for thing_id in [t for t in world.things if t.startswith("clutter_")]:
        if world.things[thing_id].held_by is None:
            del world.things[thing_id]
    for item in variation.get("clutter", []):
        if item["id"] in world.things:
            continue
        furn = world.furniture.get(item["on"])
        z = (furn.surface or furn.top) if furn is not None else 0.0
        world.things[item["id"]] = Thing(item["id"], item["kind"], float(item["at"][0]), float(item["at"][1]), z,
                                         float(item["size"]), tuple(item["color"]), on=item["on"],
                                         home=item.get("home", ""))
    world._build_geometry()                           # occluders, blockers, door states
    world._renderer = None                            # the eyes redraw the new house
    world.place.info["variation"] = variation
    world.log.append((world.tick, "", "house", world.place.name, json.dumps(variation, sort_keys=True)))
    return variation


def house_info(world) -> Dict[str, object]:
    """What house a world is (designed or an imported home) and today's variation, if any."""
    place = getattr(world, "place", None)
    if place is None:
        return {}
    return {"name": place.name, "source": place.info.get("source", {}),
            "variation": place.info.get("variation")}
