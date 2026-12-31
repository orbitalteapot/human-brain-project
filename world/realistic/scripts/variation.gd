# The house, varied: the day's variation of the house description, computed exactly as
# world/variation.py computes it (the same hash of seed, day and name; the same order; the
# same arithmetic), so the reference world and this one, given one seed, are one varied
# house. generate() makes the record, apply() the varied description the builder draws.
# Ranges: variation.json; what they mean: docs/houses.md.
extends RefCounted

const M32 := 0xFFFFFFFF
const LIGHT_DEFAULTS := {"sun_azimuth_deg": 0.0, "sun_elevation_scale": 1.0, "day_shift_h": 0.0, "turbidity": 4.0,
	"cloud": 0.0, "sun_kelvin": 5800.0, "lamp_kelvin": 2900.0, "intensity": 1.0}
const LIGHT_KEYS := ["sun_azimuth_deg", "sun_elevation_scale", "day_shift_h", "turbidity", "cloud", "sun_kelvin",
	"lamp_kelvin", "intensity"]
const GAP_KINDS := ["door", "arch", "opening", "gate"]


## variation.json: the ranges the day's variation is drawn from; {} when it cannot be read.
static func load_config(path: String = "res://variation.json") -> Dictionary:
	var parsed = JSON.parse_string(FileAccess.get_file_as_string(path))
	return parsed if typeof(parsed) == TYPE_DICTIONARY else {}


# ---------------------------------------------------------------------- the dice --
## a * b modulo 2^32, for a and b under 2^32, without a product past 2^48 (a GDScript int is
## a signed 64-bit one): the same products as world/variation.py's.
static func mul32(a: int, b: int) -> int:
	return ((a * (b & 0xFFFF)) + (((a * (b >> 16)) & 0xFFFF) << 16)) & M32


## FNV-1a (32 bits) of a text's UTF-8 bytes.
static func fnv(text: String) -> int:
	var h := 0x811C9DC5
	for byte in text.to_utf8_buffer():
		h = mul32(h ^ byte, 0x01000193)
	return h


## MurmurHash3's 32-bit finaliser: mixes a hash's bits so nearby keys give unrelated
## numbers.
static func fmix(h: int) -> int:
	h = h ^ (h >> 16)
	h = mul32(h, 0x85EBCA6B)
	h = h ^ (h >> 13)
	h = mul32(h, 0xC2B2AE35)
	h = h ^ (h >> 16)
	return h


## A value rounded to 0.0001, half up, as world/variation.py rounds (the two records must be
## equal to the last digit).
static func r4(value: float) -> float:
	return floor(value * 10000.0 + 0.5) / 10000.0


## The day's dice for a seed and a world day. The dice are a prefix ("seed|day|"); every
## number is named by a key, so the order things are asked in does not matter.
static func dice_for(seed_value: int, day: int) -> String:
	return "%d|%d|" % [seed_value, day]


## A number in [0, 1) named by ``key`` on the day's dice: the same in both worlds, whatever
## else was asked first.
static func u(dice: String, key: String) -> float:
	return float(fmix(fnv(dice + key))) / 4294967296.0


## A number in [lo, hi) named by ``key`` on the day's dice.
static func between(dice: String, key: String, lo: float, hi: float) -> float:
	return lo + (hi - lo) * u(dice, key)


## One of ``options``, chosen by ``key`` on the day's dice.
static func pick(dice: String, key: String, options: Array):
	return options[mini(int(u(dice, key) * options.size()), options.size() - 1)]


# ------------------------------------------------------------------- the geometry --
## The rectangle [x0, y0, x1, y1] that holds all of a piece's boxes.
static func _extent(boxes: Array) -> Array:
	var x0 = INF
	var y0 = INF
	var x1 = -INF
	var y1 = -INF
	for b in boxes:
		x0 = minf(x0, float(b[0]))
		y0 = minf(y0, float(b[1]))
		x1 = maxf(x1, float(b[2]))
		y1 = maxf(y1, float(b[3]))
	return [x0, y0, x1, y1]


## The zone a plan point is in, by the house description's rectangles ("" outside them all).
static func _zone_at(zones: Array, x: float, y: float) -> String:
	for z in zones:
		var r: Array = z["rect"]
		if float(r[0]) <= x and x <= float(r[2]) and float(r[1]) <= y and y <= float(r[3]):
			return str(z["name"])
	return ""


## Whether the zone of that name is indoors.
static func _indoor(zones: Array, name: String) -> bool:
	for z in zones:
		if str(z["name"]) == name:
			return bool(z.get("indoor", true))
	return false


## The distance from a point to a box's rectangle (0 inside).
static func _rect_distance(x: float, y: float, b: Array) -> float:
	var dx = maxf(maxf(float(b[0]) - x, 0.0), x - float(b[2]))
	var dy = maxf(maxf(float(b[1]) - y, 0.0), y - float(b[3]))
	return sqrt(dx * dx + dy * dy)


## Whether two rectangles overlap, or come within ``gap`` of each other.
static func _overlap(a: Array, b: Array, gap: float) -> bool:
	return float(a[0]) < float(b[2]) + gap and float(b[0]) - gap < float(a[2]) \
		and float(a[1]) < float(b[3]) + gap and float(b[1]) - gap < float(a[3])


## Whether the segment from ``p`` to ``q`` passes through a box's rectangle grown by
## ``grow`` on every side (slab clipping): whether a path between two waypoints is blocked.
static func _segment_hits(p: Array, q: Array, b: Array, grow: float) -> bool:
	var x0 = float(b[0]) - grow
	var y0 = float(b[1]) - grow
	var x1 = float(b[2]) + grow
	var y1 = float(b[3]) + grow
	var t0 = 0.0
	var t1 = 1.0
	for axis in [[float(p[0]), float(q[0]) - float(p[0]), x0, x1], [float(p[1]), float(q[1]) - float(p[1]), y0, y1]]:
		var start: float = axis[0]
		var delta: float = axis[1]
		var lo: float = axis[2]
		var hi: float = axis[3]
		if absf(delta) < 1e-12:
			if start < lo or start > hi:
				return false
			continue
		var ta = (lo - start) / delta
		var tb = (hi - start) / delta
		if ta > tb:
			var swap = ta
			ta = tb
			tb = swap
		t0 = maxf(t0, ta)
		t1 = minf(t1, tb)
		if t0 > t1:
			return false
	return true


## The point ``v`` along a line of the description: x along a horizontal line, y along a
## vertical one, the distance from its first end along any other.
static func _line_point(line: Dictionary, v: float) -> Array:
	var ax = float(line["a"][0])
	var ay = float(line["a"][1])
	var bx = float(line["b"][0])
	var by = float(line["b"][1])
	if ay == by:
		return [v, ay]
	if ax == bx:
		return [ax, v]
	var length = sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay))
	return [ax + (bx - ax) * v / length, ay + (by - ay) * v / length]


## The rectangle of every gap people walk through (door, arch, opening, gate) in the house's
## walls and fences.
static func doorways(house: Dictionary) -> Array:
	var out = []
	for line in house.get("lines", []):
		if not (str(line.get("kind", "wall")) in ["wall", "fence"]):
			continue
		for g in line.get("gaps", []):
			if not (str(g[2]) in GAP_KINDS):
				continue
			var p = _line_point(line, float(g[0]))
			var q = _line_point(line, float(g[1]))
			out.append([minf(p[0], q[0]), minf(p[1], q[1]), maxf(p[0], q[0]), maxf(p[1], q[1])])
	return out


## The floor kept clear in front of and behind a doorway: ``reach`` metres out on each side,
## 0.1 m past its ends.
static func _clearance_rect(gap: Array, along_x: bool, reach: float) -> Array:
	if along_x:
		return [gap[0] - 0.1, gap[1] - reach, gap[2] + 0.1, gap[3] + reach]
	return [gap[0] - reach, gap[1] - 0.1, gap[2] + reach, gap[3] + 0.1]


## The spots furniture must not be moved onto, nor away from when something stands on it:
## the research scenarios' spots in the designed house (variation.json's designed_spots),
## where bodies appear, and the spots the house names.
static func spots_of(house: Dictionary, config: Dictionary) -> Array:
	var out = []
	if str(house.get("name", "designed")) in ["designed", "small"]:
		for s in config.get("designed_spots", []):
			out.append(s.duplicate())
	for value in house.get("spawn", {}).values():
		out.append({"at": [float(value[0]), float(value[1])]})
	for value in house.get("spots", {}).values():
		if typeof(value) == TYPE_DICTIONARY and value.get("at", null) != null:
			var item = {"at": [float(value["at"][0]), float(value["at"][1])]}
			if str(value.get("on", "")) != "":
				item["on"] = str(value["on"])
			out.append(item)
	return out


# ------------------------------------------------------------------ the variation --
## The day's variation of a house: a record, seeded by seed and day, of the light (each
## setting moved from as drawn toward a drawn value by ``level``), lamps lit, doors open,
## curtains, materials and shades, furniture moved (and what was kept, and why), and
## clutter. Level 0 is the house as drawn. world/variation.py computes the same record from
## the same seed, key by key.
static func generate(house: Dictionary, seed_value: int, day: int, level: float, config: Dictionary) -> Dictionary:
	level = clampf(level, 0.0, 1.0)
	var dice = dice_for(seed_value, day)
	var out = {"house": str(house.get("name", "designed")), "seed": seed_value, "day": day, "level": r4(level),
		"version": int(config.get("version", 1))}
	var light_cfg: Dictionary = config.get("lighting", {})
	var lighting = {}
	for key in LIGHT_KEYS:
		var drawn: float = LIGHT_DEFAULTS[key]
		var range_: Array = light_cfg.get(key, [drawn, drawn])
		lighting[key] = r4(drawn + (between(dice, "light/" + key, float(range_[0]), float(range_[1])) - drawn) * level)
	out["lighting"] = lighting
	var lamp_on = float(light_cfg.get("lamp_on", 0.0))
	var lamps = {}
	for t in house.get("things", []):
		if float(t.get("light", 0.0)) > 0.0:
			lamps[str(t["id"])] = bool(t.get("lit", false)) or u(dice, "lamp/" + str(t["id"])) < lamp_on * level
	out["lamps"] = lamps
	var door_cfg: Dictionary = config.get("doors", {})
	var never: Array = []
	for d in door_cfg.get("never", []):
		never.append(str(d))
	var doors = {}
	var house_doors: Dictionary = house.get("doors", {})
	for door_id in house_doors:
		if str(door_id) in never:
			continue
		doors[str(door_id)] = bool(house_doors[door_id].get("open", false)) or \
			u(dice, "door/" + str(door_id)) < float(door_cfg.get("open", 0.0)) * level
	out["doors"] = doors
	var curtain_range: Array = config.get("curtains", {}).get("open", [1.0, 1.0])
	var curtains = {}
	for line in house.get("lines", []):
		for g in line.get("gaps", []):
			if str(g[2]) == "window":
				curtains[str(g[3])] = r4(1.0 + (between(dice, "curtain/" + str(g[3]), float(curtain_range[0]),
					float(curtain_range[1])) - 1.0) * level)
	out["curtains"] = curtains
	out["materials"] = _materials(house, config, dice, level)
	var mk: Array = _moves(house, config, dice, level)
	out["moves"] = mk[0]
	out["kept"] = mk[1]
	out["clutter"] = _clutter(house, config, dice, level, mk[0])
	return out


## A colour multiplier near 1 for each channel, up to ``amount`` either way.
static func _shade(dice: String, key: String, amount: float) -> Array:
	var out = []
	for c in 3:
		out.append(r4(1.0 + (u(dice, "%s/%d" % [key, c]) * 2.0 - 1.0) * amount))
	return out


## The day's materials: each indoor room's floor (swapped for one of its choices with a
## chance of ``swap``), the walls inside and out, the fabric and the wood, each with a
## shade; and a shade for every piece of furniture.
static func _materials(house: Dictionary, config: Dictionary, dice: String, level: float) -> Dictionary:
	var mat: Dictionary = config.get("materials", {})
	var swap = float(mat.get("swap", 0.0)) * level
	var tint = float(mat.get("tint", 0.0)) * level
	var floors_cfg: Dictionary = mat.get("floors", {})
	var floors = {}
	for zone in house.get("zones", []):
		var name = str(zone["name"])
		if not bool(zone.get("indoor", true)) or floors.has(name):
			continue
		var choices: Array = floors_cfg.get(name, floors_cfg.get("default", []))
		var role = str(zone.get("floor", "floor_wood"))
		if not choices.is_empty() and u(dice, "floor/" + name) < swap:
			role = str(pick(dice, "floorpick/" + name, choices))
		floors[name] = {"role": role, "shade": _shade(dice, "floorshade/" + name, tint)}
	var out = {"floors": floors}
	for pair in [["walls", "wall_plaster"], ["exterior", "wall_exterior"]]:
		var choices2: Array = mat.get(pair[0], [])
		var role2: String = pair[1]
		if not choices2.is_empty() and u(dice, pair[0]) < swap:
			role2 = str(pick(dice, pair[0] + "/pick", choices2))
		out[pair[0]] = {"role": role2, "shade": _shade(dice, pair[0] + "/shade", tint)}
	for pair in [["fabric", "fabric"], ["wood", "wood"]]:
		var choices3: Array = mat.get(pair[0], [])
		out[pair[0]] = str(pick(dice, pair[0] + "/pick", choices3)) if not choices3.is_empty() and u(dice, pair[0]) < swap else pair[1]
	var shades = {}
	for f in house.get("furniture", []):
		shades[str(f["id"])] = _shade(dice, "furnshade/" + str(f["id"]), tint)
	out["furniture"] = shades
	return out


## Moves the furniture a little: each piece not fixed and not in a corner (against walls on
## both axes; against one wall it moves only along it) tries up to ``tries`` random shifts
## of up to ``jitter_m`` and takes the first one ``_refuses`` lets through. [moves {id: [dx,
## dy]}, kept {id: why it stayed}].
static func _moves(house: Dictionary, config: Dictionary, dice: String, level: float) -> Array:
	var cfg: Dictionary = config.get("furniture", {})
	var jitter = float(cfg.get("jitter_m", 0.0)) * level
	var moves = {}
	var kept = {}
	if jitter < 0.005:
		return [moves, kept]
	var fixed: Array = []
	for v in cfg.get("fixed", []):
		fixed.append(str(v))
	var tries = int(cfg.get("tries", 8))
	var snap = float(cfg.get("wall_snap_m", 0.25))
	var reach = float(cfg.get("door_clearance_m", 0.9))
	var spot_gap = float(cfg.get("spot_clearance_m", 0.45))
	var path_gap = float(cfg.get("path_clearance_m", 0.3))
	var gap = float(cfg.get("furniture_gap_m", 0.05))
	var zones: Array = house.get("zones", [])
	var furniture: Array = house.get("furniture", [])
	var boxes_now = {}
	for f in furniture:
		var list = []
		for b in f["boxes"]:
			list.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])])
		boxes_now[str(f["id"])] = list
	var clear = []
	for g in doorways(house):
		clear.append(_clearance_rect(g, (g[2] - g[0]) >= (g[3] - g[1]), reach))
	var spots = spots_of(house, config)
	var waypoints: Dictionary = house.get("waypoints", {})
	var edges = []
	for e in house.get("edges", []):
		if waypoints.has(e[0]) and waypoints.has(e[1]):
			edges.append([waypoints[e[0]], waypoints[e[1]]])
	var floor_things = []
	for t in house.get("things", []):
		if str(t.get("on", "floor")) == "floor":
			floor_things.append(t)
	var walls = []
	for line in house.get("lines", []):
		if str(line.get("kind", "wall")) == "wall":
			walls.append(line)
	for f in furniture:
		var fid = str(f["id"])
		if fid in fixed or str(f["kind"]) in fixed:
			continue
		var ext = _extent(f["boxes"])
		var x0: float = ext[0]
		var y0: float = ext[1]
		var x1: float = ext[2]
		var y1: float = ext[3]
		var zone = _zone_at(zones, (x0 + x1) * 0.5, (y0 + y1) * 0.5)
		if zone == "" or not _indoor(zones, zone):
			continue
		var lock_x = false
		var lock_y = false
		for line in walls:
			var ax = float(line["a"][0])
			var ay = float(line["a"][1])
			var bx = float(line["b"][0])
			var by = float(line["b"][1])
			if ay == by and minf(ax, bx) < x1 and x0 < maxf(ax, bx):
				if absf(y0 - ay) < snap or absf(y1 - ay) < snap:
					lock_y = true
			elif ax == bx and minf(ay, by) < y1 and y0 < maxf(ay, by):
				if absf(x0 - ax) < snap or absf(x1 - ax) < snap:
					lock_x = true
		if lock_x and lock_y:
			kept[fid] = "in a corner"
			continue
		var original = []
		for b in f["boxes"]:
			original.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])])
		var why = ""
		for k in tries:
			var dx = 0.0 if lock_x else r4((u(dice, "move/%s/%d/x" % [fid, k]) * 2.0 - 1.0) * jitter)
			var dy = 0.0 if lock_y else r4((u(dice, "move/%s/%d/y" % [fid, k]) * 2.0 - 1.0) * jitter)
			var moved = []
			for b in original:
				moved.append([b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy, b[4]])
			why = _refuses(f, fid, original, moved, dx, dy, zone, zones, boxes_now, gap, clear, spots, spot_gap,
				edges, path_gap, floor_things)
			if why == "":
				moves[fid] = [dx, dy]
				boxes_now[fid] = moved
				break
		if why != "":
			kept[fid] = why
	return [moves, kept]


static func _min_distance(x: float, y: float, boxes: Array) -> float:
	var best = INF
	for b in boxes:
		best = minf(best, _rect_distance(x, y, b))
	return best


static func _any_overlap(boxes: Array, rect: Array, gap: float) -> bool:
	for b in boxes:
		if _overlap(b, rect, gap):
			return true
	return false


## Why a shift of a piece of furniture is refused, or "" when it is not: it would leave its
## room, come too near other furniture, block a doorway, a spot or a path that was clear,
## cover a thing on the floor, take away a spot that stands on it, or leave its own approach
## outside its room or against other furniture. What the piece already blocked as drawn is
## no reason.
static func _refuses(f: Dictionary, fid: String, original: Array, moved: Array, dx: float, dy: float, zone: String,
		zones: Array, boxes_now: Dictionary, gap: float, clear: Array, spots: Array, spot_gap: float, edges: Array,
		path_gap: float, floor_things: Array) -> String:
	for b in moved:
		for p in [[b[0] + 0.01, b[1] + 0.01], [b[2] - 0.01, b[1] + 0.01], [b[0] + 0.01, b[3] - 0.01], [b[2] - 0.01, b[3] - 0.01]]:
			if _zone_at(zones, p[0], p[1]) != zone:
				return "the room"
	for other in boxes_now:
		if other == fid:
			continue
		for ob in boxes_now[other]:
			for b in moved:
				if _overlap(b, ob, gap):
					return "furniture"
	for rect in clear:
		if _any_overlap(original, rect, 0.0):
			continue
		if _any_overlap(moved, rect, 0.0):
			return "a doorway"
	for spot in spots:
		var sx = float(spot["at"][0])
		var sy = float(spot["at"][1])
		var on = str(spot.get("on", ""))
		if on != "":
			if on == fid:
				var inside = false
				for b in moved:
					if b[0] + 0.1 <= sx and sx <= b[2] - 0.1 and b[1] + 0.1 <= sy and sy <= b[3] - 0.1:
						inside = true
				if not inside:
					return "a spot on it"
			continue
		if _min_distance(sx, sy, original) < spot_gap:
			continue
		if _min_distance(sx, sy, moved) < spot_gap:
			return "a spot"
	for e in edges:
		var hit_before = false
		for b in original:
			if _segment_hits(e[0], e[1], b, path_gap):
				hit_before = true
		if hit_before:
			continue
		for b in moved:
			if _segment_hits(e[0], e[1], b, path_gap):
				return "a path"
	for t in floor_things:
		var tx = float(t["at"][0])
		var ty = float(t["at"][1])
		var r = float(t.get("size", 0.1)) * 0.5 + 0.05
		if _min_distance(tx, ty, original) < r:
			continue
		if _min_distance(tx, ty, moved) < r:
			return "a thing on the floor"
	var approach = f.get("approach", null)
	if approach != null:
		var ax = float(approach[0]) + dx
		var ay = float(approach[1]) + dy
		if _zone_at(zones, ax, ay) != zone and _zone_at(zones, float(approach[0]), float(approach[1])) == zone:
			return "its approach"
		for other in boxes_now:
			if other != fid and _min_distance(ax, ay, boxes_now[other]) < 0.25:
				return "its approach"
	return ""


## The box of a piece that is its surface (the one at the surface's height, the largest if
## several): where clutter is put.
static func _surface_box(f: Dictionary) -> Array:
	var surface = f.get("surface", null)
	var best = null
	var best_a = -1
	var best_b = -1.0
	for b in f["boxes"]:
		var a = 1 if surface == null or float(b[4]) == float(surface) else 0
		var area = (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))
		if best == null or a > best_a or (a == best_a and area > best_b):
			best = b
			best_a = a
			best_b = area
	return [float(best[0]), float(best[1]), float(best[2]), float(best[3]), float(best[4])]


## The day's clutter: a number of small things (cups, books, ...) put on the surfaces
## variation.json names, each within the surface's margin (moved with its furniture) and
## apart from what stands there; a spot that cannot be found in ``tries`` leaves that one
## out.
static func _clutter(house: Dictionary, config: Dictionary, dice: String, level: float, moves: Dictionary) -> Array:
	var cfg: Dictionary = config.get("clutter", {})
	var kinds: Array = cfg.get("kinds", [])
	var range_: Array = cfg.get("count", [0, 0])
	var count = int(floor(between(dice, "clutter/count", float(range_[0]), float(range_[1])) * level + 0.5))
	if count <= 0 or kinds.is_empty():
		return []
	var names: Array = []
	for v in cfg.get("surfaces", []):
		names.append(str(v))
	var surfaces = []
	for f in house.get("furniture", []):
		if f.get("surface", null) != null and (str(f["id"]) in names or str(f["kind"]) in names):
			surfaces.append(f)
	if surfaces.is_empty():
		return []
	var margin = float(cfg.get("margin_m", 0.08))
	var spacing = float(cfg.get("spacing_m", 0.18))
	var tries = int(cfg.get("tries", 6))
	var taken = {}
	for t in house.get("things", []):
		var on = str(t.get("on", "floor"))
		var mv: Array = moves.get(on, [0.0, 0.0])
		if not taken.has(on):
			taken[on] = []
		taken[on].append([float(t["at"][0]) + mv[0], float(t["at"][1]) + mv[1]])
	var out = []
	for i in count:
		for k in tries:
			var f: Dictionary = pick(dice, "clutter/%d/%d/on" % [i, k], surfaces)
			var fid = str(f["id"])
			var mv2: Array = moves.get(fid, [0.0, 0.0])
			var b = _surface_box(f)
			var x0 = b[0] + mv2[0] + margin
			var y0 = b[1] + mv2[1] + margin
			var x1 = b[2] + mv2[0] - margin
			var y1 = b[3] + mv2[1] - margin
			if x1 <= x0 or y1 <= y0:
				continue
			var x = r4(between(dice, "clutter/%d/%d/x" % [i, k], x0, x1))
			var y = r4(between(dice, "clutter/%d/%d/y" % [i, k], y0, y1))
			var crowded = false
			for p in taken.get(fid, []):
				if (x - p[0]) * (x - p[0]) + (y - p[1]) * (y - p[1]) < spacing * spacing:
					crowded = true
			if crowded:
				continue
			var kind: Dictionary = pick(dice, "clutter/%d/kind" % i, kinds)
			var color: Array = pick(dice, "clutter/%d/color" % i, kind.get("colors", [[0.6, 0.6, 0.6]]))
			out.append({"id": "clutter_%d" % i, "kind": str(kind["kind"]), "on": fid, "at": [x, y],
				"size": float(kind.get("size", 0.1)), "color": [float(color[0]), float(color[1]), float(color[2])],
				"home": fid, "clutter": true})
			if not taken.has(fid):
				taken[fid] = []
			taken[fid].append([x, y])
			break
	return out


# ------------------------------------------------------------------- applying it --
## A colour times a shade, channel by channel, kept within 0..1.
static func _times(color: Array, shade: Array) -> Array:
	var out = []
	for c in 3:
		out.append(r4(clampf(float(color[c]) * float(shade[c]), 0.0, 1.0)))
	return out


## The furniture (or floor) a thing ultimately stands on, down through the containers it is
## in, at most 8 deep.
static func _support(by_id: Dictionary, t: Dictionary) -> String:
	var on = str(t.get("on", "floor"))
	var seen = 0
	while by_id.has(on) and seen < 8:
		on = str(by_id[on].get("on", "floor"))
		seen += 1
	return on


## The varied description (a copy): furniture moved with what stands on it, doors, lamps,
## curtains, the day's materials and colours, the clutter, and the record.
static func apply(house: Dictionary, variation: Dictionary) -> Dictionary:
	var data: Dictionary = house.duplicate(true)
	if variation.is_empty():
		return data
	var moves: Dictionary = variation.get("moves", {})
	for f in data.get("furniture", []):
		var mv: Array = moves.get(str(f["id"]), [0.0, 0.0])
		var dx = float(mv[0])
		var dy = float(mv[1])
		if dx != 0.0 or dy != 0.0:
			var boxes = []
			for b in f["boxes"]:
				boxes.append([r4(float(b[0]) + dx), r4(float(b[1]) + dy), r4(float(b[2]) + dx), r4(float(b[3]) + dy), b[4]])
			f["boxes"] = boxes
			for key in ["seat", "bed", "approach"]:
				if f.get(key, null) != null:
					var spot: Array = f[key].duplicate()
					spot[0] = r4(float(spot[0]) + dx)
					spot[1] = r4(float(spot[1]) + dy)
					f[key] = spot
			if f.has("seats"):
				var seats = []
				for s in f["seats"]:
					var s2: Array = s.duplicate()
					s2[0] = r4(float(s2[0]) + dx)
					s2[1] = r4(float(s2[1]) + dy)
					seats.append(s2)
				f["seats"] = seats
	var things: Array = data.get("things", [])
	var by_id = {}
	for t in things:
		by_id[str(t["id"])] = t
	var lamps: Dictionary = variation.get("lamps", {})
	for t in things:
		var mv3: Array = moves.get(_support(by_id, t), [0.0, 0.0])
		if float(mv3[0]) != 0.0 or float(mv3[1]) != 0.0:
			t["at"] = [r4(float(t["at"][0]) + float(mv3[0])), r4(float(t["at"][1]) + float(mv3[1]))]
		if lamps.has(str(t["id"])):
			t["lit"] = bool(lamps[str(t["id"])])
	var doors: Dictionary = data.get("doors", {})
	var vdoors: Dictionary = variation.get("doors", {})
	for door_id in vdoors:
		if doors.has(door_id):
			doors[door_id]["open"] = bool(vdoors[door_id])
	var materials: Dictionary = variation.get("materials", {})
	var floors: Dictionary = materials.get("floors", {})
	for zone in data.get("zones", []):
		var chosen = floors.get(str(zone["name"]), null)
		if chosen != null:
			zone["floor"] = chosen["role"]
			zone["floor_shade"] = chosen["shade"].duplicate()
			if zone.get("floor_color", null) != null:
				zone["floor_color"] = _times(zone["floor_color"], chosen["shade"])
	var shades: Dictionary = materials.get("furniture", {})
	for f in data.get("furniture", []):
		if shades.has(str(f["id"])) and f.get("color", null) != null:
			f["color"] = _times(f["color"], shades[str(f["id"])])
	for item in variation.get("clutter", []):
		things.append(item.duplicate(true))
	data["things"] = things
	data["curtains"] = variation.get("curtains", {}).duplicate()
	data["lighting"] = variation.get("lighting", {}).duplicate()
	data["variation"] = variation
	return data


# ------------------------------------------------------------- light and colour --
## A black body's colour (Tanner Helland's fit), as a light's tint.
static func kelvin_rgb(kelvin: float) -> Color:
	var t = clampf(kelvin, 1000.0, 40000.0) / 100.0
	var r = 1.0
	var g = 1.0
	var b = 1.0
	if t <= 66.0:
		g = clampf((99.4708025861 * log(t) - 161.1195681661) / 255.0, 0.0, 1.0)
		b = 0.0 if t <= 19.0 else clampf((138.5177312231 * log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0)
	else:
		r = clampf(329.698727446 * pow(t - 60.0, -0.1332047592) / 255.0, 0.0, 1.0)
		g = clampf(288.1221695283 * pow(t - 60.0, -0.0755148492) / 255.0, 0.0, 1.0)
	return Color(r, g, b)


## ``base`` moved from the drawn colour temperature to ``kelvin`` (equal at the drawn one).
static func retint(base: Color, kelvin: float, drawn_kelvin: float) -> Color:
	var now = kelvin_rgb(kelvin)
	var was = kelvin_rgb(drawn_kelvin)
	var c = Color(base.r * now.r / maxf(was.r, 0.01), base.g * now.g / maxf(was.g, 0.01), base.b * now.b / maxf(was.b, 0.01))
	var top = maxf(c.r, maxf(c.g, c.b))
	return c if top <= 1.0 else Color(c.r / top, c.g / top, c.b / top)
