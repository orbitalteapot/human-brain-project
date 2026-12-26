# The place as data: reads data/house.json (or an imported home's house.json, or a varied
# description: scripts/house.gd) and derives the pieces everything else uses (wall pieces,
# doors, windows, fences, zones, furniture, things, the waypoint graph).
extends RefCounted

const C = preload("res://scripts/consts.gd")

var data: Dictionary = {}
var wall_height = 2.6
var wall_thickness = 0.15
var fence_height = 1.1
var door_height = 2.1
var window_sill = 0.9
var window_top = 2.1

# Each piece: {id, kind (wall|fence|window|door|arch|gate), style, a: Vector2, b: Vector2}
var pieces: Array = []
var doors: Dictionary = {}        # id -> {id, a, b, rooms, hinge, opens_to, open, locked, color}
var windows: Dictionary = {}      # id -> piece
var mirrors: Dictionary = {}      # id -> {id, a, b, z0, z1, front: Vector2, covered}
var zones: Array = []             # [{name, rect: Rect2-like [x0,y0,x1,y1], indoor, daylight, floor, walls}]
var furniture: Dictionary = {}    # id -> dict (+ center, top, size)
var lights: Dictionary = {}       # id -> {id, kind, room, at: Vector2, z, switch: Vector2, light, lit, color}
var ways: Array = []              # doorways (door, arch, opening): [a, b], for lamps' switches
var furniture_order: Array = []
var things: Array = []            # specs in file order
var waypoints: Dictionary = {}    # name -> Vector2
var edges: Array = []
var zone_waypoints: Dictionary = {}
var spawn: Dictionary = {}
var gate = Vector2(6, -8)
var away = Vector2(6, -9)
var bounds = [-3.0, -8.0, 15.0, 8.0]
var name = "designed"             # the designed house, or an imported home's name
var dir = "res://data"            # where its files are (an imported home's meshes)
var spots: Dictionary = {}        # the research spots it names (docs/houses.md)
var curtains: Dictionary = {}     # window id -> share left open (the day's variation)
var lighting: Dictionary = {}     # the day's light (the day's variation; empty: as drawn)


## Reads a house description from a file (``load_data``); false, with the error said, when
## it cannot be read.
func load_file(path: String = "res://data/house.json") -> bool:
	var text = FileAccess.get_file_as_string(path)
	if text == "":
		push_error("cannot read " + path)
		return false
	var parsed = JSON.parse_string(text)
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("house.json is not a JSON object")
		return false
	return load_data(parsed, path.get_base_dir())


## Takes a house description apart into what the world, the builder and the people use: the
## measures (wall height, door height, sills), the wall pieces, doors and windows
## (``_build_lines``), mirrors, zones, furniture with its extent, top and size worked out,
## things, each room's lamp (``_lights``), and the waypoint graph with the waypoints of each
## zone (the file's own list, else those inside the zone). A room named by the household's
## routines but called something else here (``room_aliases``) gets the waypoints of the room
## it means.
func load_data(parsed: Dictionary, base_dir: String = "res://data") -> bool:
	data = parsed
	dir = base_dir
	name = str(data.get("name", "designed"))
	spots = data.get("spots", {})
	curtains = data.get("curtains", {})
	lighting = data.get("lighting", {})
	wall_height = float(data.get("wall_height", 2.6))
	wall_thickness = float(data.get("wall_thickness", 0.15))
	fence_height = float(data.get("fence_height", 1.1))
	door_height = float(data.get("door_height", 2.1))
	window_sill = float(data.get("window_sill", 0.9))
	window_top = float(data.get("window_top", 2.1))
	bounds = data.get("bounds", bounds)
	_build_lines()
	for m in data.get("mirrors", []):
		mirrors[m["id"]] = {"id": m["id"], "a": C.v2(m["a"]), "b": C.v2(m["b"]), "z0": float(m.get("z0", 0.2)),
			"z1": float(m.get("z1", 2.0)), "front": C.v2(m.get("front", [0.0, -1.0])),
			"covered": bool(m.get("covered", false))}
	for z in data.get("zones", []):
		zones.append(z)
	for f in data.get("furniture", []):
		var furn: Dictionary = f.duplicate(true)
		var x0 = INF
		var y0 = INF
		var x1 = -INF
		var y1 = -INF
		var top = 0.0
		for b in furn["boxes"]:
			x0 = minf(x0, float(b[0]))
			y0 = minf(y0, float(b[1]))
			x1 = maxf(x1, float(b[2]))
			y1 = maxf(y1, float(b[3]))
			top = maxf(top, float(b[4]))
		furn["center"] = Vector2((x0 + x1) * 0.5, (y0 + y1) * 0.5)
		furn["extent"] = [x0, y0, x1, y1]
		furn["top"] = top
		furn["size"] = maxf(maxf(x1 - x0, y1 - y0), top)
		# A fridge's door opens (a home imported before it said so opens all the same).
		furn["opens"] = bool(furn.get("opens", str(furn["kind"]) == "fridge"))
		furn["open"] = bool(furn.get("open", false))
		furniture[furn["id"]] = furn
		furniture_order.append(furn["id"])
	things = data.get("things", []).duplicate(true)
	_lights()
	for name in data.get("waypoints", {}):
		waypoints[name] = C.v2(data["waypoints"][name])
	edges = data.get("edges", [])
	spawn = data.get("spawn", {})
	gate = C.v2(data.get("gate", [6.0, -8.0]))
	away = C.v2(data.get("away", [6.0, -9.0]))
	var explicit = data.get("zone_waypoints", null)
	for zone in zones:
		if typeof(explicit) == TYPE_DICTIONARY and explicit.has(zone["name"]):
			zone_waypoints[zone["name"]] = explicit[zone["name"]]
			continue
		var names: Array = zone_waypoints.get(zone["name"], [])
		for wp in waypoints:
			if wp in ["gate", "away", "front_door"] or names.has(wp):
				continue
			if _rect_has(zone["rect"], waypoints[wp]):
				names.append(wp)
		zone_waypoints[zone["name"]] = names
	# Rooms the household's routines name that this house calls something else.
	var aliases: Dictionary = data.get("room_aliases", {})
	for alias in aliases:
		if not zone_waypoints.has(alias) and zone_waypoints.has(aliases[alias]):
			zone_waypoints[alias] = zone_waypoints[aliases[alias]]
	return true


const LAMP_DROP := 0.3            # a room's lamp hangs this far below the ceiling


## Each room's own lamp: the house's, then a ceiling lamp for each indoor room it gives none
## (an imported home): over the middle of the room's largest rectangle, its switch 0.25 m past
## the first doorway on the first side in the room, 0.12 m off the wall; under the lamp if the
## room has no doorway. world/place.py's room_lights, the same lamps.
func _lights() -> void:
	var lit_rooms := {}
	for spec in data.get("lights", []):
		var at := C.v2(spec["at"])
		lights[str(spec["id"])] = {"id": str(spec["id"]), "kind": str(spec.get("kind", "ceiling lamp")),
			"room": str(spec["room"]), "at": at, "z": float(spec.get("z", 2.3)),
			"switch": C.v2(spec.get("switch", spec["at"])), "light": float(spec.get("light", 0.8)),
			"lit": bool(spec.get("lit", false)), "color": C.color_of(spec.get("color", [0.95, 0.92, 0.85]))}
		lit_rooms[str(spec["room"])] = true
	var order := []
	var biggest := {}
	for zone in zones:
		var room := str(zone["name"])
		if not bool(zone.get("indoor", false)) or lit_rooms.has(room):
			continue
		var r: Array = zone["rect"]
		if not biggest.has(room):
			order.append(room)
			biggest[room] = r
		else:
			var b: Array = biggest[room]
			if (float(r[2]) - float(r[0])) * (float(r[3]) - float(r[1])) > (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])):
				biggest[room] = r
	for room in order:
		var r: Array = biggest[room]
		var at := Vector2(snappedf(0.5 * (float(r[0]) + float(r[2])), 0.0001), snappedf(0.5 * (float(r[1]) + float(r[3])), 0.0001))
		var switch := at
		for way in ways:
			var p: Vector2 = way[0]
			var q: Vector2 = way[1]
			var length := p.distance_to(q)
			if length < 1e-9:
				continue
			var u: Vector2 = (q - p) / length
			var m: Vector2 = (p + q) * 0.5
			var found = null
			for n in [Vector2(-u.y, u.x), Vector2(u.y, -u.x)]:
				if zone_at(m + 0.3 * n) != room:
					continue
				for end in [[q, 1.0], [p, -1.0]]:
					var e: Vector2 = end[0]
					var sp: Vector2 = e + float(end[1]) * 0.25 * u + 0.12 * n
					sp = Vector2(snappedf(sp.x, 0.0001), snappedf(sp.y, 0.0001))
					if zone_at(sp) == room:
						found = sp
						break
				if found != null:
					break
			if found != null:
				switch = found
				break
		var id: String = room.replace(" ", "_") + "_light"
		lights[id] = {"id": id, "kind": "ceiling lamp", "room": room, "at": at,
			"z": snappedf(wall_height - LAMP_DROP, 0.0001), "switch": switch, "light": 0.8, "lit": false,
			"color": Color(0.95, 0.92, 0.85)}


## The room's own lamp, if it has one ({} if not).
func light_of(room: String) -> Dictionary:
	for id in lights:
		if str(lights[id]["room"]) == room:
			return lights[id]
	return {}


## The middle of the indoor rooms (what "outside" a wall is measured from).
func centre() -> Vector2:
	var lo = Vector2(INF, INF)
	var hi = Vector2(-INF, -INF)
	for zone in zones:
		if bool(zone.get("indoor", false)):
			lo = Vector2(minf(lo.x, float(zone["rect"][0])), minf(lo.y, float(zone["rect"][1])))
			hi = Vector2(maxf(hi.x, float(zone["rect"][2])), maxf(hi.y, float(zone["rect"][3])))
	return (lo + hi) * 0.5 if lo.x < INF else Vector2(6, 4)


func _rect_has(rect, p: Vector2) -> bool:
	return p.x >= float(rect[0]) and p.x <= float(rect[2]) and p.y >= float(rect[1]) and p.y <= float(rect[3])


## Cuts each line of the description (a wall, a fence) into pieces at its gaps: wall pieces
## between the gaps, and a piece for each gap (door, window, arch, opening, gate). Doors are
## kept with their hinge, rooms, colour and state; windows by id; every walkable gap's ends
## go into ``ways``, for the lamps' switches.
func _build_lines() -> void:
	var door_info: Dictionary = data.get("doors", {})
	for line in data.get("lines", []):
		var a = C.v2(line["a"])
		var b = C.v2(line["b"])
		var horizontal = is_equal_approx(a.y, b.y)
		var vertical = is_equal_approx(a.x, b.x) and not horizontal
		var lo = a.x if horizontal else (a.y if vertical else 0.0)
		var hi = b.x if horizontal else (b.y if vertical else a.distance_to(b))
		var gaps: Array = line.get("gaps", []).duplicate()
		gaps.sort_custom(func(g1, g2): return float(g1[0]) < float(g2[0]))
		var cursor = lo
		var piece = 0
		var kind: String = line.get("kind", "wall")
		var style: String = line.get("style", "exterior")
		for g in gaps:
			var start = float(g[0])
			var end = float(g[1])
			if start > cursor:
				pieces.append({"id": "%s%d" % [line["prefix"], piece], "kind": kind, "style": style,
					"a": _point(a, horizontal, cursor, b), "b": _point(a, horizontal, start, b)})
				piece += 1
			var gap_kind: String = g[2]
			var gap_id: String = g[3]
			var gp = {"id": gap_id, "kind": gap_kind, "style": style, "a": _point(a, horizontal, start, b),
				"b": _point(a, horizontal, end, b), "host": kind}
			pieces.append(gp)
			if gap_kind in ["door", "arch", "opening"]:
				ways.append([gp["a"], gp["b"]])
			if gap_kind == "door":
				var info: Dictionary = door_info.get(gap_id, {})
				doors[gap_id] = {"id": gap_id, "a": gp["a"], "b": gp["b"], "rooms": info.get("rooms", ["", ""]),
					"hinge": info.get("hinge", "start"), "opens_to": C.v2(info.get("opens_to", [0.0, 0.0])),
					"open": bool(info.get("open", false)), "locked": bool(info.get("locked", false)),
					"color": C.color_of(info.get("color", [0.55, 0.36, 0.2])), "style": style}
			elif gap_kind == "window":
				windows[gap_id] = gp
			cursor = end
		if hi > cursor:
			pieces.append({"id": "%s%d" % [line["prefix"], piece], "kind": kind, "style": style,
				"a": _point(a, horizontal, cursor, b), "b": _point(a, horizontal, hi, b)})


## Along a horizontal line v is x, a vertical one y; along any other (an imported
## home's), the distance from a.
func _point(a: Vector2, horizontal: bool, v: float, b = null) -> Vector2:
	if b != null and not horizontal and not is_equal_approx(a.x, b.x):
		return a + (b - a).normalized() * v
	return Vector2(v, a.y) if horizontal else Vector2(a.x, v)


## The name of the zone a plan point is in (the first whose rectangle holds it), or "away"
## outside them all.
func zone_at(p: Vector2) -> String:
	for zone in zones:
		if _rect_has(zone["rect"], p):
			return zone["name"]
	return "away"


## A zone by name, or {}.
func zone(name: String) -> Dictionary:
	for z in zones:
		if z["name"] == name:
			return z
	return {}


## Whether a plan point is in an indoor zone.
func is_indoor(p: Vector2) -> bool:
	var z = zone(zone_at(p))
	return bool(z.get("indoor", false))


## Dijkstra over the waypoint graph; returns the names from start to goal.
##
## A goal that cannot be reached gives [goal] alone, so a walker heads straight for it.
func shortest(start: String, goal: String) -> Array:
	if start == goal:
		return [start]
	var dist = {start: 0.0}
	var prev = {}
	var open = [start]
	var adjacency = {}
	for e in edges:
		adjacency.get_or_add(e[0], []).append(e[1])
		adjacency.get_or_add(e[1], []).append(e[0])
	while not open.is_empty():
		var best = 0
		for i in range(1, open.size()):
			if dist[open[i]] < dist[open[best]]:
				best = i
		var node: String = open[best]
		open.remove_at(best)
		if node == goal:
			break
		for nxt in adjacency.get(node, []):
			var d: float = dist[node] + (waypoints[node] as Vector2).distance_to(waypoints[nxt])
			if not dist.has(nxt) or d < dist[nxt]:
				dist[nxt] = d
				prev[nxt] = node
				if not open.has(nxt):
					open.append(nxt)
	if not dist.has(goal):
		return [goal]
	var path = [goal]
	while path[0] != start:
		path.push_front(prev[path[0]])
	return path
