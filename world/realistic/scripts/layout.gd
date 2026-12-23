# The place as data: reads data/house.json and derives the pieces everything else uses
# (wall pieces, doors, windows, fences, zones, furniture, things, the waypoint graph).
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
var furniture_order: Array = []
var things: Array = []            # specs in file order
var waypoints: Dictionary = {}    # name -> Vector2
var edges: Array = []
var zone_waypoints: Dictionary = {}
var spawn: Dictionary = {}
var gate = Vector2(6, -8)
var away = Vector2(6, -9)
var bounds = [-3.0, -8.0, 15.0, 8.0]


func load_file(path: String = "res://data/house.json") -> bool:
	var text = FileAccess.get_file_as_string(path)
	if text == "":
		push_error("cannot read " + path)
		return false
	var parsed = JSON.parse_string(text)
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("house.json is not a JSON object")
		return false
	data = parsed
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
		furniture[furn["id"]] = furn
		furniture_order.append(furn["id"])
	things = data.get("things", []).duplicate(true)
	for name in data.get("waypoints", {}):
		waypoints[name] = C.v2(data["waypoints"][name])
	edges = data.get("edges", [])
	spawn = data.get("spawn", {})
	gate = C.v2(data.get("gate", [6.0, -8.0]))
	away = C.v2(data.get("away", [6.0, -9.0]))
	for zone in zones:
		var names: Array = []
		for name in waypoints:
			if name in ["gate", "away", "front_door"]:
				continue
			if _rect_has(zone["rect"], waypoints[name]):
				names.append(name)
		zone_waypoints[zone["name"]] = names
	return true


func _rect_has(rect, p: Vector2) -> bool:
	return p.x >= float(rect[0]) and p.x <= float(rect[2]) and p.y >= float(rect[1]) and p.y <= float(rect[3])


func _build_lines() -> void:
	var door_info: Dictionary = data.get("doors", {})
	for line in data.get("lines", []):
		var a = C.v2(line["a"])
		var b = C.v2(line["b"])
		var horizontal = is_equal_approx(a.y, b.y)
		var lo = a.x if horizontal else a.y
		var hi = b.x if horizontal else b.y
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
					"a": _point(a, horizontal, cursor), "b": _point(a, horizontal, start)})
				piece += 1
			var gap_kind: String = g[2]
			var gap_id: String = g[3]
			var gp = {"id": gap_id, "kind": gap_kind, "style": style, "a": _point(a, horizontal, start),
				"b": _point(a, horizontal, end), "host": kind}
			pieces.append(gp)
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
				"a": _point(a, horizontal, cursor), "b": _point(a, horizontal, hi)})


func _point(a: Vector2, horizontal: bool, v: float) -> Vector2:
	return Vector2(v, a.y) if horizontal else Vector2(a.x, v)


func zone_at(p: Vector2) -> String:
	for zone in zones:
		if _rect_has(zone["rect"], p):
			return zone["name"]
	return "away"


func zone(name: String) -> Dictionary:
	for z in zones:
		if z["name"] == name:
			return z
	return {}


func is_indoor(p: Vector2) -> bool:
	var z = zone(zone_at(p))
	return bool(z.get("indoor", false))


func shortest(start: String, goal: String) -> Array:
	# Dijkstra over the waypoint graph; returns the names from start to goal.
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
