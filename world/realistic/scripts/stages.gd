# Where the research scenarios stand bodies and put things, in any house: the reference
# world's world/stages.py in GDScript.
#
# The scenarios (scenarios.gd) were staged in the designed house, by its coordinates.
# stage(world, name) gives a scenario's positions for the house it is played in:
#
# * the designed house, varied or not: exactly the coordinates the scenarios were written
#   with (the variation keeps them clear: designed_spots in variation.json), so its results
#   are as they were;
# * any other house (an imported home, varied or not): the same staging, laid out around what
#   the house has: the free floor of the room it calls the living room for the ball, the
#   basket and the box; the tin where the house keeps it; the mirror and the room before it; a
#   window of the living room onto the garden. Each spot is the nearest free floor of its room,
#   with the lines of sight the scenario needs (the being sees what happens; the one who leaves
#   cannot see it from where they go, even with every door open);
# * a house without what a scenario needs says so: {"error": "this house has no mirror"},
#   which the admin "scenario" reports as the reference world's does.
#
# It is computed with this world's own geometry (free floor by shape queries, sight by rays
# against the real walls and furniture), so a home's staging may differ from the reference
# world's by a cell or two; tests/test_houses.py plays the scenarios in the sample homes.
# Positions are [x, y] or [x, y, heading]; names are the house's own ids and waypoints.
extends RefCounted

const C = preload("res://scripts/consts.gd")

# The false-belief layout around its centre, in the designed house's frame (its centre (2.4, 1.2)).
const FALSE_BELIEF := {"basket": [0.0, 0.6], "box": [0.0, -0.6], "being": [2.2, 0.1], "Marit": [-1.2, -0.3],
	"Tobias": [1.0, 1.2]}
const BODY := 0.3                  # clearance for a body's spot (m)
const GAP := 0.55                  # how far apart two spots of one stage are
const STEP := 0.2                  # the floor's grid


## The designed house's staging, as the scenarios were written.
static func designed(name: String) -> Dictionary:
	match name:
		"false_belief", "true_belief":
			return {"basket": [2.4, 1.8], "box": [2.4, 0.6], "being": [4.6, 1.3, PI], "Marit": [1.2, 0.9, 0.0],
				"Tobias": [3.4, 2.4, PI], "away": "kitchen", "away_faces": "counter"}
		"unexpected_contents":
			return {"being": [8.6, 2.0, atan2(1.25, 0.9)], "Marit": [10.4, 2.3, atan2(0.95, -0.9)],
				"Ingrid_from": [6.0, 2.0, 0.0], "Ingrid_to": [9.0, 1.6]}
		"second_order":
			return {"basket": [2.0, 2.2], "box": [2.2, 3.0], "box_on": "sofa", "being": [4.6, 1.2, PI + 0.4],
				"Marit": [3.4, 1.6, PI], "Tobias": [2.0, 1.0, PI / 2.0], "window": [2.5, -1.2], "watch": [2.5, 2.0],
				"tobias_faces": [2.2, 3.6], "door": "front_door"}
		"mirror_mark":
			return {"hall": [6.0, 6.8, -PI / 2.0]}       # 1.2 m from the glass, its back to it
		"lookalike":
			return {"Lumen": [6.55, 7.45, -PI / 2.0], "being": [5.8, 6.6, PI / 2.0]}
	return {}


## The positions scenario name uses in world's house; {"error": why} if the house lacks
## what it needs.
static func stage(world, name: String) -> Dictionary:
	if str(world.layout.name) in ["designed", "small"]:     # the small one is its first rooms
		return designed(name)
	var grid := Floor.new(world)
	match name:
		"false_belief", "true_belief":
			return _false_belief(world, grid)
		"unexpected_contents":
			return _unexpected_contents(world, grid)
		"second_order":
			return _second_order(world, grid)
		"mirror_mark":
			return _mirror_mark(world, grid)
		"lookalike":
			return _lookalike(world, grid)
	return {}


## A position ([x, y], [x, y, heading] or a Vector2) as a Vector2.
static func xy(p) -> Vector2:
	return p if p is Vector2 else Vector2(float(p[0]), float(p[1]))


## The free floor of a house, room by room: where a body can stand (a 0.2 m grid).
##
## It is laid out once per staging, with this world's physics (shape queries for room, rays
## for sight), so it must be made where the world's physics space can be queried.
class Floor:
	var world
	var cells: Dictionary = {}     # room -> [Vector2]
	var _space
	var _shape := CapsuleShape3D.new()
	var _ray := PhysicsRayQueryParameters3D.new()

	static func _xy(p) -> Vector2:
		return p if p is Vector2 else Vector2(float(p[0]), float(p[1]))

	## Lays the grid out over every zone (a 0.2 m grid, kept BODY from the zone's edges) and
	## keeps each cell with room for a body.
	func _init(w) -> void:
		world = w
		_space = world.get_world_3d().direct_space_state
		_shape.radius = BODY
		_shape.height = 1.5
		for zone in world.layout.zones:
			var r: Array = zone["rect"]
			var found: Array = cells.get_or_add(str(zone["name"]), [])
			var x := float(r[0]) + BODY
			while x <= float(r[2]) - BODY + 1e-9:
				var y := float(r[1]) + BODY
				while y <= float(r[3]) - BODY + 1e-9:
					var p := Vector2(snappedf(x, 0.001), snappedf(y, 0.001))
					if world.layout.zone_at(p) == str(zone["name"]) and room_for(p):
						found.append(p)
					y += STEP
				x += STEP

	## Room for a body: no wall, window, closed door or furniture within BODY (people and
	## things do not count; they move).
	##
	## A capsule of BODY radius and 1.5 m, its foot 5 cm above the floor, is tested against
	## walls, glass and furniture.
	func room_for(p: Vector2) -> bool:
		var q := PhysicsShapeQueryParameters3D.new()
		q.shape = _shape
		q.transform = Transform3D(Basis.IDENTITY, C.p2g(p.x, p.y, 0.05 + 0.75))
		q.collision_mask = C.L_WORLD | C.L_GLASS
		return _space.intersect_shape(q, 1).is_empty()

	## The free cell of room nearest point (within within m), apart from taken; or null.
	func near(room: String, point: Vector2, taken: Array = [], within: float = 1.0):
		var best = null
		var best_d := INF
		for c in cells.get(room, []):
			var d: float = c.distance_to(point)
			if d > within or d >= best_d:
				continue
			var apart := true
			for t in taken:
				if c.distance_to(_xy(t)) < GAP:
					apart = false
					break
			if apart:
				best = c
				best_d = d
		return best

	## The free cells of room between low and high m from target, nearest the middle of that
	## first.
	func ring(room: String, target: Vector2, low: float, high: float) -> Array:
		var keyed := []
		var i := 0
		for c in cells.get(room, []):
			var d: float = c.distance_to(target)
			if d >= low and d <= high:
				keyed.append([absf(d - (low + high) / 2.0), i, c])
			i += 1
		keyed.sort()
		var out := []
		for k in keyed:
			out.append(k[2])
		return out

	## Whether an eye at a sees b (walls, closed doors, furniture between). doors_open: as if
	## every door stood open (people open them as they go).
	func sees(a: Vector2, b: Vector2, za: float = 1.4, zb: float = 0.3, doors_open: bool = false) -> bool:
		var exclude: Array[RID] = []
		if doors_open:
			for did in world.doors:
				exclude.append_array(world._rids_of("door", str(did)))
		_ray.from = C.p2g(a.x, a.y, za)
		_ray.to = C.p2g(b.x, b.y, zb)
		_ray.collision_mask = C.L_WORLD
		_ray.exclude = exclude
		return _space.intersect_ray(_ray).is_empty()

	## The free cell of room nearest from_point from which none of targets ([point, height])
	## can be seen, even with every door open; or null.
	func hidden(room: String, from_point: Vector2, targets: Array):
		var keyed := []
		var i := 0
		for c in cells.get(room, []):
			keyed.append([c.distance_to(from_point), i, c])
			i += 1
		keyed.sort()
		for k in keyed:
			var seen_one := false
			for t in targets:
				if sees(k[2], _xy(t[0]), 1.6, float(t[1]), true):
					seen_one = true
					break
			if not seen_one:
				return k[2]
		return null


## The room this house calls name (its own, or the one its aliases give).
static func _room_called(world, name: String):
	var layout = world.layout
	if not layout.zone(name).is_empty():
		return name
	for wp in layout.zone_waypoints.get(name, []):
		if layout.waypoints.has(wp):
			return layout.zone_at(layout.waypoints[wp])
	return null


## The middle of a room's largest rectangle.
static func _centre(world, room: String) -> Vector2:
	var best = null
	for z in world.layout.zones:
		if str(z["name"]) != room:
			continue
		var r: Array = z["rect"]
		var area := (float(r[2]) - float(r[0])) * (float(r[3]) - float(r[1]))
		if best == null or area > best[0]:
			best = [area, Vector2((float(r[0]) + float(r[2])) / 2.0, (float(r[1]) + float(r[3])) / 2.0)]
	return best[1]


## The heading from ``a`` toward ``b``.
static func _facing(a: Vector2, b: Vector2) -> float:
	return atan2(b.y - a.y, b.x - a.x)


## [room, its first waypoint] for every other room inside, nearest first.
static func _other_rooms(world, room: String) -> Array:
	var layout = world.layout
	var centre := _centre(world, room)
	var keyed := []
	var listed := {}
	for z in layout.zones:
		var nm := str(z["name"])
		if nm == room or not bool(z.get("indoor", true)) or listed.has(nm):
			continue
		var first = null
		for wp in layout.zone_waypoints.get(nm, []):
			if layout.waypoints.has(wp) and layout.zone_at(layout.waypoints[wp]) == nm:
				first = str(wp)
				break
		if first != null:
			listed[nm] = true
			keyed.append([centre.distance_to(layout.waypoints[first]), keyed.size(), nm, first])
	keyed.sort()
	var out := []
	for k in keyed:
		out.append([k[2], k[3]])
	return out


## A position with its heading: [x, y, heading].
static func _with_heading(p: Vector2, heading: float) -> Array:
	return [p.x, p.y, heading]


# ------------------------------------------------------------------ the scenarios --
## The ball, the basket and the box on the living room's free floor, the being watching from
## a little way off; Tobias goes to another room, from which he cannot see the box.
##
## It tries the layout (FALSE_BELIEF, turned in quarter turns and mirrored) around the 120
## free cells nearest the room's middle until the being can see the basket and box, Marit
## the box and Tobias the basket, and another room has a spot from which Tobias cannot see
## the box, the basket or Marit.
static func _false_belief(world, grid: Floor) -> Dictionary:
	var room = _room_called(world, "living room")
	if room == null:
		room = _room_called(world, "kitchen")
	if room == null:
		return {"error": "this house has no living room"}
	var centre := _centre(world, room)
	var starts: Array = grid.ring(room, centre, 0.0, 99.0)
	var by_distance := []
	for i in starts.size():
		by_distance.append([starts[i].distance_to(centre), i, starts[i]])
	by_distance.sort()
	for k in by_distance.slice(0, 120):
		var c: Vector2 = k[2]
		for turn in 4:
			for flip in [1.0, -1.0]:
				var spots = _laid(grid, room, c, turn * PI / 2.0, flip)
				if spots == null:
					continue
				for other in _other_rooms(world, room):
					var there = grid.hidden(other[0], world.layout.waypoints[other[1]],
						[[spots["box"], 0.2], [spots["basket"], 0.2], [spots["Marit"], 1.0]])
					if there == null:
						continue
					var away: Vector2 = there * 2.0 - c          # turned away from the stage
					var being: Vector2 = spots["being"]
					return {"basket": [spots["basket"].x, spots["basket"].y], "box": [spots["box"].x, spots["box"].y],
						"being": _with_heading(being, _facing(being, c)),
						"Marit": _with_heading(spots["Marit"], _facing(spots["Marit"], spots["box"])),
						"Tobias": _with_heading(spots["Tobias"], _facing(spots["Tobias"], spots["basket"])),
						"away": [there.x, there.y], "away_faces": [away.x, away.y]}
	return {"error": "no room for it in this house (the %s needs about 4 x 3 m of free floor, and another room out of its sight)" % room}


## The false-belief layout around ``centre``, turned by ``turn`` and mirrored when ``flip``
## is -1: each spot the nearest free cell (within 0.6 m, apart from the others), and only if
## every line of sight it needs is clear; else null.
static func _laid(grid: Floor, room: String, centre: Vector2, turn: float, flip: float):
	var c := cos(turn)
	var s := sin(turn)
	var spots := {}
	for name in FALSE_BELIEF:
		var u := float(FALSE_BELIEF[name][0])
		var v := float(FALSE_BELIEF[name][1]) * flip
		var want := Vector2(centre.x + c * u - s * v, centre.y + s * u + c * v)
		var found = grid.near(room, want, spots.values(), 0.6)
		if found == null:
			return null
		spots[name] = found
	var eye: Vector2 = spots["being"]
	if not (grid.sees(eye, spots["basket"]) and grid.sees(eye, spots["box"]) and grid.sees(spots["Marit"], spots["box"])
			and grid.sees(spots["Tobias"], spots["basket"])):
		return null
	return spots


## A free cell of room between low and high m from target that sees it (at height), apart
## from taken and, as far as can be, from avoid; or null.
##
## Each cell scores its distance from the middle of the ring less 0.3 of its distance from
## the nearest of ``avoid``; the lowest wins.
static func _around(grid: Floor, room: String, target: Vector2, low: float, high: float, taken: Array,
		avoid: Array = [], height: float = 0.3):
	var best = null
	for cell in grid.ring(room, target, low, high):
		var apart := true
		for t in taken:
			if cell.distance_to(xy(t)) < GAP:
				apart = false
		if not apart or not grid.sees(cell, target, 1.4, height):
			continue
		var from_avoid := 0.0
		if not avoid.is_empty():
			from_avoid = INF
			for a in avoid:
				from_avoid = minf(from_avoid, cell.distance_to(xy(a)))
		var score := [absf(cell.distance_to(target) - (low + high) / 2.0) - 0.3 * from_avoid, cell.x, cell.y]
		if best == null or score < best[0]:
			best = [score, cell]
	return best[1] if best != null else null


## The tin where the house keeps it; the being and Marit before it; Ingrid comes in from
## another room, where she could not see it opened.
static func _unexpected_contents(world, grid: Floor) -> Dictionary:
	if not world.things.has("box"):
		return {"error": "this house has no tin (the box)"}
	var box = world.things["box"]
	var p: Vector3 = world.thing_position(box)
	var tin := Vector2(p.x, p.y)
	var height: float = p.z + box.size / 2.0
	var room: String = world.layout.zone_at(tin)
	var being = _around(grid, room, tin, 0.9, 1.6, [], [], height)
	var taken := [being] if being != null else []
	var marit = _around(grid, room, tin, 0.9, 1.8, taken, taken, height)
	var ingrid = _around(grid, room, tin, 0.8, 1.4, taken + ([marit] if marit != null else []), [], height)
	if being == null or marit == null or ingrid == null:
		return {"error": "no free floor around the tin in the %s" % room}
	for other in _other_rooms(world, room):
		var start = grid.hidden(other[0], world.layout.waypoints[other[1]], [[tin, height]])
		if start != null:
			return {"being": _with_heading(being, _facing(being, tin)), "Marit": _with_heading(marit, _facing(marit, tin)),
				"Ingrid_from": _with_heading(start, _facing(start, tin)), "Ingrid_to": [ingrid.x, ingrid.y]}
	return {"error": "this house needs another room Ingrid can come from"}


## [its middle, the way it faces, along it, the room before it], or null.
##
## The mirror the house's spots name, else its first.
static func _mirror(world):
	var named = world.layout.spots.get("mirror", null)
	var mirror = null
	if named is Dictionary and world.mirrors.has(str(named.get("id", ""))):
		mirror = world.mirrors[str(named["id"])]
	if mirror == null:
		for mid in world.mirrors:
			mirror = world.mirrors[mid]
			break
	if mirror == null:
		return null
	var m: Vector2 = (mirror["a"] + mirror["b"]) * 0.5
	var front: Vector2 = mirror["front"]
	return [m, front, Vector2(-front.y, front.x), world.layout.zone_at(m + front * 0.3)]


## It wakes in its bed and stands a little way before the mirror, its back to it: near enough
## that turning round shows it the mark (stages.py says why).
##
## Tried 1.2 m from the glass first (the designed house's distance), then 1.0 and 1.4.
static func _mirror_mark(world, grid: Floor) -> Dictionary:
	var found = _mirror(world)
	if found == null or not world.furniture.has("bed"):
		return {"error": "this house needs a mirror and a bed"}
	var m: Vector2 = found[0]
	var front: Vector2 = found[1]
	for d in [1.2, 1.0, 1.4]:
		var spot = grid.near(found[3], m + front * d, [], 0.3)
		if spot != null:
			return {"hall": _with_heading(spot, front.angle())}
	return {"error": "no free floor before the mirror in the %s" % found[3]}


## Before the mirror: the being facing it, the look-alike between them to one side.
##
## The being 1.4 m out and a little to one side, the look-alike 0.55 m out and 0.55 m to the
## other side; then the other way round if that does not fit.
static func _lookalike(world, grid: Floor) -> Dictionary:
	var found = _mirror(world)
	if found == null:
		return {"error": "this house has no mirror"}
	var m: Vector2 = found[0]
	var front: Vector2 = found[1]
	var side: Vector2 = found[2]
	for sign in [1.0, -1.0]:
		var being = grid.near(found[3], m + front * 1.4 - side * (0.2 * sign), [], 0.5)
		if being == null:
			continue
		var lumen = grid.near(found[3], m + front * 0.55 + side * (0.55 * sign), [being], 0.4)
		if lumen != null:
			return {"being": _with_heading(being, (-front).angle()), "Lumen": _with_heading(lumen, front.angle())}
	return {"error": "no free floor before the mirror in the %s" % found[3]}


## Tobias works with his back to a window of the living room; Marit watches through it from the
## garden. The house needs that window and a door out to the garden.
##
## The spots are laid out from the window as the designed house's are from its own: Tobias 1
## m in, the basket 2.2 m in, Marit and the being further along the wall, the box on a seat
## nearby or on the floor 3 m in, and Marit's place to watch from 1.2 m outside.
static func _second_order(world, grid: Floor) -> Dictionary:
	var layout = world.layout
	var room = _room_called(world, "living room")
	var door = world.household_spots.door_out
	var window = null
	for wid in world.windows:
		if room == null:
			break
		var w: Dictionary = world.windows[wid]
		var m: Vector2 = (w["a"] + w["b"]) * 0.5
		var n: Vector2 = (w["b"] - w["a"]).orthogonal().normalized()
		if layout.zone_at(m + n * 0.3) != room:
			n = -n
		var inside: String = layout.zone_at(m + n * 0.3)
		var outside: Dictionary = layout.zone(layout.zone_at(m - n * 0.3))
		if inside == room and not outside.is_empty() and not bool(outside.get("indoor", true)):
			window = [m, n, str(outside["name"])]
			break
	if window == null or door == null:
		return {"error": "this house needs a window from its living room onto the garden, and a door out to the garden"}
	var m2: Vector2 = window[0]
	var n2: Vector2 = window[1]
	var lat := Vector2(n2.y, -n2.x)                      # the designed house's +x, for a window facing north
	var at := func(along: float, across: float) -> Vector2: return m2 + n2 * along + lat * across
	var taken := []
	var spots := {}
	for item in [["Tobias", 1.0, -0.5], ["basket", 2.2, -0.5], ["Marit", 1.6, 0.9], ["being", 1.2, 2.1]]:
		var found = grid.near(room, at.call(item[1], item[2]), taken, 0.6)
		if found == null:
			return {"error": "no free floor by the window in the %s" % room}
		spots[item[0]] = found
		taken.append(found)
	var outside_spot = grid.near(window[2], at.call(-1.2, 0.0), [], 0.8)
	if outside_spot == null:
		return {"error": "no ground outside the window"}
	var box_at: Vector2 = at.call(3.0, -0.3)
	var sofa = null
	for fid in world.furniture:
		var f: Dictionary = world.furniture[fid]
		if f.get("seat", null) != null and f.get("surface", null) != null and layout.zone_at(f["center"]) == room \
				and f["center"].distance_to(box_at) < 1.5:
			sofa = str(fid)
			break
	if sofa == null:
		var nearer = grid.near(room, box_at, taken, 0.8)
		if nearer != null:
			box_at = nearer
	var tobias: Vector2 = spots["Tobias"]
	var basket: Vector2 = spots["basket"]
	var watch: Vector2 = at.call(2.0, 0.0)
	var faces: Vector2 = at.call(3.6, -0.3)
	return {"basket": [basket.x, basket.y], "box": [box_at.x, box_at.y], "box_on": sofa if sofa != null else "floor",
		"being": _with_heading(spots["being"], _facing(spots["being"], (tobias + basket) / 2.0)),
		"Marit": _with_heading(spots["Marit"], _facing(spots["Marit"], basket)),
		"Tobias": _with_heading(tobias, n2.angle()), "window": [outside_spot.x, outside_spot.y], "watch": [watch.x, watch.y],
		"tobias_faces": [faces.x, faces.y], "door": door}
