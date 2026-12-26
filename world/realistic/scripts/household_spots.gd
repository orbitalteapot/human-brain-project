# Where the household's routines happen, in any house: the reference world's
# world/household_spots.py in GDScript (tests/test_houses.py checks that the two say the same
# of every sample home).
#
# The routines and goals in world/household.json were written for the designed house: they
# name its spots (the porch, the kitchen, the hearth, the front door, the stove, the sofa, the
# garden). An imported home (docs/houses.md) has its own rooms and furniture, and some of
# those spots not at all. For every spot the routines and goals name, this says what stands in
# for it in this house:
#
# * the spot itself, where the house has it under that name (the designed house, varied or
#   not: every one, so its routines are exactly as written);
# * what it is in the designed house, found here under another name: the door to the outside
#   for front_door, a fireplace for hearth, the stove, a sofa (or another seat) for sofa, the
#   same kind of thing for a thing;
# * for a room's waypoint (kitchen, study, living...), the first waypoint of the room this
#   house calls by that name (its room_aliases: no kitchen here, the living room is the kitchen);
# * outside (the porch, the garden) only if a door leads there; a home scanned without its
#   front door is entered and left by entrance, the waypoint inside nearest the gate, as if by
#   a door the scan did not see;
# * nothing (null) when the house has nothing like it: a step that needs it is left out of the
#   routine, and so is a line about it (a say step may name, as its third element, the spot it
#   is about). A goal that needs it is refused, saying so.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Layout = preload("res://scripts/layout.gd")

# Step kinds and which of their arguments name a spot (by position).
const SPOT_ARGS := {"goto": [1], "face": [1], "sit": [1], "rest": [1], "fetch": [1], "put": [1, 2],
	"give": [1], "open": [1], "close": [1], "lock": [1], "unlock": [1], "shut": [1], "verb": [2]}
# Waypoints the routines reach that are the world's own comings and goings.
const COMINGS := ["gate", "away"]

static var _designed = null

var world
var cache: Dictionary = {}        # name -> [what stands in for it or null, the same spot or kind]
var door_out = null               # the door to the outside, or null
var entrance := "gate"            # where people come in and go out
var dropped: Dictionary = {}      # plan -> the names of what its steps needed and this house lacks


## The designed house (data/house.json): what each name is.
##
## Read once, and kept for every house.
static func designed():
	if _designed == null:
		_designed = Layout.new()
		_designed.load_file("res://data/house.json")
	return _designed


static func _outdoors(layout, p: Vector2) -> bool:
	var zone: Dictionary = layout.zone(layout.zone_at(p))
	return zone.is_empty() or not bool(zone.get("indoor", true))


## Works out, once for this house, the door to the outside and where people come in and go
## out.
func _init(w) -> void:
	world = w
	door_out = _door_out()
	entrance = _entrance()


# ------------------------------------------------------------------- the house --
## The door to the outside: the one the house's spots name, else a door with an outdoor
## room on one side (the designed house's front door: hall and garden).
func _door_out():
	var layout = world.layout
	var named = layout.spots.get("front_door", null)
	if named is Dictionary and world.doors.has(str(named.get("id", ""))):
		return str(named["id"])
	if world.doors.has("front_door"):
		return "front_door"
	var outdoor := {"": true, "outside": true, "away": true}
	for z in layout.zones:
		if not bool(z.get("indoor", true)):
			outdoor[str(z["name"])] = true
	for did in world.doors:
		var rooms: Array = world.doors[did].get("rooms", ["", ""])
		var out_side := false
		var in_side := false
		for room in rooms.slice(0, 2):
			if outdoor.has(str(room)):
				out_side = true
			else:
				in_side = true
		if out_side and in_side:
			return str(did)
	return null


## Where people come in and go out: the gate when a door leads outside, else the waypoint
## inside nearest the gate.
func _entrance() -> String:
	var layout = world.layout
	if door_out != null:
		return "gate"
	var rooms := {}
	for z in layout.zones:
		if bool(z.get("indoor", true)):
			rooms[str(z["name"])] = true                # its own rooms, not the aliases
	var listed := {}
	for room in layout.zone_waypoints:
		if rooms.has(room):
			for n in layout.zone_waypoints[room]:
				listed[str(n)] = true
	var best = null
	for nm in layout.waypoints:
		var p: Vector2 = layout.waypoints[nm]
		if not listed.has(nm) or COMINGS.has(nm) or _outdoors(layout, p):
			continue
		var d := snappedf(p.distance_to(layout.gate), 0.01)
		if best == null or d < best[0] or (d == best[0] and str(nm) < str(best[1])):
			best = [d, str(nm)]
	return best[1] if best != null else "gate"


## Whether people can walk out into the garden (a door leads there).
func outside() -> bool:
	return door_out != null


# --------------------------------------------------------------------- one spot --
## [what stands in for name here, or null; whether it is the same spot or the same kind of
## spot, rather than a stand-in elsewhere].
##
## A point rather than a name stands for itself. Each name is worked out once (``_find``)
## and kept.
func spot(name) -> Array:
	if not (name is String or name is StringName):
		return [name, true]                            # a point
	var key := str(name)
	if not cache.has(key):
		cache[key] = _find(key)
	return cache[key]


## What stands in for a name here, by the rules at the top of this file, in this order: the
## world's own name for it (a body, a door, furniture, a thing, a waypoint); the world's
## comings and goings (the gate, away) where a door leads out; the designed house's door to
## the outside, its furniture by what it does, its rooms' waypoints by room, and its things
## by kind. [null, false] when nothing here is like it.
func _find(name: String) -> Array:
	var layout = world.layout
	if name == "floor" or name == "self" or world.agents.has(name) or world.names.has(name):
		return [name, true]
	if world.doors.has(name) or world.furniture.has(name) or world.things.has(name) or _spec_of(layout, name) != null:
		return [name, true]
	if COMINGS.has(name):
		return [name, true] if outside() or name == "away" else [entrance, false]
	if layout.waypoints.has(name):
		if _outdoors(layout, layout.waypoints[name]) and not outside():
			return [entrance, false]                   # the garden, with no door to it
		return [name, true]
	var house = designed()
	if house.doors.has(name):
		var out_side := false
		for room in house.doors[name].get("rooms", ["", ""]).slice(0, 2):
			var z: Dictionary = house.zone(str(room))
			if z.is_empty() or not bool(z.get("indoor", true)):
				out_side = true
		return [door_out, true] if out_side and door_out != null else [null, false]
	if house.furniture.has(name):
		return _like(house.furniture[name])
	if house.waypoints.has(name):
		var p: Vector2 = house.waypoints[name]
		var room: String = house.zone_at(p)
		var names := _waypoints_of(room)
		if _outdoors(house, p):
			if not outside():
				return [entrance, false]
			return [names[0], true] if not names.is_empty() else ["gate", false]
		if not names.is_empty():
			return [names[0], not layout.zone(room).is_empty()]
		return [_nearest_room(), false]
	var spec = _spec_of(house, name)
	if spec != null:
		for tid in world.things:
			if str(world.things[tid].kind) == str(spec["kind"]):
				return [str(tid), true]
		return [null, false]
	return [null, false]


static func _spec_of(layout, name: String):
	for spec in layout.things:
		if str(spec["id"]) == name:
			return spec
	return null


func _waypoints_of(room: String) -> Array:
	var out := []
	for n in world.layout.zone_waypoints.get(room, []):
		if world.layout.waypoints.has(n):
			out.append(str(n))
	return out


## Furniture here that does what furn does in the designed house.
##
## In this order: a fireplace for a fireplace, a stove, a screen, something to drink from,
## the same kind; then for something to sit on, another seat (not the being's bed), in the
## living room and without a bed first; then for a surface, another surface (not a stove or
## a bed), as a stand-in.
func _like(furn: Dictionary) -> Array:
	var pieces: Array = world.furniture.values()
	var tests := [
		func(f): return bool(furn.get("fire", false)) and bool(f.get("fire", false)),
		func(f): return bool(furn.get("stove", false)) and bool(f.get("stove", false)),
		func(f): return furn.get("screen", null) != null and f.get("screen", null) != null,
		func(f): return bool(furn.get("drink", false)) and bool(f.get("drink", false)),
		func(f): return str(f["kind"]) == str(furn["kind"])]
	for test in tests:
		for f in pieces:
			if test.call(f):
				return [str(f["id"]), true]
	if furn.get("seat", null) != null:                # the sofa: another seat, in the living room first
		var living := {}
		for n in world.layout.zone_waypoints.get("living room", []):
			if world.layout.waypoints.has(n):
				living[world.layout.zone_at(world.layout.waypoints[n])] = true
		var keyed := []
		var i := 0
		for f in pieces:
			if f.get("seat", null) != null and str(f["id"]) != "bed":
				var away_from_living := 0 if living.has(world.layout.zone_at(f["center"])) else 1
				var no_bed := 1 if f.get("bed", null) == null else 0
				keyed.append([away_from_living, no_bed, i, str(f["id"])])
			i += 1
		if not keyed.is_empty():
			keyed.sort()                               # the first in file order among the best
			return [keyed[0][3], true]
	if furn.get("surface", null) != null and not bool(furn.get("fire", false)) and not bool(furn.get("stove", false)):
		for f in pieces:
			if f.get("surface", null) != null and not bool(f.get("stove", false)) and f.get("bed", null) == null:
				return [str(f["id"]), false]
	return [null, false]


func _nearest_room() -> String:
	for room in ["living room", "kitchen", "hall"]:
		var names := _waypoints_of(room)
		if not names.is_empty():
			return names[0]
	return entrance


## A person's own place to sleep here (their card's bed): somewhere to lie that is not the
## being's bed.
func bed(name):
	if name == null or str(name) == "":
		return null
	var found = spot(str(name))[0]
	if found != null and world.furniture.has(str(found)) and world.furniture[str(found)].get("bed", null) != null:
		return str(found)
	for fid in world.furniture:
		if world.furniture[fid].get("bed", null) != null and str(fid) != "bed":
			return str(fid)
	return null


# ------------------------------------------------------------------------ steps --
## [steps for this house: names mapped, and what cannot be done here left out; the names
## it lacked].
##
## A "say" step about a spot this house lacks is left out; a "fire" step goes to this
## house's fireplace; a "rest" step to the person's own bed here; any other step's spot
## arguments (SPOT_ARGS) are mapped, and the step is left out when one has nothing here.
## Arguments starting with "$" or "@" are filled in at run time and pass as they are.
func adapt_steps(steps: Array) -> Array:
	var out := []
	var missing := []
	for raw in steps:
		var step: Array = raw.duplicate()
		var kind: String = str(step[0]) if not step.is_empty() else ""
		if kind == "say":
			var about = step[2] if step.size() > 2 else null
			if about != null and not spot(about)[1]:
				missing.append(str(about))
				continue
			out.append(step)
			continue
		if kind == "fire":
			var hearth = spot("hearth")[0]
			if hearth == null:
				missing.append("hearth")
				continue
			out.append(step if hearth == "hearth" else [step[0], step[1], hearth])
			continue
		if kind == "rest" and step.size() > 1:
			var place = bed(step[1])
			if place == null:
				missing.append(str(step[1]))
				continue
			step[1] = place
			out.append(step)
			continue
		var lacking = null
		for index in SPOT_ARGS.get(kind, []):
			if index >= step.size() or not (step[index] is String) or str(step[index]).begins_with("$") \
					or str(step[index]).begins_with("@"):
				continue
			var found = spot(step[index])[0]
			if found == null:
				lacking = step[index]
				break
			step[index] = found
		if lacking != null:
			missing.append(str(lacking))
			continue
		out.append(step)
	return [out, missing]


## The world's plans for this house; where the house is the designed one (every spot under
## its own name), the plans exactly as written.
##
## What each plan's steps lacked here is kept in ``dropped`` for ``report``.
func adapt_plans(plans: Dictionary) -> Dictionary:
	var out := {}
	for name in plans:
		var plan: Dictionary = plans[name].duplicate(true)
		var r: Array = adapt_steps(plan.get("steps", []))
		var found = spot(str(plan.get("where", "living")))[0]
		if not r[1].is_empty():
			dropped[name] = r[1]
		plan["steps"] = r[0]
		plan["where"] = found if found != null else entrance
		out[name] = plan
	return out


## What the routines' spots became in this house: spots (a name -> what stands in for it;
## "... (instead)" when it is elsewhere, null when there is nothing like it) and the steps
## each plan leaves out (left_out). The reference world's HouseholdSpots.report says the same.
func report() -> Dictionary:
	var People = load("res://scripts/people.gd")
	var names := {}
	var plans: Dictionary = People.plans()
	for p in plans:
		names[str(plans[p].get("where", "living"))] = true
		for step in plans[p].get("steps", []):
			for index in SPOT_ARGS.get(str(step[0]), []):
				if index < step.size() and step[index] is String:
					names[str(step[index])] = true
			if str(step[0]) == "fire":
				names["hearth"] = true
			if str(step[0]) == "rest" and step.size() > 1:
				names[str(step[1])] = true
	var sorted_names: Array = names.keys()
	sorted_names.sort()
	var mapped := {}
	for name in sorted_names:
		var r: Array = spot(name)
		if r[0] != name:
			mapped[name] = r[0] if r[1] or r[0] == null else "%s (instead)" % r[0]
	var left := {}
	var keys: Array = dropped.keys()
	keys.sort()
	for k in keys:
		left[k] = dropped[k]
	return {"door_out": door_out, "entrance": entrance, "spots": mapped, "left_out": left}
