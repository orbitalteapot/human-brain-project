# The large house's pastimes, as world/pastimes.py keeps them in the reference world (docs/houses.md,
# "The large house"): the piano and the drum sound when played or touched (a "piano" or "drum"
# noise, heard as any sound is; the player told the note), and a being's exploring is logged with
# the household's life events: "explored" the first time it comes into a room, "found" each time
# it opens a container (the container, what it is and the kinds of things in it).
extends RefCounted

const HL = preload("res://scripts/household_life.gd")
const NOTES := ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5", "G5", "A5", "B5"]
const LOUDNESS := {"piano": 0.6, "drum": 0.9}

var world
var next_note := {}
var visited := {}                 # being's name -> {rooms: {room: true}, containers: {id: true}}
var played: Array = []


## Binds the pastimes to their world.
func setup(the_world) -> void:
	world = the_world


## [furniture, note] for a target that names an instrument ("piano", "piano:G4"), else [null, ""].
func instrument(target) -> Array:
	if target == null or str(target) == "":
		return [null, ""]
	var parts := str(target).split(":", true, 1)
	var furn = world.furniture.get(parts[0], null)
	if furn == null or not LOUDNESS.has(str(furn["kind"])):
		return [null, ""]
	return [furn, parts[1] if parts.size() > 1 else ""]


## Sounds an instrument for a body within reach of it: its noise travels, the player is told.
func sound(a, furn: Dictionary, note: String = "") -> bool:
	if world._refuse_reach(a, "furniture", furn):
		return true
	var text := "you beat the drum: boom"
	if str(furn["kind"]) == "piano":
		if not NOTES.has(note):
			var index := int(next_note.get(furn["id"], 0))
			note = NOTES[index % NOTES.size()]
			next_note[furn["id"]] = index + 1
		text = "you played %s on the piano" % note
	else:
		note = ""
	var at: Vector2 = furn["center"]
	world._noise(str(furn["kind"]), at.x, at.y, float(LOUDNESS[str(furn["kind"])]), str(furn["id"]))
	world._event(a, text)
	played.append({"tick": world.tick, "by": a.name, "instrument": furn["id"], "note": note})
	while played.size() > 50:
		played.remove_at(0)
	return true


## The verb play on an instrument; true when it was one.
func play(a, target) -> bool:
	var found := instrument(target)
	return found[0] != null and sound(a, found[0], found[1])


## The verb touch on an instrument; true when it was one.
func touch(a, kind, obj) -> bool:
	if kind == "furniture" and LOUDNESS.has(str(obj["kind"])):
		return sound(a, obj)
	return false


## What a being has explored (made on first use).
func _seen(a) -> Dictionary:
	if not visited.has(a.name):
		visited[a.name] = {"rooms": {}, "containers": {}}
	return visited[a.name]


## Each tick: a being's first time in a room is noted.
func tick() -> void:
	for a in world.agents.values():
		if a.kind != "being" or not a.present:
			continue
		var room: String = world.layout.zone_at(Vector2(a.x, a.y))
		var rooms: Dictionary = _seen(a)["rooms"]
		if room != "away" and not rooms.has(room):
			rooms[room] = true
			HL.note(world, "explored", {"being": a.name, "room": room, "rooms": rooms.size()})


## A being opened a container (a thing with a lid, or furniture that opens): what was in it is noted.
func opened(a, obj, is_thing: bool) -> void:
	if a.kind != "being":
		return
	var id := str(obj.id) if is_thing else str(obj["id"])
	var inside := []
	for t in world.things.values():
		if str(t.on) == id and t.held_by == null:
			inside.append(str(t.kind))
	inside.sort()
	var containers: Dictionary = _seen(a)["containers"]
	var first := not containers.has(id)
	containers[id] = true
	var at: Vector2 = Vector2(obj.x, obj.y) if is_thing else obj["center"]
	HL.note(world, "found", {"being": a.name, "container": id, "what": str(obj.kind) if is_thing else str(obj["kind"]),
		"things": inside, "first": first, "room": world.layout.zone_at(at)})


## What has been played lately, and where each being has been.
func snapshot() -> Dictionary:
	var seen := {}
	for name in visited:
		var rooms: Array = visited[name]["rooms"].keys()
		var containers: Array = visited[name]["containers"].keys()
		rooms.sort()
		containers.sort()
		seen[name] = {"rooms": rooms, "containers": containers}
	return {"played": played.slice(maxi(0, played.size() - 10)), "visited": seen}
