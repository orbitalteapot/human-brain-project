# The large house's pastimes, as world/pastimes.py keeps them in the reference world (docs/houses.md,
# "The large house"): the piano and the drum sound when played or touched (a "piano" or "drum"
# noise, heard as any sound is; the player told the note), and a being's exploring is logged with
# the household's life events: "explored" the first time it comes into a room, "found" each time
# it opens a container (the container, what it is and the kinds of things in it). The toys (the
# blocks' tower, the puzzle, cards, drawing on paper with the crayons) and the garden (the watering
# can, the bird feeder, the swing, the sandbox, the sledge, the beds through the year, the post each
# morning) as world/pastimes.py has them: the beds growing when watered over days and wilting when
# left dry, the patch's carrots picked when grown and grown again, a snowman from the sandbox's snow.
# What changes is drawn (house_props.gd show_*): the tower's height, the marks on the paper, the
# snowman, the beds as grown and wilted.
extends RefCounted

const HL = preload("res://scripts/household_life.gd")
const HP = preload("res://scripts/house_props.gd")
const NOTES := ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "D5", "E5", "F5", "G5", "A5", "B5"]
const LOUDNESS := {"piano": 0.6, "drum": 0.9}
const TOWER := 8
const PIECES := 24
const NEAR := 2.5
const MARKS := 40
const WATERINGS := 3
const FEEDER_DAYS := 4
const POST_HOUR := 9.0
const BIRDSONG_TICKS := 150
const PLANTS := ["flower bed", "vegetable patch", "plant"]
const CASE_BOOKS := 12            # the owner's books on each of the library's bookcases
const CARD_NAMES := ["ace", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "jack",
	"queen", "king"]
const SNOWMAN := 3                # world/pastimes.py: SNOWMAN, BEDS, GROW, THIRSTY_DAYS, WILT, ...
const BEDS := ["flower bed", "vegetable patch"]
const GROW := 0.25
const THIRSTY_DAYS := 2
const WILT := 0.1
const START_GROWTH := 1.0
const GROWING_MONTHS := [4, 5, 6, 7, 8, 9, 10]
const CROP := "carrots"

var world
var next_note := {}
var visited := {}                 # being's name -> {rooms: {room: true}, containers: {id: true}}
var played: Array = []
var counts := {}                  # tower, pieces, marks, castles, cards: by id
var can := {}                     # a watering can's waterings left
var watered := {}                 # a bed's last day watered
var feeder := {}                  # a bird feeder: the seconds it was filled at
var swinging := {}                # a swing: the tick it swings until
var snowmen := {}                 # a sandbox: the snowballs of its snowman
var growth := {}                  # a bed: how grown, 0..1 (START_GROWTH unset)
var crops := {}                   # a patch: the crops picked from it
var first_day := -1               # a bed never watered is dry from the first day ticked
var grew_day := -1                # the day the beds last grew (grow_days)
var post_day := 0


## Binds the pastimes to their world.
func setup(the_world) -> void:
	world = the_world


## The owner's books past the study shelf's (activities.gd SHELF_BOOKS) on the library's
## bookcases, CASE_BOOKS to a case, as the study shelf holds its own; their ids.
func shelve_more(library, shelf_books: int) -> Array:
	var cases := []
	for fid in world.layout.furniture_order:
		if str(world.furniture[fid]["kind"]) == "bookcase":
			cases.append(world.furniture[fid])
	if library == null or cases.is_empty():
		return []
	var books: Array = library.of_kind("book").slice(shelf_books, shelf_books + CASE_BOOKS * cases.size())
	var placed := []
	for index in books.size():
		var item: Dictionary = books[index]
		var id := str(item["id"])
		var case: Dictionary = cases[index / CASE_BOOKS]
		var box: Array = case["boxes"][0]
		var k := index % CASE_BOOKS
		var along_y: bool = float(box[3]) - float(box[1]) >= float(box[2]) - float(box[0])
		var share := 0.1 + 0.8 * (k + 0.5) / CASE_BOOKS
		var x := (float(box[0]) + float(box[2])) * 0.5 if along_y else float(box[0]) + share * (float(box[2]) - float(box[0]))
		var y := float(box[1]) + share * (float(box[3]) - float(box[1])) if along_y else (float(box[1]) + float(box[3])) * 0.5
		var hue = float(id.hash() % 1000) / 1000.0
		if not world.things.has(id):
			var t = world._make_thing({"id": id, "kind": "book", "on": str(case["id"]), "at": [x, y], "size": 0.22,
				"color": [0.3 + 0.5 * hue, 0.25 + 0.3 * (1.0 - hue), 0.3], "title": str(item["title"]),
				"home": str(case["id"]), "model": ""})
			world._settle_thing(t)
		library.want_pages(id)
		placed.append(id)
	return placed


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


## The verb play on an instrument, a toy, the paper, the swing, the sandbox or the sledge; true when
## it was one of them.
func play(a, target) -> bool:
	var found := instrument(target)
	if found[0] != null:
		return sound(a, found[0], found[1])
	if target == null or str(target) == "":
		return false
	var r: Array = world.resolve(a, target)
	if r[0] == "thing" and str(r[1].kind) == "football" and r[1].held_by == null and world.activities != null:
		if not world._refuse_reach(a, r[0], r[1]):
			world.activities._kick(a, r[1])         # kicked as the ball is
		return true
	if r[0] == "thing" and str(r[1].kind) in ["blocks", "puzzle", "cards", "paper", "sledge"]:
		if not world._refuse_reach(a, r[0], r[1]):
			call("_" + str(r[1].kind), a, r[1])
		return true
	if r[0] == "furniture" and str(r[1]["kind"]) in ["swing", "sandbox"]:
		if not world._refuse_reach(a, r[0], r[1]):
			call("_" + str(r[1]["kind"]), a, r[1])
		return true
	return false


## The verb touch on an instrument, the paper with a crayon in hand, a tap or a bed with the
## watering can, the bird feeder with the seed; true when it was one of them.
func touch(a, kind, obj) -> bool:
	if kind == "furniture" and LOUDNESS.has(str(obj["kind"])):
		return sound(a, obj)
	var held = world.things.get(a.holding, null) if a.holding != null else null
	if held == null:
		return false
	var what := str(obj.kind) if kind == "thing" else (str(obj["kind"]) if kind == "furniture" else "")
	if kind == "thing" and what == "paper" and str(held.kind) == "crayons":
		_paper(a, obj)
		return true
	if str(held.kind) == "watering can" and kind == "furniture" and bool(obj.get("drink", false)):
		can[held.id] = WATERINGS
		world._event(a, "you filled the watering can at the %s" % what)
		_noise("water", obj["center"], 0.3, str(obj["id"]))
		return true
	if str(held.kind) == "watering can" and what in PLANTS:
		if int(can.get(held.id, 0)) <= 0:
			world._event(a, "the watering can is empty")
			return true
		can[held.id] = int(can[held.id]) - 1
		var id := str(obj.id) if kind == "thing" else str(obj["id"])
		watered[id] = world.day()
		world._event(a, "you watered the %s" % what)
		_noise("water", _where(kind, obj), 0.2, id)
		return true
	if str(held.kind) == "bird seed" and kind == "furniture" and what == "bird feeder":
		feeder[str(obj["id"])] = world.seconds()
		world._event(a, "you filled the bird feeder with seed")
		return true
	return false


## Where a thing or a piece of furniture is on the plan.
func _where(kind, obj) -> Vector2:
	return Vector2(obj.x, obj.y) if kind == "thing" else obj["center"]


## A sound made at a point of the plan.
func _noise(kind: String, at: Vector2, loudness: float, source: String) -> void:
	world._noise(kind, at.x, at.y, loudness, source)


## Adds ``step`` to a count kept by id, and returns it.
func _count(id: String, step: int) -> int:
	counts[id] = int(counts.get(id, 0)) + step
	return int(counts[id])


## A block more on the tower; at TOWER it topples.
func _blocks(a, t) -> void:
	var height := _count(t.id, 1)
	if height >= TOWER:
		counts[t.id] = 0
		world._event(a, "the tower of blocks fell down")
		_noise("crash", Vector2(t.x, t.y), 0.5, t.id)
		_draw_thing(t)
		return
	world._event(a, "you put a block on the tower: %d high" % height)
	_noise("click", Vector2(t.x, t.y), 0.1, t.id)
	_draw_thing(t)


## A piece of the puzzle fitted; the whole picture done, played again: taken apart.
func _puzzle(a, t) -> void:
	if int(counts.get(t.id, 0)) >= PIECES:
		counts[t.id] = 0
		world._event(a, "you took the puzzle apart")
		return
	var pieces := _count(t.id, 1)
	if pieces == PIECES:
		world._event(a, "you fitted the last piece: the puzzle is done, a red house by a lake")
	else:
		world._event(a, "you fitted a piece of the puzzle: %d of %d" % [pieces, PIECES])


## A card for it and for each other body within NEAR; the highest wins.
func _cards(a, t) -> void:
	var others := []
	for o in world.agents.values():
		if o != a and o.present and not o.asleep and Vector2(o.x - a.x, o.y - a.y).length() <= NEAR:
			others.append(o)
	others.sort_custom(func(x, y): return str(x.id) < str(y.id))
	var players := [a] + others
	var turn := _count(t.id, 1)
	var drawn := []
	for index in players.size():
		drawn.append([players[index], (turn * 7 + 5 * index + str(players[index].name).length()) % 13 + 1])
	if drawn.size() == 1:
		world._event(a, "you laid out a card: the %s" % CARD_NAMES[int(drawn[0][1]) - 1])
		return
	var best := 0
	for d in drawn:
		best = maxi(best, int(d[1]))
	var winners := 0
	for d in drawn:
		winners += 1 if int(d[1]) == best else 0
	for d in drawn:
		var words := []
		for e in drawn:
			if e[0] != d[0]:
				words.append("%s the %s" % [world.what(d[0], str(e[0].id)), CARD_NAMES[int(e[1]) - 1]])
		var result := "you lose"
		if int(d[1]) == best:
			result = "you win" if winners == 1 else "a draw"
		world._event(d[0], "you drew the %s, %s: %s" % [CARD_NAMES[int(d[1]) - 1], ", ".join(words), result])


## A mark drawn on the paper, with the crayons in hand.
func _paper(a, t) -> void:
	var held = world.things.get(a.holding, null) if a.holding != null else null
	if held == null or str(held.kind) != "crayons":
		world._event(a, "you need the crayons to draw")
		return
	var marks := mini(_count(t.id, 1), MARKS)
	counts[t.id] = marks
	world._event(a, "you drew on the paper: %d mark%s" % [marks, "" if marks == 1 else "s"])
	_draw_thing(t)


## The sledge ridden over the snow (none: it cannot be).
func _sledge(a, t) -> void:
	if world.snow_cm() < 2.0:
		world._event(a, "there is no snow for the sledge")
		return
	world._event(a, "you rode the sledge across the snow")
	_noise("swish", Vector2(t.x, t.y), 0.2, t.id)


## The swing swung (a creak).
func _swing(a, f: Dictionary) -> void:
	swinging[str(f["id"])] = world.tick + 50
	world._event(a, "you swung on the swing")
	_noise("creak", f["center"], 0.25, str(f["id"]))


## A sand castle built in the sandbox; under snow, a snowball more on its snowman.
func _sandbox(a, f: Dictionary) -> void:
	if world.snow_cm() >= 2.0:
		var id := str(f["id"])
		var balls := int(snowmen.get(id, 0))
		if balls >= SNOWMAN:
			world._event(a, "the snowman is finished")
			return
		snowmen[id] = balls + 1
		world._event(a, ["you made a snowball in the snow", "you put a snowball on the first one",
			"you put a head on it: you built a snowman"][balls])
		_draw_furniture(id)
		return
	var castles := _count(str(f["id"]), 1)
	world._event(a, "you built a sand castle: %d in the sandbox" % castles)


## What a flower bed or the vegetable patch is in a month (1-12): under snow, bare, growing, in
## flower, or (the patch) ripe.
static func season_of(kind: String, month: int, snow: bool) -> String:
	if snow:
		return "under snow"
	if month in [11, 12, 1, 2, 3]:
		return "bare"
	if kind == "vegetable patch":
		if month in [8, 9]:
			return "ripe"
		return "growing" if month in [4, 5, 6, 7] else "bare"
	return "in flower" if month in [5, 6, 7, 8] else "growing"


## The month of the world's date (July without one).
func _month() -> int:
	var date: String = world.date_string()
	return int(date.split("-")[1]) if date != "" else 7


## How full a bird feeder is (1 just filled, 0 empty after FEEDER_DAYS).
func seed_left(fid: String) -> float:
	if not feeder.has(fid):
		return 0.0
	return maxf(0.0, 1.0 - (world.seconds() - float(feeder[fid])) / (FEEDER_DAYS * 86400.0))


## Seen.state of a bed or the patch (the season, watered today, how grown, wilting; the patch's
## carrots ready to pick or growing), the bird feeder (its seed, birds at it), the swing
## (swinging), the sandbox (its castles, its snowman's snowballs).
func furniture_state(f: Dictionary) -> Dictionary:
	var kind := str(f["kind"])
	var id := str(f["id"])
	if kind in BEDS:
		var state := {"season": season_of(kind, _month(), world.snow_cm() >= 2.0), "watered": watered.get(id, -1) == world.day(),
			"growth": snappedf(float(growth.get(id, START_GROWTH)), 0.01), "wilting": wilting(id)}
		if kind == "vegetable patch":
			state["carrots"] = "ready" if crop_on(id) != null else "growing"
		return state
	if kind in PLANTS:
		return {"season": season_of(kind, _month(), world.snow_cm() >= 2.0), "watered": watered.get(id, -1) == world.day()}
	if kind == "bird feeder":
		var s := seed_left(id)
		return {"seed": snappedf(s, 0.01), "birds": 2 if s > 0.0 and world.sun() > 0.3 else 0}
	if kind == "swing":
		return {"swinging": world.tick <= int(swinging.get(id, -1))}
	if kind == "sandbox":
		return {"castles": int(counts.get(id, 0)), "snowman": int(snowmen.get(id, 0))}
	return {}


## Whether the beds grow (and wilt) now: in the growing months, with no snow lying.
func growing() -> bool:
	return _month() in GROWING_MONTHS and world.snow_cm() < 2.0


## Whether a bed is wilting: in the growing months, not watered for THIRSTY_DAYS days.
func wilting(bed: String) -> bool:
	var first: int = world.day() if first_day < 0 else first_day
	return growing() and world.day() - int(watered.get(bed, first)) >= THIRSTY_DAYS


## Each day that has ended since the beds last grew: in the growing months, a bed watered that day
## grows GROW, one dry for THIRSTY_DAYS days or more loses WILT; a patch grown again with no crop on
## it has a new one (``_new_crop``). Each bed is drawn as it is then.
func grow_days() -> void:
	var today: int = world.day()
	if grew_day < 0:
		grew_day = today
		first_day = today
		return
	if today - grew_day > 366:
		grew_day = today - 366                # a jump of years: the last one's days
	var changed := grew_day < today
	while grew_day < today:
		var day := grew_day
		grew_day += 1
		if not growing():
			continue
		for fid in world.layout.furniture_order:
			var f: Dictionary = world.furniture[fid]
			if not str(f["kind"]) in BEDS:
				continue
			var grown := float(growth.get(fid, START_GROWTH))
			var last := int(watered.get(fid, first_day))
			if last == day:
				grown = minf(1.0, grown + GROW)
			elif day - last >= THIRSTY_DAYS:
				grown = maxf(0.0, grown - WILT)
			growth[fid] = snappedf(grown, 0.001)
			if str(f["kind"]) == "vegetable patch" and grown >= 1.0 and crop_on(fid) == null:
				_new_crop(fid)
	if changed:
		for fid in world.layout.furniture_order:
			if str(world.furniture[fid]["kind"]) in BEDS:
				_draw_furniture(fid)


## The crop lying on a vegetable patch (its carrots), or null.
func crop_on(patch: String):
	for t in world.things.values():
		if str(t.kind) == CROP and str(t.on) == patch and t.held_by == null:
			return t
	return null


## ``t`` was picked up from where it lay (``was_on``): a crop off its patch is a harvest, and the
## patch grows again from nothing.
func picked(t, was_on) -> void:
	var f = world.furniture.get(str(was_on), null) if was_on != null else null
	if str(t.kind) == CROP and f != null and str(f["kind"]) == "vegetable patch":
		growth[str(f["id"])] = 0.0
		crops[str(f["id"])] = int(crops.get(str(f["id"]), 0)) + 1
		_draw_furniture(str(f["id"]))


## A new crop on the patch, as the house's first one was (its description), under a name of its
## own while the last one is still about.
func _new_crop(patch: String) -> void:
	var spec = null
	for s in world.layout.data.get("things", []):
		if str(s.get("kind", "")) == CROP:
			spec = s
			break
	if spec == null:
		return
	var name := str(spec["id"])
	var n := 1
	while world.things.has(name):
		n += 1
		name = "%s_%d" % [str(spec["id"]), n]
	var made: Dictionary = spec.duplicate(true)
	made["id"] = name
	made["on"] = patch
	var t = world._make_thing(made)
	world.move_thing(t.id, patch)


## Draws a toy's state on it (house_props.gd show_thing): the blocks' tower, the paper's marks.
func _draw_thing(t) -> void:
	if t.node != null:
		HP.show_thing(t.node, str(t.kind), thing_state(t), world.assets)


## Draws a piece of the garden's state on it (house_props.gd show_furniture): a bed as grown and
## wilted, the sandbox's snowman.
func _draw_furniture(fid: String) -> void:
	var nodes: Dictionary = world.builder.furniture_nodes if world.builder != null else {}
	if nodes.has(fid) and world.furniture.has(fid):
		HP.show_furniture(nodes[fid], world.furniture[fid], furniture_state(world.furniture[fid]), world.assets)


## Seen.state of the blocks (tower), the puzzle (pieces), the paper (marks), a watering can (full).
func thing_state(t) -> Dictionary:
	var keys := {"blocks": "tower", "puzzle": "pieces", "paper": "marks"}
	if keys.has(str(t.kind)):
		return {keys[str(t.kind)]: int(counts.get(t.id, 0))}
	if str(t.kind) == "watering can":
		return {"full": int(can.get(t.id, 0)) > 0}
	return {}


## The post each morning; birdsong at a filled feeder by day.
func _garden() -> void:
	if world.clock() >= POST_HOUR and post_day != world.day():
		post_day = world.day()
		var letter = world.things.get("letter", null)
		if letter != null and world.furniture.has("mailbox") and str(letter.on) != "mailbox" and letter.held_by == null:
			world.move_thing("letter", "mailbox")
	if world.tick % BIRDSONG_TICKS == 0:
		for fid in feeder:
			if world.furniture.has(fid) and seed_left(fid) > 0.0 and world.sun() > 0.3:
				_noise("birdsong", world.furniture[fid]["center"], 0.3, fid)


## What a being has explored (made on first use).
func _seen(a) -> Dictionary:
	if not visited.has(a.name):
		visited[a.name] = {"rooms": {}, "containers": {}}
	return visited[a.name]


## Each tick: a being's first time in a room is noted; the post and the birds; the beds grow each
## day (grow_days); a snowman melts when the snow is gone.
func tick() -> void:
	_garden()
	grow_days()
	if not snowmen.is_empty() and world.snow_cm() < 2.0:
		var melted: Array = snowmen.keys()
		snowmen.clear()
		for fid in melted:
			_draw_furniture(str(fid))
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


## What has been played lately, the toys' and the garden's state (the beds' growth, the crops
## picked, the snowmen), and where each being has been.
func snapshot() -> Dictionary:
	var seen := {}
	for name in visited:
		var rooms: Array = visited[name]["rooms"].keys()
		var containers: Array = visited[name]["containers"].keys()
		rooms.sort()
		containers.sort()
		seen[name] = {"rooms": rooms, "containers": containers}
	var feeders := {}
	for fid in feeder:
		feeders[fid] = snappedf(seed_left(fid), 0.001)
	return {"played": played.slice(maxi(0, played.size() - 10)), "counts": counts.duplicate(),
		"watered": watered.duplicate(), "growth": growth.duplicate(), "crops": crops.duplicate(),
		"snowmen": snowmen.duplicate(), "feeders": feeders, "visited": seen}
