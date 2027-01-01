# The house kept across restarts (--house-state PATH): what lasts in the house is written to a
# file about once a minute of real time and when the world quits, and read back when it starts,
# so an update, a crash or a power cut does not make the house forget. docs/realistic-world.md,
# "The house kept across restarts".
#
# What lasts: the clock's count of days (a real clock's day 1 stays the house's first day; a
# simulated clock goes on from where it was); every thing's place (on which furniture, in which
# container, in whose hand), its lid, lamp and water, the things eaten or used up and the things
# the house made (a crop grown again, a meal cooked); the doors (open, locked), the rooms' lamps,
# the fires, the fridge's door, the mirrors' covers; the garden and the toys (pastimes.gd: the beds'
# growth and waterings, the carrots picked, the snowmen, the bird feeders' seed, the tower of
# blocks, the crayon marks, the watering can, the day counters first_day, grew_day, post_day) and
# the rooms and containers a being has explored; where each person and each being is (their place,
# heading, posture, seat, sleep; a being's needs and its body), whose names each knows, the
# household's greetings and what it has told the being (household_life.gd), and where a being is
# in each book. What does not: conversations, lines waiting to be said, calls, shared screens,
# sounds, what a film or the radio plays, marks and other scenarios' doings, and visitors. Nothing
# private is ever written: no picture, no sound, no one's words.
#
# The file: JSON, with "version" (VERSION). It is written whole to PATH.tmp, the last one moved to
# PATH.prev, and PATH.tmp moved to PATH: a cut at any moment leaves PATH or PATH.prev whole (or, cut
# between the two moves, PATH.tmp whole: taken in place at the next start). At start PATH is read; a file that cannot be read (or is of a newer version) is set aside (renamed
# with the time, never deleted) and PATH.prev is read instead; if that cannot be read either, the
# house starts fresh. Each part is restored only where it still fits the house as it is now: an id
# this house has not is skipped, and said; kept in another house (--home changed), no places are,
# and that house's file is set aside (PATH.house-<its name>-<time>) before this one writes over it.
#
# Two requests come as files beside it (looked for once a second): PATH.stop, keep the house now
# and quit (deploy/container/world.sh makes it when the container is stopped, the systemd unit
# too); PATH.fresh, set the kept house aside and quit, so the world starts again with a fresh house
# (./hbp world fresh, the console). --fresh-house does the same at start.
extends Node

const C = preload("res://scripts/consts.gd")
const HL = preload("res://scripts/household_life.gd")
const Pastimes = preload("res://scripts/pastimes.gd")

const VERSION := 1
const EVERY := 60.0               # seconds of real time between saves
const NEEDS := ["energy", "rest", "health", "warmth", "pain"]
const POSTURES := ["standing", "sitting", "lying", "fallen"]
const SHOWN_SKIPS := 20           # skipped parts printed at start (all of them in the admin status)

var world
var path := ""
var every := EVERY
var source := "fresh"             # where the house came from: file | prev | fresh
var why := ""                     # how the start went, in words (printed, and in the status)
var saved_at := 0.0               # unix seconds of the last save (0: none yet)
var saves := 0
var failed := ""                  # the last save's error, "" when it was written
var cost := {"collect_ms": 0.0, "write_ms": 0.0, "bytes": 0, "max_ms": 0.0}
var restored: Dictionary = {}     # what was restored, counted (restore())
var skipped: Array = []           # what did not fit, in words
var off := false                  # set aside (a fresh house asked for): nothing more is written
var _read: Dictionary = {}        # the file as read at start, until restore() has used it
var _day_shift := 0               # days and seconds the kept ones move by when the clock was not kept
var _second_shift := 0.0
var _waiting: Dictionary = {}     # thing id -> kept entry: things the house makes later (the library's books)
var _in_place: Dictionary = {}    # the people put back where they were (restore), by name
var _same_house := true           # the kept house is this one (else only what is not a place is put back)
var _next_save := 0
var _next_look := 0
var _quitting := false


## Opens the kept house for the world: where it is kept (``file``), every how many seconds, and
## whether to start fresh (the kept one set aside). Reads the file (or the one before it), and
## puts the world's clock back where it was: called at the very start of the world's set-up,
## before the house is built. restore() puts back the rest once it is.
func open(the_world, file: String, fresh: bool, seconds: float = EVERY) -> void:
	world = the_world
	name = "HouseState"
	path = file
	every = maxf(seconds, 1.0)
	var dir := path.get_base_dir()
	if dir != "" and not DirAccess.dir_exists_absolute(dir):
		DirAccess.make_dir_recursive_absolute(dir)
	if FileAccess.file_exists(path + ".stop"):
		DirAccess.remove_absolute(path + ".stop")          # a stop asked of a world that is gone
	var recovered := ""
	if FileAccess.file_exists(path + ".tmp"):
		# Cut between moving the last one to .prev and the new one in place: the new one is whole.
		if not FileAccess.file_exists(path) and read_file(path + ".tmp").has("data") \
				and DirAccess.rename_absolute(path + ".tmp", path) == OK:
			recovered = "the one written last (%s) taken in place" % (path + ".tmp").get_file()
		else:
			DirAccess.remove_absolute(path + ".tmp")       # a write cut short: the file before it stands
	if FileAccess.file_exists(path + ".fresh"):
		DirAccess.remove_absolute(path + ".fresh")
		fresh = true
	if fresh:
		var aside := set_aside("fresh")
		why = "a fresh house, as asked" + (" (the one kept before is set aside: %s)" % ", ".join(aside) if not aside.is_empty() else "")
		return
	var first := read_file(path)
	if first.has("data"):
		_read = first["data"]
		source = "file"
	else:
		var problems := []
		if str(first["error"]) != "none":
			problems.append("%s cannot be read (%s): set aside as %s" % [path.get_file(), first["error"], _aside(path, "unread")])
		var second := read_file(path + ".prev")
		if second.has("data"):
			_read = second["data"]
			source = "prev"
			problems.append("the one before it (%s) is restored" % (path + ".prev").get_file())
		else:
			if str(second["error"]) != "none":
				problems.append("%s cannot be read%s (%s): set aside as %s" % [(path + ".prev").get_file(),
					" either" if not problems.is_empty() else "", second["error"], _aside(path + ".prev", "unread")])
			problems.append("a fresh house" if not problems.is_empty() else "none kept yet: a fresh house")
		why = "; ".join(problems)
	if recovered != "":
		why = recovered + ("; " + why if why != "" else "")
	if not _read.is_empty():
		var clock = _read.get("clock", {})
		_keep_clock(clock if clock is Dictionary else {})


## The kept house in a file: {"data": the JSON object} or {"error": why} ("none" when there is
## no file). A file of a newer version than this world's is not read.
static func read_file(file: String) -> Dictionary:
	if not FileAccess.file_exists(file):
		return {"error": "none"}
	var text := FileAccess.get_file_as_string(file)
	if text.strip_edges() == "":
		return {"error": "empty, or not readable (error %d)" % FileAccess.get_open_error()}
	var json := JSON.new()
	if json.parse(text) != OK:
		return {"error": "not JSON: line %d: %s" % [json.get_error_line(), json.get_error_message()]}
	var data = json.data
	if typeof(data) != TYPE_DICTIONARY:
		return {"error": "not a JSON object"}
	var version := int(data.get("version", 0)) if typeof(data.get("version", 0)) in [TYPE_INT, TYPE_FLOAT] else 0
	if version < 1:
		return {"error": "no version"}
	if version > VERSION:
		return {"error": "version %d, newer than this world's %d" % [version, VERSION]}
	return {"data": data}


## Renames a file aside, with why and the time in its name (it is never deleted); its new name.
func _aside(file: String, reason: String) -> String:
	var stamp := Time.get_datetime_string_from_system(true).replace(":", "").replace("-", "").replace("T", "-")
	var to := "%s.%s-%s" % [file, reason, stamp]
	var n := 1
	while FileAccess.file_exists(to):
		n += 1
		to = "%s.%s-%s-%d" % [file, reason, stamp, n]
	if DirAccess.rename_absolute(file, to) != OK:
		return "(not renamed: %s stays)" % file.get_file()
	return to.get_file()


## The reason a kept house of another house is set aside under: "house-" and its name, with only
## letters, digits, "-" and "_" kept of it ("house-unknown" when it has none).
static func _house_reason(house: String) -> String:
	var out := ""
	for c in house:
		out += c if (c >= "a" and c <= "z") or (c >= "A" and c <= "Z") or (c >= "0" and c <= "9") or c == "-" or c == "_" else "-"
	return "house-" + (out if out.replace("-", "") != "" else "unknown")


## Sets the kept house (and the one before it) aside, renamed with why and the time; their new
## names. Nothing more is written after a fresh house is asked for while running (``off``).
func set_aside(reason: String) -> Array:
	var out := []
	for file in [path, path + ".prev"]:
		if FileAccess.file_exists(file):
			out.append(_aside(file, reason))
	return out


# ------------------------------------------------------------------------ saving --
## Once a second (real time): a stop or a fresh house asked for by a file beside the kept one,
## and a save when one is due.
func _process(_delta: float) -> void:
	var now := Time.get_ticks_msec()
	if now < _next_look or off:
		return
	_next_look = now + 1000
	if FileAccess.file_exists(path + ".fresh"):
		DirAccess.remove_absolute(path + ".fresh")
		off = true
		var aside := set_aside("fresh")
		print("house state: a fresh house asked for (%s): the kept one set aside (%s); the world quits, to start again fresh" % [
			(path + ".fresh").get_file(), ", ".join(aside) if not aside.is_empty() else "none was kept"])
		get_tree().quit(0)
		return
	if FileAccess.file_exists(path + ".stop"):
		DirAccess.remove_absolute(path + ".stop")
		print("house state: asked to stop (%s): the world quits, the house kept first" % (path + ".stop").get_file())
		get_tree().quit(0)                         # _exit_tree keeps it
		return
	if _next_save == 0:
		_next_save = now + int(every * 1000.0)
	elif now >= _next_save:
		_next_save = now + int(every * 1000.0)
		save()


## The world quits (asked to, its window closed, --quit-after): the house is kept first.
func _exit_tree() -> void:
	if not off and world != null and path != "":
		_quitting = true
		print("house state: kept as the world quits (%s)" % ("%s, %.1f ms" % [path, float(cost["collect_ms"]) + float(cost["write_ms"])]
			if save() == "" else failed))


## Keeps the house now: its state gathered (``collect``), written whole beside the file and moved
## in place, the last one kept as PATH.prev. What it cost is kept in ``cost`` (milliseconds: the
## gathering, on the world's tick, and the writing; its size in bytes). "" or why it was not
## written.
func save() -> String:
	if off:
		return "a fresh house was asked for: nothing is kept"
	var began := Time.get_ticks_usec()
	var text := JSON.stringify(collect())
	var gathered := Time.get_ticks_usec()
	failed = _write(text)
	var done := Time.get_ticks_usec()
	var total := (done - began) / 1000.0
	cost = {"collect_ms": snappedf((gathered - began) / 1000.0, 0.001), "write_ms": snappedf((done - gathered) / 1000.0, 0.001),
		"bytes": text.length(), "max_ms": snappedf(maxf(float(cost.get("max_ms", 0.0)), total), 0.001)}
	if failed == "":
		saved_at = Time.get_unix_time_from_system()
		saves += 1
		if saves == 1 and not _quitting:
			print("house state: kept in %s (%d bytes, %.1f ms; every %d s)" % [path, text.length(), total, int(every)])
	else:
		push_warning("house state: " + failed)
	return failed


## Writes the text to PATH.tmp (owner-only), moves the file there now to PATH.prev and PATH.tmp to
## PATH; "" or why not.
func _write(text: String) -> String:
	var tmp := path + ".tmp"
	if FileAccess.file_exists(tmp):
		DirAccess.remove_absolute(tmp)                 # never written through whatever stands there
	var f := FileAccess.open(tmp, FileAccess.WRITE)
	if f == null:
		return "cannot write %s (error %d)" % [tmp, FileAccess.get_open_error()]
	if OS.get_name() != "Windows":
		FileAccess.set_unix_permissions(tmp, FileAccess.UNIX_READ_OWNER | FileAccess.UNIX_WRITE_OWNER)
	f.store_string(text)
	f.flush()
	var err := f.get_error()
	f.close()
	if err != OK:
		return "cannot write %s (error %d)" % [tmp, err]
	if FileAccess.file_exists(path):
		if FileAccess.file_exists(path + ".prev"):
			DirAccess.remove_absolute(path + ".prev")   # (rename replaces it too, but not everywhere)
		if DirAccess.rename_absolute(path, path + ".prev") != OK:
			return "cannot move %s to %s" % [path, path + ".prev"]
	if DirAccess.rename_absolute(tmp, path) != OK:
		return "cannot move %s to %s" % [tmp, path]
	return ""


## When it was last kept, for the world's hello (anyone's: no path), whether the kept places were this
## house's (``same_house``: false when it was kept in another house and set aside), and with the admin
## token (``full``) where, what was restored and skipped, and what saving costs.
func status(full: bool = false) -> Dictionary:
	var out := {"state": "off" if off else "on", "every": every, "saves": saves, "restored_from": source,
		"same_house": _same_house,
		"saved_at": saved_at if saved_at > 0.0 else null,
		"saved": (Time.get_datetime_string_from_unix_time(int(saved_at), true) + " UTC") if saved_at > 0.0 else null,
		"cost": cost.duplicate()}
	if failed != "":
		out["error"] = failed
	if full:
		out["path"] = path
		out["start"] = why
		out["restored"] = restored.duplicate(true)
		out["skipped"] = skipped.duplicate()
		out["waiting"] = _waiting.keys()
	return out


# ---------------------------------------------------------------- what is kept --
## Everything that lasts, as a JSON object (see the top of this file). Read straight from the
## world's own state: nothing is drawn or moved.
func collect() -> Dictionary:
	var w = world
	var out := {"version": VERSION, "saved_at": Time.get_unix_time_from_system(),
		"house": str(w.house.get("name", "designed")),
		"clock": {"mode": w.clock_mode, "real_start_day": w.real_start_day, "sim_seconds": w.sim_seconds,
			"first_date": w.sim_first_date, "date": w.date_string(), "day": w.day(), "seconds": w.seconds(), "tick": w.tick}}
	var layout_ids := {}
	for spec in w.layout.things:
		layout_ids[str(spec["id"])] = true
	var things := {}
	for t in w.things.values():
		if str(t.id).begins_with("clutter_"):
			continue                                   # the day's variation's own (house.gd)
		var p: Vector3 = w.thing_position(t)
		var e := {"kind": t.kind, "on": t.on, "x": C.r4(p.x), "y": C.r4(p.y), "open": t.open, "lit": t.lit, "full": t.full}
		if t.held_by != null and w.agents.has(t.held_by) and w.agents[t.held_by].kind != "visitor":
			var holder = w.agents[t.held_by]            # (a visitor's: where their hand was, never their name)
			e["held_by"] = holder.name
			e["hand"] = "both" if holder.holding == t.id and holder.left == t.id else ("left" if holder.left == t.id else "main")
		if not layout_ids.has(str(t.id)):
			e["made"] = {"id": t.id, "kind": t.kind, "size": t.size, "color": [t.color.r, t.color.g, t.color.b],
				"movable": t.movable, "food": t.food, "container": t.container, "lid": t.lid, "label": t.label,
				"light": t.light, "title": t.title, "home": t.home, "ingredient": t.ingredient, "model": t.model}
		things[str(t.id)] = e
	var gone := []
	for id in layout_ids:
		if not w.things.has(id) and not str(id).begins_with("clutter_"):
			gone.append(id)                            # eaten, cooked, used up
	out["things"] = things
	out["gone"] = gone
	var doors := {}
	for id in w.doors:
		doors[id] = {"open": bool(w.doors[id]["open"]), "locked": bool(w.doors[id].get("locked", false))}
	var lights := {}
	for id in w.lights:
		lights[id] = bool(w.lights[id]["lit"])
	var fires := {}
	var opened := {}
	for fid in w.furniture:
		if bool(w.furniture[fid].get("fire", false)):
			fires[fid] = bool(w.furniture[fid].get("lit", false))
		if bool(w.furniture[fid].get("opens", false)):
			opened[fid] = bool(w.furniture[fid].get("open", false))
	var mirrors := {}
	for id in w.mirrors:
		mirrors[id] = bool(w.mirrors[id].get("covered", false))
	out["doors"] = doors
	out["lights"] = lights
	out["fires"] = fires
	out["opened"] = opened
	out["mirrors"] = mirrors
	var bodies := {}
	for a in w.agents.values():
		if a.kind != "visitor":
			bodies[a.name] = _body(a)
	out["bodies"] = bodies
	out["pastimes"] = _pastimes()
	if w.activities != null:
		var marks := {}
		for key in w.activities.bookmarks:
			var parts := str(key).split("|", true, 1)
			if parts.size() == 2 and w.agents.has(parts[0]) and w.agents[parts[0]].kind != "visitor":
				marks[w.agents[parts[0]].name + "|" + parts[1]] = int(w.activities.bookmarks[key])
		out["activities"] = {"bookmarks": marks, "meals": w.activities._meals}
	if w.has_meta("household_life"):
		var life: Dictionary = HL.of(w)
		out["household_life"] = {"told": life["told"].duplicate(true), "next_fact": life["next_fact"].duplicate(),
			"done": life["done"].duplicate(), "counts": life["counts"].duplicate()}
	return out


## A person's or a being's lasting state: where, which way, posture and seat, asleep, whose
## names they know; a being's needs, body and battery; a person's part of their day, their plan
## from there (the routine's, behind a goal) and their greetings.
func _body(a) -> Dictionary:
	var w = world
	var known := []
	for id in a.known:
		if w.agents.has(id) and id != a.id and w.agents[id].kind != "visitor":
			known.append(w.agents[id].name)
	var b := {"kind": a.kind, "present": a.present, "x": C.r4(a.x), "y": C.r4(a.y), "heading": C.r4(a.heading),
		"posture": a.posture, "seat": a.seat, "seat_z": C.r4(a.seat_z), "asleep": a.asleep, "known": known}
	if a.kind == "being":
		b["unnamed"] = w.unnamed.has(a.id)
		b["body"] = str(a.spec.get("name", "")) if not a.spec.is_empty() else ""
		if a.needs != null:
			var needs := {}
			for key in NEEDS:
				needs[key] = C.r4(float(a.needs.get(key)))
			b["needs"] = needs
		var robot = a.senses.robot if a.senses != null else null
		if robot != null and robot.has_battery():
			b["battery"] = C.r4(robot.soc)
	var p = a.controller
	if p != null:
		b["part"] = p.current
		b["mode"] = p.mode
		b["scripted"] = p.scripted
		var plan = p.goal["saved"][0] if p.goal != null else p.plan
		b["plan"] = plan if plain(plan) else null
		b["routine"] = p.goal["saved"][1] if p.goal != null else p.routine
		b["doing"] = b["routine"] if p.goal != null else p.doing
		var greeted := {}
		for id in p.greeted:
			if w.agents.has(id) and w.agents[id].kind == "being":
				greeted[w.agents[id].name] = int(p.greeted[id])
		var introduced := []
		for id in p.introduced:
			if w.agents.has(id) and w.agents[id].kind == "being":
				introduced.append(w.agents[id].name)
		b["greeted"] = greeted
		b["introduced"] = introduced
	return b


## Whether a value is plain JSON (strings, numbers, bools, null, lists and string-keyed
## objects of them): a plan that holds anything else is not kept.
static func plain(value) -> bool:
	match typeof(value):
		TYPE_NIL, TYPE_BOOL, TYPE_INT, TYPE_FLOAT, TYPE_STRING:
			return true
		TYPE_ARRAY:
			for v in value:
				if not plain(v):
					return false
			return true
		TYPE_DICTIONARY:
			for k in value:
				if typeof(k) != TYPE_STRING or not plain(value[k]):
					return false
			return true
	return false


## The garden's and the toys' state (pastimes.gd), and the rooms and containers each being has
## explored. The feeders keep when they were filled (the world's seconds).
func _pastimes() -> Dictionary:
	var pt = world.pastimes
	var seen := {}
	for being in pt.visited:
		seen[being] = {"rooms": pt.visited[being]["rooms"].keys(), "containers": pt.visited[being]["containers"].keys()}
	return {"counts": pt.counts.duplicate(), "can": pt.can.duplicate(), "watered": pt.watered.duplicate(),
		"feeder": pt.feeder.duplicate(), "snowmen": pt.snowmen.duplicate(), "growth": pt.growth.duplicate(),
		"crops": pt.crops.duplicate(), "first_day": pt.first_day, "grew_day": pt.grew_day, "post_day": pt.post_day,
		"next_note": pt.next_note.duplicate(), "visited": seen}


# ------------------------------------------------------------------- restoring --
## A whole number kept in the file: a number as it is, anything else (a slip of a hand that edited
## it) ``fallback``: nothing in the file can stop the world from starting.
static func _int(v, fallback: int = 0) -> int:
	return int(v) if typeof(v) in [TYPE_INT, TYPE_FLOAT, TYPE_BOOL] else fallback


## A number kept in the file (as ``_int``).
static func _num(v, fallback: float = 0.0) -> float:
	return float(v) if typeof(v) in [TYPE_INT, TYPE_FLOAT, TYPE_BOOL] else fallback


## A yes or no kept in the file (as ``_int``).
static func _flag(v, fallback: bool = false) -> bool:
	return bool(v) if typeof(v) in [TYPE_BOOL, TYPE_INT, TYPE_FLOAT] else fallback


## The clock where it was (at the start of the set-up, before the house is built): a real clock's
## first day, so its day count goes on (the real days it was away pass in the garden too); a
## simulated clock's time, when it has the same first date. Otherwise the clock is the command
## line's, and the kept days and seconds move with it (``_day_shift``, ``_second_shift``).
func _keep_clock(clock: Dictionary) -> void:
	var w = world
	var kept := false
	if str(clock.get("mode", "")) == w.clock_mode:
		if w.clock_mode == "real" and clock.has("real_start_day") and _int(clock["real_start_day"]) <= w.real_start_day:
			w.real_start_day = _int(clock["real_start_day"])
			kept = true
		elif w.clock_mode == "sim" and str(clock.get("first_date", "")) == w.sim_first_date and clock.has("sim_seconds"):
			w.sim_seconds = _num(clock["sim_seconds"])
			kept = true
	if not kept:
		_day_shift = w.day() - _int(clock.get("day", w.day()))
		_second_shift = w.seconds() - _num(clock.get("seconds", w.seconds()))
		skipped.append("the clock: kept as %s, now %s: the kept days move by %d" % [clock.get("mode", "?"), w.clock_mode, _day_shift])
	restored["clock"] = {"kept": kept, "day": w.day()}


## A kept day (a bed's watering, the day the beds last grew) on the clock as it is now.
func _day(v) -> int:
	var d := _int(v, -1)
	return d + _day_shift if d >= 0 else d


## Puts back the rest of the kept house, once the world is built and its people settled by their
## day: the furniture's state, the bodies (the people where they were when their day is still at
## the same part, the beings' bodies back, as after a dropped connection: the life joins them
## again), every thing, the garden and the toys, the household's life with the being, the books'
## places; then the people believe where things are now. Prints one line of what it did.
func restore() -> void:
	if _read.is_empty():
		print("house state: kept in %s, every %d s: %s" % [path, _int(every), why if why != "" else "a fresh house"])
		return
	var data := _read
	_read = {}
	var w = world
	var bodies: Dictionary = data.get("bodies", {}) if data.get("bodies", {}) is Dictionary else {}
	var kept_in := str(data.get("house", ""))
	_same_house = kept_in == str(w.house.get("name", "designed"))
	if _same_house:
		_furniture(data)
		var resumed := _people(bodies)
		_beings(bodies)
		_doors(data, resumed)
		_things(data)
	else:
		# Another house (--home changed): its places mean nothing here. The clock, the beings (where
		# a being appears), whose names they know and the rest are kept; the garden by the ids it has.
		# The file of that house is set aside, named for it, before this house writes over it: going
		# back to that house is renaming it back, not finding its places gone.
		var aside := set_aside(_house_reason(kept_in))
		skipped.append("the places: kept in the house %s, and this is %s: the things, the doors, the lamps and where "
			% [kept_in if kept_in != "" else "?", str(w.house.get("name", "designed"))]
			+ "everyone was are as this house has them (the house kept there is set aside: %s)" % ", ".join(aside))
		restored["settled"] = w.people.size()
		_beings(bodies)
	_names(bodies)
	_garden(data.get("pastimes", {}))
	_activities(data.get("activities", {}))
	_life(data.get("household_life", {}))
	for person in w.people.values():               # they believe where things are now
		person.beliefs = {}
		person.inside = {}
		person.others = {}
		person._init_beliefs()
	for a in w.agents.values():
		w._sync_body(a, true)
	for t in w.things.values():
		w._update_thing_visual(t)
	var saved := _num(data.get("saved_at", 0.0))
	var words := "house state: kept in %s, every %d s: restored %s (saved %s, day %d): %s" % [path, _int(every),
		"from it" if source == "file" else "from " + (path + ".prev").get_file(),
		(Time.get_datetime_string_from_unix_time(_int(saved), true) + " UTC") if saved > 0.0 else "at an unknown time",
		w.day(), summary()]
	print(words)
	if why != "":
		print("house state: " + why)
	for line in skipped.slice(0, SHOWN_SKIPS):
		print("house state: skipped: " + str(line))
	if skipped.size() > SHOWN_SKIPS:
		print("house state: ... and %d more skipped (admin house_state says each)" % (skipped.size() - SHOWN_SKIPS))
	why = words.trim_prefix("house state: ") + ("; " + why if why != "" else "")


## "1 bed", "2 beds": a count and its word (``many`` when its plural is not the word and an s).
static func _count(n: int, one: String, many: String = "") -> String:
	return "%d %s" % [n, one if n == 1 else (many if many != "" else one + "s")]


## What was restored, in a few words.
func summary() -> String:
	var r := restored
	var parts := [_count(_int(r.get("things", 0)), "thing")]
	var also := []
	if _int(r.get("gone", 0)) > 0:
		also.append("%d eaten or used up" % _int(r["gone"]))
	if _int(r.get("made", 0)) > 0:
		also.append("%d made again" % _int(r["made"]))
	if _int(r.get("waiting", 0)) > 0:
		also.append("%d waiting for the library" % _int(r["waiting"]))
	if not also.is_empty():
		parts[0] += " (%s)" % ", ".join(also)
	parts.append(_count(_int(r.get("doors", 0)), "door"))
	parts.append(_count(_int(r.get("lamps", 0)), "lamp"))
	parts.append("the garden (%s as grown, %s picked, %s)" % [_count(_int(r.get("beds", 0)), "bed"),
		_count(_int(r.get("crops", 0)), "crop"), _count(_int(r.get("snowmen", 0)), "snowman", "snowmen")])
	var people := _int(r.get("people", 0)) + _int(r.get("settled", 0))
	parts.append("%d of %s where they were" % [_int(r.get("people", 0)), _count(people, "person", "people")])
	var beings: Array = r.get("beings", [])
	parts.append(("the being " + ", ".join(beings)) if not beings.is_empty() else "no being")
	if not skipped.is_empty():
		parts.append("%d skipped" % skipped.size())
	return ", ".join(parts)


## The rooms' lamps, the fires, the fridge's door and the mirrors' covers as they were (the
## doors come once the people are placed: ``_doors``).
func _furniture(data: Dictionary) -> void:
	var w = world
	var lamps := 0
	var lights = data.get("lights", {})
	if lights is Dictionary:
		for id in lights:
			if w.lights.has(id):
				w.set_light(str(id), _flag(lights[id]), null, true)
				lamps += 1
			else:
				skipped.append("the lamp %s: not in this house" % id)
	var opened = data.get("opened", {})
	if opened is Dictionary:
		for fid in opened:
			if w.opens(str(fid)):
				w.set_opened(str(fid), _flag(opened[fid]))
			else:
				skipped.append("the %s's door: not in this house" % fid)
	var mirrors = data.get("mirrors", {})
	if mirrors is Dictionary:
		for id in mirrors:
			if w.mirrors.has(id):
				w.cover_mirror(_flag(mirrors[id]), str(id))
	restored["lamps"] = lamps


## The doors as they were, open or shut (not shut on anyone standing in one), and locked only
## when the household is where it was (``resumed``): otherwise the one with the key has locked or
## unlocked it by their day. The fires likewise.
func _doors(data: Dictionary, resumed: bool) -> void:
	var w = world
	var n := 0
	var doors = data.get("doors", {})
	if doors is Dictionary:
		for id in doors:
			if not w.doors.has(id) or not (doors[id] is Dictionary):
				skipped.append("the door %s: not in this house" % id)
				continue
			var d: Dictionary = w.doors[id]
			var open := _flag(doors[id].get("open", d["open"]))
			if not open:
				for a in w.agents.values():
					if a.present and C.point_segment_distance(Vector2(a.x, a.y), d["a"], d["b"]) < a.radius:
						open = true
			w.set_door(str(id), open)
			if resumed:
				d["locked"] = _flag(doors[id].get("locked", d.get("locked", false)))
			n += 1
	restored["doors"] = n
	var fires = data.get("fires", {})
	if resumed and fires is Dictionary:
		for fid in fires:
			if w.furniture.has(fid) and _flag(w.furniture[fid].get("fire", false)):
				w.set_fire(_flag(fires[fid]), str(fid))


## The people where they were, each one whose day is still at the part it was at when the house
## was kept (a restart of a minute or two): their place, posture, seat and sleep, and their plan
## from there. Anyone else stays where their day has settled them (a household mode, a scenario
## or a part of their day that has passed is not resumed). Whether all of them were.
func _people(bodies: Dictionary) -> bool:
	var w = world
	var resumed := true
	var in_place := 0
	var settled := 0
	for person in w.people.values():
		var b = bodies.get(person.agent.name, null)
		if not (b is Dictionary):
			resumed = false
			settled += 1
			continue
		if not _same_part(b.get("part", null), person.current) or str(b.get("mode", "normal")) != "normal" \
				or _flag(b.get("scripted", false)) or person.mode != "normal":
			resumed = false
			settled += 1
			continue
		_place_body(person.agent, b)
		var plan = b.get("plan", null)
		if plan is Array:
			person.plan = plan
			person.state = {}
		person.routine = str(b.get("routine", person.routine))
		person.doing = str(b.get("doing", person.doing))
		person._was_zone = ""
		_in_place[person.agent.name] = true
		in_place += 1
	for name_ in bodies:
		if bodies[name_] is Dictionary and str(bodies[name_].get("kind", "")) == "person" and w.agent(str(name_)) == null:
			skipped.append("%s: not of this household" % name_)
	restored["people"] = in_place
	restored["settled"] = settled
	return resumed


## Whether two parts of a day ([day, index], or null) are the same.
static func _same_part(kept, now) -> bool:
	if kept == null or now == null:
		return kept == null and now == null
	if not (kept is Array) or not (now is Array) or kept.size() < 2 or now.size() < 2:
		return false
	return _int(kept[0]) == _int(now[0]) and _int(kept[1]) == _int(now[1])


## Puts a body where it was kept: present or away, its heading, its posture on its seat or bed
## (the spot of it nearest to where it was, when the piece is still in the house and that spot
## free) or on the floor, asleep or awake; on its feet or the floor at the nearest free spot.
func _place_body(a, b: Dictionary) -> void:
	var w = world
	w._set_body_present(a, _flag(b.get("present", true)))
	a.skill = null
	a.queued = null
	a.heading = C.wrap(_num(b.get("heading", a.heading)))
	a.asleep = _flag(b.get("asleep", false))
	var posture := str(b.get("posture", "standing"))
	if not POSTURES.has(posture):
		posture = "standing"
	var at := Vector2(_num(b.get("x", a.x)), _num(b.get("y", a.y)))
	var seat = b.get("seat", null)
	if seat != null and (posture == "sitting" or posture == "lying"):
		var f = w.furniture.get(str(seat), null)
		var spot = _free_spot_of(f, posture, at, a) if f != null else null
		if spot != null:
			w._seat_on(a, f, spot, posture)
			w._sync_body(a, true)
			return
		skipped.append("%s's %s: %s" % [a.name, str(seat), "not in this house" if f == null else "taken"])
	a.seat = null
	a.seat_z = 0.0
	a.posture = posture
	var p: Vector2 = w.free_spot(at.x, at.y, a.id, a.radius)
	a.x = p.x
	a.y = p.y
	w._sync_body(a, true)


## The spot of a piece of furniture to sit or lie on nearest ``at`` that no one else present is
## on (its seat, a sofa's other seats, its bed), or null.
func _free_spot_of(f: Dictionary, posture: String, at: Vector2, a):
	var spots := []
	if posture == "lying":
		if f.get("bed", null) != null:
			spots.append(f["bed"])
	else:
		if f.get("seat", null) != null:
			spots.append(f["seat"])
			spots.append_array(f.get("seats", []))
		elif f.get("bed", null) != null:
			spots.append(f["bed"])
	var best = null
	for s in spots:
		var here := Vector2(_num(s[0]), _num(s[1]))
		var taken := false
		for o in world.agents.values():
			if o != a and o.present and o.seat == f["id"] and Vector2(o.x, o.y).distance_to(here) <= 0.3:
				taken = true
		if not taken and (best == null or here.distance_to(at) < Vector2(_num(best[0]), _num(best[1])).distance_to(at)):
			best = s
	return best


## Each being's body back where it was, as it stays when the life's connection drops: in its
## body (the default one if that body file is gone), named or not yet, its place, posture, sleep,
## needs and battery. The life joins it again by its name.
func _beings(bodies: Dictionary) -> void:
	var w = world
	var back := []
	for name_ in bodies:
		var b = bodies[name_]
		if not (b is Dictionary) or str(b.get("kind", "")) != "being":
			continue
		if w.agent(str(name_)) != null:
			skipped.append("the being %s: someone of that name is already in the house" % name_)
			continue
		var unnamed := _flag(b.get("unnamed", false))
		var r: Dictionary = w.join(str(name_), "being", 0, unnamed, str(b.get("body", "")))
		if r.has("error"):
			skipped.append("the being %s's body: %s; it lives in the default one" % [name_, r["error"]])
			r = w.join(str(name_), "being", 0, unnamed, "")
		if r.has("error"):
			skipped.append("the being %s: %s" % [name_, r["error"]])
			continue
		var a = r["agent"]
		if _same_house:
			_place_body(a, b)
		var needs = b.get("needs", {})
		if a.needs != null and needs is Dictionary:
			for key in NEEDS:
				if needs.has(key):
					a.needs.set(key, clampf(_num(needs[key]), 0.0, 1.0))
		if b.has("battery"):
			w.set_needs(a.name, {"battery": _num(b["battery"])})
		back.append(str(name_))
	restored["beings"] = back


## Every thing as it was kept: those eaten or used up taken away, those the house made (a crop,
## a meal) made again, a book of the library's waiting for the library to shelve it; each put
## where it was (on its furniture, in its container, in its holder's hand, on the floor), with
## its lid, lamp and water. A container is placed before what is in it; a thing whose holder is
## not here lies where they held it.
func _things(data: Dictionary) -> void:
	var w = world
	var gone := 0
	var list = data.get("gone", [])
	if list is Array:
		for id in list:
			var t = w.things.get(str(id), null)
			if t != null and t.held_by == null:
				w._remove_thing(t)
				gone += 1
	var kept = data.get("things", {})
	if not (kept is Dictionary):
		kept = {}
	var layout_ids := {}
	for spec in w.layout.things:
		layout_ids[str(spec["id"])] = true
	var made := 0
	var todo := []
	for id in kept:
		var e = kept[id]
		if not (e is Dictionary) or str(id).begins_with("clutter_"):
			continue
		if not w.things.has(id):
			var spec = e.get("made", null)
			if spec is Dictionary and str(e.get("kind", "")) == "book" and not layout_ids.has(id):
				_waiting[id] = e                         # the library shelves it: then it is put back
				continue
			if not (spec is Dictionary):
				skipped.append("the %s %s: not in this house" % [e.get("kind", "thing"), id])
				continue
			var t = w._make_thing(_made_spec(str(id), spec, e))
			w._settle_thing(t)
			made += 1
		elif str(w.things[id].kind) != str(e.get("kind", w.things[id].kind)):
			skipped.append("%s: a %s here, not a %s" % [id, w.things[id].kind, e.get("kind", "")])
			continue
		todo.append(str(id))
	var placed := {}
	for _pass in 10:                                   # containers first, then what is in them
		var later := []
		for id in todo:
			var on := str(kept[id].get("on", ""))
			if kept[id].get("held_by", null) == null and on != id and todo.has(on) and not placed.has(on):
				later.append(id)
				continue
			place(w.things[id], kept[id])
			placed[id] = true
		todo = later
		if todo.is_empty():
			break
	for id in todo:                                    # (a container in a container in ...: as they are)
		place(w.things[id], kept[id])
		placed[id] = true
	for t in w.things.values():
		if str(t.kind) == "meal" and w.activities != null:
			var n := str(t.id).trim_prefix("meal")
			if n.is_valid_int():
				w.activities._meals = maxi(w.activities._meals, n.to_int())
	restored["things"] = placed.size()
	restored["gone"] = gone
	restored["made"] = made
	restored["waiting"] = _waiting.size()


## The description a thing the house made is made again from (world.gd _make_thing), from what was
## kept of it, each value of its own type (a slip of a hand that edited the file cannot stop it);
## on the floor where it was until it is put back.
func _made_spec(id: String, spec: Dictionary, e: Dictionary) -> Dictionary:
	var c = spec.get("color", null)
	var color := [_num(c[0], 0.5), _num(c[1], 0.5), _num(c[2], 0.5)] if c is Array and c.size() >= 3 else [0.5, 0.5, 0.5]
	return {"id": id, "kind": str(spec.get("kind", e.get("kind", "thing"))), "on": "floor",
		"at": [_num(e.get("x", 0.0)), _num(e.get("y", 0.0))], "size": _num(spec.get("size", 0.1), 0.1), "color": color,
		"movable": _flag(spec.get("movable", true), true), "food": _num(spec.get("food", 0.0)),
		"container": _flag(spec.get("container", false)), "lid": _flag(spec.get("lid", false)),
		"open": _flag(e.get("open", true), true), "label": str(spec.get("label", "")), "light": _num(spec.get("light", 0.0)),
		"lit": _flag(e.get("lit", false)), "title": str(spec.get("title", "")), "home": str(spec.get("home", "")),
		"ingredient": _num(spec.get("ingredient", 0.0)), "model": str(spec.get("model", ""))}


## Puts one thing where its kept entry says (see ``_things``); "" or why it stayed where the
## house has it.
func place(t, e: Dictionary) -> String:
	var w = world
	_let_go(t)
	var at := Vector2(_num(e.get("x", t.x)), _num(e.get("y", t.y)))
	var holder_name = e.get("held_by", null)
	var on := str(e.get("on", "floor")) if e.get("on", null) != null else "floor"
	var said := ""
	if holder_name != null:
		# In the hand of a being, or of a person put back where they were; anyone else's (a visitor,
		# a person their day has moved on) lies where they held it.
		var holder = w.agent(str(holder_name))
		if holder != null and holder.present and (holder.kind == "being" or _in_place.has(holder.name)) \
				and _into_hand(t, holder, str(e.get("hand", "main"))):
			_state(t, e)
			return ""
		w._place_on_floor(t, at.x, at.y)
	elif w.furniture.has(on):
		w.put_on(t, w.furniture[on], at)
	elif w.things.has(on) and on != t.id and w.things[on].container:
		w.put_in(t, w.things[on])
	elif on == "floor":
		w._place_on_floor(t, at.x, at.y)
	else:
		said = "the %s %s: it was on %s, which this house has not" % [t.kind, t.id, on]
		skipped.append(said)
	_state(t, e)
	return said


## A thing's lid, lamp and water as kept, drawn so.
func _state(t, e: Dictionary) -> void:
	t.open = _flag(e.get("open", t.open))
	t.lit = _flag(e.get("lit", t.lit))
	t.full = _flag(e.get("full", t.full))
	world._update_thing_visual(t)


## Out of any hand that holds it now.
func _let_go(t) -> void:
	var w = world
	if t.held_by != null and w.agents.has(t.held_by):
		var holder = w.agents[t.held_by]
		if holder.holding == t.id:
			holder.holding = null
		if holder.left == t.id:
			holder.left = null
		w.skills.settle_hands(holder)
	t.held_by = null


## Puts a thing in a body's hand (its main one, its second, or both), when that hand is free;
## whether it did.
func _into_hand(t, a, hand: String) -> bool:
	if hand == "left" and a.left == null and not a.spec.is_empty():
		a.left = t.id
	elif hand == "both" and a.holding == null and a.left == null and not a.spec.is_empty():
		a.holding = t.id
		a.left = t.id
	elif a.holding == null:
		a.holding = t.id
	else:
		return false
	t.held_by = a.id
	t.on = null
	return true


## A thing the house made after the start (the library's books): put back where it was kept, if
## it was (world.gd _settle_thing calls this).
func made(t) -> void:
	if not _waiting.has(t.id):
		return
	var e: Dictionary = _waiting[t.id]
	_waiting.erase(t.id)
	place(t, e)


## Whose names each body knows (never forgets one it knew at the start), and each person's
## greeting and introduction of each being.
func _names(bodies: Dictionary) -> void:
	var w = world
	for name_ in bodies:
		var b = bodies[name_]
		var a = w.agent(str(name_))
		if a == null or not (b is Dictionary):
			continue
		var known = b.get("known", [])
		if known is Array:
			for other in known:
				var o = w.agent(str(other))
				if o != null:
					a.known[o.id] = true
		var p = a.controller
		if p == null:
			continue
		var greeted = b.get("greeted", {})
		if greeted is Dictionary:
			for other in greeted:
				var o2 = w.agent(str(other))
				if o2 != null:
					p.greeted[o2.id] = _day(greeted[other])
		var introduced = b.get("introduced", [])
		if introduced is Array:
			for other in introduced:
				var o3 = w.agent(str(other))
				if o3 != null:
					p.introduced[o3.id] = true


## The garden and the toys as kept (pastimes.gd), for the furniture and things this house has;
## each bed, sandbox and toy drawn as it is.
func _garden(kept) -> void:
	if not (kept is Dictionary):
		return
	var w = world
	var pt = w.pastimes
	pt.counts = _ids(kept.get("counts", {}), "counts", true)
	pt.can = _ids(kept.get("can", {}), "watering can", true)
	pt.growth = _ids(kept.get("growth", {}), "growth", false)
	pt.crops = _ids(kept.get("crops", {}), "crops", true)
	pt.snowmen = _ids(kept.get("snowmen", {}), "snowman", true)
	pt.next_note = _ids(kept.get("next_note", {}), "piano", true)
	var watered := _ids(kept.get("watered", {}), "watered", true)
	for id in watered:
		watered[id] = _day(watered[id])
	pt.watered = watered
	var feeder := _ids(kept.get("feeder", {}), "bird feeder", false)
	for id in feeder:
		feeder[id] = _num(feeder[id]) + _second_shift
	pt.feeder = feeder
	pt.first_day = _day(kept.get("first_day", -1))
	pt.grew_day = _day(kept.get("grew_day", -1))
	pt.post_day = _day(kept.get("post_day", 0)) if _int(kept.get("post_day", 0)) > 0 else 0
	var seen = kept.get("visited", {})
	if seen is Dictionary:
		for being in seen:
			if not (seen[being] is Dictionary):
				continue
			var rooms := {}
			var containers := {}
			var kept_rooms = seen[being].get("rooms", [])
			var kept_containers = seen[being].get("containers", [])
			for room in kept_rooms if kept_rooms is Array else []:
				rooms[str(room)] = true
			for c in kept_containers if kept_containers is Array else []:
				containers[str(c)] = true
			pt.visited[str(being)] = {"rooms": rooms, "containers": containers}
	var beds := 0
	for fid in w.layout.furniture_order:
		var kind := str(w.furniture[fid]["kind"])
		if kind in Pastimes.BEDS or kind == "sandbox":
			pt._draw_furniture(fid)
			beds += 1 if kind in Pastimes.BEDS and pt.growth.has(fid) else 0
	for t in w.things.values():
		if str(t.kind) in ["blocks", "paper", "puzzle"]:
			pt._draw_thing(t)
	var crops := 0
	for id in pt.crops:
		crops += _int(pt.crops[id])
	restored["beds"] = beds
	restored["crops"] = crops
	restored["snowmen"] = pt.snowmen.size()


## A kept table by id, for the ids this house has (furniture or things), its values whole numbers
## (``whole``) or not; the rest skipped and said.
func _ids(kept, what: String, whole: bool) -> Dictionary:
	var out := {}
	if not (kept is Dictionary):
		return out
	for id in kept:
		if world.furniture.has(id) or world.things.has(id) or _waiting.has(id):
			out[str(id)] = _int(kept[id]) if whole else _num(kept[id])
		else:
			skipped.append("%s of %s: not in this house" % [what, id])
	return out


## Where each being is in each book (its bookmarks), by its name.
func _activities(kept) -> void:
	var w = world
	if not (kept is Dictionary) or w.activities == null:
		return
	var marks = kept.get("bookmarks", {})
	if marks is Dictionary:
		for key in marks:
			var parts := str(key).split("|", true, 1)
			var a = w.agent(parts[0]) if parts.size() == 2 else null
			if a != null:
				w.activities.bookmarks[a.id + "|" + parts[1]] = _int(marks[key])
	w.activities._meals = maxi(w.activities._meals, _int(kept.get("meals", 0)))


## What the household has told the being, and asked of it, as kept (household_life.gd): told in
## order, each person's next thing to tell, what each did which day, and the counts.
func _life(kept) -> void:
	if not (kept is Dictionary) or kept.is_empty():
		return
	var life: Dictionary = HL.of(world)
	var told = kept.get("told", [])
	if told is Array:
		var list := []
		for entry in told:
			if entry is Dictionary:
				var e: Dictionary = entry.duplicate(true)
				e["day"] = _day(e.get("day", 0))
				e["tick"] = 0
				list.append(e)
		life["told"] = list
	var next_fact = kept.get("next_fact", {})
	if next_fact is Dictionary:
		for who in next_fact:
			life["next_fact"][str(who)] = _int(next_fact[who])
	var done = kept.get("done", {})
	if done is Dictionary:
		for key in done:
			life["done"][str(key)] = _day(done[key])
	var counts = kept.get("counts", {})
	if counts is Dictionary:
		for key in counts:
			life["counts"][str(key)] = _int(counts[key])
