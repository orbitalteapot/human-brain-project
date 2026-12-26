# World snapshots: the world's global state, recorded so a research session can be watched
# again (scripts/replay.gd, brain/research/replay.py). The format is world/snapshots.py's,
# byte for byte the same meaning: segments of JSON lines in gzip members, an index.jsonl,
# positions in centimetres, angles in milliradians. Started from main.gd with
#
#   --snapshots DIR [--snapshots-rate 5] [--snapshots-when always|session] [--snapshots-max-gb 20]
#
# "always" (the default) records whenever the world runs; "session" only while a research
# session is open. The life tells it when sessions begin and end through the admin message
#   {"type": "snapshots", "op": "begin"|"end"|"status", "session": id, "token": T}
# ("end" answers with the segments it sealed, their SHA-256, which the life writes into the
# research record). It reads the world through its own state, never changes it.
#
# The being's token may begin sessions too (net_join.gd BEING_MAY), within bounds the
# owner's admin token does not have (world/snapshots.py's, the same): at most
# BEING_BEGINS_PER_HOUR begun in any hour, BEING_OPEN_SESSIONS open at once, and none
# while the folder's segments hold --snapshots-max-gb (20) or more. Each begin seals a
# segment and starts a file: without them, a being's code beginning session after session
# would fill the world PC's disk with files.
extends Node

const C = preload("res://scripts/consts.gd")
const Being = preload("res://scripts/being.gd")
const FORMAT := "hbp-world-snapshots"
const VERSION := 1
const SUFFIX := ".jsonl.gz"
const INDEX := "index.jsonl"

var world
var directory := ""
var rate := 5.0
var mode := "always"
var every := 1
var keyframe_every := 60.0
var flush_every := 5.0
var rotate_every := 3600.0
var open_sessions: Array = []
var sealed: Array = []
var frames_written := 0
var _session_segments: Dictionary = {}   # session id -> [segment info]
var _returned: Dictionary = {}           # file name -> true: already given to the life
var _file: FileAccess = null
var _hash: HashingContext = null
var _seg: Dictionary = {}
var _buffer := PackedStringArray()
var _flushed_at := 0
var _previous = null
var _last_key := 0                       # the frame count at the last keyframe
var _house := {}
var _house_key := ""
var _closed := false
const BEING_BEGINS_PER_HOUR := 20
const BEING_OPEN_SESSIONS := 4
var max_bytes := 20 * 1024 * 1024 * 1024       # the folder's segments, past which the being begins none
var _being_begins: Array = []            # when (msec) the being's token began a session, in the last hour
var _by_being: Dictionary = {}           # session id -> true: begun with the being's token, open


## Starts recording from the command line's options: the folder (a relative path is the
## caller's, not Godot's project folder), the rate in frames per second of world time (a
## frame every ``every`` ticks) and when to record. It records on the world's ``ticked``
## signal, after each tick's step.
func setup(the_world, args: Dictionary) -> Node:
	world = the_world
	name = "Snapshots"
	directory = str(args.get("snapshots", "snapshots"))
	if not directory.begins_with("/") and not directory.begins_with("res://") and not directory.begins_with("user://"):
		var here := OS.get_environment("PWD")              # Godot works in the project folder; the path is the caller's
		directory = (here if here != "" else ProjectSettings.globalize_path("res://")).path_join(directory)
	directory = ProjectSettings.globalize_path(directory)
	rate = maxf(0.1, float(args.get("snapshots_rate", 5.0)))
	mode = str(args.get("snapshots_when", "always"))
	if mode != "session":
		mode = "always"
	every = maxi(1, roundi(1.0 / (rate * C.TICK_SECONDS)))
	max_bytes = int(maxf(float(args.get("snapshots_max_gb", 20.0)), 0.0) * 1024.0 * 1024.0 * 1024.0)
	DirAccess.make_dir_recursive_absolute(directory)
	_house = _house_of()
	world.ticked.connect(_on_tick)
	print("snapshots: %s, %s frames a second of world time, %s" % [directory, str(rate),
		"always" if mode == "always" else "while a research session is open"])
	return self


## Whether frames are being written now: always, or while a research session is open.
func recording() -> bool:
	return mode == "always" or not open_sessions.is_empty()


# -------------------------------------------------------------------- the state --
## A position in metres as whole centimetres, as the format keeps it.
static func qp(v: float) -> int:
	return roundi(v * 100.0)


## An angle as whole milliradians in -PI..PI, as the format keeps it.
static func qa(v: float) -> int:
	return roundi(atan2(sin(v), cos(v)) * 1000.0)


## A colour as [r, g, b] rounded to 0.01.
static func rgb(c: Color) -> Array:
	return [snappedf(c.r, 0.01), snappedf(c.g, 0.01), snappedf(c.b, 0.01)]


## A short name for a day's variation (house, seed, day, level and a hash of the whole), as
## world/snapshots.py makes it: a change of key starts a new segment. "" for none.
static func variation_key(variation) -> String:
	if variation == null or (variation is Dictionary and variation.is_empty()):
		return ""
	if variation is Dictionary:
		var parts := []
		for k in ["house", "seed", "day", "level"]:
			if variation.get(k) != null:
				var v = variation[k]
				parts.append(str(int(v)) if (v is float and v == floor(v)) else str(v))
		parts.append(JSON.stringify(variation).sha256_text().substr(0, 8))
		return ":".join(parts)
	return str(variation)


## Which house (the designed one or an imported home, scripts/house.gd's world.house) and
## today's variation, if it is varied.
func _house_of() -> Dictionary:
	var h: Dictionary = world.house if world.house is Dictionary else {}
	var data: Dictionary = world.layout.data
	var variation = h.get("variation", data.get("variation", null))
	if variation is Dictionary and variation.is_empty():
		variation = null
	var path := str(h.get("dir", "res://data")).path_join("house.json")
	return {"name": str(h.get("name", data.get("name", "designed"))),
		"hash": FileAccess.get_file_as_string(path).sha256_text(), "day": h.get("day", -1),
		"variation": variation, "key": variation_key(variation)}


## The house from above, in world/place.py Place.to_dict's shape.
func plan() -> Dictionary:
	var layout = world.layout
	var walls := []
	for p in layout.pieces:
		if p["kind"] in ["wall", "fence", "window"]:
			walls.append({"id": p["id"], "a": [p["a"].x, p["a"].y], "b": [p["b"].x, p["b"].y], "kind": p["kind"]})
	var doors := []
	for id in layout.doors:
		var d: Dictionary = layout.doors[id]
		doors.append({"id": id, "a": [d["a"].x, d["a"].y], "b": [d["b"].x, d["b"].y], "color": rgb(d["color"])})
	var mirrors := []
	for id in layout.mirrors:
		var m: Dictionary = layout.mirrors[id]
		mirrors.append({"id": id, "a": [m["a"].x, m["a"].y], "b": [m["b"].x, m["b"].y], "z0": m["z0"], "z1": m["z1"]})
	var furniture := []
	for id in layout.furniture_order:
		var f: Dictionary = layout.furniture[id]
		furniture.append({"id": id, "kind": f["kind"], "boxes": f["boxes"], "color": f.get("color", [0.5, 0.4, 0.3])})
	var zones := []
	for z in layout.zones:
		zones.append({"name": z["name"], "rect": z["rect"], "indoor": bool(z.get("indoor", true)),
			"floor": z.get("floor_color", [0.62, 0.48, 0.32])})
	return {"walls": walls, "doors": doors, "mirrors": mirrors, "furniture": furniture, "zones": zones,
		"bounds": layout.bounds}


## The world's state for one frame: the clock, day, sun, rain and season (``env``), and each
## body, thing, door, mirror, light and player of films or music, with positions and angles
## quantised (``qp``, ``qa``). Read only: nothing in the world changes.
func state() -> Dictionary:
	var tick: int = world.tick
	var env := {"clock": int(round(fmod(world.seconds(), 86400.0))) % 86400, "day": world.day(),
		"sun": roundi(world.sun() * 100.0), "rain": world.raining(), "var": _house_key}
	env.merge(world.season_state())              # a world with a date: snow, the air, the flag
	var bodies := {}
	for a in world.agents.values():
		var doing := ""
		if a.controller != null:
			doing = str(a.controller.doing)
		bodies[a.id] = {"name": a.name, "kind": a.kind, "present": a.present, "x": qp(a.x), "y": qp(a.y),
			"z": qp(a.base_z()), "h": qa(a.heading), "gy": qa(a.gaze_yaw), "gp": qa(a.gaze_pitch), "pose": a.posture,
			"asleep": a.asleep, "hold": a.holding, "say": a.speaking_until >= tick, "gest": a.gesture,
			"at": a.gesture_target if a.gesture != "" else null,
			"zone": world.layout.zone_at(Vector2(a.x, a.y)) if a.present else "away",
			"doing": doing, "height": qp(a.height), "color": rgb(a.color)}
		var look: Dictionary = Being.shown(a)              # the being's look (scripts/being.gd)
		if not look.is_empty():
			bodies[a.id]["look"] = look.duplicate(true)
		if not a.spec.is_empty():                       # API 3: the skill under way (docs/body.md)
			bodies[a.id]["skill"] = str(a.skill["verb"]) if a.skill != null else ""
		if a.senses != null and a.senses.robot != null and a.senses.robot.has_battery():
			bodies[a.id]["bat"] = roundi(float(a.senses.robot.soc) * 100.0)   # API 3: its battery, %
	var things := {}
	var lights := {}
	for t in world.things.values():
		var p: Vector3 = world.thing_position(t)
		var hidden: bool = world.shut_away(t)          # in a shut box or a shut fridge
		var entry := {"kind": t.kind, "x": qp(p.x), "y": qp(p.y), "z": qp(p.z), "on": t.on, "by": t.held_by,
			"open": t.open, "lit": t.lit, "full": t.full, "hidden": hidden, "color": rgb(t.color)}
		if t.node != null and t.held_by == null and not world.things.has(str(t.on)):
			var q: Quaternion = (t.node as Node3D).global_transform.basis.get_rotation_quaternion()
			entry["q"] = [snappedf(q.x, 0.02), snappedf(q.y, 0.02), snappedf(q.z, 0.02), snappedf(q.w, 0.02)]
		things[t.id] = entry
		if t.light > 0.0:
			lights[t.id] = {"kind": "lamp", "on": t.lit}
	for fid in world.furniture:
		if bool(world.furniture[fid].get("fire", false)):
			lights[fid] = {"kind": "fire", "on": bool(world.furniture[fid].get("lit", false))}
	for id in world.lights:                      # the rooms' lamps
		lights[id] = {"kind": str(world.lights[id]["kind"]), "on": bool(world.lights[id]["lit"])}
	var doors := {}
	for d in world.doors:
		doors[d] = {"open": bool(world.doors[d]["open"]), "locked": bool(world.doors[d]["locked"])}
	var mirrors := {}
	for m in world.mirrors:
		mirrors[m] = {"covered": bool(world.mirrors[m]["covered"])}
	var media := {}
	if world.activities != null:
		for group in [["screens", "screen"], ["radios", "radio"]]:
			var players: Dictionary = world.activities.get(group[0])
			for id in players:
				var pl: Dictionary = players[id]
				media[id] = {"kind": group[1], "item": str(pl.get("item", "")), "title": str(pl.get("title", "")),
					"playing": bool(pl.get("playing", false)), "pos": int(float(pl.get("position", 0.0)))}
	return {"env": env, "bodies": bodies, "things": things, "doors": doors, "mirrors": mirrors, "lights": lights,
		"media": media}


## What changed from one frame's state to the next: in each category, the records that are
## new, the fields of a record that changed (a field gone is null), and the records gone
## (null). ``env`` lists only its changed keys.
static func diff(before, now: Dictionary) -> Dictionary:
	var out := {}
	var old_all: Dictionary = before if before is Dictionary else {}
	for category in now:
		var old: Dictionary = old_all.get(category, {})
		var entries: Dictionary = now[category]
		if category == "env":
			var changed := {}
			for k in entries:
				if not old.has(k) or old[k] != entries[k]:
					changed[k] = entries[k]
			if not changed.is_empty():
				out[category] = changed
			continue
		var changes := {}
		for key in entries:
			var record: Dictionary = entries[key]
			if not old.has(key):
				changes[key] = record
				continue
			var previous: Dictionary = old[key]
			var fields := {}
			for f in record:
				if not previous.has(f) or typeof(previous[f]) != typeof(record[f]) or previous[f] != record[f]:
					fields[f] = record[f]
			for f in previous:
				if not record.has(f):
					fields[f] = null
			if not fields.is_empty():
				changes[key] = fields
		for key in old:
			if not entries.has(key):
				changes[key] = null
		if not changes.is_empty():
			out[category] = changes
	return out


# -------------------------------------------------------------------- writing --
## On a tick that falls on the rate, while recording: writes a frame, with the house as it
## is today when a new day has varied it.
func _on_tick(tick: int) -> void:
	if _closed or not recording() or tick % every != 0:
		return
	var house := _house_of() if world.house.get("day", -1) != _house.get("day", -1) else _house   # a new day's variation
	record(tick, state(), house)


## Writes one frame. A keyframe (the whole state) starts each segment and comes every
## ``keyframe_every`` seconds of frames; the frames between carry only the ``diff`` from the
## frame before. A segment is sealed and a new one begun when the house's variation changes
## or the segment is ``rotate_every`` seconds old.
func record(tick: int, s: Dictionary, house: Dictionary = {}) -> void:
	var t := Time.get_unix_time_from_system()
	if not house.is_empty() and str(house.get("key", "")) != _house_key and _file != null:
		_seal()
	if not house.is_empty():
		_house = house
		_house_key = str(house.get("key", ""))
		s["env"]["var"] = _house_key
	if _file != null and t - float(_seg["t0"]) >= rotate_every:
		_seal()
	if _file == null:
		_open(tick, t)
	var line := {}
	if int(_seg["frames"]) == 0 or int(_seg["frames"]) - _last_key >= maxi(1, roundi(keyframe_every * rate)):
		line = {"k": "key", "n": tick, "t": snappedf(t, 0.001), "s": s}
		_last_key = int(_seg["frames"])
		_seg["keyframes"] = int(_seg["keyframes"]) + 1
	else:
		line = {"k": "d", "n": tick, "t": snappedf(t, 0.001), "s": diff(_previous, s)}
	_previous = s
	_seg["frames"] = int(_seg["frames"]) + 1
	if _seg["first_tick"] == null:
		_seg["first_tick"] = tick
		_seg["t0"] = snappedf(t, 0.001)
	_seg["last_tick"] = tick
	_seg["t1"] = snappedf(t, 0.001)
	frames_written += 1
	_write(line)


## Begins a new segment file, named by the time and tick it begins at, with a head line
## saying the format, the rates, the open sessions, the house and its plan.
func _open(tick: int, t: float) -> void:
	var stamp := Time.get_datetime_string_from_unix_time(int(t)).replace("-", "").replace(":", "").replace("T", "-")
	var stem := "snap-%s-t%d" % [stamp, tick]
	var file_name := stem + SUFFIX
	var n := 1
	while FileAccess.file_exists(directory.path_join(file_name)):
		n += 1
		file_name = "%s-%d%s" % [stem, n, SUFFIX]
	_file = FileAccess.open(directory.path_join(file_name), FileAccess.WRITE)
	if _file == null:
		push_error("snapshots: cannot write %s" % directory.path_join(file_name))
		_closed = true
		return
	_hash = HashingContext.new()
	_hash.start(HashingContext.HASH_SHA256)
	_seg = {"file": file_name, "path": directory.path_join(file_name), "frames": 0, "keyframes": 0, "first_tick": null,
		"last_tick": null, "t0": snappedf(t, 0.001), "t1": null, "bytes": 0, "sessions": open_sessions.duplicate()}
	_previous = null
	_last_key = 0
	_buffer = PackedStringArray()
	_flushed_at = Time.get_ticks_msec()
	_write({"k": "head", "format": FORMAT, "version": VERSION, "world": "realistic", "rate": rate,
		"tick_seconds": C.TICK_SECONDS, "q": {"pos": 0.01, "angle": 0.001, "clock": 1.0},
		"keyframe_every": keyframe_every, "started": snappedf(t, 0.001), "tick": tick,
		"sessions": open_sessions.duplicate(), "house": {"name": _house.get("name", ""), "hash": _house.get("hash", "")},
		"variation": _house.get("variation", null), "plan": plan()}, true)


## Queues a line for the segment; the queue goes to the file as one gzip member (``_flush``)
## every ``flush_every`` seconds, at 2000 lines, or when forced.
func _write(line: Dictionary, force: bool = false) -> void:
	if _file == null:
		return
	_buffer.append(JSON.stringify(line, "", false))
	if force or Time.get_ticks_msec() - _flushed_at >= int(flush_every * 1000.0) or _buffer.size() >= 2000:
		_flush()


## Writes the queued lines as one gzip member (a reader can read up to the last whole member
## of a segment still being written), and adds it to the segment's SHA-256.
func _flush() -> void:
	if _file == null or _buffer.is_empty():
		return
	var member := ("\n".join(_buffer) + "\n").to_utf8_buffer().compress(FileAccess.COMPRESSION_GZIP)
	_file.store_buffer(member)
	_file.flush()
	_hash.update(member)
	_seg["bytes"] = int(_seg["bytes"]) + member.size()
	_buffer = PackedStringArray()
	_flushed_at = Time.get_ticks_msec()


## Ends the segment: an end line, the file closed, and its record (SHA-256, size, frames,
## ticks, times, sessions) appended to index.jsonl and kept for each session it holds. {}
## when no segment is open.
func _seal() -> Dictionary:
	if _file == null:
		return {}
	var t := Time.get_unix_time_from_system()
	_write({"k": "end", "n": _seg["last_tick"], "t": snappedf(t, 0.001), "frames": _seg["frames"]}, true)
	_file.close()
	_file = null
	var sessions: Array = _seg["sessions"].duplicate()
	sessions.sort()
	var info := {"file": _seg["file"], "path": _seg["path"], "sha256": _hash.finish().hex_encode(),
		"bytes": _seg["bytes"], "frames": _seg["frames"], "keyframes": _seg["keyframes"],
		"first_tick": _seg["first_tick"], "last_tick": _seg["last_tick"], "t0": _seg["t0"], "t1": _seg["t1"],
		"sessions": sessions, "world": "realistic", "format": FORMAT, "version": VERSION, "sealed": snappedf(t, 0.001)}
	var index_path := directory.path_join(INDEX)
	var index := FileAccess.open(index_path, FileAccess.READ_WRITE) if FileAccess.file_exists(index_path) \
		else FileAccess.open(index_path, FileAccess.WRITE)
	if index != null:
		index.seek_end()
		index.store_string(JSON.stringify(info, "", false) + "\n")
		index.close()
	sealed.append(info)
	for sid in sessions:
		if not _session_segments.has(sid):
			_session_segments[sid] = []
		_session_segments[sid].append(info)
	_seg = {}
	return info


## A research session begins: the open segment is sealed, so each segment's sessions are
## known when it begins. One the being's token begins (``by_being``) is refused, {"error":
## why}, past its bounds (``being_refusal``).
func begin_session(sid: String, by_being: bool = false) -> Dictionary:
	if not open_sessions.has(sid):
		if by_being:
			var why := being_refusal()
			if why != "":
				return {"error": why, "session": sid}
			_being_begins.append(Time.get_ticks_msec())
			_by_being[sid] = true
		_seal()
		open_sessions.append(sid)
		if not _session_segments.has(sid):
			_session_segments[sid] = []
	return {"recording": recording(), "session": sid}


## Why the being's token may not begin a session now, or "": it began BEING_BEGINS_PER_HOUR
## in the last hour, has BEING_OPEN_SESSIONS open, or the folder's segments hold max_bytes.
func being_refusal() -> String:
	var now := Time.get_ticks_msec()
	_being_begins = _being_begins.filter(func(at): return now - int(at) < 3600 * 1000)
	if _being_begins.size() >= BEING_BEGINS_PER_HOUR:
		return "the being's token began %d research sessions in the last hour: no more until an hour has passed since the first (the owner's admin token is not bounded)" % _being_begins.size()
	if _by_being.size() >= BEING_OPEN_SESSIONS:
		return "the being's token has %d research sessions open: one must end first" % _by_being.size()
	var held := folder_bytes()
	if held >= max_bytes:
		return "the snapshots folder holds %.1f GB, at its bound (%.1f GB, --snapshots-max-gb): the being's token begins no session until there is room" % [
			held / 1073741824.0, max_bytes / 1073741824.0]
	return ""


## The bytes the folder's segments hold (every *.jsonl.gz in it, this run's and earlier ones).
func folder_bytes() -> int:
	var total := 0
	var dir := DirAccess.open(directory)
	if dir == null:
		return 0
	for file in dir.get_files():
		if file.ends_with(SUFFIX):
			var f := FileAccess.open(directory.path_join(file), FileAccess.READ)
			if f != null:
				total += f.get_length()
	return total


## A research session ends: a line marks the end in the open segment, which is sealed, and
## the segments that held the session and were not given out before are returned (the life
## writes them into the research record).
func end_session(sid: String) -> Array:
	if _file != null and _seg["sessions"].has(sid):
		_buffer.append(JSON.stringify({"k": "session", "n": _seg["last_tick"],
			"t": snappedf(Time.get_unix_time_from_system(), 0.001), "end": sid}, "", false))
	_seal()
	open_sessions.erase(sid)
	_by_being.erase(sid)
	var out := []
	for info in _session_segments.get(sid, []):
		if not _returned.has(info["file"]):
			_returned[info["file"]] = true
			out.append(info)
	_session_segments.erase(sid)
	return out


## What it is doing, for the admin "snapshots" status: the folder, mode, rate, whether it is
## recording, the sessions open, the segment being written and how much has been written.
func status() -> Dictionary:
	return {"directory": directory, "mode": mode, "rate": rate, "recording": recording(), "sessions": open_sessions,
		"segment": _seg.get("file", null), "frames": _seg.get("frames", 0), "sealed": sealed.size(),
		"frames_written": frames_written}


## The net server's "snapshots" admin message; ``by_being``: sent with the being's token, not
## the owner's (``begin_session``'s bounds).
func admin(m: Dictionary, by_being: bool = false) -> Dictionary:
	match str(m.get("op", "status")):
		"begin":
			return begin_session(str(m.get("session", "")), by_being)
		"end":
			return {"sealed": end_session(str(m.get("session", "")))}
		_:
			return status()


## Seals the open segment and stops; the segments sealed in this run.
func close() -> Array:
	if not _closed:
		_seal()
		_closed = true
	return sealed


## Seals the open segment when the node is freed, leaves the tree, or the window is closed,
## so a segment is never left without its end and its index entry.
func _notification(what: int) -> void:
	if what == NOTIFICATION_PREDELETE or what == NOTIFICATION_EXIT_TREE or what == NOTIFICATION_WM_CLOSE_REQUEST:
		close()
