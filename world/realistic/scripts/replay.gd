# The 3D replay: a research session watched again, from any angle. It builds the house as the
# world does (layout, builder, sky), then plays the world snapshots (scripts/snapshots.gd,
# world/snapshots.py) with the same avatars, a free camera and cameras that follow a body.
#
#   godot --path world/realistic -- --replay DIR [--from T --to T] [--speed X] [--session ID]
#        [--record RESEARCH_DIR] [--camera free|eyes|third|top] [--placeholders] [--quality low|...]
#
# DIR: a folder of snapshot segments (the world's --snapshots folder), or what
# "python -m brain.research.replay SESSION --bundle DIR" writes (the session's segments and
# timeline.json: the words heard and said, and the markers, shown as subtitles and on the
# timeline). --record reads the words and markers from a research record folder instead.
# T: seconds from the start ("90"), a UTC time of day ("14:02:30"), or Unix seconds.
#
#   Space pause/play   Left/Right a frame (Shift: 5 s)   Up/Down speed x2 / /2   Home/End
#   1 free camera (WASD, Q/E down/up, right mouse drag or I/J/K/L to look, Shift faster)
#   2 its eyes   3 third person   4 from above   Tab next body to follow   click the timeline to seek
#   F1 help.  Test options: --replay-log (prints progress), --shot PNG --shot-at T (then quits).
extends Node3D

const C = preload("res://scripts/consts.gd")
const Layout = preload("res://scripts/layout.gd")
const House = preload("res://scripts/house.gd")
const V = preload("res://scripts/variation.gd")
const Builder = preload("res://scripts/builder.gd")
const Assets = preload("res://scripts/assets.gd")
const Props = preload("res://scripts/props.gd")
const Humanoid = preload("res://scripts/humanoid.gd")
const SkyScript = preload("res://scripts/sky.gd")
const Seasons = preload("res://scripts/seasons.gd")
const Eyes = preload("res://scripts/eyes.gd")
const M = preload("res://scripts/model.gd")
const SUFFIX := ".jsonl.gz"
const CAMERA_SLOT := 7                 # the replay's own camera: a view slot no body uses

var args: Dictionary = {}
var layout
var assets
var builder
var sky
var head: Dictionary = {}
var frames: Array = []                 # [{t, n, k: "key"|"d", s}] in time order
var keys: Array = []                   # indices of keyframes
var files: Array = []
var words: Array = []                  # [{t (Unix), kind, who, to, text}]
var markers: Array = []                # [{t (Unix), n, label, note}]
var events: Array = []
var t_start := 0.0                     # Unix time at offset 0
var t_end := 0.0
var cur := 0.0                         # seconds from t_start
var index := -1                        # the frame shown
var state: Dictionary = {}
var playing := true
var speed := 1.0
var bodies: Dictionary = {}            # body id -> Humanoid
var thing_nodes: Dictionary = {}
var last_pos: Dictionary = {}          # body id -> [x, y, t] for walking speed
var being_slots: Dictionary = {}
var cam: Camera3D
var cam_mode := "free"
var follow_id := ""
var being_name := "it"
var free_yaw := PI / 2.0
var free_pitch := -0.35
var looking := false
var status: Label
var subtitle: Label
var help: Label
var warning: Label
var bar
var log_progress := false
var shot_path := ""
var shot_at := -1.0
var _shot_wait := -1
var _logged := -1
var _done := false


var _varied := false


## The house the frames were recorded in: the designed house or an imported home (when its
## folder is here), with the recorded variation applied (scripts/variation.gd: the same
## record the world varied itself by), else the designed house as drawn.
func _recorded_layout():
	var out = Layout.new()
	var house: Dictionary = head.get("house", {})
	var home := str(house.get("name", "designed"))
	if home == "designed" or not FileAccess.file_exists(House.home_file(home)):
		home = ""
	var base: Dictionary = House.read(home)
	var variation = head.get("variation", null)
	if base.is_empty():
		out.load_file()
		return out
	var data: Dictionary = base
	if variation is Dictionary and not variation.is_empty():
		data = V.apply(base, variation)
		_varied = true
	out.load_data(data, House.home_file(home).get_base_dir())
	return out


## The options; the house is built and the frames read once this node is in the tree.
func start(options: Dictionary) -> Node:
	args = options
	name = "Replay"
	return self


## Once in the tree: reads the frames and the timeline, builds the house they were recorded
## in with its sky, the camera and the screen, says what differs from when it was recorded
## (the house changed since, a varied house, the reference world's recording), shows the
## first frame asked for (--from), and follows the being (the first to appear in a
## keyframe).
func _ready() -> void:
	var options := args
	log_progress = options.has("replay_log")
	speed = float(options.get("speed", 1.0))
	shot_path = str(options.get("shot", ""))
	var folder := _absolute(str(options.get("replay", ".")))
	_load_frames(folder, str(options.get("session", "")))
	_load_timeline(folder, options)
	var quality := str(options.get("quality", "high"))
	layout = _recorded_layout()
	assets = Assets.new()
	assets.setup(str(options.get("assets", ProjectSettings.globalize_path("res://assets"))),
		not options.has("placeholders"), quality == "high" or quality == "ultra")
	builder = Builder.new()
	builder.build(self, layout, assets, quality != "low")
	sky = SkyScript.new()
	add_child(sky)
	sky.setup(assets, quality, str(options.get("sun", "reference")), float(options.get("latitude", Seasons.locale()["latitude"])),
		float(options.get("longitude", Seasons.locale()["longitude"])))
	sky.builder = builder
	_make_camera()
	_make_ui()
	if frames.is_empty():
		warning.text = "No world snapshots in %s" % folder
		print("replay: no frames in ", folder)
		return
	var house_now := FileAccess.get_file_as_string("res://data/house.json").sha256_text()
	var house: Dictionary = head.get("house", {})
	var notes := []
	if str(house.get("hash", "")) != "" and str(house.get("hash", "")) != house_now and head.get("world", "") == "realistic":
		notes.append("the house has changed since this was recorded (house.json differs): what you see may not be where things were")
	if head.get("variation", null) is Dictionary and not head["variation"].is_empty():
		notes.append(("recorded in a varied house (day %s): furniture, doors and clutter as varied, materials as drawn"
			% str(head["variation"].get("day", ""))) if _varied else "recorded in a varied house; shown as drawn")
	if head.get("world", "") == "reference":
		notes.append("recorded in the reference world: the same plan, drawn by the realistic world")
	warning.text = "\n".join(notes)
	if options.has("from"):
		cur = clampf(_time_arg(str(options["from"])), 0.0, t_end - t_start)
	if options.has("to"):
		t_end = minf(t_end, t_start + _time_arg(str(options["to"])))
	if options.has("shot_at"):
		shot_at = _time_arg(str(options["shot_at"]))
	cam_mode = str(options.get("camera", "free"))
	_show(_frame_at(cur))
	for k in keys:                                      # follow the being (the first one to appear)
		for id in frames[k]["s"].get("bodies", {}):
			if follow_id == "" and str(frames[k]["s"]["bodies"][id].get("kind", "")) == "being":
				follow_id = id
				being_name = str(frames[k]["s"]["bodies"][id].get("name", "it"))
	if follow_id == "" and not bodies.is_empty():
		follow_id = bodies.keys()[0]
	_place_free_camera()
	print("replay: loaded %d frames from %d files (ticks %d..%d, %.1f s); %d words, %d markers" % [frames.size(),
		files.size(), int(frames[0]["n"]), int(frames[-1]["n"]), t_end - t_start, words.size(), markers.size()])


## A path as given on the command line, made absolute against the caller's folder (Godot
## works in the project's).
func _absolute(path: String) -> String:
	if path.begins_with("/") or path.begins_with("res://") or path.begins_with("user://"):
		return ProjectSettings.globalize_path(path)
	var here := OS.get_environment("PWD")
	return (here if here != "" else ProjectSettings.globalize_path("res://")).path_join(path)


# ----------------------------------------------------------------------- reading --
## Every complete gzip member, one after another (a segment is written in members).
##
## Decompressed a quarter of a megabyte at a time; a member cut short (a segment still being
## written) ends the text there.
static func gunzip(data: PackedByteArray) -> String:
	var out := PackedByteArray()
	var pos := 0
	var chunk := 1 << 18
	while pos < data.size():
		var s := StreamPeerGZIP.new()
		if s.start_decompression(false, 1 << 20) != OK:
			break
		var used := 0
		while pos < data.size():
			var r: Array = s.put_partial_data(data.slice(pos, mini(pos + chunk, data.size())))
			var n: int = r[1]
			pos += n
			used += n
			var avail := s.get_available_bytes()
			while avail > 0:
				var got: Array = s.get_partial_data(avail)
				out.append_array(got[1])
				avail = s.get_available_bytes()
			if r[0] != OK or n == 0:
				break
		if used == 0:
			break                                       # not gzip, or cut short
	return out.get_string_from_utf8()


## Reads every snapshot segment in the folder (only those holding ``session``, when one is
## named), in time order: the first segment's head, every keyframe's index, and the time the
## frames span. A segment that does not begin with a keyframe is skipped, and a line cut
## short is ignored.
func _load_frames(folder: String, session: String) -> void:
	var names := []
	for f in DirAccess.get_files_at(folder):
		if f.ends_with(SUFFIX):
			names.append(f)
	names.sort()
	var loaded := []
	for f in names:
		var text := gunzip(FileAccess.get_file_as_bytes(folder.path_join(f)))
		var segment_head := {}
		var mine := []
		for raw in text.split("\n", false):
			var line = JSON.parse_string(raw)
			if typeof(line) != TYPE_DICTIONARY:
				continue                                # the last line of a member cut short
			var k := str(line.get("k", ""))
			if k == "head":
				segment_head = line
			elif k == "key" or k == "d":
				mine.append({"t": float(line["t"]), "n": int(line["n"]), "k": k, "s": line["s"]})
		if session != "" and not (segment_head.get("sessions", []) as Array).has(session):
			continue
		if mine.is_empty() or str(mine[0]["k"]) != "key":
			continue
		if head.is_empty():
			head = segment_head
		files.append(f)
		loaded.append(mine)
	loaded.sort_custom(func(a, b): return float(a[0]["t"]) < float(b[0]["t"]))
	for mine in loaded:
		for fr in mine:
			if fr["k"] == "key":
				keys.append(frames.size())
			frames.append(fr)
	if not frames.is_empty():
		t_start = float(frames[0]["t"])
		t_end = float(frames[-1]["t"])


## Reads the words, markers and events to show: from the bundle's timeline.json, and with
## --record from the research record's own day files.
func _load_timeline(folder: String, options: Dictionary) -> void:
	var path := folder.path_join("timeline.json")
	if FileAccess.file_exists(path):
		var tl = JSON.parse_string(FileAccess.get_file_as_string(path))
		if typeof(tl) == TYPE_DICTIONARY:
			var t0 := float(tl.get("t0", t_start))
			for w in tl.get("words", []):
				words.append({"t": t0 + float(w["t"]), "kind": str(w.get("kind", "")), "who": str(w.get("who", "")),
					"to": str(w.get("to", "")), "text": str(w.get("text", ""))})
			for m in tl.get("markers", []):
				markers.append({"t": t0 + float(m["t"]), "n": int(m.get("n", markers.size() + 1)),
					"label": str(m.get("label", "")), "note": str(m.get("note", ""))})
			for e in tl.get("events", []):
				events.append({"t": t0 + float(e["t"]), "text": str(e.get("text", ""))})
	if options.has("record") and not frames.is_empty():
		_read_record(_absolute(str(options["record"])), str(options.get("session", "")))


## The research record's day files, read directly: heard, said and markers in the frames' window.
##
## Rows within a second of the frames' span, of the session when one is named: what the
## being heard (a film's lines marked so) and said or thought, markers, and the scenarios'
## and welfare rules' events.
func _read_record(root: String, session: String) -> void:
	var days := []
	for f in DirAccess.get_files_at(root.path_join("days")):
		if f.ends_with(".jsonl"):
			days.append(f)
	days.sort()
	for f in days:
		for raw in FileAccess.get_file_as_string(root.path_join("days").path_join(f)).split("\n", false):
			var row = JSON.parse_string(raw)
			if typeof(row) != TYPE_DICTIONARY:
				continue
			var t := float(row.get("t", 0.0))
			if t < t_start - 1.0 or t > t_end + 1.0:
				continue
			var open = row.get("session", null)
			if session != "" and not (str(open) == session or (open is Array and (open as Array).has(session))):
				continue
			var data: Dictionary = row.get("data", {}) if typeof(row.get("data")) == TYPE_DICTIONARY else {}
			match str(row.get("kind", "")):
				"heard":
					words.append({"t": t, "kind": "film" if bool(data.get("media", false)) else "heard",
						"who": str(data.get("speaker", row.get("who", ""))), "to": str(data.get("to", "")),
						"text": str(data.get("text", ""))})
				"said":
					words.append({"t": t, "kind": "thought" if str(data.get("kind", "")) == "thought" else "said",
						"who": "", "to": str(data.get("to", "")), "text": str(data.get("text", ""))})
				"marker":
					markers.append({"t": t, "n": markers.size() + 1, "label": str(data.get("label", "")),
						"note": str(data.get("note", ""))})
				"scenario", "welfare":
					events.append({"t": t, "text": "%s: %s" % [row["kind"], str(data.get("name", data.get("rule", "")))]})


## Seconds from the start, a UTC time of day (HH:MM[:SS]) on the first frame's day, or Unix seconds.
func _time_arg(text: String) -> float:
	if text.contains(":"):
		var parts := text.split(":")
		var day_start := floorf(t_start / 86400.0) * 86400.0
		var at := day_start + int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + (float(parts[2]) if parts.size() > 2 else 0.0)
		return at - t_start
	var v := float(text)
	return v - t_start if v > 1e8 else v


# ----------------------------------------------------------------------- frames --
## The index of the last frame at or before ``offset`` seconds from the start (binary
## search).
func _frame_at(offset: float) -> int:
	var target := t_start + offset
	var lo := 0
	var hi := frames.size() - 1
	var found := 0
	while lo <= hi:
		var mid := (lo + hi) >> 1
		if float(frames[mid]["t"]) <= target:
			found = mid
			lo = mid + 1
		else:
			hi = mid - 1
	return found


## Applies one frame's diff (snapshots.gd's ``diff``) to a state in place: ``env``'s keys
## merged; in every other category a record changed field by field, added, or removed
## (null).
static func apply_delta(s: Dictionary, change: Dictionary) -> void:
	for category in change:
		if not s.has(category):
			s[category] = {}
		var target: Dictionary = s[category]
		var entries: Dictionary = change[category]
		if category == "env":
			target.merge(entries, true)
			continue
		for key in entries:
			var fields = entries[key]
			if fields == null:
				target.erase(key)
			elif target.has(key):
				(target[key] as Dictionary).merge(fields, true)
			else:
				target[key] = (fields as Dictionary).duplicate(true)


## Makes ``state`` the world's state at frame ``i``: on from the frame shown when it is at
## most 600 frames ahead, else from the keyframe at or before it, applying each frame's diff
## (a later keyframe replaces the state).
func _state_for(i: int) -> void:
	if i == index:
		return
	if index >= 0 and i > index and i - index <= 600:
		for j in range(index + 1, i + 1):             # on from the frame shown
			if str(frames[j]["k"]) == "key":
				state = (frames[j]["s"] as Dictionary).duplicate(true)
			else:
				apply_delta(state, frames[j]["s"])
	else:
		var k := 0
		for kk in keys:
			if kk <= i:
				k = kk
			else:
				break
		state = (frames[k]["s"] as Dictionary).duplicate(true)
		for j in range(k + 1, i + 1):
			if str(frames[j]["k"]) == "key":
				state = (frames[j]["s"] as Dictionary).duplicate(true)
			else:
				apply_delta(state, frames[j]["s"])
	index = i


## Shows frame ``i``: its state applied to the house (a jump of more than two frames places
## everything at once instead of easing it there).
func _show(i: int) -> void:
	if frames.is_empty():
		return
	var jumped := absi(i - index) > 2
	_state_for(i)
	_apply(float(frames[i]["t"]), jumped)
	if log_progress and (i - _logged >= 10 or i < _logged):
		_logged = i
		print("replay: frame %d tick %d" % [i, int(frames[i]["n"])])


## Puts a frame's state into the scene: the sky at its hour and date (the real sun, snow and
## flag when the world had a date), doors, mirrors, the fire and the lamps, every body (made
## when first seen; its pose, gaze, gesture, what it holds, its walking speed worked out
## from its moves, the name over its head) and every thing (eased toward where it was,
## hidden in a shut box, with its lamp, lid and water). ``jumped``: placed at once, not
## eased. Bodies and things no longer in the state go.
func _apply(t: float, jumped: bool) -> void:
	var env: Dictionary = state.get("env", {})
	var hours := float(env.get("clock", 43200)) / 3600.0
	var doy := Time.get_datetime_dict_from_unix_time(int(t))
	var day_of_year := int((t - Time.get_unix_time_from_datetime_dict({"year": doy["year"], "month": 1, "day": 1})) / 86400.0) + 1
	var dated := str(env.get("date", ""))             # a world with a date: its sun, its snow, its flag
	if dated != "":
		sky.model = "solar"
		sky.date = dated
		day_of_year = Seasons.day_of_year(dated)
	sky.snow_cover = clampf(float(env.get("snow_cm", 0.0)) / 5.0, 0.0, 1.0)
	sky.update(hours, day_of_year, bool(env.get("rain", false)) or bool(env.get("snowing", false)))
	builder.set_season({"date": dated, "snow_cm": float(env.get("snow_cm", 0.0)), "snowing": bool(env.get("snowing", false)),
		"flag": bool(env.get("flag", false)), "flag_day": dated != "" and not Seasons.Calendar.flag_day(dated).is_empty(),
		"bonfire": bool(env.get("bonfire", false))})
	for id in state.get("doors", {}):
		var open: bool = bool(state["doors"][id].get("open", false))
		if builder.doors.has(id) and bool(builder.doors[id].get("is_open", not open)) != open:
			builder.doors[id]["is_open"] = open
			builder.set_door(id, open, not jumped)
	for id in state.get("mirrors", {}):
		if builder.mirrors.has(id):
			builder.set_mirror_covered(id, bool(state["mirrors"][id].get("covered", false)))
	for id in state.get("lights", {}):
		var light: Dictionary = state["lights"][id]
		if str(light.get("kind", "")) == "fire" and builder.fires.has(id):
			builder.set_fire(id, bool(light.get("on", false)))
		elif builder.lamps.has(id):                 # a room's lamp
			builder.set_light(id, bool(light.get("on", false)))
	var seen := {}
	for id in state.get("bodies", {}):
		var a: Dictionary = state["bodies"][id]
		seen[id] = true
		var h = bodies.get(id, null)
		if h == null:
			h = _make_body(id, a)
		var x := float(a.get("x", 0)) / 100.0
		var y := float(a.get("y", 0)) / 100.0
		var z := float(a.get("z", 0)) / 100.0
		var heading := float(a.get("h", 0)) / 1000.0
		h.visible = bool(a.get("present", true))
		h.place(x, y, z, heading, jumped)
		h.posture = str(a.get("pose", "standing"))
		var lp: Array = last_pos.get(id, [x, y, t])
		var dt := t - float(lp[2])
		h.speed = 0.0 if jumped or dt <= 0.0 or dt > 1.0 else minf(Vector2(x - float(lp[0]), y - float(lp[1])).length() / dt, 3.0)
		last_pos[id] = [x, y, t]
		h.gaze = Vector2(float(a.get("gy", 0)) / 1000.0, float(a.get("gp", 0)) / 1000.0)
		h.asleep = bool(a.get("asleep", false))
		var label = h.get_node_or_null("replay_label")
		if label != null:
			label.text = str(a.get("name", id)) + (" (speaking)" if bool(a.get("say", false)) else "") + \
				(" (asleep)" if h.asleep else "")
			label.visible = not (cam_mode == "eyes" and id == follow_id)
		h.gesture = str(a.get("gest", ""))
		h.gesture_point = _point_of(a.get("at", null))
		h.hold_point = null
		if a.get("hold", null) != null:
			var eye: float = h.height - 0.1
			match h.posture:
				"sitting":
					eye = z + 0.42 * h.height
				"lying":
					eye = z + 0.15
			h.hold_point = C.p2g(x + 0.45 * cos(heading), y + 0.45 * sin(heading), maxf(eye - 0.35, 0.1))
	for id in bodies.keys():
		if not seen.has(id):
			bodies[id].queue_free()
			bodies.erase(id)
	var seen_things := {}
	for id in state.get("things", {}):
		var th: Dictionary = state["things"][id]
		seen_things[id] = true
		var node = thing_nodes.get(id, null)
		if node == null:
			node = _make_thing(id, th)
		var q: Array = th.get("q", [0, 0, 0, 1])
		var basis := Basis.IDENTITY
		var quat := Quaternion(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
		if quat.length() > 0.5:
			basis = Basis(quat.normalized())
		var target := Transform3D(basis, C.p2g(float(th.get("x", 0)) / 100.0, float(th.get("y", 0)) / 100.0,
			float(th.get("z", 0)) / 100.0))
		node.global_transform = target if jumped or not node.visible else node.global_transform.interpolate_with(target, 0.6)
		node.visible = not bool(th.get("hidden", false))
		var visual: Node3D = node.get_node("visual")
		var lamp = visual.get_node_or_null("light")
		if lamp != null:
			lamp.visible = bool(th.get("lit", false))
		var shade = visual.get_node_or_null("shade")
		if shade != null and shade.material_override is StandardMaterial3D:
			shade.material_override.emission_energy_multiplier = 2.5 if bool(th.get("lit", false)) else 0.0
		var lid = visual.get_node_or_null("lid")
		if lid != null:
			lid.rotation.x = -1.9 if bool(th.get("open", true)) else 0.0
		var water = visual.get_node_or_null("water")
		if water != null:
			water.visible = bool(th.get("full", false))
	for id in thing_nodes.keys():
		if not seen_things.has(id):
			thing_nodes[id].queue_free()
			thing_nodes.erase(id)


## A figure for a body in the frames, as the world drew it (a being in its recorded look,
## with a view slot of its own so its eyes can be looked through), that does not collide,
## with its name above its head (on a layer mirrors do not show).
func _make_body(id: String, a: Dictionary):
	var h = Humanoid.new()
	var col: Array = a.get("color", [0.5, 0.5, 0.5])
	var kind := str(a.get("kind", "person"))
	var who := str(a.get("name", id))
	var figure := who if kind == "person" else ("being" if kind == "being" else "visitor")
	var slot := -1
	if kind == "being" and being_slots.size() < CAMERA_SLOT:
		slot = being_slots.size()
		being_slots[id] = slot
	h.setup(id, who, kind, float(a.get("height", 170)) / 100.0, Color(float(col[0]), float(col[1]), float(col[2])), slot,
		assets, figure, {}, a.get("look", {}))      # the being's look as it was recorded (scripts/being.gd)
	h.smooth_motion = true
	add_child(h)
	h.set_collision_enabled(false)
	var label := Label3D.new()                          # who it is, above the head (not in mirrors)
	label.name = "replay_label"
	label.text = who
	label.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	label.no_depth_test = true
	label.fixed_size = true
	label.pixel_size = 0.0012
	label.font_size = 22
	label.outline_size = 6
	label.layers = C.bit(C.V_MIRROR_WALL)
	label.position = Vector3(0, h.height + 0.3, 0)
	h.add_child(label)
	bodies[id] = h
	return h


## A thing's node, drawn from the house's own description of it when the house has one, else
## from what the frames say.
func _make_thing(id: String, th: Dictionary) -> Node3D:
	var spec := {}
	for s in layout.things:
		if s["id"] == id:
			spec = s
	if spec.is_empty():
		spec = {"id": id, "kind": th.get("kind", "thing"), "size": 0.1, "color": th.get("color", [0.6, 0.6, 0.6])}
	var node := Node3D.new()
	node.name = "thing_" + id
	node.add_child(Props.thing(M.Thing.from_spec(spec), assets))
	add_child(node)
	thing_nodes[id] = node
	return node


## The Godot position of what a gesture is at: a thing, a body (at chest height) or
## furniture; null when it names none of these.
func _point_of(id):
	if id == null:
		return null
	var key := str(id)
	if state.get("things", {}).has(key):
		var th: Dictionary = state["things"][key]
		return C.p2g(float(th["x"]) / 100.0, float(th["y"]) / 100.0, float(th["z"]) / 100.0 + 0.05)
	if state.get("bodies", {}).has(key):
		var b: Dictionary = state["bodies"][key]
		return C.p2g(float(b["x"]) / 100.0, float(b["y"]) / 100.0, 1.3)
	if layout.furniture.has(key):
		var f: Dictionary = layout.furniture[key]
		return C.p2g(f["center"].x, f["center"].y, float(f["top"]) * 0.9)
	return null


# ---------------------------------------------------------------------- cameras --
## The replay's camera, in a view slot no body uses (CAMERA_SLOT), with the mirrors'
## reflections for it when there is a window.
func _make_camera() -> void:
	cam = Camera3D.new()
	cam.fov = 70.0
	cam.near = 0.05
	cam.far = 400.0
	add_child(cam)
	cam.current = true
	cam.cull_mask = Eyes.eye_mask(CAMERA_SLOT)
	if DisplayServer.get_name() != "headless":
		for id in builder.mirrors:
			var mv = Eyes.MirrorView.new()
			add_child(mv)
			mv.setup(builder.mirrors[id], cam, CAMERA_SLOT, Vector2i(640, 360), sky.reflection_environment(), false, true)


## Puts the free camera 3.5 m behind and 2.2 m above the body followed, looking down at it.
func _place_free_camera() -> void:
	var h = bodies.get(follow_id, null)
	var at: Vector3 = h.global_position if h != null else C.p2g(6.0, 2.0, 0.0)
	cam.global_position = at + Vector3(0, 2.2, 3.5)
	free_yaw = 0.0
	free_pitch = -0.45


## Each frame, the camera for its mode: "eyes" at the followed body's eyes (its own head
## hidden from it), "third" behind and above it (drawn in short of a wall), "top" looking
## straight down from under the ceilings over the whole house, or "free", moved by the keys.
func _update_camera(delta: float) -> void:
	var h = bodies.get(follow_id, null)
	cam.projection = Camera3D.PROJECTION_PERSPECTIVE
	var mask := Eyes.eye_mask(CAMERA_SLOT)
	match cam_mode:
		"eyes":
			if h != null:
				var a: Dictionary = state.get("bodies", {}).get(follow_id, {})
				var height: float = h.height
				var above := height - 0.1
				match str(a.get("pose", "standing")):
					"sitting":
						above = 0.42 * height
					"lying":
						above = 0.15
					"fallen":
						above = 0.2
				cam.global_transform = h.eye_transform(h.gaze.x, h.gaze.y, above)
				if being_slots.has(follow_id):
					mask &= ~C.bit(C.V_HEAD_BASE + int(being_slots[follow_id]))
				else:
					h.visible = false                    # a person's own head, in the way of their eyes
		"third":
			if h != null:
				var eye: Vector3 = h.global_position + Vector3(0, h.height - 0.1, 0)
				var basis := Basis.from_euler(Vector3(-0.25, h.rotation.y, 0))
				var target := eye + basis.z * 2.8 + Vector3(0, 0.4, 0)
				var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(eye, target, C.L_WORLD))
				if not hit.is_empty():
					target = hit["position"] + (eye - target).normalized() * 0.2
				cam.global_transform = Transform3D(basis, target)
		"top":
			# From just under the ceilings, looking down: the rooms with everyone in them.
			var b: Array = layout.bounds
			cam.projection = Camera3D.PROJECTION_ORTHOGONAL
			cam.size = maxf(float(b[3]) - float(b[1]), (float(b[2]) - float(b[0])) * 9.0 / 16.0) + 1.0
			var centre := C.p2g((float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5, layout.wall_height - 0.12)
			cam.global_transform = Transform3D(Basis.from_euler(Vector3(-PI / 2.0, 0, 0)), centre)
			cam.near = 0.01
		_:
			var move := Vector3.ZERO
			if Input.is_key_pressed(KEY_W): move.z -= 1.0
			if Input.is_key_pressed(KEY_S): move.z += 1.0
			if Input.is_key_pressed(KEY_A): move.x -= 1.0
			if Input.is_key_pressed(KEY_D): move.x += 1.0
			if Input.is_key_pressed(KEY_Q): move.y -= 1.0
			if Input.is_key_pressed(KEY_E): move.y += 1.0
			if Input.is_key_pressed(KEY_J): free_yaw += 1.5 * delta
			if Input.is_key_pressed(KEY_L): free_yaw -= 1.5 * delta
			if Input.is_key_pressed(KEY_I): free_pitch += 1.2 * delta
			if Input.is_key_pressed(KEY_K): free_pitch -= 1.2 * delta
			free_pitch = clampf(free_pitch, -1.5, 1.5)
			var basis := Basis.from_euler(Vector3(free_pitch, free_yaw, 0))
			var fast := 4.0 if Input.is_key_pressed(KEY_SHIFT) else 1.5
			cam.global_transform = Transform3D(basis, cam.global_position + basis * move * fast * delta)
	if cam_mode != "eyes":
		for id in bodies:
			bodies[id].visible = bool(state.get("bodies", {}).get(id, {}).get("present", true))
	if cam_mode != "top":
		cam.near = 0.05
	cam.cull_mask = mask


# ---------------------------------------------------------------------- the screen --
## The timeline under the picture: the words heard (orange; a film's grey) and said (white),
## the markers (blue, numbered), the events (yellow) and where the replay is (red). A click
## or a drag seeks.
class Timeline extends Control:
	var replay

	## Draws the timeline: each word, marker and event at its time across the bar, and the
	## line where the replay is.
	func _draw() -> void:
		var w := size.x
		var hh := size.y
		draw_rect(Rect2(Vector2.ZERO, size), Color(0, 0, 0, 0.55))
		var span := maxf(replay.t_end - replay.t_start, 0.001)
		for word in replay.words:
			var x: float = (float(word["t"]) - replay.t_start) / span * w
			var said: bool = word["kind"] == "said" or word["kind"] == "thought"
			draw_circle(Vector2(x, hh * (0.62 if said else 0.3)), 3.0,
				Color(1, 1, 1) if said else (Color(0.6, 0.6, 0.6) if word["kind"] == "film" else Color(0.98, 0.6, 0.3)))
		for m in replay.markers:
			var x2: float = (float(m["t"]) - replay.t_start) / span * w
			draw_line(Vector2(x2, 0), Vector2(x2, hh), Color(0.4, 0.75, 1.0), 2.0)
			draw_string(ThemeDB.fallback_font, Vector2(x2 + 3, hh - 4), str(m["n"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 12)
		for e in replay.events:
			var x3: float = (float(e["t"]) - replay.t_start) / span * w
			draw_line(Vector2(x3, hh * 0.75), Vector2(x3, hh), Color(1, 0.8, 0.2), 2.0)
		var px: float = replay.cur / span * w
		draw_line(Vector2(px, 0), Vector2(px, hh), Color(1, 0.25, 0.25), 2.0)

	func _gui_input(event: InputEvent) -> void:
		if (event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT) or \
				(event is InputEventMouseMotion and (event.button_mask & MOUSE_BUTTON_MASK_LEFT) != 0):
			replay.seek(event.position.x / maxf(size.x, 1.0) * (replay.t_end - replay.t_start))
			accept_event()


## Makes the screen's parts: the status line, the warning about what differs, the subtitles,
## the timeline and the help.
func _make_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	status = Label.new()
	status.position = Vector2(12, 8)
	status.add_theme_color_override("font_color", Color(1, 1, 1))
	status.add_theme_color_override("font_shadow_color", Color(0, 0, 0))
	layer.add_child(status)
	warning = Label.new()
	warning.position = Vector2(12, 52)
	warning.add_theme_color_override("font_color", Color(1, 0.8, 0.3))
	warning.add_theme_color_override("font_shadow_color", Color(0, 0, 0))
	layer.add_child(warning)
	subtitle = Label.new()
	subtitle.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	subtitle.offset_top = -120
	subtitle.offset_bottom = -52
	subtitle.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	subtitle.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	subtitle.add_theme_font_size_override("font_size", 20)
	subtitle.add_theme_color_override("font_color", Color(1, 1, 1))
	subtitle.add_theme_color_override("font_outline_color", Color(0, 0, 0))
	subtitle.add_theme_constant_override("outline_size", 6)
	layer.add_child(subtitle)
	bar = Timeline.new()
	bar.replay = self
	bar.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	bar.offset_top = -40
	bar.offset_bottom = -8
	bar.offset_left = 12
	bar.offset_right = -12
	layer.add_child(bar)
	help = Label.new()
	help.position = Vector2(12, 96)
	help.visible = false
	help.text = ("Space pause/play   Left/Right a frame (Shift: 5 s)   Up/Down speed   Home/End\n"
		+ "1 free camera (WASD, Q/E, right-drag or IJKL to look, Shift faster)   2 its eyes   3 third person   "
		+ "4 from above   Tab next body   click the timeline to seek   F1 this help")
	help.add_theme_color_override("font_color", Color(1, 1, 1))
	help.add_theme_color_override("font_shadow_color", Color(0, 0, 0))
	layer.add_child(help)


## Each frame: the status line (the UTC time, how far in, the world's clock, day and tick,
## the speed, the camera), and as subtitles the words of the last 4.5 seconds and the
## markers of the last 3 (the newest three lines).
func _update_ui() -> void:
	if frames.is_empty():
		return
	var t := t_start + cur
	var env: Dictionary = state.get("env", {})
	var clock := int(env.get("clock", 0))
	var who := ""
	if bodies.has(follow_id):
		who = str(state.get("bodies", {}).get(follow_id, {}).get("name", follow_id))
	status.text = "%s UTC   +%s of %s   world %02d:%02d day %d   tick %d   x%s %s\ncamera: %s%s   (F1 help)" % [
		Time.get_time_string_from_unix_time(int(t)), _mmss(cur), _mmss(t_end - t_start), clock / 3600, (clock % 3600) / 60,
		int(env.get("day", 1)), int(frames[index]["n"]), str(speed), "" if playing else "(paused)",
		{"free": "free", "eyes": "the eyes of ", "third": "behind ", "top": "from above"}.get(cam_mode, cam_mode),
		who if cam_mode in ["eyes", "third"] else ""]
	var lines := []
	for w in words:
		var wt := float(w["t"])
		if wt <= t and wt > t - 4.5:
			var speaker := being_name if w["kind"] == "said" or w["kind"] == "thought" else (str(w["who"]) if str(w["who"]) != "" else "someone")
			var extra := " (film)" if w["kind"] == "film" else (" (thought)" if w["kind"] == "thought" else "")
			lines.append("%s%s%s: %s" % [speaker, extra, (" to " + str(w["to"])) if str(w["to"]) != "" else "", w["text"]])
	for m in markers:
		var mt := float(m["t"])
		if mt <= t and mt > t - 3.0:
			lines.append("[marker %d: %s]" % [int(m["n"]), m["label"]])
	subtitle.text = "\n".join(lines.slice(maxi(0, lines.size() - 3)))
	bar.queue_redraw()


## Seconds as "m:ss.s".
static func _mmss(s: float) -> String:
	return "%d:%04.1f" % [int(s) / 60, fmod(s, 60.0)]


# ---------------------------------------------------------------------- playing --
## Jumps to ``offset`` seconds from the start.
func seek(offset: float) -> void:
	cur = clampf(offset, 0.0, maxf(t_end - t_start, 0.0))
	_show(_frame_at(cur))


## Pauses and moves ``k`` frames on (or back).
func step(k: int) -> void:
	playing = false
	var i := clampi(_frame_at(cur) + k, 0, frames.size() - 1)
	cur = float(frames[i]["t"]) - t_start
	_show(i)


## Each frame: moves the replay on by the time passed at its speed (stopping at the end),
## shows the frame there, and updates the camera and screen. With --shot, it jumps to
## --shot-at paused, lets the figures settle for 30 frames, saves the picture and quits.
func _process(delta: float) -> void:
	if frames.is_empty():
		return
	if playing:
		cur += delta * speed
		if cur >= t_end - t_start:
			cur = t_end - t_start
			playing = false
			if not _done:
				_done = true
				_show(_frame_at(cur))
				print("replay: done (%d frames)" % (index + 1))
		_show(_frame_at(cur))
	_update_camera(delta)
	_update_ui()
	if shot_path != "" and shot_at >= 0.0:
		if _shot_wait < 0:
			seek(shot_at)                               # straight there, paused, and let the figures settle
			playing = false
			_shot_wait = 30
		elif _shot_wait > 0:
			_shot_wait -= 1
		elif _shot_wait == 0:
			get_viewport().get_texture().get_image().save_png(shot_path)
			print("replay: shot ", shot_path)
			get_tree().quit(0)


## The keys and mouse (see the top of this file): the right mouse button held turns the free
## camera; keys play, pause, step, change speed, jump, choose the camera and the body
## followed.
func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_RIGHT:
		looking = event.pressed
	elif event is InputEventMouseMotion and looking and cam_mode == "free":
		free_yaw -= event.relative.x * 0.004
		free_pitch = clampf(free_pitch - event.relative.y * 0.004, -1.5, 1.5)
	if not (event is InputEventKey and event.pressed):
		return
	match event.keycode:
		KEY_SPACE:
			playing = not playing
			if playing and cur >= t_end - t_start:
				cur = 0.0
		KEY_RIGHT:
			if event.shift_pressed:
				seek(cur + 5.0)
			else:
				step(1)
		KEY_LEFT:
			if event.shift_pressed:
				seek(cur - 5.0)
			else:
				step(-1)
		KEY_UP:
			speed = minf(speed * 2.0, 64.0)
		KEY_DOWN:
			speed = maxf(speed / 2.0, 0.125)
		KEY_HOME:
			seek(0.0)
		KEY_END:
			seek(t_end - t_start)
		KEY_1:
			if cam_mode != "free":
				cam_mode = "free"
				_place_free_camera()
		KEY_2:
			cam_mode = "eyes"
		KEY_3:
			cam_mode = "third"
		KEY_4:
			cam_mode = "top"
		KEY_TAB:
			var ids := bodies.keys()
			if not ids.is_empty():
				follow_id = ids[(ids.find(follow_id) + 1) % ids.size()]
		KEY_F1:
			help.visible = not help.visible
