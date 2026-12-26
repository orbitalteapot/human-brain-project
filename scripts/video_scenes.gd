# The capabilities film's Godot shots (scripts/make_video.py runs this and puts the film
# together): dated worlds filmed from slowly moving cameras, a winter day in time-lapse, the
# household as the owner's visit client sees it, and the being with its own eyes before the
# hall mirror. Every shot is a world built as the life's world is built (scripts/world.gd,
# the house as the project draws it), stepped by this script frame by frame, so the same
# command makes the same film. THIS is the script's absolute path:
#
#   godot --path world/realistic --rendering-driver vulkan --fixed-fps 12 --script THIS -- \
#       OUTDIR [quality=high] [fps=12] [length=1.0] [view=both|owner|eyes] [names]
#   ... -- OUTDIR household server=HOST:PORT token=PATH    (the visit: a world served elsewhere)
#
# Each shot writes OUTDIR/<shot>/f00000.png ... (1280x720, what the camera saw), for the
# being's shots also e00000.png ... (its own eyes, 512x512), and OUTDIR/<shot>/shot.json
# (the clock at each frame, the renderer). length= scales every shot's length (0.1 for a
# quick look). A shot's "real" pace steps the world as fast as time passes in the film;
# "lapse" runs the clock from its start to its end over the shot (a time-lapse).
#
# Nothing in a shot is a brain's doing: where the being moves, this script moves it, and the
# film's captions say so. The household's lines are their own small talk (world/household.json).
extends SceneTree

const WorldScript = preload("res://scripts/world.gd")
const Eyes = preload("res://scripts/eyes.gd")
const C = preload("res://scripts/consts.gd")

const BEING := "Nova"          # its join handle; it has no name until its owner gives it one

# Cameras: keys of [t 0..1, at [x, y, z], look [x, y, z]] in plan metres (x east, y north,
# z up), eased from the first to the last.
const SHOTS := [
	# --- its home in Norway --------------------------------------------------------------
	{"name": "winter-outside", "date": "2027-01-21", "start": "12:15", "seconds": 10.0, "pace": "real",
		"keys": [[0.0, [13.2, -7.0, 1.9], [5.6, -0.8, 2.2]], [1.0, [9.8, -7.6, 1.8], [4.6, -1.0, 3.4]]]},
	{"name": "summer-outside", "date": "2027-07-15", "start": "13:00", "seconds": 8.0, "pace": "real",
		"keys": [[0.0, [11.6, -6.6, 1.8], [4.8, -1.0, 2.5]], [1.0, [8.8, -7.5, 1.8], [4.2, -1.2, 3.3]]]},
	{"name": "living-evening", "date": "2027-01-21", "start": "17:30", "seconds": 9.0, "pace": "real",
		"fire": true, "lights": ["living_light", "hall_light"],
		"keys": [[0.0, [4.6, 0.85, 1.6], [2.0, 3.6, 1.2]], [1.0, [4.35, 0.95, 1.5], [0.2, 2.0, 0.8]]]},
	{"name": "hall-mirror", "date": "2027-01-21", "start": "12:15", "seconds": 8.0, "pace": "real",
		"mirror_cam": true, "lights": ["hall_light"],
		"keys": [[0.0, [6.0, 0.7, 1.6], [6.0, 8.0, 1.25]], [1.0, [6.0, 3.4, 1.6], [6.0, 8.0, 1.2]]]},
	# --- a day passing: one dated winter day, its clock run fast; then a summer evening ------
	{"name": "winter-day", "date": "2027-01-21", "start": "07:30", "pace": "lapse", "people": true,
		"segments": [
			{"name": "day-outside", "until": "15:30", "seconds": 11.0,
				"keys": [[0.0, [12.8, -7.3, 2.1], [5.6, -1.0, 2.2]], [1.0, [11.2, -7.6, 2.0], [5.2, -1.0, 2.4]]]},
			{"name": "day-inside", "until": "23:00", "seconds": 11.0,
				"keys": [[0.0, [4.75, 3.75, 2.15], [1.4, 0.8, 0.85]], [1.0, [4.75, 3.75, 2.15], [1.2, 0.9, 0.8]]]}]},
	{"name": "midsummer-evening", "date": "2027-06-23", "start": "21:00", "pace": "lapse", "people": true,
		"segments": [{"name": "midsummer-evening", "until": "23:40", "seconds": 7.0,
			"keys": [[0.0, [13.0, -7.2, 1.7], [6.2, -4.4, 1.6]], [1.0, [12.4, -7.6, 1.7], [6.0, -4.6, 1.8]]]}]},
	# --- meet the household: the owner's visit client --------------------------------------
	{"name": "household", "kind": "visit", "date": "2027-01-21", "seconds": 16.0, "render_scale": 0.75,
		"owner": [[0.0, [4.7, 0.62], 2.62, -0.2], [1.0, [4.45, 0.75], 2.36, -0.17]],
		"owner_says": [[1.0, "Good evening, everyone."]]},
	# --- the being and its own eyes ------------------------------------------------------
	{"name": "being-look", "kind": "being", "date": "2027-01-21", "start": "17:48", "seconds": 10.0,
		"pace": "real", "people": true, "fire": true, "lights": ["living_light", "hall_light", "kitchen_light"],
		"being_at": [3.0, 1.4, 3.66],
		"place": {"Ingrid": [1.62, 0.6, 0.75], "Marit": [1.48, 1.43, -0.25], "Tobias": [2.69, 2.58, -0.84],
			"Nora": [3.32, 3.12, -1.92]},
		"turns": [[1.0, 8.5, -0.15]],
		"keys": [[0.0, [4.6, 0.85, 1.7], [2.0, 2.0, 1.2]], [1.0, [4.55, 1.05, 1.7], [2.2, 2.5, 1.2]]]},
	{"name": "mirror", "kind": "being", "date": "2027-01-21", "start": "10:30", "seconds": 14.0, "pace": "real",
		"mirror_cam": true, "render_scale": 0.75, "lights": ["hall_light"], "mark": true,
		"being_at": [6.0, 6.1, -1.5708],
		"turns": [[2.5, 5.64, 0.5]], "walks": [[8.0, 9.6, 0.5]],
		"keys": [[0.0, [5.75, 2.6, 1.55], [6.0, 7.0, 1.45]], [1.0, [5.6, 3.4, 1.5], [6.0, 8.0, 1.35]]]},
]


var out := ""
var quality := "high"
var fps := 12.0
var length := 1.0
var view := "both"             # a being's shot: "owner" (the camera), "eyes" (its own), or both at once
var server := ""               # the visit shot: the world it joins, and the owner's join token there
var token_path := ""


## Godot's start for a SceneTree script: films the shots (``_main``).
func _initialize() -> void:
	_main()


## The world's options for a shot, as main.gd would give them: a simulated clock on the
## shot's date and hour, no files of the owner's, the template minds; ``real`` smooths the
## bodies' motion between ticks (a shot at the film's own pace), and ``drawn`` false makes a
## world that is only served (the visit shot's client draws it).
func _options(shot: Dictionary, real: bool, drawn := true) -> Dictionary:
	return {"clock": "sim", "start": shot["start"], "day": 1, "date": shot["date"], "speed": 1.0,
		"seed": int(shot.get("seed", 0)), "people": bool(shot.get("people", false)), "weather": bool(shot.get("weather", false)),
		"reveal_reflections": true, "quality": quality if drawn else "low", "placeholders": true, "no_view": not drawn, "sun": "auto",
		"mind": "template", "mind_model": "local", "mind_key_env": "", "lockstep": false, "smooth": real,
		"library": "", "household": "", "body": "", "sensors": "", "home": "", "vary": false, "vary_seed": 0,
		"vary_level": 0.5, "vary_every": "day"}


## "HH:MM" as hours.
static func _hours(text: String) -> float:
	var p := text.split(":")
	return int(p[0]) + int(p[1]) / 60.0


## Hermite smoothstep on 0..1: a camera starts and stops gently.
static func _ease(u: float) -> float:
	return u * u * (3.0 - 2.0 * u)


## A three-number array as a Vector3.
static func _v(a: Array) -> Vector3:
	return Vector3(float(a[0]), float(a[1]), float(a[2]))


## Where the camera is and what it looks at, u of the way through the shot.
static func _camera_at(keys: Array, u: float) -> Array:
	var e := _ease(clampf(u, 0.0, 1.0))
	for i in keys.size() - 1:
		var k0: Array = keys[i]
		var k1: Array = keys[i + 1]
		if e <= float(k1[0]) or i == keys.size() - 2:
			var s := clampf((e - float(k0[0])) / maxf(1e-6, float(k1[0]) - float(k0[0])), 0.0, 1.0)
			return [_v(k0[1]).lerp(_v(k1[1]), s), _v(k0[2]).lerp(_v(k1[2]), s)]
	return [_v(keys[0][1]), _v(keys[0][2])]


## Reads the options after OUTDIR, prints the renderer, and films each shot asked for (all
## by default), then quits.
func _main() -> void:
	await process_frame
	var argv := OS.get_cmdline_user_args()
	out = argv[0]
	var only := []
	for word in argv.slice(1):
		if word.begins_with("quality="):
			quality = word.trim_prefix("quality=")
		elif word.begins_with("fps="):
			fps = float(word.trim_prefix("fps="))
		elif word.begins_with("length="):
			length = float(word.trim_prefix("length="))
		elif word.begins_with("view="):
			view = word.trim_prefix("view=")
		elif word.begins_with("server="):
			server = word.trim_prefix("server=")
		elif word.begins_with("token="):
			token_path = word.trim_prefix("token=")
		else:
			only.append(word)
	DisplayServer.window_set_size(Vector2i(1280, 720))
	print("renderer: ", RenderingServer.get_video_adapter_name(), " / ", RenderingServer.get_video_adapter_api_version(),
		" / ", ProjectSettings.get_setting("rendering/renderer/rendering_method"))
	for shot in SHOTS:
		if not only.is_empty() and not only.has(shot["name"]):
			continue
		var started := Time.get_ticks_msec()
		match str(shot.get("kind", "camera")):
			"visit":
				await _visit_shot(shot)
			_:
				await _camera_shot(shot)
		print("shot %s done in %.0f s" % [shot["name"], (Time.get_ticks_msec() - started) / 1000.0])
	quit(0)


## How many frames a shot (or segment) has: its seconds at the film's fps, scaled by
## length=, never fewer than 2.
func _frames(shot: Dictionary) -> int:
	return maxi(2, int(round(float(shot["seconds"]) * fps * length)))


## The shot's own folder under OUTDIR, made if need be.
func _folder(shot: Dictionary) -> String:
	var dir: String = out.path_join(str(shot["name"]))
	DirAccess.make_dir_recursive_absolute(dir)
	return dir


## A world for a shot, built as the life's world is, with this script as its clock (paused:
## it moves only when stepped). Its fire and lamps are lit as the shot says, five ticks are
## stepped so they take, and the season is drawn. ``drawn`` false: a world only served (the
## visit shot), which the client draws itself.
func _make_world(shot: Dictionary, real: bool, drawn := true):
	var world = WorldScript.new()
	root.add_child(world)
	world.setup(_options(shot, real, drawn))
	world.paused = true                       # this script is the clock: step() below
	if bool(shot.get("fire", false)):
		world.set_fire(true)
	for id in shot.get("lights", []):
		world.set_light(str(id), true, null, true)
	world.step(5)
	world.builder.set_season(world.season_view())
	return world


## The household where the shot has them, scripted to stand there (people.gd: do()).
func _stage_people(world, shot: Dictionary) -> void:
	var place: Dictionary = shot.get("place", {})
	for name in place:
		var p: Array = place[name]
		world.place_agent(name, float(p[0]), float(p[1]), float(p[2]))
		var a = world.agent(name)
		if a != null and a.controller != null:
			a.controller.do([["wait", 600.0]])


## Says the shot's lines ([t, name, text]: a person says one of their lines at the shot's
## second t) whose second falls in [t0, t1): the frame just shown.
func _say_lines(world, shot: Dictionary, t0: float, t1: float) -> void:
	for line in shot.get("lines", []):
		if float(line[0]) >= t0 and float(line[0]) < t1:
			world.say(str(line[1]), str(line[2]))


## The being joins, with eyes of 512 pixels when they are filmed, at the shot's place (and
## with a red spot on its forehead for the mirror shot). View slot 0 is kept for the film's
## camera, so the being's own mirror view is not taken from it.
func _join_being(world, shot: Dictionary, eyes: bool):
	world._slots_used[0] = true               # slot 0 is the film camera's (its own mirror view)
	world.join(BEING, "being", 512 if eyes else 0, true)
	var b: Array = shot["being_at"]
	world.place_agent(BEING, float(b[0]), float(b[1]), float(b[2]))
	if bool(shot.get("mark", false)):
		world.mark(BEING, "red spot", "forehead", true)
	return world.agent(BEING)


## The being's action at the shot's second t: its turns and its steps ([from, to, how fast]).
static func _being_action(shot: Dictionary, t: float) -> Dictionary:
	var act := {}
	for turn in shot.get("turns", []):
		if t >= float(turn[0]) and t < float(turn[1]):
			act["turn"] = float(turn[2])
	for walk in shot.get("walks", []):
		if t >= float(walk[0]) and t < float(walk[1]):
			act["forward"] = float(walk[2])
	return act


## Films one camera shot: a world made for it (with the being joined when the shot is the
## being's), a camera eased along the shot's keys, and for each frame the world stepped (at
## the film's pace, or for a time-lapse as many ticks as bring the clock to the segment's
## end on its last frame), then the camera's picture and the being's eyes saved. A shot with
## "mirror_cam" draws the hall mirror for this camera. The renderer is given 24 frames to
## settle first, and is put back as it was after.
func _camera_shot(shot: Dictionary) -> void:
	var real: bool = str(shot.get("pace", "real")) == "real"
	var world = _make_world(shot, real)
	var being = null
	var owner_view := view != "eyes"
	if str(shot.get("kind", "")) == "being":
		being = _join_being(world, shot, view != "owner")
	root.disable_3d = not owner_view            # only its eyes: the camera's view is not drawn
	var scale := float(shot.get("render_scale", 1.0)) if owner_view else 1.0
	root.scaling_3d_scale = scale               # under 1: drawn smaller and scaled up (less memory on a CPU)
	root.msaa_3d = Viewport.MSAA_2X if scale >= 1.0 else Viewport.MSAA_DISABLED
	_stage_people(world, shot)
	var cam := Camera3D.new()
	cam.fov = 72.0
	cam.near = 0.05
	cam.far = 400.0
	root.add_child(cam)
	cam.current = true
	cam.cull_mask = Eyes.eye_mask(0) | C.bit(C.V_HEAD_BASE)
	var mirror_views := []
	if owner_view and bool(shot.get("mirror_cam", false)):    # the hall mirror reflects what this camera would see
		for id in world.builder.mirrors:
			var mv = Eyes.MirrorView.new()
			root.add_child(mv)
			var size := Vector2i(640, 360) if scale >= 1.0 else Vector2i(512, 288)
			mv.setup(world.builder.mirrors[id], cam, 0, size, world.sky.reflection_environment(), false, false)
			mv.viewport.msaa_3d = Viewport.MSAA_DISABLED
			mv.viewport.positional_shadow_atlas_size = 1024
			mirror_views.append(mv)
	var segments: Array = shot.get("segments", [shot])
	var p0: Array = _camera_at(segments[0]["keys"], 0.0)
	cam.look_at_from_position(C.p2g(p0[0].x, p0[0].y, p0[0].z), C.p2g(p0[1].x, p0[1].y, p0[1].z))
	for i in 24:                               # the renderer settles: shaders, global illumination
		world.builder.flicker(i / fps)
		await process_frame
	var acc := 0.0
	for segment in segments:
		var n := _frames(segment)
		var dir := _folder(segment)
		var keys: Array = segment["keys"]
		var per_frame_ticks := 0.0
		if not real:                           # from the clock now to the segment's end, over its frames
			var to := _hours(str(segment["until"]))
			per_frame_ticks = fposmod(to - world.clock(), 24.0) * 3600.0 / C.TICK_SECONDS / float(n - 1)
		var clocks := []
		var lamps := []
		for i in n:
			var u := float(i) / float(n - 1)
			var t := float(i) / fps / length if length > 0 else 0.0
			var p: Array = _camera_at(keys, u)
			cam.look_at_from_position(C.p2g(p[0].x, p[0].y, p[0].z), C.p2g(p[1].x, p[1].y, p[1].z))
			if i > 0:                          # the first frame is the segment's start
				if being != null:
					world.set_action(BEING, _being_action(shot, t))
				_say_lines(world, shot, t - 1.0 / fps / length, t)
				if real:
					acc += 1.0 / fps
					while acc >= C.TICK_SECONDS:
						acc -= C.TICK_SECONDS
						world.step()
						if being != null:
							world.set_action(BEING, _being_action(shot, t))
				else:
					acc += per_frame_ticks
					var k := int(acc)
					acc -= k
					world.step(k)
					world.builder.set_season(world.season_view())
			world.builder.flicker(i / fps)
			if being != null:
				world.prepare_view(being)
			await process_frame
			await RenderingServer.frame_post_draw
			if owner_view:
				root.get_viewport().get_texture().get_image().save_png(dir.path_join("f%05d.png" % i))
			if being != null and being.eyes != null:
				var tex = (being.eyes.post if being.eyes.post != null else being.eyes.viewport).get_texture()
				tex.get_image().save_png(dir.path_join("e%05d.png" % i))
			clocks.append(snappedf(world.clock(), 0.001))
			var lit := []
			for id in world.lights:
				if bool(world.lights[id]["lit"]):
					lit.append(id)
			lamps.append(lit)
			if i % 20 == 0:
				print("  %s %d/%d  %s" % [segment["name"], i, n, C.clock_words(world.clock())])
		_write_meta(dir, shot, n, clocks, lamps, world, str(segment["name"]))
	for mv in mirror_views:
		mv.queue_free()
	cam.queue_free()
	world.queue_free()
	root.disable_3d = false
	root.scaling_3d_scale = 1.0
	root.msaa_3d = Viewport.MSAA_2X
	await process_frame
	await process_frame


## Writes a segment's shot.json: its frames, the clock and the lamps lit at each frame, the
## season, and the renderer it was drawn with.
func _write_meta(dir: String, shot: Dictionary, n: int, clocks: Array, lamps: Array, world, name := "") -> void:
	var f := FileAccess.open(dir.path_join("shot.json"), FileAccess.WRITE)
	f.store_string(JSON.stringify({"name": name if name != "" else str(shot["name"]), "frames": n, "fps": fps, "date": shot["date"],
		"clock": clocks, "lamps": lamps, "season": world.season_state(), "quality": quality,
		"adapter": RenderingServer.get_video_adapter_name(),
		"method": str(ProjectSettings.get_setting("rendering/renderer/rendering_method"))}, " "))
	f.close()


## The owner's visit client (scripts/visit.gd), joined to a world served by another Godot
## (headless: scripts/make_video.py starts it, stages the evening and steps it in lockstep, a
## tick for every 0.2 s of film, as the frames are written). The client builds its own copy of
## the house and shows what it is sent, the people's words in its log, exactly as it would
## from another PC. server=HOST:PORT, token=PATH (the owner's join token).
func _visit_shot(shot: Dictionary) -> void:
	if server == "" or token_path == "":
		push_error("the visit shot needs server=HOST:PORT and token=PATH (scripts/make_video.py gives them)")
		return
	var folder := _folder(shot)
	# The client in the window, as `--visit` runs it (main.gd).
	root.scaling_3d_scale = float(shot.get("render_scale", 1.0))
	root.msaa_3d = Viewport.MSAA_2X if root.scaling_3d_scale >= 1.0 else Viewport.MSAA_DISABLED
	var Visit = load("res://scripts/visit.gd")
	var v = Visit.new()
	root.add_child(v)
	var owner_keys: Array = shot["owner"]
	var o0: Array = owner_keys[0]
	v.start(server, {"name": "Owner", "join_token_file": token_path, "placeholders": true,
		"quality": quality, "at": "%f,%f,%f,%f" % [o0[1][0], o0[1][1], o0[2], o0[3]]})
	v.help.visible = false
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	# Until the client has joined (the world is stepped a few ticks then, so that it is sent
	# everyone) and has drawn everyone, and the renderer has settled.
	var waited := 0
	# At most 900 frames for the join and 1800 in all for everyone to be drawn: a client
	# that never gets there films what it has.
	while not v.joined and waited < 900:
		await process_frame
		waited += 1
	v.chat_log.clear()                         # the log from here: the evening's words
	_mark(folder, "joined")
	while v.others.size() < int(shot.get("others", 5)) and waited < 1800:
		await process_frame
		waited += 1
	for i in 30:
		await process_frame
	var n := _frames(shot)
	var clocks := []
	_mark(folder, "rolling")                   # the world is stepped from now on, as frames are written
	for i in n:
		var u := float(i) / float(n - 1)
		var t := float(i) / fps / length if length > 0 else 0.0
		var e := _ease(u)
		var a: Array = owner_keys[0]
		var b: Array = owner_keys[owner_keys.size() - 1]
		var at := Vector2(float(a[1][0]), float(a[1][1])).lerp(Vector2(float(b[1][0]), float(b[1][1])), e)
		var yaw := lerpf(float(a[2]), float(b[2]), e)
		var pitch := lerpf(float(a[3]), float(b[3]), e)
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
		v.player.global_position = C.p2g(at.x, at.y, 0.0)
		v.yaw = yaw
		v.pitch = pitch
		for said in shot.get("owner_says", []):     # the owner types a line, as in the client
			if float(said[0]) >= t and float(said[0]) < t + 1.0 / fps / length:
				v._send({"type": "say", "text": str(said[1])})
		await process_frame
		v.player.global_position = C.p2g(at.x, at.y, 0.0)   # the film's camera path, whatever the pointer did
		v.yaw = yaw
		v.pitch = pitch
		v._place_camera()
		await RenderingServer.frame_post_draw
		root.get_viewport().get_texture().get_image().save_png(folder.path_join("f%05d.png" % i))
		clocks.append(snappedf(float(v.state.get("clock", -1.0)), 0.001))
		if i % 20 == 0:
			print("  %s %d/%d  window %s, camera pitch %.2f" % [shot["name"], i, n, str(root.size), v.cam.global_rotation.x])
	var f := FileAccess.open(folder.path_join("shot.json"), FileAccess.WRITE)
	f.store_string(JSON.stringify({"name": shot["name"], "frames": n, "fps": fps, "date": shot["date"], "clock": clocks,
		"quality": quality, "adapter": RenderingServer.get_video_adapter_name(),
		"method": str(ProjectSettings.get_setting("rendering/renderer/rendering_method"))}, " "))
	f.close()
	_mark(folder, "done")
	v.queue_free()
	root.scaling_3d_scale = 1.0
	root.msaa_3d = Viewport.MSAA_2X
	await process_frame
	await process_frame


## Writes a file named ``what`` in the shot's folder, holding the time:
## scripts/make_video.py waits for "joined" and "rolling" to know when to stage and step the
## world it serves.
static func _mark(folder: String, what: String) -> void:
	var f := FileAccess.open(folder.path_join(what), FileAccess.WRITE)
	f.store_string("%d\n" % Time.get_unix_time_from_system())
	f.close()
