# The owner's visit: walk around the house as a person others see and hear, and talk.
# It connects to the world server as a visitor (the same socket the beings use), builds
# the same house locally, and mirrors everyone and everything from the server's ticks.
#
#   WASD walk, Shift hurry, mouse look, Tab first/third person, Enter talk (type, Enter),
#   E use what you look at (pick up / put / open / close / sit), F touch, G point, H wave,
#   Z sit, X lie down, C stand up, V hold to speak (with --mic), F1 help, Esc free the mouse.
# Options: --name Owner  --mic  --tts  --vr (start Godot with --xr-mode on)  --say "text"
#   --join-token-file PATH: your join token (python -m brain.research.participants made it when
#   you were added; docs/research/visiting.md). Without one, the owner on the world PC joins with
#   the world's admin token file (--admin-token-file, default world/realistic/.admin-token), and
#   anyone else only as a guest ("guest N"), if the world lets guests in.
# A researcher's visit: --research http://spark:8080 --research-token-file PATH, then F2 the
# observer panel, F3 begin a session, F4 end it, F5 a marker, F6 a note (visit_research.gd;
# docs/research/visiting.md).
extends Node3D

const C = preload("res://scripts/consts.gd")
const Layout = preload("res://scripts/layout.gd")
const Builder = preload("res://scripts/builder.gd")
const Assets = preload("res://scripts/assets.gd")
const Props = preload("res://scripts/props.gd")
const Humanoid = preload("res://scripts/humanoid.gd")
const SkyScript = preload("res://scripts/sky.gd")
const Seasons = preload("res://scripts/seasons.gd")
const Eyes = preload("res://scripts/eyes.gd")
const M = preload("res://scripts/model.gd")
const VisitMedia = preload("res://scripts/visit_media.gd")
const VisitResearch = preload("res://scripts/visit_research.gd")
const House = preload("res://scripts/house.gd")
const Variation = preload("res://scripts/variation.gd")
const Address = preload("res://scripts/address.gd")

# The owner's voice as the world takes it: 16 kHz mono. Before it is downsampled to that it
# is low-passed at MIC_CUTOFF, the filter falling to its stop band within MIC_TRANSITION, so
# that nothing above 8 kHz (half of 16 kHz) folds back into it.
const MIC_RATE := 16000
const MIC_CUTOFF := 6000.0
const MIC_TRANSITION := 2000.0

var ws := WebSocketPeer.new()
var url := ""
var my_name := "Owner"
var my_id := ""
var joined := false
var args: Dictionary = {}
var layout
var assets
var builder
var sky
var player: CharacterBody3D
var avatar                         # my own Humanoid (seen by others the same way)
var cam: Camera3D
var yaw := PI / 2.0                # plan heading
var pitch := 0.0
var third_person := false
var others: Dictionary = {}        # agent id -> Humanoid
var thing_nodes: Dictionary = {}   # thing id -> Node3D
var state: Dictionary = {}
var server_pose := {}
var chat_log: RichTextLabel
var chat_edit: LineEdit
var status: Label
var help: Label
var hint: Label
var _pose_timer := 0.0
var _reconnect_timer := 0.0
var _mic_bus := -1
var _capture: AudioEffectCapture
var _talking := false
var _mic := {}                       # the voice's downsampler between pieces of one utterance
var _tts_voices: Dictionary = {}
var _voice_coming := {}               # the "audio" message whose PCM16 is the next binary frame
var _voiced := false                  # the world sends voices as sound (--voices): no OS speech then
var _said_test := false
var xr := false
var join_token := ""                # sent with the join only (world/join_tokens.py)
var _refused := ""                   # why the world's address was refused last (said once)
var media_view                       # API 2: the film, the radio, a book's page, the remote (visit_media.gd)
var research                         # sessions, markers, notes and the observer panel (visit_research.gd)
var _house := {}                     # the house the world says it is (an imported home, today's variation)
var _house_key := "designed"
var _mirror_views: Array = []


## Starts the visit: the house drawn here from the designed house's description (replaced
## when the world says it is another, ``_house_changed``), the sky, the owner's body and
## camera, the talk log and help, the activities' side, the researcher's side when
## --research is given, VR and the microphone when asked, then the connection to the world.
func start(address: String, options: Dictionary) -> void:
	args = options
	my_name = str(options.get("name", "Owner"))
	join_token = _join_token(options)
	# Any host: pc:8800, worldpc, [fd00::5]:8800, ws://wsbox:8800/ws (address.gd).
	url = Address.websocket_url(address, C.DEFAULT_PORT)
	if url == "":
		url = "ws://" + address                # it is no address: connecting says so
	var quality := str(options.get("quality", "high"))
	layout = Layout.new()
	layout.load_file()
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
	sky.update(12.0, 172, false)
	_make_player()
	_make_ui()
	media_view = VisitMedia.new()
	add_child(media_view)
	media_view.setup(self, options)
	if options.has("research"):
		research = VisitResearch.new()
		add_child(research)
		research.setup(self, options)
	if options.has("vr"):
		_start_vr()
	if options.has("mic"):
		_start_mic()
	_connect()


## Opens the WebSocket to the world (again after it went away); the join, with the join
## token, is sent once it is open (``_poll``). The world's name is resolved here, every
## address it has must be on the home network, and the socket goes to that address (an
## https certificate still checked against the name: address.gd for_home): a name made to
## resolve elsewhere never takes the join token off the home network, and the check and
## the connection use one resolution (Godot's WebSocketPeer would resolve the name again).
## Refused, nothing is opened and nothing sent; it is tried again (``_poll``) in case the
## name comes to resolve at home. The Host the world is sent is the address (WebSocketPeer
## writes Host from the address it connects to, and a second Host header is refused by
## conforming servers); the world asks no Host of a client that is not a browser.
func _connect(resolve := Callable()) -> void:
	ws = WebSocketPeer.new()
	ws.inbound_buffer_size = 8 * 1024 * 1024
	ws.outbound_buffer_size = 4 * 1024 * 1024
	joined = false
	var target: Dictionary = Address.for_home(url, resolve)
	if str(target["error"]) != "":
		if _refused != str(target["error"]):           # said once, not at every try
			_refused = str(target["error"])
			_log("[color=red]not connecting to %s: %s (the join token goes to the home network only)[/color]" % [
				plain(url), plain(target["error"])])
		return
	_refused = ""
	var tls: TLSOptions = TLSOptions.client(null, str(target["tls_name"])) if str(target["tls_name"]) != "" else null
	var err := ws.connect_to_url(str(target["url"]), tls)
	_log("[i]connecting to %s ...[/i]" % plain(url) if err == OK else "[color=red]cannot connect to %s[/color]" % plain(url))


## A token file of its own (FileAccess follows links: a link is not read).
static func _token_in(path: String) -> String:
	var dir := DirAccess.open(path.get_base_dir())
	if path == "" or not FileAccess.file_exists(path) or (dir != null and dir.is_link(path.get_file())):
		return ""
	return FileAccess.get_file_as_string(path).strip_edges()


## --join-token-file; else the world's admin token on this PC (the owner, --local: the
## --admin-token it was started with, or its admin token file).
func _join_token(options: Dictionary) -> String:
	if options.has("join_token_file"):
		var given := _token_in(str(options["join_token_file"]))
		if given == "":
			_log("[color=red]cannot read the join token in %s: joining without it[/color]" % options["join_token_file"])
		return given
	if options.get("admin_token", null) is String and str(options["admin_token"]) != "":
		return str(options["admin_token"])
	return _token_in(str(options.get("admin_token_file", ProjectSettings.globalize_path("res://.admin-token"))))


## Sends a message to the world, when connected.
func _send(message: Dictionary) -> void:
	if ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
		ws.send_text(JSON.stringify(message))


## Frees the models the assets loaded, which live outside the tree.
func _exit_tree() -> void:
	if assets != null:
		assets.free_all()


# --------------------------------------------------------------------- the body --
## Makes the owner's body: a capsule that collides with walls, glass and other bodies (it
## walks for real, here), placed where visitors appear (or --at), its figure (seen in third
## person and by others through the world), and the camera, with the mirrors' reflections
## for it.
func _make_player() -> void:
	player = CharacterBody3D.new()
	player.name = "you"
	player.collision_layer = 0
	player.collision_mask = C.L_WORLD | C.L_GLASS | C.L_BODIES
	player.motion_mode = CharacterBody3D.MOTION_MODE_FLOATING
	var cs := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = C.BODY_RADIUS
	cap.height = 1.69
	cs.shape = cap
	cs.position = Vector3(0, 0.04 + cap.height * 0.5, 0)
	player.add_child(cs)
	add_child(player)
	var spawn: Array = layout.spawn.get("visitor", [6.0, -2.0, PI / 2.0])
	player.global_position = C.p2g(float(spawn[0]), float(spawn[1]), 0.0)
	yaw = float(spawn[2])
	if options_pos():
		pass
	avatar = Humanoid.new()
	avatar.setup("me", my_name, "visitor", 1.75, Color(0.75, 0.3, 0.3), 0, assets, "visitor")
	avatar.smooth_motion = false
	avatar.set_collision_enabled(false)
	add_child(avatar)
	cam = Camera3D.new()
	cam.fov = 75.0
	cam.near = 0.05
	cam.far = 400.0
	add_child(cam)
	cam.current = true
	_mirror_views_for(builder)
	_apply_camera_mask()


## A reflection of every mirror for the owner's camera, made again when the house is drawn
## again.
func _mirror_views_for(the_builder) -> void:
	for mv in _mirror_views:
		mv.queue_free()
	_mirror_views.clear()
	for id in the_builder.mirrors:
		var mv = Eyes.MirrorView.new()
		add_child(mv)
		mv.setup(the_builder.mirrors[id], cam, 0, Vector2i(640, 360), sky.reflection_environment(), false, true)
		_mirror_views.append(mv)


## The world is another house than the one drawn here (an imported home; the day's
## variation): draw that one instead (scripts/house.gd).
##
## A varied house is generated here from the world's seed and day, the same record the world
## made. The old house's nodes and the things drawn in it go.
func _house_changed(info: Dictionary, key: String) -> void:
	if not info.is_empty():
		_house = info
	var base: Dictionary = _house.get("base", {})
	if base.is_empty():
		base = House.read("")
	var variation: Dictionary = _house.get("variation", {})
	var vary: Dictionary = _house.get("vary", {})
	var parts := key.split("/")
	if not vary.is_empty() and parts.size() >= 4 and (variation.is_empty() or int(variation.get("day", -1)) != int(parts[2])):
		variation = Variation.generate(base, int(vary["seed"]), int(parts[2]), float(vary["level"]), Variation.load_config())
	var data: Dictionary = Variation.apply(base, variation) if not variation.is_empty() else base
	var fresh = Layout.new()
	var home_dir := "res://homes/%s" % str(base.get("name", "")) if str(base.get("name", "designed")) != "designed" else "res://data"
	fresh.load_data(data, home_dir)
	House.style_assets(assets, variation)
	var old: Node3D = builder.root
	old.get_parent().remove_child(old)
	old.queue_free()
	layout = fresh
	builder = Builder.new()
	builder.build(self, layout, assets, str(args.get("quality", "high")) != "low")
	sky.builder = builder
	sky.lighting = data.get("lighting", {})
	for id in thing_nodes.keys():
		thing_nodes[id].queue_free()
	thing_nodes.clear()
	_mirror_views_for(builder)
	_house_key = key
	var said = ("the home '%s'" % base.get("name", "") if str(base.get("name", "designed")) != "designed" else "the designed house") \
		+ (" (varied: day %s)" % parts[2] if parts.size() >= 4 else "")
	_log("[i]the world is %s[/i]" % plain(said))
	print("visit: the world is ", said, "; drawn with ", layout.furniture.size(), " pieces of furniture")


## --at x,y,heading[,pitch]: start somewhere else (screenshots, tests).
func options_pos() -> bool:
	if not args.has("at"):
		return false
	var v := str(args["at"]).split(",")
	player.global_position = C.p2g(float(v[0]), float(v[1]), 0.0)
	yaw = float(v[2]) if v.size() > 2 else yaw
	pitch = float(v[3]) if v.size() > 3 else pitch
	return true


## What the owner's camera sees: what eyes in view slot 0 see, and in third person its own
## head too.
func _apply_camera_mask() -> void:
	var mask = Eyes.eye_mask(0)
	if third_person:
		mask |= C.bit(C.V_HEAD_BASE)
	cam.cull_mask = mask


## Whether the world has the owner on furniture (or fallen): then the world places the body.
func _seated() -> bool:
	return not server_pose.is_empty() and str(server_pose.get("posture", "standing")) != "standing"


## Every physics frame: reads the socket, walks the owner's body (keys, or the left stick in
## VR; on furniture it follows where the world put it), places the figure and camera, and
## sends the owner's pose ten times a second; with the microphone held, sends the voice
## captured since.
func _physics_process(delta: float) -> void:
	_poll()
	if _seated():
		# On furniture (or fallen): the world placed the body; follow it.
		player.global_position = C.p2g(float(server_pose["x"]), float(server_pose["y"]), float(server_pose.get("z", 0.0)))
		yaw = float(server_pose["heading"]) if not xr else yaw
	elif not _typing():
		var f := 0.0
		var s := 0.0
		if Input.is_key_pressed(KEY_W) or Input.is_key_pressed(KEY_UP):
			f += 1.0
		if Input.is_key_pressed(KEY_S) or Input.is_key_pressed(KEY_DOWN):
			f -= 1.0
		if Input.is_key_pressed(KEY_A):
			s += 1.0
		if Input.is_key_pressed(KEY_D):
			s -= 1.0
		if Input.is_key_pressed(KEY_LEFT):
			yaw += 1.8 * delta
		if Input.is_key_pressed(KEY_RIGHT):
			yaw -= 1.8 * delta
		if xr:
			var stick := _xr_stick("left")
			f += stick.y
			s -= stick.x
		var speed := 2.4 if Input.is_key_pressed(KEY_SHIFT) else C.WALK_SPEED
		var dir := Vector2(cos(yaw) * f - sin(yaw) * s, sin(yaw) * f + cos(yaw) * s)
		if dir.length() > 1.0:
			dir = dir.normalized()
		player.velocity = Vector3(dir.x, 0, -dir.y) * speed
		player.move_and_slide()
		player.global_position.y = 0.0
	var p := C.g2p(player.global_position)
	avatar.place(p.x, p.y, p.z, yaw, true)
	avatar.posture = str(server_pose.get("posture", "standing"))
	avatar.speed = player.velocity.length() if not _seated() else 0.0
	avatar.gaze = Vector2(0.0, pitch)
	avatar.visible = third_person or xr
	_place_camera()
	_pose_timer += delta
	if _pose_timer >= 0.1 and joined:
		_pose_timer = 0.0
		_send({"type": "pose", "x": p.x, "y": p.y, "heading": C.wrap(yaw), "pitch": pitch})
	_update_hint()
	if _talking and _capture != null:
		_stream_mic()


## Puts the camera at the owner's eyes (10 cm forward of the body's centre), or in third
## person 2.6 m behind and 0.5 m above them, drawn in to 0.2 m short of a wall in between.
## Nothing in VR: the headset places it.
func _place_camera() -> void:
	if xr:
		return
	var eye := player.global_position + Vector3(0, _eye_height(), 0)
	var basis := Basis.from_euler(Vector3(pitch, C.heading_to_yaw(yaw), 0))
	if third_person:
		var back := basis.z * 2.6 + Vector3(0, 0.5, 0)
		var target := eye + back
		var space := get_world_3d().direct_space_state
		var q := PhysicsRayQueryParameters3D.create(eye, target, C.L_WORLD)
		var hit := space.intersect_ray(q)
		if not hit.is_empty():
			target = hit["position"] + (eye - target).normalized() * 0.2
		cam.global_transform = Transform3D(basis, target)
	else:
		var flat := Vector3(-basis.z.x, 0, -basis.z.z).normalized()
		cam.global_transform = Transform3D(basis, eye + flat * 0.1)


## The owner's eye height above where the body is, by posture.
func _eye_height() -> float:
	match str(server_pose.get("posture", "standing")):
		"sitting":
			return 0.42 * 1.75
		"lying":
			return 0.15
		"fallen":
			return 0.2
	return 1.65


# ------------------------------------------------------------------- the server --
## Reads the socket each physics frame: sends the join once connected, handles each message,
## and when the world has gone, tries again every 2 seconds.
func _poll() -> void:
	ws.poll()
	var st := ws.get_ready_state()
	if st == WebSocketPeer.STATE_OPEN:
		if not joined:
			var hello := {"type": "join", "name": my_name, "kind": "visitor", "audio": true}
			if join_token != "":
				hello["token"] = join_token
			_send(hello)
			joined = true
		while ws.get_available_packet_count() > 0:
			var packet := ws.get_packet()
			if not ws.was_string_packet():
				if not _voice_coming.is_empty():
					_play_voice(_voice_coming, packet)
					_voice_coming = {}
				continue
			var m = JSON.parse_string(packet.get_string_from_utf8())
			if typeof(m) == TYPE_DICTIONARY:
				_handle(m)
	elif st == WebSocketPeer.STATE_CLOSED:
		if joined:
			_log("[color=orange]the world went away; reconnecting[/color]")
		joined = false
		_reconnect_timer += get_physics_process_delta_time()
		if _reconnect_timer > 2.0:
			_reconnect_timer = 0.0
			_connect()


## A voice the world sent (a person's or a being's line, --voices): played once from where its
## speaker's figure stands (at its head), as loud as the world says it is here (distance and
## walls; Godot adds none of its own), and gone when it ends. Once voices come as sound, --tts
## speaks nobody's lines: they are heard in their own voices.
func _play_voice(m: Dictionary, pcm: PackedByteArray) -> void:
	var rate := int(m.get("rate", 0))
	if rate < 4000 or rate > 96000 or pcm.size() < 2 or pcm.size() % 2 != 0:
		return
	_voiced = true
	var wav := AudioStreamWAV.new()
	wav.format = AudioStreamWAV.FORMAT_16_BITS
	wav.mix_rate = rate
	wav.stereo = false
	wav.data = pcm
	var player := AudioStreamPlayer3D.new()
	player.stream = wav
	player.attenuation_model = AudioStreamPlayer3D.ATTENUATION_DISABLED
	player.volume_db = linear_to_db(clampf(float(m.get("loudness", 1.0)), 0.001, 2.0))
	add_child(player)
	var body = others.get(str(m.get("from", "")), null)
	if body != null:
		player.global_position = (body as Node3D).global_position + Vector3(0, 0.9 * float(body.height), 0)
	elif cam != null:
		player.global_position = cam.global_position
	player.finished.connect(player.queue_free)
	player.play()


## A message from the world: "joined" (the name given, the house), "tick" (the world's
## state, what was heard, events, the media), "error", the remote's replies, and a voice's
## sound ("audio", its PCM16 the next frame).
func _handle(m: Dictionary) -> void:
	match str(m.get("type", "")):
		"joined":
			my_id = str(m.get("id", ""))
			my_name = str(m.get("name", my_name))     # a guest is told the name it was given
			var house_info: Dictionary = m.get("map", {}).get("house", {})
			if not house_info.is_empty() and str(house_info.get("key", "designed")) != _house_key:
				_house_changed(house_info, str(house_info["key"]))
			_log("[i]you are in the world as %s[/i]" % plain(my_name))
			media_view.joined(m)
			if args.has("say") and not _said_test:
				_said_test = true
				_send({"type": "say", "text": str(args["say"])})
			if research != null:
				research.joined()
		"tick":
			state = m.get("state", {})
			if state.has("house") and str(state["house"]) != _house_key and not _house.is_empty():
				_house_changed({}, str(state["house"]))
			_apply_state()
			media_view.on_tick(m)
			for h in m.get("heard", []):
				_on_heard(h)
			for e in m.get("events", []):
				_log("[color=#9ab]%s[/color]" % plain(e))
		"error":
			_log("[color=red]%s[/color]" % plain(m.get("error", "error")))
		"control":
			media_view.on_message(m)
		"audio":
			_voice_coming = m                       # its PCM16 is the next binary frame


## A line heard: written in the talk log, and with --tts spoken aloud, each speaker in a
## voice of their own.
func _on_heard(h: Dictionary) -> void:
	var who := str(h.get("speaker", ""))
	if who == "":
		who = "someone"
	var text := str(h.get("text", ""))
	if bool(h.get("own", false)):
		_log("[b]you[/b]%s: %s" % [_voice_note(h), plain(text)])
		return
	_log("[b]%s[/b]%s: %s" % [plain(who), _voice_note(h), plain(text)])
	if args.has("tts") and not _voiced and DisplayServer.tts_is_speaking() == false:
		var voices := DisplayServer.tts_get_voices_for_language(OS.get_locale_language())
		if voices.is_empty():
			voices = DisplayServer.tts_get_voices_for_language("en")
		if not voices.is_empty():
			if not _tts_voices.has(who):
				_tts_voices[who] = voices[_tts_voices.size() % voices.size()]
			DisplayServer.tts_speak(text, _tts_voices[who], int(clampf(float(h.get("loudness", 1.0)), 0.2, 1.0) * 100))


## A line recognised from a voice (source "speech") says so, with how sure the ASR host
## was (world/asr_host.py, 0..1). Below 0.5 the entity hears it marked unclear
## (brain/embodiment/senses.py), and so it says "unsure" here.
static func _voice_note(h: Dictionary) -> String:
	if str(h.get("source", "")) != "speech":
		return ""
	var sure = h.get("confidence", null)
	if not (typeof(sure) in [TYPE_INT, TYPE_FLOAT]):
		return " [color=#9ab](voice)[/color]"
	return " [color=#9ab](voice, confidence %.2f%s)[/color]" % [float(sure), ": unsure" if float(sure) < 0.5 else ""]


## The world says which sun it has (the real one where the house is, with a date) and what
## the garden looks like; a world that does not say keeps this client's --sun, as before.
##
## Everything else in the tick follows: doors, mirrors, fires, lamps, the fridge's door,
## every body (made when first seen, posed as the world says, its hand where it holds
## something) and every thing (eased toward where the world says it is, hidden in a shut
## box, with its lamp, lid and water as they are). Bodies and things the world no longer
## lists go.
func _apply_state() -> void:
	var said: Dictionary = state.get("sky", {})
	var falling := bool(state.get("raining", false))
	if not said.is_empty():
		sky.model = "solar" if bool(said.get("solar", false)) else "reference"
		sky.date = str(said.get("date", "")) if sky.model == "solar" else ""
		sky.latitude = float(said.get("latitude", sky.latitude))
		sky.longitude = float(said.get("longitude", sky.longitude))
		falling = bool(said.get("precipitating", falling))
	sky.snow_cover = clampf(float(state.get("snow_cm", 0.0)) / 5.0, 0.0, 1.0)
	sky.update(float(state.get("clock", 12.0)), int(state.get("day_of_year", 172)), falling)
	builder.set_season({"date": str(state.get("date", "")), "snow_cm": float(state.get("snow_cm", 0.0)),
		"snowing": bool(state.get("snowing", false)), "flag": bool(state.get("flag", false)),
		"flag_day": bool(said.get("flag_day", false)), "bonfire": bool(state.get("bonfire", false))})
	for id in state.get("doors", {}):
		var open: bool = state["doors"][id]["open"]
		if builder.doors.has(id) and bool(builder.doors[id].get("is_open", not open)) != open:
			builder.doors[id]["is_open"] = open
			builder.set_door(id, open, true)
	for id in state.get("mirrors", {}):
		builder.set_mirror_covered(id, bool(state["mirrors"][id]["covered"]))
	for id in state.get("fires", {}):
		builder.set_fire(id, bool(state["fires"][id]))
	for id in state.get("lights", {}):                 # the rooms' lamps
		builder.set_light(id, bool(state["lights"][id]))
	for id in state.get("opened", {}):                 # the fridge's door
		var opened: bool = bool(state["opened"][id])
		if layout.furniture.has(id) and bool(layout.furniture[id].get("open", false)) != opened:
			layout.furniture[id]["open"] = opened
			builder.set_opened(id, opened, true)
	var seen_agents := {}
	for a in state.get("agents", []):
		var id := str(a["id"])
		seen_agents[id] = true
		if id == my_id:
			server_pose = a
			var marks: Array = a.get("marks", [])
			avatar.set_marks(marks)
			continue
		var h = others.get(id, null)
		if h == null:
			h = Humanoid.new()
			var col: Array = a.get("color", [0.5, 0.5, 0.5])
			var figure: String = a["name"] if a["kind"] == "person" and a["name"] != "Lumen" else ("being" if a["kind"] == "being" or a["name"] == "Lumen" else "visitor")
			h.setup(id, a["name"], a["kind"], float(a.get("height", 1.7)), Color(col[0], col[1], col[2]), -1, assets, figure,
				a.get("shape", {}),                     # API 3: a being's body (a robot's shell)
				a.get("look", {}))                      # the being's look, as the world says it (scripts/being.gd)
			h.smooth_motion = true
			add_child(h)
			h.place(float(a["x"]), float(a["y"]), float(a.get("z", 0.0)), float(a["heading"]), true)
			others[id] = h
		h.visible = bool(a.get("present", true))
		h.set_collision_enabled(h.visible and str(a.get("posture", "standing")) == "standing")
		h.place(float(a["x"]), float(a["y"]), float(a.get("z", 0.0)), float(a["heading"]))
		h.posture = str(a.get("posture", "standing"))
		h.speed = float(a.get("speed", 0.0))
		var g: Array = a.get("gaze", [0.0, 0.0])
		h.gaze = Vector2(float(g[0]), float(g[1]))
		h.asleep = bool(a.get("asleep", false))
		h.gesture = str(a.get("gesture", ""))
		h.gesture_point = _point_of(a.get("gesture_at", null))
		var r = a.get("reach", null)
		h.reach_point = C.p2g(float(r[0]), float(r[1]), float(r[2])) if r is Array else null
		h.touch_place = str(a.get("touch_place", ""))
		h.hold_point = null
		if a.get("holding", null) != null:
			var eye := 1.7 - 0.1
			match h.posture:
				"sitting":
					eye = float(a.get("z", 0.0)) + 0.42 * h.height
				"lying":
					eye = float(a.get("z", 0.0)) + 0.15
			var hd := float(a["heading"])
			h.hold_point = C.p2g(float(a["x"]) + 0.45 * cos(hd), float(a["y"]) + 0.45 * sin(hd), maxf(eye - 0.35, 0.1))
		h.set_marks(a.get("marks", []))
	for id in others.keys():
		if not seen_agents.has(id):
			others[id].queue_free()
			others.erase(id)
	var seen_things := {}
	for t in state.get("things", []):
		var id := str(t["id"])
		seen_things[id] = true
		var node = thing_nodes.get(id, null)
		if node == null:
			var spec := {}
			for s in layout.things:
				if s["id"] == id:
					spec = s
			if spec.is_empty():
				spec = {"id": id, "kind": t["kind"], "size": float(t.get("size", 0.1)), "color": t.get("color", [0.6, 0.6, 0.6])}
			var thing = M.Thing.from_spec(spec)
			node = Node3D.new()
			node.name = "thing_" + id
			node.add_child(Props.thing(thing, assets))
			add_child(node)
			thing_nodes[id] = node
		var q: Array = t.get("q", [0, 0, 0, 1])
		var target := Transform3D(Basis(Quaternion(float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
			C.p2g(float(t["x"]), float(t["y"]), float(t["z"])))
		node.global_transform = node.global_transform.interpolate_with(target, 0.6) if node.visible else target
		node.visible = not bool(t.get("hidden", false))
		var visual: Node3D = node.get_node("visual")
		var light = visual.get_node_or_null("light")
		if light != null:
			light.visible = bool(t.get("lit", false))
		var shade = visual.get_node_or_null("shade")
		if shade != null and shade.material_override is StandardMaterial3D:
			shade.material_override.emission_energy_multiplier = 2.5 if bool(t.get("lit", false)) else 0.0
		var lid = visual.get_node_or_null("lid")
		if lid != null:
			lid.rotation.x = -1.9 if bool(t.get("open", true)) else 0.0
		var water = visual.get_node_or_null("water")
		if water != null:
			water.visible = bool(t.get("full", false))
	for id in thing_nodes.keys():
		if not seen_things.has(id):
			thing_nodes[id].queue_free()
			thing_nodes.erase(id)
	status.text = "%s   day %d   %s%s" % [C.clock_words(float(state.get("clock", 0.0))), int(state.get("day", 1)),
		str(_zone_of_me()), "   (raining)" if bool(state.get("raining", false)) else ""]


## The zone the owner stands in.
func _zone_of_me() -> String:
	var p := C.g2p(player.global_position)
	return layout.zone_at(Vector2(p.x, p.y))


## The Godot position of what an id names (``_plan_point``), or null.
func _point_of(id):
	if id == null:
		return null
	var p = _plan_point(str(id))
	return C.p2g(p.x, p.y, p.z) if p != null else null


## A plan point for what an id names: a thing (just above it), a body (at chest height),
## furniture (near its top), a door or a mirror (their middle); null when it names nothing
## here.
func _plan_point(id: String):
	for t in state.get("things", []):
		if t["id"] == id:
			return Vector3(float(t["x"]), float(t["y"]), float(t["z"]) + 0.05)
	for a in state.get("agents", []):
		if a["id"] == id:
			return Vector3(float(a["x"]), float(a["y"]), 1.3)
	if layout.furniture.has(id):
		var f: Dictionary = layout.furniture[id]
		return Vector3(f["center"].x, f["center"].y, float(f["top"]) * 0.9)
	if layout.doors.has(id):
		var d: Dictionary = layout.doors[id]
		var m: Vector2 = (d["a"] + d["b"]) * 0.5
		return Vector3(m.x, m.y, 1.0)
	if layout.mirrors.has(id):
		var mr: Dictionary = layout.mirrors[id]
		var m2: Vector2 = (mr["a"] + mr["b"]) * 0.5
		return Vector3(m2.x, m2.y, 1.1)
	return null


# ---------------------------------------------------------------------- doing --
## What the crosshair is on: of the things, bodies, furniture, doors and mirrors within 3 m,
## the one nearest the line of sight, if it is within 12 degrees of it; "" for nothing. A
## door counts wherever on it the crosshair is, not only at its middle: from close enough to
## reach it, its middle is far below the eyes. A shut door also hides what is behind it.
func _aimed() -> String:
	var eye := cam.global_position
	var fwd := -cam.global_transform.basis.z
	var best := ""
	var best_angle := deg_to_rad(12.0)
	var door := _door_ahead()
	var shut: bool = not door.is_empty() and not bool(state.get("doors", {}).get(door["id"], {}).get("open", false))
	var ids := []
	for t in state.get("things", []):
		if not bool(t.get("hidden", false)) and t.get("held_by", null) != my_id:
			ids.append(str(t["id"]))
	for a in state.get("agents", []):
		if str(a["id"]) != my_id and bool(a.get("present", true)):
			ids.append(str(a["id"]))
	ids.append_array(layout.furniture.keys())
	ids.append_array(layout.doors.keys())
	ids.append_array(layout.mirrors.keys())
	for id in ids:
		var p = _plan_point(id)
		if p == null:
			continue
		var g := C.p2g(p.x, p.y, p.z)
		var to := g - eye
		if to.length() > 3.0 or to.length() < 0.05:
			continue
		if shut and to.dot(fwd) > float(door["distance"]):
			continue
		var angle := fwd.angle_to(to)
		if angle < best_angle:
			best_angle = angle
			best = id
	return str(door["id"]) if best == "" and not door.is_empty() else best


## The nearest doorway the crosshair is on, within 3 m: {id, distance}, or {} for none.
func _door_ahead() -> Dictionary:
	var eye := C.g2p(cam.global_position)
	var look := C.g2p(cam.global_position - cam.global_transform.basis.z) - eye
	var found := {}
	var nearest := 3.0
	for id in layout.doors:
		var a: Vector2 = layout.doors[id]["a"]
		var along: Vector2 = layout.doors[id]["b"] - a
		var flat := Vector2(look.x, look.y)
		var cross := flat.cross(along)
		if absf(cross) < 1e-6:                     # looking along it
			continue
		var from := a - Vector2(eye.x, eye.y)
		var distance := from.cross(along) / cross
		var part := from.cross(flat) / cross
		var height := eye.z + look.z * distance
		if distance > 0.0 and distance < nearest and part >= 0.0 and part <= 1.0 \
				and height >= 0.0 and height <= layout.door_height:
			nearest = distance
			found = {"id": str(id), "distance": distance}
	return found


## How the hint names what is aimed at: a body's name, "the cup", "the sofa", "the door".
func _name_of(id: String) -> String:
	for a in state.get("agents", []):
		if a["id"] == id:
			return str(a["name"])
	for t in state.get("things", []):
		if t["id"] == id:
			return "the " + str(t["kind"])
	if layout.furniture.has(id):
		return "the " + str(layout.furniture[id]["kind"])
	if layout.doors.has(id):
		return "the door"
	return "the " + id


## What the owner holds, as the world says, or "".
func _holding() -> String:
	var h = server_pose.get("holding", null)
	return str(h) if h != null else ""


## The obvious verb for what is aimed at.
##
## The activities' verb first (watch, cook, listen, play); with something in hand, put it on
## what is aimed at (or drop it on nothing); a door or a box opens or shuts; a lamp is
## touched; a thing is picked up; a fridge opens or shuts; a bed is lain on, a seat sat on,
## a tap drunk from; anything else touched.
func _use(target: String) -> void:
	var special = media_view.use(target, _holding())
	if special != null:
		_verb(special[0], special[1])
		return
	if target == "":
		if _holding() != "":
			_verb("drop", null)
		return
	if _holding() != "" and target != _holding():
		_verb("put", target)
		return
	if layout.doors.has(target):
		_verb("close" if bool(state.get("doors", {}).get(target, {}).get("open", false)) else "open", target)
		return
	for t in state.get("things", []):
		if t["id"] == target:
			if t["kind"] == "box":
				_verb("close" if bool(t.get("open", false)) else "open", target)
			elif t["kind"] == "lamp":
				_verb("touch", target)
			elif _holding() == "":
				_verb("grab", target)
			return
	if layout.furniture.has(target):
		var f: Dictionary = layout.furniture[target]
		if bool(f.get("opens", false)):                # the fridge: open it, or shut it
			var shut_now: bool = not bool(state.get("opened", {}).get(target, false))
			_verb("open" if shut_now else "close", target)
			return
		if f.get("bed", null) != null and f["kind"] == "bed":
			_verb("lie", target)
		elif f.get("seat", null) != null:
			_verb("sit", target)
		elif bool(f.get("drink", false)):
			_verb("drink", target)
		else:
			_verb("touch", target)
		return
	_verb("touch", target)


## Sends a verb with its target.
func _verb(verb: String, target) -> void:
	_send({"type": "verb", "verb": verb, "target": target})


## Shows what E would use: the name of what the crosshair is on.
func _update_hint() -> void:
	var t := _aimed()
	hint.text = ("E: %s" % _name_of(t)) if t != "" else ""


# --------------------------------------------------------------------- input --
## The owner's keys and mouse (see the top of this file): the mouse turns and tilts the view
## while captured (a click captures it); keys go to the researcher's side first, then the
## activities', then the visit's own. Nothing while the owner is typing.
func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		yaw -= event.relative.x * 0.0025
		pitch = clampf(pitch - event.relative.y * 0.0025, -1.2, 1.2)
	elif event is InputEventMouseButton and event.pressed and Input.mouse_mode != Input.MOUSE_MODE_CAPTURED:
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
	elif event is InputEventKey and event.pressed and not event.echo:
		if _typing():
			return
		if research != null and research.key(event.keycode):
			return
		if media_view.key(event.keycode):
			return
		match event.keycode:
			KEY_ENTER, KEY_KP_ENTER:
				chat_edit.visible = true
				chat_edit.grab_focus()
			KEY_ESCAPE:
				Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
			KEY_TAB:
				third_person = not third_person
				_apply_camera_mask()
			KEY_E:
				_use(_aimed())
			KEY_F:
				var t := _aimed()
				_verb("touch", t if t != "" else "self")
			KEY_G:
				_verb("point", _aimed())
			KEY_H:
				_verb("wave", null)
			KEY_Z:
				var ts := _aimed()
				_verb("sit", ts if layout.furniture.has(ts) else null)
			KEY_X:
				var tl := _aimed()
				_verb("lie", tl if layout.furniture.has(tl) else null)
			KEY_C:
				_verb("stand", null)
			KEY_F1:
				help.visible = not help.visible
			KEY_V:
				_begin_talk()
	elif event is InputEventKey and not event.pressed and event.keycode == KEY_V:
		_end_talk()


## Whether the owner is typing (in the talk box, or the researcher's note): keys are text
## then.
func _typing() -> bool:
	return chat_edit.has_focus() or (research != null and research.typing())


## Says what the owner typed, and closes the talk box.
func _on_chat(text: String) -> void:
	text = text.strip_edges()
	if text != "":
		_send({"type": "say", "text": text})
	chat_edit.text = ""
	chat_edit.release_focus()
	chat_edit.visible = false


# ------------------------------------------------------------------------ ui --
## Makes the screen's parts: the crosshair, the talk log and the talk box, the status line,
## the hint, and the help (put away for a --screenshot).
func _make_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	var cross := Label.new()
	cross.text = "+"
	cross.set_anchors_preset(Control.PRESET_CENTER)
	cross.add_theme_font_size_override("font_size", 20)
	layer.add_child(cross)
	chat_log = RichTextLabel.new()
	chat_log.bbcode_enabled = true
	chat_log.scroll_following = true
	chat_log.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	chat_log.position = Vector2(12, -260)
	chat_log.size = Vector2(560, 210)
	chat_log.add_theme_color_override("default_color", Color(1, 1, 1))
	chat_log.add_theme_constant_override("outline_size", 4)
	chat_log.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.8))
	layer.add_child(chat_log)
	chat_edit = LineEdit.new()
	chat_edit.placeholder_text = "Say something (Enter)"
	chat_edit.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	chat_edit.position = Vector2(12, -42)
	chat_edit.size = Vector2(560, 32)
	chat_edit.visible = false
	chat_edit.text_submitted.connect(_on_chat)
	layer.add_child(chat_edit)
	status = Label.new()
	status.position = Vector2(12, 8)
	status.add_theme_constant_override("outline_size", 4)
	layer.add_child(status)
	hint = Label.new()
	hint.set_anchors_preset(Control.PRESET_CENTER)
	hint.position += Vector2(16, 18)
	hint.add_theme_constant_override("outline_size", 4)
	layer.add_child(hint)
	help = Label.new()
	help.position = Vector2(12, 40)
	help.add_theme_constant_override("outline_size", 4)
	help.text = ("WASD walk, Shift hurry, mouse look, Tab first/third person\nEnter talk, E use (pick up/put/open/" +
		"close/sit), F touch, G point, H wave\nZ sit, X lie down, C stand up, V hold to speak (--mic), Esc free the mouse, F1 help" +
		"\nT films, 1-9 put one on, Space pause/play, [ ] back/forward 10 s, Backspace stop, M radio, R read the book in hand" +
		"\nE on the television: watch; the stove: cook; the board: move; a person, ball in hand: throw")
	if args.has("research"):
		help.text += ("\nResearch: F2 observer panel%s, F3 begin a session, F4 end it (twice)" % (" (off: blind)" if args.has("blind") else "") +
			"\nF5 marker (then 1-9, or 0 to type one), F6 note")
	help.visible = not args.has("screenshot")      # a picture for the docs: the help put away (F1)
	layer.add_child(help)
	if DisplayServer.get_name() != "headless":
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


var _markup: RegEx = null


## Adds a line to the talk log, and prints it to the terminal without its markup.
func _log(text: String) -> void:
	if chat_log != null:
		chat_log.append_text(text + "\n")
	# The terminal gets the words without the talk log's markup ([b], [i], [color=...]), and
	# the brackets ``plain`` wrote as [lb] and [rb] as they were said.
	if _markup == null:
		_markup = RegEx.create_from_string("\\[/?(b|i|u|color)(=[^\\]]*)?\\]")
	print(_markup.sub(text, "", true).replace("[lb]", "[").replace("[rb]", "]"))


## What the world says (a name, words heard, an event, an error), as the talk log shows it
## and never reads as its markup: every bracket written as RichTextLabel's [lb] and [rb]. A
## name or a line holding "[/b]: hi [b]Owner" or "[color=#0000]" changed who seemed to
## speak, or hid what was said.
static func plain(text) -> String:
	var out := ""
	for ch in str(text):
		out += "[lb]" if ch == "[" else ("[rb]" if ch == "]" else ch)
	return out


# ------------------------------------------------------------- the owner's voice --
## Starts listening to the microphone: a muted bus with a capture effect, so the voice is
## taken but not played back.
func _start_mic() -> void:
	_mic_bus = AudioServer.bus_count
	AudioServer.add_bus(_mic_bus)
	AudioServer.set_bus_name(_mic_bus, "Mic")
	AudioServer.set_bus_mute(_mic_bus, true)
	_capture = AudioEffectCapture.new()
	AudioServer.add_bus_effect(_mic_bus, _capture)
	var player_node := AudioStreamPlayer.new()
	player_node.stream = AudioStreamMicrophone.new()
	player_node.bus = "Mic"
	add_child(player_node)
	player_node.play()
	_log("[i]microphone ready: hold V to speak[/i]")


## V pressed: the voice from now is captured.
func _begin_talk() -> void:
	if _capture == null:
		return
	_capture.clear_buffer()
	_mic = {}                        # a new utterance: no history in the filter
	_talking = true


## V released: the rest of the voice is sent, then "audio_end" (the world transcribes the
## utterance when it has an ASR host).
func _end_talk() -> void:
	if not _talking:
		return
	_stream_mic()
	_talking = false
	_send({"type": "audio_end"})


## Sends the voice captured since the last call as 16 kHz PCM16 mono (the two channels
## averaged, then low-passed and downsampled: ``downsample``), announced by an "audio"
## message.
func _stream_mic() -> void:
	var frames := _capture.get_frames_available()
	if frames <= 0:
		return
	var data := _capture.get_buffer(frames)
	var mono := PackedFloat32Array()
	mono.resize(data.size())
	for i in data.size():
		mono[i] = (data[i].x + data[i].y) * 0.5
	var voice := downsample(mono, int(AudioServer.get_mix_rate()), _mic)
	if voice.is_empty():
		return
	var pcm := PackedByteArray()
	pcm.resize(voice.size() * 2)
	for i in voice.size():
		pcm.encode_s16(i * 2, clampi(int(voice[i] * 32767.0), -32768, 32767))
	_send({"type": "audio", "rate": MIC_RATE})
	if ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
		ws.put_packet(pcm)


## A voice at ``rate`` (mono samples, -1..1) as MIC_RATE (16 kHz) samples: low-passed
## (``mic_filter``) and then the sample under each 16 kHz moment kept, so that nothing above
## 8 kHz folds back into the speech as aliasing. ``state`` carries the filter's history and
## how many samples have come and gone from one piece of an utterance to the next ({} for a
## new one); the moments are counted in whole samples, so the pieces give exactly what the
## utterance would at once. At 16 kHz or less the samples are taken as they are.
static func downsample(mono: PackedFloat32Array, rate: int, state: Dictionary) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	var made: int = state.get("made", 0)             # samples given out so far
	if rate <= MIC_RATE:
		var gone: int = state.get("gone", 0)         # input samples before this piece
		while made * rate / MIC_RATE - gone < mono.size():
			out.append(mono[made * rate / MIC_RATE - gone])
			made += 1
		state["made"] = made
		state["gone"] = gone + mono.size()
		return out
	if not state.has("taps"):
		var filter := mic_filter(rate)
		var silence := PackedFloat32Array()
		silence.resize(filter.size() / 2)            # before the first sample: silence
		state["taps"] = filter
		state["buf"] = silence
		state["dropped"] = 0                         # samples let go of from the front
	var taps: PackedFloat32Array = state["taps"]
	var half := taps.size() / 2
	var buf: PackedFloat32Array = state["buf"]
	buf.append_array(mono)
	var dropped: int = state["dropped"]
	while true:
		var start: int = made * rate / MIC_RATE - dropped    # the filter centred on the kept sample
		if start + taps.size() > buf.size():
			break
		var acc := 0.0
		for k in taps.size():
			acc += taps[k] * buf[start + k]
		out.append(acc)
		made += 1
	var keep_from: int = made * rate / MIC_RATE - dropped    # the next filter's first sample
	if keep_from > 0:
		buf = buf.slice(keep_from)
		dropped += keep_from
	state["buf"] = buf
	state["made"] = made
	state["dropped"] = dropped
	return out


## The low-pass filter a voice at ``rate`` is taken through before it is downsampled to
## 16 kHz: a windowed sinc (Hamming window, about 53 dB down in its stop band) cutting off at
## MIC_CUTOFF and long enough to fall to its stop band within MIC_TRANSITION, so that what
## lies above 8 kHz is stopped. Its gain at 0 Hz is 1.
static func mic_filter(rate: int) -> PackedFloat32Array:
	var n := int(ceil(3.3 * rate / MIC_TRANSITION)) | 1      # Hamming: a transition of 3.3 rate / n
	var half := n / 2
	var fc := MIC_CUTOFF / rate
	var taps := PackedFloat32Array()
	taps.resize(n)
	var total := 0.0
	for k in n:
		var m := k - half
		var sinc := 2.0 * fc if m == 0 else sin(TAU * fc * m) / (PI * m)
		taps[k] = sinc * (0.54 - 0.46 * cos(TAU * k / (n - 1)))
		total += taps[k]
	for k in n:
		taps[k] /= total
	return taps


# ------------------------------------------------------------------------- VR --
## Starts VR with OpenXR (Godot must run with --xr-mode on): the headset's camera and both
## hands' controllers. Without a running headset it says so and the visit stays on the
## screen.
func _start_vr() -> void:
	var iface := XRServer.find_interface("OpenXR")
	if iface == null or not iface.is_initialized():
		_log("[color=orange]OpenXR is not running: start Godot with --xr-mode on and a headset connected[/color]")
		return
	get_viewport().use_xr = true
	var origin := XROrigin3D.new()
	add_child(origin)
	var xcam := XRCamera3D.new()
	origin.add_child(xcam)
	for hand in ["left", "right"]:
		var ctl := XRController3D.new()
		ctl.name = hand
		ctl.tracker = "%s_hand" % hand
		origin.add_child(ctl)
	cam = xcam
	xr = true
	set_meta("xr_origin", origin)
	_log("[i]VR: left stick walks, right trigger uses what you look at[/i]")


## A VR controller's stick (the hand's "primary"), or zero.
func _xr_stick(hand: String) -> Vector2:
	if not has_meta("xr_origin"):
		return Vector2.ZERO
	var ctl = (get_meta("xr_origin") as Node).get_node_or_null(hand)
	return ctl.get_vector2("primary") if ctl != null else Vector2.ZERO


## Each frame: the fires flicker; a --screenshot is saved once, after --screenshot-after
## seconds (6 by default); in VR the origin follows the body, the right trigger uses what is
## aimed at, and the owner's heading follows the headset.
func _process(_delta: float) -> void:
	builder.flicker(Time.get_ticks_msec() / 1000.0)
	if args.has("screenshot") and not has_meta("shot") and Time.get_ticks_msec() > 1000.0 * float(args.get("screenshot_after", 6.0)):
		set_meta("shot", true)
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_png(str(args["screenshot"]))
		_log("[i]saved %s[/i]" % args["screenshot"])
	if xr and has_meta("xr_origin"):
		var origin: XROrigin3D = get_meta("xr_origin")
		origin.global_position = player.global_position
		var ctl = origin.get_node_or_null("right")
		if ctl != null and ctl.is_button_pressed("trigger_click") and not has_meta("trigger_down"):
			set_meta("trigger_down", true)
			_use(_aimed())
		elif ctl != null and not ctl.is_button_pressed("trigger_click"):
			remove_meta("trigger_down")
		var fwd := -cam.global_transform.basis.z
		yaw = atan2(-fwd.z, fwd.x)
