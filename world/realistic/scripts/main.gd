# Entry point. Arguments come after "--":
#
#   godot --path world/realistic -- --server [--port 8800] [--clock real|sim] [--pace realtime|lockstep]
#   godot --path world/realistic -- --visit worldpc:8800 [--name Owner] [--vr] [--mic] [--tts]
#   godot --path world/realistic -- --local            (server and visit client in one window)
#   godot --path world/realistic -- --replay DIR [--from T --to T] [--speed X]   (scripts/replay.gd)
#
# Server options: --bind ADDR --start HH:MM --day N --date YYYY-MM-DD --speed X --seed N --no-people --weather
#   --hide-reflections --quality low|medium|high|ultra --placeholders --assets DIR --no-view
#   --sun auto|reference|solar --latitude L --longitude L (where the house is: world/locale.json
#   by default; auto: the real sun there with a date, the reference day without one)
#   --mind URL --mind-model NAME --mind-key-env VAR
#   --asr URL --scenario NAME --scenario-options JSON --admin-token TOKEN --admin-token-file PATH
#   --voices URL (the people's voices: python -m world.voices serve, on the home network; each
#   person's line is heard as sound too, from where they stand: scripts/voices.gd)
#   --library URL (the owner's library service: python -m world.library serve) --quit-after SECONDS
#   --snapshots DIR [--snapshots-rate HZ] [--snapshots-when always|session] [--snapshots-max-gb 20]
#   (scripts/snapshots.gd; the max bounds the sessions the being's token may begin)
#   --household PATH (the household file; default world/household.json, which the reference world
#   reads too: the people, and each person's model, "mind" — the one place it is configured)
#   --body NAME (the body a being lives in unless it joins with another: world/bodies/NAME.json,
#   human_adult by default; optimus_like for a humanoid robot's; docs/body.md)
#   --being PATH (how a being looks: the being file, default world/being.json, which the
#   reference world reads too; scripts/being.gd)
#   --sensors ideal|current|optimus_like (API 3: the sensors every being has unless its join or
#   its body file says)
#   --home NAME (an imported home, homes/NAME/house.json, instead of the designed house)
#   --vary [--vary-seed N] [--vary-level 0..1] [--vary-every day|start] (the house varied each
#   day: variation.json; docs/houses.md)
#   --being-token-file PATH (what the life joins with; default world/realistic/.being-token)
#   --visitors-file PATH (who joins under their own name; default world/visitors.json)
#   --allow-guests (visitors without a join token join as "guest N") --max-sessions N (32)
#   --timing N (every N ticks, print what a tick cost: the step, the observations, the wait)
#   --lockstep-patience SECONDS (30; 0: forever): how long lockstep waits for a connected being
#   that does not act while the others have; then it goes on without it until it acts again
#   --rest-render: no frames drawn while every connected being sleeps, or none is connected (its
#   card, or its processor, free for the brain)
#   --house-state PATH (the house kept across restarts: written about once a minute and when the
#   world quits, read back at start; scripts/house_state.gd) [--house-state-every SECONDS]
#   --fresh-house (start with a fresh house: the kept one is set aside, renamed, never deleted)
# Visit options: --name NAME --join-token-file PATH (the visitor's join token)
extends Node3D

const C = preload("res://scripts/consts.gd")
const World = preload("res://scripts/world.gd")
const NetServer = preload("res://scripts/net_server.gd")
const Scenarios = preload("res://scripts/scenarios.gd")
const Seasons = preload("res://scripts/seasons.gd")

var args: Dictionary = {}
var world
var net
var _quit_at = -1.0


## The arguments after "--" as a Dictionary: "--key value" and "--key=value" give the value
## as a string, a flag with no value gives true, and dashes in a key become underscores
## ("--no-people" is "no_people").
static func parse(argv: PackedStringArray) -> Dictionary:
	var out = {}
	var i = 0
	while i < argv.size():
		var a: String = argv[i]
		if a.begins_with("--"):
			var key = a.substr(2).replace("-", "_")
			var value: Variant = true
			if key.find("=") >= 0:
				value = key.split("=", true, 1)[1]
				key = key.split("=", true, 1)[0]
			elif i + 1 < argv.size() and not argv[i + 1].begins_with("--"):
				value = argv[i + 1]
				i += 1
			out[key] = value
		i += 1
	return out


## Starts what the arguments ask for: a replay, a visit client, or the world server (the
## world, its network server, a scenario if named, and with --local a visit client in the
## same window, in a viewport with its own 3D world). Prints "ready" once the server
## listens; a server that cannot listen quits with status 2.
func _ready() -> void:
	args = parse(OS.get_cmdline_user_args())
	if args.has("quit_after"):
		_quit_at = float(args["quit_after"])
	if args.has("replay"):          # a research session watched again (scripts/replay.gd)
		add_child(load("res://scripts/replay.gd").new().start(args))
		return
	if args.has("visit"):
		var Visit = load("res://scripts/visit.gd")
		var v = Visit.new()
		add_child(v)
		v.start(str(args["visit"]), args)
		return
	var opts = {
		"clock": str(args.get("clock", "real")),
		"start": str(args.get("start", "07:00")),
		"day": int(args.get("day", 1)),
		"date": str(args.get("date", "")),          # a simulated clock's first date (YYYY-MM-DD)
		"speed": float(args.get("speed", 1.0)),
		"seed": int(args.get("seed", 0)),
		"people": not args.has("no_people"),
		"weather": args.has("weather"),
		"reveal_reflections": not args.has("hide_reflections"),
		"quality": str(args.get("quality", "high")),
		"placeholders": args.has("placeholders"),
		"no_view": args.has("no_view"),
		"sun": str(args.get("sun", "auto")),
		"latitude": float(args.get("latitude", Seasons.locale()["latitude"])),       # world/locale.json
		"longitude": float(args.get("longitude", Seasons.locale()["longitude"])),
		"mind": str(args.get("mind", "template")),
		"mind_model": str(args.get("mind_model", "local")),
		"mind_key_env": str(args.get("mind_key_env", "")),
		"lockstep": str(args.get("pace", "realtime")) == "lockstep" or args.has("lockstep"),
		"smooth": args.has("local"),
		"library": str(args.get("library", "")),
		"household": str(args.get("household", "")),
		"body": str(args.get("body", "")),
		"being": str(args.get("being", "")),          # how a being looks (scripts/being.gd)
		"sensors": str(args.get("sensors", "")),      # API 3: every being's sensors (scripts/sensors.gd)
		"home": str(args.get("home", "")) if args.has("home") else "",
		"vary": args.has("vary"),
		"vary_seed": int(args.get("vary_seed", args.get("seed", 0))),
		"vary_level": float(args.get("vary_level", 0.5)),
		"vary_every": str(args.get("vary_every", "day")),
		"house_state": str(args.get("house_state", "")) if args.get("house_state", true) is String else "",
		"fresh_house": args.has("fresh_house"),
		"house_state_every": float(args.get("house_state_every", 60.0)),
	}
	if args.has("assets"):
		opts["assets_dir"] = str(args["assets"])
	world = World.new()
	add_child(world)
	world.lockstep = opts["lockstep"]
	world.setup(opts)
	if args.has("voices"):          # the people's voices (scripts/voices.gd)
		world.use_voices(str(args["voices"]))
	if args.has("snapshots"): world.add_child(load("res://scripts/snapshots.gd").new().setup(world, args))  # --snapshots DIR
	net = NetServer.new()
	net.name = "Net"
	add_child(net)
	var ok: bool = net.start(world, {"port": int(args.get("port", C.DEFAULT_PORT)), "bind": str(args.get("bind", "*")),
		"pace": "lockstep" if opts["lockstep"] else "realtime", "speed": opts["speed"],
		"admin_token": str(args.get("admin_token", "")), "admin_token_file": str(args.get("admin_token_file", "")),
		"asr": str(args.get("asr", "")),
		# who may join as whom (net_join.gd, docs/research/visiting.md)
		"being_token_file": str(args.get("being_token_file", "")), "visitors_file": str(args.get("visitors_file", "")),
		"allow_guests": args.has("allow_guests"), "max_sessions": int(args.get("max_sessions", 32)),
		# the being's tablet: rings at most so many an hour, and the listed visitors too (video_call.gd)
		"rings_per_hour": int(args.get("rings_per_hour", 4)), "call_visitors": args.has("call_visitors"),
		"timing": int(args.get("timing", 0)), "lockstep_patience": float(args.get("lockstep_patience", 30.0)),
		"rest_render": args.has("rest_render"), "own_view": args.has("local") or args.has("spectate")})
	if not ok:
		get_tree().quit(2)
		return
	if args.has("scenario"):
		var options = {}
		if args.has("scenario_options"):
			var parsed = JSON.parse_string(str(args["scenario_options"]))
			if typeof(parsed) == TYPE_DICTIONARY:
				options = parsed
		var r = Scenarios.start(world, str(args["scenario"]), options)
		if r is Dictionary:
			print("scenario: ", JSON.stringify(r))
		else:
			net.runner = r
			print("scenario %s started" % args["scenario"])
	if args.has("local"):
		# The owner's view in its own 3D world (the client builds its own copy of the house
		# and mirrors the server, exactly as it would from another PC).
		var container = SubViewportContainer.new()
		container.stretch = true
		container.set_anchors_preset(Control.PRESET_FULL_RECT)
		var sv = SubViewport.new()
		sv.own_world_3d = true
		sv.audio_listener_enable_3d = true
		container.add_child(sv)
		add_child(container)
		var Visit = load("res://scripts/visit.gd")
		var v = Visit.new()
		sv.add_child(v)
		v.start("127.0.0.1:%d" % int(args.get("port", C.DEFAULT_PORT)), args)
		get_viewport().disable_3d = true
	elif DisplayServer.get_name() != "headless":
		# A server with a window draws nothing of its own (the beings' eyes render in their
		# own viewports) unless --spectate asks to see the house.
		get_viewport().disable_3d = not args.has("spectate")
	print("ready")


func _process(_delta: float) -> void:
	if _quit_at > 0.0 and Time.get_ticks_msec() / 1000.0 > _quit_at:
		get_tree().quit(0)
