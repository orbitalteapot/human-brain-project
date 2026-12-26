# Checks of what a lockstep world draws for a tick (tests/test_review_godot.py):
#   xvfb-run godot --path world/realistic --rendering-driver opengl3 --script <this file> -- MODE
# A world in this process (placeholders, no eyes, no people), stepped as the network server
# steps it: by a node after the world in the tree, in its _process or its _physics_process.
# Just before the frame is drawn (RenderingServer.frame_pre_draw: what a being's eyes would
# show of that tick) it measures what the tick should have changed. Prints one line,
# "CHECKS <json>".
#
#   drawn    Ada holds the cup, turns her gaze and walks a tick: where the cup is drawn (and
#            where her hand is), how her neck is turned (and how her gaze says it should
#            be), and how far she walked; once for a tick in _process, once in
#            _physics_process
#   peers NOT_HOME OWN ADDRESS...   (headless will do) minds.gd home_peer for each address,
#            with HBP_NOT_HOME and HBP_HOME_NETS as given ("-" for none), and home_address
extends SceneTree

const WorldScript = preload("res://scripts/world.gd")
const C = preload("res://scripts/consts.gd")
const Minds = preload("res://scripts/minds.gd")


## The network server's place in the tree: after the world, stepping it when told to, in
## the callback it is told to.
class Driver:
	extends Node
	var world
	var when := ""                     # "process" | "physics": step once, there
	var ticked := false

	## A tick in _process, as lockstep's _process does when every being has acted.
	func _process(_delta: float) -> void:
		if when == "process":
			when = ""
			world.step()
			ticked = true

	## A tick in _physics_process, as lockstep's _physics_process does.
	func _physics_process(_delta: float) -> void:
		if when == "physics":
			when = ""
			world.step()
			ticked = true


func _initialize() -> void:
	create_timer(240.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


func _main() -> void:
	await process_frame
	var argv := OS.get_cmdline_user_args()
	var out := {}
	match argv[0]:
		"drawn":
			out = await _drawn()
		"peers":
			out = _peers(argv.slice(1))
		_:
			out = {"error": "no mode %s" % argv[0]}
	print("CHECKS " + JSON.stringify(out))
	quit(0)


## A lockstep world as main.gd makes one (placeholders, no eyes, no people), driven.
func _world():
	var opts := {"clock": "sim", "start": "12:00", "day": 1, "speed": 1.0, "seed": 0, "people": false,
		"weather": false, "reveal_reflections": true, "quality": "low", "placeholders": true, "no_view": true,
		"sun": "reference", "latitude": 59.9, "longitude": 10.7, "mind": "template", "mind_model": "local",
		"mind_key_env": "", "lockstep": true, "smooth": false, "library": "", "household": "", "body": "",
		"being": "", "sensors": "", "home": "", "vary": false, "vary_seed": 0, "vary_level": 0.5,
		"vary_every": "day"}
	var world = WorldScript.new()
	root.add_child(world)
	world.lockstep = true
	world.setup(opts)
	world.driven = true
	for _i in 3:                                   # the physics space takes in the house
		await physics_frame
	return world


## Ada takes the cup at the counter and stands in the open room; then, for each callback, a
## tick of walking with her gaze turned, measured as it is about to be drawn.
func _drawn() -> Dictionary:
	var world = await _world()
	world.join("Ada", "being", 0)
	world.place_agent("Ada", 8.5, 6.8, 1.5708)
	for _i in 10:
		if world.agent("Ada").holding == "cup":
			break
		world.set_action("Ada", {"verb": "grab", "target": "cup"})
		world.step()
	var ada = world.agent("Ada")
	var out := {"holding": ada.holding}
	var driver := Driver.new()
	driver.world = world
	root.add_child(driver)
	var at_draw := {}
	RenderingServer.frame_pre_draw.connect(func():
		if driver.ticked and at_draw.is_empty():
			var hand: Vector3 = ada.hand()
			var cup: Vector3 = (world.things["cup"].node as Node3D).global_position
			at_draw["cup_from_hand"] = cup.distance_to(C.p2g(hand.x, hand.y, hand.z - 0.03))
			at_draw["neck"] = (ada.body.j["neck"] as Node3D).rotation.y
			at_draw["neck_wanted"] = clampf(ada.gaze_yaw, -1.2, 1.2) * 0.3)
	var look := 0.5
	for when in ["process", "physics"]:
		world.place_agent("Ada", 3.0, 6.6, 0.0)
		for _i in 4:
			await process_frame                      # her figure and the cup where she stands now
		var before: Vector2 = ada.pos2()
		at_draw.clear()
		driver.ticked = false
		world.set_action("Ada", {"forward": 1.0, "look": [look, 0.0]})
		driver.when = when
		while at_draw.is_empty():
			await process_frame
		at_draw["walked"] = before.distance_to(ada.pos2())
		out[when] = at_draw.duplicate()
		look = -look
	return out


## minds.gd's verdicts on peers: {"peer": {address: home_peer}, "home": {address:
## home_address}}, with the ranges given (or "unreadable" when they cannot be read).
func _peers(args: PackedStringArray) -> Dictionary:
	var not_home = Minds.ranges_of("" if args[0] == "-" else args[0])
	var own = Minds.ranges_of("" if args[1] == "-" else args[1])
	if not_home == null or own == null:
		return {"unreadable": true}
	var peer := {}
	var home := {}
	for address in args.slice(2):
		peer[address] = Minds.home_peer(address, not_home, own)
		home[address] = Minds.home_address(address)
	return {"peer": peer, "home": home}
