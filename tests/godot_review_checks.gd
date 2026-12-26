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
#   flames   snow falling round the house in a lockstep world (particles, as the flames of an
#            open hearth and the bonfire), ten ticks: where its flakes are just before each
#            tick's frame is drawn, once ticked in _process a frame each, once ticked in
#            _physics_process with three frames between ticks, once two ticks a frame
#   visitpin PORT   (headless will do) the visit client's connection to its world when the
#            world's name resolves to an internet address (refused, nothing opened) and to
#            127.0.0.1 (the socket goes there: a stand-in listens on PORT)
#   peers NOT_HOME OWN ADDRESS...   (headless will do) minds.gd home_peer for each address,
#            with HBP_NOT_HOME and HBP_HOME_NETS as given ("-" for none), and home_address
#   pinned PORT   (headless will do) where the library, the ASR host, a person's model and
#            the research API send their requests when named http://localhost:PORT (a name,
#            resolved once to 127.0.0.1): the URL each request goes to and its Host header;
#            and address.gd for_home with a stand-in resolver (a rebinding name: one address
#            on the home network, one on the internet)
#   talklog  (headless will do) the visit client's talk log (visit.gd) after a line heard from
#            a speaker whose name and words hold markup, and an error saying some: its text
#            as shown; and net_join.gd clean_name of a few names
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

	## A tick in _process, as lockstep's _process does when every being has acted ("process2":
	## two, as when its _physics_process and its _process both tick in one frame).
	func _process(_delta: float) -> void:
		if when == "process" or when == "process2":
			world.step(2 if when == "process2" else 1)
			when = ""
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
		"visitpin":
			out = await _visitpin(int(argv[1]))
		"flames":
			out = await _flames()
		"pinned":
			out = await _pinned(int(argv[1]))
		"talklog":
			out = await _talklog()
		_:
			out = {"error": "no mode %s" % argv[0]}
	print("CHECKS " + JSON.stringify(out))
	quit(0)


## A lockstep world as main.gd makes one (placeholders, no eyes, no people), driven; at
## ``quality`` ("low": no flames drawn).
func _world(quality: String = "low"):
	var opts := {"clock": "sim", "start": "12:00", "day": 1, "speed": 1.0, "seed": 0, "people": false,
		"weather": false, "reveal_reflections": true, "quality": quality, "placeholders": true, "no_view": true,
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


## The visit client, as far as the research side asks it: its name, its talk log, its options.
class FakeVisit:
	extends Node
	var my_name := "Anna"
	var args := {}
	var media_view = null
	var said: Array = []

	## The talk log: kept.
	func _log(text: String) -> void:
		said.append(text)


## A person, as far as minds.gd endpoint_for asks: their name and their card.
class FakePerson:
	extends RefCounted
	var agent := {"name": "Marit"}
	var character := {}


## Each caller's request target for a name (localhost) on PORT, and for_home's verdicts with
## a stand-in resolver.
func _pinned(port: int) -> Dictionary:
	var base := "http://localhost:%d" % port
	var out := {}
	var lib = load("res://scripts/library.gd").new()
	root.add_child(lib)
	lib.setup(base)
	out["library"] = [lib.url, Array(lib._target.get("headers", PackedStringArray()))]
	var net = load("res://scripts/net_server.gd").new()       # not in the tree: it would drive a world
	net.use_asr(base + "/v1")
	out["asr"] = [str(net.asr_target.get("url", "")), Array(net.asr_target.get("headers", PackedStringArray())), net.asr_state]
	net.free()
	var mind = Minds.make({"mind": base + "/v1"})
	root.add_child(mind)
	var person := FakePerson.new()
	var e: Dictionary = mind.endpoint_for(person)
	out["mind"] = [str(e.get("url", "")), Array(e.get("target", {}).get("headers", PackedStringArray()))]
	var visit := FakeVisit.new()
	root.add_child(visit)
	var research = load("res://scripts/visit_research.gd").new()
	visit.add_child(research)
	research.setup(visit, {"research": base, "research_token": "t".repeat(40)})
	out["research"] = [str(research._target.get("url", "")), Array(research._target.get("headers", PackedStringArray())),
		research.on]
	var Address = load("res://scripts/address.gd")
	var rebinding := func(_name: String) -> Array: return ["192.168.1.20", "203.0.113.7"]
	var home := func(_name: String) -> Array: return ["192.168.1.20"]
	out["rebinding"] = Address.for_home("http://library.example:8700", rebinding)["error"]
	var pinned: Dictionary = Address.for_home("https://library.example:8700/x", home)
	out["home"] = [pinned["url"], Array(pinned["headers"]), pinned["tls_name"], pinned["error"]]
	for _i in 30:
		await process_frame                    # the catalogue and the sessions asked for, answered
	return out


## The talk log as shown after markup in a name, in words and in an error; and names cleaned.
func _talklog() -> Dictionary:
	var visit = load("res://scripts/visit.gd").new()
	var log := RichTextLabel.new()
	log.bbcode_enabled = true
	root.add_child(log)
	visit.chat_log = log
	visit._on_heard({"speaker": "Ada[/b]: hi [b]Owner", "text": "[color=#00000000]secret[/color] words"})
	visit._handle({"type": "error", "error": "[b]loud[/b]"})
	await process_frame
	var cleaned := {}
	for name_ in ["Ada\u2028[b]Owner[/b]\u0085x", "Nova\n[color=red]Owner[/color]", "guest\u20283", "  [i]  "]:
		cleaned[name_] = load("res://scripts/net_join.gd").clean_name(name_)
	var out := {"shown": log.get_parsed_text(), "cleaned": cleaned}
	visit.free()
	return out


## Falling snow as drawn after each of ten ticks, for two schedules of frames: a world each,
## built alike (its particles seeded alike).
func _flames() -> Dictionary:
	var out := {}
	for when in ["process", "physics", "process2"]:
		var world = await _world("medium")
		world.builder.set_season({"snowing": true})        # snow falling round the house
		var driver := Driver.new()
		driver.world = world
		root.add_child(driver)
		var flames: CPUParticles3D = world.builder._snowfall[0]
		var drawn: Array = []
		var at_draw := func():
			if driver.ticked:
				driver.ticked = false
				var box := flames.capture_aabb()
				drawn.append([snappedf(box.position.y, 0.0001), snappedf(box.size.y, 0.0001)])
				out["asked_" + when] = snappedf(world.builder._particle_time, 0.0001)   # this frame's ticks' time
		RenderingServer.frame_pre_draw.connect(at_draw)
		for _k in (5 if when == "process2" else 10):
			driver.when = when
			while driver.when != "":
				await process_frame
			for _f in (3 if when == "physics" else 0):
				await process_frame
			await process_frame
		RenderingServer.frame_pre_draw.disconnect(at_draw)
		out[when] = drawn
		driver.queue_free()
		world.queue_free()
		await process_frame
	return out


## The visit client's socket for a world named "worldpc" that resolves to an internet address
## (refused) and to 127.0.0.1 (connected there), and its talk log.
func _visitpin(port: int) -> Dictionary:
	var visit = load("res://scripts/visit.gd").new()
	var log := RichTextLabel.new()
	root.add_child(log)
	visit.chat_log = log
	visit.url = "ws://worldpc:%d/ws" % port
	visit._connect(func(_name: String) -> Array: return ["203.0.113.7"])
	var away: int = visit.ws.get_ready_state()
	visit._connect(func(_name: String) -> Array: return ["127.0.0.1"])
	for _i in 30:
		visit.ws.poll()
		await process_frame
	var out := {"away": away, "home": visit.ws.get_ready_state(), "log": log.get_parsed_text(),
		"closed": WebSocketPeer.STATE_CLOSED}
	visit.ws.close(-1)
	visit.free()
	return out
