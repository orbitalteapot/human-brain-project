# Checks of the realistic world's fixes, one mode a run (tests/test_realistic_fixes.py):
#   godot --headless --path world/realistic --script <this file> -- MODE [ARGS...]
# A world in this process (headless, placeholders, no eyes) where the mode needs one. Prints
# one line, "CHECKS <json>", with what the mode measured.
#
#   keys HOUSEHOLD BASE   people whose cards name models at BASE are spoken to; the stand-in
#                         endpoint (the test's) records the key each request carried
#   rename                a being without a name joins and is given one: its figure's name
extends SceneTree

const WorldScript = preload("res://scripts/world.gd")


func _initialize() -> void:
	create_timer(240.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


## A world in this process, as main.gd makes one, with ``changes`` over its options.
func _world(changes: Dictionary):
	var opts := {"clock": "sim", "start": "12:00", "day": 1, "speed": 1.0, "seed": 0, "people": true,
		"weather": false, "reveal_reflections": true, "quality": "low", "placeholders": true, "no_view": true,
		"sun": "reference", "latitude": 59.9, "longitude": 10.7, "mind": "template", "mind_model": "local",
		"mind_key_env": "", "lockstep": true, "smooth": false, "library": "", "household": "", "body": "",
		"being": "", "sensors": "", "home": "", "vary": false, "vary_seed": 0, "vary_level": 0.5,
		"vary_every": "day"}
	opts.merge(changes, true)
	var world = WorldScript.new()
	root.add_child(world)
	world.lockstep = true
	world.setup(opts)
	world.driven = true
	for _i in 3:                                   # the physics space takes in the house
		await physics_frame
	return world


func _main() -> void:
	await process_frame
	var argv := OS.get_cmdline_user_args()
	var out := {}
	match argv[0]:
		"keys":
			out = await _keys(argv[1], argv[2])
		"rename":
			out = await _rename()
		_:
			out = {"error": "no mode %s" % argv[0]}
	print("CHECKS " + JSON.stringify(out))
	quit(0)


## Marit and Tobias are spoken to by name, each in turn, until their model has been asked
## (their reply queued): the test's endpoint saw each request and the key it carried.
func _keys(household: String, base: String) -> Dictionary:
	var world = await _world({"household": household, "start": "17:30", "mind_key_env": "HBP_FIX_KEY_GLOBAL"})
	var waited := 0
	while not bool(world.mind.reachable.get(base, false)) and waited < 600:
		await process_frame                        # the endpoint probed (GET /models)
		waited += 1
	world.join("Ada", "being", 0)
	world.place_agent("Ada", 9.0, 4.4, 0.0)
	var replied := {}
	for who in ["Marit", "Tobias"]:
		var person = world.agent(who)
		if person == null or not person.present:
			replied[who] = "not in the house"
			continue
		world.place_agent(who, 9.6, 4.5, PI)
		world.say("Ada", "%s, how was your day?" % who)
		for _i in 300:                             # their model asked, its answer queued
			world.step()
			await process_frame
			if not world.mind._ready_replies.get(person.id, []).is_empty():
				replied[who] = "replied"
				break
		world.place_agent(who, 2.0, 2.0, 0.0)      # out of the way of the next
	return {"reachable": world.mind.reachable, "replied": replied}


## A being joins with no name yet ("Nova", a handle) and its owner names it "Ada": what the
## world and its figure call it before and after.
func _rename() -> Dictionary:
	var world = await _world({"people": false})
	world.join("Nova", "being", 0, true)
	var body = world.agent("Nova").body
	var before: String = body.display_name
	var refused: String = world.rename("Nova", "Ada")
	return {"before": before, "refused": refused, "name": world.agent("Ada").name if world.agent("Ada") != null else null,
		"figure": body.display_name}
