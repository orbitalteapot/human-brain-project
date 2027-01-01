# How the being looks in the realistic world (tests/test_being_look.py):
#   godot --headless --path world/realistic --script <this file> -- [BEING_FILE]
# A world in this process (headless, placeholders, no eyes) reads the being file (default
# world/being.json); a being joins and the look-alike scenario starts; a robot joins; the
# being moves into the robot body and back. Prints one line, "CHECKS <json>": the look read,
# each figure's colours as drawn, what the being sees of itself in the mirror and of the
# look-alike, and the looks in the owner's view and the recorded snapshots. Then how the
# people are drawn (tests/looks.json's names: scripts/being.gd drawn, its hashes, and the
# figures of the household and of a few visitors who join).
extends SceneTree

const WorldScript = preload("res://scripts/world.gd")
const Being = preload("res://scripts/being.gd")
const Scenarios = preload("res://scripts/scenarios.gd")


func _initialize() -> void:
	create_timer(240.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


func _rgb(c: Color) -> Array:
	return [c.r, c.g, c.b]


func _figure(body) -> Dictionary:
	# The colours the figure was given and the ones its head is drawn in (the head, the hair,
	# an iris), its shirt and trousers.
	var drawn := []
	for m in body._head_meshes:
		drawn.append(_rgb((m.material_override as StandardMaterial3D).albedo_color))
	return {"skin": _rgb(body.skin), "hair": _rgb(body.hair), "eyes": _rgb(body.iris), "shirt": _rgb(body.shirt),
		"trousers": _rgb(body.trousers), "limbs": _rgb(body.limbs), "look": body.look,
		"drawn": {"head": drawn[1], "hair": drawn[2], "iris": drawn[4]}}


func _seen_people(world, who: String) -> Array:
	var out := []
	for s in world.observe(who)["seen"]:
		if s["kind"] == "person":
			out.append({"id": s["id"], "name": s["name"], "reflection": s["reflection"],
				"look": s["state"].get("look", null), "color": s["color"]})
	return out


func _looks(world) -> Dictionary:
	# The look of everyone, by name, in the owner's view and in a recorded snapshot.
	var view := {}
	for entry in world.snapshot()["agents"]:
		view[entry["name"]] = entry.get("look", null)
	var recorder = load("res://scripts/snapshots.gd").new()
	recorder.world = world
	var recorded := {}
	var bodies: Dictionary = recorder.state()["bodies"]
	for id in bodies:
		recorded[bodies[id]["name"]] = bodies[id].get("look", null)
	recorder.free()
	return {"view": view, "recorded": recorded}


func _main() -> void:
	await process_frame
	var argv := OS.get_cmdline_user_args()
	var being_file := argv[0] if argv.size() > 0 else ""
	var world = WorldScript.new()
	root.add_child(world)
	world.lockstep = true
	world.setup({"clock": "sim", "start": "12:00", "day": 1, "speed": 1.0, "seed": 0, "people": true,
		"weather": false, "reveal_reflections": true, "quality": "low", "placeholders": true, "no_view": true,
		"sun": "reference", "latitude": 59.9, "longitude": 10.7, "mind": "template", "mind_model": "local",
		"mind_key_env": "", "lockstep": true, "smooth": false, "library": "", "household": "", "body": "",
		"being": being_file, "sensors": "", "home": "", "vary": false, "vary_seed": 0, "vary_level": 0.5,
		"vary_every": "day"})
	world.driven = true
	for _i in 3:                                   # the physics space takes in the house
		await physics_frame
	var out := {"look": Being.look()}
	world.join("Ada", "being", 0)
	out["Ada"] = _figure(world.agent("Ada").body)
	out["Marit"] = _figure(world.agent("Marit").body)
	var r = Scenarios.start(world, "lookalike", {"being": "Ada", "minutes": 0.2, "marked": "none"})
	if r is Dictionary:
		out["error"] = r
	else:
		out["truth"] = r.result["truth"]
	for _i in 3:
		world.step()
	out["Lumen"] = _figure(world.agent("Lumen").body)
	out["Lumen_look"] = world.agent("Lumen").look
	out["seen"] = _seen_people(world, "Ada")
	out["looks"] = _looks(world)
	world.join("Robo", "being", 0, false, "optimus_like")
	out["Robo"] = _figure(world.agent("Robo").body)
	out["robot_looks"] = _looks(world)
	world.join("Ada", "being", 0, false, "optimus_like")       # into the robot body
	out["Ada_robot"] = _figure(world.agent("Ada").body)
	out["seen_robot"] = _seen_people(world, "Ada")
	world.join("Ada", "being", 0, false, "human_adult")        # and back
	out["Ada_back"] = _figure(world.agent("Ada").body)
	# How the people are drawn: tests/looks.json's names, the household and visitors.
	var vectors = JSON.parse_string(FileAccess.get_file_as_string(
		ProjectSettings.globalize_path("res://").path_join("../../tests/looks.json").simplify_path()))
	var names: Array = vectors["household"].keys() + vectors["visitors"].keys()
	out["palette"] = Being.palette()
	out["hash"] = {}
	out["mixed"] = {}
	out["drawn"] = {}
	for n in names:
		out["hash"][n] = n.hash()
		out["mixed"][n] = Being.mixed_hash(n)
		out["drawn"][n] = Being.drawn(n)
	out["figures"] = {}
	for n in vectors["household"]:
		out["figures"][n] = _figure(world.agent(n).body)
	for n in ["Lena", "Bjørn", "Astrid"]:
		world.join(n, "visitor", 0)
		out["figures"][n] = _figure(world.agent(n).body)
	print("CHECKS " + JSON.stringify(out))
	quit(0)
