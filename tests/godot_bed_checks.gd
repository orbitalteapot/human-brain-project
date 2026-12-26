# Where a lying or fallen figure is drawn (tests/test_realistic_bed.py):
#   godot --headless --path world/realistic --script <this file> -- bounds
#   godot --path world/realistic --rendering-driver opengl3 --script <this file> -- render OUT.png
# Prints one line, "CHECKS <json>", and quits. "bounds" lays Marit in the bedroom's bed and Nora
# on the sofa bed, and drops Tobias where he stands, in a world in this process (headless,
# placeholders, no eyes), and says where each figure's meshes are, in plan metres, beside
# their bed's boxes and their room's walls. "render" draws Marit asleep in her bed on a summer
# afternoon from the bedroom door, and saves the frame. "eyes" lays Marit in the bed and Kit (a
# being) on the sofa bed, awake, puts a second being beside the bed looking at Marit, and says
# where each lying body's eyes are (eye_point) beside its drawn head, and the face box the one
# beside the bed sees. "eye_camera OUT.png" (rendered) lays Kit on the sofa bed with eyes, aims
# them as a view is drawn, says where the camera is beside its drawn head, and saves its view.
extends SceneTree

const C = preload("res://scripts/consts.gd")
const WorldScript = preload("res://scripts/world.gd")


func _initialize() -> void:
	create_timer(240.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


func _main() -> void:
	await process_frame
	var argv := OS.get_cmdline_user_args()
	var out := {}
	match argv[0] if argv.size() > 0 else "":
		"bounds":
			out = await _bounds()
		"render":
			out = await _render(argv[1])
		"eyes":
			out = await _eyes()
		"eye_camera":
			out = await _eye_camera(argv[1])
		_:
			out = {"error": "unknown case"}
	print("CHECKS " + JSON.stringify(out))
	for child in root.get_children():
		child.free()
	quit()


func _world(rendered: bool):
	var opts := {"clock": "sim", "start": "15:00", "day": 1, "date": "2027-07-15", "speed": 1.0, "seed": 0,
		"people": true, "weather": false, "reveal_reflections": true, "quality": "medium" if rendered else "low",
		"placeholders": true, "no_view": not rendered, "sun": "auto", "mind": "template", "mind_model": "local",
		"mind_key_env": "", "lockstep": true, "smooth": false, "library": "", "household": "", "body": "",
		"being": "", "sensors": "", "home": "", "vary": false, "vary_seed": 0, "vary_level": 0.5, "vary_every": "day"}
	var world = WorldScript.new()
	root.add_child(world)
	world.lockstep = true
	world.setup(opts)
	world.driven = true
	for p in world.people.values():               # the household where the case puts them, still
		p.do([])
		world._set_body_present(p.agent, true)
	for _i in 3:
		await physics_frame
	return world


func _figure(world, who: String) -> Dictionary:
	# Where a figure's meshes are, in plan metres: its box (x, y, and height z), its middle,
	# and where the body itself is.
	var a = world.agent(who)
	var box := AABB()
	var first := true
	for m in a.body.visual.find_children("*", "MeshInstance3D", true, false):
		var b: AABB = m.global_transform * m.get_aabb()
		box = b if first else box.merge(b)
		first = false
	var lo := C.g2p(Vector3(box.position.x, box.position.y, box.end.z))
	var hi := C.g2p(Vector3(box.end.x, box.end.y, box.position.z))
	return {"min": [lo.x, lo.y, lo.z], "max": [hi.x, hi.y, hi.z], "middle": [(lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5],
		"at": [a.x, a.y], "posture": a.posture, "asleep": a.asleep, "height": a.height}


func _room(world, name_: String) -> Array:
	for z in world.layout.zones:
		if str(z["name"]) == name_:
			return z["rect"]
	return []


func _bounds() -> Dictionary:
	var world = await _world(false)
	world.lay_in_bed("Marit", true, "bed")
	world.lay_in_bed("Nora", true, "sofa")
	var tobias = world.agent("Tobias")
	world.place_agent("Tobias", 2.5, 1.5, 0.0)
	tobias.posture = "fallen"
	world._sync_body(tobias, true)
	for _i in 3:
		world.step()
		await process_frame
	return {"marit": _figure(world, "Marit"), "nora": _figure(world, "Nora"), "tobias": _figure(world, "Tobias"),
		"bed": world.furniture["bed"]["boxes"], "bed_spot": world.furniture["bed"]["bed"],
		"sofa": world.furniture["sofa"]["boxes"], "sofa_spot": world.furniture["sofa"]["bed"],
		"bedroom": _room(world, "bedroom"), "living": _room(world, "living room")}


func _render(path: String) -> Dictionary:
	DisplayServer.window_set_size(Vector2i(1280, 720))
	var world = await _world(true)
	world.lay_in_bed("Marit", true, "bed")
	for p in world.people.values():               # the rest of the house out of the picture
		if p.agent.name != "Marit":
			world._set_body_present(p.agent, false)
	world.set_light("bedroom_light", true)
	world.step(10)
	var cam := Camera3D.new()
	cam.fov = 70.0
	root.add_child(cam)
	cam.look_at_from_position(C.p2g(4.6, 5.0, 1.75), C.p2g(1.0, 7.0, 0.4))
	cam.current = true
	for _i in 30:
		await process_frame
	root.get_viewport().get_texture().get_image().save_png(path)
	return {"saved": path, "marit": _figure(world, "Marit"), "bed": world.furniture["bed"]["boxes"]}


func _plan(v: Vector3) -> Array:
	var p := C.g2p(v)
	return [p.x, p.y, p.z]


func _eyes() -> Dictionary:
	var world = await _world(false)
	world.join("Kit", "being", 0)
	world.join("Ada", "being", 0)
	world.lay_in_bed("Marit", false, "bed")
	world.lay_in_bed("Kit", false, "sofa")
	var marit = world.agent("Marit")
	var ada = world.agent("Ada")
	world.place_agent("Ada", 1.6, 5.2, 0.0)
	for _i in 3:
		world.step()
		await process_frame
	var head: Vector3 = marit.eye_point()
	ada.heading = atan2(head.y - ada.y, head.x - ada.x)
	ada.gaze_pitch = -0.45
	var face = []
	for item in world.perceive(ada, C.FIELD_OF_VIEW, -1.0, true, true):
		if str(item.get("name", "")) == "Marit" or str(item.get("id", "")) == marit.id:
			face = item.get("face", [])
	var kit = world.agent("Kit")
	return {"marit_eyes": [head.x, head.y, head.z], "marit_head": _plan(marit.body.j["head"].global_position),
		"kit_eyes": [kit.eye_point().x, kit.eye_point().y, kit.eye_point().z],
		"kit_head": _plan(kit.body.j["head"].global_position), "kit_heading": kit.heading, "kit_eye_yaw": kit.eye_yaw(),
		"ada": [ada.x, ada.y, ada.eye_z()], "face": face, "marit_at": [marit.x, marit.y]}


func _eye_camera(path: String) -> Dictionary:
	DisplayServer.window_set_size(Vector2i(640, 480))
	var world = await _world(true)
	world.join("Kit", "being", 256)
	world.lay_in_bed("Kit", false, "sofa")
	world.set_light("living_light", true)
	world.step(5)
	var kit = world.agent("Kit")
	world.prepare_view(kit)
	for _i in 4:
		await process_frame
	var view: PackedByteArray = kit.eyes.capture()
	if view.size() == 256 * 256 * 3:
		Image.create_from_data(256, 256, false, Image.FORMAT_RGB8, view).save_png(path)
	var forward: Vector3 = -kit.eyes.cam.global_transform.basis.z
	var flat := C.g2p(forward)
	return {"camera": _plan(kit.eyes.cam.global_position), "head": _plan(kit.body.j["head"].global_position),
		"looks": [flat.x, flat.y], "heading": kit.heading, "at": [kit.x, kit.y], "saved": path if view.size() > 0 else ""}
