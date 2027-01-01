# Checks of the realistic world's fixes, one mode a run (tests/test_realistic_fixes.py):
#   godot --headless --path world/realistic --script <this file> -- MODE [ARGS...]
# A world in this process (headless, placeholders, no eyes) where the mode needs one. Prints
# one line, "CHECKS <json>", with what the mode measured.
#
#   keys HOUSEHOLD BASE   people whose cards name models at BASE are spoken to; the stand-in
#                         endpoint (the test's) records the key each request carried
#   rename                a being without a name joins and is given one: its figure's name
#   roof [HOME]           the roof's pieces (and the snow on it) as built: where each is, how it
#                         is turned, its size and the plan box it fills; the designed house
#                         without HOME, an imported home's folder with it
#   mask                  the reflection cameras' layer mask (eyes.gd, both its functions), and
#                         the layer a viewer's mirror surface is drawn on
#   mic                   tones through the visit client's downsampling of the owner's voice to
#                         16 kHz (visit.gd downsample): how much of each comes out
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
		"roof":
			out = await _roof(argv[1] if argv.size() > 1 else "")
		"mask":
			out = await _mask()
		"mic":
			out = _mic()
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


## Every piece of the roof the builder made (named roof_*): its position and rotation, a
## box's size, whether it is shown, and the plan box [x0, y0, z0, x1, y1, z1] it fills.
func _roof(home: String) -> Dictionary:
	var world = await _world({"people": false, "home": home})
	var pieces := []
	for n in world.builder.root.get_children():
		var nm := str(n.name).rstrip("0123456789").rstrip("_")           # roof_slope_1: a roof_slope
		if not (n is MeshInstance3D) or not nm.begins_with("roof"):
			continue
		var g: AABB = n.global_transform * n.mesh.get_aabb()
		var lo := Vector3(g.position.x, -g.end.z, g.position.y)
		var hi := Vector3(g.end.x, -g.position.z, g.end.y)
		var p: Vector3 = n.position
		var corners := []
		if n.mesh is BoxMesh:                      # the box's eight corners, in plan
			var half: Vector3 = n.mesh.size * 0.5
			for c in 8:
				var local := Vector3(half.x * (1 if c & 1 else -1), half.y * (1 if c & 2 else -1), half.z * (1 if c & 4 else -1))
				var w: Vector3 = n.global_transform * local
				corners.append([w.x, -w.z, w.y])
		pieces.append({"name": nm, "at": [p.x, -p.z, p.y], "corners": corners,
			"rotation": [n.rotation.x, n.rotation.y, n.rotation.z],
			"size": [n.mesh.size.x, n.mesh.size.y, n.mesh.size.z] if n.mesh is BoxMesh else null,
			"visible": n.visible, "box": [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z]})
	return {"pieces": pieces, "wall_height": world.layout.wall_height, "wall_thickness": world.layout.wall_thickness}


## The reflection cameras' mask as eyes.gd gives it (its outer function and MirrorView's),
## and as the layers in consts.gd make it; and the layers of the mirror surfaces a MirrorView
## draws for view slots 0 and 3.
func _mask() -> Dictionary:
	var Eyes = load("res://scripts/eyes.gd")
	var C = load("res://scripts/consts.gd")
	var made = 0xFFFFF & ~C.bit(C.V_MIRROR_WALL) & ~C.bit(Eyes.V_DEPTH)
	for k in C.MAX_VIEW_SLOTS:
		made &= ~C.bit(C.V_MIRROR_BASE + k)
	var world = await _world({"people": false})
	var surfaces := {}
	for slot in [0, 3]:
		var cam := Camera3D.new()
		root.add_child(cam)
		var mv = Eyes.MirrorView.new()
		root.add_child(mv)
		var mirror: Dictionary = world.builder.mirrors.values()[0]
		mv.setup(mirror, cam, slot, Vector2i(64, 64), null, true)
		surfaces[str(slot)] = [mv.surface.layers, C.bit(C.V_MIRROR_BASE + slot)]
		surfaces["cull_%d" % slot] = mv.cam.cull_mask
	return {"outer": Eyes.reflection_mask(), "inner": Eyes.MirrorView.Eyes_reflection_mask(), "made": made,
		"surfaces": surfaces}


## One second of each tone (amplitude 0.5) at 44.1 and 48 kHz, through the visit client's
## downsampling in pieces of a frame's worth, as the microphone gives it: how many samples
## come out, the share of the tone's level that comes out (RMS, its first and last 100
## samples left out), how far the pieces' output differs from the whole second's at once,
## and how long a second of voice took.
func _mic() -> Dictionary:
	var Visit = load("res://scripts/visit.gd")
	var out := {}
	for rate: int in [44100, 48000]:
		for hz: int in [1000, 3000, 9000, 10000, 12000]:
			var tone := PackedFloat32Array()
			tone.resize(rate)
			for i in rate:
				tone[i] = 0.5 * sin(TAU * hz * i / float(rate))
			var state := {}
			var got := PackedFloat32Array()
			var began := Time.get_ticks_usec()
			var piece := rate / 60
			var at := 0
			while at < rate:
				got.append_array(Visit.downsample(tone.slice(at, mini(at + piece, rate)), rate, state))
				at += piece
			var took := (Time.get_ticks_usec() - began) / 1000.0
			var whole: PackedFloat32Array = Visit.downsample(tone, rate, {})
			var differs := 0.0
			for i in mini(whole.size(), got.size()):
				differs = maxf(differs, absf(whole[i] - got[i]))
			var power := 0.0
			for i in range(100, got.size() - 100):
				power += got[i] * got[i]
			var level := sqrt(power / maxf(got.size() - 200, 1)) / (0.5 / sqrt(2.0))
			out["%d/%d" % [rate, hz]] = {"samples": got.size(), "level": level, "differs": differs, "ms": took}
	return out
