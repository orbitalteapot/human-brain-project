# The large house in the realistic world (tests/test_large_house.py): what it is made of, every
# door opened, the containers' contents, the piano heard, the exploring logged, the household in
# the new rooms, the old house still loaded by its name, and what drawing each house costs.
#   godot --headless --path world/realistic --script tests/godot_house_checks.gd -- CASE [HOME]
# Prints one line "CHECKS <json>".
extends SceneTree

const C = preload("res://scripts/consts.gd")
const WorldScript = preload("res://scripts/world.gd")
const HL = preload("res://scripts/household_life.gd")


## Runs the case named on the command line with a watchdog, prints its checks and quits.
func _initialize() -> void:
	create_timer(400.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


## Dispatches the case.
func _main() -> void:
	await process_frame                            # the root is in the tree from here
	var argv := OS.get_cmdline_user_args()
	var case := argv[0] if argv.size() > 0 else ""
	var home := argv[1] if argv.size() > 1 else ""
	var out := {}
	match case:
		"plan":
			out = await _plan(home)
		"doors":
			out = await _doors(home)
		"things":
			out = await _things()
		"household":
			out = await _household()
		"toys":
			out = await _toys()
		"garden":
			out = await _garden()
		"drawn":
			out = await _drawn()
		"cost":
			out = await _cost(home)
		_:
			out = {"error": "unknown case '%s'" % case}
	print("CHECKS " + JSON.stringify(out))
	for child in root.get_children():
		child.free()
	quit()


## A world in this process, stepped only by world.step().
func make_world(options: Dictionary = {}):
	var opts := {"clock": "sim", "start": "10:00", "day": 1, "speed": 1.0, "seed": 0, "people": false,
		"weather": false, "reveal_reflections": true, "quality": "low", "placeholders": true, "no_view": true,
		"sun": "reference", "latitude": 59.9, "longitude": 10.7, "mind": "template", "mind_model": "local",
		"mind_key_env": "", "lockstep": true, "smooth": false, "library": "", "household": "", "body": "",
		"sensors": "", "home": "", "vary": false, "vary_seed": 0, "vary_level": 0.5, "vary_every": "day"}
	opts.merge(options, true)
	var world = WorldScript.new()
	root.add_child(world)
	world.lockstep = true
	world.setup(opts)
	world.driven = true
	for _i in 3:
		await physics_frame
	return world


## Acts until something happens: the events, or [].
func act(world, who: String, action: Dictionary, tries: int = 20) -> Array:
	for _i in tries:
		world.set_action(who, action.duplicate())
		world.step()
		var events: Array = world.observe(who)["events"]
		if not events.is_empty():
			return events
	return []


## Stands a body at a piece of furniture's approach, facing it.
func stand_at(world, who: String, fid: String) -> void:
	var f: Dictionary = world.furniture[fid]
	var ap: Array = f["approach"]
	var c: Vector2 = f["center"]
	world.place_agent(who, float(ap[0]), float(ap[1]), atan2(c.y - float(ap[1]), c.x - float(ap[0])))


## The house as the realistic world reads it: name, rooms, doors, furniture, things, lamps, zones.
func _plan(home: String) -> Dictionary:
	var world = await make_world({"home": home})
	var rooms := {}
	for z in world.layout.zones:
		rooms[str(z["name"])] = true
	var names: Array = rooms.keys()
	names.sort()
	var doors: Array = world.layout.doors.keys()
	doors.sort()
	var furniture: Array = world.layout.furniture_order.duplicate()
	furniture.sort()
	var things: Array = world.things.keys()
	things.sort()
	var lights: Array = world.layout.lights.keys()
	lights.sort()
	var at := {}
	for name in world.layout.waypoints:
		at[name] = world.layout.zone_at(world.layout.waypoints[name])
	return {"name": world.layout.name, "rooms": names, "doors": doors, "furniture": furniture, "things": things,
		"lights": lights, "zone_of": at}


## Every door opened by a being standing in the doorway's room, then shut again.
func _doors(home: String) -> Dictionary:
	var world = await make_world({"home": home})
	world.join("Ada", "being", 0)
	var out := {}
	for id in world.layout.doors:
		var d: Dictionary = world.layout.doors[id]
		var mid: Vector2 = (d["a"] + d["b"]) * 0.5
		var to: Vector2 = d["opens_to"]
		var side: Vector2 = (mid - to).normalized()               # stand on the side it does not swing to
		var at := mid + side * 0.6
		world.place_agent("Ada", at.x, at.y, atan2(mid.y - at.y, mid.x - at.x))
		var opened := act(world, "Ada", {"verb": "open", "target": id})
		out[id] = [opened, bool(world.layout.doors[id]["open"])]
	return out


## The containers' contents, the piano heard in the hall behind, the exploring logged.
func _things() -> Dictionary:
	var world = await make_world({})
	world.join("Ada", "being", 0)
	world.join("Bo", "being", 0)
	var out := {}
	stand_at(world, "Ada", "toy_chest")
	out["blocks_hidden"] = world.shut_away(world.things["blocks"])
	out["open_chest"] = act(world, "Ada", {"verb": "open", "target": "toy_chest"})
	out["blocks_shown"] = not world.shut_away(world.things["blocks"])
	out["grab_blocks"] = act(world, "Ada", {"verb": "grab", "target": "blocks"})
	stand_at(world, "Ada", "piano")
	world.place_agent("Bo", 6.2, 13.5, 0.0)
	out["play_piano"] = act(world, "Ada", {"verb": "play", "target": "piano"})
	out["play_note"] = act(world, "Ada", {"verb": "play", "target": "piano:G4"})
	out["touch_piano"] = act(world, "Ada", {"verb": "touch", "target": "piano"})
	world.step()
	var heard := []
	for s in world.observe("Bo")["sounds"]:
		heard.append(str(s["kind"]))
	out["bo_heard"] = heard
	stand_at(world, "Ada", "drum")
	out["drum"] = act(world, "Ada", {"verb": "play", "target": "drum"})
	var events := []
	for e in HL.summary(world)["events"]:
		events.append([e["kind"], e.get("room", ""), e.get("container", ""), e.get("things", [])])
	out["events"] = events
	out["snapshot"] = world.snapshot()["pastimes"]
	return out


## The toys, the drawing and the garden, as test_large_house.py's TOYS plays them in the reference
## world: each step [who, verb, target, at furniture or ""], its events; and what was seen of them.
func _toys() -> Dictionary:
	var world = await make_world({"date": "2027-01-21", "start": "11:00"})
	world.join("Ada", "being", 0)
	world.join("Bo", "being", 0)
	world.move_thing("watering_can", "floor", Vector2(11.3, 19.1))
	var steps: Array = JSON.parse_string(OS.get_environment("HBP_TOYS"))
	var out := []
	for step in steps:
		if str(step[3]) != "":
			stand_at(world, str(step[0]), str(step[3]))
		var action := {"verb": str(step[1])}
		if step[2] != null:
			action["target"] = str(step[2])
		out.append(act(world, str(step[0]), action))
	var seen := {}
	for fid in ["vegetable_patch", "sandbox", "swing"]:
		seen[fid] = world.pastimes.furniture_state(world.furniture[fid])
	seen["watering_can"] = world.pastimes.thing_state(world.things["watering_can"])
	world.set_time(9.5, 2)
	world.step()
	return {"events": out, "seen": seen, "counts": world.snapshot()["pastimes"]["counts"],
		"letter": str(world.things["letter"].on)}


## The garden over days, as tests/test_garden_growth.py's GARDEN plays it in the reference world
## (HBP_GARDEN: each step ["place", x, y, heading] | ["stand", fid] | ["act", verb, target] |
## ["move", thing, to, x, y] | ["day", n] | ["state"]); the events of each act, the beds and the
## crops at each state; then what is drawn of the toys, the snowman and the beds.
func _garden() -> Dictionary:
	var spec: Dictionary = JSON.parse_string(OS.get_environment("HBP_GARDEN"))
	var world = await make_world({"date": str(spec["date"]), "start": "11:00"})
	world.join("Ada", "being", 0)
	var out := []
	for step in spec["steps"]:
		match str(step[0]):
			"place":
				world.place_agent("Ada", float(step[1]), float(step[2]), float(step[3]))
			"stand":
				stand_at(world, "Ada", str(step[1]))
			"move":
				world.move_thing(str(step[1]), str(step[2]), Vector2(float(step[3]), float(step[4])))
			"act":
				var action := {"verb": str(step[1])}
				if step[2] != null:
					action["target"] = str(step[2])
				out.append(act(world, "Ada", action))
			"day":
				world.set_time(11.0, int(step[1]))
				world.step()
			"state":
				var crops := []
				for id in world.things:
					if str(world.things[id].kind) == "carrots":
						crops.append([str(id), str(world.things[id].on) if world.things[id].on != null else ""])
				crops.sort()
				out.append({"patch": world.pastimes.furniture_state(world.furniture["vegetable_patch"]),
					"bed": world.pastimes.furniture_state(world.furniture["flower_bed"]), "crops": crops})
	var drawn := {}
	var nodes: Dictionary = world.builder.furniture_nodes
	var plants = nodes["vegetable_patch"].find_child("plants", true, false)
	drawn["plants_height"] = snappedf(plants.multimesh.get_instance_transform(0).basis.get_scale().y, 0.001)
	drawn["plants_green"] = plants.multimesh.get_instance_color(0).g > plants.multimesh.get_instance_color(0).r
	return {"steps": out, "drawn": drawn}


## The toys' and the snowman's state drawn (house_props.gd show_thing, show_furniture) after the
## being plays with them in the snow: the tower's blocks, the paper's strokes, the snowman's balls.
func _drawn() -> Dictionary:
	var world = await make_world({"date": "2027-01-21", "start": "11:00"})
	world.join("Ada", "being", 0)
	var out := {}
	stand_at(world, "Ada", "toy_chest")
	act(world, "Ada", {"verb": "open", "target": "toy_chest"})
	for k in 3:
		act(world, "Ada", {"verb": "play", "target": "blocks"})
	var tower = world.things["blocks"].node.get_node_or_null("tower")
	out["tower"] = tower.get_child_count() if tower != null else -1
	out["tower_top"] = snappedf(tower.get_child(tower.get_child_count() - 1).position.y, 0.001) if tower != null else 0.0
	stand_at(world, "Ada", "play_table")
	act(world, "Ada", {"verb": "grab", "target": "crayons"})
	for k in 2:
		act(world, "Ada", {"verb": "play", "target": "paper"})
	var marks = world.things["paper"].node.get_node_or_null("marks")
	out["marks"] = marks.get_child_count() if marks != null else -1
	act(world, "Ada", {"verb": "drop"})
	stand_at(world, "Ada", "sandbox")
	var said := []
	for k in 4:
		said.append(act(world, "Ada", {"verb": "play", "target": "sandbox"}))
	out["sandbox"] = said
	var man = world.builder.furniture_nodes["sandbox"].get_node_or_null("snowman")
	out["snowman"] = man.get_child_count() if man != null else -1
	# The flowers along the house (drawn above low quality): on their stems in summer, gone in winter.
	var holder := Node3D.new()
	var garden := Node3D.new()
	garden.name = "Garden"
	holder.add_child(garden)
	for name in ["garden_flowers", "garden_stems", "garden_flowers"]:
		var part := Node3D.new()
		part.name = name
		garden.add_child(part, true)
	var seen := []
	for when in [["2027-01-21", 1.0], ["2027-07-15", 0.0], ["2027-10-02", 0.0]]:
		world.builder.HouseProps.garden_season(holder, when[0], when[1])
		var shown := []
		for part in garden.get_children():
			shown.append(part.visible)
		seen.append(shown)
	out["garden_flowers"] = seen
	holder.free()
	world.builder.set_season(world.season_view())          # 21 January: snow lies on the beds
	out["bed_snow"] = world.builder.furniture_nodes["vegetable_patch"].find_child("bed_snow", true, false).visible
	return out


## The household's day in the new rooms: Marit waters the vegetable patch (from 10:25) and fetches
## the post (from 13:10), Tobias drums in the playroom (from 16:20); the rooms each was in and
## what they opened, put, played and touched.
func _household() -> Dictionary:
	var rooms := {}
	var verbs := []
	for start in ["10:25", "13:10", "16:20"]:
		var world = await make_world({"people": true, "start": start})
		world.join("Ada", "being", 0)
		for i in 4500:
			world.step()
			if i % 300 == 0:
				await physics_frame
			for p in world.people.values():
				var a = p.agent
				if not rooms.has(a.name):
					rooms[a.name] = {}
				rooms[a.name][world.layout.zone_at(Vector2(a.x, a.y))] = true
		for entry in world.log_entries:
			if str(entry[2]) in ["open", "put", "play", "touch"]:
				verbs.append([str(entry[2]), str(entry[3]), str(entry[4])])
	var seen := {}
	for name in rooms:
		seen[name] = rooms[name].keys()
	return {"rooms": seen, "verbs": verbs}


## What drawing the house costs: built and drawn by a camera at the rooms and the garden both
## houses have (and, in the large one, at its new rooms too), turning: per frame the time and the
## draw calls (medians and the 90th centile), and memory. The test runs this under xvfb.
func _cost(home: String) -> Dictionary:
	var quality := OS.get_environment("HBP_HOUSE_QUALITY")
	var world = await make_world({"home": home, "no_view": false, "placeholders": false,
		"quality": quality if quality != "" else "low"})
	root.size = Vector2i(480, 270)                  # a small window: lavapipe draws on the CPU
	var cam := Camera3D.new()
	world.add_child(cam)
	cam.current = true
	var common := ["living", "hall_s", "hall_n", "bedroom", "study", "kitchen", "porch", "garden_w", "garden_e", "garden_s"]
	var out := {"rooms": world.layout.zones.size()}
	for part in ["common", "new"]:
		var spots: Array = []
		for name in world.layout.waypoints:
			if (name in common) == (part == "common") and not (name in ["gate", "away", "front_door", "mailbox"]):
				spots.append(world.layout.waypoints[name])
		if spots.is_empty():
			continue
		var times := []
		var calls := []
		for i in 24:
			var p: Vector2 = spots[i % spots.size()]
			cam.global_position = C.p2g(p.x, p.y, 1.5)
			cam.rotation = Vector3(0.0, float(i) * 0.7, 0.0)
			var t0 := Time.get_ticks_usec()
			await process_frame
			RenderingServer.force_draw(false)
			times.append((Time.get_ticks_usec() - t0) / 1000.0)
			calls.append(RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME))
		times.sort()
		calls.sort()
		out[part] = {"frame_ms_median": times[times.size() / 2], "frame_ms_p90": times[int(times.size() * 0.9)],
			"draw_calls_median": calls[calls.size() / 2], "draw_calls_p90": calls[int(calls.size() * 0.9)]}
	var nodes := 0
	var meshes := 0
	var stack: Array = [world]
	while not stack.is_empty():
		var n: Node = stack.pop_back()
		nodes += 1
		if n is GeometryInstance3D:
			meshes += 1
		stack.append_array(n.get_children())
	out["static_mb"] = OS.get_static_memory_usage() / 1048576.0
	out["video_mb"] = RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED) / 1048576.0
	out["nodes"] = nodes
	out["meshes"] = meshes
	return out
