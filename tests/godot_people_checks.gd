# The realistic world's people, called directly (tests/test_conversation.py, test_houses.py,
# test_world_people.py):
#   godot --headless --path world/realistic --script <this file> -- CASE [ARGS...]
# Prints one line, "CHECKS <json>", and quits. A case that needs a world builds one in this
# process (headless, placeholders, no eyes) and steps it by hand.
#
#   talk VECTORS          tests/people_talk.json through conversation.gd and minds.gd
#   days VECTORS          tests/people_days.json through household_days.gd, people.gd and minds.gd
#   unobserved            a being and a visitor that never observe keep only the newest
#   feet                  a thing at a person's feet is not missed when they look round
#   put_turn              a person with their back to the basket turns to put the ball in it
#   witness               who sees a thing put somewhere knows where it went, at once
#   throw_witness         who sees the ball thrown knows where it went, at once
#   lamps VECTORS [HOME]  tests/lamps.json: the rooms' lamps, their light, the people's habits with
#                         them, a touch of one and seeing one; an imported home's lamps
#   door_turn HOME        a person by a shut door, turned away from it, turns, opens it, goes through
#   fridge_being HOME     the being opens a home's fridge, puts the apple in, shuts it
#   fridge_person HOME    Marit puts the eggs in the fridge and fetches them, opening and shutting it
#   spots [HOME]          what the routines' spots became (household_spots.gd), and hosted goals
#   household_day HOME    the household lives a day in an imported home
#   stage [HOME|varied]   where each research scenario stands bodies and puts things (stages.gd)
#   scenario HOME NAME [OPTIONS JSON]   a scenario played through, stepped as the server steps it
extends SceneTree

const C = preload("res://scripts/consts.gd")
const Conversation = preload("res://scripts/conversation.gd")
const Minds = preload("res://scripts/minds.gd")
const WorldScript = preload("res://scripts/world.gd")


class Drawn:
	# A random stream that gives a test vector's draws, by kind, in order.
	var draws: Dictionary = {}
	var problems: Array = []

	func _init(given: Dictionary) -> void:
		for k in given:
			draws[k] = given[k].duplicate()

	func _next(kind: String):
		var list: Array = draws.get(kind, [])
		if list.is_empty():
			problems.append("no %s draw left" % kind)
			return 0
		return list.pop_front()

	func randi_range(from: int, to: int) -> int:
		var value := int(_next("limit"))
		if value < from or value > to:
			problems.append("a limit draw of %d is outside %d..%d" % [value, from, to])
		return value

	func randf() -> float:
		return float(_next("remark"))

	func randf_range(from: float, to: float) -> float:
		var value := float(_next("rest"))
		if value < from or value > to:
			problems.append("a rest draw of %f is outside %f..%f" % [value, from, to])
		return value

	func randi() -> int:
		return int(_next("closing"))

	func left() -> Dictionary:
		var out := {}
		for k in draws:
			if not draws[k].is_empty():
				out[k] = draws[k].size()
		return out


func _initialize() -> void:
	# A script error stops _main before it quits: the watchdog ends the process all the same.
	create_timer(420.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


func _main() -> void:
	await process_frame                            # the root is in the tree from here
	var argv := OS.get_cmdline_user_args()
	var case := argv[0] if argv.size() > 0 else ""
	var out := {}
	match case:
		"talk":
			out = await _talk(argv[1])
		"days":
			out = await _days(argv[1])
		"unobserved":
			out = await _unobserved()
		"feet":
			out = await _feet()
		"put_turn":
			out = await _put_turn()
		"witness":
			out = await _witness()
		"throw_witness":
			out = await _throw_witness()
		"lamps":
			out = await _lamps(argv[1], argv[2] if argv.size() > 2 else "")
		"door_turn":
			out = await _door_turn(argv[1])
		"fridge_being":
			out = await _fridge_being(argv[1])
		"fridge_person":
			out = await _fridge_person(argv[1])
		"spots":
			out = await _spots(argv[1] if argv.size() > 1 else "")
		"household_day":
			out = await _household_day(argv[1])
		"stage":
			out = await _stage(argv[1] if argv.size() > 1 else "")
		"scenario":
			var options = JSON.parse_string(argv[3]) if argv.size() > 3 else {}
			out = await _scenario(argv[1], argv[2], options if options is Dictionary else {})
		_:
			out = {"error": "unknown case '%s'" % case}
	print("CHECKS " + JSON.stringify(out))
	for child in root.get_children():              # the worlds made here, freed before quitting
		child.free()
	quit()


# -------------------------------------------------------------------- a world --
func make_world(options: Dictionary = {}):
	# A world in this process: headless, placeholders, no eyes; stepped only by world.step().
	var opts := {"clock": "sim", "start": "10:00", "day": 1, "speed": 1.0, "seed": 0, "people": true,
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
	for _i in 3:                                   # the physics space takes in the house
		await physics_frame
	return world


func act(world, who: String, action: Dictionary, tries: int = 20) -> Array:
	# Act until something happens (a body's skill takes its time): the events, or [].
	for _i in tries:
		world.set_action(who, action.duplicate())
		world.step()
		var events: Array = world.observe(who)["events"]
		if not events.is_empty():
			return events
	return []


func seen(world, who: String) -> Dictionary:
	var out := {}
	for item in world.observe(who)["seen"]:
		out[item["id"]] = item
	return out


func alone(world, person: String):
	# Everyone set aside but this one, who is in the house and does nothing.
	for p in world.people.values():
		p.do([])
		world._set_body_present(p.agent, false)
	var me = world.agent(person)
	world._set_body_present(me, true)
	return me.controller


func hold(world, who: String, thing: String) -> void:
	var a = world.agent(who)
	var t = world.things[thing]
	t.held_by = a.id
	t.on = null
	a.holding = thing
	world._update_thing_visual(t)


# ---------------------------------------------------------------- the people --
func _unobserved() -> Dictionary:
	# docs/soak.md, G: a body that never observes (a being whose connection dropped, an
	# in-process visitor) kept every line heard and every event.
	var world = await make_world({"people": false, "start": "12:00"})
	world.join("Kit", "being", 0)
	world.join("Owner", "visitor", 0)
	world.place_agent("Owner", 2.0, 1.5, 0.0)
	world.place_agent("Kit", 2.8, 1.5, PI)
	var kit = world.agent("Kit")
	var owner = world.agent("Owner")
	for k in 700:
		world.say("Owner", "line %d" % k)
		world._event(kit, "event %d" % k)
		world.step()
	var out := {"keep": world.C.UNOBSERVED_KEEP, "heard": kit.heard.size(), "last": kit.heard[-1]["text"],
		"events": kit.events.size(), "last_event": kit.events[-1], "dropped": kit.dropped,
		"owner_heard": owner.heard.size(), "owner_dropped": owner.dropped}
	var obs: Dictionary = world.observe("Kit")
	out["observed_first"] = obs["heard"][0]["text"]
	out["observed"] = obs["heard"].size()
	world.step()
	out["after"] = kit.heard.size()
	return out


func _by_the_basket(heading: float):
	var world = await make_world({"start": "16:00", "seed": 1})
	world.join("Ada", "being", 0)
	var tobias = alone(world, "Tobias")
	world.move_thing("basket", "floor", Vector2(2.5, 0.9))
	world.place_agent("Tobias", 2.88, 0.92, heading)
	return [world, tobias]


func _feet() -> Dictionary:
	# Below the eyes' field (a ball in the basket at their feet) a thing is not looked at, so
	# not missed (it was lost, and the false-belief scenario failed in a home where Tobias stood
	# that close).
	var made: Array = await _by_the_basket(PI)
	var world = made[0]
	var tobias = made[1]
	world.move_thing("ball", "basket")
	tobias.beliefs["ball"] = tobias._truth(world.things["ball"])
	for _i in 3:
		tobias.look()
	var b = tobias.where_is("ball")
	return {"where": b["where"] if b != null else null, "source": tobias.beliefs["ball"]["source"]}


func _put_turn() -> Dictionary:
	# Near enough but turned away, a person turns to what they put a thing in (they dropped it
	# on the floor).
	var made: Array = await _by_the_basket(0.0)       # his back to the basket
	var world = made[0]
	var tobias = made[1]
	hold(world, "Tobias", "ball")
	tobias.do([["put", "ball", "basket"]])
	var ticks := 0
	while ticks < 40 and str(world.things["ball"].on) != "basket":
		world.step()
		ticks += 1
	var out := {"on": world.things["ball"].on, "ticks": ticks, "holding": tobias.agent.holding}
	# The box, shut, at his back: he turns to it, opens it, puts the ball in, and closes it.
	world.move_thing("box", "floor", Vector2(2.5, 0.9))
	world.things["box"].open = false
	world.place_agent("Tobias", 2.88, 0.92, 0.0)
	hold(world, "Tobias", "ball")
	tobias.do([["put", "ball", "box"]])
	ticks = 0
	while ticks < 60 and not (str(world.things["ball"].on) == "box" and tobias.idle()):
		world.step()
		ticks += 1
	var said := []
	for e in world.log_entries:
		if e[1] == tobias.agent.id:
			said.append([e[2], e[3], e[4]])
	out["box"] = {"on": world.things["ball"].on, "open": world.things["box"].open, "ticks": ticks, "verbs": said}
	return out


func _witness() -> Dictionary:
	# Marit watches Tobias put the ball in the basket; Ingrid, in the kitchen, does not. Known at the
	# put itself (before anyone looks round again), as the reference world's witness does.
	var world = await make_world({"start": "16:00", "seed": 1})
	world.join("Ada", "being", 0)
	for p in world.people.values():
		p.do([])
		world._set_body_present(p.agent, true)
	world.place_agent("Marit", 1.6, 1.0, 0.0)
	world.place_agent("Ingrid", 8.6, 6.6, 0.0)
	world.place_agent("Tobias", 3.4, 1.0, PI)
	world.move_thing("basket", "floor", Vector2(2.9, 1.0))
	hold(world, "Tobias", "ball")
	var marit = world.agent("Marit").controller
	var ingrid = world.agent("Ingrid").controller
	var tobias = world.agent("Tobias")
	var before = marit.where_is("ball")
	world._verb(tobias, "put", "basket")
	var of_tobias = marit.others.get(tobias.id, {}).get("ball", null)
	var of_marit = tobias.controller.others.get(world.agent("Marit").id, {}).get("ball", null)
	var of_ingrid = tobias.controller.others.get(world.agent("Ingrid").id, {}).get("ball", null)
	var ingrid_now = ingrid.where_is("ball")
	return {"on": world.things["ball"].on, "marit_before": before["where"] if before != null else null,
		"marit": marit.where_is("ball")["where"], "marit_of_tobias": of_tobias["where"] if of_tobias != null else null,
		"ingrid": ingrid_now["where"] if ingrid_now != null else null,
		"tobias_of_marit": of_marit["where"] if of_marit != null else null,
		"tobias_of_ingrid": of_ingrid["where"] if of_ingrid != null else null,
		"asked": world.ask("Marit", "Where does Tobias think the ball is?")}


func _throw_witness() -> Dictionary:
	# Ada throws the ball to Tobias, who does not catch it (a person never does); Marit watches
	# Ada throw it, Ingrid in the kitchen does not. Where it landed is known as it lands, before
	# anyone looks round again, as the reference world's witness of a throw (world/activities.py).
	var world = await make_world({"start": "16:00", "seed": 1})
	world.join("Ada", "being", 0)
	for p in world.people.values():
		p.do([])
		world._set_body_present(p.agent, true)
	world.place_agent("Ada", 1.6, 1.0, 0.0)
	world.place_agent("Tobias", 4.0, 1.0, PI)
	world.place_agent("Marit", 2.8, 3.0, -PI / 2)
	world.place_agent("Ingrid", 8.6, 6.6, 0.0)
	hold(world, "Ada", "ball")
	var ada = world.agent("Ada")
	var marit = world.agent("Marit").controller
	var ingrid = world.agent("Ingrid").controller
	var before = marit.where_is("ball").duplicate()
	world.activities._throw(ada, world.things["ball"], world.agent("Tobias"))
	var flown := 0
	while not world.activities.flights.is_empty() and flown < 100:
		world.activities._fly()                    # the flight alone: nobody looks round meanwhile
		flown += 1
	var ball = world.things["ball"]
	var mine = marit.where_is("ball")
	var of_ada = marit.others.get(ada.id, {}).get("ball", null)
	var hers = ingrid.where_is("ball")
	return {"landed": [ball.x, ball.y], "on": ball.on, "flown": flown,
		"marit_before": [before["x"], before["y"], before["source"]],
		"marit": [mine["x"], mine["y"], mine["source"]],
		"marit_of_ada": [of_ada["x"], of_ada["y"]] if of_ada != null else null,
		"ingrid": [hers["x"], hers["y"], hers["source"]] if hers != null else null}


func _lamps(path: String, home: String) -> Dictionary:
	# tests/lamps.json, as tests/test_lamps.py runs it through the reference world. The sun is the
	# real one where the house is, as the reference world's with a date (or its curve without).
	var vectors: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(path))
	var here: Dictionary = load("res://scripts/seasons.gd").locale()
	var sky := {"sun": "auto", "latitude": float(here["latitude"]), "longitude": float(here["longitude"])}
	var out := {}
	var world = await make_world(sky.merged({"people": false}))
	out["lights"] = _lamp_list(world)
	root.remove_child(world)
	world.free()
	var levels := []
	for spec in vectors["light_at"]:
		world = await make_world(sky.merged({"people": false, "start": str(spec["start"]),
			"date": str(spec["date"]) if spec["date"] != null else ""}))
		for id in spec["lit"]:
			world.set_light(str(id), true)
		var got := []
		for p in spec["points"]:
			got.append(world.light_at(float(p[0]), float(p[1])))
		levels.append(got)
		root.remove_child(world)
		world.free()
	out["light_at"] = levels
	var rooms := []
	for spec in vectors["rooms"]:
		world = await make_world(sky.merged({"start": str(spec["start"]),
			"date": str(spec["date"]) if spec["date"] != null else ""}))
		for _i in int(float(spec["minutes"]) * 60.0 / C.TICK_SECONDS):
			world.step()
		var lit := []
		for id in world.lights:
			if bool(world.lights[id]["lit"]):
				lit.append(str(id))
		lit.sort()
		var switched := []
		for e in world.log_entries:
			if str(e[2]) == "touch" and world.lights.has(str(e[3])):
				switched.append([world.agents[e[1]].name, str(e[3]), str(e[4])])
		rooms.append({"lit": lit, "switched": switched})
		root.remove_child(world)
		world.free()
	out["rooms"] = rooms
	var touches := []
	for spec in vectors["touch"]:
		world = await make_world({"people": false, "start": "12:00"})
		world.join("Ada", "being", 0)
		world.place_agent("Ada", float(spec["at"][0]), float(spec["at"][1]), float(spec["at"][2]))
		var verb := str(spec.get("verb", "touch"))
		if bool(spec.get("twice", false)):
			act(world, "Ada", {"verb": verb, "target": spec["target"]})
		var events: Array = act(world, "Ada", {"verb": verb, "target": spec["target"]})
		touches.append({"events": events, "lit": bool(world.lights[str(spec["target"])]["lit"])})
		root.remove_child(world)
		world.free()
	out["touch"] = touches
	var sights := []
	for spec in vectors["seen"]:
		world = await make_world(sky.merged({"people": false, "start": str(spec["start"]),
			"date": str(spec["date"]) if spec["date"] != null else ""}))
		for id in spec["lit"]:
			world.set_light(str(id), true)
		world.join("Ada", "being", 0)
		world.place_agent("Ada", float(spec["at"][0]), float(spec["at"][1]), float(spec["at"][2]))
		world.agent("Ada").gaze_pitch = float(spec["pitch"])
		var lamps := {}
		for item in world.observe("Ada")["seen"]:
			if world.lights.has(str(item["id"])):
				lamps[item["id"]] = [item["kind"], item["state"].get("lit", null)]
		sights.append(lamps)
		root.remove_child(world)
		world.free()
	out["seen"] = sights
	if home != "":
		world = await make_world({"home": home, "people": false})
		out["home_lights"] = _lamp_list(world)
		out["drawn"] = world.builder.lamps.size()
		root.remove_child(world)
		world.free()
	return out


func _lamp_list(world) -> Dictionary:
	var lamps := {}
	for id in world.lights:
		var l: Dictionary = world.lights[id]
		lamps[id] = {"kind": l["kind"], "room": l["room"], "at": [l["at"].x, l["at"].y], "z": l["z"],
			"switch": [l["switch"].x, l["switch"].y], "light": l["light"], "lit": l["lit"],
			"drawn": world.builder.lamps.has(id)}
	return lamps


func _door_turn(home: String) -> Dictionary:
	# Beside the bedroom door, his back to it, on his way through it (Tobias stood there for ever,
	# told "it is too far to reach", when the false-belief scenario was played in a home).
	var world = await make_world({"home": home, "start": "16:00"})
	world.join("Ada", "being", 0)
	var tobias = alone(world, "Tobias")
	world.place_agent("Tobias", 4.58, 1.57, PI)
	tobias.do([["goto", "bedroom"]])
	var ticks := 0
	while ticks < 150 and not tobias.idle():
		world.step()
		ticks += 1
	var refused := 0
	for e in world.log_entries:
		if e[1] == tobias.agent.id and str(e[4]) == "it is too far to reach":
			refused += 1
	return {"zone": world.layout.zone_at(Vector2(tobias.agent.x, tobias.agent.y)), "idle": tobias.idle(), "ticks": ticks,
		"refused": refused, "door": world.doors["bedroom_door"]["open"]}


# ----------------------------------------------------------------- the fridge --
func _fridge_being(home: String) -> Dictionary:
	var world = await make_world({"home": home, "people": false})
	world.join("Ada", "being", 0)
	var fridge: Dictionary = world.furniture["fridge"]
	var ap: Array = fridge["approach"]
	var c: Vector2 = fridge["center"]
	world.place_agent("Ada", float(ap[0]), float(ap[1]), atan2(c.y - float(ap[1]), c.x - float(ap[0])))
	hold(world, "Ada", "apple")
	world.skills.settle_hands(world.agent("Ada"))
	var out := {"opens": fridge["opens"], "open_at_start": fridge["open"]}
	out["put_shut"] = act(world, "Ada", {"verb": "put", "target": "fridge"})
	out["open"] = act(world, "Ada", {"verb": "open", "target": "fridge"})
	out["put"] = act(world, "Ada", {"verb": "put", "target": "fridge"})
	out["apple_on"] = world.things["apple"].on
	var looked := {}
	for _i in 6:
		world.set_action("Ada", {"look": [0.0, -1.0]})
		world.step()
		looked = seen(world, "Ada")
	out["seen_open"] = [looked.get("fridge", {}).get("state", {}), looked.get("apple", {}).get("state", {})]
	out["close"] = act(world, "Ada", {"verb": "close", "target": "fridge"})
	world.step()
	out["seen_shut"] = seen(world, "Ada").has("apple")
	out["shut_away"] = world.shut_away(world.things["apple"])
	var snap: Dictionary = world.snapshot()
	out["opened"] = snap["opened"]
	for t in snap["things"]:
		if t["id"] == "apple":
			out["hidden"] = t["hidden"]
	out["apple_visible"] = world.things["apple"].node.visible
	out["grab_shut"] = act(world, "Ada", {"verb": "grab", "target": "apple"}, 3)
	act(world, "Ada", {"verb": "open", "target": "fridge"})
	out["apple_visible_open"] = world.things["apple"].node.visible
	out["grab"] = act(world, "Ada", {"verb": "grab", "target": "apple"})
	out["holding"] = world.agent("Ada").holding
	return out


func _fridge_person(home: String) -> Dictionary:
	# People open it to put something in and to take it out, and close it after.
	var world = await make_world({"home": home})
	world.join("Ada", "being", 0)
	var marit = alone(world, "Marit")
	world.place_agent("Marit", 2.5, 0.9, PI)
	marit.do([["put", "eggs", "fridge"]])
	var ticks := 0
	while ticks < 200 and not (str(world.things["eggs"].on) == "fridge" and marit.idle()):
		world.step()
		ticks += 1
	var fridge: Dictionary = world.furniture["fridge"]
	var out := {"put": {"on": world.things["eggs"].on, "open": fridge["open"], "idle": marit.idle(), "ticks": ticks}}
	out["where"] = world.ask("Marit", "Where are the eggs?")
	marit.do([["fetch", "eggs"]])
	ticks = 0
	while ticks < 200 and not (marit.agent.holding == "eggs" and marit.idle()):
		world.step()
		ticks += 1
	out["fetch"] = {"holding": marit.agent.holding, "open": fridge["open"], "idle": marit.idle(), "ticks": ticks}
	var verbs := []
	for e in world.log_entries:
		if e[1] == marit.agent.id and e[2] in ["open", "close", "put", "grab"]:
			verbs.append([e[2], e[3], e[4]])
	out["verbs"] = verbs
	# A model hosting a person may open it and put things in it too.
	out["goals"] = [marit.expand_goal({"do": "open", "what": "fridge"}),
		marit.expand_goal({"do": "put", "thing": "eggs", "on": "fridge"})]
	return out


# ------------------------------------------------------------ the household --
func _spots(home: String) -> Dictionary:
	var world = await make_world({"home": home, "start": "18:00"})
	var nora = world.agent("Nora").controller
	var out := {"report": world.household_spots.report(), "plans": world.plans}
	out["goals"] = {"cook": nora.expand_goal({"do": "cook"}), "sleep": nora.expand_goal({"do": "sleep"}),
		"go": nora.expand_goal({"do": "go", "to": "kitchen"}), "garden": nora.expand_goal({"do": "go", "to": "garden"})}
	return out


func _run_saying(world, ticks: int, said: Array) -> void:
	# Step, and keep every line the people say (the transcript keeps only the newest 200).
	for _i in ticks:
		world.step()
		for e in world.transcript.slice(maxi(0, world.transcript.size() - 8)):
			if int(e[0]) == world.tick and world.agent(str(e[1])) != null and world.agent(str(e[1])).kind == "person":
				said.append(str(e[2]))


func _person_at(world, name: String) -> Dictionary:
	var a = world.agent(name)
	return {"present": a.present, "zone": world.layout.zone_at(Vector2(a.x, a.y)) if a.present else "away",
		"asleep": a.asleep, "seat": a.seat, "doing": a.controller.doing}


func _household_day(home: String) -> Dictionary:
	var out := {}
	var started := Time.get_ticks_msec()
	# The morning: Marit lets herself in (by the way in, with no front door in the scan).
	var world = await make_world({"home": home, "start": "07:20"})
	world.join("Ada", "being", 0)
	out["morning_report"] = world.household_spots.report()
	out["front_door_locked"] = bool(world.doors.get("front_door", {}).get("locked", false))
	var said := []
	_run_saying(world, 6000, said)
	out["morning"] = {"Marit": _person_at(world, "Marit"), "said": said,
		"front_door_locked": bool(world.doors.get("front_door", {}).get("locked", false))}
	world.queue_free()
	# The garden, out of the door (when there is one).
	world = await make_world({"home": home, "start": "09:58"})
	world.join("Ada", "being", 0)
	said = []
	_run_saying(world, 1800, said)
	out["garden"] = {"Marit": _person_at(world, "Marit"), "said": said}
	world.queue_free()
	# The evening: no hearth to light and no stove to cook on here, and nothing said of them.
	world = await make_world({"home": home, "start": "16:43"})
	world.join("Ada", "being", 0)
	said = []
	_run_saying(world, 1500, said)
	world.set_time(17.45)
	_run_saying(world, 4500, said)
	out["evening"] = {"Nora": _person_at(world, "Nora"), "said": said, "meal": world.things.has("meal"),
		"fire": world.household_spots.spot("hearth")[0]}
	world.queue_free()
	# At night Marit goes home; Nora sleeps on the sofa (a sofa bed here too).
	world = await make_world({"home": home, "start": "20:40"})
	world.join("Ada", "being", 0)
	said = []
	_run_saying(world, 4500, said)
	out["night"] = {"Marit": _person_at(world, "Marit"), "said": said,
		"front_door_locked": bool(world.doors.get("front_door", {}).get("locked", false))}
	world.queue_free()
	world = await make_world({"home": home, "start": "02:00"})
	out["late"] = {"Nora": _person_at(world, "Nora")}
	out["seconds"] = (Time.get_ticks_msec() - started) / 1000.0
	return out


# ------------------------------------------------------------ the scenarios --
func _stage(home: String) -> Dictionary:
	# home "varied": the designed house, varied (seed 3, level 1).
	var Stages = load("res://scripts/stages.gd")
	var options := {"vary": true, "vary_seed": 3, "vary_level": 1.0} if home == "varied" else {"home": home}
	var world = await make_world(options)
	var out := {}
	for name in ["false_belief", "true_belief", "unexpected_contents", "second_order", "mirror_mark", "lookalike"]:
		var staged: Dictionary = Stages.stage(world, name)
		var rooms := {}
		for k in staged:
			var v = staged[k]
			if v is Array and v.size() >= 2:
				rooms[k] = world.layout.zone_at(Vector2(float(v[0]), float(v[1])))
		out[name] = {"stage": staged, "rooms": rooms}
	return out


func _scenario(home: String, name: String, options: Dictionary) -> Dictionary:
	# The admin "scenario", played as the server plays it with a being acting in lockstep:
	# step, the runner's update, the being's observation recorded.
	var Scenarios = load("res://scripts/scenarios.gd")
	var date := str(options.get("_date", ""))         # a world with a date: Oslo's sun
	var here: Dictionary = load("res://scripts/seasons.gd").locale()
	var world = await make_world({"home": home, "start": str(options.get("_start", "10:00")), "date": date,
		"sun": "auto" if date != "" else "reference", "latitude": float(here["latitude"]),
		"longitude": float(here["longitude"])})
	options.erase("_start")
	options.erase("_date")
	world.join("Ada", "being", 0)
	options["being"] = "Ada"
	var r = Scenarios.start(world, name, options)
	if r is Dictionary:
		return {"started": r}
	var lit_at_start := []                            # the lamps the staging lit
	for id in world.lights:
		if bool(world.lights[id]["lit"]):
			lit_at_start.append(str(id))
	var awake_at_start: bool = not world.agent("Ada").asleep
	var ticks := 0
	var acting := bool(options.get("acting", true))      # false: stepped as the admin "advance" steps it
	while not r.done and ticks < 4500:
		world.step()
		r.update(world)
		if acting:
			r.record(world, "Ada", world.observe("Ada"))
		ticks += 1
	var result: Dictionary = r.result.duplicate()
	result["said"] = []
	for e in r.result.get("transcript", []):
		result["said"].append("%s: %s" % [e[1], e[2]])
	result.erase("transcript")
	var where := {}
	for p in world.people.values():
		where[p.agent.name] = [snappedf(p.agent.x, 0.01), snappedf(p.agent.y, 0.01), world.layout.zone_at(Vector2(p.agent.x, p.agent.y))]
	result["people_at_end"] = where
	return {"done": r.done, "ticks": ticks, "result": result, "lit_at_start": lit_at_start,
		"awake_at_start": awake_at_start}


# ---------------------------------------------------------------------- talk --
func _talk(path: String) -> Dictionary:
	var vectors = JSON.parse_string(FileAccess.get_file_as_string(path))
	var out := {}
	out["constants"] = {"ANSWERS": Conversation.ANSWERS, "REST_SECONDS": Conversation.REST_SECONDS,
		"LAPSE_SECONDS": Conversation.LAPSE_SECONDS, "TURN_SECONDS": Conversation.TURN_SECONDS,
		"PER_MINUTE": Conversation.PER_MINUTE, "REMARK_CHANCE": Conversation.REMARK_CHANCE,
		"CLOSINGS": Conversation.CLOSINGS}
	out["not_names"] = Minds.NOT_NAMES
	var lines := []
	for line in vectors["lines"]:
		lines.append({"text": line["text"], "asks": Conversation.asks(line["text"]),
			"wants_answer": Conversation.wants_answer(line["text"])})
	out["lines"] = lines
	var names := []
	for pair in vectors["names"]:
		names.append([pair[0], Minds.introduced_name(pair[0])])
	out["names"] = names
	var turns := []
	for sequence in vectors["turns"]:
		turns.append(_play(sequence))
	out["turns"] = turns
	# What Marit's template says to Kit's lines, in a world with the household.
	var world = await make_world()
	world.join("Kit", "being", 0)
	var marit = world.agent("Marit").controller
	var kit = world.agent("Kit")
	var replies := []
	for r in vectors["replies"]:
		replies.append([r["text"], world.mind.answer(marit, kit, str(r["text"]))])
	out["replies"] = replies
	return out


# ------------------------------------------------------------ the days in Norway --
func _days(path: String) -> Dictionary:
	# tests/people_days.json: where they live, the day and the season asked, the day in their
	# greeting, whose schedule they keep, where they are on given days, a model's context, the
	# day's small talk, and Marit's line after midnight on New Year's Eve.
	var Days = load("res://scripts/household_days.gd")
	var vectors: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(path))
	var out := {"where": Days.where()}
	var worlds := {}                            # a world per date, at 10:00, for the templates
	var answers := []
	for a in vectors["answers"]:
		var date: String = str(a["date"]) if a["date"] != null else ""
		if not worlds.has(date):
			worlds[date] = await make_world({"date": date, "start": "10:00"})
		var world = worlds[date]
		var said: String = Days.answer(world, str(a["text"]))
		var marit = world.agent("Marit").controller
		answers.append({"answer": said if said != "" else null,
			"template": world.mind.grounded(marit, null, str(a["text"])), "date_string": world.date_string()})
	out["answers"] = answers
	for w in worlds.values():
		root.remove_child(w)
		w.free()
	var greetings := []
	for g in vectors["greetings"]:
		greetings.append(Days.greeting(str(g["date"]) if g["date"] != null else ""))
	out["greetings"] = greetings
	var greeted := []
	for g in vectors["greeted"]:
		var world = await make_world({"date": str(g["date"]) if g["date"] != null else "", "start": str(g["start"])})
		world.join("Ada", "being", 0)
		var marit = world.agent("Marit").controller
		world._set_body_present(marit.agent, true)
		marit.replies = []
		marit._react([[world.agent("Ada"), {"distance": 2.0}]])
		greeted.append(marit.replies[-1][1] if not marit.replies.is_empty() else "")
		root.remove_child(world)
		world.free()
	out["greeted"] = greeted
	var schedules := []
	for s in vectors["schedules"]:
		var card: Dictionary = load("res://scripts/people.gd").card(str(s["person"]))
		schedules.append(Days.schedule_on(str(s["person"]), card.get("schedule", []),
			str(s["date"]) if s["date"] != null else ""))
	out["schedules"] = schedules
	var routines := []
	for r in vectors["routines"]:
		var world = await make_world({"date": str(r["date"]) if r["date"] != null else "", "start": str(r["start"])})
		var where := {}
		for name in ["Marit", "Tobias", "Ingrid", "Nora"]:
			var a = world.agent(name)
			where[name] = [a.controller.routine, world.layout.zone_at(Vector2(a.x, a.y)) if a.present else "away"]
		routines.append(where)
		root.remove_child(world)
		world.free()
	out["routines"] = routines
	var hearth := []                            # the fire as the routine left it, the world started then
	for h in vectors.get("hearth", []):
		var world = await make_world({"date": str(h["date"]) if h["date"] != null else "", "start": str(h["start"])})
		hearth.append(bool(world.furniture["hearth"].get("lit", false)))
		root.remove_child(world)
		world.free()
	out["hearth"] = hearth
	var context := []
	for c in vectors["context"]:
		context.append(Days.context(str(c["date"]) if c["date"] != null else ""))
	out["context"] = context
	var talk := []
	for d in vectors["talk"]:
		talk.append(Days.talk(str(d) if d != null else ""))
	out["talk"] = talk
	var roles := {}
	for card in load("res://scripts/people.gd").household():
		roles[str(card["name"])] = Days.role(card)
	out["roles"] = roles
	# A model's context: the hosted person's perception, on Christmas Eve and with no date.
	var today := []
	for date in ["2026-12-24", ""]:
		var world = await make_world({"date": date, "start": "10:00"})
		today.append(world.agent("Nora").controller.perception()["person"]["today"])
		root.remove_child(world)
		world.free()
	out["today"] = today
	# New Year's Eve: everyone up in the living room; Marit wishes them a happy new year after midnight.
	var m: Dictionary = vectors["midnight"]
	var world = await make_world({"date": str(m["date"]), "start": str(m["start"])})
	world.join("Ada", "being", 0)
	var heard := []
	var until := float(str(m["until"]).split(":")[0]) + float(str(m["until"]).split(":")[1]) / 60.0
	var guard := 0
	while guard < 20000 and not (world.day() == 2 and world.clock() >= until):
		world.step()
		guard += 1
		for e in world.transcript.slice(maxi(0, world.transcript.size() - 8)):
			if int(e[0]) == world.tick and str(e[1]) == str(m["person"]):
				heard.append([world.date_string(), world.clock(), str(e[2])])
	out["midnight"] = heard
	return out


func _play(sequence: Dictionary) -> Dictionary:
	var talk = Conversation.new(0)
	var drawn := Drawn.new(sequence.get("draws", {}))
	talk.rng = drawn
	var got := []
	for step in sequence["steps"]:
		var at := int(step["at"])
		if step.has("turn"):
			got.append(talk.turn(at, str(step["turn"]), str(step.get("text", "")), bool(step.get("named", false)),
				str(step.get("kind", "line")), float(step.get("grace", Conversation.TURN_SECONDS))))
		elif step.has("said"):
			talk.said(str(step["said"]))
			got.append(null)
		elif step.has("opened"):
			talk.opened(at, str(step["opened"]))
			got.append(null)
		elif step.has("spoke"):
			talk.spoke(at)
			got.append(null)
		elif step.has("may_say"):
			got.append(talk.may_say(at))
		elif step.has("budget"):
			got.append(talk.budget_left(at))
		elif step.has("talking"):
			got.append(talk.talking_with(at, str(step["talking"])))
		elif step.has("closing"):
			got.append(talk.closing())
		else:
			got.append("unknown step")
	return {"got": got, "left": drawn.left(), "problems": drawn.problems}
