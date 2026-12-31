# The realistic world's household life with the being (household_life.gd), called directly
# (tests/test_household_life.py holds it to what the reference world says and does):
#   godot --headless --path world/realistic --script <this file> -- all
# Prints one line, "CHECKS <json>", and quits. Each part builds its own world in this process
# (headless, placeholders, no eyes) and steps it by hand, as tests/godot_people_checks.gd does.
extends SceneTree

const C = preload("res://scripts/consts.gd")
const Life = preload("res://scripts/household_life.gd")
const WorldScript = preload("res://scripts/world.gd")
const Model = preload("res://scripts/model.gd")


func _initialize() -> void:
	create_timer(560.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


func _main() -> void:
	await process_frame
	var out := {}
	out["told"] = await _told()
	out["ask"] = {}
	for answer in ["It was Ingrid.", "Tobias did.", ""]:
		out["ask"][answer] = await _ask(answer)
	out["not_asked"] = await _not_asked()
	out["quiet"] = await _quiet()
	out["answers"] = await _answers()
	out["questions"] = await _questions()
	out["news"] = await _news()
	out["put"] = await _put()
	out["mirror"] = await _mirror(1)
	out["no_mirror"] = await _mirror(2)
	out["needs"] = await _needs()
	print("CHECKS " + JSON.stringify(out))
	for child in root.get_children():
		child.free()
	quit()


func make_world(options: Dictionary = {}):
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
	for _i in 3:
		await physics_frame
	return world


func with_ada(world, person: String, distance: float = 1.2) -> bool:
	# Ada joins, standing ``distance`` from ``person`` in their room, facing them.
	world.join("Ada", "being", 0)
	var me = world.agent(person)
	var room: String = world.layout.zone_at(Vector2(me.x, me.y))
	for turn in [0.0, 0.5, -0.5, 1.0, -1.0]:
		var angle: float = me.heading + turn * PI
		world.place_agent("Ada", me.x + distance * cos(angle), me.y + distance * sin(angle), angle + PI)
		var ada = world.agent("Ada")
		if world.layout.zone_at(Vector2(ada.x, ada.y)) == room and \
				Vector2(ada.x - me.x, ada.y - me.y).length() < distance + 0.5:
			return true
	return false


func live(world, ticks: int, answer: String = "", until_kind: String = "") -> Array:
	# Ada stands still (saying ``answer`` back to a "who was it?"): [speaker, text] heard.
	var heard := []
	var say := ""
	var left := -1
	for _i in ticks:
		var action := {}
		if say != "":
			action["say"] = say
		say = ""
		world.set_action("Ada", action)
		world.step()
		for h in world.observe("Ada")["heard"]:
			heard.append([str(h.get("speaker", "")), str(h.get("text", ""))])
			if answer != "" and str(h.get("text", "")).ends_with("Who was it?"):
				say = answer
		if left < 0 and until_kind != "" and not events(world, until_kind).is_empty():
			left = 5
		if left >= 0:
			left -= 1
			if left <= 0:
				break
	return heard


func events(world, kind: String) -> Array:
	var out := []
	for e in Life.of(world)["events"]:
		if e["kind"] == kind:
			out.append(e)
	return out


func _told() -> Dictionary:
	var world = await make_world({"start": "12:30", "day": 2, "seed": 7})
	var placed := with_ada(world, "Marit")
	var heard := live(world, 900, "", "told")
	var after := live(world, 2000)
	var out := {"placed": placed, "heard": heard, "told": events(world, "told"), "after": after,
		"status": load("res://scripts/people.gd").household_status(world)}
	world.queue_free()
	return out


func _ask(answer: String) -> Dictionary:
	var world = await make_world({"start": "12:30", "day": 2, "seed": 7})
	with_ada(world, "Marit")
	Life.of(world)["told"].append({"fact": "Ingrid:4", "teller": "Ingrid", "topic": "the postcard", "day": 1,
		"tick": 0, "to": "Ada", "asked": false})
	var heard := live(world, 1200, answer, "asked_who")
	heard.append_array(live(world, 20))
	var out := {"heard": heard, "asked_who": events(world, "asked_who")}
	world.queue_free()
	return out


func _not_asked() -> Dictionary:
	var world = await make_world({"start": "12:30", "day": 2, "seed": 7})
	with_ada(world, "Marit")
	Life.of(world)["told"].append_array([
		{"fact": "Ingrid:4", "teller": "Ingrid", "topic": "the postcard", "day": 2, "tick": 0, "to": "Ada", "asked": false},
		{"fact": "Marit:5", "teller": "Marit", "topic": "the leeks", "day": 1, "tick": 0, "to": "Ada", "asked": false}])
	var heard := live(world, 900, "", "told")
	var out := {"heard": heard, "told": events(world, "told")}
	world.queue_free()
	return out


func _quiet() -> Dictionary:
	var world = await make_world({"start": "12:30", "day": 2, "seed": 7})
	with_ada(world, "Marit")
	load("res://scripts/people.gd").household_mode(world, {"mode": "quiet"})
	var heard := live(world, 900)
	var out := {"heard": heard, "told": events(world, "told")}
	world.queue_free()
	return out


func _answers() -> Dictionary:
	var out := {}
	var world = await make_world({"start": "12:00", "date": "2027-01-04"})
	out["marit"] = world.ask("Marit", "What's for dinner?")
	out["nora"] = world.ask("Nora", "What's for dinner?")
	world.queue_free()
	world = await make_world({"start": "18:30", "date": "2027-01-08"})
	out["friday"] = world.ask("Nora", "When is dinner?")
	world.queue_free()
	world = await make_world({"start": "12:00", "day": 3})
	out["day3"] = world.ask("Nora", "What are we having for dinner?")
	world.queue_free()
	world = await make_world({"start": "12:00", "date": "2026-12-24"})
	out["christmas_eve"] = world.ask("Nora", "What's for dinner?")
	world.queue_free()
	return out


func _questions() -> Dictionary:
	var world = await make_world({"start": "19:05", "day": 2, "seed": 3})
	with_ada(world, "Nora")
	live(world, 400)
	var heard := []
	for line in ["Marit, what's for dinner?", "Nora, what's for dinner?"]:
		world.set_action("Ada", {"say": line})
		world.step()
		world.observe("Ada")
		heard.append_array(live(world, 60))
	var out := {"heard": heard, "asked": events(world, "asked"),
		"status": load("res://scripts/people.gd").household_status(world)}
	world.queue_free()
	return out


func _news() -> Dictionary:
	var world = await make_world({"start": "10:30", "day": 1, "seed": 2})
	world.step(5)
	var out := {"marit": world.ask("Marit", "What happened in the garden?"),
		"ingrid": world.ask("Ingrid", "What happened in the garden?"),
		"ingrid_today": world.ask("Ingrid", "What happened today?"),
		"tobias_study": world.ask("Tobias", "What happened in the study?"), "news": events(world, "news"),
		"known": {"Nora": Life.known(world.agent("Nora").controller), "Marit": Life.known(world.agent("Marit").controller)},
		"perceived": world.agent("Marit").controller.perception()["person"]["known"]}
	world.queue_free()
	return out


func _put() -> Dictionary:
	var world = await make_world({"start": "14:30", "day": 2, "seed": 4})
	world.join("Ada", "being", 0)
	world.place_agent("Ada", 8.5, 6.6, 0.0)
	var marit = world.agent("Marit").controller
	marit.plan.push_front(["put", "book", "basket"])
	marit.state = {}
	live(world, 400, "", "put")
	var out := {"put": events(world, "put"), "where": world.ask("Marit", "Where is the book?")}
	world.queue_free()
	return out


func _mirror(day: int) -> Dictionary:
	var world = await make_world({"start": "15:40", "day": day, "seed": 5})
	with_ada(world, "Tobias", 1.5)
	var tobias = world.agent("Tobias")
	var heard := []
	var faces := 0
	var touched := []
	var marked := false
	var covered := false
	var came := false
	for _i in (3000 if day == 1 else 1500):
		var play = Life.of(world)["mirror"]
		var plan: Array = tobias.controller.plan
		if play != null and not came and not plan.is_empty() and str(plan[0][0]) == "life" and str(plan[0][1]) == "await":
			world.place_agent("Ada", play["stand"].x, play["stand"].y, PI / 2.0)
			came = true
		world.set_action("Ada", {"look": [0.0, 0.0]})
		world.step()
		var obs: Dictionary = world.observe("Ada")
		for h in obs["heard"]:
			heard.append([str(h.get("speaker", "")), str(h.get("text", ""))])
		for e in obs["events"]:
			if str(e).contains("touch"):
				touched.append(str(e))
		for s in obs["seen"]:
			if str(s.get("state", {}).get("gesture", "")) == "face":
				faces += 1
		marked = marked or not world.agent("Ada").marks.is_empty()
		covered = covered or bool(world.mirrors["mirror"]["covered"])
		if not events(world, "mirror_end").is_empty():
			break
	var out := {"heard": heard, "faces": faces, "touched": touched, "marked": marked, "covered": covered,
		"mirror": events(world, "mirror"), "mirror_end": events(world, "mirror_end"),
		"mirror_day": Life.mirror_day(world, Life.section()["mirror"])}
	world.queue_free()
	return out


func _walked(energy: float) -> Array:
	var world = await make_world({"start": "12:00", "people": false})
	world.join("Ada", "being", 0)
	world.place_agent("Ada", 6.0, -4.0, 0.0)
	var ada = world.agent("Ada")
	ada.needs.energy = energy
	var x0: float = ada.x
	for _i in 5:
		world.set_action("Ada", {"forward": 1.0})
		world.step()
		world.observe("Ada")
	return [world, ada.x - x0]


func _falls(rest: float) -> int:
	# Thirty runs east at 1.05 m/s into the garden fence, one world (its own random stream): the
	# small house's, whose front garden ends 9 m east.
	var count := 0
	var world = await make_world({"start": "12:00", "people": false, "seed": 1, "home": "small"})
	world.join("Ada", "being", 0)
	for _s in 30:
		world.place_agent("Ada", 6.0, -4.0, 0.0)
		world.agent("Ada").needs.rest = rest
		world.agent("Ada").needs.pain = 0.0
		for _i in 60:
			world.set_action("Ada", {"forward": 0.75})
			world.step()
			if world.observe("Ada")["events"].has("you fell down"):
				count += 1
				break
	world.queue_free()
	return count


func _needs() -> Dictionary:
	var out := {}
	var paces := []
	for pair in [[0.8, 0.9], [0.3, 0.9], [0.175, 0.9], [0.02, 0.9], [0.8, 0.05]]:
		var n = Model.Needs.new()
		n.energy = pair[0]
		n.rest = pair[1]
		paces.append(C.r4(n.pace()))
	out["paces"] = paces
	var tired = Model.Needs.new()
	tired.rest = 0.15
	var rested = Model.Needs.new()
	out["stumbling"] = [tired.stumbling(1.2, 0.25), rested.stumbling(1.2, 0.25)]
	var fed: Array = await _walked(0.8)
	var hungry: Array = await _walked(0.1)
	out["walked"] = [C.r4(fed[1]), C.r4(hungry[1])]
	fed[0].queue_free()
	var world = hungry[0]
	var bread: Vector3 = world.thing_position(world.things["bread"])
	world.place_agent("Ada", bread.x - 0.6, bread.y, 0.0)
	world.set_action("Ada", {"verb": "eat", "target": "bread"})
	world.step()
	var ate: Array = world.observe("Ada")["events"]
	out["ate"] = ate
	out["energy_after"] = C.r4(world.agent("Ada").needs.energy)
	out["pace_after"] = C.r4(world.agent("Ada").needs.pace())
	world.queue_free()
	out["falls"] = [await _falls(0.9), await _falls(0.15)]
	return out
