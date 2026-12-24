# The realistic world's people, called directly (tests/test_conversation.py, test_houses.py,
# test_world_people.py):
#   godot --headless --path world/realistic --script <this file> -- CASE [ARGS...]
# Prints one line, "CHECKS <json>", and quits. A case that needs a world builds one in this
# process (headless, placeholders, no eyes) and steps it by hand.
#
#   talk VECTORS          tests/people_talk.json through conversation.gd and minds.gd
extends SceneTree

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
	_main()


func _main() -> void:
	await process_frame                            # the root is in the tree from here
	var argv := OS.get_cmdline_user_args()
	var case := argv[0] if argv.size() > 0 else ""
	var out := {}
	match case:
		"talk":
			out = await _talk(argv[1])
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
	# What Mara's template says to Kit's lines, in a world with the household.
	var world = await make_world()
	world.join("Kit", "being", 0)
	var mara = world.agent("Mara").controller
	var kit = world.agent("Kit")
	var replies := []
	for r in vectors["replies"]:
		replies.append([r["text"], world.mind.answer(mara, kit, str(r["text"]))])
	out["replies"] = replies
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
