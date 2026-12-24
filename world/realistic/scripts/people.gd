# The people of the house: routines, simple goals, and beliefs of their own.
#
# A belief (where a thing is, as far as this person knows) is formed only by seeing (their
# own eyes: line of sight, light, a wide field of view, a look once a second), by doing
# (they put it there), or by being told ("the ball is in the box"). It is lost when they
# look where they believed a thing was and it is not there. What is in a closed container is
# believed from its label until they have seen inside. Second order: A updates what B
# believes about a thing only when A sees B at a moment B can see that thing. Nothing a
# person says about where things are comes from the world's truth: answers are read from
# these beliefs, so false-belief situations arise by themselves.
#
# The household is defined once, in world/household.json (role cards, routines, plans, the
# goals a hosted person may choose, the rule about what they are, their model endpoints):
# the reference world reads the same file, so the people never drift apart between worlds.
# A person may be hosted by a person-runner (python -m world.people_host): a small model
# playing their role card chooses goals and words; this world checks each goal and runs it
# with the person's own steps, and the routine carries on whenever no goal runs.
extends RefCounted

const C = preload("res://scripts/consts.gd")

const SEARCH_ORDER := ["living room", "kitchen", "study", "bedroom", "hall", "garden"]
const HIDDEN_PLACES := ["gate", "away"]

static var _data: Dictionary = {}
static var household_path: String = ""     # --household PATH; default: world/household.json
static var _nature: Dictionary = {}
static var guard_log: Array = []           # [who, why, the line it replaced]


static func default_path() -> String:
	return ProjectSettings.globalize_path("res://").path_join("../household.json").simplify_path()


static func data() -> Dictionary:
	if _data.is_empty():
		var path: String = household_path if household_path != "" else default_path()
		var text := FileAccess.get_file_as_string(path)
		var parsed = JSON.parse_string(text) if text != "" else null
		if typeof(parsed) != TYPE_DICTIONARY:
			push_error("cannot read the household file %s" % path)
			parsed = {"household": [], "plans": {}, "goals": {}}
		_data = parsed
	return _data


static func household() -> Array:
	return data().get("household", [])


static func plans() -> Dictionary:
	var out = {}
	var all: Dictionary = data().get("plans", {})
	for k in all:
		if all[k] is Dictionary:
			out[k] = all[k]
	return out


static func goals() -> Dictionary:
	var out = {}
	var all: Dictionary = data().get("goals", {})
	for k in all:
		if all[k] is Dictionary:
			out[k] = all[k]
	return out


static func host_settings() -> Dictionary:
	return data().get("host", {})


static func card(person_name: String) -> Dictionary:
	for c in household():
		if str(c.get("name", "")) == person_name:
			return c
	return {}


# ------------------------------------------------------------- what they are --
# The owner's decision (world/nature.py): a person never claims to be human and never
# reveals that they are a model; asked what they are, they deflect to the owner.
static func nature() -> Dictionary:
	if _nature.is_empty():
		var spec: Dictionary = data().get("nature", {})
		_nature = {"deflection": str(spec.get("deflection", "That's a question for the owner.")),
			"rule": str(spec.get("rule", "")), "questions": [], "claims": [], "revelations": []}
		for key in ["questions", "claims", "revelations"]:
			for pattern in spec.get(key, []):
				var re := RegEx.create_from_string(str(pattern))
				if re != null and re.is_valid():
					_nature[key].append(re)
				else:
					push_error("household nature: a %s pattern does not compile: %s" % [key, pattern])
	return _nature


static func _one_line(text: String) -> String:
	return " ".join(text.replace("\n", " ").replace("\t", " ").split(" ", false))


static func asks_nature(text: String) -> bool:
	var line := _one_line(text)
	for re in nature()["questions"]:
		if re.search(line) != null:
			return true
	return false


static func guard(text: String, who: String = "") -> Array:
	# [the line to speak, why it was replaced ("claim" | "revelation") or ""]
	var line := _one_line(text)
	var why := ""
	for re in nature()["claims"]:
		if why == "" and re.search(line) != null:
			why = "claim"
	for re in nature()["revelations"]:
		if why == "" and re.search(line) != null:
			why = "revelation"
	if why == "":
		return [text, ""]
	guard_log.append([who, why, text])
	if guard_log.size() > 1000:
		guard_log = guard_log.slice(500)
	return [nature()["deflection"], why]


class Person:
	var world
	var agent
	var character: Dictionary
	var rng = RandomNumberGenerator.new()
	var seed_value = 0
	var stagger = 0
	var beliefs: Dictionary = {}       # thing id -> {where, zone, x, y, z, tick, source}
	var inside: Dictionary = {}        # container id -> [kinds]
	var others: Dictionary = {}        # agent id -> {thing id -> belief}
	var plan: Array = []
	var state: Dictionary = {}
	var scripted = false
	var current = null
	var replies: Array = []            # [tick, text]
	var inbox: Array = []              # [speaker, text, level]
	var greeted: Dictionary = {}
	var introduced: Dictionary = {}
	var conversing: Dictionary = {}
	var reacted: Dictionary = {}
	var doing = "idle"
	var talks = true
	var silent_twin = false
	var history: Array = []            # recent conversation lines, for a language model
	var routine = "idle"               # the routine plan running (or held behind a goal)
	var _after_put = null
	var _put_tries: Dictionary = {}
	# Hosted by a person-runner: goals and words from a model, run by this world.
	var hosted = false
	var goal = null                    # {goal, started, deadline, saved: [plan, routine]}
	var goal_events: Array = []
	var addressed: Array = []          # what was said to them since the last perception
	var awaiting: Dictionary = {}      # utterance id -> {fallback, due}: their model may answer
	var utterances = 0
	var sensed_heard: Array = []
	var sensed_sounds: Dictionary = {}
	var sensed_events: Array = []

	static func _plans() -> Dictionary:
		return load("res://scripts/people.gd").plans()

	func _init(w, a, ch: Dictionary, s: int) -> void:
		world = w
		agent = a
		character = ch
		seed_value = s
		rng.seed = s
		stagger = s % 5
		_init_beliefs()

	# --------------------------------------------------------------- beliefs --
	func _truth(t) -> Dictionary:
		var p: Vector3 = world.thing_position(t)
		var where = t.held_by if t.held_by != null else t.on
		return {"where": where, "zone": world.layout.zone_at(Vector2(p.x, p.y)), "x": p.x, "y": p.y, "z": p.z,
			"tick": world.tick, "source": "saw"}

	func _init_beliefs() -> void:
		for t in world.things.values():
			if world.things.has(str(t.on)):
				var box = world.things[str(t.on)]
				if box.lid and not box.open:
					continue
			var b = _truth(t)
			b["source"] = "assumed"
			beliefs[t.id] = b
		var knows: Dictionary = character.get("knows_inside", {})
		for t in world.things.values():
			if t.container and t.lid:
				inside[t.id] = knows.get(t.id, [t.label] if t.label != "" else []).duplicate()
		for container in knows:
			for t in world.things.values():
				if str(t.on) == container and knows[container].has(t.kind):
					var b2 = _truth(t)
					b2["source"] = "assumed"
					beliefs[t.id] = b2

	func where_is(thing: String):
		var b = beliefs.get(thing, null)
		return b if b != null and b["where"] != null else null

	func thinks_where(other_name: String, thing: String):
		var other = world.agent(other_name)
		if other == null:
			return null
		if other.id == agent.id:
			return where_is(thing)
		var b = others.get(other.id, {}).get(thing, null)
		return b if b != null and b["where"] != null else null

	func believed_inside(container: String) -> Array:
		if inside.has(container):
			return inside[container].duplicate()
		var kinds = []
		for tid in beliefs:
			if beliefs[tid]["where"] == container:
				kinds.append(world.things[tid].kind if world.things.has(tid) else tid)
		return kinds

	func tell(thing: String, where: String) -> void:
		var x = 0.0
		var y = 0.0
		var z = 0.0
		if world.furniture.has(where):
			var f: Dictionary = world.furniture[where]
			x = f["center"].x
			y = f["center"].y
			z = float(f.get("surface", f["top"]))
		elif world.things.has(where):
			var p: Vector3 = world.thing_position(world.things[where])
			x = p.x
			y = p.y
			z = p.z
		else:
			return
		beliefs[thing] = {"where": where, "zone": world.layout.zone_at(Vector2(x, y)), "x": x, "y": y, "z": z,
			"tick": world.tick, "source": "told"}
		if world.things.has(where) and world.things[where].lid:
			var kind: String = world.things[thing].kind if world.things.has(thing) else thing
			var list: Array = inside.get_or_add(where, [])
			if not list.has(kind):
				list.append(kind)

	func look(fov: float = C.PERSON_FIELD_OF_VIEW) -> void:
		var me = agent
		if not me.present or me.asleep:
			return
		var seen: Array = world.perceive(me, fov, C.PERSON_VERTICAL_VIEW, false)
		var seen_things = []
		var seen_agents = []
		for item in seen:
			var id: String = item["id"]
			if world.things.has(id):
				var t = world.things[id]
				beliefs[id] = _truth(t)
				seen_things.append(t)
				if t.lid:
					if t.open:
						var kinds = []
						for o in world.things.values():
							if str(o.on) == t.id:
								kinds.append(o.kind)
						inside[t.id] = kinds
				elif world.things.has(str(t.on)) and world.things[str(t.on)].lid:
					var box: String = str(t.on)
					var kinds2 = []
					for o in world.things.values():
						if str(o.on) == box:
							kinds2.append(o.kind)
					inside[box] = kinds2
			elif world.agents.has(id):
				seen_agents.append([world.agents[id], item])
		var seen_ids = {}
		for t in seen_things:
			seen_ids[t.id] = true
		_notice_missing(seen_ids, fov)
		_model_others(seen_agents, seen_things)
		_react(seen_agents)

	func _notice_missing(seen_ids: Dictionary, fov: float) -> void:
		var me = agent
		var zone: String = world.layout.zone_at(Vector2(me.x, me.y))
		var eye = Vector3(me.x, me.y, me.eye_z())
		var yaw: float = me.heading + me.gaze_yaw
		for tid in beliefs.keys():
			var b: Dictionary = beliefs[tid]
			if b["where"] == null or seen_ids.has(tid) or b["zone"] != zone:
				continue
			if world.agents.has(str(b["where"])):
				continue
			if world.things.has(str(b["where"])):
				var box = world.things[str(b["where"])]
				if box.lid and not box.open:
					continue
			var d = Vector2(b["x"] - eye.x, b["y"] - eye.y)
			if d.length() > 6.0:
				continue
			if d.length() > 0.3 and absf(C.wrap(d.angle() - yaw)) > fov * 0.5:
				continue
			if world.light_at(b["x"], b["y"], b["z"]) < C.MIN_LIGHT:
				continue
			if world.line_clear(eye, Vector3(b["x"], b["y"], b["z"] + 0.05), [str(b["where"])], me.id):
				var lost = b.duplicate()
				lost["where"] = null
				lost["tick"] = world.tick
				lost["source"] = "missing"
				beliefs[tid] = lost

	func _model_others(seen_agents: Array, seen_things: Array) -> void:
		for pair in seen_agents:
			var other = pair[0]
			if other.asleep or seen_things.is_empty():
				continue
			var model: Dictionary = others.get_or_add(other.id, {})
			var yaw: float = other.heading + other.gaze_yaw
			for t in seen_things:
				var p: Vector3 = world.thing_position(t)
				if t.held_by == other.id:
					model[t.id] = _truth(t)
					continue
				var d = Vector2(p.x - other.x, p.y - other.y)
				if d.length() > 12.0 or absf(C.wrap(d.angle() - yaw)) > C.PERSON_FIELD_OF_VIEW * 0.5:
					continue
				if world.line_clear(Vector3(other.x, other.y, other.eye_z()), Vector3(p.x, p.y, p.z + t.size * 0.5), [], other.id):
					model[t.id] = _truth(t)

	# ------------------------------------------------------------------- talk --
	func hear(speaker, text: String, level: float) -> void:
		if speaker.id != agent.id:
			inbox.append([speaker, text, level])

	func touched_by(other) -> void:
		var nm: String = other.name if agent.known.has(other.id) else ""
		if talks:
			_queue("Oh! Hello%s." % ((", " + nm) if nm != "" else ""), true)
		conversing[other.id] = world.tick

	func _queue(text: String, soon: bool = false) -> void:
		if text == "" or silent_twin:
			return
		var delay = 1 if soon else 2 + rng.randi_range(0, 3)
		replies.append([world.tick + delay, text])

	func _addressed(speaker, text: String) -> bool:
		var me = agent
		var w = C.words(text)
		if w.has(me.name.to_lower()):
			return true
		for other in world.agents.values():
			if other.kind == "person" and other.id != me.id and w.has(other.name.to_lower()):
				return false
		if speaker.kind == "person":
			return false
		if world.tick - int(conversing.get(speaker.id, -10000)) < 100:
			return true
		var nearest = null
		var best = INF
		for other in world.agents.values():
			if other.id == speaker.id or not other.present or other.kind != "person":
				continue
			var d = Vector2(other.x - speaker.x, other.y - speaker.y).length()
			if d < best:
				nearest = other
				best = d
		return nearest == me and best < 6.0

	func _react(seen_agents: Array) -> void:
		var me = agent
		if silent_twin:
			return
		for pair in seen_agents:
			var other = pair[0]
			var item: Dictionary = pair[1]
			if other.kind == "person" or other.asleep or float(item["distance"]) > 7.0:
				continue
			if greeted.get(other.id, -1) != world.day() and float(item["distance"]) < 6.0:
				greeted[other.id] = world.day()
				var nm: String = other.name if me.known.has(other.id) else ""
				var hello = "Good morning" if world.clock() < 12.0 else ("Good evening" if world.clock() >= 18.0 else "Hello")
				var line = hello + ((", " + nm) if nm != "" else "") + "!"
				if not introduced.has(other.id):
					introduced[other.id] = true
					line += " I'm %s." % me.name
				_queue(line)
				conversing[other.id] = world.tick
			if other.gesture != "":
				var key = "%s|%d" % [other.id, other.gesture_until]
				if not reacted.has(key):
					reacted[key] = true
					if other.gesture == "wave":
						_queue("Hello there!" if not me.known.has(other.id) else "Hello, %s!" % other.name)
					elif other.gesture == "point" and other.gesture_target != null:
						_queue(world.mind.name_of(self, other, str(other.gesture_target)))
					conversing[other.id] = world.tick

	# --------------------------------------------------------------- schedule --
	func _jitter(d: int, index: int) -> float:
		var r = RandomNumberGenerator.new()
		r.seed = seed_value * 1009 + d * 31 + index
		return r.randf_range(-0.1, 0.1)

	func _active():
		var schedule: Array = character.get("schedule", [])
		if schedule.is_empty():
			return null
		var d: int = world.day()
		var hour: float = world.clock()
		var active = null
		for index in schedule.size():
			if hour >= float(schedule[index][0]) + _jitter(d, index):
				active = [[d, index], str(schedule[index][1])]
		if active == null:
			var last = schedule.size() - 1
			active = [[d - 1, last], str(schedule[last][1])]
		return active

	func settle() -> void:
		var me = agent
		var active = _active()
		if active == null:
			world._set_body_present(me, false)
			return
		var name_: String = active[1]
		var p: Dictionary = _plans().get(name_, {})
		current = active[0]
		if not bool(p.get("present", true)):
			world._set_body_present(me, false)
			plan = []
		else:
			var wp: Vector2 = world.layout.waypoints.get(str(p.get("where", "living")), Vector2(6, -7.5))
			world._set_body_present(me, true)
			me.posture = "standing"
			me.seat = null
			me.seat_z = 0.0
			me.asleep = false
			var spot: Vector2 = world.free_spot(wp.x, wp.y, me.id)
			me.x = spot.x
			me.y = spot.y
			plan = []
			var rest_step = null
			for step in p.get("steps", []):
				if step[0] != "arrive":
					plan.append(step)
				if step[0] == "rest":
					rest_step = step
			if rest_step != null and world.furniture.has(str(rest_step[1])):
				world.lay_in_bed(me.name, true, str(rest_step[1]))     # asleep already, in their own bed
				plan = [rest_step]
		doing = name_
		routine = name_
		if bool(character.get("key", false)) and world.doors.has("front_door"):
			world.set_door("front_door", false)
			world.doors["front_door"]["locked"] = not bool(p.get("present", true))
			if name_ == "light_fire" or name_ == "evening":
				world.set_fire(true)
		world._sync_body(me, true)

	func _schedule() -> void:
		if scripted:
			return
		var active = _active()
		if active == null or active[0] == current:
			return
		current = active[0]
		if goal != null:                   # the day goes on: the routine's next part wins
			_end_goal("cancelled", "time for %s" % active[1], false)
		plan = _plans().get(active[1], {}).get("steps", []).duplicate(true)
		state = {}
		doing = active[1]
		routine = active[1]

	func do(steps: Array) -> void:
		# Script this person (scenarios): routines stop; these steps run in order. A model
		# hosting them is set aside: goals end, and their words are the templates'.
		if goal != null:
			_end_goal("cancelled", "a scenario is running", false)
		_answer_awaiting(true)
		scripted = true
		plan = steps.duplicate(true)
		state = {}
		doing = "scripted"

	func idle() -> bool:
		return plan.is_empty()

	# ---------------------------------------------------------------- ticking --
	func decide() -> Dictionary:
		var me = agent
		_schedule()
		_check_goal()
		for text in world.mind.poll(self):
			_queue(text, true)
		for entry in inbox:
			var speaker = entry[0]
			var text: String = entry[1]
			history.append([speaker.name if agent.known.has(speaker.id) else "someone", text])
			if talks and not silent_twin and _addressed(speaker, text):
				conversing[speaker.id] = world.tick
				_respond(speaker, text)
		inbox = []
		_answer_awaiting(false)
		if history.size() > 12:
			history = history.slice(history.size() - 12)
		var arriving: bool = not plan.is_empty() and plan[0][0] == "arrive"
		var action: Dictionary = _run() if (me.present or arriving) else {}
		if me.present and not me.asleep and not action.has("say"):
			var due = -1
			for i in replies.size():
				if replies[i][0] <= world.tick and (due < 0 or replies[i][0] < replies[due][0]):
					due = i
			if due >= 0:
				action["say"] = replies[due][1]
				history.append([me.name, replies[due][1]])
				replies.remove_at(due)
		return action

	func after_tick() -> void:
		var me = agent
		if hosted:                         # what they sensed, for their runner
			sensed_events.append_array(me.events)
			sensed_heard.append_array(me.heard)
			sensed_sounds.merge(me.sounds, true)
			if sensed_events.size() > 200:
				sensed_events = sensed_events.slice(sensed_events.size() - 200)
			if sensed_heard.size() > 200:
				sensed_heard = sensed_heard.slice(sensed_heard.size() - 200)
		me.events = []
		me.heard = []
		me.sounds = {}
		if _after_put != null:
			var thing_id: String = _after_put[0]
			var target: String = _after_put[1]
			_after_put = null
			if world.things.has(thing_id):
				var t = world.things[thing_id]
				if me.holding == thing_id:
					var tries: int = _put_tries.get(thing_id, 0) + 1
					_put_tries[thing_id] = tries
					plan.push_front(["put", thing_id, target] if tries < 3 else ["drop"])
				else:
					_put_tries.erase(thing_id)
					var b = _truth(t)
					b["source"] = "did"
					beliefs[thing_id] = b
					if world.things.has(target) and world.things[target].lid:
						var kinds: Array = inside.get_or_add(target, [])
						if not kinds.has(t.kind):
							kinds.append(t.kind)
		if me.present and (world.tick + stagger) % 5 == 0:
			look()

	# ------------------------------------------------------------------ steps --
	func _run() -> Dictionary:
		for _i in 8:
			if goal != null and plan.is_empty():
				_end_goal("done", "")      # the goal is done: the routine carries on
			if plan.is_empty():
				if not scripted:
					doing = "idle"
				return {}
			var step: Array = plan[0]
			var result: Array = _exec(step)
			var done: bool = result[0]
			var action = result[1]
			if done:
				if not plan.is_empty() and plan[0] == step:
					plan.pop_front()
				state = {}
			if action != null:
				return action
			if not done:
				return {}
		return {}

	func _exec(step: Array) -> Array:
		var kind: String = step[0]
		var me = agent
		match kind:
			"say":
				history.append([me.name, str(step[1])])
				return [true, {"say": str(step[1])}]
			"wait":
				var left: int = state.get_or_add("left", int(float(step[1]) / C.TICK_SECONDS))
				state["left"] = left - 1
				return [left <= 0, {} if left > 0 else null]
			"verb":
				return [true, {"verb": str(step[1]), "target": step[2] if step.size() > 2 else null}]
			"drop":
				return [true, {"verb": "drop"} if me.holding != null else null]
			"stand":
				return [true, {"verb": "stand"} if me.posture != "standing" else null]
			"look":
				look(TAU)
				return [true, null]
			"arrive":
				if not me.present:
					var g: Vector2 = world.layout.gate
					world._set_body_present(me, true)
					var spot: Vector2 = world.free_spot(g.x, g.y + 0.4, me.id)
					me.x = spot.x
					me.y = spot.y
					me.heading = PI / 2.0
					me.posture = "standing"
					me.seat = null
					me.seat_z = 0.0
					world._sync_body(me, true)
				return [true, null]
			"leave":
				return _leave()
			"rest":
				return _rest(str(step[1]))
			"give":
				return _give(str(step[1]), str(step[2]))
			"fidget":
				return _fidget(float(step[1]))
			"goto":
				return _goto(step[1])
			"face":
				return _face(step[1])
			"sit":
				return _sit(str(step[1]))
			"fetch":
				return _fetch(str(step[1]))
			"put":
				return _put(str(step[1]), str(step[2]) if step.size() > 2 else "")
			"open", "close":
				var target: String = str(step[1])
				var obj = world.resolve(me, target)
				if obj[0] == null:
					return [true, null]
				if not world.within_reach(me, obj[0], obj[1]):
					return _goto(target if world.furniture.has(target) or world.doors.has(target) else _point(target))
				return [true, {"verb": kind, "target": target}]
			"put_away":
				if me.holding != null and world.things.has(me.holding):
					var home: String = world.things[me.holding].home
					if home != "" and home != "floor":
						plan.pop_front()
						plan.push_front(["put", me.holding, home])
						return [false, null]
					return [true, {"verb": "drop"}]
				return [true, null]
			"fire":
				if not state.get("there", false):
					var r: Array = _goto("hearth")
					if not r[0]:
						return r
					state["there"] = true
				world.set_fire(bool(step[1]))
				world._noise("crackle" if bool(step[1]) else "hiss", world.furniture["hearth"]["center"].x,
					world.furniture["hearth"]["center"].y, 0.3, "")
				return [true, null]
			"unlock", "lock":
				if world.doors.has(str(step[1])):
					world.doors[str(step[1])]["locked"] = kind == "lock"
				return [true, null]
			"shut":
				var did: String = str(step[1])
				if world.doors.has(did) and bool(world.doors[did]["open"]):
					var obj2 = world.resolve(me, did)
					if not world.within_reach(me, "door", obj2[1]):
						return _goto(_point(did))
					return [true, {"verb": "close", "target": did}]
				return [true, null]
			"restock":
				world.restock()
				return [true, null]
			"screen":
				# API 2: put a film on in the living room, or turn off one's own.
				if world.activities != null:
					world.activities.person_screen(me, str(step[1]))
				return [true, null]
			"tidy":
				var zone: String = world.layout.zone_at(Vector2(me.x, me.y))
				for tid in beliefs:
					var b: Dictionary = beliefs[tid]
					if b["where"] == null or not world.things.has(tid):
						continue
					var home2: String = world.things[tid].home
					if home2 == "" or home2 == "floor" or str(b["where"]) == home2 or b["zone"] != zone:
						continue
					if world.agents.has(str(b["where"])):
						continue
					plan.pop_front()
					plan.push_front(["put", tid, home2])
					return [false, null]
				return [true, null]
		return [true, null]

	# ---------------------------------------------------------------- hosting --
	func _respond(speaker, text: String) -> void:
		# Someone spoke to this person. Hosted (and no scenario running), their model gets
		# reply_grace_seconds to answer, and the template answers if it has not; a question
		# about what they are is always the owner's.
		var People = load("res://scripts/people.gd")
		var asks: bool = People.asks_nature(text)
		if hosted and not scripted and not asks:
			var fallback: String = world.mind.answer(self, speaker, text)
			var uid = _note_addressed(speaker, text, null)
			var grace = float(People.host_settings().get("reply_grace_seconds", 12.0))
			awaiting[uid] = {"fallback": fallback, "due": world.tick + maxi(1, int(grace / C.TICK_SECONDS))}
			return
		var reply: String = world.mind.reply(self, speaker, text)
		if reply != "":
			_queue(reply)
		if hosted:
			_note_addressed(speaker, text, "deflected" if asks else "template")

	func _note_addressed(speaker, text: String, answered) -> int:
		utterances += 1
		var known: bool = agent.known.has(speaker.id)
		addressed.append({"id": utterances, "speaker": speaker.name if known else "", "speaker_id": speaker.id,
			"text": text, "answered": answered, "tick": world.tick})
		if addressed.size() > 50:
			addressed = addressed.slice(addressed.size() - 50)
		return utterances

	func _answer_awaiting(all_: bool) -> void:
		# The model did not answer in time (or is set aside): the template's answer.
		var keys = awaiting.keys()
		keys.sort()
		for uid in keys:
			var e: Dictionary = awaiting[uid]
			if all_ or world.tick >= int(e["due"]):
				awaiting.erase(uid)
				if str(e["fallback"]) != "":
					_queue(str(e["fallback"]), true)

	func host(on: bool) -> void:
		if on and not hosted:
			sensed_events = []
			sensed_heard = []
			sensed_sounds = {}
		if not on:
			if goal != null:
				_end_goal("cancelled", "the runner let go")
			_answer_awaiting(true)
			addressed = []
			goal_events = []
		hosted = on

	func host_goal(g, say, reply_to = null) -> Array:
		# [accepted, what it became or why not]
		var me = agent
		var People = load("res://scripts/people.gd")
		if scripted:
			return [false, "a scenario is running: people follow its script"]
		if not me.present:
			return [false, "%s is not in the house" % me.name]
		if typeof(g) != TYPE_DICTIONARY or str(g.get("do", "")) == "":
			return [false, "a goal is {'do': ..., and its arguments}"]
		var do_ := str(g["do"])
		if do_ == "routine":
			if goal != null:
				_end_goal("done", "back to the routine")
			return [true, "back to the routine"]
		if me.asleep and do_ != "sleep":
			return [false, "%s is asleep" % me.name]
		if goal != null and JSON.stringify(goal["goal"], "", true) == JSON.stringify(g, "", true):
			return [true, "already doing that"]   # a model repeating itself: let it run
		var r: Array = expand_goal(g)
		if str(r[1]) != "":
			return [false, r[1]]
		var steps: Array = r[0]
		if say != null and str(say) != "" and do_ == "talk":
			steps.append(["say", People.guard(People._one_line(str(say)).left(300), me.name)[0]])
			if reply_to != null:
				awaiting.erase(int(reply_to))
		var saved = goal["saved"] if goal != null else [plan, routine]
		if goal != null:
			_end_goal("cancelled", "a new goal", false)
		var seconds = float(People.host_settings().get("goal_max_seconds", 600.0))
		goal = {"goal": g.duplicate(true), "started": world.tick, "saved": saved,
			"deadline": world.tick + int(seconds / C.TICK_SECONDS)}
		plan = steps
		state = {}
		doing = "goal:" + do_
		var names = []
		for st in steps:
			names.append(str(st[0]))
		return [true, " ".join(names)]

	func host_say(text: String, reply_to) -> Array:
		# [spoken, the line or why not, why it was guarded or ""]
		var me = agent
		var People = load("res://scripts/people.gd")
		if scripted:
			return [false, "a scenario is running: people follow its script", ""]
		if not me.present or me.asleep:
			return [false, "%s is %s" % [me.name, "asleep" if me.asleep else "not in the house"], ""]
		var line: String = People._one_line(text).left(300)
		if line == "":
			return [false, "nothing to say", ""]
		var g: Array = People.guard(line, me.name)
		line = g[0]
		if reply_to != null:
			var uid := int(reply_to)
			if not awaiting.has(uid):
				return [false, "too late: the template already answered", g[1]]
			awaiting.erase(uid)
		_queue(line, true)
		return [true, line, g[1]]

	func _check_goal() -> void:
		if goal != null and world.tick >= int(goal["deadline"]):
			_end_goal("cancelled", "it took too long")

	func _end_goal(status: String, why: String, restore: bool = true) -> void:
		var g = goal
		goal = null
		if g == null:
			return
		goal_events.append({"goal": g["goal"], "status": status, "why": why, "tick": world.tick})
		if goal_events.size() > 20:
			goal_events = goal_events.slice(goal_events.size() - 20)
		if restore and not scripted:
			plan = g["saved"][0]
			state = {}
			doing = g["saved"][1]
			if status == "done" and hosted:     # a moment for their model to choose again
				var linger = float(load("res://scripts/people.gd").host_settings().get("decide_every_seconds", 10.0))
				plan.push_front(["wait", linger])

	func observation() -> Dictionary:
		# What this person senses, egocentric like a being's observation: what their eyes see
		# now (their wide field) and everything heard, sounded and felt since the last one.
		var me = agent
		var seen: Array = world.perceive(me, C.PERSON_FIELD_OF_VIEW, C.PERSON_VERTICAL_VIEW, true) \
			if me.present and not me.asleep else []
		var touching = []
		if me.holding != null:
			touching.append(me.holding)
		if me.seat != null:
			touching.append(me.seat)
		for c in me.contacts:
			if not touching.has(c):
				touching.append(c)
		var body = {"position": [C.r4(me.x), C.r4(me.y), C.r4(me.base_z())], "heading": C.r4(C.wrap(me.heading)),
			"gaze": [C.r4(me.gaze_yaw), C.r4(me.gaze_pitch)], "posture": me.posture, "speed": C.r4(me.speed),
			"holding": me.holding, "touching": touching, "energy": 1.0, "rest": 1.0, "health": 1.0,
			"warmth": 0.5, "pain": 0.0, "asleep": me.asleep, "marks": []}
		var media = []
		if world.activities != null and me.present and not me.asleep:
			media = world.activities.media(me, seen)[0]
		var obs = {"agent": me.name, "tick": world.tick, "clock": C.r4(world.clock()), "day": world.day(),
			"seen": seen, "heard": sensed_heard, "sounds": sensed_sounds.values(), "body": body,
			"events": sensed_events, "view_size": 0, "media": media}
		sensed_heard = []
		sensed_events = []
		sensed_sounds = {}
		return obs

	func _belief_words(b: Dictionary) -> String:
		var where = str(b["where"])
		var zone = str(b["zone"])
		var room = "in the garden" if zone == "garden" else "in the " + zone
		if where == agent.id:
			return "right here with me"
		if world.agents.has(where):
			return "with " + world.agents[where].name
		if world.furniture.has(where):
			var k = str(world.furniture[where]["kind"])
			return ("in the sink " if k == "sink" else "on the " + k + " ") + room
		if world.things.has(where):
			return "in the %s %s" % [world.things[where].kind, room]
		return ("on the floor " + room) if zone != "garden" else "on the ground in the garden"

	func perception() -> Dictionary:
		# One message for the runner: the observation, and their own state: routine, goal,
		# what was said to them, and their beliefs (never the world's truth).
		var me = agent
		var list = []
		var ids = beliefs.keys()
		ids.sort()
		for tid in ids:
			var b: Dictionary = beliefs[tid]
			var e = {"thing": tid, "kind": world.things[tid].kind if world.things.has(tid) else str(tid),
				"source": b["source"], "tick": b["tick"], "zone": b["zone"]}
			if b["where"] == null:
				e["where"] = null
				e["words"] = "not where they last saw it"
			else:
				var holder = world.agents.get(str(b["where"]), null)
				e["where"] = holder.name if holder != null else b["where"]
				e["words"] = _belief_words(b)
			list.append(e)
		var inside_out = {}
		for k in inside:
			inside_out[k] = inside[k].duplicate()
		var pending = awaiting.keys()
		pending.sort()
		var out = {"name": me.name, "present": me.present, "asleep": me.asleep, "scripted": scripted,
			"hosted": hosted, "routine": routine, "doing": doing,
			"room": world.layout.zone_at(Vector2(me.x, me.y)) if me.present else "away",
			"goal": goal["goal"].duplicate(true) if goal != null else null,
			"goal_events": goal_events.duplicate(true), "addressed": addressed.duplicate(true),
			"awaiting": pending, "beliefs": list, "inside": inside_out}
		goal_events = []
		addressed = []
		return {"observation": observation(), "person": out}

	# ---------------------------------------------------- goals a model chooses --
	static func _norm(text) -> String:
		return " ".join(str(text).strip_edges().to_lower().replace("_", " ").replace("-", " ").split(" ", false))

	func _visible() -> Dictionary:
		var out = {}
		if not agent.present or agent.asleep:
			return out
		for s in world.perceive(agent, C.PERSON_FIELD_OF_VIEW, C.PERSON_VERTICAL_VIEW, false):
			out[s["id"]] = true
		return out

	func _place_named(raw) -> String:
		var name_ := _norm(raw)
		for zone in world.layout.zone_waypoints:
			var wps: Array = world.layout.zone_waypoints[zone]
			if name_ == _norm(zone) and not wps.is_empty():
				return str(wps[0])
		var aliases = {"living": "living", "lounge": "living", "outside": "porch", "garden": "porch"}
		if aliases.has(name_):
			return aliases[name_]
		for wp in world.layout.waypoints:
			if name_ == _norm(wp) and not HIDDEN_PLACES.has(wp):
				return str(wp)
		for fid in world.furniture:
			if name_ == _norm(fid) or name_ == _norm(world.furniture[fid]["kind"]):
				return str(fid)
		return ""

	func _thing_named(raw) -> String:
		var name_ := _norm(raw)
		for tid in world.things:
			if name_ == _norm(tid):
				return str(tid)
		for tid in world.things:
			var k := _norm(world.things[tid].kind)
			if name_ == k or name_ == k + "s" or (name_.ends_with("s") and name_.trim_suffix("s") == k):
				return str(tid)
		return ""

	func _agent_named(raw):
		var name_ := _norm(raw)
		for a in world.agents.values():
			if (name_ == _norm(a.name) or name_ == _norm(a.id)) and a.present:
				return a
		return null

	func resolve_arg(kind: String, raw) -> Array:
		# [value, ""] or [null, why not] for one goal argument of a type.
		var me = agent
		match kind:
			"seconds":
				var text := str(raw)
				if not text.is_valid_float():
					return [null, "%s is not a number of seconds" % text]
				var most = float(load("res://scripts/people.gd").host_settings().get("goal_max_seconds", 600.0))
				return [clampf(text.to_float(), 1.0, most), ""]
			"place":
				var found_place := _place_named(raw)
				if found_place != "":
					return [found_place, ""]
				return [null, "there is no place called '%s' here" % str(raw)]
			"thing":
				var found_thing := _thing_named(raw)
				if found_thing != "":
					return [found_thing, ""]
				return [null, "there is no '%s' in the house" % str(raw)]
			"holder":
				if _norm(raw) == "floor":
					return ["floor", ""]
				for fid in world.furniture:
					var f: Dictionary = world.furniture[fid]
					if _norm(raw) == _norm(fid) or _norm(raw) == _norm(f["kind"]):
						if f.get("surface", null) == null and not bool(f.get("drink", false)) and not bool(f.get("stove", false)):
							return [null, "you cannot put things on the %s" % f["kind"]]
						return [str(fid), ""]
				var t := _thing_named(raw)
				if t != "" and world.things[t].container:
					return [t, ""]
				return [null, "you cannot put things on or in '%s'" % str(raw)]
			"person":
				var other = _agent_named(raw)
				if other == null:
					return [null, "'%s' is not here" % str(raw)]
				if other == me:
					return [null, "that is you"]
				if not _visible().has(other.id):
					return [null, "you cannot see %s from here" % (other.name if me.known.has(other.id) else "them")]
				return [other.id, ""]
			"openable":
				var n := _norm(raw).replace(" ", "_")
				if world.doors.has(n):
					return [n, ""]
				if world.doors.has(n + "_door"):
					return [n + "_door", ""]
				var t2 := _thing_named(raw)
				if t2 != "" and world.things[t2].lid:
					return [t2, ""]
				return [null, "'%s' is not a door or a box that opens" % str(raw)]
			"seat":
				for fid in world.furniture:
					var f2: Dictionary = world.furniture[fid]
					if (_norm(raw) == _norm(fid) or _norm(raw) == _norm(f2["kind"])) and \
							(f2.get("seat", null) != null or f2.get("bed", null) != null):
						return [str(fid), ""]
				return [null, "you cannot sit on '%s'" % str(raw)]
			"target":
				var other2 = _agent_named(raw)
				if other2 != null and other2 != me:
					return resolve_arg("person", raw)
				var t3 := _thing_named(raw)
				if t3 != "":
					if _visible().has(t3):
						return [t3, ""]
					return [null, "you do not see the %s from here" % world.things[t3].kind]
				var p := _place_named(raw)
				if p != "":
					return [p, ""]
				return [null, "nothing called '%s' here" % str(raw)]
		return [null, "unknown argument type %s" % kind]

	func expand_goal(g: Dictionary) -> Array:
		# [steps, ""] or [[], why not]: a goal the model chose, as this person's own steps.
		var menu: Dictionary = load("res://scripts/people.gd").goals()
		var do_ := str(g.get("do", ""))
		if not menu.has(do_):
			return [[], "unknown goal '%s'; one of: %s" % [do_, ", ".join(menu.keys())]]
		var spec: Dictionary = menu[do_]
		var values = {}
		var args: Dictionary = spec.get("args", {})
		for arg in args:
			var parts: PackedStringArray = str(args[arg]).split("=", true, 1)
			var kind: String = parts[0]
			var raw = g.get(arg, null)
			if raw == null or str(raw) == "":
				if parts.size() < 2:
					return [[], "%s needs '%s' (a %s)" % [do_, arg, kind]]
				raw = parts[1]
			var r: Array = resolve_arg(kind, raw)
			if str(r[1]) != "":
				return [[], "%s: %s" % [do_, r[1]]]
			values[arg] = r[0]
		var steps = []
		for raw_step in spec.get("steps", []):
			var step = []
			for item in raw_step:
				var v = item
				if item is String and item.begins_with("$"):
					v = values[item.substr(1)]
				elif item is String and item.begins_with("@"):
					v = character.get(item.substr(1), null)
					if v == null or str(v) == "":
						return [[], "%s: %s has no %s in this house" % [do_, agent.name, item.substr(1)]]
				step.append(v)
			steps.append(step)
		return [steps, ""]

	func _rest(furn: String) -> Array:
		# Lie down in their own bed and sleep; woken, they stay awake while someone talks to
		# them, then sleep again. Never done: the routine's next part ends it.
		var me = agent
		if me.asleep or not world.furniture.has(furn):
			return [false, {}]
		if me.seat == furn and me.posture == "lying":
			var awake: int = int(state.get("awake", 0)) + 1
			state["awake"] = awake
			var recent = -10000
			for t in conversing.values():
				recent = maxi(recent, int(t))
			if awake >= 150 and world.tick - recent >= 150:
				state["awake"] = 0
				return [false, {"verb": "sleep"}]
			return [false, {}]
		if world.tick < int(state.get("retry", 0)):
			return [false, {}]
		if me.posture != "standing" and me.seat != furn:
			return [false, {"verb": "stand"}]
		var r: Array = _goto(furn)
		if not r[0]:
			return r
		var f: Array = _face(world.furniture[furn]["center"])
		if not f[0]:
			return f
		state = {"retry": world.tick + 50}
		return [false, {"verb": "lie", "target": furn}]

	func _give(thing_id: String, to: String) -> Array:
		# Take what they hold to someone and hand it over.
		var me = agent
		if me.holding != thing_id:
			return [true, null]
		var other = world.agent(to)
		if other == null or not other.present or other == me:
			return [true, null]
		if not world.within_reach(me, "agent", other):
			var tries: int = int(state.get("tries", 0))
			if tries > 6:
				return [true, null]
			var r: Array = _goto(to)
			if not r[0]:
				return r
			state = {"tries": tries + 1}
			if not world.within_reach(me, "agent", other):
				return [false, null]
		var f: Array = _face(to)
		if not f[0]:
			return f
		return [true, {"verb": "put", "target": other.id}]

	func _fidget(seconds: float) -> Array:
		# Moving on its own: small turns, a step now and then, a wave; never in step with
		# anyone else (the look-alike's way of standing about).
		var me = agent
		var left: int = state.get_or_add("left", int(seconds / C.TICK_SECONDS))
		state["left"] = left - 1
		if left <= 0:
			return [true, null]
		var home: Array = state.get_or_add("home", [me.x, me.y, me.heading])
		if left % 8 == 0:
			state["turn"] = rng.randf_range(-0.5, 0.5)
			state["step"] = [0.0, 0.0, 0.3, -0.3][rng.randi_range(0, 3)]
		if rng.randf() < 0.02:
			return [false, {"verb": "wave"}]
		var turn: float = state.get("turn", 0.0)
		var drift = C.wrap(me.heading - float(home[2]))
		if absf(drift) > 0.6:
			turn = -0.5 if drift > 0.0 else 0.5
		var stp: float = state.get("step", 0.0)
		if Vector2(me.x - float(home[0]), me.y - float(home[1])).length() > 0.5:
			stp = 0.0
			var want = atan2(float(home[1]) - me.y, float(home[0]) - me.x)
			if absf(C.wrap(want - me.heading)) < 0.5:
				stp = 0.3
		return [false, {"turn": turn, "forward": stp}]

	func _leave() -> Array:
		var me = agent
		if me.holding != null:
			return [false, {"verb": "drop"}]
		var r: Array = _goto("gate")
		if not r[0]:
			return r
		world._set_body_present(me, false)
		me.posture = "standing"
		me.seat = null
		return [true, null]

	func _sit(furn: String) -> Array:
		var me = agent
		if me.seat == furn:
			return [true, null]
		for other in world.agents.values():
			if other != me and other.present and other.seat == furn:
				return [true, null]
		var r: Array = _goto(furn)
		if not r[0]:
			return r
		return [true, {"verb": "sit", "target": furn}]

	func _point(target) -> Vector2:
		if target is Vector2:
			return target
		if target is Array:
			return Vector2(float(target[0]), float(target[1]))
		var t = str(target)
		if world.layout.waypoints.has(t):
			return world.layout.waypoints[t]
		if world.furniture.has(t):
			var ap = world.furniture[t].get("approach", null)
			return Vector2(float(ap[0]), float(ap[1])) if ap != null else world.furniture[t]["center"]
		if world.doors.has(t):
			var d: Dictionary = world.doors[t]
			var mid: Vector2 = (d["a"] + d["b"]) * 0.5
			var hall = Vector2(6.0, mid.y if absf(d["a"].y - d["b"].y) > 0.01 else 0.6)
			return mid + (hall - mid).normalized() * 0.6 if hall.distance_to(mid) > 0.01 else mid
		if world.things.has(t):
			var p: Vector3 = world.thing_position(world.things[t])
			return Vector2(p.x, p.y)
		var a = world.agent(t)
		if a != null:
			return Vector2(a.x, a.y)
		return Vector2(agent.x, agent.y)

	func _face(target) -> Array:
		var me = agent
		var p = _point(target)
		var want = atan2(p.y - me.y, p.x - me.x)
		var delta = C.wrap(want - me.heading)
		if absf(delta) < 0.1:
			return [true, null]
		return [false, {"turn": clampf(delta / (C.TURN_RATE * C.TICK_SECONDS), -1.0, 1.0)}]

	func stand_near(x: float, y: float) -> Vector2:
		var me = agent
		var best = Vector2(x, y)
		var best_d = INF
		for radius in [0.55, 0.75, 0.95]:
			for k in 12:
				var a = k * PI / 6.0
				var px: float = x + radius * cos(a)
				var py: float = y + radius * sin(a)
				if not world.body_fits(px, py, me.radius + 0.02, me.id):
					continue
				if not world.segment_hits(Vector2(px, py), Vector2(x, y), 1.0, C.L_PARTITIONS).is_empty():
					continue
				var d = Vector2(px - me.x, py - me.y).length()
				if d < best_d:
					best_d = d
					best = Vector2(px, py)
			if best_d < INF:
				return best
		return world.free_spot(x, y, me.id)

	func route(tx: float, ty: float) -> Array:
		var me = agent
		var here: String = world.layout.zone_at(Vector2(me.x, me.y))
		var there: String = world.layout.zone_at(Vector2(tx, ty))
		if here == there and world.path_clear(me.x, me.y, tx, ty, me.radius * 0.9, me.id):
			return [Vector2(tx, ty)]
		var start = _nearest_waypoint(me.x, me.y, here)
		var goal = _nearest_waypoint(tx, ty, there)
		var points = []
		for name_ in world.layout.shortest(start, goal):
			points.append(world.layout.waypoints[name_])
		points.append(Vector2(tx, ty))
		return points

	func _nearest_waypoint(x: float, y: float, zone: String) -> String:
		var names: Array = world.layout.zone_waypoints.get(zone, [])
		if names.is_empty():
			names = world.layout.waypoints.keys()
		var clear = []
		for n in names:
			var w: Vector2 = world.layout.waypoints[n]
			if world.path_clear(x, y, w.x, w.y, agent.radius * 0.9, agent.id):
				clear.append(n)
		if not clear.is_empty():
			names = clear
		var best: String = names[0]
		for n in names:
			if (world.layout.waypoints[n] as Vector2).distance_to(Vector2(x, y)) < (world.layout.waypoints[best] as Vector2).distance_to(Vector2(x, y)):
				best = n
		return best

	func _goto(target) -> Array:
		var me = agent
		if me.posture != "standing":
			return [false, {"verb": "stand"}]
		if not state.has("route"):
			var p: Vector2
			if target is String and world.things.has(target):
				var tp: Vector3 = world.thing_position(world.things[target])
				p = stand_near(tp.x, tp.y)
			else:
				p = _point(target)
				if target is String and world.agent(target) != null:
					p = stand_near(p.x, p.y)
			state["route"] = route(p.x, p.y)
			state["stuck"] = 0
			state["last"] = Vector2(me.x, me.y)
		var r: Array = state["route"]
		while not r.is_empty() and (r[0] as Vector2).distance_to(Vector2(me.x, me.y)) < 0.25:
			r.pop_front()
		if r.is_empty():
			state.erase("route")
			return [true, null]
		var next: Vector2 = r[0]
		for hit in world.segment_hits(Vector2(me.x, me.y), next, 1.0, C.L_PARTITIONS):
			if hit["kind"] != "door" or not world.doors.has(hit["id"]):
				continue
			var door: Dictionary = world.doors[hit["id"]]
			if bool(door["open"]):
				continue
			if world.reach(me, "door", door).x <= 1.0:
				if bool(door["locked"]):
					if not bool(character.get("key", false)):
						_queue("The door is locked.", true)
						state.erase("route")
						return [true, null]
					door["locked"] = false
				return [false, {"verb": "open", "target": door["id"]}]
		var moved = Vector2(me.x, me.y).distance_to(state["last"])
		state["last"] = Vector2(me.x, me.y)
		state["stuck"] = 0 if moved > 0.02 else int(state["stuck"]) + 1
		if state["stuck"] == 40 and r.size() > 1:
			r.pop_front()
		if state["stuck"] >= 100:
			var spot: Vector2 = world.free_spot(next.x, next.y, me.id)
			me.x = spot.x
			me.y = spot.y
			world._sync_body(me, true)
			state["stuck"] = 0
			r.pop_front()
			return [false, {}]
		var want = atan2(next.y - me.y, next.x - me.x)
		var delta = C.wrap(want - me.heading)
		var turn = clampf(delta / (C.TURN_RATE * C.TICK_SECONDS), -1.0, 1.0)
		var distance = next.distance_to(Vector2(me.x, me.y))
		var pace: float = float(character.get("speed", 1.2)) / C.WALK_SPEED
		var forward = 0.0
		if absf(delta) < 0.7:
			forward = minf(pace, distance / (C.WALK_SPEED * C.TICK_SECONDS)) * cos(delta)
		return [false, {"forward": forward, "turn": turn}]

	func _fetch(thing_id: String) -> Array:
		var me = agent
		if me.holding == thing_id:
			return [true, null]
		var t = world.things.get(thing_id, null)
		if not state.has("mode"):
			state["mode"] = "go"
			state["searched"] = []
			state["first_look"] = null
		var belief = where_is(thing_id)
		var kind: String = t.kind if t != null else thing_id
		if state["mode"] == "go":
			if belief == null:
				if state["first_look"] != null:
					_queue("Hm, the %s isn't where I thought." % kind)
				state["mode"] = "search"
				return [false, null]
			if world.agents.has(str(belief["where"])) and str(belief["where"]) != me.id:
				_queue("%s has the %s." % [world.agents[str(belief["where"])].name, kind])
				return [true, null]
			if state["first_look"] == null:
				state["first_look"] = [belief["where"], belief["zone"]]
			var key = "%s|%.2f|%.2f" % [belief["where"], belief["x"], belief["y"]]
			if state.get("goal", "") != key:
				state["goal"] = key
				state["spot"] = stand_near(belief["x"], belief["y"])
				state.erase("route")
			var r: Array = _goto(state["spot"])
			if not r[0]:
				return r
			look()
			belief = where_is(thing_id)
			if t != null and belief != null and world.within_reach(me, "thing", t) and t.held_by == null \
					and world.resolve(me, thing_id)[0] != null:
				return [true, {"verb": "grab", "target": thing_id}]
			if t != null and belief != null and world.things.has(str(t.on)) and not world.things[str(t.on)].open:
				return [false, {"verb": "open", "target": str(t.on)}]
			if belief == null:
				_queue("Hm, the %s isn't where I thought." % kind)
				state["mode"] = "search"
				state.erase("route")
				state.erase("goal")
			return [false, null]
		var searched: Array = state["searched"]
		if belief != null:
			state["mode"] = "go"
			state.erase("route")
			state.erase("goal")
			return [false, null]
		for zone in SEARCH_ORDER:
			if searched.has(zone):
				continue
			var wp: Array = world.layout.zone_waypoints.get(zone, [])
			if wp.is_empty():
				searched.append(zone)
				continue
			var r2: Array = _goto(wp[0])
			if not r2[0]:
				return r2
			look(TAU)
			searched.append(zone)
			state.erase("route")
			return [false, {}]
		_queue("I can't find the %s." % kind)
		return [true, null]

	func _put(thing_id: String, target: String) -> Array:
		var me = agent
		if target == "":
			target = thing_id
			thing_id = str(me.holding)
		if me.holding != thing_id:
			if state.get("fetched", false):
				return [true, null]
			var r: Array = _fetch(thing_id)
			if r[0] and me.holding != thing_id and r[1] == null:
				return [true, null]
			if r[0]:
				state.erase("mode")
			return [false, r[1]] if r[1] != null else [false, null]
		state["fetched"] = true
		var dest = world.resolve(me, target)
		if dest[0] == null:
			return [true, {"verb": "drop"}]
		if dest[0] == "thing" and dest[1].lid and not dest[1].open:
			if world.within_reach(me, "thing", dest[1]):
				return [false, {"verb": "open", "target": target}]
		if not world.within_reach(me, dest[0], dest[1]):
			var spot = state.get("put_spot", null)
			if spot == null:
				if dest[0] == "thing":
					var tp: Vector3 = world.thing_position(dest[1])
					spot = stand_near(tp.x, tp.y)
				else:
					spot = _point(target)
				state["put_spot"] = spot
			var r3: Array = _goto(spot)
			if not r3[0]:
				return r3
			state.erase("put_spot")
			if not world.within_reach(me, dest[0], dest[1]):
				var f = _face(target)
				if not f[0]:
					return f
		_after_put = [thing_id, target]
		return [true, {"verb": "put", "target": target}]


# ------------------------------------------------------------------ how people speak --
static func describe_where(world, person, b: Dictionary) -> String:
	var where = str(b["where"])
	if world.agents.has(where):
		return "I have it" if where == person.agent.id else "%s has it" % world.agents[where].name
	if world.furniture.has(where):
		var k = str(world.furniture[where]["kind"])
		return ("in the " if k == "sink" else "on the ") + k
	if world.things.has(where):
		return "in the " + str(world.things[where].kind)
	var kinds = {}
	for spec in world.layout.things:
		kinds[spec["id"]] = spec["kind"]
	if kinds.has(where):
		return "in the " + str(kinds[where])
	return "on the floor in the " + str(b["zone"])
