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
extends RefCounted

const C = preload("res://scripts/consts.gd")

const SEARCH_ORDER := ["living room", "kitchen", "study", "bedroom", "hall", "garden"]

static var _data: Dictionary = {}


static func data() -> Dictionary:
	if _data.is_empty():
		var parsed = JSON.parse_string(FileAccess.get_file_as_string("res://data/people.json"))
		_data = parsed if typeof(parsed) == TYPE_DICTIONARY else {"household": [], "plans": {}}
	return _data


static func household() -> Array:
	return data().get("household", [])


static func plans() -> Dictionary:
	return data().get("plans", {})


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
	var _after_put = null
	var _put_tries: Dictionary = {}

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
			var spot: Vector2 = world.free_spot(wp.x, wp.y, me.id)
			me.x = spot.x
			me.y = spot.y
			plan = []
			for step in p.get("steps", []):
				if step[0] != "arrive":
					plan.append(step)
		doing = name_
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
		plan = _plans().get(active[1], {}).get("steps", []).duplicate(true)
		state = {}
		doing = active[1]

	func do(steps: Array) -> void:
		# Script this person (scenarios): routines stop; these steps run in order.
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
		for text in world.mind.poll(self):
			_queue(text, true)
		for entry in inbox:
			var speaker = entry[0]
			var text: String = entry[1]
			history.append([speaker.name if agent.known.has(speaker.id) else "someone", text])
			if talks and not silent_twin and _addressed(speaker, text):
				conversing[speaker.id] = world.tick
				var reply: String = world.mind.reply(self, speaker, text)
				if reply != "":
					_queue(reply)
		inbox = []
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
