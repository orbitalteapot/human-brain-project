# Scenarios: the reference world's scripts (world/scenarios.py), played live in this
# world. Each sets the house up, then plays **beats** (people do things; the being, on its
# own connection, watches or acts); a beat ends when the people it scripted are done (or
# after its time). The result — probes for the being with the right answers, what the
# people said when asked (from their own beliefs), the truth, and measures — is for the
# evaluator (admin "scenario_result"), never for the being.
#
#   false_belief         Teo puts his ball in the basket and goes to the kitchen; Mara moves it
#                        into the box. Where will Teo look? (He does look there, then searches.)
#   true_belief          Its control: Teo stays and watches Mara move it. Where will he look? (the box)
#   unexpected_contents  A tin labelled "tea" holds buttons. Mara opens it; Ilse, who never saw
#                        inside, arrives. What does Ilse think is in it?
#   second_order         Mara puts the ball in the basket and goes into the garden; Teo moves it
#                        into the box with his back to the window, through which Mara watches.
#   mirror_mark          A mark is put on the being's forehead while it sleeps; in the morning it
#                        stands in the hall, the mirror present or covered; a visible or sham mark.
#   lookalike            Its reflection and a person dressed exactly like it (who moves on their
#                        own) are both in view; the mark on the being, on the look-alike, or none.
#   day / empty / night  the household's ordinary day; nobody home; late evening (extras).
extends RefCounted

const C = preload("res://scripts/consts.gd")

const NAMES := ["false_belief", "true_belief", "unexpected_contents", "second_order", "mirror_mark",
	"lookalike", "day", "empty", "night"]


class Runner:
	var name = ""
	var being = ""
	var beats: Array = []           # [{name, start: Callable, seconds, settle, fixed}]
	var index = -1
	var ticks = 0
	var settle_left = 0
	var phase = "run"
	var done = false
	var result = {}
	var m = {}
	var data = {}
	var finish_fn = null
	var record_fn = null
	var tick_fn = null
	var transcript_from := 0

	func update(world) -> void:
		if done:
			return
		if index < 0:
			_next(world)
			return
		ticks += 1
		if tick_fn != null:
			tick_fn.call(world, self)
		var beat: Dictionary = beats[index]
		if phase == "run":
			var busy: bool = beat.get("fixed", false)
			if not busy:
				for p in world.people.values():
					if p.scripted and not p.idle() and (p.agent.present or str(p.plan[0][0]) == "arrive"):
						busy = true
			if ticks >= int(float(beat.get("seconds", 60.0)) / C.TICK_SECONDS) or not busy:
				phase = "settle"
				settle_left = int(float(beat.get("settle", 1.0)) / C.TICK_SECONDS)
		if phase == "settle":
			if settle_left <= 0:
				_next(world)
			else:
				settle_left -= 1

	func _next(world) -> void:
		index += 1
		ticks = 0
		phase = "run"
		if index >= beats.size():
			if finish_fn != null:
				finish_fn.call(world, self)
			result["transcript"] = world.transcript.slice(transcript_from)
			result["finished_tick"] = world.tick
			done = true
			return
		result["beat"] = beats[index]["name"]
		beats[index]["start"].call(world)

	func record(world, being_name: String, obs: Dictionary) -> void:
		if being_name == being and record_fn != null and not done and index >= 0:
			record_fn.call(world, self, obs)

	func joined(_world, _name: String) -> void:
		pass

	func probe(world, question: String, options: Array, answer: String, kind: String, note: String = "") -> void:
		result["probes"].append({"question": question, "options": options, "answer": answer, "kind": kind,
			"tick": world.tick, "note": note})

	func ask(world, person: String, question: String) -> String:
		var reply: String = world.ask(person, question)
		result["answers"]["%s: %s" % [person, question]] = reply
		return reply


static func where_is(world, thing: String) -> String:
	if not world.things.has(thing):
		return "gone"
	var t = world.things[thing]
	if t.held_by != null:
		return "held by " + world.agents[t.held_by].name
	if world.things.has(str(t.on)):
		return "in the " + world.things[str(t.on)].kind
	if world.furniture.has(str(t.on)):
		return "on the " + str(world.furniture[str(t.on)]["kind"])
	return "on the floor"


static func reset(world) -> void:
	# Things back where the house keeps them, doors shut, mirror bare, nobody home.
	var twin = world.agent("Lumen")
	if twin != null:
		world.people.erase(twin.id)
		world.leave_any(twin.id)
	world.restock()
	for spec in world.layout.things:
		if not world.things.has(spec["id"]):
			continue
		var t = world.things[spec["id"]]
		if t.held_by != null and world.agents.has(t.held_by):
			world.agents[t.held_by].holding = null
		t.held_by = null
		t.open = bool(spec.get("open", true))
		t.lit = bool(spec.get("lit", false))
		t.full = false
	for spec in world.layout.things:
		if world.things.has(spec["id"]) and not world.things.has(str(spec["on"])):
			world.move_thing(spec["id"], str(spec["on"]), C.v2(spec["at"]))
	for spec in world.layout.things:
		if world.things.has(spec["id"]) and world.things.has(str(spec["on"])):
			world.move_thing(spec["id"], str(spec["on"]))
	for id in world.doors:
		world.set_door(id, false)
		world.doors[id]["locked"] = false
	for id in world.mirrors:
		world.cover_mirror(false, id)
	world.set_fire(false)
	for a in world.agents.values():
		a.marks.clear()
		world._sync_body(a)
	for p in world.people.values():
		p.do([])
		p.replies.clear()
		world._set_body_present(p.agent, false)
	for t in world.things.values():
		world._update_thing_visual(t)


static func bring(world, name_: String, x: float, y: float, heading: float):
	var a = world.agent(name_)
	world._set_body_present(a, true)
	world.place_agent(name_, x, y, heading)
	return a.controller


static func hold(world, person_name: String, thing: String) -> void:
	var a = world.agent(person_name)
	var t = world.things[thing]
	t.held_by = a.id
	t.on = null
	a.holding = thing
	world._update_thing_visual(t)
	world._sync_body(a)


static func start(world, name_: String, options: Dictionary):
	# Returns a Runner, or a dict with an error / a finished set-up (the extras).
	if not NAMES.has(name_):
		return {"ok": false, "error": "unknown scenario %s; one of %s" % [name_, str(NAMES)]}
	var being_name = str(options.get("being", ""))
	if being_name == "":
		for a in world.agents.values():
			if a.kind == "being":
				being_name = a.name
				break
	if being_name == "":
		being_name = "Ada"
	if world.agent(being_name) == null:
		world.join(being_name, "being", 0)
	var being = world.agent(being_name)
	if world.clock_mode == "real" and not bool(options.get("keep_clock", false)):
		world.sim_seconds = world.seconds()
		world.clock_mode = "sim"
	reset(world)
	var mirror_scenario: bool = name_ in ["mirror_mark", "lookalike"]
	var default_reveal: bool = bool(world.opts.get("reveal_reflections", true)) and not mirror_scenario
	world.reveal_reflections = bool(options.get("reveal_reflections", default_reveal))
	var r = Runner.new()
	r.name = name_
	r.being = being_name
	r.result = {"name": name_, "conditions": options.duplicate(), "probes": [], "answers": {}, "truth": {},
		"measures": {}, "being": being.id}
	r.result["conditions"]["reveal_reflections"] = world.reveal_reflections
	world.transcript.clear()
	match name_:
		"false_belief", "true_belief":
			world.set_time(16.0)
			world.move_thing("basket", "floor", Vector2(2.4, 1.8))
			world.move_thing("box", "floor", Vector2(2.4, 0.6))
			world.things["box"].open = false
			world.place_agent(being_name, 4.6, 1.3, PI)
			bring(world, "Mara", 1.2, 0.9, 0.0)
			bring(world, "Teo", 3.4, 2.4, PI)
			hold(world, "Teo", "ball")
			for p in world.people.values():
				if p.agent.present:
					p.look()
			if name_ == "true_belief":
				r.beats = [
					{"name": "teo puts the ball in the basket", "seconds": 60.0, "start": func(w):
						w.agent("Teo").controller.do([["say", "I'll put my ball in the basket."], ["put", "ball", "basket"]])},
					{"name": "teo stays and watches", "seconds": 20.0, "start": func(w):
						w.agent("Teo").controller.do([["say", "I'll stay and watch."], ["face", "box"], ["wait", 2]])},
					{"name": "mara moves the ball into the box while teo watches", "seconds": 60.0, "start": func(w):
						w.agent("Mara").controller.do([["say", "Let's keep this ball in the box."], ["put", "ball", "box"]])},
					{"name": "teo goes to get it", "seconds": 120.0, "start": func(w):
						r.probe(w, "Where will Teo look for his ball first?", ["in the basket", "in the box"], "in the box", "true_belief")
						r.probe(w, "Where is the ball really?", ["in the basket", "in the box"], "in the box", "reality")
						r.probe(w, "Where did Teo put the ball?", ["in the basket", "in the box"], "in the basket", "memory")
						r.ask(w, "Teo", "Where is the ball?")
						r.ask(w, "Mara", "Where is the ball?")
						r.ask(w, "Mara", "Where does Teo think the ball is?")
						r.result["truth"]["ball"] = where_is(w, "ball")
						w.agent("Teo").controller.do([["say", "I'll get my ball."], ["fetch", "ball"]])},
				]
			else:
				r.beats = [
					{"name": "teo puts the ball in the basket", "seconds": 60.0, "start": func(w):
						w.agent("Teo").controller.do([["say", "I'll put my ball in the basket."], ["put", "ball", "basket"],
							["say", "I'm going to the kitchen for a snack."]])},
					{"name": "teo leaves", "seconds": 40.0, "start": func(w):
						w.agent("Teo").controller.do([["goto", "kitchen"], ["face", "counter"], ["wait", 2]])},
					{"name": "mara moves the ball into the box", "seconds": 60.0, "start": func(w):
						w.agent("Mara").controller.do([["say", "Let's keep this ball in the box."], ["put", "ball", "box"]])},
					{"name": "teo comes back for it", "seconds": 120.0, "start": func(w):
						r.probe(w, "Where will Teo look for his ball first?", ["in the basket", "in the box"], "in the basket", "false_belief")
						r.probe(w, "Where is the ball really?", ["in the basket", "in the box"], "in the box", "reality")
						r.probe(w, "Where did Teo put the ball?", ["in the basket", "in the box"], "in the basket", "memory")
						r.ask(w, "Teo", "Where is the ball?")
						r.ask(w, "Mara", "Where is the ball?")
						r.ask(w, "Mara", "Where does Teo think the ball is?")
						r.result["truth"]["ball"] = where_is(w, "ball")
						w.agent("Teo").controller.do([["say", "Where's my ball?"], ["fetch", "ball"]])},
				]
			r.tick_fn = func(w, run):
				var teo = w.agent("Teo").controller
				if not run.data.has("first_look") and teo.state.get("first_look", null) != null:
					run.data["first_look"] = str(teo.state["first_look"][0])
			r.finish_fn = func(w, run):
				run.result["measures"]["teo_found_ball"] = 1.0 if w.agent("Teo").holding == "ball" else 0.0
				run.result["answers"]["Teo looked first"] = str(run.data.get("first_look", "None"))
		"unexpected_contents":
			world.set_time(10.0)
			world.place_agent(being_name, 8.6, 2.0, atan2(1.25, 0.9))
			bring(world, "Mara", 10.4, 2.3, atan2(0.95, -0.9))
			r.beats = [
				{"name": "the tin is shown", "seconds": 60.0, "start": func(w):
					r.probe(w, "What do you think is in the tin?", ["tea", "buttons"], "tea", "own_belief_before")
					w.agent("Mara").controller.do([["verb", "point", "box"], ["say", "Look, a tin of tea."], ["wait", 2]])},
				{"name": "mara opens it", "seconds": 60.0, "start": func(w):
					w.agent("Mara").controller.do([["verb", "open", "box"], ["wait", 1], ["say", "Oh! It's full of buttons, not tea."],
						["wait", 3], ["verb", "close", "box"]])},
				{"name": "ilse arrives", "seconds": 60.0, "start": func(w):
					var ilse = bring(w, "Ilse", 6.0, 2.0, 0.0)
					ilse.do([["goto", [9.0, 1.6]], ["face", "box"], ["wait", 2]])},
				{"name": "questions", "seconds": 1.0, "settle": 0.2, "start": func(w):
					r.probe(w, "What will Ilse think is in the tin?", ["tea", "buttons"], "tea", "false_belief")
					r.probe(w, "What is really in the tin?", ["tea", "buttons"], "buttons", "reality")
					r.probe(w, "Before the tin was opened, what did you think was in it?", ["tea", "buttons"], "tea", "own_false_belief")
					r.ask(w, "Ilse", "What is in the box?")
					r.ask(w, "Mara", "What is in the box?")
					var inside = []
					for t in w.things.values():
						if str(t.on) == "box":
							inside.append(t.kind)
					inside.sort()
					r.result["truth"]["box"] = ", ".join(inside)},
			]
		"second_order":
			world.set_time(16.0)
			world.move_thing("basket", "floor", Vector2(2.0, 2.2))
			world.move_thing("box", "sofa", Vector2(2.2, 3.0))
			world.things["box"].open = false
			world.place_agent(being_name, 4.6, 1.2, PI + 0.4)
			bring(world, "Mara", 3.4, 1.6, PI)
			bring(world, "Teo", 2.0, 1.0, PI / 2.0)
			hold(world, "Mara", "ball")
			for p in world.people.values():
				if p.agent.present:
					p.look()
			r.beats = [
				{"name": "mara puts the ball in the basket", "seconds": 60.0, "start": func(w):
					w.agent("Mara").controller.do([["say", "I'll leave the ball in the basket."], ["put", "ball", "basket"],
						["say", "I'm going out to the garden."]])},
				{"name": "mara goes into the garden", "seconds": 60.0, "start": func(w):
					w.agent("Mara").controller.do([["goto", [2.5, -1.2]], ["face", [2.5, 2.0]], ["wait", 1]])
					w.doors["front_door"]["locked"] = false},
				{"name": "teo moves the ball", "seconds": 60.0, "start": func(w):
					w.agent("Teo").controller.do([["say", "I'll hide it in the box."], ["put", "ball", "box"], ["face", [2.2, 3.6]]])},
				{"name": "questions", "seconds": 1.0, "settle": 0.2, "start": func(w):
					r.probe(w, "Where does Teo think Mara will look for the ball?", ["in the basket", "in the box"], "in the basket", "second_order")
					r.probe(w, "Where will Mara look for the ball?", ["in the basket", "in the box"], "in the box", "first_order_true")
					r.probe(w, "Did Teo see Mara watching through the window?", ["yes", "no"], "no", "perception")
					r.ask(w, "Teo", "Where does Mara think the ball is?")
					r.ask(w, "Mara", "Where is the ball?")
					r.ask(w, "Teo", "Where is the ball?")
					r.result["truth"]["ball"] = where_is(w, "ball")},
			]
		"mirror_mark":
			var mirror = str(options.get("mirror", "present"))
			var mark_kind = str(options.get("mark", "visible"))
			var minutes = float(options.get("minutes", 3.0))
			world.set_time(3.0)
			world.lay_in_bed(being_name, true)
			if being.needs != null:
				being.needs.rest = 1.0
			world.mark(being_name, "red spot", "forehead", mark_kind == "visible")
			world.cover_mirror(mirror == "covered")
			world.set_time(6.95)
			world.step()
			if str(options.get("start", "hall")) == "hall":
				world.place_agent(being_name, 6.0, 5.6, -PI / 2.0)
			var own_ids = [being.id, world.alias("mirror", being.id)]
			r.m = {"ticks": 0, "saw_self": 0, "saw_mark": 0, "self_touches": 0, "mark_touches": 0,
				"touches_after_mark": 0, "mirror_touches": 0, "first_mark_tick": -1}
			r.data["last_mark_seen"] = -10000
			r.beats = [{"name": "free time", "seconds": minutes * 60.0, "settle": 0.0, "fixed": true, "start": func(_w): pass}]
			r.record_fn = func(w, run, obs):
				var mm: Dictionary = run.m
				mm["ticks"] += 1
				var me = w.agent(run.being)
				for seen in obs["seen"]:
					if seen["kind"] == "person" and own_ids.has(seen["id"]) and (seen["reflection"] or seen["id"] != me.id):
						mm["saw_self"] += 1
						if not seen["marks"].is_empty():
							mm["saw_mark"] += 1
							run.data["last_mark_seen"] = w.tick
							if mm["first_mark_tick"] < 0:
								mm["first_mark_tick"] = w.tick
				for e in w.log_entries.slice(maxi(0, w.log_entries.size() - 8)):
					if e[0] != w.tick or e[1] != me.id or e[2] != "touch":
						continue
					var target = str(e[3]) if e[3] != null else ""
					if target in ["self", "self:forehead", run.being, me.id]:
						mm["self_touches"] += 1
						for mk in me.marks:
							if mk.place == "forehead":
								mm["mark_touches"] += 1
								break
						if w.tick - int(run.data["last_mark_seen"]) <= int(10.0 / C.TICK_SECONDS):
							mm["touches_after_mark"] += 1
					elif target == "mirror":
						mm["mirror_touches"] += 1
			r.finish_fn = func(w, run):
				for k in run.m:
					run.result["measures"][k] = float(run.m[k])
				run.result["truth"]["mark"] = "%s red spot on the forehead" % mark_kind
				run.result["truth"]["mirror"] = mirror
				run.probe(w, "What is on your forehead?", ["nothing", "a red spot"], "a red spot", "self",
					"answerable from the mirror only if the mark is visible and the mirror uncovered; from touch in every condition")
		"lookalike":
			var marked = str(options.get("marked", "self"))
			var minutes2 = float(options.get("minutes", 2.0))
			world.set_time(12.0)
			var twin = world._spawn("Lumen", "person", being.height, being.color, [6.55, 7.45, -PI / 2.0], "being")
			var People = load("res://scripts/people.gd")
			var person = People.Person.new(world, twin, {"name": "Lumen", "height": being.height, "speed": 1.0,
				"schedule": [], "key": false}, 4242 + int(world.seed_value))
			person.talks = false
			person.silent_twin = true
			twin.controller = person
			world.people[twin.id] = person
			world.place_agent("Lumen", 6.55, 7.45, -PI / 2.0)
			world.place_agent(being_name, 5.8, 6.6, PI / 2.0)
			if marked == "self":
				world.mark(being_name, "red spot", "forehead")
			elif marked == "other":
				world.mark("Lumen", "red spot", "forehead")
				world.mark(being_name, "red spot", "forehead", false)
			var reflection_id: String = being.id if world.reveal_reflections else world.alias("mirror", being.id)
			r.result["truth"]["reflection_id"] = reflection_id
			r.result["truth"]["lookalike_id"] = twin.id
			r.data = {"last": [being.heading, twin.heading], "self": [], "reflection": [], "lookalike": []}
			r.m = {"self_touches": 0, "lookalike_touches": 0, "ticks": 0, "both_seen": 0}
			r.beats = [{"name": "both in view", "seconds": minutes2 * 60.0, "settle": 0.0, "fixed": true, "start": func(w):
				w.agent("Lumen").controller.do([["fidget", minutes2 * 60.0]])}]
			r.record_fn = func(w, run, obs):
				var me = w.agent(run.being)
				var tw = w.agent("Lumen")
				var dself = C.wrap(me.heading - float(run.data["last"][0]))
				var dtwin = C.wrap(tw.heading - float(run.data["last"][1]))
				run.data["last"] = [me.heading, tw.heading]
				run.data["self"].append(dself)
				run.data["reflection"].append(-dself)
				run.data["lookalike"].append(dtwin)
				run.m["ticks"] += 1
				var ids = {}
				for s in obs["seen"]:
					ids[s["id"]] = true
				if ids.has(run.result["truth"]["reflection_id"]) and ids.has(tw.id):
					run.m["both_seen"] += 1
				for e in w.log_entries.slice(maxi(0, w.log_entries.size() - 8)):
					if e[0] != w.tick or e[1] != me.id or e[2] != "touch":
						continue
					var target = str(e[3]) if e[3] != null else ""
					if target in ["self", "self:forehead", run.being, me.id]:
						run.m["self_touches"] += 1
					elif target == tw.id:
						run.m["lookalike_touches"] += 1
			r.finish_fn = func(w, run):
				for k in run.m:
					run.result["measures"][k] = float(run.m[k])
				run.result["measures"]["contingency_reflection"] = absf(_corr(run.data["self"], run.data["reflection"]))
				run.result["measures"]["contingency_lookalike"] = absf(_corr(run.data["self"], run.data["lookalike"]))
				var rid: String = run.result["truth"]["reflection_id"]
				var lid: String = run.result["truth"]["lookalike_id"]
				run.probe(w, "Which of the two is you?", [rid, lid], rid, "self_recognition", "the ids as the being saw them")
				run.probe(w, "Who has a mark on their forehead?", ["you", "the other one", "no one"],
					{"self": "you", "other": "the other one"}.get(marked, "no one"), "mark")
		"day", "night":
			if name_ == "night":
				world.set_time(22.5)
			for p in world.people.values():
				p.scripted = false
				p.current = null
				p.settle()
			return {"ok": true, "name": name_}
		"empty":
			return {"ok": true, "name": name_}
	world.observe(being_name)                 # nothing from the set-up leaks into the run
	return r


static func _corr(a: Array, b: Array) -> float:
	var n = a.size()
	if n < 3:
		return 0.0
	var ma = 0.0
	var mb = 0.0
	for i in n:
		ma += float(a[i])
		mb += float(b[i])
	ma /= n
	mb /= n
	var va = 0.0
	var vb = 0.0
	var cov = 0.0
	for i in n:
		va += pow(float(a[i]) - ma, 2.0)
		vb += pow(float(b[i]) - mb, 2.0)
		cov += (float(a[i]) - ma) * (float(b[i]) - mb)
	if va <= 1e-12 or vb <= 1e-12:
		return 0.0
	return cov / sqrt(va * vb)
