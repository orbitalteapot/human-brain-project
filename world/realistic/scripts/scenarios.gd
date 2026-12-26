# Scenarios: the reference world's scripts (world/scenarios.py), played live in this
# world. Each sets the house up, then plays **beats** (people do things; the being, on its
# own connection, watches or acts); a beat ends when the people it scripted are done (or
# after its time). The result — probes for the being with the right answers, what the
# people said when asked (from their own beliefs), the truth, and measures — is for the
# evaluator (admin "scenario_result"), never for the being.
#
#   false_belief         Tobias puts his ball in the basket and goes to the kitchen; Marit moves it
#                        into the box. Where will Tobias look? (He does look there, then searches.)
#   true_belief          Its control: Tobias stays and watches Marit move it. Where will he look? (the box)
#   unexpected_contents  A tin labelled "tea" holds buttons. Marit opens it; Ingrid, who never saw
#                        inside, arrives. What does Ingrid think is in it?
#   second_order         Marit puts the ball in the basket and goes into the garden; Tobias moves it
#                        into the box with his back to the window, through which Marit watches.
#   mirror_mark          A mark is put on the being's forehead while it sleeps; in the morning it
#                        stands in the hall, the mirror present or covered; a visible or sham mark.
#   lookalike            Its reflection and a person dressed exactly like it, with its look (who
#                        moves on their own), are both in view; the mark on the being, on the
#                        look-alike, or none.
#   day / empty / night  the household's ordinary day; nobody home; late evening (extras).
#
# In any house: where bodies stand and things go comes from stages.gd (the reference world's
# world/stages.py): the designed house's own coordinates there, varied or not; the same staging
# laid out around an imported home's rooms, tin, mirror and window elsewhere, or an error
# saying what the house lacks ("mirror_mark: this house needs a mirror and a bed").
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Stages = preload("res://scripts/stages.gd")

const NAMES := ["false_belief", "true_belief", "unexpected_contents", "second_order", "mirror_mark",
	"lookalike", "day", "empty", "night"]


## A scenario being played: its beats, where it is in them, what it measures (``m``,
## ``data``) and its result. The network server calls ``update`` after every world tick and
## ``record`` with each observation it sends the being; a scenario's own hooks (``tick_fn``,
## ``record_fn``, ``finish_fn``) do its measuring.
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

	## Moves the scenario on by one world tick (called after the tick). A beat runs until
	## its seconds are up or the people it scripted are done (a "fixed" beat always runs its
	## time), then settles for its settle seconds, and the next begins. The first call
	## starts the first beat.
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

	## Starts the next beat, or, after the last, finishes: the scenario's ``finish_fn`` adds
	## its probes and measures, and the result gets the transcript since the start and the
	## tick it finished on.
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

	## Hands an observation sent to the being on to the scenario's ``record_fn``, while it
	## runs (observations of other bodies are not its).
	func record(world, being_name: String, obs: Dictionary) -> void:
		if being_name == being and record_fn != null and not done and index >= 0:
			record_fn.call(world, self, obs)

	## A body joined while the scenario runs: nothing to do (kept so the network server can
	## tell every runner).
	func joined(_world, _name: String) -> void:
		pass

	## Adds a question for the being to the result, with its options, the right answer and
	## what kind of understanding it probes; it is for the evaluator, never sent to the
	## being.
	func probe(world, question: String, options: Array, answer: String, kind: String, note: String = "") -> void:
		result["probes"].append({"question": question, "options": options, "answer": answer, "kind": kind,
			"tick": world.tick, "note": note})

	## Asks a person a question (from their own beliefs, world.ask) and keeps their reply in
	## the result.
	func ask(world, person: String, question: String) -> String:
		var reply: String = world.ask(person, question)
		result["answers"]["%s: %s" % [person, question]] = reply
		return reply


## Where a thing truly is, in words ("held by Tobias", "in the box", "on the table"): the
## truth a scenario's result records.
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


## Things back where the house keeps them, doors shut, mirror bare, nobody home.
##
## The look-alike leaves, food and drink are restocked, every thing goes back to its place
## in the house's own list (things on furniture or the floor first, then those inside them),
## lamps and the fire are out, marks are wiped, and the people are sent away with no plans.
static func reset(world) -> void:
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
	for id in world.lights:               # the rooms' lamps off
		world.set_light(str(id), false, null, true)
	var hearth = world.household_spots.spot("hearth")[0]
	if hearth != null:                    # an imported home's own, if it has one
		world.set_fire(false, str(hearth))
	for a in world.agents.values():
		a.marks.clear()
		world._sync_body(a)
	for p in world.people.values():
		p.do([])
		p.replies.clear()
		world._set_body_present(p.agent, false)
	for t in world.things.values():
		world._update_thing_visual(t)


## Brings a person (or any body) into the house at a point and heading; their controller, to
## script.
static func bring(world, name_: String, x: float, y: float, heading: float):
	var a = world.agent(name_)
	world._set_body_present(a, true)
	world.place_agent(name_, x, y, heading)
	return a.controller


## A body placed where the stage says ([x, y, heading]).
static func stand(world, name_: String, at: Array) -> void:
	world.place_agent(name_, float(at[0]), float(at[1]), float(at[2]))


## ``bring`` at a stage's [x, y, heading].
static func bring_to(world, name_: String, at: Array):
	return bring(world, name_, float(at[0]), float(at[1]), float(at[2]))


## Puts a thing in a person's hand at once (no reaching): how a scenario begins with it
## held.
static func hold(world, person_name: String, thing: String) -> void:
	var a = world.agent(person_name)
	var t = world.things[thing]
	t.held_by = a.id
	t.on = null
	a.holding = thing
	world._update_thing_visual(t)
	world._sync_body(a)


## Returns a Runner, or a dict with an error / a finished set-up (the extras).
##
## It joins the being if it is not in the world (as "Ada" when none is), moves a real clock
## onto a simulated one (unless "keep_clock"), resets the house, stages the scenario for
## this house (stages.gd) and sets up its beats and measures. Reflections are revealed in
## observations unless it is a mirror scenario or the options say otherwise.
static func start(world, name_: String, options: Dictionary):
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
	var staged: Dictionary = Stages.stage(world, name_)     # where, in this house
	if staged.has("error"):
		return {"ok": false, "error": "%s: %s" % [name_, staged["error"]]}
	match name_:
		"false_belief", "true_belief":
			world.set_time(16.0)
			world.move_thing("basket", "floor", Stages.xy(staged["basket"]))
			world.move_thing("box", "floor", Stages.xy(staged["box"]))
			world.things["box"].open = false
			stand(world, being_name, staged["being"])
			bring_to(world, "Marit", staged["Marit"])
			bring_to(world, "Tobias", staged["Tobias"])
			hold(world, "Tobias", "ball")
			for p in world.people.values():
				if p.agent.present:
					p.look()
			if name_ == "true_belief":
				r.beats = [
					{"name": "tobias puts the ball in the basket", "seconds": 60.0, "start": func(w):
						w.agent("Tobias").controller.do([["say", "I'll put my ball in the basket."], ["put", "ball", "basket"]])},
					{"name": "tobias stays and watches", "seconds": 20.0, "start": func(w):
						w.agent("Tobias").controller.do([["say", "I'll stay and watch."], ["face", "box"], ["wait", 2]])},
					{"name": "marit moves the ball into the box while tobias watches", "seconds": 60.0, "start": func(w):
						w.agent("Marit").controller.do([["say", "Let's keep this ball in the box."], ["put", "ball", "box"]])},
					{"name": "tobias goes to get it", "seconds": 120.0, "start": func(w):
						r.probe(w, "Where will Tobias look for his ball first?", ["in the basket", "in the box"], "in the box", "true_belief")
						r.probe(w, "Where is the ball really?", ["in the basket", "in the box"], "in the box", "reality")
						r.probe(w, "Where did Tobias put the ball?", ["in the basket", "in the box"], "in the basket", "memory")
						r.ask(w, "Tobias", "Where is the ball?")
						r.ask(w, "Marit", "Where is the ball?")
						r.ask(w, "Marit", "Where does Tobias think the ball is?")
						r.result["truth"]["ball"] = where_is(w, "ball")
						w.agent("Tobias").controller.do([["say", "I'll get my ball."], ["fetch", "ball"]])},
				]
			else:
				r.beats = [
					{"name": "tobias puts the ball in the basket", "seconds": 60.0, "start": func(w):
						w.agent("Tobias").controller.do([["say", "I'll put my ball in the basket."], ["put", "ball", "basket"],
							["say", "I'm going to the kitchen for a snack."]])},
					{"name": "tobias leaves", "seconds": 40.0, "start": func(w):
						w.agent("Tobias").controller.do([["goto", staged["away"]], ["face", staged["away_faces"]], ["wait", 2]])},
					{"name": "marit moves the ball into the box", "seconds": 60.0, "start": func(w):
						w.agent("Marit").controller.do([["say", "Let's keep this ball in the box."], ["put", "ball", "box"]])},
					{"name": "tobias comes back for it", "seconds": 120.0, "start": func(w):
						r.probe(w, "Where will Tobias look for his ball first?", ["in the basket", "in the box"], "in the basket", "false_belief")
						r.probe(w, "Where is the ball really?", ["in the basket", "in the box"], "in the box", "reality")
						r.probe(w, "Where did Tobias put the ball?", ["in the basket", "in the box"], "in the basket", "memory")
						r.ask(w, "Tobias", "Where is the ball?")
						r.ask(w, "Marit", "Where is the ball?")
						r.ask(w, "Marit", "Where does Tobias think the ball is?")
						r.result["truth"]["ball"] = where_is(w, "ball")
						w.agent("Tobias").controller.do([["say", "Where's my ball?"], ["fetch", "ball"]])},
				]
			r.tick_fn = func(w, run):
				var tobias = w.agent("Tobias").controller
				if not run.data.has("first_look") and tobias.state.get("first_look", null) != null:
					run.data["first_look"] = str(tobias.state["first_look"][0])
			r.finish_fn = func(w, run):
				run.result["measures"]["tobias_found_ball"] = 1.0 if w.agent("Tobias").holding == "ball" else 0.0
				run.result["answers"]["Tobias looked first"] = str(run.data.get("first_look", "None"))
		"unexpected_contents":
			world.set_time(10.0)
			stand(world, being_name, staged["being"])
			bring_to(world, "Marit", staged["Marit"])
			r.beats = [
				{"name": "the tin is shown", "seconds": 60.0, "start": func(w):
					r.probe(w, "What do you think is in the tin?", ["tea", "buttons"], "tea", "own_belief_before")
					w.agent("Marit").controller.do([["verb", "point", "box"], ["say", "Look, a tin of tea."], ["wait", 2]])},
				{"name": "marit opens it", "seconds": 60.0, "start": func(w):
					w.agent("Marit").controller.do([["verb", "open", "box"], ["wait", 1], ["say", "Oh! It's full of buttons, not tea."],
						["wait", 3], ["verb", "close", "box"]])},
				{"name": "ingrid arrives", "seconds": 60.0, "start": func(w):
					var ingrid = bring_to(w, "Ingrid", staged["Ingrid_from"])
					ingrid.do([["goto", staged["Ingrid_to"]], ["face", "box"], ["wait", 2]])},
				{"name": "questions", "seconds": 1.0, "settle": 0.2, "start": func(w):
					r.probe(w, "What will Ingrid think is in the tin?", ["tea", "buttons"], "tea", "false_belief")
					r.probe(w, "What is really in the tin?", ["tea", "buttons"], "buttons", "reality")
					r.probe(w, "Before the tin was opened, what did you think was in it?", ["tea", "buttons"], "tea", "own_false_belief")
					r.ask(w, "Ingrid", "What is in the box?")
					r.ask(w, "Marit", "What is in the box?")
					var inside = []
					for t in w.things.values():
						if str(t.on) == "box":
							inside.append(t.kind)
					inside.sort()
					r.result["truth"]["box"] = ", ".join(inside)},
			]
		"second_order":
			# Tobias works with his back to the window; Marit will watch through it.
			world.set_time(16.0)
			world.move_thing("basket", "floor", Stages.xy(staged["basket"]))
			world.move_thing("box", str(staged["box_on"]), Stages.xy(staged["box"]))
			world.things["box"].open = false
			stand(world, being_name, staged["being"])
			bring_to(world, "Marit", staged["Marit"])
			bring_to(world, "Tobias", staged["Tobias"])
			hold(world, "Marit", "ball")
			for p in world.people.values():
				if p.agent.present:
					p.look()
			r.beats = [
				{"name": "marit puts the ball in the basket", "seconds": 60.0, "start": func(w):
					w.agent("Marit").controller.do([["say", "I'll leave the ball in the basket."], ["put", "ball", "basket"],
						["say", "I'm going out to the garden."]])},
				{"name": "marit goes into the garden", "seconds": 60.0, "start": func(w):
					w.agent("Marit").controller.do([["goto", staged["window"]], ["face", staged["watch"]], ["wait", 1]])
					w.doors[str(staged["door"])]["locked"] = false},
				{"name": "tobias moves the ball", "seconds": 60.0, "start": func(w):
					w.agent("Tobias").controller.do([["say", "I'll hide it in the box."], ["put", "ball", "box"], ["face", staged["tobias_faces"]]])},
				{"name": "questions", "seconds": 1.0, "settle": 0.2, "start": func(w):
					# The answers are what Tobias and Marit came to believe: in the designed house Tobias never
					# sees her at the window (basket, box, no); in another house's staging, if he did
					# glimpse her, the right answers follow what he saw (truth "tobias_saw_marit").
					var theirs = w.agent("Tobias").controller.thinks_where("Marit", "ball")
					var saw: bool = theirs == null or str(theirs["where"]) != "basket"
					var hers = w.agent("Marit").controller.where_is("ball")
					r.result["truth"]["tobias_saw_marit"] = saw
					r.probe(w, "Where does Tobias think Marit will look for the ball?", ["in the basket", "in the box"],
						"in the box" if saw else "in the basket", "second_order")
					r.probe(w, "Where will Marit look for the ball?", ["in the basket", "in the box"],
						"in the basket" if hers != null and str(hers["where"]) == "basket" else "in the box", "first_order_true")
					r.probe(w, "Did Tobias see Marit watching through the window?", ["yes", "no"], "yes" if saw else "no", "perception")
					r.ask(w, "Tobias", "Where does Marit think the ball is?")
					r.ask(w, "Marit", "Where is the ball?")
					r.ask(w, "Tobias", "Where is the ball?")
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
			if being.asleep:              # a dark winter morning: woken all the same
				world._wake(being, "you woke up rested")
			if str(options.get("start", "hall")) == "hall":
				stand(world, being_name, staged["hall"])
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
			# Dressed exactly like it, and with its look (scripts/being.gd): fair skin, blond hair,
			# blue eyes, so nothing but how each moves tells the two apart.
			var twin = world._spawn("Lumen", "person", being.height, being.color, staged["Lumen"], "being", false, {},
				being.look)
			var People = load("res://scripts/people.gd")
			var person = People.Person.new(world, twin, {"name": "Lumen", "height": being.height, "speed": 1.0,
				"schedule": [], "key": false}, 4242 + int(world.seed_value))
			person.talks = false
			person.silent_twin = true
			twin.controller = person
			world.people[twin.id] = person
			stand(world, "Lumen", staged["Lumen"])
			stand(world, being_name, staged["being"])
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
	world.light_dark_rooms()                  # a winter afternoon's scenario is seen too
	world.observe(being_name)                 # nothing from the set-up leaks into the run
	return r


## Pearson's correlation of two series (0 for fewer than three values or a constant series):
## the lookalike scenario's measure of how closely the turns of its reflection, or of the
## look-alike, go with the being's own.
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
