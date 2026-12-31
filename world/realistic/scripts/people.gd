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
#
# They live in Norway (world/locale.json; they speak English with the being). With a date
# (world.date_string()) the year as it is kept there is in their days (household_days.gd, as
# world/household_days.py): their first greeting carries the day ("God jul!"), a few days change
# what they do (schedule_of), and on a public holiday Nora does not go to work. Without a date
# their days are as they always were.
#
# Household modes (world/household_control.py says the same for the reference world;
# docs/research/household.md): for an experiment the owner or a protocol sets the household
# normal, quiet (they stay, start no conversation, put nothing on, answer only the being),
# elsewhere (they leave the session's room and keep out of it) or away (they walk out of the
# house and stay out); per person or all, with the admin message "household_mode". A
# scenario's script outranks a mode. In quiet and elsewhere nobody talks over a visitor who
# is speaking near the being. Beings and visitors in a room someone leaves are told so.
#
# Talk is paced like people's (conversation.gd, the reference world's world/conversation.py):
# one answer a turn, not every remark answered, a conversation closed after a few answers and
# a rest from it after, and at most a few answers a minute. The pacing decides whether they
# answer at all; the template, the person's own model, or the model hosting them decides what
# they say.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Conversation = preload("res://scripts/conversation.gd")
const Days = preload("res://scripts/household_days.gd")
const Life = preload("res://scripts/household_life.gd")

const SEARCH_ORDER := ["living room", "kitchen", "study", "bedroom", "hall", "garden"]
const HIDDEN_PLACES := ["gate", "away"]
const MODES := ["normal", "quiet", "elsewhere", "away"]
# Where someone keeping out of the session's room goes, in order (the first not in it).
const REFUGES := ["kitchen", "study", "living room", "hall", "bedroom", "garden"]
const PAUSE_TICKS := 5               # a visitor who stopped speaking this recently still is
const ETIQUETTE_METRES := 6.0        # a speaking visitor this near the being talks to it
const RETURN_TICKS := 1500           # someone back after a mode is noticed coming in, this long

static var _data: Dictionary = {}
static var household_path: String = ""     # --household PATH; default: world/household.json
static var _nature: Dictionary = {}
static var guard_log: Array = []           # [who, why, the line it replaced]


## world/household.json, found from the Godot project's folder (world/realistic).
static func default_path() -> String:
	return ProjectSettings.globalize_path("res://").path_join("../household.json").simplify_path()


## The household file (--household, else world/household.json), read once. A file that
## cannot be read is said, and the house has no household.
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


## The household's role cards, one per person.
static func household() -> Array:
	return data().get("household", [])


## The household's plans (routines), by name.
static func plans() -> Dictionary:
	var out = {}
	var all: Dictionary = data().get("plans", {})
	for k in all:
		if all[k] is Dictionary:
			out[k] = all[k]
	return out


## The goals a hosted person may choose, by name.
static func goals() -> Dictionary:
	var out = {}
	var all: Dictionary = data().get("goals", {})
	for k in all:
		if all[k] is Dictionary:
			out[k] = all[k]
	return out


## How hosted people are run (how often they perceive, how long a model may take to answer,
## ...).
static func host_settings() -> Dictionary:
	return data().get("host", {})


## A person's role card by name, or {}.
static func card(person_name: String) -> Dictionary:
	for c in household():
		if str(c.get("name", "")) == person_name:
			return c
	return {}


# ------------------------------------------------------------- what they are --
# The owner's decision (world/nature.py): a person never claims to be human and never
# reveals that they are a model; asked what they are, they deflect to the owner.

## The household file's "nature": the deflection, the rule a model is told, and the patterns
## that recognise a question about what they are, a claim to be human and a revelation of a
## model. The patterns are compiled once; one that does not compile is said and left out.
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


## A line with its whitespace collapsed to single spaces, as the patterns read it.
static func _one_line(text: String) -> String:
	return " ".join(text.replace("\n", " ").replace("\t", " ").split(" ", false))


## Whether a line asks what they are (the household file's "questions").
static func asks_nature(text: String) -> bool:
	var line := _one_line(text)
	for re in nature()["questions"]:
		if re.search(line) != null:
			return true
	return false


## A line a person is about to say, checked against the owner's decision: [the line to
## speak, why it was replaced ("claim" | "revelation") or ""]. A line that claims to be
## human or reveals a model is replaced by the deflection, and kept in ``guard_log``.
static func guard(text: String, who: String = "") -> Array:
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


# ---------------------------------------------------------- household modes --
# The admin message {"type": "household_mode", "mode", "people", "room", "immediate", "by"}
# (no "mode": the status only).

## The household's events (modes set, people moving between rooms), kept on the world (its
## metadata), as the reference world keeps them in world.household_events.
static func household_events(world) -> Array:
	if not world.has_meta("household_events"):
		world.set_meta("household_events", [])
	return world.get_meta("household_events")


## Keeps a household event (the last 500).
static func note_household(world, entry: Dictionary) -> void:
	var kept: Array = household_events(world)
	kept.append(entry)
	while kept.size() > 500:
		kept.remove_at(0)


## The room a name means ("living_room", "the kitchen"'s first word, a waypoint or a piece
## of furniture in it), or "".
static func resolve_room(world, room: String) -> String:
	var text := " ".join(room.replace("_", " ").replace("-", " ").to_lower().split(" ", false))
	for z in world.layout.zones:
		var nm := str(z["name"])
		if text == nm or text == nm.split(" ")[0]:
			return nm
	if world.layout.waypoints.has(room):
		return world.layout.zone_at(world.layout.waypoints[room])
	if world.furniture.has(room):
		return world.layout.zone_at(world.furniture[room]["center"])
	return ""


## The room the being is in (the first being present, by id): where a session is.
static func session_room(world) -> String:
	var ids = []
	for a in world.agents.values():
		if a.kind == "being" and a.present:
			ids.append(a.id)
	if ids.is_empty():
		return ""
	ids.sort()
	var b = world.agents[ids[0]]
	return world.layout.zone_at(Vector2(b.x, b.y))


## The household's modes now: each person's, the household's as one ("mixed" when they
## differ), the last 50 events, the modes there are, and the household's life with it
## ("life": its counts and its last 50 events, household_life.gd).
static func household_status(world) -> Dictionary:
	var people = {}
	var modes = {}
	for p in world.people.values():
		people[p.agent.name] = p.mode_state()
		modes[p.mode] = true
	var overall = "normal"
	if modes.size() == 1:
		overall = modes.keys()[0]
	elif modes.size() > 1:
		overall = "mixed"
	var kept: Array = household_events(world)
	return {"mode": overall, "people": people, "events": kept.slice(maxi(0, kept.size() - 50)), "modes": MODES,
		"life": Life.summary(world)}


## {"ok": true, "event", "household"}, or {"error": why}.
##
## Sets a mode for the people named (or all): "elsewhere" keeps them out of the room named,
## or the being's room; ``immediate`` moves them at once rather than letting them walk. The
## event is kept and returned with the household's status.
static func household_mode(world, m: Dictionary) -> Dictionary:
	var mode_ = m.get("mode", null)
	if mode_ == null or str(mode_) == "":
		return {"ok": true, "household": household_status(world)}
	mode_ = str(mode_)
	if not MODES.has(mode_):
		return {"error": "no household mode '%s'; one of %s" % [mode_, ", ".join(MODES)]}
	var everyone: Array = world.people.values()
	var chosen = []
	var who = m.get("people", null)
	if who == null or (who is String and (who == "" or who == "all")):
		chosen = everyone
	else:
		var names = []
		if who is String:
			names = Array(who.split(",", false))
		elif who is Array:
			names = who
		else:
			return {"error": "people is a list of the household's names, or \"all\""}
		var unknown = []
		for n in names:
			var found = null
			for p in everyone:
				if p.agent.name.to_lower() == str(n).strip_edges().to_lower():
					found = p
			if found == null:
				unknown.append(str(n))
			elif not chosen.has(found):
				chosen.append(found)
		if not unknown.is_empty():
			return {"error": "not of the household: %s" % ", ".join(unknown)}
		if chosen.is_empty():
			return {"error": "people is a list of the household's names, or \"all\""}
	var room = ""
	if mode_ == "elsewhere":
		var asked: String = str(m.get("room", "")) if m.get("room", null) != null else ""
		room = resolve_room(world, asked) if asked != "" else session_room(world)
		if room == "":
			return {"error": ("no room called '%s'" % asked) if asked != "" else "no being is in the house: name the room (\"room\")"}
	var immediate := bool(m.get("immediate", false))
	var named = []
	for p in chosen:
		p.set_mode(mode_, room, immediate)
		named.append(p.agent.name)
	var event = {"tick": world.tick, "clock": C.r4(world.clock()), "day": world.day(), "kind": "mode",
		"mode": mode_, "people": named, "room": room if room != "" else null, "immediate": immediate,
		"by": str(m.get("by", "")).left(40)}
	note_household(world, event)
	return {"ok": true, "event": event, "household": household_status(world)}


## One person of the house: their body (``agent``), role card and random streams, their
## beliefs (where things are, what is in the containers, what others believe), their plan
## and routine, the conversations they are in and the lines they will say, a goal when a
## person-runner hosts them, and their household mode.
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
	var replies: Array = []            # [due tick, text, whom it answers or ""]
	var inbox: Array = []              # [speaker, text, level]
	var greeted: Dictionary = {}
	var introduced: Dictionary = {}
	var conversing: Dictionary = {}
	# Turns, conversations that end, and a bound a minute (conversation.gd), on a random stream
	# of their own (the routines' stream is untouched).
	var conversations
	var _thinking: Array = []          # whom their own model is still answering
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
	# Household control (the admin message "household_mode"): normal | quiet | elsewhere | away.
	var mode = "normal"
	var mode_room = ""                 # elsewhere: the session's room
	var mode_since = 0
	var _was_zone = ""                 # their zone after the last tick ("away" when out)
	var _left_rooms: Dictionary = {}   # rooms just left: when to see to their lamps
	var _returning_until = -1          # coming back after a mode: noticed coming in
	var _resume_quietly = false        # a day resumed after a mode: without its lines
	var _kept_out = false              # elsewhere moved them or skipped a step

	## A person for a body and role card, seeded: their routines and their conversations
	## each draw from a random stream of their own. They start believing where every thing
	## in view of the house is (not what a shut box holds), and what their card says is in
	## the containers.
	func _init(w, a, ch: Dictionary, s: int) -> void:
		world = w
		agent = a
		character = ch
		seed_value = s
		rng.seed = s
		stagger = s % 5
		conversations = Conversation.new(20000 + s)
		_init_beliefs()

	# --------------------------------------------------------------- beliefs --
	## A belief made from where a thing truly is now: what holds it or what it is on, the
	## room, the point, the tick; "saw".
	func _truth(t) -> Dictionary:
		var p: Vector3 = world.thing_position(t)
		var where = t.held_by if t.held_by != null else t.on
		return {"where": where, "zone": world.layout.zone_at(Vector2(p.x, p.y)), "x": p.x, "y": p.y, "z": p.z,
			"tick": world.tick, "source": "saw"}

	## Their first beliefs: every thing where it is, "assumed" (not one inside a shut box
	## with a lid); a lidded container holds what their card says it does
	## (``knows_inside``), else what its label says; and what their card says is inside,
	## where it is.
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

	## Where they believe a thing is (a belief), or null when they do not know.
	func where_is(thing: String):
		var b = beliefs.get(thing, null)
		return b if b != null and b["where"] != null else null

	## Where they believe another person believes a thing is (their own belief, for
	## themselves), or null.
	func thinks_where(other_name: String, thing: String):
		var other = world.agent(other_name)
		if other == null:
			return null
		if other.id == agent.id:
			return where_is(thing)
		var b = others.get(other.id, {}).get(thing, null)
		return b if b != null and b["where"] != null else null

	## What they believe is in a container: kinds, as they last saw inside it or were told,
	## else what they believe is on it.
	func believed_inside(container: String) -> Array:
		if inside.has(container):
			return inside[container].duplicate()
		var kinds = []
		for tid in beliefs:
			if beliefs[tid]["where"] == container:
				kinds.append(world.things[tid].kind if world.things.has(tid) else tid)
		return kinds

	## Someone told them where a thing is: they believe it ("told"), and when it is a lidded
	## container, that the thing is inside.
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

	## They look (once a second, staggered): every thing in view is believed where it is,
	## and what is in an open box is known; a belief about a thing that should be in view
	## and is not is lost (``_notice_missing``); what others in view can see is noted
	## (``_model_others``); and they greet or answer whoever they see (``_react``).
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

	## Whether this person can see another body now (wide field, line of sight, light).
	func sees(other) -> bool:
		var me = agent
		if not me.present or me.asleep or not other.present:
			return false
		var yaw: float = me.heading + me.gaze_yaw
		if world.light_at(other.x, other.y) < C.MIN_LIGHT:
			return false
		var eye := Vector3(me.x, me.y, me.eye_z())
		for p in other.points():
			if absf(C.wrap(atan2(p.y - me.y, p.x - me.x) - yaw)) > C.PERSON_FIELD_OF_VIEW * 0.5:
				continue
			if world.line_clear(eye, p, [], me.id):
				return true
		return false

	## Someone moved a thing: if I saw them do it, I know where it went, and so do they (the
	## reference world's witness: the thing itself may be out of my sight, behind a table).
	func witness(actor, thing_id: String) -> void:
		var t = world.things.get(thing_id, null)
		if t == null or actor == agent or not sees(actor):
			return
		var truth := _truth(t)
		beliefs[thing_id] = truth
		others.get_or_add(actor.id, {})[thing_id] = truth.duplicate()
		# And the one who did it, seeing me watch, knows I saw it (A believes B believes what B
		# could see while A saw B). The reference world leaves this to the doer's next look,
		# which a box closed straight after can come too late for.
		var doer = actor.controller
		if doer != null and doer.has_method("sees") and doer.sees(agent):
			doer.others.get_or_add(agent.id, {})[thing_id] = truth.duplicate()
		if world.things.has(str(t.on)) and world.things[str(t.on)].lid:
			var kinds: Array = inside.get_or_add(str(t.on), [])
			if not kinds.has(t.kind):
				kinds.append(t.kind)

	## A belief about a thing that should be in view and is not is lost ("missing"): it is
	## in their room, within 6 m, in their field of view and its vertical field, lit, and
	## nothing stands between. A thing believed held, inside a shut box, or in a shut fridge
	## cannot be checked.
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
			if world.shut_in(str(b["where"])):
				continue                       # a shut fridge shows nothing of what is in it
			var d = Vector2(b["x"] - eye.x, b["y"] - eye.y)
			if d.length() > 6.0:
				continue
			if d.length() > 0.3 and absf(C.wrap(d.angle() - yaw)) > fov * 0.5:
				continue
			# Out of the eyes' vertical field (a thing at their feet, looked over): not looked at,
			# so not missed, as look() would not have seen it there either.
			if absf(atan2(float(b["z"]) + 0.05 - eye.z, d.length()) - me.gaze_pitch) > C.PERSON_VERTICAL_VIEW * 0.5:
				continue
			if world.light_at(b["x"], b["y"], b["z"]) < C.MIN_LIGHT:
				continue
			if world.line_clear(eye, Vector3(b["x"], b["y"], b["z"] + 0.05), [str(b["where"])], me.id):
				var lost = b.duplicate()
				lost["where"] = null
				lost["tick"] = world.tick
				lost["source"] = "missing"
				beliefs[tid] = lost

	## For each person they see who is awake, what that person can see too (within 12 m, in
	## their field of view, line of sight clear) or holds is believed of them: second-order
	## beliefs.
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
	## Something said within their hearing: kept for their next decision (not what they said
	## themselves).
	func hear(speaker, text: String, level: float) -> void:
		if speaker.id != agent.id:
			inbox.append([speaker, text, level])

	## Someone touched them: "Oh! Hello." when it is their turn to answer (conversation.gd),
	## closing the conversation when it has run its length.
	func touched_by(other) -> void:
		if not talks or silent_twin:
			return
		var turn = conversations.turn(world.tick, other.id, "", false, "touch")
		if turn == null:
			return                         # felt; their answer to it is still to come
		var nm: String = other.name if agent.known.has(other.id) else ""
		var line := "Oh! Hello%s." % ((", " + nm) if nm != "" else "")
		if turn == "close":
			line += " " + conversations.closing()
			conversing.erase(other.id)
		elif conversations.open.has(other.id):
			conversing[other.id] = world.tick
		_queue(line, true, other.kind == "being", other.id)

	## reply: it answers someone; in quiet nothing else is said, and away says nothing
	## (a scenario's script outranks both). to: the body whose turn it answers.
	func _queue(text: String, soon: bool = false, reply: bool = false, to: String = "") -> void:
		if text == "" or silent_twin:
			return
		if not scripted and (mode == "away" or (mode == "quiet" and not reply)):
			return
		var delay = 1 if soon else 2 + rng.randi_range(0, 3)
		replies.append([world.tick + delay, text, to])

	## Whether a line was said to them: it names them; or, naming no one else of the house,
	## comes from someone who is not one of the household, and either they are talking with
	## the speaker already (in the last 100 ticks) or they are the nearest person to the
	## speaker, within 6 m.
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

	## Answers whom they see: the day's first greeting (with their name the first time, and
	## the day's own greeting), a wave and a point answered in turn. Within 7 m, not the
	## household and not asleep. In quiet only the being's wave is answered; elsewhere
	## nothing is called into the session's room.
	func _react(seen_agents: Array) -> void:
		var me = agent
		if silent_twin:
			return
		var controlled: bool = mode != "normal" and not scripted
		for pair in seen_agents:
			var other = pair[0]
			var item: Dictionary = pair[1]
			if other.kind == "person" or other.asleep or float(item["distance"]) > 7.0:
				continue
			# quiet: no greetings, and only the being's own wave answered; elsewhere: nothing
			# called into the session's room
			var kept_out: bool = mode == "elsewhere" and world.layout.zone_at(Vector2(other.x, other.y)) == mode_room
			if controlled and (mode == "quiet" or kept_out):
				if other.gesture != "":
					var key0 = "%s|%d" % [other.id, other.gesture_until]
					if not reacted.has(key0):
						reacted[key0] = true
						if mode == "quiet" and other.kind == "being" and other.gesture == "wave":
							_gesture_turn(other, "Hello there!" if not me.known.has(other.id) else "Hello, %s!" % other.name, true)
				continue
			if greeted.get(other.id, -1) != world.day() and float(item["distance"]) < 6.0:
				greeted[other.id] = world.day()
				var nm: String = other.name if me.known.has(other.id) else ""
				var hello = "Good morning" if world.clock() < 12.0 else ("Good evening" if world.clock() >= 18.0 else "Hello")
				var line = hello + ((", " + nm) if nm != "" else "") + "!"
				if not introduced.has(other.id):
					introduced[other.id] = true
					line += " I'm %s." % me.name
				var today: String = Days.greeting(Days.date_of(world))
				if today != "":
					line += " " + today          # "God jul!": the day, as they greet it
				_queue(line)
				conversations.opened(world.tick, other.id)     # they began it: it counts
				conversing[other.id] = world.tick
			if other.gesture != "":
				var key = "%s|%d" % [other.id, other.gesture_until]
				if not reacted.has(key):
					reacted[key] = true
					if other.gesture == "wave":
						_gesture_turn(other, "Hello there!" if not me.known.has(other.id) else "Hello, %s!" % other.name)
					elif other.gesture == "point" and other.gesture_target != null:
						_gesture_turn(other, world.mind.name_of(self, other, str(other.gesture_target)))

	## A wave or a point answered, when it is their turn (conversation.gd).
	func _gesture_turn(other, line: String, reply: bool = false) -> void:
		var turn = conversations.turn(world.tick, other.id, "", false, "gesture")
		if turn == null:
			return
		if turn == "close":
			line = "%s %s" % [line, conversations.closing()]
			conversing.erase(other.id)
		elif conversations.open.has(other.id):
			conversing[other.id] = world.tick
		_queue(line, false, reply, other.id)

	# --------------------------------------------------------------- schedule --
	## How far (±0.1 h, six minutes) a schedule's step moves on a day, the same every run
	## for the same person and day.
	func _jitter(d: int, index: int) -> float:
		var r = RandomNumberGenerator.new()
		r.seed = seed_value * 1009 + d * 31 + index
		return r.randf_range(-0.1, 0.1)

	## Their day on world day d: a day the year keeps may change it (Christmas Eve dinner
	## together, household_days.gd), a public holiday may give them their card's "holiday";
	## without a date, always their usual one. As world/people.py's schedule_of.
	func schedule_of(d: int) -> Array:
		var usual: Array = character.get("schedule", [])
		var date: String = Days.date_of(world, d)
		if date == "":
			return usual
		return Days.schedule_on(str(agent.name), usual, date)

	## The part of their schedule they are in now: [[day, index], plan name], the last one
	## begun (each start jittered); before today's first, yesterday's last.
	func _active():
		var d: int = world.day()
		var hour: float = world.clock()
		var schedule: Array = schedule_of(d)
		var active = null
		for index in schedule.size():
			if hour >= float(schedule[index][0]) + _jitter(d, index):
				active = [[d, index], str(schedule[index][1])]
		if active == null:                 # before today's first part: yesterday's last
			var before: Array = schedule_of(d - 1)     # (New Year's Eve's runs on past midnight)
			if before.is_empty():
				return null
			var last = before.size() - 1
			active = [[d - 1, last], str(before[last][1])]
		return active

	## Puts them where their day has them now, at once (the world's start, a scenario's
	## end): present at the part's place (asleep in their own bed if the part rests), or
	## away; the plan's remaining steps from there. The one with the key shuts the door out,
	## locked while their own day has them away; the fire is as their day has left it
	## (``_fire_by_now``), and the dark room they are in gets its lamp.
	func settle() -> void:
		var me = agent
		var active = _active()
		if active == null:
			world._set_body_present(me, false)
			return
		var name_: String = active[1]
		var p: Dictionary = world.plans.get(name_, {})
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
		if bool(character.get("key", false)):
			var spots = world.household_spots
			if spots.door_out != null:
				world.set_door(str(spots.door_out), false)
				world.doors[str(spots.door_out)]["locked"] = not bool(p.get("present", true))
		var lit = _fire_by_now(current)
		var hearth = world.household_spots.spot("hearth")[0]
		if lit != null and hearth != null:
			world.set_fire(bool(lit), str(hearth))
		if me.present:                     # the lamp of the dark room they are in, on
			_light_room(_zone_now(), true)
		world._sync_body(me, true)

	## Whether their routine has left the fire lit when the world starts in the middle of their
	## day: the last fire step of yesterday's parts and of today's up to the one running now,
	## or null if their days light none (world/people.py's _fire_by_now). A world started at
	## eleven on New Year's Eve has the fire Marit lit that evening still burning.
	func _fire_by_now(key: Array):
		var d0: int = int(key[0])
		var index: int = int(key[1])
		var lit = null
		for d in [d0 - 1, d0]:
			var schedule: Array = schedule_of(d)
			for i in schedule.size():
				if d == d0 and i > index:
					break
				for step in world.plans.get(str(schedule[i][1]), {}).get("steps", []):
					if str(step[0]) == "fire":
						lit = bool(step[1])
		return lit

	## Each tick: when their day has moved on to its next part, its steps become their plan
	## (a hosted goal gives way to it). Away, the day waits for them; back after a mode, its
	## lines are left out once; a part at home begun while they are out begins with their
	## arrival.
	func _schedule() -> void:
		if scripted:
			return
		var active = _active()
		if active == null or active[0] == current:
			return
		current = active[0]
		if mode == "away":                 # out of the house: the day waits for them
			routine = active[1]
			return
		if goal != null:                   # the day goes on: the routine's next part wins
			_end_goal("cancelled", "time for %s" % active[1], false)
		var part: Dictionary = world.plans.get(active[1], {})
		var steps: Array = part.get("steps", []).duplicate(true)
		if _resume_quietly:                # back after a household mode: no lines again
			var kept = []
			for st in steps:
				if str(st[0]) != "say":
					kept.append(st)
			steps = kept
			_resume_quietly = false
		if bool(part.get("present", true)) and not agent.present and (steps.is_empty() or str(steps[0][0]) != "arrive"):
			steps.push_front(["arrive"])   # back from away into a part spent at home
		plan = steps
		state = {}
		doing = active[1]
		routine = active[1]

	## Script this person (scenarios): routines stop; these steps run in order. A model
	## hosting them is set aside: goals end, and their words are the templates'.
	func do(steps: Array) -> void:
		if goal != null:
			_end_goal("cancelled", "a scenario is running", false)
		_answer_awaiting(true)
		scripted = true
		plan = steps.duplicate(true)
		state = {}
		doing = "scripted"

	## Whether they have nothing left to do (their plan is empty).
	func idle() -> bool:
		return plan.is_empty()

	# ---------------------------------------------------------------- ticking --
	## Their part of a world tick, before bodies move (people decide): the day's schedule, a
	## hosted goal's deadline, lines their model has finished, what was said to them
	## (answered when it is their turn), a household mode's keeping out or away, then their
	## plan's next step; and the line due now said, unless they hold back for a visitor
	## talking to the being. Returns the action for their body.
	func decide() -> Dictionary:
		var me = agent
		_schedule()
		_check_goal()
		for text in world.mind.poll(self):
			_queue(text, true, true, str(_thinking.pop_front()) if not _thinking.is_empty() else "")
		for entry in inbox:
			var speaker = entry[0]
			var text: String = entry[1]
			history.append([speaker.name if agent.known.has(speaker.id) else "someone", text])
			if Life.listen(self, speaker, text):     # its answer to "who was it?"
				continue
			if talks and not silent_twin and _addressed(speaker, text) and _may_answer(speaker):
				_take_turn(speaker, text)
		inbox = []
		_answer_awaiting(false)
		Life.tick(self)                        # told by name, "who was it?", the mirror
		if history.size() > 12:
			history = history.slice(history.size() - 12)
		if mode == "elsewhere" and me.present and not scripted:
			_keep_out()
		elif mode == "away" and me.present and not scripted and not _leaving():
			_go_away(false)                # back in the house (a scenario set them there)
		var arriving: bool = not plan.is_empty() and plan[0][0] == "arrive"
		var action: Dictionary = _run() if (me.present or arriving) else {}
		if me.present and not me.asleep and not action.has("say") and not _holding_back():
			var due = -1
			for i in replies.size():
				if replies[i][0] <= world.tick and (due < 0 or replies[i][0] < replies[due][0]):
					due = i
			if due >= 0:
				action["say"] = replies[due][1]
				history.append([me.name, replies[due][1]])
				if str(replies[due][2]) != "":
					conversations.said(str(replies[due][2]))     # the turn is over
				replies.remove_at(due)
		return action

	## A line said to them: answered if it is their turn (conversation.gd), by whatever speaks
	## for them (_respond), or the conversation closed.
	func _take_turn(speaker, text: String) -> void:
		var named: bool = C.words(text).has(agent.name.to_lower())
		var grace: float = Conversation.TURN_SECONDS
		if hosted and not scripted:            # their model's grace, and a little more
			var People = load("res://scripts/people.gd")
			grace = maxf(grace, float(People.host_settings().get("reply_grace_seconds", 12.0)) + 3.0)
		var turn = conversations.turn(world.tick, speaker.id, text, named, "line", grace)
		Life.asked(self, speaker, text, turn != null)    # its questions, logged
		if turn == null:
			return
		if turn == "close":
			_close_conversation(speaker, text)
			return
		if conversations.open.has(speaker.id):     # a question by name while resting: no new one
			conversing[speaker.id] = world.tick
		_respond(speaker, text)

	## Their last turn: a question is still answered (from their beliefs), then they close the
	## conversation and go back to what they were doing. The closing turn is the pacing's
	## own: no model is asked for it.
	func _close_conversation(speaker, text: String) -> void:
		var answered: String = world.mind.grounded(self, speaker, text) if text != "" else ""
		var line: String = conversations.closing()
		conversing.erase(speaker.id)
		_queue("%s %s" % [answered, line] if answered != "" else line, false, true, speaker.id)
		if hosted:
			_note_addressed(speaker, text, "closed")

	## After the world's tick: what their body sensed goes to their runner when hosted, a
	## thing they put is believed where it went (or put again, three tries, then dropped),
	## they look every fifth tick (staggered), and the lamps follow them: a room they left
	## with nobody awake in it goes dark LAMP_OFF_TICKS later, and the dark room they are in
	## gets its lamp.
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
					Life.put(self, thing_id, target)   # put where it could not see
					if world.things.has(target) and world.things[target].lid:
						var kinds: Array = inside.get_or_add(target, [])
						if not kinds.has(t.kind):
							kinds.append(t.kind)
		if me.present and (world.tick + stagger) % 5 == 0:
			look()
		var zone_now := _zone_now()
		if _was_zone != "" and zone_now != _was_zone:
			_moved(_was_zone, zone_now)
			_left_rooms[_was_zone] = world.tick + C.LAMP_OFF_TICKS
		_left_rooms.erase(zone_now)        # back in it: its lamp stays as it is
		_was_zone = zone_now
		var rooms: Array = _left_rooms.keys()
		rooms.sort()
		for room in rooms:
			if world.tick >= int(_left_rooms[room]):
				_left_rooms.erase(room)
				_left_room(str(room))
		_light_room(zone_now)

	# -------------------------------------------------------------------- the lamps --
	# As world/people.py: a dark room's lamp on as they come in or as the day goes, off behind
	# them (C.LAMP_OFF_TICKS after) when they leave nobody awake in it, and every such lamp off
	# as they go to sleep.
	## Turns on the lamp of the room they are in when it is dark and the lamp is off, once
	## they are in it (not in its doorway) and awake on their feet or sitting. ``quiet``
	## (setting the house up): no click, and not logged as theirs.
	func _light_room(room: String, quiet: bool = false) -> void:
		var me = agent
		if not me.present or me.asleep or me.posture == "lying":
			return
		var light = world.light_of(room)
		if light.is_empty() or bool(light["lit"]) or not world.dark(room):
			return
		for off in [Vector2(0.3, 0.0), Vector2(-0.3, 0.0), Vector2(0.0, 0.3), Vector2(0.0, -0.3)]:
			if world.layout.zone_at(Vector2(me.x, me.y) + off) != room:
				return                     # in its doorway, not in the room
		world.set_light(str(light["id"]), true, null if quiet else me, quiet)

	## The lamp of a room they left, off, when nobody awake is in it.
	func _left_room(room: String) -> void:
		var light = world.light_of(room)
		if not light.is_empty() and bool(light["lit"]) and not world.awake_in(room, agent):
			world.set_light(str(light["id"]), false, agent)

	## Every lamp of a room with nobody awake in it, off (as they go to sleep).
	func _lights_out() -> void:
		for id in world.lights:
			var light: Dictionary = world.lights[id]
			if bool(light["lit"]) and not world.awake_in(str(light["room"]), agent):
				world.set_light(str(id), false, agent)

	# --------------------------------------------------------- household modes --
	## normal: their day as usual (back if they were away); quiet: no conversation started,
	## only the being answered; elsewhere: out of the room and kept out; away: out of the
	## house. immediate: there at once instead of walking. A scenario's script outranks it.
	##
	## Returns their mode's state.
	func set_mode(new_mode: String, room: String = "", immediate: bool = false) -> Dictionary:
		var me = agent
		var old: String = mode
		mode = new_mode
		mode_since = world.tick
		mode_room = room if new_mode == "elsewhere" else ""
		_was_zone = _zone_now()
		if (old == "elsewhere" or old == "away") and new_mode != "away" and not (old == "elsewhere" and new_mode == "elsewhere"):
			_returning_until = world.tick + RETURN_TICKS
		if scripted:
			return mode_state()
		if new_mode == "quiet" and old != "quiet":
			replies = []                   # quiet from now: nothing already on their lips
		if new_mode == "away":
			_go_away(immediate)
			return mode_state()
		if old == "away":                  # back: the part of the day they would be in
			if immediate:
				settle()
				var kept = []
				for st in plan:
					if str(st[0]) != "say":
						kept.append(st)
				plan = kept
				state = {}
				_was_zone = _zone_now()
			else:
				_resume_quietly = true
				current = null
		elif old == "elsewhere" and (_kept_out or plan.is_empty()):
			_resume_quietly = true         # what was skipped: the day's part again
			current = null
		_kept_out = false
		if new_mode == "elsewhere":
			if goal != null:
				var leads := false
				for st in plan:
					if _leads_in(st):
						leads = true
				if leads:
					_end_goal("cancelled", "keeping out of the %s" % room)
			if immediate and me.present and _zone_now() == room:
				if me.holding != null:
					world.move_thing(str(me.holding), "floor", Vector2(me.x, me.y))
				_stand_now()
				var wp: Vector2 = world.layout.waypoints[_refuge()]
				var spot: Vector2 = world.free_spot(wp.x, wp.y, me.id)
				me.x = spot.x
				me.y = spot.y
				world._sync_body(me, true)
				state = {}
				_kept_out = true
		return mode_state()

	## Their household mode as the status reports it: the mode, the room kept out of, since
	## when, where they are, and whether a scenario scripts them.
	func mode_state() -> Dictionary:
		var me = agent
		return {"name": me.name, "mode": mode, "room": mode_room if mode_room != "" else null, "since": mode_since,
			"present": me.present, "zone": _zone_now(), "scripted": scripted}

	## The room they are in, or "away".
	func _zone_now() -> String:
		return world.layout.zone_at(Vector2(agent.x, agent.y)) if agent.present else "away"

	## Stands them up at once, awake, off any seat.
	func _stand_now() -> void:
		var me = agent
		me.posture = "standing"
		me.seat = null
		me.seat_z = 0.0
		me.asleep = false
		world._sync_body(me, true)

	## Sends them out of the house (household mode "away"): a goal ends, nothing more is
	## said. At once (``immediate``), they put down what they hold and are gone; otherwise
	## they wake, stop their film, stand, put away what they hold and walk out.
	func _go_away(immediate: bool) -> void:
		var me = agent
		if goal != null:
			_end_goal("cancelled", "asked to leave the house", false)
		awaiting = {}
		replies = []
		state = {}
		if not me.present:
			plan = []
			return
		if immediate:
			if me.holding != null:
				world.move_thing(str(me.holding), "floor", Vector2(me.x, me.y))
			_stand_now()
			world._set_body_present(me, false)
			world._sync_body(me, true)
			plan = []
		else:
			var steps = []
			if me.asleep:
				steps.append(["verb", "wake"])
			steps.append_array([["screen", "stop"], ["stand"], ["put_away"], ["leave"]])
			plan = steps
		doing = "going out"

	func _leaving() -> bool:
		for st in plan:
			if str(st[0]) == "leave":
				return true
		return false

	## Whether they answer this speaker in their household mode: in quiet only the being, away
	## no one (a scenario's script outranks both).
	func _may_answer(speaker) -> bool:
		if scripted:
			return true
		return mode == "normal" or mode == "elsewhere" or (mode == "quiet" and speaker.kind == "being")

	## Etiquette (quiet, elsewhere): not a word while a visitor near the being speaks.
	func _holding_back() -> bool:
		if (mode != "quiet" and mode != "elsewhere") or scripted:
			return false
		for v in world.agents.values():
			if v.kind != "visitor" or not v.present or v.speaking_until + PAUSE_TICKS < world.tick:
				continue
			for b in world.agents.values():
				if b.kind != "being" or not b.present:
					continue
				if Vector2(v.x - b.x, v.y - b.y).length() <= ETIQUETTE_METRES or \
						world.layout.zone_at(Vector2(v.x, v.y)) == world.layout.zone_at(Vector2(b.x, b.y)):
					return true
		return false

	## Where to wait out of the session's room: their day's own place if it is not in it,
	## else the first of REFUGES that is not.
	func _refuge() -> String:
		var candidates = []
		var planned: Dictionary = world.plans.get(routine, {})
		if planned.has("where"):
			candidates.append(str(planned["where"]))
		for z in REFUGES:
			for wp in world.layout.zone_waypoints.get(z, []):
				candidates.append(str(wp))
		for nm in candidates:
			if world.layout.waypoints.has(nm) and not HIDDEN_PLACES.has(nm) and _well_inside(world.layout.waypoints[nm]):
				return nm
		return "gate"

	## A place well inside a room other than the session's (not a doorway on its edge).
	func _well_inside(pt: Vector2) -> bool:
		var zone: String = world.layout.zone_at(pt)
		if zone == mode_room or zone == "away":
			return false
		for off in [Vector2(0.5, 0.0), Vector2(-0.5, 0.0), Vector2(0.0, 0.5), Vector2(0.0, -0.5)]:
			if world.layout.zone_at(pt + off) != zone:
				return false
		return true

	func _believed_point(thing) -> Array:
		if thing == null or str(thing) == "" or agent.holding == str(thing):
			return []
		var b = where_is(str(thing))
		if b == null or world.agents.has(str(b["where"])):
			return []
		return [Vector2(float(b["x"]), float(b["y"]))]

	func _target_point(target) -> Array:
		if target is Vector2 or target is Array:
			return [_point(target)]
		var t := str(target)
		if world.layout.waypoints.has(t) or world.furniture.has(t) or world.things.has(t) or world.agent(t) != null:
			return [_point(t)]
		return []

	## Where a step would take them (or what it reaches for), as far as can be told.
	func _destinations(step: Array) -> Array:
		var me = agent
		var out = []
		match str(step[0]):
			"goto", "sit", "rest":
				if step.size() > 1:
					out.append_array(_target_point(step[1]))
			"give":
				if step.size() > 2:
					out.append_array(_target_point(step[2]))
			"fetch":
				if step.size() > 1:
					out.append_array(_believed_point(step[1]))
			"put":
				var thing = step[1] if step.size() > 2 else me.holding
				var target: String = str(step[2]) if step.size() > 2 else str(step[1])
				out.append_array(_believed_point(thing))
				if world.furniture.has(target) or world.things.has(target):
					out.append_array(_target_point(target))
			"fire":
				var hearth: String = str(step[2]) if step.size() > 2 else "hearth"
				if world.furniture.has(hearth):
					out.append_array(_target_point(hearth))
			"open", "close":
				if step.size() > 1 and world.things.has(str(step[1])):
					out.append_array(_target_point(step[1]))
			"verb":
				if step.size() > 2 and step[2] != null and str(step[2]) != me.id:
					var t := str(step[2])
					if world.furniture.has(t) or world.things.has(t) or world.agents.has(t):
						out.append_array(_target_point(t))
			"screen":
				if step.size() > 1 and str(step[1]) == "play" and world.activities != null:
					for sid in world.activities.screens:
						if world.furniture.has(sid):
							out.append(world.furniture[sid]["center"])
		return out

	## In mode elsewhere: whether a step would take them into the session's room.
	func _leads_in(step: Array) -> bool:
		if mode_room == "":
			return false
		for pt in _destinations(step):
			if world.layout.zone_at(pt) == mode_room:
				return true
		return false

	## elsewhere: skip what would take them into the room; if in it, go out first.
	##
	## Up to 32 steps are skipped.
	func _keep_out() -> void:
		var me = agent
		for _i in 32:
			if plan.is_empty() or not _leads_in(plan[0]):
				break
			plan.pop_front()
			state = {}
			_kept_out = true
		if _zone_now() != mode_room:
			return
		var refuge := _refuge()
		if not plan.is_empty():
			var head: Array = plan[0]
			var k := str(head[0])
			if (k == "goto" and head.size() > 1 and str(head[1]) == refuge) or k == "leave" \
					or (k == "verb" and head.size() > 1 and str(head[1]) == "wake"):
				return
		plan.push_front(["goto", refuge])
		if me.asleep:
			plan.push_front(["verb", "wake"])
		state = {}
		_kept_out = true

	## Their zone changed. Leaving the session's room (elsewhere) or on their way out of the
	## house (away), beings and visitors in the room they leave notice it; coming back after
	## a mode ends, those in the room they come into do.
	func _moved(before: String, after: String) -> void:
		var me = agent
		var moving: bool = not scripted and ((mode == "elsewhere" and before == mode_room) or mode == "away")
		var returning: bool = world.tick <= _returning_until and after != "away"
		if not (moving or returning):
			return
		for other in world.agents.values():
			if (other.kind != "being" and other.kind != "visitor") or not other.present or other.asleep:
				continue
			var where: String = world.layout.zone_at(Vector2(other.x, other.y))
			var who: String = me.name if other.known.has(me.id) else "someone"
			if moving and where == before:
				world._event(other, ("%s left" % who) if after == "away" else ("%s left the %s" % [who, before]))
			elif returning and where == after:
				world._event(other, "%s came into the %s" % [who, after])
				_returning_until = -1
		load("res://scripts/people.gd").note_household(world, {"tick": world.tick, "clock": C.r4(world.clock()),
			"day": world.day(), "kind": "moved", "person": me.name, "from": before, "to": after, "mode": mode})

	# ------------------------------------------------------------------ steps --
	## Runs their plan for this tick: the first step that needs the tick gives the action
	## for their body; steps that take no time (up to eight) run one after another. An
	## emptied plan ends a hosted goal, and the routine carries on.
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

	## Runs one step of a plan: [whether the step is done, the action for this tick, or null
	## when it took no time]. Steps: say, wait, verb, drop, stand, look, arrive, leave,
	## rest, give, fidget, goto, face, sit, fetch, put, open, close, put_away, fire, lock,
	## unlock, shut, restock, screen, tidy and life (the mirror play's own, household_life.gd).
	func _exec(step: Array) -> Array:
		var kind: String = step[0]
		var me = agent
		match kind:
			"say":
				if mode == "quiet" and not scripted:
					return [true, null]            # quiet: the routine's lines go unsaid
				if _holding_back():
					return [false, null]           # a visitor is speaking to the being: wait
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
					var g: Vector2 = world.layout.gate + Vector2(0.0, 0.4)    # by the gate, and in at the door
					if not world.household_spots.outside():                   # no door out in this home: by its way in
						g = world.layout.waypoints[world.household_spots.entrance]
					world._set_body_present(me, true)
					var spot: Vector2 = world.free_spot(g.x, g.y, me.id)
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
				return _open_close(str(step[1]), kind)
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
				var hearth: String = str(step[2]) if step.size() > 2 else "hearth"
				if not world.furniture.has(hearth):
					return [true, null]            # no hearth in this house (household_spots.gd)
				if not state.get("there", false):
					var r: Array = _goto(hearth)
					if not r[0]:
						return r
					state["there"] = true
				world.set_fire(bool(step[1]), hearth)
				world._noise("crackle" if bool(step[1]) else "hiss", world.furniture[hearth]["center"].x,
					world.furniture[hearth]["center"].y, 0.3, "")
				return [true, null]
			"unlock", "lock":
				if world.doors.has(str(step[1])) and bool(character.get("key", false)):
					var door: Dictionary = world.doors[str(step[1])]
					door["locked"] = kind == "lock"
					var mid: Vector2 = (door["a"] + door["b"]) * 0.5
					world._noise("click", mid.x, mid.y, 0.2, "")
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
				if str(step[1]) == "play" and mode == "quiet" and not scripted:
					return [true, null]            # quiet: nothing put on
				if world.activities != null:
					world.activities.person_screen(me, str(step[1]))
				return [true, null]
			"life":                                # the mirror play (household_life.gd)
				return Life.step(self, step)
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
	## Someone spoke to this person and it is their turn. Hosted (and no scenario running),
	## their model gets reply_grace_seconds to answer, and the template answers if it has
	## not; a question about what they are is always the owner's.
	func _respond(speaker, text: String) -> void:
		var People = load("res://scripts/people.gd")
		var asks: bool = People.asks_nature(text)
		if hosted and not scripted and not asks:
			var fallback: String = world.mind.answer(self, speaker, text)
			var uid = _note_addressed(speaker, text, null)
			var grace = float(People.host_settings().get("reply_grace_seconds", 12.0))
			awaiting[uid] = {"fallback": fallback, "due": world.tick + maxi(1, int(grace / C.TICK_SECONDS)),
				"to": speaker.id}
			return
		var reply: String = world.mind.reply(self, speaker, text)
		if reply != "":
			_queue(reply, false, true, speaker.id)
		else:
			_thinking.append(speaker.id)       # their model is answering: the turn waits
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

	## The model did not answer in time (or is set aside): the template's answer.
	func _answer_awaiting(all_: bool) -> void:
		var keys = awaiting.keys()
		keys.sort()
		for uid in keys:
			var e: Dictionary = awaiting[uid]
			if all_ or world.tick >= int(e["due"]):
				awaiting.erase(uid)
				if str(e["fallback"]) != "":
					_queue(str(e["fallback"]), true, true, str(e.get("to", "")))
				else:
					conversations.said(str(e.get("to", "")))

	## Taken (``on``) or let go by a person-runner; let go, a goal ends, the template
	## answers what their model had not, and the routine carries on.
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

	## [accepted, what it became or why not]
	##
	## A goal their runner chose (``g``, with words to say when it talks): checked against
	## what they can do now (in the house, awake, their household mode, a scenario),
	## expanded into their own steps (``expand_goal``), and run, the routine set aside until
	## it is done, cancelled or its time (goal_max_seconds) is up. "routine" ends it. Words
	## of their own count toward the minute's bound and are guarded.
	func host_goal(g, say, reply_to = null) -> Array:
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
		if mode == "away":
			return [false, "%s is going out of the house (household mode: away)" % me.name]
		if mode == "quiet" and do_ == "talk" and reply_to == null:
			return [false, "the household is quiet: speak only when the young one speaks to you"]
		if goal != null and JSON.stringify(goal["goal"], "", true) == JSON.stringify(g, "", true):
			return [true, "already doing that"]   # a model repeating itself: let it run
		var r: Array = expand_goal(g)
		if str(r[1]) != "":
			return [false, r[1]]
		var steps: Array = r[0]
		if mode == "elsewhere":
			for st in steps:
				if _leads_in(st):
					return [false, "keep out of the %s for now (household mode: elsewhere)" % mode_room]
		if say != null and str(say) != "" and do_ == "talk":
			var answered = null
			var uid0 := _uid(reply_to)
			if uid0 >= 0:
				answered = awaiting.get(uid0, null)
				awaiting.erase(uid0)
			if answered == null:               # words of their own: the minute's bound
				if not conversations.may_say(world.tick):
					return [false, _enough()]
				conversations.spoke(world.tick)
			steps.append(["say", People.guard(People._one_line(str(say)).left(300), me.name)[0]])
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

	## [spoken, the line or why not, why it was guarded or ""]
	##
	## Words their runner chose: guarded, and said as their answer to what ``reply_to``
	## names (if the template has not answered it already), or as words of their own within
	## the minute's bound. Not while a scenario runs, nor away or asleep, nor unasked when
	## the household is quiet.
	func host_say(text: String, reply_to) -> Array:
		var me = agent
		var People = load("res://scripts/people.gd")
		if scripted:
			return [false, "a scenario is running: people follow its script", ""]
		if not me.present or me.asleep:
			return [false, "%s is %s" % [me.name, "asleep" if me.asleep else "not in the house"], ""]
		var line: String = People._one_line(text).left(300)
		if line == "":
			return [false, "nothing to say", ""]
		if mode == "quiet" and reply_to == null:
			return [false, "the household is quiet: speak only when the young one speaks to you", ""]
		var g: Array = People.guard(line, me.name)
		line = g[0]
		var to := ""
		if reply_to != null:
			var uid := _uid(reply_to)
			if uid < 0:
				return [false, "reply_to is the id of what was said to them", ""]
			if not awaiting.has(uid):
				return [false, "too late: the template already answered", g[1]]
			to = str(awaiting[uid].get("to", ""))
			awaiting.erase(uid)
		elif not conversations.may_say(world.tick):
			return [false, _enough(), g[1]]    # unasked: the minute's bound
		else:
			conversations.spoke(world.tick)
		_queue(line, true, true, to)
		return [true, line, g[1]]

	## What was said to them, by its id (a JSON number arrives as a float); -1 if none.
	static func _uid(reply_to) -> int:
		if reply_to is int or reply_to is float:
			return int(reply_to)
		if reply_to is String and reply_to.is_valid_int():
			return int(reply_to)
		return -1

	func _enough() -> String:
		return "%s has said enough for now (%d lines a minute at most): speak when someone speaks to you" % [
			agent.name, Conversation.PER_MINUTE]

	func _check_goal() -> void:
		if goal != null and world.tick >= int(goal["deadline"]):
			_end_goal("cancelled", "it took too long")

	## Ends the goal under way, with how and why (kept for the runner): the routine they set
	## aside comes back, and after a goal done, a hosted person waits a moment for their
	## model to choose again.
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

	## What this person senses, egocentric like a being's observation: what their eyes see
	## now (their wide field) and everything heard, sounded and felt since the last one.
	##
	## Their body's state stands at full health (people have no needs here).
	func observation() -> Dictionary:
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

	## Where a belief says a thing is, in words: "right here with me", "with Tobias", "on
	## the table in the kitchen", "in the box in the living room", "on the floor in the
	## hall".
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
			var inside: bool = k == "sink" or bool(world.furniture[where].get("opens", false))
			return ("in the " if inside else "on the ") + k + " " + room
		if world.things.has(where):
			return "in the %s %s" % [world.things[where].kind, room]
		return ("on the floor " + room) if zone != "garden" else "on the ground in the garden"

	## One message for the runner: the observation, and their own state: routine, goal,
	## what was said to them, their beliefs (never the world's truth), and what they know
	## today of the household's life (household_life.gd's known: dinner, what happened).
	func perception() -> Dictionary:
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
			"awaiting": pending, "beliefs": list, "inside": inside_out,
			"household": {"mode": mode, "room": mode_room if mode_room != "" else null},
			"today": Days.today(world),        # the date, the day, where they live
			"known": Life.known(self)}         # dinner, what happened: theirs to know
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

	## The place a model's word names: a room (its first waypoint), "living", "outside" or
	## "garden" (the porch), a waypoint, or furniture by id or kind; "" for none.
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

	## [value, ""] or [null, why not] for one goal argument of a type.
	##
	## Types: seconds (clamped to 1..goal_max_seconds), place, thing, person, and the others
	## a goal names (see below).
	func resolve_arg(kind: String, raw) -> Array:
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
						if f.get("surface", null) == null and not bool(f.get("drink", false)) and not bool(f.get("stove", false)) \
								and not bool(f.get("opens", false)):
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
				for fid in world.furniture:                # the fridge
					if bool(world.furniture[fid].get("opens", false)) and \
							(_norm(raw) == _norm(fid) or _norm(raw) == _norm(world.furniture[fid]["kind"])):
						return [str(fid), ""]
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

	## [steps, ""] or [[], why not]: a goal the model chose, as this person's own steps.
	##
	## Its arguments are resolved by type (``resolve_arg``, defaults from the goals' menu),
	## "$arg" and "@card-field" in its steps filled in, and its spots mapped to this house;
	## a goal that needs what the house lacks is refused.
	func expand_goal(g: Dictionary) -> Array:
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
		var adapted: Array = world.household_spots.adapt_steps(steps)   # this house's own spots (or none)
		for lacking in adapted[1]:
			if not str(lacking).begins_with("$") and not str(lacking).begins_with("@"):
				return [[], "%s: there is no %s in this house" % [do_, lacking]]
		return [adapted[0], ""]

	## Lie down in their own bed and sleep; woken, they stay awake while someone talks to
	## them, then sleep again. Never done: the routine's next part ends it.
	##
	## Woken, they stay up 150 ticks (30 s) after anyone last talked with them, then put out
	## the lamps and sleep again. A failed lie-down is tried again 50 ticks later.
	func _rest(furn: String) -> Array:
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
				_lights_out()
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

	## Take what they hold to someone and hand it over.
	##
	## After six tries to get within reach, they give up.
	func _give(thing_id: String, to: String) -> Array:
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

	## Moving on its own: small turns, a step now and then, a wave; never in step with
	## anyone else (the look-alike's way of standing about).
	##
	## Every eight ticks a new small turn and step are drawn; it drifts no more than 0.6 rad
	## from its heading or 0.5 m from where it began, and waves now and then (2% of ticks).
	func _fidget(seconds: float) -> Array:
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
		var r: Array = _goto(world.household_spots.spot("gate")[0])   # or the way in, with no door out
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

	## A plan point for a target: a point as it is, a waypoint, furniture's approach (else
	## its middle), 0.6 m before a door on their own side, a thing or a body where it is;
	## where they stand for anything else.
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
		if world.doors.has(t):                       # before it, on their own side (any house)
			var d: Dictionary = world.doors[t]
			var mid: Vector2 = (d["a"] + d["b"]) * 0.5
			var n: Vector2 = (d["b"] - d["a"]).orthogonal().normalized()
			if (Vector2(agent.x, agent.y) - mid).dot(n) < 0.0:
				n = -n
			return mid + n * 0.6
		if world.things.has(t):
			var p: Vector3 = world.thing_position(world.things[t])
			return Vector2(p.x, p.y)
		var a = world.agent(t)
		if a != null:
			return Vector2(a.x, a.y)
		return Vector2(agent.x, agent.y)

	## Turns towards a target: a piece of furniture itself (its middle), else the point it
	## stands for; done when facing it.
	func _face(target) -> Array:
		var me = agent
		var p = _point(target)
		if typeof(target) == TYPE_STRING and world.furniture.has(target):
			p = world.furniture[target]["center"]      # the piece itself, not the place to stand at it
		var want = atan2(p.y - me.y, p.x - me.x)
		var delta = C.wrap(want - me.heading)
		if absf(delta) < 0.1:
			return [true, null]
		return [false, {"turn": clampf(delta / (C.TURN_RATE * C.TICK_SECONDS), -1.0, 1.0)}]

	## A spot to stand by a point: the nearest (to where they are) of twelve directions at
	## 0.55, 0.75 or 0.95 m with room for their body and no wall to the point, else any free
	## spot near it.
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

	## The way to a point: straight there when it is in the same room and the way is clear,
	## else through the house's waypoints (from the clear one nearest them to the one
	## nearest the point), then to the point.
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

	## The waypoint of a room nearest a point, among those they can walk straight to from it
	## (any of the room's when none is clear; any of the house's when the room has none).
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

	## One tick of walking to a target (a waypoint, furniture's approach, a point before a
	## door, a spot by a thing or a person): its route is worked out once (``route``), then
	## followed waypoint by waypoint at their own pace. A closed door in the way is opened
	## (unlocked first by the one with the key; anyone else says it is locked and gives up).
	## Stuck for 40 ticks they skip a waypoint; for 100, they are moved to a free spot by
	## the next one. [arrived, the action].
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
				if not world.within_reach(me, "door", door):
					# Near it but turned away (a hand reaches only so far round): turn to it
					# first, or they try to open it for ever, "too far to reach".
					var f: Array = _face((door["a"] + door["b"]) * 0.5)
					if not f[0]:
						return f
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

	## One tick of fetching a thing, from their beliefs only: they go where they believe it
	## is, look, and take it (opening its box or the fridge first). Where it is not, they
	## say so and search the rooms in order (``_search_order``), looking round in each; a
	## belief found again sends them back to it. Someone else holding it is said; a thing
	## not found anywhere is given up on.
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
			var turned: Array = _face(Vector2(float(belief["x"]), float(belief["y"])))
			if not turned[0]:                  # turn to where it should be first
				return turned
			var holder := str(belief["where"])
			if world.shut_in(holder) and not state.get("opened", false):
				state["opened"] = true         # in the fridge: open it, look in, close it after
				plan.insert(1, ["verb", "close", holder])
				return [false, {"verb": "open", "target": holder}]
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
		for zone in _search_order():
			if searched.has(zone):
				continue
			if mode == "elsewhere" and zone == mode_room and not scripted:
				continue
			var wp: Array = world.layout.zone_waypoints.get(zone, [])
			var r2: Array = _goto(wp[0])
			if not r2[0]:
				return r2
			look(TAU)
			searched.append(zone)
			state.erase("route")
			return [false, {}]
		_queue("I can't find the %s." % kind)
		return [true, null]

	## The rooms to look through, in order: the designed house's order where this house has
	## those rooms (an imported home's aliases count, once each), then its other rooms; the
	## garden only if a door leads there.
	func _search_order() -> Array:
		var layout = world.layout
		var seen := {}
		var out := []
		var rooms: Array = SEARCH_ORDER.duplicate()
		for z in layout.zones:
			rooms.append(str(z["name"]))
		for zone in rooms:
			var names := []
			for n in layout.zone_waypoints.get(zone, []):
				if layout.waypoints.has(n):
					names.append(str(n))
			if names.is_empty() or seen.has(names[0]) or out.has(zone):
				continue
			if zone == "garden" and not world.household_spots.outside():
				continue
			seen[names[0]] = true
			out.append(zone)
		return out

	## One tick of putting a thing somewhere: fetched first when they do not hold it, then
	## taken within reach of the target and put on or in it (a box's lid or the fridge
	## opened first and closed after). Where it went is believed after the tick
	## (``after_tick``). A target that is not there: dropped.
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
		var lidded: bool = (dest[0] == "thing" and dest[1].lid) or (dest[0] == "furniture" and bool(dest[1].get("opens", false)))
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
			var f: Array = _turn_to_reach(dest[0], dest[1])
			if not f[0]:
				return f
		if lidded and not bool(dest[1].open if dest[0] == "thing" else dest[1].get("open", false)):
			return [false, {"verb": "open", "target": target}]   # the box's lid or the fridge: open it first
		if lidded:
			plan.insert(1, ["verb", "close", target])            # and close it after
		_after_put = [thing_id, target]
		return [true, {"verb": "put", "target": target}]

	## Near enough but turned away from it: turn to face it first (a hand reaches only so far
	## round). Already within reach, nothing to do. (Without it, a person putting a thing in
	## something at their back was told it is too far to reach and dropped it on the floor.)
	func _turn_to_reach(kind: String, obj) -> Array:
		if world.within_reach(agent, kind, obj) or int(state.get("turned", 0)) > 40:
			return [true, null]
		state["turned"] = int(state.get("turned", 0)) + 1
		var centre: Vector2 = obj["center"] if kind == "furniture" else Vector2(world.thing_position(obj).x, world.thing_position(obj).y)
		return _face(centre)

	## Go up to a door, a box or the fridge and open or close it (the reference world's).
	##
	## They stand before a door on their own side, at a fridge's front, or by a box, face
	## it, and open or close it; nothing when it is already so, or is not a thing that
	## opens.
	func _open_close(target: String, verb: String) -> Array:
		var me = agent
		var r = world.resolve(me, target)
		var kind = r[0]
		var obj = r[1]
		if not (kind == "door" or (kind == "thing" and obj.lid) or (kind == "furniture" and bool(obj.get("opens", false)))):
			return [true, null]
		var is_open: bool = obj.open if kind == "thing" else bool(obj.get("open", false))
		if is_open == (verb == "open"):
			return [true, null]
		var centre: Vector2
		if kind == "door":
			var mid: Vector2 = (obj["a"] + obj["b"]) * 0.5
			var n: Vector2 = (obj["b"] - obj["a"]).orthogonal().normalized()
			if (Vector2(me.x, me.y) - mid).dot(n) < 0.0:
				n = -n
			centre = mid
			if not state.has("spot"):
				state["spot"] = mid + n * 0.6           # before it, on their own side
		elif kind == "furniture":                        # the fridge: stand at its front
			centre = obj["center"]
			if not state.has("spot"):
				var ap = obj.get("approach", null)
				state["spot"] = Vector2(float(ap[0]), float(ap[1])) if ap != null else stand_near(centre.x, centre.y)
		else:
			var tp: Vector3 = world.thing_position(obj)
			centre = Vector2(tp.x, tp.y)
			if not state.has("spot"):
				state["spot"] = stand_near(centre.x, centre.y)
		if not world.within_reach(me, kind, obj):
			var g: Array = _goto(state["spot"])
			if not g[0]:
				return g
		var f: Array = _face(centre)
		if not f[0]:
			return f
		return [true, {"verb": verb, "target": target}]


# ------------------------------------------------------------------ how people speak --
## Where a belief says a thing is, as a person says it: "I have it", "Tobias has it", "on
## the table", "in the fridge", "in the box", "on the floor in the hall".
static func describe_where(world, person, b: Dictionary) -> String:
	var where = str(b["where"])
	if world.agents.has(where):
		return "I have it" if where == person.agent.id else "%s has it" % world.agents[where].name
	if world.furniture.has(where):
		var k = str(world.furniture[where]["kind"])
		return ("in the " if k == "sink" or bool(world.furniture[where].get("opens", false)) else "on the ") + k
	if world.things.has(where):
		return "in the " + str(world.things[where].kind)
	var kinds = {}
	for spec in world.layout.things:
		kinds[spec["id"]] = spec["kind"]
	if kinds.has(where):
		return "in the " + str(kinds[where])
	return "on the floor in the " + str(b["zone"])
