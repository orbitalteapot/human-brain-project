# The household's life with the young one, as world/household_life.py keeps it in the reference
# world (docs/people.md, "A life that asks of it"): what it cannot know by itself, so that asking
# the right person pays (dinner's plan, only the cook's; what happened in a room, only whoever
# was there; where something was put while it was elsewhere, their beliefs as always); things
# each of them tells it by name, once a day, and "who was it?" asked by someone else on a later
# day; and Tobias at the hall mirror with it on some days (waving, pointing, making faces; never
# a mark, a touch or a cover). Everything said is the household file's "life" section, which
# both worlds read; every change is a household event, kept beside the modes' and reported with the
# status ("life": the counts and the last 50). tests/godot_household_life_checks.gd holds it to the
# same lines.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Conversation = preload("res://scripts/conversation.gd")
const Days = preload("res://scripts/household_days.gd")
const Calendar = preload("res://scripts/calendar.gd")

## How close to the mirror's standing spot it counts as having come to play (metres).
const AT_MIRROR := 3.0
## How long a pulled face shows (ticks: two seconds).
const FACE_TICKS := 10
## How many of its events a world keeps (the status shows the last 50), as it keeps the modes'.
const KEEP := 500

static var _patterns: Dictionary = {}         # pattern text -> RegEx
static var _word := RegEx.create_from_string("[a-z0-9]+")


## people.gd, loaded when first needed (it preloads this script).
static func _people():
	return load("res://scripts/people.gd")


## The household file's "life" section ({} for none of this).
static func section() -> Dictionary:
	return _people().data().get("life", {})


static func _re(pattern: String) -> RegEx:
	if not _patterns.has(pattern):
		var re := RegEx.create_from_string(pattern)
		if re == null or not re.is_valid():
			push_error("household life: a pattern does not compile: %s" % pattern)
			re = null
		_patterns[pattern] = re
	return _patterns[pattern]


## The first match of any of ``patterns`` in ``text``, or null.
static func _match(patterns: Array, text: String):
	for p in patterns:
		var re = _re(str(p))
		if re != null:
			var found = re.search(text)
			if found != null:
				return found
	return null


## A line's words, lower case, letters and digits only.
static func words(text: String) -> Array:
	var out := []
	for m in _word.search_all(text.to_lower()):
		out.append(m.get_string())
	return out


## The world's life state (made on first use, kept on the world as metadata): what was told
## (in order), each one's next fact, what each did today, today's happenings, who waits for
## its answer, the mirror play under way, its events (the last KEEP) and the counts.
static func of(world) -> Dictionary:
	if not world.has_meta("household_life"):
		world.set_meta("household_life", {"told": [], "next_fact": {}, "done": {}, "news": {}, "awaiting": {},
			"mirror": null, "events": [], "counts": {"told": 0, "asked_who": 0, "right": 0, "wrong": 0, "silent": 0,
				"asked": 0, "asked_knew": 0, "news": 0, "put": 0, "mirror": 0, "mirror_came": 0}})
	return world.get_meta("household_life")


## Keeps a household event of ``kind`` (the last KEEP) and returns it.
static func note(world, kind: String, fields: Dictionary) -> Dictionary:
	var entry := {"tick": world.tick, "clock": C.r4(world.clock()), "day": world.day(), "kind": kind}
	entry.merge(fields)
	var kept: Array = of(world)["events"]
	kept.append(entry)
	while kept.size() > KEEP:
		kept.remove_at(0)
	return entry


## The household's life with it, for the status ("life"): its counts and its last 50 events.
static func summary(world) -> Dictionary:
	var life := of(world)
	var kept: Array = life["events"]
	return {"counts": (life["counts"] as Dictionary).duplicate(), "events": kept.slice(maxi(0, kept.size() - 50))}


static func _zone(world, x: float, y: float) -> String:
	return world.layout.zone_at(Vector2(x, y))


## The being nearest ``person``, awake and present in the same room within ``metres`` (ties by
## id), or null.
static func being_near(person, metres: float):
	var world = person.world
	var me = person.agent
	if not me.present or me.asleep:
		return null
	var room := _zone(world, me.x, me.y)
	var best = null
	var best_d := INF
	for other in world.agents.values():
		if other.kind != "being" or not other.present or other.asleep:
			continue
		var d := Vector2(other.x - me.x, other.y - me.y).length()
		if d > metres or _zone(world, other.x, other.y) != room:
			continue
		if best == null or d < best_d or (d == best_d and str(other.id) < str(best.id)):
			best = other
			best_d = d
	return best


## Whether ``person`` may begin something with ``being`` now (world/household_life.py's
## may_begin): their day as usual, nothing of theirs still to say, no answer awaited and no
## mirror play under way, no conversation going, not resting from one with it, a line left
## this minute, greeted it today, and ``quiet_seconds`` since they last spoke with it.
static func may_begin(person, being, quiet_seconds: float) -> bool:
	var world = person.world
	if person.scripted or person.mode != "normal" or person.goal != null or not person.talks or person.silent_twin:
		return false
	if not person.replies.is_empty() or not person._thinking.is_empty() or not person.awaiting.is_empty() \
			or person._holding_back():
		return false
	var life := of(world)
	if (life["awaiting"] as Dictionary).has(person.agent.name) or \
			(life["mirror"] != null and life["mirror"]["person"] == person.agent.name):
		return false                       # still waiting for its answer, or at the mirror
	var talk = person.conversations
	if talk.budget_left(world.tick) <= 0 or not talk.open.is_empty() or talk.resting.has(being.id):
		return false
	if int(person.greeted.get(being.id, -1)) != world.day():
		return false
	return world.tick - int(person.conversing.get(being.id, -1000000000)) >= int(round(quiet_seconds / C.TICK_SECONDS))


static func _begin(person, being, line: String) -> void:
	var world = person.world
	person._queue(line, true)
	person.conversations.opened(world.tick, being.id)
	person.conversing[being.id] = world.tick


## ``person``'s part of the household's life this tick (world/household_life.py's tick): an
## answer that never came, today's happening, then at most one of the mirror play, "who was
## it?" and something of their own told, each once a day.
static func tick(person) -> void:
	var world = person.world
	var spec := section()
	if spec.is_empty() or not person.agent.present:
		return
	var life := of(world)
	var name: String = person.agent.name
	var waiting = life["awaiting"].get(name, null)
	if waiting != null and world.tick > int(waiting["until"]):
		_settle(person, waiting, null)
	_witness(person, life, spec)
	var play = life["mirror"]
	if play != null and play["person"] == name:
		var ending := false
		for s in person.plan:
			if s.size() > 1 and str(s[0]) == "life" and str(s[1]) == "mirror_end":
				ending = true
		if not ending:
			_mirror_end(person, life, true)     # a scenario, a mode or their day took them
	if person.scripted or person.mode != "normal":
		return
	var quiet := float(spec.get("quiet_seconds", 30.0))
	var mirror: Dictionary = spec.get("mirror", {})
	if str(mirror.get("who", "")) == name and _mirror_due(person, life, mirror):
		var near = being_near(person, float(mirror.get("near", 6.0)))
		if near != null and may_begin(person, near, quiet):
			_mirror_begin(person, life, mirror, near)
			return
	var being = being_near(person, float(spec.get("near", 4.0)))
	if being == null or not may_begin(person, being, quiet):
		return
	if int(life["done"].get(name + "|ask", -1)) != world.day() and ask_who(person, being):
		return
	if int(life["done"].get(name + "|tell", -1)) != world.day():
		tell(person, being)


## Tells ``being`` the next thing of ``person``'s own life, naming themselves; logged ("told").
## False when they have told everything they have.
static func tell(person, being) -> bool:
	var world = person.world
	var told: Dictionary = section().get("told", {})
	var life := of(world)
	var name: String = person.agent.name
	var facts: Array = told.get("facts", {}).get(name, [])
	life["done"][name + "|tell"] = world.day()
	var index := int(life["next_fact"].get(name, 0))
	if index >= facts.size():
		return false
	var topic := str(facts[index][0])
	var fact := str(facts[index][1])
	life["next_fact"][name] = index + 1
	var intro := str(told.get("intro", "I'm {teller}, and here's my news:")).format({"teller": name})
	_begin(person, being, "%s %s" % [intro, fact])
	var key := "%s:%d" % [name, index]
	life["told"].append({"fact": key, "teller": name, "topic": topic, "day": world.day(), "tick": world.tick,
		"to": being.name, "asked": false})
	life["counts"]["told"] += 1
	note(world, "told", {"person": name, "to": being.name, "fact": key, "topic": topic})
	return true


## Asks ``being`` who told it the oldest thing someone else told it on an earlier day that
## nobody has asked about, and waits listen_seconds for its answer. False when there is none.
static func ask_who(person, being) -> bool:
	var world = person.world
	var spec := section()
	var told: Dictionary = spec.get("told", {})
	var life := of(world)
	var name: String = person.agent.name
	life["done"][name + "|ask"] = world.day()
	var fact = null
	for t in life["told"]:
		if not t["asked"] and int(t["day"]) < world.day() and t["teller"] != name and t["to"] == being.name:
			fact = t
			break
	if fact == null:
		return false
	fact["asked"] = true
	_begin(person, being, str(told.get("ask", "Someone told you about {topic}. Who was it?")).format({"topic": fact["topic"]}))
	var listen := int(round(float(spec.get("listen_seconds", 30.0)) / C.TICK_SECONDS))
	life["awaiting"][name] = {"being": being.id, "to": being.name, "teller": fact["teller"], "topic": fact["topic"],
		"fact": fact["fact"], "asked": world.tick, "until": world.tick + listen}
	return true


## A line ``person`` heard: when it is the being's answer to the "who was it?" they wait on
## (its next line after the question was said), it is taken as the answer and they say who it
## was; true then (the line is not answered otherwise).
static func listen(person, speaker, text: String) -> bool:
	var world = person.world
	if not world.has_meta("household_life"):
		return false
	var waiting = of(world)["awaiting"].get(person.agent.name, null)
	if waiting == null or speaker.id != waiting["being"] or world.tick <= int(waiting["asked"]) + 1:
		return false
	_settle(person, waiting, text)
	return true


## Says who it was, after its answer (``answer``, null for none); logged ("asked_who").
static func _settle(person, waiting: Dictionary, answer) -> void:
	var world = person.world
	var told: Dictionary = section().get("told", {})
	var life := of(world)
	life["awaiting"].erase(person.agent.name)
	var teller: String = waiting["teller"]
	var right = null
	var key := "silent"
	if answer != null:
		right = words(str(answer)).has(teller.to_lower())
		key = "right" if right else "wrong"
	var defaults := {"right": "Yes! It was {teller}.", "wrong": "No, it was {teller}.",
		"silent": "It was {teller}. Never mind."}
	var line := str(told.get(key, defaults[key])).format({"teller": teller})
	if not person.scripted and person.mode == "normal":
		person._queue(line, true, answer != null, str(waiting["being"]) if answer != null else "")
		person.conversing[waiting["being"]] = world.tick
	life["counts"]["asked_who"] += 1
	life["counts"][key] += 1
	note(world, "asked_who", {"person": person.agent.name, "to": waiting["to"], "fact": waiting["fact"],
		"topic": waiting["topic"], "teller": teller, "right": right,
		"answer": null if answer == null else str(answer).left(200)})


## Today's happening in their room: seen the first time today they are in it (awake), one of
## their lines by the day; logged ("news").
static func _witness(person, life: Dictionary, spec: Dictionary) -> void:
	var world = person.world
	var me = person.agent
	var happenings: Dictionary = spec.get("news", {}).get("happenings", {})
	var mine = happenings.get(me.name, null)
	if not (mine is Dictionary) or me.asleep:
		return
	var seen = life["news"].get(me.name, null)
	if seen != null and int(seen["day"]) == world.day():
		return
	var room := str(mine.get("room", ""))
	if _zone(world, me.x, me.y) != room:
		return
	var lines: Array = mine.get("lines", [])
	if lines.is_empty():
		return
	var order: int = happenings.keys().find(me.name)
	var text := str(lines[(world.day() + order) % lines.size()])
	var there := false
	for a in world.agents.values():
		if a.kind == "being" and a.present and _zone(world, a.x, a.y) == room:
			there = true
	life["news"][me.name] = {"day": world.day(), "room": room, "text": text, "tick": world.tick}
	life["counts"]["news"] += 1
	note(world, "news", {"person": me.name, "room": room, "text": text, "being_there": there})


## [name, happening] seen today, in the household file's order.
static func _news_today(world, life: Dictionary, spec: Dictionary) -> Array:
	var out := []
	for name in spec.get("news", {}).get("happenings", {}).keys():
		var seen = life["news"].get(name, null)
		if seen != null and int(seen["day"]) == world.day():
			out.append([name, seen])
	return out


## What ``person`` knows today of the household's life, in words, for a model playing them
## (world/household_life.py's known, the person-runner's prompt): tonight's dinner, the
## happening they saw today, and who else saw one, where.
static func known(person) -> Array:
	var world = person.world
	var spec := section()
	var name: String = person.agent.name
	var out := []
	var dinner: Dictionary = spec.get("dinner", {})
	if not dinner.is_empty() and cooks_today(world):
		var cook := str(dinner.get("cook", "Nora"))
		if name == cook:
			out.append("You are cooking dinner tonight: %s, ready in the kitchen at %s." % [dish(world, dinner),
				str(dinner.get("ready_words", "about half past five"))])
		else:
			out.append("%s is cooking dinner tonight; you do not know what." % cook)
	for pair in _news_today(world, of(world), spec):
		if pair[0] == name:
			out.append("Today in the %s: %s" % [pair[1]["room"], pair[1]["text"]])
		else:
			out.append("%s was in the %s today; you were not there." % [pair[0], pair[1]["room"]])
	return out


## ``person``'s answer about dinner or what happened, or "" when ``text`` asks neither (or the
## house cooks no dinner today that they know of). The templates' answer: a person's own model
## answers from ``known`` in its place when it can.
static func answer(person, text: String) -> String:
	var spec := section()
	var dinner: Dictionary = spec.get("dinner", {})
	if not dinner.is_empty() and _match(dinner.get("asks", []), text) != null:
		return _dinner(person, dinner)
	var news: Dictionary = spec.get("news", {})
	var found = _match(news.get("asks", []), text) if not news.is_empty() else null
	if found != null:
		return _news(person, spec, found)
	return ""


## Whether the house has a stove and today is not a kept day with a day of its own.
static func cooks_today(world) -> bool:
	var found: Array = world.household_spots.spot("stove")
	if found[0] == null:
		return false
	for pair in Days.kept(Days.date_of(world)):
		if pair[1].has("schedule"):
			return false
	return true


## Tonight's dish: by weekday (Monday first) with a date, else by the world's day.
static func dish(world, dinner: Dictionary) -> String:
	var menu: Array = dinner.get("menu", ["dinner"])
	var date: String = Days.date_of(world)
	var index: int = world.day()
	if date != "":
		index = (Calendar._weekday(Calendar._days(date)) + 6) % 7    # its Sunday first, Monday 0 here
	return str(menu[index % menu.size()])


static func _dinner(person, dinner: Dictionary) -> String:
	var world = person.world
	if not cooks_today(world):
		return ""
	var cook := str(dinner.get("cook", "Nora"))
	if person.agent.name != cook:
		return str(dinner.get("ask_cook", "{cook} is cooking tonight. Ask {cook}.")).format({"cook": cook})
	var food := dish(world, dinner)
	var later: bool = world.clock() >= 5.0 and world.clock() < float(dinner.get("ready", 17.6))
	var line := str(dinner.get("before" if later else "after", "{Dish}."))
	return line.format({"Dish": food.left(1).to_upper() + food.substr(1), "dish": food,
		"ready": str(dinner.get("ready_words", ""))})


## What ``person`` says to "what happened (in the room)?": today's happening if they saw it
## there, else who did ("ask Marit"), else nothing that they know of.
static func _news(person, spec: Dictionary, found: RegExMatch) -> String:
	var world = person.world
	var news: Dictionary = spec.get("news", {})
	var none := str(news.get("none", "Nothing that I know of."))
	var room := ""
	if found.get_group_count() >= 1 and found.get_string(1) != "":
		room = _people().resolve_room(world, found.get_string(1))
		if room == "":
			return none
	var today := _news_today(world, of(world), spec)
	for pair in today:
		if pair[0] == person.agent.name and (room == "" or pair[1]["room"] == room):
			return str(pair[1]["text"])
	for pair in today:
		if room == "" or pair[1]["room"] == room:
			return str(news.get("elsewhere", "I wasn't in the {room} today. {who} was; ask {who}.")).format(
				{"room": pair[1]["room"], "who": pair[0]})
	return none


## What a question to ``person`` asks about (dinner, news, where, other) and whether they know
## the answer (null for any other): [topic, knew].
static func topic(person, text: String) -> Array:
	var world = person.world
	var spec := section()
	var name: String = person.agent.name
	var dinner: Dictionary = spec.get("dinner", {})
	if not dinner.is_empty() and _match(dinner.get("asks", []), text) != null:
		return ["dinner", cooks_today(world) and name == str(dinner.get("cook", "Nora"))]
	var news: Dictionary = spec.get("news", {})
	var found = _match(news.get("asks", []), text) if not news.is_empty() else null
	if found != null:
		var seen = of(world)["news"].get(name, null)
		var knew: bool = seen != null and int(seen["day"]) == world.day()
		if knew and found.get_group_count() >= 1 and found.get_string(1) != "":
			knew = seen["room"] == _people().resolve_room(world, found.get_string(1))
		return ["news", knew]
	var w := words(text)
	if w.has("where"):
		var thing: String = world.mind._find_thing(world, PackedStringArray(w))
		if thing != "" and not world.furniture.has(thing):
			return ["where", person.where_is(thing) != null]
	return ["other", null]


## ``speaker``, a being, put a question to ``person`` (``taken``: they took the turn): logged
## ("asked") with its topic and whether they knew.
static func asked(person, speaker, text: String, taken: bool) -> void:
	if speaker.kind != "being" or not Conversation.asks(text) or section().is_empty():
		return
	var found := topic(person, text)
	var life := of(person.world)
	life["counts"]["asked"] += 1
	life["counts"]["asked_knew"] += 1 if found[1] == true else 0
	note(person.world, "asked", {"person": person.agent.name, "being": speaker.name, "topic": found[0],
		"knew": found[1], "answered": taken})


## ``person`` put ``thing_id`` on ``target`` in their own day: logged ("put") when a being is in
## the house and was not in that room to see it.
static func put(person, thing_id: String, target: String) -> void:
	var world = person.world
	if not world.things.has(thing_id) or person.scripted or section().is_empty():
		return
	var t = world.things[thing_id]
	var p: Vector3 = world.thing_position(t)
	var room := _zone(world, p.x, p.y)
	var beings := []
	for a in world.agents.values():
		if a.kind == "being" and a.present:
			beings.append(a)
	if beings.is_empty():
		return
	beings.sort_custom(func(a, b): return str(a.id) < str(b.id))
	for b in beings:
		if _zone(world, b.x, b.y) == room:
			return
	var life := of(world)
	life["counts"]["put"] += 1
	note(world, "put", {"person": person.agent.name, "thing": t.kind, "on": target if target != "" else t.on,
		"room": room, "being_room": _zone(world, beings[0].x, beings[0].y)})


## Whether today is a mirror day (every "every" days from day "first").
static func mirror_day(world, mirror: Dictionary) -> bool:
	var every := maxi(int(mirror.get("every", 2)), 1)
	return posmod(world.day() - int(mirror.get("first", 1)), every) == 0


static func _mirror_due(person, life: Dictionary, mirror: Dictionary) -> bool:
	var world = person.world
	if int(life["done"].get(person.agent.name + "|mirror", -1)) == world.day() or life["mirror"] != null:
		return false
	if world.mirrors.is_empty() or not mirror_day(world, mirror):
		return false
	return world.clock() >= float(mirror.get("from", 15.5)) and world.clock() < float(mirror.get("until", 17.25))


## [where to stand before the mirror (``distance`` out from its middle, on its reflecting
## side), its middle].
static func mirror_spot(world, mirror_id: String, distance: float) -> Array:
	var glass: Dictionary = world.mirrors[mirror_id]
	var middle: Vector2 = (glass["a"] + glass["b"]) * 0.5
	var front: Vector2 = glass["front"]
	return [middle + front * distance, middle]


## Calls it to the mirror and puts the play at the head of their plan.
static func _mirror_begin(person, life: Dictionary, mirror: Dictionary, being) -> void:
	var world = person.world
	var me = person.agent
	var ids: Array = world.mirrors.keys()
	ids.sort()
	var mirror_id := str(ids[0])
	var spot := mirror_spot(world, mirror_id, float(mirror.get("stand", 1.3)))
	life["done"][me.name + "|mirror"] = world.day()
	life["mirror"] = {"person": me.name, "being": being.id, "to": being.name, "stand": spot[0], "came": false}
	var steps := [["goto", spot[0]], ["face", spot[1]], ["life", "await", float(mirror.get("wait_seconds", 10.0))],
		["verb", "wave"], ["say", str(mirror.get("wave", "Hello, me!"))], ["wait", 2.0],
		["verb", "point", mirror_id], ["say", str(mirror.get("self", "Look, there I am!"))], ["wait", 2.0],
		["life", "you", str(mirror.get("you", "And there you are, beside me!"))], ["wait", 2.0],
		["life", "face"], ["say", str(mirror.get("faces", "Look at my funny face!"))], ["wait", 3.0],
		["life", "face"], ["wait", 2.0],
		["say", str(mirror.get("end", "That was fun!"))], ["life", "mirror_end"], ["goto", Vector2(me.x, me.y)]]
	steps.reverse()
	for s in steps:
		person.plan.push_front(s)
	person.state = {}
	_begin(person, being, str(mirror.get("call", "Come and look in the mirror with me!")))
	life["counts"]["mirror"] += 1
	note(world, "mirror", {"person": me.name, "to": being.name, "mirror": mirror_id})


## Whether the being the mirror play is for is at the mirror now (and notes it).
static func _came(world, life: Dictionary) -> bool:
	var play = life["mirror"]
	if play == null:
		return false
	var being = world.agents.get(play["being"], null)
	var near: bool = being != null and being.present and \
		Vector2(being.x, being.y).distance_to(play["stand"]) <= AT_MIRROR
	play["came"] = bool(play["came"]) or near
	return near


## A ["life", ...] step of the mirror play: "await" (wait up to so many seconds for it to
## come), "you" (the line said only if it came), "face" (a pulled face: a gesture of the head)
## and "mirror_end". Returns [done, action or null] as every step does.
static func step(person, s: Array) -> Array:
	var world = person.world
	var me = person.agent
	var life := of(world)
	var what := str(s[1]) if s.size() > 1 else ""
	match what:
		"await":
			var left: int = person.state.get_or_add("left", int(float(s[2]) / C.TICK_SECONDS))
			person.state["left"] = left - 1
			return [left <= 0 or _came(world, life), {} if left > 0 else null]
		"you":
			if _came(world, life) and not person._holding_back():
				return [true, {"say": str(s[2])}]
			return [true, null]
		"face":
			world._gesture(me, "face", null)
			me.gesture_until = world.tick + FACE_TICKS
			return [true, null]
		"mirror_end":
			_mirror_end(person, life, false)
			return [true, null]
	return [true, null]


## The mirror play is over (``interrupted``: before its end): whether it came, logged.
static func _mirror_end(person, life: Dictionary, interrupted: bool) -> void:
	var world = person.world
	_came(world, life)
	var play = life["mirror"]
	life["mirror"] = null
	if play == null:
		return
	life["counts"]["mirror_came"] += 1 if play["came"] else 0
	note(world, "mirror_end", {"person": person.agent.name, "to": play["to"], "came": bool(play["came"]),
		"interrupted": interrupted})
