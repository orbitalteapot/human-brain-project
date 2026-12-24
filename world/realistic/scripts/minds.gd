# How people talk. Every fact a person states comes from that person's own beliefs.
#   template (default): deterministic answers to the questions a being can ask about where
#     things are, what someone else thinks, what is inside a box, the time, who they are;
#   llm: an OpenAI-compatible chat endpoint (llama.cpp server, Ollama, vLLM, LM Studio ...),
#     e.g. a small model on a phone or a PC; the person's character and *only their own
#     beliefs* go into the prompt. Answers arrive asynchronously; on error or timeout the
#     template answer is used. A person may have their own endpoint (the household file,
#     world/household.json, "mind"). An endpoint must be on the home network (private,
#     loopback or link-local); any other is refused and the template answers.
# What they are (the owner's decision): asked what they are, every mind answers with the
# deflection to the owner and no model is asked; a model's line that claims to be human or
# reveals a model is replaced by the deflection (people.gd: asks_nature, guard).
# The fuller way to give each person a model is the person-runner (python -m world.people_host).
extends Node

const C = preload("res://scripts/consts.gd")

var mode = "template"
var url = ""
var model = ""
var key_env = ""
var timeout = 12.0
var _ready_replies: Dictionary = {}   # person agent id -> [text]
var _pending: Dictionary = {}         # person agent id -> count


static func make(opts: Dictionary) -> Node:
	var m = load("res://scripts/minds.gd").new()
	m.name = "Mind"
	m.mode = "llm" if str(opts.get("mind", "template")).begins_with("http") else "template"
	m.url = str(opts.get("mind", "")).trim_suffix("/")
	m.model = str(opts.get("mind_model", "local"))
	m.key_env = str(opts.get("mind_key_env", ""))
	return m


func poll(person) -> Array:
	var id: String = person.agent.id
	var out: Array = _ready_replies.get(id, [])
	_ready_replies.erase(id)
	return out


func reply(person, speaker, text: String) -> String:
	var People = load("res://scripts/people.gd")
	if People.asks_nature(text):
		return People.nature()["deflection"]
	var endpoint: Dictionary = person.character.get("mind", {})
	var use_url = str(endpoint.get("url", url)).trim_suffix("/")
	if (mode == "llm" or endpoint.has("url")) and use_url.begins_with("http"):
		_ask_llm(person, speaker, text, use_url, str(endpoint.get("model", model)))
		return ""
	return answer(person, speaker, text)


# ------------------------------------------------------------------- templates --
static func _cap(text: String) -> String:
	return text.left(1).to_upper() + text.substr(1)


func _kinds(world) -> Dictionary:
	var kinds = {}
	for spec in world.layout.things:
		kinds[spec["kind"]] = spec["id"]
	return kinds


func _find_thing(world, words: PackedStringArray) -> String:
	var kinds = _kinds(world)
	for w in words:
		if kinds.has(w):
			return kinds[w]
		if w.ends_with("s") and kinds.has(w.trim_suffix("s")):
			return kinds[w.trim_suffix("s")]
	return ""


func _find_place(world, words: PackedStringArray, after: int) -> String:
	for i in range(after, words.size()):
		var w: String = words[i]
		for fid in world.furniture:
			var k = str(world.furniture[fid]["kind"]).split(" ")[0]
			if w == fid or w == k:
				return fid
		for tid in world.things:
			if (w == tid or w == world.things[tid].kind) and world.things[tid].container:
				return tid
	return ""


func answer(person, asker, question: String) -> String:
	var world = person.world
	var me = person.agent
	var q = question.to_lower()
	var w = C.words(question)
	var People = load("res://scripts/people.gd")
	if People.asks_nature(question):
		return People.nature()["deflection"]
	var thing = _find_thing(world, w)
	# Someone tells them where a thing is: "the ball is in the box".
	for i in w.size():
		if (w[i] == "in" or w[i] == "on") and i > 0 and (w.has("is") or w.has("are")) and not w.has("where") and thing != "":
			var place = _find_place(world, w, i + 1)
			if place != "" and place != thing:
				person.tell(thing, place)
				return "Oh, thank you for telling me."
	if w.has("where") and thing != "":
		var kind: String = world.things[thing].kind if world.things.has(thing) else thing
		# Second order: "where does Teo think the ball is?"
		for other in world.agents.values():
			if other.id == me.id:
				continue
			var nm: String = other.name.to_lower()
			if w.has(nm) and (w.has("think") or w.has("thinks") or w.has("look") or w.has("believe")):
				var b2 = person.thinks_where(other.name, thing)
				if b2 == null:
					return "I don't know what %s thinks about the %s." % [other.name, kind]
				return "%s thinks the %s is %s." % [other.name, kind, People.describe_where(world, person, b2).replace("I have it", "with me")]
		var b = person.where_is(thing)
		if b == null:
			var lost = person.beliefs.get(thing, null)
			if lost != null and str(lost.get("source", "")) == "missing":
				return "It was here a moment ago, but it isn't where I left it. I don't know where the %s is now." % kind
			return "I don't know where the %s is." % kind
		var where_text: String = People.describe_where(world, person, b)
		if where_text.begins_with("I have") or where_text.ends_with("has it"):
			return where_text + "."
		var hedge = "" if str(b["source"]) in ["did", "saw"] and world.tick - int(b["tick"]) < 3000 else "I think "
		return _cap("%sthe %s is %s." % [hedge, kind, where_text])
	if (w.has("what") or w.has("what's")) and (w.has("in") or q.find("inside") >= 0):
		var container = ""
		for tid in world.things:
			if world.things[tid].container and w.has(world.things[tid].kind):
				container = tid
		if container != "":
			var kinds: Array = person.believed_inside(container)
			if kinds.is_empty():
				return "I think the %s is empty." % world.things[container].kind
			var phrase = " and ".join(kinds)
			if world.things[container].open and person.agent.present:
				return _cap("there's %s in the %s." % [phrase, world.things[container].kind])
			return _cap("%s, I think. That's what's in the %s." % [phrase, world.things[container].kind])
	if q.find("who are you") >= 0 or q.find("your name") >= 0 or q.find("what are you called") >= 0:
		return "I'm %s." % me.name
	if q.find("what time") >= 0 or q.find("what's the time") >= 0:
		return "It's about %s." % C.clock_words(world.clock())
	if q.find("where are you") >= 0:
		return "I'm in the %s." % world.layout.zone_at(Vector2(me.x, me.y))
	if q.find("how are you") >= 0:
		return "I'm well, thank you."
	if q.find("thank") >= 0:
		return "You're welcome."
	for hi in ["hello", "hi", "hey", "morning", "evening"]:
		if w.has(hi):
			var nm2: String = asker.name if asker != null and me.known.has(asker.id) else ""
			return "Hello%s!" % ((", " + nm2) if nm2 != "" else "")
	if q.find("what is that") >= 0 or q.find("what's that") >= 0:
		return "What do you mean? Point at it."
	var talk: Array = person.character.get("small_talk", [])
	if not talk.is_empty() and person.rng.randf() < 0.5:
		return talk[person.rng.randi_range(0, talk.size() - 1)]
	return ["Mm-hm.", "I see.", "Is that so?", "I'm not sure what you mean."][person.rng.randi_range(0, 3)]


func name_of(person, pointer, target: String) -> String:
	var world = person.world
	if world.things.has(target):
		return "That's the %s." % world.things[target].kind
	if world.furniture.has(target):
		return "That's the %s." % world.furniture[target]["kind"]
	if world.doors.has(target):
		return "That's the door."
	if world.mirrors.has(target):
		return "That's the mirror."
	var a = world.agent(target)
	if a != null:
		if a.id == person.agent.id:
			return "Me? I'm %s." % a.name
		if a.id == pointer.id:
			return "Yes, that's you."
		return "That's %s." % a.name if person.agent.known.has(a.id) else "I don't know who that is."
	return "What is it?"


# ---------------------------------------------------------------- language model --
func _facts(person) -> String:
	var world = person.world
	var me = person.agent
	var People = load("res://scripts/people.gd")
	var lines = ["It is %s on day %d. You are in the %s." % [C.clock_words(world.clock()), world.day(),
		world.layout.zone_at(Vector2(me.x, me.y))]]
	for tid in person.beliefs:
		var b: Dictionary = person.beliefs[tid]
		var kind: String = world.things[tid].kind if world.things.has(tid) else tid
		if b["where"] == null:
			lines.append("You do not know where the %s is (it was not where you last saw it)." % kind)
		else:
			lines.append("The %s: %s (you %s)." % [kind, People.describe_where(world, person, b),
				{"saw": "saw it", "did": "put it there", "told": "were told", "assumed": "assume so"}.get(str(b["source"]), "believe so")])
	for cid in person.inside:
		lines.append("You believe the %s contains: %s." % [world.things[cid].kind if world.things.has(cid) else cid,
			", ".join(person.inside[cid]) if not person.inside[cid].is_empty() else "nothing"])
	for oid in person.others:
		if not world.agents.has(oid):
			continue
		for tid in person.others[oid]:
			var b2: Dictionary = person.others[oid][tid]
			if b2["where"] != null:
				lines.append("You saw %s see the %s %s." % [world.agents[oid].name,
					world.things[tid].kind if world.things.has(tid) else tid, People.describe_where(world, person, b2).replace("I have it", "with you")])
	return "\n".join(lines)


func _ask_llm(person, speaker, text: String, endpoint: String, model_name: String) -> void:
	var world = person.world
	var me = person.agent
	var who: String = speaker.name if me.known.has(speaker.id) else "someone you don't know yet"
	var People = load("res://scripts/people.gd")
	var system = ("You are %s, %s, living in an ordinary house with a garden. You are talking aloud to %s. " +
		"Reply in one or two short spoken sentences, in character. Only state facts about where things are " +
		"from 'What you know' below; if you don't know, say so. %s\n\nWhat you know:\n%s") % [
		me.name, person.character.get("description", "a person"), who, People.nature()["rule"], _facts(person)]
	var messages = [{"role": "system", "content": system}]
	for line in person.history.slice(maxi(0, person.history.size() - 8)):
		messages.append({"role": "assistant" if line[0] == me.name else "user", "content": "%s: %s" % [line[0], line[1]] if line[0] != me.name else str(line[1])})
	messages.append({"role": "user", "content": "%s: %s" % [who, text]})
	var body = JSON.stringify({"model": model_name, "messages": messages, "max_tokens": 90, "temperature": 0.7})
	var headers = ["Content-Type: application/json"]
	if key_env != "" and OS.has_environment(key_env):
		headers.append("Authorization: Bearer " + OS.get_environment(key_env))
	var http = HTTPRequest.new()
	http.timeout = timeout
	add_child(http)
	var fallback = answer(person, speaker, text)
	var id: String = me.id
	if not home_url(endpoint):
		push_warning("refused %s's model endpoint %s: not on the home network" % [me.name, endpoint])
		_ready_replies.get_or_add(id, []).append(fallback)
		http.queue_free()
		return
	_pending[id] = int(_pending.get(id, 0)) + 1
	http.request_completed.connect(func(result: int, code: int, _h, data: PackedByteArray):
		var said = ""
		if result == HTTPRequest.RESULT_SUCCESS and code >= 200 and code < 300:
			var parsed = JSON.parse_string(data.get_string_from_utf8())
			if typeof(parsed) == TYPE_DICTIONARY and parsed.has("choices") and not parsed["choices"].is_empty():
				said = str(parsed["choices"][0].get("message", {}).get("content", "")).strip_edges()
				if said.begins_with(me.name + ":"):
					said = said.substr(me.name.length() + 1).strip_edges()
		if said == "":
			said = fallback
		said = People.guard(said, me.name)[0]
		_ready_replies.get_or_add(id, []).append(said.left(300))
		_pending[id] = int(_pending.get(id, 1)) - 1
		http.queue_free())
	var err = http.request(endpoint + "/chat/completions", headers, HTTPClient.METHOD_POST, body)
	if err != OK:
		_ready_replies.get_or_add(id, []).append(fallback)
		http.queue_free()


# ------------------------------------------------------------- the home network --
static func private_ip(ip: String) -> bool:
	if ip == "":
		return false
	var low = ip.to_lower()
	if low.contains(":"):
		if low == "::1":
			return true
		if low.begins_with("::ffff:"):
			return private_ip(low.substr(7))
		for prefix in ["fe8", "fe9", "fea", "feb", "fc", "fd"]:
			if low.begins_with(prefix):
				return true
		return false
	var parts = low.split(".")
	if parts.size() != 4:
		return false
	var a = int(parts[0])
	var b = int(parts[1])
	return a == 10 or a == 127 or (a == 172 and b >= 16 and b <= 31) or (a == 192 and b == 168) \
		or (a == 169 and b == 254)


static func home_url(url: String) -> bool:
	# Whether a URL's host is on the home network (an IP as it is; a name as it resolves).
	var rest = url.split("://", true, 1)
	if rest.size() < 2:
		return false
	var host: String = rest[1].split("/", true, 1)[0]
	if host.begins_with("["):
		host = host.substr(1, host.find("]") - 1)
	elif host.count(":") == 1:
		host = host.split(":")[0]
	if host == "":
		return false
	if host.is_valid_ip_address():
		return private_ip(host)
	return private_ip(IP.resolve_hostname(host))
