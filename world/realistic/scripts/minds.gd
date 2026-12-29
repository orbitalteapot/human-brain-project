# How people talk. Every fact a person states comes from that person's own beliefs.
#   template (default): deterministic answers to the questions a being can ask about where
#     things are, what someone else thinks, what is inside a box, the time, who they are;
#   llm: an OpenAI-compatible chat endpoint (llama.cpp server, Ollama, vLLM, LM Studio ...),
#     e.g. a small model on a phone or a PC; the person's character and *only their own
#     beliefs* go into the prompt. Answers arrive asynchronously, in wall time (a
#     lockstep world does not wait for them: the reply is said at the first tick after it
#     comes); on error or timeout the template answer is used.
# Which person talks through which model is configured in ONE place: each person's "mind"
# in the household file, world/household.json (--household PATH for another), which the
# reference world and the person-runner read too; its "minds" section says how they are
# used (timeout, max_tokens, retry_seconds; world/people_minds.py documents it). --mind URL
# is the endpoint for a person whose card names none. Every endpoint is probed when the
# world starts (GET <base>/models): a person whose model does not answer talks with
# templates, and the endpoint is tried again every retry_seconds. An endpoint must be on
# the home network (private, loopback, link-local or a private overlay, as
# world/home_network.py); any other is refused and the template answers.
# What they are (the owner's decision): asked what they are, every mind answers with the
# deflection to the owner and no model is asked; a model's line that claims to be human or
# reveals a model is replaced by the deflection (people.gd: asks_nature, guard).
# The fuller way to give each person a model is the person-runner (python -m world.people_host).
# A name someone gives is read only from the clear forms (introduced_name), as world/minds.py
# reads it. Where they live (Norway), what day it is and why, and the season's small talk come
# from household_days.gd, as the reference world's world/household_days.py says them. Whether a
# person answers at all is not a mind's decision: conversation.gd paces every mind here the same
# way (people.gd), as world/conversation.py does the reference world's.
extends Node

const C = preload("res://scripts/consts.gd")
const Days = preload("res://scripts/household_days.gd")
const Life = preload("res://scripts/household_life.gd")
const Address = preload("res://scripts/address.gd")

# Words that follow "I'm", "call me" or "my name is" without being a name: "I'm not sure",
# "I'm fine", "I'm back", "call me later". The soak heard "Nice to meet you, Not." 1,490 times
# in a day before names were read only from the clear forms (docs/soak.md, A). The same list
# as world/minds.py's NOT_NAMES (tests/test_conversation.py checks they are one list).
const NOT_NAMES := [
	"not", "no", "yes", "fine", "good", "great", "ok", "okay", "alright", "right", "well", "sure",
	"unsure", "sorry", "here", "there", "back", "home", "tired", "sleepy", "hungry", "thirsty",
	"cold", "hot", "warm", "cool", "sad", "happy", "glad", "bored", "lost", "scared", "afraid",
	"worried", "busy", "ready", "done", "late", "early", "new", "old", "just", "so", "very",
	"really", "still", "also", "only", "too", "quite", "almost", "going", "coming", "trying",
	"looking", "playing", "doing", "getting", "having", "being", "thinking", "waiting", "leaving",
	"staying", "eating", "sleeping", "talking", "walking", "working", "reading", "watching",
	"listening", "sitting", "standing", "a", "an", "the", "in", "on", "at", "to", "of", "for",
	"from", "with", "by", "up", "down", "out", "off", "over", "about", "into", "my", "your", "his",
	"her", "its", "our", "their", "me", "you", "him", "them", "us", "this", "that", "it", "what",
	"who", "where", "when", "why", "how", "which", "always", "never", "sometimes", "maybe",
	"perhaps", "probably", "later", "soon", "now", "today", "tomorrow", "yesterday", "called",
	"named", "sick", "ill", "hurt", "cross", "angry", "excited", "curious", "confused", "small",
	"big", "little"]
# The clear forms: "my name is X", "my name's X", "call me X", "I'm X", "I am X".
const INTRODUCTION := "(?i)\\b(?:(my name is|my name's)|(call me|i'm|i am))\\s+([A-Za-z][A-Za-z'\\-]*)"
static var _introduction_re: RegEx = null
static var _not_names: Dictionary = {}

var mode = "template"
var url = ""
var model = ""
var key_env = ""
var timeout = 12.0
var max_tokens = 90
var retry_seconds = 300.0
var reachable: Dictionary = {}         # endpoint base -> true | false (absent: not known yet)
var checked: Dictionary = {}           # endpoint base -> seconds when last probed
var refused: Dictionary = {}           # endpoint bases outside the home network (said once)
var _ready_replies: Dictionary = {}   # person agent id -> [text]
var _pending: Dictionary = {}         # person agent id -> count
var _pins: Dictionary = {}            # endpoint base -> where its requests go (address.gd for_home), resolved once


## The world's mind node from the command line's options: "llm" when --mind is an http URL
## (the endpoint for a person whose card names none), else templates.
static func make(opts: Dictionary) -> Node:
	var m = load("res://scripts/minds.gd").new()
	m.name = "Mind"
	m.mode = "llm" if str(opts.get("mind", "template")).begins_with("http") else "template"
	m.url = str(opts.get("mind", "")).trim_suffix("/")
	m.model = str(opts.get("mind_model", "local"))
	m.key_env = str(opts.get("mind_key_env", ""))
	return m


## The name a speaker gives for themselves, read conservatively, or "". Only the clear forms
## count: "my name is X" (or "my name's X"), "call me X", "I'm X" and "I am X". After "call
## me" and "I'm" the name must be written with a capital ("I'm Kit", never "i'm kit" or "I'm
## not"), and it is never one of the common words in NOT_NAMES ("I'm Fine", "call me Later",
## "my name is not important").
static func introduced_name(text) -> String:
	if _introduction_re == null:
		_introduction_re = RegEx.create_from_string(INTRODUCTION)
		for word in NOT_NAMES:
			_not_names[word] = true
	for m in _introduction_re.search_all(str(text if text != null else "")):
		var found: String = m.get_string(3).lstrip("'-").rstrip("'-")
		if found == "" or _not_names.has(found.to_lower()) or (found == found.to_lower() and found.ends_with("ing")):
			continue                                  # "my name is ... going": not a name
		var first := found.left(1)
		if m.get_start(2) >= 0 and (first == first.to_lower()):
			continue                                  # "i'm kit", "call me maybe": not a name
		return first.to_upper() + found.substr(1)
	return ""


## An endpoint's base URL, without a trailing slash or "/chat/completions": what /models and
## /chat/completions are added to.
static func base_of(endpoint_url: String) -> String:
	var b = endpoint_url.strip_edges().trim_suffix("/")
	for tail in ["/chat/completions", "/completions"]:
		b = b.trim_suffix(tail)
	return b


# The home ranges, and only these: world/home_network.py's HOME_RANGES.
const HOME_RANGES := ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16",
	"100.64.0.0/10", "::1/128", "fc00::/7", "fe80::/10"]
static var _home_ranges: Array = []


## A private, loopback, link-local or private-overlay (100.64.0.0/10) address — the same
## ranges as world/home_network.py, tested on the parsed address (``address_bytes``: in
## brackets, with a zone, IPv4-mapped), not on how it is written: "fd::1" is 00fd::1, not a
## unique-local address, and "[fd00::1]" is one.
static func home_address(address: String) -> bool:
	if _home_ranges.is_empty():
		for text in HOME_RANGES:
			_home_ranges.append(parse_range(text))
	var bytes := address_bytes(address)
	if bytes.is_empty():
		return false
	for r in _home_ranges:
		if in_range(bytes, r):
			return true
	return false


## An IP address as its bytes, as world/home_network.py's ipaddress reads it: 4 for IPv4, 16
## for IPv6, an IPv4-mapped IPv6 address (::ffff:a.b.c.d) as its IPv4 address's 4; brackets
## and a zone ("%eth0") dropped. Empty for anything that is not an address.
static func address_bytes(text: String) -> PackedByteArray:
	var t := text.strip_edges().trim_prefix("[").trim_suffix("]").get_slice("%", 0).to_lower()
	var out := PackedByteArray()
	if not t.is_valid_ip_address():
		return out
	if not t.contains(":"):
		for part in t.split("."):
			out.append(int(part))
		return out
	var groups: Array = []
	var halves := t.split("::")
	if halves.size() > 2:
		return PackedByteArray()
	var sides: Array = []
	for half in halves:
		var words: Array = []
		for word in half.split(":", false):
			if word.contains("."):                 # an IPv4 address at the end: two groups
				var four := address_bytes(word)
				if four.size() != 4:
					return PackedByteArray()
				words.append("%x" % (four[0] * 256 + four[1]))
				words.append("%x" % (four[2] * 256 + four[3]))
			else:
				words.append(word)
		sides.append(words)
	groups.append_array(sides[0])
	if sides.size() == 2:
		for i in range(8 - sides[0].size() - sides[1].size()):
			groups.append("0")
		groups.append_array(sides[1])
	if groups.size() != 8:
		return PackedByteArray()
	for g in groups:
		var v: int = str(g).hex_to_int()
		out.append((v >> 8) & 0xFF)
		out.append(v & 0xFF)
	var mapped := true
	for i in 10:
		mapped = mapped and out[i] == 0
	if mapped and out[10] == 0xFF and out[11] == 0xFF:
		return out.slice(12)
	return out


## An address range ("10.231.5.0/24", "fd00::/8"; a bare address is the one address) as
## [its bytes, its prefix length]; [] when it is not one. Host bits may be set (Python's
## ip_network(strict=False)).
static func parse_range(text: String) -> Array:
	var t := text.strip_edges()
	var bytes := address_bytes(t.get_slice("/", 0))
	if bytes.is_empty() or t.count("/") > 1:
		return []
	var bits := bytes.size() * 8
	if t.contains("/"):
		var length := t.get_slice("/", 1)
		if not length.is_valid_int() or int(length) < 0 or int(length) > bits:
			return []
		bits = int(length)
	return [bytes, bits]


## Whether an address's bytes lie in a range (``parse_range``); an IPv4 address is never in
## an IPv6 range, nor the other way round.
static func in_range(address: PackedByteArray, range_: Array) -> bool:
	var net: PackedByteArray = range_[0]
	var bits: int = range_[1]
	if address.size() != net.size():
		return false
	for i in address.size():
		var take := clampi(bits - i * 8, 0, 8)
		if take == 0:
			break
		var mask := (0xFF << (8 - take)) & 0xFF
		if (address[i] & mask) != (net[i] & mask):
			return false
	return true


## The ranges in an environment variable's value (comma- or space-separated, as
## world/home_network.py's not_home_ranges reads HBP_NOT_HOME); null when one cannot be read:
## an error, never a silently wider home.
static func ranges_of(value: String) -> Variant:
	var out: Array = []
	for word in value.replace(",", " ").split(" ", false):
		var r := parse_range(word)
		if r.is_empty():
			return null
		out.append(r)
	return out


## A range's first address after its network address: a Docker network's gateway, the
## address Docker's NAT and proxy give whatever comes from elsewhere on the machine.
static func first_host(range_: Array) -> PackedByteArray:
	var net: PackedByteArray = (range_[0] as PackedByteArray).duplicate()
	var bits: int = range_[1]
	for i in net.size():
		var keep := clampi(bits - i * 8, 0, 8)
		net[i] = net[i] & ((0xFF << (8 - keep)) & 0xFF)
	var i := net.size() - 1
	while i >= 0:                              # + 1, carried
		net[i] = (net[i] + 1) & 0xFF
		if net[i] != 0:
			break
		i -= 1
	return net


## Whether a server's client at ``address`` is on the home network (world/home_network.py
## home_peer): a home address outside Docker's own networks (``not_home``: HBP_NOT_HOME's
## ranges), unless it is a member of one of the networks whose members are this server's
## own clients (``own``: HBP_HOME_NETS; the world's are the people's network and, on one
## machine, the life's), which is any address of it but its gateway (``first_host``). Behind
## Docker's NAT, a container elsewhere on the machine (the web relay, which reaches the
## internet) comes from such a private address: a gateway, or its own network's.
static func home_peer(address: String, not_home: Array = [], own: Array = []) -> bool:
	if not home_address(address):
		return false
	var bytes := address_bytes(address)
	for r in own:
		if in_range(bytes, r) and bytes != first_host(r):
			return true
	for r in not_home:
		if in_range(bytes, r):
			return false
	return true


## How the people's models are used when they only talk: the household file's "minds".
func load_settings() -> void:
	var People = load("res://scripts/people.gd")
	var settings = People.data().get("minds", {})
	if typeof(settings) != TYPE_DICTIONARY:
		return
	timeout = float(settings.get("timeout", timeout))
	max_tokens = int(settings.get("max_tokens", max_tokens))
	retry_seconds = float(settings.get("retry_seconds", retry_seconds))


## The person's own "mind" on their card in the household file; else --mind. {} means
## templates.
##
## {"base", "url", "target", "model", "key_env"} otherwise: ``target`` is where its requests
## go (address.gd for_home: its name resolved once and every address checked, the requests
## to that address with the name in their Host header, never to whatever the name resolves
## to later), ``url`` its base there. An endpoint off the home network (or whose name does
## not resolve, tried again next time) is refused (said once) and the person talks with
## templates.
func endpoint_for(person) -> Dictionary:
	var name_: String = person.agent.name
	var spec: Dictionary = {}
	var own = person.character.get("mind", {})
	if typeof(own) == TYPE_DICTIONARY and str(own.get("url", "")) != "":
		spec = own
	elif mode == "llm":
		spec = {"url": url, "model": model, "key_env": key_env}
	if not base_of(str(spec.get("url", ""))).begins_with("http"):
		return {}
	var b = base_of(str(spec["url"]))
	var target: Dictionary = _pins.get(b, {})
	if target.is_empty():
		target = Address.for_home(b)
		if str(target["error"]) != "":
			if not refused.has(b):
				refused[b] = true
				print("  %s talks with templates: %s is not on the home network (the world never reaches the internet; %s)" % [
					name_, b, target["error"]])
			return {}
		_pins[b] = target
	return {"base": b, "url": str(target["url"]).trim_suffix("/"), "target": target,
		"model": str(spec.get("model", model)), "key_env": str(spec.get("key_env", key_env))}


## Probe every configured endpoint once the world has its people (and its household file).
##
## Waits a frame so the world has made its people first; runs once, on the main thread.
func _ready() -> void:
	await get_tree().process_frame
	var world = get_parent()
	if world == null or not ("people" in world):
		return
	load_settings()
	for p in world.people.values():
		var e = endpoint_for(p)
		if e.is_empty():
			print("  %s talks with templates" % p.agent.name)
		else:
			probe(e, p.agent.name)


## Asks an endpoint for its models (GET <base>/models, at most 5 seconds) and marks it
## reachable or not; the change is printed. Not again within a second of the last probe of
## the same endpoint. The answer comes in a later frame.
func probe(endpoint: Dictionary, who: String = "") -> void:
	var b: String = endpoint["base"]
	if checked.has(b) and Time.get_ticks_msec() / 1000.0 - float(checked[b]) < 1.0:
		return
	checked[b] = Time.get_ticks_msec() / 1000.0
	var http = HTTPRequest.new()
	http.timeout = minf(timeout, 5.0)
	add_child(http)
	var headers = Array(endpoint["target"].get("headers", PackedStringArray()))
	var kv: String = endpoint.get("key_env", "")
	if kv != "" and OS.has_environment(kv):
		headers.append("Authorization: Bearer " + OS.get_environment(kv))
	Address.prepare(http, endpoint["target"])
	http.request_completed.connect(func(result: int, code: int, _h, _data: PackedByteArray):
		var ok = result == HTTPRequest.RESULT_SUCCESS and code >= 200 and code < 300
		var was = reachable.get(b, null)
		reachable[b] = ok
		if was != ok:
			if ok:
				print("  %s talks through %s at %s" % [who if who != "" else "a person", endpoint["model"], b])
			else:
				print("  %s talks with templates: %s does not answer (tried again in %d s)" % [
					who if who != "" else "a person", b, int(retry_seconds)])
		http.queue_free())
	if http.request(str(endpoint["url"]) + "/models", PackedStringArray(headers), HTTPClient.METHOD_GET) != OK:
		reachable[b] = false
		http.queue_free()


## The replies a person's model has finished since the last poll, taken from the queue
## (people.gd's decide calls it each tick and queues them to be said).
func poll(person) -> Array:
	var id: String = person.agent.id
	var out: Array = _ready_replies.get(id, [])
	_ready_replies.erase(id)
	return out


## A person's reply to a line said to them. A question about what they are gets the
## deflection at once; a person whose model answers has it asked (``_ask_llm``) and "" is
## returned, the reply coming later through ``poll``; otherwise the template answers now
## (and a model that stopped answering is probed again once retry_seconds have passed).
func reply(person, speaker, text: String) -> String:
	var People = load("res://scripts/people.gd")
	if People.asks_nature(text):
		return People.nature()["deflection"]
	var e = endpoint_for(person)
	if not e.is_empty():
		var b: String = e["base"]
		if bool(reachable.get(b, false)):
			_ask_llm(person, speaker, text, e)
			return ""
		if Time.get_ticks_msec() / 1000.0 - float(checked.get(b, -1e9)) >= retry_seconds:
			probe(e, person.agent.name)              # not answering: templates, and try again later
	return answer(person, speaker, text)


# ------------------------------------------------------------------- templates --
static func _cap(text: String) -> String:
	return text.left(1).to_upper() + text.substr(1)


## The kinds of the house's things, each with the id of the thing of that kind in the
## house's list (the last one, when there are several).
func _kinds(world) -> Dictionary:
	var kinds = {}
	for spec in world.layout.things:
		kinds[spec["kind"]] = spec["id"]
	return kinds


## The thing a line's words name by kind (a plural too: "balls"), or "".
func _find_thing(world, words: PackedStringArray) -> String:
	var kinds = _kinds(world)
	for w in words:
		if kinds.has(w):
			return kinds[w]
		if w.ends_with("s") and kinds.has(w.trim_suffix("s")):
			return kinds[w.trim_suffix("s")]
	return ""


## The furniture or container the words from ``after`` on name, by id or kind (the first
## word of a kind: "kitchen" for "kitchen table"), or "".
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


## A reply to anything, always (the admin "ask" uses it for measures).
func answer(person, asker, question: String) -> String:
	var line := grounded(person, asker, question)
	return line if line != "" else chat(person, asker, question)


## Answers that must come from beliefs: where, what is inside, who, when; and what they
## are, which is the owner's to answer. "" when the line asks none of these (a closing
## turn answers a question this way before it ends the conversation: people.gd).
func grounded(person, _asker, question: String) -> String:
	var world = person.world
	var me = person.agent
	var q = question.to_lower()
	var w = C.words(question)
	var People = load("res://scripts/people.gd")
	if People.asks_nature(question):
		return People.nature()["deflection"]
	var told: String = Days.answer(world, question)   # where it lives, the day, the season
	if told != "":
		return told
	var known: String = Life.answer(person, question)  # dinner, what happened: theirs to know
	if known != "":
		return known
	var thing = _find_thing(world, w)
	if w.has("where") and thing != "":
		var kind: String = world.things[thing].kind if world.things.has(thing) else thing
		# Second order: "where does Tobias think the ball is?"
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
		# Said plainly only of what they saw or did themselves in the last 3000 ticks (ten
		# minutes); anything else is hedged.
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
	return ""


## Everything else: being told where a thing is, greetings, thanks, a name given, small talk.
func chat(person, asker, question: String) -> String:
	var world = person.world
	var me = person.agent
	var q = question.to_lower()
	var w = C.words(question)
	var thing = _find_thing(world, w)
	# Someone tells them where a thing is: "the ball is in the box".
	for i in w.size():
		if (w[i] == "in" or w[i] == "on") and i > 0 and (w.has("is") or w.has("are")) and not w.has("where") and thing != "":
			var place = _find_place(world, w, i + 1)
			if place != "" and place != thing:
				person.tell(thing, place)
				return "Oh, thank you for telling me."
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
	var given := introduced_name(question)
	if given != "" and asker != null:
		var echo := false                            # someone else's name in the house: an echo
		for a in world.agents.values():
			if a.id != asker.id and a.name.to_lower() == given.to_lower():
				echo = true
		if not echo:
			return "Nice to meet you, %s." % given
	var talk: Array = person.character.get("small_talk", []) + Days.talk(Days.date_of(world))
	if not talk.is_empty() and person.rng.randf() < 0.5:
		return talk[person.rng.randi_range(0, talk.size() - 1)]
	return ["Mm-hm.", "I see.", "Is that so?", "I'm not sure what you mean."][person.rng.randi_range(0, 3)]


## What a person says when someone points at something and asks what it is: the thing's or
## the furniture's kind, the door, the mirror, or who a body is (a name only when they know
## it).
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
## What a person knows, as lines for a model's prompt: the time, the day and where they are,
## where they believe each thing is and how they know it, what they believe is in each
## container, and where they saw others see things. Only their own beliefs: a model is never
## told the truth.
func _facts(person) -> String:
	var world = person.world
	var me = person.agent
	var People = load("res://scripts/people.gd")
	var lines = ["It is %s on day %d. You are in the %s." % [C.clock_words(world.clock()), world.day(),
		world.layout.zone_at(Vector2(me.x, me.y))], Days.context(Days.date_of(world))]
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


## Asks a person's model for their reply, with their character, the rule about what they
## are, their own beliefs (``_facts``) and the last eight lines of their conversation. The
## answer comes in a later frame and is queued for ``poll``, guarded (a line claiming to be
## human, or revealing a model, is replaced) and cut to 300 characters. On failure or an
## empty answer the template's reply is queued instead, and the endpoint is marked
## unreachable until it is probed again. ``endpoint`` is ``endpoint_for``'s: the request goes
## to its pinned address (on the home network, checked when it was resolved); its
## ``key_env`` names the environment variable holding the endpoint's key (the person's
## card's own, else --mind-key-env).
func _ask_llm(person, speaker, text: String, endpoint: Dictionary) -> void:
	var base: String = endpoint["base"]
	var key_var := str(endpoint["key_env"])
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
	var body = JSON.stringify({"model": endpoint["model"], "messages": messages, "max_tokens": max_tokens, "temperature": 0.7})
	var headers = ["Content-Type: application/json"]
	headers.append_array(Array(endpoint["target"].get("headers", PackedStringArray())))
	if key_var != "" and OS.has_environment(key_var):       # the endpoint's own key, as the probe sends
		headers.append("Authorization: Bearer " + OS.get_environment(key_var))
	var http = HTTPRequest.new()
	http.timeout = timeout
	add_child(http)
	Address.prepare(http, endpoint["target"])
	var fallback = answer(person, speaker, text)
	var id: String = me.id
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
			reachable[base] = false                # it failed: templates until it answers again
		said = People.guard(said, me.name)[0]
		_ready_replies.get_or_add(id, []).append(said.left(300))
		_pending[id] = int(_pending.get(id, 1)) - 1
		http.queue_free())
	var err = http.request(str(endpoint["url"]) + "/chat/completions", PackedStringArray(headers), HTTPClient.METHOD_POST, body)
	if err != OK:
		_ready_replies.get_or_add(id, []).append(fallback)
		http.queue_free()
