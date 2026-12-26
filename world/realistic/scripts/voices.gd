# The voices in the realistic world (--voices URL): a line a person or a being says is heard
# as sound as well as words. The words go as ever (world.gd _say, _deliver: the scene cortex's
# text); the line is also sent to the voices service (python -m world.voices serve, the voices
# container: Piper on the CPU, on the home network only), and when its sound comes back the
# world delivers it to every being in earshot from where the speaker stands then, as loud as
# their words would be there (distance and walls, world.gd deliver_voice), as the owner's
# voice is delivered; a being that spoke hears its own voice through its own ears, and the
# owner's visit client hears every voice from where it was said. The world never waits for
# it: requests run beside the ticks (HTTPRequest), lockstep or not, and a line's sound is
# ready when it is.
#
# Each person speaks with their card's voice (world/household.json "voice": a model, its
# pitch and pace); a being with its own (world/being.json "voice", scripts/being.gd); anyone
# else who speaks as a person with the service's default. Lines are
# cached here by their text and voice (and in the service), so a line said again is heard
# at once. At most MAX_BUSY lines are made at once and MAX_WAITING wait; a line past them is
# heard as words only, and said so. A service that is not up yet (its name does not resolve),
# or that stopped answering (restarted elsewhere), is looked up again at most every
# RECHECK_MSEC; an address off the home network is refused for good.
extends Node

const Address = preload("res://scripts/address.gd")
const People = preload("res://scripts/people.gd")
const Being = preload("res://scripts/being.gd")

const MAX_BUSY := 2
const MAX_WAITING := 32
const CACHE_BYTES := 64 * 1024 * 1024
const MAX_SOUND := 4 * 1024 * 1024      # a line's sound (world/voices.py MAX_SOUND)
const TIMEOUT := 60.0
const RECHECK_MSEC := 30000

var world
var url := ""
var target: Dictionary = {}
var state := "off"                       # off | on | waiting (not up yet) | refused
var _checked_at := -1                    # when its address was last looked up (msec)
var _stale := false                      # a request could not reach it: look it up again
var _waiting: Array = []                 # lines to be made: {key, text, voice, speaker, loudness}
var _busy := 0
var _cache: Dictionary = {}              # key -> [pcm, rate]
var _order: Array = []                   # cache keys, the least recently used first
var _cached_bytes := 0
var _said: Dictionary = {}               # what was said once already (one log line a kind)
var made := 0                            # lines the service made for this world
var dropped := 0                         # lines heard as words only: too many waiting


## Uses the voices service at ``url_`` if it may be used: an http address on the home network,
## its name resolved here and every address it has checked (address.gd for_home), as the ASR
## host is, and requests sent to that address. Otherwise the people are heard as words only
## (``state`` "refused"; "waiting" while its name does not resolve yet).
func setup(world_, url_: String) -> void:
	world = world_
	url = url_.strip_edges().trim_suffix("/")
	state = "off"
	if url == "":
		return
	_look_up()


## Looks the service's address up (address.gd for_home): "on" with the address checked, "waiting"
## when its name does not resolve (yet), "refused" for good when it is off the home network or
## not an http address.
func _look_up() -> void:
	_checked_at = Time.get_ticks_msec()
	_stale = false
	var was := state
	var checked: Dictionary = Address.for_home(url) if url.begins_with("http") else {"error": "not an http address"}
	var error := str(checked["error"])
	if error == "":
		target = checked
		state = "on"
		if was != "on":
			print("voices: the household speak through %s/speak" % url)
	elif error.begins_with("cannot resolve"):
		state = "waiting"
		_once("waiting", "voices: %s is not up yet (%s): the people are heard as words only until it is" % [url, error])
	else:
		print("No voices: %s is not on the home network (the world never reaches the internet; %s); the people are heard as words only" % [
			url, error])
		url = ""
		state = "refused"


## A line, to be heard as sound too (world.gd _say calls this for a person or a being): a
## person's card's voice, a being's own (the being file's), the line's loudness at their mouth;
## from the cache at once when it was made before, else asked of the service.
func speak(a, text: String, loudness: float) -> void:
	if (state == "waiting" or _stale) and Time.get_ticks_msec() - _checked_at >= RECHECK_MSEC:
		_look_up()
	if state != "on" or text == "":
		return
	var voice: Dictionary = {}
	var given = Being.voice() if a.kind == "being" else People.card(a.name).get("voice", {})
	if given is Dictionary:
		voice = given
	elif given is String and given != "":
		voice = {"model": given}
	var key := JSON.stringify([voice.get("model", ""), voice.get("speaker", ""), voice.get("pitch", 1.0),
		voice.get("pace", 1.0), text]).sha256_text()
	if _cache.has(key):
		_order.erase(key)
		_order.append(key)
		var sound: Array = _cache[key]
		world.deliver_voice(a.id, sound[0], int(sound[1]), loudness)
		return
	if _waiting.size() >= MAX_WAITING:
		dropped += 1
		_once("behind", "voices: %s is behind: a line was heard as words only" % url)
		return
	_waiting.append({"key": key, "text": text, "voice": voice, "speaker": a.id, "loudness": loudness})
	_next()


## Sends waiting lines to the service while fewer than MAX_BUSY are being made. When a
## line's sound comes, it is cached and delivered (world.gd deliver_voice); when it fails, its
## words were heard all the same, and the failure is said once.
func _next() -> void:
	while _busy < MAX_BUSY and not _waiting.is_empty():
		var item: Dictionary = _waiting.pop_front()
		var http := HTTPRequest.new()
		http.timeout = TIMEOUT
		http.body_size_limit = MAX_SOUND
		add_child(http)
		Address.prepare(http, target)
		_busy += 1
		http.request_completed.connect(func(result: int, code: int, headers: PackedStringArray, body: PackedByteArray):
			_busy -= 1
			http.queue_free()
			var rate := _rate(headers)
			if result == HTTPRequest.RESULT_SUCCESS and code == 200 and rate >= 4000 and rate <= 96000 \
					and body.size() > 0 and body.size() % 2 == 0:
				made += 1
				_keep(str(item["key"]), body, rate)
				world.deliver_voice(str(item["speaker"]), body, rate, float(item["loudness"]))
			else:
				_stale = _stale or result != HTTPRequest.RESULT_SUCCESS     # unreachable: look it up again
				_once("failed %d" % code, "voices: %s did not answer a line (result %d, HTTP %d): it was heard as words only" % [
					url, result, code])
			_next())
		var asked := {"text": item["text"]}
		asked.merge(item["voice"])
		var headers := PackedStringArray(["Content-Type: application/json"])
		headers.append_array(target.get("headers", PackedStringArray()))
		var err := http.request(str(target.get("url", url)).trim_suffix("/") + "/speak", headers,
			HTTPClient.METHOD_POST, JSON.stringify(asked))
		if err != OK:
			_busy -= 1
			http.queue_free()
			_once("request %d" % err, "voices: cannot ask %s (error %d): a line was heard as words only" % [url, err])


## The sample rate the service gave a line (its X-Sample-Rate header), 0 when it gave none.
static func _rate(headers: PackedStringArray) -> int:
	for h in headers:
		var parts := h.split(":", true, 1)
		if parts.size() == 2 and parts[0].strip_edges().to_lower() == "x-sample-rate":
			return int(parts[1].strip_edges())
	return 0


## Keeps a line's sound under its key, the least recently used let go beyond CACHE_BYTES.
func _keep(key: String, pcm: PackedByteArray, rate: int) -> void:
	if _cache.has(key):
		return
	_cache[key] = [pcm, rate]
	_order.append(key)
	_cached_bytes += pcm.size()
	while _cached_bytes > CACHE_BYTES and not _order.is_empty():
		var gone: String = _order.pop_front()
		_cached_bytes -= (_cache[gone][0] as PackedByteArray).size()
		_cache.erase(gone)


## Prints ``message`` once for each ``kind`` (a service that is down is said once, not per line).
func _once(kind: String, message: String) -> void:
	if not _said.has(kind):
		_said[kind] = true
		print(message)


## How the voices are doing, for the admin "hello": on, off or refused, lines made, cached
## and heard as words only.
func status() -> Dictionary:
	return {"state": state, "made": made, "cached": _cache.size(), "waiting": _waiting.size(), "dropped": dropped}
