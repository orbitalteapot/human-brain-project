# A video call through the house's tablet, as the reference world's (world/video_call.py,
# docs/calls.md): the owner calls the being, and the being can ring the owner.
#
# The tablet is a thing (kind "tablet", on the kitchen counter). A call shows the caller's newest
# picture on its screen ("tablet_screen", props.gd) and to a being that has it in view and
# near (Media source "call", the picture as its frame); the caller's voice is heard from it by the
# beings in earshot only (never the household's), and cut into utterances (a pause ends one) that
# net_server.gd sends to the ASR host (--asr), as a visitor's voice: their words are said from the
# tablet, unnamed, as speech with how sure the host was, heard by the beings in earshot alone.
# Touching or opening it while nothing is on rings the owner (and listed visitors when the owner
# allows it), at most per_hour times an hour; touched by a being during a call, it hangs up.
# net_server.gd takes the call messages and sends the being's eyes, words and voice back. Nothing
# of it is kept: the snapshots and history say who, when, how long and who began it.
extends RefCounted

const C = preload("res://scripts/consts.gd")

const PREFIX := "call:"
const RING_MSEC := 45000           # world/video_call.py: RING_SECONDS, RINGS_PER_HOUR, CALL_RANGE, ...
const RINGS_PER_HOUR := 4
const CALL_RANGE := 4.0
const CALL_VOLUME := 0.8
const RING_LOUDNESS := 0.6
const IDLE_MSEC := 15000
const EYE_MSEC := 200
const MAX_FRAME := 240 * 1024
const MAX_SIDE := 1920
const KEEP_SIDE := 640
const OUT_KEPT := 64
const VOICE_RMS := 0.02            # world/video_call.py: VOICE_RMS, PAUSE_SECONDS, ... (the caller's utterances)
const PAUSE_SECONDS := 0.6
const UTTERANCE_SECONDS := 15.0
const VOICED_SECONDS := 0.3
const WORDS_MAX := 300

var world
var per_hour := RINGS_PER_HOUR
var visitors := false
var call = null                    # {who, by, being, started, began, rate, image, seen_at, frames, eyes, out, eye_at}
var ring = null                    # {by, since (unix), tick}
var rang: Array = []               # unix times of this hour's rings
var notices: Array = []            # [what, value] for net_server: ring, ring_end, ended
var history: Array = []
var last_view = null               # [bytes, size]: the newest view of the being on the call (net_server)
var hears := false                 # an ASR host hears the caller's words (net_server.gd, --asr)
var utterances: Array = []         # [who, pcm, rate]: the caller's utterances for the ASR host (net_server)


## Belongs to ``the_world`` (activities.gd makes it).
func setup(the_world) -> void:
	world = the_world


## The owner's settings: rings at most ``rings`` an hour; ring the listed visitors too.
func configure(rings: int, ring_visitors: bool) -> void:
	per_hour = maxi(0, rings)
	visitors = ring_visitors


## The house's tablet (the first thing of kind "tablet"), or null.
func tablet():
	for t in world.things.values():
		if t.kind == "tablet":
			return t
	return null


## Where the tablet is (plan x, y), or far away without one.
func where() -> Vector2:
	var t = tablet()
	if t == null:
		return Vector2(0, -1000)
	var p: Vector3 = world.thing_position(t)
	return Vector2(p.x, p.y)


## Whether ``who`` is one the being's ring reaches: the owner, and a listed visitor only when
## the owner allows it.
func may_ring(who: String, owner: bool) -> bool:
	return who != "" and (owner or visitors)


## Rings left this hour (each ring is kept for an hour of real time).
func rings_left() -> int:
	var now := Time.get_unix_time_from_system()
	var kept: Array = []
	for t in rang:
		if now - float(t) < 3600.0:
			kept.append(t)
	rang = kept
	return maxi(0, per_hour - rang.size())


## The being a call is with: the one named, else the first present, else the first.
func _being(wanted: String) -> String:
	var first := ""
	for a in world.agents.values():
		if a.kind != "being":
			continue
		if a.name == wanted:
			return a.name
		if first == "" or (a.present and world.agent(first) != null and not world.agent(first).present):
			first = a.name
	return first


## ``who`` (admitted already) calls through the tablet: on at once, with ``being`` (the house's
## being when not named). A ring waiting is answered by it ("being" began it).
func start(who: String, rate: int = 16000, being: String = "", by: String = "owner") -> Dictionary:
	if tablet() == null:
		return {"ok": false, "error": "there is no tablet in this house"}
	if call != null and call["who"] != who:
		return {"ok": false, "error": "%s is on a call through the tablet" % call["who"]}
	if rate < 8000 or rate > 48000:
		return {"ok": false, "error": "the call's sound's rate is 8000-48000 Hz"}
	if call != null:
		return {"ok": true, "calling": who, "item": PREFIX + who, "by": call["by"]}
	if ring != null:
		by = "being"
		being = str(ring["by"])
		_ring_over("answered")
	call = {"who": who, "by": by, "being": _being(being), "started": world.tick, "began": Time.get_unix_time_from_system(),
		"rate": rate, "image": null, "seen_at": Time.get_ticks_msec(), "frames": 0, "eyes": {}, "out": [], "eye_at": 0,
		"utterance": PackedByteArray(), "voiced": 0.0, "quiet": 0.0}
	_show()
	return {"ok": true, "calling": who, "item": PREFIX + who, "by": by}


## ``who`` answers the tablet's ring.
func answer(who: String, rate: int = 16000) -> Dictionary:
	if ring == null:
		return {"ok": false, "error": "the tablet is not ringing"}
	return start(who, rate)


## The tablet's ring declined (by one it rings: net_server.gd checks who).
func decline() -> Dictionary:
	if ring == null:
		return {"ok": false, "error": "the tablet is not ringing"}
	_ring_over("declined")
	return {"ok": true, "declined": true}


## A new picture of ``who``'s camera (a JPEG or a PNG, bounded as a shared screen's): kept in
## place of the last and shown on the tablet. Why it was refused, or "".
func frame(who: String, data: PackedByteArray) -> String:
	if call == null or call["who"] != who:
		return "you are not on a call (start first)"
	if data.is_empty() or data.size() > MAX_FRAME:
		return "a picture is at most %d KB" % (MAX_FRAME / 1024)
	var side := C.picture_size(data)         # its size from its header, before anything is decoded
	if side.x <= 0 or side.y <= 0:
		return "a picture is a JPEG or a PNG"
	if side.x > MAX_SIDE or side.y > MAX_SIDE:
		return "a picture is at most %d pixels a side" % MAX_SIDE
	var image := Image.new()
	var err := ERR_FILE_UNRECOGNIZED
	if data.size() > 3 and data[0] == 0xFF and data[1] == 0xD8:
		err = image.load_jpg_from_buffer(data)
	elif data.size() > 8 and data[0] == 0x89 and data[1] == 0x50:
		err = image.load_png_from_buffer(data)
	if err != OK or image.is_empty():
		return "a picture is a JPEG or a PNG"
	if image.get_width() > MAX_SIDE or image.get_height() > MAX_SIDE:
		return "a picture is at most %d pixels a side" % MAX_SIDE
	image.convert(Image.FORMAT_RGB8)
	var longest := maxi(image.get_width(), image.get_height())
	if longest > KEEP_SIDE:
		image.resize(maxi(1, image.get_width() * KEEP_SIDE / longest), maxi(1, image.get_height() * KEEP_SIDE / longest),
			Image.INTERPOLATE_BILINEAR)
	call["image"] = image
	call["eyes"] = {}
	call["frames"] = int(call["frames"]) + 1
	call["seen_at"] = Time.get_ticks_msec()
	_show()
	return ""


## The caller's newest picture at a being's eye ``size``: whole, letterboxed on black, RGB bytes.
func _eyes(size: int) -> PackedByteArray:
	if call == null or call["image"] == null or size <= 0:
		return PackedByteArray()
	if not call["eyes"].has(size):
		var image: Image = (call["image"] as Image).duplicate()
		var w := image.get_width()
		var h := image.get_height()
		var sw := size if w >= h else mini(size, maxi(2, roundi(float(size) * w / h / 2.0) * 2))
		var sh := mini(size, maxi(2, roundi(float(size) * h / w / 2.0) * 2)) if w >= h else size
		image.resize(sw, sh, Image.INTERPOLATE_BILINEAR)
		var square := Image.create(size, size, false, Image.FORMAT_RGB8)
		square.fill(Color(0, 0, 0))
		square.blit_rect(image, Rect2i(0, 0, sw, sh), Vector2i((size - sw) / 2, (size - sh) / 2))
		call["eyes"][size] = square.get_data()
	return call["eyes"][size]


## A piece of ``who``'s voice (PCM16 mono, at most a second): heard from the tablet by the beings
## in earshot only (never the household's), as loud as it is where each one is; and cut into
## utterances for the ASR host when one hears (``_utter``). Not kept. Why it was refused, or "".
func audio(who: String, pcm: PackedByteArray) -> String:
	if call == null or call["who"] != who:
		return "you are not on a call (start first)"
	if pcm.size() > int(call["rate"]) * 2:
		return "a piece of a call's sound is at most 1 s"
	if pcm.size() % 2 == 1:
		pcm = pcm.slice(0, pcm.size() - 1)
	if pcm.is_empty():
		return ""
	var at := where()
	for l in world.agents.values():
		if not l.present or l.kind != "being":
			continue                       # the household cannot listen in
		var level: float = world.loudness(at.x, at.y, l.x, l.y, CALL_VOLUME)
		if level < C.SOUND_LOUDNESS or (l.asleep and level < C.WAKE_LOUDNESS):
			continue
		world.heard_audio.get_or_add(l.id, []).append({"speaker": "", "rate": int(call["rate"]),
			"loudness": C.r4(level), "bearing": C.r4(world._bearing(l, at.x, at.y)), "pcm": pcm})
	if hears:
		_utter(pcm)
	return ""


## The caller's voice cut into utterances, as world/video_call.py's Utterances: a piece at least
## VOICE_RMS loud begins one (quiet before it is not kept), quiet after it is kept until
## PAUSE_SECONDS of it end the utterance, one UTTERANCE_SECONDS long is cut there; an ended one
## with VOICED_SECONDS of voice at least waits in ``utterances`` for net_server.gd.
func _utter(pcm: PackedByteArray) -> void:
	var n := pcm.size() / 2
	if n == 0:
		return
	var total := 0.0
	for i in n:
		var v := float(pcm.decode_s16(i * 2)) / 32768.0
		total += v * v
	var loud := sqrt(total / n) >= VOICE_RMS
	var kept: PackedByteArray = call["utterance"]
	if not loud and kept.is_empty():
		return                             # quiet, and nothing said yet
	kept.append_array(pcm.slice(0, n * 2))
	call["utterance"] = kept
	var seconds := float(n) / float(call["rate"])
	if loud:
		call["voiced"] = float(call["voiced"]) + seconds
		call["quiet"] = 0.0
	else:
		call["quiet"] = float(call["quiet"]) + seconds
	if float(call["quiet"]) >= PAUSE_SECONDS or kept.size() / 2.0 / float(call["rate"]) >= UTTERANCE_SECONDS:
		if float(call["voiced"]) >= VOICED_SECONDS:
			utterances.append([call["who"], kept, int(call["rate"])])
		call["utterance"] = PackedByteArray()
		call["voiced"] = 0.0
		call["quiet"] = 0.0


## The caller's utterances waiting for the ASR host (taken: net_server.gd sends them).
func take_utterances() -> Array:
	var out := utterances
	utterances = []
	return out


## ``who``'s recognised words (net_server.gd: the ASR host's {text, confidence?}), while their call
## is still on: said from the tablet at a call's loudness, unnamed, as speech with how sure the host
## was, heard by the beings in earshot alone (world.gd _deliver: the household never hears a call).
func words(who: String, line: Dictionary) -> void:
	if call == null or call["who"] != who:
		return
	var text := " ".join(str(line.get("text", "")).split(" ", false)).strip_edges().left(WORDS_MAX)
	if text == "":
		return
	var t = tablet()
	var p: Vector3 = world.thing_position(t) if t != null else Vector3(0, -1000, 0)
	var said := {"speaker": "", "text": text, "x": p.x, "y": p.y, "z": p.z, "loudness": CALL_VOLUME,
		"source": "speech", "beings_only": true}
	if typeof(line.get("confidence", null)) in [TYPE_INT, TYPE_FLOAT]:
		said["confidence"] = snappedf(clampf(float(line["confidence"]), 0.0, 1.0), 0.001)
	world._speech.append(said)


## ``who``'s call ends (``why``: stopped, left, idle, hung_up: the being touched the tablet): the
## picture and its utterances let go, the tablet dark.
## {with, by, began, seconds, frames, why}, or null when none was on.
func stop(who: String, why: String = "stopped"):
	if call == null or call["who"] != who:
		return null
	var ended := {"with": who, "by": call["by"], "began": snappedf(float(call["began"]), 0.001),
		"seconds": _seconds(), "frames": call["frames"], "why": why}
	call = null
	utterances = []                        # what was not sent yet goes with it
	last_view = null
	history.append(ended)
	if history.size() > 200:
		history.pop_front()
	notices.append(["ended", ended])
	_show()
	return ended


## ``touch`` (or ``open``) on the tablet: the being is told only that it touched the tablet.
## During a call a being's touch ends it ("hung_up"); while nothing is on, it rings, if the hour
## has a ring left.
func touched(a) -> void:
	world._event(a, "you touched the tablet")
	if a.kind == "being" and call != null:
		stop(call["who"], "hung_up")         # it hangs up: as data, no words
		return
	if a.kind != "being" or call != null or ring != null or rings_left() <= 0:
		return
	rang.append(Time.get_unix_time_from_system())
	ring = {"by": a.name, "since": Time.get_unix_time_from_system(), "tick": world.tick}
	notices.append(["ring", {"by": a.name, "since": snappedf(float(ring["since"]), 0.001)}])
	_show()


## The ring ends (``why``: answered, declined, missed).
func _ring_over(why: String) -> void:
	if ring != null:
		history.append({"with": "", "by": "being", "began": snappedf(float(ring["since"]), 0.001), "seconds": 0.0,
			"rang": ring["by"], "why": why})
	ring = null
	notices.append(["ring_end", why])
	_show()


## One tick: a ring not answered in RING_MSEC is missed, and rings meanwhile (its tone); a call
## whose picture has not come for IDLE_MSEC ends.
func tick() -> void:
	if ring != null:
		if (Time.get_unix_time_from_system() - float(ring["since"])) * 1000.0 > RING_MSEC:
			_ring_over("missed")
		else:
			var at := where()
			world._noise("ring", at.x, at.y, RING_LOUDNESS, tablet().id)
	if call != null and Time.get_ticks_msec() - int(call["seen_at"]) > IDLE_MSEC:
		stop(call["who"], "idle")


## Seconds since the call began, by the world's ticks.
func _seconds() -> float:
	return C.r4((world.tick - int(call["started"])) * C.TICK_SECONDS) if call != null else 0.0


## [media dict, frame bytes] of a call for a being with the tablet in view and within CALL_RANGE,
## or [] (the frame empty when it asked for none).
func media(a, seen: Array, size: int) -> Array:
	var t = tablet()
	if call == null or t == null or a.kind != "being":
		return []
	var near := false
	for s in seen:
		if str(s.get("id", "")) == t.id and not bool(s.get("reflection", false)) and float(s.get("distance", 99.0)) <= CALL_RANGE:
			near = true
	if not near:
		return []
	var bytes := _eyes(size)
	var m := {"source": "call", "title": call["who"], "item": PREFIX + call["who"], "position": _seconds(),
		"duration": 0.0, "text": "", "playing": true, "frame_size": size if not bytes.is_empty() else 0, "shared_with": []}
	return [m, bytes]


## The tablet's state for what is seen of it: lit while it rings or a call is on.
func thing_state(t) -> Dictionary:
	if t.kind != "tablet":
		return {}
	return {"lit": call != null or ring != null, "ringing": ring != null, "call": call != null}


## The observation's "call" for ``a`` (the research record only; the brain never reads it): the
## call it is on, or the ring it began; {} otherwise.
func note(a) -> Dictionary:
	if call != null and a.kind == "being" and call["being"] == a.name:
		return {"state": "on", "with": call["who"], "by": call["by"], "began": snappedf(float(call["began"]), 0.001),
			"seconds": _seconds()}
	if ring != null and ring["by"] == a.name:
		return {"state": "ringing", "with": "", "by": "being", "began": snappedf(float(ring["since"]), 0.001),
			"seconds": C.r4((world.tick - int(ring["tick"])) * C.TICK_SECONDS)}
	return {}


## The being on the call said ``text``: to the caller when the tablet hears it (WORDS_LOUDNESS).
func heard_from(a, text: String, loud: float) -> void:
	if call == null or a.name != call["being"]:
		return
	var at := where()
	if world.loudness(a.x, a.y, at.x, at.y, loud) >= C.WORDS_LOUDNESS:
		_out(["said", text])


## The being on the call's voice, once made: to the caller, as loud as it is at the tablet.
func voice_from(a, pcm: PackedByteArray, rate: int, loud: float) -> void:
	if call == null or a == null or a.name != call["being"]:
		return
	var at := where()
	var level: float = world.loudness(a.x, a.y, at.x, at.y, loud)
	if level < C.SOUND_LOUDNESS:
		return
	var scaled := pcm.duplicate()
	var gain := minf(1.0, level)
	for i in range(0, scaled.size() - 1, 2):
		scaled.encode_s16(i, int(scaled.decode_s16(i) * gain))
	_out(["voice", [scaled, rate]])


## Something for the caller, the newest OUT_KEPT kept.
func _out(item: Array) -> void:
	call["out"].append(item)
	if call["out"].size() > OUT_KEPT:
		call["out"].pop_front()


## Whether the caller is due a new picture of the being's eyes (5 a second); marks it sent.
func eye_due() -> bool:
	if call == null or Time.get_ticks_msec() - int(call["eye_at"]) < EYE_MSEC:
		return false
	call["eye_at"] = Time.get_ticks_msec()
	return true


## The tablet's screen: the caller's picture during a call, a pale glow while it rings, dark else.
func _show() -> void:
	var t = tablet()
	if t == null or t.node == null:
		return
	var screen = t.node.find_child("tablet_screen", true, false)
	if screen == null or not (screen.material_override is StandardMaterial3D):
		return
	var mat: StandardMaterial3D = screen.material_override
	if call != null and call["image"] != null:
		var image: Image = call["image"]
		var tex = mat.albedo_texture
		if tex is ImageTexture and tex.get_width() == image.get_width() and tex.get_height() == image.get_height():
			tex.update(image)
		else:
			mat.albedo_texture = ImageTexture.create_from_image(image)
		mat.albedo_color = Color.WHITE
	else:
		mat.albedo_texture = null
		mat.albedo_color = Color(0.55, 0.8, 0.65) if ring != null or call != null else Color(0.02, 0.02, 0.025)


## Whether the tablet's screen shows a picture now (tests, the owner's view).
func showing() -> bool:
	var t = tablet()
	if t == null or t.node == null:
		return false
	var screen = t.node.find_child("tablet_screen", true, false)
	return screen != null and screen.material_override is StandardMaterial3D and screen.material_override.albedo_texture != null


## For the snapshots and /api/call: the ring, the call on, rings left, the last calls (never
## a picture or a sound).
func snapshot() -> Dictionary:
	var on = null
	if call != null:
		on = {"with": call["who"], "by": call["by"], "began": snappedf(float(call["began"]), 0.001), "seconds": _seconds()}
	var ringing = null
	if ring != null:
		ringing = {"by": ring["by"], "since": snappedf(float(ring["since"]), 0.001)}
	return {"ringing": ringing, "on": on, "rings_left": rings_left(), "visitors": visitors,
		"last": history.slice(maxi(0, history.size() - 5)), "showing": showing()}


## What anyone but the owner and the one on the call is told of the tablet (world/video_call.py
## told): whether it rings and whether a call is on; never who, when, nor the calls before.
func told() -> Dictionary:
	return {"ringing": ring != null, "on": call != null}


## A world snapshot as one client is sent it: ``whole`` to the owner and to the one on the call;
## anyone else is told only whether the tablet rings and a call is on (``told``) in its
## activities' "call" (world/video_call.py state_for), the rest as it is.
func state_for(state: Dictionary, whole: bool) -> Dictionary:
	if whole or not (state.get("activities") is Dictionary) or not state["activities"].has("call"):
		return state
	var out := state.duplicate()
	var activities: Dictionary = (state["activities"] as Dictionary).duplicate()
	activities["call"] = told()
	out["activities"] = activities
	return out


## What happened that those it rings must be told (taken: told once).
func take_notices() -> Array:
	var out := notices
	notices = []
	return out
