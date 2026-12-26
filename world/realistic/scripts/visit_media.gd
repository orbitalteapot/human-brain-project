# The owner's side of the activities in the visit client (API 2): the film on the
# living-room television with its sound, the subtitles, the radio's music, the page of a
# book in hand, and the remote. Pictures and sound come straight from the library
# service on the home network (library.gd); what plays, where and when comes from the
# world's ticks, so the owner and the being watch the same moment of the same film.
#
#   T          the films in the library (then 1-9 to put one on)
#   Space      pause / play          [ ]  back / forward 10 s        Backspace  stop
#   M          the radio on / off    E    on the television: watch; the radio: listen;
#              the stove: cook; the board: move; a person with the ball in hand: throw
#   R          read the book in your hand (the page is shown; R again turns it)
extends Node

const C = preload("res://scripts/consts.gd")
const Library = preload("res://scripts/library.gd")
const Address = preload("res://scripts/address.gd")

const PICTURE := 480                 # the width of the film drawn on the owner's television
const PICTURE_FPS := 10.0
const RATE := 22050

var visit
var library
var screen: Dictionary = {}
var radio: Dictionary = {}
var _tick_at := 0.0
var _menu: Label
var _subtitle: Label
var _page: Label
var _menu_open := false
var _frame_busy := false
var _frame_at := -100.0
var _frame_item := ""
var _last_frame_ms := 0
var _film := {}
var _music := {}


## Makes the owner's side of the activities: the library (connected now when --library names
## it, else when the world says where it is, ``joined``), the labels for the film menu, the
## subtitles and a book's page, and a sound player each for the film and the radio.
func setup(the_visit, options: Dictionary) -> void:
	visit = the_visit
	name = "Activities"
	library = Library.new()
	add_child(library)
	if options.has("library"):
		library.setup(str(options["library"]))
	var layer := CanvasLayer.new()
	add_child(layer)
	_menu = _label(layer, Vector2(24, 90), 18)
	_subtitle = _label(layer, Vector2(0, 0), 22)
	_subtitle.set_anchors_preset(Control.PRESET_CENTER_BOTTOM)
	_subtitle.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_subtitle.position = Vector2(-400, -90)
	_subtitle.size = Vector2(800, 60)
	_page = _label(layer, Vector2(0, 0), 16)
	_page.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	_page.position = Vector2(-520, 60)
	_page.size = Vector2(500, 600)
	_page.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_film = _player("film")
	_music = _player("music")


func _label(layer: CanvasLayer, at: Vector2, font: int) -> Label:
	var l := Label.new()
	l.position = at
	l.add_theme_font_size_override("font_size", font)
	l.add_theme_constant_override("outline_size", 5)
	l.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.85))
	l.visible = false
	layer.add_child(l)
	return l


## A 3D sound player fed by an AudioStreamGenerator (mono PCM at RATE, two seconds
## buffered), and what ``_sound`` keeps of what it plays.
func _player(kind: String) -> Dictionary:
	var gen := AudioStreamGenerator.new()
	gen.mix_rate = RATE
	gen.buffer_length = 2.0
	var p := AudioStreamPlayer3D.new()
	p.name = kind + "_sound"
	p.stream = gen
	p.unit_size = 3.0
	add_child(p)
	return {"node": p, "kind": kind, "item": "", "t": 0.0, "busy": false, "playback": null}


## The world says where its library is; on another PC, a loopback address there means
## the world PC itself.
func joined(m: Dictionary) -> void:
	if library.url != "" or str(m.get("library", "")) == "":
		return
	var url := str(m["library"])
	var host: String = Address.host_of(visit.url)
	for loop in ["127.0.0.1", "localhost"]:
		url = url.replace("//" + loop + ":", "//" + host + ":")
	library.setup(url)


## Takes what a world tick says the television and the radio are playing, and when (so
## ``_now`` can carry their position on between ticks), and shows the page of a book the
## owner is reading.
func on_tick(m: Dictionary) -> void:
	var acts = m.get("state", {}).get("activities", null)
	if typeof(acts) == TYPE_DICTIONARY:
		screen = acts.get("screens", {}).get("tv", {})
		radio = acts.get("radios", {}).get("radio", {})
	_tick_at = Time.get_ticks_msec() / 1000.0
	var reading = null
	for media in m.get("media", []):
		if str(media.get("source", "")) == "book":
			reading = media
	_page.visible = reading != null
	if reading != null:
		_page.text = "%s — page %d of %d\n\n%s" % [reading["title"], int(reading["position"]), int(reading["duration"]),
			reading["text"]]


## Shows the owner why an activity control they sent was refused.
func on_message(m: Dictionary) -> void:
	if str(m.get("type", "")) == "control" and not bool(m.get("ok", true)):
		visit._log("[color=orange]%s[/color]" % visit.plain(m.get("error", "")))


## Where the world is in what it plays, carried on from its last tick.
func _now(p: Dictionary) -> float:
	if p.is_empty() or str(p.get("item", "")) == "":
		return 0.0
	var t := float(p.get("position", 0.0))
	if bool(p.get("playing", false)):
		t += Time.get_ticks_msec() / 1000.0 - _tick_at
	return minf(t, float(p.get("duration", t))) if float(p.get("duration", 0.0)) > 0.0 else t


## Each frame: asks the library for the television's next picture (at most PICTURE_FPS a
## second, one request at a time, at the position ``_now`` says), shows the subtitle while
## the owner is in the living room, puts the film's sound at the television and the music at
## the radio, and keeps both fed (``_sound``).
func _process(_delta: float) -> void:
	if visit == null or visit.builder == null:
		return
	var item := str(screen.get("item", ""))
	var t := _now(screen)
	# the picture
	if item == "":
		visit.builder.set_screen("tv", null)
	elif library.url != "" and not _frame_busy and (item != _frame_item or absf(t - _frame_at) >= 1.0 / PICTURE_FPS) \
			and Time.get_ticks_msec() - _last_frame_ms >= 1000.0 / PICTURE_FPS:
		_frame_busy = true
		_last_frame_ms = Time.get_ticks_msec()
		library.frame(item, t, PICTURE, "full", func(bytes: PackedByteArray, headers: Dictionary):
			_frame_busy = false
			if bytes.is_empty():
				return
			_frame_item = item
			_frame_at = t
			var image = Image.create_from_data(int(headers.get("x-width", PICTURE)), int(headers.get("x-height", PICTURE)),
				false, Image.FORMAT_RGB8, bytes)
			visit.builder.set_screen("tv", image))
	# the subtitle, for the owner in the room
	var line := str(screen.get("line", ""))
	_subtitle.visible = item != "" and line != "" and visit._zone_of_me() == "living room"
	_subtitle.text = line
	# the sound
	var tv: Dictionary = visit.layout.furniture.get("tv", {})
	if not tv.is_empty():
		(_film["node"] as Node3D).global_position = C.p2g(tv["center"].x, tv["center"].y, 0.85)
	_sound(_film, "film", item, t, bool(screen.get("playing", false)))
	var music_item := str(radio.get("item", ""))
	for th in visit.state.get("things", []):
		if str(th["id"]) == "radio":
			(_music["node"] as Node3D).global_position = C.p2g(float(th["x"]), float(th["y"]), float(th["z"]) + 0.1)
	_sound(_music, "music", music_item, _now(radio), bool(radio.get("playing", false)))


## Keeps one player's sound in step with the world. It stops with nothing playing; it starts
## again from the world's position when it is out of step by more than 0.7 s (a seek, a
## pause, another film); and it asks the library for the next second of sound whenever less
## than a second is buffered, one request at a time. A piece that comes back after the
## player has moved on is dropped.
func _sound(p: Dictionary, kind: String, item: String, t: float, playing: bool) -> void:
	var node: AudioStreamPlayer3D = p["node"]
	if item == "" or not playing or library.url == "":
		if node.playing:
			node.stop()
		p["item"] = ""
		return
	if not node.playing:
		node.play()
		p["playback"] = node.get_stream_playback()
	var pb: AudioStreamGeneratorPlayback = p["playback"]
	if pb == null:
		return
	var queued := float(pb.get_frames_available())
	var buffered := 2.0 - queued / RATE
	# Out of step with the world (a seek, a pause, another film): start again from it.
	if item != p["item"] or absf(float(p["t"]) - buffered - t) > 0.7:
		pb.clear_buffer()
		p["item"] = item
		p["t"] = t
		p["busy"] = false
		buffered = 0.0
	if p["busy"] or buffered > 1.0:
		return
	p["busy"] = true
	var start: float = p["t"]
	library.get_bytes("/%s/%s/audio?t=%.3f&seconds=1&rate=%d" % [kind, item.uri_encode(), start, RATE],
		func(bytes: PackedByteArray, _headers: Dictionary):
			p["busy"] = false
			if bytes.is_empty() or p["item"] != item or absf(float(p["t"]) - start) > 1e-3:
				return
			var frames := PackedVector2Array()
			frames.resize(bytes.size() / 2)
			for i in frames.size():
				var v := bytes.decode_s16(i * 2) / 32768.0
				frames[i] = Vector2(v, v)
			if pb.can_push_buffer(frames.size()):
				pb.push_buffer(frames)
			p["t"] = start + frames.size() / float(RATE))


# ------------------------------------------------------------------- doing --
## What a key does in the activities (see the top of this file): a request sent to the
## world, or the film menu. True when the key was the activities'.
func key(code: int) -> bool:
	match code:
		KEY_T:
			_menu_open = not _menu_open
			var lines = ["Films (1-9 to put one on, T to close):"]
			var films: Array = library.of_kind("film")
			for i in mini(films.size(), 9):
				lines.append("%d  %s" % [i + 1, films[i]["title"]])
			if films.is_empty():
				lines.append("(no films: start the world with --library)")
			_menu.text = "\n".join(lines)
			_menu.visible = _menu_open
			return true
		KEY_SPACE:
			visit._send({"type": "screen", "op": "toggle"} if str(screen.get("item", "")) != "" else {"type": "screen", "op": "play"})
			return true
		KEY_BRACKETLEFT, KEY_BRACKETRIGHT:
			visit._send({"type": "screen", "op": "skip", "seconds": -10.0 if code == KEY_BRACKETLEFT else 10.0})
			return true
		KEY_BACKSPACE:
			visit._send({"type": "screen", "op": "stop"})
			return true
		KEY_M:
			var on := str(radio.get("item", "")) != "" and bool(radio.get("playing", false))
			visit._send({"type": "radio", "op": "pause" if on else ("resume" if str(radio.get("item", "")) != "" else "play")})
			return true
		KEY_R:
			visit._verb("read", null)
			return true
	if _menu_open and code >= KEY_1 and code <= KEY_9:
		var films2: Array = library.of_kind("film")
		var index := code - KEY_1
		if index < films2.size():
			visit._send({"type": "screen", "op": "play", "item": films2[index]["id"]})
			_menu_open = false
			_menu.visible = false
		return true
	return false


## The activity's verb for what is aimed at, or null for the usual one.
func use(target: String, holding: String):
	if target == "tv":
		return ["watch", "tv"]
	if target == "stove" and holding == "":
		return ["cook", "stove"]
	if target == "radio" and holding == "":
		return ["listen", "radio"]
	if target == "board" and holding == "":
		return ["play", "board"]
	if holding != "":
		for th in visit.state.get("things", []):
			if str(th["id"]) == holding and str(th["kind"]) == "ball":
				for a in visit.state.get("agents", []):
					if str(a["id"]) == target:
						return ["play", target]
	return null
