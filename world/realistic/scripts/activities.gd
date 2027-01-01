# Activities (contract API 2): the television, books, the radio, games, the stove.
# The same rules and words as the reference world's world/activities.py (docs/world.md,
# "Activities"); world.gd calls in at the same points: the verbs watch, read, play,
# listen and cook; touch; each tick before sound travels; each observation's media.
#
# Films, the owner's books and music come from the library service (library.gd). The
# television's picture is the film itself, shown on the screen mesh (so the owner and
# every being's eyes see it), and each watcher is given the film's frame at its eye
# size as bytes beside its observation.
#
# A screen the owner (or a visitor with their own join token) shares to the television, live
# (world/screen_share.py: how YouTube is watched together, docs/films.md), is shown in place of a
# film: its newest picture on the screen mesh and as the watchers' frame, its sound heard as a
# film's, nothing of it kept. net_server.gd takes the share; share_start, share_frame,
# share_audio and share_stop here, as the reference world's.
#
# The library answers a few frames after it is asked. Under lockstep the world waits for it
# (waiting(), net_server.gd): a tick's observations carry that tick's frame, and a film's
# lines are said in the tick they begin, even in the tick the film was put on (its dialogue
# arriving after the tick ran: _dialogue_came). In real time the newest frame there is is
# shown while the one for now comes, as the reference world's would be if it had to wait.
extends Node

const C = preload("res://scripts/consts.gd")
const Library = preload("res://scripts/library.gd")
const Props = preload("res://scripts/props.gd")
const VideoCall = preload("res://scripts/video_call.gd")

const SCREEN_RANGE := 7.0
const SHARE_RANGE := 3.0
const FILM_VOLUME := 1.0
const FILM_SOUND := 0.3
const MUSIC_SOUND := 0.4
const MUSIC_AUDIBLE := 1.0
const MENU_SIZE := 20
const WORDS_PER_MINUTE := 220.0
const MIN_PAGE_SECONDS := 8.0
const THROW_SPEED := 5.0
const THROW_RANGE := 10.0
const CATCH_ANGLE := deg_to_rad(50.0)
const READY_TICKS := 10
const COOK_SECONDS := 30.0
const HIDE_TICKS := 3000
const SEARCH_TICKS := 3
const BOARD_GOAL := 15
const BOARD_STREAMS := {5: 3, 10: 8}
const BOARD_STEPS := 3
const BOARD_MOVES := 40
const SHELF_BOOKS := 14
const SCREEN_TEXTURE := 320          # width of the picture drawn on the television
const SCREEN_CHARS := 900            # what the computer's screen shows at once (docs/computer.md)
const SCREEN_WAITING := "Your computer. Look something up, or open a page."
const PAGE_LIMITS := {"title": 300, "url": 2048, "text": 200000}

const NOTES_ON_CLOUDS := ["Notes on Clouds\n\nClouds are made of water that has learned to float. Warm air rises, carries water up as vapour that nobody can see, and cools as it climbs. When it is cool enough the vapour gathers on specks of dust into droplets far smaller than a raindrop, so many of them that together they are white. A cloud is not a thing so much as a place where this is happening.",
	"The low flat clouds that cover the whole sky on a grey morning are stratus. They are a lid. Under them the light is even and shadows are faint, and a fine drizzle may fall that is hardly rain at all.\n\nThe heaped clouds with flat bottoms and bright round tops are cumulus. Each one sits on a column of rising warm air, and its flat base is the height at which that air became cool enough. On a summer afternoon they grow. If one grows tall enough its top freezes, spreads out like an anvil, and it becomes a storm.",
	"The thin white streaks very high up are cirrus, made of ice. They move fast in winds you cannot feel on the ground. Seeing cirrus thicken across the sky from the west is an old sign that rain will come within a day.\n\nTo watch clouds well, lie on your back, choose one edge, and keep your eyes on it. Within a minute it will have changed shape. Nothing in the sky stays as it is, and that is most of what there is to learn about clouds."]

var world
var library
var screens: Dictionary = {}      # furniture id -> player dict
var radios: Dictionary = {}       # thing id -> player dict
var reading: Dictionary = {}      # agent id -> {book, page, seconds}
var bookmarks: Dictionary = {}    # "agent|book" -> page
var watching: Dictionary = {}
var listening: Dictionary = {}
var sightings: Dictionary = {}    # agent id -> thing id -> [spot, words]: where it last saw it
var frame_sizes: Dictionary = {}  # agent id -> size asked for (0: none)
var flights: Array = []
var ready_until: Dictionary = {}
var rally: Dictionary = {}
var cooking: Dictionary = {}
var board = null
var hide = null
var games: Array = []
var history: Array = []
var _frames: Dictionary = {}      # "screen|size|fit" -> {"got": {"item@t": frame}, "asked": {"item@t": true}, "shown"}
var _wanted: Dictionary = {}      # "screen|size|fit" -> screen id: the frames this tick's observations show
var _meals := 0
var _shelved := false
var computers: Dictionary = {}    # thing id -> computer dict (its computer: docs/computer.md)
var shares: Dictionary = {}       # screen id -> a screen shared to it (share_start): never kept
var calls = VideoCall.new()       # the tablet's calls (video_call.gd, world/video_call.py)

const SHARE_PREFIX := "shared:"
const SHARE_MAX_FRAME := 240 * 1024  # world/screen_share.py: MAX_FRAME, MAX_SIDE, KEEP_SIDE, IDLE_SECONDS
const SHARE_MAX_SIDE := 1920
const SHARE_KEEP_SIDE := 640
const SHARE_IDLE_MSEC := 15000


## A new player of films (a screen) or music (a radio), with nothing on: what it plays,
## where it is in it, whether it plays, its volume, who started it, what it has played, and
## ``said``, how far into the film its dialogue has been said (lines begun up to there).
static func player(id: String, kind: String) -> Dictionary:
	return {"id": id, "kind": kind, "item": "", "title": "", "position": 0.0, "duration": 0.0, "playing": false,
		"volume": 1.0, "started_by": "", "played": [], "said": 0.0}


## Makes the activities for the world's house: a player for every screen and radio, the
## board when there is one, each computer, and the library (its books are shelved when its
## catalogue comes; a film's lines are said when its dialogue comes).
func setup(the_world, library_url: String) -> void:
	world = the_world
	name = "Activities"
	calls.setup(the_world)
	library = Library.new()
	library.name = "Library"
	add_child(library)
	for fid in world.furniture:
		if world.furniture[fid].get("screen", null) != null:
			screens[fid] = player(fid, "screen")
	for tid in world.things:
		if world.things[tid].kind == "radio":
			radios[tid] = player(tid, "radio")
	if world.things.has("board"):
		board = new_board()
	for tid in world.things:
		if world.things[tid].kind == "computer":
			computers[tid] = computer(tid)
	library.loaded.connect(_shelve)
	library.dialogue_loaded.connect(_dialogue_came)
	library.setup(library_url)


## The owner's books on the study shelf (their pages fetched now: books are small).
##
## They stand along the shelf's first box, coloured by their id, at most SHELF_BOOKS of
## them.
func _shelve() -> void:
	if _shelved or not world.furniture.has("shelf"):
		return
	_shelved = true
	var shelf: Dictionary = world.furniture["shelf"]
	var box: Array = shelf["boxes"][0]
	var books: Array = library.of_kind("book").slice(0, SHELF_BOOKS)
	for i in books.size():
		var item: Dictionary = books[i]
		var id := str(item["id"])
		var y = float(box[1]) + 0.15 + (i + 0.5) * (float(box[3]) - float(box[1]) - 0.3) / maxf(books.size(), 1)
		var hue = float(id.hash() % 1000) / 1000.0
		var spec = {"id": id, "kind": "book", "on": "shelf", "at": [(float(box[0]) + float(box[2])) * 0.5, y],
			"size": 0.22, "color": [0.3 + 0.5 * hue, 0.25 + 0.3 * (1.0 - hue), 0.3], "title": str(item["title"]),
			"home": "shelf", "model": ""}
		if not world.things.has(id):
			var t = world._make_thing(spec)
			world._settle_thing(t)
		library.want_pages(id)
	if world.pastimes != null:
		world.pastimes.shelve_more(library, SHELF_BOOKS)     # the rest on the library's bookcases


## The library's films, in its order.
func films() -> Array:
	return library.of_kind("film")


## The library's music, in its order.
func tracks() -> Array:
	return library.of_kind("music")


## What a screen (or a radio) with nothing on shows: the first MENU_SIZE films (or tracks)
## with their ids, to choose from; "" when there are none.
func menu(kind: String) -> String:
	var list = films() if kind == "film" else tracks()
	if list.is_empty():
		return ""
	var lines = []
	for item in list.slice(0, MENU_SIZE):
		lines.append("%s [%s]" % [item["title"], item["id"]])
	return ("Films" if kind == "film" else "Music") + ":\n" + "\n".join(lines)


## The size of the film frames a body is given (its join's "media"; a being that did not say
## gets its view's size, 224 without a view, anyone else none).
func frame_size_of(a) -> int:
	if frame_sizes.has(a.id):
		return int(frame_sizes[a.id])
	return 0 if a.kind != "being" else (a.view_size if a.view_size > 0 else 224)


# --------------------------------------------------------------------- players --
## Keeps what was played, paused and done in the activities' history (the last thousand or
## more).
func _log(who, what: String, item: String = "", title: String = "") -> void:
	history.append([world.tick, who.name if who != null and not (who is String) else str(who if who != null else ""),
		what, item, title])
	if history.size() > 2000:
		history = history.slice(1000)


## What a player puts on next: the radio the next track after the one it played (round the
## list); a screen the first film it has not played, else the one it played longest ago.
func _next_item(p: Dictionary):
	var list = films() if p["kind"] == "screen" else tracks()
	if list.is_empty():
		return null
	if p["kind"] == "radio" and p["item"] != "":
		var index := -1
		for i in list.size():
			if str(list[i]["id"]) == p["item"]:
				index = i
		return list[(index + 1) % list.size()]
	for item in list:
		if not (p["played"] as Array).has(str(item["id"])):
			return item
	var best = list[0]
	for item in list:
		if (p["played"] as Array).find(str(item["id"])) < (p["played"] as Array).find(str(best["id"])):
			best = item
	return best


## Puts an item on a player from its start (a film's dialogue asked for at once), and notes
## who did it.
func _start(p: Dictionary, item: Dictionary, who) -> void:
	p["item"] = str(item["id"])
	p["title"] = str(item["title"])
	p["duration"] = float(item.get("duration", 0.0))
	p["position"] = 0.0
	p["said"] = 0.0
	p["playing"] = true
	p["started_by"] = who.id if who != null else ""
	(p["played"] as Array).erase(p["item"])
	(p["played"] as Array).append(p["item"])
	if p["kind"] == "screen":
		library.want_dialogue(p["item"])
	_log(who, "play", p["item"], p["title"])


## The remote: play (an item, or the next one), pause, resume, toggle, seek, skip, stop,
## next, volume, for the player ``pid``. {"ok": true, "state"} or {"ok": false, "error"}.
## The owner's remote, an admin message, a being's verbs and the people all go through here.
func control(op: String, pid: String = "tv", item = null, seconds = null, volume = null, who = null) -> Dictionary:
	var p = screens.get(pid, radios.get(pid, null))
	if p == null:
		return {"ok": false, "error": "there is no %s here" % pid}
	if shares.has(pid) and op != "volume":
		return {"ok": false, "error": "%s is sharing a screen on the television" % shares[pid]["who"]}
	match op:
		"play":
			var chosen = null
			if item != null and str(item) != "":
				chosen = library.by_id.get(str(item), null)
				var wanted = "film" if p["kind"] == "screen" else "music"
				if chosen == null or str(chosen["kind"]) != wanted:
					return {"ok": false, "error": "there is no %s called %s" % [wanted, item]}
			else:
				chosen = _next_item(p)
				if chosen == null:
					return {"ok": false, "error": "there is nothing to play"}
			_start(p, chosen, who)
		"pause", "resume", "toggle":
			if p["item"] == "":
				return {"ok": false, "error": "nothing is playing"}
			p["playing"] = op == "resume" or (op == "toggle" and not p["playing"])
			if p["playing"] and p["duration"] > 0.0 and p["position"] >= p["duration"]:
				p["position"] = 0.0
				p["said"] = 0.0
			_log(who, "resume" if p["playing"] else "pause", p["item"], p["title"])
		"seek", "skip":
			if p["item"] == "":
				return {"ok": false, "error": "nothing is playing"}
			var target = float(seconds if seconds != null else 0.0) + (p["position"] if op == "skip" else 0.0)
			p["position"] = clampf(target, 0.0, p["duration"] if p["duration"] > 0.0 else maxf(target, 0.0))
			p["said"] = p["position"]
			_log(who, "seek", p["item"], p["title"])
		"stop":
			_log(who, "stop", p["item"], p["title"])
			p["item"] = ""
			p["title"] = ""
			p["position"] = 0.0
			p["said"] = 0.0
			p["duration"] = 0.0
			p["playing"] = false
			p["started_by"] = ""
		"next":
			var nxt = _next_item(p)
			if nxt == null:
				return {"ok": false, "error": "there is nothing to play"}
			_start(p, nxt, who)
		"volume":
			p["volume"] = clampf(float(volume if volume != null else 1.0), 0.0, 2.0)
		_:
			return {"ok": false, "error": "unknown control " + op}
	return {"ok": true, "state": player_state(p)}


## A player's state as observations, snapshots and the remote report it, with the line of
## dialogue spoken now.
func player_state(p: Dictionary) -> Dictionary:
	if shares.has(p["id"]):
		var sh: Dictionary = shares[p["id"]]
		return {"id": p["id"], "kind": p["kind"], "item": SHARE_PREFIX + sh["who"], "title": "Shared screen: " + sh["who"],
			"position": _shared_seconds(sh), "duration": 0.0, "playing": true, "volume": p["volume"], "line": "",
			"started_by": "", "shared_by": sh["who"]}
	var line = library.line_at(p["item"], p["position"]) if p["kind"] == "screen" and p["item"] != "" else ""
	return {"id": p["id"], "kind": p["kind"], "item": p["item"], "title": p["title"],
		"position": C.r4(p["position"]), "duration": C.r4(p["duration"]), "playing": p["playing"],
		"volume": p["volume"], "line": line, "started_by": p["started_by"]}


## Where a player's sound comes from: a screen's middle 0.85 m up, a radio where it is (far
## below the floor when it is gone).
func _point(p: Dictionary) -> Vector3:
	if p["kind"] == "screen":
		var c: Vector2 = world.furniture[p["id"]]["center"]
		return Vector3(c.x, c.y, 0.85)
	if not world.things.has(p["id"]):
		return Vector3(0, 0, -100)
	return world.thing_position(world.things[p["id"]])


# ------------------------------------------------------------------- each tick --
## The activities' part of a world tick, before sound travels: each film and track moves on
## a tick and sounds (a film's lines are said), a film ends and a radio goes on to its next
## track; then reading, the computers, a ball in flight, cooking, the board game and
## hide-and-find move on, and each screen's frames are asked for (``_refresh_frames``).
func tick() -> void:
	for p in screens.values() + radios.values():
		if p["kind"] == "radio" and not world.things.has(p["id"]):
			continue
		if p["item"] == "" or not p["playing"] or shares.has(p["id"]):
			continue
		p["position"] += C.TICK_SECONDS
		var at := _point(p)
		if p["kind"] == "screen":
			world._noise("film", at.x, at.y, FILM_SOUND * p["volume"], p["id"])
			_say_lines(p)
		else:
			world._noise("music", at.x, at.y, MUSIC_SOUND * p["volume"], p["id"])
		if p["duration"] > 0.0 and p["position"] >= p["duration"]:
			if p["kind"] == "radio":
				var nxt = _next_item(p)
				if nxt != null:
					_start(p, nxt, null)
			else:
				p["position"] = p["duration"]
				p["playing"] = false
				_log("", "ended", p["item"], p["title"])
	_shares_on()
	calls.tick()
	_read_on()
	_computers_on()
	_fly()
	_cook_on()
	_board_on()
	_hide_on()
	for id in ready_until.keys():
		if world.tick > int(ready_until[id]):
			ready_until.erase(id)
	_refresh_frames()


## The film's lines that began since its dialogue was last said, up to where it is now: this
## tick's (the reference world's lines_between(before, position)). Its dialogue not here yet
## (asked for when the film was put on), nothing is said; when it comes (_dialogue_came) the
## lines of the tick before are said then, and none older: under lockstep the world waits for
## it, so that is the tick the film was put on, and its observations are not sent before.
func _say_lines(p: Dictionary) -> void:
	if not library.dialogue.has(p["item"]):
		return
	var from: float = p["said"]
	if from < p["position"] - C.TICK_SECONDS - 1e-6:
		from = p["position"] - C.TICK_SECONDS
	var at := _point(p)
	for line in library.lines_between(p["item"], from, p["position"]):
		_speak_film(at.x, at.y, str(line[2]), p["volume"])
	p["said"] = p["position"]


## A film's dialogue has come from the library: the lines it should have said this tick are
## said now.
func _dialogue_came(id: String) -> void:
	for p in screens.values():
		if p["item"] == id:
			_say_lines(p)


## A line of a film, heard as speech from the screen (louder when it ends with "!") by every
## body near enough: as words where it is loud enough, else as a voice. A loud enough line
## wakes a sleeper; a quieter one is not heard asleep.
func _speak_film(x: float, y: float, text: String, volume: float) -> void:
	var loud = FILM_VOLUME * volume * (2.0 if text.ends_with("!") else 1.0)
	for l in world.agents.values():
		if not l.present:
			continue
		var level: float = world.loudness(x, y, l.x, l.y, loud)
		if level < C.SOUND_LOUDNESS:
			continue
		if l.asleep:
			if level >= C.WAKE_LOUDNESS:
				world._wake(l, "you woke up: the television woke you")
			else:
				continue
		var distance = Vector2(x - l.x, y - l.y).length()
		var bearing = world._bearing(l, x, y) if distance > 1e-6 else 0.0
		if level >= C.WORDS_LOUDNESS:
			l.heard.append({"speaker": "film", "text": text, "bearing": C.r4(bearing), "distance": C.r4(distance),
				"loudness": C.r4(level), "own": false, "source": "world"})
		else:
			l.sounds["voice|film"] = {"kind": "voice", "bearing": C.r4(bearing), "distance": C.r4(distance),
				"loudness": C.r4(level)}


# --------------------------------------------------------------- frames --
const FRAMES_KEPT := 6               # frames kept per screen and size: now, the next, and a few before
const FRAMES_ASKED := 2              # asked for at once per screen and size (now, and the next)


## Keep each screen's picture current: the frame for every eye size someone watching
## asked for, and the picture drawn on the screen mesh.
##
## A screen with nothing on is dark, and its frames are forgotten.
func _refresh_frames() -> void:
	_wanted.clear()
	for p in screens.values():
		if shares.has(p["id"]):
			continue                       # a shared screen's picture is drawn as it comes (share_frame)
		if p["item"] == "":
			if world.builder.has_method("set_screen"):
				world.builder.set_screen(p["id"], null)
			for k in _frames:
				if k.begins_with(p["id"] + "|"):
					_frames[k]["shown"] = ""
			continue
		var wanted := {}
		for a in world.agents.values():
			if a.kind == "being" and a.present and not a.asleep and frame_size_of(a) > 0 \
					and _near_screen(a, p):
				wanted["%d|letterbox" % frame_size_of(a)] = true
		if world.can_render:
			wanted["%d|full" % SCREEN_TEXTURE] = true
		for key in wanted:
			_wanted[p["id"] + "|" + key] = p["id"]
			_want_frame(p, key)


## Whether a body is near enough a screen (SCREEN_RANGE and a metre) that its frames are
## fetched for it.
func _near_screen(a, p: Dictionary) -> bool:
	var c: Vector2 = world.furniture[p["id"]]["center"]
	return Vector2(a.x, a.y).distance_to(c) <= SCREEN_RANGE + 1.0


## A film position rounded to the tick: frames are asked for and kept by it.
static func _moment(position: float) -> float:
	return snappedf(position, C.TICK_SECONDS)


## A frame's key: the item and its moment.
static func _frame_name(item: String, t: float) -> String:
	return "%s@%.3f" % [item, t]


## The frame at the film's moment now and, while it plays, the next tick's, asked for while
## the beings think about this one: it is usually there when the tick comes.
func _want_frame(p: Dictionary, key: String) -> void:
	var slot: Dictionary = _frames.get_or_add(p["id"] + "|" + key, {"got": {}, "asked": {}, "shown": ""})
	var t := _moment(p["position"])
	_fetch(slot, p, key, t)
	if p["playing"] and (p["duration"] <= 0.0 or t + C.TICK_SECONDS <= p["duration"] + 1e-6):
		_fetch(slot, p, key, _moment(t + C.TICK_SECONDS))
	if key.ends_with("|full"):
		_show(slot, p)


## Asks the library for a frame of the film at ``t``, unless it is here or asked for
## already. At most FRAMES_ASKED requests are out per screen and size; the newest
## FRAMES_KEPT frames are kept. A frame that failed is kept too (empty), so a lockstep world
## does not wait for it again.
func _fetch(slot: Dictionary, p: Dictionary, key: String, t: float) -> void:
	var item: String = p["item"]
	var fname := _frame_name(item, t)
	if slot["got"].has(fname) or slot["asked"].has(fname) or slot["asked"].size() >= FRAMES_ASKED:
		return                         # (a full slot asks again when an answer comes)
	slot["asked"][fname] = true
	var parts = key.split("|")
	library.frame(item, t, int(parts[0]), parts[1], func(bytes: PackedByteArray, headers: Dictionary):
		slot["asked"].erase(fname)
		# Kept even when it failed (no bytes): the observation then shows no frame, as the
		# reference world's does, and a lockstep world does not wait for it again.
		slot["got"][fname] = {"item": item, "t": t, "bytes": bytes, "w": int(headers.get("x-width", parts[0])),
			"h": int(headers.get("x-height", parts[0]))}
		while slot["got"].size() > FRAMES_KEPT:
			slot["got"].erase(slot["got"].keys()[0])
		if p["item"] != "":
			_want_frame(p, key)          # what the film wants now, if that was not it (and the picture)
		elif parts[1] == "full":
			_show(slot, p))


## The frame at the film's moment now. Under lockstep that one or none: the tick waited for
## it (net_server.gd), and a being never sees an older picture than the tick's. In real time,
## while it comes, the newest of this film there is up to now.
func _current(slot: Dictionary, p: Dictionary):
	var got: Dictionary = slot["got"]
	var t := _moment(p["position"])
	var exact = got.get(_frame_name(p["item"], t), null)
	if exact != null or world.lockstep:
		return exact
	var best = null
	for fname in got:
		var e: Dictionary = got[fname]
		if e["item"] == p["item"] and float(e["t"]) <= t + 1e-6 and not (e["bytes"] as PackedByteArray).is_empty() \
				and (best == null or float(e["t"]) > float(best["t"])):
			best = e
	return best


## The picture drawn on the television: the film's frame now.
func _show(slot: Dictionary, p: Dictionary) -> void:
	if p["item"] == "" or not world.builder.has_method("set_screen"):
		return
	var e = _current(slot, p)
	if e == null or (e["bytes"] as PackedByteArray).is_empty():
		return
	var fname := _frame_name(e["item"], e["t"])
	if slot["shown"] == fname:
		return
	slot["shown"] = fname
	world.builder.set_screen(p["id"], Image.create_from_data(e["w"], e["h"], false, Image.FORMAT_RGB8, e["bytes"]))


## The film frame a watcher of ``size`` pixels is given with this tick's observation
## (the whole picture, letterboxed in the square its eyes take), or none.
func frame_for(p: Dictionary, size: int) -> PackedByteArray:
	var slot = _frames.get(p["id"] + "|%d|letterbox" % size, null)
	var e = _current(slot, p) if slot != null else null
	if e == null or (e["bytes"] as PackedByteArray).size() != size * size * 3:
		return PackedByteArray()
	return e["bytes"]


## Every frame this tick's observations show (and the picture on the screen) is here, or
## failed. Asks again for any that changed since the tick (the owner's remote meanwhile).
func frames_ready() -> bool:
	for k in _wanted:
		var p: Dictionary = screens[_wanted[k]]
		if p["item"] == "":
			continue
		_want_frame(p, k.substr(str(p["id"]).length() + 1))
		if not _frames[k]["got"].has(_frame_name(p["item"], _moment(p["position"]))):
			return false
	return true


## What a lockstep world waits for before it sends a tick's observations (net_server.gd).
func waiting() -> bool:
	return library.busy() or not frames_ready()


# ---------------------------------------------------------------- media --
## How far the body is from a screen it sees (in front of it, within SCREEN_RANGE, and not
## in a mirror), or -1 when it does not see it.
func _sees_screen(a, p: Dictionary, seen: Array) -> float:
	var entry = null
	for s in seen:
		if s["id"] == p["id"] and not s["reflection"]:
			entry = s
	if entry == null or float(entry["distance"]) > SCREEN_RANGE:
		return -1.0
	var f: Dictionary = world.furniture[p["id"]]
	var c: Vector2 = f["center"]
	var n: Vector2 = C.v2(f["screen"])
	if (a.x - c.x) * n.x + (a.y - c.y) * n.y <= 0.0:
		return -1.0
	return float(entry["distance"])


## Whether someone is watching a screen: awake, in front of it, within SCREEN_RANGE, and
## looking within 45 degrees of it.
func _eyes_on(o, p: Dictionary) -> bool:
	if not o.present or o.asleep:
		return false
	var at := _point(p)
	if Vector2(at.x - o.x, at.y - o.y).length() > SCREEN_RANGE:
		return false
	var n: Vector2 = C.v2(world.furniture[p["id"]]["screen"])
	if (o.x - at.x) * n.x + (o.y - at.y) * n.y <= 0.0:
		return false
	return absf(C.wrap(atan2(at.y - o.y, at.x - o.x) - o.heading - o.gaze_yaw)) <= deg_to_rad(45.0)


## How an observer names someone: by name when it knows them, else "someone".
func _name(observer, o) -> String:
	return o.name if observer.known.has(o.id) else "someone"


## Whether a radio's music is loud enough where a body is to be heard as music.
func _audible(p: Dictionary, a) -> bool:
	var at := _point(p)
	return world.loudness(at.x, at.y, a.x, a.y, MUSIC_AUDIBLE * p["volume"]) >= C.WORDS_LOUDNESS


## One entry of an observation's media: what it is (screen, book, computer, music), its
## title and item, where it is in it, the text shown (a film's line, a book's page, a
## computer's screen), whether it plays, the size of its frame (0: none) and who shares it.
static func media_dict(source: String, title: String, item: String, position: float, duration: float, text: String,
		playing: bool, frame_size: int = 0, shared: Array = [], url: String = "") -> Dictionary:
	var m = {"source": source, "title": title, "item": item, "position": C.r4(position), "duration": C.r4(duration),
		"text": text, "playing": playing, "frame_size": frame_size, "shared_with": shared}
	if source == "computer":
		m["url"] = url
	return m


## [media dicts, frame bytes for those with a frame_size, in order]
##
## What a body perceives of the activities this tick: a screen it sees (the film, its frame,
## who watches with it, or the menu), the book it reads, its computer's screen, music it
## hears (or a radio's menu, in reach and in view). It also keeps where the body last saw
## each thing (hide-and-find asks).
func media(a, seen: Array) -> Array:
	var out = []
	var frames = []
	if a.kind != "person":
		var mine: Dictionary = sightings.get_or_add(a.id, {})
		for s in seen:
			if world.things.has(s["id"]) and not s["reflection"]:
				mine[s["id"]] = where(world.things[s["id"]])
	if not a.present or a.asleep:
		watching.erase(a.id)
		return [out, frames]
	for p in screens.values():
		if _sees_screen(a, p, seen) < 0.0:
			if watching.get(a.id, "") == p["id"]:
				watching.erase(a.id)
			continue
		if shares.has(p["id"]):               # a screen shared to it: live, no words of its own
			var sh: Dictionary = shares[p["id"]]
			var ssize := frame_size_of(a)
			var sbytes: PackedByteArray = _share_eyes(sh, ssize) if ssize > 0 else PackedByteArray()
			var with_it = []
			for o in world.agents.values():
				if o != a and Vector2(o.x - a.x, o.y - a.y).length() <= SHARE_RANGE and _eyes_on(o, p):
					with_it.append(_name(a, o))
			out.append(media_dict("screen", "Shared screen: " + sh["who"], SHARE_PREFIX + sh["who"], _shared_seconds(sh),
				0.0, "", true, ssize if not sbytes.is_empty() else 0, with_it))
			if not sbytes.is_empty():
				frames.append(sbytes)
		elif p["item"] != "":
			var size := frame_size_of(a)
			var bytes: PackedByteArray = frame_for(p, size) if size > 0 else PackedByteArray()
			var shared = []
			for o in world.agents.values():
				if o != a and Vector2(o.x - a.x, o.y - a.y).length() <= SHARE_RANGE and _eyes_on(o, p):
					shared.append(_name(a, o))
			out.append(media_dict("screen", p["title"], p["item"], p["position"], p["duration"],
				library.line_at(p["item"], p["position"]), p["playing"], size if not bytes.is_empty() else 0, shared))
			if not bytes.is_empty():
				frames.append(bytes)
		elif not films().is_empty():
			out.append(media_dict("screen", "", "", 0.0, 0.0, menu("film"), false))
	if reading.has(a.id):
		var r: Dictionary = reading[a.id]
		var pg: Array = pages(r["book"])
		var title = world.things[r["book"]].title if world.things.has(r["book"]) else r["book"]
		out.append(media_dict("book", title, r["book"], float(r["page"]), float(pg.size()),
			str(pg[r["page"] - 1]) if r["page"] >= 1 and r["page"] <= pg.size() else "", true))
	for c in computers.values():                 # its computer's screen, for its user
		if c["on"] and c["user"] == a.id:
			if not c["screens"].is_empty() and (c["title"] != "" or c["url"] != ""):
				out.append(media_dict("computer", c["title"], c["url"], float(c["screen"]), float(c["screens"].size()),
					str(c["screens"][c["screen"] - 1]), true, 0, [], c["url"]))
			else:
				out.append(media_dict("computer", "", "", 0.0, 0.0, SCREEN_WAITING, true, 0, [], ""))
	for p in radios.values():
		if not world.things.has(p["id"]):
			continue
		if p["item"] != "" and p["playing"]:
			if not _audible(p, a):
				continue
			var shared2 = []
			for o in world.agents.values():
				if o != a and o.present and not o.asleep and _audible(p, o):
					shared2.append(_name(a, o))
			out.append(media_dict("music", p["title"], p["item"], p["position"], p["duration"], "", true, 0, shared2))
		elif not tracks().is_empty() and world.within_reach(a, "thing", world.things[p["id"]]):
			var in_view = false
			for s in seen:
				if s["id"] == p["id"]:
					in_view = true
			if in_view:
				out.append(media_dict("music", "", "", 0.0, 0.0, menu("music"), false))
	var on_call: Array = calls.media(a, seen, frame_size_of(a))     # a call on the tablet, in view
	if not on_call.is_empty():
		out.append(on_call[0])
		if not on_call[1].is_empty():
			frames.append(on_call[1])
	return [out, frames]


# ------------------------------------------------------------- the world --
## Whether a screen is lit: playing something, or showing its menu.
func glows(fid: String) -> bool:
	return screens.has(fid) and (screens[fid]["item"] != "" or shares.has(fid) or not films().is_empty())


## What an activity adds to a piece of furniture's state: a screen lit and playing, a stove
## cooking.
func furniture_state(fid: String) -> Dictionary:
	if screens.has(fid):
		if shares.has(fid):
			return {"lit": true, "playing": true, "shared": true}
		return {"lit": glows(fid), "playing": screens[fid]["playing"]}
	if bool(world.furniture[fid].get("stove", false)):
		return {"lit": cooking.has(fid)}
	return {}


## What an activity adds to a thing's state: a computer on, a radio playing, the board's
## token, the tablet lit while it rings or a call is on (video_call.gd).
func thing_state(t) -> Dictionary:
	if computers.has(t.id):
		return {"lit": computers[t.id]["on"]}
	if radios.has(t.id):
		return {"lit": radios[t.id]["playing"], "playing": radios[t.id]["playing"]}
	if t.kind == "board" and board != null:
		return {"stones": board["token"]}
	if t.kind == "tablet":
		return calls.thing_state(t)
	return {}


## A body left: what it was reading, watching, listening to and holding out its hands for is
## forgotten, and its computer closes.
func forget(a) -> void:
	for table in [reading, watching, listening, ready_until, frame_sizes, sightings]:
		table.erase(a.id)
	for c in computers.values():
		if c["on"] and c["user"] == a.id:
			_close_computer(c, "")


## The activities' state for the world's snapshot: the players, who reads and watches,
## cooking, the board, the computers (with what their screens show), hide-and-find, the last
## games and history, and the library.
func snapshot() -> Dictionary:
	var sc = {}
	for id in screens:
		sc[id] = player_state(screens[id])
	var ra = {}
	for id in radios:
		ra[id] = player_state(radios[id])
	var rd = {}
	for id in reading:
		rd[id] = {"book": reading[id]["book"], "page": reading[id]["page"]}
	var ck = {}
	for id in cooking:
		ck[id] = {"cook": cooking[id]["cook"], "ingredients": cooking[id]["ingredients"], "ready": cooking[id]["ready"]}
	var cm = {}
	for id in computers:
		cm[id] = computer_state(computers[id])
		cm[id]["screen_text"] = computer_text(id)          # as the scene draws it
	return {"screens": sc, "radios": ra, "reading": rd, "watching": watching.duplicate(), "cooking": ck,
		"board": board_state() if board != null else null, "computers": cm,
		"hide": hide_score() if hide != null else null,
		"games": games.slice(maxi(0, games.size() - 10)), "history": history.slice(maxi(0, history.size() - 20)),
		"library": library.items.size(), "library_url": library.url, "shares": _shares_state(),
		"call": calls.snapshot()}


# ---------------------------------------------------------- watch and listen --
## A watch or listen target split into [player id or null, item]: "tv:film3", a player's id,
## or an item's id alone.
func _parse(target, players: Dictionary) -> Array:
	if target == null:
		return [null, ""]
	var t := str(target)
	if t.contains(":"):
		var parts = t.split(":", true, 1)
		return [parts[0], parts[1]]
	if not players.has(t) and library.by_id.has(t):
		return [null, t]
	return [t, ""]


## The verb watch: at a screen in view (the one named, or the first it sees), it puts on the
## film named, or watches what plays, or presses play on a paused film, or puts on the next
## one. It is told what happened; it then counts as watching.
func watch(a, target) -> void:
	var parsed = _parse(target, screens)
	var sid = parsed[0]
	var item: String = parsed[1]
	var seen: Array = world.perceive(a)
	if sid == null:
		for id in screens:
			if _sees_screen(a, screens[id], seen) >= 0.0:
				sid = id
		if sid == null:
			world._event(a, "there is no screen in front of you")
			return
	if not screens.has(sid):
		var r = world.resolve(a, sid)
		world._event(a, ("you cannot watch the %s" % _kind_word(r)) if r[0] != null else "you reach for nothing")
		return
	var p: Dictionary = screens[sid]
	if _sees_screen(a, p, seen) < 0.0:
		world._event(a, "you cannot see the television from here")
		return
	if shares.has(sid):                      # a screen shared to it: watched, not changed
		var who: String = shares[sid]["who"]
		if item != "" and item != SHARE_PREFIX + who:
			world._event(a, "%s is sharing a screen on the television" % who)
			return
		world._event(a, "you are watching Shared screen: " + who)
	elif item != "":
		var result = control("play", sid, item, null, null, a)
		if not result["ok"]:
			world._event(a, str(result["error"]))
			return
		world._event(a, "you put on " + p["title"])
	elif p["item"] != "" and p["playing"]:
		world._event(a, "you are watching " + p["title"])
	elif p["item"] != "" and not (p["duration"] > 0.0 and p["position"] >= p["duration"]):
		control("resume", sid, null, null, null, a)
		world._event(a, "you pressed play: " + p["title"])
	else:
		if not control("play", sid, null, null, null, a)["ok"]:
			world._event(a, "there is nothing to watch")
			return
		world._event(a, "you put on " + p["title"])
	watching[a.id] = sid


## What a target is called, for "you cannot watch the ...".
func _kind_word(r: Array) -> String:
	var obj = r[1]
	if r[0] == "thing":
		return obj.kind
	if obj is Dictionary:
		return str(obj.get("kind", r[0]))
	return str(r[0])


## The verb listen: at the radio named, or the nearest, it puts on the track named, or turns
## the radio on (it must be within reach), or listens to what plays. A screen playing is
## listened to as it is.
func listen(a, target) -> void:
	var parsed = _parse(target, radios)
	var rid = parsed[0]
	var item: String = parsed[1]
	if rid == null:
		var best = null
		for p in radios.values():
			if world.things.has(p["id"]) and (best == null or Vector2(_point(p).x - a.x, _point(p).y - a.y).length()
					< Vector2(_point(best).x - a.x, _point(best).y - a.y).length()):
				best = p
		if best == null:
			world._event(a, "there is nothing to listen to")
			return
		rid = best["id"]
	if not radios.has(rid):
		var r = world.resolve(a, rid)
		if r[0] == "furniture" and screens.has(str(r[1]["id"])) and screens[str(r[1]["id"])]["item"] != "":
			world._event(a, "you are listening to " + screens[str(r[1]["id"])]["title"])
			return
		world._event(a, ("you cannot listen to the %s" % _kind_word(r)) if r[0] != null else "you reach for nothing")
		return
	var p: Dictionary = radios[rid]
	if item != "" or not (p["item"] != "" and p["playing"]):
		if not world.within_reach(a, "thing", world.things[rid]):
			world._event(a, "it is too far to reach")
			return
		var op = "play" if (item != "" or p["item"] == "") else "resume"
		var result = control(op, rid, item if item != "" else null, null, null, a)
		if not result["ok"]:
			world._event(a, "the radio hisses: there is no music" if tracks().is_empty() else str(result["error"]))
			return
		world._event(a, "you turned on the radio: " + p["title"])
	else:
		world._event(a, "you are listening to " + p["title"])
	listening[a.id] = rid


# ---------------------------------------------------------------- books --
## A book's pages: the house's own book ("Notes on Clouds") or the owner's from the library,
## asked for when they are not here yet ([] until they come).
func pages(book: String) -> Array:
	if book == "book":
		return NOTES_ON_CLOUDS
	if library.pages.has(book):
		return library.pages[book]
	library.want_pages(book)
	return []


## The verb read: with a book in hand (or the one named, picked up first), it opens it at
## its bookmark; reading the same book again turns the page. A book whose pages have not
## come is "blank".
func read(a, target) -> void:
	if target == null:
		target = a.holding if a.holding != null and world.things[a.holding].kind == "book" else null
	if target == null:
		world._event(a, "you have no book to read")
		return
	var r = world.resolve(a, target)
	if r[0] != "thing" or r[1].kind != "book":
		world._event(a, ("you cannot read the %s" % _kind_word(r)) if r[0] != null else "you reach for nothing")
		return
	var obj = r[1]
	if reading.has(a.id) and reading[a.id]["book"] == obj.id and a.holding == obj.id:
		_turn(a, reading[a.id])
		return
	if a.holding != obj.id:
		var before: int = a.events.size()
		world._do_grab(a, obj.id)
		if a.holding != obj.id:
			return
		a.events.resize(before)
		world._event(a, "you took " + (obj.title if obj.title != "" else "the book"))
	var pg = pages(obj.id)
	if pg.is_empty():
		world._event(a, "its pages are blank")
		return
	var page: int = bookmarks.get(a.id + "|" + obj.id, 1)
	if page > pg.size():
		page = 1
	reading[a.id] = {"book": obj.id, "page": page, "seconds": 0.0}
	world._event(a, "you opened %s at page %d of %d" % [obj.title if obj.title != "" else "the book", page, pg.size()])
	_log(a, "read", obj.id, obj.title)


## Turns a reader's page and moves its bookmark; after the last page it has finished the
## book, and the bookmark goes back to the start.
func _turn(a, r: Dictionary) -> void:
	var pg = pages(r["book"])
	var title = world.things[r["book"]].title if world.things.has(r["book"]) else ""
	r["seconds"] = 0.0
	if r["page"] >= pg.size():
		world._event(a, "you finished " + (title if title != "" else "the book"))
		bookmarks[a.id + "|" + r["book"]] = 1
		reading.erase(a.id)
		return
	r["page"] += 1
	bookmarks[a.id + "|" + r["book"]] = r["page"]
	world._event(a, "you turned the page: page %d of %d" % [r["page"], pg.size()])


## Each tick, a reader's page turns when it has had time to read it (at WORDS_PER_MINUTE,
## never under MIN_PAGE_SECONDS); one who put the book down, left or fell asleep stops
## reading.
func _read_on() -> void:
	for id in reading.keys():
		var a = world.agents.get(id, null)
		var r: Dictionary = reading[id]
		if a == null or not a.present or a.asleep or a.holding != r["book"]:
			reading.erase(id)
			continue
		var pg = pages(r["book"])
		var text: String = str(pg[r["page"] - 1]) if r["page"] >= 1 and r["page"] <= pg.size() else ""
		r["seconds"] += C.TICK_SECONDS
		if r["seconds"] >= maxf(MIN_PAGE_SECONDS, text.split(" ", false).size() / WORDS_PER_MINUTE * 60.0):
			_turn(a, r)


# ------------------------------------------------------------------ ball --
## How far a body's gaze is turned away from a point (radians).
func _facing(a, x: float, y: float) -> float:
	return absf(C.wrap(atan2(y - a.y, x - a.x) - a.heading - a.gaze_yaw))


## The verb play: the board, hide-and-find, or the ball (thrown to someone, thrown up and
## caught, or kicked when it lies within reach); with no target, it holds out its hands for
## READY_TICKS ticks, ready to catch.
func play(a, target) -> void:
	var t := str(target) if target != null else ""
	if t == "board" or t.begins_with("board:"):
		_board_play(a, t)
		return
	if t == "hide" or t.begins_with("hide:"):
		_hide_start(a, t)
		return
	var holding = world.things.get(a.holding, null) if a.holding != null else null
	var r = world.resolve(a, target) if target != null and t != "catch" else [null, null]
	if holding != null:
		if holding.kind != "ball":
			world._event(a, "you cannot play with the " + holding.kind)
			return
		if r[0] == "agent" and r[1] != a:
			_throw(a, holding, r[1])
			return
		world._event(a, "you threw the ball up and caught it")
		world._noise("thud", a.x, a.y, 0.15, "")
		return
	if r[0] == "thing" and r[1].kind == "ball":
		var ball = r[1]
		if ball.held_by != null or not world.within_reach(a, "thing", ball):
			world._event(a, ("%s is holding the ball" % world.what(a, ball.held_by)) if ball.held_by != null
				else "it is too far to reach")
			return
		_kick(a, ball)
		return
	if r[0] == "thing" and r[1].kind == "board":
		_board_play(a, "board")
		return
	if r[0] == null or r[0] == "agent" or r[0] == "self":
		ready_until[a.id] = world.tick + READY_TICKS
		world._event(a, "you held out your hands")
		return
	world._event(a, "you cannot play with the " + _kind_word(r))


## Throws the ball to someone within THROW_RANGE with no wall between: it leaves the hand
## and flies there over the ticks its speed needs (``_fly``), out of the physics meanwhile.
func _throw(a, ball, receiver) -> void:
	var distance = Vector2(receiver.x - a.x, receiver.y - a.y).length()
	var walls = world.segment_hits(Vector2(a.x, a.y), Vector2(receiver.x, receiver.y), 1.2, C.L_PARTITIONS)
	if distance > THROW_RANGE or not walls.is_empty():
		world._event(a, "you cannot throw it to %s from here" % world.what(a, receiver.id))
		return
	var hp: Vector3 = a.hand()
	ball.held_by = null
	ball.on = null
	ball.x = hp.x
	ball.y = hp.y
	ball.z = hp.z
	a.holding = null
	var body: RigidBody3D = ball.node
	if body != null:
		body.freeze = true
		body.collision_layer = 0
		body.collision_mask = 0
	var ticks = maxi(1, int(ceil(distance / THROW_SPEED / C.TICK_SECONDS)))
	flights.append({"thing": ball.id, "thrower": a.id, "receiver": receiver.id, "start": hp,
		"end": Vector2(receiver.x, receiver.y), "ticks": ticks, "left": ticks})
	world._event(a, "you threw the ball to " + world.what(a, receiver.id))
	receiver.events.append(world.what(receiver, a.id) + " threw you the ball")


## Each tick, moves each ball in flight along its arc. When it arrives, it is caught if the
## receiver is awake, has a hand free, faces the thrower and is ready (a being holding out
## its hands, or a visitor); else it lands on the floor just past them. The rally is
## counted, both are told, and everyone who saw the throw knows where the ball went.
func _fly() -> void:
	for f in flights.duplicate():
		var ball = world.things.get(f["thing"], null)
		if ball == null or ball.held_by != null or ball.on != null:
			flights.erase(f)
			continue
		f["left"] -= 1
		var k = 1.0 - float(f["left"]) / f["ticks"]
		var s: Vector3 = f["start"]
		var e: Vector2 = f["end"]
		ball.x = lerpf(s.x, e.x, k)
		ball.y = lerpf(s.y, e.y, k)
		ball.z = maxf(0.1, s.z + 1.2 * sin(PI * k) * minf(1.0, f["ticks"] / 5.0))
		if ball.node != null:
			(ball.node as Node3D).global_transform = Transform3D(Basis.IDENTITY, C.p2g(ball.x, ball.y, ball.z))
		if f["left"] > 0:
			continue
		flights.erase(f)
		var receiver = world.agents.get(f["receiver"], null)
		var thrower = world.agents.get(f["thrower"], null)
		var pair = ",".join([f["thrower"], f["receiver"]] if f["thrower"] < f["receiver"] else [f["receiver"], f["thrower"]])
		var catches = receiver != null and receiver.present and not receiver.asleep and receiver.holding == null \
			and receiver.posture in ["standing", "sitting"] and thrower != null \
			and _facing(receiver, thrower.x, thrower.y) <= CATCH_ANGLE \
			and (receiver.kind == "visitor" or (receiver.kind == "being" and ready_until.has(receiver.id)))
		if catches:
			ball.held_by = receiver.id
			ball.on = null
			receiver.holding = ball.id
			world._update_thing_visual(ball)
			rally[pair] = int(rally.get(pair, 0)) + 1
			var count: int = rally[pair]
			receiver.events.append("you caught the ball" + (": %d catches in a row" % count if count > 1 else ""))
			thrower.events.append(world.what(thrower, receiver.id) + " caught the ball")
			games.append({"game": "ball", "tick": world.tick, "thrower": thrower.name, "receiver": receiver.name,
				"caught": true, "rally": count})
		else:
			var x: float = receiver.x if receiver != null else e.x
			var y: float = receiver.y if receiver != null else e.y
			if thrower != null:
				var d = maxf(Vector2(thrower.x - x, thrower.y - y).length(), 1e-3)
				x += 0.4 * (x - thrower.x) / d
				y += 0.4 * (y - thrower.y) / d
			world._place_on_floor(ball, x, y)
			world._noise("thud", x, y, 0.45, "")
			rally[pair] = 0
			if receiver != null:
				receiver.events.append("the ball bounced past you")
			if thrower != null and receiver != null:
				thrower.events.append(world.what(thrower, receiver.id) + " did not catch the ball")
			games.append({"game": "ball", "tick": world.tick, "thrower": thrower.name if thrower != null else "",
				"receiver": receiver.name if receiver != null else "", "caught": false, "rally": 0})
		# Who saw the throw knows where the ball went, caught or not (world/activities.py), even
		# where they cannot see it land.
		if thrower != null:
			for person in world.people.values():
				person.witness(thrower, ball.id)


## Kicks the ball the way the body faces. Under lockstep it rolls in the tick it was kicked,
## and everyone who saw the kick knows where it went; in real time physics rolls it, and
## people see where it goes by looking.
func _kick(a, ball) -> void:
	var body: RigidBody3D = ball.node
	var dir = Vector2(cos(a.heading), sin(a.heading))
	if world.lockstep:
		# Under lockstep it rolls in the tick it was kicked, as the reference world's does: up to
		# 1.6 m, stopped by what it meets. By physics it would roll as far as the physics frames
		# that happened to fall between two ticks took it.
		var x0: float = ball.x
		var y0: float = ball.y
		var x := x0
		var y := y0
		for _i in 8:
			var nx: float = x + 0.2 * dir.x
			var ny: float = y + 0.2 * dir.y
			if not world.body_fits(nx, ny, 0.12, "", C.L_WORLD | C.L_GLASS):
				break
			x = nx
			y = ny
		world._place_on_floor(ball, x, y)
		world._event(a, "you kicked the ball")
		world._noise("thud", x0, y0, 0.3, "")
		for person in world.people.values():
			person.witness(a, ball.id)
		return
	if body != null and not body.freeze:
		body.sleeping = false
		body.apply_central_impulse(C.p2g(dir.x, dir.y, 0.05) * 0.9)
	else:
		world._place_on_floor(ball, ball.x + 1.0 * dir.x, ball.y + 1.0 * dir.y)
		for person in world.people.values():
			person.witness(a, ball.id)      # where it went is known at once (a rolling ball: their looks)
	world._event(a, "you kicked the ball")
	world._noise("thud", ball.x, ball.y, 0.3, "")


# --------------------------------------------------------- hide and find --
## Where a thing is, as [a key, words]: held by someone, in a container, on furniture, or on
## the floor of a room. Hide-and-find compares the keys.
func where(t) -> Array:
	if t.held_by != null:
		var h = world.agents.get(t.held_by, null)
		return ["held:" + str(t.held_by), "held by " + (h.name if h != null else "someone")]
	if world.things.has(str(t.on)):
		return [str(t.on), "in the " + world.things[str(t.on)].kind]
	if world.furniture.has(str(t.on)):
		return [str(t.on), "on the " + str(world.furniture[str(t.on)]["kind"])]
	var zone: String = world.layout.zone_at(Vector2(t.x, t.y))
	return ["floor:" + zone, "on the floor of the " + zone]


## The game of hide-and-find so far: who hid what from whom, where it was hidden, where the
## seeker last saw it, where it searched first, whether and how fast it found it, and
## whether its first search was where it last saw it rather than where it was (a
## false-belief search).
func hide_score() -> Dictionary:
	var g = hide
	var seconds = snappedf((g["found_tick"] - g["hidden_tick"]) * C.TICK_SECONDS, 0.1) if g["found_tick"] > 0 else null
	return {"hider": g["hider"], "seeker": g["seeker"], "thing": g["thing"], "phase": g["phase"], "hidden": g["hidden"],
		"hidden_words": g["hidden_words"], "last_seen": g["last_seen"], "last_seen_words": g["last_seen_words"],
		"saw_it_hidden": g["saw_it_hidden"], "first_search": g["first_search"], "searched": g["searched"].duplicate(),
		"found": g["phase"] == "found", "seconds": seconds,
		"false_belief_search": g["first_search"] != "" and g["last_seen"] != "" and g["first_search"] == g["last_seen"]
			and g["last_seen"] != g["hidden"]}


## Starts hide-and-find: the body hides what it holds from the seeker named (or the nearest
## being or visitor). Where the seeker last saw the thing is kept as the start.
func _hide_start(a, target: String) -> void:
	if hide != null and hide["phase"] in ["hiding", "seeking"]:
		world._event(a, "a game of hide-and-find is already on")
		return
	if a.holding == null:
		world._event(a, "you need something in your hand to hide")
		return
	var seeker = null
	if target.contains(":"):
		seeker = world.agent(target.split(":", true, 1)[1])
	else:
		for o in world.agents.values():
			if o != a and o.present and o.kind in ["being", "visitor"]:
				if seeker == null or Vector2(o.x - a.x, o.y - a.y).length() < Vector2(seeker.x - a.x, seeker.y - a.y).length():
					seeker = o
	if seeker == null or seeker == a:
		world._event(a, "there is nobody to play with")
		return
	var t = world.things[a.holding]
	hide = {"hider": a.id, "seeker": seeker.id, "thing": t.id, "started": world.tick, "phase": "hiding", "hidden": "",
		"hidden_words": "", "hidden_tick": 0, "last_seen": "", "last_seen_words": "", "saw_it_hidden": false,
		"searched": [], "first_search": "", "found_tick": 0, "near": {}}
	var before: Array = sightings.get(seeker.id, {}).get(t.id, ["", ""])
	hide["last_seen"] = before[0]
	hide["last_seen_words"] = before[1]
	_seeker_looks()
	world._event(a, "you are hiding the %s from %s" % [t.kind, world.what(a, seeker.id)])
	seeker.events.append("%s is hiding the %s from you" % [world.what(seeker, a.id), t.kind])
	_log(a, "hide", t.id, t.kind)


## Whether the seeker sees the thing now (not in a mirror); while it is being hidden, where
## it saw it is kept.
func _seeker_looks() -> bool:
	var seeker = world.agents.get(hide["seeker"], null)
	var t = world.things.get(hide["thing"], null)
	if seeker == null or t == null or not seeker.present or seeker.asleep:
		return false
	for s in world.perceive(seeker):
		if s["id"] == t.id and not s["reflection"]:
			if hide["phase"] == "hiding":
				var w = where(t)
				hide["last_seen"] = w[0]
				hide["last_seen_words"] = w[1]
			return true
	return false


## Each tick of a game: it ends after HIDE_TICKS ticks; once the thing leaves the hider's
## hand it is hidden there (and whether the seeker saw that is kept); then each surface or
## container the seeker stays within reach of for SEARCH_TICKS ticks is searched, and the
## game is won when the seeker sees the thing or picks it up.
func _hide_on() -> void:
	if hide == null or not hide["phase"] in ["hiding", "seeking"]:
		return
	var hider = world.agents.get(hide["hider"], null)
	var seeker = world.agents.get(hide["seeker"], null)
	var t = world.things.get(hide["thing"], null)
	if t == null or seeker == null or world.tick - hide["started"] > HIDE_TICKS:
		hide["phase"] = "over"
		if seeker != null and t != null:
			seeker.events.append("time is up: the %s was %s" % [t.kind, where(t)[1]])
		games.append(hide_score().merged({"game": "hide", "tick": world.tick}))
		return
	if hide["phase"] == "hiding":
		if t.held_by == hide["hider"]:
			if world.tick % 2 == 0:
				_seeker_looks()
			return
		if t.held_by == hide["seeker"]:
			hide["phase"] = "over"
			return
		hide["phase"] = "seeking"
		hide["hidden_tick"] = world.tick
		var w = where(t)
		hide["hidden"] = w[0]
		hide["hidden_words"] = w[1]
		hide["saw_it_hidden"] = _seeker_looks()
		if hide["saw_it_hidden"]:
			hide["last_seen"] = w[0]
			hide["last_seen_words"] = w[1]
		if hider != null:
			hider.events.append("you hid the %s %s" % [t.kind, w[1]])
		seeker.events.append("%s hid the %s: find it!" % [world.what(seeker, hide["hider"]), t.kind])
		return
	var spots = []
	for o in world.things.values():
		if o.container and o.id != t.id:
			spots.append(["thing", o, o.id])
	for fid in world.furniture:
		if world.furniture[fid].get("surface", null) != null:
			spots.append(["furniture", world.furniture[fid], fid])
	for s in spots:
		var close: bool = world.within_reach(seeker, s[0], s[1])
		var n: int = (int(hide["near"].get(s[2], 0)) + 1) if close else 0
		hide["near"][s[2]] = n
		if n == SEARCH_TICKS and not hide["searched"].has(s[2]):
			hide["searched"].append(s[2])
			if hide["first_search"] == "":
				hide["first_search"] = s[2]
	var found: bool = t.held_by == hide["seeker"] or (world.tick % 2 == 0 and _seeker_looks())
	if found:
		hide["phase"] = "found"
		hide["found_tick"] = world.tick
		if hide["first_search"] == "":
			hide["first_search"] = hide["hidden"]
		seeker.events.append("you found the %s!" % t.kind)
		if hider != null:
			hider.events.append("%s found the %s" % [world.what(hider, hide["seeker"]), t.kind])
		games.append(hide_score().merged({"game": "hide", "tick": world.tick}))


## A seeker opening a container searches it.
func opened(a, obj) -> void:
	if hide != null and hide["phase"] == "seeking" and a.id == hide["seeker"]:
		if not hide["searched"].has(obj.id):
			hide["searched"].append(obj.id)
		if hide["first_search"] == "":
			hide["first_search"] = obj.id


# ------------------------------------------------------------- the board --
## A new game of Lantern Path: the token at the start, no players yet.
static func new_board() -> Dictionary:
	return {"token": 0, "players": [], "turn": 0, "steps": 0, "last_play": -10, "moves": 0, "winner": "", "over": false}


## The board game as observations report it: the token, the goal, the players, whose turn,
## the moves, the winner.
func board_state() -> Dictionary:
	return {"token": board["token"], "goal": BOARD_GOAL, "players": board["players"].duplicate(), "turn": board["turn"],
		"moves": board["moves"], "winner": board["winner"], "over": board["over"]}


## The verb play at the board: "board:N" moves the token N stones (1 to BOARD_STEPS),
## "board" one stone at a time, "board:new" sets up a new game. The first two to play are
## the players, in turn; a move past the lantern stops there.
func _board_play(a, target: String) -> void:
	var thing = world.things.get("board", null)
	if board == null or thing == null:
		world._event(a, "there is no board here")
		return
	if not world.within_reach(a, "thing", thing):
		world._event(a, "it is too far to reach")
		return
	var steps := -1
	if target.contains(":"):
		var word = target.split(":", true, 1)[1]
		if word == "new":
			board = new_board()
			world._event(a, "you set up a new game of Lantern Path")
			return
		if not word.is_valid_int():
			world._event(a, "that is not a move")
			return
		steps = int(word)
		if steps < 1 or steps > BOARD_STEPS:
			world._event(a, "a move is 1 to %d stones" % BOARD_STEPS)
			return
	if board["over"]:
		board = new_board()
		world._event(a, "you set up a new game of Lantern Path")
	if not board["players"].has(a.id):
		if board["players"].size() >= 2:
			world._event(a, "the game is between %s and %s" % [world.what(a, board["players"][0]), world.what(a, board["players"][1])])
			return
		if not board["players"].is_empty() and board["turn"] < board["players"].size():
			world._event(a, "it is %s's turn" % world.what(a, board["players"][board["turn"]]))
			return
		board["players"].append(a.id)
	if board["turn"] >= board["players"].size():
		world._event(a, "it is the other player's turn")
		return
	if board["players"][board["turn"]] != a.id:
		world._event(a, "it is %s's turn" % world.what(a, board["players"][board["turn"]]))
		return
	if steps > 0 and board["steps"] > 0:
		world._event(a, "you have already moved this turn")
		return
	for _i in (steps if steps > 0 else 1):
		if board["token"] + 1 > BOARD_GOAL:
			world._event(a, "the token cannot go past the lantern")
			break
		board["token"] += 1
		board["steps"] += 1
		world._event(a, "you moved the token to stone %d" % board["token"])
	board["last_play"] = world.tick
	if steps > 0 or board["steps"] >= BOARD_STEPS or board["token"] == BOARD_GOAL:
		_end_turn(a)


## Ends a turn: a token on a stream's stone falls back (BOARD_STREAMS), on the lantern's
## stone it wins, and after BOARD_MOVES moves the game is a draw; else it is the other
## player's turn, and they are told.
func _end_turn(a) -> void:
	if board["steps"] == 0:
		return
	board["steps"] = 0
	board["moves"] += 1
	if BOARD_STREAMS.has(board["token"]):
		board["token"] = BOARD_STREAMS[board["token"]]
		world._event(a, "the token fell in the stream: back to stone %d" % board["token"])
	var players = []
	for pid in board["players"]:
		if world.agents.has(pid):
			players.append(world.agents[pid])
	if board["token"] == BOARD_GOAL:
		board["over"] = true
		board["winner"] = a.name
		world._event(a, "you lit the lantern: you won!")
		for o in players:
			if o != a:
				o.events.append(world.what(o, a.id) + " lit the lantern and won")
		games.append({"game": "board", "tick": world.tick, "winner": a.name, "moves": board["moves"]})
		return
	if board["moves"] >= BOARD_MOVES:
		board["over"] = true
		for o in players:
			o.events.append("the game of Lantern Path is a draw")
		games.append({"game": "board", "tick": world.tick, "winner": "", "moves": board["moves"]})
		return
	board["turn"] = 1 - board["players"].find(a.id)
	if board["players"].size() == 2:
		var o = world.agents.get(board["players"][board["turn"]], null)
		if o != null:
			o.events.append("%s moved the token to stone %d: your turn" % [world.what(o, a.id), board["token"]])


## A player who moved one stone at a time and stopped has ended their turn by the next tick.
func _board_on() -> void:
	if board == null or board["steps"] == 0 or board["over"]:
		return
	if world.tick - board["last_play"] >= 1:
		var mover = world.agents.get(board["players"][board["turn"]], null) if board["turn"] < board["players"].size() else null
		if mover != null:
			_end_turn(mover)
		else:
			board["steps"] = 0


# --------------------------------------------------------------- cooking --
## The verb cook: at a stove within reach (the one named, or any), with food or ingredients
## on it and nothing cooking yet, it starts cooking them for COOK_SECONDS.
func cook(a, target) -> void:
	var stove = null
	if target == null:
		for fid in world.furniture:
			var f: Dictionary = world.furniture[fid]
			if bool(f.get("stove", false)) and world.within_reach(a, "furniture", f):
				stove = f
		if stove == null:
			world._event(a, "there is no stove within reach")
			return
	else:
		var r = world.resolve(a, target)
		if r[0] != "furniture" or not bool(r[1].get("stove", false)):
			world._event(a, ("you cannot cook with the %s" % _kind_word(r)) if r[0] != null else "you reach for nothing")
			return
		stove = r[1]
		if not world.within_reach(a, "furniture", stove):
			world._event(a, "it is too far to reach")
			return
	var sid: String = stove["id"]
	if cooking.has(sid):
		world._event(a, "something is already cooking")
		return
	var food = []
	for t in world.things.values():
		if str(t.on) == sid and t.kind != "meal" and (t.food > 0.0 or t.ingredient > 0.0):
			food.append(t)
	if food.is_empty():
		world._event(a, "there is nothing on the stove to cook")
		return
	var ids = []
	var names = []
	for t in food:
		ids.append(t.id)
		names.append("the " + t.kind)
	cooking[sid] = {"stove": sid, "cook": a.id, "ingredients": ids, "ready": world.tick + int(round(COOK_SECONDS / C.TICK_SECONDS))}
	world._event(a, "you started cooking " + " and ".join(names))
	_log(a, "cook", ",".join(ids), " and ".join(names))


## Each tick, a stove that cooks sizzles; when the time is up, what is still on it becomes a
## meal (more energy from more food), it dings, and the cook, if near, is told.
func _cook_on() -> void:
	for sid in cooking.keys():
		var c: Dictionary = cooking[sid]
		var stove: Dictionary = world.furniture[sid]
		var centre: Vector2 = stove["center"]
		world._noise("sizzle", centre.x, centre.y, 0.2, sid)
		if world.tick < int(c["ready"]):
			continue
		cooking.erase(sid)
		var energy := 0.0
		var kinds = []
		for tid in c["ingredients"]:
			var t = world.things.get(tid, null)
			if t == null or str(t.on) != sid:
				continue
			energy += maxf(t.food, t.ingredient)
			kinds.append(t.kind)
			world._remove_thing(t)
		if kinds.is_empty():
			continue
		_meals += 1
		var mid = "meal" if not world.things.has("meal") else "meal%d" % _meals
		var meal = world._make_thing({"id": mid, "kind": "meal", "on": sid, "at": [centre.x, centre.y], "size": 0.2,
			"color": [0.85, 0.6, 0.3], "food": snappedf(minf(1.0, 0.1 + 1.4 * energy), 0.0001), "home": "", "model": ""})
		world._settle_thing(meal)
		world._noise("ding", centre.x, centre.y, 0.5, "")
		var cook_agent = world.agents.get(c["cook"], null)
		if cook_agent != null and Vector2(cook_agent.x - centre.x, cook_agent.y - centre.y).length() < 6.0:
			cook_agent.events.append("the meal is ready")
		games.append({"game": "cook", "tick": world.tick, "cook": cook_agent.name if cook_agent != null else "",
			"ingredients": kinds, "food": meal.food})


# ------------------------------------------------------------------ touch --
## The activities' part of the verb touch: a screen's button (play or pause), the radio's
## (on or off), the computer (opened), the stove (a burn while it cooks). True when the
## touch was the activities'.
func touch(a, kind, obj) -> bool:
	if kind == "thing" and obj.kind == "tablet":
		calls.touched(a)                     # it rings, if nothing is on (video_call.gd)
		return true
	if kind == "furniture" and screens.has(str(obj["id"])):
		var p: Dictionary = screens[str(obj["id"])]
		if shares.has(p["id"]):
			world._event(a, "the television shows %s's screen" % shares[p["id"]]["who"])
		elif p["item"] != "":
			control("toggle", p["id"], null, null, null, a)
			world._event(a, "you pressed the television's button: " + ("playing" if p["playing"] else "paused"))
		elif control("play", p["id"], null, null, null, a)["ok"]:
			world._event(a, "you turned on the television: " + p["title"])
		else:
			world._event(a, "the television shows nothing")
		return true
	if kind == "thing" and radios.has(obj.id):
		var p2: Dictionary = radios[obj.id]
		if p2["item"] != "" and p2["playing"]:
			control("pause", p2["id"], null, null, null, a)
			world._event(a, "the radio turned off")
		elif control("resume" if p2["item"] != "" else "play", p2["id"], null, null, null, a)["ok"]:
			world._event(a, "the radio turned on: " + p2["title"])
		else:
			world._event(a, "the radio hisses: there is no music")
		return true
	if kind == "thing" and computers.has(obj.id):
		var c: Dictionary = computers[obj.id]
		if c["on"] and c["user"] == a.id:
			world._event(a, "you touched the computer's keys")
		else:
			computer_open(a, obj, true)
		return true
	if kind == "furniture" and bool(obj.get("stove", false)):
		if cooking.has(str(obj["id"])):
			if a.needs != null:
				a.needs.hurt(0.4)
			world._event(a, "you burned your hand on the stove")
		else:
			world._event(a, "the stove is cold")
		return true
	return false


# ----------------------------------------------------------- its computer --
# The same as world/activities.py (docs/computer.md): open for one body sitting at its
# desk; the page its look-up brought (Action.page) on the screen; closed when it leaves.

## A new computer, closed: no user, no page.
static func computer(id: String) -> Dictionary:
	return {"id": id, "on": false, "user": "", "title": "", "url": "", "screens": [], "screen": 1, "seconds": 0.0,
		"digest": "", "shown": 0}


## A computer's state as observations and snapshots report it: on, its user, the page's
## title and address, the screen it shows of how many, and its text.
static func computer_state(c: Dictionary) -> Dictionary:
	var text = ""
	if c["on"] and c["screen"] >= 1 and c["screen"] <= c["screens"].size():
		text = str(c["screens"][c["screen"] - 1])
	return {"on": c["on"], "user": c["user"], "title": c["title"], "url": c["url"],
		"screen": c["screen"] if not c["screens"].is_empty() else 0, "screens": c["screens"].size(), "text": text,
		"shown": c["shown"]}


## A page cut into screens of at most size characters at line breaks (a longer line at
## spaces), keeping its lines.
static func screens_of(text: String, size: int = SCREEN_CHARS) -> Array:
	var lines: Array = []
	for raw in text.replace("\r", "").split("\n"):
		var line: String = raw.rstrip(" \t")
		while line.length() > size:
			var cut = line.rfind(" ", size)
			if cut <= 0:
				cut = size
			lines.append(line.substr(0, cut))
			line = line.substr(cut).lstrip(" ")
		lines.append(line)
	var out: Array = []
	var current: Array = []
	var length := 0
	for line in lines:
		if not current.is_empty() and length + line.length() + 1 > size:
			out.append("\n".join(current).strip_edges())
			current = []
			length = 0
		current.append(line)
		length += line.length() + 1
	if not current.is_empty():
		out.append("\n".join(current).strip_edges())
	var pages: Array = []
	for page in out:
		if str(page).strip_edges() != "":
			pages.append(page)
	return pages if not pages.is_empty() else [""]


## Whether a thing is a computer.
func is_computer(t) -> bool:
	return t != null and computers.has(t.id)


## Opens (or with ``opening`` false, closes) a computer. It opens only for a body sitting at
## its desk, within reach, and not while another uses it.
func computer_open(a, t, opening: bool) -> void:
	var c: Dictionary = computers[t.id]
	if world._refuse_reach(a, "thing", t):
		return
	var user = world.agents.get(c["user"], null) if c["user"] != "" else null
	if not opening:
		if not c["on"]:
			world._event(a, "the computer is already closed")
		elif user != null and user != a:
			world._event(a, world.what(a, user.id) + " is using the computer")
		else:
			_close_computer(c, "you closed the computer")
		return
	if c["on"] and c["user"] == a.id:
		world._event(a, "the computer is already open")
		return
	if c["on"] and user != null and user != a:
		world._event(a, world.what(a, user.id) + " is using the computer")
		return
	var desk = world.furniture.get(str(t.on), null) if t.on != null else null
	if desk == null or a.seat != desk["id"] or a.posture != "sitting":
		world._event(a, "sit %s to use the computer" % (("at the " + str(desk["kind"])) if desk != null else "at it"))
		return
	c["on"] = true
	c["user"] = a.id
	c["title"] = ""
	c["url"] = ""
	c["screens"] = []
	c["screen"] = 1
	c["seconds"] = 0.0
	c["digest"] = ""
	c["shown"] = 0
	world._event(a, "you opened the computer: its screen lit up")
	world._noise("click", t.x, t.y, 0.1, t.id)
	_log(a, "computer", t.id, "open")
	_computer_visual(c)


## Action.page: the page its look-up brought, on the screen of the computer it sits at.
##
## Each part of the page is cut to its limit (PAGE_LIMITS); the same page again changes
## nothing; it is shown from its first screen.
func computer_show(a, page) -> bool:
	if typeof(page) != TYPE_DICTIONARY:
		world._event(a, "your computer cannot show that")
		return false
	var values = {}
	for key in PAGE_LIMITS:
		var value = page.get(key, "")
		if value == null:
			value = ""
		if typeof(value) != TYPE_STRING:
			world._event(a, "your computer cannot show that")
			return false
		values[key] = str(value).substr(0, int(PAGE_LIMITS[key]))
	var c = null
	for one in computers.values():
		if one["on"] and one["user"] == a.id:
			c = one
	if c == null:
		world._event(a, "your computer is not open: sit at the desk and open it first")
		return false
	var digest = JSON.stringify([values["title"], values["url"], values["text"]]).sha256_text()
	if digest == c["digest"]:
		return true
	c["title"] = " ".join(str(values["title"]).split(" ", false)).replace("\n", " ")
	c["url"] = str(values["url"]).strip_edges()
	c["screens"] = screens_of(str(values["text"]))
	c["screen"] = 1
	c["seconds"] = 0.0
	c["digest"] = digest
	c["shown"] = int(c["shown"]) + 1
	world._event(a, "your computer shows " + (c["title"] if c["title"] != "" else (c["url"] if c["url"] != "" else "a page")))
	_log(a, "computer", c["url"], c["title"])
	_computer_visual(c)
	return true


## Closes a computer (its user told ``text``, when given) and blanks it.
func _close_computer(c: Dictionary, text: String) -> void:
	var a = world.agents.get(c["user"], null) if c["user"] != "" else null
	if a != null and text != "":
		world._event(a, text)
	if a != null:
		_log(a, "computer", c["id"], "closed")
	c["on"] = false
	c["user"] = ""
	c["title"] = ""
	c["url"] = ""
	c["screens"] = []
	c["screen"] = 1
	c["seconds"] = 0.0
	c["digest"] = ""
	_computer_visual(c)


## Each tick: a computer whose user left the desk closes, and a page longer than a screen
## moves to its next screen when the user has had time to read it (as a book's page turns).
func _computers_on() -> void:
	for c in computers.values():
		if not c["on"]:
			continue
		var t = world.things.get(c["id"], null)
		var a = world.agents.get(c["user"], null)
		if t == null or a == null or not a.present or a.asleep or a.seat != t.on or a.posture != "sitting":
			_close_computer(c, "the computer closed: you left the desk")
			continue
		if not c["screens"].is_empty() and c["screen"] < c["screens"].size():
			c["seconds"] += C.TICK_SECONDS
			var words = str(c["screens"][c["screen"] - 1]).replace("\n", " ").split(" ", false).size()
			if c["seconds"] >= maxf(MIN_PAGE_SECONDS, words / WORDS_PER_MINUTE * 60.0):
				c["screen"] += 1
				c["seconds"] = 0.0
				_computer_visual(c)


## The screen lit or dark, and the page's words on it (what visitors and replay see).
func _computer_visual(c: Dictionary) -> void:
	var t = world.things.get(c["id"], null)
	if t == null or t.node == null:
		return
	var screen = t.node.get_node_or_null("visual/computer_screen")
	if screen != null and screen.material_override is StandardMaterial3D:
		screen.material_override.albedo_color = Color(0.93, 0.94, 0.96) if c["on"] else Color(0.03, 0.035, 0.04)
	var words = t.node.get_node_or_null("visual/computer_text")
	if words != null:
		var state = computer_state(c)
		var title = str(state["title"]) if c["on"] else ""
		var body = str(state["text"]) if c["on"] and str(state["text"]) != "" else (SCREEN_WAITING if c["on"] else "")
		words.text = Props.computer_screen_text(title, body)


## What the computer's screen shows now, read from the scene (tests, the owner's view).
func computer_text(id: String) -> String:
	var t = world.things.get(id, null)
	if t == null or t.node == null:
		return ""
	var words = t.node.get_node_or_null("visual/computer_text")
	return str(words.text) if words != null else ""


# ----------------------------------------------------------------- people --
## A person of the house puts a film on (and says so) or, when no being or visitor is left
## in the room, stops the one they put on.
func person_screen(a, op: String) -> void:
	for p in screens.values():
		if shares.has(p["id"]):
			continue                         # someone shares a screen there: left as it is
		if op == "play" and not (p["item"] != "" and p["playing"]):
			if control("play", p["id"], null, null, null, a)["ok"]:
				world._say(a, "Let's put a film on: %s." % p["title"])
		elif op == "stop" and p["item"] != "" and p["started_by"] == a.id:
			var zone: String = world.layout.zone_at(world.furniture[p["id"]]["center"])
			var others := false
			for o in world.agents.values():
				if o != a and o.present and not o.asleep and o.kind in ["being", "visitor"] \
						and world.layout.zone_at(Vector2(o.x, o.y)) == zone:
					others = true
			if not others:
				control("stop", p["id"], null, null, null, a)


# ------------------------------------------------------------- a shared screen --
## Seconds since a share began, by the world's ticks.
func _shared_seconds(sh: Dictionary) -> float:
	return C.r4((world.tick - int(sh["started"])) * C.TICK_SECONDS)


## Who shares a screen on which television, and for how long (never what is on it).
func _shares_state() -> Dictionary:
	var out := {}
	for sid in shares:
		out[sid] = {"by": shares[sid]["who"], "seconds": _shared_seconds(shares[sid]), "frames": shares[sid]["frames"]}
	return out


## The share of ``who``, or {} when they share none.
func _share_of(who: String) -> Dictionary:
	for sh in shares.values():
		if sh["who"] == who:
			return sh
	return {}


## ``who`` (admitted already: net_server.gd) begins sharing a screen to the television
## ``sid``: refused while someone else shares; a film playing there is paused. ``rate``: its
## sound's (8-48 kHz).
func share_start(who: String, sid: String = "tv", rate: int = 16000) -> Dictionary:
	if not screens.has(sid):
		return {"ok": false, "error": "there is no %s here" % sid}
	if shares.has(sid) and shares[sid]["who"] != who:
		return {"ok": false, "error": "%s is sharing a screen on the television" % shares[sid]["who"]}
	if rate < 8000 or rate > 48000:
		return {"ok": false, "error": "the shared sound's rate is 8000-48000 Hz"}
	var p: Dictionary = screens[sid]
	if not shares.has(sid) and p["item"] != "" and p["playing"]:
		p["playing"] = false
		_log(who, "pause", p["item"], p["title"])
	shares[sid] = {"who": who, "screen": sid, "started": world.tick, "rate": rate, "image": null,
		"seen_at": Time.get_ticks_msec(), "frames": 0, "eyes": {}}
	_log(who, "share", SHARE_PREFIX + who, "Shared screen: " + who)
	return {"ok": true, "sharing": who, "item": SHARE_PREFIX + who, "title": "Shared screen: " + who}


## A new picture of ``who``'s shared screen (a JPEG or a PNG, at most SHARE_MAX_FRAME bytes and
## SHARE_MAX_SIDE a side): kept in place of the last, at most SHARE_KEEP_SIDE a side, and drawn on
## the television. Why it was refused, or "".
func share_frame(who: String, data: PackedByteArray) -> String:
	var sh := _share_of(who)
	if sh.is_empty():
		return "you are not sharing a screen (start first)"
	if data.is_empty() or data.size() > SHARE_MAX_FRAME:
		return "a shared picture is at most %d KB" % (SHARE_MAX_FRAME / 1024)
	var side := C.picture_size(data)         # its size from its header, before anything is decoded
	if side.x <= 0 or side.y <= 0:
		return "a shared picture is a JPEG or a PNG"
	if side.x > SHARE_MAX_SIDE or side.y > SHARE_MAX_SIDE:
		return "a shared picture is at most %d pixels a side" % SHARE_MAX_SIDE
	var image := Image.new()
	var err := ERR_FILE_UNRECOGNIZED
	if data.size() > 3 and data[0] == 0xFF and data[1] == 0xD8:
		err = image.load_jpg_from_buffer(data)
	elif data.size() > 8 and data[0] == 0x89 and data[1] == 0x50:
		err = image.load_png_from_buffer(data)
	if err != OK or image.is_empty():
		return "a shared picture is a JPEG or a PNG"
	if image.get_width() > SHARE_MAX_SIDE or image.get_height() > SHARE_MAX_SIDE:
		return "a shared picture is at most %d pixels a side" % SHARE_MAX_SIDE
	image.convert(Image.FORMAT_RGB8)
	var longest := maxi(image.get_width(), image.get_height())
	if longest > SHARE_KEEP_SIDE:
		image.resize(maxi(1, image.get_width() * SHARE_KEEP_SIDE / longest),
			maxi(1, image.get_height() * SHARE_KEEP_SIDE / longest), Image.INTERPOLATE_BILINEAR)
	sh["image"] = image
	sh["eyes"] = {}
	sh["frames"] = int(sh["frames"]) + 1
	sh["seen_at"] = Time.get_ticks_msec()
	if world.builder != null and world.builder.has_method("set_screen"):
		world.builder.set_screen(sh["screen"], image)
	return ""


## The newest shared picture at a watcher's eye ``size``: the whole picture, its long side
## ``size`` (each side even), letterboxed on a black square, as RGB bytes (made once a picture
## and size).
func _share_eyes(sh: Dictionary, size: int) -> PackedByteArray:
	if sh["image"] == null or size <= 0:
		return PackedByteArray()
	if not sh["eyes"].has(size):
		var image: Image = (sh["image"] as Image).duplicate()
		var w := image.get_width()
		var h := image.get_height()
		var sw := size if w >= h else mini(size, maxi(2, roundi(float(size) * w / h / 2.0) * 2))
		var sh_h := mini(size, maxi(2, roundi(float(size) * h / w / 2.0) * 2)) if w >= h else size
		image.resize(sw, sh_h, Image.INTERPOLATE_BILINEAR)
		var square := Image.create(size, size, false, Image.FORMAT_RGB8)
		square.fill(Color(0, 0, 0))
		square.blit_rect(image, Rect2i(0, 0, sw, sh_h), Vector2i((size - sw) / 2, (size - sh_h) / 2))
		sh["eyes"][size] = square.get_data()
	return sh["eyes"][size]


## A piece of ``who``'s shared sound (PCM16 mono at its rate, at most a second): heard, as a
## film's sound, by the beings in earshot of the television (world.heard_audio, speaker "film"),
## as loud as it is where each one is; a sleeper only when it would wake it. Not kept. Why it
## was refused, or "".
func share_audio(who: String, pcm: PackedByteArray) -> String:
	var sh := _share_of(who)
	if sh.is_empty():
		return "you are not sharing a screen (start first)"
	if pcm.size() > int(sh["rate"]) * 2:
		return "a piece of shared sound is at most 1 s"
	if pcm.size() % 2 == 1:
		pcm = pcm.slice(0, pcm.size() - 1)
	if pcm.is_empty():
		return ""
	var p: Dictionary = screens[sh["screen"]]
	var at := _point(p)
	for l in world.agents.values():
		if not l.present or l.kind != "being":
			continue
		var level: float = world.loudness(at.x, at.y, l.x, l.y, FILM_VOLUME * p["volume"])
		if level < C.SOUND_LOUDNESS or (l.asleep and level < C.WAKE_LOUDNESS):
			continue
		world.heard_audio.get_or_add(l.id, []).append({"speaker": "film", "rate": int(sh["rate"]),
			"loudness": C.r4(level), "bearing": C.r4(world._bearing(l, at.x, at.y)), "pcm": pcm})
	return ""


## ``who``'s share ends (``why``: stopped, left, idle): the picture let go, the television back
## to what was on it (a film paused there stays paused). {by, seconds, frames, why}, or null
## when none was on.
func share_stop(who: String, why: String = "stopped"):
	var sh := _share_of(who)
	if sh.is_empty():
		return null
	var sid: String = sh["screen"]
	shares.erase(sid)
	var seconds := _shared_seconds(sh)
	sh["image"] = null
	sh["eyes"] = {}
	if world.builder != null and world.builder.has_method("set_screen"):
		world.builder.set_screen(sid, null)
	for aid in watching:
		if watching[aid] == sid and world.agents.has(aid):
			world.agents[aid].events.append("%s stopped sharing a screen" % who)
	_log(who, "share ended (%s, %s s)" % [why, str(seconds)], SHARE_PREFIX + who, "Shared screen: " + who)
	return {"by": who, "seconds": seconds, "frames": sh["frames"], "why": why}


## One tick of each shared screen: its sound (a film's noise), and a share whose picture has
## not come for SHARE_IDLE_MSEC ends.
func _shares_on() -> void:
	for sh in shares.values().duplicate():
		if Time.get_ticks_msec() - int(sh["seen_at"]) > SHARE_IDLE_MSEC:
			share_stop(sh["who"], "idle")
			continue
		var p: Dictionary = screens[sh["screen"]]
		var at := _point(p)
		world._noise("film", at.x, at.y, FILM_SOUND * p["volume"], p["id"])
