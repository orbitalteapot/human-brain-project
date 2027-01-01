# The world over a socket: the reference world's protocol (world/server.py), so a being's
# body connects to either world unchanged. One WebSocket endpoint (any path; the reference
# uses /ws), JSON text frames, plus one binary frame with the view after an observation
# that has one.
#
#   being:    -> {"type": "join", "name": "Ada", "kind": "being", "view": 224}
#             <- {"type": "observation", "observation": {...}, "view": true}  then the RGB bytes
#             -> {"type": "act", "action": {...}}
#             <- {"type": "observation", ...}   after the tick that applied the action
#             -> {"type": "leave"}
#   visitor:  -> {"type": "join", "name": "Owner", "kind": "visitor"}
#             <- {"type": "joined", "id": "p5", "map": {...}}
#             -> {"type": "input", forward, strafe, turn} | {"type": "say", "text"} | {"type": "verb", verb, target}
#             <- {"type": "tick", "state": {...}, "you": id, "heard": [...], "events": [...]}  every tick
#
# Extensions (this world only; a client that does not send them never receives them):
#   visitor   -> {"type": "pose", x, y, heading, pitch}      the 3D visit client walks its avatar
#             -> {"type": "audio", "rate": 16000} + binary PCM16 mono, then {"type": "audio_end"}
#                (the owner's voice: heard as sound by beings that asked for audio, and
#                transcribed with --asr into speech everyone hears; the ASR host must be on the
#                home network, as the people's minds must: python -m world.asr_host). Every
#                heard line says where its words came from ("source": typed, speech, household,
#                world) and a recognised one how sure the ASR host was ("confidence", 0..1)
#   being     join with "depth": true (API 3) -> "depth": true in each observation that has a view,
#             and a binary frame right after the view: depth aligned with it, little-endian uint16
#             millimetres (0 = no reading); join with "sensors": name or section -> its body's
#             sensors (scripts/sensors.gd: camera model, depth, acoustics, touch, battery)
#   being     join with "audio": true -> {"type": "audio", speaker, rate, loudness, bearing} + binary PCM16
#             (the owner's voice; with --voices the people's and its own too: scripts/voices.gd)
#   visitor   join with "audio": true -> after each "tick", {"type": "audio", speaker, from, rate,
#             loudness, bearing} + binary PCM16: the voices it heard (--voices), to play
#             join with "unnamed": true: a being with no name yet (its name is a handle no one calls it by)
#             -> {"type": "rename", "name": "Nova"} <- {"type": "renamed", "name": "Nova"}: it was given a name
#   admin     {"type": "scenario"|"scenario_result"|"ask"|"advance"|"snapshot"|"set_time"|"log"|
#             "say_as"|"mark"|"cover_mirror"|"place"|"needs"|"press"|"control"|"catalogue"|"hello"|"house"|
#             "snapshots"|"house_state", "id": n,
#             "token": T, ...}
#             -> a reply of the same type (for evaluation and the owner; never sent to a being's
#             connection unasked). Every admin call but "hello" needs the admin token: --admin-token,
#             or one made at start and written, readable only by the owner, to --admin-token-file
#             (default world/realistic/.admin-token). A being never needs it: the life's own
#             "snapshots" (op begin, end, status) also take its being token (net_join.gd BEING_MAY),
#             within bounds on the sessions it begins (snapshots.gd: a refusal is an "error").
#
# A shared screen (world/screen_share.py; how YouTube is watched together, docs/films.md): the
# owner (the admin token) or a listed visitor (their own join token), never a guest, on any
# connection:
#             -> {"type": "share", "op": "start", "name", "token", "rate": 16000}
#             <- {"type": "share", "ok": true, "sharing", "item": "shared:<who>", "title"}
#             -> binary b"F" + a JPEG/PNG of the screen | b"A" + PCM16 mono at "rate"  (live, never kept)
#             -> {"type": "share", "op": "stop"}  <- {"type": "share", "ok": true, "ended": {...}}
#             It ends too when the connection closes or no picture comes for 15 s. The page that
#             shares (world/static/share.html) is served by the door (net_gate.gd) at /share.
#
# A video call through the house's tablet (world/video_call.py, docs/calls.md; video_call.gd):
# the owner or a listed visitor (their own token), never a guest:
#             -> {"type": "call", "op": "start" | "answer", "name", "token", "rate": 16000}
#             <- {"type": "call", "ok": true, "calling", "item": "call:<who>", "by": "owner"|"being"}
#             -> binary b"F" + a JPEG of their camera | b"A" + PCM16 mono   (live, never kept)
#             <- binary b"V" + a JPEG of the being's eyes | b"A" + rate (u32 LE) + PCM16: its voice
#             <- {"type": "call", "said": ...}    -> {"type": "call", "op": "stop"}
#             -> {"type": "call", "op": "listen" | "decline", "name", "token"}: told of its rings,
#             <- {"type": "call", "ring": {"by", "since"}} ... {"type": "call", "ring": null, "why"}
#             The page is served at /call, and GET /api/call says who rings and who is on a call.
#
# GET /api/house (the door, as /api/call): when the house was last kept (--house-state,
# house_state.gd: hello's "house_state", never where), for the owner's console.
#
# API 2 (activities): a being that joins with "media": <size> is given the film frames of a
# screen it watches at that size: one binary frame per media entry with a frame_size, after the
# view, the observation saying how many ("frames": n). A visitor (the owner) has the remote:
#             -> {"type": "screen"|"radio", "op": play|pause|resume|toggle|seek|skip|stop|next|volume,
#                 "item", "seconds", "volume"}  <- {"type": "control", "ok", "state"|"error"}
#             -> {"type": "catalogue"}           <- {"type": "catalogue", "items": [...], "library": url}
#             and its own media (a page it reads, music it hears) in each "tick".
#
# Hosted people (a person-runner, python -m world.people_host; the reference world's
# world/hosting.py speaks the same): with the admin token, a connection takes one of the
# people; it is never waited for (lockstep counts beings only).
#   host      -> {"type": "host", "name": "Marit", "token": T, "every": 5}
#             <- {"type": "hosted", name, id, card, goals, nature, host, places, rooms, tick_seconds}
#             <- {"type": "perception", "observation": {...}, "person": {...}}  every few ticks, and
#                at once when someone speaks to them
#             -> {"type": "goal", "goal": {"do": ...}, "say"} | {"type": "say", "text", "reply_to"} |
#                {"type": "release"}    (a "leave" or a dropped connection releases too: back to the routine)
#   admin     "household": the household as this world loaded it, and its people now.
#   admin     "household_mode": household modes for experiments (world/household_control.py,
#             docs/research/household.md): {"type": "household_mode", "id", "token", "mode":
#             normal|quiet|elsewhere|away, "people": [...]|"all", "room", "immediate", "by"}
#             <- {"type": "household_mode", "id", "ok": true, "event", "household": status};
#             no "mode": the status only. "hello" and "household" carry it as "household_modes".
#
# Who gets in, and as whom (docs/security-review.md H5; world/join_tokens.py is the reference
# world's copy of the same rules):
#   * the door (net_gate.gd): peers on the home network only; a browser's handshake (it has
#     an Origin) only from the server's own origin and a home-network name; at most
#     --max-sessions (32) sessions;
#   * joins (net_join.gd): the being with the being token (--being-token-file, default
#     world/realistic/.being-token, made owner-only at the first start; the life keeps a copy)
#     or the admin token; a visitor whose name the visitors file lists (--visitors-file,
#     default world/visitors.json, written by python -m brain.research.participants) only with
#     their join token ("token" in the join); anyone else only with --allow-guests, as
#     "guest N". A refused join changes nothing: {"type": "error", "error", "refused": "token"};
#     "joined" carries the name joined as ("name") and "guest". A being never takes a visitor's
#     or a guest's name (join or rename);
#   * every session has a message budget (a visitor's or an unknown connection's 250 a second,
#     a being's, a host's or the owner's 2000), a visitor's sound one of bytes (128 KB a second,
#     rates 8-48 kHz only), and is closed after 5 refused tokens. Admin tokens are compared as
#     SHA-256 digests of both sides.
extends Node

const C = preload("res://scripts/consts.gd")
const Scenarios = preload("res://scripts/scenarios.gd")
const People = preload("res://scripts/people.gd")
const House = preload("res://scripts/house.gd")
const NetGate = preload("res://scripts/net_gate.gd")
const NetJoin = preload("res://scripts/net_join.gd")
const Address = preload("res://scripts/address.gd")
const MAX_FAILURES := 5
const MAX_SESSIONS := 32
# A connection the world closed is dropped this long after, answered or not: Godot's
# WebSocketPeer waits for the peer to answer a close for ever, and a peer that never does
# would keep its place among the sessions (and be read) as long as it liked.
const CLOSE_GRACE_MSEC := 5000
# A visitor's lines waiting to be said (one a tick, typed or recognised); a typed line past
# them is refused, a recognised one dropped: a visitor who types faster than the world ticks,
# or a world that does not tick (lockstep with no being), cannot grow the server without
# bound (world/server.py's VISITOR_SAYS).
const VISITOR_SAYS := 16

var world
var server = TCPServer.new()
var sessions: Array = []
var pace = "realtime"
var speed = 1.0
var port = 8800
var admin_token = ""
var admin_token_file = ""
var asr_url = ""
var asr_state = "off"             # off | on | refused (told to admin "hello")
var asr_target: Dictionary = {}   # where its requests go: address.gd for_home's
var _acc = 0.0
var _capture_queue: Array = []
var _status: Label
var runner = null
var ticks = 0
var gate = NetGate.new()
var join = NetJoin.new()
var max_sessions := MAX_SESSIONS
# --timing N (scripts/bench.py): every N ticks, print what a tick cost here (the world's step,
# then building and sending the beings' observations) and the wait between ticks, in ms.
var timing_every := 0
var _timing := {"ticks": 0, "step": 0, "send": 0, "between": 0, "last": 0}
var _tick_times := [0, 0]          # when the last tick began and when its step was done (--timing)
# Lockstep waits for every connected being to act; one that has not acted for this many seconds
# while the others waited is left out (it does nothing in the ticks, as a being that thinks for
# longer than a tick does in real time) until it acts again (--lockstep-patience; 0: wait for it
# forever). A connection left open by a client that stopped acting cannot stop the world.
var lockstep_patience := 30.0
# --rest-render: while every connected being sleeps (its eyes see the dark, nothing is drawn for
# them), the world draws no frames, so its card is the brain's for the night (a brain held in RAM
# computes its layers on it then: brain/offload.py); drawing starts again before a being that woke
# is sent its view (_rest_render_now).
var rest_render := false
var _max_fps := Engine.max_fps
var own_view := false               # a window of its own shows the house (--local, --spectate)
var _first_act_ms := 0             # when a being first acted for the coming tick while others had not
# Under lockstep a tick's observations wait for what the library still sends them (activities.gd's
# waiting(): a film's frame at that tick, the dialogue of a film put on in it): what a being
# perceives is decided by the world's ticks, never by how fast the library answered.
var _held := false
# The owner's utterances wait here for the ASR host, each speaker's in the order said: one of a
# speaker's is transcribed at a time, so their words come in that order whichever the host
# would have finished first, and a speaker cannot open request after request at the host.
const ASR_WAITING := 8             # utterances a speaker may have waiting; more are heard as sound only
const CALLER := "call:"             # a caller's utterances wait as this speaker's: "call:<who>" (video_call.gd)
var _asr_waiting: Dictionary = {}  # speaker -> [[pcm, rate], ...]
var _asr_busy: Dictionary = {}     # speaker -> true while one of theirs is at the ASR host


## One connection and what it is: the being's, a visitor's, a person-runner's (``kind``
## "host") or an admin client's (no kind until it joins). It keeps the WebSocket and its
## door, what was asked for at the join (view, audio, film frames, depth), the action, input
## and words waiting for the next tick, what is held back while a view is being drawn, and
## its message and sound budgets.
class Session:
	var ws: WebSocketPeer
	var name = ""
	var kind = ""
	var view = 0
	var audio = false
	var media = 0
	var depth = false               # API 3: it asked for depth beside its view
	var action = null
	var waiting = false
	var input = {"forward": 0.0, "strafe": 0.0, "turn": 0.0}
	var say: Array = []             # [{"text", "source", "confidence"?}]: typed, or recognised speech
	var verb = null
	var outbox: Array = []          # [text or PackedByteArray] waiting behind a view capture
	var holding_for_view = 0
	var audio_rate = 16000
	var audio_buffer = PackedByteArray()
	var expect_audio = false
	var every = 5                   # a host: ticks between perceptions
	var last_perceived = -1000000
	var door = null                 # net_gate.gd's Door: the peer's socket, pumped
	var peer = ""
	var trusted = false             # the being, a host or the owner: the larger budget
	var left_out = false            # lockstep went on without it (lockstep_patience) until it acts again
	var admin = false               # joined with the admin token
	var allowance = 500.0
	var sound_allowance = 512.0 * 1024.0
	var at = 0
	var failures = 0
	var closed_at = 0               # when the world closed it (msec; 0: it has not)
	var sharing = ""                # whose screen it shares to the television (activities.gd share_start)
	var calling = ""                # who calls on it through the tablet (video_call.gd)
	var listening = ""              # who is told of the tablet's rings on it, and whether the owner
	var listen_owner = false
	var share_allowance = 4.0 * 1024.0 * 1024.0
	var share_at = 0


## Starts serving the world: the admin and being tokens (read from their owner-only files,
## or made there), who may join (net_join.gd), the door's loopback (net_gate.gd), the ASR
## host when it is on the home network, and the listening socket. The world is driven by
## this node from now on (``world.driven``). Views are read after each frame is drawn
## (``_on_frame_drawn``). False, with the error said, when it cannot serve.
func start(the_world, options: Dictionary) -> bool:
	world = the_world
	world.driven = true
	pace = "lockstep" if bool(options.get("lockstep", false)) or str(options.get("pace", "")) == "lockstep" else "realtime"
	speed = float(options.get("speed", 1.0))
	port = int(options.get("port", 8800))
	admin_token = str(options.get("admin_token", ""))
	admin_token_file = str(options.get("admin_token_file", ""))
	if admin_token_file == "":
		admin_token_file = ProjectSettings.globalize_path("res://.admin-token")
	if admin_token == "":
		admin_token = _owner_token(admin_token_file)
		if admin_token == "":
			return false
		print("Admin token (scenarios, time, placing, the remote, snapshots): %s (readable only by you; --admin-token sets one)" % admin_token_file)
	var being_token_file = str(options.get("being_token_file", ""))
	if being_token_file == "":
		being_token_file = ProjectSettings.globalize_path("res://.being-token")
	var being_token = _owner_token(being_token_file)
	if being_token == "":
		return false
	var visitors_file = str(options.get("visitors_file", ""))
	if visitors_file == "":
		visitors_file = ProjectSettings.globalize_path("res://").path_join("../visitors.json").simplify_path()
	join.setup(admin_token, being_token, visitors_file, bool(options.get("allow_guests", false)))
	if world.activities != null:
		world.activities.calls.configure(int(options.get("rings_per_hour", 4)), bool(options.get("call_visitors", false)))
		gate.api = func(token: String): return world.activities.calls.snapshot() if join.is_admin(token) else world.activities.calls.told()
	# When the house was last kept, for the owner's console (GET /api/house), as hello says it.
	gate.house = func(_token: String): return world.house_state.status() if world.house_state != null else {"state": "off"}
	max_sessions = clampi(int(options.get("max_sessions", MAX_SESSIONS)), 1, 1024)
	timing_every = maxi(int(options.get("timing", 0)), 0)
	lockstep_patience = maxf(float(options.get("lockstep_patience", lockstep_patience)), 0.0)
	rest_render = bool(options.get("rest_render", false))
	own_view = bool(options.get("own_view", false))
	print("Being token (the life joins with it): %s (readable only by you; give the life a copy)" % being_token_file)
	var known: int = join.visitors().size()
	print("Visitors join with their join token (%s: %d known%s); guests %s" % [visitors_file, known,
		"" if join.problem == "" else ", " + join.problem,
		"may join as 'guest N'" if join.allow_guests else "are not let in (--allow-guests)"])
	if not gate.start():
		return false                         # why is said (net_gate.gd)
	use_asr(str(options.get("asr", "")))
	var bind = str(options.get("bind", "*"))
	var err = server.listen(port, bind)
	if err != OK:
		push_error("cannot listen on port %d (error %d)" % [port, err])
		return false
	print("The world is listening: beings ws://<this-pc>:%d/ws  (pace %s, clock %s, rendering %s)" % [
		port, pace, world.clock_mode, "on" if world.eyes_enabled else "off (headless: no views)"])
	RenderingServer.frame_post_draw.connect(_on_frame_drawn)
	if DisplayServer.get_name() != "headless":
		var layer = CanvasLayer.new()
		add_child(layer)
		_status = Label.new()
		_status.position = Vector2(12, 8)
		_status.add_theme_font_size_override("font_size", 14)
		layer.add_child(_status)
	return true


## The ASR host the owner's voice goes to (--asr), if it may be used: an http address on the
## home network, its name resolved once here and every address it has checked (address.gd
## for_home); the requests go to that address with the name in their Host header, never to
## whatever the name resolves to later. A caller's utterances go there too (video_call.gd).
## Otherwise visitors' and callers' voices are heard as sound only (``asr_state`` "refused";
## "off" with none given).
func use_asr(url: String) -> void:
	asr_url = url.strip_edges().trim_suffix("/")
	asr_target = {}
	asr_state = "off"
	if asr_url == "":
		return
	var target: Dictionary = Address.for_home(asr_url) if asr_url.begins_with("http") \
		else {"error": "not an http address"}
	if str(target["error"]) != "":
		print("No ASR: %s is not on the home network (the world never reaches the internet; %s); visitors' voices are heard as sound only" % [
			asr_url, target["error"]])
		asr_url = ""
		asr_state = "refused"
		return
	asr_target = target
	asr_state = "on"
	if world != null and world.activities != null:
		world.activities.calls.hears = true  # a caller's words too (video_call.gd)
	print("Visitors' and callers' speech becomes words through %s/audio/transcriptions" % asr_url)


## The admin token when none was given: the one in the owner's token file if there is
## one, else a new random one written there. The file is made readable and writable by
## its owner only (0600) before the token goes into it.
static func _owner_token(path: String) -> String:
	var token := ""
	if NetJoin.is_link(path):
		# FileAccess follows links: whoever planted one would choose the token, or have it
		# written over a file of theirs.
		push_error("%s is a symbolic link: the token file must be a file of its own" % path)
		return ""
	if FileAccess.file_exists(path):
		token = FileAccess.get_file_as_string(path).strip_edges()
	var fresh := token.length() < 32
	if fresh:
		token = Crypto.new().generate_random_bytes(24).hex_encode()
	var f = FileAccess.open(path, FileAccess.WRITE if fresh else FileAccess.READ)
	if f == null:
		push_error("cannot write the admin token to %s (error %d)" % [path, FileAccess.get_open_error()])
		return ""
	f.close()
	if OS.get_name() != "Windows":
		var err = FileAccess.set_unix_permissions(path, FileAccess.UNIX_READ_OWNER | FileAccess.UNIX_WRITE_OWNER)
		if err != OK:
			push_error("cannot make %s private (error %d)" % [path, err])
			return ""
	if fresh:
		f = FileAccess.open(path, FileAccess.WRITE)
		f.store_string(token + "\n")
		f.close()
	return token


# ----------------------------------------------------------------- the clock --
## Every physics frame: reads the sockets, and moves the world on. Real time: as many ticks
## as the time passed at ``speed`` makes (at most 20 a frame; a world that falls further
## behind drops the rest rather than racing to catch up). Lockstep: ``_lockstep`` decides.
func _physics_process(delta: float) -> void:
	_poll()
	if pace == "lockstep":
		_lockstep()
		return
	_acc += delta * speed
	var steps = 0
	while _acc >= C.TICK_SECONDS and steps < 20:
		_acc -= C.TICK_SECONDS
		tick()
		steps += 1
	if steps >= 20:
		_acc = 0.0


## Every frame: under lockstep, reads the sockets and ticks as soon as every being has acted
## (see below); and every 15 frames the window's status line.
func _process(_delta: float) -> void:
	if pace == "lockstep":
		# Lockstep ticks as soon as every connected being has acted, not at the next physics
		# frame (60 a second): a fast brain is no longer held to 30-60 ticks a second. What a
		# being sees does not depend on the frames between ticks: things are held still where
		# the world puts them (_rest_at), a kicked ball rolls in its tick, the figures, what
		# they hold, a fire's flicker and the particles (flames, snow) move by ticks
		# (world.gd _step), and the library's answers are waited for (_lockstep, activities.gd's
		# waiting()). Two things come in wall time, by design, and are never waited for: a
		# person's model's reply (minds.gd: said at the first tick after it comes, however many
		# ticks a fast brain made meanwhile) and a person-runner's (hosted people: lockstep
		# counts beings only); so does a visitor's recognised speech (the ASR host).
		_poll()
		_lockstep()
	if _status != null and Engine.get_process_frames() % 15 == 0:
		var names = []
		for s in sessions:
			if s.name != "":
				names.append("%s (%s)" % [s.name, s.kind])
		var kept := ""
		if world.house_state != null and world.house_state.saved_at > 0.0:
			kept = "  house kept %s UTC" % Time.get_time_string_from_unix_time(int(world.house_state.saved_at))
		_status.text = "Realistic world  tick %d  day %d  %s  %s\nport %d  pace %s  connected: %s%s" % [
			world.tick, world.day(), C.clock_words(world.clock()), "rain" if world.raining() else "",
			port, pace, ", ".join(names) if not names.is_empty() else "nobody", kept]


## Lockstep's rule for when to tick: once every connected being has acted for the coming
## tick. A tick held for the library (``_held``) sends its observations once the library has
## answered. A being that has not acted ``lockstep_patience`` seconds after the first of the
## others did is left out until it acts again. A tick waits while the library is still
## sending what it needs (the catalogue, a film's dialogue, a book's pages).
func _lockstep() -> void:
	if _held:
		if world.activities != null and world.activities.waiting():
			return
		_held = false
		_observe()
		return
	var beings = _connected_beings()
	var silent = []
	for s in beings:
		if s.action == null:
			silent.append(s)
	if silent.size() == beings.size():
		return
	if not silent.is_empty():
		var now := Time.get_ticks_msec()
		if _first_act_ms == 0:
			_first_act_ms = now
		if lockstep_patience <= 0.0 or now - _first_act_ms < int(lockstep_patience * 1000.0):
			return
		for s in silent:
			s.left_out = true
			print("lockstep: %s has not acted in %d s while the others waited; the world goes on without it until it acts again" % [
				s.name, int(lockstep_patience)])
	if world.activities != null and world.activities.library.busy():
		return        # what the tick needs is on its way: the catalogue, a film's dialogue, a book's pages
	tick()


## The beings lockstep waits for: connected, and not left out.
func _connected_beings() -> Array:
	var out = []
	for s in sessions:
		if s.kind == "being" and s.name != "" and s.ws.get_ready_state() == WebSocketPeer.STATE_OPEN \
				and not s.left_out:
			out.append(s)
	return out


## With --rest-render: no frames are drawn while every connected being is asleep (a sleeping
## being is sent a dark view, never a drawn one); drawing is on again, before any view is asked
## for, the tick one of them is awake. Returns whether the world draws now.
func _rest_render_now() -> bool:
	if not rest_render:
		return true
	var beings = _connected_beings()
	var resting = not (beings.is_empty() and own_view)      # with nobody in it, nobody sees a frame
	for s in beings:
		var a = world.agent(s.name)
		if a == null or not a.asleep:
			resting = false
	if RenderingServer.render_loop_enabled == resting or (resting and (Engine.max_fps == 60) != beings.is_empty() and _max_fps != 60):
		RenderingServer.render_loop_enabled = not resting
		# Nobody to tick fast for: the empty loop would spin a whole core.
		Engine.max_fps = 60 if resting and beings.is_empty() else _max_fps
		print("rest-render: %s" % ("drawing again" if not resting else
			("nobody in it" if beings.is_empty() else "every being asleep") + ": no frames drawn"))
	return not resting


## One world tick: each being's action and each visitor's input, words and verb are handed
## to the world, the world steps, a scenario moves on, and the tick's observations go out
## (``_observe``), unless, in lockstep, a film's frame or new dialogue is still on its way
## from the library: then they wait (``_held``) until ``_lockstep`` sees it has come.
func tick() -> void:
	for s in sessions:
		if s.name == "" or world.agent(s.name) == null:
			continue
		if s.kind == "being" and s.action != null:
			world.set_action(s.name, s.action)
			s.action = null
			s.waiting = true
		elif s.kind == "visitor":
			var act = {"forward": s.input["forward"], "strafe": s.input["strafe"], "turn": s.input["turn"]}
			if not s.say.is_empty():
				var line: Dictionary = s.say.pop_front()
				act["say"] = line["text"]
				act["say_source"] = line["source"]          # world.gd honours these for visitors only
				if line.has("confidence"):
					act["say_confidence"] = line["confidence"]
			if s.verb != null:
				act["verb"] = s.verb[0]
				act["target"] = s.verb[1]
				s.verb = null
			world.set_action(s.name, act)
	_first_act_ms = 0
	var began: int = Time.get_ticks_usec() if timing_every > 0 else 0
	world.step()
	ticks += 1
	if runner != null:
		runner.update(world)
	_tick_times = [began, Time.get_ticks_usec() if timing_every > 0 else 0]
	if pace == "lockstep" and world.activities != null and world.activities.waiting():
		_held = true                 # sent by _lockstep() when the library has answered
		return
	_observe()


## The tick's observations: the beings', the hosted people's perceptions, the visitors' ticks.
##
## A being gets its observation (its view, if any, after the next frame is drawn); a hosted
## person a perception every ``every`` ticks, or at once when someone speaks to them; a
## visitor the world's state and what it heard.
func _observe() -> void:
	_rest_render_now()
	for s in sessions:
		if s.kind == "being" and s.waiting:
			s.waiting = false
			_send_observation(s)
			_flush(s)
	if timing_every > 0:
		_timed(_tick_times[0], _tick_times[1], Time.get_ticks_usec())
	_call_out()
	for s in sessions:
		if s.kind != "host" or s.name == "" or world.agent(s.name) == null:
			continue
		var person = world.agent(s.name).controller
		if person != null and (world.tick - s.last_perceived >= s.every or not person.addressed.is_empty()):
			s.last_perceived = world.tick
			var message: Dictionary = person.perception()
			message["type"] = "perception"
			_send_text(s, message)
	var state = null
	var calls = world.activities.calls if world.activities != null else null
	for s in sessions:
		if s.kind != "visitor" or world.agent(s.name) == null:
			continue
		if state == null:
			state = world.snapshot()
		var obs: Dictionary = world.observe(s.name)
		var me = world.agent(s.name)
		var told = state                # who called: the owner's and the caller's to know (video_call.gd state_for)
		if calls != null:
			told = calls.state_for(state, s.admin or (calls.call != null and str(calls.call["who"]) == s.name))
		_send_text(s, {"type": "tick", "state": told, "you": me.id, "heard": obs["heard"],
			"events": obs["events"], "sounds": obs["sounds"], "media": obs.get("media", [])})
		_send_voices(s, me)


## The voices a visitor heard since its last tick (world.gd _sound_from: the household's and a
## being's lines, with --voices), each announced and then its PCM16, for a visit client that
## joined with "audio": true to play from where it was said; a visitor that did not ask is sent
## none (and keeps none).
func _send_voices(s, me) -> void:
	var pieces: Array = world.heard_audio.get(me.id, [])
	world.heard_audio.erase(me.id)
	if not s.audio or s.ws.get_ready_state() != WebSocketPeer.STATE_OPEN:
		return
	for item in pieces.slice(maxi(pieces.size() - 8, 0)):    # the newest few: a visitor away long hears what is now
		var pcm: PackedByteArray = item["pcm"]
		s.ws.send_text(JSON.stringify({"type": "audio", "speaker": item.get("speaker", ""), "from": item.get("from", ""),
			"rate": item["rate"], "loudness": item["loudness"], "bearing": item["bearing"], "bytes": pcm.size()}))
		s.ws.put_packet(pcm)


## Adds a tick's cost to the --timing sums (its step, its observations, and the wait since
## the last one) and prints their means every ``timing_every`` ticks.
func _timed(began: int, stepped: int, sent: int) -> void:
	var t: Dictionary = _timing
	if t["last"] > 0:
		t["between"] += began - t["last"]
	t["last"] = sent
	t["ticks"] += 1
	t["step"] += stepped - began
	t["send"] += sent - stepped
	if t["ticks"] >= timing_every:
		var n: float = float(t["ticks"])
		print("TIMING ticks=%d step_ms=%.3f observe_send_ms=%.3f between_ticks_ms=%.3f" % [
			t["ticks"], t["step"] / n / 1000.0, t["send"] / n / 1000.0, t["between"] / maxf(n - 1.0, 1.0) / 1000.0])
		_timing = {"ticks": 0, "step": 0, "send": 0, "between": 0, "last": 0}


# ----------------------------------------------------------------- sending --
## Out through the door now, not at the next poll: the being has its observation (and can
## answer) while the world would otherwise still be holding it.
func _flush(s) -> void:
	if s.ws.get_ready_state() == WebSocketPeer.STATE_OPEN and s.holding_for_view <= 0:
		s.ws.poll()
		s.door.pump_out()


## Sends a JSON message, or keeps it in the session's outbox while an observation with a
## view is being drawn, so messages never overtake that observation.
func _send_text(s, message: Dictionary) -> void:
	var text = JSON.stringify(message)
	if s.holding_for_view > 0:
		s.outbox.append(text)
	elif s.ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
		s.ws.send_text(text)


## Builds a being's observation and sends it: at once with no view (or a dark one asleep);
## otherwise its eyes are asked for a frame and the observation waits in the capture queue
## until that frame has been drawn. Film frames go only to a being that asked for them; a
## running scenario records each observation.
func _send_observation(s) -> void:
	var a = world.agent(s.name)
	if a == null:
		return
	var obs: Dictionary = world.observe(s.name)
	if s.media <= 0:
		obs["_frames"] = []                  # a client that did not ask for frames gets none
		for m in obs.get("media", []):
			m["frame_size"] = 0
	if runner != null:
		runner.record(world, s.name, obs)
	var audio: Array = world.heard_audio.get(a.id, [])
	world.heard_audio.erase(a.id)
	var wants_view: bool = s.view > 0 and a.view_size > 0
	if wants_view and a.asleep:
		obs["view_size"] = a.view_size
		_flush_message(s, obs, world.dark_view(a), audio)
	elif wants_view and world.prepare_view(a):
		obs["view_size"] = a.view_size
		s.holding_for_view += 1
		_capture_queue.append({"session": s, "agent": a.id, "obs": obs, "audio": audio,
			"frame": Engine.get_frames_drawn()})
	else:
		_flush_message(s, obs, PackedByteArray(), audio)


## Sends an observation: the JSON message, then the binary frames it announces in order (the
## view, depth when asked for and the right size, the film frames), then each piece of sound
## heard with its own header. A view that did not come is announced as none.
func _flush_message(s, obs: Dictionary, view: PackedByteArray, audio: Array,
		depth: PackedByteArray = PackedByteArray()) -> void:
	if s.ws.get_ready_state() != WebSocketPeer.STATE_OPEN:
		return
	var has_view = view.size() > 0
	if not has_view:
		obs["view_size"] = 0
	var has_depth = s.depth and has_view and depth.size() == int(obs["view_size"]) * int(obs["view_size"]) * 2
	obs["depth_size"] = int(obs["view_size"]) if has_depth else 0
	var frames: Array = obs.get("_frames", [])
	obs.erase("_frames")
	var message = {"type": "observation", "observation": obs, "view": has_view, "frames": frames.size()}
	var calls = world.activities.calls if world.activities != null else null
	if has_view and calls != null and calls.call != null and calls.call["being"] == str(obs.get("agent", "")):
		calls.last_view = [view, int(obs["view_size"])]     # its eyes, for the one it is on a call with
	if has_depth:
		message["depth"] = true
	s.ws.send_text(JSON.stringify(message))
	if has_view:
		s.ws.put_packet(view)
	if has_depth:
		s.ws.put_packet(depth)
	for frame in frames:
		s.ws.put_packet(frame)
	if s.audio:
		for item in audio:
			s.ws.send_text(JSON.stringify({"type": "audio", "speaker": item["speaker"], "rate": item["rate"],
				"loudness": item["loudness"], "bearing": item["bearing"], "bytes": item["pcm"].size()}))
			s.ws.put_packet(item["pcm"])


## After each frame is drawn: every view asked for before this frame is read (and its
## depth), its observation is sent, and a session with no views still pending gets the
## messages held behind them, sent at once.
func _on_frame_drawn() -> void:
	if _capture_queue.is_empty():
		return
	var now = Engine.get_frames_drawn()
	var rest = []
	for item in _capture_queue:
		if now <= item["frame"]:
			rest.append(item)
			continue
		var s = item["session"]
		var a = world.agent(item["agent"]) if world.agents.has(item["agent"]) else null
		var bytes = PackedByteArray()
		var depth = PackedByteArray()
		if a != null and a.eyes != null:
			bytes = a.eyes.capture()
			if s.depth:
				depth = a.eyes.capture_depth()
		s.holding_for_view -= 1
		_flush_message(s, item["obs"], bytes, item["audio"], depth)
		if s.holding_for_view <= 0:
			s.holding_for_view = 0
			for text in s.outbox:
				if s.ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
					s.ws.send_text(text)
			s.outbox.clear()
			_flush(s)
	_capture_queue = rest


# --------------------------------------------------------------- receiving --
## Reads the sockets (called every frame): new connections go to the door, doors it lets in
## become sessions on Godot's WebSocketPeer, each session's messages are read within its
## budget and handled (a session the world closed is read no more, and dropped once its peer
## answered the close or CLOSE_GRACE_MSEC have passed), and closed sessions are taken away
## (a visitor's avatar leaves; a hosted person goes back to their routine; a being's body
## stays, for it to join again).
func _poll() -> void:
	while server.is_connection_available():
		gate.knock(server.take_connection(), sessions.size() < max_sessions)    # net_gate.gd
	for door in gate.poll(max_sessions - sessions.size()):       # those let in count against the cap too
		var s = Session.new()
		s.ws = WebSocketPeer.new()
		s.ws.inbound_buffer_size = 4 * 1024 * 1024
		s.ws.outbound_buffer_size = 16 * 1024 * 1024
		s.ws.max_queued_packets = 4096
		s.door = door
		s.peer = door.peer
		s.at = Time.get_ticks_msec()
		if s.ws.accept_stream(door.inside) != OK:
			door.shut()
			continue
		sessions.append(s)
	var gone = []
	for s in sessions:
		s.door.pump_in()
		s.ws.poll()
		var st: int = s.ws.get_ready_state()
		# Read what arrived even if the peer has closed since (a "leave" then a close); once
		# the world has closed it, nothing more.
		if st != WebSocketPeer.STATE_CONNECTING:
			while s.closed_at == 0 and s.ws.get_available_packet_count() > 0:
				var packet: PackedByteArray = s.ws.get_packet()
				if not _spend(s, 1.0 if s.ws.was_string_packet() else 0.1):
					_close(s, 1008, "too many messages")
					break
				if s.failures >= MAX_FAILURES:
					_close(s, 1008, "too many refused tokens")
					break
				if s.ws.was_string_packet():
					var parsed = JSON.parse_string(packet.get_string_from_utf8())
					if typeof(parsed) == TYPE_DICTIONARY:
						_handle(s, parsed)
					else:
						_send_text(s, {"type": "error", "error": "not a JSON object"})
				else:
					_binary(s, packet)
		s.door.pump_out()
		if s.closed_at > 0 and st != WebSocketPeer.STATE_CLOSED:
			while s.ws.get_available_packet_count() > 0:
				s.ws.get_packet()                # not read: the world closed it
			if Time.get_ticks_msec() - s.closed_at > CLOSE_GRACE_MSEC:
				s.ws.close(-1)                   # its peer never answered the close: dropped
				st = s.ws.get_ready_state()
		if st == WebSocketPeer.STATE_CLOSED:
			gone.append(s)
	for s in gone:
		s.door.shut()
		sessions.erase(s)
		if s.kind == "visitor" and s.name != "":
			world.leave(s.name)              # a visitor's avatar leaves with them
		if s.kind == "host" and s.name != "":
			_release(s.name)                 # back to the routine and the templates
		if s.sharing != "":
			world.activities.share_stop(s.sharing, "left")     # a share ends with its connection
		if s.calling != "" and world.activities != null:
			world.activities.calls.stop(s.calling, "left")    # a call ends with its connection
		# a being's body stays: joining again with the same name takes it back


## A message's number: an int or a float (or a word that is one: "1.5"), and a bool as 0 or
## 1; ``fallback`` for anything else (null, a list, another word) and for one that is not
## finite, as for a field the message does not have. float() of those raised a script error,
## which cut the message's handling short where it was.
static func _number(v, fallback: float = 0.0) -> float:
	var f := fallback
	match typeof(v):
		TYPE_INT, TYPE_FLOAT, TYPE_BOOL:
			f = float(v)
		TYPE_STRING:
			if str(v).is_valid_float():
				f = str(v).to_float()
	return f if is_finite(f) else fallback


## A message's flag, as the reference world reads one (Python's truth): null, false, 0, ""
## and an empty list or object are false; anything else is true.
static func _truthy(v) -> bool:
	match typeof(v):
		TYPE_NIL:
			return false
		TYPE_BOOL:
			return v
		TYPE_INT, TYPE_FLOAT:
			return float(v) != 0.0
		TYPE_STRING, TYPE_STRING_NAME:
			return str(v) != ""
		TYPE_ARRAY, TYPE_DICTIONARY:
			return not v.is_empty()
	return true


## Closes a session from the world's side: its close goes out, what it sends from now on is
## not read, and its connection is dropped CLOSE_GRACE_MSEC later if its peer has not
## answered the close by then (``_poll``).
func _close(s, code: int, reason: String) -> void:
	if s.ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
		s.ws.close(code, reason)
	if s.closed_at == 0:
		s.closed_at = maxi(Time.get_ticks_msec(), 1)


## One message from a session: joins (checked by net_join.gd), actions, renames, a visitor's
## input, words, verbs, pose, voice and remote, a person-runner's messages, and everything
## else as an admin message.
func _handle(s, m: Dictionary) -> void:
	var t = str(m.get("type", ""))
	match t:
		"join":
			var kind = str(m.get("kind", "being"))
			if str(m.get("name", "")).strip_edges() == "":
				_send_text(s, {"type": "error", "error": "a body needs a name"})
				return
			# Who may join as whom (net_join.gd): refused, nothing changes, nobody is taken over.
			var verdict: Dictionary = join.admit(kind, str(m.get("name", "")), str(m.get("token", "")) if m.get("token", null) != null else "")
			if verdict.has("error"):
				var refusal = {"type": "error", "error": verdict["error"]}
				if bool(verdict.get("token", true)):
					refusal["refused"] = "token"
					s.failures += 1
				_send_text(s, refusal)
				return
			var name_: String = str(verdict["name"])
			var existing = world.agent(name_)
			if existing != null and str(existing.kind) != kind and str(existing.kind) != "person":
				_send_text(s, {"type": "error", "error": "%s is a %s here, not a %s" % [name_, existing.kind, kind]})
				return
			if s.name != "" and s.name != name_:
				_send_text(s, {"type": "error", "error": "this connection has joined already"})
				return
			var size := int(_number(m.get("view", 0)))
			var r: Dictionary = world.join(name_, kind, size if kind == "being" else 0, _truthy(m.get("unnamed", false)),
				str(m.get("body", "")) if m.get("body", null) != null else "")      # API 3: its body
			if r.has("error"):
				_send_text(s, {"type": "error", "error": r["error"]})
				return
			# Only a join the world let in takes the body over: one it refused (a person's
			# name, a body that does not exist) leaves whoever holds the name where they are.
			for other in sessions:
				if other != s and other.name == name_ and other.ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
					other.name = ""              # the newer connection takes the body over
					_close(other, 1000, "taken over")
			s.name = name_
			s.kind = kind
			s.admin = bool(verdict.get("admin", false))
			s.trusted = s.trusted or kind == "being" or s.admin
			s.view = size if kind == "being" else 0
			s.audio = _truthy(m.get("audio", false))
			s.media = int(_number(m.get("media", 0))) if kind == "being" else 0
			s.depth = kind == "being" and _truthy(m.get("depth", false))
			if kind == "being":
				world.set_media(name_, s.media)
				if m.get("sensors", null) is String or m.get("sensors", null) is Dictionary:
					world.set_sensors(name_, m["sensors"])     # API 3: its body's sensors
				if s.depth or (world.agent(name_).senses != null and world.agent(name_).senses.depth):
					world.set_depth(name_, s.depth)
				if runner != null:
					runner.joined(world, name_)
				_send_observation(s)
			else:
				_send_text(s, {"type": "joined", "id": world.agent(name_).id, "name": name_,
					"guest": bool(verdict.get("guest", false)), "map": {"world": "realistic",
					"bounds": world.layout.bounds, "house": House.for_visitor(world)}, "tick_seconds": C.TICK_SECONDS,
					"library": world.activities.library.url if world.activities != null else ""})
		"act":
			if s.kind != "being" or s.name == "":
				_send_text(s, {"type": "error", "error": "join first"})
				return
			var action = m.get("action", {})
			if typeof(action) != TYPE_DICTIONARY:
				action = {}
			var verb = str(action.get("verb", "none"))
			if action.get("verb", null) == null:
				verb = "none"
			if not C.VERBS.has(verb):
				_send_text(s, {"type": "error", "error": "unknown verb %s" % verb})
				return
			s.action = action
			if s.left_out:
				s.left_out = false
				print("lockstep: %s acts again; the world waits for it again" % s.name)
		"rename":
			# The being was given a name: it is that from now on (and joins again as that).
			if s.kind != "being" or s.name == "":
				_send_text(s, {"type": "error", "error": "join first"})
				return
			var new_name := NetJoin.clean_name(str(m.get("name", "")))      # one line, no markup
			if join.taken(new_name) and not s.admin:
				_send_text(s, {"type": "error", "error": "%s is a visitor's name: the being cannot take it" % new_name})
				return
			var refused: String = world.rename(s.name, new_name)
			if refused != "":
				_send_text(s, {"type": "error", "error": refused})
				return
			s.name = new_name
			_send_text(s, {"type": "renamed", "name": new_name})
		"input":
			for axis in ["forward", "strafe", "turn"]:
				s.input[axis] = clampf(_number(m.get(axis, 0.0)), -1.0, 1.0)
		"say":
			if s.kind == "host":
				_host_message(s, t, m)
				return
			var text = str(m.get("text", "")).strip_edges().left(300)
			if s.kind == "visitor" and text != "" and s.say.size() >= VISITOR_SAYS:
				_send_text(s, {"type": "error", "error": "too many words at once: this line was not said"})
			elif s.kind == "visitor" and text != "":
				s.say.append({"text": text, "source": "typed"})
		"verb":
			var vb = str(m.get("verb", "none"))
			if s.kind == "visitor" and C.VERBS.has(vb):
				s.verb = [vb, m.get("target", null)]
		"share":
			_share(s, m)
		"call":
			_call(s, m)
		"screen", "radio":
			if s.kind != "visitor":
				_send_text(s, {"type": "error", "error": "the remote is the owner's"})
				return
			var pid = str(m.get("player", "tv" if t == "screen" else "radio"))
			var r = world.activities.control(str(m.get("op", "")), pid, m.get("item", null), _number(m.get("seconds", 0.0)),
				_number(m.get("volume", 1.0), 1.0), world.agent(s.name))
			r["type"] = "control"
			_send_text(s, r)
		"catalogue":
			if s.kind == "visitor":
				_send_text(s, {"type": "catalogue", "items": world.activities.library.items,
					"library": world.activities.library.url})
			else:
				_admin(s, t, m)
		"pose":
			if s.kind == "visitor":
				world.place_visitor(s.name, _number(m.get("x", 0.0)), _number(m.get("y", 0.0)),
					_number(m.get("heading", 0.0)), _number(m.get("pitch", 0.0)))
		"audio":
			var rate := int(m.get("rate", 16000)) if typeof(m.get("rate", 16000)) in [TYPE_INT, TYPE_FLOAT] else 0
			if rate < 8000 or rate > 48000:
				s.expect_audio = false
				_send_text(s, {"type": "error", "error": "sound is taken at 8 to 48 kHz"})
				return
			if s.audio_buffer.size() > 0 and rate != s.audio_rate:
				s.audio_buffer = PackedByteArray()   # one utterance, one rate
			s.audio_rate = rate
			s.expect_audio = true
		"audio_end":
			if s.kind == "visitor" and s.audio_buffer.size() > 0:
				_transcribe(s.name, s.audio_buffer, s.audio_rate)
			s.audio_buffer = PackedByteArray()
		"leave":
			if s.kind == "host" and s.name != "":
				var who: String = s.name
				s.name = ""
				_release(who)                    # a runner's person goes back to the routine
			elif s.name != "":
				world.leave(s.name)
			s.name = ""
			_close(s, 1000, "left")
		"ping":
			_send_text(s, {"type": "pong", "id": m.get("id", null)})
		"host":
			_host(s, m)
		"goal", "release":
			_host_message(s, t, m)
		_:
			_admin(s, t, m)


## A hosted person's goal, words, or release (see _host).
func _host_message(s, t: String, m: Dictionary) -> void:
	if s.kind != "host" or s.name == "" or world.agent(s.name) == null:
		_send_text(s, {"type": "error", "error": "not hosting anyone"})
		return
	var person = world.agent(s.name).controller
	if t == "goal":
		var g = m.get("goal", {})
		var r: Array = person.host_goal(g if g is Dictionary else {}, m.get("say", null), m.get("reply_to", null))
		var reply = {"type": "goal", "ok": r[0], "goal": g}
		reply["steps" if r[0] else "error"] = r[1]
		var do_ := str(g.get("do", "")) if g is Dictionary else ""
		if m.get("say", null) != null and str(m.get("say")) != "" and (not r[0] or do_ != "talk"):
			var spoken: Array = person.host_say(str(m["say"]), m.get("reply_to", null))
			reply["said"] = {"ok": spoken[0], "text": spoken[1], "guarded": spoken[2] if spoken[2] != "" else null}
		_send_text(s, reply)
	elif t == "say":
		var said: Array = person.host_say(str(m.get("text", "")), m.get("reply_to", null))
		var reply2 = {"type": "said", "ok": said[0], "guarded": said[2] if said[2] != "" else null}
		reply2["text" if said[0] else "error"] = said[1]
		_send_text(s, reply2)
	else:
		var who: String = s.name
		s.name = ""
		_release(who)
		_send_text(s, {"type": "released", "name": who})


## A session's budget: messages (a visitor's or an unknown connection's 250 a second, up to
## 500 at once: the visit client sends ~70 a second while its owner talks; the being's, a
## host's or the owner's 2000, up to 4000; a binary frame costs a tenth), or a visitor's
## sound in bytes (128 KB a second, up to 512 KB at once).
##
## A token bucket: the allowance refills with the time since the last message and is spent
## by each one; false when it has run out (a message over budget closes the session, sound
## over budget is dropped).
func _spend(s, cost: float, sound: bool = false) -> bool:
	var now := Time.get_ticks_msec()
	var seconds := float(now - s.at) * 0.001
	s.at = now
	var rate := 2000.0 if s.trusted else 250.0
	var burst := 4000.0 if s.trusted else 500.0
	s.allowance = minf(burst, s.allowance + seconds * rate)
	s.sound_allowance = minf(512.0 * 1024.0, s.sound_allowance + seconds * 128.0 * 1024.0)
	if sound:
		if s.sound_allowance < cost:
			return false
		s.sound_allowance -= cost
		return true
	if s.allowance < cost:
		return false
	s.allowance -= cost
	return true


## A binary frame: a visitor's piece of voice (announced by an "audio" message), heard at
## once by the beings that listen and kept for transcription (at most the last minute at 16
## kHz). Sound past its budget is dropped. A session on a call or sharing a screen sends its
## pictures and sound instead (_call_bytes, _share_bytes).
func _binary(s, packet: PackedByteArray) -> void:
	if s.calling != "":
		_call_bytes(s, packet)
		return
	if s.sharing != "":
		_share_bytes(s, packet)
		return
	if s.kind != "visitor" or not s.expect_audio:
		return
	s.expect_audio = false
	if not _spend(s, float(packet.size()), true):
		return                               # more sound than a voice makes: dropped
	s.audio_buffer.append_array(packet)
	if s.audio_buffer.size() > 16000 * 2 * 60:
		s.audio_buffer = s.audio_buffer.slice(s.audio_buffer.size() - 16000 * 2 * 60)
	world.deliver_audio(s.name, packet, s.audio_rate)


# ------------------------------------------------------------- a shared screen --
## A "share" message: start (the owner's admin token, or a listed visitor's own join token;
## never a guest, never without a token), or stop. Answered {"type": "share", ...}.
func _share(s, m: Dictionary) -> void:
	var op := str(m.get("op", "start"))
	if op == "stop":
		var ended = world.activities.share_stop(s.sharing, "stopped") if s.sharing != "" else null
		s.sharing = ""
		_send_text(s, {"type": "share", "ok": true, "ended": ended})
		return
	if op != "start":
		_send_text(s, {"type": "share", "ok": false, "error": "unknown share op " + op})
		return
	var token := str(m.get("token", "")) if m.get("token", null) != null else ""
	var verdict: Dictionary = {"error": "sharing a screen wants your join token (the owner's, or a visitor's own)"}
	if token.strip_edges() != "":
		verdict = join.admit("visitor", str(m.get("name", "")), token)
	if verdict.has("error") or bool(verdict.get("guest", false)):
		s.failures += 1
		_send_text(s, {"type": "share", "ok": false, "refused": "token",
			"error": str(verdict.get("error", "sharing a screen wants your join token"))})
		return
	var who := str(verdict["name"])
	if s.sharing != "" and s.sharing != who:
		world.activities.share_stop(s.sharing, "stopped")
	var rate := int(_number(m.get("rate", 16000), 16000.0))
	var r: Dictionary = world.activities.share_start(who, str(m.get("screen", "tv")), rate)
	if r.get("ok", false):
		s.sharing = who
		s.share_at = Time.get_ticks_msec()
	r["type"] = "share"
	_send_text(s, r)


## A binary frame of a session that shares a screen: b"F" + a picture, b"A" + a piece of its
## sound, within the share's own budget of bytes (2 MB a second, 4 MB at once: screen_share.py
## BUDGET); past it the session is closed.
func _share_bytes(s, packet: PackedByteArray) -> void:
	var now := Time.get_ticks_msec()
	s.share_allowance = minf(4.0 * 1024.0 * 1024.0, s.share_allowance + float(now - s.share_at) * 0.001 * 2.0 * 1024.0 * 1024.0)
	s.share_at = now
	if s.share_allowance < packet.size():
		_close(s, 1008, "too much at once")
		return
	s.share_allowance -= packet.size()
	var why := "a shared screen's message is b'F' + a picture or b'A' + its sound"
	if packet.size() > 0 and packet[0] == 70:
		why = world.activities.share_frame(s.sharing, packet.slice(1))
	elif packet.size() > 0 and packet[0] == 65:
		why = world.activities.share_audio(s.sharing, packet.slice(1))
	if why != "":
		_send_text(s, {"type": "share", "ok": false, "error": why})


# --------------------------------------------------------------- a video call --
## A "call" message (video_call.gd): listen, start, answer and decline want the owner's admin
## token or a listed visitor's own join token, never a guest's; the being's ring reaches the owner,
## and listed visitors only when the owner allows it; stop ends this session's call.
func _call(s, m: Dictionary) -> void:
	var calls = world.activities.calls if world.activities != null else null
	var op := str(m.get("op", "start"))
	if calls == null:
		_send_text(s, {"type": "call", "ok": false, "error": "no tablet here"})
		return
	if op == "stop":
		var ended = calls.stop(s.calling, "stopped") if s.calling != "" else null
		s.calling = ""
		_send_text(s, {"type": "call", "ok": true, "ended": ended})
		return
	if not op in ["listen", "start", "answer", "decline"]:
		_send_text(s, {"type": "call", "ok": false, "error": "unknown call op " + op})
		return
	var token := str(m.get("token", "")) if m.get("token", null) != null else ""
	var verdict: Dictionary = {"error": "a call wants your join token (the owner's, or a visitor's own)"}
	if token.strip_edges() != "":
		verdict = join.admit("visitor", str(m.get("name", "")), token)
	if verdict.has("error") or bool(verdict.get("guest", false)):
		s.failures += 1
		_send_text(s, {"type": "call", "ok": false, "refused": "token",
			"error": str(verdict.get("error", "a call wants your join token"))})
		return
	var who := str(verdict["name"])
	var owner: bool = join.is_admin(token)
	if op == "listen":
		if not calls.may_ring(who, owner):
			_send_text(s, {"type": "call", "ok": false, "error": "the owner has not let the being ring visitors"})
			return
		s.listening = who
		s.listen_owner = owner
		var said: Dictionary = calls.snapshot() if owner else calls.told()
		said.merge({"type": "call", "ok": true, "listening": who}, true)
		_send_text(s, said)
		return
	if (op == "answer" or op == "decline" or calls.ring != null) and not calls.may_ring(who, owner):
		_send_text(s, {"type": "call", "ok": false, "error": "the tablet rings the owner"})
		return
	if op == "decline":
		var r: Dictionary = calls.decline()
		r["type"] = "call"
		_send_text(s, r)
		return
	if s.sharing != "":
		_send_text(s, {"type": "call", "ok": false, "error": "this connection shares a screen: call from another"})
		return
	var rate := int(_number(m.get("rate", 16000), 16000.0))
	var reply: Dictionary = calls.answer(who, rate) if op == "answer" else calls.start(who, rate, str(m.get("being", "")))
	if reply.get("ok", false):
		s.calling = who
		s.share_at = Time.get_ticks_msec()
	reply["type"] = "call"
	_send_text(s, reply)


## A binary frame of a session on a call: b"F" + a picture of the caller, b"A" + their voice,
## within the share's budget of bytes (2 MB a second, 4 MB at once); past it the session is closed.
func _call_bytes(s, packet: PackedByteArray) -> void:
	var now := Time.get_ticks_msec()
	s.share_allowance = minf(4.0 * 1024.0 * 1024.0, s.share_allowance + float(now - s.share_at) * 0.001 * 2.0 * 1024.0 * 1024.0)
	s.share_at = now
	if s.share_allowance < packet.size():
		_close(s, 1008, "too much at once")
		return
	s.share_allowance -= packet.size()
	var calls = world.activities.calls
	var why := "a call's message is b'F' + a picture or b'A' + its sound"
	if packet.size() > 0 and packet[0] == 70:
		why = calls.frame(s.calling, packet.slice(1))
	elif packet.size() > 0 and packet[0] == 65:
		why = calls.audio(s.calling, packet.slice(1))
	if why != "":
		_send_text(s, {"type": "call", "ok": false, "error": why})


## After each tick: the tablet's rings to those listening who may be rung, the end of a call the
## world ended to its caller, the caller's utterances to the ASR host (as a visitor's, under
## "call:<who>": ``_transcribe``), the being's words and voice, and (5 a second) a JPEG of its
## newest view. Nothing of it is kept.
func _call_out() -> void:
	if world.activities == null:
		return
	var calls = world.activities.calls
	for u in calls.take_utterances():
		_transcribe(CALLER + str(u[0]), u[1], int(u[2]))
	for notice in calls.take_notices():
		var message := {"type": "call"}
		if notice[0] == "ended" and calls.call != null and str(calls.call["who"]) == str(notice[1]["with"]):
			continue                           # they called again since: that end is not this call's
		if notice[0] == "ended":
			message["ok"] = true
			message["ended"] = notice[1]
		else:
			message["ring"] = notice[1] if notice[0] == "ring" else null
			if notice[0] != "ring":
				message["why"] = notice[1]
		for s in sessions:
			if notice[0] == "ended" and s.calling == str(notice[1]["with"]):
				s.calling = ""
				_send_text(s, message)
			elif notice[0] != "ended" and s.listening != "" and calls.may_ring(s.listening, s.listen_owner):
				_send_text(s, message)
	if calls.call == null:
		return
	var caller = null
	for s in sessions:
		if s.calling == calls.call["who"] and s.ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
			caller = s
	if caller == null:
		return
	for item in calls.call["out"]:
		if item[0] == "said":
			_send_text(caller, {"type": "call", "said": item[1]})
		else:
			var voice := PackedByteArray([65, 0, 0, 0, 0])
			voice.encode_u32(1, int(item[1][1]))
			voice.append_array(item[1][0])
			caller.ws.put_packet(voice)
	calls.call["out"] = []
	if calls.last_view != null and calls.eye_due():
		var size: int = int(calls.last_view[1])
		var image := Image.create_from_data(size, size, false, Image.FORMAT_RGB8, calls.last_view[0])
		if size > 320:
			image.resize(320, 320, Image.INTERPOLATE_BILINEAR)
		var eyes := PackedByteArray([86])
		eyes.append_array(image.save_jpg_to_buffer(0.7))
		caller.ws.put_packet(eyes)


# ------------------------------------------------------------------ hosting --
## A person-runner takes one of the people: the owner's admin token only.
##
## It is sent the person's card, goals, the rule about what they are, the hosting settings,
## the places and rooms they may name, and what they can do; the person's routine stops
## while they are hosted. A connection hosts one person: one that hosted someone else
## gives them back to their routine.
func _host(s, m: Dictionary) -> void:
	if not join.is_admin(str(m.get("token", ""))):
		s.failures += 1
		_send_text(s, {"type": "error", "error": "hosting people wants the admin token", "refused": "token"})
		return
	s.trusted = true
	var who = str(m.get("name", "")).left(40)
	var a = world.agent(who)
	if a == null or a.kind != "person" or a.controller == null:
		_send_text(s, {"type": "error", "error": "%s is not one of the people of the house" % who})
		return
	for other in sessions:
		if other != s and other.kind == "host" and other.name == who and other.ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
			other.name = ""                  # the newer runner takes the person over
			_close(other, 1000, "taken over")
	var before: String = s.name if s.kind == "host" else ""
	s.kind = "host"
	s.name = who
	s.every = clampi(int(m.get("every", People.host_settings().get("perceive_every_ticks", 5))), 1, 50)
	s.last_perceived = -1000000
	a.controller.host(true)
	if before != "" and before != who:
		_release(before)                     # a connection hosts one person: the one it had goes back
	var places = {}
	for z in world.layout.zones:
		places[str(z["name"])] = true
	for fid in world.furniture:
		places[str(fid)] = true
	for wp in world.layout.waypoints:
		if not People.HIDDEN_PLACES.has(wp):
			places[str(wp)] = true
	var names = places.keys()
	names.sort()
	var rooms = []
	for z in world.layout.zones:
		rooms.append({"name": z["name"], "rect": z["rect"]})
	var doings = {}
	var plans: Dictionary = People.plans()
	for k in plans:
		doings[k] = str(plans[k].get("doing", ""))
	var card: Dictionary = People.card(who).duplicate(true)
	card["role"] = load("res://scripts/household_days.gd").role(card)    # "{where}": Oslo, Norway
	_send_text(s, {"type": "hosted", "name": who, "id": a.id, "card": card, "goals": People.goals(),
		"nature": {"deflection": People.nature()["deflection"], "rule": People.nature()["rule"]},
		"host": People.host_settings(), "places": names, "rooms": rooms, "doings": doings,
		"tick_seconds": C.TICK_SECONDS, "world": "realistic"})


## The person goes back to their routine and the templates, unless another runner hosts them
## now.
func _release(who: String) -> void:
	for other in sessions:
		if other.kind == "host" and other.name == who and other.ws.get_ready_state() == WebSocketPeer.STATE_OPEN:
			return                           # someone else hosts them now
	var a = world.agent(who)
	if a != null and a.controller != null:
		a.controller.host(false)


# ------------------------------------------------------------------- admin --
## An admin message: "hello" for anyone, everything else with the admin token (or the
## being's token for what BEING_MAY lets it do). The reply has the message's type and id; an
## unknown type is an error. These are the evaluator's and the owner's: scenarios and their
## results, questions to the people, advancing the clock, snapshots, the household and its
## modes, setting the time, the log, marks, mirrors, needs, placing bodies, the remote and
## the catalogue.
func _admin(s, t: String, m: Dictionary) -> void:
	var reply = {"type": t, "id": m.get("id", null)}
	if t != "hello" and not join.is_admin(str(m.get("token", ""))) and not join.being_may(t, m):
		s.failures += 1
		reply["type"] = "error"
		reply["error"] = "this world wants an admin token"
		reply["refused"] = "token"
		_send_text(s, reply)
		return
	if t != "hello":
		s.trusted = true
	match t:
		"hello":
			reply["world"] = "realistic"
			reply["protocol"] = C.PROTOCOL
			reply["api"] = C.API_VERSION
			reply["tick_seconds"] = C.TICK_SECONDS
			reply["pace"] = pace
			reply["rendering"] = world.eyes_enabled
			reply["scenarios"] = Scenarios.NAMES
			reply["engine"] = Engine.get_version_info().get("string", "")
			reply["household_modes"] = People.household_status(world)
			reply["asr"] = asr_state
			reply["voices"] = world.voices.status() if world.voices != null else {"state": "off"}
			reply["house"] = House.info(world)      # which house, and today's variation (docs/houses.md)
			# When the house was last kept (--house-state: scripts/house_state.gd), never where.
			reply["house_state"] = world.house_state.status() if world.house_state != null else {"state": "off"}
		"house":
			reply["house"] = House.info(world)
			reply["history"] = world.house.get("history", [])
		"scenario":
			var options = m.get("options", {})
			if typeof(options) != TYPE_DICTIONARY:
				options = {}
			var r = Scenarios.start(world, str(m.get("name", "")), options)
			if r is Dictionary:
				reply["result"] = r
			else:
				runner = r
				reply["result"] = runner.result
		"scenario_result":
			reply["result"] = runner.result if runner != null else {}
			reply["done"] = runner.done if runner != null else true
			# What the scenario has counted so far (its measures are set when it ends).
			reply["so_far"] = runner.m.duplicate() if runner != null else {}
		"ask":
			reply["text"] = world.ask(str(m.get("person", "")), str(m.get("question", "")), str(m.get("asker", "")))
		"advance":
			var n = int(round(float(m.get("seconds", 0.0)) / C.TICK_SECONDS))
			for i in clampi(n, 0, 200000):
				world.step()
				if runner != null:
					runner.update(world)
			reply["tick"] = world.tick
		"snapshot":
			reply["state"] = world.snapshot()
		"household":
			reply["household"] = People.data()
			var people = []
			for p in world.people.values():
				people.append({"name": p.agent.name, "id": p.agent.id, "height": p.agent.height,
					"color": [p.agent.color.r, p.agent.color.g, p.agent.color.b], "present": p.agent.present,
					"routine": p.routine, "doing": p.doing, "hosted": p.hosted, "asleep": p.agent.asleep,
					"posture": p.agent.posture, "seat": p.agent.seat, "scripted": p.scripted,
					"mode": p.mode, "room": p.mode_room if p.mode_room != "" else null,
					"zone": world.layout.zone_at(Vector2(p.agent.x, p.agent.y)) if p.agent.present else "away"})
			reply["people"] = people
			reply["guarded"] = People.guard_log.slice(maxi(0, People.guard_log.size() - 50))
			reply["household_modes"] = People.household_status(world)
			reply["spots"] = world.household_spots.report()     # what the routines' spots are in this house
		"household_mode":
			var r: Dictionary = People.household_mode(world, m)
			if r.has("error"):
				reply["type"] = "error"
				reply["error"] = r["error"]
			else:
				reply.merge(r, true)
		"set_time":
			world.set_time(float(m.get("hours", 7.0)), int(m.get("day", -1)))
			reply["clock"] = world.clock()
		"log":
			var since = int(m.get("since", 0))
			var out = []
			for e in world.log_entries:
				if e[0] >= since:
					out.append(e)
			reply["entries"] = out.slice(maxi(0, out.size() - 5000))
		"say_as":
			reply["ok"] = world.say(str(m.get("name", "")), str(m.get("text", "")))
		"mark":
			reply["ok"] = world.mark(str(m.get("name", "")), str(m.get("text", "red spot")), str(m.get("place", "forehead")),
				bool(m.get("visible", true))) != null
		"cover_mirror":
			world.cover_mirror(bool(m.get("covered", true)))
			reply["ok"] = true
		"press":
			# API 3: push or squeeze a being (a protocol, a test): felt as touch or pain.
			reply["pain"] = world.press(str(m.get("name", "")), str(m.get("part", "arm")), float(m.get("force", 20.0)),
				str(m.get("other", "")), bool(m.get("impact", false)))
		"needs":
			var values = m.get("values", {})
			reply["needs"] = world.set_needs(str(m.get("name", "")), values if typeof(values) == TYPE_DICTIONARY else {})
		"place":
			var who = world.agent(str(m.get("name", "")))
			if who != null:
				world.place_agent(who.name, float(m.get("x", who.x)), float(m.get("y", who.y)), m.get("heading", null))
			reply["ok"] = who != null
		"control":
			reply.merge(world.activities.control(str(m.get("op", "")), str(m.get("player", "tv")), m.get("item", null),
				m.get("seconds", null), m.get("volume", null), null), true)
		"house_state":
			# The house kept across restarts: where, when last, what was restored and skipped, what a
			# save costs; "op": "save" keeps it now (house_state.gd).
			if world.house_state == null:
				reply["type"] = "error"
				reply["error"] = "this world runs without --house-state"
			else:
				var kept: String = world.house_state.save() if str(m.get("op", "status")) == "save" else ""
				reply.merge(world.house_state.status(true), true)
				reply["ok"] = kept == ""
		"snapshots":
			if not world.has_node("Snapshots"):
				reply["error"] = "this world runs without --snapshots"
			else:
				# The being's token is bounded in what it begins (snapshots.gd); a refusal is an error.
				var r: Dictionary = world.get_node("Snapshots").admin(m, not join.is_admin(str(m.get("token", ""))))
				reply.merge(r, true)
				if r.has("error"):
					reply["type"] = "error"
		"catalogue":
			var items = []
			for item in world.activities.library.items:
				if m.get("of_kind", null) == null or str(item["kind"]) == str(m.get("of_kind")):
					items.append(item)
			reply["items"] = items
		_:
			reply["type"] = "error"
			reply["error"] = "unknown message type %s" % t
	_send_text(s, reply)


# -------------------------------------------------------------- the owner's voice --
## PCM16 mono sound in a WAV file's bytes, as a transcription endpoint takes it.
static func wav(pcm: PackedByteArray, rate: int) -> PackedByteArray:
	var b = StreamPeerBuffer.new()
	b.big_endian = false
	b.put_data("RIFF".to_ascii_buffer())
	b.put_u32(36 + pcm.size())
	b.put_data("WAVEfmt ".to_ascii_buffer())
	b.put_u32(16)
	b.put_u16(1)
	b.put_u16(1)
	b.put_u32(rate)
	b.put_u32(rate * 2)
	b.put_u16(2)
	b.put_u16(16)
	b.put_data("data".to_ascii_buffer())
	b.put_u32(pcm.size())
	b.put_data(pcm)
	return b.data_array


## An OpenAI-compatible transcription endpoint (python -m world.asr_host on the GPU PC;
## faster-whisper-server, speaches, ...): the words become speech in the world, heard
## like any voice, marked as speech with how sure the host was ("confidence", when it
## says: another server's verbose_json has none, and the line then carries none). The
## host has already dropped what it judged silence or a repetition loop. A caller's words
## ("call:<who>") are said from the tablet instead (video_call.gd words).
##
## The utterance waits behind the speaker's earlier ones (at most ASR_WAITING; one more is
## heard as sound only) and is sent when they are done (``_transcribe_next``); the world
## goes on meanwhile, and the words, when they come, are said by the speaker at their next
## tick, in the order they were said.
func _transcribe(speaker: String, pcm: PackedByteArray, rate: int) -> void:
	if asr_url == "":
		return
	var queue: Array = _asr_waiting.get_or_add(speaker, [])
	if queue.size() >= ASR_WAITING:
		print("ASR: %s talks faster than %s transcribes: an utterance was heard as sound only" % [speaker, asr_url])
		return
	queue.append([pcm, rate])
	if not _asr_busy.has(speaker):
		_transcribe_next(speaker)


## Sends the speaker's oldest waiting utterance to the ASR host; when its answer comes (or
## the request fails, or cannot be made) the words go to the speaker's session and the next
## one is sent. With none waiting, the speaker is no longer busy.
func _transcribe_next(speaker: String) -> void:
	var queue: Array = _asr_waiting.get(speaker, [])
	if queue.is_empty():
		_asr_waiting.erase(speaker)
		_asr_busy.erase(speaker)
		return
	_asr_busy[speaker] = true
	var item: Array = queue.pop_front()
	var boundary = "----hbp%d" % Time.get_ticks_usec()
	var body = PackedByteArray()
	body.append_array(("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n" % boundary).to_utf8_buffer())
	body.append_array(wav(item[0], int(item[1])))
	body.append_array(("\r\n--%s\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1" % boundary).to_utf8_buffer())
	body.append_array(("\r\n--%s\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n--%s--\r\n" % [boundary, boundary]).to_utf8_buffer())
	var http = HTTPRequest.new()
	http.timeout = 30.0
	add_child(http)
	Address.prepare(http, asr_target)
	http.request_completed.connect(func(result: int, code: int, _h, data: PackedByteArray):
		if result == HTTPRequest.RESULT_SUCCESS and code >= 200 and code < 300:
			var parsed = JSON.parse_string(data.get_string_from_utf8())
			var line := {"text": "", "source": "speech"}
			if typeof(parsed) == TYPE_DICTIONARY:
				line["text"] = str(parsed.get("text", "")).strip_edges().left(300)
				var sure = parsed.get("confidence", null)
				if typeof(sure) in [TYPE_INT, TYPE_FLOAT] and is_finite(float(sure)):
					line["confidence"] = snappedf(clampf(float(sure), 0.0, 1.0), 0.001)
			if line["text"] != "" and speaker.begins_with(CALLER) and world.activities != null:
				world.activities.calls.words(speaker.trim_prefix(CALLER), line)   # from the tablet
			elif line["text"] != "":
				for s in sessions:
					if s.name == speaker and s.say.size() < VISITOR_SAYS:
						s.say.append(line)
					elif s.name == speaker:
						print("ASR: %s has %d lines waiting to be said: one recognised was dropped" % [speaker, s.say.size()])
		else:
			print("ASR: %s did not answer (result %d, HTTP %d): %s was heard as sound only" % [asr_url, result, code, speaker])
		http.queue_free()
		_transcribe_next(speaker))
	var headers := PackedStringArray(["Content-Type: multipart/form-data; boundary=" + boundary])
	headers.append_array(asr_target.get("headers", PackedStringArray()))
	var err := http.request_raw(str(asr_target.get("url", asr_url)).trim_suffix("/") + "/audio/transcriptions", headers,
		HTTPClient.METHOD_POST, body)
	if err != OK:
		print("ASR: cannot ask %s (error %d): %s was heard as sound only" % [asr_url, err, speaker])
		http.queue_free()
		_transcribe_next.call_deferred(speaker)
