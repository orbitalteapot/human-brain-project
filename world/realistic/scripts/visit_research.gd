# The researcher's side of a visit: research sessions, markers and notes written to the
# entity's research record through the life's research API (docs/research/contract.md,
# section 3), and the observer panel, its inner state once a second. How a researcher
# visits: docs/research/visiting.md.
#
#   F2         the observer panel on / off (never with --blind)
#   F3         begin a session (type its title, Enter; Esc cancels)
#   F4         end the open session (F4 again within 3 s to confirm)
#   F5         a marker: then 1-9 for a label of --marker-labels, 0 or Enter to type one
#   F6         a note (type it, Enter)
#
# Options: --research http://spark:8080 --research-token-file PATH (or --research-token)
#   --research-with "Anna,Ben:guest" (more participants; role researcher unless named)
#   --protocol NAME  --no-learn  --marker-labels "mark placed,looked at mirror"  --observer
#   --blind (no observer panel; the session is begun with meta.blind)
#   Scripted, from the moment the visit joins the world: --research-begin "title",
#   --research-mark "label" (repeatable; each waits --research-mark-after seconds, the
#   nearest one before it on the command line), --research-end (--research-end-after S).
#
# Every call is an HTTPRequest: the visit never waits for one. Writes go one at a time,
# in order (a session begins before its markers). The token is sent only in the
# Authorization header, to the research address checked against the home network (the
# ranges of minds.gd home_address; a name resolved once and its address used from then on:
# address.gd for_home), with no redirects; it is never shown or logged.
#
# The welfare pause: after a welfare rule ended a session for sustained pain or distress,
# no session may begin until after the entity's next night, and the API answers a begin
# with 423 and the reason in words. The visit shows those words in the talk log and on the
# HUD (the session line says PAUSED, the full reason under it) until a session begins; F3
# tries again (the owner may have lifted it).
extends Node

const Address = preload("res://scripts/address.gd")

const POLL_SECONDS := 1.0
const FEED_SECONDS := 8.0
const FEED_CHARS := 78
const ERROR_SECONDS := 15.0
const CONFIRM_END_SECONDS := 3.0
const ORANGE := Color(0.90, 0.62, 0.0)          # Okabe-Ito: errors, and valence below zero
const BLUE := Color(0.0, 0.45, 0.70)             # valence above zero
const SKY := Color(0.34, 0.71, 0.91)             # every other bar

var visit
var on := false                    # research mode is on (a home-network address and a token)
var base := ""                     # https://spark:8080
var _tls: TLSOptions = null        # the door's own certificate trusted (--research-cert), or the system's
var _target := {}                  # where calls go (address.gd's for_http): a short name, by its address
var blind := false
var learn := true
var protocol := ""
var participants: Array = []       # [{"name", "role"}]
var labels: Array = []             # the marker palette
var session_id := ""
var session_started := 0.0         # Unix seconds
var paused := ""                   # the welfare pause in the API's words, while a begin is refused (423)
var _token := ""
var _write: HTTPRequest
var _poll: HTTPRequest
var _queue: Array = []             # [{"method", "path", "body", "what", "done"}]
var _busy := false
var _polling := false
var _next_poll := 0.0
var _poll_error := ""
var _script: Array = []            # scripted steps after the session began: marks, then the end
var _script_at := -1.0
var _scripted_begun := false
var _end_armed_until := 0.0
var _palette_open := false
var _entry_for := ""               # "title" | "label" | "note"
var _feed: Array = []              # [[text, until, is_error]]
var _hud: Label
var _feed_label: RichTextLabel
var _palette: Label
var _prompt: Label
var _entry: LineEdit
var _notice: Label                 # the welfare pause in full, under the session line
var panel: ObserverPanel


## Turns research mode on, if it may be: the address must be http(s) and on the home network
## (a short name is resolved once here and its address checked too), and a token must be
## given. It reads the session's options (participants, marker labels, protocol, learn,
## blind), makes the two request nodes (writes, and the observer's polls), takes the
## scripted steps from the command line, and asks the API for its sessions, taking up one
## this researcher left open. Otherwise it says why research mode is off.
func setup(the_visit, options: Dictionary) -> void:
	visit = the_visit
	name = "Research"
	_make_ui()
	base = str(options.get("research", "")).strip_edges().trim_suffix("/")
	if not base.contains("://"):
		base = "http://" + base
	var scheme := base.get_slice("://", 0).to_lower()
	if scheme != "http" and scheme != "https":
		_refuse("research: %s is not an http address: research mode is off" % base)
		return
	# The name is resolved once, here, every address it has is checked, and the calls go to
	# that address with the name in their Host header (address.gd for_home): a name made to
	# resolve elsewhere after the check never takes the token off the home network (and
	# Godot's HTTP client takes no host shorter than four letters, http://vm:8080, at all).
	_target = Address.for_home(base)
	var why := str(_target["error"])
	if why.contains("not on the home network"):
		_refuse("research: %s is not on the home network: refused, research mode is off (%s)" % [base, why])
		return
	if why != "":
		_refuse("research: %s: %s: research mode is off" % [base, why])
		return
	_token = str(options.get("research_token", "")) if options.get("research_token", true) is String else ""
	if _token == "" and options.has("research_token_file"):
		var path := str(options["research_token_file"])
		var f := FileAccess.open(path, FileAccess.READ)
		if f == null:
			_refuse("research: cannot read the token file %s: research mode is off" % path)
			return
		_token = f.get_as_text().strip_edges()
	if _token == "":
		_refuse("research: no token (give --research-token-file with a copy of research/.token): research mode is off")
		return
	# The door serves the life's page over TLS with the owner's own certificate (./hbp up makes it):
	# --research-cert PATH is a copy of it, trusted for these calls alone.
	if scheme == "https" and options.has("research_cert"):
		var cert := X509Certificate.new()
		if cert.load(str(options["research_cert"])) != OK:
			_refuse("research: cannot read the door's certificate %s: research mode is off" % options["research_cert"])
			return
		_tls = TLSOptions.client(cert)
	on = true
	blind = options.has("blind")
	learn = not options.has("no_learn")
	protocol = str(options.get("protocol", "")) if options.get("protocol", true) is String else ""
	participants = [{"name": visit.my_name, "role": "researcher"}]
	if options.get("research_with", true) is String:
		for item in str(options["research_with"]).split(",", false):
			var parts := item.split(":", true, 1)
			var who := parts[0].strip_edges()
			if who != "" and who != visit.my_name:
				participants.append({"name": who, "role": parts[1].strip_edges() if parts.size() > 1 else "researcher"})
	if options.get("marker_labels", true) is String:
		for label in str(options["marker_labels"]).split(",", false):
			if label.strip_edges() != "" and labels.size() < 9:
				labels.append(label.strip_edges())
	_write = _request_node(8.0)
	_write.request_completed.connect(_on_written)
	_poll = _request_node(3.0)
	_poll.request_completed.connect(_on_polled)
	for node in [_write, _poll]:
		Address.prepare(node, _target)
	_script = scripted_steps(OS.get_cmdline_user_args(), options)
	panel.visible = options.has("observer") and not blind
	_hud.visible = true
	_feed_label.visible = true
	_call("GET", "/api/research/sessions", null, "the research API", _on_sessions)
	visit._log("[i]research mode: %s as %s%s%s[/i]" % [base, visit.my_name, " (blind)" if blind else "",
		"" if learn else ", sessions not learned from"])


## Research mode off, and the reason in the talk log.
func _refuse(text: String) -> void:
	on = false
	visit._log("[color=orange]%s[/color]" % text)


## An HTTPRequest of its own, with a timeout and no redirects followed.
func _request_node(seconds: float) -> HTTPRequest:
	var h := HTTPRequest.new()
	h.timeout = seconds
	h.max_redirects = 0              # a call goes where it was checked to go, or nowhere
	if _tls != null:
		h.set_tls_options(_tls)
	add_child(h)
	return h


## The scripted marks in command-line order (main.gd's parse keeps only the last of a
## repeated option), each with its wait: the nearest --research-mark-after before it,
## else the first one given, else 1 s; then the end, if asked.
static func scripted_steps(argv: PackedStringArray, options: Dictionary) -> Array:
	var steps := []
	var wait = null
	var first_wait = null
	var i := 0
	while i < argv.size():
		var a := argv[i]
		var key := ""
		var value = null
		if a.begins_with("--"):
			key = a.substr(2)
			if key.contains("="):
				value = key.split("=", true, 1)[1]
				key = key.split("=", true, 1)[0]
			elif i + 1 < argv.size() and not argv[i + 1].begins_with("--"):
				value = argv[i + 1]
				i += 1
			key = key.replace("-", "_")
		if key == "research_mark_after" and value != null:
			wait = maxf(float(value), 0.0)
			if first_wait == null:
				first_wait = wait
		elif key == "research_mark" and value != null and str(value).strip_edges() != "":
			steps.append({"kind": "mark", "label": str(value).strip_edges(), "wait": wait})
		i += 1
	for step in steps:
		if step["wait"] == null:
			step["wait"] = first_wait if first_wait != null else 1.0
	if options.has("research_end"):
		steps.append({"kind": "end", "wait": maxf(float(options.get("research_end_after", 1.0)), 0.0)})
	return steps


# ------------------------------------------------------------------ the calls --
## ``check``, when given, is asked just before the call is sent: "" to send it, or why not.
##
## A call to the research API, queued behind the others and sent in order: a write's
## ``done`` gets the parsed answer, ``failed`` runs when it fails.
func _call(method: String, path: String, body, what: String, done: Callable, failed := Callable(),
		check := Callable()) -> void:
	_queue.append({"method": method, "path": path, "body": body, "what": what, "done": done, "failed": failed,
		"check": check})
	_pump()


## The headers every call carries: the token (in the Authorization header only), JSON both
## ways, and the Host header a short name needs.
func _headers() -> PackedStringArray:
	var out := PackedStringArray(["Authorization: Bearer " + _token, "Content-Type: application/json",
		"Accept: application/json"])
	out.append_array(_target.get("headers", PackedStringArray()))
	return out


## Sends the next queued call when none is under way; a call its check refuses, or that
## cannot be made, is dropped with the reason said, and the next one is tried.
func _pump() -> void:
	while not _busy and not _queue.is_empty():
		var c: Dictionary = _queue[0]
		var why := str((c["check"] as Callable).call()) if (c["check"] as Callable).is_valid() else ""
		var err := OK
		if why == "":
			var method := HTTPClient.METHOD_POST if c["method"] == "POST" else HTTPClient.METHOD_GET
			var data := JSON.stringify(c["body"]) if c["body"] != null else ""
			err = _write.request(str(_target.get("url", base)) + str(c["path"]), _headers(), method, data)
			if err == OK:
				_busy = true
				return
			why = "the call could not be made (error %d)" % err
		_queue.pop_front()
		_error("%s: %s" % [c["what"], why])
		if (c["failed"] as Callable).is_valid():
			(c["failed"] as Callable).call()


## A write's answer: its ``done`` with the parsed JSON, or the problem said (a 423 is the
## welfare pause, kept on the HUD) and its ``failed``; then the next call goes.
func _on_written(result: int, code: int, _headers_in: PackedStringArray, body: PackedByteArray) -> void:
	_busy = false
	var c: Dictionary = _queue.pop_front() if not _queue.is_empty() else {}
	var problem := _problem(result, code, body)
	if problem != "":
		if result == HTTPRequest.RESULT_SUCCESS and code == 423:
			_pause(str(c.get("what", "research")), pause_message(body.get_string_from_utf8()))
		else:
			_error("%s: %s" % [c.get("what", "research"), problem])
		if c.has("failed") and (c["failed"] as Callable).is_valid():
			(c["failed"] as Callable).call()
	elif c.has("done"):
		(c["done"] as Callable).call(_json(body.get_string_from_utf8()))
	_pump()


## What went wrong, plainly; "" when nothing did.
func _problem(result: int, code: int, body: PackedByteArray) -> String:
	if result != HTTPRequest.RESULT_SUCCESS:
		var words := {HTTPRequest.RESULT_CANT_CONNECT: "cannot connect", HTTPRequest.RESULT_CANT_RESOLVE: "cannot resolve the name",
			HTTPRequest.RESULT_CONNECTION_ERROR: "the connection failed", HTTPRequest.RESULT_TIMEOUT: "no answer in time",
			HTTPRequest.RESULT_REDIRECT_LIMIT_REACHED: "it answered with a redirect (not followed)",
			HTTPRequest.RESULT_TLS_HANDSHAKE_ERROR: "the TLS handshake failed"}
		return "%s (%s)" % [words.get(result, "the request failed (%d)" % result), base]
	if code >= 200 and code < 300:
		return "" if _json(body.get_string_from_utf8()) != null else "the answer is not JSON"
	var said := body.get_string_from_utf8().strip_edges()
	var answer = _json(said)
	if typeof(answer) == TYPE_DICTIONARY and answer.has("error"):
		said = str(answer["error"])
	elif typeof(answer) == TYPE_DICTIONARY and answer.has("detail"):
		said = str(answer["detail"])
	var meaning := {401: "the token was refused", 403: "refused", 404: "not found", 400: "the request was refused",
		423: "research is paused for its welfare"}
	return "HTTP %d, %s: %s" % [code, meaning.get(code, "an error"), _scrub(said.left(160))]


## The welfare pause in the API's own words: its 423 answers {"error", "paused": {"seq",
## "t", "rule", "sessions", "message"}} (docs/research/contract.md, section 3).
static func pause_message(text: String) -> String:
	var answer = _json(text)
	if typeof(answer) == TYPE_DICTIONARY:
		var pause = answer.get("paused", null)
		if typeof(pause) == TYPE_DICTIONARY and str(pause.get("message", "")).strip_edges() != "":
			return str(pause["message"]).strip_edges()
		if str(answer.get("error", "")).strip_edges() != "":
			return str(answer["error"]).strip_edges()
	return "A welfare rule ended a research session: no session may begin until after its next night."


## Said in the talk log and kept on the HUD until a session begins.
func _pause(what: String, message: String) -> void:
	paused = _scrub(message).left(600)
	_feed.append(["%s refused: research is paused for its welfare" % what, _now() + ERROR_SECONDS, true])
	visit._log("[color=orange]research paused: %s refused. %s[/color]" % [what, paused])


static func _json(text: String):
	var j := JSON.new()
	return j.data if j.parse(text) == OK else null


func _scrub(text: String) -> String:
	return text.replace(_token, "[token]") if _token != "" else text


# ------------------------------------------------------------------ sessions --
## The API answers; a session this researcher left open (the client closed) is taken up.
func _on_sessions(answer) -> void:
	if typeof(answer) != TYPE_ARRAY:
		return
	var open_count := 0
	var mine := {}
	for info in answer:
		if typeof(info) != TYPE_DICTIONARY or info.get("ended", null):
			continue
		open_count += 1
		for p in info.get("participants", []):
			if typeof(p) == TYPE_DICTIONARY and str(p.get("name", "")) == visit.my_name \
					and float(info.get("started", 0.0)) >= float(mine.get("started", -1.0)):
				mine = info
	if session_id == "" and not mine.is_empty():
		session_id = str(mine["id"])
		session_started = float(mine.get("started", Time.get_unix_time_from_system()))
		_say("session %s is still open: taken up (F4 ends it)" % session_id)
	else:
		_say("research API answers: %d sessions in the record, %d open" % [answer.size(), open_count])


## Begins a session with a title: refused without a title, while one is open, or (checked
## again when its turn comes) when one opened meanwhile. Once begun, the welfare pause is
## cleared and the scripted steps start; if it is refused, they are dropped.
func begin(title: String) -> void:
	title = title.strip_edges()
	if not on:
		return
	if title == "":
		_error("a session needs a title")
		return
	if session_id != "":
		_error("session %s is open: end it first (F4)" % session_id)
		return
	var body := {"title": title, "protocol": protocol, "participants": participants, "learn": learn,
		"notes": "", "live": true, "who": visit.my_name}
	if blind:
		body["meta"] = {"blind": true}
	_call("POST", "/api/research/sessions", body, "begin session", func(answer):
		if typeof(answer) != TYPE_DICTIONARY or str(answer.get("id", "")) == "":
			_error("begin session: the answer has no id")
			_stop_script()
			return
		session_id = str(answer["id"])
		session_started = Time.get_unix_time_from_system()
		paused = ""
		_say("session %s begun: %s" % [session_id, title])
		_start_script(), _stop_script,
		func(): return "" if session_id == "" else "session %s is open: end it first (F4)" % session_id)


## Ends the open session with a reason; the answer says which rows of the record it holds.
func end_session(reason: String) -> void:
	if not on:
		return
	if session_id == "":
		_error("no session is open")
		return
	var sid := session_id
	_call("POST", "/api/research/sessions/%s/end" % sid.uri_encode(), {"reason": reason, "who": visit.my_name},
		"end session", func(answer):
			if session_id == sid:
				session_id = ""
			var rows := ""
			if typeof(answer) == TYPE_DICTIONARY and answer.get("first_seq", null) != null and answer.get("last_seq", null) != null:
				rows = ", rows %d to %d" % [int(answer["first_seq"]), int(answer["last_seq"])]
			_say("session %s ended%s" % [sid, rows]))


## Writes a marker with a label to the research record (in the open session, or outside
## any).
func mark(label: String) -> void:
	label = label.strip_edges()
	if not on or label == "":
		return
	_call("POST", "/api/research/markers", {"label": label, "note": "", "who": visit.my_name}, "marker",
		func(row): _say("marker '%s' · seq %s%s" % [label, _seq(row), "" if session_id != "" else " (no session open)"]))


## Writes a note to the research record.
func note(text: String) -> void:
	text = text.strip_edges()
	if not on or text == "":
		return
	_call("POST", "/api/research/notes", {"text": text, "who": visit.my_name}, "note",
		func(row): _say("note · seq %s" % _seq(row)))


func _seq(row) -> String:
	return str(int(row["seq"])) if typeof(row) == TYPE_DICTIONARY and row.get("seq", null) != null else "?"


# --------------------------------------------------------------- the script --
## Like --say: the scripted protocol starts once the visit is in the world.
func joined() -> void:
	if not on or _scripted_begun:
		return
	_scripted_begun = true
	if visit.args.get("research_begin", true) is String:
		begin(str(visit.args["research_begin"]))
	elif visit.args.has("research_begin"):
		_error("--research-begin needs a title")
	else:
		_start_script()


func _start_script() -> void:
	if not _script.is_empty() and _script_at < 0.0:
		_script_at = _now() + float(_script[0]["wait"])


func _stop_script() -> void:
	if not _script.is_empty():
		_error("the scripted steps were not taken: the session did not begin")
	_script.clear()
	_script_at = -1.0


func _run_script() -> void:
	if _script.is_empty() or _script_at < 0.0 or _now() < _script_at:
		return
	var step: Dictionary = _script.pop_front()
	if step["kind"] == "mark":
		mark(str(step["label"]))
	else:
		end_session("scripted end")
	_script_at = _now() + float(_script[0]["wait"]) if not _script.is_empty() else -1.0


func _now() -> float:
	return Time.get_ticks_msec() / 1000.0


# ----------------------------------------------------------- the observer --
func _poll_state() -> void:
	if blind or not on or not panel.visible or _polling or _now() < _next_poll:
		return
	_next_poll = _now() + POLL_SECONDS
	if _poll.request(str(_target.get("url", base)) + "/api/research/state", _headers(), HTTPClient.METHOD_GET) == OK:
		_polling = true


## The observer's poll: the newest state row for the panel, or the problem (said once until
## it changes).
func _on_polled(result: int, code: int, _headers_in: PackedStringArray, body: PackedByteArray) -> void:
	_polling = false
	var problem := _problem(result, code, body)
	if problem != "":
		if problem != _poll_error:
			_error("observer: %s" % problem)
		_poll_error = problem
		panel.error = problem
	else:
		_poll_error = ""
		panel.error = ""
		var row = _json(body.get_string_from_utf8())
		panel.row = row if typeof(row) == TYPE_DICTIONARY else {}
	panel.queue_redraw()


# --------------------------------------------------------------------- keys --
## Whether the researcher is typing a title, label or note: keys are text then.
func typing() -> bool:
	return _entry != null and _entry.has_focus()


## Research keys; true when the key was one of them.
##
## F2 to F6 (see the top of this file), and the marker palette's digits while it is open.
## With research mode off, F2 to F6 only say so.
func key(code: int) -> bool:
	if not on:
		if code == KEY_F2 or code == KEY_F3 or code == KEY_F4 or code == KEY_F5 or code == KEY_F6:
			visit._log("[color=orange]research mode is off (start with --research and a token)[/color]")
			return true
		return false
	if _palette_open:
		if code >= KEY_1 and code <= KEY_9:
			var i := code - KEY_1
			if i < labels.size():
				mark(labels[i])
				_close_palette()
			return true
		if code == KEY_0 or code == KEY_KP_0 or code == KEY_ENTER or code == KEY_KP_ENTER:
			_close_palette()
			_ask("label", "Marker label (Enter drops it, Esc cancels):")
			return true
		if code == KEY_ESCAPE or code == KEY_F5:
			_close_palette()
			return true
	match code:
		KEY_F2:
			if blind:
				_say("blind: the observer panel is off for this visit")
			else:
				panel.visible = not panel.visible
				_next_poll = 0.0
			return true
		KEY_F3:
			if session_id != "":
				_error("session %s is open: end it first (F4)" % session_id)
			else:
				_ask("title", "Session title (Enter begins it, Esc cancels):")
			return true
		KEY_F4:
			if session_id == "":
				_error("no session is open")
			elif _now() < _end_armed_until:
				_end_armed_until = 0.0
				end_session("ended from the visit")
			else:
				_end_armed_until = _now() + CONFIRM_END_SECONDS
				_say("F4 again to end session %s" % session_id)
			return true
		KEY_F5:
			_palette_open = true
			var lines := ["Marker:"]
			for i in labels.size():
				lines.append("%d  %s" % [i + 1, labels[i]])
			lines.append("0  type a label        Esc  close")
			_palette.text = "\n".join(lines)
			_palette.visible = true
			return true
		KEY_F6:
			_ask("note", "Note (Enter writes it, Esc cancels):")
			return true
	return false


func _close_palette() -> void:
	_palette_open = false
	_palette.visible = false


func _ask(what: String, prompt: String) -> void:
	_entry_for = what
	_prompt.text = prompt
	_prompt.visible = true
	_entry.text = ""
	_entry.visible = true
	_entry.grab_focus()


func _on_entry(text: String) -> void:
	var what := _entry_for
	_close_entry()
	match what:
		"title":
			begin(text)
		"label":
			mark(text)
		"note":
			note(text)


func _on_entry_key(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and event.keycode == KEY_ESCAPE:
		_close_entry()
		_entry.accept_event()


func _close_entry() -> void:
	_entry_for = ""
	_entry.text = ""
	_entry.release_focus()
	_entry.visible = false
	_prompt.visible = false


# ----------------------------------------------------------------------- HUD --
func _say(text: String) -> void:
	text = _scrub(text)
	_feed.append([text, _now() + FEED_SECONDS, false])
	visit._log("[color=#56b4e9]research: %s[/color]" % text)


func _error(text: String) -> void:
	text = _scrub(text)
	_feed.append([text, _now() + ERROR_SECONDS, true])
	visit._log("[color=orange]research error: %s[/color]" % text)


## Top right: the session line, the confirmations under it, then the observer panel
## (moved left of a book's page when one is open: _place). Above the crosshair: the
## marker palette and the line typed for a title, a label or a note. The status line,
## the help and the films stay at the left, the talk at the bottom left.
func _make_ui() -> void:
	var layer := CanvasLayer.new()
	layer.layer = 2
	add_child(layer)
	_hud = _label(15)
	_hud.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_hud.size = Vector2(600, 22)
	layer.add_child(_hud)
	_feed_label = RichTextLabel.new()
	_feed_label.bbcode_enabled = true
	_feed_label.scroll_active = false
	_feed_label.autowrap_mode = TextServer.AUTOWRAP_OFF        # one line each; the talk log has it all
	_feed_label.size = Vector2(600, 66)
	_feed_label.visible = false
	_feed_label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_feed_label.add_theme_font_size_override("normal_font_size", 14)
	_feed_label.add_theme_constant_override("outline_size", 4)
	_feed_label.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.85))
	layer.add_child(_feed_label)
	_notice = _label(14)
	_notice.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_notice.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_notice.size = Vector2(400, 40)                  # narrow: clear of the help at the left
	_notice.add_theme_color_override("font_color", ORANGE)
	layer.add_child(_notice)
	# Set before they are in the tree, so these positions are offsets from the centre.
	_palette = _label(16)
	_palette.set_anchors_preset(Control.PRESET_CENTER)
	_palette.position = Vector2(-100, -134)
	layer.add_child(_palette)
	_prompt = _label(15)
	_prompt.set_anchors_preset(Control.PRESET_CENTER)
	_prompt.position = Vector2(-260, -134)
	layer.add_child(_prompt)
	_entry = LineEdit.new()
	_entry.set_anchors_preset(Control.PRESET_CENTER)
	_entry.position = Vector2(-260, -110)
	_entry.size = Vector2(520, 32)
	_entry.visible = false
	_entry.text_submitted.connect(_on_entry)
	_entry.gui_input.connect(_on_entry_key)
	layer.add_child(_entry)
	panel = ObserverPanel.new()
	panel.visible = false
	panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	layer.add_child(panel)


func _label(font: int) -> Label:
	var l := Label.new()
	l.add_theme_font_size_override("font_size", font)
	l.add_theme_constant_override("outline_size", 4)
	l.add_theme_color_override("font_outline_color", Color(0, 0, 0, 0.85))
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	l.visible = false
	return l


## Lays the HUD out for the window each frame: the session line top right, the confirmations
## and the welfare notice under it, then the observer panel, all moved left of a book's page
## when one is open.
func _place() -> void:
	var size := get_viewport().get_visible_rect().size
	var page = visit.media_view.get("_page") if visit.media_view != null else null
	var right := size.x - 12.0
	if page is Control and page.visible:            # a book's page (visit_media.gd) is on the right
		right = size.x - 528.0
	_hud.position = Vector2(size.x - 12.0 - _hud.size.x, 8.0)      # above the page's top
	_feed_label.position = Vector2(right - _feed_label.size.x, 30.0)
	var top := 100.0
	if _notice.visible:                                             # the pause, then the panel
		_notice.position = Vector2(right - _notice.size.x, top)
		top += _notice.get_line_count() * _notice.get_line_height() + 10.0
	panel.position = Vector2(right - ObserverPanel.WIDTH, top)


## Each frame: runs the scripted steps, polls the observer's state once a second, and
## redraws the HUD: the session line (its time, or PAUSED, or how to begin one), the welfare
## notice, the last three confirmations and errors, and the panel.
func _process(_delta: float) -> void:
	if not on:
		return
	_run_script()
	_poll_state()
	var parts := ["RESEARCH"]
	if session_id != "":
		var seconds := maxi(int(Time.get_unix_time_from_system() - session_started), 0)
		parts.append("session %s" % session_id)
		parts.append("%d:%02d:%02d" % [seconds / 3600, (seconds / 60) % 60, seconds % 60] if seconds >= 3600
			else "%02d:%02d" % [seconds / 60, seconds % 60])
		if not learn:
			parts.append("not learned from")
	elif paused != "":
		parts.append("PAUSED: no session until after its next night (F3 tries again)")
	else:
		parts.append("no session (F3 begins one)")
	if blind:
		parts.append("blind")
	_hud.text = "   ".join(parts)
	var notice := "Research is paused. %s" % paused if paused != "" and session_id == "" else ""
	if _notice.text != notice:
		_notice.text = notice
	_notice.visible = notice != ""
	var now := _now()
	_feed = _feed.filter(func(item): return float(item[1]) > now)
	var lines := []
	for item in _feed.slice(-3):
		var text := str(item[0])
		text = (text.left(FEED_CHARS - 1) + "…" if text.length() > FEED_CHARS else text).replace("[", "[lb]")
		lines.append("[color=#e69f00]error: %s[/color]" % text if item[2] else text)
	var shown := "[right]%s[/right]" % "\n".join(lines) if not lines.is_empty() else ""
	if _feed_label.text != shown:
		_feed_label.text = shown
	_place()
	if panel.visible:
		panel.size = Vector2(ObserverPanel.WIDTH, panel.height())
		panel.queue_redraw()


# ----------------------------------------------------------- the panel --
## Its inside, from the newest state row: affect, needs, confidence, disturbance, sleep
## and the top of its policy. Every value is a number and a word beside its bar; colour
## never carries meaning alone (blue/orange for valence's sign, which the sign says too).
class ObserverPanel extends Control:
	const WIDTH := 340.0
	const ROW := 18.0
	const FONT := 13
	var row: Dictionary = {}
	var error := ""

	## The panel's lines from the newest state row: a heading with the row's number and age
	## (STALE past 10 seconds), then awake or asleep, valence, arousal, confidence,
	## disturbance, the needs, the policy's top three and where it is; or why the state
	## cannot be read.
	func _items() -> Array:
		var items := []
		var data: Dictionary = row.get("data", {}) if typeof(row.get("data", {})) == TYPE_DICTIONARY else {}
		var head := "Observer"
		if row.has("seq"):
			var age := maxf(Time.get_unix_time_from_system() - float(row.get("t", 0.0)), 0.0)
			head += "   state #%d, %s" % [int(row["seq"]), ("%d s old" % age) if age < 10.0 else ("STALE, %d s old" % age)]
		items.append(["head", head])
		if error != "":
			items.append(["text", "cannot read its state:"])
			var line := ""
			for word in error.split(" "):
				if line != "" and (line + " " + word).length() > 46:
					items.append(["text", line])
					line = ""
				line = word if line == "" else line + " " + word
			items.append(["text", line])
			return items
		if data.is_empty():
			items.append(["text", "no state sampled yet"])
			return items
		var awake := "ASLEEP" if bool(data.get("asleep", false)) else "awake"
		var night := str(data.get("night", "")) if data.get("night", null) != null else ""
		items.append(["text", awake + ("   night: " + night if night != "" else "")])
		var v = data.get("valence", null)
		if v != null:
			items.append(["bar", "valence", float(v), true, "%+.2f %s" % [float(v),
				"pleasant" if float(v) > 0.05 else ("unpleasant" if float(v) < -0.05 else "neutral")]])
		for k in ["arousal", "confidence", "disturbance"]:
			if data.get(k, null) != null:
				items.append(["bar", k, float(data[k]), false, "%.2f" % float(data[k])])
		var needs = data.get("needs", {})
		if typeof(needs) == TYPE_DICTIONARY and not needs.is_empty():
			items.append(["sub", "needs   (0 met, 1 pressing)"])
			for k in needs:
				if needs[k] != null:
					items.append(["bar", str(k), float(needs[k]), false, "%.2f" % float(needs[k])])
		var policy = data.get("policy", {})
		if typeof(policy) == TYPE_DICTIONARY and not policy.is_empty():
			var ranked := []
			for k in policy:
				if policy[k] != null:
					ranked.append([str(k), float(policy[k])])
			ranked.sort_custom(func(a, b): return a[1] > b[1])
			items.append(["sub", "policy, top three"])
			for i in mini(3, ranked.size()):
				items.append(["text", "%d.  %s   %d%%" % [i + 1, ranked[i][0], roundi(ranked[i][1] * 100.0)]])
		var where := []
		for k in ["place", "posture", "holding"]:
			if data.get(k, null) != null and str(data[k]) != "":
				where.append(("holding " if k == "holding" else "") + str(data[k]))
		if not where.is_empty():
			items.append(["text", " · ".join(where)])
		return items

	## The panel's height for its lines.
	func height() -> float:
		return _items().size() * ROW + 12.0

	## Draws the panel: a dark box and each line, bars as a track with the value's fill
	## (valence from the middle, blue above zero and orange below) and the number in words
	## beside it.
	func _draw() -> void:
		var font := ThemeDB.fallback_font
		var items := _items()
		draw_rect(Rect2(Vector2.ZERO, size), Color(0.05, 0.05, 0.08, 0.86))
		var y := 6.0
		for item in items:
			var base_y := y + ROW - 5.0
			match item[0]:
				"head":
					draw_string(font, Vector2(8, base_y), item[1], HORIZONTAL_ALIGNMENT_LEFT, WIDTH - 16, FONT + 1, Color(1, 1, 1))
				"sub":
					draw_string(font, Vector2(8, base_y), item[1], HORIZONTAL_ALIGNMENT_LEFT, WIDTH - 16, FONT, Color(0.8, 0.8, 0.8))
				"text":
					draw_string(font, Vector2(14, base_y), item[1], HORIZONTAL_ALIGNMENT_LEFT, WIDTH - 22, FONT, Color(1, 1, 1))
				"bar":
					draw_string(font, Vector2(14, base_y), item[1], HORIZONTAL_ALIGNMENT_LEFT, 92, FONT, Color(1, 1, 1))
					var track := Rect2(110, y + 4, 104, ROW - 8)
					draw_rect(track, Color(0.25, 0.25, 0.3, 0.9))
					var value: float = item[2]
					if item[3]:                                   # -1 .. 1 from the middle
						var mid := track.position.x + track.size.x * 0.5
						var w := clampf(value, -1.0, 1.0) * track.size.x * 0.5
						draw_rect(Rect2(minf(mid, mid + w), track.position.y, absf(w), track.size.y), BLUE if value >= 0.0 else ORANGE)
						draw_line(Vector2(mid, track.position.y - 2), Vector2(mid, track.end.y + 2), Color(1, 1, 1), 1.0)
					else:
						draw_rect(Rect2(track.position, Vector2(clampf(value, 0.0, 1.0) * track.size.x, track.size.y)), SKY)
					draw_rect(track, Color(0.85, 0.85, 0.85), false, 1.0)
					draw_string(font, Vector2(222, base_y), item[4], HORIZONTAL_ALIGNMENT_LEFT, WIDTH - 226, FONT, Color(1, 1, 1))
			y += ROW
