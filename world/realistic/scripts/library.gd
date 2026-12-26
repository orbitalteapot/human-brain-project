# The owner's library, reached over the home network: the Python library service
# (python -m world.library serve --root <folder>, world/library.py) on this PC or a NAS.
# Godot cannot decode the owner's films itself, so frames, dialogue, book pages and
# sound come from the service; nothing here talks to anything but that address.
#
#   GET /catalogue                      {"items": [{id, kind, title, duration, dialogue, file}]}
#   GET /film/<id>/dialogue             {"lines": [[start, end, text], ...]}
#   GET /film/<id>/frame?t=&size=&fit=  raw RGB8 (X-Width, X-Height); fit=crop: size x size
#   GET /film/<id>/audio?t=&seconds=&rate=, /music/<id>/audio   PCM16 mono
#   GET /book/<id>/pages                {"pages": [...]}
#
# Each answer comes a few frames after it was asked for. A lockstep world does not tick, and
# does not send a tick's observations, while what they need is still on its way (busy(), and
# activities.gd's frames_ready(): net_server.gd), so what a being perceives is decided by the
# world's ticks and never by how quickly the library answered.
extends Node

const Address = preload("res://scripts/address.gd")

signal loaded
signal dialogue_loaded(id: String)

var url := ""
var items: Array = []             # the catalogue, in its order (films, books, music)
var by_id: Dictionary = {}
var dialogue: Dictionary = {}     # film id -> [[start, end, text], ...]
var starts: Dictionary = {}       # film id -> PackedFloat64Array of line starts
var pages: Dictionary = {}        # book id -> Array[String]
var loaded_ok := false
var _pending: Dictionary = {}     # what is being fetched now (one request each)
var _target: Dictionary = {}      # address.gd's for_http: the Host header a short name needs


func setup(base_url: String) -> void:
	url = base_url.strip_edges().trim_suffix("/")
	if url != "" and not url.contains("://"):
		url = "http://" + url
	if url != "":
		# A host Godot's HTTP client takes: a short name ("pc") by its address (address.gd).
		_target = Address.for_http(url)
		if str(_target["error"]) == "":
			url = str(_target["url"]).trim_suffix("/")
	if url == "":
		return
	get_json("/catalogue", func(data):
		if typeof(data) == TYPE_DICTIONARY:
			items = data.get("items", [])
			for item in items:
				by_id[str(item["id"])] = item
		loaded_ok = true
		print("library: %d items from %s" % [items.size(), url])
		loaded.emit())


func busy() -> bool:
	# The catalogue, a film's dialogue or a book's pages still on their way.
	return url != "" and (not loaded_ok or not _pending.is_empty())


func of_kind(kind: String) -> Array:
	var out = []
	for item in items:
		if str(item["kind"]) == kind:
			out.append(item)
	return out


func get_json(path: String, done: Callable) -> void:
	var http = HTTPRequest.new()
	http.timeout = 60.0
	http.use_threads = true           # answered in a frame, not the four or five of a polled request
	add_child(http)
	Address.prepare(http, _target)
	http.request_completed.connect(func(result: int, code: int, _headers, body: PackedByteArray):
		var data = null
		if result == HTTPRequest.RESULT_SUCCESS and code >= 200 and code < 300:
			data = JSON.parse_string(body.get_string_from_utf8())
		else:
			push_warning("library: %s failed (%d, %d)" % [path, result, code])
		http.queue_free()
		done.call(data))
	if http.request(url + path, _target.get("headers", PackedStringArray())) != OK:
		http.queue_free()
		done.call(null)


func get_bytes(path: String, done: Callable) -> void:
	# done(bytes: PackedByteArray, headers: Dictionary) — empty bytes on failure.
	var http = HTTPRequest.new()
	http.timeout = 30.0
	http.use_threads = true           # answered in a frame, not the four or five of a polled request
	add_child(http)
	Address.prepare(http, _target)
	http.request_completed.connect(func(result: int, code: int, headers: PackedStringArray, body: PackedByteArray):
		var h = {}
		for line in headers:
			var parts = line.split(":", true, 1)
			if parts.size() == 2:
				h[parts[0].strip_edges().to_lower()] = parts[1].strip_edges()
		http.queue_free()
		if result == HTTPRequest.RESULT_SUCCESS and code >= 200 and code < 300:
			done.call(body, h)
		else:
			done.call(PackedByteArray(), h))
	if http.request(url + path, _target.get("headers", PackedStringArray())) != OK:
		http.queue_free()
		done.call(PackedByteArray(), {})


# ----------------------------------------------------------------------- films --
func want_dialogue(id: String) -> void:
	if dialogue.has(id) or _pending.has("d:" + id) or url == "":
		return
	_pending["d:" + id] = true
	get_json("/film/%s/dialogue" % id.uri_encode(), func(data):
		_pending.erase("d:" + id)
		var lines: Array = data.get("lines", []) if typeof(data) == TYPE_DICTIONARY else []
		dialogue[id] = lines
		var s = PackedFloat64Array()
		for line in lines:
			s.append(float(line[0]))
		starts[id] = s
		dialogue_loaded.emit(id))


func line_at(id: String, t: float) -> String:
	if not dialogue.has(id):
		return ""
	var lines: Array = dialogue[id]
	var i: int = starts[id].bsearch(t, false) - 1
	if i >= 0 and i < lines.size() and float(lines[i][0]) <= t and t < float(lines[i][1]):
		return str(lines[i][2])
	return ""


func lines_between(id: String, after: float, upto: float) -> Array:
	# Lines that begin in (after, upto].
	if not dialogue.has(id):
		return []
	var s: PackedFloat64Array = starts[id]
	return (dialogue[id] as Array).slice(s.bsearch(after, false), s.bsearch(upto, false))


func frame(id: String, t: float, size: int, fit: String, done: Callable) -> void:
	get_bytes("/film/%s/frame?t=%.3f&size=%d&fit=%s" % [id.uri_encode(), t, size, fit], done)


# ----------------------------------------------------------------------- books --
func want_pages(id: String) -> void:
	if pages.has(id) or _pending.has("p:" + id) or url == "":
		return
	_pending["p:" + id] = true
	get_json("/book/%s/pages" % id.uri_encode(), func(data):
		_pending.erase("p:" + id)
		pages[id] = data.get("pages", []) if typeof(data) == TYPE_DICTIONARY else [])
