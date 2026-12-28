# The owner's library, reached over the home network: the Python library service
# (python -m world.library serve --root <folder>, world/library.py) on this PC or a NAS.
# Godot cannot decode the owner's films itself, so frames, dialogue, book pages and
# sound come from the service; nothing here talks to anything but that address.
#
#   GET /catalogue                      {"items": [{id, kind, title, duration, dialogue, file}]}
#   GET /film/<id>/dialogue             {"lines": [[start, end, text], ...]}
#   GET /film/<id>/frame?t=&size=&fit=  raw RGB8 (X-Width, X-Height); fit=crop or letterbox: size x size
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


## Points the library at the service (a bare host gets http://; a short name such as "pc"
## goes by its address, address.gd) and asks for the catalogue. ``loaded`` is emitted when
## the answer comes, or the request fails: ``loaded_ok`` is set either way, with no items
## after a failure. With no address there is no library and nothing is asked; an address off
## the home network (address.gd for_home: a name resolved once, every address it has checked,
## as for an ASR host or a person's model) is refused, said, and there is none either: the
## being's world never reaches the internet.
func setup(base_url: String) -> void:
	url = base_url.strip_edges().trim_suffix("/")
	if url != "" and not url.contains("://"):
		url = "http://" + url
	if url != "":
		# Its address, resolved once and checked (address.gd for_home): the calls go there, with
		# the name in their Host header, never to whatever the name resolves to later.
		_target = Address.for_home(url)
		if str(_target["error"]) != "":
			print("library: %s refused: %s (the world never reaches the internet); no library" % [url, _target["error"]])
			url = ""
			_target = {}
		else:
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


## The catalogue, a film's dialogue or a book's pages still on their way.
func busy() -> bool:
	return url != "" and (not loaded_ok or not _pending.is_empty())


## The catalogue's items of one kind ("film", "book", "music"), in its order.
func of_kind(kind: String) -> Array:
	var out = []
	for item in items:
		if str(item["kind"]) == kind:
			out.append(item)
	return out


## GETs ``path`` from the service on an HTTPRequest of its own (threaded, 60 s timeout) and
## calls ``done`` with the parsed JSON, or with null when the request failed or was not
## answered with success. ``done`` runs on the main thread, a frame or more later.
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


## GETs ``path`` as ``get_json`` does (30 s timeout) and calls ``done(bytes:
## PackedByteArray, headers: Dictionary)``, the headers by lower-cased name; the bytes are
## empty on failure. Frames and sound come this way.
func get_bytes(path: String, done: Callable) -> void:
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
## Asks for a film's dialogue once (nothing when it is here or on its way). When it comes,
## its lines and their start times are kept and ``dialogue_loaded`` is emitted; a failed
## request keeps no lines, so the film plays without dialogue.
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


## The line of dialogue being spoken ``t`` seconds into a film, or "" between lines and
## before the dialogue has come.
func line_at(id: String, t: float) -> String:
	if not dialogue.has(id):
		return ""
	var lines: Array = dialogue[id]
	var i: int = starts[id].bsearch(t, false) - 1
	if i >= 0 and i < lines.size() and float(lines[i][0]) <= t and t < float(lines[i][1]):
		return str(lines[i][2])
	return ""


## The lines of dialogue that begin in (after, upto] seconds: those a viewer hears begin in
## one tick of a film.
func lines_between(id: String, after: float, upto: float) -> Array:
	if not dialogue.has(id):
		return []
	var s: PackedFloat64Array = starts[id]
	return (dialogue[id] as Array).slice(s.bsearch(after, false), s.bsearch(upto, false))


## Asks for a film's frame at ``t`` seconds, ``size`` pixels wide (``fit`` "crop": the middle square
## of ``size``; "letterbox": the whole picture in that square, what a watching being's eyes take;
## "full": the whole picture ``size`` wide), as raw RGB8; ``done`` as ``get_bytes`` calls it.
func frame(id: String, t: float, size: int, fit: String, done: Callable) -> void:
	get_bytes("/film/%s/frame?t=%.3f&size=%d&fit=%s" % [id.uri_encode(), t, size, fit], done)


# ----------------------------------------------------------------------- books --
## Asks for a book's pages once (nothing when they are here or on their way); a failed
## request keeps none.
func want_pages(id: String) -> void:
	if pages.has(id) or _pending.has("p:" + id) or url == "":
		return
	_pending["p:" + id] = true
	get_json("/book/%s/pages" % id.uri_encode(), func(data):
		_pending.erase("p:" + id)
		pages[id] = data.get("pages", []) if typeof(data) == TYPE_DICTIONARY else [])
