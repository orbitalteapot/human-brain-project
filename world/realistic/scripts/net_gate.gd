# The world's door: every connection is looked at before it becomes a WebSocket.
#
# Godot's WebSocketPeer does not show a server the headers of the handshake, so the door
# reads the HTTP upgrade request itself and lets a connection in only if
#   * the peer is on the home network (minds.gd home_address: the ranges of
#     world/home_network.py's HOME_RANGES), checked on the socket's own address;
#   * it asks for a WebSocket (Upgrade: websocket), in at most 8 KB, within 5 seconds;
#   * a browser's request (one with an Origin; the visit client and the Python clients send
#     none) comes from the server's own origin (Origin = http://<Host>) and names the server
#     by a home-network name (an address on the home network, a single-label name, a local
#     suffix, or a name in HBP_HOME_NAMES; not an internet name made to resolve here, DNS
#     rebinding). Browsers apply no same-origin rule to WebSockets: without this any page
#     open in a browser on the home network could open the socket;
#   * fewer than MAX_WAITING handshakes are being read, and the world has room.
# A refused request is answered 403 (or 400) and closed; a world without room answers 503,
# after it has read the request (closed with the request unread, the socket would be reset,
# and the reset can reach the peer before the answer does, or while it is still sending: it
# would never learn the world is full). A request let in is handed, with
# any bytes that followed it, to Godot's own WebSocketPeer over a private loopback
# connection (127.0.0.1, a port the system chose; a connection there is taken only from the
# door's own end), and the door carries the bytes between the peer and the WebSocketPeer
# from then on (pump_in before the WebSocketPeer polls, pump_out after).
extends RefCounted

const Minds = preload("res://scripts/minds.gd")

const MAX_HEAD := 8192
const HEAD_MSEC := 5000
const MAX_WAITING := 16
const IN_CAP := 1 << 20            # bytes held for the WebSocketPeer before reading more
const OUT_CAP := 32 << 20          # bytes held for the peer before taking more
const LOCAL_SUFFIXES := [".local", ".lan", ".home", ".home.arpa", ".internal", ".localdomain",
	".localhost", ".intranet", ".ts.net"]


class Door:
	var outside: StreamPeerTCP
	var peer := ""                   # the peer's address, as the socket says
	var head := PackedByteArray()
	var since := 0
	var link: StreamPeerTCP = null   # the door's end of the loopback
	var inside: StreamPeerTCP = null # the WebSocketPeer's end
	var to_inside := PackedByteArray()
	var to_outside := PackedByteArray()
	var origin := ""
	var host := ""
	var upgrade := false             # it asked for a WebSocket
	var full := false                # no room when it came: refused once its request is read

	func pump_in() -> void:
		outside.poll()
		var open := outside.get_status() == StreamPeerTCP.STATUS_CONNECTED
		if open and to_inside.size() < IN_CAP:
			var n := outside.get_available_bytes()
			if n > 0:
				var got: Array = outside.get_partial_data(mini(n, IN_CAP))
				if got[0] == OK:
					to_inside.append_array(got[1])
		if not to_inside.is_empty() and link.get_status() == StreamPeerTCP.STATUS_CONNECTED:
			var put: Array = link.put_partial_data(to_inside)
			if put[0] == OK and int(put[1]) > 0:
				to_inside = to_inside.slice(int(put[1]))
		if not open and to_inside.is_empty():
			link.disconnect_from_host()      # the peer went: the WebSocketPeer sees it close

	func pump_out() -> void:
		link.poll()
		var open := link.get_status() == StreamPeerTCP.STATUS_CONNECTED
		if open and to_outside.size() < OUT_CAP:
			var n := link.get_available_bytes()
			if n > 0:
				var got: Array = link.get_partial_data(n)
				if got[0] == OK:
					to_outside.append_array(got[1])
		if not to_outside.is_empty() and outside.get_status() == StreamPeerTCP.STATUS_CONNECTED:
			var put: Array = outside.put_partial_data(to_outside)
			if put[0] == OK and int(put[1]) > 0:
				to_outside = to_outside.slice(int(put[1]))
		if not open and to_outside.is_empty():
			outside.disconnect_from_host()   # the WebSocketPeer closed: so does the peer's socket

	func shut() -> void:
		if link != null:
			link.disconnect_from_host()
		if inside != null:
			inside.disconnect_from_host()
		outside.disconnect_from_host()


var inner := TCPServer.new()
var waiting: Array = []              # reading their handshake
var opening: Array = []              # let in, their loopback being made
var _strays: Dictionary = {}         # loopback port -> [StreamPeerTCP, msec]: not taken yet
var refused: Dictionary = {}         # why -> how many (for the owner's status)


func start() -> bool:
	return inner.listen(0, "127.0.0.1") == OK


func _refuse(tcp: StreamPeerTCP, why: String, code: int = 403) -> void:
	refused[why] = int(refused.get(why, 0)) + 1
	var body := why.to_utf8_buffer()
	var status := "403 Forbidden" if code == 403 else ("503 Service Unavailable" if code == 503 else "400 Bad Request")
	var text := "HTTP/1.1 %s\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % [status, body.size()]
	var reply := text.to_utf8_buffer()
	reply.append_array(body)
	if tcp.get_status() == StreamPeerTCP.STATUS_CONNECTED:
		tcp.put_partial_data(reply)
	tcp.disconnect_from_host()


func knock(tcp: StreamPeerTCP, room: bool) -> void:
	# A new connection: off the home network, and it is closed at once; too many handshakes
	# being read already, and it is refused at once; no room in the world, and it is refused
	# once its request has been read (poll).
	var peer := tcp.get_connected_host()
	if not Minds.home_address(peer):
		refused["off the home network"] = int(refused.get("off the home network", 0)) + 1
		tcp.disconnect_from_host()           # nothing is said to a stranger
		return
	if waiting.size() + opening.size() >= MAX_WAITING:
		_refuse(tcp, "the world is full: try again later", 503)
		return
	var d := Door.new()
	d.outside = tcp
	d.peer = peer
	d.since = Time.get_ticks_msec()
	d.full = not room
	waiting.append(d)


func poll() -> Array:
	# Read handshakes, make loopbacks; returns the doors that are ready (door.inside is the
	# stream to give WebSocketPeer.accept_stream).
	var now := Time.get_ticks_msec()
	var still: Array = []
	for d in waiting:
		d.outside.poll()
		if d.outside.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			continue
		var n: int = d.outside.get_available_bytes()
		if n > 0:
			var got: Array = d.outside.get_partial_data(mini(n, MAX_HEAD + IN_CAP))
			if got[0] == OK:
				d.head.append_array(got[1])
		var end := _head_end(d.head)
		if end < 0:
			if d.head.size() > MAX_HEAD:
				_refuse(d.outside, "the request is too long", 400)
			elif now - d.since > HEAD_MSEC:
				_refuse(d.outside, "no request in time", 400)
			else:
				still.append(d)
			continue
		if d.full:
			_refuse(d.outside, "the world is full: try again later", 503)
			continue
		var why := check(d.head.slice(0, end).get_string_from_utf8(), d)
		if why != "":
			_refuse(d.outside, why, 403 if d.upgrade else 400)
			continue
		d.to_inside = d.head                  # the request and anything after it, for Godot's own parser
		d.head = PackedByteArray()
		d.link = StreamPeerTCP.new()
		if d.link.connect_to_host("127.0.0.1", inner.get_local_port()) != OK:
			_refuse(d.outside, "the world cannot take connections now", 503)
			continue
		opening.append(d)
	waiting = still
	while inner.is_connection_available():
		var c := inner.take_connection()
		_strays[c.get_connected_port()] = [c, now]
	var ready: Array = []
	var left: Array = []
	for d in opening:
		d.link.poll()
		var port: int = d.link.get_local_port()
		if _strays.has(port) and d.link.get_status() == StreamPeerTCP.STATUS_CONNECTED:
			d.inside = _strays[port][0]
			_strays.erase(port)
			ready.append(d)
		elif d.link.get_status() == StreamPeerTCP.STATUS_ERROR or now - d.since > HEAD_MSEC * 2:
			_refuse(d.outside, "the world cannot take connections now", 503)
			d.link.disconnect_from_host()
		else:
			left.append(d)
	opening = left
	for port in _strays.keys():
		if now - int(_strays[port][1]) > 2000:   # not the door's: closed
			_strays[port][0].disconnect_from_host()
			_strays.erase(port)
	return ready


static func _head_end(head: PackedByteArray) -> int:
	# The length of the request's head (through its blank line), or -1 while incomplete.
	var n := head.size()
	for i in range(0, mini(n, MAX_HEAD + 4) - 3):
		if head[i] == 13 and head[i + 1] == 10 and head[i + 2] == 13 and head[i + 3] == 10:
			return i + 4
	return -1


func check(request: String, d) -> String:
	# Why a handshake is refused, or "".
	var lines := request.split("\r\n")
	if lines.is_empty() or not lines[0].begins_with("GET "):
		return "a WebSocket handshake is a GET"
	var headers := {}
	for i in range(1, lines.size()):
		var at := lines[i].find(":")
		if at > 0:
			headers[lines[i].substr(0, at).strip_edges().to_lower()] = lines[i].substr(at + 1).strip_edges()
	if not str(headers.get("upgrade", "")).to_lower().contains("websocket"):
		return "this is the world's WebSocket (Upgrade: websocket)"
	d.upgrade = true
	d.host = str(headers.get("host", ""))
	d.origin = str(headers.get("origin", ""))
	return origin_refusal(d.origin, d.host)


static func origin_refusal(origin: String, host: String) -> String:
	# A browser's handshake (it has an Origin) must come from the server's own origin and
	# name the server by a home-network name. No Origin: not a browser.
	if origin == "":
		return ""
	var o := origin.strip_edges().to_lower()
	if o == "null":
		return "the world takes sockets from its own origin only"
	var bare := o.get_slice("://", 1).trim_suffix("/") if o.contains("://") else o
	if host == "" or bare != host.strip_edges().to_lower():
		return "the world takes sockets from its own origin only"
	if not trusted_host(host):
		return "the world answers home-network names only (an address, a local name, or one in HBP_HOME_NAMES)"
	return ""


static func host_name(header: String) -> String:
	var text := header.strip_edges().to_lower()
	if text.contains("://"):
		text = text.get_slice("://", 1)
	text = text.get_slice("/", 0)
	if text.begins_with("["):
		return text.trim_prefix("[").get_slice("]", 0)
	if text.count(":") == 1:
		text = text.get_slice(":", 0)
	return text.trim_suffix(".")


static func trusted_host(header: String) -> bool:
	# world/home_network.py trusted_host, as far as Godot can tell (it cannot ask the system
	# for this machine's own name: list it in HBP_HOME_NAMES if it has a dot).
	if header.strip_edges() == "":
		return true
	var host := host_name(header)
	if host == "":
		return false
	if host.is_valid_ip_address():
		return Minds.home_address(host)
	if not host.contains("."):
		return true
	for suffix in LOCAL_SUFFIXES:
		if host.ends_with(suffix):
			return true
	for listed in OS.get_environment("HBP_HOME_NAMES").split(",", false):
		if listed.strip_edges().to_lower().trim_suffix(".") == host:
			return true
	return host == "localhost"
