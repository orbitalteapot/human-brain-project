# The world's door: every connection is looked at before it becomes a WebSocket.
#
# Godot's WebSocketPeer does not show a server the headers of the handshake, so the door
# reads the HTTP upgrade request itself and lets a connection in only if
#   * the peer is on the home network (minds.gd home_peer: the ranges of
#     world/home_network.py's HOME_RANGES, Docker's own networks in HBP_NOT_HOME left out but
#     the world's own clients' in HBP_HOME_NETS), checked on the socket's own address; but
#     for the main machine's door on one machine (HBP_TRUSTED_PROXY: its own address on the
#     life's network, deploy/compose.all.yaml), whose X-Forwarded-For names the browser it
#     relays the share and call pages for, and that address is checked instead (a request
#     from the door's address without one is not home), as uvicorn does for the Python world;
#   * it asks for a WebSocket (Upgrade: websocket), in at most 8 KB, within 5 seconds;
#   * a browser's request (one with an Origin; the visit client and the Python clients send
#     none) comes from the server's own origin (Origin = http://<Host>) and names the server
#     by a home-network name (an address on the home network, a single-label name, a local
#     suffix, or a name in HBP_HOME_NAMES; not an internet name made to resolve here, DNS
#     rebinding). Browsers apply no same-origin rule to WebSockets: without this any page
#     open in a browser on the home network could open the socket;
#   * fewer than MAX_WAITING handshakes are being read, and the world has room.
# One plain page is answered besides: GET /share (and its /share.js), the page that shares a
# screen to the television (world/static/share.html, world/screen_share.py's headers), to a
# home-network peer naming the world by a home-network name; it carries no token.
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


## One connection at the door: its socket (``outside``), the handshake being read, and once
## it is let in, the loopback pair to Godot's WebSocketPeer and the bytes waiting to cross
## in each direction.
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
	var relayed := false             # from the door's address: its X-Forwarded-For is checked

	## Carries the peer's bytes to the WebSocketPeer's end of the loopback, holding at most
	## IN_CAP at a time (a peer that sends faster than the world reads waits in its own
	## socket). When the peer has gone and everything it sent is across, the loopback is
	## closed too. Called before the WebSocketPeer polls, so a frame read now is seen in the
	## same poll.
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

	## Carries the WebSocketPeer's bytes to the peer, holding at most OUT_CAP; when the
	## WebSocketPeer has closed and everything is out, the peer's socket is closed too.
	## Called after the WebSocketPeer polls, so what it sent this frame leaves this frame.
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

	## Closes the door's three sockets: the peer's and both ends of the loopback.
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
var not_home: Array = []             # HBP_NOT_HOME's ranges (minds.gd parse_range): Docker's own networks
var own_nets: Array = []             # HBP_HOME_NETS': the networks of the world's own clients
var door_address := PackedByteArray() # HBP_TRUSTED_PROXY's: the door's address, or none
var api: Callable                    # /api/call's answer from a token (net_server.gd: video_call.gd's)
var house: Callable                  # /api/house's answer from a token: when the house was last kept (house_state.gd)


## Reads which private ranges are not home (HBP_NOT_HOME, and HBP_HOME_NETS' exceptions:
## minds.gd home_peer, as world/home_network.py's), the door's address whose X-Forwarded-For
## is believed (HBP_TRUSTED_PROXY: one address, or none) and opens the private loopback
## listener on 127.0.0.1, on a port the system chooses. False, with the error said, when a
## variable holds what is not an address range, or the door's what is not one address (never
## a silently wider home), or the listener cannot open.
func start() -> bool:
	var ranges = Minds.ranges_of(OS.get_environment("HBP_NOT_HOME"))
	var own = Minds.ranges_of(OS.get_environment("HBP_HOME_NETS"))
	if ranges == null or own == null:
		push_error("HBP_NOT_HOME (%s) or HBP_HOME_NETS (%s) holds what is not an address range: the world does not start" % [
			OS.get_environment("HBP_NOT_HOME"), OS.get_environment("HBP_HOME_NETS")])
		return false
	var proxy := OS.get_environment("HBP_TRUSTED_PROXY").strip_edges()
	door_address = Minds.address_bytes(proxy) if proxy != "" else PackedByteArray()
	if proxy != "" and door_address.is_empty():
		push_error("HBP_TRUSTED_PROXY (%s) is not an address: the world does not start" % proxy)
		return false
	not_home = ranges
	own_nets = own
	if inner.listen(0, "127.0.0.1") != OK:
		push_error("cannot open the door's loopback")
		return false
	return true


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


## A new connection: off the home network, and it is closed at once (the door's own address
## is let in to have its request read: whom it relays is checked then, ``poll``); too many
## handshakes being read already, and it is refused at once; no room in the world, and it is
## refused once its request has been read (poll).
func knock(tcp: StreamPeerTCP, room: bool) -> void:
	var peer := tcp.get_connected_host()
	var relayed := not door_address.is_empty() and Minds.address_bytes(peer) == door_address
	if not relayed and not Minds.home_peer(peer, not_home, own_nets):
		refused["off the home network"] = int(refused.get("off the home network", 0)) + 1
		tcp.disconnect_from_host()           # nothing is said to a stranger
		return
	if waiting.size() + opening.size() >= MAX_WAITING:
		_refuse(tcp, "the world is full: try again later", 503)
		return
	var d := Door.new()
	d.outside = tcp
	d.peer = peer
	d.relayed = relayed
	d.since = Time.get_ticks_msec()
	d.full = not room
	waiting.append(d)


## Read handshakes, make loopbacks; returns the doors that are ready (door.inside is the
## stream to give WebSocketPeer.accept_stream). ``room``: how many more sessions the world
## takes; a request read when the doors being let in fill it is refused (503), as one that
## came when the world was full. (Counted at knock alone, handshakes that came together were
## each told there was room, and all became sessions, past --max-sessions.)
##
## Called every frame by the network server. A loopback connection is matched to its door by
## port (the door's end's local port is the port the listener sees it come from); one no
## door claims within 2 seconds is not the door's own and is closed.
func poll(room: int = MAX_WAITING) -> Array:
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
		if d.relayed:                         # the door's: the browser it relays must be home
			var client := forwarded_for(d.head.slice(0, end).get_string_from_utf8())
			if client == "" or not Minds.home_peer(client, not_home, own_nets):
				refused["off the home network"] = int(refused.get("off the home network", 0)) + 1
				d.outside.disconnect_from_host()
				continue
			d.peer = client
		var page := page_answer(d.head.slice(0, end).get_string_from_utf8())
		if page.is_empty() and api.is_valid():
			page = api_answer(d.head.slice(0, end).get_string_from_utf8(), api)
		if page.is_empty() and house.is_valid():
			page = api_answer(d.head.slice(0, end).get_string_from_utf8(), house, "/api/house")
		if not page.is_empty():              # the share or call page, /api/call or /api/house: answered, and closed
			if d.outside.get_status() == StreamPeerTCP.STATUS_CONNECTED:
				d.outside.put_data(page)
			d.outside.disconnect_from_host()
			continue
		if d.full:
			_refuse(d.outside, "the world is full: try again later", 503)
			continue
		var why := check(d.head.slice(0, end).get_string_from_utf8(), d)
		if why != "":
			_refuse(d.outside, why, 403 if d.upgrade else 400)
			continue
		if opening.size() >= room:
			_refuse(d.outside, "the world is full: try again later", 503)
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


const SHARE_FILES := {"/share": ["share.html", "text/html; charset=utf-8"],
	"/share.js": ["share.js", "text/javascript; charset=utf-8"],
	"/call": ["call.html", "text/html; charset=utf-8"], "/call.js": ["call.js", "text/javascript; charset=utf-8"]}
const SHARE_HEADERS := "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; frame-src https://www.youtube-nocookie.com; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nReferrer-Policy: strict-origin-when-cross-origin\r\nPermissions-Policy: display-capture=(self), camera=(), microphone=(), geolocation=()\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\n"
const CALL_HEADERS := "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; frame-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nReferrer-Policy: no-referrer\r\nPermissions-Policy: camera=(self), microphone=(self), display-capture=(), geolocation=()\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\n"


## The answer to a plain GET of the share page, the call page or their scripts (world/static/,
## with world/screen_share.py's and world/video_call.py's PAGE_HEADERS), or nothing: any other
## request, a WebSocket's, or one whose Host is not a home-network name (DNS rebinding).
static func page_answer(request: String) -> PackedByteArray:
	var lines := request.split("\r\n")
	if lines.is_empty() or not lines[0].begins_with("GET "):
		return PackedByteArray()
	var path := lines[0].get_slice(" ", 1).get_slice("?", 0)
	if not SHARE_FILES.has(path):
		return PackedByteArray()
	var host := ""
	for i in range(1, lines.size()):
		var at := lines[i].find(":")
		if at > 0:
			var key := lines[i].substr(0, at).strip_edges().to_lower()
			if key == "upgrade":
				return PackedByteArray()
			if key == "host":
				host = lines[i].substr(at + 1).strip_edges()
	if not trusted_host(host):
		return PackedByteArray()
	var file := ProjectSettings.globalize_path("res://").path_join("../static").path_join(SHARE_FILES[path][0])
	var body := FileAccess.get_file_as_bytes(file)
	if body.is_empty():
		return PackedByteArray()
	var head := "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nContent-Length: %d\r\n%sConnection: close\r\n\r\n" % [
		SHARE_FILES[path][1], body.size(), CALL_HEADERS if path.begins_with("/call") else SHARE_HEADERS]
	var out := head.to_utf8_buffer()
	out.append_array(body)
	return out


## The answer to a plain GET /api/call (whether the being's tablet rings and a call is on; who, when
## and the calls before to the owner's token alone, ``Authorization: Bearer``: never a picture or a
## sound; ``said`` makes it from the token), or nothing: as page_answer, any other request. The
## same for ``path`` /api/house: when the house was last kept (never where).
static func api_answer(request: String, said: Callable, path: String = "/api/call") -> PackedByteArray:
	var lines := request.split("\r\n")
	if lines.is_empty() or not lines[0].begins_with("GET ") or lines[0].get_slice(" ", 1).get_slice("?", 0) != path:
		return PackedByteArray()
	var host := ""
	var token := ""
	for i in range(1, lines.size()):
		var at := lines[i].find(":")
		if at > 0:
			var key := lines[i].substr(0, at).strip_edges().to_lower()
			if key == "upgrade" or key == "origin":
				return PackedByteArray()
			if key == "host":
				host = lines[i].substr(at + 1).strip_edges()
			if key == "authorization" and lines[i].substr(at + 1).strip_edges().to_lower().begins_with("bearer "):
				token = lines[i].substr(at + 1).strip_edges().substr(7).strip_edges()
	if not trusted_host(host):
		return PackedByteArray()
	var body := JSON.stringify(said.call(token)).to_utf8_buffer()
	var out := ("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n" % body.size()).to_utf8_buffer()
	out.append_array(body)
	return out


## The client a request from the door names (its X-Forwarded-For: the door sets it to the
## address it was reached from, alone; of a list, the last, which the door added), without
## brackets; "" when it names none.
static func forwarded_for(request: String) -> String:
	var said := ""
	var lines := request.split("\r\n")
	for i in range(1, lines.size()):
		var at := lines[i].find(":")
		if at > 0 and lines[i].substr(0, at).strip_edges().to_lower() == "x-forwarded-for":
			said = lines[i].substr(at + 1)
	var parts := said.split(",", false)
	if parts.is_empty():
		return ""
	return parts[parts.size() - 1].strip_edges().trim_prefix("[").trim_suffix("]")


## The length of the request's head (through its blank line), or -1 while incomplete.
static func _head_end(head: PackedByteArray) -> int:
	var n := head.size()
	for i in range(0, mini(n, MAX_HEAD + 4) - 3):
		if head[i] == 13 and head[i + 1] == 10 and head[i + 2] == 13 and head[i + 3] == 10:
			return i + 4
	return -1


## Why a handshake is refused, or "".
##
## It must be a GET asking to upgrade to a WebSocket, and a browser's must pass
## ``origin_refusal``; the Host and Origin are kept on the door.
func check(request: String, d) -> String:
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


## A browser's handshake (it has an Origin) must come from the server's own origin and
## name the server by a home-network name. No Origin: not a browser.
static func origin_refusal(origin: String, host: String) -> String:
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


## The host a Host header (or an Origin) names, without scheme, port, path, the brackets of
## an IPv6 address, or a final dot; lower-cased.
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


## world/home_network.py trusted_host, as far as Godot can tell (it cannot ask the system
## for this machine's own name: list it in HBP_HOME_NAMES if it has a dot).
##
## A Host header names a home-network host when it is empty (not a browser), an address on
## the home network, a single-label name, a name with a local suffix, a name listed in
## HBP_HOME_NAMES, or localhost.
static func trusted_host(header: String) -> bool:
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
