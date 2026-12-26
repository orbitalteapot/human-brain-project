# Addresses the visit client is given or told (--visit, --research, the library the world
# names; library.gd uses it in the world too), split and joined whatever their host: a short
# name (pc:8800, http://vm:8080), a long one, an IPv6 address in brackets, with or without
# a scheme, port or path; a host whose name only begins like a scheme ("wsbox:8800") is a
# host.
#
# Godot's HTTP client refuses a host shorter than four characters (HTTPClient's
# HOST_MIN_LEN: "pc", "vm", "dgx", and "[::1]" too); the call fails with error 25
# (docs/rehearsal.md). for_http() sends such a request to the address the name resolves to,
# resolved once, with the name in its Host header as a browser sends it, and an https
# certificate still checked against the name. The world's own WebSocket takes short hosts.
extends RefCounted

const HOST_MIN_LEN := 4


## An address taken apart: {"scheme", "host", "port", "path", "error"} ("error" says what is
## wrong with it, "" when nothing is). ``scheme`` and ``port`` are what it has when it does
## not say (port 0: the scheme's own, 80 or 443).
static func split(address: String, scheme: String, port: int) -> Dictionary:
	var text := address.strip_edges()
	var out := {"scheme": scheme, "host": "", "port": port, "path": "", "error": ""}
	var at := text.find("://")
	if at > 0 and _is_scheme(text.substr(0, at)):
		out["scheme"] = text.substr(0, at).to_lower()
		text = text.substr(at + 3)
	var slash := text.find("/")
	var hostport := text if slash < 0 else text.substr(0, slash)
	out["path"] = "" if slash < 0 else text.substr(slash)
	var port_text := ""
	if hostport.begins_with("["):
		var close := hostport.find("]")
		if close < 0:
			out["error"] = "%s: an IPv6 address without its closing ]" % address
			return out
		out["host"] = hostport.substr(1, close - 1)
		var rest := hostport.substr(close + 1)
		if rest.begins_with(":"):
			port_text = rest.substr(1)
		elif rest != "":
			out["error"] = "%s: something after the address" % address
			return out
	elif hostport.count(":") == 1:
		out["host"] = hostport.get_slice(":", 0)
		port_text = hostport.get_slice(":", 1)
	else:
		out["host"] = hostport                    # a name, or an IPv6 address without brackets
	if port_text != "":
		if not port_text.is_valid_int() or int(port_text) < 1 or int(port_text) > 65535:
			out["error"] = "%s: the port is not a port" % address
			return out
		out["port"] = int(port_text)
	if int(out["port"]) == 0:
		out["port"] = 443 if out["scheme"] in ["https", "wss"] else 80
	if str(out["host"]) == "":
		out["error"] = "%s: no host" % address
	return out


## An address put back together from ``split``'s parts, always with its port (an IPv6 host
## in brackets).
static func join(parts: Dictionary) -> String:
	var host := str(parts["host"])
	if host.contains(":"):
		host = "[%s]" % host
	return "%s://%s:%d%s" % [parts["scheme"], host, int(parts["port"]), parts["path"]]


## The world's WebSocket for --visit: ws:// unless it says wss:// (http and https mean
## the same), ``port`` unless it names one, and the path /ws. "" when it is no address.
static func websocket_url(address: String, port: int) -> String:
	var parts := split(address, "ws", port)
	if parts["error"] != "":
		return ""
	parts["scheme"] = {"http": "ws", "https": "wss"}.get(parts["scheme"], parts["scheme"])
	if not str(parts["path"]).ends_with("/ws"):
		parts["path"] = str(parts["path"]).trim_suffix("/") + "/ws"
	return join(parts)


## The host of an address as it is written in one ([...] for IPv6).
static func host_of(url: String) -> String:
	var host := str(split(url, "http", 0)["host"])
	return "[%s]" % host if host.contains(":") else host


## Where Godot's HTTP client can send a request for ``url``: {"url", "headers" (to add),
## "tls_name" (the name an https certificate is checked against, "" for none), "address"
## (the address a short name resolved to, "" when it was not), "error"}. A host of four
## characters or more goes as it is. ``resolve``: name -> address (tests); else the
## system's resolver.
static func for_http(url: String, resolve := Callable()) -> Dictionary:
	var parts := split(url, "http", 0)
	var out := {"url": url, "headers": PackedStringArray(), "tls_name": "", "address": "", "error": parts["error"]}
	if parts["error"] != "":
		return out
	var host := str(parts["host"])
	if host.length() >= HOST_MIN_LEN:
		return out
	var address := host
	if not host.is_valid_ip_address():
		address = str(resolve.call(host)) if resolve.is_valid() else IP.resolve_hostname(host)
		if address == "" or not address.is_valid_ip_address():
			out["error"] = "cannot resolve %s" % host
			return out
		out["address"] = address
	if address.length() < HOST_MIN_LEN:             # "::1": the same address, written out in full
		address = _full_ipv6(address)
	var named := "[%s]" % host if host.contains(":") else host
	var default_port := 443 if parts["scheme"] == "https" else 80
	var direct := parts.duplicate()
	direct["host"] = address
	out["url"] = join(direct)
	out["headers"] = PackedStringArray(["Host: %s" % (named if int(parts["port"]) == default_port
		else "%s:%d" % [named, int(parts["port"])])])
	if parts["scheme"] == "https":
		out["tls_name"] = host
	return out


## Where a request for ``url`` goes when it must stay on the home network (the library, the
## ASR host, a person's model, the research API): as ``for_http`` gives it, but a name of any
## length is resolved once, here, every address it resolves to must be a home address
## (minds.gd home_address), and the request goes to the first of them with the name in its
## Host header (an https certificate still checked against the name). Godot's HTTP client
## would otherwise resolve the name again for every request, after the check: a name made to
## resolve to a home address for the check and to an internet one after (DNS rebinding)
## would have taken the calls, and a research token with them, off the home network. As
## world/web_gateway.py connects to the address it checked. A ws:// or wss:// address (the
## visit client's world) is pinned the same way. ``resolve``: name -> [address] (tests);
## else the system's resolver. "error" says why it may not be used.
static func for_home(url: String, resolve := Callable()) -> Dictionary:
	var Minds = load("res://scripts/minds.gd")
	var parts := split(url, "http", 0)
	var out := {"url": url, "headers": PackedStringArray(), "tls_name": "", "address": "", "error": parts["error"]}
	if parts["error"] != "":
		return out
	var host := str(parts["host"])
	var address := host
	if host.is_valid_ip_address():
		if not Minds.home_address(host):
			out["error"] = "%s is not on the home network" % host
			return out
		if host.length() >= HOST_MIN_LEN:
			return out
	else:
		var found: Array = Array(resolve.call(host)) if resolve.is_valid() else Array(IP.resolve_hostname_addresses(host))
		if found.is_empty():
			out["error"] = "cannot resolve %s" % host
			return out
		for each in found:
			if not Minds.home_address(str(each)):
				out["error"] = "%s resolves to %s, not on the home network" % [host, each]
				return out
		address = str(found[0])
		out["address"] = address
	if address.length() < HOST_MIN_LEN:             # "::1": the same address, written out in full
		address = _full_ipv6(address)
	var named := "[%s]" % host if host.contains(":") else host
	var default_port := 443 if parts["scheme"] in ["https", "wss"] else 80
	var direct := parts.duplicate()
	direct["host"] = address
	out["url"] = join(direct)
	out["headers"] = PackedStringArray(["Host: %s" % (named if int(parts["port"]) == default_port
		else "%s:%d" % [named, int(parts["port"])])])
	if parts["scheme"] in ["https", "wss"] and not host.is_valid_ip_address():
		out["tls_name"] = host
	return out


## An https request to a short name's address still checks the certificate against the
## name (``for_http``'s ``tls_name``).
static func prepare(request: HTTPRequest, target: Dictionary) -> void:
	if str(target.get("tls_name", "")) != "":
		request.set_tls_options(TLSOptions.client(null, str(target["tls_name"])))


## A URL scheme: a letter, then letters, digits, +, - or . (RFC 3986).
static func _is_scheme(text: String) -> bool:
	var low := text.to_lower()
	if low == "" or not "abcdefghijklmnopqrstuvwxyz".contains(low[0]):
		return false
	for c in low:
		if not "abcdefghijklmnopqrstuvwxyz0123456789+-.".contains(c):
			return false
	return true


## An IPv6 address in eight groups ("::1" -> "0:0:0:0:0:0:0:1"): the same address.
static func _full_ipv6(address: String) -> String:
	var halves := address.split("::")
	var head: PackedStringArray = halves[0].split(":", false)
	var tail: PackedStringArray = halves[1].split(":", false) if halves.size() > 1 else PackedStringArray()
	var groups: Array = Array(head)
	for i in range(8 - head.size() - tail.size()):
		groups.append("0")
	groups.append_array(Array(tail))
	return ":".join(PackedStringArray(groups))
