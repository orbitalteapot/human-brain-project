# The visit client's addresses, called directly (tests/test_visit_address.py):
#   godot --headless --path world/realistic --script <this file> -- <port of a stand-in server>
# Splits and joins addresses with short and long hosts, then sends one real request to a
# short name ("pc", resolved by the test's own table to 127.0.0.1) through Godot's HTTP
# client, as the research calls and the library do. Prints one line, "CHECKS <json>", and
# quits.
extends SceneTree

const Address = preload("res://scripts/address.gd")

var out := {}
var _started := false
var _deadline := 0.0


func _initialize() -> void:
	var splits := {}
	for address in ["pc:8800", "pc", "ws://pc:8800/ws", "wsbox:8800", "worldpc:8800/ws", "[fd00::5]:8800",
			"fd00::5", "http://vm:8080", "https://dgx/api", "HTTP://Spark:8080/", "pc:http", "[::1"]:
		var parts := Address.split(address, "ws", 8800)
		splits[address] = [parts["scheme"], parts["host"], parts["port"], parts["path"], parts["error"] != ""]
	out["splits"] = splits
	var sockets := {}
	for address in ["pc:8800", "pc", "wsbox:8800", "ws://pc:8800/ws", "wss://world.lan", "[fd00::5]",
			"http://pc:9000/", "192.168.1.20:8801"]:
		sockets[address] = Address.websocket_url(address, 8800)
	out["websockets"] = sockets
	var table := {"pc": "127.0.0.1", "vm": "192.168.1.30", "nas": "fd00::7"}
	var resolve := func(name: String) -> String: return str(table.get(name, ""))
	var targets := {}
	for url in ["http://vm:8080", "http://vm/api/x", "https://pc:8443/a", "http://worldpc:8090",
			"http://[::1]:8080/", "http://nas:8090", "http://nx:80/", "http://10.0.0.5:8080"]:
		var t := Address.for_http(url, resolve)
		targets[url] = [t["url"], Array(t["headers"]), t["tls_name"], t["address"], t["error"]]
	out["targets"] = targets
	out["host_of"] = [Address.host_of("ws://pc:8800/ws"), Address.host_of("ws://[fd00::5]:8800/ws")]


func _process(_delta: float) -> bool:
	if _started:
		if Time.get_ticks_msec() / 1000.0 > _deadline:
			out["error"] = "the request did not finish in time"
		if out.has("answer") or out.has("error"):
			print("CHECKS " + JSON.stringify(out))
			return true
		return false
	_started = true
	_deadline = Time.get_ticks_msec() / 1000.0 + 20.0
	var argv := OS.get_cmdline_user_args()
	var port := int(argv[0]) if argv.size() > 0 else 0
	var url := "http://pc:%d/check" % port
	var raw := HTTPRequest.new()                      # Godot's own client, given the short name
	root.add_child(raw)
	out["raw_error"] = raw.request(url)
	raw.cancel_request()
	var target := Address.for_http(url, func(name: String) -> String: return "127.0.0.1" if name == "pc" else "")
	var http := HTTPRequest.new()
	http.timeout = 10.0
	root.add_child(http)
	Address.prepare(http, target)
	http.request_completed.connect(func(result: int, code: int, _headers: PackedStringArray, body: PackedByteArray):
		out["answer"] = [result, code, body.get_string_from_utf8()])
	out["sent_error"] = http.request(str(target["url"]), target["headers"])
	if out["sent_error"] != OK:
		out["error"] = "the request could not be made (error %d)" % out["sent_error"]
	return false
