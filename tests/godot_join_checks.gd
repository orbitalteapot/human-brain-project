# The realistic world's door and join rules, called directly (tests/test_security_join.py):
#   godot --headless --path world/realistic --script <this file> -- <visitors file> [<another>]
# Prints one line, "CHECKS <json>", and quits.
extends SceneTree

const Minds = preload("res://scripts/minds.gd")
const NetGate = preload("res://scripts/net_gate.gd")
const NetJoin = preload("res://scripts/net_join.gd")


func _init() -> void:
	var argv := OS.get_cmdline_user_args()
	var visitors := argv[0] if argv.size() > 0 else ""
	var out := {}
	# Peers: the home network only (the ranges of world/home_network.py).
	var peers := {}
	for address in ["192.168.1.20", "10.0.0.5", "172.16.3.4", "127.0.0.1", "100.64.1.2", "169.254.1.1",
			"::1", "fd12::1", "fe80::1", "::ffff:192.168.1.20", "8.8.8.8", "198.18.0.1", "203.0.113.9",
			"172.32.0.1", "2001:db8::1", "::ffff:8.8.8.8", "0.0.0.0", ""]:
		peers[address] = Minds.home_address(address)
	out["peers"] = peers
	# Browsers: no Origin, or the server's own (and a home-network name).
	var origins := {}
	for pair in [["", "192.168.1.10:8800"], ["http://192.168.1.10:8800", "192.168.1.10:8800"],
			["http://evil.example.com", "192.168.1.10:8800"], ["null", "192.168.1.10:8800"],
			["http://rebind.attacker.net:8800", "rebind.attacker.net:8800"], ["http://worldpc:8800", "worldpc:8800"],
			["http://worldpc.local:8800", "worldpc.local:8800"], ["http://192.168.1.10:8801", "192.168.1.10:8800"]]:
		origins["%s|%s" % pair] = NetGate.origin_refusal(pair[0], pair[1]) == ""
	out["origins"] = origins
	# Joins.
	var join = NetJoin.new()
	join.setup("admin-" + "a".repeat(40), "being-" + "b".repeat(40), visitors, false)
	var cases := [
		["being", "Ada", ""], ["being", "Ada", "wrong"], ["being", "Ada", "being-" + "b".repeat(40)],
		["being", "Ada", "admin-" + "a".repeat(40)], ["being", "Anna", "being-" + "b".repeat(40)],
		["being", "guest 3", "being-" + "b".repeat(40)], ["being", "Anna", "admin-" + "a".repeat(40)],
		["visitor", "Anna", ""], ["visitor", "Anna", "wrong"], ["visitor", "anna", "anna-" + "c".repeat(40)],
		["visitor", "Anna", "ben-" + "d".repeat(40)], ["visitor", "Stranger", ""], ["visitor", "Stranger", "wrong"],
		["visitor", "Owner", "admin-" + "a".repeat(40)], ["visitor", "Anna", "being-" + "b".repeat(40)],
		["person", "Marit", "admin-" + "a".repeat(40)]]
	var verdicts := []
	for c in cases:
		verdicts.append(join.admit(c[0], c[1], c[2]))
	join.allow_guests = true
	verdicts.append(join.admit("visitor", "Stranger", ""))
	verdicts.append(join.admit("visitor", "Anna", ""))
	verdicts.append(join.admit("visitor", "Someone", ""))
	out["joins"] = verdicts
	out["taken"] = [join.taken("ANNA"), join.taken("guest 7"), join.taken("Nova")]
	out["admin"] = [join.is_admin("admin-" + "a".repeat(40)), join.is_admin(""), join.is_admin("admin")]
	# A second visitors file, if given: one that keeps the name of someone who withdrew.
	if argv.size() > 1:
		var gone = NetJoin.new()
		gone.setup("admin-" + "a".repeat(40), "being-" + "b".repeat(40), argv[1], true)
		out["withdrawn"] = {
			"digest": NetJoin.name_digest(" Quinlan ", "0123456789abcdef"),
			"joins": [gone.admit("visitor", "Quinlan", ""), gone.admit("visitor", "quinlan", "admin-" + "a".repeat(40)),
				gone.admit("visitor", "Anna", "anna-" + "c".repeat(40)), gone.admit("visitor", "Someone", "")]}
	print("CHECKS " + JSON.stringify(out))
	quit()
