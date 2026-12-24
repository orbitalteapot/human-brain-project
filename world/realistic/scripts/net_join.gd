# Who may join the realistic world, and as whom: world/join_tokens.py's rules, here.
#
#   * as the being: with the being token (--being-token-file, default
#     world/realistic/.being-token, made owner-only at the first start; the life keeps a
#     copy) or the admin token. The being token never takes a name the visitors file lists,
#     or a guest's;
#   * as a named visitor: a name in the visitors file (--visitors-file, default
#     world/visitors.json, written by python -m brain.research.participants: names and the
#     SHA-256 of each person's join token; re-read when it changes) joins only with that
#     person's join token; the admin token joins under any name (the owner);
#   * as anyone else: only with --allow-guests, as "guest 1", "guest 2", ...
# Tokens are compared as SHA-256 digests of both sides.
extends RefCounted

const GUEST := "guest "

var admin_digest := ""
var being_digest := ""
var visitors_file := ""
var allow_guests := false
var guests := 0
var problem := ""                       # why the visitors file cannot be used, if so
var _table: Dictionary = {}             # lower-case name -> [name, sha256]
var _stamp := -2


static func digest(token: String) -> String:
	var t := token.strip_edges()
	return t.sha256_text() if t != "" else ""


static func same(token: String, stored: String) -> bool:
	var d := digest(token)
	return d != "" and stored != "" and d == stored


static func is_guest_name(name_: String) -> bool:
	var low := name_.strip_edges().to_lower()
	if not low.begins_with("guest"):
		return false
	var rest := low.substr(5).strip_edges()
	return rest != "" and rest.is_valid_int()


func setup(admin_token: String, being_token: String, visitors_path: String, guests_allowed: bool) -> void:
	admin_digest = digest(admin_token)
	being_digest = digest(being_token)
	visitors_file = visitors_path
	allow_guests = guests_allowed


func is_admin(token: String) -> bool:
	return same(token, admin_digest)


# The admin messages the being's token may send too, with which "op" (world/join_tokens.py,
# BEING_MAY): the session replay's snapshots, which the life's record begins and ends.
const BEING_MAY := {"snapshots": ["begin", "end", "status"]}


func being_may(t: String, m: Dictionary) -> bool:
	if not BEING_MAY.has(t):
		return false
	return str(m.get("op", "status")) in BEING_MAY[t] and same(str(m.get("token", "")), being_digest)


static func is_link(path: String) -> bool:
	var dir := DirAccess.open(path.get_base_dir())
	return dir != null and dir.is_link(path.get_file())


func visitors() -> Dictionary:
	# Read again whenever the file's text changed (joins are rare; the file is small).
	var text := ""
	var link := false
	if visitors_file != "" and FileAccess.file_exists(visitors_file):
		link = is_link(visitors_file)
		text = "" if link else FileAccess.get_file_as_string(visitors_file)
	var stamp := text.hash() if not link else -3
	if stamp == _stamp:
		return _table
	_stamp = stamp
	_table = {}
	problem = ""
	if link:
		problem = "%s is a symbolic link: not trusted" % visitors_file
		return _table
	if text == "":
		return _table
	var parsed = JSON.parse_string(text)
	if typeof(parsed) != TYPE_DICTIONARY or typeof(parsed.get("visitors", {})) != TYPE_DICTIONARY:
		problem = "%s is not a visitors file" % visitors_file
		return _table
	var listed: Dictionary = parsed.get("visitors", {})
	for name_ in listed:
		var entry = listed[name_]
		var sha := str(entry.get("sha256", "")).strip_edges().to_lower() if typeof(entry) == TYPE_DICTIONARY else ""
		if str(name_).strip_edges() != "" and sha.length() == 64 and sha.is_valid_hex_number():
			_table[str(name_).strip_edges().to_lower()] = [str(name_).strip_edges(), sha]
	return _table


func registered(name_: String) -> bool:
	return visitors().has(name_.strip_edges().to_lower())


func taken(name_: String) -> bool:
	# A name the being may not take: a visitor's or a guest's.
	return registered(name_) or is_guest_name(name_)


func admit(kind: String, name_: String, token: String) -> Dictionary:
	# {"name": the name to join as, "admin", "guest"} or {"error": why, "token": false when it
	# was refused for something other than its token}.
	var wanted := name_.strip_edges().left(40)
	var admin := is_admin(token)
	if kind == "being":
		if not admin and not same(token, being_digest):
			return {"error": "joining as the being needs the life's token (the being token, or the admin token)"}
		if wanted == "":
			return {"error": "a body needs a name", "token": false}
		if not admin and taken(wanted):
			return {"error": "%s is a visitor's name: the being cannot take it" % wanted}
		return {"name": wanted, "admin": admin, "guest": false}
	if kind != "visitor":
		return {"error": "a body joins as a 'being' or a 'visitor'", "token": false}
	if admin:
		return {"name": wanted, "admin": true, "guest": false} if wanted != "" else {"error": "a body needs a name", "token": false}
	var known = visitors().get(wanted.to_lower(), null) if wanted != "" else null
	if known != null:
		if same(token, str(known[1])):
			return {"name": str(known[0]), "admin": false, "guest": false}
		return {"error": "%s joins only with their own join token (--join-token-file)" % str(known[0])}
	if token.strip_edges() != "":
		return {"error": "this join token is not %s's" % (wanted if wanted != "" else "anyone")}
	if not allow_guests:
		return {"error": "this world takes known visitors only: give your join token (--join-token-file); the owner can let guests in with --allow-guests"}
	guests += 1
	return {"name": GUEST + str(guests), "admin": false, "guest": true}
