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
#   * never, as a visitor, under the name of someone who withdrew: the visitors file keeps a
#     salted digest of each such name ("withdrawn": {"salt", "names"}; name_digest, as
#     world/join_tokens.py computes it), and the refusal says they withdrew, whatever the
#     token; a name the file lists as a visitor again (they consented again) joins as before;
#   * never under the name of a registered person who may not visit in person (no consent to
#     their movement being recorded, or consent to an older text): the visitors file lists
#     them under "refused" with why ({name: why}), and the refusal says it, whatever the token.
# Tokens are compared as SHA-256 digests of both sides.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const GUEST := "guest "
static var _tag: RegEx = null
# A visitor's join under the name of someone who withdrew is refused with this
# (world/join_tokens.py, WITHDREW).
const WITHDREW := "%s withdrew from the research and was forgotten: they visit again only after consenting again, with the new join token that gives them (and the visitors file copied to the world PC again)"

var admin_digest := ""
var being_digest := ""
var visitors_file := ""
var allow_guests := false
var guests := 0
var problem := ""                       # why the visitors file cannot be used, if so
var _table: Dictionary = {}             # lower-case name -> [name, sha256]
var _withdrawn_salt := ""               # the names of people who withdrew: their digests' salt
var _withdrawn: Dictionary = {}         # digest -> true
var _refused: Dictionary = {}           # lower-case name -> why they may not visit in person
var _stamp := -2


## A token's SHA-256 (hex), the surrounding whitespace ignored; "" for no token.
static func digest(token: String) -> String:
	var t := token.strip_edges()
	return t.sha256_text() if t != "" else ""


## Whether a token is the one whose digest is stored (never for an empty token or nothing
## stored).
static func same(token: String, stored: String) -> bool:
	var d := digest(token)
	return d != "" and stored != "" and d == stored


## A name as the visitors file keeps the names of people who withdrew: SHA-256 of
## "salt:name", the name stripped and lower-cased (world/join_tokens.py, name_digest). The
## registry also keeps each name's folded digest (fold_name), which only the Spark's checks use.
static func name_digest(name_: String, salt: String) -> String:
	var folded := name_.strip_edges().to_lower()
	if folded == "" or salt == "":
		return ""
	return (salt + ":" + folded).sha256_text()


## A being's name as both worlds keep it (world/join_tokens.py clean_name): one line of
## words, at most 40 characters. Control characters and every space or line break become
## one space (C.blank), and markup goes: a bracketed tag ("[b]", "[color=...]") and any
## bracket left. A name is shown in the owner's talk log (visit.gd) and said to everyone:
## "Ada<U+2028>Owner" or "Ada[/b]: hi [b]Owner" read there as someone else speaking.
static func clean_name(name_: String) -> String:
	if _tag == null:
		_tag = RegEx.create_from_string("\\[[^\\]]*\\]")
	var spaced := ""
	for ch in name_:
		spaced += " " if C.blank(ch.unicode_at(0)) else ch
	spaced = _tag.sub(spaced, "", true).replace("[", "").replace("]", "")
	return " ".join(spaced.split(" ", false)).left(40).strip_edges()


## Whether a name is a guest's ("guest 3", any case), which no one else may take.
static func is_guest_name(name_: String) -> bool:
	var low := name_.strip_edges().to_lower()
	if not low.begins_with("guest"):
		return false
	var rest := low.substr(5).strip_edges()
	return rest != "" and rest.is_valid_int()


## Keeps the digests of the admin and being tokens (never the tokens), the visitors file's
## path, and whether guests may join.
func setup(admin_token: String, being_token: String, visitors_path: String, guests_allowed: bool) -> void:
	admin_digest = digest(admin_token)
	being_digest = digest(being_token)
	visitors_file = visitors_path
	allow_guests = guests_allowed


## Whether a token is the admin token.
func is_admin(token: String) -> bool:
	return same(token, admin_digest)


# The admin messages the being's token may send too, with which "op" (world/join_tokens.py,
# BEING_MAY): the session replay's snapshots, which the life's record begins and ends.
const BEING_MAY := {"snapshots": ["begin", "end", "status"]}


## Whether an admin message of type ``t`` may be sent with the being's token: only
## ``BEING_MAY``'s operations, with the right token.
func being_may(t: String, m: Dictionary) -> bool:
	if not BEING_MAY.has(t):
		return false
	return str(m.get("op", "status")) in BEING_MAY[t] and same(str(m.get("token", "")), being_digest)


## Whether the file at ``path`` is a symbolic link.
static func is_link(path: String) -> bool:
	var dir := DirAccess.open(path.get_base_dir())
	return dir != null and dir.is_link(path.get_file())


## The visitors file's names, {lower-case name: [name, sha256 of their join token]}, and its
## withdrawn names' digests kept beside them. The file is read again whenever its text has
## changed (joins are rare and the file is small). A symbolic link is not followed and a
## file that is not a visitors file lists no one; ``problem`` says why.
func visitors() -> Dictionary:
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
	_withdrawn_salt = ""
	_withdrawn = {}
	_refused = {}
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
	var gone = parsed.get("withdrawn", {})
	if typeof(gone) == TYPE_DICTIONARY and typeof(gone.get("names", [])) == TYPE_ARRAY:
		_withdrawn_salt = str(gone.get("salt", "")).strip_edges()
		for d in gone.get("names", []):
			var low := str(d).strip_edges().to_lower()
			if low.length() == 64 and low.is_valid_hex_number():
				_withdrawn[low] = true
	var held = parsed.get("refused", {})
	if typeof(held) == TYPE_DICTIONARY:
		for name_ in held:
			if str(name_).strip_edges() != "":
				_refused[str(name_).strip_edges().to_lower()] = str(held[name_])
	return _table


## The name of someone who withdrew, and not listed as a visitor again.
func withdrew(name_: String) -> bool:
	if visitors().has(name_.strip_edges().to_lower()):
		return false
	var d := name_digest(name_, _withdrawn_salt)
	return d != "" and _withdrawn.has(d)


## Why the visitors file says this name may not visit in person (no consent for it), or "".
func refused(name_: String) -> String:
	visitors()
	return str(_refused.get(name_.strip_edges().to_lower(), ""))


## Whether the visitors file lists the name, as a visitor or as one who may not visit.
func registered(name_: String) -> bool:
	var low := name_.strip_edges().to_lower()
	return visitors().has(low) or _refused.has(low)


## A name the being may not take: a visitor's or a guest's.
func taken(name_: String) -> bool:
	return registered(name_) or is_guest_name(name_)


## Who a join (``kind`` "being" or "visitor", the name asked for, the token given) joins as,
## by the rules at the top of this file: {"name": the name to join as, "admin", "guest"} or
## {"error": why, "token": false when it was refused for something other than its token}.
## The name is cut to 40 characters (a being's cleaned first: ``clean_name``); each guest
## admitted takes the next number.
func admit(kind: String, name_: String, token: String) -> Dictionary:
	var wanted := clean_name(name_) if kind == "being" else name_.strip_edges().left(40)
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
	if wanted != "" and withdrew(wanted):
		return {"error": WITHDREW % wanted, "token": false}
	if wanted != "" and refused(wanted) != "":
		return {"error": refused(wanted), "token": false}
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
