# How the being looks, as world/being.py reads it: world/being.json, the owner's choice (the
# character is from Norway: fair skin, blond hair, blue eyes). Both worlds read the one file,
# so the being looks the same in either (tests/test_being_look.py compares them). The look is
# a Dictionary, as the snapshots carry it:
#   {"skin": "fair", "hair": "blond", "eyes": "blue", "colors": {"skin": [r, g, b], ...}}
# A robot body keeps its robot look (humanoid.gd); the people of the house keep their own.
extends RefCounted

const PARTS := ["skin", "hair", "eyes"]
# world/being.py's Look(), for a checkout without the file.
const DEFAULT := {"skin": "fair", "hair": "blond", "eyes": "blue",
	"colors": {"skin": [0.96, 0.82, 0.74], "hair": [0.88, 0.74, 0.46], "eyes": [0.27, 0.5, 0.8]}}

static var path: String = ""          # --being PATH; default: world/being.json
static var _look: Dictionary = {}


static func default_path() -> String:
	return ProjectSettings.globalize_path("res://").path_join("../being.json").simplify_path()


static func use(path_: String) -> void:
	# The being file this process reads ("" for world/being.json), read again on next use.
	path = path_
	_look = {}


static func look() -> Dictionary:
	if _look.is_empty():
		_look = read(path if path != "" else default_path())
	return _look.duplicate(true)


static func read(file: String) -> Dictionary:
	# The look in file; the default if there is no file. A file that cannot be read, or a
	# word it gives no colour, is said (push_error) and the default is used: a world cannot
	# stop for it, but the owner chose this look and should hear that it was not taken.
	if not FileAccess.file_exists(file):
		return DEFAULT.duplicate(true)
	var data = JSON.parse_string(FileAccess.get_file_as_string(file))
	if typeof(data) != TYPE_DICTIONARY:
		push_error("cannot read the being file %s: the being looks as world/being.py's default" % file)
		return DEFAULT.duplicate(true)
	var chosen: Dictionary = data.get("look", {})
	var palette: Dictionary = data.get("colors", {})
	var out := {"colors": {}}
	for part in PARTS:
		var word := str(chosen.get(part, DEFAULT[part]))
		var known: Dictionary = palette.get(part, {})
		var rgb = known.get(word, null)
		if word == "about" or not (rgb is Array) or rgb.size() != 3:
			push_error("%s: the being's %s is '%s', which 'colors' does not give" % [file, part, word])
			return DEFAULT.duplicate(true)
		out[part] = word
		out["colors"][part] = [float(rgb[0]), float(rgb[1]), float(rgb[2])]
	return out


static func words(look_: Dictionary) -> Dictionary:
	# What someone who sees it can say of it (a seen person's state "look").
	return {"skin": str(look_.get("skin", "")), "hair": str(look_.get("hair", "")), "eyes": str(look_.get("eyes", ""))}


static func color(look_: Dictionary, part: String, otherwise: Color) -> Color:
	var rgb = look_.get("colors", {}).get(part, null)
	if rgb is Array and rgb.size() == 3:
		return Color(float(rgb[0]), float(rgb[1]), float(rgb[2]))
	return otherwise


static func shown(a) -> Dictionary:
	# The look a body shows: its look (a being's, or a look-alike's copy), unless it lives in a
	# robot body, which keeps its robot look; {} for anyone without one.
	if a.look.is_empty() or str(a.spec.get("look", "human")) == "robot":
		return {}
	return a.look
