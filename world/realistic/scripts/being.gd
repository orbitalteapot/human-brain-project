# How the being looks, as world/being.py reads it: world/being.json, the owner's choice (the
# character is from Norway: fair skin, blond hair, blue eyes). Both worlds read the one file,
# so the being looks the same in either (tests/test_being_look.py compares them). The look is
# a Dictionary, as the snapshots carry it:
#   {"skin": "fair", "hair": "blond", "eyes": "blue", "colors": {"skin": [r, g, b], ...}}
# A robot body keeps its robot look (humanoid.gd).
# Everyone else is drawn from the same palette (the file's "colors"; world/being.py Looks):
# each person of the house in a look of their own, the words their card's "look" chooses in
# world/household.json (own), anyone else by their name (named), never with the skin and hair
# of the being or of one of the house. Those looks are how people are drawn (humanoid.gd), not
# something said of them: only a being's look, and its look-alike's, is shown (shown).
# tests/looks.json holds both worlds to the same looks.
extends RefCounted

const People = preload("res://scripts/people.gd")
const PARTS := ["skin", "hair", "eyes"]
# world/being.py's Look(), for a checkout without the file.
const DEFAULT := {"skin": "fair", "hair": "blond", "eyes": "blue",
	"colors": {"skin": [0.96, 0.82, 0.74], "hair": [0.88, 0.74, 0.46], "eyes": [0.27, 0.5, 0.8]}}

static var path: String = ""          # --being PATH; default: world/being.json
static var _look: Dictionary = {}
static var _palette: Dictionary = {}


## world/being.json, found from the Godot project's folder (world/realistic).
static func default_path() -> String:
	return ProjectSettings.globalize_path("res://").path_join("../being.json").simplify_path()


## The being file this process reads ("" for world/being.json), read again on next use.
static func use(path_: String) -> void:
	path = path_
	_look = {}
	_palette = {}


## The being's look (a copy), read from the being file the first time it is asked for.
static func look() -> Dictionary:
	if _look.is_empty():
		_look = read(path if path != "" else default_path())
	return _look.duplicate(true)


## The look in file; the default if there is no file. A file that cannot be read, or a
## word it gives no colour, is said (push_error) and the default is used: a world cannot
## stop for it, but the owner chose this look and should hear that it was not taken.
static func read(file: String) -> Dictionary:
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


## The being's own voice, as the being file gives it ("voice": a model of world/voices.py, its
## speaker, pitch and pace), or {} for the voices service's default: what it speaks aloud with
## (scripts/voices.gd).
static func voice() -> Dictionary:
	var file := path if path != "" else default_path()
	if not FileAccess.file_exists(file):
		return {}
	var data = JSON.parse_string(FileAccess.get_file_as_string(file))
	var given = data.get("voice", {}) if typeof(data) == TYPE_DICTIONARY else {}
	if not (given is Dictionary):
		return {}
	var out := {}
	for key in ["model", "speaker", "pitch", "pace"]:
		if given.has(key):
			out[key] = given[key]
	return out


## The colour the being file gives each word, part by part ("colors"), in the file's order:
## the one palette everyone is drawn from (world/being.py load_palette). Without a file,
## only the default look's own three words.
static func palette() -> Dictionary:
	if _palette.is_empty():
		_palette = read_palette(path if path != "" else default_path())
	return _palette


## The being file's palette ("colors"), part by part, with the "about" notes and anything
## that is not an [r, g, b] left out; without a file, the default look's own three words.
## ``palette`` keeps it once read.
static func read_palette(file: String) -> Dictionary:
	var out := {}
	if not FileAccess.file_exists(file):
		for part in PARTS:
			out[part] = {DEFAULT[part]: DEFAULT["colors"][part].duplicate()}
		return out
	var data = JSON.parse_string(FileAccess.get_file_as_string(file))
	var colors = data.get("colors", {}) if data is Dictionary else {}
	for part in PARTS:
		var known = colors.get(part, {}) if colors is Dictionary else {}
		var words := {}
		if known is Dictionary:
			for word in known:
				var rgb = known[word]
				if str(word) != "about" and rgb is Array and rgb.size() == 3:
					words[str(word)] = [float(rgb[0]), float(rgb[1]), float(rgb[2])]
		out[part] = words
	return out


## The look chosen in words ({"skin", "hair", "eyes"}), with the colours the palette gives
## them, as a being's look is kept; {} if a word is not in the palette.
static func in_words(chosen) -> Dictionary:
	if not (chosen is Dictionary):
		return {}
	var known := palette()
	var out := {"colors": {}}
	for part in PARTS:
		var word := str(chosen.get(part, ""))
		if not known[part].has(word):
			return {}
		out[part] = word
		out["colors"][part] = known[part][word].duplicate()
	return out


## The household's cards (scripts/people.gd: --household PATH, else world/household.json);
## none, and nothing said, where there is no household file (a visit client on its own).
static func _household() -> Array:
	var file: String = People.household_path if People.household_path != "" else People.default_path()
	return People.household() if FileAccess.file_exists(file) else []


## A person of the house's own look (their card's "look"), or {} for anyone without one.
static func own(name_: String) -> Dictionary:
	for card in _household():
		var chosen = card.get("look", null)
		if str(card.get("name", "")) == name_ and chosen is Dictionary and not chosen.is_empty():
			var look_ := in_words(chosen)
			if look_.is_empty():
				push_error("the household file: %s's look %s chooses a word the being file's 'colors' does not give; drawn by the name" % [name_, JSON.stringify(chosen)])
			return look_
	return {}


## String.hash (djb2, 32 bits) with its bits mixed (MurmurHash3's finaliser): world/being.py
## mixed_hash. A GDScript int is a signed 64-bit one, so the products are kept to 32 bits.
static func mixed_hash(text: String) -> int:
	var h: int = text.hash()
	h ^= h >> 16
	h = _times(h, 0x85ebca6b)
	h ^= h >> 13
	h = _times(h, 0xc2b2ae35)
	return h ^ (h >> 16)


## a * b modulo 2^32, for a and b under 2^32, without a product past 2^48.
static func _times(a: int, b: int) -> int:
	return (a * (b & 0xffff) + (((a * (b >> 16)) & 0xffff) << 16)) & 0xffffffff


## Someone without a look of their own (a visitor), by their name (world/being.py
## Looks.named): the skin by mixed_hash's remainder by the number of skins, the hair by what
## is left, then the eyes; where that skin and hair are the being's or one of the house's,
## the next hair, until they are no one's.
static func named(name_: String) -> Dictionary:
	var known := palette()
	var skins: Array = known["skin"].keys()
	var hairs: Array = known["hair"].keys()
	var eyes: Array = known["eyes"].keys()
	if skins.is_empty() or hairs.is_empty() or eyes.is_empty():
		return {}
	var taken := {}
	var faces := [look()]
	for card in _household():
		faces.append(in_words(card.get("look", null)))
	for f in faces:
		if not f.is_empty():
			taken[str(f["skin"]) + "|" + str(f["hair"])] = true
	var tint := mixed_hash(name_)
	var skin: int = tint % skins.size()
	tint /= skins.size()
	var hair: int = tint % hairs.size()
	tint /= hairs.size()
	var eye: int = tint % eyes.size()
	for step in hairs.size():
		if not taken.has(str(skins[skin]) + "|" + str(hairs[(hair + step) % hairs.size()])):
			hair = (hair + step) % hairs.size()
			break
	return in_words({"skin": skins[skin], "hair": hairs[hair], "eyes": eyes[eye]})


## How someone is drawn who shows no look: their own, else their name's.
static func drawn(name_: String) -> Dictionary:
	var own_ := own(name_)
	return own_ if not own_.is_empty() else named(name_)


## What someone who sees it can say of it (a seen person's state "look").
static func words(look_: Dictionary) -> Dictionary:
	return {"skin": str(look_.get("skin", "")), "hair": str(look_.get("hair", "")), "eyes": str(look_.get("eyes", ""))}


## The colour a look gives a part ("skin", "hair", "eyes"), or ``otherwise`` when it gives
## none.
static func color(look_: Dictionary, part: String, otherwise: Color) -> Color:
	var rgb = look_.get("colors", {}).get(part, null)
	if rgb is Array and rgb.size() == 3:
		return Color(float(rgb[0]), float(rgb[1]), float(rgb[2]))
	return otherwise


## The look a body shows: its look (a being's, or a look-alike's copy), unless it lives in a
## robot body, which keeps its robot look; {} for anyone without one.
static func shown(a) -> Dictionary:
	if a.look.is_empty() or str(a.spec.get("look", "human")) == "robot":
		return {}
	return a.look
