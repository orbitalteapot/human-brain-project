# The household's days in Norway, as world/household_days.py keeps them in the reference world:
# where they live (world/locale.json: "You live here with us in Oslo, Norway."), and, from the
# world's date (world.date_string(); "" keeps no calendar and changes nothing), the day in their
# first greeting ("God jul!"), what day it is and why when asked, the days that change what they do
# (Christmas Eve dinner together, the seventeenth of May, Midsummer Eve, New Year's Eve; a public
# holiday's "holiday" schedule), the season's small talk (the season by the date alone, never the
# weather now), and the date and the place for a model's context. Everything said is in the
# household file's "home", "days" and "seasons" sections, which both worlds read; the vectors in
# tests/people_days.json keep the two worlds saying the same (tests/test_household_days.py).
extends RefCounted

const Calendar = preload("res://scripts/calendar.gd")

const WEEKDAYS := ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
const MONTHS := ["January", "February", "March", "April", "May", "June", "July", "August",
	"September", "October", "November", "December"]

static var locale_path: String = ""          # tests; default: world/locale.json
static var _locale: Dictionary = {}
static var _patterns: Dictionary = {}         # pattern text -> RegEx


## people.gd, loaded when first needed: it preloads this script, and a preload each way
## would be a cycle.
static func _people():
	return load("res://scripts/people.gd")


## The household file, as people.gd reads it (its "home", "days" and "seasons" sections are
## this script's).
static func data() -> Dictionary:
	return _people().data()


## world/locale.json, as world/locale.py reads it: Oslo, Norway when there is no file.
static func locale() -> Dictionary:
	if _locale.is_empty():
		var path: String = locale_path if locale_path != "" else \
			ProjectSettings.globalize_path("res://").path_join("../locale.json").simplify_path()
		var out := {"country": "Norway", "place": "Oslo", "latitude": 59.91, "longitude": 10.75,
			"timezone": "Europe/Oslo", "language": "English"}
		if FileAccess.file_exists(path):
			var parsed = JSON.parse_string(FileAccess.get_file_as_string(path))
			if typeof(parsed) == TYPE_DICTIONARY:
				for k in out:
					if parsed.has(k):
						out[k] = parsed[k]
			else:
				push_error("cannot read the locale file %s" % path)
		_locale = out
	return _locale


## "Oslo, Norway": the place and the country, as said (world/locale.py's Locale.where).
static func where() -> String:
	var parts := []
	for k in ["place", "country"]:
		if str(locale()[k]) != "":
			parts.append(str(locale()[k]))
	return ", ".join(parts)


static func _re(pattern: String) -> RegEx:
	if not _patterns.has(pattern):
		var re := RegEx.create_from_string(pattern)
		if re == null or not re.is_valid():
			push_error("household days: a pattern does not compile: %s" % pattern)
			re = null
		_patterns[pattern] = re
	return _patterns[pattern]


static func _matches(patterns: Array, text: String) -> bool:
	for p in patterns:
		var re = _re(str(p))
		if re != null and re.search(text) != null:
			return true
	return false


## The date ("YYYY-MM-DD") of world day d (today when d < 0); "" when the clock keeps none.
static func date_of(world, d: int = -1) -> String:
	var today: String = world.date_string()
	if today == "" or d < 0 or d == world.day():
		return today
	return Calendar._from_days(Calendar._days(today) + d - world.day())


## [[observance, its entry in the household file's days.kept], ...], in the calendar's order.
static func kept(date: String) -> Array:
	var out := []
	if date == "":
		return out
	var days: Dictionary = data().get("days", {}).get("kept", {})
	for o in Calendar.observances(date):
		var spec = days.get(str(o["english"]), null)
		if spec is Dictionary:
			out.append([o, spec])
	return out


## Whether the date is a public holiday in Norway.
static func public_holiday(date: String) -> bool:
	for o in Calendar.observances(date):
		if bool(o["public"]):
			return true
	return false


## The greeting a kept day puts in their first line ("God jul!"), or "".
static func greeting(date: String) -> String:
	for pair in kept(date):
		if str(pair[1].get("greeting", "")) != "":
			return str(pair[1]["greeting"])
	return ""


static func _weekday(date: String) -> String:
	return WEEKDAYS[Calendar._weekday(Calendar._days(date))]


## What they say when asked what day it is: a kept day's own words, else the day's name in
## English and Norwegian, else the household file's ordinary words ("It's Thursday, 3
## December.").
static func day_words(date: String) -> String:
	for pair in kept(date):
		if str(pair[1].get("today", "")) != "":
			return str(pair[1]["today"])
	var found: Array = Calendar.observances(date)
	if not found.is_empty():
		return "It's %s, %s." % [found[0]["english"], found[0]["norwegian"]]
	var ordinary := str(data().get("days", {}).get("ordinary", "It's {weekday}, {day} {month}."))
	return ordinary.format({"weekday": _weekday(date), "day": int(date.substr(8, 2)),
		"month": MONTHS[int(date.substr(5, 2)) - 1]})


## Their answer when ``text`` asks where they live (the household file's "home" patterns),
## with the place said; "" when it does not ask.
static func home_answer(text: String) -> String:
	for pair in data().get("home", {}).get("asks", []):
		var re = _re(str(pair[0]))
		if re != null and re.search(text) != null:
			return str(pair[1]).format({"where": where(), "place": str(locale()["place"]),
				"country": str(locale()["country"])})
	return ""


## Their answer when ``text`` asks what day it is; "" when it does not ask, or the clock
## keeps no date.
static func day_answer(date: String, text: String) -> String:
	if date == "":
		return ""
	if _matches(data().get("days", {}).get("asks", []), text):
		return day_words(date)
	return ""


## The season at the house on a date (the southern hemisphere's when the house is there).
static func season_of(date: String) -> String:
	return Calendar.season(date, float(locale()["latitude"]))


## Their answer when ``text`` asks what season it is; "" when it does not ask, or the clock
## keeps no date.
static func season_answer(date: String, text: String) -> String:
	if date == "":
		return ""
	var seasons: Dictionary = data().get("seasons", {})
	if _matches(seasons.get("asks", []), text):
		return str(seasons.get("answer", "It's {season} now.")).format({"season": season_of(date)})
	return ""


## Where it lives, what day it is, what season: their answer, or "" (minds.gd asks this first).
static func answer(world, text: String) -> String:
	var said := home_answer(text)
	if said == "":
		said = day_answer(date_of(world), text)
	if said == "":
		said = season_answer(date_of(world), text)
	return said


## Lines for their small talk today: the day's, then the season's ([] without a date).
static func talk(date: String) -> Array:
	var lines := []
	if date == "":
		return lines
	for pair in kept(date):
		for line in pair[1].get("talk", []):
			lines.append(str(line))
	for line in data().get("seasons", {}).get(season_of(date), []):
		lines.append(str(line))
	return lines


## Saturday or Sunday ("YYYY-MM-DD"): no work, no school.
static func weekend(date: String) -> bool:
	var weekday := int(Time.get_datetime_dict_from_datetime_string(date + "T12:00:00", true)["weekday"])
	return weekday == 0 or weekday == 6


## A person's day on date: a kept day's schedule for them, else on a public holiday or a
## weekend their card's "holiday", else their usual one (always without a date).
static func schedule_on(person_name: String, usual: Array, date: String) -> Array:
	if date == "":
		return usual
	for pair in kept(date):
		var mine = pair[1].get("schedule", {}).get(person_name, null)
		if mine is Array:
			return mine
	if public_holiday(date) or weekend(date):
		for card in data().get("household", []):
			if str(card.get("name", "")) == person_name and card.get("holiday", []) is Array \
					and not card.get("holiday", []).is_empty():
				return card["holiday"]
	return usual


## A role card as a model reads it: {where} (and {place}, {country}) said.
static func role(card: Dictionary) -> String:
	return str(card.get("role", "")).replace("{where}", where()).replace("{place}", str(locale()["place"])) \
		.replace("{country}", str(locale()["country"]))


## What a model is told of the day and the place, as one line: "Today is Thursday, 24
## December 2026: Christmas Eve (julaften). You live in Oslo, Norway, where it is winter."
## As world/household_days.py's context.
static func context(date: String) -> String:
	if date == "":
		return "You live in %s." % where()
	var said := "Today is %s, %d %s %d" % [_weekday(date), int(date.substr(8, 2)),
		MONTHS[int(date.substr(5, 2)) - 1], int(date.substr(0, 4))]
	var found: Array = Calendar.observances(date)
	if not found.is_empty():
		var names := []
		for o in found:
			names.append("%s (%s)" % [o["english"], o["norwegian"]])
		said += ": " + " and ".join(names)
	return "%s. You live in %s, where it is %s." % [said, where(), season_of(date)]


## For a model's context (a hosted person's perception): as world/household_days.py's today.
##
## {"where", "date" (null without one), "weekday", "season", "observances", "words":
## ``context``'s line}.
static func today(world) -> Dictionary:
	var date := date_of(world)
	var out := {"where": where(), "date": null}
	if date == "":
		out["words"] = context("")
		return out
	var found := []
	for o in Calendar.observances(date):
		found.append({"english": o["english"], "norwegian": o["norwegian"], "public": o["public"]})
	out["date"] = date
	out["weekday"] = _weekday(date)
	out["season"] = season_of(date)
	out["observances"] = found
	out["words"] = context(date)
	return out
