# The year where the house is: the sun, the air outside, snow, the weather, the flag, and the
# house's own clock. This is world/seasons.py (and the clock rule of world/locale.py) in
# GDScript: the same arithmetic in the same order, read from the same world/locale.json, so
# both worlds have the same sun, cold, snow, showers and flag on the same date and hour
# (tests/test_seasons.py runs tests/godot_seasons_checks.gd and compares). Dates are
# "YYYY-MM-DD" strings; "here" is the locale as a Dictionary (locale(), with any --latitude
# and --longitude given on the command line).
extends RefCounted

const V = preload("res://scripts/variation.gd")
const Calendar = preload("res://scripts/calendar.gd")

const SNOW_BELOW_C := 1.0          # a day's precipitation is snow below this mean (°C)
const MELT_MM_PER_C := 3.0         # degree-day melt, mm of water a day per °C above freezing
const CM_PER_MM := 0.2             # a mm of water is this many cm of snow lying
const FRESH_CM_PER_HOUR := 1.0     # a snow shower's fresh snow
const SETTLE_PER_DAY := 0.1        # fresh snow packs down: this share of its depth a day
const TWILIGHT_DEG := -10.0        # no daylight with the sun this far down...
const DAY_DEG := 8.0               # ...full day this far up
const SUNSET_DEG := -0.833         # the sun's centre at sunset (refraction and its disc)
const COMFORT_C := 22.0            # warmth 0.5 (world/sensors.py's ThermalSpec scale)
const C_PER_WARMTH := 40.0
const SHOWER_CHANCE := 0.3
const SHOWER_FROM := 8.0
const SHOWER_SPAN := 10.0
const SHOWER_HOURS := 2.0
const NOMINAL_YEAR := 2027         # a dateless world's sun, if asked to be the real one

const OSLO := {"country": "Norway", "place": "Oslo", "latitude": 59.91, "longitude": 10.75,
	"timezone": "Europe/Oslo", "utc_offset_hours": 1.0, "summer_time": "eu",
	"min_c": [-4.7, -4.8, -2.3, 1.4, 6.0, 10.2, 12.9, 12.1, 8.2, 3.7, -0.1, -3.9],
	"max_c": [0.1, 0.9, 4.8, 10.6, 16.0, 19.9, 22.3, 20.9, 16.0, 9.6, 4.4, 0.9],
	"precipitation_mm": [63.0, 46.0, 46.0, 47.0, 66.0, 80.0, 87.0, 103.0, 86.0, 96.0, 89.0, 66.0]}

static var _here: Dictionary = {}
static var _seasons: Dictionary = {}     # "lat|start" -> water in the snow at each day's start
static var _fresh: Dictionary = {}       # "climate|seed|start" -> the showers' snow at each day's start


# ------------------------------------------------------------------------- the locale --
## world/locale.json, found from the Godot project's folder (world/realistic).
static func locale_path() -> String:
	return ProjectSettings.globalize_path("res://").path_join("../locale.json").simplify_path()


## world/locale.json, as world/locale.py reads it (Oslo's defaults for what it does not say).
##
## Read once and kept; its numbers are floats however the file writes them.
static func locale() -> Dictionary:
	if _here.is_empty():
		var here: Dictionary = OSLO.duplicate(true)
		var path := locale_path()
		if FileAccess.file_exists(path):
			var data = JSON.parse_string(FileAccess.get_file_as_string(path))
			if typeof(data) == TYPE_DICTIONARY:
				for key in ["country", "place", "latitude", "longitude", "timezone", "utc_offset_hours", "summer_time"]:
					if data.has(key):
						here[key] = data[key]
				var climate: Dictionary = data.get("climate", {})
				for key in ["min_c", "max_c", "precipitation_mm"]:
					if climate.get(key, []).size() == 12:
						here[key] = climate[key]
		for key in ["latitude", "longitude", "utc_offset_hours"]:
			here[key] = float(here[key])
		_here = here
	return _here


# ---------------------------------------------------------------------------- dates --
## A date's [year, month, day].
static func ymd(date: String) -> Array:
	return [int(date.substr(0, 4)), int(date.substr(5, 2)), int(date.substr(8, 2))]


## Days since 1970-01-01.
static func day_number(date: String) -> int:
	var p := ymd(date)
	return int(Time.get_unix_time_from_datetime_dict({"year": p[0], "month": p[1], "day": p[2],
		"hour": 0, "minute": 0, "second": 0}) / 86400)


## The date ("YYYY-MM-DD") a number of days after 1970-01-01.
static func date_of(days: int) -> String:
	var d := Time.get_date_dict_from_unix_time(days * 86400)
	return "%04d-%02d-%02d" % [int(d["year"]), int(d["month"]), int(d["day"])]


## How many days a month of a year has.
static func days_in_month(year: int, month: int) -> int:
	if month == 12:
		return 31
	return day_number("%04d-%02d-01" % [year, month + 1]) - day_number("%04d-%02d-01" % [year, month])


## How many days a year has (366 in a Gregorian leap year).
static func days_in_year(year: int) -> int:
	return 366 if (year % 4 == 0 and year % 100 != 0) or year % 400 == 0 else 365


## A date's day of the year, 1 for 1 January.
static func day_of_year(date: String) -> int:
	return day_number(date) - day_number("%04d-01-01" % ymd(date)[0]) + 1


## The date a dateless world's sun is drawn on: day N is day 172 + N of the year.
##
## Day 1 is 22 June, just after midsummer, when the days are longest.
static func nominal_date(day: int) -> String:
	return date_of(day_number("%04d-01-01" % NOMINAL_YEAR) + 171 + day)


# ------------------------------------------------------------------- the house's clock --
static func _last_sunday(year: int, month: int) -> int:
	var last := day_number("%04d-%02d-01" % [year, month + 1]) - 1
	return last - (last + 4) % 7                       # (days + 4) % 7: 0 Sunday


## The house's offset from UTC when its wall clock says ``hours`` on ``date`` (the zone's
## rule: world/locale.py's rule_offset, which the zone database agrees with).
##
## With EU summer time, the clock is an hour ahead from the last Sunday of March to the last
## Sunday of October.
static func utc_offset(here: Dictionary, date: String, hours: float) -> float:
	var base := float(here["utc_offset_hours"])
	if str(here.get("summer_time", "")) != "eu":
		return base
	var year: int = ymd(date)[0]
	var day := day_number(date)
	var spring := _last_sunday(year, 3)
	var autumn := _last_sunday(year, 10)
	var after_spring := day > spring or (day == spring and hours >= base + 2.0)
	var before_autumn := day < autumn or (day == autumn and hours < base + 2.0)
	return base + 1.0 if after_spring and before_autumn else base


## The offset at a Unix time (summer time changes at 01:00 UTC).
static func utc_offset_at(here: Dictionary, unix: float) -> float:
	var base := float(here["utc_offset_hours"])
	if str(here.get("summer_time", "")) != "eu":
		return base
	var year := int(Time.get_date_dict_from_unix_time(int(floor(unix)))["year"])
	var spring := _last_sunday(year, 3) * 86400.0 + 3600.0
	var autumn := _last_sunday(year, 10) * 86400.0 + 3600.0
	return base + 1.0 if unix >= spring and unix < autumn else base


## The house's wall clock at a Unix time, as seconds since 1970-01-01 00:00 on that clock:
## whatever zone the machine keeps, the world's real clock is the house's.
static func wall_seconds(here: Dictionary, unix: float) -> float:
	return unix + utc_offset_at(here, unix) * 3600.0


# ---------------------------------------------------------------------------- the sun --
## Hermite smoothstep: 0 below ``edge0``, 1 above ``edge1``, and an S-curve between
## (consts.gd's, kept here so this script stands alone as world/seasons.py does).
static func smooth(edge0: float, edge1: float, x: float) -> float:
	var t := clampf((x - edge0) / (edge1 - edge0), 0.0, 1.0)
	return t * t * (3.0 - 2.0 * t)


## The reference world's daylight level at an hour: it comes up from 05:30 to 07:00 and goes
## down from 19:30 to 21:00, whatever the date.
static func reference_level(hours: float) -> float:
	return smooth(5.5, 7.0, hours) * (1.0 - smooth(19.5, 21.0, hours))


## [declination (radians), the equation of time (minutes)]
##
## NOAA's general solar position formulas (Spencer's series in the fractional year), at a
## UTC hour of the date.
static func _solar_terms(date: String, utc_hours: float) -> Array:
	var n := day_of_year(date)
	var g := 2.0 * PI / days_in_year(ymd(date)[0]) * (n - 1 + (utc_hours - 12.0) / 24.0)
	var eqtime := 229.18 * (0.000075 + 0.001868 * cos(g) - 0.032077 * sin(g)
		- 0.014615 * cos(2.0 * g) - 0.040849 * sin(2.0 * g))
	var decl := (0.006918 - 0.399912 * cos(g) + 0.070257 * sin(g) - 0.006758 * cos(2.0 * g)
		+ 0.000907 * sin(2.0 * g) - 0.002697 * cos(3.0 * g) + 0.00148 * sin(3.0 * g))
	return [decl, eqtime]


## [elevation, plan heading] of the sun, radians: heading 0 east, anticlockwise, north PI/2.
## (An Array, not a Vector2: a Vector2 holds single precision, and both worlds keep double.)
##
## ``offset`` is the house's UTC offset when the caller knows it already; by default the
## zone's rule gives it.
static func sun_angles(here: Dictionary, date: String, hours: float, offset: float = INF) -> Array:
	if offset == INF:
		offset = utc_offset(here, date, hours)
	var utc_hours := hours - offset
	var terms := _solar_terms(date, utc_hours)
	var decl: float = terms[0]
	var lat := deg_to_rad(float(here["latitude"]))
	var true_solar: float = utc_hours * 60.0 + float(terms[1]) + 4.0 * float(here["longitude"])
	var hour_angle := deg_to_rad(true_solar / 4.0 - 180.0)
	var sin_e := sin(lat) * sin(decl) + cos(lat) * cos(decl) * cos(hour_angle)
	var elevation := asin(clampf(sin_e, -1.0, 1.0))
	var from_north := atan2(sin(hour_angle), cos(hour_angle) * sin(lat) - tan(decl) * cos(lat)) + PI
	return [elevation, PI / 2.0 - from_north]


## The daylight level (0 night, 1 full day) with the sun at an elevation: nothing below
## TWILIGHT_DEG, full day above DAY_DEG, smooth between.
static func level_of(elevation: float) -> float:
	return smooth(deg_to_rad(TWILIGHT_DEG), deg_to_rad(DAY_DEG), elevation)


## The daylight level at the house at a wall-clock hour of a date.
static func sun_level(here: Dictionary, date: String, hours: float) -> float:
	return level_of(float(sun_angles(here, date, hours)[0]))


## Wall-clock hours of sunset; 24 where the sun does not set, noon by the sun where it does
## not rise.
static func sunset(here: Dictionary, date: String) -> float:
	var offset := utc_offset(here, date, 12.0)
	var terms := _solar_terms(date, 12.0 - offset)
	var decl: float = terms[0]
	var lat := deg_to_rad(float(here["latitude"]))
	var cos_h := (sin(deg_to_rad(SUNSET_DEG)) - sin(lat) * sin(decl)) / (cos(lat) * cos(decl))
	if cos_h <= -1.0:
		return 24.0
	var half_day := rad_to_deg(acos(minf(cos_h, 1.0)))
	var true_solar := 720.0 + 4.0 * half_day
	return (true_solar - float(terms[1]) - 4.0 * float(here["longitude"])) / 60.0 + offset


# --------------------------------------------------------------------- the air outside --
## A value of a monthly climate table on a date, read as each month's value at its middle
## and interpolated between them (December and January meet across the year's end).
static func _monthly(values: Array, date: String) -> float:
	var p := ymd(date)
	var position: float = (p[1] - 1) + (p[2] - 0.5) / days_in_month(p[0], p[1]) - 0.5
	var first := floorf(position)
	var part := position - first
	var a := float(values[posmod(int(first), 12)])
	var b := float(values[posmod(int(first) + 1, 12)])
	return a * (1.0 - part) + b * part


## The mean air temperature outside on a date (°C): halfway between the day's normal low and
## high.
static func day_mean_c(here: Dictionary, date: String) -> float:
	return (_monthly(here["min_c"], date) + _monthly(here["max_c"], date)) * 0.5


## The air outside at a wall-clock hour of a date (°C): the day's normal low at 03:00 and
## high at 15:00, on a cosine between.
static func outdoor_c(here: Dictionary, date: String, hours: float) -> float:
	var low := _monthly(here["min_c"], date)
	var high := _monthly(here["max_c"], date)
	var shape := 0.5 - 0.5 * cos(2.0 * PI * (hours - 3.0) / 24.0)
	return low + (high - low) * shape


## A temperature on the warmth scale bodies feel (0..1): 0.5 at COMFORT_C, one unit per
## C_PER_WARMTH degrees.
static func warmth_of(celsius: float) -> float:
	return 0.5 + (celsius - COMFORT_C) / C_PER_WARMTH


# ----------------------------------------------------------------------------- snow --
## The start of the snow year a date falls in: the first of the month two after the warmest
## (in Oslo, 1 September), on or before the date.
static func _season_start(here: Dictionary, date: String) -> String:
	var warmest := 0
	var best := -INF
	for m in 12:
		var mean := (float(here["min_c"][m]) + float(here["max_c"][m])) * 0.5
		if mean > best:
			best = mean
			warmest = m
	var month := warmest + 2
	var year: int = ymd(date)[0]
	if month > 12:
		month -= 12
	var start := "%04d-%02d-01" % [year, month]
	return start if day_number(start) <= day_number(date) else "%04d-%02d-01" % [year - 1, month]


## The water lying as snow (mm) at the start of each day of a snow year from ``start``: a
## day colder than SNOW_BELOW_C on average adds its share of the month's precipitation, and
## a day above freezing melts MELT_MM_PER_C a degree. Worked out once per climate and year,
## and kept.
static func _season(here: Dictionary, start: String) -> PackedFloat64Array:
	var key := "%s|%s|%s|%s" % [str(here["min_c"]), str(here["max_c"]), str(here["precipitation_mm"]), start]
	if _seasons.has(key):
		return _seasons[key]
	var water := 0.0
	var out := PackedFloat64Array()
	var day := day_number(start)
	for _i in 367:
		out.append(water)
		var date := date_of(day)
		var mean := day_mean_c(here, date)
		if mean < SNOW_BELOW_C:
			var p := ymd(date)
			water += float(here["precipitation_mm"][p[1] - 1]) / days_in_month(p[0], p[1])
		if mean > 0.0:
			water = maxf(water - MELT_MM_PER_C * mean, 0.0)
		day += 1
	_seasons[key] = out
	return out


## The snow lying on the ground on a date (cm), from the climate alone (world/seasons.py's
## snow_cm).
static func snow_cm(here: Dictionary, date: String) -> float:
	var start := _season_start(here, date)
	return _season(here, start)[day_number(date) - day_number(start)] * CM_PER_MM


# -------------------------------------------------------------------------- weather --
## A number in [0, 1) fixed by the seed, the date and what it is for: the same in both
## worlds (the same hash as variation.gd), so they have the same showers.
static func _dice(seed_value: int, date: String, key: String) -> float:
	return float(V.fmix(V.fnv("%d|%s|%s" % [seed_value, date, key]))) / 4294967296.0


## When the day's shower begins (wall hours), or -1 for a dry day.
##
## Three days in ten have a two-hour shower, beginning between 08:00 and 18:00.
static func shower(seed_value: int, date: String) -> float:
	if _dice(seed_value, date, "rain") >= SHOWER_CHANCE:
		return -1.0
	return SHOWER_FROM + SHOWER_SPAN * _dice(seed_value, date, "rain/start")


## Whether the day's shower is falling at a wall-clock hour.
static func precipitating(seed_value: int, date: String, hours: float) -> bool:
	var start := shower(seed_value, date)
	return start >= 0.0 and hours >= start and hours < start + SHOWER_HOURS


## Whether the day's shower falls as snow: the air colder than SNOW_BELOW_C when it begins.
static func snow_shower(here: Dictionary, seed_value: int, date: String) -> bool:
	var start := shower(seed_value, date)
	return start >= 0.0 and outdoor_c(here, date, start) < SNOW_BELOW_C


## Fresh snow from the showers (cm) at the start of each day of a year from start: a day's snow
## shower adds its snow, then at the day's end a day above freezing melts some and the rest
## settles (world/seasons.py's _fresh_season).
static func _fresh_season(here: Dictionary, seed_value: int, start: String) -> PackedFloat64Array:
	var key := "%s|%s|%s|%d|%s|%s" % [str(here["min_c"]), str(here["max_c"]), str(here["precipitation_mm"]),
		seed_value, start, str([here["latitude"], here["longitude"], here["utc_offset_hours"]])]
	if _fresh.has(key):
		return _fresh[key]
	var lying := 0.0
	var out := PackedFloat64Array()
	var day := day_number(start)
	for _i in 367:
		out.append(lying)
		var date := date_of(day)
		if snow_shower(here, seed_value, date):
			lying += FRESH_CM_PER_HOUR * SHOWER_HOURS
		var mean := day_mean_c(here, date)
		if mean > 0.0:
			lying = maxf(lying - MELT_MM_PER_C * mean * CM_PER_MM, 0.0)
		lying *= 1.0 - SETTLE_PER_DAY
		day += 1
	_fresh[key] = out
	return out


## The showers' snow lying now (cm): what earlier snow showers left (melted when mild, settled)
## and what today's has added so far.
static func fresh_cm(here: Dictionary, seed_value: int, date: String, hours: float) -> float:
	var start := _season_start(here, date)
	var lying: float = _fresh_season(here, seed_value, start)[day_number(date) - day_number(start)]
	var begins := shower(seed_value, date)
	if begins >= 0.0 and hours >= begins and snow_shower(here, seed_value, date):
		lying += FRESH_CM_PER_HOUR * minf(hours - begins, SHOWER_HOURS)
	return lying


# -------------------------------------------------------------------------- the flag --
## [up, down] wall hours on a flag day, [] on an ordinary one: up at 08:00 from March to
## October, 09:00 from November to February; down at sunset, by 21:00 at the latest.
static func flag_hours(here: Dictionary, date: String) -> Array:
	if Calendar.flag_day(date).is_empty():
		return []
	var month: int = ymd(date)[1]
	var up := 8.0 if month >= 3 and month <= 10 else 9.0
	return [up, minf(21.0, sunset(here, date))]


## Whether the flag is up at a wall-clock hour of a date.
static func flag_flying(here: Dictionary, date: String, hours: float) -> bool:
	var h := flag_hours(here, date)
	return not h.is_empty() and hours >= float(h[0]) and hours < float(h[1])


# The Midsummer Eve bonfire in the garden's fire pit, 20:30 to 23:00 on 23 June.
const BONFIRE_HOURS := [20.5, 23.0]


## Whether the Midsummer Eve bonfire is burning at a wall-clock hour of a date.
static func bonfire(date: String, hours: float) -> bool:
	var p := ymd(date)
	return p[1] == 6 and p[2] == 23 and hours >= BONFIRE_HOURS[0] and hours < BONFIRE_HOURS[1]
