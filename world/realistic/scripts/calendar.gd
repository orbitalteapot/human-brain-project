# Norway's year, as world/locale.py keeps it: the public holidays (Easter's moving ones by the
# computus) and the days people keep, with English and Norwegian names. Both worlds say the
# same of every date (tests/test_locale.py runs tests/godot_calendar_checks.gd).
extends RefCounted


static func date_string(y: int, m: int, d: int) -> String:
	return "%04d-%02d-%02d" % [y, m, d]


static func _days(date: String) -> int:
	# Days since 1970-01-01 of "YYYY-MM-DD".
	var p := date.split("-")
	return int(Time.get_unix_time_from_datetime_dict({"year": int(p[0]), "month": int(p[1]), "day": int(p[2]),
		"hour": 0, "minute": 0, "second": 0}) / 86400)


static func _from_days(days: int) -> String:
	var d := Time.get_date_dict_from_unix_time(days * 86400)
	return date_string(int(d["year"]), int(d["month"]), int(d["day"]))


static func _weekday(days: int) -> int:
	# 0 Sunday .. 6 Saturday (1970-01-01 was a Thursday).
	return (days + 4) % 7


static func easter(year: int) -> String:
	var a := year % 19
	var b := year / 100
	var c := year % 100
	var d := b / 4
	var e := b % 4
	var f := (b + 8) / 25
	var g := (b - f + 1) / 3
	var h := (19 * a + b - d - g + 15) % 30
	var i := c / 4
	var k := c % 4
	var l := (32 + 2 * e + 2 * i - h - k) % 7
	var m := (a + 11 * h + 22 * l) / 451
	var month := (h + l - 7 * m + 114) / 31
	var day := (h + l - 7 * m + 114) % 31 + 1
	return date_string(year, month, day)


static func _nth_sunday(year: int, month: int, n: int) -> int:
	var first := _days(date_string(year, month, 1))
	return first + (7 - _weekday(first)) % 7 + 7 * (n - 1)


static func year_of_days(year: int) -> Dictionary:
	# {"YYYY-MM-DD": [{"english", "norwegian", "public"}, ...]}, in world/locale.py's order.
	var e := _days(easter(year))
	var out := {}
	var add := func(days: int, english: String, norwegian: String, public: bool) -> void:
		var key := _from_days(days)
		if not out.has(key):
			out[key] = []
		out[key].append({"english": english, "norwegian": norwegian, "public": public})
	add.call(_days(date_string(year, 1, 1)), "New Year's Day", "nyttårsdag", true)
	add.call(e - 3, "Maundy Thursday", "skjærtorsdag", true)
	add.call(e - 2, "Good Friday", "langfredag", true)
	add.call(e, "Easter Sunday", "første påskedag", true)
	add.call(e + 1, "Easter Monday", "andre påskedag", true)
	add.call(_days(date_string(year, 5, 1)), "Labour Day", "arbeidernes dag", true)
	add.call(_days(date_string(year, 5, 17)), "Constitution Day", "syttende mai", true)
	add.call(e + 39, "Ascension Day", "Kristi himmelfartsdag", true)
	add.call(e + 49, "Whit Sunday", "første pinsedag", true)
	add.call(e + 50, "Whit Monday", "andre pinsedag", true)
	add.call(_days(date_string(year, 12, 25)), "Christmas Day", "første juledag", true)
	add.call(_days(date_string(year, 12, 26)), "Boxing Day", "andre juledag", true)
	add.call(_days(date_string(year, 2, 6)), "Sámi National Day", "samefolkets dag", false)
	add.call(_nth_sunday(year, 2, 2), "Mother's Day", "morsdag", false)
	add.call(e - 49, "Shrovetide Sunday", "fastelavnssøndag", false)
	add.call(e - 7, "Palm Sunday", "palmesøndag", false)
	add.call(_days(date_string(year, 6, 23)), "Midsummer Eve", "sankthansaften", false)
	add.call(_nth_sunday(year, 11, 2), "Father's Day", "farsdag", false)
	var eve := _days(date_string(year, 12, 24))
	var advent := eve - _weekday(eve) - 21
	for n in 4:
		add.call(advent + 7 * n, "Advent Sunday %d" % (n + 1), "%d. søndag i advent" % (n + 1), false)
	add.call(_days(date_string(year, 12, 13)), "Saint Lucy's Day", "luciadagen", false)
	add.call(_days(date_string(year, 12, 23)), "Little Christmas Eve", "lille julaften", false)
	add.call(eve, "Christmas Eve", "julaften", false)
	add.call(_days(date_string(year, 12, 31)), "New Year's Eve", "nyttårsaften", false)
	return out


static func observances(date: String) -> Array:
	# What a date ("YYYY-MM-DD") is in Norway: [] for an ordinary day or no date.
	if date.length() < 10:
		return []
	return year_of_days(int(date.substr(0, 4))).get(date.substr(0, 10), [])


static func season(date: String, latitude: float = 59.9) -> String:
	# winter December to February, spring March to May, summer June to August, autumn after
	# (the southern hemisphere the other way round), as world/locale.py's season.
	if date.length() < 7:
		return ""
	var names := ["winter", "spring", "summer", "autumn"]
	var index := (int(date.substr(5, 2)) % 12) / 3
	if latitude < 0.0:
		index = (index + 2) % 4
	return names[index]
