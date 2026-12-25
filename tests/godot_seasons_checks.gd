# scripts/seasons.gd on the dates, hours and instants a JSON file names, and a Godot world with
# a date living through them: printed as one "CHECKS {json}" line for tests/test_seasons.py to
# compare with world/seasons.py, world/locale.py and the reference world.
extends SceneTree

const Seasons = preload("res://scripts/seasons.gd")
const Calendar = preload("res://scripts/calendar.gd")
const WorldScript = preload("res://scripts/world.gd")


func _initialize() -> void:
	create_timer(240.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


func _options(extra: Dictionary) -> Dictionary:
	var o := {"clock": "sim", "start": "07:00", "day": 1, "date": "", "speed": 1.0, "seed": 0,
		"people": false, "weather": false, "reveal_reflections": true, "quality": "low", "placeholders": true,
		"no_view": true, "sun": "auto", "mind": "template", "mind_model": "local", "mind_key_env": "",
		"lockstep": true, "smooth": false, "library": "", "household": "", "body": "", "sensors": "", "home": "",
		"vary": false, "vary_seed": 0, "vary_level": 0.5, "vary_every": "day"}
	o.merge(extra, true)
	return o


func _world(extra: Dictionary):
	var world = WorldScript.new()
	root.add_child(world)
	world.lockstep = true
	world.setup(_options(extra))
	return world


func _main() -> void:
	await process_frame
	var argv := OS.get_cmdline_user_args()
	var asked: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(argv[0]))
	var here := Seasons.locale()
	var seed_value := int(asked["seed"])
	var out := {"locale": here, "points": [], "days": [], "instants": [], "worlds": []}
	for point in asked["points"]:
		var date := str(point[0])
		var hours := float(point[1])
		var a: Array = Seasons.sun_angles(here, date, hours)
		out["points"].append({"offset": Seasons.utc_offset(here, date, hours), "elevation": a[0], "heading": a[1],
			"level": Seasons.level_of(a[0]), "outdoor_c": Seasons.outdoor_c(here, date, hours),
			"snow_cm": Seasons.snow_cm(here, date), "precipitating": Seasons.precipitating(seed_value, date, hours),
			"snow_shower": Seasons.snow_shower(here, seed_value, date),
			"fresh_cm": Seasons.fresh_cm(here, seed_value, date, hours), "flag": Seasons.flag_flying(here, date, hours)})
	for date in asked["days"]:
		out["days"].append({"sunset": Seasons.sunset(here, str(date)), "flag_hours": Seasons.flag_hours(here, str(date)),
			"flag_day": Calendar.flag_day(str(date)), "doy": Seasons.day_of_year(str(date))})
	for unix in asked["instants"]:
		out["instants"].append({"offset": Seasons.utc_offset_at(here, float(unix)),
			"wall": Seasons.wall_seconds(here, float(unix))})
	out["nominal"] = [Seasons.nominal_date(1), Seasons.nominal_date(40)]
	# Worlds: each lives through the times asked, and says its year, its sun and its warmth.
	for spec in asked["worlds"]:
		var world = _world(spec["options"])
		var seen := []
		for t in spec["times"]:
			world.set_time(float(t[0]), int(t[1]))
			world.step(1)
			var snap: Dictionary = world.snapshot()
			seen.append({"clock": world.clock(), "day": world.day(), "date": world.date_string(), "sun": world.sun(),
				"solar": world.solar(), "raining": world.raining(), "snowing": world.snowing(),
				"season": world.season_state(), "garden": world.surroundings(3.0, -3.0),
				"indoors": world.surroundings(2.5, 2.0), "air_c": world.air_c(3.0, -3.0) if world.date_string() != "" else null,
				"snapshot_keys": snap.keys()})
		out["worlds"].append(seen)
		world.queue_free()
	# Snow in winter light (the house pictures' 21 January noon), as drawn: the sun's colour, the
	# snow's material, the sky's ambient on it.
	var winter = _world({"date": "2027-01-21", "start": "12:15"})
	winter.update_sky()
	var snow: StandardMaterial3D = winter.assets.material("snow")
	var env: Environment = winter.sky.env
	var sun_colour: Color = winter.sky.sun.light_color
	out["snow_look"] = {"cover": winter.sky.snow_cover, "sun": [sun_colour.r, sun_colour.g, sun_colour.b],
		"snow": [snow.albedo_color.r, snow.albedo_color.g, snow.albedo_color.b], "roughness": snow.roughness,
		"ambient": [env.ambient_light_color.r, env.ambient_light_color.g, env.ambient_light_color.b],
		"sky_share": env.ambient_light_sky_contribution}
	winter.queue_free()
	print("CHECKS " + JSON.stringify(out, "", true, true))
	quit(0)
