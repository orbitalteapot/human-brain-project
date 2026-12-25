# scripts/calendar.gd on the dates given, and a world's date with --date: printed as one
# "CHECKS {json}" line for tests/test_locale.py to compare with world/locale.py.
extends SceneTree

const Calendar = preload("res://scripts/calendar.gd")
const WorldScript = preload("res://scripts/world.gd")


func _initialize() -> void:
	create_timer(120.0).timeout.connect(func():
		print("CHECKS " + JSON.stringify({"error": "the checks did not finish"}))
		quit(3))
	_main()


func _main() -> void:
	await process_frame
	var argv := OS.get_cmdline_user_args()
	var out := {"days": {}, "easter": {}, "seasons": {}}
	for date in argv[0].split(","):
		out["days"][date] = Calendar.observances(date)
		out["seasons"][date] = Calendar.season(date)
	for year in range(2024, 2031):
		out["easter"][str(year)] = Calendar.easter(year)
	# A world whose simulated clock starts on Christmas Eve, an hour before midnight.
	var world = WorldScript.new()
	root.add_child(world)
	world.lockstep = true
	world.setup({"clock": "sim", "start": "23:00", "day": 1, "date": "2026-12-24", "speed": 1.0, "seed": 0,
		"people": false, "weather": false, "reveal_reflections": true, "quality": "low", "placeholders": true,
		"no_view": true, "sun": "reference", "latitude": 59.9, "longitude": 10.7, "mind": "template",
		"mind_model": "local", "mind_key_env": "", "lockstep": true, "smooth": false, "library": "",
		"household": "", "body": "", "sensors": "", "home": "", "vary": false, "vary_seed": 0,
		"vary_level": 0.5, "vary_every": "day"})
	out["world"] = [world.date_string(), world.day_of_year()]
	world.set_time(1.0, 2)
	out["world"].append(world.date_string())
	out["world"].append(world.day_of_year())
	print("CHECKS " + JSON.stringify(out))
	quit(0)
