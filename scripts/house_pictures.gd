# Pictures of the designed house as a Norwegian house, in summer and winter: a world with a
# date, rendered from cameras placed in it. scripts/house_pictures.py runs it (under Xvfb
# where there is no display; Vulkan, Godot's full renderer, where it works) and puts the
# chosen ones in docs/. THIS is the script's absolute path:
#   godot --path world/realistic --rendering-driver vulkan --script THIS -- OUTDIR [quality=high] [names]
# Each shot: the date and hour, the weather's seed (a snow shower on 22 January with seed 2),
# the fire lit or not, the rooms' lamps lit, and where the camera stands and looks (plan
# metres, height).
extends SceneTree

const WorldScript = preload("res://scripts/world.gd")
const C = preload("res://scripts/consts.gd")

const SHOTS := [
	{"name": "winter-window", "date": "2027-01-21", "start": "12:15", "at": [2.5, 1.3, 1.5], "look": [2.6, -6.0, 1.15]},
	{"name": "snowing-window", "date": "2027-01-22", "start": "12:10", "seed": 2, "weather": true, "at": [2.5, 1.3, 1.5], "look": [2.6, -6.0, 1.15]},
	{"name": "summer-window", "date": "2027-07-15", "start": "13:00", "at": [2.5, 1.3, 1.5], "look": [2.6, -6.0, 1.15]},
	{"name": "may17-window", "date": "2027-05-17", "start": "12:00", "at": [2.5, 1.3, 1.5], "look": [2.6, -6.0, 1.15]},
	{"name": "stove", "date": "2027-01-21", "start": "17:30", "fire": true, "at": [4.3, 1.0, 1.45], "look": [0.3, 2.0, 0.8]},
	{"name": "stove-day", "date": "2027-07-15", "start": "11:00", "at": [4.3, 1.0, 1.45], "look": [0.3, 2.0, 0.8]},
	{"name": "winter-outside", "date": "2027-01-21", "start": "12:15", "at": [12.0, -7.6, 1.7], "look": [5.0, -1.5, 3.4]},
	{"name": "summer-outside", "date": "2027-07-15", "start": "13:00", "at": [12.0, -7.6, 1.7], "look": [5.0, -1.5, 3.4]},
	{"name": "snowing-outside", "date": "2027-01-22", "start": "12:10", "seed": 2, "weather": true, "at": [12.0, -7.6, 1.7], "look": [5.0, -1.5, 3.4]},
	{"name": "midsummer", "date": "2027-06-23", "start": "21:45", "at": [12.5, -7.4, 1.6], "look": [6.0, -4.5, 1.4]},
	{"name": "hall", "date": "2027-01-21", "start": "12:15", "at": [6.45, 3.6, 1.6], "look": [5.3, 0.4, 0.7]},
	{"name": "lamps", "date": "2027-01-21", "start": "17:30", "fire": true, "lights": ["living_light", "hall_light"],
		"at": [4.7, 0.35, 1.6], "look": [0.8, 3.2, 1.2]},
	# The large house (docs/houses.md, "The large house"): the back garden, the playroom, the
	# library's music corner, the east garden with the outbuilding, the back garden in snow.
	{"name": "back-garden", "date": "2027-07-15", "start": "13:00", "at": [-3.5, 24.0, 1.7], "look": [6.0, 18.5, 1.2]},
	{"name": "back-garden-winter", "date": "2027-01-21", "start": "12:15", "at": [-3.5, 24.0, 1.7], "look": [6.0, 18.5, 1.2]},
	{"name": "east-garden", "date": "2027-07-15", "start": "13:00", "at": [19.5, -3.5, 1.7], "look": [15.5, 10.0, 1.2]},
	{"name": "playroom", "date": "2027-07-15", "start": "13:00", "at": [5.0, 8.4, 1.6], "look": [1.0, 11.5, 0.6]},
	{"name": "library", "date": "2027-07-15", "start": "13:00", "at": [10.8, 14.4, 1.6], "look": [7.8, 17.4, 0.9]},
]


## Godot's start for a SceneTree script: takes the pictures (``_main``).
func _initialize() -> void:
	_main()


## The world's options for one shot, as main.gd would give them: a simulated clock on the
## shot's date and hour, lockstep (the world moves only when stepped), no people and no
## files of the owner's, so every run draws the same house.
func _options(shot: Dictionary, quality: String) -> Dictionary:
	return {"clock": "sim", "start": shot["start"], "day": 1, "date": shot["date"], "speed": 1.0,
		"seed": int(shot.get("seed", 0)), "people": false, "weather": bool(shot.get("weather", false)),
		"reveal_reflections": true, "quality": quality, "placeholders": true, "no_view": true, "sun": "auto",
		"mind": "template", "mind_model": "local", "mind_key_env": "", "lockstep": true, "smooth": false,
		"library": "", "household": "", "body": "", "sensors": "", "home": "", "vary": false, "vary_seed": 0,
		"vary_level": 0.5, "vary_every": "day"}


## Takes each shot asked for (all by default): a world on the shot's date and hour with its
## fire and lamps, 30 ticks stepped so the sun, snow and lamps settle, a camera where the
## shot says, and 40 frames rendered (for the fire's flicker and the renderer's light to
## settle) before the picture is saved as OUTDIR/<name>.png. Quits when done.
func _main() -> void:
	await process_frame
	var argv := OS.get_cmdline_user_args()
	var out := argv[0]
	var only := []
	var quality := "high"                       # the world's own default (main.gd)
	for word in argv.slice(1):
		if word.begins_with("quality="):
			quality = word.trim_prefix("quality=")
		else:
			only.append(word)
	DisplayServer.window_set_size(Vector2i(1280, 720))
	for shot in SHOTS:
		if not only.is_empty() and not only.has(shot["name"]):
			continue
		var world = WorldScript.new()
		root.add_child(world)
		world.lockstep = true
		world.setup(_options(shot, quality))
		if bool(shot.get("fire", false)):
			world.set_fire(true)
		for id in shot.get("lights", []):        # the rooms' lamps lit (a winter evening)
			world.set_light(str(id), true)
		world.step(30)
		world.builder.set_season(world.season_view())
		var cam := Camera3D.new()
		cam.fov = 72.0
		root.add_child(cam)
		var at: Array = shot["at"]
		var look: Array = shot["look"]
		cam.look_at_from_position(C.p2g(at[0], at[1], at[2]), C.p2g(look[0], look[1], look[2]))
		cam.current = true
		# Forty frames let the global illumination and auto-exposure settle before the
		# picture is taken.
		for i in 40:
			world.builder.flicker(Time.get_ticks_msec() / 1000.0)
			await process_frame
		var path: String = out.path_join(str(shot["name"]) + ".png")
		root.get_viewport().get_texture().get_image().save_png(path)
		print("saved ", path, "  ", JSON.stringify(world.season_state()), " sun ", world.sun())
		cam.queue_free()
		world.queue_free()
		await process_frame
		await process_frame
	quit(0)
