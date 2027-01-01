# The realistic world's logic: one tick every TICK_SECONDS of world time. In a tick, in
# this order (the reference world's order):
#   1. the clock moves on;  2. people decide;  3. every present body's action is applied
#   (verb, words, gaze, turn, walk with collisions);  4. needs, lights, fire;
#   5. sounds and speech travel to every listener (walls attenuate);  6. people look.
# With --voices a person's line is heard as sound too, once its voice has made it
# (scripts/voices.gd, deliver_voice): the tick never waits for it.
# Observations are built from the state after the tick plus everything heard, sounded and
# felt since that body's last observation, so a being that thinks slowly misses no words.
# Bodies are CharacterBody3D humanoids colliding with the real geometry; sight is computed
# with ray casts against it (and through mirrors); hearing with rays through partitions.
extends Node3D

const C = preload("res://scripts/consts.gd")
const M = preload("res://scripts/model.gd")
const Layout = preload("res://scripts/layout.gd")
const Builder = preload("res://scripts/builder.gd")
const Assets = preload("res://scripts/assets.gd")
const Props = preload("res://scripts/props.gd")
const Humanoid = preload("res://scripts/humanoid.gd")
const SkyScript = preload("res://scripts/sky.gd")
const Eyes = preload("res://scripts/eyes.gd")
const People = preload("res://scripts/people.gd")
const Minds = preload("res://scripts/minds.gd")
const Activities = preload("res://scripts/activities.gd")
const Pastimes = preload("res://scripts/pastimes.gd")
const Skills = preload("res://scripts/skills.gd")
const Sensors = preload("res://scripts/sensors.gd")     # API 3: a robot's senses
const House = preload("res://scripts/house.gd")
const HouseholdSpots = preload("res://scripts/household_spots.gd")
const Seasons = preload("res://scripts/seasons.gd")
const Calendar = preload("res://scripts/calendar.gd")
const Being = preload("res://scripts/being.gd")
const HouseState = preload("res://scripts/house_state.gd")

signal ticked(tick: int)

var opts: Dictionary = {}
var layout
var assets
var builder
var sky
var mind
var tick = 0
var clock_mode = "sim"
var sim_first_date := ""        # a simulated clock's first date (--date), "" for none (world/locale.py)
var sim_seconds = 7.0 * 3600.0
var real_start_day = 0
var here: Dictionary = {}       # where the house is: world/locale.json, with --latitude/--longitude
var sun_option := "auto"        # --sun: auto (the real sun with a date) | reference | solar
var _sun_at := -1.0             # the sun once a tick: when it was last worked out ...
var _sun_level := 0.0           # ... and what it was
var speed = 1.0
var seed_value = 0
var rng = RandomNumberGenerator.new()
var reveal_reflections = true
var weather = false
var eyes_enabled = true
var can_render = false
var smooth = false

var agents: Dictionary = {}      # id -> M.Agent (insertion order = join order)
var names: Dictionary = {}       # name -> id
var unnamed: Dictionary = {}     # being ids with no name yet (joined by a handle)
var things: Dictionary = {}      # id -> M.Thing
var furniture: Dictionary = {}
var doors: Dictionary = {}
var mirrors: Dictionary = {}
var windows: Dictionary = {}
var lights: Dictionary = {}       # each room's lamp (layout.gd): id -> {id, kind, room, at, z, switch, light, lit}
var people: Dictionary = {}      # agent id -> Person
var log_entries: Array = []      # [tick, agent id, verb, target, result]
var transcript: Array = []       # [tick, speaker name, text]
var heard_audio: Dictionary = {} # agent id -> [ {speaker, rate, loudness, bearing, pcm} ]
var voices = null                # the people's voices (--voices URL: scripts/voices.gd), or none
var _speech: Array = []
var _noises: Array = []
var _next_id = 1
var _slots_used: Dictionary = {}
var _acc = 0.0
var paused = false
var lockstep = false
var driven = false              # the net server is the clock
var _ray = PhysicsRayQueryParameters3D.new()
var _things_root: Node3D
var _bodies_root: Node3D
var pastimes = null             # the large house's instruments and its exploring (pastimes.gd)
var activities = null            # API 2: scripts/activities.gd (the television, books, radio, games, stove)
var skills = null                # API 3: scripts/skills.gd (a being's body and its skills)
var body_spec: Dictionary = {}   # the body a being joins in unless it asks for another (--body)
var house: Dictionary = {}        # which house this is and today's variation (scripts/house.gd)
var household_spots = null       # the routines' spots in this house, any house (household_spots.gd)
var plans: Dictionary = {}       # the household's plans for this house (the household file's, mapped)
var house_state = null           # the house kept across restarts (--house-state: scripts/house_state.gd)


# ------------------------------------------------------------------------- set up --
## Builds the world from the command line's options: the clock (real or simulated, its start
## and date, where the house is and which sun), the skills and the body a being lives in,
## the house (designed or imported, varied if asked), the builder, the sky, every thing
## settled where it belongs, the activities and the library, the people's minds, and the
## household, each person put where their day has them now. With --house-state the kept house
## is read first (its clock before anything is built) and put back last (house_state.gd).
## Runs once, before the network server starts.
func setup(options: Dictionary) -> void:
	opts = options
	name = "World"
	seed_value = int(opts.get("seed", 0))
	rng.seed = seed_value
	clock_mode = str(opts.get("clock", "sim"))
	speed = float(opts.get("speed", 1.0))
	lockstep = bool(opts.get("lockstep", false))
	reveal_reflections = bool(opts.get("reveal_reflections", true))
	weather = bool(opts.get("weather", false))
	smooth = bool(opts.get("smooth", false))
	var start = str(opts.get("start", "07:00")).split(":")
	sim_seconds = (int(opts.get("day", 1)) - 1) * 86400.0 + int(start[0]) * 3600.0 + (int(start[1]) if start.size() > 1 else 0) * 60.0
	here = Seasons.locale().duplicate()
	if opts.has("latitude"):
		here["latitude"] = float(opts["latitude"])
	if opts.has("longitude"):
		here["longitude"] = float(opts["longitude"])
	real_start_day = int(floor(Seasons.wall_seconds(here, Time.get_unix_time_from_system()) / 86400.0))
	sim_first_date = str(opts.get("date", ""))
	sun_option = str(opts.get("sun", "auto"))
	if str(opts.get("house_state", "")) != "":     # the house kept across restarts: its clock now
		house_state = HouseState.new()
		house_state.open(self, str(opts["house_state"]), bool(opts.get("fresh_house", false)),
			float(opts.get("house_state_every", HouseState.EVERY)))
		add_child(house_state)
	can_render = DisplayServer.get_name() != "headless"
	eyes_enabled = can_render and not bool(opts.get("no_view", false))
	skills = Skills.new()
	skills.setup(self)
	body_spec = Skills.load_body(str(opts.get("body", "")))
	if body_spec.has("error"):
		push_error("--body: " + str(body_spec["error"]) + "; a being lives in the human_adult body")
		body_spec = Skills.load_body("human_adult")
	layout = House.prepare(self, opts)         # the designed house or an imported home, varied if asked
	furniture = layout.furniture
	doors = layout.doors
	mirrors = layout.mirrors
	windows = layout.windows
	lights = layout.lights
	assets = Assets.new()
	var quality = str(opts.get("quality", "high"))
	assets.setup(str(opts.get("assets_dir", ProjectSettings.globalize_path("res://assets"))),
		not bool(opts.get("placeholders", false)), quality == "high" or quality == "ultra")
	builder = Builder.new()
	builder.by_ticks = lockstep                # particles by the world's ticks (builder.gd)
	builder.build(self, layout, assets, can_render and quality != "low")
	sky = SkyScript.new()
	sky.name = "Sky"
	add_child(sky)
	sky.setup(assets, quality, sun_option, float(here["latitude"]), float(here["longitude"]))
	sky.builder = builder
	_things_root = Node3D.new()
	_things_root.name = "Things"
	add_child(_things_root)
	_bodies_root = Node3D.new()
	_bodies_root.name = "Bodies"
	add_child(_bodies_root)
	for spec in layout.things:
		_make_thing(spec)
	for id in things:
		_settle_thing(things[id])
	pastimes = Pastimes.new()
	pastimes.setup(self)
	activities = Activities.new()
	add_child(activities)
	activities.setup(self, str(opts.get("library", "")))
	mind = Minds.make(opts)
	add_child(mind)
	if str(opts.get("household", "")) != "":
		People.household_path = str(opts["household"])         # else world/household.json
	Being.use(str(opts.get("being", "")))      # how a being looks: --being PATH, else world/being.json
	household_spots = HouseholdSpots.new(self)
	plans = household_spots.adapt_plans(People.plans())
	if bool(opts.get("people", true)):
		for character in People.household():
			var agent = _spawn(character["name"], "person", float(character["height"]), C.color_of(character["color"]))
			var person = People.Person.new(self, agent, character, rng.randi() % (1 << 30))
			agent.controller = person
			people[agent.id] = person
		for person in people.values():
			person.settle()
	House.styled(self)                       # the day's materials and light (sky.update)
	House.logged(self)
	if house_state != null:
		house_state.restore()                # everything else the house kept (house_state.gd)
	for line in assets.log_lines:
		print(line)


## Makes a thing from its description: its state (M.Thing), a rigid body with the shape for
## its kind (light and damped, with continuous collision so a small thing does not tunnel
## through a table), and its visual. It is not placed yet (``_settle_thing``).
func _make_thing(spec: Dictionary):
	var t = M.Thing.from_spec(spec)
	var body = RigidBody3D.new()
	body.name = "thing_" + t.id
	body.set_meta("id", t.id)
	body.set_meta("kind", "thing")
	body.mass = 0.3
	body.linear_damp = 0.4
	body.angular_damp = 0.8
	body.continuous_cd = true
	var shape_info: Array = Props.thing_shape(t)
	var cs = CollisionShape3D.new()
	cs.shape = shape_info[0]
	cs.position = Vector3(0, float(shape_info[1]), 0)
	cs.name = "shape"
	body.add_child(cs)
	body.set_meta("offset", float(shape_info[1]))
	body.add_child(Props.thing(t, assets))
	_things_root.add_child(body)
	t.node = body
	things[t.id] = t
	return t


## Put a thing where its spec says, resting on its support.
##
## In a container, on furniture's surface (or inside furniture that opens: the fridge), or
## on the floor.
func _settle_thing(t) -> void:
	if t.on in things:
		_put_in_node(t, things[t.on])
	elif opens(str(t.on)):
		put_on(t, furniture[t.on], Vector2(t.x, t.y))
	else:
		var z = 0.0
		if t.on in furniture:
			var f: Dictionary = furniture[t.on]
			z = float(f.get("surface", f["top"]))
		_rest_at(t, t.x, t.y, z)
	_update_thing_visual(t)
	if house_state != null:
		house_state.made(t)                  # a book the library shelves: back where it was kept


## Frees the models the assets loaded, which live outside the tree.
func _exit_tree() -> void:
	if assets != null:
		assets.free_all()


# ------------------------------------------------------------------------ the clock --
## A real clock is the house's (world/locale.json: Europe/Oslo, summer time included),
## whatever zone this PC keeps.
##
## A simulated clock's seconds since its day 1 began; a real clock's since midnight of the
## day the world started, on the house's wall clock.
func seconds() -> float:
	if clock_mode == "real":
		var wall := Seasons.wall_seconds(here, Time.get_unix_time_from_system())
		var local_day := int(floor(wall / 86400.0))
		return (local_day - real_start_day) * 86400.0 + fposmod(wall, 86400.0)
	return sim_seconds


## The time of day in hours (0..24).
func clock() -> float:
	return fposmod(seconds(), 86400.0) / 3600.0


## The world's day, from 1.
func day() -> int:
	return int(floor(seconds() / 86400.0)) + 1


## The calendar date in the house, as the reference world's ``date``: the real clock's today; a
## simulated clock's first date (--date) moved on by its days; "" for a simulated clock given
## none (it keeps no calendar). scripts/calendar.gd says what the day is in Norway.
func date_string() -> String:
	if clock_mode == "real":
		return Seasons.date_of(int(floor(Seasons.wall_seconds(here, Time.get_unix_time_from_system()) / 86400.0)))
	if sim_first_date == "":
		return ""
	var p := sim_first_date.split("-")
	var first := int(Time.get_unix_time_from_datetime_dict({"year": int(p[0]), "month": int(p[1]),
		"day": int(p[2]), "hour": 12, "minute": 0, "second": 0}))
	return Time.get_date_string_from_unix_time(first + (day() - 1) * 86400)


## The year's day of the world's date; without a date, midsummer's days (day 1 is the 173rd,
## 22 June), long and light.
func day_of_year() -> int:
	var date := date_string()
	if date != "":
		return Seasons.day_of_year(date)
	return 172 + day()                 # simulated days start at midsummer, like long light days


## Sets a simulated clock to an hour (of the day given, else today); the sky follows. A real
## clock cannot be set.
func set_time(hours: float, the_day: int = -1) -> void:
	if clock_mode == "real":
		push_warning("a real clock cannot be set")
		return
	var d = day() if the_day < 0 else the_day
	sim_seconds = (d - 1) * 86400.0 + hours * 3600.0
	update_sky()


# ------------------------------------------------------------------ the year, the sun --
# As the reference world: a world with a date (the real clock always, a simulated one given
# --date) lives the year where the house is (scripts/seasons.gd); without one, the reference
# day, as before.

## Whether the sun is the real one where the house is: --sun solar, or (by default) whenever
## the world has a date.
func solar() -> bool:
	return sun_option == "solar" or (sun_option != "reference" and date_string() != "")


## The date the sun is drawn on: the world's, or a dateless world's nominal one.
func sun_date() -> String:
	var date := date_string()
	return date if date != "" else Seasons.nominal_date(day())


## Moves the sky to the clock (the sun model and date, snow on the ground, rain or snow
## falling). Called each tick.
func update_sky() -> void:
	if sky == null:
		return
	sky.model = "solar" if solar() else "reference"
	sky.date = sun_date() if solar() else ""
	sky.snow_cover = clampf(snow_cm() / 5.0, 0.0, 1.0)
	sky.update(clock(), day_of_year(), precipitating())


## The light of day, 0 night .. 1 day; x 0.6 while rain or snow falls.
##
## Worked out once a tick and kept.
func sun() -> float:
	var now := seconds()
	if _sun_at == now:
		return _sun_level
	var light := Seasons.sun_level(here, sun_date(), clock()) if solar() else SkyScript.reference_level(clock())
	_sun_level = light * (0.6 if precipitating() else 1.0)
	_sun_at = now
	return _sun_level


## Rain or snow is falling (--weather): with a date the same days as the reference world.
##
## Without a date, three days in ten (by the seed and day) have two hours of rain beginning
## between 08:00 and 18:00.
func precipitating() -> bool:
	if not weather:
		return false
	var date := date_string()
	if date != "":
		return Seasons.precipitating(seed_value, date, clock())
	var r = RandomNumberGenerator.new()
	r.seed = seed_value * 7919 + day()
	if r.randf() > 0.3:
		return false
	var start = r.randf_range(8.0, 18.0)
	return clock() >= start and clock() < start + 2.0


## Whether rain (not snow) is falling.
func raining() -> bool:
	return precipitating() and not snowing()


## Whether snow is falling (only a world with a date has snow).
func snowing() -> bool:
	var date := date_string()
	return precipitating() and date != "" and Seasons.snow_shower(here, seed_value, date)


## The air in the garden (°C); NAN without a date.
func outdoor_c() -> float:
	var date := date_string()
	return Seasons.outdoor_c(here, date, clock()) if date != "" else NAN


## The snow lying in the garden (cm): the climate's, and with --weather the showers' fresh
## snow too; 0 without a date.
func snow_cm() -> float:
	var date := date_string()
	if date == "":
		return 0.0
	var lying := Seasons.snow_cm(here, date)
	if weather:
		lying += Seasons.fresh_cm(here, seed_value, date, clock())
	return lying


## Whether the flag flies now (a flag day, between its hours).
func flag_up() -> bool:
	var date := date_string()
	return date != "" and Seasons.flag_flying(here, date, clock())


## The year in the garden now (the reference world's season_state): empty without a date.
func season_state() -> Dictionary:
	var date := date_string()
	if date == "":
		return {}
	return {"date": date, "outdoor_c": snappedf(outdoor_c(), 0.1), "snow_cm": snappedf(snow_cm(), 0.1),
		"snowing": snowing(), "flag": flag_up(), "bonfire": Seasons.bonfire(date, clock())}


# ------------------------------------------------------------------------- agents --
## A free view slot (each being's eyes and its own head and mirror layers use one), or -1
## when all MAX_VIEW_SLOTS are taken.
func _alloc_slot() -> int:
	for k in C.MAX_VIEW_SLOTS:
		if not _slots_used.has(k):
			_slots_used[k] = true
			return k
	return -1


## Makes a body: its state (a being also gets needs and a view slot), its humanoid figure,
## and a free spot where its kind appears (or at ``at``). Who knows whose name is set as in
## the reference world: visitors and everyone know each other; the people know each other
## and the being (unless it has no name yet), and a person knows a being that has one.
func _spawn(name_: String, kind: String, height: float = 1.7, color: Color = Color(0.2, 0.45, 0.75), at = null,
		figure_override: String = "", no_name: bool = false, shape: Dictionary = {}, look: Dictionary = {}):
	var a = M.Agent.new()
	a.id = "p%d" % _next_id
	_next_id += 1
	a.name = name_
	a.kind = kind
	a.height = height
	a.color = color
	a.look = look.duplicate(true)
	var spawn: Array = layout.spawn.get(kind, layout.spawn["being"])
	if at != null:
		spawn = at
	a.heading = float(spawn[2])
	if kind == "being":
		a.needs = M.Needs.new()
		a.slot = _alloc_slot()
	var body = Humanoid.new()
	var figure = name_ if kind == "person" else ("being" if kind == "being" else "visitor")
	if figure_override != "":
		figure = figure_override
	body.setup(a.id, name_, kind, height, color, a.slot, assets, figure, shape, a.look)
	body.smooth_motion = smooth
	body.by_ticks = lockstep
	_bodies_root.add_child(body)
	a.body = body
	agents[a.id] = a
	names[name_] = a.id
	var p = free_spot(float(spawn[0]), float(spawn[1]), a.id)
	a.x = p.x
	a.y = p.y
	_sync_body(a, true)
	# Who knows whose name (as in the reference world).
	for other in agents.values():
		if other == a:
			continue
		if kind == "visitor" or other.kind == "visitor":
			other.known[a.id] = true
			a.known[other.id] = true
		# A being with no name yet is known to no one by its join handle (rename gives it one).
		if other.kind == "person" and (kind == "person" or kind == "being") and not no_name:
			other.known[a.id] = true
		if kind == "person" and (other.kind == "person" or other.kind == "being") and not unnamed.has(other.id):
			a.known[other.id] = true
	a.known[a.id] = true
	if no_name:
		unnamed[a.id] = true
	return a


## A body by id or by name, or null.
func agent(name_or_id: String):
	if agents.has(name_or_id):
		return agents[name_or_id]
	if names.has(name_or_id):
		return agents[names[name_or_id]]
	return null


## body_name: the body a being lives in (world/bodies/<name>.json; default --body, else
## human_adult); given again on a later join, it moves into that one (API 3).
##
## A being or a visitor joins (a person is refused: the household is the world's own). A new
## body is made where its kind appears; a being lives in its body file's body with its
## sensors, and gets eyes of ``view_size`` pixels when the world renders (made again at a
## new size). A being already in the world takes its body back, in the body named if one is.
## {"agent": the body} or {"error": why}.
func join(name_: String, kind: String = "being", view_size: int = 0, no_name: bool = false,
		body_name: String = "") -> Dictionary:
	if kind != "being" and kind != "visitor":
		return {"error": "a body joins as a 'being' or a 'visitor'"}
	var spec: Dictionary = body_spec
	if kind == "being" and body_name != "":
		spec = Skills.load_body(body_name)
		if spec.has("error"):
			return {"error": str(spec["error"])}
	var a = agent(name_)
	if a == null:
		a = _spawn(name_, kind, float(spec["height"]) if kind == "being" else 1.75,
			Color(0.2, 0.45, 0.75) if kind == "being" else Color(0.75, 0.3, 0.3), null, "",
			no_name and kind == "being", Skills.shape_of(spec) if kind == "being" else {},
			Being.look() if kind == "being" else {})            # the owner's choice (world/being.json)
		if kind == "being":
			skills.embody(a, spec)
			Sensors.embodied(self, a, str(opts.get("sensors", "")) != "")   # its body file's sensors
			var p = free_spot(a.x, a.y, a.id, a.radius)
			a.x = p.x
			a.y = p.y
			_sync_body(a, true)
	elif a.kind == "person":
		return {"error": "%s is one of the people of the house" % name_}
	elif kind == "being" and body_name != "" and a.kind == "being":
		skills.embody(a, spec)
		Sensors.embodied(self, a, str(opts.get("sensors", "")) != "")
		if a.eyes != null:
			a.eyes.configure(a.senses, self)
		if a.body != null and a.body.has_method("reshape"):
			a.body.reshape(float(spec["height"]), Skills.shape_of(spec))
	a.present = true
	_set_body_present(a, true)
	if kind == "being" and view_size > 0:
		a.view_size = view_size
		if a.eyes != null and int(a.eyes.size) != view_size:
			# Back with other eyes (its sight made sharper, 224 to 448 px): eyes at the size it
			# asks now, or its views would come at the old size under the new one's name.
			a.eyes.queue_free()
			a.eyes = null
		if eyes_enabled and a.eyes == null and a.slot >= 0:
			var e = Eyes.new()
			add_child(e)
			e.setup(a.slot, view_size, builder, sky.reflection_environment())
			a.eyes = e
			if a.senses != null:
				e.configure(a.senses, self)          # its body file's camera
	if kind == "being" and a.senses == null and str(opts.get("sensors", "")) != "":
		set_sensors(name_, str(opts["sensors"]))     # API 3: --sensors, every being's default
	return {"agent": a}


# API 3: a robot's senses (scripts/sensors.gd).

## Gives a being the sensors named (or a sensors section); its eyes follow them.
func set_sensors(name_: String, value) -> void:
	var a = agent(name_)
	if a == null:
		return
	Sensors.attach(self, a, value)
	if a.eyes != null:
		a.eyes.configure(a.senses, self)


## Turns a being's depth sensor on or off (senses from its body file are made first if it
## has none); its eyes follow.
func set_depth(name_: String, on: bool) -> void:
	var a = agent(name_)
	if a == null:
		return
	if a.senses == null:
		Sensors.attach(self, a, Skills.sensors_section(a.spec) if not a.spec.is_empty() else null, true)
	a.senses.depth = on
	if a.eyes != null:
		a.eyes.configure(a.senses, self)


## An admin's press on a body part (sensors.gd's press): the pain it gave.
func press(name_: String, part: String, force: float, other: String = "", impact: bool = false) -> float:
	return Sensors.press(self, name_, part, force, other, impact)


## A being is given a name (by its owner): it is that in the world from now on, everyone
## here knows it by it, and a body joining as new_name takes this one back. "" or an error.
func rename(name_: String, new_name: String) -> String:
	var a = agent(name_)
	new_name = new_name.strip_edges().left(40)
	if a == null:
		return "no one called %s is in the world" % name_
	if a.kind != "being":
		return "only a being is given a name"
	if new_name == "":
		return "a name cannot be empty"
	if new_name != a.name and names.has(new_name):
		return "someone called %s is already in the world" % new_name
	names.erase(a.name)
	a.name = new_name
	names[new_name] = a.id
	unnamed.erase(a.id)
	if a.body != null:
		a.body.set_label(new_name)
	for other in agents.values():
		if other.kind == "person" or other.kind == "visitor":
			other.known[a.id] = true
	return ""


## Evaluation and tests: put a being's needs where a test wants them (hungry, tired, ...).
##
## The battery's charge and the parts' temperatures can be set too (API 3). Returns the
## needs as they are now.
func set_needs(name_: String, values: Dictionary) -> Dictionary:
	var a = agent(name_)
	if a == null or a.needs == null:
		return {}
	for key in ["energy", "rest", "health", "warmth", "pain"]:
		if values.has(key):
			a.needs.set(key, clampf(float(values[key]), 0.0, 1.0))
	var robot = a.senses.robot if a.senses != null else null
	if robot != null:                                # API 3: a battery is its energy
		if values.has("battery") or (values.has("energy") and robot.has_battery()):
			robot.soc = clampf(float(values.get("battery", values.get("energy"))), 0.0, 1.0)
			a.needs.energy = robot.soc if robot.has_battery() else a.needs.energy
		var temps = values.get("temperatures", {})
		if temps is Dictionary:
			for part in temps:
				if robot.temperatures.has(part):
					robot.temperatures[part] = float(temps[part])
	var out = {"energy": a.needs.energy, "rest": a.needs.rest, "health": a.needs.health,
		"warmth": a.needs.warmth, "pain": a.needs.pain}
	if robot != null:
		out.merge(robot.body_fields(), true)
	return out


## The owner's avatar moves where the 3D visit client walked it (that client collides
## with the same geometry); the server only refuses a spot inside something solid.
##
## A step of more than 3 m (a jump) goes to the nearest free spot; a short step into
## something solid is refused. Its walking speed is worked out from the steps, for its
## figure.
func place_visitor(name_: String, x: float, y: float, heading: float, pitch: float) -> void:
	var a = agent(name_)
	if a == null or a.kind != "visitor" or a.seat != null or a.posture != "standing":
		return
	var step = Vector2(x - a.x, y - a.y).length()
	if step < 3.0 and body_fits(x, y, a.radius * 0.8, a.id):
		a.x = x
		a.y = y
	elif step >= 3.0:
		var p = free_spot(x, y, a.id)
		a.x = p.x
		a.y = p.y
	a.heading = C.wrap(heading)
	a.gaze_pitch = clampf(pitch, -C.GAZE_PITCH_LIMIT, C.GAZE_PITCH_LIMIT)
	a.pose_speed = step / C.TICK_SECONDS


## A being or visitor leaves the world (a person cannot).
func leave(name_: String) -> void:
	var a = agent(name_)
	if a == null or a.kind == "person":
		return
	leave_any(a.id)


## Takes a body out of the world: what it holds falls to the floor, no one knows it any
## more, the activities forget it, and its eyes, view slot and figure go.
func leave_any(id: String) -> void:
	var a = agents.get(id, null)
	if a == null:
		return
	for held in [a.holding, a.left]:
		if held != null and things.has(held) and things[held].held_by == a.id:
			var t = things[held]
			_place_on_floor(t, a.x, a.y)
	a.holding = null
	a.left = null
	for other in agents.values():
		other.known.erase(a.id)
	if activities != null:
		activities.forget(a)
	unnamed.erase(a.id)
	if a.eyes != null:
		a.eyes.queue_free()
	if a.slot >= 0:
		_slots_used.erase(a.slot)
	a.body.queue_free()
	agents.erase(a.id)
	names.erase(a.name)


## Sets a body's action for the next tick (the network server calls it for each being and
## visitor before ``step``); "" or why it was refused (an unknown verb).
func set_action(name_: String, action: Dictionary) -> String:
	var a = agent(name_)
	if a == null:
		return "no one called %s is in the world" % name_
	var verb = str(action.get("verb", "none"))
	if verb == "" or verb == "null":
		verb = "none"
	if not C.VERBS.has(verb):
		return "unknown verb %s; one of %s" % [verb, str(C.VERBS)]
	a.action = action
	return ""


## Shows or hides a body (a person out of the house, say); a hidden one does not collide.
func _set_body_present(a, present: bool) -> void:
	a.present = present
	if a.body != null:
		a.body.visible = present
		a.body.set_collision_enabled(present and a.seat == null)


## Hands the figure the body's state after a tick: where it is, its posture, speed, gaze,
## sleep, gesture and where it points, a hand reaching or touching its face, where it holds
## something, its marks, and whether it collides (not seated, not fallen). ``snap`` places
## it at once.
func _sync_body(a, snap: bool = false) -> void:
	var body = a.body
	if body == null:
		return
	body.place(a.x, a.y, a.seat_z, a.heading, snap or not smooth)
	body.posture = a.posture
	body.speed = a.speed
	body.gaze = Vector2(a.gaze_yaw, a.gaze_pitch)
	body.asleep = a.asleep
	body.gesture = a.gesture
	body.gesture_point = null
	if a.gesture_target != null:
		var p = _target_point(a, str(a.gesture_target))
		if p != null:
			body.gesture_point = C.p2g(p.x, p.y, p.z)
	body.reach_point = null
	if a.reach_until >= tick and a.reach_point != null:
		body.reach_point = C.p2g(a.reach_point.x, a.reach_point.y, a.reach_point.z)
	body.touch_place = a.touch_place if a.reach_until >= tick else ""
	var hp = a.hand()
	body.hold_point = C.p2g(hp.x, hp.y, hp.z) if a.holding != null else null
	var marks = []
	for m in a.marks:
		marks.append({"text": m.text, "place": m.place, "visible": m.visible})
	body.set_marks(marks)
	body.set_collision_enabled(a.present and a.seat == null and a.posture != "fallen")


# ---------------------------------------------------------------------- the tick --
## The fire's flicker: by the world's own time under lockstep (what a being's eyes see is
## decided by its ticks), by the wall clock otherwise.
##
## Real time, when nothing else drives the world: as many ticks as the time passed at
## ``speed`` makes (at most 50 a frame). With the network server driving it (``driven``), or
## paused, it only holds things in hands.
func _physics_process(delta: float) -> void:
	builder.flicker(tick * C.TICK_SECONDS if lockstep else Time.get_ticks_msec() / 1000.0)
	if paused or driven:
		_hold_things()
		return
	_acc += delta * speed
	var steps = 0
	while _acc >= C.TICK_SECONDS and steps < 50:
		_acc -= C.TICK_SECONDS
		step()
		steps += 1
	_hold_things()


## Runs ``count`` ticks at once (scenarios, the admin "advance", tests).
func step(count: int = 1) -> void:
	for _i in count:
		_step()


## One world tick, in the reference world's order: the clock moves on (a new day may vary
## the house, and walks are planned anew); people decide; each body's action is applied;
## needs, lamps and fire (``_live``); the house's own sounds; the activities; sound and
## speech travel to every listener (``_deliver``); people look; then gestures end, figures
## and things are synced (under lockstep posed, held and flickering as this tick has them at
## once, for the views of it), and the sky moves on. ``ticked`` is emitted last, for the
## snapshots and the network server.
func _step() -> void:
	tick += 1
	if clock_mode == "sim":
		sim_seconds += C.TICK_SECONDS
	var house_day = house.get("day", -1)
	House.daily(self)                        # a new day: the house varied anew (when --vary)
	if house.get("day", -1) != house_day and skills != null:
		skills.forget_plans()                # furniture moved: walks are planned anew
	for person in people.values():
		person.agent.action = person.decide()
	for a in agents.values():
		a.contacts = []
		if a.present:
			var action: Dictionary = a.action
			a.action = {}
			_apply(a, action)
	for a in agents.values():
		if a.needs != null and a.present:
			_live(a)
	_ambient()
	if activities != null:
		activities.tick()                # API 2: films, pages, the ball, the stove
	pastimes.tick()                      # a being's first time in a room
	_deliver()
	for person in people.values():
		person.after_tick()
	for a in agents.values():
		if a.controller == null:
			_keep_newest(a)                  # docs/soak.md, G
	for a in agents.values():
		if a.gesture != "" and tick > a.gesture_until:
			a.gesture = ""
			a.gesture_target = null
		if a.reach_until < tick:
			a.touch_place = ""
		_sync_body(a)
		if lockstep and a.body != null:
			a.body.advance(C.TICK_SECONDS)
	for t in things.values():
		_update_thing_visual(t)
	if lockstep:
		# This tick's views are drawn in the frame it happens in, whichever callback ticked it
		# (the network server's _process, after this node's _physics_process): what bodies hold
		# goes to their hands and the fire flickers at the tick's time now, not at the next
		# physics frame (the figures pose themselves in advance()); flames and snow move a
		# tick, and only by ticks (builder.gd advance_particles).
		_hold_things()
		builder.flicker(tick * C.TICK_SECONDS)
		builder.advance_particles(C.TICK_SECONDS)
	update_sky()
	if tick % 25 == 0:
		builder.set_season(season_view())        # snow in the garden, the tree, the flag (visual)
	if tick % 5 == 0:
		for fid in furniture:
			if bool(furniture[fid].get("fire", false)):
				builder.set_fire(fid, bool(furniture[fid].get("lit", false)))
	ticked.emit(tick)


## Tells a body something happened (an event in its next observation).
func _event(a, text: String) -> void:
	a.events.append(text)


## What a body has heard, felt and sounded since it last observed (and a visitor's voice as
## it heard it), kept to the newest C.UNOBSERVED_KEEP of each: the oldest go first, and
## a.dropped counts them.
func _keep_newest(a) -> void:
	var keep: int = C.UNOBSERVED_KEEP
	if a.heard.size() > keep:
		a.dropped += a.heard.size() - keep
		a.heard = a.heard.slice(a.heard.size() - keep)
	if a.events.size() > keep:
		a.dropped += a.events.size() - keep
		a.events = a.events.slice(a.events.size() - keep)
	if a.sounds.size() > keep:
		for key in a.sounds.keys().slice(0, a.sounds.size() - keep):
			a.sounds.erase(key)
			a.dropped += 1
	var voice: Array = heard_audio.get(a.id, [])
	if voice.size() > keep:
		a.dropped += voice.size() - keep
		heard_audio[a.id] = voice.slice(voice.size() - keep)


## Applies a body's action for this tick: asleep, only "wake" is heard; a verb is done at
## once (or, for a being in a body file, asked of its skills), then its words, gaze, turn
## and walk.
func _apply(a, action: Dictionary) -> void:
	var verb = str(action.get("verb", "none"))
	if verb == "null" or verb == "":
		verb = "none"
	var target = action.get("target", null)
	if target != null:
		target = str(target)
	if a.asleep:
		if verb == "wake":
			_wake(a, "you woke up")
			_log(a, "wake", null, "ok")
		return
	if verb != "none":
		if a.spec.is_empty():
			_verb(a, verb, target)
		else:                                         # API 3: a being's body does skills
			var item = action.get("item", null)
			skills.request(a, verb, target, str(item) if item != null else null)
	var say = action.get("say", null)
	if say != null and str(say) != "":
		# Where a visitor's words came from (net_server.gd: typed, or recognised from their
		# voice, with how sure); nobody else may say, so a being cannot pass for speech.
		if a.kind == "visitor":
			_say(a, str(say), str(action.get("say_source", "")), action.get("say_confidence", null))
		else:
			_say(a, str(say))
	var page = action.get("page", null)
	if page != null and activities != null:
		activities.computer_show(a, page)        # its computer's screen (docs/computer.md)
	var look = action.get("look", [0.0, 0.0])
	if look is Array and look.size() >= 2:
		a.gaze_yaw = clampf(a.gaze_yaw + float(look[0]), -a.gaze_yaw_limit, a.gaze_yaw_limit)
		a.gaze_pitch = clampf(a.gaze_pitch + float(look[1]), -a.gaze_pitch_limit, a.gaze_pitch_limit)
	if a.skill != null:
		# Its own controllers move it while a skill runs: walking and turning wait.
		a.speed = 0.0
		skills.advance(a)
		a.bumping = null
		return
	var turn = clampf(float(action.get("turn", 0.0)), -1.0, 1.0)
	var forward = clampf(float(action.get("forward", 0.0)), -1.0, 1.0)
	var strafe = clampf(float(action.get("strafe", 0.0)), -1.0, 1.0)
	if (a.posture == "standing" or a.posture == "sitting") and turn != 0.0:
		if a.posture == "standing" or a.seat == null:
			a.heading = C.wrap(a.heading + turn * a.turn_rate * C.TICK_SECONDS)
	a.speed = 0.0
	if a.kind == "visitor" and a.pose_speed > 0.0:
		a.speed = minf(a.pose_speed, 3.0)          # walked by the owner's 3D client
		a.pose_speed = 0.0
	if forward != 0.0 or strafe != 0.0:
		if a.posture == "standing":
			_move(a, forward, strafe)
		elif tick - a.last_refusal > 25:
			a.last_refusal = tick
			_event(a, ("you cannot walk while %s; stand up first" % a.posture) if a.posture != "fallen"
				else "you are on the ground; stand up first")
	else:
		a.bumping = null


## Walks a standing body for one tick: forward and sideways at its speeds (slower hungry,
## halved when exhausted, less in pain or with overheated legs), with real collisions (the figure is
## moved and slid along what it meets, three tries). What it carries may slip; small things
## in its way are pushed along. Stopped short at speed (less than half the step done, faster
## than 0.2 m/s), it bumps into what it hit, once until it stops bumping.
func _move(a, forward: float, strafe: float) -> void:
	var v_forward = forward * (a.walk_speed if forward >= 0.0 else a.back_speed)
	var v_strafe = strafe * a.strafe_speed
	var scale = 1.0
	if a.needs != null:
		scale *= a.needs.pace()                 # hungry slower, exhausted half (model.gd Needs)
		if a.needs.pain > 0.6:
			scale *= 0.6
	scale *= Sensors.speed_scale(a)                 # API 3: an overheated leg is derated
	var h: float = a.heading
	var dx = (cos(h) * v_forward - sin(h) * v_strafe) * scale * C.TICK_SECONDS
	var dy = (sin(h) * v_forward + cos(h) * v_strafe) * scale * C.TICK_SECONDS
	var intended = Vector2(dx, dy).length()
	if intended <= 0.0:
		return
	var body: CharacterBody3D = a.body
	body.global_position = C.p2g(a.x, a.y, a.seat_z)
	var x0: float = a.x
	var y0: float = a.y
	var motion = Vector3(dx, 0.0, -dy)
	var hit = null
	for _i in 3:
		var col = body.move_and_collide(motion, false, 0.001, true)
		if col == null:
			break
		if hit == null:
			hit = col.get_collider()
		var n = col.get_normal()
		n.y = 0.0
		motion = col.get_remainder()
		if n.length() > 0.001:
			motion = motion.slide(n.normalized())
		motion.y = 0.0
		if motion.length() < 0.0005:
			break
	var gp = body.global_position
	a.x = gp.x
	a.y = -gp.z
	var moved = Vector2(a.x - x0, a.y - y0).length()
	a.speed = moved / C.TICK_SECONDS
	if a.holding != null and moved > 0.0 and not a.spec.is_empty():
		skills.carried(a, moved)                     # API 3: what it carries may slip
	var attempted = intended / C.TICK_SECONDS
	_nudge_things(a, Vector2(dx, dy).normalized())
	if hit != null and moved < 0.5 * intended and attempted > 0.2:
		var tag = _tag_of(hit)
		a.contacts.append(tag)
		if a.bumping != tag:
			a.bumping = tag
			_bump(a, tag, attempted)
	else:
		a.bumping = null


## The id a collider was tagged with (its "id" meta), or "wall".
func _tag_of(collider) -> String:
	if collider != null and collider is Object and collider.has_meta("id"):
		return str(collider.get_meta("id"))
	return "wall"


## What a collider's id is called: furniture's kind, "door", "window", "fence", "tree" or
## "wall".
func _kind_of_tag(tag: String) -> String:
	if furniture.has(tag):
		return str(furniture[tag]["kind"])
	if doors.has(tag):
		return "door"
	if windows.has(tag):
		return "window"
	if tag.begins_with("fence"):
		return "fence"
	if tag == "scenery":
		return "tree"
	return "wall"


## How an observer names what a tag is: a body's name when it knows it ("someone" when not),
## else "the door", "the sofa".
func what(observer, tag: String) -> String:
	if agents.has(tag):
		return agents[tag].name if observer.known.has(tag) else "someone"
	return "the " + _kind_of_tag(tag)


## A body bumped into something (``tag``) at ``spd`` m/s: it is told, it makes a sound, and
## it hurts (by the contact force for a body with real sensors, else a little more the
## faster it went); a body it bumped into is told too. A being going faster than its fall
## speed may fall (its fall chance; tired, at a lower speed and more often): it drops what it
## holds.
func _bump(a, tag: String, spd: float) -> void:
	_event(a, "you bumped into " + what(a, tag))
	_noise("bump", a.x, a.y, 0.3, a.id)
	var felt = Sensors.bump(self, a, tag, spd)      # API 3: contact force; -1 for an ideal body
	if a.needs != null:
		a.needs.hurt(felt if felt >= 0.0 else 0.05 + 0.15 * minf(spd / C.WALK_SPEED, 1.0))
	if agents.has(tag):
		var other = agents[tag]
		other.events.append(what(other, a.id) + " bumped into you")
	var falls: Array = [a.fall_speed, a.fall_chance] if a.needs == null else a.needs.stumbling(a.fall_speed, a.fall_chance)
	if spd >= float(falls[0]) and a.kind == "being" and rng.randf() < float(falls[1]):   # tired: more often
		a.posture = "fallen"
		a.seat = null
		a.seat_z = 0.0
		a.skill = null
		a.queued = null
		_event(a, "you fell down")
		Sensors.fell(self, a)
		_noise("thud", a.x, a.y, 0.6, "")
		if a.needs != null:
			a.needs.hurt(0.35)
		var side = 0
		for held in [a.holding, a.left]:
			if held != null and things.has(held) and things[held].held_by == a.id:
				var t = things[held]
				var hp = a.hand(side)
				_place_on_floor(t, hp.x, hp.y)
				_event(a, "you dropped the " + t.kind)
			side += 1
		a.holding = null
		a.left = null


## Small things on the floor in the way are pushed along (a ball rolls away).
##
## A thing within the body's radius ahead of it is moved 8 cm past its edge, unless a wall
## is in the way; a ball also gets a push in real time. The basket and what cannot be moved
## stay.
func _nudge_things(a, dir: Vector2) -> void:
	for t in things.values():
		if t.held_by != null or str(t.on) != "floor" or t.kind == "basket" or not t.movable:
			continue
		var p = thing_position(t)
		var d = Vector2(p.x - a.x, p.y - a.y)
		var reach: float = a.radius + t.size * 0.5
		if d.length() >= reach or d.dot(dir) <= 0.0:
			continue
		var push = dir * (reach + 0.08 - d.dot(dir))
		var np = Vector2(p.x, p.y) + push
		if not segment_hits(Vector2(p.x, p.y), np, 0.1, C.L_PARTITIONS | C.L_WORLD).is_empty():
			continue
		_rest_at(t, np.x, np.y, 0.0)
		if t.kind == "ball" and not lockstep:
			var body: RigidBody3D = t.node
			body.linear_velocity = Vector3(dir.x, 0.0, -dir.y) * 2.0
		_event(a, ("you kicked the " if t.kind == "ball" else "you nudged the ") + t.kind)
		_noise("thud" if t.kind != "ball" else "bounce", np.x, np.y, 0.25, "")


# ------------------------------------------------------------------- resolution --
## [kind, object]: thing, furniture, door, window, mirror, agent, self
##
## A thing shut away in a box or the fridge is not there for a hand; a body that is away is
## not either.
func resolve(a, target) -> Array:
	if target == null:
		return [null, null]
	var t = str(target)
	if t == "self" or t.begins_with("self:") or t == a.id or t == a.name:
		return ["self", a]
	if things.has(t):
		var th = things[t]
		if shut_away(th):
			return [null, null]                # shut away: not there for a hand
		return ["thing", th]
	if furniture.has(t):
		return ["furniture", furniture[t]]
	if doors.has(t):
		return ["door", doors[t]]
	if windows.has(t):
		return ["window", windows[t]]
	if mirrors.has(t):
		return ["mirror", mirrors[t]]
	if lights.has(t):
		return ["light", lights[t]]
	if agents.has(t) and agents[t].present:
		return ["agent", agents[t]]
	if names.has(t) and agents[names[t]].present:
		return ["agent", agents[names[t]]]
	return [null, null]


## Furniture with a door (the fridge): opened and closed like a door or the box's lid; what
## is put in it is inside, out of sight and out of reach while it is shut.
func opens(fid: String) -> bool:
	return furniture.has(fid) and bool(furniture[fid].get("opens", false))


## Whether where is furniture with its door shut (what is in it is out of sight).
func shut_in(where: String) -> bool:
	return opens(where) and not bool(furniture[where].get("open", false))


## Whether a thing is inside something shut: a box with its lid closed, or the fridge shut.
func shut_away(t) -> bool:
	if t.held_by != null:
		return false
	if things.has(str(t.on)):
		return not things[str(t.on)].open
	return shut_in(str(t.on))


## The height things stand at inside furniture with a door: a shelf a little under half its height.
static func inside_height(furn: Dictionary) -> float:
	return snappedf(0.45 * float(furn["top"]), 0.001)


## Where a thing is now (plan metres): in a hand, the hand; in a container, just above the
## container; else where it rests.
func thing_position(t) -> Vector3:
	if t.held_by != null and agents.has(t.held_by):
		var holder = agents[t.held_by]
		return holder.hand(1 if holder.left == t.id and holder.holding != t.id else 0)
	if things.has(str(t.on)):
		var cp = thing_position(things[str(t.on)])
		return Vector3(cp.x, cp.y, cp.z + 0.03)
	return Vector3(t.x, t.y, t.z)


## (distance from the body's centre, angle from straight ahead) to an object.
##
## Distance is to a thing's edge, furniture's nearest box, a door's, window's or mirror's
## segment, a body's edge, or a lamp's switch.
func reach(a, kind: String, obj) -> Vector2:
	var p = Vector2(a.x, a.y)
	var distance = 0.0
	var aim = Vector2.ZERO
	match kind:
		"thing":
			var tp = thing_position(obj)
			distance = maxf(0.0, Vector2(tp.x, tp.y).distance_to(p) - obj.size * 0.5)
			aim = Vector2(tp.x, tp.y)
		"furniture":
			distance = INF
			var ext: Array = obj["extent"]
			for b in obj["boxes"]:
				distance = minf(distance, C.point_rect_distance(p, float(b[0]), float(b[1]), float(b[2]), float(b[3])))
			aim = Vector2(clampf(p.x, float(ext[0]), float(ext[2])), clampf(p.y, float(ext[1]), float(ext[3])))
		"door", "window", "mirror":
			distance = C.point_segment_distance(p, obj["a"], obj["b"])
			aim = (obj["a"] + obj["b"]) * 0.5
		"agent":
			distance = maxf(0.0, Vector2(obj.x, obj.y).distance_to(p) - obj.radius)
			aim = Vector2(obj.x, obj.y)
		"light":                           # a room's lamp: its switch on the wall
			aim = obj["switch"]
			distance = aim.distance_to(p)
		_:
			return Vector2.ZERO
	if distance < 1e-6:
		return Vector2(distance, 0.0)
	return Vector2(distance, absf(C.wrap((aim - p).angle() - a.heading)))


## Whether a body can reach it: within its reach and its reach angle of straight ahead (what
## it holds always).
func within_reach(a, kind: String, obj) -> bool:
	if kind == "thing" and obj.held_by == a.id:
		return true
	var r = reach(a, kind, obj)
	return r.x <= a.reach and r.y <= a.reach_angle


## The thing, furniture or door within reach and within 60 degrees of straight ahead that
## passes ``test(kind, obj)``, nearest first: what a verb with no target acts on.
func _nearest(a, test: Callable):
	var best = null
	var best_d = INF
	for t in things.values():
		if t.held_by == a.id or not test.call("thing", t):
			continue
		if resolve(a, t.id)[0] == null or not within_reach(a, "thing", t):
			continue
		var r = reach(a, "thing", t)
		if r.y > deg_to_rad(60.0):
			continue
		if r.x < best_d:
			best = t.id
			best_d = r.x
	for group in [["furniture", furniture], ["door", doors]]:
		for obj in group[1].values():
			if not test.call(group[0], obj) or not within_reach(a, group[0], obj):
				continue
			var r2 = reach(a, group[0], obj)
			if r2.y > deg_to_rad(60.0):
				continue
			if r2.x < best_d:
				best = obj["id"]
				best_d = r2.x
	return best


# ------------------------------------------------------------------------- verbs --
## Logs a verb and its result for the evaluator and the scenarios (``log_entries``, the last
## 100000 or more).
func _log(a, verb: String, target, result: String) -> void:
	log_entries.append([tick, a.id, verb, target, result])
	if log_entries.size() > 200000:
		log_entries = log_entries.slice(100000)


## Does a verb now (its ``_do_<verb>``), logs the first thing it was told as the result, and
## when it moved a thing (picked up, put, dropped, given), the people who saw it done know
## where it went.
func _verb(a, verb: String, target) -> void:
	var before: int = a.events.size()
	var moved = a.holding if verb == "put" or verb == "drop" else (target if verb == "grab" else null)
	var had_left = a.left
	if has_method("_do_" + verb):
		call("_do_" + verb, a, target)
	var result: String = a.events[before] if a.events.size() > before else ""
	_log(a, verb, target, result)
	if verb == "grab" and a.holding != null:
		moved = a.left if a.left != null and a.left != had_left else a.holding
	if moved != null and (result.begins_with("you put") or result.begins_with("you picked") \
			or result.begins_with("you dropped") or result.begins_with("you gave")):
		for person in people.values():
			person.witness(a, str(moved))             # people who see it done know where it went


## Shows a hand reaching for a point for the next three ticks.
func _reach_anim(a, point) -> void:
	if point != null:
		a.reach_point = point
		a.reach_until = tick + 3


## Whether a reach is refused, and why it is told: nothing there, too far (beyond its reach,
## or turned away), or, for a body file with a highest reach, too high.
func _refuse_reach(a, kind, obj) -> bool:
	if kind == null:
		_event(a, "you reach for nothing")
		return true
	if not within_reach(a, kind, obj):
		_event(a, "it is too far to reach")
		return true
	if kind == "thing" and not a.spec.is_empty() and a.spec.get("reach_high", null) != null \
			and obj.held_by != a.id and thing_position(obj).z > float(a.spec["reach_high"]):
		_event(a, "it is too high to reach")
		return true
	return false


## The verb grab: picks up the thing named (or the nearest movable one within reach), when a
## hand is free, it is within reach, nobody else holds it, it can be lifted, the body can
## carry it, and the grasp holds. A heavy thing a two-handed body takes in both hands; a
## second thing goes in the second hand.
func _do_grab(a, target) -> void:
	var body_says: String = Skills.body_refusal(a, "grab")
	if body_says != "":
		_event(a, body_says)
		return
	if not skills.free_hand(a):
		_event(a, skills.hands_full(a))
		return
	if target == null:
		target = _nearest(a, func(k, o): return k == "thing" and o.movable and o.held_by == null)
		if target == null:
			_event(a, "there is nothing here to pick up")
			return
	var r = resolve(a, target)
	var kind = r[0]
	var obj = r[1]
	if kind in ["furniture", "door", "window", "mirror", "light"]:      # a ceiling lamp too
		_event(a, "you cannot lift the " + str(obj.get("kind", kind)))
		return
	if kind == "agent" or kind == "self":
		_event(a, "you cannot pick that up")
		return
	if _refuse_reach(a, kind, obj):
		return
	if obj.held_by != null and obj.held_by != a.id:
		_event(a, "%s is holding the %s" % [what(a, obj.held_by), obj.kind])
		return
	if not obj.movable:
		_event(a, "you cannot lift the " + obj.kind)
		return
	var refusal: String = skills.carry_refusal(a, obj)
	if refusal != "":
		_event(a, refusal)
		return
	_reach_anim(a, thing_position(obj))
	if not skills.grasp_holds(a, obj):
		return
	var was_on = obj.on
	obj.held_by = a.id
	obj.on = null
	pastimes.picked(obj, was_on)              # carrots off the patch: a harvest (pastimes.gd)
	if a.holding == null:
		a.holding = obj.id
		if skills.two_handed(a, obj):
			a.left = obj.id                     # held in both hands
	else:
		a.left = obj.id
	_update_thing_visual(obj)
	_event(a, "you picked up the " + obj.kind)


## Puts a thing on the floor at a point (the nearest free spot when something is there).
func _place_on_floor(t, x: float, y: float) -> void:
	if not body_fits(x, y, 0.06, ""):
		var p = free_spot(x, y, "", 0.08)
		x = p.x
		y = p.y
	t.held_by = null
	t.on = "floor"
	_rest_at(t, x, y, 0.0)


## Puts a thing's body at rest at a plan point: in the physics again, still, on the things'
## layer.
func _rest_at(t, x: float, y: float, z: float) -> void:
	t.x = x
	t.y = y
	t.z = z
	var body: RigidBody3D = t.node
	if body != null:
		body.freeze = false
		body.collision_layer = C.L_THINGS
		body.collision_mask = C.L_WORLD | C.L_THINGS | C.L_GLASS
		body.global_transform = Transform3D(Basis.IDENTITY, C.p2g(x, y, z + 0.002))
		body.linear_velocity = Vector3.ZERO
		body.angular_velocity = Vector3.ZERO
		body.visible = true
		# Under lockstep a thing put down stays exactly where the world put it: held still, so
		# no physics frame between ticks moves it (only the world's rules do: a nudge, a kick).
		body.freeze = lockstep
		body.sleeping = lockstep


## The verb drop: what it holds falls at its hand (at its feet when the hand is past a
## wall).
func _do_drop(a, _target) -> void:
	if a.holding == null:
		_event(a, "you are not holding anything")
		return
	var t = things[a.holding]
	var hp = a.hand()
	var hx: float = hp.x
	var hy: float = hp.y
	if not segment_hits(Vector2(a.x, a.y), Vector2(hx, hy), 0.5, C.L_PARTITIONS).is_empty():
		hx = a.x
		hy = a.y
	a.holding = null
	_place_on_floor(t, hx, hy)
	_event(a, "you dropped the " + t.kind)
	_noise("thud", hx, hy, 0.35 if t.kind != "ball" else 0.45, "")


## Puts a thing on furniture near a point: on its surface box (the largest at the surface's
## height), at least 12 cm in from its edges; inside furniture that opens (the fridge), on
## its shelf and held still.
func put_on(t, furn: Dictionary, near: Vector2) -> void:
	var best = furn["boxes"][0]
	var surface = furn.get("surface", null)
	for b in furn["boxes"]:
		var area = (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))
		var best_area = (float(best[2]) - float(best[0])) * (float(best[3]) - float(best[1]))
		var match_b = surface != null and is_equal_approx(float(b[4]), float(surface))
		var match_best = surface != null and is_equal_approx(float(best[4]), float(surface))
		if (match_b and not match_best) or (match_b == match_best and area > best_area):
			best = b
	var x0 = float(best[0])
	var y0 = float(best[1])
	var x1 = float(best[2])
	var y1 = float(best[3])
	var mx = minf(0.12, (x1 - x0) * 0.5)
	var my = minf(0.12, (y1 - y0) * 0.5)
	var z = float(surface) if surface != null else float(best[4])
	t.held_by = null
	t.on = furn["id"]
	if bool(furn.get("opens", false)):           # inside the fridge, on its shelf, held still
		t.x = clampf(near.x, x0 + mx, x1 - mx)
		t.y = clampf(near.y, y0 + my, y1 - my)
		t.z = inside_height(furn)
		_hold_inside(t)
		return
	_rest_at(t, clampf(near.x, x0 + mx, x1 - mx), clampf(near.y, y0 + my, y1 - my), z)


## A thing inside furniture with a door: no physics (the piece's own body would push it
## out), shown only while the door is open.
func _hold_inside(t) -> void:
	var body: RigidBody3D = t.node
	if body == null:
		return
	body.freeze = true
	body.collision_layer = 0
	body.collision_mask = 0
	body.global_transform = Transform3D(Basis.IDENTITY, C.p2g(t.x, t.y, t.z + 0.002))
	body.visible = not shut_in(str(t.on))


## Puts a thing in a container.
func put_in(t, container) -> void:
	t.held_by = null
	t.on = container.id
	_put_in_node(t, container)


## Puts a thing's body in a container: just above where the container is, out of the physics
## (it moves with the container).
func _put_in_node(t, container) -> void:
	var cp = thing_position(container)
	t.x = cp.x
	t.y = cp.y
	t.z = cp.z + 0.03
	var body: RigidBody3D = t.node
	if body != null:
		body.freeze = true
		body.collision_layer = 0
		body.collision_mask = 0


## The verb put: what it holds onto or into the target, within reach. To a body: given (if
## their hand is free and they are awake). Into a container: if it is open and no one else
## holds it. Into the fridge: if it is open. On a surface: put there (a cup put in the sink
## fills with water). Nothing or "floor": dropped.
func _do_put(a, target) -> void:
	var refusal = Skills.body_refusal(a, "put")
	if refusal != "":
		_event(a, refusal)
		return
	if a.holding == null:
		_event(a, "you are not holding anything")
		return
	if target == null or target == "floor":
		_do_drop(a, null)
		return
	var t = things[a.holding]
	var r = resolve(a, target)
	var kind = r[0]
	var obj = r[1]
	if kind == "self" or (kind == "thing" and obj.id == t.id):
		_event(a, "you are already holding it")
		return
	if _refuse_reach(a, kind, obj):
		return
	if kind == "agent":
		if obj.holding != null or obj.asleep:
			_event(a, what(a, obj.id) + " cannot take it")
			return
		t.held_by = obj.id
		t.on = null
		obj.holding = t.id
		a.holding = null
		_event(a, "you gave the %s to %s" % [t.kind, what(a, obj.id)])
		obj.events.append("%s gave you the %s" % [what(obj, a.id), t.kind])
		return
	if kind == "thing":
		if not obj.container:
			_event(a, "you cannot put things in the " + obj.kind)
			return
		if not obj.open:
			_event(a, "the %s is closed" % obj.kind)
			return
		if obj.held_by != null and obj.held_by != a.id:
			_event(a, "%s is holding the %s" % [what(a, obj.held_by), obj.kind])
			return
		_reach_anim(a, thing_position(obj))
		a.holding = null
		put_in(t, obj)
		_event(a, "you put the %s in the %s" % [t.kind, obj.kind])
		return
	if kind == "furniture" and bool(obj.get("opens", false)):     # in the fridge, when it is open
		if not bool(obj.get("open", false)):
			_event(a, "the %s is closed" % obj["kind"])
			return
		a.holding = null
		put_on(t, obj, Vector2(a.x, a.y))
		_reach_anim(a, Vector3(t.x, t.y, t.z + 0.05))
		_event(a, "you put the %s in the %s" % [t.kind, obj["kind"]])
		return
	if kind == "furniture" and obj.get("surface", null) != null:
		a.holding = null
		put_on(t, obj, Vector2(a.x, a.y))
		_reach_anim(a, Vector3(t.x, t.y, t.z + 0.05))
		if bool(obj.get("drink", false)) and t.kind == "cup":
			t.full = true
			_event(a, "you put the cup in the %s and it filled with water" % obj["kind"])
			_noise("water", t.x, t.y, 0.3, "")
		else:
			_event(a, "you put the %s on the %s" % [t.kind, obj["kind"]])
		return
	var nm = obj.get("kind", kind) if obj is Dictionary else kind
	_event(a, "you cannot put things on the " + str(nm))


## The verb open (``_open_close``).
func _do_open(a, target) -> void:
	_open_close(a, target, true)


## The verb close (``_open_close``).
func _do_close(a, target) -> void:
	_open_close(a, target, false)


## Opens or closes the target (or the nearest door, box or fridge within reach): the
## fridge's door; a door (not when it is locked, and not shut on someone in its way); its
## computer; a box's lid (a seeker opening it searches it). A body file may make a door or a
## lid stick. Each makes its sound.
func _open_close(a, target, opening: bool) -> void:
	var word = "open" if opening else "close"
	if target == null:
		target = _nearest(a, func(k, o): return k == "door" or (k == "thing" and o.lid) \
			or (k == "furniture" and bool(o.get("opens", false))))
		if target == null:
			_event(a, "there is nothing here to " + word)
			return
	var r = resolve(a, target)
	var kind = r[0]
	var obj = r[1]
	if kind == "furniture" and bool(obj.get("opens", false)):    # the fridge: its door, like a box's lid
		if _refuse_reach(a, kind, obj):
			return
		if bool(obj.get("open", false)) == opening:
			_event(a, "the %s is already %s" % [obj["kind"], "open" if opening else "closed"])
			return
		if skills.sticks(a, "door"):
			_event(a, "the %s door is stuck" % obj["kind"])
			return
		_reach_anim(a, Vector3(obj["center"].x, obj["center"].y, 1.0))
		set_opened(str(obj["id"]), opening)
		_event(a, "you %s the %s" % ["opened" if opening else "closed", obj["kind"]])
		if opening:
			pastimes.opened(a, obj, false)       # what it found there
		_noise("door", obj["center"].x, obj["center"].y, 0.3, "")
		return
	if kind == "door":
		if _refuse_reach(a, kind, obj):
			return
		if bool(obj["open"]) == opening:
			_event(a, "the door is already " + ("open" if opening else "closed"))
			return
		var mid: Vector2 = (obj["a"] + obj["b"]) * 0.5
		if opening and bool(obj["locked"]):
			_event(a, "the door is locked")
			_noise("rattle", mid.x, mid.y, 0.3, "")
			return
		if skills.sticks(a, "door"):
			_event(a, "the door is stuck")
			_noise("rattle", mid.x, mid.y, 0.3, "")
			return
		if not opening:
			for other in agents.values():
				if other.present and C.point_segment_distance(Vector2(other.x, other.y), obj["a"], obj["b"]) < other.radius:
					_event(a, "something is in the way of the door")
					return
		_reach_anim(a, Vector3(mid.x, mid.y, 1.0))
		set_door(obj["id"], opening)
		_event(a, "you %s the door" % ("opened" if opening else "closed"))
		_noise("door", mid.x, mid.y, 0.5, "")
		return
	if kind == "thing" and activities != null and activities.is_computer(obj):
		activities.computer_open(a, obj, opening)     # its computer (docs/computer.md)
		return
	if kind == "thing" and activities != null and obj.kind == "tablet" and opening:
		if not _refuse_reach(a, kind, obj):
			activities.calls.touched(a)                # opened, as touched: it rings (video_call.gd)
		return
	if kind == "thing" and obj.lid:
		if _refuse_reach(a, kind, obj):
			return
		if obj.open == opening:
			_event(a, "the %s is already %s" % [obj.kind, "open" if opening else "closed"])
			return
		if skills.sticks(a, "lid"):
			_event(a, "the %s is stuck" % obj.kind)
			return
		_reach_anim(a, thing_position(obj))
		obj.open = opening
		_update_thing_visual(obj)
		_event(a, "you %s the %s" % ["opened" if opening else "closed", obj.kind])
		if opening and activities != null:
			activities.opened(a, obj)
		if opening:
			pastimes.opened(a, obj, true)
		_noise("lid", obj.x, obj.y, 0.15, "")
		return
	if kind == null:
		_event(a, "you reach for nothing")
		return
	_event(a, "you cannot %s that" % word)


## Open or shut furniture with a door (the fridge): drawn so, and what is in it shown or hidden.
func set_opened(fid: String, open: bool) -> void:
	if not opens(fid):
		return
	furniture[fid]["open"] = open
	builder.set_opened(fid, open, smooth)
	for t in things.values():
		if t.held_by == null and str(t.on) == fid and t.node != null:
			t.node.visible = open


## Opens or shuts a door (drawn swinging when the world moves smoothly).
func set_door(id: String, open: bool) -> void:
	if not doors.has(id):
		return
	doors[id]["open"] = open
	builder.set_door(id, open, smooth)


## The verb eat: eats the food named (or what it holds, or the nearest food within reach):
## the thing is gone and its food is energy. Not when it is full (energy at 0.97 or more),
## nor food someone else holds; a body with a battery charges instead.
func _do_eat(a, target) -> void:
	var refusal = Skills.body_refusal(a, "eat")
	if refusal != "":
		_event(a, refusal)
		return
	if target == null:
		target = a.holding if a.holding != null else _nearest(a, func(k, o): return k == "thing" and o.food > 0.0)
		if target == null:
			_event(a, "there is nothing here to eat")
			return
	var r = resolve(a, target)
	var kind = r[0]
	var obj = r[1]
	if kind != "thing":
		_event(a, "you cannot eat that" if kind != null else "you reach for nothing")
		return
	if _refuse_reach(a, kind, obj):
		return
	if obj.food <= 0.0:
		_event(a, "you cannot eat the " + obj.kind)
		return
	if obj.held_by != null and obj.held_by != a.id:
		_event(a, "%s is holding the %s" % [what(a, obj.held_by), obj.kind])
		return
	if a.needs != null and a.needs.energy >= 0.97:
		_event(a, "you are full")
		return
	if a.holding == obj.id:
		a.holding = null
	_remove_thing(obj)
	if a.needs != null:
		a.needs.energy = minf(1.0, a.needs.energy + obj.food)
	_event(a, "you ate the " + obj.kind)
	_noise("crunch", a.x, a.y, 0.2, "")


## Takes a thing out of the world (eaten, cooked, cleared away).
func _remove_thing(t) -> void:
	things.erase(t.id)
	if t.node != null:
		t.node.queue_free()
		t.node = null


## The verb drink: from the tap (a drink spot: the sink) or a full cup; a little energy
## back.
func _do_drink(a, target) -> void:
	if target == null:
		if a.holding != null and things[a.holding].kind == "cup":
			target = a.holding
		else:
			target = _nearest(a, func(k, o): return (k == "furniture" and bool(o.get("drink", false))) or (k == "thing" and o.kind == "cup"))
		if target == null:
			_event(a, "there is nothing here to drink")
			return
	var r = resolve(a, target)
	var kind = r[0]
	var obj = r[1]
	if kind == null:
		_event(a, "you reach for nothing")
		return
	if _refuse_reach(a, kind, obj):
		return
	if kind == "furniture" and bool(obj.get("drink", false)):
		_event(a, "you drank water from the tap")
	elif kind == "thing" and obj.kind == "cup":
		if not obj.full:
			_event(a, "the cup is empty")
			return
		obj.full = false
		_update_thing_visual(obj)
		_event(a, "you drank the water")
	else:
		_event(a, "there is nothing to drink there")
		return
	if a.needs != null:
		a.needs.energy = minf(1.0, a.needs.energy + 0.02)
	_noise("water", a.x, a.y, 0.2, "")


func _seat_on(a, furn: Dictionary, spot: Array, posture: String) -> void:
	a.x = float(spot[0])
	a.y = float(spot[1])
	a.seat_z = float(spot[2])
	a.heading = float(spot[3])
	a.seat = furn["id"]
	a.posture = posture


func _do_sit(a, target) -> void:
	_rest_on(a, target, "sitting")


func _do_lie(a, target) -> void:
	_rest_on(a, target, "lying")


## Sits or lies down: on the floor (``target`` null or "floor"), or on furniture with a seat
## or a bed within reach, at its spot. A sofa seats more than one, each at a free place of
## its seats; lying needs the bed to oneself.
func _rest_on(a, target, posture: String) -> void:
	var verb = "sat down" if posture == "sitting" else "lay down"
	if a.posture == posture and (target == null or target == a.seat):
		_event(a, "you are already " + posture)
		return
	if target == null or target == "floor":
		if a.seat != null:
			_stand_up(a)
		a.posture = posture
		a.seat = null
		a.seat_z = 0.0
		_event(a, "you %s on the floor" % verb)
		return
	var r = resolve(a, target)
	var kind = r[0]
	var obj = r[1]
	if kind != "furniture" or (posture == "sitting" and obj.get("seat", null) == null and obj.get("bed", null) == null) \
			or (posture == "lying" and obj.get("bed", null) == null):
		if kind == null:
			_event(a, "you reach for nothing")
		else:
			var nm = obj.get("kind", "that") if obj is Dictionary else "that"
			_event(a, "you cannot %s on the %s" % ["sit" if posture == "sitting" else "lie", nm])
		return
	if _refuse_reach(a, kind, obj):
		return
	var spot = obj.get("seat", null) if posture == "sitting" else obj.get("bed", null)
	if spot == null:
		spot = obj.get("bed", null)
	var there = []
	for other in agents.values():
		if other != a and other.present and other.seat == obj["id"]:
			there.append(other)
	if not there.is_empty():
		# API 2: a sofa seats more than one ("seats"): the first free place, its main
		# seat first. Lying down still needs it to oneself.
		var spots = []
		if posture == "sitting":
			spots = [spot] + obj.get("seats", [])
		var free = null
		for s2 in spots:
			var ok = true
			for o in there:
				if o.posture != "sitting" or Vector2(o.x - float(s2[0]), o.y - float(s2[1])).length() <= 0.3:
					ok = false
			if ok and free == null:
				free = s2
		if free == null:
			_event(a, what(a, there[0].id) + " is already there")
			return
		spot = free
	_seat_on(a, obj, spot, posture)
	_event(a, "you %s %s the %s" % [verb, "at" if str(obj["kind"]) == "desk" else "on", obj["kind"]])


## Stands up from where it sits or lies, at the furniture's approach (or a free spot near
## it).
func _stand_up(a) -> void:
	if a.seat != null and furniture.has(a.seat):
		var furn: Dictionary = furniture[a.seat]
		var ap = furn.get("approach", null)
		var p = free_spot(float(ap[0]) if ap != null else a.x, float(ap[1]) if ap != null else a.y, a.id)
		a.x = p.x
		a.y = p.y
	a.seat = null
	a.seat_z = 0.0
	a.posture = "standing"


## The verb stand: up from sitting, lying or a fall, at a free spot.
func _do_stand(a, _target) -> void:
	if a.posture == "standing":
		_event(a, "you are already standing")
		return
	_stand_up(a)
	var p = free_spot(a.x, a.y, a.id)
	a.x = p.x
	a.y = p.y
	_event(a, "you stood up")


## The verb sleep: not standing up, and not when it is rested.
func _do_sleep(a, _target) -> void:
	if a.posture == "standing":
		_event(a, "you cannot sleep standing up")
		return
	if a.needs != null and a.needs.rest >= 0.95:
		_event(a, "you are not sleepy")
		return
	_fall_asleep(a, "you fell asleep")


func _fall_asleep(a, text: String) -> void:
	a.skill = null
	a.queued = null
	a.asleep = true
	a.gesture = ""
	a.gaze_yaw = 0.0
	a.gaze_pitch = 0.0
	_event(a, text)


func _wake(a, text: String) -> void:
	if a.asleep:
		a.asleep = false
		_event(a, text)


func _do_wake(a, _target) -> void:
	_event(a, "you are already awake")


## Starts a gesture (point, wave) at a target for GESTURE_TICKS ticks: others see it, and
## the figure shows it.
func _gesture(a, name_: String, target) -> void:
	a.gesture = name_
	a.gesture_target = target
	a.gesture_until = tick + C.GESTURE_TICKS


## The verb point: at a target (seen by others as pointing at it), or at nothing.
func _do_point(a, target) -> void:
	var r = resolve(a, target)
	var kind = r[0]
	var obj = r[1]
	if kind == null:
		_gesture(a, "point", null)
		_event(a, "you pointed")
		return
	_gesture(a, "point", target)
	var w = "yourself"
	if kind == "agent":
		w = what(a, obj.id)
	elif kind != "self":
		var k = obj.kind if kind == "thing" else (obj.get("kind", kind) if kind == "furniture" else kind)
		w = "the " + str(k)
	_event(a, "you pointed at " + w)


# API 2: the activities' verbs (scripts/activities.gd).
func _do_watch(a, target) -> void:
	_activity("watch", a, target)


func _do_read(a, target) -> void:
	_activity("read", a, target)


func _do_play(a, target) -> void:
	if pastimes.play(a, target):         # an instrument (pastimes.gd)
		return
	_activity("play", a, target)


func _do_listen(a, target) -> void:
	_activity("listen", a, target)


func _do_cook(a, target) -> void:
	_activity("cook", a, target)


## Hands an activity's verb (watch, read, play, listen, cook) to the activities.
func _activity(verb: String, a, target) -> void:
	if activities == null:
		_event(a, "there is nothing to %s here" % verb)
		return
	activities.call(verb, a, target)


## How large the film frames are that a being is given with its observations (its join's
## "media"; 0: none).
func set_media(name_: String, size: int) -> void:
	var a = agent(name_)
	if a != null and activities != null:
		activities.frame_sizes[a.id] = maxi(size, 0)


func _do_wave(a, target) -> void:
	_gesture(a, "wave", target)
	_event(a, "you waved")


## The verb touch: its own face (where it feels a mark, the mirror test's touch), another
## body (they are told and woken, and a person answers it), a television, radio, computer or
## stove (the activities), a room's lamp at its switch, a lamp or other thing, the fire (a
## burn when lit), the mirror, or anything else in reach.
func _do_touch(a, target) -> void:
	if target == null:
		_event(a, "you touched nothing")
		return
	var r = resolve(a, target)
	var kind = r[0]
	var obj = r[1]
	if kind == "self":
		var place = ""
		if str(target).begins_with("self:"):
			place = str(target).split(":", true, 1)[1]
		var places: Array = [place] if place != "" else C.FACE_PLACES
		var felt = []
		for m in a.marks:
			if places.has(m.place):
				felt.append(m.describe())
		a.felt = felt
		_event(a, "you touched " + (("your " + place) if place != "" else "your face"))
		for text in felt:
			_event(a, "you feel something: " + text)
		a.contacts.append(a.id)
		Sensors.touched(a, a.id, "face")
		a.touch_place = place if place != "" else "forehead"
		a.reach_until = tick + 5
		return
	if kind == null:
		_event(a, "you reach for nothing")
		return
	if _refuse_reach(a, kind, obj):
		return
	a.contacts.append(obj.id if kind in ["thing", "agent"] else obj["id"])
	Sensors.touched(a, str(obj.id if kind in ["thing", "agent"] else obj["id"]))
	if kind == "agent":
		Sensors.touched(obj, a.id, "arm", 5.0)
		_reach_anim(a, Vector3(obj.x, obj.y, obj.eye_z() - 0.5))
		_event(a, "you touched " + what(a, obj.id))
		obj.events.append(what(obj, a.id) + " touched you")
		if obj.asleep:
			_wake(obj, "you woke up: someone touched you")
		if obj.controller != null:
			obj.controller.touched_by(a)
		return
	if activities != null and activities.touch(a, kind, obj):
		return                           # API 2: the television, the radio, the stove
	if pastimes.touch(a, kind, obj):
		return                           # an instrument: it sounds
	if kind == "light":                  # a room's lamp, at its switch
		_reach_anim(a, Vector3(obj["switch"].x, obj["switch"].y, C.SWITCH_HEIGHT))
		set_light(str(obj["id"]), not bool(obj["lit"]))
		_event(a, "the %s turned %s" % [obj["kind"], "on" if obj["lit"] else "off"])
		return
	if kind == "thing":
		_reach_anim(a, thing_position(obj))
		if obj.light > 0.0:
			obj.lit = not obj.lit
			_update_thing_visual(obj)
			_event(a, "the %s turned %s" % [obj.kind, "on" if obj.lit else "off"])
			_noise("click", obj.x, obj.y, 0.1, "")
			return
		_event(a, "you touched the " + obj.kind)
		return
	if kind == "furniture" and bool(obj.get("fire", false)):
		if bool(obj.get("lit", false)):
			if a.needs != null:
				a.needs.hurt(0.5)
			_event(a, "you burned your hand on the fire")
		else:
			_event(a, "the ashes are cold")
		return
	if kind == "mirror":
		var mid: Vector2 = (obj["a"] + obj["b"]) * 0.5
		_reach_anim(a, Vector3(mid.x, mid.y, 1.3))
		_event(a, "you touched the mirror: it is cold and smooth")
		return
	_event(a, "you touched the " + str(obj.get("kind", kind) if obj is Dictionary else kind))


# ------------------------------------------------------------------------- speech --
# Where words come from, by who says them, when nothing else says (world.api.Heard.source):
# a visitor types, the household is the household, anyone else (a being) is the world.
const SOURCE_OF_KIND := {"visitor": "typed", "person": "household"}


## Speech is words: control characters (a young being's babble can hold any byte) go.
##
## Words said: control characters dropped, every kind of space and line break one space (as
## the reference world's " ".join(text.split())), at most 500 characters, louder when they
## end with "!". They travel to every listener at the end of the tick (``_deliver``), from its
## head. Where the words came from is kept (typed, speech, household, world); its mouth moves
## for about as long as the words take to say. A being's go to a caller too, if the tablet hears.
func _say(a, text: String, source: String = "", confidence = null) -> void:
	var printable = ""
	for ch in text:
		printable += " " if C.blank(ch.unicode_at(0)) else ch
	var cleaned = " ".join(printable.split(" ", false)).strip_edges().left(500)
	if cleaned == "":
		return
	var loudness = 2.0 if cleaned.ends_with("!") else 1.0
	var origin: Array = Sensors.speech_source(a, loudness)     # API 3: from its head
	if not source in ["typed", "speech", "household", "world"]:
		source = str(SOURCE_OF_KIND.get(a.kind, "world"))
	var said := {"speaker": a.id, "text": cleaned, "x": a.x, "y": a.y, "z": origin[0], "loudness": origin[1],
		"source": source}
	if said["source"] == "speech" and typeof(confidence) in [TYPE_INT, TYPE_FLOAT]:
		said["confidence"] = snappedf(clampf(float(confidence), 0.0, 1.0), 0.001)
	_speech.append(said)
	if a.kind == "being" and activities != null:
		activities.calls.heard_from(a, cleaned, float(origin[1]))     # to a caller, near the tablet
	if voices != null and (a.kind == "person" or a.kind == "being"):
		voices.speak(a, cleaned, float(origin[1]))     # its sound comes when it is made
	a.speaking_until = tick + maxi(2, int(cleaned.split(" ", false).size() / 2.5 / C.TICK_SECONDS))
	transcript.append([tick, a.name, cleaned])
	if transcript.size() > 200:
		transcript.pop_front()


## Someone speaks because the world says so (the admin's say_as: a protocol, a scenario).
func say(name_: String, text: String) -> bool:
	var a = agent(name_)
	if a == null:
		return false
	_say(a, text, "world")
	return true


## A sound made this tick (a door, a thud, footsteps): heard at the end of the tick
## (``_deliver``) by everyone near enough.
func _noise(kind: String, x: float, y: float, loudness: float, source: String) -> void:
	_noises.append({"kind": kind, "x": x, "y": y, "loudness": loudness, "source": source})


## Every collider a straight line at height z crosses, in order: [{id, kind}].
##
## At most 12 hits.
func segment_hits(a2: Vector2, b2: Vector2, z: float, mask: int) -> Array:
	var space = get_world_3d().direct_space_state
	var out = []
	var exclude: Array[RID] = []
	var from = C.p2g(a2.x, a2.y, z)
	var to = C.p2g(b2.x, b2.y, z)
	for _i in 12:
		_ray.from = from
		_ray.to = to
		_ray.collision_mask = mask
		_ray.exclude = exclude
		_ray.collide_with_areas = false
		var hit = space.intersect_ray(_ray)
		if hit.is_empty():
			break
		var col = hit["collider"]
		out.append({"id": _tag_of(col), "kind": str(col.get_meta("kind", "wall")) if col.has_meta("kind") else "wall"})
		exclude.append(hit["rid"])
	return out


## How loud a sound of ``source`` loudness is at a listener: it falls with distance (1 / (1
## + d)), and each wall, door, window or fence between takes its share (C.ATTENUATION).
## Quiet enough already, the walls are not checked.
func loudness(x0: float, y0: float, x1: float, y1: float, source: float) -> float:
	var distance = Vector2(x1 - x0, y1 - y0).length()
	var level = source / (1.0 + distance)
	if level < C.SOUND_LOUDNESS:
		return level
	for hit in segment_hits(Vector2(x0, y0), Vector2(x1, y1), 1.0, C.L_PARTITIONS):
		var k: String = hit["kind"]
		level *= float(C.ATTENUATION.get(k, 0.25))
	return level


## Where a sound comes from, relative to where the listener looks (radians, -PI..PI).
func _bearing(listener, x: float, y: float) -> float:
	return C.wrap(atan2(y - listener.y, x - listener.x) - listener.heading - listener.gaze_yaw)


## The house's own sounds each tick: footsteps of anyone walking (louder the faster; not
## heard by the walker), a lit fire's crackle, and rain while it rains, soft indoors and loud
## outside.
func _ambient() -> void:
	for a in agents.values():
		if a.present and a.speed > 0.3 and a.posture == "standing":
			_noise("footsteps", a.x, a.y, 0.25 * a.speed / C.WALK_SPEED, a.id)
	for fid in furniture:
		var f: Dictionary = furniture[fid]
		if bool(f.get("fire", false)) and bool(f.get("lit", false)):
			_noise("crackle", f["center"].x, f["center"].y, 0.25, fid)
	if raining():
		for a in agents.values():
			if a.present:
				var outdoors: bool = not layout.is_indoor(Vector2(a.x, a.y))
				a.sounds["rain|"] = {"kind": "rain", "bearing": 0.0, "distance": 0.0, "loudness": 0.6 if outdoors else 0.15}


## Whether a line introduces its speaker by that name ("I'm Anna", "this is Anna", "call me
## Anna").
static func introduces(text: String, name_: String) -> bool:
	var lowered = " " + text.to_lower().replace(",", " ").replace(".", " ").replace("!", " ") + " "
	var who = name_.to_lower()
	for lead in ["i'm", "i am", "name is", "call me", "it's", "this is"]:
		if lowered.find(" %s %s " % [lead, who]) >= 0:
			return true
	return false


## Sounds and speech travel to every listener at the end of the tick: each heard as loud as
## ``loudness`` says, from where (bearing, distance). Too quiet: not heard. Asleep: woken by
## what is loud enough, else nothing. Words loud enough are heard as words (with who said
## them when the listener knows them; a speaker who introduces themselves is known from then
## on); quieter, only a voice. A speaker hears its own words (as its own microphones would),
## and the people of the house are told what they heard; words for the beings alone (a caller's,
## from the tablet) reach no one else.
func _deliver() -> void:
	var listeners = []
	for a in agents.values():
		if a.present:
			listeners.append(a)
	for n in _noises:
		for l in listeners:
			if l.id == n["source"] and n["kind"] == "footsteps":
				continue
			var level = loudness(n["x"], n["y"], l.x, l.y, n["loudness"])
			if level < C.SOUND_LOUDNESS:
				continue
			if l.asleep:
				if level >= C.WAKE_LOUDNESS:
					_wake(l, "you woke up: a %s woke you" % n["kind"])
				else:
					continue
			var distance = Vector2(n["x"] - l.x, n["y"] - l.y).length()
			var bearing = _bearing(l, n["x"], n["y"]) if distance > 1e-6 else 0.0
			var key = "%s|%s" % [n["kind"], n["source"] if n["source"] != "" else "%.1f,%.1f" % [n["x"], n["y"]]]
			l.sounds[key] = {"kind": n["kind"], "bearing": C.r4(bearing), "distance": C.r4(distance), "loudness": C.r4(level)}
	for s in _speech:
		var speaker = agents.get(s["speaker"], null)
		for l in listeners:
			if bool(s.get("beings_only", false)) and l.kind != "being":
				continue                         # a caller's words (video_call.gd): the household never hears a call
			if l.id == s["speaker"]:
				l.heard.append(_from(Sensors.own_voice(l, s["text"], float(s["loudness"])), s))
				continue
			var level = loudness(s["x"], s["y"], l.x, l.y, s["loudness"])
			if level < C.SOUND_LOUDNESS:
				continue
			if l.asleep:
				if level >= C.WAKE_LOUDNESS:
					_wake(l, "you woke up: a voice woke you")
				else:
					continue
			var distance = Vector2(s["x"] - l.x, s["y"] - l.y).length()
			var bearing = _bearing(l, s["x"], s["y"]) if distance > 1e-6 else 0.0
			if level >= C.WORDS_LOUDNESS:
				if speaker != null and introduces(s["text"], speaker.name):
					l.known[speaker.id] = true
				var who: String = speaker.name if speaker != null and l.known.has(speaker.id) else ""
				var heard_now = {"speaker": who, "text": s["text"], "bearing": C.r4(bearing), "distance": C.r4(distance),
					"loudness": C.r4(level), "own": false}
				var took = Sensors.delay(self, l, s["x"], s["y"])          # API 3
				if took > 0.0:
					heard_now["delay"] = took
				l.heard.append(_from(heard_now, s))
				if l.controller != null and speaker != null:
					l.controller.hear(speaker, s["text"], level)
			else:
				l.sounds["voice|" + str(s["speaker"])] = {"kind": "voice", "bearing": C.r4(bearing), "distance": C.r4(distance), "loudness": C.r4(level)}
	_noises.clear()
	_speech.clear()


## A heard line says where its words came from, and a recognised one how sure.
static func _from(heard: Dictionary, said: Dictionary) -> Dictionary:
	heard["source"] = said["source"]
	if said.has("confidence"):
		heard["confidence"] = said["confidence"]
	return heard


## The owner's voice as sound: every being in earshot hears it, attenuated by distance
## and walls (an extension beside the contract's Heard text; see the protocol doc).
func deliver_audio(speaker_name: String, pcm: PackedByteArray, rate: int) -> void:
	var s = agent(speaker_name)
	if s != null:
		_sound_from(s, pcm, rate, 1.0)


## A voice as sound (scripts/voices.gd: a person's or a being's line, made), from where they
## stand now, as loud as the line was said ("!" is louder): heard as the owner's voice is, and
## by the speaker itself when it is a being, through its own ears. A speaker who has left is
## heard no more. A being's voice goes to the one it is on a call with too (video_call.gd).
func deliver_voice(speaker_id: String, pcm: PackedByteArray, rate: int, source: float) -> void:
	var s = agents.get(speaker_id, null)
	if s != null and s.present:
		_sound_from(s, pcm, rate, source)
		if s.kind == "being" and activities != null:
			activities.calls.voice_from(s, pcm, rate, source)     # to the one it is on a call with


## A voice's sound from ``s`` to every being in earshot: attenuated by distance and walls
## (``loudness``), from where (``bearing``), named only to a being that knows them, through its
## own ears (Sensors.hear_audio, API 3); a sleeper hears only what would wake it. A being hears
## its own voice too, as its own ears do (Sensors.own_voice: at its head, or from its
## microphones), unnamed: nothing in the sound says whose it is. A visitor (the owner's visit
## client) is sent every voice but their own, with where it came from, to play it there.
func _sound_from(s, pcm: PackedByteArray, rate: int, source: float) -> void:
	for l in agents.values():
		if not l.present or l.id == s.id and l.kind != "being":
			continue
		if l.kind == "visitor":
			var heard_level = loudness(s.x, s.y, l.x, l.y, source)
			if heard_level >= C.SOUND_LOUDNESS:
				heard_audio.get_or_add(l.id, []).append({"speaker": s.name if l.known.has(s.id) else "",
					"from": s.id, "rate": rate, "loudness": C.r4(heard_level), "bearing": C.r4(_bearing(l, s.x, s.y)),
					"pcm": pcm})
			continue
		if l.kind != "being":
			continue
		if l.id == s.id:                         # its own voice, through its own ears
			var own: Dictionary = Sensors.own_voice(l, "", source)
			heard_audio.get_or_add(l.id, []).append({"speaker": "", "rate": rate, "loudness": own["loudness"],
				"bearing": 0.0, "pcm": pcm})
			continue
		var level = loudness(s.x, s.y, l.x, l.y, source)
		if level < C.SOUND_LOUDNESS or (l.asleep and level < C.WAKE_LOUDNESS):
			continue
		var bearing = _bearing(l, s.x, s.y)
		heard_audio.get_or_add(l.id, []).append({"speaker": s.name if l.known.has(s.id) else "",
			"rate": rate, "loudness": C.r4(level), "bearing": C.r4(bearing),
			"pcm": Sensors.hear_audio(self, s, l, pcm, rate)})          # API 3: its room, its ears


## The people's voices through the voices service at ``url`` (--voices; scripts/voices.gd):
## a person's line is heard as sound as well as words from then on.
func use_voices(url: String) -> void:
	if voices != null:
		voices.queue_free()
	voices = load("res://scripts/voices.gd").new()
	voices.name = "Voices"
	add_child(voices)
	voices.setup(self, url)


# ------------------------------------------------------------------------ needs --
## Indoors the house is kept warm; the garden of a world with a date is as warm as the air
## there then (scripts/seasons.gd), the sun on it warms, rain or snow chills.
##
## A lit fire in the same room warms within 3 m.
func surroundings(x: float, y: float) -> float:
	var level = 0.0
	var s = sun()
	var p = Vector2(x, y)
	if layout.is_indoor(p):
		level = 0.42 + 0.08 * s
	elif date_string() != "":
		level = Seasons.warmth_of(outdoor_c()) + (0.05 * s if not precipitating() else -0.1)
	else:
		level = 0.18 + 0.32 * s + (0.05 * s if not raining() else -0.1)
	var zone: String = layout.zone_at(p)
	for fid in furniture:
		var f: Dictionary = furniture[fid]
		if bool(f.get("fire", false)) and bool(f.get("lit", false)) and layout.zone_at(f["center"]) == zone:
			level += 0.35 * maxf(0.0, 1.0 - p.distance_to(f["center"]) / 3.0)
	return level


## The garden's air (°C) in a world with a date, for a robot's thermal sense; NAN elsewhere.
func air_c(x: float, y: float) -> float:
	if date_string() == "" or layout.is_indoor(Vector2(x, y)):
		return NAN
	return outdoor_c()


## What the garden looks like today (builder.set_season; the visit client is sent it too).
func season_view() -> Dictionary:
	var date := date_string()
	return {"date": date, "snow_cm": snow_cm(), "snowing": snowing(), "flag": flag_up(),
		"flag_day": date != "" and not Calendar.flag_day(date).is_empty(),
		"bonfire": date != "" and Seasons.bonfire(date, clock())}


## A being's body each tick: its needs move on (in bed or not, by how warm it is where it
## is), a robot body's battery and heat too (an empty battery switches it off). Awake, it
## falls asleep when it has no rest left and faints when its health fails; asleep, it wakes
## rested by day, or in pain.
func _live(a) -> void:
	var n = a.needs
	var in_bed: bool = a.seat != null and furniture.has(a.seat) and str(furniture[a.seat]["kind"]) == "bed"
	n.update(C.TICK_SECONDS, a.asleep, a.posture, in_bed, a.speed, surroundings(a.x, a.y))
	if Sensors.live(self, a):                       # API 3: its battery is empty, it is off
		return
	if not a.asleep:
		if n.rest <= 0.0:
			if a.posture == "standing":
				a.posture = "lying"
			_fall_asleep(a, "you were too tired to stay awake and fell asleep")
		elif n.health < 0.1:
			a.posture = "fallen"
			a.seat = null
			a.seat_z = 0.0
			_fall_asleep(a, "you fainted")
	else:
		if n.rest >= 1.0 and sun() > 0.3 and n.health >= 0.1:
			_wake(a, "you woke up rested")
		elif n.pain >= 0.4:
			_wake(a, "you woke up in pain")


# ---------------------------------------------------------------------- the world --
## Lights or puts out the fire of a hearth (or another piece with a fire).
func set_fire(lit: bool, hearth: String = "hearth") -> void:
	if furniture.has(hearth):
		furniture[hearth]["lit"] = lit
		builder.set_fire(hearth, lit)


# ---------------------------------------------------------------------- the lamps --
# As the reference world's: a room's lamp switched at its switch (a click there), logged as the
# touch of whoever switched it; a room is dark when its daylight is below C.DARK_ROOM.
## Switches a room's lamp: drawn lit or dark, a click at its switch (unless ``quiet``), and
## logged as the touch of whoever switched it (``by``).
func set_light(id: String, lit: bool, by = null, quiet: bool = false) -> void:
	var light: Dictionary = lights[id]
	if bool(light["lit"]) == lit:
		return
	light["lit"] = lit
	builder.set_light(id, lit)
	if not quiet:
		_noise("click", light["switch"].x, light["switch"].y, 0.1, "")
	if by != null:
		_log(by, "touch", id, "the %s turned %s" % [light["kind"], "on" if lit else "off"])


## A room's own lamp, or {}.
func light_of(room: String) -> Dictionary:
	return layout.light_of(room)


## Whether a room is dark now: indoors, with its daylight share of the sun under
## C.DARK_ROOM.
func dark(room: String) -> bool:
	var z: Dictionary = layout.zone(room)
	return not z.is_empty() and bool(z.get("indoor", false)) and float(z.get("daylight", 0.7)) * sun() < C.DARK_ROOM


## Whether anyone awake is in a room (anyone but ``but``): a being, a visitor, a person.
func awake_in(room: String, but = null) -> bool:
	for o in agents.values():
		if o.present and not o.asleep and o != but and layout.zone_at(Vector2(o.x, o.y)) == room:
			return true
	return false


## Every dark room's lamp on, as the house is lit with people at home (the research scenarios).
func light_dark_rooms() -> Array:
	var lit := []
	for id in lights:
		if not bool(lights[id]["lit"]) and dark(str(lights[id]["room"])):
			set_light(str(id), true)
			lit.append(id)
	return lit


## Puts back the food and ingredients that were eaten or cooked, where the house keeps them;
## the ids made.
func restock() -> Array:
	var made = []
	for spec in layout.things:
		if (float(spec.get("food", 0.0)) > 0.0 or float(spec.get("ingredient", 0.0)) > 0.0) and not things.has(spec["id"]):
			var t = _make_thing(spec)
			_settle_thing(t)
			made.append(spec["id"])
	return made


## Puts a mark on a body (the mirror test): visible, or a sham one that is felt but not
## seen.
func mark(name_: String, text: String = "red spot", place: String = "forehead", visible: bool = true):
	var a = agent(name_)
	if a == null:
		return null
	var m = M.Mark.new(text, place, visible)
	a.marks.append(m)
	_sync_body(a)
	return m


## Takes every mark off a body.
func clear_marks(name_: String) -> void:
	var a = agent(name_)
	if a != null:
		a.marks.clear()
		_sync_body(a)


## Covers or uncovers a mirror.
func cover_mirror(covered: bool = true, mirror_id: String = "mirror") -> void:
	if mirrors.has(mirror_id):
		mirrors[mirror_id]["covered"] = covered
		builder.set_mirror_covered(mirror_id, covered)


## Moves a thing somewhere at once (scenarios, resets): out of any hand, then onto furniture
## (near ``at``), into a container, or onto the floor (at ``at``).
func move_thing(thing_id: String, to: String, at = null) -> void:
	if not things.has(thing_id):
		return
	var t = things[thing_id]
	if t.held_by != null and agents.has(t.held_by):
		var holder = agents[t.held_by]
		if holder.holding == thing_id:
			holder.holding = null
		if holder.left == thing_id:
			holder.left = null
		t.held_by = null
		skills.settle_hands(holder)
	t.held_by = null
	if furniture.has(to):
		var f: Dictionary = furniture[to]
		put_on(t, f, at if at != null else f["center"])
	elif things.has(to):
		put_in(t, things[to])
	else:
		var p: Vector2 = at if at != null else Vector2(t.x, t.y)
		_place_on_floor(t, p.x, p.y)
	_update_thing_visual(t)


## Puts a body somewhere at once (scenarios): standing, at the nearest free spot to the
## point, facing ``heading`` when given; any skill is dropped.
func place_agent(name_: String, x: float, y: float, heading = null) -> void:
	var a = agent(name_)
	if a == null:
		return
	a.seat = null
	a.seat_z = 0.0
	a.posture = "standing"
	a.skill = null
	a.queued = null
	var p = free_spot(x, y, a.id, a.radius)
	a.x = p.x
	a.y = p.y
	if heading != null:
		a.heading = C.wrap(float(heading))
	_sync_body(a, true)


## Puts a body in a bed at once, asleep or awake (a person whose day finds them in bed).
func lay_in_bed(name_: String, asleep: bool = true, bed: String = "bed") -> void:
	var a = agent(name_)
	if a == null or not furniture.has(bed):
		return
	a.skill = null
	a.queued = null
	_seat_on(a, furniture[bed], furniture[bed]["bed"], "lying")
	a.asleep = asleep
	_sync_body(a, true)


## A person's answer to a question (the admin "ask": measures and scenarios), from their own
## beliefs; "" when there is no such person. Not a conversation, and not paced.
func ask(person_name: String, question: String, asker_name: String = "") -> String:
	var a = agent(person_name)
	if a == null or a.controller == null:
		return ""
	return mind.answer(a.controller, agent(asker_name) if asker_name != "" else null, question)


# ------------------------------------------------------------------------ space --
## Whether a body of ``radius`` could stand at a point without being inside something solid
## (walls, glass, other bodies; ``mask`` may say otherwise); ``ignore`` is the body's own
## id.
func body_fits(x: float, y: float, radius: float, ignore: String,
		mask: int = C.L_WORLD | C.L_GLASS | C.L_BODIES) -> bool:
	var space = get_world_3d().direct_space_state
	var shape = CapsuleShape3D.new()
	shape.radius = radius
	shape.height = maxf(1.5, radius * 2.0 + 0.01)
	var q = PhysicsShapeQueryParameters3D.new()
	q.shape = shape
	q.transform = Transform3D(Basis.IDENTITY, C.p2g(x, y, 0.05 + shape.height * 0.5))
	q.collision_mask = mask
	var exclude: Array[RID] = []
	if ignore != "" and agents.has(ignore) and agents[ignore].body != null:
		exclude.append(agents[ignore].body.get_rid())
	q.exclude = exclude
	return space.intersect_shape(q, 1).is_empty()


## The nearest point to (x, y) where a body fits, searched on rings 0.15 m apart (up to 4.35
## m) in twelve directions; the point itself when nothing fits.
func free_spot(x: float, y: float, ignore: String = "", radius: float = C.BODY_RADIUS) -> Vector2:
	if body_fits(x, y, radius, ignore):
		return Vector2(x, y)
	for ring in range(1, 30):
		var r = 0.15 * ring
		for k in 12:
			var ang = k * PI / 6.0
			var px = x + r * cos(ang)
			var py = y + r * sin(ang)
			if body_fits(px, py, radius, ignore):
				return Vector2(px, py)
	return Vector2(x, y)


## A 3D line of sight against walls, doors and furniture (``through``: furniture or
## things the line may end in, such as the table a thing was believed to be on).
func line_clear(p0: Vector3, p1: Vector3, through: Array, observer_id: String) -> bool:
	var excl: Array[RID] = []
	if agents.has(observer_id):
		excl.append_array(_rids_of("agent", observer_id))
	for id in through:
		excl.append_array(_rids_of("furniture", str(id)))
	_ray.from = C.p2g(p0.x, p0.y, p0.z)
	_ray.to = C.p2g(p1.x, p1.y, p1.z)
	_ray.collision_mask = C.L_WORLD
	_ray.exclude = excl
	return get_world_3d().direct_space_state.intersect_ray(_ray).is_empty()


## Whether a body could walk straight from one point to the other (doors allowed).
##
## Walls, windows and furniture block it; doors do not (they are opened on the way).
func path_clear(x0: float, y0: float, x1: float, y1: float, radius: float, ignore: String) -> bool:
	for hit in segment_hits(Vector2(x0, y0), Vector2(x1, y1), 1.0, C.L_PARTITIONS):
		if hit["kind"] != "door":
			return false
	var space = get_world_3d().direct_space_state
	var shape = CapsuleShape3D.new()
	shape.radius = radius
	shape.height = 1.4
	var q = PhysicsShapeQueryParameters3D.new()
	q.shape = shape
	q.collision_mask = C.L_WORLD | C.L_GLASS
	var steps = maxi(1, int(Vector2(x1 - x0, y1 - y0).length() / 0.2))
	for i in range(1, steps):
		var t = float(i) / steps
		q.transform = Transform3D(Basis.IDENTITY, C.p2g(lerpf(x0, x1, t), lerpf(y0, y1, t), 0.08 + 0.7))
		for r in space.intersect_shape(q, 4):
			var col = r["collider"]
			if col != null and str(col.get_meta("kind", "")) != "door":
				return false
	return true


# --------------------------------------------------------------------- the senses --
## How much light falls at a point (0 dark .. 1 and over): daylight (indoors its room's
## share of the sun; outdoors a little even at night), lit lamps and the rooms' lamps within
## C.LIGHT_REACH, and a lit fire in the room within 5 m. Sight needs at least C.MIN_LIGHT.
func light_at(x: float, y: float, _z: float = 1.0) -> float:
	var p = Vector2(x, y)
	var zone_name: String = layout.zone_at(p)
	var z: Dictionary = layout.zone(zone_name)
	var s = sun()
	var level = 0.0
	if z.is_empty() or not bool(z.get("indoor", false)):
		level = 0.06 + 0.94 * s
	else:
		level = float(z.get("daylight", 0.7)) * s
	for t in things.values():
		if t.light > 0.0 and t.lit:
			var tp = thing_position(t)
			var d = Vector2(tp.x, tp.y).distance_to(p)
			if layout.zone_at(Vector2(tp.x, tp.y)) == zone_name or d < 1.5:
				level += t.light * maxf(0.0, 1.0 - d / C.LIGHT_REACH)
	for id in lights:                     # a room's lamp lights its own room
		var light: Dictionary = lights[id]
		if bool(light["lit"]) and str(light["room"]) == zone_name:
			level += float(light["light"]) * maxf(0.0, 1.0 - (light["at"] as Vector2).distance_to(p) / C.LIGHT_REACH)
	for fid in furniture:
		var f: Dictionary = furniture[fid]
		if bool(f.get("fire", false)) and bool(f.get("lit", false)) and layout.zone_at(f["center"]) == zone_name:
			level += 0.6 * maxf(0.0, 1.0 - p.distance_to(f["center"]) / 5.0)
	return level


## The point a gesture or a look aims at: a thing's middle, near furniture's top, a body's
## chest, or a door's, window's or mirror's middle at 1 m; null for anything else.
func _target_point(_observer, id: String):
	if things.has(id):
		var p = thing_position(things[id])
		return Vector3(p.x, p.y, p.z + things[id].size * 0.5)
	if furniture.has(id):
		return Vector3(furniture[id]["center"].x, furniture[id]["center"].y, float(furniture[id]["top"]) * 0.9)
	if agents.has(id):
		return Vector3(agents[id].x, agents[id].y, agents[id].eye_z() - 0.3)
	for group in [doors, windows, mirrors]:
		if group.has(id):
			var m: Vector2 = (group[id]["a"] + group[id]["b"]) * 0.5
			return Vector3(m.x, m.y, 1.0)
	return null


## The physics bodies to leave out of a sight ray when it is aimed at (or from) a thing: a
## piece of furniture's, a door's, a body's own.
func _rids_of(kind: String, id: String) -> Array[RID]:
	var out: Array[RID] = []
	match kind:
		"furniture":
			var n = builder.root.get_node_or_null("furniture_" + id)
			if n != null:
				out.append(n.get_rid())
		"door":
			if builder.doors.has(id):
				out.append(builder.doors[id]["body"].get_rid())
		"window":
			pass
		"agent":
			if agents.has(id) and agents[id].body != null:
				out.append(agents[id].body.get_rid())
	return out


## Everything there is to see, each with the points a line of sight is tried to, its size,
## colour and state, and what may stand in front of it: things not shut away, furniture,
## doors, windows, mirrors, the rooms' lamps (and their switches), and the bodies present.
func _targets() -> Array:
	var targets = []
	for t in things.values():
		if shut_away(t):
			continue
		var p = thing_position(t)
		var state = {}
		var within: bool = t.held_by == null and opens(str(t.on))      # in the open fridge
		if t.held_by != null:
			state["held_by"] = t.held_by
		elif things.has(str(t.on)) or within:
			state["in"] = t.on
		elif t.on != null:
			state["on"] = t.on
		if t.lid:
			state["open"] = t.open
		if t.light > 0.0:
			state["lit"] = t.lit
		if t.kind == "cup":
			state["full"] = t.full
		if activities != null:
			state.merge(activities.thing_state(t), true)
		state.merge(pastimes.thing_state(t), true)
		targets.append({"id": t.id, "kind": t.kind, "obj": t, "points": [Vector3(p.x, p.y, p.z + t.size * 0.5)],
			"size": t.size, "color": t.color, "state": state,
			"rids": _rids_of("furniture", str(t.on)) if within else [] as Array[RID], "glow": t.light > 0.0 and t.lit,
			"agent": null, "flat": false})
	for fid in layout.furniture_order:
		var f: Dictionary = furniture[fid]
		var st = {"lit": bool(f.get("lit", false))} if bool(f.get("fire", false)) else {}
		if bool(f.get("opens", false)):
			st["open"] = bool(f.get("open", false))
		var glow: bool = bool(f.get("fire", false)) and bool(f.get("lit", false))
		if activities != null:
			st.merge(activities.furniture_state(fid), true)
			glow = glow or activities.glows(fid)
		st.merge(pastimes.furniture_state(f), true)
		targets.append({"id": fid, "kind": f["kind"], "obj": f,
			"points": [Vector3(f["center"].x, f["center"].y, float(f["top"]) * 0.9), Vector3(f["center"].x, f["center"].y, float(f["top"]) * 0.5)],
			"size": float(f["size"]), "color": C.color_of(f.get("color", [0.5, 0.5, 0.5])), "state": st,
			"rids": _rids_of("furniture", fid), "glow": glow, "agent": null, "flat": false})
	for did in doors:
		var d: Dictionary = doors[did]
		var m: Vector2 = (d["a"] + d["b"]) * 0.5
		targets.append({"id": did, "kind": "door", "obj": d, "points": [Vector3(m.x, m.y, 1.0)], "size": 2.1,
			"color": d["color"], "state": {"open": bool(d["open"])}, "rids": _rids_of("door", did), "glow": false,
			"agent": null, "flat": true})
	for wid in windows:
		var w: Dictionary = windows[wid]
		var m2: Vector2 = (w["a"] + w["b"]) * 0.5
		targets.append({"id": wid, "kind": "window", "obj": w, "points": [Vector3(m2.x, m2.y, 1.5)], "size": 2.0,
			"color": Color(0.7, 0.85, 0.95), "state": {}, "rids": [] as Array[RID], "glow": false, "agent": null, "flat": true})
	for mid in mirrors:
		var mr: Dictionary = mirrors[mid]
		var glass := _mirror_plane(mr)
		var m3: Vector2 = (glass[0] + glass[1]) * 0.5
		targets.append({"id": mid, "kind": "mirror", "obj": mr, "points": [Vector3(m3.x, m3.y, 0.5 * (mr["z0"] + mr["z1"]))],
			"size": float(mr["z1"]) - float(mr["z0"]), "color": Color(0.8, 0.85, 0.9), "state": {"covered": bool(mr["covered"])},
			"rids": [] as Array[RID], "glow": false, "agent": null, "flat": true})
	for id in lights:                     # a room's lamp, and its switch by the way in
		var light: Dictionary = lights[id]
		targets.append({"id": id, "kind": light["kind"], "obj": light,
			"points": [Vector3(light["at"].x, light["at"].y, float(light["z"])),
				Vector3(light["switch"].x, light["switch"].y, C.SWITCH_HEIGHT)],
			"size": 0.4, "color": light["color"], "state": {"lit": bool(light["lit"])}, "rids": [] as Array[RID],
			"glow": bool(light["lit"]), "agent": null, "flat": false})
	for o in agents.values():
		if not o.present:
			continue
		targets.append({"id": o.id, "kind": "person", "obj": o, "points": o.points(), "size": o.height, "color": o.color,
			"state": null, "rids": _rids_of("agent", o.id), "glow": false, "agent": o, "flat": false})
	return targets


## What is seen of another body: its posture, which way it faces relative to the observer,
## how fast it moves, what it holds, its gesture and what at, whether it speaks or sleeps,
## and the being's look (only a being's, or its look-alike's, is shown).
func _person_state(other, facing: float) -> Dictionary:
	var state = {"posture": other.posture, "facing": C.r4(facing), "moving": C.r4(other.speed)}
	if other.holding != null:
		state["holding"] = things[other.holding].kind if things.has(other.holding) else other.holding
	if other.gesture != "":
		state["gesture"] = other.gesture
		if other.gesture_target != null:
			state["gesture_at"] = other.gesture_target
	if other.speaking_until >= tick:
		state["speaking"] = true
	if other.asleep:
		state["asleep"] = true
	var look: Dictionary = Being.shown(other)   # the being's look (scripts/being.gd), or a copy of it
	if not look.is_empty():
		state["look"] = Being.words(look)
	return state


## The marks visible on another body within MARK_SIGHT: those on the side facing the
## observer.
func _marks_seen(other, facing: float, distance: float) -> Array:
	if distance > C.MARK_SIGHT:
		return []
	var front = absf(facing) < PI / 2.0
	var out = []
	for m in other.marks:
		if m.visible and m.front() == front:
			out.append(m.describe())
	return out


## The id a reflection is seen under when reflections are not revealed: a stable name made
## from the seed, the mirror and the thing, so a being must learn which of the reflections
## is itself.
func alias(mirror_id: String, thing_id: String) -> String:
	return "x" + ("%d:%s:%s" % [seed_value, mirror_id, thing_id]).sha1_text().left(8)


## The glass: [a, b, front] in plan, a little in front of the wall line.
func _mirror_plane(mr: Dictionary) -> Array:
	var off: float = layout.wall_thickness * 0.5 + 0.012
	var front: Vector2 = mr["front"]
	return [mr["a"] + front * off, mr["b"] + front * off, front]


const HEAD_RADIUS := 0.11        # a head, for its face's box in a view (world/world.py face_box)


## Where other's face is in the square view from eye, looking along yaw with gaze pitch:
## [left, top, right, bottom] as fractions of the view's side (API 3, Seen.face). This world's
## camera turns with the gaze (a pinhole), so the head's centre is projected through it, at its
## head (eye_point: on the pillow when it lies); [] when there is no face to see: turned away,
## lying or fallen with the eye not above its face (a face turned up is seen from above), or not
## in front of the eye.
static func face_box(other, facing: float, eye: Vector3, yaw: float, pitch: float, fov: float) -> Array:
	var head: Vector3 = other.eye_point()
	if other.posture == "lying" or other.posture == "fallen":
		if eye.z < head.z + 0.3:
			return []
	elif absf(facing) >= PI / 2.0:
		return []
	var d := Vector3(head.x - eye.x, head.y - eye.y, head.z + 0.02 - eye.z)
	var forward := Vector3(cos(yaw) * cos(pitch), sin(yaw) * cos(pitch), sin(pitch))
	var left := Vector3(-sin(yaw), cos(yaw), 0.0)
	var up := forward.cross(left)
	var depth := d.dot(forward)
	if depth < 0.1:
		return []
	var focal := 0.5 / tan(fov / 2.0)
	var col := 0.5 - focal * d.dot(left) / depth
	var row := 0.5 - focal * d.dot(up) / depth
	var radius := HEAD_RADIUS * focal / depth
	var box := [col - radius, row - radius, col + radius, row + radius]
	if box[2] <= 0.0 or box[0] >= 1.0 or box[3] <= 0.0 or box[1] >= 1.0:
		return []
	return [C.r4(box[0]), C.r4(box[1]), C.r4(box[2]), C.r4(box[3])]


## What a body sees now: every target in its field of view (``fov`` across, ``vfov`` up and
## down) within MAX_SIGHT, lit enough, and with a clear line of sight to one of its points;
## with ``with_mirrors``, also what an uncovered mirror in view shows it (reflections, under
## their alias unless revealed). Each seen entry says what it is, where (bearing, elevation,
## distance), its colour, size and state, a label or title near enough to read, a person's
## state and marks, and with ``faces``, where a face is in the view. Asleep or away:
## nothing.
##
## faces (a being given a view): where each person's face is in that view, when it can be seen.
func perceive(observer, fov: float = C.FIELD_OF_VIEW, vfov: float = -1.0, with_mirrors: bool = true,
		faces: bool = false) -> Array:
	if observer.asleep or not observer.present:
		return []
	if vfov < 0.0:
		vfov = fov
	var eye_at: Vector3 = observer.eye_point()          # at its head, lying too
	var ex: float = eye_at.x
	var ey: float = eye_at.y
	var ez: float = eye_at.z
	var yaw: float = observer.eye_yaw()
	var pitch: float = observer.gaze_pitch
	var half_h = fov * 0.5
	var half_v = vfov * 0.5
	var space = get_world_3d().direct_space_state
	var own_rids = _rids_of("agent", observer.id)
	var targets = _targets()
	var candidates = []   # [target, geometry Vector3(bearing, elevation, distance), rays, mirror]

	var in_view = func(px: float, py: float, pz: float):
		var dx = px - ex
		var dy = py - ey
		var dz = pz - ez
		var horizontal = sqrt(dx * dx + dy * dy)
		var distance = sqrt(horizontal * horizontal + dz * dz)
		if distance > C.MAX_SIGHT or distance < 1e-6:
			return null
		var bearing = C.wrap(atan2(dy, dx) - yaw)
		var elevation = atan2(dz, horizontal) - pitch
		if absf(bearing) > half_h or absf(elevation) > half_v:
			return null
		return Vector3(bearing, elevation, distance)

	for target in targets:
		if target["agent"] == observer:
			continue
		for point in target["points"]:
			var px: float = point.x
			var py: float = point.y
			var pz: float = point.z
			if target["flat"]:
				var d = Vector2(ex - px, ey - py).length()
				if d < 1e-6:
					d = 1.0
				px += 0.05 * (ex - px) / d
				py += 0.05 * (ey - py) / d
			var geometry = in_view.call(px, py, pz)
			if geometry == null:
				continue
			candidates.append([target, geometry, [[Vector3(ex, ey, ez), Vector3(px, py, pz), target["rids"]]], null])
			if target["points"].size() == 1:
				break
	if with_mirrors:
		for mid in mirrors:
			var mr: Dictionary = mirrors[mid]
			if bool(mr["covered"]):
				continue
			var plane = _mirror_plane(mr)
			var ma: Vector2 = plane[0]
			var mb: Vector2 = plane[1]
			var n: Vector2 = plane[2]
			var eye_side = (ex - ma.x) * n.x + (ey - ma.y) * n.y
			if eye_side <= 0.02:
				continue
			var length2 = ma.distance_squared_to(mb)
			for target in targets:
				if target["obj"] is Dictionary and target["obj"].get("id", "") == mid:
					continue
				for point in target["points"]:
					var px: float = point.x
					var py: float = point.y
					var pz: float = point.z
					var side_t = (px - ma.x) * n.x + (py - ma.y) * n.y
					if side_t <= 0.01:
						continue
					var vx = px - 2.0 * side_t * n.x
					var vy = py - 2.0 * side_t * n.y
					var s = eye_side / (eye_side + side_t)
					var hx = ex + s * (vx - ex)
					var hy = ey + s * (vy - ey)
					var hz = ez + s * (pz - ez)
					var u = ((hx - ma.x) * (mb.x - ma.x) + (hy - ma.y) * (mb.y - ma.y)) / length2
					if u < 0.0 or u > 1.0 or hz < float(mr["z0"]) or hz > float(mr["z1"]):
						continue
					var geometry = in_view.call(vx, vy, pz)
					if geometry == null:
						continue
					var h2 = Vector3(hx + 0.01 * n.x, hy + 0.01 * n.y, hz)
					var rays = [[Vector3(ex, ey, ez), h2, [] as Array[RID]], [h2, Vector3(px, py, pz), target["rids"]]]
					candidates.append([target, geometry, rays, mr])
					if target["points"].size() == 1:
						break
	var seen = {}
	for c in candidates:
		var target: Dictionary = c[0]
		var geometry: Vector3 = c[1]
		var mirror = c[3]
		var reflection = mirror != null
		var key = "%s|%s" % [target["id"], reflection]
		if seen.has(key):
			continue
		var blocked = false
		for ray in c[2]:
			var excl: Array[RID] = []
			excl.append_array(own_rids)
			excl.append_array(ray[2])
			_ray.from = C.p2g(ray[0].x, ray[0].y, ray[0].z)
			_ray.to = C.p2g(ray[1].x, ray[1].y, ray[1].z)
			_ray.collision_mask = C.L_WORLD
			_ray.exclude = excl
			if not space.intersect_ray(_ray).is_empty():
				blocked = true
				break
		if blocked:
			continue
		var endp: Vector3 = c[2][c[2].size() - 1][1]
		if not target["glow"] and light_at(endp.x, endp.y, endp.z) < C.MIN_LIGHT:
			continue
		var seen_id: String = target["id"]
		var name_ = ""
		var marks = []
		var face = []
		var state
		var other = target["agent"]
		var distance: float = geometry.z
		if other != null:
			var facing = 0.0
			if reflection:
				var plane2 = _mirror_plane(mirror)
				var ma2: Vector2 = plane2[0]
				var n2: Vector2 = plane2[2]
				var side_t2: float = (other.x - ma2.x) * n2.x + (other.y - ma2.y) * n2.y
				var vx2: float = other.x - 2.0 * side_t2 * n2.x
				var vy2: float = other.y - 2.0 * side_t2 * n2.y
				var fwd = Vector2(cos(other.heading), sin(other.heading))
				var rf = fwd - 2.0 * fwd.dot(n2) * n2
				facing = C.wrap(rf.angle() - atan2(ey - vy2, ex - vx2))
			else:
				facing = C.wrap(other.heading - atan2(ey - other.y, ex - other.x))
			state = _person_state(other, facing)
			marks = _marks_seen(other, facing, distance)
			if observer.known.has(other.id) and (reveal_reflections or not reflection):
				name_ = other.name
			if faces and not reflection and absf(endp.z - other.eye_z()) < 1e-4:   # its head in sight
				face = face_box(other, facing, Vector3(ex, ey, ez), yaw, pitch, fov)
		else:
			state = target["state"].duplicate()
			var obj = target["obj"]
			if obj is Object:
				if (target["kind"] == "box" or obj.label != "") and distance <= C.LABEL_SIGHT and obj.label != "":
					state["label"] = obj.label
				if obj.title != "" and distance <= C.TITLE_SIGHT:
					state["title"] = obj.title
		if reflection and not reveal_reflections:
			seen_id = alias(mirror["id"], target["id"])
			for kn in ["held_by", "in", "on", "gesture_at"]:
				if state.has(kn) and state[kn] is String:
					state[kn] = alias(mirror["id"], state[kn])
		var col: Color = target["color"]
		seen[key] = {"id": seen_id, "kind": target["kind"], "name": name_, "bearing": C.r4(geometry.x),
			"elevation": C.r4(geometry.y), "distance": C.r4(distance), "size": C.r4(float(target["size"])),
			"color": [C.r4(col.r), C.r4(col.g), C.r4(col.b)], "state": state,
			"reflection": reflection and reveal_reflections, "marks": marks}
		if not face.is_empty():
			seen[key]["face"] = face
	var out: Array = seen.values()
	out.sort_custom(func(p, q): return p["distance"] < q["distance"] or (p["distance"] == q["distance"] and p["id"] < q["id"]))
	return out


## The contract's Observation as a plain dict (without the view bytes).
##
## Taken once per observation: what it heard, sounded, felt and was told since the last one
## is emptied (it was kept until now, ``_keep_newest``). It says what it sees (through its
## camera's field of view with real sensors), hears and feels, its body (position, posture,
## needs, what it holds and touches, and in a body file its hands, load and skill), the
## time, and what it perceives of the activities (with the film frames to send beside it);
## for the research record only, the call it is on ("call": video_call.gd note).
func observe(name_: String) -> Dictionary:
	var a = agent(name_)
	if a == null:
		return {}
	var sensed = Sensors.real(a)                    # API 3: its camera's field of view
	var faces: bool = a.view_size > 0               # where faces are in its view, if it has one
	var seen = (perceive(a, C.FIELD_OF_VIEW, -1.0, true, faces) if sensed == null else
		perceive(a, Sensors.square_fov(sensed.spec["camera"]), -1.0, true, faces)) if a.present else []
	var n = a.needs
	var touching = []
	if a.holding != null:
		touching.append(a.holding)
		if a.left != null and a.left != a.holding:
			touching.append(a.left)
	if a.seat != null:
		touching.append(a.seat)
	for c in a.contacts:
		if not touching.has(c):
			touching.append(c)
	var body = {
		"position": [C.r4(a.x), C.r4(a.y), C.r4(a.base_z())], "heading": C.r4(C.wrap(a.heading)),
		"gaze": [C.r4(a.gaze_yaw), C.r4(a.gaze_pitch)], "posture": a.posture, "speed": C.r4(a.speed),
		"holding": a.holding, "touching": touching,
		"energy": C.r4(n.energy if n != null else 1.0), "rest": C.r4(n.rest if n != null else 1.0),
		"health": C.r4(n.health if n != null else 1.0), "warmth": C.r4(n.warmth if n != null else 0.5),
		"pain": C.r4(n.pain if n != null else 0.0), "asleep": a.asleep, "marks": a.felt.duplicate(),
	}
	if not a.spec.is_empty():                       # API 3: hands, load, the skill under way
		body["hands"] = [a.holding, a.left] if int(a.spec["hands"]) > 1 else [a.holding]
		body["carrying"] = C.r4(skills.carrying(a)) if a.holding != null else 0.0
		var sk = a.skill
		body["skill"] = str(sk["verb"]) if sk != null else ""
		body["skill_target"] = sk["target"] if sk != null else null
		body["progress"] = C.r4(skills.progress(sk)) if sk != null else 0.0
		body["busy"] = sk != null
		body["queued"] = str(a.queued[0]) if a.queued != null else ""
	if a.senses != null:                            # API 3: contacts, battery, temperatures
		body.merge(Sensors.body_fields(a), true)
		var felt_contacts: Array = Sensors.contacts(self, a)
		body["contacts"] = felt_contacts
		for c in felt_contacts:
			if str(c["other"]) != "" and str(c["other"]) != "floor" and not touching.has(c["other"]):
				touching.append(c["other"])
	var sounds: Array = a.sounds.values()
	sounds.append_array(Sensors.own_sounds(a))
	var obs = {"agent": a.name, "tick": tick, "clock": C.r4(clock()), "day": day(), "seen": seen,
		"heard": a.heard, "sounds": sounds, "body": body, "events": a.events, "view_size": 0,
		"media": [], "_frames": []}
	if sensed != null:
		obs["camera"] = Sensors.optics(sensed.spec)
	if activities != null:
		var taken: Array = activities.media(a, seen)
		obs["media"] = taken[0]
		obs["_frames"] = taken[1]          # film frames, sent as bytes beside the JSON (net_server)
		var on_call: Dictionary = activities.calls.note(a)
		if not on_call.is_empty():
			obs["call"] = on_call              # for the research record only: never perceived
	a.heard = []
	a.sounds = {}
	a.events = []
	a.felt = []
	return obs


## Eyes shut: light through the eyelids, a dim warm red.
##
## A whole view of it (size x size RGB8), as bright as the light where it lies.
func dark_view(a) -> PackedByteArray:
	var l = clampf(light_at(a.x, a.y), 0.0, 1.0)
	var px = PackedByteArray([int(60 * l), int(18 * l), int(12 * l)])
	# One row, then the rows: a pixel at a time was 200,704 steps of the script at 448 px.
	var row = PackedByteArray()
	row.resize(a.view_size * 3)
	for i in a.view_size:
		row[i * 3] = px[0]
		row[i * 3 + 1] = px[1]
		row[i * 3 + 2] = px[2]
	var out = PackedByteArray()
	for r in a.view_size:
		out.append_array(row)
	return out


## Aim this being's eyes and ask for one frame; read it after the next frame is drawn.
func prepare_view(a) -> bool:
	if a.eyes == null or a.view_size <= 0 or a.asleep:
		return false
	var body = a.body
	if a.posture == "lying" or a.posture == "fallen":
		# Lying, its eyes are at its head, looking from there back along its body (eye_point,
		# eye_yaw), as perceive has them.
		var at: Vector3 = a.eye_point()
		a.eyes.aim(Transform3D(Basis.from_euler(Vector3(a.gaze_pitch, C.heading_to_yaw(a.eye_yaw()), 0.0)),
			C.p2g(at.x, at.y, at.z)))
	else:
		a.eyes.aim(body.eye_transform(a.gaze_yaw, a.gaze_pitch, a.eye_z() - a.base_z()))
	a.eyes.sense(tick, a.heading + a.gaze_yaw, a.gaze_pitch)     # API 3: motion blur
	a.eyes.request()
	return true


# ------------------------------------------------------------------- what is seen --
## Each frame: what a body holds follows its hand (in the visit client and the smooth
## server, the figure's own hand), and a loose thing that physics moves has its position
## read back into its state.
func _hold_things() -> void:
	for t in things.values():
		if t.held_by != null and agents.has(t.held_by) and t.node != null:
			var a = agents[t.held_by]
			var second = a.left == t.id and a.holding != t.id
			var hp = a.hand(1 if second else 0)
			if smooth and a.body != null and not second:
				t.node.global_transform = Transform3D(Basis(Vector3.UP, a.body.rotation.y), a.body.hand_position() - Vector3(0, 0.03, 0))
			else:
				t.node.global_transform = Transform3D(Basis(Vector3.UP, C.heading_to_yaw(a.heading)), C.p2g(hp.x, hp.y, hp.z - 0.03))
		elif t.node != null and t.held_by == null and not things.has(str(t.on)):
			var body: RigidBody3D = t.node
			if not body.freeze:
				var off: float = body.get_meta("offset", 0.0)
				var shape: Node3D = body.get_node("shape")
				var p: Vector3 = shape.global_position - Vector3(0, off, 0)
				t.x = p.x
				t.y = -p.z
				t.z = maxf(p.y, 0.0)


## Brings a thing's body and visual in line with its state: held (out of the physics, shown
## in the hand), inside the fridge or a container (held still there, a little apart from the
## others in it), and its lamp, shade, lid and water as they are.
func _update_thing_visual(t) -> void:
	var body: RigidBody3D = t.node
	if body == null:
		return
	if t.held_by != null:
		body.freeze = true
		body.collision_layer = 0
		body.collision_mask = 0
		body.visible = true
	elif opens(str(t.on)):
		_hold_inside(t)
	elif things.has(str(t.on)):
		_put_in_node(t, things[str(t.on)])
		var p = thing_position(t)
		var k = hash(t.id) % 5
		body.global_transform = Transform3D(Basis.IDENTITY, C.p2g(p.x + 0.02 * (k - 2), p.y, p.z))
	var visual: Node3D = body.get_node_or_null("visual")
	if visual == null:
		return
	var light = visual.get_node_or_null("light")
	if light != null:
		light.visible = t.lit
	var shade = visual.get_node_or_null("shade")
	if shade != null and shade.material_override is StandardMaterial3D:
		shade.material_override.emission_energy_multiplier = 2.5 if t.lit else 0.0
	var lid = visual.get_node_or_null("lid")
	if lid != null:
		lid.rotation.x = -1.9 if t.open else 0.0
	var water = visual.get_node_or_null("water")
	if water != null:
		water.visible = t.full


# ---------------------------------------------------------------------- god view --
## Everything, for the owner's client, the admin and tests; never sent to a being.
##
## The clock, the sun and the season, every body (with its needs, robot body, what it does
## and its look), every thing (where, which way turned, held or hidden), doors, mirrors,
## fires, lamps, the fridge's door, the last 30 lines said, the house's key, and the
## activities.
func snapshot() -> Dictionary:
	var list = []
	for a in agents.values():
		var marks = []
		for m in a.marks:
			marks.append({"text": m.text, "place": m.place, "visible": m.visible})
		var entry = {"id": a.id, "name": a.name, "kind": a.kind, "present": a.present, "x": C.r4(a.x), "y": C.r4(a.y),
			"z": C.r4(a.base_z()), "heading": C.r4(a.heading), "gaze": [C.r4(a.gaze_yaw), C.r4(a.gaze_pitch)],
			"posture": a.posture, "asleep": a.asleep, "speed": C.r4(a.speed), "height": a.height,
			"color": [a.color.r, a.color.g, a.color.b], "holding": a.holding, "zone": layout.zone_at(Vector2(a.x, a.y)),
			"marks": marks, "gesture": a.gesture, "gesture_at": a.gesture_target, "speaking": a.speaking_until >= tick,
			"touch_place": a.touch_place, "reach": [a.reach_point.x, a.reach_point.y, a.reach_point.z]
				if a.reach_point != null and a.reach_until >= tick else null}
		if a.needs != null:
			entry["needs"] = {"energy": C.r4(a.needs.energy), "rest": C.r4(a.needs.rest), "health": C.r4(a.needs.health),
				"warmth": C.r4(a.needs.warmth), "pain": C.r4(a.needs.pain)}
		if a.senses != null and a.senses.robot != null:
			entry["robot"] = Sensors.body_fields(a)                 # API 3: battery, heat
		if a.controller != null:
			entry["doing"] = a.controller.doing
		var look: Dictionary = Being.shown(a)       # the being's look (scripts/being.gd)
		if not look.is_empty():
			entry["look"] = look.duplicate(true)
		if not a.spec.is_empty():                   # API 3: its body, for the owner's view
			entry["body"] = str(a.spec.get("name", ""))
			entry["shape"] = Skills.shape_of(a.spec)
			entry["skill"] = str(a.skill["verb"]) if a.skill != null else ""
			entry["left"] = a.left
		list.append(entry)
	var thing_list = []
	for t in things.values():
		var p = thing_position(t)
		var hidden: bool = shut_away(t)                 # in a shut box or a shut fridge
		var rot = [0.0, 0.0, 0.0, 1.0]
		if t.node != null and t.held_by == null and not things.has(str(t.on)):
			var q: Quaternion = (t.node as Node3D).global_transform.basis.get_rotation_quaternion()
			rot = [C.r4(q.x), C.r4(q.y), C.r4(q.z), C.r4(q.w)]
		thing_list.append({"id": t.id, "kind": t.kind, "title": t.title, "size": t.size, "color": [t.color.r, t.color.g, t.color.b],
			"x": C.r4(p.x), "y": C.r4(p.y), "z": C.r4(p.z), "q": rot,
			"on": t.on, "held_by": t.held_by, "open": t.open, "lit": t.lit, "full": t.full, "hidden": hidden})
	var door_list = {}
	for d in doors:
		door_list[d] = {"open": bool(doors[d]["open"]), "locked": bool(doors[d]["locked"])}
	var mirror_list = {}
	for m in mirrors:
		mirror_list[m] = {"covered": bool(mirrors[m]["covered"])}
	var fires = {}
	var opened = {}
	var lamps = {}
	for id in lights:
		lamps[id] = bool(lights[id]["lit"])
	for fid in furniture:
		if bool(furniture[fid].get("fire", false)):
			fires[fid] = bool(furniture[fid].get("lit", false))
		if bool(furniture[fid].get("opens", false)):
			opened[fid] = bool(furniture[fid].get("open", false))
	var speech = []
	for s in transcript.slice(maxi(0, transcript.size() - 30)):
		speech.append({"tick": s[0], "speaker": s[1], "text": s[2]})
	var year := season_state()
	year["sky"] = {"solar": solar(), "date": sun_date(), "latitude": here["latitude"], "longitude": here["longitude"],
		"precipitating": precipitating(), "flag_day": bool(season_view()["flag_day"])}
	return {"tick": tick, "clock": C.r4(clock()), "day": day(), "day_of_year": day_of_year(), "sun": C.r4(sun()),
		"raining": raining()}.merged(year).merged({"agents": list, "things": thing_list, "doors": door_list, "mirrors": mirror_list,
		"fires": fires, "lights": lamps, "opened": opened, "speech": speech, "lockstep": lockstep, "house": House.key(self),
		"activities": activities.snapshot() if activities != null else null, "pastimes": pastimes.snapshot()})
