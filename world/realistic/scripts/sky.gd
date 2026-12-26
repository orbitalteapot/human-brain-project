# Day and night: the sun and moon move with the world's clock, the physical sky scatters
# their light, stars come out at night, and the environment adapts (exposure, fog, GI).
# The sun is the real one where the house is (scripts/seasons.gd, model "solar": the world
# has a date), or the reference world's fixed day ("reference").
extends Node3D

const C = preload("res://scripts/consts.gd")
const V = preload("res://scripts/variation.gd")
const Seasons = preload("res://scripts/seasons.gd")

var sun: DirectionalLight3D
var moon: DirectionalLight3D
var env: Environment
var world_env: WorldEnvironment
var sky_mat: PhysicalSkyMaterial
var mirrors_env: Array = []        # environments of reflection cameras, kept in step
var model = "reference"           # reference | solar
var latitude = 59.91
var longitude = 10.75
var date := ""                    # the date the real sun is drawn on; "" : the nominal one for day_of_year
var snow_cover := 0.0             # 0..1: snow lying round the house, which lights the world from below
var forward_plus = false
var level = 1.0                   # 0 night .. 1 full day, what the logic calls the sun
var raining = false
# The day's light when the house is varied (scripts/house.gd, variation.json): where the sun
# stands and how its day runs, how hazy, how clouded, how warm, how bright indoors. It
# changes what is seen, never the logic's sun level. Empty: as drawn.
var lighting: Dictionary = {}
var night_sky: Texture2D           # the stars (or the owner's own night sky), drawn once the day has gone


## Makes the sky: the sun and moon lights, a physical sky with the night sky (the assets'
## own, or ``_stars``), and the environment for the quality asked. "low" has no glow, no
## moon shadows and no screen-space effects; with Forward+, any other quality adds SSAO and
## automatic exposure, "high" and "ultra" SDFGI and SSIL, and "ultra" screen-space
## reflections and volumetric fog. ``sun_model`` "solar" draws the real sun where the house
## is; anything else the reference day, until the world says otherwise.
func setup(assets, quality: String, sun_model: String, lat: float, lon: float) -> void:
	model = "solar" if sun_model == "solar" else "reference"   # "auto": the world says (world.gd)
	latitude = lat
	longitude = lon
	forward_plus = RenderingServer.get_current_rendering_method() == "forward_plus"
	sun = DirectionalLight3D.new()
	sun.name = "Sun"
	sun.shadow_enabled = true
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	sun.directional_shadow_max_distance = 60.0
	sun.light_angular_distance = 0.5
	add_child(sun)
	moon = DirectionalLight3D.new()
	moon.name = "Moon"
	moon.light_color = Color(0.62, 0.7, 0.95)
	moon.shadow_enabled = quality != "low"
	moon.light_energy = 0.0
	add_child(moon)
	sky_mat = PhysicalSkyMaterial.new()
	sky_mat.rayleigh_coefficient = 2.0
	sky_mat.mie_coefficient = 0.004
	sky_mat.turbidity = 4.0
	sky_mat.sun_disk_scale = 1.0
	sky_mat.ground_color = Color(0.25, 0.22, 0.18)
	sky_mat.energy_multiplier = 1.0
	var night = assets.sky_texture("night")
	night_sky = night if night != null else _stars()
	sky_mat.night_sky = night_sky
	var sky = Sky.new()
	sky.sky_material = sky_mat
	sky.process_mode = Sky.PROCESS_MODE_REALTIME if forward_plus else Sky.PROCESS_MODE_AUTOMATIC
	env = Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	# AgX (4) from Godot 4.4, which keeps bright skies and snow from turning flat white;
	# ACES (3) before it.
	env.tonemap_mode = 4 if Engine.get_version_info().get("minor", 0) >= 4 else 3
	env.tonemap_exposure = 1.0
	env.glow_enabled = quality != "low"
	env.glow_intensity = 0.4
	env.glow_bloom = 0.05
	env.fog_enabled = true
	env.fog_density = 0.0015
	env.fog_light_color = Color(0.7, 0.75, 0.82)
	env.fog_aerial_perspective = 0.6
	if forward_plus and quality != "low":
		env.ssao_enabled = true
		env.ssao_radius = 1.2
		env.ssao_intensity = 1.6
		env.ssil_enabled = quality == "ultra" or quality == "high"
		env.sdfgi_enabled = quality == "ultra" or quality == "high"
		env.sdfgi_use_occlusion = true
		env.sdfgi_cascades = 4
		env.sdfgi_min_cell_size = 0.1
		env.sdfgi_energy = 1.0
		env.ssr_enabled = quality == "ultra"
		env.volumetric_fog_enabled = quality == "ultra"
		env.volumetric_fog_density = 0.008
		env.volumetric_fog_gi_inject = 0.5
	world_env = WorldEnvironment.new()
	world_env.environment = env
	if forward_plus and quality != "low":
		var attrs = CameraAttributesPractical.new()
		attrs.auto_exposure_enabled = true
		attrs.auto_exposure_min_sensitivity = 40.0
		attrs.auto_exposure_max_sensitivity = 1600.0
		attrs.auto_exposure_speed = 0.6
		world_env.camera_attributes = attrs
	add_child(world_env)


## A night sky drawn when the assets have none: 1800 stars of random brightness, seeded so
## every run draws the same sky, in the upper part of the panorama.
func _stars() -> Texture2D:
	var img = Image.create(1024, 512, false, Image.FORMAT_RGB8)
	img.fill(Color(0.004, 0.006, 0.012))
	var rng = RandomNumberGenerator.new()
	rng.seed = 7
	for i in 1800:
		var x = rng.randi_range(0, 1023)
		var y = rng.randi_range(0, 300)
		var b = (pow(rng.randf(), 3.0) * 0.9 + 0.1) * 0.35
		img.set_pixel(x, y, Color(b, b, b * 1.05))
	return ImageTexture.create_from_image(img)


## A copy for mirror cameras: same sky and light, no tone mapping (the viewer's camera
## tone-maps the mirror once, as it does everything else).
##
## Kept in ``mirrors_env``, so ``update`` changes it with the main one.
func reflection_environment() -> Environment:
	var e: Environment = env.duplicate()
	e.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	e.glow_enabled = false
	e.sdfgi_enabled = false
	e.volumetric_fog_enabled = false
	mirrors_env.append(e)
	return e


## The reference world's daylight level at an hour (0 night, 1 day): it comes up from 05:30
## to 07:00 and goes down from 19:30 to 21:00.
static func reference_level(hours: float) -> float:
	return C.smooth(5.5, 7.0, hours) * (1.0 - C.smooth(19.5, 21.0, hours))


## The locale with this sky's latitude and longitude (--latitude/--longitude, else the file's).
func here() -> Dictionary:
	var h: Dictionary = Seasons.locale().duplicate()
	h["latitude"] = latitude
	h["longitude"] = longitude
	return h


func _sun_date(day_of_year: int) -> String:
	if date != "":
		return date
	return Seasons.date_of(Seasons.day_number("%04d-01-01" % Seasons.NOMINAL_YEAR) + day_of_year - 1)


## (elevation, plan azimuth heading) of the sun, radians.
##
## The reference day's sun rises in the east at 06:15, stands 52 degrees up in the south at
## 13:15 and sets in the west at 20:15, and goes no more than 20 degrees below the horizon
## at night.
func sun_angles(hours: float, day_of_year: int) -> Vector2:
	if model == "solar":
		var a: Array = Seasons.sun_angles(here(), _sun_date(day_of_year), hours)
		return Vector2(a[0], a[1])
	var f = (hours - 6.25) / 14.0
	if f >= 0.0 and f <= 1.0:
		return Vector2(deg_to_rad(52.0) * sin(PI * f), -PI * f)
	var g = fposmod(hours - 20.25, 24.0) / 10.0
	return Vector2(-deg_to_rad(20.0) * sin(PI * g), -PI - PI * g)


## The logic's daylight level (0 night, 1 full day) at an hour of a day of the year, by the
## sun model; rain takes away 40%.
func light_level(hours: float, day_of_year: int) -> float:
	if model == "solar":
		return Seasons.sun_level(here(), _sun_date(day_of_year), hours) * (0.6 if raining else 1.0)
	return reference_level(hours) * (0.6 if raining else 1.0)


var builder = null


## Moves the sky on to an hour of a day of the year (the world calls it each tick).
## ``level`` is what the logic calls the sun; what is drawn may differ when the house is
## varied (``lighting``: an earlier or later day, a turned or higher sun, cloud, the sun's
## colour temperature). It aims the sun and moon, colours the sunlight, puts the stars out
## by day, lets snow light the world from below, and passes the daylight to the builder for
## the rooms' fill light.
func update(hours: float, day_of_year: int, is_raining: bool) -> void:
	raining = is_raining
	level = light_level(hours, day_of_year)
	# What is seen: the day's sun (an earlier or later day, a turned house, a lower or
	# higher sun, cloud); as drawn when the house is not varied.
	var seen_hours = hours - float(lighting.get("day_shift_h", 0.0))
	var seen = level
	if not lighting.is_empty():
		seen = light_level(seen_hours, day_of_year) * (1.0 - float(lighting.get("cloud", 0.0)))
	var angles = sun_angles(seen_hours, day_of_year)
	var e = angles.x * float(lighting.get("sun_elevation_scale", 1.0))
	var a = angles.y + deg_to_rad(float(lighting.get("sun_azimuth_deg", 0.0)))
	var dir = Vector3(cos(e) * cos(a), sin(e), -cos(e) * sin(a))
	_aim(sun, dir)
	# Warm near the horizon only: a winter noon sun in Oslo stands 6-13 degrees up, and its light
	# on snow reads white (an orange sun there made the snow beige).
	var low = clampf(1.0 - sin(maxf(e, 0.0)) * 6.0, 0.0, 1.0)
	sun.light_color = Color(1.0, 0.96, 0.9).lerp(Color(1.0, 0.66, 0.4), low)
	if lighting.has("sun_kelvin"):
		sun.light_color = V.retint(sun.light_color, float(lighting["sun_kelvin"]), 5800.0)
		sky_mat.turbidity = float(lighting.get("turbidity", 4.0))
	if raining:
		sun.light_color = sun.light_color.lerp(Color(0.88, 0.9, 0.94), 0.8)    # an overcast sky's grey light
	# Direct sunlight only while the sun is up; in twilight the sky alone lights the world.
	var up := C.smooth(deg_to_rad(-2.0), deg_to_rad(3.0), e)
	sun.light_energy = (1.6 if not raining else 0.7) * seen * up
	sun.visible = seen * up > 0.001
	sun.shadow_enabled = not raining                  # rain and snow come from an overcast sky
	# The moon stands opposite the sun, and never lower than about 14 degrees, so a night is
	# never lit from below the ground.
	var moon_dir = Vector3(-dir.x, maxf(-dir.y, 0.25), -dir.z).normalized()
	_aim(moon, moon_dir)
	moon.light_energy = 0.06 * (1.0 - seen)
	moon.visible = seen < 0.5
	sky_mat.energy_multiplier = 0.15 + 0.85 * seen
	# The physical sky adds its night sky at every hour: the stars are taken away by day (with
	# Forward+'s exposure they showed as dots in a noon sky) and come out at dusk.
	var stars: Texture2D = night_sky if seen < 0.35 else null
	if sky_mat.night_sky != stars:
		sky_mat.night_sky = stars
	# Snow on the ground throws the daylight back up: the sky's lower half is white, not earth.
	sky_mat.ground_color = Color(0.25, 0.22, 0.18).lerp(Color(0.82, 0.85, 0.9), snow_cover)
	for e2 in [env] + mirrors_env:
		# Snow lit by the sky: its shade is the sky's cool blue-white, and the snow throws light
		# back up (a share of the ambient drawn as that colour, and a little more of it).
		e2.ambient_light_color = Color(0.78, 0.85, 1.0)
		e2.ambient_light_sky_contribution = 1.0 - 0.45 * snow_cover
		e2.ambient_light_energy = (0.25 + 0.75 * seen) * (1.0 + 0.35 * snow_cover)
		e2.fog_density = 0.0015 + (0.01 if raining else 0.0)
		e2.background_energy_multiplier = 1.0 if seen > 0.05 else 0.6
		if not forward_plus:
			e2.tonemap_exposure = 1.0 + 1.5 * (1.0 - seen)
	if builder != null:
		var fill = Color(0.95, 0.97, 1.0)
		if lighting.has("sun_kelvin"):
			fill = V.retint(fill, float(lighting["sun_kelvin"]), 5800.0)
		builder.daylight(seen * float(lighting.get("intensity", 1.0)), forward_plus and env.sdfgi_enabled, fill)


func _aim(light: DirectionalLight3D, towards_light: Vector3) -> void:
	var d = -towards_light.normalized()
	var up = Vector3.UP if absf(d.y) < 0.98 else Vector3.FORWARD
	light.transform = Transform3D(Basis.looking_at(d, up), Vector3.ZERO)
