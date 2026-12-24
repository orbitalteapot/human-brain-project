# Day and night: the sun and moon move with the world's clock, the physical sky scatters
# their light, stars come out at night, and the environment adapts (exposure, fog, GI).
extends Node3D

const C = preload("res://scripts/consts.gd")
const V = preload("res://scripts/variation.gd")

var sun: DirectionalLight3D
var moon: DirectionalLight3D
var env: Environment
var world_env: WorldEnvironment
var sky_mat: PhysicalSkyMaterial
var mirrors_env: Array = []        # environments of reflection cameras, kept in step
var model = "reference"           # reference | solar
var latitude = 59.9
var longitude = 10.7
var forward_plus = false
var level = 1.0                   # 0 night .. 1 full day, what the logic calls the sun
var raining = false
# The day's light when the house is varied (scripts/house.gd, variation.json): where the sun
# stands and how its day runs, how hazy, how clouded, how warm, how bright indoors. It
# changes what is seen, never the logic's sun level. Empty: as drawn.
var lighting: Dictionary = {}


func setup(assets, quality: String, sun_model: String, lat: float, lon: float) -> void:
	model = sun_model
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
	sky_mat.night_sky = night if night != null else _stars()
	var sky = Sky.new()
	sky.sky_material = sky_mat
	sky.process_mode = Sky.PROCESS_MODE_REALTIME if forward_plus else Sky.PROCESS_MODE_AUTOMATIC
	env = Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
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


func reflection_environment() -> Environment:
	# A copy for mirror cameras: same sky and light, no tone mapping (the viewer's camera
	# tone-maps the mirror once, as it does everything else).
	var e: Environment = env.duplicate()
	e.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	e.glow_enabled = false
	e.sdfgi_enabled = false
	e.volumetric_fog_enabled = false
	mirrors_env.append(e)
	return e


static func reference_level(hours: float) -> float:
	return C.smooth(5.5, 7.0, hours) * (1.0 - C.smooth(19.5, 21.0, hours))


func sun_angles(hours: float, day_of_year: int) -> Vector2:
	# (elevation, plan azimuth heading) of the sun, radians.
	if model == "solar":
		var decl = deg_to_rad(23.44) * sin(TAU * (284.0 + day_of_year) / 365.0)
		var lat = deg_to_rad(latitude)
		var hour_angle = deg_to_rad(15.0 * (hours - 12.0))
		var sin_e = sin(lat) * sin(decl) + cos(lat) * cos(decl) * cos(hour_angle)
		var elevation = asin(clampf(sin_e, -1.0, 1.0))
		var az_north = atan2(sin(hour_angle), cos(hour_angle) * sin(lat) - tan(decl) * cos(lat)) + PI
		return Vector2(elevation, PI / 2.0 - az_north)
	var f = (hours - 6.25) / 14.0
	if f >= 0.0 and f <= 1.0:
		return Vector2(deg_to_rad(52.0) * sin(PI * f), -PI * f)
	var g = fposmod(hours - 20.25, 24.0) / 10.0
	return Vector2(-deg_to_rad(20.0) * sin(PI * g), -PI - PI * g)


func light_level(hours: float, day_of_year: int) -> float:
	if model == "solar":
		var e = sun_angles(hours, day_of_year).x
		return C.smooth(deg_to_rad(-6.0), deg_to_rad(8.0), e) * (0.6 if raining else 1.0)
	return reference_level(hours) * (0.6 if raining else 1.0)


var builder = null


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
	var low = clampf(1.0 - sin(maxf(e, 0.0)) * 2.5, 0.0, 1.0)
	sun.light_color = Color(1.0, 0.95, 0.88).lerp(Color(1.0, 0.62, 0.35), low)
	if lighting.has("sun_kelvin"):
		sun.light_color = V.retint(sun.light_color, float(lighting["sun_kelvin"]), 5800.0)
		sky_mat.turbidity = float(lighting.get("turbidity", 4.0))
	sun.light_energy = (1.6 if not raining else 0.7) * seen
	sun.visible = seen > 0.001
	var moon_dir = Vector3(-dir.x, maxf(-dir.y, 0.25), -dir.z).normalized()
	_aim(moon, moon_dir)
	moon.light_energy = 0.06 * (1.0 - seen)
	moon.visible = seen < 0.5
	sky_mat.energy_multiplier = 0.15 + 0.85 * seen
	for e2 in [env] + mirrors_env:
		e2.ambient_light_energy = 0.25 + 0.75 * seen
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
