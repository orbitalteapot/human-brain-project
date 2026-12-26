# Eyes for one body: a square first-person camera rendered on demand into a SubViewport and
# read back as RGB bytes, with its own reflection in every mirror (a planar reflection
# camera per mirror, so a being sees its own body move in the glass). The same mirror
# views also serve the owner's camera in the visit client.
#
# API 3 (a robot's senses, scripts/sensors.gd): with a real camera (configure), the
# pinhole render is wider than the view and goes through shaders/camera.gdshader in a 2D
# viewport (lens, exposure, noise, motion blur, white balance; auto-exposure and white
# balance adapt here, from each captured frame); with depth, a second camera at the same
# pose renders the same view, a screen quad turns its depth buffer into the sensor's
# reading (shaders/depth.gdshader) and shaders/depth_pack.gdshader writes it through the
# same lens as uint16 millimetres, two pixels per texel, ready for the wire.
extends Node

const C = preload("res://scripts/consts.gd")
const SHADER = preload("res://shaders/mirror.gdshader")
const Sensors = preload("res://scripts/sensors.gd")
const CAMERA_SHADER = preload("res://shaders/camera.gdshader")
const DEPTH_SHADER = preload("res://shaders/depth.gdshader")
const PACK_SHADER = preload("res://shaders/depth_pack.gdshader")
const V_DEPTH := 20                # the depth quad's visual layer: only depth cameras see it

var viewport: SubViewport
var cam: Camera3D
var slot = 0
var size = 224
var mirror_views: Array = []
# API 3
var senses = null                  # sensors.gd Senses of the body these eyes belong to
var lens: Dictionary = {}
var post: SubViewport = null       # the camera model's output (null: the render is the view)
var post_mat: ShaderMaterial = null
var depth_post: SubViewport = null # the packed depth (null: no depth)
var depth_vp: SubViewport = null
var depth_cam: Camera3D = null
var depth_mat: ShaderMaterial = null
var pack_mat: ShaderMaterial = null
var depth_env: Environment = null
var world = null
var frame_count = 0


## The visual layers a viewer in view slot ``slot_`` sees: everything but its own head (so
## it does not see the inside of its own face), the other viewers' mirror surfaces (each
## viewer sees only its own reflection in a mirror) and the depth sensor's quad.
static func eye_mask(slot_: int) -> int:
	var mask = 0xFFFFF & ~C.bit(V_DEPTH)
	mask &= ~C.bit(C.V_HEAD_BASE + slot_)
	for k in C.MAX_VIEW_SLOTS:
		if k != slot_:
			mask &= ~C.bit(C.V_MIRROR_BASE + k)
	return mask


## The visual layers a mirror's reflection camera sees: everything but the wall behind the
## mirror, the mirror surfaces themselves and the depth quad. Worked out in one place,
## MirrorView's (an inner class reaches this script's constants, not its functions).
static func reflection_mask() -> int:
	return MirrorView.Eyes_reflection_mask()


## Makes the eyes for view slot ``slot_``: a square SubViewport of ``size_`` pixels rendered
## only when asked (``request``), a camera with the being's field of view, and a reflection
## view of every mirror under it.
func setup(slot_: int, size_: int, builder, reflection_env: Environment) -> void:
	slot = slot_
	size = size_
	name = "eyes_%d" % slot
	viewport = SubViewport.new()
	viewport.size = Vector2i(size, size)
	viewport.render_target_update_mode = SubViewport.UPDATE_DISABLED
	viewport.msaa_3d = Viewport.MSAA_2X
	viewport.positional_shadow_atlas_size = 1024
	add_child(viewport)
	cam = Camera3D.new()
	cam.fov = rad_to_deg(C.FIELD_OF_VIEW)
	cam.near = 0.05
	cam.far = 300.0
	cam.cull_mask = eye_mask(slot)
	viewport.add_child(cam)
	cam.current = true
	for id in builder.mirrors:
		var mv = MirrorView.new()
		# Under the eye's own viewport, so the reflection is drawn before the eye sees it.
		viewport.add_child(mv)
		mv.setup(builder.mirrors[id], cam, slot, Vector2i(size, size), reflection_env, true)
		mirror_views.append(mv)


## Puts the eye camera (and the depth camera) where the eyes are and looking where they
## look.
func aim(xform: Transform3D) -> void:
	cam.global_transform = xform
	if depth_cam != null:
		depth_cam.global_transform = xform


## Asks for one frame: the mirror views follow the camera and everything this view needs is
## drawn once in the next frame (the camera model's pass and the depth sensor's too). The
## network server reads it (``capture``) once that frame has been drawn.
func request() -> void:
	for mv in mirror_views:
		mv.sync()
	viewport.render_target_update_mode = SubViewport.UPDATE_ONCE
	if post != null:
		post.render_target_update_mode = SubViewport.UPDATE_ONCE
	if depth_post != null:
		_depth_uniforms()
		depth_vp.render_target_update_mode = SubViewport.UPDATE_ONCE
		depth_post.render_target_update_mode = SubViewport.UPDATE_ONCE


## The frame drawn after ``request``, as size x size RGB8 bytes (through the camera model
## when there is one, whose auto-exposure and white balance then adapt to it); empty when
## nothing has been drawn.
func capture() -> PackedByteArray:
	var tex = (post if post != null else viewport).get_texture()
	if tex == null:
		return PackedByteArray()
	var img = tex.get_image()
	if img == null or img.is_empty():
		return PackedByteArray()
	if img.get_width() != size or img.get_height() != size:
		img.resize(size, size, Image.INTERPOLATE_BILINEAR)
	img.convert(Image.FORMAT_RGB8)
	if post != null:
		_adapt(img)
	return img.get_data()


# ----------------------------------------------------------------- API 3: sensors --
## Build (or take down) the camera model and the depth sensor for these sensors.
##
## An ideal camera renders the view as it is; a real one renders a wider pinhole view
## (``lens``) that the camera shader turns into the sensor's picture. Depth is built when
## the sensors have it.
func configure(senses_, world_) -> void:
	senses = senses_
	world = world_
	var s: Dictionary = senses.spec if senses != null else Sensors.spec(null)
	var cam_spec: Dictionary = s.get("camera", {})
	var ideal_camera = senses == null or senses.ideal() or Sensors.camera_ideal(cam_spec)
	lens = Sensors.lens(cam_spec if not ideal_camera else {"hfov_deg": rad_to_deg(C.FIELD_OF_VIEW), "width": 1, "height": 1}, size)
	var render_size: int = int(lens["render_size"])
	viewport.size = Vector2i(render_size, render_size)
	cam.fov = rad_to_deg(float(lens["render_fov"]))
	for mv in mirror_views:
		mv.viewport.size = Vector2i(render_size, render_size)
	if ideal_camera:
		_drop_post()
	else:
		_build_post(cam_spec)
	var wants_depth = senses != null and senses.depth and str(s.get("depth", {}).get("mode", "ideal")) != "none"
	if wants_depth:
		_build_depth(s, render_size)
	else:
		_drop_depth()


## Builds the camera model: a 2D viewport whose screen-filling quad runs
## shaders/camera.gdshader on the eye's render (moved under it, so the render is drawn
## first), and sets the lens, vignetting and noise from the camera's spec. The eye camera
## gets exposure of its own, so the engine's does not change the picture.
func _build_post(cam_spec: Dictionary) -> void:
	if post == null:
		post = SubViewport.new()
		post.name = "camera"
		post.render_target_update_mode = SubViewport.UPDATE_DISABLED
		post.disable_3d = true
		add_child(post)
		var rect = ColorRect.new()
		rect.set_anchors_preset(Control.PRESET_FULL_RECT)
		post_mat = ShaderMaterial.new()
		post_mat.shader = CAMERA_SHADER
		rect.material = post_mat
		post.add_child(rect)
		viewport.reparent(post)            # a child viewport is drawn before its parent
		cam.attributes = CameraAttributesPractical.new()   # its own exposure, not the engine's
	post.size = Vector2i(size, size)
	(post.get_child(0) as ColorRect).size = Vector2(size, size)
	post_mat.set_shader_parameter("raw", viewport.get_texture())
	for k in ["k1", "k2", "edge_d", "render_extent"]:
		post_mat.set_shader_parameter(k, float(lens[k] if lens.has(k) else 0.0))
	post_mat.set_shader_parameter("vignetting", float(cam_spec.get("vignetting", 0.0)))
	post_mat.set_shader_parameter("full_well", float(cam_spec.get("full_well_e", 0.0)))
	post_mat.set_shader_parameter("read_noise", float(cam_spec.get("read_noise_e", 0.0)))
	post_mat.set_shader_parameter("out_size", float(size))
	_exposure_uniforms(Vector2.ZERO)


## Takes the camera model down: the eye's render is the view again.
func _drop_post() -> void:
	if post == null:
		return
	viewport.reparent(self)
	post.queue_free()
	post = null
	post_mat = null
	cam.attributes = null


## Builds the depth sensor: a second camera at the same pose that sees a screen quad running
## shaders/depth.gdshader (the sensor's reading, with its range, noise and holes, and the
## house's window panes as glass), and a 2D viewport that packs the reading through the lens
## as uint16 millimetres (shaders/depth_pack.gdshader). Made once; its settings follow the
## spec each time.
func _build_depth(s: Dictionary, render_size: int) -> void:
	var d: Dictionary = s.get("depth", {})
	if depth_post == null:
		depth_post = SubViewport.new()
		depth_post.name = "depth"
		depth_post.render_target_update_mode = SubViewport.UPDATE_DISABLED
		depth_post.disable_3d = true
		depth_post.transparent_bg = true
		add_child(depth_post)
		var rect = ColorRect.new()
		pack_mat = ShaderMaterial.new()
		pack_mat.shader = PACK_SHADER
		rect.material = pack_mat
		depth_post.add_child(rect)
		depth_vp = SubViewport.new()
		depth_vp.render_target_update_mode = SubViewport.UPDATE_DISABLED
		depth_vp.msaa_3d = Viewport.MSAA_DISABLED
		depth_vp.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
		depth_vp.use_taa = false
		depth_vp.use_debanding = false
		depth_vp.positional_shadow_atlas_size = 512
		depth_post.add_child(depth_vp)       # drawn before the packing reads it
		depth_cam = Camera3D.new()
		depth_cam.near = cam.near
		depth_cam.far = cam.far
		depth_cam.cull_mask = eye_mask(slot) | C.bit(V_DEPTH)
		depth_cam.attributes = CameraAttributesPractical.new()
		depth_env = Environment.new()
		depth_env.background_mode = Environment.BG_COLOR
		depth_env.background_color = Color(0, 0, 0)
		depth_env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
		depth_env.ambient_light_color = Color(1, 1, 1)
		depth_env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
		depth_env.tonemap_exposure = 1.0
		depth_cam.environment = depth_env
		depth_vp.add_child(depth_cam)
		depth_cam.current = true
		var quad = MeshInstance3D.new()
		var mesh = QuadMesh.new()
		mesh.size = Vector2(2, 2)
		quad.mesh = mesh
		depth_mat = ShaderMaterial.new()
		depth_mat.shader = DEPTH_SHADER
		quad.material_override = depth_mat
		quad.layers = C.bit(V_DEPTH)
		quad.extra_cull_margin = 16384.0
		quad.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		quad.position = Vector3(0, 0, -1.0)
		depth_cam.add_child(quad)
	var half = int(ceil(size / 2.0))
	depth_post.size = Vector2i(half, size)
	(depth_post.get_child(0) as ColorRect).size = Vector2(half, size)
	depth_vp.size = Vector2i(render_size, render_size)
	depth_cam.fov = cam.fov
	depth_cam.global_transform = cam.global_transform
	pack_mat.set_shader_parameter("code", depth_vp.get_texture())
	for k in ["k1", "k2", "edge_d", "render_extent"]:
		pack_mat.set_shader_parameter(k, float(lens[k]))
	pack_mat.set_shader_parameter("out_size", float(size))
	var cam_spec: Dictionary = s.get("camera", {})
	depth_mat.set_shader_parameter("mode", Sensors.depth_mode(str(d.get("mode", "ideal"))))
	for k in ["min_m", "max_m", "sigma_m", "sigma_rel", "sigma_quad", "disparity_sigma_px", "edge_threshold",
			"edge_holes", "dark_threshold", "dark_holes", "shiny_holes", "transparent_holes", "texture_threshold",
			"texture_holes", "dropout"]:
		depth_mat.set_shader_parameter(k, float(d.get(k, 0.0)))
	# Stereo matching works at the sensor's own resolution, not the view's.
	depth_mat.set_shader_parameter("focal_px", float(cam_spec.get("width", size)) / 2.0
		/ tan(deg_to_rad(float(cam_spec.get("hfov_deg", 90.0))) / 2.0))
	depth_mat.set_shader_parameter("baseline_m", float(cam_spec.get("stereo_baseline_m", 0.0)))
	var panes = []
	if world != null:
		for wid in world.layout.windows:
			var w: Dictionary = world.layout.windows[wid]
			if panes.size() < 32:
				panes.append(Vector4(w["a"].x, w["a"].y, w["b"].x, w["b"].y))
		depth_mat.set_shader_parameter("glass_band", Vector2(world.layout.window_sill, world.layout.window_top))
	while panes.size() < 32:
		panes.append(Vector4.ZERO)
	depth_mat.set_shader_parameter("glass", panes)
	depth_mat.set_shader_parameter("glass_count", mini(world.layout.windows.size(), 32) if world != null else 0)


## Takes the depth sensor down.
func _drop_depth() -> void:
	if depth_post == null:
		return
	depth_post.queue_free()
	depth_post = null
	depth_vp = null
	depth_cam = null
	depth_mat = null
	pack_mat = null
	depth_env = null


## What changes from frame to frame: the noise, which mirrors are uncovered, the light.
func _depth_uniforms() -> void:
	frame_count += 1
	depth_mat.set_shader_parameter("seed", float(frame_count % 9973) + float(slot) * 0.37)
	var found = []
	var bands = []
	if world != null:
		for mid in world.mirrors:
			var m: Dictionary = world.mirrors[mid]
			if bool(m.get("covered", false)) or found.size() >= 8:
				continue
			found.append(Vector4(m["a"].x, m["a"].y, m["b"].x, m["b"].y))
			bands.append(Vector2(float(m["z0"]), float(m["z1"])))
		if world.sky != null and world.sky.env != null:
			depth_env.ambient_light_energy = world.sky.env.ambient_light_energy
	var count = found.size()
	while found.size() < 8:
		found.append(Vector4.ZERO)
		bands.append(Vector2.ZERO)
	depth_mat.set_shader_parameter("mirrors", found)
	depth_mat.set_shader_parameter("mirror_band", bands)
	depth_mat.set_shader_parameter("mirror_count", count)


## size x size little-endian uint16 millimetres (0 = no reading), row-major, top first.
func capture_depth() -> PackedByteArray:
	if depth_post == null:
		return PackedByteArray()
	if not _calibrated:
		_calibrate()
	var tex = depth_post.get_texture()
	if tex == null:
		return PackedByteArray()
	var img = tex.get_image()
	if img == null or img.is_empty():
		return PackedByteArray()
	img.convert(Image.FORMAT_RGBA8)
	var data = img.get_data()
	if size % 2 == 0:
		return data
	var out = PackedByteArray()                # an odd width: drop each row's padding pixel
	var row_bytes = img.get_width() * 4
	for r in size:
		out.append_array(data.slice(r * row_bytes, r * row_bytes + size * 2))
	return out


var _calibrated = false


## Once: does this renderer turn the depth quad's output into sRGB on the way out? A
## reading's B code is 0.7; converted once more it reads 0.854. Pre-compensate if so.
func _calibrate() -> void:
	var img = depth_vp.get_texture().get_image() if depth_vp != null else null
	if img == null or img.is_empty():
		return
	for y in range(0, img.get_height(), maxi(1, img.get_height() / 16)):
		for x in range(0, img.get_width(), maxi(1, img.get_width() / 16)):
			var b = img.get_pixel(x, y).b
			if b > 0.2:
				depth_mat.set_shader_parameter("encode_linear", b > 0.78)
				_calibrated = true
				return


## Before a frame: the head's turn since the last one smears it (motion blur).
func sense(tick: int, yaw: float, pitch: float) -> void:
	if post == null or senses == null:
		return
	var rates = Vector2.ZERO
	if senses.last_tick >= 0 and tick > senses.last_tick:
		var dt = (tick - senses.last_tick) * C.TICK_SECONDS
		rates = Vector2(C.wrap(yaw - senses.last_turn.x) / dt, (pitch - senses.last_turn.y) / dt)
	senses.last_turn = Vector2(yaw, pitch)
	senses.last_tick = tick
	_exposure_uniforms(rates)


## The exposure as [time (seconds), gain]: as long an exposure as the camera allows, and
## gain for the rest.
func _exposure_split() -> Array:
	var c: Dictionary = senses.spec.get("camera", {})
	var want = senses.exposure * float(c.get("exposure_ref_s", 0.01))
	var t = clampf(want, float(c.get("exposure_min_s", 1e-4)), float(c.get("exposure_max_s", 0.033)))
	return [t, maxf(want / t, 1.0)]


## Hands the camera shader this frame's exposure, gain, white balance (with its drift),
## motion blur (the head's turn rates over the exposure time, in pixels) and a fresh noise
## seed.
func _exposure_uniforms(rates: Vector2) -> void:
	if post_mat == null or senses == null:
		return
	var c: Dictionary = senses.spec.get("camera", {})
	var split = _exposure_split()
	post_mat.set_shader_parameter("exposure", senses.exposure)
	post_mat.set_shader_parameter("gain", split[1])
	var b = Vector3(senses.balance.x * exp(senses.drift.x), senses.balance.y, senses.balance.z * exp(senses.drift.z))
	post_mat.set_shader_parameter("balance", b)
	var blur = Vector2.ZERO
	if bool(c.get("motion_blur", false)):
		blur = Vector2(absf(rates.x), absf(rates.y)) * float(split[0]) * float(lens["focal"])
	post_mat.set_shader_parameter("blur", blur)
	frame_count += 1
	post_mat.set_shader_parameter("seed", float(frame_count % 9973) + float(slot) * 0.53)


## Auto-exposure and white balance follow what this frame looked like, with their lag.
##
## Exposure moves toward the camera's target brightness and white balance toward grey, each
## with its time constant per tick; white balance also drifts a little at random when the
## camera's spec says so.
func _adapt(img: Image) -> void:
	var c: Dictionary = senses.spec.get("camera", {})
	var small = img.duplicate()
	small.resize(8, 8, Image.INTERPOLATE_BILINEAR)
	var mean = 0.0
	var lin = Vector3.ZERO
	for y in 8:
		for x in 8:
			var px = small.get_pixel(x, y)
			mean += px.r * 0.2126 + px.g * 0.7152 + px.b * 0.0722
			lin += Vector3(pow(px.r, 2.2), pow(px.g, 2.2), pow(px.b, 2.2))
	mean /= 64.0
	lin /= 64.0
	var dt = C.TICK_SECONDS
	var tau = float(c.get("ae_time_constant_s", 0.0))
	if tau > 0.0:
		var step = 1.0 - exp(-dt / tau)
		var lo = float(c.get("exposure_min_s", 1e-4)) / float(c.get("exposure_ref_s", 0.01))
		var hi = float(c.get("exposure_max_s", 0.033)) / float(c.get("exposure_ref_s", 0.01)) * float(c.get("max_gain", 1.0))
		senses.exposure = clampf(senses.exposure * pow(float(c.get("ae_target", 0.45)) / maxf(mean, 1e-3), step), lo, hi)
	var tau_wb = float(c.get("awb_time_constant_s", 0.0))
	if tau_wb > 0.0:
		var raw = Vector3(lin.x / maxf(senses.balance.x, 1e-3), lin.y / maxf(senses.balance.y, 1e-3),
			lin.z / maxf(senses.balance.z, 1e-3)) + Vector3.ONE * 1e-6
		var target = Vector3(clampf(raw.y / raw.x, 0.5, 2.0), 1.0, clampf(raw.y / raw.z, 0.5, 2.0))
		var step2 = 1.0 - exp(-dt / tau_wb)
		senses.balance += (target - senses.balance) * step2
		var drift = float(c.get("awb_drift", 0.0))
		if drift > 0.0:
			senses.drift = Vector3(clampf(senses.drift.x + senses.rng.randfn(0.0, drift * sqrt(dt)), -0.15, 0.15), 0.0,
				clampf(senses.drift.z + senses.rng.randfn(0.0, drift * sqrt(dt)), -0.15, 0.15))


## One viewer's reflection in one mirror. Its camera is the viewer's camera mirrored in the
## glass; its picture is drawn on a quad on the mirror that only this viewer's slot sees. On
## demand (a being's eyes) it renders only when the eyes ask; otherwise (the owner's camera)
## every frame the mirror is in view.
class MirrorView:
	extends Node
	var viewer: Camera3D
	var mirror: Dictionary
	var viewport: SubViewport
	var cam: Camera3D
	var surface: MeshInstance3D
	var on_demand = false
	var follow_window = false

	## Makes the reflection: a SubViewport of ``size_`` with its own camera (seeing what
	## reflections see, in ``env``), and the mirror's surface quad on this viewer's mirror
	## layer, hidden while the mirror is covered. ``follow_window`` sizes the reflection to
	## the viewer's window (the owner's).
	func setup(the_mirror: Dictionary, viewer_cam: Camera3D, slot_: int, size_: Vector2i, env: Environment,
			on_demand_: bool, follow_window_: bool = false) -> void:
		mirror = the_mirror
		viewer = viewer_cam
		on_demand = on_demand_
		follow_window = follow_window_
		viewport = SubViewport.new()
		viewport.size = size_
		viewport.render_target_update_mode = SubViewport.UPDATE_DISABLED if on_demand else SubViewport.UPDATE_ALWAYS
		add_child(viewport)
		cam = Camera3D.new()
		cam.cull_mask = Eyes_reflection_mask()
		if env != null:
			cam.environment = env
		viewport.add_child(cam)
		cam.current = true
		surface = MeshInstance3D.new()
		var quad = QuadMesh.new()
		quad.size = mirror["size"]
		surface.mesh = quad
		var mat = ShaderMaterial.new()
		mat.shader = load("res://shaders/mirror.gdshader")
		mat.set_shader_parameter("reflection", viewport.get_texture())
		surface.material_override = mat
		surface.layers = C.bit(C.V_MIRROR_BASE + slot_)      # only this viewer's eyes see it
		surface.position = Vector3(0, 0, 0.001)
		surface.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		(mirror["node"] as Node3D).add_child(surface)
		surface.visible = not (mirror["cover"] as Node3D).visible
		mirror["surfaces"][slot_] = surface

	## The visual layers a reflection camera sees (the outer script's ``reflection_mask``
	## too): every layer but the wall behind a mirror, the depth quad's, and every viewer's
	## mirror surface, from the same constants as the eyes' own mask.
	static func Eyes_reflection_mask() -> int:
		var mask = 0xFFFFF & ~C.bit(C.V_MIRROR_WALL) & ~C.bit(V_DEPTH)
		for k in C.MAX_VIEW_SLOTS:
			mask &= ~C.bit(C.V_MIRROR_BASE + k)
		return mask

	## Whether the viewer could see the mirror now: in front of its glass, within 40 m, and
	## not behind the viewer.
	func visible_to_viewer() -> bool:
		var n: Vector3 = mirror["normal"]
		var p: Vector3 = (mirror["node"] as Node3D).global_position
		var eye = viewer.global_position
		if (eye - p).dot(n) <= 0.02:
			return false
		var to = p - eye
		return to.length() < 40.0 and (-viewer.global_transform.basis.z).dot(to.normalized()) > -0.2

	## Moves the reflection camera to the viewer's camera mirrored in the glass, with the
	## viewer's lens; on demand, asks for one render when the viewer can see the mirror. A
	## reflection turns the camera's basis left-handed, so its x axis is flipped back, and
	## the mirror shader flips the picture to match.
	func sync() -> void:
		if follow_window:
			var vs = viewer.get_viewport().get_visible_rect().size
			var want = Vector2i(maxi(64, int(vs.x * 0.6)), maxi(64, int(vs.y * 0.6)))
			if viewport.size != want:
				viewport.size = want
		var n: Vector3 = mirror["normal"]
		var p: Vector3 = (mirror["node"] as Node3D).global_position
		var t = viewer.global_transform
		var o = t.origin - 2.0 * (t.origin - p).dot(n) * n
		var bx = t.basis.x - 2.0 * t.basis.x.dot(n) * n
		var by = t.basis.y - 2.0 * t.basis.y.dot(n) * n
		var bz = t.basis.z - 2.0 * t.basis.z.dot(n) * n
		cam.global_transform = Transform3D(Basis(-bx, by, bz), o)
		cam.fov = viewer.fov
		cam.near = maxf(viewer.near, 0.02)
		cam.far = viewer.far
		cam.keep_aspect = viewer.keep_aspect
		if on_demand:
			viewport.render_target_update_mode = SubViewport.UPDATE_ONCE if visible_to_viewer() and surface.visible \
				else SubViewport.UPDATE_DISABLED

	## The owner's mirrors: follow the camera every frame, and render while the mirror is in
	## view.
	func _process(_delta: float) -> void:
		if not on_demand:
			sync()
			viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS if visible_to_viewer() and surface.visible \
				else SubViewport.UPDATE_DISABLED
