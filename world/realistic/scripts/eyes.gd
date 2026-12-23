# Eyes for one body: a square first-person camera rendered on demand into a SubViewport and
# read back as RGB bytes, with its own reflection in every mirror (a planar reflection
# camera per mirror, so a being sees its own body move in the glass). The same mirror
# views also serve the owner's camera in the visit client.
extends Node

const C = preload("res://scripts/consts.gd")
const SHADER = preload("res://shaders/mirror.gdshader")

var viewport: SubViewport
var cam: Camera3D
var slot = 0
var size = 224
var mirror_views: Array = []


static func eye_mask(slot_: int) -> int:
	var mask = 0xFFFFF
	mask &= ~C.bit(C.V_HEAD_BASE + slot_)
	for k in C.MAX_VIEW_SLOTS:
		if k != slot_:
			mask &= ~C.bit(C.V_MIRROR_BASE + k)
	return mask


static func reflection_mask() -> int:
	var mask = 0xFFFFF & ~C.bit(C.V_MIRROR_WALL)
	for k in C.MAX_VIEW_SLOTS:
		mask &= ~C.bit(C.V_MIRROR_BASE + k)
	return mask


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


func aim(xform: Transform3D) -> void:
	cam.global_transform = xform


func request() -> void:
	for mv in mirror_views:
		mv.sync()
	viewport.render_target_update_mode = SubViewport.UPDATE_ONCE


func capture() -> PackedByteArray:
	var tex = viewport.get_texture()
	if tex == null:
		return PackedByteArray()
	var img = tex.get_image()
	if img == null or img.is_empty():
		return PackedByteArray()
	if img.get_width() != size or img.get_height() != size:
		img.resize(size, size, Image.INTERPOLATE_BILINEAR)
	img.convert(Image.FORMAT_RGB8)
	return img.get_data()


class MirrorView:
	extends Node
	# One viewer's reflection in one mirror.
	var viewer: Camera3D
	var mirror: Dictionary
	var viewport: SubViewport
	var cam: Camera3D
	var surface: MeshInstance3D
	var on_demand = false
	var follow_window = false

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
		surface.layers = 1 << (12 + slot_ - 1)
		surface.position = Vector3(0, 0, 0.001)
		surface.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		(mirror["node"] as Node3D).add_child(surface)
		surface.visible = not (mirror["cover"] as Node3D).visible
		mirror["surfaces"][slot_] = surface

	static func Eyes_reflection_mask() -> int:
		var mask = 0xFFFFF & ~(1 << 1)
		for k in 8:
			mask &= ~(1 << (12 + k - 1))
		return mask

	func visible_to_viewer() -> bool:
		var n: Vector3 = mirror["normal"]
		var p: Vector3 = (mirror["node"] as Node3D).global_position
		var eye = viewer.global_position
		if (eye - p).dot(n) <= 0.02:
			return false
		var to = p - eye
		return to.length() < 40.0 and (-viewer.global_transform.basis.z).dot(to.normalized()) > -0.2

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

	func _process(_delta: float) -> void:
		if not on_demand:
			sync()
			viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS if visible_to_viewer() and surface.visible \
				else SubViewport.UPDATE_DISABLED
