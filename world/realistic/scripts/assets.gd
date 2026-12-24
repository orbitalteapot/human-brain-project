# Materials, models, skies and human figures: the fetched CC0 assets when they are there
# (assets/manifest.json, written by fetch_assets.py on the world PC), clean placeholders when
# they are not. Everything is loaded at run time (Image, GLTFDocument, FBXDocument), so the
# project needs no editor import step.
extends RefCounted

var dir = ""
var manifest: Dictionary = {}
var enabled = true
var high_quality = true
var _materials: Dictionary = {}
var _models: Dictionary = {}
var _textures: Dictionary = {}
var log_lines: Array = []
# The day's variation (scripts/house.gd): a role drawn with another fetched material, and a
# colour shade per role; empty when the house is not varied.
var remap: Dictionary = {}
var role_shades: Dictionary = {}

# Placeholder looks for each material role: colour, roughness, metallic.
const LOOKS := {
	"floor_wood": [Color(0.52, 0.36, 0.22), 0.55, 0.0],
	"floor_tiles": [Color(0.78, 0.76, 0.72), 0.35, 0.0],
	"wall_plaster": [Color(0.9, 0.88, 0.83), 0.9, 0.0],
	"wall_exterior": [Color(0.82, 0.74, 0.62), 0.92, 0.0],
	"ceiling": [Color(0.95, 0.95, 0.93), 0.95, 0.0],
	"grass": [Color(0.27, 0.45, 0.2), 0.95, 0.0],
	"ground": [Color(0.36, 0.3, 0.22), 1.0, 0.0],
	"path": [Color(0.6, 0.57, 0.52), 0.9, 0.0],
	"roof": [Color(0.42, 0.2, 0.16), 0.8, 0.0],
	"fence": [Color(0.5, 0.4, 0.28), 0.85, 0.0],
	"wood": [Color(0.55, 0.38, 0.23), 0.6, 0.0],
	"wood_dark": [Color(0.32, 0.21, 0.13), 0.55, 0.0],
	"fabric": [Color(0.6, 0.25, 0.22), 0.95, 0.0],
	"linen": [Color(0.86, 0.87, 0.9), 0.9, 0.0],
	"countertop": [Color(0.82, 0.82, 0.8), 0.25, 0.0],
	"metal": [Color(0.75, 0.75, 0.77), 0.3, 1.0],
	"stone": [Color(0.5, 0.48, 0.45), 0.9, 0.0],
	"bark": [Color(0.3, 0.22, 0.15), 0.95, 0.0],
	"leaves": [Color(0.22, 0.42, 0.16), 0.8, 0.0],
	# Alternatives the house's variation swaps in (variation.json; fetched like the rest).
	"floor_wood_dark": [Color(0.34, 0.22, 0.14), 0.5, 0.0],
	"floor_oak": [Color(0.68, 0.52, 0.34), 0.55, 0.0],
	"floor_carpet": [Color(0.5, 0.46, 0.42), 1.0, 0.0],
	"floor_tiles_dark": [Color(0.32, 0.33, 0.34), 0.3, 0.0],
	"wall_paint": [Color(0.86, 0.89, 0.9), 0.85, 0.0],
	"wall_paint_warm": [Color(0.93, 0.86, 0.74), 0.85, 0.0],
	"wall_wallpaper": [Color(0.78, 0.8, 0.7), 0.9, 0.0],
	"wall_exterior_brick": [Color(0.6, 0.32, 0.24), 0.95, 0.0],
	"wall_exterior_wood": [Color(0.55, 0.42, 0.3), 0.85, 0.0],
	"fabric_wool": [Color(0.45, 0.5, 0.42), 1.0, 0.0],
	"fabric_velvet": [Color(0.3, 0.25, 0.5), 0.7, 0.0],
	"fabric_linen": [Color(0.78, 0.74, 0.66), 0.95, 0.0],
	"wood_oak": [Color(0.68, 0.5, 0.3), 0.6, 0.0],
	"wood_walnut": [Color(0.36, 0.24, 0.16), 0.55, 0.0],
}


func setup(assets_dir: String, use_assets: bool, quality_high: bool) -> void:
	dir = assets_dir
	enabled = use_assets
	high_quality = quality_high
	var path = dir.path_join("manifest.json")
	if enabled and FileAccess.file_exists(path):
		var parsed = JSON.parse_string(FileAccess.get_file_as_string(path))
		if typeof(parsed) == TYPE_DICTIONARY:
			manifest = parsed
			log_lines.append("assets: manifest with %d materials, %d models, %d humans" % [
				manifest.get("materials", {}).size(), manifest.get("models", {}).size(),
				manifest.get("humans", {}).size()])
	if manifest.is_empty():
		log_lines.append("assets: none fetched; placeholders (run fetch_assets.py on the world PC)")


func free_all() -> void:
	# The loaded prototypes live outside the tree; free them when the world closes.
	for proto in _models.values():
		if proto != null and is_instance_valid(proto):
			proto.free()
	_models.clear()


func has_any() -> bool:
	return not manifest.is_empty()


func texture(path: String, srgb: bool = true) -> Texture2D:
	if _textures.has(path):
		return _textures[path]
	var full = path if path.is_absolute_path() else dir.path_join(path)
	if not FileAccess.file_exists(full):
		return null
	var img = Image.load_from_file(full)
	if img == null or img.is_empty():
		return null
	if not srgb and img.get_format() != Image.FORMAT_RGB8 and img.get_format() != Image.FORMAT_RGBA8:
		img.convert(Image.FORMAT_RGB8)
	img.generate_mipmaps()
	var tex = ImageTexture.create_from_image(img)
	_textures[path] = tex
	return tex


func material(asked: String, tint = null, world_scale: float = 1.0, shade = null) -> Material:
	# A PBR material for a role ("floor_wood", "wall_plaster", ...), mapped triplanar in world
	# space so no geometry needs UVs. ``tint`` overrides the placeholder colour; ``shade``
	# (and the day's shade for the role) multiplies the colour; the day's variation may draw
	# the role with another material (``remap``).
	var role: String = remap.get(asked, asked)
	var mult = Color(1, 1, 1)
	if role_shades.has(asked):
		mult = role_shades[asked]
	if shade is Color:
		mult = Color(mult.r * shade.r, mult.g * shade.g, mult.b * shade.b)
	var key = "%s|%s|%s|%s" % [role, str(tint), str(world_scale), str(mult)]
	if _materials.has(key):
		return _materials[key]
	var mat = StandardMaterial3D.new()
	mat.set_meta("role", asked)
	mat.set_meta("tint", tint)
	mat.set_meta("scale", world_scale)
	mat.set_meta("shade", shade)
	var look: Array = LOOKS.get(role, LOOKS.get(asked, [Color(0.6, 0.6, 0.6), 0.8, 0.0]))
	mat.albedo_color = tint if tint is Color else look[0]
	mat.roughness = look[1]
	mat.metallic = look[2]
	var entry: Dictionary = manifest.get("materials", {}).get(role, {})
	if entry.is_empty() and role != asked and not manifest.get("materials", {}).get(asked, {}).is_empty():
		# The alternative was not fetched: the fetched role's texture, coloured like the alternative.
		entry = manifest["materials"][asked]
		var alt: Color = LOOKS.get(role, [Color(1, 1, 1)])[0]
		var own: Color = LOOKS.get(asked, [Color(1, 1, 1)])[0]
		mult = Color(mult.r * alt.r / maxf(own.r, 0.05), mult.g * alt.g / maxf(own.g, 0.05), mult.b * alt.b / maxf(own.b, 0.05))
	if enabled and not entry.is_empty():
		var base: String = entry.get("dir", "materials/" + role)
		var albedo = texture(base.path_join(entry.get("albedo", "albedo.jpg")))
		if albedo != null:
			mat.albedo_texture = albedo
			mat.albedo_color = Color(1, 1, 1) if not (tint is Color) else (tint as Color).lerp(Color(1, 1, 1), 0.6)
			var normal = texture(base.path_join(entry.get("normal", "normal.jpg")), false)
			if normal != null:
				mat.normal_enabled = true
				mat.normal_texture = normal
			var rough = texture(base.path_join(entry.get("roughness", "roughness.jpg")), false)
			if rough != null:
				mat.roughness = 1.0
				mat.roughness_texture = rough
				mat.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
			var ao = texture(base.path_join(entry.get("ao", "ao.jpg")), false)
			if ao != null:
				mat.ao_enabled = true
				mat.ao_texture = ao
			if high_quality:
				var height = texture(base.path_join(entry.get("height", "height.jpg")), false)
				if height != null:
					mat.heightmap_enabled = true
					mat.heightmap_texture = height
					mat.heightmap_scale = 1.5
			var tile = float(entry.get("tile_m", 2.0)) * world_scale
			mat.uv1_triplanar = true
			mat.uv1_world_triplanar = true
			mat.uv1_scale = Vector3.ONE / maxf(tile, 0.05)
			mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	if mult != Color(1, 1, 1):
		mat.albedo_color = Color(mat.albedo_color.r * mult.r, mat.albedo_color.g * mult.g, mat.albedo_color.b * mult.b,
			mat.albedo_color.a)
	_materials[key] = mat
	return mat


func load_file_scene(path: String) -> Node3D:
	# A glTF/GLB from anywhere (an imported home's meshes), loaded at run time.
	return _load_scene(path)


func plain(color: Color, roughness: float = 0.7, metallic: float = 0.0) -> StandardMaterial3D:
	var key = "plain|%s|%s|%s" % [str(color), roughness, metallic]
	if _materials.has(key):
		return _materials[key]
	var mat = StandardMaterial3D.new()
	mat.albedo_color = color
	mat.roughness = roughness
	mat.metallic = metallic
	_materials[key] = mat
	return mat


func _load_scene(path: String) -> Node3D:
	var full = path if path.is_absolute_path() else dir.path_join(path)
	if not FileAccess.file_exists(full):
		return null
	var ext = full.get_extension().to_lower()
	var node: Node = null
	if ext == "gltf" or ext == "glb":
		var doc = GLTFDocument.new()
		var state = GLTFState.new()
		if doc.append_from_file(full, state) == OK:
			node = doc.generate_scene(state)
	elif ext == "fbx" and ClassDB.class_exists("FBXDocument"):
		var fdoc = ClassDB.instantiate("FBXDocument")
		var fstate = ClassDB.instantiate("FBXState")
		if fdoc.append_from_file(full, fstate) == OK:
			node = fdoc.generate_scene(fstate)
	if node == null:
		log_lines.append("assets: could not load " + full)
		return null
	if not (node is Node3D):
		var wrapper = Node3D.new()
		wrapper.add_child(node)
		node = wrapper
	return node


func model(role: String) -> Node3D:
	# A fresh copy of the fetched model for a role, or null (use a placeholder).
	if not enabled or role == "":
		return null
	if not _models.has(role):
		var entry: Dictionary = manifest.get("models", {}).get(role, {})
		_models[role] = _load_scene(entry["file"]) if entry.has("file") else null
	var proto = _models[role]
	if proto == null:
		return null
	return proto.duplicate()


func human(who: String) -> Node3D:
	# A realistic figure for a person or a being, if one was fetched or exported for it.
	if not enabled:
		return null
	var humans: Dictionary = manifest.get("humans", {})
	var entry: Dictionary = humans.get(who, humans.get("default", {}))
	if not entry.has("file"):
		return null
	var key = "human|" + str(entry["file"])
	if not _models.has(key):
		_models[key] = _load_scene(entry["file"])
	var proto = _models[key]
	return proto.duplicate() if proto != null else null


func sky_texture(role: String) -> Texture2D:
	var entry: Dictionary = manifest.get("hdri", {}).get(role, {})
	if not enabled or entry.is_empty():
		return null
	for key in ["ldr", "file"]:
		if entry.has(key):
			var tex = texture(entry[key])
			if tex != null:
				return tex
	return null


static func aabb_of(node: Node3D) -> AABB:
	# The bounds of every mesh under ``node``, in ``node``'s own space.
	var result = AABB()
	var first = true
	var stack: Array = [node]
	while not stack.is_empty():
		var n = stack.pop_back()
		if n is MeshInstance3D and n.mesh != null:
			var rel: Transform3D = node.global_transform.affine_inverse() * n.global_transform \
				if node.is_inside_tree() else _relative(node, n)
			var box: AABB = rel * n.mesh.get_aabb()
			result = box if first else result.merge(box)
			first = false
		for c in n.get_children():
			stack.append(c)
	return result


static func _relative(root: Node3D, n: Node3D) -> Transform3D:
	var t = Transform3D.IDENTITY
	var cur: Node = n
	while cur != null and cur != root:
		if cur is Node3D:
			t = (cur as Node3D).transform * t
		cur = cur.get_parent()
	return t


static func fit(node: Node3D, size: Vector3, keep_aspect: bool = true) -> void:
	# Scale and move ``node`` so its meshes fill a box of ``size`` (Godot axes) standing on
	# y = 0 and centred on the origin of its parent.
	var box = aabb_of(node)
	if box.size.x <= 0.0001 or box.size.y <= 0.0001:
		return
	var s = Vector3(size.x / box.size.x, size.y / box.size.y, size.z / maxf(box.size.z, 0.0001))
	if keep_aspect:
		var k = minf(minf(s.x, s.z), s.y)
		s = Vector3(k, k, k)
	node.scale = s
	var centre = box.get_center() * s
	node.position = Vector3(-centre.x, -box.position.y * s.y, -centre.z)
