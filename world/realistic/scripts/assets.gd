# Materials, models, a night sky and human figures. The house's own look is drawn here: a
# colour, roughness and pattern for every surface, and props.gd's furniture. Files of the
# owner's own (their textures, their home scan's, their models and figures) replace the
# matching ones when they are registered in assets/manifest.json (own_assets.py). Everything
# is loaded at run time (Image, GLTFDocument, FBXDocument), so the project needs no editor
# import step.
extends RefCounted

var dir = ""
var manifest: Dictionary = {}
var enabled = true
var high_quality = true
var _materials: Dictionary = {}
var _models: Dictionary = {}
var _textures: Dictionary = {}
var log_lines: Array = []
# The day's variation (scripts/house.gd): a role drawn with another material, and a
# colour shade per role; empty when the house is not varied.
var remap: Dictionary = {}
var role_shades: Dictionary = {}
# The house's own look (house.json "look.materials"): the role a surface is drawn with in this
# house (the designed house is Norwegian: its plaster is painted panelling, its wood floors
# pine, its render wooden cladding). The day's variation, when it swaps a role, comes first.
var house_look: Dictionary = {}

# The house's own look for each material role: colour, roughness, metallic.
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
	# Alternatives the house's variation swaps in (variation.json).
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
	# A Norwegian house (the designed house's look): painted panelling, pine floorboards, wooden
	# cladding painted red, white trim and fence; the frames, doors' posts and skirting ("trim").
	"wall_panel": [Color(0.93, 0.91, 0.86), 0.8, 0.0],
	"floor_pine": [Color(0.86, 0.66, 0.42), 0.5, 0.0],
	"wall_cladding": [Color(0.55, 0.13, 0.1), 0.85, 0.0],
	"trim": [Color(0.55, 0.38, 0.23), 0.6, 0.0],
	"trim_white": [Color(0.94, 0.94, 0.92), 0.5, 0.0],
	"fence_white": [Color(0.93, 0.93, 0.9), 0.7, 0.0],
	"snow": [Color(0.96, 0.975, 1.0), 0.7, 0.0],      # white with a soft sheen, a touch blue as snow is
	"roof_dark": [Color(0.17, 0.17, 0.18), 0.6, 0.0],
}

# The house's own patterns: drawn here unless the owner registered a texture for the role,
# so the surfaces read as boards and cladding (a near-white texture the role's colour
# multiplies, mapped in world space like a texture). [pattern, metres one repeat covers]
const PATTERNS := {"wall_panel": ["panel", 2.0], "floor_pine": ["floorboards", 2.4], "wall_cladding": ["cladding", 2.0]}


## Reads the owner's manifest (assets/manifest.json) unless --placeholders turned their
## files off, and notes what it found for the log. ``quality_high`` lets materials use the
## owner's height maps.
func setup(assets_dir: String, use_assets: bool, quality_high: bool) -> void:
	dir = assets_dir
	enabled = use_assets
	high_quality = quality_high
	var path = dir.path_join("manifest.json")
	if enabled and FileAccess.file_exists(path):
		var parsed = JSON.parse_string(FileAccess.get_file_as_string(path))
		if typeof(parsed) == TYPE_DICTIONARY:
			manifest = parsed
			log_lines.append("assets: your own files: %d materials, %d models, %d figures, %d skies" % [
				manifest.get("materials", {}).size(), manifest.get("models", {}).size(),
				manifest.get("humans", {}).size(), manifest.get("hdri", {}).size()])
	if not enabled:
		log_lines.append("assets: the house's own look (--placeholders: files of your own are not used)")
	elif manifest.is_empty():
		log_lines.append("assets: the house's own look (no files of your own registered: own_assets.py)")


## The loaded prototypes live outside the tree; free them when the world closes.
func free_all() -> void:
	for proto in _models.values():
		if proto != null and is_instance_valid(proto):
			proto.free()
	_models.clear()


## Whether the owner registered any files of their own.
func has_any() -> bool:
	return not manifest.is_empty()


## An image file (relative to the assets folder, or absolute) as a mipmapped texture, loaded
## once and kept; null when there is no such file. ``srgb`` false (normal, roughness, AO and
## height maps) keeps the data linear.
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


## A PBR material for a role ("floor_wood", "wall_plaster", ...), mapped triplanar in world
## space so no geometry needs UVs. ``tint`` overrides the role's own colour; ``shade``
## (and the day's shade for the role) multiplies the colour; the day's variation may draw
## the role with another material (``remap``).
##
## Materials are made once for each role, tint, scale and shade, and shared.
func material(asked: String, tint = null, world_scale: float = 1.0, shade = null) -> Material:
	var role: String = remap.get(asked, house_look.get(asked, asked))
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
		# No texture of the owner's for the alternative: the role's own texture, coloured like the alternative.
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
	if mat.albedo_texture == null and PATTERNS.has(role):
		var pattern: Array = PATTERNS[role]
		mat.albedo_texture = pattern_texture(str(pattern[0]))
		mat.uv1_triplanar = true
		mat.uv1_world_triplanar = true
		mat.uv1_scale = Vector3.ONE / (float(pattern[1]) * world_scale)
		mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	if mult != Color(1, 1, 1):
		mat.albedo_color = Color(mat.albedo_color.r * mult.r, mat.albedo_color.g * mult.g, mat.albedo_color.b * mult.b,
			mat.albedo_color.a)
	_materials[key] = mat
	return mat


## A surface's own grain, made here once (no files): "panel" (painted tongue-and-groove
## boards, 12.5 cm), "floorboards" (pine boards, 15 cm, with joints, grain and knots),
## "cladding" (wide boards with battens over the joints, as Norwegian houses are clad).
##
## The patterns are grey: the role's colour multiplies them.
func pattern_texture(kind: String) -> Texture2D:
	var key := "pattern|" + kind
	if _textures.has(key):
		return _textures[key]
	var n := 512
	var img := Image.create(n, n, false, Image.FORMAT_RGB8)
	var rng := RandomNumberGenerator.new()
	rng.seed = hash(kind)
	var grey := func(v: float) -> Color: return Color(v, v, v)
	match kind:
		"panel":
			img.fill(grey.call(0.97))
			for b in 16:
				var x := b * 32
				img.fill_rect(Rect2i(x + 2, 0, 30, n), grey.call(0.95 + rng.randf() * 0.04))
				img.fill_rect(Rect2i(x, 0, 2, n), grey.call(0.62))            # the groove's shadow
				img.fill_rect(Rect2i(x + 2, 0, 1, n), grey.call(0.86))
		"floorboards":
			for b in 16:
				var x := b * 32
				var joints := [rng.randi_range(0, n - 1)]
				if rng.randf() < 0.6:
					joints.append(posmod(int(joints[0]) + rng.randi_range(170, 340), n))
				var cuts: Array = joints.duplicate()
				cuts.sort()
				var lengths := cuts.size()
				for k in lengths:
					var y0: int = cuts[k]
					var y1: int = cuts[(k + 1) % lengths] if k + 1 < lengths else cuts[0] + n
					var tone := 0.84 + rng.randf() * 0.14
					for y in [y0, y0 - n]:
						img.fill_rect(Rect2i(x, int(y), 32, y1 - y0), grey.call(tone))
					for _g in 7:                                                    # grain along the board
						var gx := x + rng.randi_range(2, 29)
						var gtone := tone + rng.randf_range(-0.08, 0.05)
						for y in [y0, y0 - n]:
							img.fill_rect(Rect2i(gx, int(y), 1, y1 - y0), grey.call(gtone))
					if rng.randf() < 0.5:                                           # a knot
						var ky := posmod(y0 + rng.randi_range(20, maxi(21, y1 - y0 - 20)), n)
						var kx := x + rng.randi_range(6, 22)
						img.fill_rect(Rect2i(kx, ky, 5, 7), grey.call(tone * 0.62))
						img.fill_rect(Rect2i(kx + 1, ky + 1, 3, 5), grey.call(tone * 0.5))
				for y in joints:
					img.fill_rect(Rect2i(x, int(y), 32, 1), grey.call(0.5))
				img.fill_rect(Rect2i(x, 0, 1, n), grey.call(0.55))               # the gap between boards
		"cladding":
			for b in 8:
				var x := b * 64
				var tone := 0.9 + rng.randf() * 0.06
				img.fill_rect(Rect2i(x, 0, 64, n), grey.call(tone))
				for _g in 6:
					img.fill_rect(Rect2i(x + rng.randi_range(16, 60), 0, 1, n), grey.call(tone - rng.randf_range(0.02, 0.07)))
				img.fill_rect(Rect2i(x, 0, 12, n), grey.call(1.0))               # the batten over the joint
				img.fill_rect(Rect2i(x + 12, 0, 3, n), grey.call(0.55))          # its shadow on the board
				img.fill_rect(Rect2i(x, 0, 1, n), grey.call(0.7))
		_:
			img.fill(grey.call(1.0))
	img.generate_mipmaps()
	var tex := ImageTexture.create_from_image(img)
	_textures[key] = tex
	return tex


## A glTF/GLB from anywhere (an imported home's meshes), loaded at run time.
func load_file_scene(path: String) -> Node3D:
	return _load_scene(path)


## A plain material of one colour, made once and shared.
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


## A glTF, GLB or (where this Godot has FBXDocument) FBX file loaded at run time as a
## Node3D; null, with a line in the log, when it cannot be loaded.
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


## A fresh copy of the owner's model for a role, or null (props.gd draws the piece).
##
## Each file is loaded once; every use gets its own copy.
func model(role: String) -> Node3D:
	if not enabled or role == "":
		return null
	if not _models.has(role):
		var entry: Dictionary = manifest.get("models", {}).get(role, {})
		_models[role] = _load_scene(entry["file"]) if entry.has("file") else null
	var proto = _models[role]
	if proto == null:
		return null
	return proto.duplicate()


## The owner's own figure for a person or a being, if they registered one for it.
##
## The owner's "default" figure stands in for anyone without one of their own.
func human(who: String) -> Node3D:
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


## The owner's own sky for a role (the "night" sky, say), as a texture; null when they
## registered none.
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


## The bounds of every mesh under ``node``, in ``node``'s own space.
static func aabb_of(node: Node3D) -> AABB:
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


## Scale and move ``node`` so its meshes fill a box of ``size`` (Godot axes) standing on
## y = 0 and centred on the origin of its parent.
##
## ``keep_aspect`` (the default) scales it evenly, to the largest size that fits.
static func fit(node: Node3D, size: Vector3, keep_aspect: bool = true) -> void:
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
