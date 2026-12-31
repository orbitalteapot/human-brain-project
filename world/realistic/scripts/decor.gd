# What makes the designed house look lived in: curtains, rugs, pictures, wall cupboards, plants
# on the sills. It is only drawn: nothing here has a collision shape, an id or a place in the
# observations, so walking, sight lines and the reference world are as they were. What stands out
# from a wall is above head height or over furniture nobody can walk through; the rest lies flat.
# The list is data (data/decor.json); an imported home has none.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Props = preload("res://scripts/props.gd")
const FILE := "res://data/decor.json"
const NEAR := 12.0                # metres: decor is drawn within this of the eye

var layout
var assets
var root: Node3D


## Draws the furnishings of data/decor.json into ``parent`` for the designed house (and the small
## one, its first rooms: an item in a room the house has not is left out); returns how many. At a
## low quality (``fine`` false) the pictures, plants and wall shelves are left out, and every item
## is drawn only within ``NEAR`` metres of the eye that looks.
func dress(parent: Node3D, the_layout, the_assets, hung: Dictionary, fine: bool = true) -> int:
	if not (the_layout.name in ["designed", "small"]) or the_layout.data.has("scan_mesh"):
		return 0
	var parsed = JSON.parse_string(FileAccess.get_file_as_string(FILE))
	if typeof(parsed) != TYPE_DICTIONARY:
		return 0
	layout = the_layout
	assets = the_assets
	root = Node3D.new()
	root.name = "Decor"
	parent.add_child(root)
	var n := 0
	for item in parsed.get("items", []):
		var inside: Vector2 = C.v2(item["at"]) + C.v2(item.get("into", [0.0, 0.0])) * 0.3
		if layout.zone_at(inside) == "away":
			continue                                  # a room this house has not
		var kind := str(item.get("kind", ""))
		if not fine and kind in ["picture", "plant", "shelf"]:
			continue
		match kind:
			"rug": _rug(item)
			"picture": _picture(item)
			"curtains":
				if hung.has(str(item["window"])) or not layout.windows.has(str(item["window"])):
					continue                          # the day's own curtains hang there, or no such window
				_curtains(item)
			"cupboards": _cupboards(item)
			"tiles": _tiles(item)
			"hood": _hood(item)
			"shelf": _wall_shelf(item)
			"plant": _plant(item)
			_: continue
		n += 1
	for mi in root.find_children("*", "GeometryInstance3D", true, false):
		mi.visibility_range_end = NEAR                # drawn only near the eye that looks
		mi.visibility_range_end_margin = 1.0
	return n


func _color(value) -> Color:
	return C.color_of(value)


## A node on a wall: ``at`` is the point on the wall's line, ``into`` the way the room lies (a unit
## vector on the plan). Its +z points into the room, its origin is on the wall's surface.
func _on_wall(item: Dictionary) -> Node3D:
	var at := C.v2(item["at"])
	var into := C.v2(item["into"])
	var node := Node3D.new()
	var p: Vector2 = at + into * (layout.wall_thickness * 0.5 + 0.012)
	node.position = C.p2g(p.x, p.y, float(item.get("z", 1.5)))
	node.rotation.y = into.angle() + PI / 2.0
	root.add_child(node)
	return node


## A rug on the floor: a thin woven slab of the item's size, where the item says.
func _rug(item: Dictionary) -> void:
	var size := C.v2(item["size"])
	var at := C.v2(item["at"])
	var mat := StandardMaterial3D.new()
	mat.albedo_texture = _woven(item)
	mat.roughness = 1.0
	mat.metallic_specular = 0.1
	var mi: MeshInstance3D
	if bool(item.get("round", false)):
		mi = Props.cyl(size.x * 0.5, 0.008, mat, C.p2g(at.x, at.y, 0.004), root)
	else:
		var top := PlaneMesh.new()
		top.size = Vector2(size.x, size.y)
		mi = Props.mesh(top, mat, C.p2g(at.x, at.y, 0.008), root)
		Props.box(Vector3(size.x, 0.007, size.y), assets.plain(_color(item["colors"][0]), 1.0), C.p2g(at.x, at.y, 0.0035), root)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


## A woven rug: stripes across its length inside a border, each thread a little lighter or darker.
func _woven(item: Dictionary) -> ImageTexture:
	var colors: Array = item["colors"].map(func(c): return _color(c))
	var size := C.v2(item["size"])
	var w := 256
	var h := maxi(32, int(256.0 * size.y / size.x))
	var image := Image.create(w, h, true, Image.FORMAT_RGB8)
	var rng := RandomNumberGenerator.new()
	rng.seed = int(item.get("seed", 1))
	var along := w >= h
	var stripes := int(item.get("stripes", 9))
	var bands := []
	for i in stripes:
		bands.append(colors[0] if i % 2 == 0 else colors[1 + (i / 2) % maxi(colors.size() - 1, 1)])
	for y in h:
		for x in w:
			var t := float(x) / w if along else float(y) / h
			var edge := mini(mini(x, w - 1 - x), mini(y, h - 1 - y))
			var c: Color = colors[-1] if edge < 9 and edge > 4 else (colors[0] if edge <= 4 else bands[int(t * stripes)])
			var weave := 0.05 * (1.0 if (x + y) % 2 == 0 else -1.0) + rng.randf_range(-0.04, 0.04)
			image.set_pixel(x, y, Color(c.r + weave, c.g + weave, c.b + weave).clamp())
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


## A framed picture on a wall: its frame, its canvas and what is painted on it.
func _picture(item: Dictionary) -> void:
	var size := C.v2(item["size"])
	var node := _on_wall(item)
	var frame = assets.plain(_color(item.get("frame", [0.16, 0.12, 0.09])), 0.5)
	var bar := 0.03
	for s in [-1.0, 1.0]:
		Props.box(Vector3(size.x + bar * 2.0, bar, 0.025), frame, Vector3(0, s * (size.y + bar) * 0.5, 0.0125), node)
		Props.box(Vector3(bar, size.y, 0.025), frame, Vector3(s * (size.x + bar) * 0.5, 0, 0.0125), node)
	var mount := float(item.get("mount", 0.05))
	Props.box(Vector3(size.x, size.y, 0.008), assets.plain(Color(0.93, 0.91, 0.86), 0.9), Vector3(0, 0, 0.005), node)
	var mat := StandardMaterial3D.new()
	mat.albedo_texture = _painted(int(item.get("seed", 1)), size.x / size.y)
	mat.roughness = 0.85
	Props.box(Vector3(size.x - mount * 2.0, size.y - mount * 2.0, 0.004), mat, Vector3(0, 0, 0.011), node)


## A painted landscape: sky, ridges paler the farther they are, water below, or a meadow.
func _painted(seed_: int, aspect: float) -> ImageTexture:
	var h := 160
	var w := int(h * aspect)
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_
	var noise := FastNoiseLite.new()
	noise.seed = seed_
	noise.frequency = 0.012
	noise.fractal_octaves = 4
	var dusk := rng.randf()
	var high := Color(0.36, 0.52, 0.7).lerp(Color(0.45, 0.42, 0.6), dusk)
	var low := Color(0.86, 0.88, 0.86).lerp(Color(0.95, 0.72, 0.5), dusk)
	var near := Color(0.16, 0.26, 0.2).lerp(Color(0.2, 0.2, 0.3), dusk)
	var shore := rng.randf_range(0.66, 0.76)
	var image := Image.create(w, h, true, Image.FORMAT_RGB8)
	for x in w:
		var ridges := []
		for r in 3:
			ridges.append(0.3 + 0.12 * r - 0.28 * (0.5 + noise.get_noise_2d(x * (1.0 + 0.4 * r), 300.0 * r)) * (1.0 - 0.2 * r))
		for y in h:
			var v := float(y) / h
			var c := high.lerp(low, clampf(v / shore, 0.0, 1.0))
			if v < shore:
				for r in 3:
					if v > float(ridges[r]) + 0.12:
						c = low.lerp(near, 0.35 + 0.3 * r)
						if r == 0 and v < float(ridges[0]) + 0.17:
							c = Color(0.93, 0.94, 0.96)            # snow on the far tops
			else:
				c = low.lerp(high, 0.35 + 0.5 * (v - shore) / (1.0 - shore)) * 0.92
				c = c.lerp(near, 0.35 * clampf(1.0 - (v - shore) * 9.0, 0.0, 1.0))
			var brush := 0.05 * noise.get_noise_2d(x * 9.0, y * 26.0) + rng.randf_range(-0.012, 0.012)
			image.set_pixel(x, y, Color(c.r + brush, c.g + brush, c.b + brush).clamp())
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


## Curtains drawn back at both sides of a window, in folds, on a rod.
func _curtains(item: Dictionary) -> void:
	var node := _on_wall(item)
	node.position.y = 0.0
	var wide := float(item["width"])
	var top := minf(float(layout.window_top) + 0.14, float(layout.wall_height) - 0.08)
	var bottom := float(layout.window_sill) - 0.22
	var cloth := StandardMaterial3D.new()
	cloth.albedo_color = _color(item["color"])
	cloth.roughness = 1.0
	cloth.metallic_specular = 0.15
	cloth.backlight_enabled = true
	cloth.backlight = _color(item["color"]) * 0.35
	Props.cyl(0.012, wide + 0.7, assets.material("metal"), Vector3(0, top + 0.02, 0.1), node, -1.0, Vector3(0, 0, PI / 2.0))
	for side in [-1.0, 1.0]:
		Props.sphere(0.022, assets.material("metal"), Vector3(side * (wide * 0.5 + 0.35), top + 0.02, 0.1), node)
		for i in 7:                                            # the folds, from the outer edge in
			var x: float = side * (wide * 0.5 + 0.29 - i * 0.055)
			var fold := Props.cyl(0.036, top - bottom, cloth, Vector3(x, (top + bottom) * 0.5, 0.1 + (0.012 if i % 2 == 0 else -0.012)), node, 0.03)
			fold.scale = Vector3(1.0, 1.0, 0.7)


## Wall cupboards: a carcass with doors and handles.
func _cupboards(item: Dictionary) -> void:
	var node := _on_wall(item)
	var wide := float(item["width"])
	var high := float(item.get("height", 0.7))
	var deep := float(item.get("depth", 0.34))
	var front = assets.plain(_color(item["color"]), 0.45)
	Props.box(Vector3(wide, high, deep), assets.plain(_color(item["color"]).darkened(0.12), 0.6), Vector3(0, 0, deep * 0.5), node)
	var doors := maxi(1, int(round(wide / 0.48)))
	var each := wide / doors
	for i in doors:
		var x := -wide * 0.5 + (i + 0.5) * each
		Props.box(Vector3(each - 0.008, high - 0.008, 0.018), front, Vector3(x, 0, deep + 0.009), node)
		for s in [-1.0, 1.0]:                                  # a frame round a sunk panel
			Props.box(Vector3(each - 0.02, 0.05, 0.008), front, Vector3(x, s * (high * 0.5 - 0.035), deep + 0.022), node)
			Props.box(Vector3(0.05, high - 0.02, 0.008), front, Vector3(x + s * (each * 0.5 - 0.035), 0, deep + 0.022), node)
		var hx := x + (each * 0.5 - 0.035) * (1.0 if i % 2 == 0 else -1.0)
		Props.cyl(0.006, 0.12, assets.material("metal"), Vector3(hx, -high * 0.5 + 0.14, deep + 0.04), node)


## Glazed tiles on the wall between the worktop and the cupboards.
func _tiles(item: Dictionary) -> void:
	var node := _on_wall(item)
	var size := C.v2(item["size"])
	var tile := float(item.get("tile", 0.12))
	var image := Image.create(64, 64, true, Image.FORMAT_RGB8)
	var glaze := _color(item["color"])
	image.fill(glaze)
	for i in 64:
		for k in 2:
			image.set_pixel(i, k, Color(0.72, 0.7, 0.66))
			image.set_pixel(k, i, Color(0.72, 0.7, 0.66))
	image.generate_mipmaps()
	var mat := StandardMaterial3D.new()
	mat.albedo_texture = ImageTexture.create_from_image(image)
	mat.roughness = 0.22
	mat.uv1_scale = Vector3(size.x / tile, size.y / tile, 1.0)
	mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	var q := QuadMesh.new()
	q.size = size
	Props.mesh(q, mat, Vector3(0, 0, 0.006), node)


## A cooker hood on the wall over the stove, with its duct up to the ceiling.
func _hood(item: Dictionary) -> void:
	var node := _on_wall(item)
	var wide := float(item.get("width", 0.8))
	var steel = assets.plain(Color(0.72, 0.73, 0.74), 0.35, 0.8)
	Props.box(Vector3(wide, 0.07, 0.48), steel, Vector3(0, 0, 0.24), node)
	Props.box(Vector3(wide * 0.62, 0.1, 0.36), steel, Vector3(0, 0.085, 0.18), node)
	var up: float = float(layout.wall_height) - float(item.get("z", 1.6)) - 0.135
	Props.box(Vector3(0.26, up, 0.24), steel, Vector3(0, 0.135 + up * 0.5, 0.12), node)


## A wall shelf with books and a small pot on it.
func _wall_shelf(item: Dictionary) -> void:
	var node := _on_wall(item)
	var wide := float(item["width"])
	Props.box(Vector3(wide, 0.025, 0.2), assets.material("trim"), Vector3(0, 0, 0.1), node)
	var rng := RandomNumberGenerator.new()
	rng.seed = int(item.get("seed", 3))
	var x := -wide * 0.5 + 0.05
	while x < wide * 0.5 - 0.3:
		var thick := rng.randf_range(0.018, 0.045)
		var high := rng.randf_range(0.17, 0.25)
		var c := Color.from_hsv(rng.randf(), rng.randf_range(0.25, 0.6), rng.randf_range(0.25, 0.65))
		Props.box(Vector3(thick, high, 0.14), assets.plain(c, 0.8), Vector3(x + thick * 0.5, 0.0125 + high * 0.5, 0.09), node)
		x += thick + 0.002
	_leaves(node, Vector3(wide * 0.5 - 0.14, 0.0125, 0.1), 0.8, rng)


func _plant(item: Dictionary) -> void:
	var node := Node3D.new()
	var at := C.v2(item["at"])
	node.position = C.p2g(at.x, at.y, float(item["z"]))
	root.add_child(node)
	var rng := RandomNumberGenerator.new()
	rng.seed = int(item.get("seed", 5))
	_leaves(node, Vector3.ZERO, float(item.get("size", 1.0)), rng)


## A pot plant standing at ``at``: a clay pot, its soil, and leaves bending outwards.
func _leaves(node: Node3D, at: Vector3, size: float, rng: RandomNumberGenerator) -> void:
	var pot := Node3D.new()
	pot.position = at
	pot.scale = Vector3.ONE * size
	node.add_child(pot)
	Props.cyl(0.045, 0.1, assets.plain(Color(0.66, 0.36, 0.25), 0.9), Vector3(0, 0.05, 0), pot, 0.062)
	Props.cyl(0.056, 0.004, assets.plain(Color(0.16, 0.11, 0.08), 1.0), Vector3(0, 0.1, 0), pot)
	var green := Color.from_hsv(rng.randf_range(0.27, 0.36), rng.randf_range(0.5, 0.7), rng.randf_range(0.3, 0.45))
	for i in 16:
		var stem := Node3D.new()
		stem.position = Vector3(0, 0.1, 0)
		stem.rotation = Vector3(rng.randf_range(0.15, 0.95), 0, 0)
		var turn := Node3D.new()
		turn.rotation.y = i * 2.4 + rng.randf_range(-0.2, 0.2)
		pot.add_child(turn)
		turn.add_child(stem)
		var long := rng.randf_range(0.1, 0.2)
		var leaf := Props.sphere(0.5, assets.plain(green.lightened(rng.randf_range(0.0, 0.18)), 0.65), Vector3(0, long * 0.5, 0), stem)
		leaf.scale = Vector3(0.035, long, 0.007)
