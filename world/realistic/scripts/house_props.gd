# The large house's own furniture, things and garden, drawn in the house's built-in look (no files
# of any kind): the piano and the drum, the toy chest, wardrobe, sideboard and bookcases, the
# armchair and beanbag, the sauna, the workshop, and outdoors the swing, sandbox, vegetable patch,
# flower beds, bird feeder, rain barrel, mailbox and woodpile; the small things in them; and the
# garden round the house (the terrace, paths, hedges, bushes, flowers, stepping stones, and beyond
# the fence the forest edge and the hills). props.gd calls ``furniture`` and ``thing`` for a kind
# it does not draw itself; builder.gd calls ``garden``.
#
# Cheap on any PC: a piece's small parts and the garden's details are drawn only near the eye
# (``visibility_range_end``: each eye, each camera, its own), the flowers and stones only at a
# quality above low, and nothing here casts a shadow but the large pieces.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const P = preload("res://scripts/props.gd")

const NEAR := 10.0                # metres: small parts drawn within this of the eye
const FAR := 40.0                 # the garden's bushes and beds


## Hides ``mi`` beyond ``end`` metres from whichever camera draws it, and keeps it out of shadows.
static func near(mi: GeometryInstance3D, end: float = NEAR) -> GeometryInstance3D:
	mi.visibility_range_end = end
	mi.visibility_range_end_margin = 1.0
	mi.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_DISABLED
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	return mi


## Hides every shape under ``node`` beyond ``end`` metres from the eye that draws it (each eye,
## each camera, its own), unless it has a range of its own; a part smaller than ``small`` metres
## every way casts no shadow (its shadow is a few pixels, and each caster is drawn again for
## every shadow it falls in).
static func lod(node: Node, end: float, small: float = 0.3) -> void:
	for mi in node.find_children("*", "GeometryInstance3D", true, false):
		if mi.visibility_range_end == 0.0:
			mi.visibility_range_end = end
			mi.visibility_range_end_margin = 1.0
		if mi is MeshInstance3D and mi.mesh != null:
			var size: Vector3 = mi.mesh.get_aabb().size * mi.scale.abs()
			if maxf(size.x, maxf(size.y, size.z)) < small:
				mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


## One draw for many copies of a mesh: a MultiMeshInstance3D of ``m`` at each transform, each in
## its own colour (``base`` where none is given), drawn only within ``end`` metres of the eye (0:
## at any distance), casting no shadow.
static func many(parent: Node3D, m: Mesh, base: Color, roughness: float, transforms: Array, colors: Array = [],
		end: float = NEAR) -> MultiMeshInstance3D:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	mm.mesh = m
	mm.instance_count = transforms.size()
	for i in transforms.size():
		mm.set_instance_transform(i, transforms[i])
		mm.set_instance_color(i, colors[i] if i < colors.size() else base)
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mat.roughness = roughness
	var mi := MultiMeshInstance3D.new()
	mi.multimesh = mm
	mi.material_override = mat
	parent.add_child(mi)
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if end > 0.0:
		near(mi, end)
	return mi


## A unit box, cylinder, cone or sphere (``kind``) for ``many``, scaled by each copy's transform.
static func unit(kind: String) -> Mesh:
	match kind:
		"cylinder":
			var c := CylinderMesh.new()
			c.top_radius = 0.5
			c.bottom_radius = 0.5
			c.height = 1.0
			c.radial_segments = 10
			return c
		"cone":
			var k := CylinderMesh.new()
			k.top_radius = 0.0
			k.bottom_radius = 0.5
			k.height = 1.0
			k.radial_segments = 8
			return k
		"sphere":
			var s := SphereMesh.new()
			s.radius = 0.5
			s.height = 1.0
			s.radial_segments = 10
			s.rings = 6
			return s
	var b := BoxMesh.new()
	b.size = Vector3.ONE
	return b


## A transform for ``many``: a unit shape scaled to ``size``, turned by ``basis``, at ``at``.
static func placed(at: Vector3, size: Vector3, basis: Basis = Basis.IDENTITY) -> Transform3D:
	return Transform3D(basis * Basis.from_scale(size), at)


## Draws a piece of furniture of a kind props.gd does not know, under ``root`` (its footprint
## centre, already turned to its facing: the front towards +z). False for a kind not drawn here.
static func furniture(kind: String, root: Node3D, furn: Dictionary, w: float, d: float, top: float, assets) -> bool:
	var col := C.color_of(furn.get("color", [0.5, 0.4, 0.3]))
	var wood = assets.material("wood")
	var dark = assets.material("wood_dark")
	var metal = assets.material("metal")
	match kind:
		"piano":
			var black = assets.plain(col, 0.25, 0.1)
			P.box(Vector3(w, top - 0.3, d), black, Vector3(0, 0.3 + (top - 0.3) * 0.5, -0.02), root)
			P.box(Vector3(w, 0.06, d + 0.18), black, Vector3(0, 0.72, 0.09), root)
			P.box(Vector3(w - 0.12, 0.02, 0.15), assets.plain(Color(0.96, 0.95, 0.9), 0.3), Vector3(0, 0.76, d * 0.5 + 0.07), root)
			var keys := []
			for k in 18:                                       # the black keys
				if k % 7 not in [2, 6]:
					keys.append(placed(Vector3(-w * 0.45 + k * w * 0.05, 0.78, d * 0.5 + 0.04), Vector3(0.025, 0.015, 0.09)))
			many(root, unit("box"), col, 0.25, keys)
			for sx in [-1.0, 1.0]:
				P.box(Vector3(0.06, 0.3, 0.12), black, Vector3(sx * (w * 0.5 - 0.05), 0.15, d * 0.5 + 0.05), root)
			P.box(Vector3(w, 0.3, d * 0.5), black, Vector3(0, 0.15, -d * 0.25), root)                 # its foot
			P.box(Vector3(0.8, 0.05, 0.35), black, Vector3(0, 0.46, d * 0.5 + 0.55), root)          # the bench
			for sx in [-1.0, 1.0]:
				near(P.box(Vector3(0.04, 0.44, 0.3), black, Vector3(sx * 0.36, 0.22, d * 0.5 + 0.55), root))
		"drum":
			var shell := P.cyl(minf(w, d) * 0.45, top - 0.1, assets.plain(col, 0.35, 0.2), Vector3(0, (top - 0.1) * 0.5 + 0.1, 0), root)
			shell.name = "drum"
			P.cyl(minf(w, d) * 0.44, 0.01, assets.plain(Color(0.95, 0.93, 0.86), 0.6), Vector3(0, top + 0.005, 0), root)
			near(P.cyl(minf(w, d) * 0.46, 0.03, metal, Vector3(0, top - 0.02, 0), root))
			near(P.cyl(0.012, 0.35, wood, Vector3(0.1, top + 0.03, 0.05), root, -1.0, Vector3(0, 0, PI / 2.2)))
		"toy chest", "sideboard", "wardrobe", "bookcase", "workbench", "sauna bench", "laundry basket":
			_cabinet(kind, root, col, w, d, top, assets)
		"armchair", "beanbag":
			var fabric = assets.plain(col, 0.9)
			if kind == "beanbag":
				P.sphere(minf(w, d) * 0.5, fabric, Vector3(0, top * 0.5, 0), root, Vector3(1.0, top / minf(w, d), 1.0))
			else:
				P.box(Vector3(w, 0.42, d), fabric, Vector3(0, 0.21, 0), root)
				P.box(Vector3(w, top - 0.42, 0.18), fabric, Vector3(0, 0.42 + (top - 0.42) * 0.5, -d * 0.5 + 0.09), root)
				for sx in [-1.0, 1.0]:
					P.box(Vector3(0.14, 0.2, d), fabric, Vector3(sx * (w * 0.5 - 0.07), 0.52, 0), root)
		"sauna stove":
			P.box(Vector3(w, top - 0.2, d), assets.plain(col, 0.5, 0.4), Vector3(0, (top - 0.2) * 0.5, 0), root)
			for k in 7:                                        # the stones on top
				near(P.sphere(0.07, assets.plain(Color(0.4, 0.4, 0.42), 0.9),
					Vector3(-w * 0.3 + (k % 3) * w * 0.3, top - 0.12, -d * 0.2 + (k / 3) * d * 0.2), root))
		"woodpile":
			var logs := []
			var shades := []
			for row in int(top / 0.18):
				for k in int(w / 0.2):
					logs.append(placed(Vector3(-w * 0.5 + 0.1 + k * 0.2, 0.09 + row * 0.17, 0), Vector3(0.17, d - 0.04, 0.17),
						Basis(Vector3.RIGHT, PI / 2.0)))
					shades.append(col.lightened(0.08 * ((row + k) % 3)))
			many(root, unit("cylinder"), col, 0.95, logs, shades, 30.0)
			P.box(Vector3(w + 0.1, 0.04, d + 0.1), dark, Vector3(0, top + 0.1, 0), root)
		"swing":
			for sx in [-1.0, 1.0]:
				P.cyl(0.05, top, wood, Vector3(sx * w * 0.5, top * 0.5, 0), root)
			P.cyl(0.05, w + 0.1, wood, Vector3(0, top, 0), root, -1.0, Vector3(0, 0, PI / 2.0))
			for sx in [-1.0, 1.0]:
				near(P.cyl(0.008, top - 0.45, assets.plain(Color(0.7, 0.65, 0.55), 0.9), Vector3(sx * 0.22, (top + 0.45) * 0.5, 0.35), root), 25.0)
			var seat := P.box(Vector3(0.55, 0.04, 0.22), assets.plain(col, 0.6), Vector3(0, 0.45, 0.35), root)
			seat.name = "seat"
		"sandbox":
			for sz in [-1.0, 1.0]:
				P.box(Vector3(w, top, 0.06), wood, Vector3(0, top * 0.5, sz * (d * 0.5 - 0.03)), root)
				P.box(Vector3(0.06, top, d), wood, Vector3(sz * (w * 0.5 - 0.03), top * 0.5, 0), root)
			P.box(Vector3(w - 0.12, top - 0.06, d - 0.12), assets.plain(col, 1.0), Vector3(0, (top - 0.06) * 0.5, 0), root)
			near(P.sphere(0.12, assets.plain(col.darkened(0.1), 1.0), Vector3(0.3, top, 0.2), root, Vector3(1, 0.7, 1)))
		"vegetable patch", "flower bed":
			P.box(Vector3(w, top, d), assets.plain(col, 1.0), Vector3(0, top * 0.5, 0), root)
			var snow_cap := P.box(Vector3(w + 0.04, 0.06, d + 0.04), assets.plain(Color(0.93, 0.94, 0.97), 0.9),
				Vector3(0, top + 0.03, 0), root)              # the snow lying on it (``season``)
			snow_cap.name = "bed_snow"
			snow_cap.visible = false
			var rows := maxi(1, int(minf(w, d) / 0.45))
			var along_x := w >= d
			var bloom := [Color(0.9, 0.25, 0.3), Color(0.95, 0.8, 0.2), Color(0.6, 0.35, 0.8), Color(0.95, 0.95, 0.9)]
			var plants := []
			var flowers := []
			var colours := []
			for r in rows:
				for k in int(maxf(w, d) / 0.3):
					var u := -maxf(w, d) * 0.5 + 0.15 + k * 0.3
					var v := -minf(w, d) * 0.5 + (r + 0.5) * minf(w, d) / rows
					var at := Vector3(u, top + 0.08, v) if along_x else Vector3(v, top + 0.08, u)
					plants.append(placed(at, Vector3(0.22, 0.18, 0.22)))
					flowers.append(placed(at + Vector3(0, 0.1, 0), Vector3(0.1, 0.1, 0.1)))
					colours.append(bloom[(k + r) % bloom.size()])
			many(root, unit("sphere"), Color(0.22, 0.42, 0.16), 0.8, plants, [], 30.0).name = "plants"
			if kind == "flower bed":
				many(root, unit("sphere"), Color.WHITE, 0.6, flowers, colours, 22.0).name = "flowers"
		"bird feeder":
			P.cyl(0.03, top, wood, Vector3(0, top * 0.5, 0), root)
			P.box(Vector3(0.45, 0.03, 0.45), wood, Vector3(0, top, 0), root)
			for sz in [-1.0, 1.0]:
				var slope := P.box(Vector3(0.5, 0.03, 0.34), dark, Vector3(0, top + 0.28, sz * 0.1), root)
				slope.rotation.x = sz * 0.5
			var seed_ := near(P.box(Vector3(0.36, 0.03, 0.36), assets.plain(Color(0.8, 0.7, 0.45), 1.0), Vector3(0, top + 0.03, 0), root))
			seed_.name = "seed"
		"rain barrel":
			P.cyl(minf(w, d) * 0.5, top, assets.plain(col, 0.5), Vector3(0, top * 0.5, 0), root, minf(w, d) * 0.45)
			for k in 2:
				near(P.cyl(minf(w, d) * 0.51, 0.04, metal, Vector3(0, top * (0.25 + 0.5 * k), 0), root))
			P.cyl(minf(w, d) * 0.47, 0.01, assets.plain(Color(0.3, 0.38, 0.42), 0.05, 0.2), Vector3(0, top - 0.05, 0), root)
		"mailbox":
			P.cyl(0.04, top - 0.3, wood, Vector3(0, (top - 0.3) * 0.5, 0), root)
			P.box(Vector3(w, 0.3, d), assets.plain(col, 0.4, 0.2), Vector3(0, top - 0.15, 0), root)
			near(P.box(Vector3(w * 0.7, 0.03, 0.02), assets.plain(Color(0.1, 0.1, 0.1), 0.5), Vector3(0, top - 0.08, d * 0.5 + 0.01), root))
		_:
			return false
	return true


## The chairs at a table with places to sit (its ``seat`` and ``seats``): each a chair at its place,
## its back away from the table. ``root`` is the table's node at its footprint centre.
static func chairs(root: Node3D, furn: Dictionary, assets) -> void:
	var centre: Vector2 = furn["center"]
	var wood = assets.material("wood")
	var places: Array = [furn["seat"]] + furn.get("seats", [])
	for place in places:
		var at := Vector2(float(place[0]), float(place[1]))
		var chair := Node3D.new()
		chair.position = C.p2g(at.x - centre.x, at.y - centre.y, 0.0)
		chair.rotation.y = C.heading_to_yaw(float(place[3]))          # its front to the table
		root.add_child(chair)
		P.box(Vector3(0.42, 0.04, 0.42), wood, Vector3(0, 0.44, 0), chair)
		for sx in [-1.0, 1.0]:
			for sz in [-1.0, 1.0]:
				near(P.box(Vector3(0.04, 0.42, 0.04), wood, Vector3(sx * 0.18, 0.21, sz * 0.18), chair))
		P.box(Vector3(0.42, 0.45, 0.04), wood, Vector3(0, 0.68, 0.2), chair)


## A cabinet-like piece: its body, doors or a lid at the front, and what marks its kind (a
## bookcase's shelves of books, a workbench's top and vice, the sauna's slatted bench).
static func _cabinet(kind: String, root: Node3D, col: Color, w: float, d: float, top: float, assets) -> void:
	var body = assets.plain(col, 0.7)
	var dark = assets.material("wood_dark")
	match kind:
		"bookcase":
			for side in [-1.0, 1.0]:
				P.box(Vector3(0.03, top, d), body, Vector3(side * (w * 0.5 - 0.015), top * 0.5, 0), root)
			P.box(Vector3(w, top, 0.02), body, Vector3(0, top * 0.5, -d * 0.5 + 0.01), root)
			var shelves := int(top / 0.38)
			for s in shelves + 1:
				P.box(Vector3(w, 0.025, d), body, Vector3(0, s * top / shelves, 0), root)
			var rng := RandomNumberGenerator.new()
			rng.seed = int(w * 1000) + shelves
			var books := []
			var covers := []
			for s in shelves:
				var x := -w * 0.5 + 0.04
				while x < w * 0.5 - 0.06:
					var bw := rng.randf_range(0.025, 0.05)
					var bh := rng.randf_range(0.2, 0.3)
					books.append(placed(Vector3(x + bw * 0.5, s * top / shelves + 0.0125 + bh * 0.5, 0.0), Vector3(bw, bh, d * 0.75)))
					covers.append(Color.from_hsv(rng.randf(), 0.45, 0.55))
					x += bw + 0.004
			many(root, unit("box"), Color.WHITE, 0.8, books, covers).name = "books"
		"workbench":
			P.box(Vector3(w, 0.06, d), assets.material("wood"), Vector3(0, top - 0.03, 0), root)
			for sx in [-1.0, 1.0]:
				for sz in [-1.0, 1.0]:
					P.box(Vector3(0.07, top - 0.06, 0.07), dark, Vector3(sx * (w * 0.5 - 0.06), (top - 0.06) * 0.5, sz * (d * 0.5 - 0.06)), root)
			P.box(Vector3(w - 0.1, 0.03, d - 0.1), dark, Vector3(0, 0.2, 0), root)
			near(P.box(Vector3(0.2, 0.12, 0.12), assets.material("metal"), Vector3(w * 0.4, top + 0.06, d * 0.4), root))
		"sauna bench":
			for k in 5:
				P.box(Vector3(w / 5.0 - 0.02, 0.03, d), body, Vector3(-w * 0.5 + (k + 0.5) * w / 5.0, top - 0.015, 0), root)
			P.box(Vector3(w, top - 0.03, 0.04), body, Vector3(0, (top - 0.03) * 0.5, d * 0.5 - 0.02), root)
		"laundry basket":
			P.cyl(minf(w, d) * 0.5, top, assets.plain(col, 0.9), Vector3(0, top * 0.5, 0), root, minf(w, d) * 0.42)
			near(P.sphere(minf(w, d) * 0.35, assets.plain(Color(0.6, 0.7, 0.85), 0.9), Vector3(0, top, 0), root, Vector3(1, 0.4, 1)))
		_:                                                    # toy chest, sideboard, wardrobe
			P.box(Vector3(w, top, d - 0.02), body, Vector3(0, top * 0.5, -0.01), root)
			var doors := maxi(1, int(round(w / 0.55)))
			for i in doors:
				var x := -w * 0.5 + (i + 0.5) * w / doors
				var h := top - 0.08 if kind != "toy chest" else top * 0.45
				near(P.box(Vector3(w / doors - 0.03, h, 0.02), dark, Vector3(x, top * 0.5 if kind != "toy chest" else top * 0.35, d * 0.5 - 0.005), root))
				near(P.box(Vector3(0.015, 0.1, 0.02), assets.material("metal"), Vector3(x + w / doors * 0.3, top * 0.55, d * 0.5 + 0.01), root))
			if kind == "toy chest":
				var lid := P.box(Vector3(w + 0.03, 0.05, d + 0.01), assets.plain(col.lightened(0.15), 0.6), Vector3(0, top + 0.025, 0), root)
				lid.name = "lid"


## The flower beds and the vegetable patch through the year (builder.gd's set_season): their plants
## show from April to October unless snow covers them (``cover`` half or more), their flowers from
## May to August; with no date, summer. Snow covering them lies on them too (``bed_snow``).
static func season(nodes: Dictionary, layout, date: String, cover: float) -> void:
	var month := int(date.split("-")[1]) if date.count("-") == 2 else 7
	for fid in nodes:
		var kind := str(layout.furniture.get(fid, {}).get("kind", ""))
		if kind != "flower bed" and kind != "vegetable patch":
			continue
		var node: Node = nodes[fid]
		var plants = node.find_child("plants", true, false)
		var flowers = node.find_child("flowers", true, false)
		if plants != null:
			plants.visible = month >= 4 and month <= 10 and cover < 0.5
		if flowers != null:
			flowers.visible = month >= 5 and month <= 8 and cover < 0.5
		var snow = node.find_child("bed_snow", true, false)
		if snow != null:
			snow.visible = cover >= 0.5


## Takes the child called ``name`` out of ``node`` (what show_thing or show_furniture drew last), and
## gives back a new empty one in its place, under ``node`` at ``at``.
static func _redrawn(node: Node3D, name: String, at: Vector3 = Vector3.ZERO) -> Node3D:
	var old := node.get_node_or_null(name)
	if old != null:
		node.remove_child(old)
		old.queue_free()
	var made := Node3D.new()
	made.name = name
	made.position = at
	node.add_child(made)
	return made


## Draws a toy's state (pastimes.gd) on its body ``node`` (its bottom centre), whole each time: the
## blocks' tower, ``tower`` blocks high beside their pile; the paper's ``marks``, crayon strokes in
## the crayons' colours, each where it fell (the same strokes each time it is drawn).
static func show_thing(node: Node3D, kind: String, state: Dictionary, assets) -> void:
	var colours := [Color(0.9, 0.25, 0.2), Color(0.2, 0.5, 0.85), Color(0.95, 0.8, 0.2), Color(0.3, 0.7, 0.35)]
	match kind:
		"blocks":
			var tower := _redrawn(node, "tower", Vector3(0.14, 0.0, 0.0))
			for k in int(state.get("tower", 0)):
				var block := P.box(Vector3(0.06, 0.06, 0.06), assets.plain(colours[k % colours.size()], 0.6),
					Vector3(0.0, 0.03 + k * 0.061, 0.0), tower)
				block.rotation.y = 0.12 * sin(k * 2.3)              # stacked by a hand, not a machine
				near(block)
		"paper":
			var marks := _redrawn(node, "marks", Vector3(0.0, 0.0045, 0.0))
			var rng := RandomNumberGenerator.new()
			rng.seed = 2027
			for k in int(state.get("marks", 0)):
				var stroke := P.box(Vector3(rng.randf_range(0.03, 0.09), 0.001, 0.006), assets.plain(colours[k % colours.size()], 0.95),
					Vector3(rng.randf_range(-0.1, 0.1), 0.0, rng.randf_range(-0.07, 0.07)), marks)
				stroke.rotation.y = rng.randf_range(0.0, PI)
				near(stroke)


## Draws the garden's state (pastimes.gd) on a piece of furniture's ``node`` (its footprint
## centre on the ground; ``furn`` its description), whole each time: a bed's plants and flowers as
## grown (``growth``: a quarter of their size at none, and lower) and wilted (``wilting``: yellowed,
## drooping); the sandbox's snowman, a ball for each of its ``snowman`` snowballs on the sand, and
## when it has its head, coal eyes and a carrot nose.
static func show_furniture(node: Node3D, furn: Dictionary, state: Dictionary, assets) -> void:
	var kind := str(furn.get("kind", ""))
	if kind == "sandbox":
		var man := _redrawn(node, "snowman", Vector3(0.0, float(furn.get("top", 0.25)) - 0.06, 0.0))
		var snow = assets.plain(Color(0.94, 0.95, 0.97), 0.85)
		var radii := [0.2, 0.15, 0.1]
		var y := 0.0
		for k in mini(int(state.get("snowman", 0)), radii.size()):
			y += radii[k] * (0.85 if k > 0 else 1.0)
			P.sphere(radii[k], snow, Vector3(0.0, y, 0.0), man)
			y += radii[k] * 0.85
		if int(state.get("snowman", 0)) >= radii.size():
			var head: float = y - radii[2] * 0.85
			for sx in [-1.0, 1.0]:
				near(P.sphere(0.014, assets.plain(Color(0.05, 0.05, 0.05), 0.8), Vector3(sx * 0.035, head + 0.03, 0.085), man))
			near(P.cyl(0.018, 0.09, assets.plain(Color(0.95, 0.5, 0.1), 0.7), Vector3(0.0, head, 0.13), man, 0.0,
				Vector3(PI / 2.0, 0.0, 0.0)))
		return
	if kind != "flower bed" and kind != "vegetable patch":
		return
	var grown := clampf(float(state.get("growth", 1.0)), 0.0, 1.0)
	var wilting := bool(state.get("wilting", false))
	var size := 0.25 + 0.75 * grown
	var tall := size * (0.6 if wilting else 1.0)
	for part in ["plants", "flowers"]:
		var mmi = node.find_child(part, true, false)
		if mmi == null or not (mmi is MultiMeshInstance3D):
			continue
		var mm: MultiMesh = mmi.multimesh
		if not mmi.has_meta("base"):                          # as it was built: grown, fresh
			var base := []
			var colours := []
			for i in mm.instance_count:
				base.append(mm.get_instance_transform(i))
				colours.append(mm.get_instance_color(i))
			mmi.set_meta("base", base)
			mmi.set_meta("colours", colours)
		var base: Array = mmi.get_meta("base")
		var colours: Array = mmi.get_meta("colours")
		for i in mm.instance_count:
			var t: Transform3D = base[i]
			# Each stays on the soil: a plant's bottom where it was, a flower on its plant's top.
			var drop := (1.0 - tall) * (t.basis.get_scale().y * 0.5 if part == "plants" else 0.19)
			mm.set_instance_transform(i, Transform3D(t.basis.scaled(Vector3(size, tall, size)), t.origin - Vector3(0, drop, 0)))
			var colour: Color = colours[i]
			mm.set_instance_color(i, colour.lerp(Color(0.62, 0.5, 0.18), 0.75) if wilting else colour)


## The flowers along the house through the year (builder.gd's set_season): in bloom, on their stems,
## from May to September unless snow covers them (``cover`` half or more); with no date, summer.
static func garden_season(root: Node, date: String, cover: float) -> void:
	var month := int(date.split("-")[1]) if date.count("-") == 2 else 7
	var garden := root.get_node_or_null("Garden")
	if garden == null:
		return
	for child in garden.get_children():
		if str(child.name).contains("garden_flowers") or str(child.name).contains("garden_stems"):
			child.visible = month >= 5 and month <= 9 and cover < 0.5


## Draws a thing of a kind props.gd does not know under ``root`` (its bottom centre); false for a
## kind not drawn here.
static func thing(t, root: Node3D, assets) -> bool:
	var col: Color = t.color
	var s := float(t.size)
	match str(t.kind):
		"blocks":
			var colours := [Color(0.9, 0.25, 0.2), Color(0.2, 0.5, 0.85), Color(0.95, 0.8, 0.2), Color(0.3, 0.7, 0.35)]
			for k in 4:
				P.box(Vector3(0.06, 0.06, 0.06), assets.plain(colours[k], 0.6), Vector3((k % 2) * 0.07 - 0.035, 0.03 + (k / 2) * 0.06, (k % 3) * 0.02), root)
		"football":
			P.sphere(s * 0.5, assets.plain(col, 0.5), Vector3(0, s * 0.5, 0), root)
			for k in 3:                                        # its dark patches
				P.sphere(s * 0.16, assets.plain(Color(0.1, 0.1, 0.1), 0.5),
					Vector3(cos(k * 2.1) * s * 0.4, s * 0.62, sin(k * 2.1) * s * 0.4), root)
		"paper":
			P.box(Vector3(0.3, 0.004, 0.21), assets.plain(col, 0.9), Vector3(0, 0.002, 0), root)
		"letter":
			P.box(Vector3(0.22, 0.006, 0.11), assets.plain(col, 0.9), Vector3(0, 0.003, 0), root)
			P.box(Vector3(0.03, 0.007, 0.025), assets.plain(Color(0.8, 0.2, 0.2), 0.6), Vector3(0.08, 0.004, -0.03), root)
		"watering can":
			P.cyl(0.09, 0.2, assets.plain(col, 0.4, 0.3), Vector3(0, 0.1, 0), root)
			var spout := P.cyl(0.015, 0.25, assets.plain(col, 0.4, 0.3), Vector3(0.15, 0.17, 0), root)
			spout.rotation.z = -0.9
		"sledge":
			for sz in [-1.0, 1.0]:
				P.box(Vector3(0.8, 0.03, 0.03), assets.material("metal"), Vector3(0, 0.03, sz * 0.15), root)
			P.box(Vector3(0.7, 0.03, 0.35), assets.plain(col, 0.5), Vector3(0, 0.15, 0), root)
		"firewood":
			for k in 3:
				P.cyl(0.05, 0.35, assets.plain(col.lightened(0.07 * k), 0.95), Vector3(0, 0.05 + (k / 2) * 0.09, (k % 2) * 0.1 - 0.05), root, -1.0, Vector3(0, 0, PI / 2.0))
		"carrots":
			for k in 3:
				var c := P.cyl(0.02, 0.14, assets.plain(col, 0.7), Vector3(k * 0.04 - 0.04, 0.02, 0), root, 0.004)
				c.rotation.z = PI / 2.0
		"jar", "jam":
			P.cyl(s * 0.45, s * 0.8, assets.plain(col, 0.1, 0.1), Vector3(0, s * 0.4, 0), root)
			P.cyl(s * 0.47, s * 0.15, assets.plain(Color(0.8, 0.75, 0.6), 0.5, 0.4), Vector3(0, s * 0.87, 0), root)
		"teddy", "doll":
			P.sphere(s * 0.32, assets.plain(col, 0.95), Vector3(0, s * 0.3, 0), root, Vector3(1.0, 1.2, 0.9))
			P.sphere(s * 0.22, assets.plain(col, 0.95), Vector3(0, s * 0.75, 0), root)
		"rubber duck":
			P.sphere(s * 0.5, assets.plain(col, 0.3), Vector3(0, s * 0.4, 0), root, Vector3(1.2, 0.8, 1.0))
			P.sphere(s * 0.3, assets.plain(col, 0.3), Vector3(s * 0.3, s * 0.85, 0), root)
		_:
			return false
	return true


## The garden round the house, from the description's scenery: the terrace by the back door, the
## gravel paths, the hedges inside the fence, bushes, the flowers along the house, stepping stones,
## and beyond the fence the forest edge and the hills. Drawn only; nothing here collides.
static func garden(root: Node3D, layout, assets, high_quality: bool) -> int:
	var sc: Dictionary = layout.data.get("scenery", {})
	var node := Node3D.new()
	node.name = "Garden"
	root.add_child(node)
	var n := 0
	if sc.has("terrace"):
		var r: Array = sc["terrace"]
		var w := float(r[2]) - float(r[0])
		var d := float(r[3]) - float(r[1])
		var deck = assets.material("wood")
		for k in int(d / 0.15):
			P.box(Vector3(w, 0.03, 0.135), deck, C.p2g(float(r[0]) + w * 0.5, float(r[1]) + 0.075 + k * 0.15, 0.015), node)
		n += 1
	for path in sc.get("paths", []):
		for k in range(path.size() - 1):
			var a := C.v2(path[k])
			var b := C.v2(path[k + 1])
			var p := PlaneMesh.new()
			p.size = Vector2(0.9, a.distance_to(b) + 0.9)
			var mi := P.mesh(p, assets.material("path"), C.p2g((a.x + b.x) * 0.5, (a.y + b.y) * 0.5, 0.004), node)
			var dir := (b - a).normalized()
			mi.rotation.y = atan2(dir.x, -dir.y)
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			n += 1
	var leaves = assets.material("leaves")
	for line in sc.get("hedges", []):
		var a := C.v2(line[0])
		var b := C.v2(line[1])
		var length := a.distance_to(b)
		var hedge := P.box(Vector3(0.6, 1.0, length), leaves, C.p2g((a.x + b.x) * 0.5, (a.y + b.y) * 0.5, 0.5), node)
		var dir := (b - a).normalized()
		hedge.rotation.y = atan2(dir.x, -dir.y)
		near(hedge, FAR + 20.0)
		n += 1
	var k := 0
	for at in sc.get("bushes", []):
		var p := C.v2(at)
		near(P.sphere(0.6 + 0.15 * (k % 3), leaves, C.p2g(p.x, p.y, 0.45), node, Vector3(1.2, 0.8, 1.2)), FAR)
		k += 1
		n += 1
	if high_quality:
		var bloom := [Color(0.9, 0.25, 0.3), Color(0.95, 0.8, 0.2), Color(0.6, 0.35, 0.8), Color(0.95, 0.55, 0.2)]
		for r in sc.get("flowers", []):
			var x0 := float(r[0])
			var y0 := float(r[1])
			var x1 := float(r[2])
			var y1 := float(r[3])
			var j := 0
			var y := y0 + 0.15
			var blooms := []
			var stems := []
			var colours := []
			while y < y1:
				var x := x0 + 0.15
				while x < x1:
					blooms.append(placed(C.p2g(x, y, 0.3), Vector3(0.1, 0.1, 0.1)))
					stems.append(placed(C.p2g(x, y, 0.13), Vector3(0.018, 0.26, 0.018)))   # each on its stem
					colours.append(bloom[j % bloom.size()])
					x += 0.3
					j += 1
				y += 0.3
			many(node, unit("sphere"), Color.WHITE, 0.6, blooms, colours, 22.0).name = "garden_flowers"
			many(node, unit("cylinder"), Color(0.25, 0.45, 0.18), 0.8, stems, [], 22.0).name = "garden_stems"
			n += 1
		for line in sc.get("stones", []):
			var a := C.v2(line[0])
			var b := C.v2(line[1])
			var steps := int(a.distance_to(b) / 0.7)
			var stones := []
			for s in steps:
				var p := a.lerp(b, (s + 0.5) / steps)
				stones.append(placed(C.p2g(p.x + 0.45, p.y, 0.015), Vector3(0.5, 0.03, 0.5)))
			many(node, unit("cylinder"), Color(0.55, 0.55, 0.53), 0.9, stones, [], 25.0)
			n += 1
	for spec in sc.get("roofs", []):                     # the outbuilding's own pitched roof
		var r: Array = spec["footprint"]
		var x0 := float(r[0]) - 0.3
		var x1 := float(r[2]) + 0.3
		var y0 := float(r[1]) - 0.3
		var y1 := float(r[3]) + 0.3
		var rise: float = float(spec.get("ridge_height", 3.4)) - float(layout.wall_height)
		var half := (x1 - x0) * 0.5
		var angle := atan2(rise, half)
		var roof = assets.material("roof")
		for side in [-1.0, 1.0]:
			var slope := P.box(Vector3(half / cos(angle), 0.06, y1 - y0), roof,
				C.p2g((x0 + x1) * 0.5 + side * half * 0.5, (y0 + y1) * 0.5, layout.wall_height + rise * 0.5), node)
			slope.rotation.z = -side * angle
		for end in [y0 + 0.3, y1 - 0.3]:
			var gable := PrismMesh.new()
			gable.size = Vector3(x1 - x0 - 0.6, rise, 0.12)
			P.mesh(gable, assets.material("wall_exterior"), C.p2g((x0 + x1) * 0.5, end, layout.wall_height + rise * 0.5), node)
		n += 1
	var hills: Dictionary = sc.get("hills", {})
	if not hills.is_empty():
		var far := float(hills.get("distance", 70.0))
		var centre := Vector2(8.0, 8.0)
		var count := int(hills.get("count", 9))
		var ground = assets.plain(Color(0.25, 0.38, 0.2), 1.0)
		for h in count:
			var turn := TAU * h / count + 0.3
			var p := centre + Vector2(cos(turn), sin(turn)) * (far + 12.0 * (h % 2))
			var mi := P.sphere(28.0 + 6.0 * (h % 3), ground, C.p2g(p.x, p.y, -6.0), node,
				Vector3(1.0, float(hills.get("height", 14.0)) / 30.0, 1.0))
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			n += 1
		var forest := float(hills.get("forest", 34.0))
		var spruces := []
		for t in 48:
			var turn := TAU * t / 48.0
			var p := centre + Vector2(cos(turn), sin(turn)) * (forest + 3.0 * (t % 3))
			var height := 7.0 + (t % 4)
			spruces.append(placed(C.p2g(p.x, p.y, height * 0.5), Vector3(3.2, height, 3.2)))
		many(node, unit("cone"), Color(0.13, 0.27, 0.15), 0.9, spruces, [], 0.0).name = "forest"
		n += 1
	return n
