# The house's own furniture and things: clean, proportioned, lit like real objects, drawn
# unless the owner registered a model of their own for the piece (own_assets.py). Every
# function returns a Node3D whose origin is the object's footprint centre on the floor
# (furniture) or its bottom centre (things).
extends RefCounted

const C = preload("res://scripts/consts.gd")
const HouseProps = preload("res://scripts/house_props.gd")      # the large house's own kinds

# The plan heading each oriented piece is drawn facing. A piece facing elsewhere (an
# imported home's, or one turned by the importer) is drawn the same way and turned.
const BUILT_FACING := {"sofa": -PI / 2.0, "counter": -PI / 2.0, "sink": -PI / 2.0, "television": PI / 2.0,
	"fire": 0.0, "fridge": -PI / 2.0, "oven": -PI / 2.0, "dishwasher": -PI / 2.0, "washer": -PI / 2.0,
	"toilet": -PI / 2.0, "chair": -PI / 2.0, "storage": -PI / 2.0, "dresser": -PI / 2.0, "stairs": -PI / 2.0,
	"bathtub": -PI / 2.0, "piano": -PI / 2.0, "toy chest": -PI / 2.0, "wardrobe": -PI / 2.0, "sideboard": -PI / 2.0,
	"bookcase": -PI / 2.0, "armchair": -PI / 2.0, "workbench": -PI / 2.0, "swing": -PI / 2.0, "mailbox": -PI / 2.0}


# How far a fridge's door swings open (about its hinge, out towards its front).
const OPEN_DOOR := -deg_to_rad(100.0)


## A MeshInstance3D of ``m`` with ``mat``, placed at ``pos`` (turned by ``rot``) under
## ``parent``: the one way every shape here is added.
static func mesh(m: Mesh, mat: Material, pos: Vector3, parent: Node3D, rot: Vector3 = Vector3.ZERO) -> MeshInstance3D:
	var mi = MeshInstance3D.new()
	mi.mesh = m
	mi.material_override = mat
	mi.position = pos
	mi.rotation = rot
	parent.add_child(mi)
	return mi


## A box of ``size`` (Godot axes, metres) centred at ``pos`` under ``parent``.
static func box(size: Vector3, mat: Material, pos: Vector3, parent: Node3D) -> MeshInstance3D:
	var b = BoxMesh.new()
	b.size = size
	return mesh(b, mat, pos, parent)


## An upright cylinder (a cone when ``top_radius`` differs, turned by ``rot``) centred at
## ``pos`` under ``parent``; ``caps`` false leaves its top open (a cup).
static func cyl(radius: float, height: float, mat: Material, pos: Vector3, parent: Node3D,
		top_radius: float = -1.0, rot: Vector3 = Vector3.ZERO, caps: bool = true) -> MeshInstance3D:
	var c = CylinderMesh.new()
	c.bottom_radius = radius
	c.top_radius = radius if top_radius < 0.0 else top_radius
	c.height = height
	c.radial_segments = 24
	c.cap_top = caps
	return mesh(c, mat, pos, parent, rot)


## A sphere centred at ``pos`` under ``parent``, squashed by ``squash`` (an apple a little
## flat).
static func sphere(radius: float, mat: Material, pos: Vector3, parent: Node3D, squash: Vector3 = Vector3.ONE) -> MeshInstance3D:
	var s = SphereMesh.new()
	s.radius = radius
	s.height = radius * 2.0
	s.radial_segments = 24
	s.rings = 12
	var mi = mesh(s, mat, pos, parent)
	mi.scale = squash
	return mi


# ------------------------------------------------------------------------ furniture --
## The visual of a piece of furniture, positioned in Godot space.
##
## The owner's model for the piece, fitted to its box and turned to face its way, when one
## is registered; else the house's own, drawn by kind facing its BUILT_FACING and turned to
## the piece's facing (a quarter turn swaps its width and depth).
static func furniture(furn: Dictionary, assets) -> Node3D:
	var root = Node3D.new()
	root.name = "furn_" + str(furn["id"])
	var ext: Array = furn["extent"]
	var centre: Vector2 = furn["center"]
	root.position = C.p2g(centre.x, centre.y, 0.0)
	var w = float(ext[2]) - float(ext[0])
	var d = float(ext[3]) - float(ext[1])
	var top = float(furn["top"])
	var model: Node3D = assets.model(str(furn.get("model", "")))
	if model != null:
		var holder = Node3D.new()
		holder.add_child(model)
		var facing = float(furn.get("facing", -PI / 2.0))
		# Models face +Z (Godot convention for glTF assets); turn that to the plan facing.
		holder.rotation.y = C.heading_to_yaw(facing) + PI
		var size = Vector3(w, top, d)
		if absf(wrapf(facing, -PI, PI)) < PI / 4.0 or absf(absf(wrapf(facing, -PI, PI)) - PI) < PI / 4.0:
			size = Vector3(d, top, w)
		assets.fit(model, size, true)
		root.add_child(holder)
		if furn.get("seat", null) != null and str(furn["kind"]) == "desk":
			_desk_chair(root, furn, assets)
		return root
	var kind = str(furn["kind"])
	var wood = assets.material("wood")
	var dark = assets.material("wood_dark")
	var turn = 0.0
	if BUILT_FACING.has(kind):
		var facing = furn.get("facing", null)
		if kind == "television" and furn.get("screen", null) != null:
			facing = atan2(float(furn["screen"][1]), float(furn["screen"][0]))
		if facing != null:
			turn = wrapf(float(facing) - float(BUILT_FACING[kind]), -PI, PI)
			if absf(turn) < 0.05:
				turn = 0.0
	var outer = root
	if turn != 0.0:
		root = Node3D.new()
		root.name = "turned"
		root.rotation.y = turn
		outer.add_child(root)
		if absf(absf(turn) - PI / 2.0) < PI / 4.0:
			var swap = w
			w = d
			d = swap
	match kind:
		"bed":
			_bed(root, furn, w, d, top, assets)
		"bedside table":
			box(Vector3(w, top - 0.04, d), wood, Vector3(0, (top - 0.04) * 0.5, 0), root)
			box(Vector3(w + 0.02, 0.04, d + 0.02), dark, Vector3(0, top - 0.02, 0), root)
			box(Vector3(w * 0.8, 0.12, 0.01), dark, Vector3(0, top - 0.16, d * 0.5 + 0.005), root)
		"sofa":
			_sofa(root, furn, assets, turn, w, d)
		"fire":
			if str(furn.get("style", "")) == "vedovn":
				_vedovn(root, w, d, top, assets)
			else:
				_hearth(root, w, d, top, assets)
		"counter", "sink":
			var cab_h = top - 0.04
			box(Vector3(w, cab_h, d - 0.04), assets.material("wood"), Vector3(0, cab_h * 0.5, 0.02), root)
			box(Vector3(w + 0.02, 0.04, d + 0.02), assets.material("countertop"), Vector3(0, top - 0.02, 0), root)
			var doors = maxi(1, int(round(w / 0.6)))
			for i in doors:
				var x = -w * 0.5 + (i + 0.5) * w / doors
				box(Vector3(w / doors - 0.02, cab_h - 0.12, 0.02), dark, Vector3(x, cab_h * 0.5 + 0.04, d * 0.5 + 0.01), root)
				box(Vector3(0.1, 0.015, 0.02), assets.material("metal"), Vector3(x, cab_h - 0.12, d * 0.5 + 0.03), root)
			if kind == "sink":
				box(Vector3(w * 0.6, 0.012, d * 0.55), assets.plain(Color(0.25, 0.27, 0.3), 0.2, 0.8), Vector3(0, top + 0.001, 0.02), root)
				var metal = assets.material("metal")
				cyl(0.015, 0.3, metal, Vector3(0, top + 0.15, -d * 0.35), root)
				cyl(0.012, 0.18, metal, Vector3(0, top + 0.29, -d * 0.27), root, -1.0, Vector3(PI / 2.0, 0, 0))
		"table", "desk":
			box(Vector3(w, 0.04, d), wood, Vector3(0, top - 0.02, 0), root)
			for sx in [-1.0, 1.0]:
				for sz in [-1.0, 1.0]:
					box(Vector3(0.05, top - 0.04, 0.05), wood, Vector3(sx * (w * 0.5 - 0.06), (top - 0.04) * 0.5, sz * (d * 0.5 - 0.06)), root)
			if kind == "desk":
				box(Vector3(0.45, 0.5, d - 0.1), wood, Vector3(w * 0.5 - 0.3, top - 0.29, 0), root)
				if furn.get("seat", null) != null:
					_desk_chair(root, furn, assets)
		"shelf":
			_shelf(root, w, d, top, assets)
		"television":
			# A low cabinet, and the screen on it facing north (plan +y = Godot -z). The
			# picture is the "screen" quad, unshaded: the film is drawn on it (builder.set_screen).
			var cab_h = 0.5
			box(Vector3(w, cab_h, d), dark, Vector3(0, cab_h * 0.5, 0), root)
			box(Vector3(0.3, 0.05, 0.2), assets.plain(Color(0.08, 0.08, 0.09), 0.4), Vector3(0, cab_h + 0.025, 0), root)
			var panel_h = top - cab_h - 0.08
			box(Vector3(w - 0.02, panel_h, 0.05), assets.plain(Color(0.05, 0.05, 0.06), 0.3, 0.2),
				Vector3(0, cab_h + 0.08 + panel_h * 0.5, 0), root)
			var quad = QuadMesh.new()
			quad.size = Vector2(w - 0.08, panel_h - 0.06)
			var picture = StandardMaterial3D.new()
			picture.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
			picture.albedo_color = Color(0.02, 0.02, 0.025)
			var mi = mesh(quad, picture, Vector3(0, cab_h + 0.08 + panel_h * 0.5, -0.0255), root, Vector3(0, PI, 0))
			mi.name = "screen"
			mi.material_override = picture
		"stove":
			var white = assets.plain(Color(0.88, 0.88, 0.85), 0.35, 0.1)
			box(Vector3(w, top - 0.02, d), white, Vector3(0, (top - 0.02) * 0.5, 0), root)
			box(Vector3(w + 0.01, 0.02, d + 0.01), assets.plain(Color(0.1, 0.1, 0.1), 0.2, 0.3), Vector3(0, top - 0.01, 0), root)
			for sx in [-1.0, 1.0]:
				for sz in [-1.0, 1.0]:
					cyl(0.08, 0.01, assets.plain(Color(0.2, 0.2, 0.2), 0.4, 0.6), Vector3(sx * w * 0.22, top + 0.005, sz * d * 0.25), root)
		"tree":
			# A deciduous tree: a trunk, branches, and a crown the year dresses ("leaves*":
			# green, yellowed or gone; "snow*" on the bare branches: builder.set_season).
			var bark = assets.material("bark")
			cyl(0.22, 2.4, bark, Vector3(0, 1.2, 0), root, 0.14)
			var snow = assets.material("snow")
			for k in 6:
				var round_ := TAU * k / 6.0 + 0.4
				var lean := 0.75 + 0.12 * (k % 3)
				var length := 1.3 + 0.25 * (k % 2)
				var branch = cyl(0.07, length, bark, Vector3.ZERO, root, 0.025)
				branch.rotation = Vector3(0, round_, lean)
				var tip := Vector3(-sin(lean) * cos(round_), cos(lean), sin(lean) * sin(round_)) * length
				branch.position = Vector3(0, 2.2, 0) + tip * 0.5
				var cap = cyl(0.075, length * 0.85, snow, branch.position + Vector3(0, 0.075, 0), root, 0.035)
				cap.rotation = branch.rotation
				cap.name = "snow_%d" % k
				cap.visible = false
				for j in 2:                                      # two twigs from each branch, outwards
					var twig_turn := round_ + (0.5 if j == 0 else -0.5)
					var twig_lean := lean * 0.6 + 0.35
					var twig_len := length * 0.55
					var twig = cyl(0.03, twig_len, bark, Vector3.ZERO, root, 0.008)
					twig.name = "twig_%d_%d" % [k, j]                # hidden in the crown while in leaf
					twig.rotation = Vector3(0, twig_turn, twig_lean)
					var twig_dir := Vector3(-sin(twig_lean) * cos(twig_turn), cos(twig_lean), sin(twig_lean) * sin(twig_turn))
					twig.position = Vector3(0, 2.2, 0) + tip * (0.55 + 0.25 * j) + twig_dir * twig_len * 0.5
			var fork = sphere(0.2, snow, Vector3(0, 2.32, 0), root, Vector3(1.0, 0.45, 1.0))    # snow in the fork
			fork.name = "snow_fork"
			fork.visible = false
			var leaves = assets.material("leaves")
			var crown := [sphere(1.3, leaves, Vector3(0, 3.0, 0), root, Vector3(1.0, 0.85, 1.0)),
				sphere(0.9, leaves, Vector3(0.7, 2.6, 0.3), root), sphere(0.9, leaves, Vector3(-0.6, 2.7, -0.4), root),
				sphere(0.8, leaves, Vector3(0.1, 3.6, -0.5), root)]
			for k in crown.size():
				crown[k].name = "leaves_%d" % k
		"bench":
			for i in 4:
				box(Vector3(w, 0.03, d / 4.0 - 0.015), wood, Vector3(0, top - 0.015, -d * 0.5 + (i + 0.5) * d / 4.0), root)
			for sx in [-1.0, 1.0]:
				box(Vector3(0.06, top - 0.03, d * 0.9), dark, Vector3(sx * (w * 0.5 - 0.1), (top - 0.03) * 0.5, 0), root)
		"fridge":
			_fridge(root, furn, w, d, top, assets)
		"oven", "dishwasher", "washer":
			var white2 = assets.plain(C.color_of(furn.get("color", [0.88, 0.88, 0.86])), 0.35, 0.1)
			box(Vector3(w, top, d), white2, Vector3(0, top * 0.5, 0), root)
			if kind == "washer":
				var door = cyl(minf(w, top) * 0.3, 0.03, assets.plain(Color(0.25, 0.3, 0.35), 0.1, 0.5),
					Vector3(0, top * 0.45, d * 0.5 + 0.01), root, -1.0, Vector3(PI / 2.0, 0, 0))
				door.name = "door"
			else:
				box(Vector3(w * 0.8, top * 0.5, 0.01), assets.plain(Color(0.08, 0.08, 0.09), 0.15, 0.3),
					Vector3(0, top * 0.45, d * 0.5 + 0.005), root)
				box(Vector3(w * 0.6, 0.02, 0.03), assets.material("metal"), Vector3(0, top * 0.78, d * 0.5 + 0.02), root)
		"toilet":
			var porcelain = assets.plain(Color(0.95, 0.95, 0.94), 0.15, 0.05)
			cyl(minf(w, d) * 0.22, 0.38, porcelain, Vector3(0, 0.19, d * 0.08), root, minf(w, d) * 0.28)
			box(Vector3(w * 0.9, maxf(top - 0.38, 0.3), d * 0.25), porcelain, Vector3(0, 0.38 + maxf(top - 0.38, 0.3) * 0.5, -d * 0.36), root)
			cyl(minf(w, d) * 0.3, 0.03, porcelain, Vector3(0, 0.4, d * 0.1), root)
		"bathtub":
			var enamel = assets.plain(Color(0.95, 0.95, 0.94), 0.15, 0.05)
			box(Vector3(w, top - 0.05, d), enamel, Vector3(0, (top - 0.05) * 0.5, 0), root)
			box(Vector3(w - 0.12, 0.02, d - 0.12), assets.plain(Color(0.82, 0.86, 0.88), 0.05, 0.1), Vector3(0, top - 0.04, 0), root)
		"chair":
			var wood_c = assets.material("wood")
			var seat_h = minf(0.46, top)
			box(Vector3(w, 0.04, d), wood_c, Vector3(0, seat_h - 0.02, 0), root)
			for sx in [-1.0, 1.0]:
				for sz in [-1.0, 1.0]:
					box(Vector3(0.04, seat_h - 0.04, 0.04), wood_c, Vector3(sx * (w * 0.5 - 0.04), (seat_h - 0.04) * 0.5, sz * (d * 0.5 - 0.04)), root)
			if top > seat_h + 0.1:
				box(Vector3(w, top - seat_h, 0.04), wood_c, Vector3(0, seat_h + (top - seat_h) * 0.5, -d * 0.5 + 0.02), root)
		"storage", "dresser":
			box(Vector3(w, top, d - 0.02), wood, Vector3(0, top * 0.5, -0.01), root)
			var doors2 = maxi(1, int(round(w / 0.5)))
			for i in doors2:
				var x2 = -w * 0.5 + (i + 0.5) * w / doors2
				box(Vector3(w / doors2 - 0.02, top - 0.06, 0.02), dark, Vector3(x2, top * 0.5, d * 0.5 - 0.01), root)
				box(Vector3(0.015, 0.1, 0.02), assets.material("metal"), Vector3(x2 + w / doors2 * 0.35, top * 0.55, d * 0.5 + 0.01), root)
		"stairs":
			var steps = maxi(2, int(top / 0.18))
			for i in steps:
				var h = top * (i + 1) / steps
				var depth = d / steps
				box(Vector3(w, h, depth), wood, Vector3(0, h * 0.5, d * 0.5 - (i + 0.5) * depth), root)
		_:
			if not HouseProps.furniture(kind, root, furn, w, d, top, assets):
				box(Vector3(w, top, d), assets.plain(C.color_of(furn.get("color", [0.5, 0.4, 0.3]))), Vector3(0, top * 0.5, 0), root)
	if kind == "table" and furn.get("seat", null) != null:
		HouseProps.chairs(outer, furn, assets)
	return outer


## A bed: a frame, the mattress, a headboard and pillow at the end where a body lying on it
## has its head (the bed's lying spot's heading), and a blanket over the other 62% of its
## length.
static func _bed(root: Node3D, furn: Dictionary, w: float, d: float, top: float, assets) -> void:
	var wood = assets.material("wood_dark")
	var linen = assets.material("linen")
	box(Vector3(w, 0.28, d), wood, Vector3(0, 0.14, 0), root)
	box(Vector3(w - 0.06, top - 0.28, d - 0.06), linen, Vector3(0, 0.28 + (top - 0.28) * 0.5, 0), root)
	# The head end is where a body lying on it has its head.
	var spot: Array = furn.get("bed", [0, 0, 0, PI])
	var head = Vector2(cos(float(spot[3])), sin(float(spot[3])))
	var head_g = Vector3(head.x, 0, -head.y)
	var along = absf(head.x) > 0.5
	var length = w if along else d
	var across = d if along else w
	var head_pos = head_g * (length * 0.5)
	var hb = Vector3(0.06, 0.95, across) if along else Vector3(across, 0.95, 0.06)
	box(hb, wood, head_pos + Vector3(0, 0.475, 0), root)
	var pillow = Vector3(0.38, 0.12, across * 0.7) if along else Vector3(across * 0.7, 0.12, 0.38)
	box(pillow, linen, head_pos - head_g * 0.3 + Vector3(0, top + 0.06, 0), root)
	var blanket_len = length * 0.62
	var blanket = Vector3(blanket_len, 0.05, across + 0.04) if along else Vector3(across + 0.04, 0.05, blanket_len)
	box(blanket, assets.material("fabric", Color(0.36, 0.45, 0.62)), -head_g * (length * 0.5 - blanket_len * 0.5) + Vector3(0, top + 0.02, 0), root)


## Drawn facing plan -y; ``turn`` is how far the parent turns it (its boxes are brought
## into that frame).
##
## Its cushions are the furniture's own boxes (seat and back, from the description), with
## arms, four feet and two seat cushions on top.
static func _sofa(root: Node3D, furn: Dictionary, assets, turn: float = 0.0, w: float = -1.0, d: float = -1.0) -> void:
	var fabric = assets.material("fabric", C.color_of(furn.get("color", [0.62, 0.25, 0.22])))
	var centre: Vector2 = furn["center"]
	var quarter = absf(absf(turn) - PI / 2.0) < PI / 4.0 and turn != 0.0
	for b in furn["boxes"]:
		var bc = (Vector2((float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5) - centre).rotated(-turn)
		var sx = float(b[2]) - float(b[0])
		var sz = float(b[3]) - float(b[1])
		if quarter:
			var swap = sx
			sx = sz
			sz = swap
		var size = Vector3(sx, float(b[4]) - 0.08, sz)
		box(size, fabric, Vector3(bc.x, 0.08 + size.y * 0.5, -bc.y), root)
	var ext: Array = furn["extent"]
	if w < 0.0:
		w = float(ext[2]) - float(ext[0])
		d = float(ext[3]) - float(ext[1])
	for sx in [-1.0, 1.0]:
		box(Vector3(0.16, 0.62 - 0.08, d), fabric, Vector3(sx * (w * 0.5 - 0.08), 0.08 + 0.27, 0), root)
	var dark = assets.material("wood_dark")
	for sx in [-1.0, 1.0]:
		for sz in [-1.0, 1.0]:
			cyl(0.025, 0.08, dark, Vector3(sx * (w * 0.5 - 0.1), 0.04, sz * (d * 0.5 - 0.1)), root)
	for i in 2:
		var x = -w * 0.25 + i * w * 0.5
		box(Vector3(w * 0.46, 0.1, 0.7), fabric, Vector3(x, 0.5, 0.02), root)


## An open hearth of stone: the base, a chimney breast against the wall behind with a dark
## firebox, a mantel shelf, and three logs.
static func _hearth(root: Node3D, w: float, d: float, top: float, assets) -> void:
	var stone = assets.material("stone")
	box(Vector3(w, top, d), stone, Vector3(0, top * 0.5, 0), root)
	# A chimney breast against the wall behind the hearth, with a dark firebox.
	var back = -w * 0.5 + 0.2
	box(Vector3(0.4, 2.6 - top, d + 0.3), stone, Vector3(back, top + (2.6 - top) * 0.5, 0), root)
	box(Vector3(0.02, 0.55, d * 0.6), assets.plain(Color(0.05, 0.04, 0.035), 1.0), Vector3(back + 0.21, top + 0.3, 0), root)
	box(Vector3(w + 0.1, 0.08, d + 0.4), assets.material("wood_dark"), Vector3(-w * 0.5 + 0.3, 1.25, 0), root)
	var bark = assets.material("bark")
	for i in 3:
		cyl(0.05, 0.4, bark, Vector3(back + 0.35, top + 0.06 + 0.05 * (i % 2), -0.12 + 0.12 * i), root, -1.0,
			Vector3(PI / 2.0, 0.3 * (i - 1), 0))


## A Norwegian wood-burning stove (vedovn) in the hearth's place: a black cast-iron stove
## with a glass door, on a slate floor plate, its flue going into a white-plastered chimney,
## birch logs beside it. Its footprint is the hearth's (the logic's box: w deep, d wide, the
## front towards +x); "glow" is the fire behind the glass, shown while it is lit.
static func _vedovn(root: Node3D, w: float, d: float, top: float, assets) -> void:
	var iron = assets.plain(Color(0.08, 0.08, 0.085), 0.55, 0.35)
	var back := -w * 0.5 + 0.075                       # the wall's inside face (walls are 0.15 thick)
	box(Vector3(w, 0.015, d), assets.plain(Color(0.2, 0.21, 0.22), 0.45), Vector3(0, 0.0075, 0), root)
	var chimney_d := 0.16
	box(Vector3(chimney_d, 2.6, 0.72), assets.plain(Color(0.93, 0.92, 0.89), 0.95), Vector3(back + chimney_d * 0.5, 1.3, 0), root)
	var body_d := 0.36
	var body_w := 0.48
	var x0 := back + chimney_d + 0.02
	var cx := x0 + body_d * 0.5
	var legs := 0.12
	var body_h := 0.82
	for sx in [-1.0, 1.0]:
		for sz in [-1.0, 1.0]:
			box(Vector3(0.04, legs, 0.04), iron, Vector3(cx + sx * (body_d * 0.5 - 0.04), legs * 0.5, sz * (body_w * 0.5 - 0.04)), root)
	box(Vector3(body_d, body_h, body_w), iron, Vector3(cx, legs + body_h * 0.5, 0), root)
	box(Vector3(body_d + 0.04, 0.025, body_w + 0.04), iron, Vector3(cx, legs + body_h + 0.0125, 0), root)
	var front := x0 + body_d
	box(Vector3(0.02, 0.46, 0.38), iron, Vector3(front + 0.01, legs + 0.44, 0), root)                # the door
	var glass = box(Vector3(0.006, 0.32, 0.28), assets.plain(Color(0.03, 0.025, 0.02), 0.1, 0.2),
		Vector3(front + 0.022, legs + 0.45, 0), root)
	glass.name = "glass"
	var fire := StandardMaterial3D.new()
	fire.albedo_color = Color(1.0, 0.5, 0.15)
	fire.emission_enabled = true
	fire.emission = Color(1.0, 0.45, 0.12)
	fire.emission_energy_multiplier = 2.5
	var glow = box(Vector3(0.004, 0.3, 0.26), fire, Vector3(front + 0.027, legs + 0.45, 0), root)
	glow.name = "glow"
	glow.visible = false
	cyl(0.012, 0.1, assets.material("metal"), Vector3(front + 0.04, legs + 0.45, body_w * 0.5 - 0.06), root)   # the handle
	box(Vector3(0.015, 0.05, 0.3), iron, Vector3(front + 0.008, legs + 0.1, 0), root)                            # the ash drawer
	# The flue: up from the top, then back into the chimney.
	var flue_top := 1.55
	cyl(0.065, flue_top - (legs + body_h), iron, Vector3(cx, (legs + body_h + flue_top) * 0.5, 0), root)
	var reach := cx - (back + chimney_d)
	cyl(0.065, reach + 0.065, iron, Vector3(back + chimney_d + reach * 0.5, flue_top, 0), root, -1.0, Vector3(0, 0, PI / 2.0))
	sphere(0.066, iron, Vector3(cx, flue_top, 0), root)
	# Birch logs on the plate beside it.
	var birch = assets.plain(Color(0.86, 0.84, 0.78), 0.8)
	var mark = assets.plain(Color(0.15, 0.13, 0.12), 0.9)
	for i in 5:
		var z := body_w * 0.5 + 0.1 + 0.07 * (i % 3)
		var y := 0.06 + 0.1 * float(i / 3)
		var piece = cyl(0.045, 0.34, birch, Vector3(cx, y, z), root, -1.0, Vector3(0, 0, PI / 2.0))
		piece.name = "log_%d" % i
		box(Vector3(0.05, 0.012, 0.03), mark, Vector3(cx - 0.05 + 0.04 * (i % 2), y + 0.042, z), root)


## A bookshelf: two sides, four shelves, and rows of books of many sizes, with a gap
## on the top row where the book that is a thing stands.
static func _shelf(root: Node3D, w: float, d: float, top: float, assets) -> void:
	var wood = assets.material("wood")
	var thin = 0.03
	var long_x = w > d
	var length = w if long_x else d
	var depth = d if long_x else w
	for s in [-1.0, 1.0]:
		var pos = Vector3(s * (length * 0.5 - thin * 0.5), top * 0.5, 0) if long_x else Vector3(0, top * 0.5, s * (length * 0.5 - thin * 0.5))
		var size = Vector3(thin, top, depth) if long_x else Vector3(depth, top, thin)
		box(size, wood, pos, root)
	for i in 4:
		var y = 0.05 + i * (top - 0.05) / 3.0
		var size2 = Vector3(length, thin, depth) if long_x else Vector3(depth, thin, length)
		box(size2, wood, Vector3(0, y, 0), root)
	# Books side by side, of every width and height, some leaning; the same ones each time.
	var rng = RandomNumberGenerator.new()
	rng.seed = 23
	var colors = [Color(0.42, 0.14, 0.12), Color(0.16, 0.27, 0.4), Color(0.58, 0.52, 0.34), Color(0.2, 0.32, 0.22),
		Color(0.72, 0.68, 0.6), Color(0.14, 0.13, 0.14), Color(0.5, 0.3, 0.16)]
	for row in 3:
		var y0 = 0.05 + row * (top - 0.05) / 3.0 + thin * 0.5
		var tallest = minf((top - 0.05) / 3.0 - thin - 0.04, 0.33)
		var along = -length * 0.5 + thin + 0.02
		while along < length * 0.5 - thin - 0.06:
			if row == 2 and absf(along) < length * 0.17:
				along = length * 0.17             # space for the book that is a thing
			if rng.randf() < 0.05:
				along += rng.randf_range(0.08, 0.2)   # a gap, where one was taken out
				continue
			var thick = rng.randf_range(0.016, 0.05)
			var h = rng.randf_range(0.6, 1.0) * tallest
			var deep = depth * rng.randf_range(0.55, 0.75)
			var c = colors[rng.randi_range(0, colors.size() - 1)].lightened(rng.randf_range(0.0, 0.12))
			var at = along + thick * 0.5
			var pos2 = Vector3(at, y0 + h * 0.5, 0) if long_x else Vector3(0, y0 + h * 0.5, at)
			var size3 = Vector3(thick, h, deep) if long_x else Vector3(deep, h, thick)
			box(size3, assets.plain(c, 0.8), pos2, root)
			along += thick + 0.0015


# ---------------------------------------------------------------------------- things --
## The desk's chair, where its seat is (sitting at the desk: the computer is in front).
static func _desk_chair(root: Node3D, furn: Dictionary, assets) -> void:
	var seat: Array = furn["seat"]
	var centre: Vector2 = furn["center"]
	var at = Vector3(float(seat[0]) - centre.x, 0.0, -(float(seat[1]) - centre.y))
	var height = float(seat[2])
	var chair = Node3D.new()
	chair.name = "chair"
	chair.position = at
	root.add_child(chair)
	var wood = assets.material("wood_dark")
	box(Vector3(0.42, 0.04, 0.42), wood, Vector3(0, height - 0.02, 0), chair)
	for sx in [-1.0, 1.0]:
		for sz in [-1.0, 1.0]:
			box(Vector3(0.035, height - 0.04, 0.035), wood, Vector3(sx * 0.18, (height - 0.04) * 0.5, sz * 0.18), chair)
	# its back, away from the desk (the seat faces the desk: plan heading north, Godot -z)
	box(Vector3(0.42, 0.4, 0.03), wood, Vector3(0, height + 0.22, 0.2), chair)


## What the computer's screen reads: the page's title, then as much of the screenful on
## it as fits the glass (about 24 lines of 70 characters; the being reads it all, from
## its observation).
static func computer_screen_text(title: String, text: String) -> String:
	var lines: Array = []
	if title != "":
		lines = [title, ""]
	lines.append_array(Array(text.split("\n")))
	var out: Array = []
	var used := 0
	for line in lines:
		var rows = maxi(1, int(ceil(float(str(line).length()) / 70.0)))
		if used + rows > 24:
			break
		out.append(str(line))
		used += rows
	return "\n".join(out).strip_edges()


## A thing's visual, origin at its bottom centre. Lamps get a light ("light" child),
## boxes a lid ("lid" pivot), cups water ("water").
##
## The owner's model for the thing, when one is registered, is fitted to its size; the
## extras (light, lid, water) are added all the same.
static func thing(t, assets) -> Node3D:
	var root = Node3D.new()
	root.name = "visual"
	var model: Node3D = assets.model(str(t.model))
	var col: Color = t.color
	match str(t.kind):
		"cup":
			if model == null:
				var ceramic = assets.plain(col, 0.25)
				cyl(0.04, 0.095, ceramic, Vector3(0, 0.0475, 0), root, 0.043, Vector3.ZERO, false)
				var handle = TorusMesh.new()
				handle.inner_radius = 0.022
				handle.outer_radius = 0.03
				mesh(handle, ceramic, Vector3(0.045, 0.05, 0), root, Vector3(PI / 2.0, 0, 0))
			var water = cyl(0.038, 0.004, assets.plain(Color(0.45, 0.6, 0.7, 0.8), 0.05), Vector3(0, 0.07, 0), root)
			water.name = "water"
			water.visible = false
		"apple":
			if model == null:
				sphere(0.04, assets.plain(col, 0.45), Vector3(0, 0.038, 0), root, Vector3(1.0, 0.92, 1.0))
				cyl(0.003, 0.02, assets.plain(Color(0.3, 0.2, 0.1)), Vector3(0, 0.08, 0), root)
		"bread":
			if model == null:
				var loaf = CapsuleMesh.new()
				loaf.radius = 0.06
				loaf.height = 0.25
				var mi = mesh(loaf, assets.plain(col, 0.8), Vector3(0, 0.05, 0), root, Vector3(0, 0, PI / 2.0))
				mi.scale = Vector3(1.0, 1.0, 0.8)
		"ball":
			if model == null:
				sphere(0.11, assets.plain(col, 0.5), Vector3(0, 0.11, 0), root)
		"book":
			if model == null:
				box(Vector3(0.17, 0.035, 0.24), assets.plain(col, 0.6), Vector3(0, 0.0175, 0), root)
				box(Vector3(0.16, 0.03, 0.235), assets.plain(Color(0.93, 0.9, 0.82), 0.9), Vector3(0.006, 0.0175, 0), root)
			if str(t.title) != "":
				var title = Label3D.new()
				title.text = t.title
				title.font_size = 18
				title.pixel_size = 0.0006
				title.modulate = Color(0.95, 0.9, 0.75)
				title.position = Vector3(0, 0.0355, 0)
				title.rotation = Vector3(-PI / 2.0, 0, 0)
				title.double_sided = false
				root.add_child(title)
		"lamp":
			if model == null:
				var brass = assets.plain(Color(0.7, 0.55, 0.3), 0.3, 0.9)
				cyl(0.07, 0.025, brass, Vector3(0, 0.0125, 0), root)
				cyl(0.01, 0.22, brass, Vector3(0, 0.135, 0), root)
				var shade_mat = StandardMaterial3D.new()
				shade_mat.albedo_color = Color(0.95, 0.9, 0.78)
				shade_mat.roughness = 0.9
				shade_mat.emission_enabled = true
				shade_mat.emission = Color(1.0, 0.85, 0.6)
				shade_mat.emission_energy_multiplier = 0.0
				var shade = cyl(0.12, 0.14, shade_mat, Vector3(0, 0.28, 0), root, 0.07, Vector3.ZERO, false)
				shade.name = "shade"
			var light = OmniLight3D.new()
			light.name = "light"
			light.light_color = Color(1.0, 0.82, 0.6)
			light.light_energy = 1.4
			light.omni_range = 6.0
			light.omni_attenuation = 1.2
			light.shadow_enabled = true
			light.position = Vector3(0, 0.3, 0)
			light.visible = false
			root.add_child(light)
		"box":
			var wood = assets.plain(col, 0.6)
			var bw = 0.2
			var bh = 0.12
			var bd = 0.15
			var wall = 0.01
			if model == null:
				box(Vector3(bw, wall, bd), wood, Vector3(0, wall * 0.5, 0), root)
				box(Vector3(bw, bh, wall), wood, Vector3(0, bh * 0.5, bd * 0.5 - wall * 0.5), root)
				box(Vector3(bw, bh, wall), wood, Vector3(0, bh * 0.5, -bd * 0.5 + wall * 0.5), root)
				box(Vector3(wall, bh, bd), wood, Vector3(bw * 0.5 - wall * 0.5, bh * 0.5, 0), root)
				box(Vector3(wall, bh, bd), wood, Vector3(-bw * 0.5 + wall * 0.5, bh * 0.5, 0), root)
			var lid = Node3D.new()
			lid.name = "lid"
			lid.position = Vector3(0, bh, -bd * 0.5)
			root.add_child(lid)
			box(Vector3(bw + 0.006, 0.014, bd + 0.006), wood, Vector3(0, 0.007, bd * 0.5), lid)
			if str(t.label) != "":
				var label = Label3D.new()
				label.text = str(t.label).to_upper()
				label.font_size = 40
				label.pixel_size = 0.0012
				label.outline_size = 0
				label.modulate = Color(0.95, 0.92, 0.8)
				label.position = Vector3(0, bh * 0.5, bd * 0.5 + 0.002)
				root.add_child(label)
		"buttons":
			var colours = [Color(0.85, 0.3, 0.6), Color(0.3, 0.5, 0.85), Color(0.95, 0.85, 0.3), Color(0.3, 0.75, 0.4)]
			for i in 7:
				var a = i * 2.4
				cyl(0.012, 0.004, assets.plain(colours[i % colours.size()], 0.4), Vector3(0.025 * cos(a), 0.002 + 0.004 * (i % 3), 0.025 * sin(a)), root)
		"radio":
			if model == null:
				box(Vector3(0.22, 0.13, 0.09), assets.plain(col, 0.5), Vector3(0, 0.065, 0), root)
				box(Vector3(0.12, 0.08, 0.005), assets.plain(Color(0.2, 0.18, 0.15), 0.9), Vector3(-0.03, 0.065, 0.046), root)
				cyl(0.018, 0.01, assets.plain(Color(0.85, 0.8, 0.6), 0.3, 0.7), Vector3(0.07, 0.065, 0.048), root, -1.0, Vector3(PI / 2.0, 0, 0))
		"board":
			if model == null:
				box(Vector3(0.3, 0.02, 0.3), assets.plain(col, 0.6), Vector3(0, 0.01, 0), root)
				for i in 16:
					var ang = i * TAU / 18.0
					cyl(0.012, 0.004, assets.plain(Color(0.35, 0.3, 0.25) if i < 15 else Color(1.0, 0.8, 0.3), 0.7),
						Vector3(0.11 * cos(ang), 0.022, 0.11 * sin(ang)), root)
		"eggs":
			if model == null:
				for i in 3:
					sphere(0.022, assets.plain(col, 0.5), Vector3(-0.03 + 0.03 * i, 0.025, 0), root, Vector3(1.0, 1.3, 1.0))
		"potatoes":
			if model == null:
				for i in 3:
					sphere(0.035, assets.plain(col, 0.95), Vector3(-0.04 + 0.04 * i, 0.03, 0.01 * (i % 2)), root, Vector3(1.2, 0.8, 1.0))
		"meal":
			if model == null:
				cyl(0.09, 0.06, assets.plain(Color(0.93, 0.92, 0.88), 0.2), Vector3(0, 0.03, 0), root, 0.06, Vector3.ZERO, false)
				cyl(0.08, 0.01, assets.plain(col, 0.7), Vector3(0, 0.055, 0), root)
		"computer":
			# Its computer (docs/computer.md): a monitor facing the desk's chair (plan south,
			# Godot +z) and a keyboard. The picture is "computer_screen", unshaded: dark while
			# closed, lit when open; "computer_text" is the page on it (scripts/activities.gd).
			var shell = assets.plain(col, 0.4, 0.3)
			box(Vector3(0.16, 0.012, 0.12), shell, Vector3(0, 0.006, -0.06), root)
			box(Vector3(0.04, 0.12, 0.03), shell, Vector3(0, 0.07, -0.07), root)
			box(Vector3(0.52, 0.34, 0.03), shell, Vector3(0, 0.3, -0.06), root)
			var glass = StandardMaterial3D.new()
			glass.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
			glass.albedo_color = Color(0.03, 0.035, 0.04)
			var quad = QuadMesh.new()
			quad.size = Vector2(0.48, 0.3)
			var picture = mesh(quad, glass, Vector3(0, 0.3, -0.0445), root)
			picture.name = "computer_screen"
			var words = Label3D.new()
			words.name = "computer_text"
			words.text = ""
			words.font_size = 22
			words.pixel_size = 0.00055
			words.width = 0.44 / 0.00055
			words.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
			words.horizontal_alignment = HORIZONTAL_ALIGNMENT_LEFT
			words.vertical_alignment = VERTICAL_ALIGNMENT_TOP
			words.modulate = Color(0.08, 0.09, 0.12)
			words.outline_size = 0
			words.double_sided = false
			words.position = Vector3(-0.22, 0.44, -0.0405)       # its left edge, the top of the screen
			root.add_child(words)
			box(Vector3(0.42, 0.018, 0.14), assets.plain(Color(0.2, 0.21, 0.23), 0.6), Vector3(0, 0.009, 0.12), root)
		"tablet":
			# The house's tablet on its stand (world/video_call.py), facing the kitchen (plan south,
			# Godot +z), tilted back a little. Its picture is "tablet_screen", unshaded: the caller
			# during a call, a pale glow while it rings, dark otherwise (video_call.gd _show).
			var tab_case = assets.plain(col, 0.4, 0.2)
			box(Vector3(0.1, 0.012, 0.09), tab_case, Vector3(0, 0.006, -0.02), root)
			var tab_slab = Node3D.new()
			tab_slab.name = "slab"
			tab_slab.position = Vector3(0, 0.1, -0.02)
			tab_slab.rotation = Vector3(-0.2, 0, 0)
			root.add_child(tab_slab)
			box(Vector3(0.25, 0.18, 0.012), tab_case, Vector3.ZERO, tab_slab)
			var tab_glass = StandardMaterial3D.new()
			tab_glass.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
			tab_glass.albedo_color = Color(0.02, 0.02, 0.025)
			var tab_pane = QuadMesh.new()
			tab_pane.size = Vector2(0.23, 0.16)
			var tab_shown = mesh(tab_pane, tab_glass, Vector3(0, 0, 0.0065), tab_slab)
			tab_shown.name = "tablet_screen"
		"basket":
			if model == null:
				var wicker = assets.plain(col, 0.95)
				cyl(0.2, 0.25, wicker, Vector3(0, 0.125, 0), root, 0.22, Vector3.ZERO, false)
				var rim = TorusMesh.new()
				rim.inner_radius = 0.205
				rim.outer_radius = 0.235
				mesh(rim, wicker, Vector3(0, 0.25, 0), root)
		"mug":
			if model == null:
				var glaze = assets.plain(col, 0.3)
				cyl(0.04, 0.095, glaze, Vector3(0, 0.0475, 0), root, 0.042, Vector3.ZERO, true)
				var ring = TorusMesh.new()
				ring.inner_radius = 0.02
				ring.outer_radius = 0.028
				mesh(ring, glaze, Vector3(0.045, 0.05, 0), root, Vector3(PI / 2.0, 0, 0))
		"plate":
			if model == null:
				cyl(0.11, 0.015, assets.plain(col, 0.2), Vector3(0, 0.0075, 0), root, 0.12)
		"bottle":
			if model == null:
				var glass = assets.plain(Color(col.r, col.g, col.b, 0.85), 0.1, 0.2)
				cyl(0.035, 0.18, glass, Vector3(0, 0.09, 0), root)
				cyl(0.013, 0.07, glass, Vector3(0, 0.215, 0), root, 0.012)
		"vase":
			if model == null:
				cyl(0.05, 0.22, assets.plain(col, 0.25), Vector3(0, 0.11, 0), root, 0.035)
		"plant":
			if model == null:
				cyl(0.07, 0.12, assets.plain(Color(0.6, 0.35, 0.22), 0.9), Vector3(0, 0.06, 0), root, 0.085)
				sphere(0.11, assets.plain(col, 0.8), Vector3(0, 0.2, 0), root, Vector3(1.0, 0.9, 1.0))
		"magazine":
			if model == null:
				box(Vector3(0.21, 0.008, 0.28), assets.plain(col, 0.5), Vector3(0, 0.004, 0), root)
		"toy":
			if model == null:
				box(Vector3(0.08, 0.08, 0.08), assets.plain(col, 0.5), Vector3(0, 0.04, 0), root)
				sphere(0.035, assets.plain(col.lightened(0.3), 0.5), Vector3(0, 0.11, 0), root)
		"keys":
			if model == null:
				var ring2 = TorusMesh.new()
				ring2.inner_radius = 0.012
				ring2.outer_radius = 0.016
				mesh(ring2, assets.plain(col, 0.3, 0.9), Vector3(0, 0.003, 0), root)
				box(Vector3(0.05, 0.004, 0.015), assets.plain(col, 0.3, 0.9), Vector3(0.035, 0.003, 0), root)
		"remote":
			if model == null:
				box(Vector3(0.05, 0.02, 0.16), assets.plain(col, 0.4), Vector3(0, 0.01, 0), root)
		"candle":
			if model == null:
				cyl(0.025, 0.12, assets.plain(col, 0.6), Vector3(0, 0.06, 0), root)
		_:
			if model == null and not HouseProps.thing(t, root, assets):
				box(Vector3(t.size, t.size, t.size), assets.plain(col), Vector3(0, t.size * 0.5, 0), root)
	if model != null:
		var holder = Node3D.new()
		holder.add_child(model)
		var height = float(t.size)
		if str(t.kind) == "cup":
			height = 0.095
		assets.fit(model, Vector3(t.size * 1.6, height, t.size * 1.6), true)
		root.add_child(holder)
	HouseProps.lod(root, 12.0)                      # a small thing past 12 m is a pixel or two
	return root


## [Shape3D, offset of its centre above the thing's origin]
##
## The collision shape of a thing by kind (its physics body in the world: what it rests on,
## rolls and is grabbed by); a cube of its size for any other kind.
static func thing_shape(t) -> Array:
	match str(t.kind):
		"cup":
			var c = CylinderShape3D.new()
			c.radius = 0.045
			c.height = 0.095
			return [c, 0.0475]
		"apple":
			var s = SphereShape3D.new()
			s.radius = 0.04
			return [s, 0.04]
		"ball":
			var s2 = SphereShape3D.new()
			s2.radius = 0.11
			return [s2, 0.11]
		"bread":
			var b = BoxShape3D.new()
			b.size = Vector3(0.36, 0.1, 0.1)
			return [b, 0.05]
		"book":
			var b2 = BoxShape3D.new()
			b2.size = Vector3(0.17, 0.035, 0.24)
			return [b2, 0.0175]
		"lamp":
			var c2 = CylinderShape3D.new()
			c2.radius = 0.08
			c2.height = 0.35
			return [c2, 0.175]
		"box":
			var b3 = BoxShape3D.new()
			b3.size = Vector3(0.2, 0.13, 0.15)
			return [b3, 0.065]
		"computer":
			var b5 = BoxShape3D.new()
			b5.size = Vector3(0.52, 0.46, 0.3)
			return [b5, 0.23]
		"tablet":
			var b6 = BoxShape3D.new()
			b6.size = Vector3(0.26, 0.2, 0.12)
			return [b6, 0.1]
		"basket":
			var c3 = CylinderShape3D.new()
			c3.radius = 0.22
			c3.height = 0.25
			return [c3, 0.125]
	var b4 = BoxShape3D.new()
	var s3 = maxf(float(t.size), 0.03)
	b4.size = Vector3(s3, s3, s3)
	return [b4, s3 * 0.5]


## A cabinet open at the front with two shelves, and a door on its left hinge (the "door"
## node, which builder.set_opened swings): what is put in it is seen only while it is open.
static func _fridge(root: Node3D, furn: Dictionary, w: float, d: float, top: float, assets) -> void:
	var white = assets.plain(C.color_of(furn.get("color", [0.9, 0.9, 0.88])), 0.3, 0.1)
	var inner = assets.plain(Color(0.93, 0.95, 0.96), 0.4, 0.0)
	var t = 0.03
	var depth = d - 0.04                       # the body, behind the door
	var zc = -0.02
	box(Vector3(w, top, t), white, Vector3(0, top * 0.5, zc - depth * 0.5 + t * 0.5), root)
	for sx in [-1.0, 1.0]:
		box(Vector3(t, top, depth), white, Vector3(sx * (w * 0.5 - t * 0.5), top * 0.5, zc), root)
	box(Vector3(w, t, depth), white, Vector3(0, top - t * 0.5, zc), root)
	box(Vector3(w, t, depth), white, Vector3(0, t * 0.5, zc), root)
	for shelf in [0.45 * top, 0.75 * top]:    # things stand on the lower (world.gd inside_height)
		box(Vector3(w - 2.0 * t, 0.015, depth - t), inner, Vector3(0, shelf - 0.0075, zc + t * 0.5), root)
	var door = Node3D.new()
	door.name = "door"
	door.position = Vector3(-w * 0.5, 0.0, d * 0.5 - 0.02)
	root.add_child(door)
	var split = top * 0.62
	box(Vector3(w - 0.02, split - 0.02, 0.04), white, Vector3(w * 0.5, split * 0.5, 0), door)
	box(Vector3(w - 0.02, top - split - 0.02, 0.04), white, Vector3(w * 0.5, split + (top - split) * 0.5, 0), door)
	var steel = assets.material("metal")
	box(Vector3(0.02, 0.35, 0.03), steel, Vector3(w - 0.08, split - 0.25, 0.035), door)
	box(Vector3(0.02, 0.25, 0.03), steel, Vector3(w - 0.08, split + 0.2, 0.035), door)
	door.rotation.y = OPEN_DOOR if bool(furn.get("open", false)) else 0.0
