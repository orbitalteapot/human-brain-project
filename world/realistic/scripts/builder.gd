# Builds the static place from the layout: ground, floors, ceilings, roof, walls, windows,
# doors, the mirror, furniture, the hearth's fire and the garden. Used identically by the
# server and by the owner's visit client, so both have the same geometry and collisions.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Props = preload("res://scripts/props.gd")

var layout
var assets
var root: Node3D
var doors: Dictionary = {}        # id -> {pivot: Node3D, body: StaticBody3D, open_angle: float}
var mirrors: Dictionary = {}      # id -> {node, cover, plane_point: Vector3, normal: Vector3, size: Vector2, centre: Vector3}
var furniture_nodes: Dictionary = {}
var fires: Dictionary = {}        # furniture id -> {light, particles, embers}
var colliders: Dictionary = {}    # instance id -> {id, kind}
var fills: Array = []             # [{light, daylight}] daylight bounced indoors (no baked GI)
var screens: Dictionary = {}      # API 2: television id -> its picture's material (the film drawn on it)
var floors: Dictionary = {}       # room name -> its floor meshes (the day's floor material: house.gd)
var curtains: Dictionary = {}     # window id -> {a, b, left, right, inside: Vector2}
var furniture_bodies: Dictionary = {}
var scan: Node3D = null           # an imported home's scanned mesh, when it shows that


func build(parent: Node3D, the_layout, the_assets, high_quality: bool) -> Node3D:
	layout = the_layout
	assets = the_assets
	root = Node3D.new()
	root.name = "Place"
	parent.add_child(root)
	if layout.data.has("scan_mesh"):
		_scan_mesh(layout.data["scan_mesh"])  # first: if it cannot be loaded, the walls are drawn
	_ground()
	_floors_and_ceilings()
	for piece in layout.pieces:
		_piece(piece)
	_corners()
	for id in layout.mirrors:
		_mirror(layout.mirrors[id])
	for id in layout.furniture_order:
		_furniture(layout.furniture[id])
	_roof()
	_scenery()
	if high_quality:
		_probes()
	return root


func _static(name: String, id: String, kind: String, layer: int, mask: int = 0) -> StaticBody3D:
	var body = StaticBody3D.new()
	body.name = name
	body.collision_layer = layer
	body.collision_mask = mask
	body.set_meta("id", id)
	body.set_meta("kind", kind)
	return body


func _shape(body: CollisionObject3D, size: Vector3, pos: Vector3, rot_y: float = 0.0) -> void:
	var cs = CollisionShape3D.new()
	var shape = BoxShape3D.new()
	shape.size = size
	cs.shape = shape
	cs.position = pos
	cs.rotation.y = rot_y
	body.add_child(cs)


func _ground() -> void:
	var size = float(layout.data.get("scenery", {}).get("ground_size", 160.0))
	var body = _static("Ground", "floor", "floor", C.L_WORLD)
	root.add_child(body)
	_shape(body, Vector3(size, 1.0, size), Vector3(6, -0.5, 0))
	var plane = PlaneMesh.new()
	plane.size = Vector2(size, size)
	plane.subdivide_width = 8
	plane.subdivide_depth = 8
	var mi = MeshInstance3D.new()
	mi.mesh = plane
	mi.material_override = assets.material("grass", null, 1.0)
	var middle = C.v2(layout.data.get("scenery", {}).get("ground_centre", [6.0, 0.0]))
	mi.position = C.p2g(middle.x, middle.y, -0.002)
	body.position = C.p2g(middle.x - 6.0, middle.y, 0.0)
	root.add_child(mi)
	# A gravel path from the gate to the front door.
	var path: Array = layout.data.get("scenery", {}).get("path", [])
	if path.size() == 2:
		var a = C.v2(path[0])
		var b = C.v2(path[1])
		var p = PlaneMesh.new()
		p.size = Vector2(1.1, a.distance_to(b))
		var pm = MeshInstance3D.new()
		pm.mesh = p
		pm.material_override = assets.material("path")
		var mid = (a + b) * 0.5
		pm.position = C.p2g(mid.x, mid.y, 0.003)
		var pd = (b - a).normalized()
		pm.rotation.y = atan2(pd.x, -pd.y)
		root.add_child(pm)


func _floors_and_ceilings() -> void:
	for zone in layout.zones:
		if not bool(zone.get("indoor", false)):
			continue
		var r: Array = zone["rect"]
		var w = float(r[2]) - float(r[0])
		var d = float(r[3]) - float(r[1])
		var c = Vector2((float(r[0]) + float(r[2])) * 0.5, (float(r[1]) + float(r[3])) * 0.5)
		var floor_mat = assets.material(str(zone.get("floor", "floor_wood")), null, 1.0,
			C.color_of(zone["floor_shade"]) if zone.has("floor_shade") else null)
		var floor_mesh = Props.box(Vector3(w, 0.04, d), floor_mat, C.p2g(c.x, c.y, -0.02), root)
		floor_mesh.set_meta("floor_of", str(zone["name"]))
		floors.get_or_add(str(zone["name"]), []).append(floor_mesh)
		var ceil = Props.box(Vector3(w, 0.1, d), assets.material("ceiling"), C.p2g(c.x, c.y, layout.wall_height + 0.05), root)
		ceil.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
		# Long rooms (the hall) get a fill at each end, so a face at the mirror is lit.
		var spots := [c]
		if d > 2.5 * w:
			spots = [Vector2(c.x, float(r[1]) + d * 0.25), Vector2(c.x, float(r[1]) + d * 0.85)]
		elif w > 2.5 * d:
			spots = [Vector2(float(r[0]) + w * 0.25, c.y), Vector2(float(r[0]) + w * 0.85, c.y)]
		for sp in spots:
			var fill = OmniLight3D.new()
			fill.name = "fill_" + str(zone["name"])
			fill.position = C.p2g(sp.x, sp.y, layout.wall_height - 0.35)
			fill.omni_range = maxf(w, d) * (1.1 if spots.size() == 1 else 0.6)
			fill.omni_attenuation = 0.6
			fill.light_color = Color(0.95, 0.97, 1.0)
			fill.shadow_enabled = false
			fill.light_specular = 0.1
			root.add_child(fill)
			fills.append({"light": fill, "daylight": float(zone.get("daylight", 0.7))})
		var body = _static("ceiling_" + str(zone["name"]), "ceiling", "ceiling", C.L_WORLD)
		root.add_child(body)
		_shape(body, Vector3(w, 0.1, d), C.p2g(c.x, c.y, layout.wall_height + 0.05))


func _segment_box(a: Vector2, b: Vector2, z0: float, z1: float, thickness: float, mat: Material,
		parent: Node3D, extend: float = 0.0, offset: float = 0.0, layers: int = 1) -> MeshInstance3D:
	var dir = (b - a).normalized()
	var length = a.distance_to(b) + 2.0 * extend
	var normal = Vector2(-dir.y, dir.x)
	var mid = (a + b) * 0.5 + normal * offset
	var mi = Props.box(Vector3(length, z1 - z0, thickness), mat, C.p2g(mid.x, mid.y, (z0 + z1) * 0.5), parent)
	mi.rotation.y = dir.angle()
	mi.layers = layers
	return mi


func _outside_sign(a: Vector2, b: Vector2) -> float:
	# +1 when the outside of the house is on the left normal of a->b, -1 otherwise.
	var dir = (b - a).normalized()
	var normal = Vector2(-dir.y, dir.x)
	var mid = (a + b) * 0.5
	var middle: Vector2 = layout.centre()
	return 1.0 if (mid + normal * 0.3).distance_to(middle) > mid.distance_to(middle) else -1.0


func _mirror_wall(a: Vector2, b: Vector2) -> bool:
	for id in layout.mirrors:
		var m: Dictionary = layout.mirrors[id]
		if absf(a.y - b.y) < 0.01 and absf(a.y - m["a"].y) < 0.01:
			return true
		if absf(a.x - b.x) < 0.01 and absf(a.x - m["a"].x) < 0.01:
			return true
		if _on_mirror_line(a, m) and _on_mirror_line(b, m):
			return true                          # a wall at another angle (an imported home's)
	return false


func _on_mirror_line(p: Vector2, m: Dictionary) -> bool:
	var dir: Vector2 = (m["b"] - m["a"]).normalized()
	var rel: Vector2 = p - m["a"]
	return absf(rel.x * dir.y - rel.y * dir.x) < 0.02


func _on_any_mirror_line(p: Vector2) -> bool:
	for id in layout.mirrors:
		if _on_mirror_line(p, layout.mirrors[id]):
			return true
	return false


func _piece(piece: Dictionary) -> void:
	var kind: String = piece["kind"]
	var style: String = piece["style"]
	var a: Vector2 = piece["a"]
	var b: Vector2 = piece["b"]
	var t: float = layout.wall_thickness
	var H: float = layout.wall_height
	var dir = (b - a).normalized()
	var length = a.distance_to(b)
	var mid = (a + b) * 0.5
	var yaw = dir.angle()
	# The wall a mirror hangs on is hidden from reflection cameras (they look through it).
	var vis_layers = C.bit(C.V_MIRROR_WALL) if _mirror_wall(a, b) else C.bit(C.V_WORLD)
	var host: String = piece.get("host", kind)
	if kind == "wall" or kind == "fence":
		var height = H if kind == "wall" else layout.fence_height
		var body = _static(str(piece["id"]), str(piece["id"]), kind, C.L_WORLD | C.L_PARTITIONS)
		root.add_child(body)
		var th = t if kind == "wall" else 0.06
		_shape(body, Vector3(length, height, th), C.p2g(mid.x, mid.y, height * 0.5), yaw)
		_wall_visual(a, b, 0.0, height, style, kind == "wall", vis_layers)
		if kind == "fence":
			_fence_posts(a, b)
		return
	# Gaps: windows, doors, arches, the gate.
	if kind == "gate":
		var wood = assets.material("fence")
		for p in [a, b]:
			Props.box(Vector3(0.12, layout.fence_height + 0.2, 0.12), wood, C.p2g(p.x, p.y, (layout.fence_height + 0.2) * 0.5), root)
		return
	if host != "wall":
		return
	var top_z: float = layout.door_height if kind != "window" else layout.window_top
	# Above the opening: a lintel band.
	var lintel = _static(str(piece["id"]) + "_lintel", str(piece["id"]) + "_lintel", "wall", C.L_WORLD | C.L_PARTITIONS)
	root.add_child(lintel)
	_shape(lintel, Vector3(length, H - top_z, t), C.p2g(mid.x, mid.y, (top_z + H) * 0.5), yaw)
	_wall_visual(a, b, top_z, H, style, false, vis_layers)
	if kind == "window":
		var sill = _static(str(piece["id"]) + "_sill", str(piece["id"]) + "_sill", "wall", C.L_WORLD | C.L_PARTITIONS)
		root.add_child(sill)
		_shape(sill, Vector3(length, layout.window_sill, t), C.p2g(mid.x, mid.y, layout.window_sill * 0.5), yaw)
		_wall_visual(a, b, 0.0, layout.window_sill, style, false, vis_layers)
		var glass = _static(str(piece["id"]), str(piece["id"]), "window", C.L_GLASS | C.L_PARTITIONS)
		root.add_child(glass)
		_shape(glass, Vector3(length, top_z - layout.window_sill, 0.03), C.p2g(mid.x, mid.y, (layout.window_sill + top_z) * 0.5), yaw)
		var glass_mat = StandardMaterial3D.new()
		glass_mat.albedo_color = Color(0.85, 0.92, 0.95, 0.12)
		glass_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		glass_mat.roughness = 0.03
		glass_mat.metallic_specular = 0.9
		_segment_box(a, b, layout.window_sill, top_z, 0.01, glass_mat, root)
		var frame = assets.material("wood")
		_segment_box(a, b, layout.window_sill - 0.04, layout.window_sill, t + 0.08, frame, root, 0.05)
		_segment_box(a, b, (layout.window_sill + top_z) * 0.5 - 0.02, (layout.window_sill + top_z) * 0.5 + 0.02, 0.05, frame, root)
		for p in [a, b, mid]:
			var post = Props.box(Vector3(0.05, top_z - layout.window_sill, 0.06), frame, C.p2g(p.x, p.y, (layout.window_sill + top_z) * 0.5), root)
			post.rotation.y = yaw
		if layout.data.has("curtains"):
			_curtain(piece)
	elif kind == "door":
		_door(piece)
	elif kind == "arch":
		var frame2 = assets.material("wood")
		for p in [a, b]:
			var post2 = Props.box(Vector3(0.06, top_z, t + 0.04), frame2, C.p2g(p.x, p.y, top_z * 0.5), root)
			post2.rotation.y = yaw


func _corners() -> void:
	# A column where walls meet closes every corner and T-junction.
	var t: float = layout.wall_thickness
	var done = {}
	for line in layout.data.get("lines", []):
		if line.get("kind", "wall") != "wall":
			continue
		for key in ["a", "b"]:
			var p = C.v2(line[key])
			var k = "%.2f,%.2f" % [p.x, p.y]
			if done.has(k):
				continue
			done[k] = true
			var style: String = line.get("style", "interior")
			var mat = assets.material("wall_exterior" if style == "exterior" else "wall_plaster")
			# A hair thinner than the walls, so no face of it lies in a wall's face.
			var col = Props.box(Vector3(t * 0.96, layout.wall_height - 0.004, t * 0.96), mat, C.p2g(p.x, p.y, layout.wall_height * 0.5), root)
			col.layers = C.bit(C.V_MIRROR_WALL) if _on_any_mirror_line(p) else C.bit(C.V_WORLD)
			col.visible = bool(layout.data.get("walls_visible", true))
			var body = _static("corner_" + k, "corner", "wall", C.L_WORLD | C.L_PARTITIONS)
			root.add_child(body)
			_shape(body, Vector3(t, layout.wall_height, t), C.p2g(p.x, p.y, layout.wall_height * 0.5))


func _wall_visual(a: Vector2, b: Vector2, z0: float, z1: float, style: String, full: bool, layers: int) -> void:
	if not bool(layout.data.get("walls_visible", true)) and style != "fence":
		return                                   # the scanned mesh shows this wall (collision stays)
	var t: float = layout.wall_thickness
	var extend = 0.0
	if style == "fence":
		_segment_box(a, b, z1 - 0.1, z1, 0.05, assets.material("fence"), root, 0.0, 0.0, layers)
		_segment_box(a, b, z1 * 0.4, z1 * 0.4 + 0.08, 0.04, assets.material("fence"), root, 0.0, 0.0, layers)
		return
	var inside = assets.material("wall_plaster")
	if style == "exterior":
		var s = _outside_sign(a, b)
		_segment_box(a, b, z0, z1, t * 0.5, assets.material("wall_exterior"), root, extend, s * t * 0.25, layers)
		_segment_box(a, b, z0, z1, t * 0.5, inside, root, extend, -s * t * 0.25, layers)
		if z0 < 0.01:
			_segment_box(a, b, 0.0, 0.1, 0.012, assets.material("wood"), root, 0.0, -s * (t * 0.5 + 0.006), layers)
	else:
		_segment_box(a, b, z0, z1, t, inside, root, extend, 0.0, layers)
		if z0 < 0.01:
			for s2 in [-1.0, 1.0]:
				_segment_box(a, b, 0.0, 0.1, 0.012, assets.material("wood"), root, 0.0, s2 * (t * 0.5 + 0.006), layers)


func _fence_posts(a: Vector2, b: Vector2) -> void:
	var n = maxi(1, int(a.distance_to(b) / 1.8))
	var wood = assets.material("fence")
	for i in n + 1:
		var p = a.lerp(b, float(i) / n)
		Props.box(Vector3(0.09, layout.fence_height + 0.05, 0.09), wood, C.p2g(p.x, p.y, (layout.fence_height + 0.05) * 0.5), root)
	var length = a.distance_to(b)
	var dir = (b - a).normalized()
	var boards = int(length / 0.14)
	for i in boards:
		var p2 = a + dir * (0.07 + i * 0.14)
		var board = Props.box(Vector3(0.1, layout.fence_height - 0.12, 0.02), wood, C.p2g(p2.x, p2.y, (layout.fence_height - 0.12) * 0.5 + 0.06), root)
		board.rotation.y = dir.angle()


func _door(piece: Dictionary) -> void:
	var info: Dictionary = layout.doors[piece["id"]]
	var a: Vector2 = info["a"]
	var b: Vector2 = info["b"]
	var hinge = a if info["hinge"] == "start" else b
	var other = b if info["hinge"] == "start" else a
	var along = (other - hinge).normalized()
	var width = hinge.distance_to(other) - 0.02
	var pivot = Node3D.new()
	pivot.name = "door_" + str(piece["id"])
	pivot.position = C.p2g(hinge.x, hinge.y, 0.0)
	pivot.rotation.y = along.angle()
	root.add_child(pivot)
	var body = _static("door_body", str(piece["id"]), "door", C.L_WORLD | C.L_PARTITIONS)
	pivot.add_child(body)
	var h: float = layout.door_height - 0.01
	_shape(body, Vector3(width, h, 0.045), Vector3(width * 0.5 + 0.01, h * 0.5, 0))
	var wood = assets.material("wood", info["color"])
	Props.box(Vector3(width, h, 0.045), wood, Vector3(width * 0.5 + 0.01, h * 0.5, 0), pivot)
	for py in [0.55, 1.45]:
		Props.box(Vector3(width * 0.7, 0.6, 0.012), assets.material("wood_dark", info["color"].darkened(0.2)), Vector3(width * 0.5 + 0.01, py, 0.027), pivot)
		Props.box(Vector3(width * 0.7, 0.6, 0.012), assets.material("wood_dark", info["color"].darkened(0.2)), Vector3(width * 0.5 + 0.01, py, -0.027), pivot)
	var metal = assets.material("metal")
	for side in [-1.0, 1.0]:
		Props.sphere(0.03, metal, Vector3(width - 0.07, 1.0, side * 0.05), pivot)
	# Which way it swings: towards the room it opens into.
	var normal = Vector2(-along.y, along.x)
	var to: Vector2 = info["opens_to"]
	var side_sign = 1.0 if (to - hinge).dot(normal) > 0.0 else -1.0
	var open_angle = side_sign * deg_to_rad(95.0)
	doors[piece["id"]] = {"pivot": pivot, "body": body, "open_angle": open_angle, "base_yaw": pivot.rotation.y}
	set_door(str(piece["id"]), bool(info["open"]), false)
	var frame = assets.material("wood")
	var yaw = along.angle()
	for p in [a, b]:
		var post = Props.box(Vector3(0.06, layout.door_height, layout.wall_thickness + 0.04), frame, C.p2g(p.x, p.y, layout.door_height * 0.5), root)
		post.rotation.y = yaw


func set_door(id: String, open: bool, animate: bool = true) -> void:
	if not doors.has(id):
		return
	var d: Dictionary = doors[id]
	var pivot: Node3D = d["pivot"]
	var target: float = d["base_yaw"] + (d["open_angle"] if open else 0.0)
	if animate and pivot.is_inside_tree():
		var tw = pivot.create_tween()
		tw.tween_property(pivot, "rotation:y", target, 0.6).set_trans(Tween.TRANS_SINE).set_ease(Tween.EASE_IN_OUT)
	else:
		pivot.rotation.y = target


func set_opened(id: String, open: bool, animate: bool = true) -> void:
	# Furniture with a door (the fridge, props.gd): its door swung open or shut.
	if not furniture_nodes.has(id):
		return
	var door: Node3D = furniture_nodes[id].find_child("door", true, false)
	if door == null:
		return
	var target: float = Props.OPEN_DOOR if open else 0.0
	if animate and door.is_inside_tree():
		door.create_tween().tween_property(door, "rotation:y", target, 0.5).set_trans(Tween.TRANS_SINE)
	else:
		door.rotation.y = target


func _mirror(m: Dictionary) -> void:
	var a: Vector2 = m["a"]
	var b: Vector2 = m["b"]
	var front: Vector2 = m["front"]
	var t: float = layout.wall_thickness
	var surface_offset = t * 0.5 + 0.012
	var mid = (a + b) * 0.5 + front * surface_offset
	var width = a.distance_to(b)
	var height = float(m["z1"]) - float(m["z0"])
	var node = Node3D.new()
	node.name = "mirror_" + str(m["id"])
	node.position = C.p2g(mid.x, mid.y, (float(m["z0"]) + float(m["z1"])) * 0.5)
	# Face the room: the node's +Z (towards the viewer of a QuadMesh) along the front normal.
	node.rotation.y = C.heading_to_yaw(front.angle()) + PI
	root.add_child(node)
	var frame = assets.material("wood_dark")
	for side in [-1.0, 1.0]:
		Props.box(Vector3(0.06, height + 0.12, 0.03), frame, Vector3(side * (width * 0.5 + 0.03), 0, -0.005), node)
		Props.box(Vector3(width + 0.12, 0.06, 0.03), frame, Vector3(0, side * (height * 0.5 + 0.03), -0.005), node)
	# Under the glass a dull backing, seen when no reflection is rendered (headless) or covered.
	var backing = Props.box(Vector3(width, height, 0.004), assets.plain(Color(0.55, 0.58, 0.6), 0.15, 0.6), Vector3(0, 0, -0.006), node)
	backing.name = "backing"
	var cover = Node3D.new()
	cover.name = "cover"
	node.add_child(cover)
	var cloth = assets.material("fabric", Color(0.55, 0.5, 0.42))
	Props.box(Vector3(width + 0.2, height + 0.15, 0.02), cloth, Vector3(0, 0.02, 0.03), cover)
	for i in 5:
		Props.box(Vector3(0.05, height + 0.1, 0.03), cloth, Vector3(-width * 0.5 + (i + 0.5) * width / 5.0, 0.0, 0.045), cover)
	cover.visible = bool(m["covered"])
	# The frame, backing and cloth hang on the mirror wall: hidden from reflection cameras,
	# which look out through the glass from behind it.
	for n in node.find_children("*", "VisualInstance3D", true, false):
		n.layers = C.bit(C.V_MIRROR_WALL)
	var normal_g = Vector3(front.x, 0, -front.y)
	mirrors[m["id"]] = {"node": node, "cover": cover, "backing": backing, "normal": normal_g,
		"point": node.position, "size": Vector2(width, height), "surfaces": {}}


func set_mirror_covered(id: String, covered: bool) -> void:
	if mirrors.has(id):
		mirrors[id]["cover"].visible = covered
		for s in mirrors[id]["surfaces"].values():
			s.visible = not covered


func _furniture(furn: Dictionary) -> void:
	var body = _static("furniture_" + str(furn["id"]), str(furn["id"]), str(furn["kind"]), C.L_WORLD)
	root.add_child(body)
	furniture_bodies[furn["id"]] = body
	for b in furn["boxes"]:
		var c = Vector2((float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5)
		var top = float(b[4])
		_shape(body, Vector3(float(b[2]) - float(b[0]), top, float(b[3]) - float(b[1])), C.p2g(c.x, c.y, top * 0.5))
	_furniture_visual(furn)
	if bool(furn.get("fire", false)):
		_fire(furn)


func _furniture_visual(furn: Dictionary) -> void:
	var visual: Node3D = null
	if str(furn.get("visual", "")) == "scan" and scan != null:
		visual = Node3D.new()                    # the scanned mesh shows it
		visual.name = "furn_" + str(furn["id"])
	elif str(furn.get("mesh", "")) != "":
		visual = _own_mesh(furn)
	if visual == null:
		visual = Props.furniture(furn, assets)
	root.add_child(visual)
	furniture_nodes[furn["id"]] = visual
	var picture = visual.find_child("screen", true, false)
	if picture != null:
		screens[furn["id"]] = picture.material_override


func _own_mesh(furn: Dictionary) -> Node3D:
	# An imported home's own mesh for a piece (homes/NAME/meshes/...), fitted to its box.
	var path = str(furn["mesh"])
	if not path.is_absolute_path() and not path.begins_with("res://"):
		path = layout.dir.path_join(path)
	var model: Node3D = assets.load_file_scene(path)
	if model == null:
		return null
	var root_node = Node3D.new()
	root_node.name = "furn_" + str(furn["id"])
	var centre: Vector2 = furn["center"]
	root_node.position = C.p2g(centre.x, centre.y, 0.0)
	var ext: Array = furn["extent"]
	var holder = Node3D.new()
	holder.add_child(model)
	assets.fit(model, Vector3(float(ext[2]) - float(ext[0]), float(furn["top"]), float(ext[3]) - float(ext[1])), false)
	root_node.add_child(holder)
	return root_node


func rebuild_furniture(id: String, furn: Dictionary, delta: Vector2 = Vector2.ZERO) -> void:
	# A piece moved or recoloured by the day's variation: its body moves, its visual is redrawn.
	if furniture_bodies.has(id) and delta != Vector2.ZERO:
		furniture_bodies[id].position += Vector3(delta.x, 0.0, -delta.y)
	if furniture_nodes.has(id):
		var old: Node3D = furniture_nodes[id]
		old.get_parent().remove_child(old)
		old.queue_free()
	var had_screen = screens.has(id)
	var picture_texture = screens[id].albedo_texture if had_screen else null
	_furniture_visual(furn)
	if had_screen and screens.has(id) and picture_texture != null:
		screens[id].albedo_texture = picture_texture
		screens[id].albedo_color = Color.WHITE


func restyle(the_layout) -> void:
	# The day's materials: every surface drawn with its role's material again (the role may
	# be drawn with another fetched material today, and shaded), each room's floor its own.
	for n in root.find_children("*", "MeshInstance3D", true, false):
		var mi: MeshInstance3D = n
		if mi.has_meta("floor_of"):
			var zone: Dictionary = the_layout.zone(str(mi.get_meta("floor_of")))
			mi.material_override = assets.material(str(zone.get("floor", "floor_wood")), null, 1.0,
				C.color_of(zone["floor_shade"]) if zone.has("floor_shade") else null)
			continue
		var mat = mi.material_override
		if mat != null and mat.has_meta("role"):
			mi.material_override = assets.material(str(mat.get_meta("role")),
				mat.get_meta("tint") if mat.has_meta("tint") else null, float(mat.get_meta("scale", 1.0)),
				mat.get_meta("shade") if mat.has_meta("shade") else null)


func _curtain(piece: Dictionary) -> void:
	# Two curtains inside a window, drawn back to the day's share (visual only: sight and
	# light in the logic pass the window as before).
	var a: Vector2 = piece["a"]
	var b: Vector2 = piece["b"]
	var dir = (b - a).normalized()
	var normal = Vector2(-dir.y, dir.x)
	var s = _outside_sign(a, b) if piece.get("style", "") == "exterior" else 1.0
	var inside = -normal * s * (layout.wall_thickness * 0.5 + 0.06)
	var cloth = assets.material("linen", Color(0.82, 0.76, 0.66))
	var z0 = layout.window_sill - 0.15
	var z1 = minf(layout.window_top + 0.15, layout.wall_height - 0.05)
	var panels = []
	for i in 2:
		var mi = Props.box(Vector3(1.0, z1 - z0, 0.03), cloth, Vector3.ZERO, root)
		mi.rotation.y = dir.angle()
		panels.append(mi)
	curtains[piece["id"]] = {"a": a, "b": b, "inside": inside, "z0": z0, "z1": z1, "left": panels[0], "right": panels[1]}
	set_curtains(str(piece["id"]), float(layout.curtains.get(piece["id"], 1.0)))


func set_curtains(id: String, share_open: float) -> void:
	if not curtains.has(id):
		return
	var c: Dictionary = curtains[id]
	var a: Vector2 = c["a"]
	var b: Vector2 = c["b"]
	var length = a.distance_to(b)
	var dir = (b - a).normalized()
	var w = maxf(0.12, (1.0 - clampf(share_open, 0.0, 1.0)) * 0.5 * length + 0.06)
	var z = (float(c["z0"]) + float(c["z1"])) * 0.5
	var left: Vector2 = a + dir * (w * 0.5 - 0.06) + c["inside"]
	var right: Vector2 = b - dir * (w * 0.5 - 0.06) + c["inside"]
	c["left"].scale = Vector3(w, 1.0, 1.0)
	c["left"].position = C.p2g(left.x, left.y, z)
	c["right"].scale = Vector3(w, 1.0, 1.0)
	c["right"].position = C.p2g(right.x, right.y, z)


func _scan_mesh(spec: Dictionary) -> void:
	# An imported home's scanned mesh, placed as the importer aligned it (rotated about the
	# vertical, scaled, moved): plan = rotate(scale * (x, -z)) + offset, height = scale * y + offset z.
	var path = str(spec.get("file", ""))
	if not path.is_absolute_path() and not path.begins_with("res://"):
		path = layout.dir.path_join(path)
	var model: Node3D = assets.load_file_scene(path)
	if model == null:
		push_warning("the scanned mesh %s could not be loaded; the house is drawn from its description" % path)
		layout.data["walls_visible"] = true
		return
	var holder = Node3D.new()
	holder.name = "scan"
	var off: Array = spec.get("offset", [0.0, 0.0, 0.0])
	holder.position = C.p2g(float(off[0]), float(off[1]), float(off[2]) if off.size() > 2 else 0.0)
	holder.rotation.y = deg_to_rad(float(spec.get("rotation_deg", 0.0)))
	holder.scale = Vector3.ONE * float(spec.get("scale", 1.0))
	holder.add_child(model)
	root.add_child(holder)
	scan = holder


func set_screen(id: String, image) -> void:
	# The television's picture: a film frame (Image), or dark (null).
	var mat: StandardMaterial3D = screens.get(id, null)
	if mat == null:
		return
	if image == null:
		if mat.albedo_texture != null:
			mat.albedo_texture = null
			mat.albedo_color = Color(0.02, 0.02, 0.025)
		return
	var tex: ImageTexture = mat.albedo_texture
	if tex != null and tex.get_width() == image.get_width() and tex.get_height() == image.get_height():
		tex.update(image)
	else:
		mat.albedo_texture = ImageTexture.create_from_image(image)
	mat.albedo_color = Color.WHITE


func _fire(furn: Dictionary) -> void:
	var centre: Vector2 = furn["center"]
	var top = float(furn["top"])
	var ext: Array = furn["extent"]
	var back_x = float(ext[0]) + 0.55
	var pos = C.p2g(back_x, centre.y, top + 0.12)
	if furn.get("facing", null) != null:
		# A hearth facing elsewhere (an imported home's): the fire 0.55 m in from its back.
		var dir = Vector2(cos(float(furn["facing"])), sin(float(furn["facing"])))
		var depth = absf(dir.x) * (float(ext[2]) - float(ext[0])) + absf(dir.y) * (float(ext[3]) - float(ext[1]))
		var spot: Vector2 = centre - dir * (depth * 0.5) + dir * minf(0.55, depth * 0.9)
		pos = C.p2g(spot.x, spot.y, top + 0.12)
	var light = OmniLight3D.new()
	light.light_color = Color(1.0, 0.55, 0.25)
	light.light_energy = 2.2
	light.omni_range = 7.0
	light.shadow_enabled = true
	light.position = pos + Vector3(0, 0.2, 0)
	root.add_child(light)
	var flames = CPUParticles3D.new()
	flames.amount = 64
	flames.lifetime = 0.7
	flames.emission_shape = CPUParticles3D.EMISSION_SHAPE_BOX
	flames.emission_box_extents = Vector3(0.12, 0.02, 0.25)
	flames.direction = Vector3(0, 1, 0)
	flames.spread = 12.0
	flames.gravity = Vector3(0, 0.6, 0)
	flames.initial_velocity_min = 0.2
	flames.initial_velocity_max = 0.45
	flames.scale_amount_min = 0.5
	flames.scale_amount_max = 1.0
	var quad = QuadMesh.new()
	quad.size = Vector2(0.12, 0.18)
	var fmat = StandardMaterial3D.new()
	fmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	fmat.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	fmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	fmat.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	fmat.vertex_color_use_as_albedo = true
	fmat.albedo_color = Color(1.0, 0.55, 0.18, 0.7)
	quad.material = fmat
	flames.mesh = quad
	var ramp = Gradient.new()
	ramp.set_color(0, Color(1.0, 0.8, 0.3, 0.9))
	ramp.set_color(1, Color(0.8, 0.15, 0.02, 0.0))
	flames.color_ramp = ramp
	flames.position = pos
	root.add_child(flames)
	fires[furn["id"]] = {"light": light, "flames": flames}
	set_fire(str(furn["id"]), bool(furn.get("lit", false)))


func set_fire(id: String, lit: bool) -> void:
	if fires.has(id):
		fires[id]["light"].visible = lit
		fires[id]["flames"].emitting = lit
		fires[id]["flames"].visible = lit


func daylight(level: float, gi: bool, tint: Color = Color(0.95, 0.97, 1.0)) -> void:
	# What daylight bounces round a room through its windows and doors; with real-time GI
	# (SDFGI) the engine does most of it and the fill is only a touch.
	for f in fills:
		var light: OmniLight3D = f["light"]
		light.light_color = tint
		light.light_energy = (0.35 if gi else 1.1) * level * float(f["daylight"])
		light.visible = light.light_energy > 0.01


func flicker(time: float) -> void:
	for f in fires.values():
		var light: OmniLight3D = f["light"]
		if light.visible:
			light.light_energy = 2.0 + 0.35 * sin(time * 13.0) + 0.25 * sin(time * 7.3 + 1.3) + 0.15 * sin(time * 23.0)


func _roof() -> void:
	var roof: Dictionary = layout.data.get("scenery", {}).get("roof", {})
	if roof.is_empty():
		return
	var H: float = layout.wall_height
	var ridge = float(roof.get("ridge_height", 4.4))
	var over = float(roof.get("overhang", 0.4))
	var mat = assets.material(str(roof.get("material", "roof")))
	# House footprint 0..12 x 0..8, ridge along x at y = 4.
	var run = 4.0 + over
	var rise = ridge - H
	var angle = atan2(rise, 4.0)
	var slope = run / cos(angle)
	for side in [-1.0, 1.0]:
		var yc = 4.0 + side * run * 0.5
		var zc = ridge - tan(angle) * run * 0.5 + 0.06
		var mi = Props.box(Vector3(12.0 + 2.0 * over, 0.12, slope), mat, C.p2g(6.0, yc, zc), root)
		mi.rotation.x = -side * angle
		mi.layers = C.bit(C.V_MIRROR_WALL)
	# Gable ends.
	for x in [0.0, 12.0]:
		var st = SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		var p0 = C.p2g(x, 0.0, H)
		var p1 = C.p2g(x, 8.0, H)
		var p2 = C.p2g(x, 4.0, ridge)
		for v in [p0, p2, p1, p0, p1, p2]:
			st.add_vertex(v)
		st.generate_normals()
		var gm = MeshInstance3D.new()
		gm.mesh = st.commit()
		gm.material_override = assets.material("wall_exterior")
		gm.layers = C.bit(C.V_MIRROR_WALL)
		root.add_child(gm)


func _scenery() -> void:
	var trees: Array = layout.data.get("scenery", {}).get("trees", [])
	var i = 0
	for t in trees:
		var p = C.v2(t)
		var visual = Props.furniture({"id": "scenery_tree_%d" % i, "kind": "tree", "extent": [p.x - 0.3, p.y - 0.3, p.x + 0.3, p.y + 0.3],
			"center": p, "top": 4.0, "model": "tree"}, assets)
		visual.scale = Vector3.ONE * (1.2 + 0.25 * (i % 3))
		root.add_child(visual)
		if p.y > 8.0:
			for n in visual.find_children("*", "VisualInstance3D", true, false):
				n.layers = C.bit(C.V_MIRROR_WALL)
		var body = _static("scenery_tree_%d" % i, "scenery", "tree", C.L_WORLD)
		root.add_child(body)
		_shape(body, Vector3(0.5, 3.0, 0.5), C.p2g(p.x, p.y, 1.5))
		i += 1


var season: Dictionary = {}        # what the garden looks like now (set_season)


func set_season(view: Dictionary) -> void:
	# Snow in the garden, the tree as the year has it, the flag up or down (visual only).
	season = view


func _probes() -> void:
	for zone in layout.zones:
		if not bool(zone.get("indoor", false)):
			continue
		var r: Array = zone["rect"]
		var probe = ReflectionProbe.new()
		var w = float(r[2]) - float(r[0])
		var d = float(r[3]) - float(r[1])
		probe.size = Vector3(w, layout.wall_height, d)
		probe.position = C.p2g((float(r[0]) + float(r[2])) * 0.5, (float(r[1]) + float(r[3])) * 0.5, layout.wall_height * 0.5)
		probe.box_projection = true
		probe.interior = true
		probe.update_mode = ReflectionProbe.UPDATE_ONCE
		root.add_child(probe)
