# Builds the static place from the layout: ground, floors, ceilings, roof, walls, windows,
# doors, the mirror, furniture, the hearth's fire and the garden. Used identically by the
# server and by the owner's visit client, so both have the same geometry and collisions.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Props = preload("res://scripts/props.gd")
const HouseProps = preload("res://scripts/house_props.gd")

var layout
var assets
var root: Node3D
var doors: Dictionary = {}        # id -> {pivot: Node3D, body: StaticBody3D, open_angle: float}
var mirrors: Dictionary = {}      # id -> {node, cover, plane_point: Vector3, normal: Vector3, size: Vector2, centre: Vector3}
var furniture_nodes: Dictionary = {}
var fires: Dictionary = {}        # furniture id -> {light, particles, embers}
var lamps: Dictionary = {}        # each room's lamp: id -> {light: OmniLight3D, shade: its emissive material}
var colliders: Dictionary = {}    # instance id -> {id, kind}
var fills: Array = []             # [{light, daylight}] daylight bounced indoors (no baked GI)
var screens: Dictionary = {}      # API 2: television id -> its picture's material (the film drawn on it)
var floors: Dictionary = {}       # room name -> its floor meshes (the day's floor material: house.gd)
var curtains: Dictionary = {}     # window id -> {a, b, left, right, inside: Vector2}
var furniture_bodies: Dictionary = {}
var scan: Node3D = null           # an imported home's scanned mesh, when it shows that
var by_ticks := false             # lockstep: particles move by the world's ticks (advance_particles), not frames
var _particles: Array = []        # every particle system drawn here (the fires' flames, the bonfire, snowfall)
var _particle_time := 0.0         # the ticks' time asked of them since the last frame was drawn


## Builds the whole place under ``parent`` from a layout: an imported home's scanned mesh
## first (if it cannot be loaded, the walls are drawn instead), then the ground, floors and
## ceilings, every wall piece and gap, the corners, mirrors, furniture, the rooms' lamps,
## the roof and the garden; with ``high_quality``, a reflection probe per room. The server
## and the visit client call it alike, so both have the same geometry and collisions.
func build(parent: Node3D, the_layout, the_assets, high_quality: bool) -> Node3D:
	layout = the_layout
	assets = the_assets
	assets.house_look = layout.data.get("look", {}).get("materials", {})     # the house's own look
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
	for id in layout.lights:
		_lamp(layout.lights[id])
	load("res://scripts/decor.gd").new().dress(root, layout, assets, curtains, high_quality)     # for the eye only
	_roof()
	_scenery()
	HouseProps.garden(root, layout, assets, high_quality)   # for the eye only
	if high_quality:
		_probes()
	return root


## A StaticBody3D on the given collision layers, tagged with the id and kind that sight and
## touch report when a ray hits it.
func _static(name: String, id: String, kind: String, layer: int, mask: int = 0) -> StaticBody3D:
	var body = StaticBody3D.new()
	body.name = name
	body.collision_layer = layer
	body.collision_mask = mask
	body.set_meta("id", id)
	body.set_meta("kind", kind)
	return body


## A box collision shape of ``size`` centred at ``pos`` (turned by ``rot_y``) on a body.
func _shape(body: CollisionObject3D, size: Vector3, pos: Vector3, rot_y: float = 0.0) -> void:
	var cs = CollisionShape3D.new()
	var shape = BoxShape3D.new()
	shape.size = size
	cs.shape = shape
	cs.position = pos
	cs.rotation.y = rot_y
	body.add_child(cs)


## The ground: a large grass plane with a collision slab under it (scenery.ground_size, 160
## m by default, around ground_centre), and the gravel path from the gate to the front door
## when the description has one.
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


## Each indoor room's floor (its day's material, kept by room for ``restyle``) and ceiling
## (which collides), and a soft fill light under the ceiling for the daylight that comes in
## (``daylight``); a long room gets one at each end.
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


## A box along the plan segment a..b from height z0 to z1, ``thickness`` thick, offset
## sideways by ``offset`` and lengthened by ``extend`` at each end, on the given visual
## layers: how walls, sills and trim are drawn.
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


## +1 when the outside of the house is on the left normal of a->b, -1 otherwise: the side
## with no room on it when only one side has one (a garden's outbuilding too), else the side
## away from the house's middle.
func _outside_sign(a: Vector2, b: Vector2) -> float:
	var dir = (b - a).normalized()
	var normal = Vector2(-dir.y, dir.x)
	var mid = (a + b) * 0.5
	var left_in := _indoor_at(mid + normal * 0.3)
	if left_in != _indoor_at(mid - normal * 0.3):
		return -1.0 if left_in else 1.0
	var middle: Vector2 = layout.centre()
	return 1.0 if (mid + normal * 0.3).distance_to(middle) > mid.distance_to(middle) else -1.0


## Whether a point of the plan is in an indoor room.
func _indoor_at(p: Vector2) -> bool:
	for zone in layout.zones:
		if layout._rect_has(zone["rect"], p):
			return bool(zone.get("indoor", false))
	return false


## Whether the wall piece a..b is the one a mirror hangs on (it is hidden from reflection
## cameras, which look out through it).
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


## Whether a plan point lies on a mirror's line (within 2 cm).
func _on_mirror_line(p: Vector2, m: Dictionary) -> bool:
	var dir: Vector2 = (m["b"] - m["a"]).normalized()
	var rel: Vector2 = p - m["a"]
	return absf(rel.x * dir.y - rel.y * dir.x) < 0.02


## Whether a plan point lies on any mirror's line.
func _on_any_mirror_line(p: Vector2) -> bool:
	for id in layout.mirrors:
		if _on_mirror_line(p, layout.mirrors[id]):
			return true
	return false


## One piece of a wall or fence line. A wall or fence piece collides (it stops sight and
## muffles sound) and is drawn. A gap in a wall gets what is around it: a lintel above, and
## for a window a sill below, glass that stops bodies but not sight, its frame and its
## curtains; a door its leaf (``_door``); an arch its posts. A gate in a fence is two posts.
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
		var frame = assets.material("trim")
		# The sill board stands a little proud of the wall below, so the wall's top never shows through.
		_segment_box(a, b, layout.window_sill - 0.04, layout.window_sill + 0.006, t + 0.08, frame, root, 0.05)
		_segment_box(a, b, (layout.window_sill + top_z) * 0.5 - 0.02, (layout.window_sill + top_z) * 0.5 + 0.02, 0.05, frame, root)
		for p in [a, b, mid]:
			var post = Props.box(Vector3(0.05, top_z - layout.window_sill, 0.06), frame, C.p2g(p.x, p.y, (layout.window_sill + top_z) * 0.5), root)
			post.rotation.y = yaw
		if layout.data.has("curtains"):
			_curtain(piece)
	elif kind == "door":
		_door(piece)
	elif kind == "arch":
		var frame2 = assets.material("trim")
		for p in [a, b]:
			var post2 = Props.box(Vector3(0.06, top_z, t + 0.04), frame2, C.p2g(p.x, p.y, top_z * 0.5), root)
			post2.rotation.y = yaw


## A column where walls meet closes every corner and T-junction.
##
## Each is drawn a hair thinner than the walls and collides at their full thickness.
func _corners() -> void:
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


## Draws a stretch of wall from height z0 to z1: a fence's rails, or a wall's two faces (the
## outside in the house's cladding, the inside in plaster, or each room's own paint where
## the house's look gives one) and, at floor level, the skirting. Nothing for a wall the
## scanned mesh shows.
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
	var dir = (b - a).normalized()
	var normal = Vector2(-dir.y, dir.x)
	var painted: bool = not layout.data.get("look", {}).get("walls", {}).is_empty()
	if style == "exterior":
		var s = _outside_sign(a, b)
		_segment_box(a, b, z0, z1, t * 0.5, assets.material("wall_exterior"), root, extend, s * t * 0.25, layers)
		if painted:
			for part in _by_room(a, b, -normal * s * 0.3):
				_segment_box(part[0], part[1], z0, z1, t * 0.5, part[2], root, 0.0, -s * t * 0.25, layers)
		else:
			_segment_box(a, b, z0, z1, t * 0.5, inside, root, extend, -s * t * 0.25, layers)
		if z0 < 0.01:
			_segment_box(a, b, 0.0, 0.1, 0.012, assets.material("trim"), root, 0.0, -s * (t * 0.5 + 0.006), layers)
	elif painted:
		# Each side painted its room's colour (the house's look), room by room along it.
		for s3 in [-1.0, 1.0]:
			for part in _by_room(a, b, normal * s3 * 0.3):
				_segment_box(part[0], part[1], z0, z1, t * 0.5, part[2], root, 0.0, s3 * t * 0.25, layers)
		if z0 < 0.01:
			for s2 in [-1.0, 1.0]:
				_segment_box(a, b, 0.0, 0.1, 0.012, assets.material("trim"), root, 0.0, s2 * (t * 0.5 + 0.006), layers)
	else:
		_segment_box(a, b, z0, z1, t, inside, root, extend, 0.0, layers)
		if z0 < 0.01:
			for s2 in [-1.0, 1.0]:
				_segment_box(a, b, 0.0, 0.1, 0.012, assets.material("trim"), root, 0.0, s2 * (t * 0.5 + 0.006), layers)


## The stretch a..b cut where the room on its ``side`` changes (at the rooms' edges), each
## piece with that room's wall: [[from, to, material], ...].
func _by_room(a: Vector2, b: Vector2, side: Vector2) -> Array:
	var cuts := [0.0, 1.0]
	var length := a.distance_to(b)
	for zone in layout.zones:
		var r: Array = zone["rect"]
		for k in 4:
			var edge := float(r[k])
			var along := a.x if k % 2 == 0 else a.y
			var span := (b.x - a.x) if k % 2 == 0 else (b.y - a.y)
			if absf(span) > 1e-6:
				var f := (edge - along) / span
				if f > 1e-4 and f < 1.0 - 1e-4:
					cuts.append(f)
	cuts.sort()
	var out := []
	for i in cuts.size() - 1:
		if (float(cuts[i + 1]) - float(cuts[i])) * length < 0.01:
			continue
		var from := a.lerp(b, float(cuts[i]))
		var to := a.lerp(b, float(cuts[i + 1]))
		out.append([from, to, _room_wall((from + to) * 0.5 + side)])
	return out


## The inside wall of the room at ``p``: painted in its colour when the house's look gives
## one (house.json look.walls), else as drawn.
func _room_wall(p: Vector2) -> Material:
	var colours: Dictionary = layout.data.get("look", {}).get("walls", {})
	var room: String = layout.zone_at(p)
	if colours.has(room):
		return assets.material("wall_plaster", C.color_of(colours[room]))
	return assets.material("wall_plaster")


## A fence's posts every 1.8 m or so and its boards every 14 cm.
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
		# The boards cast no shadow: a low winter sun drew their thin shadows across the whole
		# garden as moiré in the shadow map, which no camera would show.
		board.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


## A door in its gap: a leaf on a pivot at its hinge that collides (shut, it stops sight and
## muffles sound), two panels a side, handles, its frame, and the way it swings (95 degrees
## toward the room it opens into); shown open or shut as the description says.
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
	var frame = assets.material("trim")
	var yaw = along.angle()
	for p in [a, b]:
		var post = Props.box(Vector3(0.06, layout.door_height, layout.wall_thickness + 0.04), frame, C.p2g(p.x, p.y, layout.door_height * 0.5), root)
		post.rotation.y = yaw


## Keeps a particle system drawn here (``advance_particles``) and returns it. By ticks
## (lockstep), it does not move with the frames (speed_scale 0), its randomness is seeded,
## and it is processed after the network server, which ticks in its own callbacks: what a
## being sees of a fire or of snow falling is decided by the world's ticks, as everything
## else it sees, never by how many frames fell between them.
func _particles_of(p: CPUParticles3D) -> CPUParticles3D:
	if by_ticks:
		p.speed_scale = 0.0
		p.use_fixed_seed = true
		p.seed = _particles.size() + 1
		p.process_priority = 1000
	_particles.append(p)
	return p


## One tick of the particles' time (by_ticks): each moves on ``seconds`` when it is next
## processed, in the frame the tick is drawn in. Godot keeps one request a frame (a second
## replaces the first), so the time of every tick since the last frame was drawn is asked
## for together (``_particles_drawn`` starts it again): as far on, in one step. (Ticks come
## a frame each while a being waits for its view; several to a frame only when none does,
## or when the admin's "advance" or a scenario steps the world.) Headless, nothing is drawn
## or asked.
func advance_particles(seconds: float) -> void:
	if DisplayServer.get_name() == "headless":
		return
	if not RenderingServer.frame_pre_draw.is_connected(_particles_drawn):
		RenderingServer.frame_pre_draw.connect(_particles_drawn)
	_particle_time += seconds
	for p in _particles:
		if is_instance_valid(p):
			p.request_particles_process(_particle_time)


## Just before a frame is drawn: the particles have taken the ticks' time asked of them.
func _particles_drawn() -> void:
	_particle_time = 0.0


## Opens or shuts a door: swung over 0.6 s when ``animate``, else at once.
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


## Furniture with a door (the fridge, props.gd): its door swung open or shut.
func set_opened(id: String, open: bool, animate: bool = true) -> void:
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


## A mirror on its wall: a node facing the room with its frame, a dull backing (seen when no
## reflection is drawn, as on a headless server) and the cloth that covers it; all of it on
## the mirror-wall layer, so reflection cameras do not see it. The reflections themselves
## are eyes.gd's MirrorViews, which use what is kept here.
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


## Covers or uncovers a mirror: the cloth shown, every viewer's reflection hidden, or the
## other way round.
func set_mirror_covered(id: String, covered: bool) -> void:
	if mirrors.has(id):
		mirrors[id]["cover"].visible = covered
		for s in mirrors[id]["surfaces"].values():
			s.visible = not covered


## A piece of furniture: a static body with a box shape for each of its boxes, its visual,
## and its fire if it has one.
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


## Draws a piece: nothing of its own when the scanned mesh shows it, else the home's own
## mesh for it, else props.gd's. A tree is dressed for the season; a television's picture
## material is kept for ``set_screen``.
func _furniture_visual(furn: Dictionary) -> void:
	var visual: Node3D = null
	_trees.erase(furniture_nodes.get(furn["id"], null))
	if str(furn.get("visual", "")) == "scan" and scan != null:
		visual = Node3D.new()                    # the scanned mesh shows it
		visual.name = "furn_" + str(furn["id"])
	elif str(furn.get("mesh", "")) != "":
		visual = _own_mesh(furn)
	if visual == null:
		visual = Props.furniture(furn, assets)
	root.add_child(visual)
	furniture_nodes[furn["id"]] = visual
	if str(furn["kind"]) != "tree" and furn.get("screen", null) == null:
		# Drawn only near the eye that looks: a piece of furniture past 14 m (more for a large
		# one) is a few pixels, and the large house's far rooms cost no draws.
		HouseProps.lod(visual, maxf(14.0, 6.0 * float(furn.get("size", 1.0))))
	if str(furn["kind"]) == "tree":
		_trees.append(visual)
		if not season.is_empty():
			_dress_tree(visual, _leaves_of(str(season.get("date", ""))),
				clampf(float(season.get("snow_cm", 0.0)) / SNOW_COVER_CM, 0.0, 1.0))
	var picture = visual.find_child("screen", true, false)
	if picture != null:
		screens[furn["id"]] = picture.material_override


## An imported home's own mesh for a piece (homes/NAME/meshes/...), fitted to its box.
func _own_mesh(furn: Dictionary) -> Node3D:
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


## A piece moved or recoloured by the day's variation: its body moves, its visual is redrawn.
##
## A television keeps the picture it was showing.
func rebuild_furniture(id: String, furn: Dictionary, delta: Vector2 = Vector2.ZERO) -> void:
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


## The day's materials: every surface drawn with its role's material again (the role may
## be drawn with another material today, and shaded), each room's floor its own.
func restyle(the_layout) -> void:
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


## Two curtains inside a window, drawn back to the day's share (visual only: sight and
## light in the logic pass the window as before).
func _curtain(piece: Dictionary) -> void:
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


## Draws a window's curtains back so that ``share_open`` of the window shows (never narrower
## than 12 cm each).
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


## An imported home's scanned mesh, placed as the importer aligned it (rotated about the
## vertical, scaled, moved): plan = rotate(scale * (x, -z)) + offset, height = scale * y + offset z.
##
## When it cannot be loaded, the walls are drawn from the description instead.
func _scan_mesh(spec: Dictionary) -> void:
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


## The television's picture: a film frame (Image), or dark (null).
##
## The texture is updated in place when the frame's size is unchanged.
func set_screen(id: String, image) -> void:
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


## A fire in a hearth or stove: a warm light that flickers (``flicker``) and, in an open
## hearth, flame particles; in a stove the light falls from just before its glass, where
## props.gd's glow shows the fire. A hearth facing elsewhere (an imported home's) has its
## fire 0.55 m in from its back.
func _fire(furn: Dictionary) -> void:
	var centre: Vector2 = furn["center"]
	var top = float(furn["top"])
	var ext: Array = furn["extent"]
	var back_x = float(ext[0]) + 0.55
	var pos = C.p2g(back_x, centre.y, top + 0.12)
	var stove := str(furn.get("style", "")) == "vedovn"
	if stove:
		# A wood-burning stove: the fire is behind its glass door (props.gd's "glow"); its light
		# falls into the room from just before the glass, lower and warmer than an open fire's.
		pos = C.p2g(float(ext[2]) + 0.12, centre.y, 0.5)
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
	light.position = pos + Vector3(0, 0.2 if not stove else 0.0, 0)
	root.add_child(light)
	if stove:
		fires[furn["id"]] = {"light": light, "flames": null}
		set_fire(str(furn["id"]), bool(furn.get("lit", false)))
		return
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
	root.add_child(_particles_of(flames))
	fires[furn["id"]] = {"light": light, "flames": flames}
	set_fire(str(furn["id"]), bool(furn.get("lit", false)))


## Lights or puts out a fire: its light, flames and a stove's glow.
func set_fire(id: String, lit: bool) -> void:
	if fires.has(id):
		fires[id]["light"].visible = lit
		if fires[id]["flames"] != null:
			fires[id]["flames"].emitting = lit
			fires[id]["flames"].visible = lit
		var glow = furniture_nodes[id].find_child("glow", true, false) if furniture_nodes.has(id) else null
		if glow != null:
			glow.visible = lit


## A room's lamp (layout.gd's lights): a ceiling lamp, a white glass shade on a cord, or a
## standing lamp on its pole, and a real light under it; a switch plate on the wall by the
## room's way in. Nothing of it collides: the logic's lamp is light and a switch, not a body.
func _lamp(spec: Dictionary) -> void:
	var at: Vector2 = spec["at"]
	var z := float(spec["z"])
	var node := Node3D.new()
	node.name = "lamp_" + str(spec["id"])
	root.add_child(node)
	var metal: StandardMaterial3D = assets.plain(Color(0.2, 0.2, 0.21), 0.4, 0.8)
	var glass := StandardMaterial3D.new()
	glass.albedo_color = Color(0.96, 0.95, 0.92)
	glass.roughness = 0.35
	glass.emission_enabled = true
	glass.emission = Color(1.0, 0.86, 0.66)
	glass.emission_energy_multiplier = 0.0
	if z >= 1.9:
		Props.cyl(0.006, layout.wall_height - z - 0.1, metal, C.p2g(at.x, at.y, (layout.wall_height + z + 0.1) * 0.5), node)
		Props.cyl(0.05, 0.02, metal, C.p2g(at.x, at.y, layout.wall_height - 0.01), node)
		Props.cyl(0.19, 0.2, glass, C.p2g(at.x, at.y, z), node, 0.07)
	else:
		Props.cyl(0.15, 0.03, metal, C.p2g(at.x, at.y, 0.015), node)
		Props.cyl(0.012, z - 0.1, metal, C.p2g(at.x, at.y, (z - 0.1) * 0.5), node)
		Props.cyl(0.2, 0.26, glass, C.p2g(at.x, at.y, z), node, 0.14)
	var sw: Vector2 = spec["switch"]
	var plate: MeshInstance3D = Props.box(Vector3(0.08, 0.12, 0.08), assets.plain(Color(0.95, 0.95, 0.93), 0.4), C.p2g(sw.x, sw.y, C.SWITCH_HEIGHT), node)
	plate.name = "switch"
	for part in node.get_children():           # the glass lets the light through: no shadow of it
		(part as GeometryInstance3D).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var light := OmniLight3D.new()
	light.name = "light"
	light.light_color = Color(1.0, 0.84, 0.64)
	light.light_energy = 1.0
	light.omni_range = 7.5
	light.omni_attenuation = 1.3
	light.shadow_enabled = true
	light.position = C.p2g(at.x, at.y, z - 0.15)
	node.add_child(light)
	lamps[str(spec["id"])] = {"light": light, "shade": glass}
	set_light(str(spec["id"]), bool(spec.get("lit", false)))


## Switches a room's lamp: its light, and its glass shade glowing.
func set_light(id: String, lit: bool) -> void:
	if lamps.has(id):
		lamps[id]["light"].visible = lit
		(lamps[id]["shade"] as StandardMaterial3D).emission_energy_multiplier = 3.0 if lit else 0.0


## What daylight bounces round a room through its windows and doors; with real-time GI
## (SDFGI) the engine does most of it and the fill is only a touch.
func daylight(level: float, gi: bool, tint: Color = Color(0.95, 0.97, 1.0)) -> void:
	for f in fills:
		var light: OmniLight3D = f["light"]
		light.light_color = tint
		light.light_energy = (0.35 if gi else 1.1) * level * float(f["daylight"])
		light.visible = light.light_energy > 0.01


## Moves each lit fire's brightness with three sine waves of unrelated periods, so it never
## visibly repeats; called every frame.
func flicker(time: float) -> void:
	for f in fires.values():
		var light: OmniLight3D = f["light"]
		if light.visible:
			light.light_energy = 2.0 + 0.35 * sin(time * 13.0) + 0.25 * sin(time * 7.3 + 1.3) + 0.15 * sin(time * 23.0)


## The roof when the description has one: two pitched slopes over the house's footprint
## (``_roof_frame``), a ridge cap and the gable ends, all hidden from reflection cameras. Each
## gable stands on its end wall's outer face (not its centre line, half a wall behind it, where
## the rooms' ceilings end: their edge showed through as a light line over the wall, and the
## wall's top as a step), reaching to the long walls' outer faces and a little down over the
## wall's top, its sloping edges under the roof's slopes.
func _roof() -> void:
	var f := _roof_frame()
	if f.is_empty():
		return
	var mat = assets.material(str(f["material"]))
	var H: float = layout.wall_height
	var ridge: float = f["ridge"]
	var run: float = f["run"]
	var angle: float = f["angle"]
	var long: float = float(f["length"]) + 2.0 * float(f["over"])
	for side in [-1.0, 1.0]:
		var zc = ridge - tan(angle) * run * 0.5 + 0.06
		var mi = Props.box(Vector3(long, 0.12, f["slope"]), mat, Vector3.ZERO, root)
		mi.name = "roof_slope_%d" % int(side > 0.0)
		_on_slope(f, mi, side, zc)
	# The ridge, capped (the two slopes leave a notch where they meet).
	var cap = Props.box(Vector3(long, 0.14, 0.32), mat, Vector3.ZERO, root)
	cap.name = "roof_ridge"
	_on_ridge(f, cap, ridge + 0.05)
	# Gable ends, on the end walls' outer faces.
	var b: Array = f["box"]
	var ends: Array = [b[0], b[2]] if f["along_x"] else [b[1], b[3]]
	var half_wall: float = layout.wall_thickness * 0.5
	var low: float = H - tan(angle) * half_wall - 0.01      # under the slopes at the long walls' faces
	for k in ends.size():
		var e: float = ends[k] + (half_wall if k == 1 else -half_wall)
		var st = SurfaceTool.new()
		st.begin(Mesh.PRIMITIVE_TRIANGLES)
		var p0 = C.p2g(e, b[1] - half_wall, low) if f["along_x"] else C.p2g(b[0] - half_wall, e, low)
		var p1 = C.p2g(e, b[3] + half_wall, low) if f["along_x"] else C.p2g(b[2] + half_wall, e, low)
		var p2 = C.p2g(e, f["cy"], ridge) if f["along_x"] else C.p2g(f["cx"], e, ridge)
		for v in [p0, p2, p1, p0, p1, p2]:
			st.add_vertex(v)
		st.generate_normals()
		var gm = MeshInstance3D.new()
		gm.name = "roof_gable_%d" % k
		gm.mesh = st.commit()
		gm.material_override = assets.material("wall_exterior")
		gm.layers = C.bit(C.V_MIRROR_WALL)
		root.add_child(gm)


## The roof's frame, from the description's scenery.roof: its footprint [x0, y0, x1, y1] (the
## roof's own "footprint" when it gives one, else the rectangle that holds the house's walls:
## the designed house's 12 x 8 m from the origin, an imported home's own), its ridge along
## the longer side through the middle, the ridge's height, the overhang, and what follows: how
## far a slope runs from the ridge past the eaves, how steep it is and how long. {} without a
## roof (or without walls to put one on).
func _roof_frame() -> Dictionary:
	var roof: Dictionary = layout.data.get("scenery", {}).get("roof", {})
	if roof.is_empty():
		return {}
	var b := [INF, INF, -INF, -INF]
	var given = roof.get("footprint", null)
	if given is Array and given.size() == 4:
		b = [float(given[0]), float(given[1]), float(given[2]), float(given[3])]
	else:
		for line in layout.data.get("lines", []):
			if str(line.get("kind", "wall")) != "wall":
				continue
			for key in ["a", "b"]:
				var p := C.v2(line[key])
				b = [minf(b[0], p.x), minf(b[1], p.y), maxf(b[2], p.x), maxf(b[3], p.y)]
	if b[0] >= b[2] or b[1] >= b[3]:
		return {}
	var along_x: bool = b[2] - b[0] >= b[3] - b[1]
	var half: float = (b[3] - b[1]) * 0.5 if along_x else (b[2] - b[0]) * 0.5    # ridge to eaves
	var over := float(roof.get("overhang", 0.4))
	var ridge := float(roof.get("ridge_height", 4.4))
	var run := half + over
	var angle := atan2(ridge - layout.wall_height, half)
	return {"box": b, "along_x": along_x, "cx": (b[0] + b[2]) * 0.5, "cy": (b[1] + b[3]) * 0.5,
		"length": b[2] - b[0] if along_x else b[3] - b[1], "ridge": ridge, "over": over, "run": run,
		"angle": angle, "slope": run / cos(angle), "material": str(roof.get("material", "roof"))}


## Lays a box made along the ridge (its length on x, its slope on z) on one side's slope
## (``side`` -1 or 1), its middle at height ``z``, tilted to the roof's pitch, hidden from
## reflection cameras. A ridge along y is the same box turned a quarter round first.
func _on_slope(f: Dictionary, mi: MeshInstance3D, side: float, z: float) -> void:
	var run: float = f["run"]
	if f["along_x"]:
		mi.position = C.p2g(f["cx"], f["cy"] + side * run * 0.5, z)
		mi.rotation.x = -side * f["angle"]
	else:
		# Turned a quarter (its length along plan y), the tilt's high edge faces east: side 1's
		# slope is the one west of the ridge.
		mi.position = C.p2g(f["cx"] - side * run * 0.5, f["cy"], z)
		mi.rotation = Vector3(-side * f["angle"], PI / 2.0, 0.0)
	mi.layers = C.bit(C.V_MIRROR_WALL)


## Lays a box made along the ridge (its length on x) on the ridge, at height ``z``, hidden
## from reflection cameras.
func _on_ridge(f: Dictionary, mi: MeshInstance3D, z: float) -> void:
	mi.position = C.p2g(f["cx"], f["cy"], z)
	if not f["along_x"]:
		mi.rotation.y = PI / 2.0
	mi.layers = C.bit(C.V_MIRROR_WALL)


## The garden: the season's scenery (snow, snowfall), the flagpole, the shoe shelf, the fire
## pit and the trees (each a little larger than the one before, and colliding at its trunk);
## the trees beyond the house's north side are hidden from reflection cameras.
func _scenery() -> void:
	_season_scenery()
	var scenery: Dictionary = layout.data.get("scenery", {})
	if scenery.has("flagpole"):
		_flagpole(C.v2(scenery["flagpole"]))
	if scenery.has("shoe_shelf"):
		_shoe_shelf(scenery["shoe_shelf"])
	if scenery.has("fire_pit"):
		_fire_pit(C.v2(scenery["fire_pit"]))
	var trees: Array = layout.data.get("scenery", {}).get("trees", [])
	var i = 0
	for t in trees:
		var p = C.v2(t)
		var visual = Props.furniture({"id": "scenery_tree_%d" % i, "kind": "tree", "extent": [p.x - 0.3, p.y - 0.3, p.x + 0.3, p.y + 0.3],
			"center": p, "top": 4.0, "model": "tree"}, assets)
		visual.scale = Vector3.ONE * (1.2 + 0.25 * (i % 3))
		root.add_child(visual)
		_trees.append(visual)
		if p.y > 8.0:
			for n in visual.find_children("*", "VisualInstance3D", true, false):
				n.layers = C.bit(C.V_MIRROR_WALL)
		var body = _static("scenery_tree_%d" % i, "scenery", "tree", C.L_WORLD)
		root.add_child(body)
		_shape(body, Vector3(0.5, 3.0, 0.5), C.p2g(p.x, p.y, 1.5))
		i += 1


var season: Dictionary = {}        # what the garden looks like now (set_season)
var _snow_ground: Node3D = null
var _snow_roof: Array = []
var _snowfall: Array = []         # CPUParticles3D round the house (none fall through its roof)
var _trees: Array = []             # Node3D visuals of the garden's and the scenery's trees
var _flag: Node3D = null
var _pennant: Node3D = null
var _bonfire: Node3D = null        # the fire pit's fire (Midsummer Eve)
const SNOW_COVER_CM := 5.0        # snow covers the ground at this depth, in patches below it (world/eyes.py)


## Snow lying in the garden and on the roof, falling when it snows; the trees as the year has
## them; the flag up on a flag day, the pennant otherwise (visual only: the logic is the
## world's, scripts/seasons.gd). A world without a date: summer, as the house was drawn.
##
## Nothing is redrawn when the view is the same as before.
func set_season(view: Dictionary) -> void:
	var key := "%s|%.1f|%s|%s|%s" % [str(view.get("date", "")), float(view.get("snow_cm", 0.0)),
		str(view.get("snowing", false)), str(view.get("flag", false)), str(view.get("bonfire", false))]
	if key == str(season.get("key", "")):
		return
	season = view.duplicate()
	season["key"] = key
	var cover := clampf(float(view.get("snow_cm", 0.0)) / SNOW_COVER_CM, 0.0, 1.0)
	if _snow_ground != null:
		var mat := (_snow_ground.get_child(0) as MeshInstance3D).material_override as StandardMaterial3D
		if mat.transparency == BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR:
			_snow_ground.visible = cover > 0.0
			mat.alpha_scissor_threshold = clampf(1.0 - cover, 0.02, 0.98)
		else:
			_snow_ground.visible = cover >= 0.5          # the owner's snow texture: lying or not
	for slab in _snow_roof:
		slab.visible = cover > 0.3
	HouseProps.season(furniture_nodes, layout, str(view.get("date", "")), cover)    # the beds through the year
	HouseProps.garden_season(root, str(view.get("date", "")), cover)              # the flowers along the house
	for fall in _snowfall:
		fall.emitting = bool(view.get("snowing", false))
		fall.visible = fall.emitting
	var leaves := _leaves_of(str(view.get("date", "")))
	for tree in _trees:
		_dress_tree(tree, leaves, cover)
	if _flag != null:
		_flag.visible = bool(view.get("flag", false))
		_pennant.visible = not _flag.visible
	if _bonfire != null:
		var lit := bool(view.get("bonfire", false))
		_bonfire.visible = lit
		for n in _bonfire.find_children("*", "CPUParticles3D", true, false):
			n.emitting = lit


## What a tree in Oslo wears: "summer" without a date (as drawn), "spring" (May), "autumn"
## (from late September through October), "bare" (November to April).
static func _leaves_of(date: String) -> String:
	if date.length() < 10:
		return "summer"
	var month := int(date.substr(5, 2))
	var day := int(date.substr(8, 2))
	if month <= 4 or month >= 11:
		return "bare"
	if month == 5:
		return "spring"
	if month == 10 or (month == 9 and day >= 20):
		return "autumn"
	return "summer"


## Dresses a tree for the season: a drawn tree's crown in spring, summer or autumn colours,
## or bare twigs (with snow on them under snow); the owner's model keeps its leaves, frosted
## white under snow.
func _dress_tree(tree: Node3D, leaves: String, cover: float) -> void:
	var crown := tree.find_children("leaves*", "MeshInstance3D", true, false)
	if crown.is_empty():
		# The owner's model: frosted white under snow (it keeps its leaves).
		var frost: StandardMaterial3D = null
		if cover > 0.3:
			frost = assets.plain(Color(0.95, 0.96, 1.0, 0.45), 0.9)
			frost.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		for n in tree.find_children("*", "GeometryInstance3D", true, false):
			(n as GeometryInstance3D).material_overlay = frost
		return
	var colours := {"spring": Color(0.42, 0.62, 0.24), "summer": Color(0.22, 0.42, 0.16), "autumn": Color(0.78, 0.48, 0.12)}
	for n in crown:
		n.visible = leaves != "bare"
		if leaves != "bare":
			n.material_override = assets.material("leaves", colours[leaves] if leaves != "summer" else null)
	for n in tree.find_children("twig*", "MeshInstance3D", true, false):
		n.visible = leaves == "bare"
	for n in tree.find_children("snow*", "MeshInstance3D", true, false):
		n.visible = cover > 0.3 and leaves == "bare"


## Snow over the ground (patchy below SNOW_COVER_CM; the gravel path stays clear, as swept),
## on the roof, and falling: hidden until set_season says.
func _season_scenery() -> void:
	var size = float(layout.data.get("scenery", {}).get("ground_size", 160.0))
	var mat: StandardMaterial3D = assets.material("snow").duplicate()
	if mat.albedo_texture == null:
		# Patches: the snow's alpha a seamless noise, cut at 1 - cover (set_season), so a thin
		# snow lies in drifts and a deep one everywhere.
		mat.albedo_texture = _snow_patches()
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		mat.alpha_scissor_threshold = 0.5
		mat.uv1_triplanar = true
		mat.uv1_world_triplanar = true
		mat.uv1_scale = Vector3.ONE / 9.0
	# The ground round the house, not under it (its floors are at the ground's height): four
	# strips about the rooms' outline, just above the grass and below the path.
	_snow_ground = Node3D.new()
	_snow_ground.name = "snow_ground"
	_snow_ground.visible = false
	root.add_child(_snow_ground)
	var middle = C.v2(layout.data.get("scenery", {}).get("ground_centre", [6.0, 0.0]))
	var g := [middle.x - size * 0.5, middle.y - size * 0.5, middle.x + size * 0.5, middle.y + size * 0.5]
	var h := [INF, INF, -INF, -INF]
	for zone in layout.zones:
		if bool(zone.get("indoor", false)):
			var r: Array = zone["rect"]
			h = [minf(h[0], float(r[0])), minf(h[1], float(r[1])), maxf(h[2], float(r[2])), maxf(h[3], float(r[3]))]
	if h[0] == INF:
		h = [middle.x, middle.y, middle.x, middle.y]
	var t: float = layout.wall_thickness * 0.5
	h = [h[0] - t, h[1] - t, h[2] + t, h[3] + t]
	for strip in [[g[0], g[1], g[2], h[1]], [g[0], h[3], g[2], g[3]], [g[0], h[1], h[0], h[3]], [h[2], h[1], g[2], h[3]]]:
		var plane := PlaneMesh.new()
		plane.size = Vector2(float(strip[2]) - float(strip[0]), float(strip[3]) - float(strip[1]))
		var piece := MeshInstance3D.new()
		piece.mesh = plane
		piece.material_override = mat
		piece.position = C.p2g((float(strip[0]) + float(strip[2])) * 0.5, (float(strip[1]) + float(strip[3])) * 0.5, 0.001)
		_snow_ground.add_child(piece)
	var f := _roof_frame()
	if not f.is_empty():
		var run: float = f["run"]
		var angle: float = f["angle"]
		var long: float = float(f["length"]) + 2.0 * float(f["over"])
		for side in [-1.0, 1.0]:
			var zc = float(f["ridge"]) - tan(angle) * run * 0.5 + 0.06
			var slab = Props.box(Vector3(long, 0.08, float(f["slope"]) - 0.1), assets.material("snow"), Vector3.ZERO, root)
			slab.name = "roof_snow_%d" % int(side > 0.0)
			_on_slope(f, slab, side, zc + 0.1 / cos(angle))
			slab.visible = false
			_snow_roof.append(slab)
		var ridge_snow = Props.box(Vector3(long, 0.2, 0.5), assets.material("snow"), Vector3.ZERO, root)
		ridge_snow.name = "roof_snow_ridge"
		_on_ridge(f, ridge_snow, float(f["ridge"]) + 0.12)
		ridge_snow.visible = false
		_snow_roof.append(ridge_snow)
	if DisplayServer.get_name() == "headless":
		return                                   # nothing to see falling
	var flake = QuadMesh.new()
	flake.size = Vector2(0.03, 0.03)
	var fmat = StandardMaterial3D.new()
	fmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	fmat.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	fmat.albedo_color = Color(0.95, 0.96, 1.0)
	flake.material = fmat
	# Four boxes of falling snow round the house's outline (h), out to 16 m.
	var reach := 16.0
	for box in [[h[0] - reach, h[1] - reach, h[2] + reach, h[1]], [h[0] - reach, h[3], h[2] + reach, h[3] + reach],
			[h[0] - reach, h[1], h[0], h[3]], [h[2], h[1], h[2] + reach, h[3]]]:
		var w := float(box[2]) - float(box[0])
		var d := float(box[3]) - float(box[1])
		var fall := CPUParticles3D.new()
		fall.name = "snowfall"
		fall.amount = maxi(50, int(w * d * 2.5))
		fall.lifetime = 9.0
		fall.preprocess = 9.0
		fall.emission_shape = CPUParticles3D.EMISSION_SHAPE_BOX
		fall.emission_box_extents = Vector3(w * 0.5, 0.5, d * 0.5)
		fall.direction = Vector3(0.0, -1, 0)
		fall.spread = 8.0
		fall.gravity = Vector3(0, -0.4, 0)
		fall.initial_velocity_min = 0.6
		fall.initial_velocity_max = 1.0
		fall.mesh = flake
		fall.position = C.p2g((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5, 7.0)
		fall.emitting = false
		fall.visible = false
		root.add_child(_particles_of(fall))
		_snowfall.append(fall)


static var _patches: Texture2D = null


## A seamless noise texture for snow (made once): white, its alpha the noise, so cutting it
## at a threshold leaves drifts.
static func _snow_patches() -> Texture2D:
	if _patches == null:
		var noise := FastNoiseLite.new()
		noise.seed = 11
		noise.frequency = 0.02
		noise.fractal_octaves = 4
		var grey := noise.get_seamless_image(256, 256)
		var img := Image.create(256, 256, false, Image.FORMAT_RGBA8)
		for y in 256:
			for x in 256:
				var v := grey.get_pixel(x, y).r
				img.set_pixel(x, y, Color(0.97 + 0.03 * v, 0.98 + 0.02 * v, 1.0, clampf(v * 1.4 - 0.2, 0.0, 1.0)))
		img.generate_mipmaps()
		_patches = ImageTexture.create_from_image(img)
	return _patches


## A white flagpole in the garden (visual only: nobody walks there; the logic has none), with
## the Norwegian flag on flag days and the pennant (vimpel) the rest of the time.
func _flagpole(at: Vector2) -> void:
	var white = assets.plain(Color(0.94, 0.94, 0.92), 0.4)
	var height := 7.0
	Props.box(Vector3(0.35, 0.12, 0.35), assets.plain(Color(0.6, 0.6, 0.58), 0.9), C.p2g(at.x, at.y, 0.06), root)
	Props.cyl(0.055, height, white, C.p2g(at.x, at.y, height * 0.5), root, 0.035)
	Props.sphere(0.07, assets.plain(Color(0.85, 0.68, 0.25), 0.3, 0.8), C.p2g(at.x, at.y, height + 0.06), root)
	_flag = Node3D.new()
	_flag.name = "flag"
	_flag.position = C.p2g(at.x, at.y, height - 0.62)
	root.add_child(_flag)
	var quad := QuadMesh.new()
	quad.size = Vector2(1.65, 1.2)                  # 22:16
	var fmat := StandardMaterial3D.new()
	fmat.albedo_texture = _flag_texture()
	fmat.cull_mode = BaseMaterial3D.CULL_DISABLED
	fmat.roughness = 0.8
	Props.mesh(quad, fmat, Vector3(0.88, 0, 0), _flag)
	_flag.rotation.y = PI / 4.0                       # flying north-east, in a south-westerly breeze
	_flag.visible = false
	_pennant = Node3D.new()
	_pennant.name = "pennant"
	_pennant.position = C.p2g(at.x, at.y, height - 0.2)
	root.add_child(_pennant)
	var strip := QuadMesh.new()
	strip.size = Vector2(3.2, 0.26)
	var pmat := StandardMaterial3D.new()
	pmat.albedo_texture = _pennant_texture()
	pmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	pmat.cull_mode = BaseMaterial3D.CULL_DISABLED
	var tail := Props.mesh(strip, pmat, Vector3(1.6, -0.5, 0), _pennant)
	tail.rotation = Vector3(0, 0, -0.32)
	_pennant.rotation.y = PI / 4.0


## Norway's flag: red, a white-bordered blue Nordic cross (6-1-2-1-12 across, 6-1-2-1-6 down).
static func _flag_texture() -> Texture2D:
	var img := Image.create(220, 160, false, Image.FORMAT_RGB8)
	img.fill(Color(0.73, 0.05, 0.18))
	img.fill_rect(Rect2i(60, 0, 40, 160), Color(1, 1, 1))
	img.fill_rect(Rect2i(0, 60, 220, 40), Color(1, 1, 1))
	img.fill_rect(Rect2i(70, 0, 20, 160), Color(0.0, 0.13, 0.36))
	img.fill_rect(Rect2i(0, 70, 220, 20), Color(0.0, 0.13, 0.36))
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)


## The pennant: red, with the cross's white and blue running along it, tapering to a point.
static func _pennant_texture() -> Texture2D:
	var w := 320
	var h := 26
	var img := Image.create(w, h, false, Image.FORMAT_RGBA8)
	img.fill(Color(0, 0, 0, 0))
	for x in w:
		var half := int(round((1.0 - float(x) / w * 0.85) * h * 0.5))
		img.fill_rect(Rect2i(x, h / 2 - half, 1, half * 2), Color(0.73, 0.05, 0.18))
		var stripe := maxi(1, int(half * 0.45))
		img.fill_rect(Rect2i(x, h / 2 - stripe, 1, stripe * 2), Color(1, 1, 1))
		img.fill_rect(Rect2i(x, h / 2 - stripe / 2, 1, maxi(1, stripe)), Color(0.0, 0.13, 0.36))
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)


## An iron fire pit (bålpanne) on its legs in the garden, logs in it; on Midsummer Eve the
## household's bonfire burns in it (scripts/seasons.gd's bonfire; visual only, as the
## flagpole: it blocks nobody, and the logic keeps no fire there).
func _fire_pit(at: Vector2) -> void:
	var iron = assets.plain(Color(0.1, 0.09, 0.085), 0.7, 0.4)
	var node := Node3D.new()
	node.name = "fire_pit"
	node.position = C.p2g(at.x, at.y, 0.0)
	root.add_child(node)
	for k in 3:
		var a := TAU * k / 3.0
		Props.box(Vector3(0.04, 0.32, 0.04), iron, Vector3(cos(a) * 0.3, 0.16, sin(a) * 0.3), node)
	Props.cyl(0.18, 0.16, iron, Vector3(0, 0.38, 0), node, 0.42)                  # the bowl
	var wood = assets.material("bark")
	for k in 4:
		var log_ = Props.cyl(0.04, 0.45, wood, Vector3(0, 0.5, 0), node, -1.0, Vector3(0, TAU * k / 4.0 + 0.3, 1.2))
		log_.position += Vector3(cos(TAU * k / 4.0) * 0.08, 0, -sin(TAU * k / 4.0) * 0.08)
	_bonfire = Node3D.new()
	_bonfire.name = "bonfire"
	node.add_child(_bonfire)
	var light = OmniLight3D.new()
	light.light_color = Color(1.0, 0.55, 0.22)
	light.light_energy = 3.0
	light.omni_range = 9.0
	light.position = Vector3(0, 1.0, 0)
	_bonfire.add_child(light)
	var flames = CPUParticles3D.new()
	flames.amount = 90
	flames.lifetime = 0.9
	flames.emission_shape = CPUParticles3D.EMISSION_SHAPE_SPHERE
	flames.emission_sphere_radius = 0.2
	flames.direction = Vector3(0, 1, 0)
	flames.spread = 15.0
	flames.gravity = Vector3(0, 1.0, 0)
	flames.initial_velocity_min = 0.3
	flames.initial_velocity_max = 0.7
	flames.scale_amount_min = 1.0
	flames.scale_amount_max = 2.0
	var quad = QuadMesh.new()
	quad.size = Vector2(0.16, 0.24)
	var fmat = StandardMaterial3D.new()
	fmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	fmat.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
	fmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	fmat.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	fmat.vertex_color_use_as_albedo = true
	quad.material = fmat
	flames.mesh = quad
	var ramp = Gradient.new()
	ramp.set_color(0, Color(1.0, 0.8, 0.3, 0.9))
	ramp.set_color(1, Color(0.8, 0.15, 0.02, 0.0))
	flames.color_ramp = ramp
	flames.position = Vector3(0, 0.55, 0)
	flames.emitting = false
	_bonfire.add_child(_particles_of(flames))
	_bonfire.visible = false


## The shoe and boot shelf inside the front door, and the coats on their pegs above it, as
## every Norwegian hall has (visual only: against the wall, out of everyone's way).
func _shoe_shelf(spec: Dictionary) -> void:
	var box: Array = spec["box"]
	var x0 := float(box[0])
	var y0 := float(box[1])
	var x1 := float(box[2])
	var y1 := float(box[3])
	var h := float(spec.get("height", 0.5))
	var centre := Vector2((x0 + x1) * 0.5, (y0 + y1) * 0.5)
	var across := x1 - x0
	var along := y1 - y0
	var wood = assets.material("trim")
	var node := Node3D.new()
	node.name = "shoe_shelf"
	node.position = C.p2g(centre.x, centre.y, 0.0)
	root.add_child(node)
	for level in [0.0, h * 0.5 - 0.01, h - 0.02]:
		Props.box(Vector3(across, 0.02, along), wood, Vector3(0, float(level) + 0.01, 0), node)
	for side in [-1.0, 1.0]:
		Props.box(Vector3(across, h, 0.02), wood, Vector3(0, h * 0.5, side * (along * 0.5 - 0.01)), node)
	var rng := RandomNumberGenerator.new()
	rng.seed = 17
	var colours := [Color(0.12, 0.1, 0.09), Color(0.35, 0.22, 0.12), Color(0.15, 0.2, 0.32), Color(0.55, 0.12, 0.1)]
	var z := -along * 0.5 + 0.08
	var pair := 0
	while z < along * 0.5 - 0.12:
		var c: Color = colours[pair % colours.size()]
		var boot := pair % 3 == 0
		var level := 0.02 if pair % 2 == 0 or boot else h * 0.5 + 0.01
		for k in 2:
			var foot = assets.plain(c.darkened(0.1 * k), 0.6)
			var dz := z + k * 0.09
			Props.box(Vector3(0.26, 0.08, 0.08), foot, Vector3(rng.randf_range(-0.02, 0.02), level + 0.04, dz), node)
			if boot:                                    # winter boots on the floor shelf
				Props.box(Vector3(0.1, 0.26, 0.08), foot, Vector3(-0.07, level + 0.21, dz), node)
		z += 0.21
		pair += 1
	if bool(spec.get("coats", true)):
		var rail_z := 1.7
		Props.box(Vector3(0.03, 0.08, along), wood, Vector3(-across * 0.5 + 0.015, rail_z, 0), node)
		var coat_colours := [Color(0.13, 0.17, 0.27), Color(0.62, 0.14, 0.1), Color(0.22, 0.34, 0.24)]
		for i in 3:
			var cz := -along * 0.5 + (i + 0.5) * along / 3.0
			Props.cyl(0.012, 0.08, assets.material("metal"), Vector3(-across * 0.5 + 0.06, rail_z, cz), node, -1.0, Vector3(0, 0, PI / 2.0))
			var coat = assets.plain(coat_colours[i], 0.95)
			# A coat on its peg: shoulders, a body widening to the hem, a hood behind.
			Props.sphere(0.12, coat, Vector3(-across * 0.5 + 0.11, rail_z - 0.12, cz), node, Vector3(0.7, 0.5, 1.0))
			var body = Props.cyl(0.11, 0.7, coat, Vector3(-across * 0.5 + 0.11, rail_z - 0.5, cz), node, 0.09)
			body.scale = Vector3(0.75, 1.0, 1.2)
			Props.sphere(0.09, coat, Vector3(-across * 0.5 + 0.06, rail_z - 0.05, cz), node)
		var hat = assets.plain(Color(0.75, 0.2, 0.18), 0.95)                     # a woollen hat on the top shelf
		Props.sphere(0.08, hat, Vector3(0.02, h + 0.03, along * 0.3), node, Vector3(1.0, 0.7, 1.0))


## A reflection probe in each indoor room, box-projected and updated once, so shiny surfaces
## reflect the room they are in.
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
