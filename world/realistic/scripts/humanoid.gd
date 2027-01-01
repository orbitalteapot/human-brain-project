# A human body in the world: a CharacterBody3D that walks with collisions, and a visual
# figure posed procedurally — idle breathing, walking, sitting, lying, reaching and grabbing
# with two-bone IK, pointing, waving, touching its own face, gaze. The figure is an
# articulated mannequin; when the owner registered a figure of their own (assets/humans,
# own_assets.py), the mannequin's joints drive that figure's skeleton instead (retargeted by
# limb direction).
# A being's figure follows its body file (world/bodies/<name>.json, docs/body.md): its
# eyes where its cameras are, its shoulders and arms as long as the file says, and a
# robot's shell for a robot ("look": "robot"). A being's skin, hair and eyes are its look,
# world/being.json (scripts/being.gd: the owner's choice, fair, blond and blue-eyed), and so
# are its look-alike's, in a robot body too (its face, hair and eyes on the robot's head, the
# shell white, the neck and hands black); a person of the house's are their own
# (world/household.json), anyone else's come from their name.
extends CharacterBody3D

const C = preload("res://scripts/consts.gd")
const Being = preload("res://scripts/being.gd")
# How far along a lying figure its middle is, as a share of its height (its feet at 0, the top
# of its head at about 0.95): what is put over where it lies.
const LYING_MIDDLE := 0.47

var agent_id = ""
var display_name = ""
var kind = "person"
var height = 1.7
var shirt = Color(0.2, 0.45, 0.75)
var trousers = Color(0.22, 0.23, 0.28)
var skin = Color(0.86, 0.69, 0.57)
var limbs = skin                  # the neck, forearms and hands: the skin's, a robot's black
var hair = Color(0.25, 0.17, 0.11)
var iris = Color(0.18, 0.13, 0.1)
var look: Dictionary = {}         # a being's look (scripts/being.gd), or a look-alike's copy; {} for anyone else
var _tint = 0                     # the trousers, from the figure's name
var _clothes = Color()            # the shirt it was given (a robot's shell covers it)
var slot = -1                     # view slot: own head hidden from own eyes
var shape: Dictionary = {}        # API 3: {look, eye_height, shoulder_height, radius, arm_length} (skills.gd)
var _arm = Vector2.ZERO           # upper arm, forearm (metres)
var smooth_motion = true          # interpolate the figure (visit client) or snap (server)
# The server under lockstep: the figure moves by the world's ticks (advance), and each frame
# shows the pose of the tick, whatever number of frames fell between two ticks, so what a
# being's eyes see of it is decided by ticks.
var by_ticks = false

# Pose inputs, set by the world (server) or from the state stream (visit client).
var posture = "standing"
var speed = 0.0
var gaze = Vector2.ZERO           # yaw, pitch
var gesture = ""
var gesture_point = null           # Godot Vector3
var reach_point = null             # Godot Vector3 (a hand reaching for it)
var hold_point = null             # Godot Vector3: where the right hand holds something
var touch_place = ""              # touching its own face here
var asleep = false
var marks: Array = []              # [{text, place, visible}]

var visual: Node3D
var j = {}                        # joint name -> Node3D pivot
var _phase = 0.0
var _ik_weight = 0.0
var _target_pos = Vector3.ZERO
var _target_yaw = 0.0
var _mark_nodes: Array = []
var _eyes: Array = []
var _head_meshes: Array = []
var _rig = null                    # realistic figure driver
var _mats = {}
var _time = 0.0


## Makes the body for an agent: its colours, a collision capsule on the bodies' layer that
## collides with the house, other bodies, glass and things, and the mannequin; then, unless
## it is a robot, the owner's own figure for it (by ``figure``, else its name) driven by the
## mannequin's joints, with the mannequin hidden. ``slot`` is its view slot (its own head
## hidden from its own eyes); ``shape_`` its body file's figures (API 3); ``look_`` a
## being's look.
func setup(id: String, name_: String, kind_: String, height_: float, shirt_: Color, slot_: int,
		assets = null, figure: String = "", shape_: Dictionary = {}, look_: Dictionary = {}) -> void:
	agent_id = id
	display_name = name_
	kind = kind_
	height = height_
	_clothes = shirt_
	slot = slot_
	shape = shape_
	look = look_
	name = "body_" + id
	_tint = absi(hash(figure if figure != "" else name_))
	_colors()
	collision_layer = C.L_BODIES
	collision_mask = C.L_WORLD | C.L_BODIES | C.L_GLASS | C.L_THINGS
	motion_mode = CharacterBody3D.MOTION_MODE_FLOATING
	_build_collision()
	set_meta("id", id)
	set_meta("kind", "person")
	_build_mannequin()
	if assets != null and not _robot():
		var model: Node3D = assets.human(figure if figure != "" else name_)
		if model != null:
			_rig = HumanRig.new()
			if _rig.attach(model, visual, height, j):
				for m in _head_meshes + _body_meshes():
					m.visible = false
			else:
				_rig = null
				model.queue_free()


func _robot() -> bool:
	return str(shape.get("look", "human")) == "robot"


## Skin, hair, eyes and clothes. A being's skin, hair and eyes are its look (the owner's
## choice); a person of the house's are their own (world/household.json), anyone else's
## their name's (scripts/being.gd drawn: the same as the reference world's). A robot body is
## the robot's shell, white, its neck and hands black; its head shows the being's look (its
## face, hair and eyes: the owner's choice), or, with no look, a black face plate under the shell.
func _colors() -> void:
	shirt = _clothes
	trousers = [Color(0.2, 0.22, 0.3), Color(0.35, 0.3, 0.25), Color(0.18, 0.18, 0.2)][(_tint / 16) % 3]
	var face: Dictionary = look if not look.is_empty() else Being.drawn(display_name)
	skin = Being.color(face, "skin", Color(0.86, 0.69, 0.57))
	hair = Being.color(face, "hair", Color(0.25, 0.17, 0.11))
	iris = Being.color(face, "eyes", Color(0.18, 0.13, 0.1))
	limbs = skin
	if _robot():
		limbs = Color(0.07, 0.07, 0.08)         # the neck and the hands: black
		shirt = Color(0.9, 0.9, 0.88)           # the shell: white
		trousers = Color(0.8, 0.8, 0.79)
		if look.is_empty():                     # no one's look: the face plate black, the shell over it
			skin = limbs
			hair = shirt
			iris = Color(0.18, 0.13, 0.1)


func _build_collision() -> void:
	var r = float(shape.get("radius", C.BODY_RADIUS))
	var cs = CollisionShape3D.new()
	var cap = CapsuleShape3D.new()
	cap.radius = r
	cap.height = maxf(height - 0.06, 2.0 * r + 0.01)
	cs.shape = cap
	cs.position = Vector3(0, 0.04 + cap.height * 0.5, 0)
	cs.name = "shape"
	add_child(cs)


## A being moved into another body: the figure and the collision shape are made again, as
## the robot's shell with its face or, back in a human body, as its own.
func reshape(height_: float, shape_: Dictionary) -> void:
	height = height_
	shape = shape_
	_colors()
	var old_shape = get_node_or_null("shape")
	if old_shape != null:
		remove_child(old_shape)
		old_shape.queue_free()
	_build_collision()
	if visual != null:
		remove_child(visual)
		visual.queue_free()
	j = {}
	_head_meshes = []
	_eyes = []
	_mark_nodes = []
	_mats = {}
	_rig = null
	var keep = marks
	marks = []
	_build_mannequin()
	set_marks(keep)


## Its name changed (the owner gave a being one, world.gd rename): the figure goes by it from
## now on. Its colours stay as they are: a being is drawn in its own look, never by its name.
func set_label(name_: String) -> void:
	display_name = name_


## Turns its collisions on or off. Figures that only show what the world says do not collide:
## the replay's, the owner's own avatar, and in the visit client anyone not standing.
func set_collision_enabled(on: bool) -> void:
	collision_layer = C.L_BODIES if on else 0
	collision_mask = (C.L_WORLD | C.L_BODIES | C.L_GLASS | C.L_THINGS) if on else 0


## A material of a colour and roughness, made once per body; skin scatters light under its
## surface where Forward+ can draw it.
func _mat(color: Color, rough: float = 0.75) -> StandardMaterial3D:
	var key = color.to_html() + str(rough)
	if not _mats.has(key):
		var m = StandardMaterial3D.new()
		m.albedo_color = color
		m.roughness = rough
		if color == skin:
			m.subsurf_scatter_enabled = RenderingServer.get_current_rendering_method() == "forward_plus"
			m.subsurf_scatter_strength = 0.25
		_mats[key] = m
	return _mats[key]


func _pivot(name_: String, parent: Node3D, pos: Vector3) -> Node3D:
	var n = Node3D.new()
	n.name = name_
	n.position = pos
	parent.add_child(n)
	j[name_] = n
	return n


## A capsule mesh (along x when ``along_x``) under a joint, at ``offset``, squashed by
## ``squash``.
func _capsule(parent: Node3D, radius: float, length: float, color: Color, offset: Vector3,
		along_x: bool = false, squash: Vector3 = Vector3.ONE) -> MeshInstance3D:
	var cap = CapsuleMesh.new()
	cap.radius = radius
	cap.height = maxf(length, radius * 2.0 + 0.001)
	cap.radial_segments = 16
	cap.rings = 6
	var mi = MeshInstance3D.new()
	mi.mesh = cap
	mi.material_override = _mat(color)
	mi.position = offset
	if along_x:
		mi.rotation.z = PI / 2.0
	mi.scale = squash
	parent.add_child(mi)
	return mi


## A sphere mesh under a joint, at ``offset``, squashed by ``squash``.
func _ball(parent: Node3D, radius: float, color: Color, offset: Vector3, squash: Vector3 = Vector3.ONE,
		rough: float = 0.75) -> MeshInstance3D:
	var s = SphereMesh.new()
	s.radius = radius
	s.height = radius * 2.0
	s.radial_segments = 20
	s.rings = 10
	var mi = MeshInstance3D.new()
	mi.mesh = s
	mi.material_override = _mat(color, rough)
	mi.position = offset
	mi.scale = squash
	parent.add_child(mi)
	return mi


func _body_meshes() -> Array:
	var out = []
	for n in visual.find_children("*", "MeshInstance3D", true, false):
		if not _head_meshes.has(n) and not _mark_nodes.has(n):
			out.append(n)
	return out


## Builds the articulated figure: a pivot for each joint (hips, spine, chest, neck, head,
## and each shoulder, elbow, wrist, hip, knee and ankle) with capsules and balls hung on
## them, in a human's proportions of its height, or with its body file's shoulder height,
## eye height and arm length. The head's meshes are kept apart so its own eyes can be made
## not to see them (``_set_head_layers``).
func _build_mannequin() -> void:
	var h = height
	visual = Node3D.new()
	visual.name = "figure"
	add_child(visual)
	var hip_h = 0.52 * h
	# Where the chest and the neck sit: a human's proportions, or — for a body with a file
	# — shoulders at its shoulder height and eyes at its eye (camera) height.
	var chest_up = 0.15 * h
	var neck_up = 0.11 * h
	var ua = 0.17 * h
	var fa = 0.15 * h
	if shape.has("eye_height") and shape.has("shoulder_height"):
		var chest_y = float(shape["shoulder_height"]) - 0.075 * h
		chest_up = maxf(chest_y - 0.55 * h, 0.08 * h)
		neck_up = maxf(float(shape["eye_height"]) - 0.0778 * h - (0.55 * h + chest_up), 0.03 * h)
		if shape.has("arm_length"):
			var k = float(shape["arm_length"]) / (0.40 * h)
			ua *= k
			fa *= k
	_arm = Vector2(ua, fa)
	var hips = _pivot("hips", visual, Vector3(0, hip_h, 0))
	_capsule(hips, 0.075 * h, 0.2 * h, trousers, Vector3(0, 0.01 * h, 0), true, Vector3(1, 1, 0.75))
	var spine = _pivot("spine", hips, Vector3(0, 0.03 * h, 0))
	_capsule(spine, 0.08 * h, maxf(0.2 * h, chest_up + 0.05 * h), shirt, Vector3(0, 0.09 * h, 0), false, Vector3(1.05, 1, 0.68))
	var chest = _pivot("chest", spine, Vector3(0, chest_up, 0))
	_capsule(chest, 0.085 * h, 0.25 * h, shirt, Vector3(0, 0.05 * h, 0), true, Vector3(1, 1.05, 0.62))
	var neck = _pivot("neck", chest, Vector3(0, neck_up, 0))
	var nm = _capsule(neck, 0.024 * h, maxf(0.06 * h, neck_up * 0.55), limbs, Vector3(0, 0.02 * h, 0))
	_head_meshes.append(nm)
	var head = _pivot("head", neck, Vector3(0, 0.07 * h, 0))
	var r = 0.065 * h
	_head_meshes.append(_ball(head, r, skin, Vector3(0, 0, 0), Vector3(0.84, 1.05, 0.95), 0.55))
	_head_meshes.append(_ball(head, r * 1.04, hair, Vector3(0, r * 0.18, r * 0.12), Vector3(0.86, 0.9, 0.95), 0.9))
	for side in [-1.0, 1.0]:
		var eye = _ball(head, r * 0.13, Color(0.93, 0.93, 0.92), Vector3(side * r * 0.33, r * 0.12, -r * 0.83), Vector3.ONE, 0.2)
		var pupil = _ball(eye, r * 0.075, iris, Vector3(0, 0, -r * 0.08), Vector3.ONE, 0.1)
		_head_meshes.append(eye)
		_head_meshes.append(pupil)
		_eyes.append(eye)
		_head_meshes.append(_ball(head, r * 0.18, skin, Vector3(side * r * 0.86, 0, 0), Vector3(0.4, 1.0, 0.7)))
	_head_meshes.append(_ball(head, r * 0.16, skin, Vector3(0, -r * 0.1, -r * 0.95), Vector3(0.8, 1.2, 1.0)))
	_head_meshes.append(_ball(head, r * 0.22, skin.darkened(0.15), Vector3(0, -r * 0.48, -r * 0.8), Vector3(1.4, 0.35, 0.5)))
	var sh = 0.115 * h
	for side in ["l", "r"]:
		var sx = -1.0 if side == "l" else 1.0
		var shoulder = _pivot("shoulder_" + side, chest, Vector3(sx * sh, 0.075 * h, 0))
		_capsule(shoulder, 0.03 * h, ua + 0.02 * h, shirt, Vector3(0, -ua * 0.5, 0))
		var elbow = _pivot("elbow_" + side, shoulder, Vector3(0, -ua, 0))
		_capsule(elbow, 0.025 * h, fa + 0.02 * h, limbs, Vector3(0, -fa * 0.5, 0))
		var wrist = _pivot("wrist_" + side, elbow, Vector3(0, -fa, 0))
		_capsule(wrist, 0.022 * h, 0.08 * h, limbs, Vector3(0, -0.04 * h, -0.005 * h), false, Vector3(1.1, 1, 0.55))
		var hip = _pivot("hip_" + side, hips, Vector3(sx * 0.055 * h, -0.01 * h, 0))
		_capsule(hip, 0.048 * h, 0.25 * h, trousers, Vector3(0, -0.122 * h, 0))
		var knee = _pivot("knee_" + side, hip, Vector3(0, -0.245 * h, 0))
		_capsule(knee, 0.037 * h, 0.24 * h, trousers, Vector3(0, -0.117 * h, 0))
		var ankle = _pivot("ankle_" + side, knee, Vector3(0, -0.235 * h, 0))
		var foot = MeshInstance3D.new()
		var fb = BoxMesh.new()
		fb.size = Vector3(0.055 * h, 0.035 * h, 0.15 * h)
		foot.mesh = fb
		foot.material_override = _mat(Color(0.15, 0.12, 0.1), 0.5)
		foot.position = Vector3(0, -0.02 * h, -0.04 * h)
		ankle.add_child(foot)
	_set_head_layers()


func _set_head_layers() -> void:
	var layers = C.bit(C.V_WORLD)
	if slot >= 0:
		layers = C.bit(C.V_HEAD_BASE + slot)
	for m in _head_meshes + _mark_nodes:
		m.layers = layers


# ------------------------------------------------------------------------- placing --
## Sets where the body should be (plan point and heading, its base at ``base_z``). It jumps
## there when ``snap``, when it does not move smoothly (the server), or when it is more than
## 2 m away; otherwise ``_process`` moves it there.
func place(plan_x: float, plan_y: float, base_z: float, heading: float, snap: bool = false) -> void:
	_target_pos = C.p2g(plan_x, plan_y, base_z)
	_target_yaw = C.heading_to_yaw(heading)
	if snap or not smooth_motion or global_position.distance_to(_target_pos) > 2.0:
		global_position = _target_pos
		rotation.y = _target_yaw


## Where the eyes are and where they look, from the logical body (not the animation).
##
## The eyes are 9 cm in front of the body's centre line, turned by its gaze on its heading.
func eye_transform(gaze_yaw: float, gaze_pitch: float, eye_z_above_base: float) -> Transform3D:
	var origin = global_position + Vector3(0, eye_z_above_base, 0)
	var basis = Basis.from_euler(Vector3(gaze_pitch, rotation.y + gaze_yaw, 0.0))
	var forward = -basis.z
	var flat = Vector3(forward.x, 0, forward.z).normalized()
	return Transform3D(basis, origin + flat * 0.09)


## Where its right hand is now (the mannequin's wrist, a little on to the palm), or a point
## at 60% of its height without a mannequin.
func hand_position() -> Vector3:
	if j.has("wrist_r"):
		return (j["wrist_r"] as Node3D).global_transform * Vector3(0, -0.06 * height, -0.01)
	return global_position + Vector3(0, height * 0.6, 0)


## list of {text, place, visible}: a red spot on the skin where each mark is.
##
## A sham mark (not visible) is not drawn. Nothing is redrawn when the marks are the same as
## before.
func set_marks(list: Array) -> void:
	var key = JSON.stringify(list)
	if key == JSON.stringify(marks):
		return
	marks = list.duplicate(true)
	for n in _mark_nodes:
		n.queue_free()
	_mark_nodes.clear()
	var r = 0.065 * height
	var spots = {"forehead": Vector3(0, r * 0.45, -r * 0.88), "cheek": Vector3(r * 0.55, -r * 0.2, -r * 0.75),
		"nose": Vector3(0, -r * 0.1, -r * 1.1), "chin": Vector3(0, -r * 0.8, -r * 0.62),
		"back of the head": Vector3(0, r * 0.2, r * 0.98)}
	for m in marks:
		if not bool(m.get("visible", true)):
			continue
		var place_name = str(m.get("place", "forehead"))
		var parent: Node3D = j["head"]
		var pos: Vector3 = spots.get(place_name, spots["forehead"])
		if place_name == "chest":
			parent = j["chest"]
			pos = Vector3(0, 0.03 * height, -0.055 * height)
		elif place_name == "back":
			parent = j["chest"]
			pos = Vector3(0, 0.03 * height, 0.055 * height)
		var spot = _ball(parent, 0.022, Color(0.85, 0.05, 0.06), pos, Vector3(1.0, 1.0, 0.35), 0.6)
		_mark_nodes.append(spot)
	_set_head_layers()


# ----------------------------------------------------------------------- animation --
## Each frame: the figure as it is now (``_show``); under lockstep, ``by_ticks``, time moves
## in advance() and a frame only shows the tick's pose and position, whatever the frame rate.
func _process(delta: float) -> void:
	_show(0.0 if by_ticks else delta)


## Moves the figure toward where it should be (eased in the visit client; at once by_ticks),
## poses it, and drives the owner's figure from the mannequin.
func _show(delta: float) -> void:
	_time += delta
	if smooth_motion:
		var k = 1.0 if by_ticks else clampf(delta * 10.0, 0.0, 1.0)
		global_position = global_position.lerp(_target_pos, k)
		rotation.y = lerp_angle(rotation.y, _target_yaw, k)
	_animate(delta)
	if _rig != null:
		_rig.drive(j)


## One tick of the figure's own time (by_ticks): its breath, its stride; and the figure posed
## for it at once. A lockstep world often ticks in the network server's _process, after the
## figures' own this frame, and a view of the tick is drawn in that frame: posed only in the
## next frame's _process, it showed the tick before (its gaze, its stride, its posture).
func advance(seconds: float) -> void:
	_time += seconds
	if posture == "standing" and speed > 0.05:
		_phase += seconds * speed / (0.75 * height) * PI
	_show(0.0)


## Poses the mannequin for its posture: standing (breathing, and walking with a stride that
## swings arms and legs at its speed), sitting, lying or fallen; turns its head and neck
## toward its gaze (tilting it side to side, eyes squinting, while it pulls a face); closes
## its eyes asleep; and moves its right arm by two-bone IK to
## whatever its hand is doing (``_right_hand_target``), its left to a wave. Poses blend
## toward their targets frame by frame (at once under ``by_ticks``).
func _animate(delta: float) -> void:
	var h = height
	var hips: Node3D = j["hips"]
	var walking = posture == "standing" and speed > 0.05
	if walking:
		_phase += delta * speed / (0.75 * h) * PI
	var swing = sin(_phase) * clampf(speed / 1.4, 0.0, 1.2)
	var breathe = sin(_time * 1.6) * 0.012
	var t = 1.0 if by_ticks else clampf(delta * 8.0, 0.0, 1.0)
	var pose = {}
	var visual_basis = Basis()
	var visual_pos = Vector3.ZERO
	var hip_y = 0.52 * h
	match posture:
		"sitting":
			hip_y = 0.06 * h
			pose = {"hip_l": Vector3(PI / 2.0, 0, -0.05), "hip_r": Vector3(PI / 2.0, 0, 0.05),
				"knee_l": Vector3(-PI / 2.0, 0, 0), "knee_r": Vector3(-PI / 2.0, 0, 0),
				"spine": Vector3(-0.08, 0, 0), "shoulder_l": Vector3(0.5, 0, -0.1), "shoulder_r": Vector3(0.5, 0, 0.1),
				"elbow_l": Vector3(0.6, 0, 0), "elbow_r": Vector3(0.6, 0, 0)}
		"lying", "fallen":
			# Laid along its heading, head first: its feet at the figure's origin and the top
			# of its head about 0.95 h along. Its middle (0.47 h along) is put over where it
			# lies, the bed's lying spot or where it fell, so the whole figure is on the bed
			# and not half a body past its head end (through the wall a bed stands against).
			visual_basis = Basis(Vector3.UP, PI) * Basis(Vector3.RIGHT, PI / 2.0)
			visual_pos = Vector3(0, 0.1 * h * 0.6, LYING_MIDDLE * h) if posture == "lying" \
				else Vector3(0, 0.08, LYING_MIDDLE * h)
			pose = {"shoulder_l": Vector3(0, 0, -0.15), "shoulder_r": Vector3(0, 0, 0.15),
				"hip_l": Vector3(0.05, 0, -0.03), "hip_r": Vector3(0.05, 0, 0.03),
				"knee_l": Vector3(-0.1, 0, 0), "knee_r": Vector3(-0.1, 0, 0)}
			if posture == "fallen":
				pose["hip_l"] = Vector3(0.4, 0, -0.1)
				pose["knee_l"] = Vector3(-0.8, 0, 0)
				pose["shoulder_r"] = Vector3(0.3, 0, 0.6)
		_:
			var lift = absf(sin(_phase)) * 0.012 * h if walking else 0.0
			hip_y = 0.52 * h + lift - (0.008 * h if walking else 0.0)
			pose = {"hip_l": Vector3(0.45 * swing, 0, -0.02), "hip_r": Vector3(-0.45 * swing, 0, 0.02),
				"knee_l": Vector3(-0.5 * maxf(0.0, -swing) - 0.05, 0, 0), "knee_r": Vector3(-0.5 * maxf(0.0, swing) - 0.05, 0, 0),
				"shoulder_l": Vector3(-0.35 * swing, 0, -0.07), "shoulder_r": Vector3(0.35 * swing, 0, 0.07),
				"elbow_l": Vector3(0.15 + 0.15 * absf(swing), 0, 0), "elbow_r": Vector3(0.15 + 0.15 * absf(swing), 0, 0),
				"spine": Vector3(0.02 * clampf(speed, 0.0, 1.4), 0.08 * swing, 0)}
	visual.transform = visual.transform.interpolate_with(Transform3D(visual_basis, visual_pos), t)
	hips.position.y = lerpf(hips.position.y, hip_y, t)
	for name_ in ["hip_l", "hip_r", "knee_l", "knee_r", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "spine"]:
		var want: Vector3 = pose.get(name_, Vector3.ZERO)
		var node: Node3D = j[name_]
		node.rotation = Vector3(lerp_angle(node.rotation.x, want.x, t), lerp_angle(node.rotation.y, want.y, t),
			lerp_angle(node.rotation.z, want.z, t))
	(j["chest"] as Node3D).scale = Vector3(1.0 + breathe, 1.0, 1.0 + breathe * 1.5)
	# Gaze: the head turns (the neck takes a share), clamped like a neck.
	var head: Node3D = j["head"]
	var neck: Node3D = j["neck"]
	var gy = clampf(gaze.x, -1.2, 1.2)
	var gp = clampf(gaze.y, -0.9, 0.9)
	# A pulled face (gesture "face", the household's mirror play): the head tilts side to side and
	# the eyes squint; the hands stay where they are, never at the face.
	var pulling: bool = gesture == "face"
	var tilt: float = 0.3 * sin(_time * 7.0) if pulling else 0.0
	neck.rotation = Vector3(lerp_angle(neck.rotation.x, gp * 0.3, t), lerp_angle(neck.rotation.y, gy * 0.3, t), 0)
	head.rotation = Vector3(lerp_angle(head.rotation.x, gp * 0.7, t), lerp_angle(head.rotation.y, gy * 0.7, t),
		lerp_angle(head.rotation.z, tilt, t))
	for eye in _eyes:
		eye.scale = eye.scale.lerp(Vector3(1.0, 0.12 if asleep else (0.5 if pulling else 1.0), 1.0), t)
	# Arms: IK towards what a hand is doing, blended in and out.
	var target = _right_hand_target()
	_ik_weight = move_toward(_ik_weight, 1.0 if target != null else 0.0, 1.0 if by_ticks else delta * 5.0)
	if _ik_weight > 0.001 and target != null:
		_solve_arm("r", target, _ik_weight)
	if gesture == "wave" and posture != "lying":
		var s: Vector3 = (j["shoulder_l"] as Node3D).global_position
		var up = global_transform.basis.y
		var side = -global_transform.basis.x
		var fwd = -global_transform.basis.z
		_solve_arm("l", s + up * 0.28 * h + side * (0.1 + 0.06 * sin(_time * 9.0)) * h + fwd * 0.05 * h, 1.0)


## Where its right hand should go, in Godot space: to its own face where it touches it, to
## what it reaches for, a third of its height out toward what it points at, or to where it
## holds something; null when the hand has nothing to do.
func _right_hand_target():
	var h = height
	if touch_place != "":
		var r = 0.065 * h
		var spots = {"forehead": Vector3(0, r * 0.5, -r * 1.2), "cheek": Vector3(r * 0.8, -r * 0.2, -r * 0.9),
			"nose": Vector3(0, -r * 0.1, -r * 1.35), "chin": Vector3(0, -r * 0.9, -r * 0.9)}
		var local: Vector3 = spots.get(touch_place, spots["forehead"])
		return (j["head"] as Node3D).global_transform * local
	if reach_point != null:
		return reach_point
	if gesture == "point" and gesture_point != null:
		var s: Vector3 = (j["shoulder_r"] as Node3D).global_position
		var dir: Vector3 = (gesture_point as Vector3) - s
		if dir.length() > 0.01:
			return s + dir.normalized() * 0.33 * h
	if hold_point != null:
		return hold_point
	return null


## Two-bone IK for one arm: the shoulder and elbow turned so the hand reaches ``target`` (or
## as far toward it as the arm goes), the elbow bending down, outward and a little back, as
## a human's does; ``weight`` blends the solved pose with the current one.
func _solve_arm(side: String, target: Vector3, weight: float) -> void:
	var shoulder: Node3D = j["shoulder_" + side]
	var elbow: Node3D = j["elbow_" + side]
	var l1 = _arm.x if _arm.x > 0.0 else 0.17 * height
	var l2 = (_arm.y if _arm.y > 0.0 else 0.15 * height) + 0.05 * height
	var s = shoulder.global_position
	var to = target - s
	var d = clampf(to.length(), 0.05, l1 + l2 - 0.001)
	var dir = to.normalized() if to.length() > 0.0001 else -global_transform.basis.y
	var cos_a = clampf((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
	var a = acos(cos_a)
	var sx = -1.0 if side == "l" else 1.0
	var pole = -global_transform.basis.y * 0.7 + global_transform.basis.x * sx * 0.5 + global_transform.basis.z * 0.3
	var pole_dir = pole - dir * pole.dot(dir)
	if pole_dir.length() < 0.001:
		pole_dir = global_transform.basis.z
	pole_dir = pole_dir.normalized()
	var elbow_pos = s + (dir * cos(a) + pole_dir * sin(a)) * l1
	var wrist_pos = s + dir * d
	_aim(shoulder, elbow_pos - s, weight)
	_aim(elbow, wrist_pos - elbow.global_position, weight)


## Turns a joint so the limb hanging from it (along its -Y) points along ``direction``,
## keeping its twist as near as it can, blended by ``weight``.
func _aim(node: Node3D, direction: Vector3, weight: float) -> void:
	if direction.length() < 0.0001:
		return
	var current = node.global_transform.basis.orthonormalized()
	var y = -direction.normalized()
	var x = current.x - y * current.x.dot(y)
	if x.length() < 0.001:
		x = current.z.cross(y)
	x = x.normalized()
	var z = x.cross(y).normalized()
	var want = Basis(x, y, z)
	var q = current.get_rotation_quaternion().slerp(want.get_rotation_quaternion(), clampf(weight, 0.0, 1.0))
	node.global_transform = Transform3D(Basis(q), node.global_position)


# ------------------------------------------------------------------ realistic figure --
## Drives the owner's skinned figure from the mannequin's joints: each mapped bone is turned so
## that it points from its joint to its child joint the way the mannequin's limb does.
class HumanRig:
	var skel: Skeleton3D
	var pairs: Array = []      # [bone, child_bone, pivot_name, child_pivot_name]
	var model: Node3D

	const ALIASES := {
		"spine": ["spine", "spine01", "spine1", "bip01spine", "spine_01"],
		"neck": ["neck", "neck01", "bip01neck", "neck_01"],
		"head": ["head", "bip01head"],
		"shoulder_l": ["leftarm", "upperarml", "lupperarm", "upperarm01l", "leftupperarm", "bip01lupperarm", "upperarm_l"],
		"elbow_l": ["leftforearm", "lowerarml", "forearml", "lowerarm01l", "leftlowerarm", "bip01lforearm", "lowerarm_l"],
		"wrist_l": ["lefthand", "handl", "wristl", "bip01lhand", "hand_l"],
		"shoulder_r": ["rightarm", "upperarmr", "rupperarm", "upperarm01r", "rightupperarm", "bip01rupperarm", "upperarm_r"],
		"elbow_r": ["rightforearm", "lowerarmr", "forearmr", "lowerarm01r", "rightlowerarm", "bip01rforearm", "lowerarm_r"],
		"wrist_r": ["righthand", "handr", "wristr", "bip01rhand", "hand_r"],
		"hip_l": ["leftupleg", "thighl", "upperleg01l", "leftupperleg", "bip01lthigh", "thigh_l"],
		"knee_l": ["leftleg", "calfl", "shinl", "lowerleg01l", "leftlowerleg", "bip01lcalf", "calf_l"],
		"ankle_l": ["leftfoot", "footl", "bip01lfoot", "foot_l"],
		"hip_r": ["rightupleg", "thighr", "upperleg01r", "rightupperleg", "bip01rthigh", "thigh_r"],
		"knee_r": ["rightleg", "calfr", "shinr", "lowerleg01r", "rightlowerleg", "bip01rcalf", "calf_r"],
		"ankle_r": ["rightfoot", "footr", "bip01rfoot", "foot_r"],
	}
	const CHAINS := [["spine", "neck"], ["neck", "head"], ["shoulder_l", "elbow_l"], ["elbow_l", "wrist_l"],
		["shoulder_r", "elbow_r"], ["elbow_r", "wrist_r"], ["hip_l", "knee_l"], ["knee_l", "ankle_l"],
		["hip_r", "knee_r"], ["knee_r", "ankle_r"]]

	static func _norm(s: String) -> String:
		var n = s.to_lower()
		for junk in ["mixamorig:", "mixamorig_", "mixamorig", "_", ".", " ", "-", ":"]:
			n = n.replace(junk, "")
		return n

	## Puts the owner's skinned figure on the mannequin: finds its skeleton, maps its bones
	## to the mannequin's joints by the usual rig names (ALIASES, compared without case or
	## punctuation), and fits it to the body's height. False when it has no skeleton or
	## fewer than eight limbs could be mapped: the mannequin is shown instead.
	func attach(the_model: Node3D, parent: Node3D, height: float, joints: Dictionary) -> bool:
		model = the_model
		var found = the_model.find_children("*", "Skeleton3D", true, false)
		if found.is_empty():
			return false
		skel = found[0]
		var index = {}
		for b in skel.get_bone_count():
			index[_norm(skel.get_bone_name(b))] = b
		var bones = {}
		for joint in ALIASES:
			for alias in ALIASES[joint]:
				var key = _norm(alias)
				if index.has(key):
					bones[joint] = index[key]
					break
		for chain in CHAINS:
			if bones.has(chain[0]) and bones.has(chain[1]):
				pairs.append([bones[chain[0]], bones[chain[1]], chain[0], chain[1]])
		if pairs.size() < 8:
			return false
		var holder = Node3D.new()
		holder.name = "realistic_figure"
		holder.rotation.y = PI          # glTF figures face +Z; bodies here face -Z
		parent.add_child(holder)
		holder.add_child(the_model)
		var Assets = load("res://scripts/assets.gd")
		Assets.fit(the_model, Vector3(height * 0.3, height, height * 0.3), true)
		return true

	## Each frame, turns each mapped bone of the figure so its limb points the way the
	## mannequin's does (the figure's rest pose first, then each limb from the spine out).
	func drive(joints: Dictionary) -> void:
		if skel == null or not skel.is_inside_tree():
			return
		skel.reset_bone_poses()
		var sg = skel.global_transform
		for p in pairs:
			var b: int = p[0]
			var c: int = p[1]
			var from_j: Node3D = joints[p[2]]
			var to_j: Node3D = joints[p[3]]
			var gb = sg * skel.get_bone_global_pose(b)
			var gc = (sg * skel.get_bone_global_pose(c)).origin
			var cur = gc - gb.origin
			var want = to_j.global_position - from_j.global_position
			if cur.length() < 0.0001 or want.length() < 0.0001:
				continue
			var q = Quaternion(cur.normalized(), want.normalized())
			var new_basis = Basis(q) * gb.basis
			var parent = skel.get_bone_parent(b)
			var pg: Transform3D = sg * (skel.get_bone_global_pose(parent) if parent >= 0 else Transform3D())
			var local = pg.basis.inverse() * new_basis
			skel.set_bone_pose_rotation(b, local.get_rotation_quaternion())
