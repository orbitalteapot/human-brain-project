# Skills: what a body does over time, as a robot's own controllers would do it. The
# realistic world's half of world/bodies.py and world/skills.py: the same body files
# (world/bodies/<name>.json), the same rules, the same floor plan and path search, so a
# skill takes the same time and fails for the same reasons in either world (docs/body.md;
# tests/test_body_skills.py holds the two to it).
#
#   * A skill of s seconds takes floor(s / TICK_SECONDS + 0.5) ticks, counting the tick it
#     was asked in; while it runs the body is busy (its own walking and turning wait), one
#     more skill may wait (queued), any other is refused; "stop" ends it. What the body can
#     already tell (out of reach, hands full, too heavy) is refused at once.
#   * go_to: a path on a 0.1 m grid round walls, furniture and floor things too tall to step
#     over, through doors (a closed one at a price: the walk stops there), at the body's
#     speed, ending within reach of the target and facing it.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Sensors = preload("res://scripts/sensors.gd")

const GRID := 0.1
const WALL_MARGIN := 0.1
const FURNITURE_MARGIN := 0.05
const CLOSED_DOOR_COST := 30.0
const STAND_OFF := 0.75
const TURN_IN_PLACE := 0.5
const FACE_TOLERANCE := 0.25
const WAIT_TICKS := 5
const MAX_EXPANSIONS := 150000
const DENSITY := 300.0
const REACHED := ["grab", "put", "open", "close", "eat", "drink", "sit", "lie", "touch"]
const DOING := {"go_to": "walking", "grab": "reaching for something", "put": "putting something down",
	"drop": "letting go", "give": "handing something over", "open": "opening something",
	"close": "closing something", "eat": "eating", "drink": "drinking", "sit": "sitting down",
	"lie": "lying down", "stand": "getting up", "touch": "reaching out", "point": "pointing",
	"wave": "waving", "read": "opening the book", "play": "starting to play", "cook": "cooking"}

static var _bodies: Dictionary = {}
static var _objects = null

var world                          # world.gd
var _plans: Dictionary = {}        # "radius:step_over" -> FloorPlan


## Ties the skills to the world they act in.
func setup(w) -> void:
	world = w


## The house changed (furniture moved: a new day's variation): plan anew.
func forget_plans() -> void:
	_plans.clear()


# -------------------------------------------------------------------- body files --
## world/bodies, found from the Godot project's folder (world/realistic).
static func bodies_dir() -> String:
	return ProjectSettings.globalize_path("res://").path_join("../bodies").simplify_path()


## A body file (world/bodies/<name>.json, or a path to one) with what follows from it;
## {"error": ...} when there is none or it is not a body.
##
## It also works out whether the body is ``certain`` (every grasp holds, nothing sticks or
## slips: no dice are thrown for it) and whether things can slip from its hands while it
## walks. Read once per name, and kept.
static func load_body(name_: String) -> Dictionary:
	if name_ == "":
		name_ = "human_adult"
	if _bodies.has(name_):
		return _bodies[name_]
	var path = name_
	if not (name_.ends_with(".json") or name_.begins_with("/") or name_.contains("/")):
		path = bodies_dir().path_join(name_ + ".json")
	var text = FileAccess.get_file_as_string(path)
	if text == "":
		return {"error": "no body called %s (no file %s)" % [name_, path]}
	var data = JSON.parse_string(text)
	if typeof(data) != TYPE_DICTIONARY:
		return {"error": "the body file %s is not a JSON object" % path}
	var spec: Dictionary = data
	for key in ["height", "eye_height", "shoulder_height", "body_radius", "reach", "hands", "walk_speed",
			"back_speed", "strafe_speed", "turn_rate", "skills"]:
		if not spec.has(key) or spec[key] == null:
			return {"error": "the body file %s has no %s" % [path, key]}
	spec["reach_angle"] = deg_to_rad(float(spec.get("reach_angle_deg", 100.0)))
	var grasp: Dictionary = spec.get("grasp", {})
	var certain = float(grasp.get("default", 1.0)) >= 1.0 and float(grasp.get("tiny_factor", 1.0)) >= 1.0 \
		and float(grasp.get("heavy_penalty", 0.0)) <= 0.0 and float(grasp.get("other_hand_busy", 1.0)) >= 1.0
	for v in Dictionary(grasp.get("by_shape", {})).values() + Dictionary(grasp.get("by_kind", {})).values():
		certain = certain and float(v) >= 1.0
	var slips = false
	for v in Dictionary(spec.get("slip_per_metre", {})).values():
		slips = slips or float(v) > 0.0
	for v in Dictionary(spec.get("stick", {})).values():
		certain = certain and float(v) <= 0.0
	spec["slips"] = slips
	spec["certain"] = certain and not slips
	_bodies[name_] = spec
	return spec


## world/bodies/objects.json's kinds: each kind of thing's mass and shape class. Read once.
static func objects() -> Dictionary:
	if _objects == null:
		var text = FileAccess.get_file_as_string(bodies_dir().path_join("objects.json"))
		var data = JSON.parse_string(text) if text != "" else null
		_objects = data.get("kinds", {}) if typeof(data) == TYPE_DICTIONARY else {}
	return _objects


## [mass in kg, shape class] of a thing of this kind and size.
##
## A kind the file does not list weighs what its size gives at DENSITY (300 kg/m^3), at
## least 50 g.
static func object_info(kind: String, size: float) -> Array:
	var entry = objects().get(kind, null)
	if entry != null:
		return [float(entry.get("mass", 0.1)), str(entry.get("shape", "other"))]
	return [maxf(DENSITY * size * size * size, 0.05), "other"]


## The body's sensors section (world/sensors.py, scripts/sensors.gd), its battery the
## body's own: as BodySpec.sensors_section (world/bodies.py).
static func sensors_section(spec: Dictionary) -> Dictionary:
	var section: Dictionary = Dictionary(spec.get("sensors", {})).duplicate(true) if spec.get("sensors") is Dictionary else {}
	if not section.has("base"):
		section["base"] = "ideal"
	var b = spec.get("battery", null)
	if b is Dictionary and not b.is_empty():
		var own: Dictionary = Dictionary(section.get("battery", {})).duplicate(true) if section.get("battery") is Dictionary else {}
		own["capacity_wh"] = float(b.get("capacity_wh", 0.0))
		if b.get("voltage", null) != null:
			own["voltage"] = float(b["voltage"])
		section["battery"] = own
	return section


## As BodySpec.watts: the battery's draw doing this, holding carrying_kg; 0 without one.
static func watts(spec: Dictionary, activity_: String, carrying_kg: float = 0.0) -> float:
	var b = spec.get("battery", null)
	if not (b is Dictionary) or b.is_empty():
		return 0.0
	var draw: Dictionary = b.get("watts", {})
	return float(draw.get(activity_, draw.get("standing", 0.0))) + float(b.get("carry_w_per_kg", 0.0)) * maxf(carrying_kg, 0.0)


## How long a skill takes this body, from its body file (0: done at once).
static func seconds_of(spec: Dictionary, skill: String) -> float:
	return float(Dictionary(spec.get("skills", {})).get(skill, 0.0))


## How many ticks a skill of ``seconds`` takes: rounded to the nearest tick, at least one (0
## for none).
static func ticks_of(seconds: float) -> int:
	if seconds <= 0.0:
		return 0
	return maxi(1, int(floor(seconds / C.TICK_SECONDS + 0.5)))


## As BodySpec.grasp_chance (world/bodies.py).
##
## The chance a grasp holds: by kind or shape class, less for a tiny thing, less as the
## thing nears what one hand can lift, and less with the other hand busy.
static func grasp_chance(spec: Dictionary, kind: String, size: float, mass: float, other_hand_busy: bool) -> float:
	var grasp: Dictionary = spec.get("grasp", {})
	var shape: String = object_info(kind, size)[1]
	var by_kind: Dictionary = grasp.get("by_kind", {})
	var by_shape: Dictionary = grasp.get("by_shape", {})
	var p = float(grasp.get("default", 1.0))
	if by_kind.has(kind):
		p = float(by_kind[kind])
	elif by_shape.has(shape):
		p = float(by_shape[shape])
	if size < float(grasp.get("tiny_size", 0.0)):
		p *= float(grasp.get("tiny_factor", 1.0))
	var payload = float(spec.get("hand_payload", 25.0))
	if payload > 0.0:
		p *= 1.0 - float(grasp.get("heavy_penalty", 0.0)) * minf(mass / payload, 1.0)
	if other_hand_busy:
		p *= float(grasp.get("other_hand_busy", 1.0))
	return clampf(p, 0.0, 1.0)


## The chance something of a shape class slips from a hand over ``metres`` of walking: 1 -
## (1 - p)^metres, with the body file's p per metre.
static func slip_chance(spec: Dictionary, shape: String, metres: float) -> float:
	var table: Dictionary = spec.get("slip_per_metre", {})
	var per = float(table.get(shape, table.get("default", 0.0)))
	if per <= 0.0 or metres <= 0.0:
		return 0.0
	return 1.0 - pow(1.0 - minf(per, 1.0), metres)


# ------------------------------------------------------------------ a body for a being --
## Puts an agent in a body: its height, radius, eyes, speeds, turn rate, reach, gaze limits
## and falls from the body file. Any skill under way is dropped, and a thing in a second
## hand the new body does not have is put down.
func embody(a, spec: Dictionary) -> void:
	a.spec = spec
	a.height = float(spec["height"])
	a.radius = float(spec["body_radius"])
	var eye = float(spec["eye_height"])
	a.eye_height = -1.0 if absf(eye - (a.height - 0.1)) < 1e-9 else eye
	a.walk_speed = float(spec["walk_speed"])
	a.back_speed = float(spec["back_speed"])
	a.strafe_speed = float(spec["strafe_speed"])
	a.turn_rate = float(spec["turn_rate"])
	a.reach = float(spec["reach"])
	a.reach_angle = float(spec["reach_angle"])
	a.gaze_yaw_limit = float(spec.get("gaze_yaw_limit", C.GAZE_YAW_LIMIT))
	a.gaze_pitch_limit = float(spec.get("gaze_pitch_limit", C.GAZE_PITCH_LIMIT))
	a.fall_speed = float(spec.get("fall_speed", C.FALL_SPEED))
	a.fall_chance = float(spec.get("fall_chance", C.FALL_CHANCE))
	a.skill = null
	a.queued = null
	if int(spec["hands"]) < 2 and a.left != null and a.left != a.holding:
		if world.things.has(a.left):
			world._place_on_floor(world.things[a.left], a.x, a.y)
		a.left = null


## What the figure needs to be drawn as this body (humanoid.gd).
static func shape_of(spec: Dictionary) -> Dictionary:
	return {"look": str(spec.get("look", "human")), "eye_height": float(spec.get("eye_height", 1.6)),
		"shoulder_height": float(spec.get("shoulder_height", 1.4)), "radius": float(spec.get("body_radius", 0.25)),
		"arm_length": float(spec.get("arm_length", 0.72)), "name": str(spec.get("name", ""))}


# ---------------------------------------------------------------- hands and load --
## Whether the body has a hand free (a second hand counts when its body has two).
func free_hand(a) -> bool:
	if a.holding == null:
		return true
	return not a.spec.is_empty() and int(a.spec["hands"]) > 1 and a.left == null


## What it is told when it has no hand free.
func hands_full(a) -> String:
	return "your hands are full" if not a.spec.is_empty() and int(a.spec["hands"]) > 1 else "your hand is full"


## A thing's mass in kg, with everything in or on it.
func mass_of(t) -> float:
	var mass: float = t.mass if t.mass >= 0.0 else float(object_info(t.kind, t.size)[0])
	for other in world.things.values():
		if str(other.on) == t.id and other.id != t.id:
			mass += mass_of(other)
	return mass


## The mass in its hands (one thing held in both counts once).
func carrying(a) -> float:
	var total = 0.0
	if a.holding != null and world.things.has(a.holding):
		total += mass_of(world.things[a.holding])
	if a.left != null and a.left != a.holding and world.things.has(a.left):
		total += mass_of(world.things[a.left])
	return total


## Why this body cannot take this thing as well as what it holds ("": it can).
func carry_refusal(a, t) -> String:
	if a.spec.is_empty():
		return ""
	var mass = mass_of(t)
	if mass > float(a.spec.get("lift_limit", 50.0)):
		return "the %s is too heavy to lift" % t.kind
	if carrying(a) + mass > float(a.spec.get("carry_limit", 25.0)):
		return "the %s is too heavy to carry with what you hold" % t.kind
	if mass > float(a.spec.get("hand_payload", 25.0)):
		if int(a.spec["hands"]) < 2:
			return "the %s is too heavy to lift" % t.kind
		if a.holding != null:
			return "the %s needs both hands" % t.kind
	return ""


## Whether a grasp holds this time: always for a certain body; otherwise a throw of the
## world's dice against ``grasp_chance`` (a slip is told to it).
func grasp_holds(a, t) -> bool:
	if a.spec.is_empty() or bool(a.spec.get("certain", true)):
		return true
	var chance = grasp_chance(a.spec, t.kind, t.size, mass_of(t), a.holding != null)
	if chance >= 1.0 or world.rng.randf() < chance:
		return true
	world._event(a, "the %s slipped from your fingers" % t.kind)
	return false


## Whether the thing needs both hands: heavier than one hand can hold, for a body that has
## two.
func two_handed(a, t) -> bool:
	return not a.spec.is_empty() and int(a.spec["hands"]) > 1 and mass_of(t) > float(a.spec.get("hand_payload", 25.0))


## Whether ``what`` (the body file's "stick": a door, a lid) sticks this time, by the
## world's dice.
func sticks(a, what: String) -> bool:
	if a.spec.is_empty():
		return false
	var chance = float(Dictionary(a.spec.get("stick", {})).get(what, 0.0))
	return chance > 0.0 and world.rng.randf() < chance


## Tidies the hands after a verb: a second hand's thing that is no longer held is forgotten,
## and a thing in the second hand alone moves to the main one.
func settle_hands(a) -> void:
	if a.left != null:
		var t = world.things.get(a.left, null)
		if t == null or t.held_by != a.id:
			a.left = null
	if a.holding == null and a.left != null:
		a.holding = a.left
		a.left = null


## Do a verb now (a skill's last tick); item chooses which held thing.
##
## The thing named by ``item``, when it is in the second hand, is swapped into the main one
## first.
func run_verb(a, verb: String, target, item) -> void:
	if item != null and a.left == item and a.holding != item:
		var h = a.holding
		a.holding = a.left
		a.left = h
	world._verb(a, verb, target)
	settle_hands(a)


## What a robot body's state refuses (API 3, sensors.gd): a body with a battery charges
## and does not eat; overheated arms neither grasp nor put down.
static func body_refusal(a, verb: String) -> String:
	if verb == "eat" and Sensors.charges(a):
		return "you don't eat: you charge"
	if (verb == "grab" or verb == "put") and Sensors.overheated(a, "arms"):
		return "your arms are overheated: let them cool down"
	return ""


## Whether a skill may start now. What the body can already tell refuses it at once (out of
## reach, nothing in hand to put, no free hand, too heavy, the body's own state), with the
## reason told to it and logged.
func precheck(a, verb: String, target, _item) -> bool:
	var refusal = body_refusal(a, verb)
	if refusal != "":
		pass
	elif (verb == "put" or verb == "drop") and a.holding == null:
		refusal = "you are not holding anything"
	elif verb == "grab" and not free_hand(a):
		refusal = hands_full(a)
	elif REACHED.has(verb) and target != null and str(target) != "floor":
		var r = world.resolve(a, target)
		var kind = r[0]
		var obj = r[1]
		if kind == null:
			refusal = "you reach for nothing"
		elif kind != "self":
			if not (kind == "thing" and obj.held_by == a.id):
				var before: int = a.events.size()
				if world._refuse_reach(a, kind, obj):
					refusal = a.events[before]
					a.events.remove_at(before)
			if refusal == "" and verb == "grab" and kind == "thing" and obj.held_by == null and obj.movable:
				refusal = carry_refusal(a, obj)
	if refusal == "":
		return true
	world._event(a, refusal)
	world._log(a, verb, target, refusal)
	return false


# --------------------------------------------------------------------- requests --
## A verb of the being's action (API 3): "stop" ends the skill under way and the one queued;
## another verb starts at once, or waits in the queue while a skill runs (only one may
## wait). Asking for what is already under way or queued changes nothing; a further request
## is refused as busy (said at most every 5 ticks).
func request(a, verb: String, target, item) -> void:
	if verb == "stop":
		if a.skill != null or a.queued != null:
			var doing = a.skill["verb"] if a.skill != null else a.queued[0]
			a.skill = null
			a.queued = null
			world._event(a, "you stopped")
			world._log(a, "stop", doing, "you stopped")
		else:
			world._event(a, "you are not doing anything")
		return
	var running = a.skill
	if running != null:
		if running["verb"] == verb and running["target"] == target:
			return
		if a.queued != null and a.queued[0] == verb and a.queued[1] == target:
			return
		if a.queued == null:
			a.queued = [verb, target, item]
			return
		if world.tick - a.last_busy >= 5:
			a.last_busy = world.tick
			var text = "you are busy: you are still " + str(DOING.get(running["verb"], running["verb"] + "ing"))
			world._event(a, text)
			world._log(a, verb, target, text)
		return
	start(a, verb, target, item)


## Starts a skill: go_to plans its walk; a skill that takes no time is done now; any other,
## if ``precheck`` lets it, runs for its ticks and its verb is done on its last.
func start(a, verb: String, target, item) -> void:
	if verb == "go_to":
		_go(a, target)
		return
	var ticks = ticks_of(seconds(a, verb, target))
	if ticks == 0:
		run_verb(a, verb, target, item)
		return
	if not precheck(a, verb, target, item):
		a.queued = null
		return
	a.skill = {"verb": verb, "target": target, "item": item, "ticks": ticks, "done": 0}


## How long a verb takes this body with this target: a lid opens faster than a door, giving
## is its own skill, standing from lying or after a fall takes longer, and grabbing from low
## down adds the body's floor_extra.
func seconds(a, verb: String, target) -> float:
	var spec: Dictionary = a.spec
	var skill = verb
	var kind = null
	var obj = null
	if target != null:
		var r = world.resolve(a, target)
		kind = r[0]
		obj = r[1]
	if (verb == "open" or verb == "close") and kind == "thing":
		skill = verb + "_lid"
	elif verb == "put" and kind == "agent":
		skill = "give"
	elif verb == "stand" and a.posture == "lying":
		skill = "stand_from_lying"
	elif verb == "stand" and a.posture == "fallen":
		skill = "get_up"
	var s = seconds_of(spec, skill)
	if s > 0.0 and verb == "grab" and kind == "thing" and float(spec.get("floor_extra", 0.0)) > 0.0:
		if world.thing_position(obj).z < float(spec.get("low_height", 0.0)):
			s += float(spec.get("floor_extra", 0.0))
	return s


## How far a skill has got (0..1): the share of its ticks done, or of its walk walked.
func progress(skill: Dictionary) -> float:
	if skill["verb"] == "go_to":
		var length: float = skill["length"]
		return minf(float(skill["walked"]) / length, 1.0) if length > 1e-6 else 1.0
	return minf(float(skill["done"]) / float(skill["ticks"]), 1.0) if int(skill["ticks"]) > 0 else 1.0


## Moves the body's skill on by one tick (the world calls it each tick): a walk takes its
## step, another skill counts its tick and does its verb on the last. When it ends, the
## queued skill starts.
func advance(a) -> void:
	var skill = a.skill
	if skill == null:
		return
	var finished = false
	if skill["verb"] == "go_to":
		finished = _walk(a, skill)
	else:
		skill["done"] = int(skill["done"]) + 1
		finished = int(skill["done"]) >= int(skill["ticks"])
		if finished:
			a.skill = null
			run_verb(a, skill["verb"], skill["target"], skill["item"])
	if finished and a.skill == skill:
		a.skill = null
	if finished and a.skill == null and a.queued != null:
		var q = a.queued
		a.queued = null
		start(a, q[0], q[1], q[2])


## What the body is doing, for its battery's draw (the body file's battery.watts).
func activity(a) -> String:
	if a.asleep:
		return "asleep"
	if a.posture == "lying" or a.posture == "fallen":
		return "lying"
	if a.posture == "sitting":
		return "sitting"
	if a.speed > 0.05:
		return "walking"
	if a.skill != null:
		return "manipulating"
	return "standing"


## Things in its hands may slip while it walks.
##
## Each thing held may slip, by ``slip_chance`` for its shape over the metres walked this
## tick: it falls to the floor at the hand with a thud.
func carried(a, metres: float) -> void:
	if a.spec.is_empty() or not bool(a.spec.get("slips", false)) or metres <= 0.0 or a.holding == null:
		return
	var held = [a.holding]
	if a.left != null and a.left != a.holding:
		held.append(a.left)
	for id in held:
		if not world.things.has(id):
			continue
		var t = world.things[id]
		var shape: String = object_info(t.kind, t.size)[1]
		if world.rng.randf() < slip_chance(a.spec, shape, metres):
			var hp: Vector3 = a.hand(1 if id == a.left and id != a.holding else 0)
			if a.holding == id:
				a.holding = null
			if a.left == id:
				a.left = null
			world._place_on_floor(t, hp.x, hp.y)
			world._event(a, "the %s slipped from your hand" % t.kind)
			world._noise("thud", hp.x, hp.y, 0.35, "")
			settle_hands(a)


# ------------------------------------------------------------------------- go --
## The floor plan for a body of this radius and step-over height, made once and kept until
## the house changes (``forget_plans``): walls and windows solid, doors as doors, and
## furniture taller than it can step over.
func floor_plan(a) -> FloorPlan:
	var step_over = float(a.spec.get("step_over", 0.3))
	var key = "%.3f:%.3f" % [a.radius, step_over]
	if _plans.has(key):
		return _plans[key]
	var layout = world.layout
	var walls = []
	var door_list = []
	for p in layout.pieces:
		var kind: String = p["kind"]
		if kind == "door":
			door_list.append([p["id"], p["a"].x, p["a"].y, p["b"].x, p["b"].y])
		elif kind != "arch" and kind != "gate":
			walls.append([p["a"].x, p["a"].y, p["b"].x, p["b"].y])
	var boxes = []
	for fid in layout.furniture_order:
		for b in world.furniture[fid]["boxes"]:
			if float(b[4]) > step_over:
				boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3])])
	var plan = FloorPlan.new()
	plan.build(walls, door_list, boxes, layout.bounds, a.radius)
	_plans[key] = plan
	return plan


## Where a go_to ends for a target: near enough to reach it (STAND_OFF of its reach),
## measured to a thing's edge, furniture's boxes, a door's, window's or mirror's segment, a
## lamp's switch, or a body (at least 0.6 m from it).
func goal_of(a, kind: String, obj) -> Dictionary:
	var stand_off = STAND_OFF * float(a.reach)
	match kind:
		"thing":
			var p: Vector3 = world.thing_position(obj)
			return {"kind": "point", "x": p.x, "y": p.y, "size": obj.size / 2.0, "stand_off": stand_off}
		"furniture":
			var boxes = []
			for b in obj["boxes"]:
				boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3])])
			var c: Vector2 = obj["center"]
			return {"kind": "boxes", "x": c.x, "y": c.y, "size": 0.0, "boxes": boxes, "stand_off": stand_off}
		"door", "window", "mirror":
			var pa: Vector2 = obj["a"]
			var pb: Vector2 = obj["b"]
			return {"kind": "segment", "x": 0.5 * (pa.x + pb.x), "y": 0.5 * (pa.y + pb.y), "size": 0.0,
				"segment": [pa.x, pa.y, pb.x, pb.y], "stand_off": stand_off}
		"light":                              # a room's lamp: to its switch
			var sw: Vector2 = obj["switch"]
			return {"kind": "point", "x": sw.x, "y": sw.y, "size": 0.0, "stand_off": stand_off}
	return {"kind": "point", "x": obj.x, "y": obj.y, "size": obj.radius, "stand_off": maxf(stand_off, 0.6)}


## How a walk's end names its target: a body as this being knows it, else "the sofa", "the
## cup".
func _what(a, kind: String, obj) -> String:
	if kind == "agent":
		return world.what(a, obj.id)
	if obj is Dictionary:
		return "the " + str(obj.get("kind", kind))
	return "the " + str(obj.kind)


## Starts a go_to: refused when there is nothing to go to, it is not standing, or it already
## holds the target. Already within reach, it only turns to face the target; else a path is
## planned (``_plan``) and walked tick by tick (``_walk``). No path: "there is no way
## there".
func _go(a, target) -> void:
	var kind = null
	var obj = null
	if target != null:
		var r = world.resolve(a, target)
		kind = r[0]
		obj = r[1]
	var text = ""
	if kind == null or kind == "self":
		text = "you are already here" if kind == "self" else "there is nothing like that to go to"
	elif a.posture != "standing":
		text = ("you cannot walk while %s; stand up first" % a.posture) if a.posture != "fallen" \
			else "you are on the ground; stand up first"
	elif kind == "thing" and obj.held_by == a.id:
		world._event(a, "you are already holding it")
		world._log(a, "go_to", target, "you are already holding it")
		return
	if text != "":
		world._event(a, text)
		world._log(a, "go_to", target, text)
		a.queued = null
		return
	var goal = goal_of(a, kind, obj)
	var what = _what(a, kind, obj)
	if FloorPlan.goal_distance(goal, a.x, a.y) <= float(goal["stand_off"]):
		a.skill = {"verb": "go_to", "target": target, "item": null, "path": [], "goal": goal, "reached": true,
			"length": 0.0, "walked": 0.0, "waited": 0, "stuck": 0, "replans": 0, "what": what}
		return
	var planned = _plan(a, goal, target)
	var path: Array = planned[0]
	if path.is_empty():
		world._event(a, "there is no way there")
		world._log(a, "go_to", target, "there is no way there")
		a.queued = null
		return
	var length = 0.0
	var hx: float = a.x
	var hy: float = a.y
	for p in path:
		length += sqrt((p[0] - hx) * (p[0] - hx) + (p[1] - hy) * (p[1] - hy))
		hx = p[0]
		hy = p[1]
	a.skill = {"verb": "go_to", "target": target, "item": null, "path": path, "goal": goal, "reached": planned[1],
		"length": length, "walked": 0.0, "waited": 0, "stuck": 0, "replans": 0, "what": what}


## Plans a path on the floor plan to a goal: closed doors cost CLOSED_DOOR_COST more, and
## things on the floor too big to step over (but the target) are in the way. [waypoints,
## whether the goal is reached at their end].
func _plan(a, goal: Dictionary, target) -> Array:
	var plan = floor_plan(a)
	var closed = {}
	for k in plan.door_ids.size():
		if not bool(world.doors[plan.door_ids[k]]["open"]):
			closed[k] = true
	var discs = []
	var step_over = float(a.spec.get("step_over", 0.3))
	for t in world.things.values():
		if str(t.on) == "floor" and t.held_by == null and t.id != target and t.size > step_over:
			discs.append([t.x, t.y, t.size / 2.0])
	return plan.plan(a.x, a.y, goal, closed, plan.discs(discs))


## Tells the being how its walk ended, and logs it.
func _finish_go(a, skill: Dictionary, text: String) -> void:
	world._event(a, text)
	world._log(a, "go_to", skill["target"], text)


## What a step to (nx_, ny_) would run into ("" for nothing): walls, furniture, doors,
## bodies. Small things on the floor are nudged aside, as when it walks itself.
##
## The body's own physics body is tested where the being stands, and things are left out of
## the test.
func _blocked_by(a, nx_: float, ny_: float) -> String:
	var body: CharacterBody3D = a.body
	if body == null:
		return ""
	body.global_position = C.p2g(a.x, a.y, a.seat_z)
	var mask = body.collision_mask
	body.collision_mask = mask & ~C.L_THINGS
	var col = body.move_and_collide(Vector3(nx_ - a.x, 0.0, -(ny_ - a.y)), true, 0.001, false)
	body.collision_mask = mask
	if col == null:
		return ""
	return world._tag_of(col.get_collider())


## One tick of a walk; true once it has ended (arrived or stopped).
##
## It turns toward the next waypoint at its turn rate (turning in place when more than
## TURN_IN_PLACE off), steps up to its speed's distance for the tick (halved when exhausted,
## less in pain or with overheated legs), nudges small things aside, and lets held things
## slip. At the path's end it turns to face the target; then it has arrived, or got as close
## as it could.
func _walk(a, skill: Dictionary) -> bool:
	var spec: Dictionary = a.spec
	a.speed = 0.0
	if a.posture != "standing" or a.asleep:
		a.queued = null
		_finish_go(a, skill, "you stopped")
		return true
	var scale = 1.0
	if a.needs != null:
		if a.needs.rest < 0.1 or a.needs.energy < 0.05:
			scale *= 0.5
		if a.needs.pain > 0.6:
			scale *= 0.6
	scale *= Sensors.speed_scale(a)                  # API 3: overheated legs walk at half speed
	var budget = float(spec["walk_speed"]) * scale * C.TICK_SECONDS
	var turn = float(spec["turn_rate"]) * C.TICK_SECONDS
	var moved = 0.0
	var path: Array = skill["path"]
	while not path.is_empty() and moved < budget - 1e-9:
		var wp: Array = path[0]
		var dx: float = wp[0] - a.x
		var dy: float = wp[1] - a.y
		var d = sqrt(dx * dx + dy * dy)
		if d < 1e-6:
			path.pop_front()
			continue
		var err = C.wrap(atan2(dy, dx) - a.heading)
		a.heading = C.wrap(a.heading + clampf(err, -turn, turn))
		if absf(err) > TURN_IN_PLACE:
			break
		var step = minf(budget - moved, d)
		var nx_: float = a.x + dx / d * step
		var ny_: float = a.y + dy / d * step
		var hit = _blocked_by(a, nx_, ny_)
		if hit != "":
			return _blocked(a, skill, hit, moved)
		var dir = Vector2(dx / d, dy / d)
		a.x = nx_
		a.y = ny_
		moved += step
		skill["walked"] = float(skill["walked"]) + step
		skill["waited"] = 0
		world._nudge_things(a, dir)
		if step >= d - 1e-9:
			path.pop_front()
	a.speed = moved / C.TICK_SECONDS
	if moved > 0.0:
		carried(a, moved)
	if not path.is_empty():
		return false
	var goal: Dictionary = skill["goal"]
	var tx: float = goal["x"]
	var ty: float = goal["y"]
	if goal["kind"] == "boxes":
		var bx0 = INF
		var by0 = INF
		var bx1 = -INF
		var by1 = -INF
		for b in goal["boxes"]:
			bx0 = minf(bx0, b[0])
			by0 = minf(by0, b[1])
			bx1 = maxf(bx1, b[2])
			by1 = maxf(by1, b[3])
		tx = minf(maxf(a.x, bx0), bx1)
		ty = minf(maxf(a.y, by0), by1)
	elif goal["kind"] == "segment":
		var s: Array = goal["segment"]
		tx = 0.5 * (s[0] + s[2])
		ty = 0.5 * (s[1] + s[3])
	if sqrt((tx - a.x) * (tx - a.x) + (ty - a.y) * (ty - a.y)) > 1e-3:
		var err2 = C.wrap(atan2(ty - a.y, tx - a.x) - a.heading)
		if absf(err2) > FACE_TOLERANCE:
			if moved <= 0.0:
				a.heading = C.wrap(a.heading + clampf(err2, -turn, turn))
			if absf(C.wrap(atan2(ty - a.y, tx - a.x) - a.heading)) > FACE_TOLERANCE:
				return false
	if bool(skill["reached"]):
		_finish_go(a, skill, "you arrived at " + str(skill["what"]))
	else:
		a.queued = null
		_finish_go(a, skill, "you got as close as you could to " + str(skill["what"]))
	return true


## A step was blocked by ``hit``: a closed door ends the walk; a body is waited for up to
## WAIT_TICKS ticks; anything else, after three ticks stuck, is planned round (twice at
## most) before the walk ends.
func _blocked(a, skill: Dictionary, hit: String, moved: float) -> bool:
	a.speed = moved / C.TICK_SECONDS
	if world.doors.has(hit) and not bool(world.doors[hit]["open"]):
		a.queued = null
		_finish_go(a, skill, "you stopped: the door is closed")
		return true
	if world.agents.has(hit):
		skill["waited"] = int(skill["waited"]) + 1
		if int(skill["waited"]) > WAIT_TICKS:
			a.queued = null
			_finish_go(a, skill, "you stopped: %s is in the way" % world.what(a, hit))
			return true
		return false
	skill["stuck"] = int(skill["stuck"]) + 1
	if int(skill["stuck"]) > 2:
		if int(skill["replans"]) < 2:
			skill["replans"] = int(skill["replans"]) + 1
			skill["stuck"] = 0
			var planned = _plan(a, skill["goal"], skill["target"])
			if not (planned[0] as Array).is_empty():
				skill["path"] = planned[0]
				skill["reached"] = planned[1]
				return false
		a.queued = null
		_finish_go(a, skill, "you stopped: %s is in the way" % world.what(a, hit))
		return true
	return false


# ------------------------------------------------------------------ the floor plan --
## As world/skills.py FloorPlan: walls (windows, fences) and furniture taller than the
## body steps over are solid, grown by its radius and a margin; a doorway's cells are its
## door's: free when open, CLOSED_DOOR_COST more when closed.
##
## A grid of GRID cells over the house's bounds and half a metre round them, searched with
## A*.
class FloorPlan:
	var x0 = 0.0
	var y0 = 0.0
	var nx = 0
	var ny = 0
	var radius = 0.25
	var solid = PackedByteArray()
	var door = PackedInt32Array()
	var door_ids: Array = []

	## The distance from a point to a goal: to the nearest of its boxes, to its segment, or
	## to its point less its size.
	static func goal_distance(goal: Dictionary, x: float, y: float) -> float:
		match str(goal["kind"]):
			"boxes":
				var best = INF
				for b in goal["boxes"]:
					best = minf(best, rect_distance(x, y, b[0], b[1], b[2], b[3]))
				return best
			"segment":
				var s: Array = goal["segment"]
				return segment_distance(x, y, s[0], s[1], s[2], s[3])
		var dx = x - float(goal["x"])
		var dy = y - float(goal["y"])
		return maxf(0.0, sqrt(dx * dx + dy * dy) - float(goal["size"]))


	## The distance from a point to the segment a..b.
	static func segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
		var vx = bx - ax
		var vy = by - ay
		var l2 = vx * vx + vy * vy
		var t = 0.0 if l2 <= 1e-12 else clampf(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
		var dx = px - (ax + t * vx)
		var dy = py - (ay + t * vy)
		return sqrt(dx * dx + dy * dy)


	## The distance from a point to a rectangle (0 inside).
	static func rect_distance(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
		var dx = maxf(maxf(x0 - px, 0.0), px - x1)
		var dy = maxf(maxf(y0 - py, 0.0), py - y1)
		return sqrt(dx * dx + dy * dy)

	## Lays the grid out: walls grown by the body's radius and WALL_MARGIN are solid,
	## furniture boxes grown by its radius and FURNITURE_MARGIN are solid, and each door's
	## cells are marked as that door's (where they are not solid already).
	func build(walls: Array, doors_: Array, boxes: Array, bounds: Array, radius_: float) -> void:
		x0 = float(bounds[0]) - 0.5
		y0 = float(bounds[1]) - 0.5
		nx = int(ceil((float(bounds[2]) - float(bounds[0]) + 1.0) / GRID))
		ny = int(ceil((float(bounds[3]) - float(bounds[1]) + 1.0) / GRID))
		radius = radius_
		solid.resize(nx * ny)
		solid.fill(0)
		door.resize(nx * ny)
		door.fill(-1)
		var grow = radius + WALL_MARGIN
		for w in walls:
			_mark_segment(float(w[0]), float(w[1]), float(w[2]), float(w[3]), grow, -1)
		for b in boxes:
			var g = radius + FURNITURE_MARGIN
			var i0 = maxi(int(floor((b[0] - g - x0) / GRID)) - 1, 0)
			var i1 = mini(int(ceil((b[2] + g - x0) / GRID)) + 1, nx - 1)
			var j0 = maxi(int(floor((b[1] - g - y0) / GRID)) - 1, 0)
			var j1 = mini(int(ceil((b[3] + g - y0) / GRID)) + 1, ny - 1)
			for j in range(j0, j1 + 1):
				for i in range(i0, i1 + 1):
					var px = x0 + (i + 0.5) * GRID
					var py = y0 + (j + 0.5) * GRID
					if rect_distance(px, py, b[0], b[1], b[2], b[3]) < g:
						solid[j * nx + i] = 1
		for k in doors_.size():
			door_ids.append(str(doors_[k][0]))
			_mark_segment(float(doors_[k][1]), float(doors_[k][2]), float(doors_[k][3]), float(doors_[k][4]), grow, k)

	## Marks the cells within ``grow`` of the segment a..b: solid for a wall, or as door
	## ``door_index``'s.
	func _mark_segment(ax: float, ay: float, bx: float, by: float, grow: float, door_index: int) -> void:
		var i0 = maxi(int(floor((minf(ax, bx) - grow - x0) / GRID)) - 1, 0)
		var i1 = mini(int(ceil((maxf(ax, bx) + grow - x0) / GRID)) + 1, nx - 1)
		var j0 = maxi(int(floor((minf(ay, by) - grow - y0) / GRID)) - 1, 0)
		var j1 = mini(int(ceil((maxf(ay, by) + grow - y0) / GRID)) + 1, ny - 1)
		for j in range(j0, j1 + 1):
			for i in range(i0, i1 + 1):
				var px = x0 + (i + 0.5) * GRID
				var py = y0 + (j + 0.5) * GRID
				if segment_distance(px, py, ax, ay, bx, by) < grow:
					var index = j * nx + i
					if door_index < 0:
						solid[index] = 1
					elif solid[index] == 0:
						door[index] = door_index

	## The index of the cell a plan point is in (clamped to the grid).
	func cell(x: float, y: float) -> int:
		var i = clampi(int((x - x0) / GRID), 0, nx - 1)
		var j = clampi(int((y - y0) / GRID), 0, ny - 1)
		return j * nx + i

	## The x of a cell's centre.
	func cx(index: int) -> float:
		return x0 + (index % nx + 0.5) * GRID

	## The y of a cell's centre.
	func cy(index: int) -> float:
		return y0 + (index / nx + 0.5) * GRID

	## Whether a cell is solid or taken by something on the floor (``extra``).
	func blocked(index: int, extra: Dictionary) -> bool:
		return solid[index] != 0 or extra.has(index)

	## The cells taken by things on the floor, each a disc grown by the body's radius and
	## FURNITURE_MARGIN: {cell index: true}.
	func discs(list: Array) -> Dictionary:
		var out = {}
		for d in list:
			var grow = float(d[2]) + radius + FURNITURE_MARGIN
			var i0 = int((float(d[0]) - grow - x0) / GRID)
			var j0 = int((float(d[1]) - grow - y0) / GRID)
			var i1 = int((float(d[0]) + grow - x0) / GRID)
			var j1 = int((float(d[1]) + grow - y0) / GRID)
			for j in range(maxi(j0, 0), mini(j1, ny - 1) + 1):
				for i in range(maxi(i0, 0), mini(i1, nx - 1) + 1):
					var px = x0 + (i + 0.5) * GRID
					var py = y0 + (j + 0.5) * GRID
					if sqrt((px - float(d[0])) * (px - float(d[0])) + (py - float(d[1])) * (py - float(d[1]))) < grow:
						out[j * nx + i] = true
		return out

	## The free cell nearest ``start`` within ``cells`` cells (the body may stand where the
	## grid calls solid, against a wall); -1 for none.
	func _free_near(start: int, extra: Dictionary, cells: int = 8) -> int:
		if not blocked(start, extra):
			return start
		var sj = start / nx
		var si = start % nx
		var best = -1
		var best_d = 0
		for j in range(maxi(sj - cells, 0), mini(sj + cells, ny - 1) + 1):
			for i in range(maxi(si - cells, 0), mini(si + cells, nx - 1) + 1):
				var index = j * nx + i
				if blocked(index, extra):
					continue
				var d = (i - si) * (i - si) + (j - sj) * (j - sj)
				if best < 0 or d < best_d:
					best = index
					best_d = d
		return best

	# A binary heap of (f, g, index), ordered as Python's heapq orders those tuples.
	var _hf = PackedFloat64Array()
	var _hg = PackedFloat64Array()
	var _hi = PackedInt32Array()

	func _less(a: int, b: int) -> bool:
		if _hf[a] != _hf[b]:
			return _hf[a] < _hf[b]
		if _hg[a] != _hg[b]:
			return _hg[a] < _hg[b]
		return _hi[a] < _hi[b]

	func _swap(a: int, b: int) -> void:
		var f = _hf[a]
		var g = _hg[a]
		var i = _hi[a]
		_hf[a] = _hf[b]
		_hg[a] = _hg[b]
		_hi[a] = _hi[b]
		_hf[b] = f
		_hg[b] = g
		_hi[b] = i

	func _push(f: float, g: float, index: int) -> void:
		_hf.append(f)
		_hg.append(g)
		_hi.append(index)
		var k = _hf.size() - 1
		while k > 0:
			var parent = (k - 1) / 2
			if _less(k, parent):
				_swap(k, parent)
				k = parent
			else:
				break

	## Takes the smallest (f, g, index) off the heap.
	func _pop() -> Array:
		var top = [_hf[0], _hg[0], _hi[0]]
		var last = _hf.size() - 1
		_swap(0, last)
		_hf.resize(last)
		_hg.resize(last)
		_hi.resize(last)
		var k = 0
		var n = last
		while true:
			var l = 2 * k + 1
			var r = l + 1
			var m = k
			if l < n and _less(l, m):
				m = l
			if r < n and _less(r, m):
				m = r
			if m == k:
				break
			_swap(k, m)
			k = m
		return top

	func _h(x: float, y: float, goal: Dictionary) -> float:
		var dx = x - float(goal["x"])
		var dy = y - float(goal["y"])
		return maxf(0.0, sqrt(dx * dx + dy * dy) - float(goal["size"]) - float(goal["stand_off"])) / GRID

	## [waypoints, whether the goal is met at their end]; [] waypoints when it cannot move.
	##
	## A* over the grid in eight directions (no corner cutting), with closed doors dearer
	## and a heuristic that stops at the goal's stand-off. It gives up after MAX_EXPANSIONS
	## cells and goes as near as it got; the cells are then shortened to straight runs
	## (``_shorten``).
	func plan(sx: float, sy: float, goal: Dictionary, closed: Dictionary, extra: Dictionary) -> Array:
		var first = _free_near(cell(sx, sy), extra)
		if first < 0:
			return [[], false]
		var size = nx * ny
		var g_cost = PackedFloat64Array()
		g_cost.resize(size)
		g_cost.fill(1e18)
		var came = PackedInt32Array()
		came.resize(size)
		came.fill(-1)
		var done = PackedByteArray()
		done.resize(size)
		done.fill(0)
		_hf = PackedFloat64Array()
		_hg = PackedFloat64Array()
		_hi = PackedInt32Array()
		g_cost[first] = 0.0
		_push(_h(cx(first), cy(first), goal), 0.0, first)
		var best = first
		var best_d = goal_distance(goal, cx(first), cy(first))
		var reached = -1
		var expansions = 0
		var stand_off = float(goal["stand_off"])
		var diagonal = sqrt(2.0)
		var steps = [[1, 0, 1.0], [-1, 0, 1.0], [0, 1, 1.0], [0, -1, 1.0],
			[1, 1, diagonal], [1, -1, diagonal], [-1, 1, diagonal], [-1, -1, diagonal]]
		while _hf.size() > 0:
			var top = _pop()
			var g: float = top[1]
			var index: int = top[2]
			if done[index] != 0:
				continue
			done[index] = 1
			var x = cx(index)
			var y = cy(index)
			var d = goal_distance(goal, x, y)
			if d <= stand_off:
				reached = index
				break
			if d < best_d:
				best = index
				best_d = d
			expansions += 1
			if expansions > MAX_EXPANSIONS:
				break
			var j = index / nx
			var i = index % nx
			for s in steps:
				var ni = i + int(s[0])
				var nj = j + int(s[1])
				if ni < 0 or nj < 0 or ni >= nx or nj >= ny:
					continue
				var n = nj * nx + ni
				if solid[n] != 0 or extra.has(n) or done[n] != 0:
					continue
				if int(s[0]) != 0 and int(s[1]) != 0:
					var o1 = j * nx + ni
					var o2 = nj * nx + i
					if solid[o1] != 0 or solid[o2] != 0 or extra.has(o1) or extra.has(o2):
						continue
				var cost = g + float(s[2]) + (CLOSED_DOOR_COST if door[n] >= 0 and closed.has(door[n]) else 0.0)
				if cost < g_cost[n]:
					g_cost[n] = cost
					came[n] = index
					_push(cost + _h(cx(n), cy(n), goal), cost, n)
		var end = reached if reached >= 0 else best
		var cells = [end]
		while came[cells[-1]] >= 0:
			cells.append(came[cells[-1]])
		cells.reverse()
		var points = []
		for c in cells:
			points.append([cx(c), cy(c)])
		return [_shorten(sx, sy, points, extra), reached >= 0]

	func _clear(ax: float, ay: float, bx: float, by: float, extra: Dictionary) -> bool:
		var length = sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay))
		var steps = maxi(1, int(length / (GRID * 0.5)))
		for k in range(1, steps + 1):
			var t = float(k) / steps
			if blocked(cell(ax + (bx - ax) * t, ay + (by - ay) * t), extra):
				return false
		return true

	## The path as few straight runs as the grid allows: from each point, on to the farthest
	## later point it can see clear (checked every half cell), starting from where the body
	## is.
	func _shorten(sx: float, sy: float, points: Array, extra: Dictionary) -> Array:
		var out = []
		if points.is_empty():
			return out
		var hx = sx
		var hy = sy
		var k = 0
		while k < points.size():
			var far = k
			for m in range(points.size() - 1, k - 1, -1):
				if _clear(hx, hy, points[m][0], points[m][1], extra):
					far = m
					break
			out.append(points[far])
			hx = points[far][0]
			hy = points[far][1]
			k = far + 1
		if not out.is_empty() and sqrt((out[0][0] - sx) * (out[0][0] - sx) + (out[0][1] - sy) * (out[0][1] - sy)) < 1e-9:
			out.pop_front()
		return out
