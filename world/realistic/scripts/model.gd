# Plain state of bodies and things (no engine nodes in the logic, only references to them).
extends RefCounted

const C = preload("res://scripts/consts.gd")


## A mark put on a body, as in the mirror test: what it is ("red spot") and where
## ("forehead"). Only a mirror or another's eyes show it to its wearer; a sham mark is felt
## but cannot be seen.
class Mark:
	var text = "red spot"
	var place = "forehead"
	var visible = true            # a sham mark is felt but cannot be seen

	func _init(t: String = "red spot", p: String = "forehead", v: bool = true) -> void:
		text = t
		place = p
		visible = v

	## How the mark is said: "red spot on the forehead".
	func describe() -> String:
		return "%s on the %s" % [text, place]

	## Whether the mark is on the front of the body, where someone facing it can see it.
	func front() -> bool:
		return place in ["forehead", "cheek", "nose", "chin", "chest"]


## A being's interoception: energy, rest, health, warmth and pain, each a level from 0 to 1,
## changing per hour of world time at the reference world's rates.
class Needs:
	var energy = 0.8
	var rest = 0.9
	var health = 1.0
	var warmth = 0.5
	var pain = 0.0

	## How fast the body can walk for what it needs, from 0.5 to 1 (world/body.py's pace): half
	## speed exhausted (rest below C.EXHAUSTED); hungry (energy below C.HUNGRY), slower the
	## hungrier, to half at C.STARVED.
	func pace() -> float:
		var scale := 0.5 if rest < C.EXHAUSTED else 1.0
		if energy < C.HUNGRY:
			scale = minf(scale, 0.5 + 0.5 * maxf(energy - C.STARVED, 0.0) / (C.HUNGRY - C.STARVED))
		return scale

	## The speed at or above which a bump may knock the body over and how often it does
	## (world/body.py's stumbling): as given, or tired (rest below C.TIRED) at
	## C.TIRED_FALL_SPEED of that speed and C.TIRED_FALL_CHANCE times as often.
	func stumbling(fall_speed: float, fall_chance: float) -> Array:
		if rest >= C.TIRED:
			return [fall_speed, fall_chance]
		return [fall_speed * C.TIRED_FALL_SPEED, minf(1.0, fall_chance * C.TIRED_FALL_CHANCE)]

	## Moves the needs on by ``seconds`` of world time (the world calls it once a tick for
	## every being). Energy falls, faster while walking (``speed`` against a 1.4 m/s walk) and
	## slower asleep. Rest drains over 16 waking hours and comes back asleep, fastest lying
	## in bed (a full night in 7 hours). Warmth eases toward the warmth of the surroundings
	## with a quarter-hour time constant (a bed adds some, walking a little); pain fades
	## with a 90-second one. Health falls while energy is gone, the body is too cold or too
	## hot, or pain is high, and recovers slowly, faster asleep, when all is well.
	func update(seconds: float, asleep: bool, posture: String, in_bed: bool, speed: float,
			surroundings: float) -> void:
		var hours = seconds / 3600.0
		var walk = clampf(speed / 1.4, 0.0, 1.5)
		if asleep:
			energy -= 0.025 * hours
			if posture == "lying":
				rest += ((1.0 / 7.0) if in_bed else 0.09) * hours
			else:
				rest += 0.07 * hours
		else:
			energy -= (0.055 + 0.05 * walk) * hours
			rest -= (1.0 / 16.0 + 0.03 * walk) * hours
		var target = surroundings + (0.12 if (in_bed and posture == "lying") else 0.0) + 0.05 * walk
		warmth += (target - warmth) * minf(seconds / 900.0, 1.0)
		pain *= exp(-seconds / 90.0)
		var damage = 0.0
		if energy <= 0.0:
			damage += 0.2
		if warmth < 0.2 or warmth > 0.85:
			damage += 0.1
		if pain > 0.6:
			damage += 0.05
		if damage > 0.0:
			health -= damage * hours
		elif energy > 0.3 and warmth > 0.3 and warmth < 0.75 and pain < 0.3:
			health += (0.1 if asleep else 0.05) * hours
		energy = clampf(energy, 0.0, 1.0)
		rest = clampf(rest, 0.0, 1.0)
		warmth = clampf(warmth, 0.0, 1.0)
		pain = clampf(pain, 0.0, 1.0)
		health = clampf(health, 0.0, 1.0)

	## Adds pain (a fall, a bump, a hand burned on the stove or the fire), never past 1.
	func hurt(amount: float) -> void:
		pain = clampf(pain + amount, 0.0, 1.0)


## A body in the world, whoever drives it: the being, a person of the household
## (``controller`` is their people.gd Person) or a visitor. Plain state that the world's tick
## reads and writes; the engine nodes (``body``, ``eyes``) are only referenced.
class Agent:
	var id = ""
	var name = ""
	var kind = "being"            # being | person | visitor
	var x = 0.0
	var y = 0.0
	var heading = 0.0
	var height = 1.7
	var color = Color(0.2, 0.45, 0.75)
	var radius = 0.25
	var gaze_yaw = 0.0
	var gaze_pitch = 0.0
	var posture = "standing"      # standing | sitting | lying | fallen
	var seat = null                # furniture id it sits or lies on
	var seat_z = 0.0
	var holding = null             # thing id
	var marks: Array = []          # of Mark
	var present = true
	var asleep = false
	var needs = null               # Needs for beings
	var speed = 0.0
	var gesture = ""
	var gesture_target = null
	var gesture_until = -1
	var speaking_until = -1
	var action: Dictionary = {}
	var heard: Array = []
	var sounds: Dictionary = {}    # key -> sound dict (latest of each kind and source)
	var events: Array = []
	var dropped = 0                # heard, events, sounds dropped unobserved (C.UNOBSERVED_KEEP)
	var contacts: Array = []
	var felt: Array = []
	var known: Dictionary = {}     # agent ids whose names it knows
	var view_size = 0
	var bumping = null
	var last_refusal = -100
	var controller = null          # people.gd Person for people
	var body = null                # humanoid.gd node
	var eyes = null                # eyes.gd node for beings that see
	var slot = -1                 # view slot (head and mirror layers)
	var reach_point = null         # plan Vector3 a hand is reaching for (animation)
	var reach_until = -1
	var touch_place = ""          # where on its own body a hand is (animation)
	var lookalike_of = ""         # a person made to look like this agent
	var look: Dictionary = {}      # a being's look (scripts/being.gd), or a look-alike's copy; {} for anyone else
	var pose_speed = 0.0          # a visitor's walking speed, from its client's poses
	# API 3: a being's body (world/bodies/<name>.json, scripts/skills.gd) and its skills.
	# People and visitors keep the reference body's figures.
	var spec: Dictionary = {}
	var left = null                # what a second hand holds (the same id: held in both)
	var skill = null               # the skill under way (a Dictionary)
	var queued = null              # [verb, target, item] waiting for it
	var last_busy = -100
	var eye_height = -1.0          # standing; < 0: 0.1 m below the top of the head
	var walk_speed = 1.4
	var back_speed = 0.7
	var strafe_speed = 0.8
	var turn_rate = 2.0
	var reach = 1.1
	var reach_angle = deg_to_rad(100.0)
	var gaze_yaw_limit = 1.4
	var gaze_pitch_limit = 1.2
	var fall_speed = 1.2
	var fall_chance = 0.25
	var senses = null              # API 3: sensors.gd Senses (its sensors and their state)

	## The height its body rests at: the seat or bed it is on, 0 on the floor.
	func base_z() -> float:
		return seat_z

	## The height of its eyes above the floor, by posture. Standing: its body's eye height,
	## or 0.1 m below the top of its head. Sitting: 42% of its height above the seat. Lying:
	## 0.15 m above what it lies on. Fallen: 0.2 m.
	func eye_z() -> float:
		if posture == "standing":
			return height - 0.1 if eye_height < 0.0 else eye_height
		if posture == "sitting":
			return seat_z + 0.42 * height
		if posture == "lying":
			return seat_z + 0.15
		return 0.2

	## Where its eyes are (plan metres): above where it stands or sits; lying or fallen, at its
	## head, C.LYING_HEAD of its height along its heading from where it lies.
	func eye_point() -> Vector3:
		if posture == "lying" or posture == "fallen":
			var along: float = C.LYING_HEAD * height
			return Vector3(x + along * cos(heading), y + along * sin(heading), eye_z())
		return Vector3(x, y, eye_z())

	## Where its eyes look, across: its heading turned by its gaze; lying or fallen, from its head
	## back along its body toward its feet (as a room is seen from a pillow), turned by its gaze.
	func eye_yaw() -> float:
		var lying := posture == "lying" or posture == "fallen"
		return heading + (PI if lying else 0.0) + gaze_yaw

	## The points of its body that another's line of sight is checked against: its eyes, and
	## its torso (a little above halfway from its base to its eyes; just above the floor or
	## bed when lying or fallen).
	func points() -> Array:
		var eye = eye_z()
		if posture == "lying" or posture == "fallen":
			return [eye_point(), Vector3(x, y, seat_z + 0.12)]
		return [Vector3(x, y, eye), Vector3(x, y, seat_z + 0.55 * (eye - seat_z))]

	## Where a hand holds things: the main hand (0) in front, the second (1) to its left.
	##
	## The main hand is 0.45 m in front of its body and 0.35 m below its eyes (never lower
	## than 0.1 m); the second is 0.25 m to the left of that.
	func hand(side: int = 0) -> Vector3:
		var hx = x + 0.45 * cos(heading)
		var hy = y + 0.45 * sin(heading)
		if side != 0:
			hx -= 0.25 * sin(heading)
			hy += 0.25 * cos(heading)
		return Vector3(hx, hy, maxf(eye_z() - 0.35, 0.1))

	## Where it stands on the floor plan (x, y, in metres).
	func pos2() -> Vector2:
		return Vector2(x, y)


## A thing in the house that can be seen, held, carried or used: a cup, a book, a lamp, a
## box with a lid. Plain state: its RigidBody3D (in the world) or Node3D (in the visit
## client) is only referenced.
class Thing:
	var id = ""
	var kind = ""
	var size = 0.1
	var color = Color(0.5, 0.5, 0.5)
	var on = "floor"               # furniture id, "floor", or a container's id
	var held_by = null             # agent id
	var movable = true
	var food = 0.0
	var container = false
	var lid = false
	var open = true
	var label = ""
	var light = 0.0
	var lit = false
	var title = ""
	var home = ""
	var full = false
	var ingredient = 0.0           # energy once cooked (API 2: the stove)
	var mass = -1.0                # kg; < 0: what world/bodies/objects.json says of its kind (API 3)
	var model = ""
	var node = null                # RigidBody3D (server) or Node3D (visit client)
	var x = 0.0                   # last known plan position (kept current by the world)
	var y = 0.0
	var z = 0.0

	## A thing made from its description in the place's data (or a replay's or visit's copy
	## of it), with the defaults for whatever the description leaves out.
	static func from_spec(spec: Dictionary):
		var t = new()
		t.id = spec["id"]
		t.kind = spec["kind"]
		t.size = float(spec.get("size", 0.1))
		var c = spec.get("color", [0.5, 0.5, 0.5])
		t.color = Color(float(c[0]), float(c[1]), float(c[2]))
		t.on = spec.get("on", "floor")
		t.movable = bool(spec.get("movable", true))
		t.food = float(spec.get("food", 0.0))
		t.container = bool(spec.get("container", false))
		t.lid = bool(spec.get("lid", false))
		t.open = bool(spec.get("open", true))
		t.label = spec.get("label", "")
		t.light = float(spec.get("light", 0.0))
		t.lit = bool(spec.get("lit", false))
		t.title = spec.get("title", "")
		t.home = spec.get("home", "")
		t.ingredient = float(spec.get("ingredient", 0.0))
		t.model = spec.get("model", "")
		var at = spec.get("at", [0.0, 0.0])
		t.x = float(at[0])
		t.y = float(at[1])
		return t
