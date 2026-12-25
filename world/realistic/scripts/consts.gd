# Constants and small helpers shared by every script (used via preload, never class_name,
# so the project runs from a fresh checkout without an editor import step).
#
# Coordinates: the *plan* (what the contract, house.json and the Python side use) has x east,
# y north, z up, metres; heading 0 = east, positive counter-clockwise. Godot has Y up and -Z
# forward, so plan (x, y, z) is Godot (x, z, -y).
extends RefCounted

const PROTOCOL := 1
const API_VERSION := 3                  # 3: skills (scripts/skills.gd) and a robot's senses
                                        # (scripts/sensors.gd); additive
const TICK_SECONDS := 0.2
const DEFAULT_PORT := 8800              # the reference world server's port
const VERBS := ["none", "grab", "drop", "put", "open", "close", "eat", "drink", "sit", "lie",
	"stand", "sleep", "wake", "point", "wave", "touch",
	# API 2: activities (scripts/activities.gd)
	"watch", "read", "play", "listen", "cook",
	# API 3: skills (scripts/skills.gd, docs/body.md)
	"go_to", "stop"]

# The senses (same meanings and values as the reference world).
const FIELD_OF_VIEW := deg_to_rad(90.0)
const PERSON_FIELD_OF_VIEW := deg_to_rad(180.0)
const PERSON_VERTICAL_VIEW := deg_to_rad(140.0)
const MAX_SIGHT := 25.0
const MIN_LIGHT := 0.05
const LIGHT_REACH := 5.0           # a lamp's or the fire's light is gone this far away (m)
const DARK_ROOM := 0.25            # a room whose daylight is below this is dark: people light its lamp
const SWITCH_HEIGHT := 1.1         # a room's lamp's switch on the wall
const LAMP_OFF_TICKS := 15         # a room left empty has its lamp off this long after (world/people.py)
const MARK_SIGHT := 3.0
const LABEL_SIGHT := 2.5
const TITLE_SIGHT := 1.5
const WORDS_LOUDNESS := 0.12
const SOUND_LOUDNESS := 0.03
const WAKE_LOUDNESS := 0.5
const ATTENUATION := {"wall": 0.25, "window": 0.4, "door": 0.5, "fence": 0.9}

# The body.
const BODY_RADIUS := 0.25
const WALK_SPEED := 1.4
const BACK_SPEED := 0.7
const STRAFE_SPEED := 0.8
const TURN_RATE := 2.0
const GAZE_YAW_LIMIT := 1.4
const GAZE_PITCH_LIMIT := 1.2
const REACH := 1.1
const REACH_ANGLE := deg_to_rad(100.0)
const GESTURE_TICKS := 5
const FALL_SPEED := 1.2
const FALL_CHANCE := 0.25
const FRONT_PLACES := ["forehead", "cheek", "nose", "chin", "chest"]
const FACE_PLACES := ["forehead", "cheek", "nose", "chin"]

# What waits for an observation. A body that does not observe keeps only the newest this many
# lines heard, events and sounds (and pieces of a visitor's voice): a being whose connection
# dropped keeps its body in the house, and would otherwise keep them for as long as it is
# away (docs/soak.md, G). 600 is two minutes of world time with something heard every tick;
# a client observes at least every few seconds, so it loses nothing. world/world.py's too.
const UNOBSERVED_KEEP := 600

# Physics layers (bits). Sight rays use WORLD only, hearing rays PARTITIONS only.
const L_WORLD := 1          # walls, floors, furniture, closed doors, fences
const L_BODIES := 2         # humanoids
const L_THINGS := 4         # movable things
const L_GLASS := 8          # window panes: stop bodies, not sight
const L_PARTITIONS := 16    # walls, doors, windows, fences: what sound passes through

# Visual layers (1-based numbers; bit = 1 << (n - 1)).
const V_WORLD := 1
const V_MIRROR_WALL := 2           # hidden from reflection cameras
const V_HEAD_BASE := 4             # 4..11: the head of viewer slot 0..7
const V_MIRROR_BASE := 12          # 12..19: the mirror surface seen by viewer slot 0..7
const MAX_VIEW_SLOTS := 8


static func p2g(x: float, y: float, z: float = 0.0) -> Vector3:
	return Vector3(x, z, -y)


static func g2p(v: Vector3) -> Vector3:
	return Vector3(v.x, -v.z, v.y)


static func heading_to_yaw(heading: float) -> float:
	# Godot rotation.y that makes -Z point along the plan heading.
	return heading - PI / 2.0


static func wrap(angle: float) -> float:
	return fposmod(angle + PI, TAU) - PI


static func r4(value: float) -> float:
	return snappedf(value, 0.0001)


static func smooth(edge0: float, edge1: float, x: float) -> float:
	var t = clampf((x - edge0) / (edge1 - edge0), 0.0, 1.0)
	return t * t * (3.0 - 2.0 * t)


static func bit(layer: int) -> int:
	return 1 << (layer - 1)


static func color_of(value) -> Color:
	if value is Color:
		return value
	if value is Array and value.size() >= 3:
		return Color(float(value[0]), float(value[1]), float(value[2]))
	return Color(0.5, 0.5, 0.5)


static func v2(value) -> Vector2:
	return Vector2(float(value[0]), float(value[1]))


static func words(text: String) -> PackedStringArray:
	var cleaned = text.to_lower()
	for ch in [",", ".", "!", "?", ";", ":", "\"", "(", ")"]:
		cleaned = cleaned.replace(ch, " ")
	cleaned = cleaned.replace("'s ", " ")
	var out = PackedStringArray()
	for w in cleaned.split(" ", false):
		out.append(w)
	return out


static func point_segment_distance(p: Vector2, a: Vector2, b: Vector2) -> float:
	var ab = b - a
	var l2 = ab.length_squared()
	if l2 <= 1e-12:
		return p.distance_to(a)
	var t = clampf((p - a).dot(ab) / l2, 0.0, 1.0)
	return p.distance_to(a + ab * t)


static func point_rect_distance(p: Vector2, x0: float, y0: float, x1: float, y1: float) -> float:
	var dx = maxf(maxf(x0 - p.x, 0.0), p.x - x1)
	var dy = maxf(maxf(y0 - p.y, 0.0), p.y - y1)
	return sqrt(dx * dx + dy * dy)


static func clock_words(hours: float) -> String:
	var h = int(floor(hours)) % 24
	var m = int(round((hours - floor(hours)) * 60.0 / 15.0)) * 15
	if m == 60:
		m = 0
		h = (h + 1) % 24
	var names = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight",
		"nine", "ten", "eleven"]
	var hour_name: String = names[h % 12]
	var next_name: String = names[(h + 1) % 12]
	match m:
		0:
			return "%s o'clock" % hour_name
		15:
			return "quarter past %s" % hour_name
		30:
			return "half past %s" % hour_name
		_:
			return "quarter to %s" % next_name
