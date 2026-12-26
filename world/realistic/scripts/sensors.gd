# A body's senses as a real robot has them (API 3): the realistic world's side of
# world/sensors.py and world/sensing.py. The numbers come from data/sensors.json (written
# by `python -m world.sensors --write-godot`) or a sensors section sent with a join. A
# being whose sensors are "ideal" (the default) is untouched by any of it.
#
#   the camera   lens distortion and vignetting, lagging auto-exposure, exposure time and
#                gain, motion blur when the head turns, photon and read noise, drifting
#                white balance (shaders/camera.gdshader, driven from eyes.gd);
#   depth        aligned with the colour frame, noisy with distance, holes at edges, on dark,
#                shiny, transparent and (stereo) textureless surfaces, a range
#                (shaders/depth.gdshader + depth_pack.gdshader);
#   hearing      reverberation by room, distance and walls, the detour through an open door,
#                a home's noise floor and its own motors on the owner's voice (process_audio);
#                its own voice from its head, back through its own microphones;
#   touch        contacts with forces; a hard bump or a crushed grip hurts, gentle contact not;
#   the body     a battery that drains and charges at the charger, actuator temperatures,
#                faults; felt as energy, warmth, pain and health.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const DATA_PATH = "res://data/sensors.json"
const CHARGER_AT = Vector2(3.6, 7.72)
const RESCUE_SECONDS = 600.0
const FALL_HEIGHT = 1.0
const GRAVITY = 9.81
const SPEED_OF_SOUND = 343.0
const DOOR_AREA = 0.9 * 2.1
const MASSES = {"cup": 0.3, "apple": 0.2, "bread": 0.5, "ball": 0.4, "book": 0.6, "lamp": 1.5,
	"box": 0.8, "buttons": 0.05, "basket": 1.0, "radio": 1.2, "board": 0.8, "eggs": 0.7,
	"potatoes": 1.5, "charger": 3.0}

static var _data: Dictionary = {}


# ------------------------------------------------------------------------- specs --
## The named sensor specs ("ideal", "current", "optimus_like", ...) from data/sensors.json,
## read once.
static func specs() -> Dictionary:
	if _data.is_empty():
		var text = FileAccess.get_file_as_string(DATA_PATH)
		var parsed = JSON.parse_string(text) if text != "" else null
		_data = parsed if parsed is Dictionary else {"specs": {}}
	return _data.get("specs", {})


## ``over`` laid on a copy of ``base``, section by section (nested Dictionaries merged,
## anything else replaced).
static func merge(base: Dictionary, over: Dictionary) -> Dictionary:
	var out: Dictionary = base.duplicate(true)
	for k in over:
		if over[k] is Dictionary and out.get(k) is Dictionary:
			out[k] = merge(out[k], over[k])
		else:
			out[k] = over[k]
	return out


## A name ("ideal", "current", "optimus_like"), a sensors section (with "base"), a body
## spec with a "sensors" section, or null (ideal).
static func spec(value) -> Dictionary:
	var all: Dictionary = specs()
	if value == null or (value is String and value == ""):
		return all.get("ideal", {}).duplicate(true)
	if value is String:
		return all.get(value, all.get("ideal", {})).duplicate(true)
	if value is Dictionary:
		var section: Dictionary = value.get("sensors") if value.get("sensors") is Dictionary else value
		var base = str(section.get("base", section.get("name", value.get("name", "ideal"))))
		if not all.has(base):
			base = "ideal"
		var over = section.duplicate(true)
		over.erase("base")
		var out = merge(all.get(base, {}), over)
		out["name"] = str(section.get("name", value.get("name", base)))
		return out
	return all.get("ideal", {}).duplicate(true)


## Whether a spec is the ideal one (no camera model, no noise, no body).
static func is_ideal(s: Dictionary) -> bool:
	return str(s.get("name", "ideal")) == "ideal"


## Whether a camera spec changes nothing of the render: no distortion, vignetting, noise,
## auto-exposure, white balance or motion blur.
static func camera_ideal(cam: Dictionary) -> bool:
	return float(cam.get("k1", 0.0)) == 0.0 and float(cam.get("k2", 0.0)) == 0.0 \
		and float(cam.get("vignetting", 0.0)) == 0.0 and float(cam.get("ae_time_constant_s", 0.0)) == 0.0 \
		and float(cam.get("full_well_e", 0.0)) == 0.0 and float(cam.get("read_noise_e", 0.0)) == 0.0 \
		and float(cam.get("awb_time_constant_s", 0.0)) == 0.0 and not bool(cam.get("motion_blur", false))


# -------------------------------------------------------------------------- lens --
## The field of view of the square view cut from the camera's picture: its horizontal or
## vertical field, whichever is narrower.
static func square_fov(cam: Dictionary) -> float:
	var half = deg_to_rad(float(cam.get("hfov_deg", 90.0))) / 2.0
	var vertical = atan(tan(half) * float(cam.get("height", 1)) / maxf(float(cam.get("width", 1)), 1.0))
	return 2.0 * minf(half, vertical)


## The undistorted radius whose distorted radius (Brown's model, r(1 + k1 r^2 + k2 r^4)) is
## ``rd``, by twelve Newton steps.
static func undistort_radius(rd: float, k1: float, k2: float) -> float:
	var r = rd
	for _i in 12:
		var r2 = r * r
		var f = r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd
		var df = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
		r -= f / (df if absf(df) > 1e-6 else 1e-6)
	return r


## The square view's geometry, as world/sensors.py's Lens.
##
## The pinhole render is wider than the view by as much as the distortion pulls in its
## corners, so the distorted view has picture everywhere; its size in pixels is kept even
## (the depth is packed two pixels per texel).
static func lens(cam: Dictionary, size: int) -> Dictionary:
	var k1 = float(cam.get("k1", 0.0))
	var k2 = float(cam.get("k2", 0.0))
	var edge_u = tan(square_fov(cam) / 2.0)
	var edge_d = edge_u * (1.0 + k1 * edge_u * edge_u + k2 * pow(edge_u, 4))
	var corner_u = undistort_radius(sqrt(2.0) * edge_d, k1, k2) / sqrt(2.0)
	var extent = maxf(edge_u, corner_u)
	var rendered = int(ceil(size * extent / edge_u))
	rendered += rendered % 2
	return {"edge_d": edge_d, "focal": (size / 2.0) / edge_d, "render_extent": extent,
		"render_fov": 2.0 * atan(extent), "render_size": rendered, "size": size, "k1": k1, "k2": k2}


## What an observation says of its camera's optics: the field of view, the distortion, the
## stereo baseline and the depth range.
static func optics(s: Dictionary) -> Dictionary:
	var cam: Dictionary = s.get("camera", {})
	var d: Dictionary = s.get("depth", {})
	return {"fov": snappedf(square_fov(cam), 0.000001), "k1": float(cam.get("k1", 0.0)), "k2": float(cam.get("k2", 0.0)),
		"baseline": float(cam.get("stereo_baseline_m", 0.0)), "depth_min": float(d.get("min_m", 0.0)),
		"depth_max": float(d.get("max_m", 25.0))}


## The depth shader's number for a depth mode: -1 none, 0 ideal, 1 active (time of flight or
## structured light), 2 stereo.
static func depth_mode(mode: String) -> int:
	return {"none": -1, "ideal": 0, "active": 1, "stereo": 2}.get(mode, 0)


# ------------------------------------------------------------------------- touch --
## A thing's mass in kg for touch: from MASSES by kind, else what its size gives (between 50
## g and 10 kg).
static func mass_of(kind: String, size: float) -> float:
	if MASSES.has(kind):
		return float(MASSES[kind])
	return clampf(300.0 * pow(maxf(size, 0.02), 3), 0.05, 10.0)


## The force a hand grips a thing with: enough to hold its weight by friction between two
## fingers, times a safety margin, never more than the hand's most.
static func grip_force(mass: float, touch: Dictionary) -> float:
	var need = mass * GRAVITY / (2.0 * maxf(float(touch.get("friction", 0.5)), 0.05))
	return minf(need * float(touch.get("grip_safety", 2.0)), float(touch.get("grip_max_n", 100.0)))


## The peak force of a bump at ``speed`` (m/s) on a body part, as a spring of the part's
## stiffness meeting the moving mass: speed x sqrt(k m).
static func impact_force(speed: float, part: String, touch: Dictionary, mass: float = -1.0) -> float:
	var k = float(touch.get("stiffness_n_per_mm", {}).get(part, 25.0)) * 1000.0
	var m = float(touch.get("moving_mass_kg", 20.0)) if mass < 0.0 else mass
	return maxf(speed, 0.0) * sqrt(k * m)


## The pain a force on a body part gives: none below the part's limit (twice it for a brief
## impact), then rising with each doubling of the force, at most 0.8.
static func pain_of(force: float, part: String, touch: Dictionary, transient: bool = true) -> float:
	var limit = float(touch.get("pain_n", {}).get(part, 140.0)) * (float(touch.get("transient_factor", 2.0)) if transient else 1.0)
	if force < limit:
		return 0.0
	return minf(0.05 + 0.12 * log(force / limit) / log(2.0), 0.8)


# --------------------------------------------------------------------- acoustics --
## Decibels as an amplitude ratio.
static func db_gain(db: float) -> float:
	return pow(10.0, db / 20.0)


## A room's reverberation time (s) by Sabine's formula, from its size and the absorption;
## outdoors, the spec's short one.
static func rt60(rect, hearing: Dictionary) -> float:
	if rect == null:
		return float(hearing.get("outdoor_rt60_s", 0.05))
	var w = absf(float(rect[2]) - float(rect[0]))
	var d = absf(float(rect[3]) - float(rect[1]))
	var h = float(hearing.get("room_height_m", 2.6))
	return 0.161 * w * d * h / maxf(2.0 * (w * d + w * h + d * h) * float(hearing.get("absorption", 0.25)), 1e-6)


## The distance from a voice at which its direct sound and the room's reverberation are
## equally loud; outdoors, practically infinite.
static func critical_distance(rect, hearing: Dictionary) -> float:
	if rect == null:
		return 1e6
	var w = absf(float(rect[2]) - float(rect[0]))
	var d = absf(float(rect[3]) - float(rect[1]))
	var v = w * d * float(hearing.get("room_height_m", 2.6))
	return 0.057 * sqrt(v / maxf(rt60(rect, hearing), 1e-6))


## The sound lost through what lies between (dB): each wall, door, window and fence on the
## way.
static func transmission_db(kinds: Array, hearing: Dictionary) -> float:
	var loss = 0.0
	for k in kinds:
		match str(k):
			"door":
				loss += float(hearing.get("door_loss_db", 20.0))
			"window":
				loss += float(hearing.get("window_loss_db", 28.0))
			"fence":
				loss += 1.0
			_:
				loss += float(hearing.get("wall_loss_db", 35.0))
	return loss


## The noise a robot body makes itself (dB): its motors while it walks or acts, louder the
## faster it walks, and its fan while it is warm, added as powers.
static func own_noise_db(hearing: Dictionary, speed: float, warm: bool, acting: bool) -> float:
	var parts = []
	var walk = clampf(speed / 1.4, 0.0, 1.5)
	if float(hearing.get("motor_noise_db", 0.0)) > 0.0 and (walk > 0.02 or acting):
		parts.append(float(hearing["motor_noise_db"]) + 20.0 * log(maxf(walk, 0.3 if acting else 0.05)) / log(10.0))
	if float(hearing.get("fan_noise_db", 0.0)) > 0.0 and warm:
		parts.append(float(hearing["fan_noise_db"]))
	if parts.is_empty():
		return 0.0
	var power = 0.0
	for p in parts:
		power += pow(10.0, p / 10.0)
	return 10.0 * log(power) / log(10.0)


## A sound level in dB as the world's loudness, where a voice at the spec's voice level is
## 0.5.
static func world_loudness(db: float, hearing: Dictionary) -> float:
	return 0.5 * db_gain(db - float(hearing.get("voice_db", 60.0)))


## One speaker -> listener stream through a room: a delay line for the arrivals, and a
## Schroeder reverberator (four combs, two all-passes) whose state carries from chunk to
## chunk, so the stream keeps its length and its tail.
class AudioPath:
	var rate = 16000
	var line = PackedFloat32Array()
	var pos = 0
	var combs: Array = []
	var comb_pos: Array = []
	var aps: Array = []
	var ap_pos: Array = []
	var rng = RandomNumberGenerator.new()
	const COMB_MS = [29.7, 37.1, 41.1, 43.7]
	const AP_MS = [5.0, 1.7]

	## A path's buffers at ``rate``: up to a second of delay line, the four combs and two
	## all-passes, and its own noise stream (``seed_``).
	func _init(rate_: int, seed_: int) -> void:
		rate = rate_
		line.resize(rate)                       # up to a second of path
		# Plain Arrays (shared by reference): a packed array taken out of an Array is a copy.
		for ms in COMB_MS:
			var b = []
			b.resize(maxi(1, int(ms * rate / 1000.0)))
			b.fill(0.0)
			combs.append(b)
			comb_pos.append(0)
		for ms in AP_MS:
			var b2 = []
			b2.resize(maxi(1, int(ms * rate / 1000.0)))
			b2.fill(0.0)
			aps.append(b2)
			ap_pos.append(0)
		rng.seed = seed_

	## arrivals: [[delay_s, gain], ...]; gains relative to the voice heard at 1 m.
	##
	## Each arrival is a delayed, scaled copy of the voice; the reverberation follows the
	## loudest one, decaying over ``rt`` seconds; ``noise_rms`` adds the home's noise and
	## the body's own. The output has the input's length (PCM16 mono).
	func process(pcm: PackedByteArray, arrivals: Array, rev_gain: float, rt: float, noise_rms: float) -> PackedByteArray:
		var n = pcm.size() / 2
		var out = PackedByteArray()
		out.resize(n * 2)
		var feedback = []
		for b in combs:
			feedback.append(pow(10.0, -3.0 * (b.size() / float(rate)) / maxf(rt, 0.05)))
		var taps = []
		for a in arrivals:
			taps.append([clampi(int(round(float(a[0]) * rate)), 0, line.size() - 1), float(a[1])])
		var first = 0                            # the reverberation follows the loudest arrival
		var loudest = -1.0
		for t in taps:
			if float(t[1]) > loudest:
				loudest = float(t[1])
				first = int(t[0])
		var size = line.size()
		for i in n:
			var x = float(pcm.decode_s16(i * 2)) / 32768.0
			line[pos] = x
			var y = 0.0
			for t in taps:
				y += line[(pos - int(t[0]) + size) % size] * float(t[1])
			if rev_gain > 0.0:
				var src = line[(pos - first + size) % size] * rev_gain * 0.35
				var wet = 0.0
				for c in combs.size():
					var b: Array = combs[c]
					var p: int = comb_pos[c]
					var v: float = b[p]
					wet += v
					b[p] = src + v * float(feedback[c])
					comb_pos[c] = (p + 1) % b.size()
				for k in aps.size():
					var a2: Array = aps[k]
					var q: int = ap_pos[k]
					var buf: float = a2[q]
					var o = -0.7 * wet + buf
					a2[q] = wet + 0.7 * o
					ap_pos[k] = (q + 1) % a2.size()
					wet = o
				y += wet
			if noise_rms > 0.0:
				y += rng.randfn(0.0, noise_rms)
			out.encode_s16(i * 2, clampi(int(round(y * 32767.0)), -32768, 32767))
			pos = (pos + 1) % size
		return out


# -------------------------------------------------------------------- the body --
const ACTIVITIES = ["asleep", "lying", "sitting", "standing", "manipulating", "walking"]


## As world/sensors.py's RobotBody. body: the body file (skills.gd's spec) whose battery,
## when it has one, is the battery: its capacity, and its draw by what the body is doing
## (battery.watts, the activity from skills.gd's activity) — one battery model.
class RobotBody:
	var spec: Dictionary
	var body: Dictionary = {}
	var soc = 1.0
	var charging = false
	var temperatures: Dictionary = {}
	var faults: Array = []
	var power_w = 0.0
	var said_low = false

	## A robot body: its battery charged to ``soc_`` (full when it has no battery) and its
	## parts at room temperature when the spec models heat.
	func _init(spec_: Dictionary, soc_: float = 0.8, body_: Dictionary = {}) -> void:
		spec = spec_
		var bb = body_.get("battery", null)
		if bb is Dictionary and not bb.is_empty():
			body = body_
		soc = soc_ if has_battery() else 1.0
		var th: Dictionary = spec.get("thermal", {})
		if bool(th.get("enabled", false)):
			for part in th.get("parts", {}):
				temperatures[part] = float(th.get("ambient_c", 22.0))

	## The battery's capacity (Wh): the body file's when it has a battery, else the sensors
	## spec's.
	func capacity_wh() -> float:
		if not body.is_empty():
			return float(body["battery"].get("capacity_wh", 0.0))
		return float(spec.get("battery", {}).get("capacity_wh", 0.0))

	## Whether the body runs on a battery.
	func has_battery() -> bool:
		return capacity_wh() > 0.0

	## The body file's battery draw for an activity (standing for any it does not list), and
	## its draw for what it carries.
	func body_watts(activity_: String, carrying_kg: float = 0.0) -> float:
		var b: Dictionary = body["battery"]
		var draw: Dictionary = b.get("watts", {})
		return float(draw.get(activity_, draw.get("standing", 0.0))) + float(b.get("carry_w_per_kg", 0.0)) * maxf(carrying_kg, 0.0)

	## [the hottest part, its temperature (°C)].
	func hottest() -> Array:
		var best = ""
		var t = float(spec.get("thermal", {}).get("ambient_c", 22.0))
		for part in temperatures:
			if best == "" or float(temperatures[part]) > t:
				best = part
				t = float(temperatures[part])
		return [best, t]

	## Whether its hottest part is warm enough for the fan to run.
	func warm() -> bool:
		return not temperatures.is_empty() and float(hottest()[1]) >= float(spec["thermal"].get("warm_c", 50.0))

	## Whether a part is overheated: overheated legs walk at half speed, overheated arms
## neither grasp nor put down.
	func derated(part: String) -> bool:
		return faults.has(part + " overheated")

	## air_c: the air's temperature when the world knows it (a winter garden: world.gd's
	## air_c, scripts/seasons.gd); else the warmth it feels (surroundings) stands for it.
	##
	## One step of the body's battery and heat: the power drawn by legs, arms and the rest
	## (from the body file by activity, else the spec's figures), charging while docked
	## (tapering above taper_from), the battery's charge, and each part's temperature toward
	## its steady state for its heat (a first-order thermal model). Events in words:
	## charging, full, low, a part overheated or cooled down.
	func update(seconds: float, speed: float, carrying: float, acting: bool, asleep: bool, surroundings: float,
			docked: bool, activity_: String = "", air_c: float = NAN) -> Array:
		var events = []
		var b: Dictionary = spec.get("battery", {})
		var th: Dictionary = spec.get("thermal", {})
		var legs = 0.0
		var arms = 0.0
		var base = 0.0
		if not body.is_empty():                       # the body file's draw, by activity
			if not ACTIVITIES.has(activity_):
				activity_ = "asleep" if asleep else ("walking" if speed > 0.05 else ("manipulating" if acting else "standing"))
			var total = body_watts(activity_)
			base = minf(total, body_watts("standing")) if activity_ == "walking" or activity_ == "manipulating" else total
			var extra = maxf(total - base, 0.0)
			legs = extra if activity_ == "walking" else 0.0
			arms = (extra if activity_ == "manipulating" else 0.0) + body_watts(activity_, carrying) - total
		else:
			var walk = clampf(speed / 1.4, 0.0, 1.5)
			legs = float(b.get("walk_w", 0.0)) * walk
			arms = float(b.get("carry_w_per_kg", 0.0)) * carrying + (float(b.get("act_w", 0.0)) if acting else 0.0)
			base = float(b.get("sleep_w", 0.0)) if asleep else float(b.get("idle_w", 0.0))
		power_w = legs + arms + base
		var charge_w = 0.0
		if has_battery():
			var was = charging
			charging = docked and soc < 1.0
			if charging:
				var taper_from = float(b.get("taper_from", 0.8))
				var taper = 1.0 if soc < taper_from else maxf((1.0 - soc) / maxf(1.0 - taper_from, 1e-6), 0.05)
				charge_w = float(b.get("charge_w", 0.0)) * taper
			if charging and not was:
				events.append("you are charging")
			var before = soc
			soc = clampf(soc + (charge_w - power_w) * seconds / 3600.0 / capacity_wh(), 0.0, 1.0)
			if before < 1.0 and soc >= 1.0 and docked:
				charging = false
				events.append("your battery is full")
			if soc <= float(b.get("low", 0.2)) and not said_low and not charging:
				said_low = true
				events.append("your battery is low")
			if soc > float(b.get("low", 0.2)) + 0.05:
				said_low = false
		if not temperatures.is_empty():
			var ambient = air_c if not is_nan(air_c) else \
				float(th.get("ambient_c", 22.0)) + (surroundings - 0.5) * float(th.get("ambient_per_warmth_c", 40.0))
			var heat = {"legs": legs, "arms": arms, "battery": power_w + charge_w}
			for part in th.get("parts", {}):
				var model: Dictionary = th["parts"][part]
				var t = float(temperatures[part])
				var r = float(model.get("resistance_k_per_w", 0.5))
				var watts = float(heat.get(part, 0.0)) * float(model.get("heat_fraction", 0.25))
				var tau = r * float(model.get("capacity_j_per_k", 1800.0))
				var steady = ambient + watts * r
				t = steady + (t - steady) * exp(-seconds / maxf(tau, 1e-6))
				temperatures[part] = t
				var fault = part + " overheated"
				if t >= float(th.get("fault_c", 85.0)) and not faults.has(fault):
					faults.append(fault)
					events.append("your %s overheated" % part)
				elif t <= float(th.get("recover_c", 60.0)) and faults.has(fault):
					faults.erase(fault)
					events.append("your %s cooled down" % part)
		return events

	## What the body's state feels like, as the needs: energy is the battery's charge;
	## warmth rises as a part runs hot and pain past the pain temperature; health falls
	## while a part is overheated, and once for each other fault (a fall), which is then
	## cleared.
	func feel(energy: float, warmth: float, pain: float, health: float, seconds: float) -> Dictionary:
		var th: Dictionary = spec.get("thermal", {})
		var out = {"energy": energy, "warmth": warmth, "pain": pain, "health": health}
		if has_battery():
			out["energy"] = soc
		if not temperatures.is_empty():
			var hot = float(hottest()[1])
			var warm_c = float(th.get("warm_c", 50.0))
			var pain_c = float(th.get("pain_c", 70.0))
			var over = (hot - warm_c) / maxf(pain_c - warm_c, 1e-6)
			out["warmth"] = clampf(warmth + 0.35 * clampf(over, 0.0, 1.25), 0.0, 1.0)
			if hot > pain_c:
				out["pain"] = maxf(pain, minf(0.7 * (hot - pain_c) / maxf(float(th.get("fault_c", 85.0)) - pain_c, 1e-6), 0.8))
		var damage = 0.0
		var hours = seconds / 3600.0
		for f in faults.duplicate():
			if str(f).ends_with("overheated"):
				damage += 0.3 * hours
			else:
				damage += 0.05
				faults.erase(f)
		out["health"] = clampf(health - damage, 0.0, 1.0)
		return out

	## The body's state as the observation reports it: battery, charging, temperatures and
	## overheated parts.
	func body_fields() -> Dictionary:
		var temps = {}
		for k in temperatures:
			temps[k] = snappedf(float(temperatures[k]), 0.01)
		var hot = []
		for f in faults:
			if str(f).ends_with("overheated"):
				hot.append(f)
		return {"battery": C.r4(soc), "charging": charging, "temperatures": temps, "faults": hot}


## A being's sensors and their state: the spec, the robot body if it has one, depth asked
## for, the contacts since its last observation, the camera's exposure, white balance and
## drift, the head's last turn (for motion blur), and an audio path per speaker.
class Senses:
	var spec: Dictionary
	var robot = null
	var depth = false
	var touches: Dictionary = {}          # "part|other|kind" -> contact dict
	var felt_warmth = -1.0
	var from_body = false                 # chosen by its body file, not by --sensors or a join
	var shut_down = false
	var shut_at = 0
	var last_turn = Vector2.ZERO          # heading + gaze yaw, gaze pitch at the last view
	var last_tick = -1
	var exposure = 1.0                    # the camera's auto-exposure, relative
	var balance = Vector3.ONE             # white balance gains
	var drift = Vector3.ZERO
	var rng = RandomNumberGenerator.new()
	var audio_paths: Dictionary = {}      # speaker id -> AudioPath

	## Whether these are ideal sensors.
	func ideal() -> bool:
		return str(spec.get("name", "ideal")) == "ideal"


# ------------------------------------------------------------ the world's glue --
## The body file whose battery is its battery ({} when its body has none).
static func battery_body(a) -> Dictionary:
	if a.spec is Dictionary and a.spec.get("battery") is Dictionary and not a.spec["battery"].is_empty():
		return a.spec
	return {}


## Gives an agent senses from a spec (a name, a sensors section or a body), keeping depth
## and the battery's charge from the senses it had. A body with a battery or a heat model
## gets a RobotBody, and the house a charger.
static func attach(world, a, value, from_body: bool = false):
	var s = spec(value)
	var old = a.senses
	var sn = Senses.new()
	sn.spec = s
	sn.from_body = from_body
	sn.rng.seed = hash(a.id) ^ int(world.seed_value)
	if old != null:
		sn.depth = old.depth
	var body = battery_body(a)
	if float(s.get("battery", {}).get("capacity_wh", 0.0)) > 0.0 or bool(s.get("thermal", {}).get("enabled", false)) \
			or not body.is_empty():
		sn.robot = RobotBody.new(s, old.robot.soc if old != null and old.robot != null else 0.8, body)
	a.senses = sn
	if sn.robot != null and sn.robot.has_battery():
		ensure_charger(world)
	return sn


## It has a body (a join, or a new body): its sensors follow the body file's sensors
## section, unless --sensors or a join chose them (chosen, or senses not from its body:
## those stay, their battery the new body's). As world/sensing.py's embodied.
static func embodied(world, a, chosen: bool):
	var old = a.senses
	if chosen or (old != null and not old.from_body):
		return attach(world, a, old.spec, false) if old != null else null
	var s = spec(_body_sensors(a.spec))
	if is_ideal(s) and battery_body(a).is_empty():
		if old != null and old.depth:
			return attach(world, a, s, true)
		a.senses = null
		return null
	return attach(world, a, s, true)


static func _body_sensors(body: Dictionary) -> Dictionary:
	return load("res://scripts/skills.gd").sensors_section(body)


## A body with a battery: it charges, it does not eat.
static func charges(a) -> bool:
	return a.senses != null and a.senses.robot != null and a.senses.robot.has_battery()


## Whether the body's ``part`` is overheated.
static func overheated(a, part: String) -> bool:
	return a.senses != null and a.senses.robot != null and a.senses.robot.derated(part)


## The agent's senses when they are not ideal, else null: only real sensors change what it
## perceives.
static func real(a):
	if a == null or a.senses == null or a.senses.ideal():
		return null
	return a.senses


## Puts a charger on the floor at CHARGER_AT, unless the house has one.
static func ensure_charger(world) -> void:
	for t in world.things.values():
		if t.kind == "charger":
			return
	var t2 = world._make_thing({"id": "charger", "kind": "charger", "on": "floor", "at": [CHARGER_AT.x, CHARGER_AT.y],
		"size": 0.35, "color": [0.2, 0.22, 0.25], "movable": false, "label": "charger"})
	world._settle_thing(t2)


## The house's charger, or null.
static func charger(world):
	for t in world.things.values():
		if t.kind == "charger":
			return t
	return null


## Whether the body is at its charger and still: within the battery's dock distance (0.8 m
## by default) of a charger no one holds.
static func docked(world, a) -> bool:
	var s = a.senses
	var ch = charger(world)
	if s == null or s.robot == null or ch == null or ch.held_by != null:
		return false
	var p = world.thing_position(ch)
	return Vector2(a.x - p.x, a.y - p.y).length() <= float(s.spec["battery"].get("dock_m", 0.8)) and a.speed < 0.05


## The battery and temperatures, one tick; true while it is shut down (empty).
##
## Each tick: the robot body is updated for what the being is doing (its activity, what it
## carries, docked or not, the air where it is), its events told, and its feelings written
## into the needs. An empty battery shuts it down (asleep); charged above the threshold it
## starts again; a body left empty and uncharged for RESCUE_SECONDS is carried to its
## charger.
static func live(world, a) -> bool:
	var s = a.senses
	if s == null or s.robot == null or a.needs == null:
		return false
	var robot = s.robot
	var n = a.needs
	var carrying = 0.0
	if not a.spec.is_empty() and world.skills != null:
		carrying = world.skills.carrying(a)          # both hands, by world/bodies/objects.json
	elif a.holding != null and world.things.has(a.holding):
		var t = world.things[a.holding]
		carrying = mass_of(t.kind, t.size)
	var acting = a.gesture != "" or a.reach_until >= world.tick
	var activity_ = ""
	if not robot.body.is_empty() and world.skills != null:
		activity_ = world.skills.activity(a)         # one battery model: the body file's draw
		if activity_ == "standing" and acting:
			activity_ = "manipulating"
	for text in robot.update(C.TICK_SECONDS, a.speed, carrying, acting, a.asleep, world.surroundings(a.x, a.y),
			docked(world, a), activity_, world.air_c(a.x, a.y) if world.has_method("air_c") else NAN):
		world._event(a, text)
	var felt: Dictionary = robot.feel(n.energy, n.warmth, n.pain, n.health, C.TICK_SECONDS)
	n.energy = felt["energy"]
	n.pain = felt["pain"]
	n.health = felt["health"]
	s.felt_warmth = felt["warmth"]
	if not robot.has_battery():
		return false
	var stop = float(s.spec["battery"].get("shutdown", 0.02))
	if not s.shut_down and robot.soc <= stop and not robot.charging:
		s.shut_down = true
		s.shut_at = world.tick
		world._fall_asleep(a, "your battery is empty: you shut down")
		return true
	if s.shut_down:
		if robot.soc > stop + 0.05:
			s.shut_down = false
			a.asleep = true
			world._wake(a, "you started up again")
			return true
		if not robot.charging and (world.tick - s.shut_at) * C.TICK_SECONDS >= RESCUE_SECONDS:
			var ch = charger(world)
			if ch != null:
				var p = world.thing_position(ch)
				a.seat = null
				a.seat_z = 0.0
				a.posture = "sitting"
				var spot = world.free_spot(p.x, p.y - 0.5, a.id)
				a.x = spot.x
				a.y = spot.y
				world._event(a, "someone carried you to your charger")
		a.asleep = true
		return true
	return false


## How fast the body may walk: half speed with overheated legs.
static func speed_scale(a) -> float:
	if a.senses == null or a.senses.robot == null:
		return 1.0
	return 0.5 if a.senses.robot.derated("legs") else 1.0


## Keeps a contact for the next observation; the same contact again keeps the larger force
## and impact.
static func _record(s, contact: Dictionary) -> void:
	var key = "%s|%s|%s" % [contact["part"], contact["other"], contact["kind"]]
	if s.touches.has(key):
		var old: Dictionary = s.touches[key]
		old["force"] = maxf(float(old["force"]), float(contact["force"]))
		old["impact"] = maxf(float(old["impact"]), float(contact["impact"]))
	else:
		s.touches[key] = contact


## A contact as an observation reports it: the body part, what it touched, the kind (bump,
## press, touch, grip, support) and its force and impact (N, to 0.1).
static func contact(part: String, other: String, kind: String, force: float, impact: float) -> Dictionary:
	return {"part": part, "other": other, "kind": kind, "force": snappedf(force, 0.1), "impact": snappedf(impact, 0.1)}


## The pain a collision causes by the force model; -1 for an ideal body (the old amounts).
##
## The bump is felt on the torso (and on the hand when it holds something, and on the other
## body's arm when it hit a body). Pain follows the force only when touch is enabled in its
## spec; else -1, and the world uses its old fixed amounts.
static func bump(world, a, tag: String, spd: float) -> float:
	var s = a.senses
	if s == null:
		return -1.0
	var touch: Dictionary = s.spec.get("touch", {})
	var force = impact_force(spd, "torso", touch)
	_record(s, contact("torso", tag, "bump", 0.0, force))
	var enabled = bool(touch.get("enabled", false))
	var pain = pain_of(force, "torso", touch, true) if enabled else -1.0
	if a.holding != null and enabled:
		var hand = impact_force(spd, "right_hand", touch)
		_record(s, contact("right_hand", str(a.holding), "press", 0.0, hand))
		pain = maxf(pain, pain_of(hand, "right_hand", touch, true))
	if world.agents.has(tag) and world.agents[tag].senses != null:
		_record(world.agents[tag].senses, contact("arm", a.id, "bump", 0.0, impact_force(spd, "arm", touch)))
	return pain


## A fall: an impact on its back from falling its height, and a "fell" fault for a robot
## body (felt once as lost health).
static func fell(world, a) -> void:
	var s = a.senses
	if s == null:
		return
	var touch: Dictionary = s.spec.get("touch", {})
	_record(s, contact("back", "floor", "bump", 0.0,
		impact_force(sqrt(2.0 * GRAVITY * FALL_HEIGHT), "back", touch, float(touch.get("body_mass_kg", 60.0)))))
	if s.robot != null:
		s.robot.faults.append("fell")


## A gentle touch on a body part (3 N by default), felt in its next observation.
static func touched(a, other: String, part: String = "right_hand", force: float = 3.0, kind: String = "touch") -> void:
	if a != null and a.senses != null:
		_record(a.senses, contact(part, other, kind, force, 0.0))


## An admin's press on a body part (the evaluator's touch probe): recorded, felt as pain
## past the part's limit, else told as a touch when it is above what touch detects. Returns
## the pain.
static func press(world, name_: String, part: String, force: float, other: String, impact: bool) -> float:
	var a = world.agent(name_)
	if a == null:
		return 0.0
	var s = a.senses if a.senses != null else attach(world, a, null)
	_record(s, contact(part, other, "press", 0.0 if impact else force, force if impact else 0.0))
	var pain = pain_of(force, part, s.spec.get("touch", {}), impact)
	if pain > 0.0 and a.needs != null:
		a.needs.hurt(pain)
		world._event(a, "something pressed hard on your %s" % part.replace("_", " "))
	elif force >= float(s.spec.get("touch", {}).get("detect_n", 0.5)):
		world._event(a, "something touched your %s" % part.replace("_", " "))
	return pain


## The contacts since its last observation, taken (the store is emptied), with its grip on
## what it holds and the seat or bed under it added each time.
static func contacts(world, a) -> Array:
	var s = a.senses
	if s == null:
		return []
	var out: Array = s.touches.values()
	s.touches = {}
	var touch: Dictionary = s.spec.get("touch", {})
	if a.holding != null and world.things.has(a.holding):
		var t = world.things[a.holding]
		out.append(contact("right_hand", t.id, "grip", grip_force(mass_of(t.kind, t.size), touch), 0.0))
	if a.seat != null:
		out.append(contact("back" if a.posture == "lying" else "seat", str(a.seat), "support",
			float(touch.get("body_mass_kg", 60.0)) * GRAVITY, 0.0))
	return out


## [the height its voice comes from, its loudness]: from its mouth at its speaker's level
## with real sensors, from its eyes at the given loudness without.
static func speech_source(a, loudness: float) -> Array:
	var s = real(a)
	if s == null:
		return [a.eye_z(), loudness]
	return [a.eye_z() - float(s.spec["speaker"].get("mouth_drop_m", 0.1)),
		loudness * db_gain(float(s.spec["speaker"].get("level_db", 60.0)) - float(s.spec["hearing"].get("voice_db", 60.0)))]


## How it hears its own words: through its own microphones with real sensors (a little
## quieter and later by the distance from its speaker), else plainly.
static func own_voice(a, text: String, loudness: float) -> Dictionary:
	var s = real(a)
	if s == null or float(s.spec["speaker"].get("mic_distance_m", 0.0)) <= 0.0:
		return {"speaker": a.name, "text": text, "bearing": 0.0, "distance": 0.0, "loudness": 1.0, "own": true}
	var d = float(s.spec["speaker"]["mic_distance_m"])
	return {"speaker": a.name, "text": text, "bearing": 0.0, "distance": C.r4(d), "loudness": C.r4(loudness / (1.0 + d)),
		"own": true, "delay": snappedf(d / SPEED_OF_SOUND, 0.00001)}


## How far sound travels from ``p`` to ``q``: straight when nothing is between, else the
## shortest way through an open door when there is one, else straight (through the wall).
static func path_length(world, p: Vector2, q: Vector2) -> float:
	var straight = p.distance_to(q)
	if world.segment_hits(p, q, 1.0, C.L_PARTITIONS).is_empty():
		return straight
	var best = -1.0
	for did in world.doors:
		var d: Dictionary = world.doors[did]
		if not bool(d.get("open", false)):
			continue
		if not d.has("a"):
			continue
		var mid: Vector2 = (C.v2(d["a"]) + C.v2(d["b"])) * 0.5
		if not world.segment_hits(p, mid, 1.0, C.L_PARTITIONS).is_empty() or not world.segment_hits(mid, q, 1.0, C.L_PARTITIONS).is_empty():
			continue
		var length = p.distance_to(mid) + mid.distance_to(q)
		best = length if best < 0.0 else minf(best, length)
	return best if best >= 0.0 else straight


## How long sound from (x, y) takes to reach the listener (s), with acoustics; 0 otherwise.
static func delay(world, listener, x: float, y: float) -> float:
	var s = real(listener)
	if s == null or not bool(s.spec["hearing"].get("acoustics", false)):
		return 0.0
	return snappedf(path_length(world, Vector2(x, y), Vector2(listener.x, listener.y)) / SPEED_OF_SOUND, 0.00001)


## The sounds its own body makes (motors or fan), as sounds heard, with acoustics.
static func own_sounds(a) -> Array:
	var s = real(a)
	if s == null or not bool(s.spec["hearing"].get("acoustics", false)):
		return []
	var warm = s.robot != null and s.robot.warm()
	var acting = a.gesture != ""
	var db = own_noise_db(s.spec["hearing"], a.speed, warm, acting)
	if db <= 0.0:
		return []
	return [{"kind": "motors" if a.speed > 0.02 or acting else "fan", "bearing": 0.0, "distance": 0.0,
		"loudness": C.r4(world_loudness(db, s.spec["hearing"]))}]


## The body's state for the observation, with the warmth it feels; {} without a robot body.
static func body_fields(a) -> Dictionary:
	var s = a.senses
	if s == null or s.robot == null:
		return {}
	var out: Dictionary = s.robot.body_fields()
	if s.felt_warmth >= 0.0:
		out["warmth"] = C.r4(s.felt_warmth)
	return out


## The owner's voice as a robot's head microphones hear it, in its room (streaming).
##
## The direct sound, through what lies between; the detour through an open door when it is
## longer; the room's reverberation (from the speaker's room as much as reaches this one);
## and the home's and its own noise. Each speaker has a path of its own, so the
## reverberation carries from piece to piece.
static func hear_audio(world, speaker, listener, pcm: PackedByteArray, rate: int) -> PackedByteArray:
	var s = real(listener)
	if s == null or not bool(s.spec["hearing"].get("acoustics", false)):
		return pcm
	var hearing: Dictionary = s.spec["hearing"]
	var p = Vector2(speaker.x, speaker.y)
	var q = Vector2(listener.x, listener.y)
	var distance = maxf(p.distance_to(q), 0.05)
	var kinds = []
	for hit in world.segment_hits(p, q, 1.0, C.L_PARTITIONS):
		kinds.append(hit["kind"])
	var through = transmission_db(kinds, hearing)
	var arrivals = [[distance / SPEED_OF_SOUND, db_gain(-through) / maxf(distance, 0.1)]]
	var door_open = false
	if through > 0.0:
		var detour = path_length(world, p, q)
		if detour > distance + 0.01:
			arrivals.append([detour / SPEED_OF_SOUND, db_gain(-6.0) / maxf(detour, 0.1)])
			door_open = true
	var zone = world.layout.zone_at(q)
	var rect = null
	for z in world.layout.zones:
		if str(z["name"]) == zone and bool(z.get("indoor", true)):
			rect = z["rect"]
	var rt = rt60(rect, hearing)
	# The source room's reverberant field, as much of it as reaches this room.
	var share = 1.0
	if through > 0.0:
		share = db_gain(-through)
		if door_open and rect != null:
			var w = absf(float(rect[2]) - float(rect[0]))
			var d = absf(float(rect[3]) - float(rect[1]))
			var h = float(hearing.get("room_height_m", 2.6))
			share = minf(sqrt(DOOR_AREA / maxf(2.0 * (w * d + w * h + d * h) * float(hearing.get("absorption", 0.25)), 1e-6)), 1.0)
	var rev = share / maxf(critical_distance(rect, hearing), 0.1) if rect != null else 0.0
	var rms = 0.0
	var n = pcm.size() / 2
	for i in range(0, n, 4):
		var v = float(pcm.decode_s16(i * 2)) / 32768.0
		rms += v * v
	rms = sqrt(rms / maxf(n / 4.0, 1.0))
	var power = 0.0
	var own = own_noise_db(hearing, listener.speed, s.robot != null and s.robot.warm(), listener.gesture != "")
	for db in [float(hearing.get("noise_floor_db", 0.0)), float(hearing.get("self_noise_db", 0.0)), own]:
		if db > 0.0:
			power += pow(10.0, (db - float(hearing.get("voice_db", 60.0))) / 10.0)
	var key = str(speaker.id)
	if not s.audio_paths.has(key) or s.audio_paths[key].rate != rate:
		s.audio_paths[key] = AudioPath.new(rate, hash(key + listener.id))
	return s.audio_paths[key].process(pcm, arrivals, rev, rt, rms * sqrt(power))
