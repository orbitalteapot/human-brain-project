# Which house the world is, and how it is varied today (docs/houses.md).
#
#   --home NAME        an imported home (homes/NAME/house.json, made by
#                      python -m world.realistic.import_home) instead of the designed house
#   --vary             vary the house: a seeded variation per day (variation.json; the same
#                      record world/variation.py computes for the reference world)
#   --vary-seed N      its seed (default: --seed)       --vary-level L   0..1 (default 0.5)
#   --vary-every day|start   a new variation each world day (default) or only at start
#
# The world keeps what this needs in world.house: {name, dir, base (the description as
# drawn), vary: {seed, level, every}, variation (today's record), day (the day it is for),
# history: [records]}. hello reports info(); each new variation is logged as a "house"
# entry (admin "log") and printed.
extends RefCounted

const C = preload("res://scripts/consts.gd")
const Layout = preload("res://scripts/layout.gd")
const V = preload("res://scripts/variation.gd")


static func home_file(home: String) -> String:
	# The description of the designed house, or of an imported home (a name under homes/,
	# or a path to a home's folder or its house.json).
	if home == "" or home == "designed":
		return "res://data/house.json"
	if home.ends_with(".json") and FileAccess.file_exists(home):
		return home
	if FileAccess.file_exists(home.path_join("house.json")):
		return home.path_join("house.json")
	return "res://homes/%s/house.json" % home


static func read(home: String) -> Dictionary:
	var path = home_file(home)
	var parsed = JSON.parse_string(FileAccess.get_file_as_string(path))
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("no house at %s (import one: python -m world.realistic.import_home SCAN --out world/realistic/homes/NAME/)" % path)
		return {}
	if home != "" and home != "designed" and str(parsed.get("name", "")) == "":
		parsed["name"] = home.get_file()
	return parsed


static func prepare(world, opts: Dictionary) -> Object:
	# The layout the world is built from: the house (or home), varied for today if asked.
	var home = str(opts.get("home", ""))
	var base = read(home)
	if base.is_empty():
		base = read("")
		home = ""
	if home != "" and home != "designed" and bool(opts.get("people", true)) and not bool(base.get("household", true)):
		# The household lives in any house, its routines' spots mapped to the home's own
		# (household_spots.gd), unless its house.json says "household": false. Real people visit.
		opts["people"] = false
		print("house: %s is lived in without the household (\"household\": false in its house.json)" % base.get("name", home))
	var vary = bool(opts.get("vary", false))
	var state = {"name": str(base.get("name", "designed")), "dir": home_file(home).get_base_dir(), "base": base,
		"vary": {}, "variation": {}, "day": -1, "history": [], "source": base.get("source", {})}
	var data = base
	if vary:
		state["vary"] = {"seed": int(opts.get("vary_seed", opts.get("seed", 0))),
			"level": clampf(float(opts.get("vary_level", 0.5)), 0.0, 1.0), "every": str(opts.get("vary_every", "day"))}
		state["config"] = V.load_config()
		var variation = V.generate(base, state["vary"]["seed"], world.day(), state["vary"]["level"], state["config"])
		data = V.apply(base, variation)
		state["variation"] = variation
		state["day"] = world.day()
	world.house = state
	var layout = Layout.new()
	layout.load_data(data, state["dir"])
	return layout


static func style_assets(assets, variation: Dictionary) -> void:
	# The day's materials: a role drawn with another role's material, a shade per role.
	var mats: Dictionary = variation.get("materials", {})
	var remap = {}
	var shades = {}
	if not mats.is_empty():
		# Only a role the day swaps is remapped: one kept as drawn keeps the house's own look
		# (house.json "look": the designed house's panelling and cladding).
		var swapped := {"wall_plaster": str(mats["walls"]["role"]), "wall_exterior": str(mats["exterior"]["role"]),
			"fabric": str(mats["fabric"]), "wood": str(mats["wood"])}
		for role in swapped:
			if swapped[role] != role:
				remap[role] = swapped[role]
		shades["wall_plaster"] = C.color_of(mats["walls"]["shade"])
		shades["wall_exterior"] = C.color_of(mats["exterior"]["shade"])
	assets.remap = remap
	assets.role_shades = shades


static func styled(world) -> void:
	# The day's materials and light, once the house is built (and after each new variation).
	var variation: Dictionary = world.house.get("variation", {})
	style_assets(world.assets, variation)
	world.builder.restyle(world.layout)
	var lighting: Dictionary = variation.get("lighting", {})
	world.sky.lighting = lighting
	var lamp_tint = V.retint(Color(1.0, 0.82, 0.6), float(lighting.get("lamp_kelvin", 2900.0)), 2900.0)
	var intensity = float(lighting.get("intensity", 1.0))
	for t in world.things.values():
		if t.node == null:
			continue
		var light = t.node.get_node_or_null("visual/light")
		if light != null:
			light.light_color = lamp_tint
			light.light_energy = 1.4 * intensity
	for id in world.builder.lamps:            # the rooms' lamps take the day's lamp colour too
		var lamp: OmniLight3D = world.builder.lamps[id]["light"]
		lamp.light_color = lamp_tint
		lamp.light_energy = 1.0 * intensity
	world.update_sky()
	world.builder.set_season(world.season_view())   # snow, the tree, the flag (visual)


static func logged(world) -> void:
	var variation: Dictionary = world.house.get("variation", {})
	if variation.is_empty():
		return
	world.house["history"].append(variation)
	if world.house["history"].size() > 30:
		world.house["history"].pop_front()
	world.log_entries.append([world.tick, "", "house", world.house["name"], JSON.stringify(variation)])
	print("house: %s varied for day %d (seed %d, level %.2f): %d moved, %d clutter, doors %s" % [world.house["name"],
		int(variation["day"]), int(variation["seed"]), float(variation["level"]), variation["moves"].size(),
		variation["clutter"].size(), JSON.stringify(variation["doors"])])


static func info(world) -> Dictionary:
	# What hello reports: the house, where it came from, and today's variation (or none).
	var h: Dictionary = world.house
	return {"name": h.get("name", "designed"), "source": h.get("source", {}), "vary": h.get("vary", {}),
		"variation": h.get("variation", {}) if not h.get("variation", {}).is_empty() else null}


static func for_visitor(world) -> Dictionary:
	# What a visit client needs to draw the same house: which, its description when it is an
	# imported home (the visiting PC may not have its folder), and how it is varied.
	var h: Dictionary = world.house
	var out = {"name": h.get("name", "designed"), "key": key(world), "vary": h.get("vary", {}),
		"variation": h.get("variation", {})}
	if str(h.get("name", "designed")) != "designed":
		out["base"] = h.get("base", {})
	return out


static func key(world) -> String:
	var v: Dictionary = world.house.get("variation", {})
	if v.is_empty():
		return str(world.house.get("name", "designed"))
	return "%s/%d/%d/%s" % [world.house.get("name", "designed"), int(v["seed"]), int(v["day"]), str(v["level"])]


static func daily(world) -> void:
	# A new world day: the house varied anew, in place (what someone sits on, holds or stands
	# in the way of stays as it is).
	var h: Dictionary = world.house
	if h.get("vary", {}).is_empty() or str(h["vary"].get("every", "day")) != "day":
		return
	var today: int = world.day()
	if today == int(h.get("day", -1)):
		return
	h["day"] = today
	var variation = V.generate(h["base"], h["vary"]["seed"], today, h["vary"]["level"], h["config"])
	var data = V.apply(h["base"], variation)
	_refurnish(world, data, variation)
	h["variation"] = variation
	world.layout.curtains = data.get("curtains", {})
	world.layout.lighting = data.get("lighting", {})
	for z in world.layout.zones.size():
		if z < data["zones"].size():
			world.layout.zones[z]["floor"] = data["zones"][z].get("floor", world.layout.zones[z].get("floor", "floor_wood"))
			world.layout.zones[z]["floor_shade"] = data["zones"][z].get("floor_shade", [1.0, 1.0, 1.0])
	for id in world.layout.curtains:
		world.builder.set_curtains(id, float(world.layout.curtains[id]))
	styled(world)
	logged(world)


static func _refurnish(world, data: Dictionary, variation: Dictionary) -> void:
	var occupied = {}
	for a in world.agents.values():
		if a.seat != null:
			occupied[str(a.seat)] = true
	var shifts = {}
	for f in data.get("furniture", []):
		var fid = str(f["id"])
		if not world.furniture.has(fid):
			continue
		var cur: Dictionary = world.furniture[fid]
		var delta = Vector2(float(f["boxes"][0][0]) - float(cur["boxes"][0][0]), float(f["boxes"][0][1]) - float(cur["boxes"][0][1]))
		if delta.length() < 1e-6:
			continue
		var blocked = occupied.has(fid)
		for a in world.agents.values():
			if a.present:
				for b in f["boxes"]:
					if C.point_rect_distance(Vector2(a.x, a.y), float(b[0]), float(b[1]), float(b[2]), float(b[3])) < a.radius:
						blocked = true
		if blocked:
			variation["kept"][fid] = "someone is there"
			variation["moves"].erase(fid)
			continue
		for key_ in ["boxes", "seat", "bed", "approach", "seats", "color"]:
			if f.has(key_):
				cur[key_] = f[key_]
		cur["center"] = cur["center"] + delta
		var ext: Array = cur["extent"]
		cur["extent"] = [ext[0] + delta.x, ext[1] + delta.y, ext[2] + delta.x, ext[3] + delta.y]
		shifts[fid] = delta
	for f in data.get("furniture", []):             # every piece redrawn: moved, recoloured
		var fid2 = str(f["id"])
		if not world.furniture.has(fid2):
			continue
		if not shifts.has(fid2) and f.has("color"):
			world.furniture[fid2]["color"] = f["color"]
		world.builder.rebuild_furniture(fid2, world.furniture[fid2], shifts.get(fid2, Vector2.ZERO))
	for t in world.things.values():
		var on = str(t.on)
		var guard = 0
		while world.things.has(on) and guard < 8:
			on = str(world.things[on].on)
			guard += 1
		if t.held_by == null and shifts.has(on):
			t.x += shifts[on].x
			t.y += shifts[on].y
			if not world.things.has(str(t.on)):
				world._rest_at(t, t.x, t.y, t.z)
	var vdoors: Dictionary = variation.get("doors", {})
	for door_id in vdoors:
		if not world.doors.has(door_id) or bool(world.doors[door_id].get("locked", false)):
			continue
		var d: Dictionary = world.doors[door_id]
		var mid: Vector2 = (d["a"] + d["b"]) * 0.5
		var nobody = true
		for a in world.agents.values():
			if a.present and Vector2(a.x, a.y).distance_to(mid) < 0.8:
				nobody = false
		if nobody:
			world.set_door(door_id, bool(vdoors[door_id]))
	var lamps: Dictionary = variation.get("lamps", {})
	for id in lamps:
		if world.things.has(id):
			world.things[id].lit = bool(lamps[id])
	for id in world.things.keys():
		if str(id).begins_with("clutter_") and world.things[id].held_by == null:
			world._remove_thing(world.things[id])
	for item in variation.get("clutter", []):
		if world.things.has(item["id"]):
			continue
		var t = world._make_thing(item)
		world._settle_thing(t)
	# The varied layout's own lists follow (scenario resets put things back where it says).
	var specs = []
	for spec in data.get("things", []):
		specs.append(spec)
	world.layout.things = specs
	for t in world.things.values():
		world._update_thing_visual(t)
