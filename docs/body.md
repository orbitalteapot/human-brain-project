# The body: a humanoid's size, reach, hands, speed and skills

The being will end up in a humanoid robot like Tesla's Optimus. What it learns in the
simulated house carries over only if its simulated body is that robot's body: the camera
at the robot's eye height, an arm as long as the robot's, a walk as slow as the robot's,
hands that can hold so much and no more, skills that take the time the robot's
controllers take and fail the way they fail. This page is about that body. The brain
still decides at the level of **skills** — walk to the cup, grasp it, open the door — and
the body's own controllers move the joints (`brain/regions/motor_cortex.py`); the robot
bridge (`world/robot/`, `docs/robot.md`) turns the same skills into a real robot's
commands.

A body is a file: `world/bodies/<name>.json`. Both worlds read the same files and follow
the same rules — the reference world in `world/bodies.py` and `world/skills.py`, the
realistic one in `world/realistic/scripts/skills.gd` — so a skill takes the same time and
fails for the same reasons in either (`tests/test_body_skills.py` plays one scenario in
both and compares).

| Body | What it is |
|---|---|
| `human_adult` (default) | the reference world's body as it always was: 1.7 m, one hand, a 1.4 m/s walk, every verb done within its tick, nothing left to chance. Tests and existing lives run in it unchanged. |
| `optimus_like` | a humanoid robot like Tesla's Optimus Gen 2: 1.73 m, two hands, a 0.6 m/s walk, an arm that reaches 0.85 m, skills that take seconds, grasps that can slip, doors that can stick, a battery. |

## Choosing the body

```bash
python live_in_world.py --body optimus_like ...       # also run_life.py (its growing up too)
python -m world.server --body optimus_like            # the reference world, served
godot --path world/realistic -- --server --body optimus_like
```

A being may also ask for a body when it joins (`"body": "optimus_like"` in its `join`;
`RealisticWorld(..., body=...)`, `RemoteWorld(..., body=...)`, `World.join(name,
body=...)`); joining again with another body moves it into that one. `--body` takes a
name in `world/bodies/` or a path to a body file. People and the owner's avatar keep the
reference body.

## The figures

Every figure in a body file is either **sourced** (`sources`: where it was published) or
**estimated** (`estimated`: why that value) — `BodySpec.validate` refuses a file where one
is neither, or where the numbers do not fit together (eyes above the head, a hand that
holds more than the body carries, ...). Tesla has published few numbers, mostly as
targets and at events; where a figure comes only from secondary reporting, it says so.

### `optimus_like`

| Figure | Value | Source or estimate |
|---|---|---|
| height | 1.73 m | Tesla AI Day, 19 Aug 2021: 5 ft 8 in |
| mass | 63 kg | Tesla AI Day, 30 Sep 2022: 73 kg prototype; Optimus Gen 2 (Tesla, 12 Dec 2023): 10 kg lighter |
| eye (camera) height | 1.60 m | estimated: cameras in the head, about 0.13 m below its top |
| shoulder height | 1.42 m | estimated: human proportions (0.82 × stature) |
| body radius | 0.28 m | estimated: shoulder width about 0.5 m |
| arm length | 0.70 m | estimated: human proportions (0.4 × stature) |
| reach | 0.85 m from the body's centre | estimated: shoulder offset + arm, less slack for a firm grip |
| reach angle | 100° either side of straight ahead | estimated, as the reference body |
| highest reach | 1.95 m | estimated: shoulder + most of a raised arm |
| things below 0.3 m | +1.5 s to squat for them | Gen 2 squats (Tesla, Dec 2023); the time is estimated |
| hands | 2 | Tesla AI Day 2021, 2022 |
| hand degrees of freedom | 11 | Tesla AI Day 2022 (6 actuators); Gen 2 (Dec 2023), with tactile fingers. The Gen 3 hand shown from Nov 2024 is reported at 22 (+3 in wrist and forearm) |
| one hand holds | 9 kg | reported in secondary coverage ("20 lb per hand"); not stated by Tesla itself |
| held out at arm's length | 4.5 kg | Tesla AI Day 2021: 10 lb |
| carries in all | 20 kg | Tesla AI Day 2021: 45 lb |
| lifts | 68 kg | Tesla AI Day 2021: 150 lb deadlift |
| walk | 0.6 m/s | Tesla (Milan Kovac, 26 Feb 2024): Gen 2's gait about 0.6 m/s |
| fastest walk | 2.2 m/s | Tesla AI Day 2021: 5 mph (restated as the goal in Feb 2024) |
| backwards, sideways | 0.3 m/s | estimated: half its forward speed |
| turning | 1.0 rad/s | estimated: on the spot in small steps |
| gaze | ±1.2 rad yaw, ±0.8 rad pitch | a 2-DoF neck (Gen 2, Dec 2023); the ranges are estimated |
| steps over | 0.12 m | estimated: a threshold, a rug edge |
| knocked over | bumping at ≥ 0.55 m/s, one time in five | estimated |
| battery | 2.3 kWh, 52 V | Tesla AI Day 2022 ("a full day's work"); 52 V from secondary tables |
| draw | 100 W sitting, 500 W walking | Tesla AI Day 2022 |
| draw | 30 W asleep, 60 W lying, 150 W standing, 250 W working with its hands | estimated |
| skill times, grasp chances, slips, sticking doors | below | estimated: nothing is published |

Coverage the figures were checked against: Engadget and TechCrunch on AI Day 2022
(engadget.com/tesla-debuts-optimus-humanoid-service-robot-ai-day-2022-012054385,
techcrunch.com/2022/09/30/teslas-robot-is-a-real-robot-now-not-just-a-guy-in-a-suit);
Electrek and Notebookcheck on Optimus Gen 2 (electrek.co/2023/12/13/tesla-unveils-optimus-gen-2-next-generation-humanoid-robot);
Teslarati on the Feb 2024 walking update (teslarati.com/tesla-footage-optimus-walking);
Electrek on the Gen 3 hand (electrek.co/2024/11/29/tesla-unveils-upgraded-optimus-robot-hand-but-impressive-demo-is-again-teleoperated);
Wikipedia's Optimus (robot) article for AI Day 2021. When Tesla publishes more (a
production spec sheet), change the file: the worlds read it at start.

### `human_adult`

The reference world's constants, as files: 1.7 m, eyes 1.6 m, radius 0.25 m, reach 1.1 m
and 100°, one hand, walk 1.4 m/s (back 0.7, sideways 0.8), turning 2 rad/s, gaze ±1.4 /
±1.2 rad, falls at ≥ 1.2 m/s one time in four; every skill 0 s; grasps always hold;
nothing slips or sticks; no battery. Its mass, carrying and lifting limits are typical
adult figures (estimated) that no thing in the house reaches.

## Skills

The verbs are the contract's (`world/api.py` `VERBS`); API 3 adds two:

* **`go_to`** — walk to a target: a thing, a piece of furniture, a door, the mirror,
  someone. The body plans a path on the floor plan (a 0.1 m grid: walls, windows, the
  fence, furniture taller than it steps over and floor things taller than it steps over
  are solid, grown by its radius and a margin), through doorways, and walks it at its
  speed: the time is the path's length over its speed, plus turning on the spot where the
  path turns more than 0.5 rad. It stops 0.75 × its reach from the target and turns to
  face it. A closed door is on the way at a price: the walk goes up to it and stops ("you
  stopped: the door is closed") — the being has to open it. Someone in the way for more
  than a second stops it ("you stopped: Marit is in the way"); when no way is left, "there
  is no way there"; when only part of the way is, "you got as close as you could to the
  cup". The path is planned with the house's floor plan, as a robot's navigation plans
  with the map it built of its home.
* **`stop`** — ends the skill under way and forgets what waited ("you stopped").

How long each skill takes (`optimus_like`, all estimated; `human_adult`: 0 s):

| Skill | Seconds | Notes |
|---|---|---|
| `grab` | 2.0 | + 1.5 to squat for a thing below 0.3 m |
| `put` / `give` (put into someone's hands) / `drop` | 1.5 / 2.0 / 0.6 | |
| `open` / `close` a door | 2.5 / 2.0 | |
| `open` / `close` a lid (a box, a drawer) | 1.5 / 1.2 | |
| `sit` / `lie` | 3.0 / 5.0 | |
| `stand` from sitting / lying / the floor | 3.0 / 5.0 / 8.0 | |
| `eat` / `drink` | 4.0 / 3.0 | kept from the reference world; a robot charges instead (the bridge does not send them) |
| `touch` / `point` / `wave` | 1.0 / 1.0 / 1.5 | |
| `read` / `play` / `cook` | 1.0 / 1.0 / 2.0 | starting the activity |
| `watch`, `listen`, `sleep`, `wake`, `go_to`, `stop` | 0 | (`go_to` takes as long as its walk) |

**Time.** A skill of *s* seconds takes ⌊*s*/0.2 + ½⌋ ticks (at least one), counting the
tick it was asked in; its result — the same event the reference world always gave ("you
picked up the cup") — is in the observation after its last tick. While it runs the body is
**busy**: its own walking and turning are ignored (its controllers hold it), its gaze and
its voice are its own. One more skill may wait (`queued`); asking again for the skill under
way, or for the one waiting, is just carrying on; any other is refused ("you are busy: you
are still reaching for something", at most once a second). A skill that fails drops what
was waiting. Falling asleep, fainting, being knocked over or set somewhere by a scenario
ends a skill.

**Failing at once or at the end.** What the body can tell before it moves is refused at
once, in the tick it was asked: "it is too far to reach", "it is too high to reach", "you
reach for nothing", "your hands are full" ("your hand is full" with one), "you are not
holding anything", "the basket is too heavy to carry with what you hold", "the basket needs
both hands", "the anvil is too heavy to lift". What it only finds out by trying comes at the
end of the skill's time: a grasp that slips ("the cup slipped from your fingers"), a door
or lid that sticks ("the door is stuck"; try again), a locked door, a cup already empty.

**Grasping.** The chance a grasp holds (both worlds, one formula):

```
p = grasp.by_kind[kind] or grasp.by_shape[shape] or grasp.default
p *= tiny_factor                                   if the thing is smaller than tiny_size
p *= 1 - heavy_penalty * min(mass / hand_payload, 1)
p *= other_hand_busy                               if the other hand holds something
```

`optimus_like`: cylinder 0.95, handle 0.95, box 0.93, soft 0.90, sphere 0.88, flat 0.82,
fragile 0.80, tiny 0.70, else 0.85; tiny below 0.04 m × 0.8; heavy penalty 0.25; the other
hand busy × 0.95. A thing's mass and shape come from `world/bodies/objects.json` by kind
(a cup 0.3 kg, cylinder; an apple 0.18 kg, sphere; a book 0.6 kg, flat; buttons 0.02 kg,
tiny; ...), or from its size for a kind not listed; a thing's own `mass` (scenarios, a
scanned home) overrides it, and a container weighs what is in it too.

**Hands and load.** Two hands hold two things; a thing heavier than one hand holds
(`hand_payload`) needs both. Everything held counts against `carry_limit`; nothing heavier
than `lift_limit` is lifted. `put`, `drop`, `eat`, `drink` use the main hand's thing, or
the one named by `Action.item`. While it walks, what it carries can slip (a chance per
metre walked: `slip_per_metre`, 0.001 for most things, 0.004 for round ones): "the ball
slipped from your hand", and it lies on the floor.

## What the being observes (API 3, additive)

`Body` gains `hands` (what each hand holds, main hand first: `[None, None]` for two empty
hands), `carrying` (kg in its hands), `skill` (the skill under way, or ""),
`skill_target`, `progress` (0..1), `busy`, `queued` (the verb waiting). `holding` stays
what the main hand holds (or the other, when only it holds something). `Action` gains
`item`. `VERBS` gains `go_to` and `stop`, appended, so every earlier index keeps its
meaning; `API_VERSION` is 3. Old clients keep working: an API 2 observation parses (the new
fields take their defaults) and `RealisticWorld` ignores fields it does not know.

A brain trained before API 3 keeps what it learned: `brain/checkpoint.py`
(`migrate_world_verbs`) carries the motor cortex's verb head and the efference copy's
weights into the longer verb list (the new verbs start neutral). The brain perceives the
skill state through the events and its body tokens; `busy`, `progress` and `hands` are in
the observation for it and for the researchers, not yet in its proprioception vector
(`brain/embodiment/senses.py`), which would need another migration. Its own `position` and
`heading` are in the observation too, and never in what the brain is given: proprioception's
channels for them hold what its inner compass believes ([world.md](world.md)).

## The sensors and the battery

A body file is the one place for a body's sensors and its battery:

* **`sensors`** names the sensor set it starts from and what it changes
  (`{"base": "optimus_like"}`; `human_adult` has `{"base": "ideal"}`; `docs/senses.md`).
  `BodySpec.sensor_spec()` is what both worlds give a being in this body, and what the
  robot bridge feels its readings by. The world's `--sensors` (or `World(sensors=...)`)
  and a join's `"sensors"` still override it for an experiment; a body whose sensors are
  ideal and that has no battery is given no sensors at all (the reference world as it
  always was, and as fast).
* **`battery`** is the battery: 2.3 kWh for `optimus_like`, drawing per activity
  (`battery.watts`) and 10 W a kilogram carried (`battery.carry_w_per_kg`). The senses'
  battery (`world/sensors.py` `RobotBody`, `scripts/sensors.gd`) drains it by
  `BodySpec.watts(activity, carrying)`, the activity being what the body is doing
  (`Skills.activity(agent)`: asleep, lying, sitting, standing, manipulating — a skill under
  way or a gesture —, walking), the load what its hands hold (`objects.json`). Walking's
  draw above standing heats the legs, manipulating's and the load's the arms. One battery
  model, in both worlds; the capacity in a sensors section is refused (`validate`). A body
  file without a battery and a sensor set with one (`World(sensors="current")`) keep the
  senses' own figures.

What the body then does differently:

* **It does not eat.** A body with a battery charges at its charger; `eat` is refused at
  once: "you don't eat: you charge".
* **Overheated arms** (the fault "arms overheated", past 85 °C until they cool below
  60 °C) neither grasp nor put down: `grab` and `put` (and `give`) are refused at once,
  "your arms are overheated: let them cool down". Letting go (`drop`) still works.
* **Overheated legs** walk at half speed, by hand and on a `go_to` walk, in both worlds.

## The robot bridge

The bridge (`world/robot/bridge.py`) maps the contract's verbs to a robot's skills:
`go_to` → `walk_to`, `stop` → `stop`, `grab` → `grasp`, `put` → `place`, `drop` →
`release`, `lie` → `rest`, `open`, `close`, `sit`, `stand`, `touch` as they are. It
knows the body it drives (`RobotWorld(body=...)`, a configuration's `[body] name`, else
its driver's: the simulated robot's `body` in `sim.toml`): a full command walks at the
body file's speeds, its readings are felt by the body file's sensors (`[body] sensors` or
`RobotWorld(sensors=...)` chooses others), and it exposes the body as `body_spec`, so a
life does not move it twice (`docs/body-change.md`). Its
simulated robot (`world/robot/sim_driver.py`) lives in a body file too (`body` in
`world/robot/sim.toml`, default `optimus_like`): it joins its `World` in that body, so the
world's skills time its grasp, place, release, open, close, sit, stand and rest (`grab`,
`put`, `drop`, `open`/`open_lid`, `close`/`close_lid`, `sit`, `stand`, `lie`), decide
whether a grasp holds and refuse what is out of reach or too heavy; its walking and turning
are held to `walk_speed`, `back_speed`, `strafe_speed` and `turn_rate`, a reach skill to
`reach`, `reach_angle` and `reach_high` (taking a `touch`'s time), its head to the gaze
limits; its camera is at `eye_height`, its contact forces use `mass`, what its hands feel
is `objects.json`'s masses, and its battery is the world's (the one `RobotBody` of the
senses above, draining by `battery.watts` from `battery.capacity_wh` and charging at the
world's charger): the driver reads it and keeps no battery of its own. It keeps no figures
of its own (`docs/robot.md`).

## The figure in the realistic world

The being's figure follows its body file: its height, its eyes at `eye_height` (where its
camera is), its shoulders at `shoulder_height`, its arms `arm_length` long, its collision
capsule `body_radius` wide; a `"look": "robot"` body is drawn as the robot's white shell with
a black neck and hands, never as a human figure, and its head shows the being's look. The
owner's visit client draws it the same way (`shape` in the snapshot).

**Its body in the house is the robot's.** The owner chose it: the being lives in
`optimus_like` in the house as well as, later, in a real robot, so moving into a robot is no
change of body for its brain. `./hbp` passes it (`HOUSE_BODY`; `--body` in its life arguments,
or `spark.house_body`, chooses another, `human_adult` for the human body), and a life born in
the human body before is moved into it by `./hbp up`, the change recorded and checked first
([body-change.md](body-change.md)). A life refuses to start in a body its checkpoint does not
record (`live_in_world.py` `in_its_body`).

**Its look.** The being has the look the owner chose for it: the character is from Norway,
so fair skin, blond hair and blue eyes. That is a setting of its own, `world/being.json`
(`world/being.py`, `scripts/being.gd`), not part of a body file, so it goes with the being
from body to body; a body file's `"look"` only says whether the body is drawn as a human or
as a robot. In a robot body its face, hair and eyes are on the robot's head, over the white
shell and the black neck and hands, and its `look` is in what is seen of it and in the
snapshots as in a human body; a robot body with no look shown has a black face plate under
the shell instead. Both worlds draw it so: the reference world's eyes draw a robot body as
its white shell with the being's face and hair on its head (`world/being.py`'s `ROBOT_SHELL`,
and `ROBOT_FACE` for a plate, the realistic world's colours; `docs/world.md`, "The being's
look"), and `tests/test_being_look.py` checks both.

## Adding another robot's body

1. Copy `world/bodies/optimus_like.json` to `world/bodies/<name>.json`.
2. Fill in every figure from the robot's spec sheet. Each goes into `sources` with where it
   was published, or into `estimated` with why that value; the groups `skills`, `grasp`,
   `slip_per_metre`, `stick`, `floor_extra` and every battery draw need one too.
3. Check it: `python -c "from world.bodies import load_body; print(load_body('<name>').validate())"`
   prints `[]` (loading refuses a file that does not make sense).
4. Live in it: `--body <name>` (or a path to the file). Run `pytest tests/test_body_skills.py`;
   the shared scenario (`run_scenario`) is a quick check that both worlds agree for it.
5. Measure the real robot and correct the estimates: the skill times, grasp chances and
   slips are what decides whether what it learned carries over. `world/robot/sim2real.py`
   compares the simulated and the real robot.

## What is not simulated

Balance and the legs (a walk is a path followed at a speed; falls only from bumping), joint
torques and arm trajectories (a reach is a time and a check, the figure's arm is posed by
IK), what a hand feels (the grasp chance stands for it), wear and heat (the senses keep the
temperatures), stairs (the house has none), a charger dock. In the realistic world, things
settle under physics, so a walk there may take a few ticks more or less than in the
reference world (the shared scenario allows 15%).

## Files

`world/bodies/*.json` the bodies · `world/bodies/objects.json` what things weigh and how
they are held · `world/bodies.py` loading, checking, the chances · `world/skills.py` skills
over time and the floor plan (reference world) · `world/realistic/scripts/skills.gd` the
same in the realistic world · `world/realistic/scripts/humanoid.gd` the figure ·
`world/being.json` how the being looks in a human body ·
`brain/checkpoint.py` (`migrate_world_verbs`) · `tests/test_body_skills.py` ·
`tests/test_being_look.py`.
