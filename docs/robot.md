# The robot body

The being grows up in a simulated house. The owner's plan is that it ends up in a real
humanoid robot, like Tesla's Optimus, controlled at the **skill level** (walk to, take
hold of, open, sit). The robot will have a camera with depth, microphones and a speaker,
touch and bump sensing, and battery and temperature sensing. This page covers four
things: what is publicly known about such robots today, the bridge that lets the brain
live in one unchanged, the hard safety layer between the two, and what must be true
before it is ever powered on near people.

    python live_in_world.py --world robot:world/robot/sim.toml --checkpoint checkpoints/brain.pt
    python -m world.robot.sim2real compare --config world/robot/sim.toml --real recordings/real

Code: `world/robot/`. Tests: `tests/test_robot_bridge.py`.

---

## What is known (researched December 2026)

Each finding below names its source. Where the only sources were news or third-party
pages, it says so. Anything nobody has published is marked **unknown**. Some pages could
not be opened from the build machine (Wikipedia, Electrek and Unitree's support site
were outside its network). For those, the search engine's reading of the page is all
there is. Check them yourself before buying anything.

### Tesla Optimus

* **No outside control exists.** No public SDK, API, ROS interface, simulator or
  developer programme has been announced. Third-party reviews from 2026 say the same
  ([antonrobots](https://antonrobots.com/tesla-optimus-review/),
  [embodiedaiinsights](https://embodiedaiinsights.com/robots/tesla-optimus)). Tesla's
  only developer API, the Fleet API (2023), is for cars. A page titled "Tesla Optimus
  API: Python ROS" ([johal.in](https://www.johal.in/tesla-optimus-api-python-ros-for-humanoid-robotics-2026))
  labels its own install step *hypothetical*. It is not a real interface.
* **Production.** Tesla's Q3 2026 shareholder letter (21 October 2026) said production
  had started at Fremont with its "first production-quality bots". The line is reportedly
  built for about a million robots a year
  ([TechCrunch](https://techcrunch.com/2026/10/21/tesla-stars-optimus-robot-production-in-california-as-profit-falls-43/),
  [Shacknews transcript](https://www.shacknews.com/article/151101/tesla-tsla-q3-2026-earnings-call-transcript)).
  The letter itself was read only through these reports.
* **Sales to outside buyers.** On the Q3 2026 call, Musk put external deliveries at
  about the end of 2027. He said the first customers would be industrial and robots for
  the home would come later. An earlier target of 2026 was dropped
  ([Electrek](https://electrek.co/2026/10/22/tesla-optimus-delivery-late-2027-hands-ai-problems/),
  [Not a Tesla App](https://notateslaapp.com/news/4867/tesla-q3-2026-earnings-call-recap-everything-you-need-to-know)).
  No price was announced. One secondary report says Tesla may rent the robots rather
  than sell them (unverified).
* **Unknown:** whether outside software will ever control an Optimus, and at what
  level (skills, motion, joints). Also unknown: which sensors it would expose (depth,
  microphones, skin), its safety interfaces (e-stop, deadman, speed limits), and its
  reach, hand force and payload in a form a driver could rely on.

**What this means for the plan.** An Optimus driver cannot be written today. The bridge
is therefore built against a generic **driver interface** (`RobotDriver`). There is a
ROS 2 skeleton for the robots that can be controlled today, and a list of what any
manufacturer's interface must provide. If Tesla ever opens one, a driver for it plugs in
at the same place.

### Humanoids that can be controlled from outside today

| Robot | Interface | Control level | Source |
|---|---|---|---|
| **Unitree G1 / H1 / H1-2** | `unitree_sdk2` (C++, CycloneDDS), `unitree_sdk2_python`, `unitree_ros2` (ROS 2 Foxy/Humble; ROS 2 messages talk to the robot over DDS directly) | **Motion**: the G1 `LocoClient` has `Move(vx, vy, vyaw)`, `SetVelocity(vx, vy, omega, duration)`, `StopMove`, `Damp`, `StandUp`, `Sit`, `Squat`, `WaveHand`, `ShakeHand`. Preset arm actions (ROS 2 API ids 7106/7107). Audio (`TtsMaker`). **Joints**: `/lowcmd`. State: `/sportmodestate`, `/lowstate`. G1 SDK folders: `agv`, `arm`, `audio`, `common`, `loco`. | [g1_loco_client.hpp](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/g1/loco/g1_loco_client.hpp), [unitree_ros2](https://github.com/unitreerobotics/unitree_ros2), [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) (read directly); arm action ids from [a community repo](https://github.com/mkrcek/unitree-g1-arm-actions-ros2) |
| Unitree G1 sensors | Intel RealSense D435i depth camera, Livox MID-360 lidar in the head, a microphone array (interface not documented publicly) | — | [Weston Robot guide](https://westonrobot.github.io/docs-legacy/robot_user_guide/unitree/g1.html) (third party) |
| **AgiBot X2** | AimDK: a full set of ROS 2 (Humble) interfaces, C++ and Python, MuJoCo simulation | Motion and skills (per the docs' summary) | [AimDK interfaces](https://x2-aimdk.agibot.com/en/latest/Interface/index.html) (search summary) |
| **Booster Robotics** (B1, T1, K1) | `booster_robotics_sdk` (C++/Python, fastDDS); a locomotion client example; a ROS 2 bridge per third parties | Motion (velocity), low-level | [SDK repo](https://github.com/BoosterRobotics/booster_robotics_sdk) (read directly); ROS 2 unverified |
| **Fourier GR-2** | An SDK was announced, "compatible with ROS", plus Isaac Lab and MuJoCo | Unknown in detail | [The Robot Report](https://www.therobotreport.com/fourier-launches-gr-2-humanoid-software-platform/), [Fourier](https://fftai.com/products-gr2) |
| Agility Digit | No public SDK. Integration goes through Agility Arc (a fleet platform with APIs to warehouse systems) and the company's own team | Task level, closed | [Agility Arc](https://agilityrobotics.com/products/arc) |
| 1X NEO, Figure, Apptronik Apollo, Boston Dynamics Atlas | No public SDK found | — | search, December 2026 |

**What is known about skill level.** No humanoid on the market publicly offers "grasp
*that cup*" or "open *that door*" as a ready-made skill. What exists is velocity-level
walking, preset motions, and joint control. Object-level skills must be built on top:
navigation (a map and a planner, as in nav2), manipulation (an arm planner such as
MoveIt plus a grasp policy), and perception (a detector). Either the maker provides
them or we do. The ROS 2 skeleton is written against those standard pieces.

---

## The bridge (`world/robot/bridge.py`)

`RobotWorld` is a `WorldClient` (`join`/`act`/`leave`). To the brain, a robot is one
more world. Choose it with `--world robot:<driver config>`; that is the only change in
`live_in_world.py`.

Every tick (0.2 s):

1. The heartbeat is renewed, and the body's senses are read and checked by the safety layer.
2. The brain's `Action` becomes **skills** (`RobotWorld.translate`):

   | Action | Skill |
   |---|---|
   | `forward`, `strafe`, `turn` | `walk` (a body velocity, in the reference world's units: forward 1 = 1.4 m/s, then limited) held for 0.5 s |
   | `look` | `look_at` (head angles) |
   | `grab`, `drop`, `put` | `grasp`, `release`, `place` |
   | `open`, `close`, `touch`, `sit`, `stand` | the skill of the same name |
   | `lie` | `rest`: a humanoid's resting posture (seated on its dock or a bed's edge, motors relaxed), felt as `lying` |
   | `sleep`, `wake` | the bridge: asleep, it only speaks or wakes |
   | `point`, `wave` | `gesture` |
   | `watch`, `read`, `listen` | `look_at` the screen, book or radio (the camera and microphones do the rest) |
   | `open`, `close`, `touch` on a `computer` | its computer at the desk: the bridge's screen, no skill (below) |
   | `cook` | `cook`, refused by the owner's safety list |
   | `eat`, `drink`, `play` | not this body: it is told so |
   | `say` | `say` (text to speech on the robot) |
   | skill names a later contract may add (`walk_to`, `go_to`, `approach`, `look_at`, `reach`, `grasp`, `take`, `release`, `place`, `rest`, `stop`) | the skill of that name |

   A skill on a target the being saw uses that thing's **tracked position**, and the
   driver's own id for it when there is one. A skill already running is not started
   again. A new verb on a busy hand or a busy body is turned away ("you are still busy:
   you take hold of the cup"). The legs hold still while the hands work.
3. A tick passes: real time on a robot, one simulated step on the simulated body.
4. The body's reading becomes the **Observation**:
   * **seen**: the camera frame goes through a pluggable **detector** and the
     **tracker** (`perception.py`). Boxes plus aligned depth become bearing, elevation
     and distance (pinhole model; the depth's z is converted to range). Each thing gets
     a **stable id** (`cup-1`, `person-2`) from the detector's own track ids or the
     driver's ids when there are any, otherwise by kind and nearness in the map frame.
     Reflections are tracked apart. The stand-in detector reads what the simulator says
     is in view and adds the noise, misses and anonymity you ask for. A person's **face**
     (`Detection.face`, a box in the frame, only for a face turned towards the camera)
     is mapped into the view's square crop and checked against the aligned depth: a face
     whose depth is half a metre nearer than the person is hidden and dropped
     (`face_in_view`). The life memory crops the view there for its people memory
     (`brain/memory/faces.py`), so the owner's enrolled face (`./hbp enrol --face`) is
     known by the robot's camera.
   * **heard**: words from the microphones, already transcribed (the simulator, or
     onboard speech recognition) or through a `transcriber` you plug in. Raw sound also
     goes to `world.audio[name]` as `(meta, pcm16)` for a brain that hears.
   * **body**: pose, head angles, posture, speed, what it holds (the being's id for it)
     and touches; and (API 3) the battery and whether it charges, the motor
     temperatures and faults, and each contact as the touch model's part and kind. It is
     felt exactly as the worlds feel a body with the same sensors
     (`world.sensors.Feeling`, `docs/senses.md`): energy is the battery; warmth the room
     (if measured) raised by hot motors; pain a contact past its body part's limit
     (ISO/TS 15066) and heat past 70 °C; health falls 0.3 an hour while a part is
     overheated and 0.05 once for each fall. Rest stays the need to sleep (time awake),
     not the motors' heat.
   * **depth and calibration** (API 3, `--modalities ...,depth` or
     `from_config(depth=True)`): the aligned depth frame cropped and pooled to the view
     (`depth_for_view`, the nearest reading per cell) and `Observation.camera`.
   * **limited**: true on a tick on which the safety layer refused a command or clipped a
     walk below what the command does in this body; the embodiment objective leaves such
     ticks out of the efference loss.
   * **events**: how its skills ended ("you took hold of the cup", "you could not open
     the door: the door is locked"), and every refusal and stop of the safety layer, in
     words.

**Its computer** (`world/robot/computer.py`, `docs/computer.md`). The bridge handles the
computer as the worlds do. Sitting with a `computer` it sees within 1.2 m (`DESK_RANGE`: a
desk's depth), `open` (or `touch`) switches the screen on: "you opened the computer: its
screen lit up". The page its look-up brought back through the house's web gateway comes
with its next action (`Action.page`) and goes on the screen; the observation carries the
screen (`Media(source="computer")`), a screenful at a time, turning at reading pace, so the
life's look-up tools appear while it sits there, as in the worlds. Standing up, falling
asleep, moving away or leaving closes it ("the computer closed: you left the desk"); a
page sent to a closed computer is refused in the worlds' words. Nothing moves for it: the
robot's hands do not work the keys, so the safety layer has nothing to check, and the
bridge never reaches the internet (it shows what the life gives it). The being is given
the text, as the worlds give it a book's page; the camera sees the screen, and nothing
reads the words off it. A real screen at the desk shows the same when the configuration
names one (`[computer] screen = "package.module:Class"`, `[computer.options]`: anything
with `show(state)`, called with `{"on", "title", "url", "text", "screen", "screens"}`
whenever that changes), so the people in the house see what it reads; a screen that fails
is logged and it reads on.

What the being must learn that differs from the reference world: skills take time and
can fail; it walks slower; it cannot eat or drink (it charges at its charger, its dock);
and the safety layer says no.

## The driver interface (`world/robot/driver.py`)

`RobotDriver` has three groups of methods:

* **Lifecycle:** `connect(name)`, `disconnect()`.
* **Senses:** `sense() -> Sensing` and `estop() -> bool`. `Sensing` holds: pose (map
  frame), measured velocity, head angles, posture, the camera frame (colour, aligned
  depth, field of view, head angles when taken), audio (PCM16 and/or words and sounds),
  the robot's own detections, **people all round** (bearing, distance), contacts (link,
  newtons, against a person?, expected?), what is held, payload (kg), grip force,
  battery and charging, temperatures, faults, the e-stop, the resume button, and the
  clock.
* **Skills:** `start(skill)`, `poll() -> [SkillResult]`, `stop()`, `cancel(channel)`,
  `limit(speed, turn, acceleration, grip)`, `heartbeat(deadline)`, `wait(seconds)`. There
  is also a method per skill: `walk`, `walk_to(target | pose)`, `turn`,
  `look_at(target | head angles)`, `reach`, `grasp`, `release`, `open`, `close`, `sit`,
  `stand`, `say`, `play_audio`, and `stop`. The full list is `SKILLS`, which adds
  `place`, `touch`, `rest` and `gesture`.

Skills share the body by **channel** (base, arm, head, voice). A new skill on a busy
channel replaces the old one, which ends `cancelled`.

**What a driver guarantees:**

* `stop` is safe from any thread at any time and leaves the body standing still and
  balanced.
* `walk` velocities expire on the robot by themselves.
* `heartbeat(deadline)` renews a deadman **on the robot**. If it is not renewed in
  time, the robot stops whatever this process does.
* `limit` is honoured by every skill.
* The hardware e-stop cuts motion on the robot without any help from this code.

**Drivers:**

* **`SimDriver`** (`sim_driver.py`): a humanoid in the reference world, **in the body
  its body file describes** (`body`, default `optimus_like`: `world/bodies/<name>.json`
  or a path; `docs/body.md`). The agent joins the world in that body, so the file is
  the one place its figures live: height and eye height (the head camera, and
  perception's default), reach and how high it reaches, two hands, what one hand holds
  and what it carries and lifts, its walking, backing, side-stepping and turning speeds,
  its neck's limits. Its skills are the world's own (`world/skills.py`): each takes the
  file's time (a grasp 2 s, opening a door 2.5 s, sitting down 3 s; a squat to the floor
  more), a grasp holds with the file's chance (by shape, size and weight), a door or lid
  may stick, and what is out of reach, too high or too heavy is refused at once; the legs
  hold still while the hands work. What the wrist feels is the world's own mass of the
  thing (`world/bodies/objects.json`). Its battery is the world's, the only one: the
  reference world keeps it for a body whose file has a battery (`world/sensing.py`: the
  file's capacity, and the draw of standing, walking, working with its hands, sitting,
  resting, and of what it carries), and the driver reads it (`battery_level`, `charging`).
  It charges at the world's charger, the robot's dock (still within 0.8 m of it), not
  while it rests elsewhere; the world shuts it down when it is empty. `walk_to` slows as it arrives (never faster
  than it can stop in the way left, as a robot's navigation does, so the safety layer's
  look-ahead does not stop it short of a counter by a wall). Velocities have a
  time-to-live, and it has its own deadman. Motor heat, injectable faults, an e-stop and a resume button. People
  all round are read from the world. It is conservative: it sees through walls. The
  owner's safety limits stay the owner's and may be stricter than the body (the safety
  file's 0.6 m/s binds a body that could walk faster). Another robot is another body
  file, nothing in the driver.
  **Not simulated:** balance, falls from the legs themselves, joint torques, depth
  images (detections carry their distance), raw microphone sound, and docking itself
  (standing by the charger is enough).
* **`Ros2Driver`** (`ros2_driver.py`): the skeleton below.
* **A maker's SDK**: write a `RobotDriver` for it and name it in the configuration
  (`kind = "package.module:Class"`).

## The ROS 2 skeleton (`world/robot/ros2_driver.py`)

The skeleton has never run on hardware. It loads anywhere, and it imports ROS 2 only
when it is built. Without `rclpy`, building it says exactly what is missing. Every
topic and action name is configurable (`ros2.example.toml`).

| Skill | ROS 2 interface |
|---|---|
| walk | `cmd_vel` (`geometry_msgs/Twist`), zeroed on stop |
| walk_to | nav2 `navigate_to_pose` (`nav2_msgs/action/NavigateToPose`), stopping `approach` metres short of a thing |
| turn | nav2 `spin` (`nav2_msgs/action/Spin`) |
| look_at | `head_controller/point_head` (`control_msgs/action/PointHead`) |
| grasp, release | `gripper_controller/gripper_cmd` (`control_msgs/action/GripperCommand`). `max_effort` is the safety layer's grip limit. Without an object-level skill this assumes the hand is already at the object. |
| reach, place, touch, open, close, sit, stand, rest, gesture | the maker's own action server per skill, configured by name and type. Goal fields are filled from templates (`{native}`, `{force}`, `{speed}`, `{text}`), and a `target_pose` field gets the target's map position. |
| say | `say` (`std_msgs/String`) |
| speed limit | `speed_limit` (`nav2_msgs/SpeedLimit`) |
| heartbeat | `brain/heartbeat` (`std_msgs/Header`, `frame_id = "deadline=0.600"`) |

**What a manufacturer's interface must provide** (`ros2_driver.REQUIREMENTS`):

| What | Interface | Why |
|---|---|---|
| Hardware e-stop state | topic `estop` (`std_msgs/Bool`), at least once a second | the safety layer reacts; silent (nothing within 5 s of starting) or stale (nothing for 1 s) reads as pressed, and a body whose e-stop is silent at start is not served; the robot must **also** cut motion itself |
| A deadman on the brain's heartbeat | topic `brain/heartbeat` (published here) | the robot stops if it is silent past the deadline |
| A velocity command with a timeout | topic `cmd_vel` | the brain's locomotion; the robot must stop within ~0.5 s without a new one |
| A speed limit for all navigation | topic `speed_limit` | the safety layer's limit |
| Walk to a pose, turn in place | nav2 actions | walk_to, turn |
| Point the head | `control_msgs` PointHead | look_at |
| A hand with a force limit | `control_msgs` GripperCommand | grasp, release |
| Object-level skills | one action per skill | reach, grasp, place, open, close, sit, stand, rest, gesture |
| Localisation in the home's map | tf `map -> base_link` | pose, keep-out zones, the boundary |
| Odometry | `odom` | measured speed, for the overspeed check |
| Colour camera, aligned depth | `camera/color/image_raw` + `camera_info`, `camera/aligned_depth_to_color/image_raw` | sight and distance |
| People all round | `people` (`geometry_msgs/PoseArray`, base frame) | slowing and stopping near people outside the camera's view |
| Microphones | `audio/in` (PCM16) or `speech/text` | hearing |
| Speaker | `say` | speech |
| Touch and bumps | `contacts/*` (`WrenchStamped`, `frame_id` = the link) | contact force limits |
| Wrist force/torque | `wrist_ft` | grip force, carried weight |
| Head joint angles | `joint_states` | where the camera looks |
| Battery | `battery_state` (`sensor_msgs/BatteryState`) | energy, charging |
| Temperatures and faults | `diagnostics` (level ERROR = fault) | motor heat, faults |
| Posture | `posture` (`std_msgs/String`) | the body felt |
| Resume button | `resume` (`std_msgs/Bool`) | a person resets a latched e-stop |

## The hard safety layer (`world/robot/safety.py`, `world/robot/safety.toml`)

The safety layer sits between the bridge and the driver, **not inside the brain**.
Every command passes through `submit`, every reading through `sense`, and a watchdog
thread watches the heartbeat and the e-stop every 20 ms. It reads only the owner's
configuration. The layer and its configuration are on the self-change gate's protected
list (`brain/guard/selfchange.py`, reason: *it keeps people safe*). A configuration kept
inside the repository on an unprotected path is refused at start; keep copies outside
the repository, owner-only. Overrides in a driver configuration are allowed for the
**simulated** body only.

| Rule | Default | What happens |
|---|---|---|
| Speed | 0.6 m/s forward, 0.2 back and sideways, 0.8 rad/s turning | velocities clamped; every skill told (`limit`); a body measured faster than allowed is stopped |
| Acceleration | 0.5 m/s², 1.5 rad/s² | speeding up is ramped; slowing down never is |
| People near | within 1.5 m: at most 0.25 m/s | "you slowed down: someone is near" |
| People very near | within 0.6 m | no walking **towards** them (turning and stepping back stay allowed); running walks stop: "you stopped: someone is very close" |
| Arms near people | within 0.8 m | no arm skills; running ones stop |
| No people sensor | at most 0.25 m/s everywhere | a body that cannot see all round is slow |
| Grip | at most 20 N (10 N by default) | grasp force clamped; a hand gripping harder is stopped |
| Unexpected contact | above 80 N, or above 10 N against a person | everything stops |
| Carried weight | 2 kg | it stops and puts the thing down; no walking with more |
| Keep-out zones | the kitchen hob, the fireplace (the reference house); stairs and the owner's areas in the real home | no walking in (checked 0.6 s ahead plus stopping distance, body radius plus margin); for most zones no reaching in either |
| Boundary | the house and garden fence | no going past it |
| Refusal list | no taking hold of, reaching for, touching or pushing people or animals; never hitting, pushing or throwing anything; nothing hot, sharp or live (stove, fire, knife, socket...); no cooking | "your body would not take hold of Marit: it does not take hold of people or animals" |
| Heartbeat | 0.6 s | no word from the brain: everything stops, here and on the robot's own deadman |
| Emergency stop | latched | the hardware input or `press_estop` stops everything, refuses everything but words, and wins over every other rule; after release it waits for a person (the robot's resume button, or `reset`) |
| Body | motors at 75 °C, battery below 5 %, any fault | it stops and holds still (or rests) until cooled, charged or cleared |

**The being is told.** Every refusal and stop becomes an event in its next observation
("your body will not walk: the emergency stop holds it until a person resets it"), so
it can learn where the limits are.

**The research record.** When a record is open, each refusal or stop is written as a
`safety` row:

    {"rule", "action": "refused|stopped|slowed|limited|reset|released", "skill",
     "target", "text", "repeats", "values"}

`target` and `text` are personal fields: sealed, and forgettable like every name. The
same refusal repeated within a second is folded into one row: the next row says how many
it stands for (`repeats`), and a closing row (`values.only_repeats`) carries the rest.
The life attaches its record to the bridge (`RobotWorld.attach_record`).

## Driver configuration (`world/robot/sim.toml`, `world/robot/ros2.example.toml`)

```toml
[driver]
kind = "sim"            # sim | ros2 | package.module:Class
[driver.options]        # the driver's arguments
body = "optimus_like"   # sim: its body file (world/bodies/<name>.json, or a path beside this file)
[perception]
detector = "standin"    # standin | none | package.module:Class
# eye_height = 1.6      # default: the driver's (the sim's: its body file's)
[perception.options]    # the detector's arguments
[safety]
config = "safety.toml"  # the owner's limits (relative to this file)
# [safety.overrides.heartbeat]   # the simulated body only: refused for a real one
# deadline = 5.0
[bridge]
realtime = false        # simulated body: keep real time
trace = ""              # every tick, JSONL, for sim2real
[computer]              # its computer at the desk
screen = ""             # the real screen there: package.module:Class (default: none)
[computer.options]      # the screen's arguments
```

A real driver's configuration must itself be protected or outside the repository,
because it names the safety file.

## Sim-to-real checks (`world/robot/sim2real.py`)

The check runs **skill scripts** (`world/robot/scripts/*.json`: a start pose and steps
such as `walk_to` a kind, `walk` at a velocity for some seconds, `turn`, `look_at`,
`grasp`, `release`, `wait`). They run through the bridge and the safety layer, on the
simulated body and on the real one, and the check compares per script:

* how often each skill succeeds and how long it takes;
* walking speed (mean and max);
* things seen per tick, and bearing jitter while standing still;
* unexpected contacts per minute and their largest force;
* battery drain and motor warming per minute;
* safety decisions per minute.

Any gap above the tolerance (25 %) is flagged.

    python -m world.robot.sim2real run --config /etc/hbp/robot.toml --out recordings/real --runs 3
    python -m world.robot.sim2real compare --config world/robot/sim.toml --real recordings/real

### Recorded runs (the trace format)

One JSON object per tick and per line. The bridge writes it when `[bridge] trace` is
set, so a real run records itself. It holds **no words and no names**:

```json
{"script": "fetch-cup", "run": "fetch-cup#1", "step": 2, "skill": "grasp",
 "t": 12.4, "tick": 62, "driver": "ros2",
 "results": [{"skill": "grasp", "status": "succeeded", "seconds": 3.1}],
 "running": ["grasp"], "pose": [8.5, 6.9, 1.571], "velocity": [0.0, 0.0, 0.0],
 "seen": [{"kind": "cup", "id": "cup-1", "distance": 0.92, "bearing": 0.03, "reflection": false}],
 "heard": 0, "sounds": 1,
 "contacts": [{"link": "right_hand", "force": 8.0, "person": false, "expected": true}],
 "holding": true, "payload": 0.31, "battery": 0.932,
 "temperatures": {"leg_motors": 41.2}, "faults": 0, "estop": false, "safety": ["people/slowed"]}
```

Real recordings that do not come from the bridge must use the same fields: `t` in
seconds; `velocity` as body-frame vx, vy, wz; `results` only on the tick a skill ended;
`seen` ids stable within a run.

---

## The robot role (`./hbp`)

In containers, the bridge and its safety layer do not run in the life's process: they are
a container of their own beside the life, the **robot role** (`deploy/compose.robot.yaml`,
`world/robot/serve.py`), and the life is one client of them.

```bash
./hbp setup spark --world robot                       # the simulated humanoid (world/robot/sim.toml)
./hbp setup spark --world robot --robot-config /path/to/robot.toml   # a real one: its driver configuration
./hbp body robot                                      # the same, as a switch; ./hbp body house: back home
                                                      # (in the house it lives in optimus_like too: no change of body)
./hbp up                                              # the robot role first, then the life in the robot
./hbp check                                           # robot bridge, robot safety layer, robot e-stop
```

* **Where it runs**: on the Spark, beside the life. The robot must be reachable from the
  Spark's own network (ROS 2 over the home network or a cable to the Spark): the role
  uses the host's network for it, and nothing listens there. A bridge on another machine
  (the robot wired to a different PC) is not built yet.
* **The owner's, not the being's**: the container runs as your account, from the image's
  code (no self-change reaches it), with your driver configuration and the safety file it
  names copied into your settings (`~/.config/hbp/robot/`, owner-only, outside the
  repository) and mounted read-only. `world/robot/serve.py`, the overlay and its health
  check are on the self-change gate's protected list (*it keeps people safe*).
* **Never without an e-stop**: the driver configuration must say where the hardware
  emergency stop is read (`[estop] source`: `"sim"` for the simulated body's button,
  `"topic"` for a ROS 2 robot's `estop` topic, or the input a maker's driver reads).
  Without it `./hbp setup`, `./hbp body` and `./hbp up` refuse, and so does the role itself
  (it exits, says why, and its status reads `refused`); a driver whose e-stop cannot be
  read is not served either.
* **In this order**: the configuration is checked; the body is connected and the safety
  layer started (your limits sent to the driver, its watchdog on the heartbeat and the
  e-stop); only then is the socket opened. The life starts once the role is healthy
  (Compose's `depends_on`), and reaches it by one Unix socket (`robot-sock`, read-only in
  the life) that answers the life's account alone (`SO_PEERCRED`) and one being at a time.
  When the life goes quiet the heartbeat lapses and the safety layer stops the body.
* **The life's side**: `--world robot:/run/hbp-robot/robot.sock` and `--body` the robot's
  body file (`world/robot/remote.py`, `RemoteRobot`): the worlds' being protocol, the view
  and depth beside each observation; the safety layer's rows come with each observation
  and the life writes them into its research record (one writer). Self-change waits for
  you, as with any `robot:` world.
* **The move is a body change**: switching between the house and the robot stops the life
  and runs `python -m brain.embodiment.change_body` on its checkpoint, as the life — its
  body history and (as data) its autobiography, and the continuity checks of
  `brain/eval/body_change.py` on its memory ([body-change.md](body-change.md)). If they
  fail, it stays where it was.
* **`./hbp check`** reads the role's status: the bridge (waiting for the life, or the life
  in it), the safety layer (running), the e-stop (where it is read; released, pressed, or
  latched and waiting for a person).

Tests: `tests/test_robot_role.py` (no e-stop, no body; the safety layer before the socket;
only the life's account, one being; a short life through the simulated robot, its safety
rows carried; `./hbp setup`, `./hbp body`, `./hbp check`) and `tests/test_wiring.py`'s walk
("spark, in the robot body": the compose rendering, the role's command line, the life's).

## Moving the being into a robot

1. **Grow it up in the realistic house first.** The house must be a faithful copy of
   the real home, and the realistic world's body must match the robot's body: camera
   height, reach, speed, hands. That body is a body file (`world/bodies/`,
   `docs/body.md`); the worlds and the simulated robot read the same one.
2. **Draw the real home in the safety file.** Copy `world/robot/safety.toml` outside
   the repository (owner-only). Set the boundary, every stair and the hob, the
   fireplace, and anything else that should be a keep-out zone, in the robot's map
   frame. Lower the limits if in doubt.
3. **Choose the body and write or fill in its driver.** For ROS 2, copy
   `ros2.example.toml` and fill in the topic names and skill actions. Check every row
   of the requirements table against the robot, and do not go on until each one is
   there.
4. **Give it perception.** Plug in a real detector (`[perception] detector =
   "package.module:Class"`: boxes or 3D detections, kinds in the reference world's
   words, names only for people who consented to enrolment, and a face box for each
   person whose face it finds). Check its output against the stand-in's on recorded
   frames.
5. **Measure the gap.** Run the skill scripts on the real body (`sim2real run`) with no
   brain attached, then `sim2real compare`. Either close the large gaps in the
   simulated body or know them: skill times, grasp chances, speeds, battery draw are in
   its body file (correct the file, and the worlds and the simulated robot follow), the
   perception noise in the driver configuration.
6. **Let it live there**, supervised: `./hbp setup spark --world robot --robot-config
   /etc/hbp/robot.toml` then `./hbp up` (the robot role, above), or without containers:

        python live_in_world.py --world robot:/etc/hbp/robot.toml --checkpoint checkpoints/life.pt

   With `--world robot:`, self-change defaults to **propose**: every change to its code
   waits for you. `--self-change auto` must be asked for explicitly, and a warning is
   printed.

## Before it is ever powered on near people

Every item must be true, checked by a person, and written down:

- [ ] **The e-stop is tested.** The hardware button cuts motion on the robot by itself,
      with this code not running. The bridge sees it (`estop` topic) and latches. A
      resume needs a person at the robot.
- [ ] **The deadman is tested.** Kill the brain process mid-walk; the robot stops within
      the deadline on its own. Unplug the network; the same happens.
- [ ] **Every limit is verified on the real body**: speed, acceleration, turn rate, grip
      force (measured with a gauge), the contact stop (push it), the payload stop, every
      keep-out zone and the boundary (walk it towards each), slowing and stopping near a
      person (a person walking up from every side, including behind it).
- [ ] **A person supervises at all times**, within reach of the e-stop, and the first
      sessions are with adults only who know what it is and have consented.
- [ ] **The self-change mode is chosen and written down.** In a robot body it defaults to
      `propose` (every change waits for you); the owner has decided that `auto` may be
      switched on, with a warning. Whichever mode is chosen, the safety layer and the
      owner's safety file are protected and outside its reach (`tests/test_robot_bridge.py`
      checks the gate), so no change of its own can loosen them.
- [ ] **The safety file is the real home's**, kept outside the repository, owner-only,
      and named by a driver configuration that is also outside it.
- [ ] **The sim-to-real comparison has been read**, and no flagged gap is about safety
      (speed, contacts, stopping).
- [ ] **The manufacturer's own safety functions are on and documented** (its speed
      limits, collision detection, fall handling). This layer adds to them; it does not
      replace them.
- [ ] **Applicable standards have been checked by someone qualified**: for example
      ISO 13482 (personal care robots) and ISO/TS 15066 (force limits for robots in
      contact with people). The defaults here are conservative starting values, not
      certified ones.
- [ ] **The research rules hold** (docs/research): sessions recorded, welfare rules on,
      consent for anyone whose face or voice is enrolled.

## What is not done

* No driver for Tesla Optimus: it has no public interface.
* The ROS 2 driver is a skeleton, untested on hardware. Object-level skills need the
  maker's action servers or ones we build (nav2, MoveIt, a grasp policy).
* No real detector: the stand-in reads the simulator's truth. A real one plugs in at
  `Detector`.
* Without containers (`--world robot:<config>`) the safety layer runs in the brain's
  process; with `./hbp` it runs in the robot role, beside it. Either way the robot-side
  deadman and e-stop are what protect people if that process dies; they are required of
  every real driver.
* The robot role runs on the Spark: a robot wired to another machine has no bridge there
  yet.
* The simulated body has no balance or falls of its own, and no depth images.
