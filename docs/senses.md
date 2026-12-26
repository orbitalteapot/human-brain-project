# The being's senses, as a robot has them

The being will one day live in a humanoid body like Tesla's Optimus. What it learns in
the simulated house only carries over if the simulation gives it the senses that body
will have, with the errors real sensors make. This page describes every sense, how it
errs, the numbers behind it (and where they come from), what a real robot has to
provide for it, and how each one is felt.

The code:

| | |
|---|---|
| `world/sensors.py` | the `sensors` section of a body spec, the three default sets, and the models (camera, depth, acoustics, touch, battery, temperature); `Feeling` for a real robot |
| `world/sensing.py` | how the reference world (`world/world.py`) uses the models |
| `world/realistic/scripts/sensors.gd` | how the realistic (Godot) world uses them; same numbers, read from `world/realistic/data/sensors.json` |
| `world/realistic/scripts/eyes.gd`, `shaders/camera.gdshader`, `shaders/depth.gdshader`, `shaders/depth_pack.gdshader` | the camera model and the depth sensor in Godot |
| `brain/embodiment/senses.py`, `brain/embodiment/scene.py` | the brain's side: depth-measured distances, the depth encoder |
| `tests/test_robot_senses.py` | the checks |

## Choosing a body's sensors

There are three sets:

* **`ideal`** is the default. It is what both worlds did before API 3: a perfect pinhole
  eye, exact depth if asked for, sound with no room, no battery and no motors. Every
  earlier run, test and checkpoint behaves exactly as it did.
* **`current`** is the body the being has now (a 1.7 m humanoid with a square 90° eye)
  with the sensors a hobby robot of that size would carry: a consumer camera, an
  active-stereo depth module like a RealSense D435, two microphones, a small speaker, a
  1 kWh battery.
* **`optimus_like`** follows what Tesla has said about Optimus. Where Tesla has said
  nothing, the numbers are estimates, marked as such below.

How to pick one:

```python
World(sensors="optimus_like")                         # the reference world: every being
world.set_sensors("Ada", "current"); world.set_depth("Ada")
RealisticWorld(url, view_size=448, depth=True, sensors="optimus_like")   # either world, over the socket
```

```
godot --path world/realistic -- --server --sensors optimus_like
```

A join message can also carry `"sensors"`, either as a name or as a sensors section.
A body file (`world/bodies/*.json`) carries a `sensors` section with `base` naming the
set it changes, for example `{"base": "optimus_like", "hearing": {"microphones": 2}}`;
`BodySpec.sensor_spec()` gives it, with the body's own battery. **That is the default:**
a being that joins in a body (`--body`, a join's `"body"`) has its body file's sensors,
unless the world (`--sensors`, `World(sensors=...)`) or its join chose others. A body
with ideal sensors and no battery (`human_adult`) gets none of this machinery.
`sensor_spec()` reads any of these forms. After changing the defaults, run
`python -m world.sensors --write-godot` to refresh the realistic world's copy (a test
checks that the copy is current).

## The contract (API 3, additive)

| Field | What it is |
|---|---|
| `Observation.depth`, `depth_size` | Depth aligned pixel for pixel with the view: little-endian uint16 millimetres along the optical axis, where 0 means no reading. It is sent as one binary frame right after the view, and only to a body that joined with `"depth": true` (the message then says `"depth": true`). |
| `Observation.camera` | The eye's calibration: square field of view (radians), lens distortion `k1` and `k2`, stereo baseline, and depth range. It is empty for the old 90° pinhole eye. |
| `Body.contacts` | Each `Contact(part, other, kind, force, impact)` since the last observation. `kind` is `touch`, `grip`, `bump`, `support` or `press`. Forces are in newtons: `force` is the steady force, `impact` the peak of a collision. |
| `Body.battery`, `charging` | The state of charge (0..1) and whether it is charging. A body without a battery reads 1.0 and not charging. |
| `Body.temperatures`, `faults` | Actuator temperatures in °C by part (`legs`, `arms`, `battery`), and faults such as `"arms overheated"`. |
| `Heard.delay`, `Sound.delay` | How long the sound took to arrive: the straight path, or the way round through an open door when a wall is in the way. |
| `Observation.limited` | A robot's safety layer refused or clipped what was asked this tick (the bridge only; for learning, never perceived; absent from the wire when false). |

Clients that ask for none of this get exactly the old protocol. An old world ignores a
new client's requests.

## The senses

### 1. The camera

**The model** (`CameraModel`, `camera.gdshader`). The world first renders a wider
pinhole view. The camera model then turns it into what a sensor delivers, in this
order:

1. Lens: radial distortion (Brown–Conrady `k1`, `k2`) and vignetting.
2. Auto-exposure that lags. It aims at a mean sRGB level `ae_target` with time constant
   `ae_time_constant_s`. It lengthens the exposure up to `exposure_max_s`, then raises
   the analog gain up to `max_gain`. So walking from a dark room into a bright one
   blinds the camera for a moment, and a dark room gives a noisy, slower picture.
3. Motion blur: while the head turns, the image smears by the turn rate × exposure
   time × focal length (in pixels).
4. Photon (shot) noise and read noise, in electrons. With `full_well_e` electrons at
   saturation and `read_noise_e` of read noise, the noise is
   `σ = sqrt(signal·FW + read²)/FW · gain`.
5. Gray-world white balance with its own lag (`awb_time_constant_s`) and a slow random
   drift (`awb_drift`).
6. sRGB gamma and 8-bit quantization.

The view the brain gets is square, cut from the middle of the sensor. Its field of view
is the narrower of the sensor's two (`square_fov`).

**How sharp.** The eye renders at the brain's `image_size` (`live_in_world.py`:
`view_size = max(image_size, 64)`), in every world and on the robot: **448 × 448** at the
presets that borrow vision (16 GB and up, the Spark's), 112 × 112 at the grown-senses ones
(6-12 GB, `cpu`). DINOv2 reads the 448-pixel frame as 32 × 32 patches of 14 pixels and
pools them 4 × 4 to the brain's 8 × 8 grid of scene tokens, where at 224 pixels it read
16 × 16 pooled 2 × 2: the brain, its parameters and its 64 scene tokens a frame are the
same, each token now pooled from four times the pixels (`brain/regions/frozen.py`:
`vision_pool_for`; `Config.vision_grid` is the grid, and the pool follows the image).
DINOv2's checkpoints carry a 37 × 37 position table (518 px, the size their training
ended at); `transformers` interpolates it to the frame's grid on every forward, so 448 px
is nearer what it was trained at than 224 was. The grown senses keep 112: their frame
encoder runs over every patch on the coordinator, and four times the patches is not
free for it. A finer grid, 16 × 16 at 448 px, is something a brain may grow into, never a
preset's default ([hardware.md](hardware.md), "Sharper sight as growth").

What changed with 448, measured here (4-core CPU, one thread):

| | 224 × 224 | 448 × 448 |
|---|---|---|
| the reference world's tick with a view (`scripts/bench.py world`) | 4.5 ms | 16.3 ms |
| a view facing the hall mirror (two passes, `world/eyes.py`) | 9.7 ms | 30.9 ms |
| Godot's eye, Xvfb + llvmpipe (software GL, `bench.py godot --godot-view N`), an act | 126 ms | 354 ms |
| DINOv2-B (a random model of its shape), one frame | 46.3 GFLOP, 355 ms | 213.8 GFLOP, 1.57 s |
| DINOv2-L, one frame | 162.0 GFLOP, 1.32 s | 723.6 GFLOP, 5.94 s |
| a view on the wire, RGB | 150 KB | 602 KB |
| the accelerated infancy's step (tiny brain, 2 beings x 4 ticks, a tiny DINOv2 here) | 0.56 s | 1.02 s |

The reference world's masks of the mirror and the window glass at 448, taken 2 × 2, are
its masks at 224 pixel for pixel (`tests/test_world.py`); what a world *says* it sees
(things, faces, the mirror's marks: `MARK_SIGHT` and the reading distances are in metres)
does not depend on the size, so no test of sight changed its meaning. Software GL in
Godot is slower than real time at 448 (354 ms an act against the tick's 200); the world
PC's GPU draws a 448 view in a few milliseconds.

**Each frame is encoded once.** A tick's window is its newest frame and the seven before
it, which the last tick's window held too. The feature sources now remember the features
of the frames they were just asked for, by the frames' bytes (`brain/regions/sources.py`:
`FrameMemo`), and ask the hosts only for frames they have not seen: at 448 px a live tick
sends 1.2 MB and one DINOv2 forward instead of 9.6 MB and eight, a relived stretch of 16
ticks 23 frames a row instead of 128. So DINOv2-L at 448 asks of the GPU PC about 3.6
TFLOP a second for a live being (5 new frames), and 0.9 s of a ~50 TFLOPS card for an
accelerated step of 4 beings x 16 ticks — less than 224 px cost before the memo
(8 frames a tick).

`Lens.project(bearing, elevation)` gives the pixel a direction lands on through the same
lens. The brain uses it to read depth for each thing it sees.

| | `current` | `optimus_like` | source |
|---|---|---|---|
| sensor | 640×640, 90° | 1280×960, 100° horizontal (83.6° square view) | Optimus: Tesla says it sees with the same camera-first vision as its cars [1][2]. The cars' HW3 cameras are 1280×960 (onsemi AR0136, 3.75 µm); HW4 is about 5 MP [3]. The field of view is an **estimate**. |
| distortion k1, k2 | −0.05, 0 | −0.22, 0.05 | **estimate** (typical of a ~100° lens) |
| vignetting | 0.15 | 0.3 | **estimate** |
| exposure | 0.1 ms–33 ms, gain ≤ 8 | 0.05 ms–28 ms (36 fps), gain ≤ 16 | **estimate** |
| auto-exposure τ | 0.5 s | 0.6 s | **estimate** |
| full well, read noise | 6000 e⁻, 4 e⁻ | 9000 e⁻, 3 e⁻ | **estimate** (3.75 µm-class pixels) |
| white balance τ, drift | 1.5 s, 0.01/√s | 2 s, 0.015/√s | **estimate** |
| stereo baseline | none | 0.065 m | **estimate** (two head cameras are reported but unconfirmed [4]) |

**What a real robot must provide:** RGB frames from the head camera (or a rectified
pair); its intrinsics (field of view, and distortion if the frames are not rectified);
and the head pose when each frame was taken. If the frames are rectified, send
`k1 = k2 = 0` in `Observation.camera`.

**Faces.** Beside each person it sees, the observation says where their face is in the
view when it is turned towards the camera (`Seen.face`, API 3, additive): the worlds from
where the head is, a robot from its detector's face box checked against the depth (a face
whose depth is much nearer than the person is hidden). The life crops the view there for
its people memory ([region-parallel.md](region-parallel.md), "Faces"). At 448 pixels and
about 90 degrees a face is some 49 pixels across at a metre, 20 at 2.5 m and 12 at 4 m
(at 224: 25, 10 and 6, which was too small to look at): the face cue is only as good as
that. The face is cropped from the eye's own frame — on a robot whose camera is sharper
than the view, from the camera's own square (`Observation.full_view`, in the bridge's
process only) — and the crop resized to DINOv2's input as DINOv2 itself would.

### 2. Depth

**The model** (`DepthModel`, `depth.gdshader`). Depth is aligned with the colour frame:
it is rendered from the same pose and field of view and warped through the same lens.
The following goes wrong with it, as with real sensors:

* **Noise that grows with distance.** For a projector (active stereo, structured light,
  time of flight) it is `σ = σ0 + a·z + b·z²`. For passive stereo it adds
  `σ = z²·σ_d/(f·B)`, where `f` is the focal length in the sensor's own pixels, `B` the
  baseline and `σ_d` the matching error in pixels. Readings are quantized to 1 mm.
* **Holes**:
  * at depth edges (where the jump to a neighbour exceeds `edge_threshold`; the "flying
    pixels" of real sensors);
  * on dark surfaces, which absorb the projector's light or give stereo no signal;
  * on saturated highlights and mirrors;
  * on window glass (otherwise the sensor reads what is behind the glass);
  * for stereo only, on textureless surfaces (blank walls);
  * at random (`dropout`).
* **A range**: nothing below `min_m` or above `max_m`.

Mode `stereo` is the Optimus case. Tesla emphasises cameras and has shown no depth
sensor, so depth would come from its two head cameras. Mode `active` is a depth camera.
Mode `ideal` is the old exact depth buffer, and `none` means no depth sense.

| | `current` (active, D435-like) | `optimus_like` (stereo) | source |
|---|---|---|---|
| range | 0.2–10 m | 0.25–12 m | D435: min-Z 0.105 m at its finest mode [5]; the rest are **estimates** |
| noise | 1 mm + 0.1 %·z + 0.25 %·z² (≈1.5 cm at 2 m) | 2 mm + z²·0.15 px/(f·0.065 m) (≈2 cm at 2 m at 1280 px) | D435: ≤2 % RMS error up to 2 m [5]; stereo: **estimate** |
| holes: edges / dark / shiny / glass / textureless / random | 0.6 / 0.5 / 0.6 / 0.7 / – / 0.5 % | 0.7 / 0.8 / 0.7 / 0.3 / 0.4 / 1 % | **estimates** |

In Godot, a second camera renders the same view. A screen quad reads its depth buffer,
the scene's colours (for dark and saturated pixels), the window panes and the mirrors,
and writes the noisy reading as a robust coarse/fine code in the range 0.4..1.
`depth_pack.gdshader` then writes it through the lens as uint16 millimetres, two pixels
per texel, so the bytes captured are the wire format. Renderers differ in whether they
convert linear to sRGB on output; a calibration code in the blue channel tells, and
`eyes.gd` pre-compensates from the first frame on.

**What a real robot must provide:** a depth frame registered to the colour frame (a
depth camera's "aligned to colour" stream, or a stereo or monocular depth network's
output), in metres, with no-reading pixels as 0 or NaN. `world.sensors.depth_for_view`
crops and pools it to the square view as the contract expects, taking the nearest
reading per cell.

### 3. Hearing, and its own voice

**The model** (`heard_sound`, and `AudioPath` in `sensors.gd` for the owner's live voice):

* **Reverberation per room.** Sabine's `RT60 = 0.161·V/(S·α)` from the room's size and
  a furnished home's mean absorption `α = 0.25`. A 2×8 m hall comes out at about
  0.3 s, a living room at about 0.4 s. Outdoors there is almost none. The reverberant
  field is as loud everywhere in a room as the direct sound is at the critical distance
  `0.057·sqrt(V/RT60)`.
* **Distance and walls.** Spreading follows 1/r. Partitions lose 35 dB (wall), 20 dB
  (closed door) and 28 dB (window). When a wall is in the way, the sound also comes
  round through an open door: later (the longer path, `Arrival.delay_s`), 6 dB down by
  diffraction. The next room's reverberation is only the share that gets through the
  door, `sqrt(S_door/A_room)`.
* **Noise.** A home's noise floor (35 dBA), the microphones' own noise, and its own
  motors while it moves or acts and its fan when hot. These are levels relative to
  conversational speech (60 dB at 1 m, ANSI S3.5 "normal" [6]).
* **Its own voice.** Its speech leaves its head (`mouth_drop_m` below the eyes), at the
  speaker's level, and comes back through its own microphones (`mic_distance_m`, with
  the matching delay).
* **Its own body noise.** Its motors and fan are heard as `Sound("motors" | "fan")` at
  distance 0.

The words people say travel as text, as before (`Heard`). Their loudness keeps the
worlds' old rule so that people's conversations are unchanged; with acoustics on,
`Heard.delay` gives the path. The owner's real voice (PCM from the visit client) goes
through the full model in the realistic world as a stream: the delay line and the
reverberator carry from chunk to chunk, so the stream keeps its length.

| | `current` | `optimus_like` | source |
|---|---|---|---|
| microphones | 2, 0.15 m apart | 4, 0.12 m apart | **estimate** (Optimus speaks and listens; nothing has been published) |
| self noise | 30 dBA | 29 dBA | MEMS microphones with 64–65 dB SNR: **estimate** |
| motor noise at full walk, at its ears | 55 dB | 58 dB | **estimate** |
| fan when warm | 35 dB | 40 dB | **estimate** |
| speaker level at 1 m | 62 dB | 65 dB | **estimate** |

**What a real robot must provide:** PCM from the head microphones (16 kHz mono or an
array), and a way to play PCM or text through its speaker. On a real robot the room's
acoustics and its own motor noise are already in the sound; nothing is simulated.

### 4. Touch and bumps

**The model.**

* **Impact force** follows the spring model of ISO/TS 15066: `F = v·sqrt(k·m)`, where
  `k` is the body part's stiffness and `m` the moving mass that meets the obstacle.
  Walking into a wall at 1.4 m/s gives about 1100 N on the torso; at 0.25 m/s it is
  about 200 N.
* **When contact turns into pain** follows ISO/TS 15066's body-region limits, as
  commonly reproduced: face 65 N, skull 130 N, chest 140 N, hands 140 N, upper arm
  150 N, back 210 N, legs 220 N. A transient impact may reach twice the limit before
  it hurts. Below the limit a contact is felt as **touch**. Above it, **pain** is
  `0.05 + 0.12·log2(F/limit)` (at most 0.8). The standard's own numbers are partly
  provisional, and pain thresholds vary between people [7][8].
* **Holding something** is a `grip` contact on the right hand at twice the force that
  friction needs (`m·g/(2μ)`, μ = 0.5), at most the hand's strongest grip.
* **A crushed grip**: bumping into something while holding a thing presses it into the
  hand. That is a `press` on the hand and can hurt.
* **Other contacts**: someone touching it is a gentle `touch` on the arm (5 N). Sitting
  or lying is `support`. A fall is a `bump` on the back at the speed of a 1 m drop.
* **Staged contacts**: `press(name, part, force, impact)` lets a scenario or a
  researcher's protocol push or squeeze it. Godot has the same as the admin message
  `press`.

Bodies with the `ideal` sensors still report contacts. Their pain keeps the old fixed
amounts (a bump 0.05–0.2, a fall 0.35).

| | `current` | `optimus_like` | source |
|---|---|---|---|
| body mass / moving mass | 45 / 15 kg | 63 / 25 kg | Optimus Gen 1 73 kg, Gen 2 10 kg lighter [1][9]; moving mass is an **estimate** |
| grip | ≤ 60 N | ≤ 150 N | Gen 2 hands: 11 DoF, tactile sensing on every finger [9]; force is an **estimate** |

**What a real robot must provide:** contact forces per link (tactile skin, a bumper,
fingertip sensors, or estimates from joint torques), what was touched if known, and
whether the contact was expected (a hand closing on what it grasps).

### 5. The battery, and the charger

**The model** (`RobotBody`):

* **Drain.** In a body whose file has a battery (`optimus_like`), the body file's: its
  capacity, and its draw for what the body is doing (`BodySpec.watts(activity,
  carrying)`; the activity from `Skills.activity`: asleep 30 W, lying 60, sitting 100,
  standing 150, manipulating 250, walking 500, plus 10 W a kilogram held) — one battery
  model for the body file, both worlds and the bridge (`docs/body.md`). Otherwise (a
  sensor set with a battery in a body without one) the senses' own figures: idle (or
  asleep) + walking × speed + carrying × kg + an arm at work. The charge falls by
  power × time / capacity.
* **The charger.** A Seen thing `charger`, fixed to the floor. The reference world puts
  it by the bedroom's north wall when the first body with a battery joins, so a house
  without such a body is unchanged. Standing still within `dock_m` of it charges the
  battery (it slows above 80 %). Going there is a skill.
* **Events**: "you are charging", "your battery is full", "your battery is low"; and
  "you don't eat: you charge" when it tries to eat (it is refused at once).
* **Running out.** At 2 % it shuts down: it falls asleep where it is. If it is not on
  the charger, someone carries it there after 10 minutes, and it starts up again once
  charged.

| | `current` | `optimus_like` | source |
|---|---|---|---|
| capacity, voltage | 1 kWh, 48 V | 2.3 kWh, 52 V | Optimus: Tesla, AI Day 2022 [1][10] |
| idle / walking | 60 / +300 W | 100 / +400 W (≈500 W walking) | Optimus: about 100 W sitting idle, about 500 W walking briskly [10] |
| carrying, acting, charging | 8 W/kg, 60 W, 500 W | 10 W/kg, 120 W, 1 kW | **estimates** |

That is about 4.6 h of walking or about 23 h idle for `optimus_like`, comparable to
the worlds' food energy (about 18 h awake).

**What a real robot must provide:** the state of charge, whether it is charging, and
the position of its dock as a thing its perception can see.

### 6. Temperature and faults

**The model.** Each actuator group (`legs`, `arms`, `battery`) is a first-order thermal
mass. It is heated by a share of the power it draws, cooled to the air around it through
resistance `R`, with time constant `R·C`. The air is the warmth the body feels there
(22 °C at the worlds' warmth 0.5, 40 °C a unit); in the garden of a world with a date it
is the real air there and then (`world/seasons.py`: Oslo's normals, −4.7 °C on a January
night, 22 °C on a July afternoon; `RobotBody.update(air_c=...)`, `sensors.gd` alike), so
its motors cool in the frost (indoors the house is kept warm). Then:

* At a full walk the legs settle at about 40 K above the room after 15–20 minutes.
* At 50 °C it is felt as warm.
* At 70 °C it hurts.
* At 85 °C the part **overheats**: a fault, derated until it cools below 60 °C:
  overheated legs walk at half speed (a `go_to` walk too), overheated arms neither grasp
  nor put down ("your arms are overheated: let them cool down").
* A fall is a fault as well.

Thermal parameters for both sets are **estimates**.

**What a real robot must provide:** motor and board temperatures, the faults its
controller reports, and the room's temperature if it measures it.

## How it is felt (interoception)

No channel was added. The brain's channels already carry all of it:

| Channel | What a robot body feeds it |
|---|---|
| `energy` (and the need **hunger**) | The battery's charge. A body with a battery is hungry for power, not food: eating changes nothing for it. |
| `warmth` (and **cold**/**heat**) | The room's warmth (as before), plus `0.35 × (hottest − 50 °C)/(70 − 50)` for hot actuators. Too hot (> 0.85) harms health, as before. |
| `pain` | Contacts past a part's limit (the touch model), and heat past 70 °C (up to 0.8). It decays with the worlds' 90 s time constant. |
| `health` (and **injury**) | An overheated part costs 0.3 per hour while it lasts. A fall costs 0.05 once. The worlds' own rules (starving, cold, strong pain) still apply. |
| `rest` (and **fatigue**) | Unchanged: the need to sleep, from time awake. A motor's heat is not tiredness. |
| proprioception `touching` | Every contact's other side, as an id in `Body.touching`. |

The welfare monitor's rule for ending a session (pain ≥ 0.6 for 30 s) is reachable by
sustained heat or crushing. It is not reachable by ordinary bumps: a full-speed
collision is about 0.3 and decays.

## The brain's side

* **Distances from depth.** With a depth image, `Perceiver` reads each thing's distance
  from it rather than from the world's exact number. It projects the thing's direction
  through the lens (`Observation.camera`), takes the nearest surface in a small window
  (the 25th percentile of the readings), and converts depth along the axis to
  straight-line distance. A thing whose pixels are all holes keeps its last measured
  distance; failing that, it keeps the world's. A reflection keeps the world's distance,
  which a depth sensor cannot measure. `Perceiver(use_depth=False)` turns this off.
* **The `depth` modality** (`--modalities text,scene,depth`; it needs `scene`). A small
  convolutional encoder (`scene_cortex.depth`) reads a `depth_size`² (default 32) image.
  The image has two channels, nearness `1/(1+z)` and where there is a reading, each cell
  the nearest reading in it. The encoder makes one token per quarter of the view, added
  after the body's two scene tokens. They are trained like every scene token: by the
  world model predicting the next workspace (its EMA target perceives the same depth),
  and through the motor cortex. A brain without the modality has no such module.
  Gaining or losing it on a checkpoint is handled by `change_modalities`: the encoder is
  built fresh or dropped, and the change is reported to the owner.
* **Training targets.** The efference model's `change` targets still use the world's
  distances. They are training signals and never inputs.

## A real robot (the bridge, `world/robot/`)

The bridge's `Sensing` maps onto the contract like this:

| `Sensing` field | Contract field |
|---|---|
| `camera.depth` | `Observation.depth` via `world.sensors.depth_for_view(depth, view_size)`; `depth_size = view_size` |
| `camera.hfov`/`vfov`, and distortion if the frames are not rectified | `Observation.camera` (`fov`: the square crop's field of view = min(hfov, vfov) for a centred crop; `k1`/`k2` 0 if rectified) |
| `contacts` | `Body.contacts`: `Contact(part=world.sensors.part_of(link), other=<tracker id>, kind="grip" if expected else "touch" (or "bump" for a bumper or an impact), force=force)`. Every `other` also goes in `Body.touching`. |
| `battery`, `charging` | `Body.battery`, `Body.charging` |
| `temperatures`, `faults` | `Body.temperatures`, `Body.faults` |
| `battery`, `temperatures`, `contacts`, `faults`, `ambient` | `Body.energy`/`warmth`/`pain`/`health`, from `world.sensors.Feeling(spec).feel(...)`, so a real body is felt exactly as the simulated one with the same spec |
| `rest` | Not taken from motor heat. It stays the need to sleep, as in the worlds (the bridge keeps it from time awake and asleep, `world.body.Needs`). |
| a fall (`posture` becomes `fallen`) | the fault `fell`, felt once: health −0.05 |

`RobotWorld.from_config(path, depth=..., sensors=...)` (and `RobotWorld(..., depth=,
sensors=, body=)`) asks for depth and names the sensors; by default they are the body
file's (the driver's body: the simulated robot's `body` in `sim.toml`, `optimus_like`; or
`[body] name` for a driver that does not say). A tick on which
the safety layer refused a command or clipped its walk says so in `Observation.limited`
(never perceived): the embodiment objective leaves that tick out of the efference loss,
so the forward model does not learn that its commands sometimes do nothing.

## Sources

1. Tesla AI Day 2022 (30 September 2022), as reported: 2.3 kWh 52 V pack in the torso,
   cameras and no lidar, 73 kg. For example
   [Tesla Oracle](https://www.teslaoracle.com/?p=27282) and
   [The Motley Fool](https://www.fool.com/investing/2022/10/04/tesla-ai-day-optimus-robot).
2. Optimus training moved to camera-first vision, as for the cars:
   [eWeek](https://www.eweek.com/news/tesla-optimus-robot-training/).
3. Tesla HW3 cameras 1280×960 (onsemi AR0136, 3.75 µm); HW4 about 5 MP:
   [Not a Tesla App](https://www.notateslaapp.com/news/1564/teslas-hw3-and-hw4-cameras-comparing-the-differences-in-quality-and-hardware),
   [Electrek](https://electrek.co/2025/12/02/tesla-new-camera-upgrade-casting-more-doubt-full-self-driving-promises/).
4. Head cameras with binocular vision (unverified retailer report):
   [teslaacessories.com](https://www.teslaacessories.com/nl/blogs/news/from-stage-prop-to-factory-floor-optimus-gen-3-begins-real-work-at-giga-texas).
5. Intel RealSense D435: ≤2 % RMS depth error up to 2 m; minimum Z 0.105 m:
   [RealSense support](https://support.realsenseai.com/hc/en-us/articles/360059129453-Depth-accuracy-for-Intel-RealSense-D400-Series-Cameras),
   [product brief](https://simplecore.intel.com/realsensehub/wp-content/uploads/sites/63/D435_Series_ProductBrief_010718.pdf).
6. ANSI S3.5 speech levels: normal vocal effort about 60 dB(A) at 1 m.
7. ISO/TS 15066:2016 body model and limits (face 65 N, hands 140 N, …), as reproduced
   in [arXiv:2009.01036](https://arxiv.org/pdf/2009.01036) and
   [NIST](https://www.nist.gov/document/head-toe-biomechanical-thresholds-protect-robot-operators-against-injuries).
8. Limits partly provisional; pain thresholds vary between people:
   [DGUV FP-430](https://www.dguv.de/projektdatenbank/0430/ab_18.12.2019_fp430_englisch.pdf),
   [Frontiers in Robotics and AI 2024](https://doi.org/10.3389/frobt.2024.1374999).
9. Optimus Gen 2 (December 2023): 10 kg lighter, 30 % faster walking, 11-DoF hands with
   tactile sensing on every finger, 2-DoF neck, foot force/torque sensing:
   [Notebookcheck](https://www.notebookcheck.net/Tesla-outs-faster-Optimus-Gen-2-humanoid-robot-with-new-hands-and-foot-force-sensing.782872.0.html),
   [The Robot Report](https://www.therobotreport.com/tesla-demonstrates-optimus-gen-2-dexterity-recalls-2m-vehicles/).
10. Optimus power: about 100 W sitting idle, about 500 W walking briskly (AI Day 2022),
    as reported by [Teslarati](https://www.teslarati.com/tesla-production-optimus-bot-specs-price)
    and [Not a Tesla App](https://www.notateslaapp.com/news/1000/everything-we-know-about-optimus-the-tesla-robot).
