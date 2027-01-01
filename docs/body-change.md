# Another body: carrying the self from one body to the next

The plan for the being's body has three stages: it grows up in a simulated human body,
moves to a simulated humanoid robot like Tesla's Optimus (`optimus_like`), and at the end
into a real humanoid robot. Each move must keep **who it is** — its name, its memories,
the people it knows, its self-model, its language, the skills that still apply — and it
must **learn the new body quickly**. This page is how that is done and what was measured.

```bash
python -m brain.embodiment.change_body --checkpoint checkpoints/life.pt \
    --from human_adult --to optimus_like --adapt 200 --measure --points 10,25,50,100 \
    --memory workspace/memory
```

It writes the changed brain (in place — the old file is kept as a checkpoint generation —
or to `--out`), prints what carried, what adapts and what was reset, the adaptation curve
against chance, and the continuity checks. Exit code 0: every check passed; 2: one did
not (said which).

In containers, `./hbp body robot` (or `./hbp setup spark --world robot`) and `./hbp body
house` run it for you on the life's checkpoint, as the life with it stopped, when the life
moves between the house and the robot role ([robot.md](robot.md), "The robot role"): to the
robot's body file, or back to the house's (the robot's too, `optimus_like`, unless your
`--body` or `spark.house_body` says another), with its memory checked (its journal is not told
anything: see "Remembered" below); where the two are the same body there is nothing to change.
`./hbp up` makes the same change first when the body the life is to live in is not the one its
checkpoint records (a life born in the human body before the house's was the robot's), and the
life itself refuses to start in a body its checkpoint does not record. If the change writes
nothing, the life stays where it was; asked for the body it is in already, it writes nothing.

| Piece | Where |
|---|---|
| The body descriptor | `brain/embodiment/bodies.py` |
| Where the brain reads it | `brain/embodiment/scene.py` (the body's token), `brain/regions/motor_cortex.py`, `brain/embodiment/forward.py` (the cerebellum's forward model) |
| `change_body`, `save_changed`, the command line | `brain/embodiment/change_body.py` |
| The adaptation phase and the curve | `brain/embodiment/adaptation.py` |
| A world as another body lives in it | `brain/embodiment/bodied.py` (`BodiedWorld`) |
| The reference world's rooms in a given body | `brain/embodiment/reference.py` (`ReferenceRooms`) |
| Agency and ownership in other rooms | `brain/eval/embodied.py` (`rooms=`) |
| The continuity checks | `brain/eval/body_change.py` |
| Tests | `tests/test_body_change.py` |

## 1. Which body it has: the descriptor

A body is described by the world's body file (`world/bodies/<name>.json`, read by
`world.bodies.load_body`): eye height, reach, speeds, hands, mass, how long its skills
take and how often they fail, a battery. The brain reads 22 numbers of it — the
**descriptor** (`bodies.DESCRIPTOR`), each scaled so the human body reads about 1:

| Entry | From the body file | Scale | human_adult | optimus_like |
|---|---|---|---|---|
| eye_height | `eye_height` | 1.6 m | 1.00 | 1.00 |
| height | `height` | 1.7 m | 1.00 | 1.02 |
| reach | `reach` | 1.1 m | 1.00 | 0.77 |
| walk_speed | `walk_speed` | 1.4 m/s | 1.00 | 0.43 |
| back_speed | `back_speed` | 0.7 m/s | 1.00 | 0.43 |
| strafe_speed | `strafe_speed` | 0.8 m/s | 1.00 | 0.38 |
| turn_rate | `turn_rate` | 2 rad/s | 1.00 | 0.50 |
| gaze_yaw_limit, gaze_pitch_limit | the gaze limits | 1.4, 1.2 rad | 1.00, 1.00 | 0.86, 0.67 |
| hands | `hands` | 2 | 0.5 | 1.0 |
| mass | `mass` | 70 kg | 1.00 | 0.90 |
| hand_payload | `hand_payload` | 25 kg | 1.00 | 0.36 |
| skill_seconds | mean of the timed `skills` (not go/stop) | 2 s | 0 | 1.23 |
| grasp | `grasp.default` | 1 | 1.00 | 0.85 |
| battery, robot | `battery` set; `look`/`kind` a robot | 1 | 0, 0 | 1, 1 |
| sense_vision ... sense_temperature | the senses it has | 1 | vision, hearing, touch, temperature | all six (+ depth, battery) |

The senses are read from the body file's `sensors` section (`world/sensors.py`,
`bodies.senses_of`), so the file decides, not the body's kind. Every body sees, feels
touch and the warmth around it; it hears when it has microphones, senses depth when it
has a depth sensor (`active` or `stereo`; the ideal set's exact depth buffer is the
world's, not a sense), and senses a battery when it has one. So `human_adult` (ideal
sensors) sees, hears, feels touch and warmth; `optimus_like` (a camera with depth,
microphones and a speaker, touch and bumps, battery and temperature) has all six; and
another robot's file with `"depth": {"mode": "none"}` and `"hearing": {"microphones": 0}`
is told it neither senses depth nor hears (its world is not asked for depth, and a change
into it loses hearing as a modality). When `world.bodies` is not installed the brain uses
its own copy of the two bodies (`bodies.KNOWN`, taken from the same files, senses
included; a test checks the two agree whenever the files are there), and a body with no
sensors to read follows its kind.

**Where it goes.** Three places, each through a reading (`scene.BodyInput`) whose weight
starts at **zero** and draws nothing from the random stream:

* **the self's own token** — the scene cortex's proprioceptive token in the workspace
  ("how my body is") also says which body it is. Every region attends over it, and the
  self-system reads the memory it shapes: this is how its self knows which body it has;
* **the motor cortex** — added to the state every head reads (where to aim, how to move,
  which verb), so one motor cortex can learn what each body needs;
* **the cerebellum's forward model** — added to its context, and as a **gain on the
  efference copy**, per command component (`1 + gain(descriptor)`): how much of
  "forward = 1" this body actually does is exactly what differs between bodies.

Zero weights mean a brain made before the descriptor — and every checkpoint written
before it — perceives, acts and predicts exactly as it did, in any body, until it learns
what the body changes (`test_a_brain_made_before_the_descriptor_acts_exactly_as_it_did`).
They are never dead: the descriptor is never all zeros, so whatever reaches the sum
reaches the weight; the efference gain takes gradient from the first step the efference
copy has any weight. `test_the_descriptor_reaches_a_loss_in_either_body` and
`test_no_parameter_is_dead_before_or_after_a_change_of_body` hold that, in the human body
and the robot's. A checkpoint from before the readings existed keeps every optimizer
moment: they are in `checkpoint.ADDED_SINCE`.

In a world, the descriptor comes from the being's body: `Being.body` when given, else the
world's (`bodies.of`: a `BodiedWorld`, or a world exposing `body_spec` / `body`), else the
human body. `Life(..., body="optimus_like")` lives a whole life in it.

## 2. `change_body(payload, old_spec, new_spec)`

What it does to a checkpoint (`brain/embodiment/change_body.py`), and why:

**Carried, byte for byte.** Everything that is not the body — the workspace, the
hippocampus and the episodic store, the self-system, language in both directions,
perception of the world (vision, hearing, the scene's things), choosing, drives, the
connections it formed — and their EMA copies and optimizer moments. Its name
(`<checkpoint>.identity.json`), its autobiography and its life memory (people, lifelog)
are files beside it, and are not touched at all.

**Carried, then adapting** (`adaptation.BODY_SPECIFIC`): the motor cortex, the
cerebellum's forward model (`cerebellum.efference`), and the body's own tokens
(`scene_cortex.proprioception`, `.efference`, `.own_embedding`, `.build`). They are what
maps commands to consequences in a body. They are **kept**, not re-initialised: most of
what a body does is the same kind of thing in the next (turning moves everything it sees
the other way; a held thing moves with it), so the old body's mapping is a far better
start than nothing — measured below as a twenty-fold saving.

**Reset, each for a reason:**

* the optimizer's moments of the body's own parameters (only theirs): they hold the old
  body's gradient statistics, and the new body needs steps sized for its own. Every
  other parameter keeps its moments, re-laid by name — the connections it formed
  included, last in each group as the trainer puts them. (Should the optimizer ever not
  be readable by name, every moment is kept as it was, and the record says so.)
* the motor cortex's exploration (`log_std`) is opened back to a newborn's width where
  it had narrowed: a new body is explored again, as an infant explores.

**Senses follow the body**, through the modalities machinery (`change_modalities`): a
sense the old body had and the new one lacks is lost (its region dropped, said plainly);
one the new body adds that a brain can be made with is gained (built fresh). A sense the
body adds that this brain cannot perceive yet — a depth camera, a battery gauge on a
checkout without them — is recorded as the body's (`senses.body_only`).

**Interoception, by name and meaning.** The world-body channels keep their names in
every body (`energy`, `rest`, `warmth`, `pain`, `health`); what feeds each is the new
body's (`bodies.FEEDS`, as the worlds and the robot bridge feed them, `docs/senses.md`):
a human's `energy` is food, a robot's is its battery charge; `warmth` is the room's
warmth raised by hot actuators, `pain` contact force past a body part's limit (and heat
past 70 °C), `health` falls with an overheated part and once with each fall; `rest` stays
the need to sleep, not a motor's heat. So what it learned — "low energy: go and refill" —
carries by meaning. Where the channel list has a dedicated channel for the new meaning
(`bodies.ALIASES`: `battery` for `energy`, `temperature` for `warmth` — if the senses
work adds them), its untrained columns start as a copy of the old meaning's, in the
thalamic relay and in each interoceptive token's first layer; a channel it has already
learned is never overwritten.

**Remembered.** The checkpoint keeps `body` (the body it is in) and `body_history`
(every change: from, to, when, the step, both descriptors, the differences, what carried,
adapted and reset, senses, interoception, and the adaptation curve once it has run). The
trainer carries both through every later save. Its autobiography gets a `body` episode
**as data** — `body change: a human adult body -> a humanoid robot body (...)` — so its
record shows when and how the body changed. **No ready-made thought goes with it.** Nothing
first-person is written into its autobiography or into the journal its nights learn from:
an earlier version told it, in the journal, "I have a new body ... I am the same; my body is
different, and I am learning how it moves", which was a thought put in its mouth. What it
makes of its new body it learns by living in it (`--journal` is still accepted, and left
untouched).

`save_changed` writes the checkpoint with what lives beside it: the config it loads with
(`config_after`), its name and episodes when written elsewhere, and the body episode in
`<checkpoint>.self.json` — the autobiography's own file, which the trainer reads before
the checkpoint's copy. (A changed payload saved with a plain `torch.save` would lose the
episode at the next load for that reason.) `Body.inhabit(world, name, form=...)` lets
the live loop say the body's title in the self's description of its body.

## 3. Learning the new body: babbling and self-observation

`adaptation.Adaptation` lives short episodes in the **reference world, in the new body**,
several beings side by side, cycling through three rooms (`reference.ReferenceRooms`):

* **company** — body babbling in the kitchen while Ada walks back and forth between the
  table and the counter, picking things up and putting them down: what its commands do,
  seen against what happens without them;
* **mirror** — babbling 1.5 m from the hall mirror; its reflection (an opaque id, as the
  world hides reflections for self-recognition) moves with it;
* **hands** — at the kitchen table: picking things up, carrying them as it moves, putting
  them down, touching itself.

Every 8 ticks it learns once from what it just lived: the forward model predicts, from
the efference copy and the descriptor, how each thing and its own body changed —
efference copy against outcome (`forward.efference_loss`). **Only the body's own
parameters learn** (`adaptation.FORWARD_MODEL`: the forward model, proprioception, the
descriptor's reading); everything else is held, so learning the body cannot cost it who
it is (`test_adaptation_trains_only_the_body`). The motor cortex re-learns what its
commands achieve afterwards, in life, by its actor-critic with exploration re-opened.

The robot body is moved, on a world that does not move it natively, by `BodiedWorld`:
commands scaled by the ratio of speeds (forward 0.43, sideways 0.38, turning 0.5 of the
human body's), the gaze kept within the robot's limits, a verb beyond its 0.85 m reach
refused with the world's own words, eye height set. Skill durations, failures, the
battery and the depth camera are left to the world's own body file (`--body`); a world
that already moves the body is passed through unscaled.

## 4. Measured: agency and ownership drop with the body, and come back

**Since its body sense lost its world's position and heading** ([brain-anatomy.md](brain-anatomy.md#no-built-in-gps)),
body ownership no longer drops with the body. The table below was measured when proprioception
still carried them, so the body's change its forward model predicts held how far its world moved
it and turned it, and that is where the robot's slower gait showed. Measured again on seed 0
(`tests/test_body_change.py`, 3 episodes a measure), before and after the change:

| seed 0 | agency AUROC: human, robot, after 50 steps | ownership ratio: human, robot, after 50 steps | own-body error: human, robot, after 50 steps |
|---|---|---|---|
| with its world's position and heading in its body sense | 0.96, 0.76, 0.95 | 35.0, 6.1, 31.0 | 0.0114, 0.0391, 0.0045 |
| without (now) | 0.96, 0.76, 0.95 | 17.1, 13.2, 24.7 | 0.0032, 0.0033, 0.0023 |

Agency, read from how the things it sees change, drops and recovers as before. Ownership stays far
above its shuffled control (about 1.2) in both bodies, but the robot's body changes little of what
a body senses of itself (its posture, speed, eyes, what it holds and touches), so the forward model
predicts it about as well as the human body's. Where a changed gait shows now is the inner compass:
its learned turning gain and stride no longer predict where things are seen after moving, and it
relearns them (not yet measured as ownership). The test asserts what holds; the table below is the
record of what was measured then.

Tiny brain (`model_dim` 64, text + scene), reference world, seeded. Its forward model
first learns the human body (200 adaptation steps from birth), then the body changes.
Agency is (c) of `brain/eval/embodied.py` — AUROC of its realized agency for changes it
caused against changes Ada caused, **chance 0.5**, with the same score on shuffled
efference copies as the control; body ownership is (d) — another body's next-state error
over its own, **chance 1.0** (the shuffled control sits at 1.0-1.07). "Own-body error"
is the forward model's error on its own next body state. 60-tick episodes per measure
(4 for agency, 3 pairs of identical kitchens for ownership), moved by the measures' own
babbling, with labels — who caused each change — that no training ever sees. Three
seeds (`BRAIN_SLOW_TESTS=1` reruns the drop and the recovery on them,
`test_the_drop_and_recovery_hold_across_seeds`):

Mean over seeds 0-2 (range in brackets):

| | agency AUROC (chance 0.5) | its shuffled control | ownership ratio (chance 1.0) | own-body error |
|---|---|---|---|---|
| newborn, human body (no learning yet) | 0.50 (0.50-0.50) | 0.50 (0.50-0.50) | 1.1 (1.1-1.1) | 0.1801 (0.1775-0.1849) |
| **before**: human body, after 200 steps | 0.96 (0.94-0.98) | 0.58 (0.56-0.61) | 41.1 (23.2-55.4) | 0.0092 (0.0063-0.0137) |
| **robot body, right after the change** | 0.76 (0.75-0.77) | 0.56 (0.52-0.61) | 5.9 (5.4-6.6) | 0.0342 (0.0277-0.0394) |
| robot body, after adapting 10 steps | 0.95 (0.94-0.95) | 0.54 (0.46-0.62) | 17.9 (15.1-19.9) | 0.0069 (0.0061-0.0085) |
| robot body, after adapting 25 steps | 0.95 (0.93-0.96) | 0.60 (0.56-0.64) | 15.9 (14.2-19.2) | 0.0070 (0.0058-0.0079) |
| robot body, after adapting 50 steps | 0.97 (0.96-0.98) | 0.54 (0.50-0.56) | 26.6 (15.9-37.2) | 0.0048 (0.0030-0.0071) |
| robot body, after adapting 100 steps | 0.96 (0.95-0.97) | 0.57 (0.55-0.60) | 25.9 (22.7-28.5) | 0.0045 (0.0038-0.0053) |
| robot body, after adapting 200 steps | 0.95 (0.93-0.97) | 0.60 (0.54-0.65) | 28.3 (22.4-39.4) | 0.0043 (0.0029-0.0051) |
| back in the human body after 200 robot steps, no practice there | 0.90 (0.89-0.91) | 0.58 (0.56-0.61) | 6.4 (6.0-6.7) | 0.0391 (0.0369-0.0409) |
| control: a newborn learning the robot body, 10 steps | 0.92 (0.90-0.94) | 0.52 (0.41-0.64) | 1.1 (1.1-1.1) | 0.0569 (0.0560-0.0584) |
| control: a newborn learning the robot body, 25 steps | 0.91 (0.88-0.95) | 0.59 (0.56-0.62) | 1.5 (1.5-1.6) | 0.0437 (0.0415-0.0466) |
| control: a newborn learning the robot body, 50 steps | 0.91 (0.88-0.95) | 0.39 (0.36-0.44) | 3.0 (2.4-3.7) | 0.0292 (0.0242-0.0347) |
| control: a newborn learning the robot body, 100 steps | 0.95 (0.94-0.96) | 0.59 (0.54-0.67) | 4.6 (3.4-6.3) | 0.0203 (0.0160-0.0253) |
| control: a newborn learning the robot body, 200 steps | 0.95 (0.93-0.97) | 0.61 (0.54-0.66) | 16.6 (13.5-18.6) | 0.0067 (0.0060-0.0076) |

**Read it this way.** The change costs it its body, not its self: right after the move
its forward model over-predicts every movement (the same command now does about half
as much), agency falls by 0.2 AUROC (from 0.96 to 0.76, still above its shuffled control),
body ownership by a factor of 4-10 (41 to 5.9), and the error on its own body rises 2-6
fold. Ten steps of babbling and self-observation (8 ticks each in three rooms: 240
ticks, 48 seconds of the robot's life) bring agency and the error on its own body back to
where they were in the human body, and ownership to 18, rising to 26-28 by 50-200 steps
(41 in the human body, where the three seeds ranged 23-55). A newborn brain learning the
robot body from scratch with the same schedule (the control) needs 200 steps to reach the
ownership and error the moved brain has after 10 — what the old body taught carries,
a twenty-fold saving. (Agency alone is easy: even the newborn is at 0.92 after 10 steps,
because turning moves everything it sees and that is quickly learned.)

**One brain, two bodies.** Back in the human body with no practice there, the moved
brain has lost part of it (agency 0.96 to 0.84-0.86, ownership 18-19 to 11-15, the error on
its body 1.5-2 times what it was): the robot steps overwrote some of the human mapping,
because a brain that has only ever had one body has learned nothing about what the
descriptor's differences mean. Practice in both is what teaches it. The same brains, after
200 human steps and 100 robot steps, practised 200 more steps with the rooms alternating
between the two bodies; then each body was measured. With the descriptor blinded (every body
reads as the human body: an ablation, `test_with_the_descriptor_one_brain_keeps_both_bodies`),
the forward model can only average the two. Measured on today's brain, whose body sense
carries nothing of its world's position or heading:

| descriptor | seed | human body: ownership ratio, own-body error | robot body: ownership ratio, own-body error |
|---|---|---|---|
| read (as built) | 0 | 69.9, 0.0008 | 86.0, 0.0005 |
| read (as built) | 1 | 71.9, 0.0008 | 116.1, 0.0004 |
| blinded: every body reads as human | 0 | 46.1, 0.0011 | 61.2, 0.0008 |
| blinded: every body reads as human | 1 | 57.4, 0.0009 | 64.4, 0.0008 |

With the descriptor it keeps both, each predicted better than when it was its only body
(0.0027-0.0028 then), so one brain can act in either and knows which it is in; blinded, the
summed error over the two bodies is 1.4-1.5 times higher and ownership 20-45 % lower in each
body (agency too is a little lower: 0.93-0.94 against 0.96-0.98). The gap was wider while its
body sense carried its world's position and heading, where the robot's gait showed most:
summed error 2.7-3.1 times higher blinded, ownership 47-54 (human) and 19-26 (robot) read
against 8-20 and 11-19 blinded. What remains is what the descriptor tells it about the body
it senses of itself.

**Continuity.** None of this touches who it is: the adaptation phase trains only the
body's own parameters (`test_adaptation_trains_only_the_body`), so after it, as right
after the change, the continuity checks (`brain/eval/body_change.py`, run by the command
line after every change: `test_the_command_line_keeps_its_name_its_memory_and_its_self`)
find every non-body tensor byte-identical, the autobiography whole plus the new episode,
its name, its people recognised by name and by how they looked, the memory files
untouched, and its self-system's predictions about itself on moments without a world
(confidence, affect, control, the world model's prediction, memory) identical to the bit
— calibrated exactly as before wherever the body plays no part. What dropped and what
recovered (the rows above) is printed with them.

## 5. When the new body is a real robot

The same command does the last move's bookkeeping (`--from optimus_like --to <the real
robot's body file>`): what carries, what adapts, the record, the continuity checks; its
`--adapt` then pre-adapts in simulation to the real robot's figures. The adaptation that
counts happens on the robot itself: `Adaptation(model, cfg, body, rooms=...)` takes any
rooms object whose `company`, `mirror` and `hands` return `(world, being)` — on the robot,
the bridge's world client and the places it is walked to, not rooms built afresh. What
will differ:

* **Real latency.** In simulation an action and its outcome are one 0.2 s tick apart,
  in lockstep. A real body's command reaches the motors tens of milliseconds later, a
  skill takes seconds (`skills` in the body file) and the camera frame that shows its
  result arrives later still. The efference copy must be timestamped and matched to the
  outcome that belongs to it, not the next frame; the forward model then predicts over
  the real delay. Until that is done, agency will read low for reasons that are not the
  body's.
* **Real noise.** Depth and joint readings jitter, detections flicker, a grasp slips.
  The forward model's error has a floor it did not have in simulation, so absolute
  errors are not comparable across the move: compare against the shuffled-efference
  control and chance on the same robot, as the measures here do.
* **No resets.** A simulated room is built fresh for every episode, the body placed
  where the schedule needs it. A real robot is where it is: the adaptation phase runs in
  place, in short sessions (battery and wear), with small-amplitude babbling; the mirror
  is a real mirror someone stands it in front of; "company" is a real person, who has
  consented to it. There is no world truth either: agency on the real robot is scored
  from its own odometry and a person's labelled moves, or not at all, and body ownership
  needs a second body — so the real-robot measures are the shuffled-efference controls
  and the forward model's own error, against the simulated robot's numbers.
* **The safety layer** (the robot bridge, `world/robot/`): every command — babbling
  included — passes through its limits (speed, turn rate, grip force), a deadman that
  stops the body if the brain stalls, and the hardware emergency stop. A command it
  refuses or clips has an outcome the efference copy did not ask for: the bridge says so
  (`Observation.limited`), and that tick is masked out of the efference loss (the life's
  `TickRecord.efference_ok`, the world input `efference_ok`, and the adaptation phase's
  `Lived.ok`), so the forward model does not learn that its commands sometimes do
  nothing.
* **The reality gap.** Whatever the simulated robot taught is a start, not the answer.
  The move to the real robot should drop and recover as the simulated move did — that
  is a prediction, to be measured the same way on the robot — and the record keeps both
  moves in `body_history`.

## 6. With the worlds' bodies and senses

* **The body a world moves.** The reference world (`World(body=...)`, `world.body_spec`),
  the realistic world's client (`body`, the join's), the reference kitchen
  (`Feeding.body_spec`) and the robot bridge (`RobotWorld.body_spec`, its configuration's
  `[body]`) say which body they move, so `bodies.of(world)` gives the being its descriptor
  and `Life(body=...)` does not wrap them in `BodiedWorld`. `live_in_world.py --body`
  (and `run_life.py --body`) hands the body to `Life(body=...)`, wraps a world that cannot
  move it (the fake room), and tells the self which body it is (`Body.inhabit(...,
  form=descriptor.title)`).
* **`BodiedWorld` and `world/skills.py`.** `BodiedWorld`'s scaling (speeds, gaze, reach,
  eye height) uses the same figures (`bodies.load` reads `world.bodies`); skill timing,
  failures, the battery and the sensors' noise are only in the worlds' own body
  (`world/skills.py`, `world/sensing.py`, `skills.gd`), which a world built with the body
  gives and `BodiedWorld` passes through. In a world that cannot move the body, skills stay
  instant and certain. A body with a depth sense asks its world for depth.
* **Senses.** Depth is a modality (`config.KNOWN_MODALITIES`), so a move into a body with
  a depth camera gains it through `change_modalities` (the scene cortex's depth encoder,
  built fresh); a battery gauge stays the body's own (`senses.body_only`). Moments
  without a world are still compared across such a move (`self_predictions` reads the
  streams, not the body's senses). The five world-body channels are fed in a robot body
  as the worlds and the bridge feed them (`docs/senses.md`, "How it is felt"):
  `energy` the battery, `warmth` the room raised by hot actuators, `pain` contact past a
  part's limit and heat past 70 °C, `health` overheating and falls, `rest` the need to
  sleep — `bodies.FEEDS` says the same, and `bodies.ALIASES` remaps a dedicated
  `battery`/`temperature` channel by that meaning.
* The contingency test (b) and the mark test (a) are not in the curve: (b) needs a
  replaying mirror the reference world does not have, and (a) reads a motor policy the
  adaptation phase does not train.
