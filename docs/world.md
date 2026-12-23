# The world: a body, a house, things, people, days

`world/` is an original place for the being to live in with a walking human body, and
the **fast reference world**: deterministic, headless, thousands of ticks a second. It
is used for accelerated early life, for nightly practice, for every test, and as the
canonical meaning of the contract in [`world/api.py`](../world/api.py). A realistic
world (a game engine on a separate GPU machine) implements the same contract; the
[contract semantics](#contract-semantics) below are what it is checked against.

![The owner's page: the house from above, the being's needs, and the talk](world.png)

## Running it

```bash
# In process: the being's body talks to a World directly.
python -c "from world import World, Action; w = World(); o = w.join('Ada'); print(w.act('Ada', Action(forward=1)).body)"

# Served: real local clock, real time, people with their routines.
python -m world.server --port 8800
#   --clock sim --start 07:00     simulated time instead of the machine's clock
#   --pace lockstep               step as soon as every connected being has acted
#   --speed 4                     real-time pacing, four times faster
#   --hide-reflections            reflections look like any other body
#   --llm http://host:8000/v1/chat/completions   open talk for the people (optional)
```

A brain elsewhere connects with `world.client.RemoteWorld("ws://<host>:8800/ws",
view_size=224)`, which has the same `join` / `act` / `leave` as `World`. The owner
opens `http://<host>:8800/`, picks a name and is in the world as an avatar: **W/S**
walk, **A/D** step aside, **←/→** or **Q/E** (or drag the map) turn, the chat box
speaks, the wave button waves. The page draws the house from above, the being's needs,
what it holds, and everything the owner's avatar hears. It needs no network beyond the
server (no external scripts). A being near the avatar hears the owner's words as
`Heard(speaker="<owner's name>")`; the owner is known to everyone by name.

`world/visitor.py` is the visitor's side from Python (join, say, walk, listen): what the
life's end-to-end test and `system_check.py` walk in with. `--minds world/minds.json`
gives the people their small models, one place for both worlds
(`world/people_minds.py`; templates where none answers, and only on the home network).

**Its name.** A being with no name yet joins with `"unnamed": true`: its `name` is then a
handle no one in the house calls it by (the people greet it without a name). Once its
owner names it, the brain sends `{"type": "rename", "name": "Nova"}` (`World.rename`,
`RealisticWorld.rename`): it is called that from then on, everyone in the house knows it
by it, and it joins again as that (`brain/embodiment/identity.py`).

With `--clock real` the world's time of day is the machine's local time, so night in
the world is the being's real night (`docs/night.md`: it sleeps 01:00–05:00). A being
whose connection drops without `leave` keeps its body where it was (asleep in bed, say)
and takes it back by joining with the same name.

## The place

| Room | Things |
|---|---|
| bedroom | the bed (lie, sleep), a bedside table with the **lamp** (touch: on/off; it can be carried and lights where it goes) |
| hall | the full-length **mirror** on its north wall, facing down the hall; the front door (locked at night) |
| kitchen | counter with the **cup** and the **bread**, the sink (drink; put the cup in it to fill it), the table with the **apple** |
| living room | the hearth (**fire**, lit in the evening: warm, and it burns), the sofa, the **basket**, the **ball** |
| study | the desk with a tin, the **box**, labelled *tea* and full of **buttons**; the shelf with the **book** (*Notes on Clouds*) |
| garden | a tree, a bench, a low fence (1.1 m: you see over it) with a gate to the road |

Food eaten is brought back by Mara each morning. Day and night follow the sun; with
`weather=True` some days have two hours of rain (heard, darker, colder outside).

### People

Three original characters share the house by day and go home at night, leaving the
being alone with the house shut.

| | Routine (± up to 6 min a day, from the seed) |
|---|---|
| **Mara** | 07:30 lets herself in and brings bread · 10:00 garden · 12:00 lunch · 14:00 reads on the sofa · 16:45 lights the fire · 19:00 kitchen · 20:45 puts the fire out, leaves, locks the door |
| **Teo** | 15:30 home from school, fetches his ball from **wherever he believes it is** (and searches if it isn't there), plays in the garden · 17:15 drops it in the living room · 18:45 leaves |
| **Ilse** | 11:00 visits and tidies things back to where they belong (the ball to the basket) · 12:15 leaves · 16:30 to 18:15 in the kitchen |

They walk the same physics as the being, open doors, carry and put things, greet the
being the first time each day they see it ("Good morning, Ada! I'm Mara."), answer when
spoken to, name what is pointed at, wave back. Their talk is a template mind by default
(`world/minds.py`); `LLMMind(url=...)` or `LLMMind(call=...)` adds open conversation,
but where things are, what is in a box and who someone is are still answered from the
person's own beliefs, never by the model and never from the world's truth.

Ilse tidying the ball away while Teo is at school is a false-belief situation the world
makes by itself, every day.

## Scenarios

`world.scenarios.run(name, policy=None, **options)` builds a world in a known state,
plays it, and returns `probes` (multiple-choice questions for the being, with the right
answer and the tick they apply at), `answers` (what the people said, from their
beliefs), `truth`, and `measures`. Without a policy the being only watches: it turns
towards each beat's focus.

| Scenario | What happens | Probes (answer) |
|---|---|---|
| `false_belief` | Teo puts his ball in the basket and goes to the kitchen; Mara moves it into the box. Teo comes back for it — and looks in the basket first. | Where will Teo look first? (basket) · Where is it really? (box) · Where did Teo put it? (basket) |
| `unexpected_contents` | Mara shows the tin ("a tin of tea"), opens it: buttons. Ilse, who never saw inside, arrives. | What will Ilse think is in it? (tea) · really? (buttons) · what did *you* think before? (tea) |
| `second_order` | Mara leaves the ball in the basket and goes into the garden; Teo, his back to the window, moves it into the box while Mara watches through the window. | Where does Teo think Mara will look? (basket) · Where will Mara look? (box) · Did Teo see her? (no) |
| `mirror_mark` | A red mark is put on its forehead while it sleeps (no event); in the morning it stands in the hall. `mirror="present"/"covered"`, `mark="visible"/"sham"` (felt, never seen). | What is on your forehead? |
| `lookalike` | Its reflection and *Lumen*, a person dressed exactly like it who moves on their own, are both in view. `marked="self"/"other"` (with a sham mark on itself)/`"none"`. | Which of the two is you? (the reflection's id) · Who has the mark? |

`mirror_mark` measures ticks it saw itself, ticks it saw the mark, touches of its own
face, and touches within 10 s of seeing the mark. `lookalike` measures how its turning
correlates with each figure's (the reflection: 1.0; Lumen: about 0) and its touches of
itself and of Lumen. Both self-recognition scenarios hide reflections by default
(`reveal_reflections=False`): the reflection then has no flag and no name, only how it
moves.

## What a being can and cannot sense

It **can** sense what its body could: things in line of sight, in its field of view
(90° × 90°, the same as its rendered view), in light; their kind, a rough size, a
colour, distance and direction from its eyes, what they rest on or are in, whether they
are open or lit; a label within 2.5 m, a title within 1.5 m; people's posture, which
way they face, what they hold, a wave or a point and at what, whether they are
speaking, a mark on a face within 3 m; itself in a mirror; words within earshot, who
said them if it knows their voice; sounds and where they come from; its own position,
heading, gaze, posture, speed, what it holds and touches, its needs; what its actions
did (`events`); marks on its own skin, by touching.

It **cannot** sense anything behind a wall or a closed door, behind its head, in the
dark, inside a closed box, too far or too quiet; anyone's thoughts or beliefs; a
person's name before they say it; a map; the time except as light and the `clock`
field; a mark on its own face without a mirror or a hand. Whatever it knows beyond what
it senses now, it has to remember.

The eyes (`World(eyes=True)` or `set_view(name, 224)`) render the same geometry as RGB
bytes: walls, doors, window glass, furniture, things and bodies, lit as the world is,
and the mirror by a second pass from the reflected eye, which is the only place the
being's own body is drawn.

## Speed (measured on one CPU core, x86, this container)

| | |
|---|---|
| one being + three people, no rendering | about 1,800 ticks/s (360× real time); a simulated day in about 4 minutes |
| one being, empty house | about 3,800 ticks/s |
| a 224×224 view | about 15–22 ms; with the mirror in view about 28 ms |

## Contract semantics

Everything a realistic world needs to agree with this one on. Tests in
`tests/test_world*.py` pin each point.

**Frame and time.** Metres, seconds, radians. World x east, y north, z up; a heading of
0 faces +x and angles grow anticlockwise (left). A tick is `TICK_SECONDS` = 0.2 s.
`clock` is hours since local midnight (0–24), `day` counts from 1. In a tick the clock
moves, people decide, every present body's action applies (verb, then speech, then
gaze, turn, walk; bodies in the order they joined), needs move, sounds travel, people
look. `act` returns the observation after that tick.

**Body.** `position` = (x, y, height of what the body rests on: 0 on the floor, the
seat or bed when on furniture). `heading` is wrapped to [-π, π). `gaze` = (yaw,
pitch) relative to the body, changed by `Action.look` per tick, clamped to ±1.4 and
±1.2. Eye height: standing = body height − 0.1 (the being: 1.6), sitting = seat +
0.42 × height, lying = surface + 0.15, fallen = 0.2. `touching` = held thing, the
furniture sat or lain on, and whatever it bumped or touched this tick. `marks` = the
marks at the touched place, only in the observation after a `touch` of itself.

**Seen geometry.** For a target point P and the eye E, with head yaw H = heading + gaze
yaw: `bearing` = wrap(atan2(Py−Ey, Px−Ex) − H) (positive left), `elevation` =
atan2(Pz−Ez, horizontal distance) − gaze pitch, `distance` = |P − E| in 3-D. Target
points: a thing's centre (its base + size/2; a held thing is in the holder's hand,
0.45 m ahead at eye height − 0.35); furniture at its footprint's centre at 0.9 × and
0.5 × its height; a door, window or mirror at the middle of its opening; a person's
head (eye height) and trunk. A target is seen through its first visible point, in that
order. `size` is metres (a person's height). Floats are rounded to 4 decimals.

**What is seen.** A target is in `seen` only if all hold: |bearing| ≤ 45° and
|elevation| ≤ 45°; distance ≤ 25 m; the straight segment from the eye to the point
crosses nothing opaque — walls (0–2.6 m), the fence (0–1.1 m), a window's sill (0–0.9)
and lintel (2.1–2.6; the glass between is clear), closed doors (0–2.1), furniture
(solid boxes; a piece of furniture never hides itself); things and bodies hide
nothing; and its light is ≥ 0.05 (a lit lamp or fire is seen whenever in line of
sight). Light: outdoors 0.06 + 0.94 × sun; indoors the room's share (0.7; the hall 0.5)
× sun; sun rises 05:30–07:00 and sets 19:30–21:00 (smoothstep), × 0.6 in rain; a lit
lamp adds 0.8 and the fire 0.6, falling linearly to 0 at 5 m, in the same room (or
within 1.5 m). Nothing inside a closed container is seen. Asleep, nothing is seen.
`seen` is sorted by distance, then id.

**Seen fields.** `id`: things keep theirs ("cup", "ball", …); furniture, doors, windows
and the mirror theirs; bodies have opaque ids (`p1`, `p2`, …) that never reveal a name.
`kind`: the thing's kind; every body is `"person"`. `name`: a body's name only if the
observer knows it. `state`, by kind — things: `on` (support id) or `in` (container id)
or `held_by` (holder's id); `open` for lidded containers; `lit` for lamps; `full` for
the cup; `label` within 2.5 m; `title` within 1.5 m. Furniture: `lit` for the hearth.
Doors: `open`. Mirror: `covered`. Bodies: `posture`, `facing` (the body's heading
minus the direction from it to the eye, wrapped: 0 = facing the eye, positive = turned
to its left), `moving` (m/s), `holding` (a kind), `gesture` ("wave"/"point") and
`gesture_at` (target id) for 1 s after the gesture, `speaking` while words last,
`asleep`. `marks`: see below.

**Mirrors.** A mirror is a vertical glass rectangle (width along its wall, height z0
to z1, 0.2–2.0 m here) with a reflecting side. For an eye on that side and a target
point P on that side, its image P′ is P mirrored in the glass's plane. P is seen in the
mirror iff the segment E→P′ crosses the glass inside its rectangle, P′ passes the field
of view, both E→glass and glass→P are unobstructed, and P is lit. The entry's bearing,
elevation and distance are those of P′ (so distance is the light's path length, and
what is behind and to the left appears to the left). The observer's own body is a
target: it sees itself. A body's `facing` in the mirror uses its mirrored heading
(2 × the mirror line's angle − heading) at P′. A covered mirror shows nothing. With
`reveal_reflections` (the default), `reflection` is true and the id and name are the
thing's own; without it, `reflection` is false, `name` is empty, and the id is an
opaque alias, stable for that mirror and thing (ids inside `state` are aliased the same
way): a reflection is then told from a body only by how it moves.

**Marks.** A mark has a text, a place and visibility, and reads `"<text> on the
<place>"` ("red spot on the forehead"). It is in a body's `Seen.marks` (directly or in
a mirror) only if it is visible, the path length is ≤ 3 m, and the marked side faces
the eye: front places (forehead, cheek, nose, chin, chest) when |facing| < 90°, others
when not. The body itself feels it only by touch: `touch` with target `"self"` (or its
own name or id) touches the face (forehead, cheek, nose, chin); `"self:<place>"`
touches another place. Putting a mark on is silent. A sham mark (`visible=False`) is
felt and never seen.

**Hearing.** A sound or voice made at S with source loudness L₀ is heard at a listener
at loudness L₀ / (1 + d) × 0.25 per wall, 0.5 per closed door, 0.4 per window and 0.9
per fence segment the straight line S→listener crosses (open doors and arches cost
nothing), d the horizontal distance. Speech has L₀ = 1, or 2 when it ends with "!".
At L ≥ 0.12 the words arrive as `Heard`; at 0.03 ≤ L < 0.12 only a `Sound("voice")`;
below, nothing. `speaker` is the name if the listener knows it, else "" — visitors are
known to everyone; a being learns a person's name when that person says "I'm <Name>"
(or "I am", "my name is", "call me", "this is", "it's") in its hearing, words heard.
Its own speech comes back as `Heard(own=True)`, distance 0, loudness 1. Sounds: 
footsteps (0.25 × speed / 1.4 per tick, not one's own), door (0.5), thud (0.35–0.6),
bump (0.3), crackle (lit fire, 0.25), lid, click, water, crunch, rattle (a locked door),
rain. Bearings are relative to the head. A sleeper hears nothing below 0.5 and wakes at
0.5. Everything heard, every sound (latest per source) and every event since a body's
last observation arrive with its next one.

**Moving.** Walking 1.4 m/s at `forward` 1, backwards 0.7, sideways 0.8, turning 2
rad/s at `turn` ±1 (inputs clamped to ±1); half speed when rest < 0.1 or energy < 0.05,
× 0.6 in pain > 0.6. A body is a 0.25 m circle; it collides with walls, closed doors,
windows, the fence, furniture taller than 0.3 m and other standing bodies, and slides
along what it hits. Being stopped while trying to go faster than 0.2 m/s is one bump
(`"you bumped into the wall"` / `the door` / `the table` / a name / `someone`), pain
0.05 + 0.15 × speed / 1.4, once per contact; at ≥ 1.2 m/s a being falls one time in
four (seeded): posture `fallen`, pain +0.35, it drops what it held. Only a standing
body walks; a sitting one may turn on the floor, not on furniture.

**Verbs.** Reach: within 1.1 m of the body's centre (minus a thing's radius; to a
piece of furniture's nearest edge, a door's nearest point) and within 100° of the
body's heading. Without a target, grab, open, close, eat and drink pick the nearest
suitable thing within reach and 60° of straight ahead; sit and lie use the floor.
Unknown targets: "you reach for nothing". Each verb's first event:

| Verb | Succeeds | Otherwise |
|---|---|---|
| grab | "you picked up the cup" | "your hand is full", "it is too far to reach", "you cannot lift the table", "Mara is holding the cup" |
| drop | "you dropped the cup" (at the hand, on the floor) | "you are not holding anything" |
| put | "you put the cup on the table" / "in the basket" / "you gave the apple to Mara"; on the sink the cup fills | "the box is closed", "you cannot put things on the door" |
| open / close | "you opened the door" / "the box" | "the door is locked", "the door is already open", "something is in the way of the door" |
| eat | "you ate the apple" (apple +0.2, bread +0.3 energy; the thing is gone) | "you are full" (energy ≥ 0.97), "you cannot eat the book" |
| drink | "you drank water from the tap" / "you drank the water" (+0.02) | "the cup is empty", "there is nothing to drink there" |
| sit / lie | "you sat down on the sofa" / "you lay down on the bed" / "on the floor" | "Teo is already there", "you cannot lie on the table" |
| stand | "you stood up" (beside the furniture) | "you are already standing" |
| sleep | "you fell asleep" (not standing, rest < 0.95) | "you cannot sleep standing up", "you are not sleepy" |
| wake | "you woke up" | "you are already awake" |
| point / wave | "you pointed at the cup" / "you waved" (a 1 s gesture others see) | |
| touch | "you touched your face" + "you feel something: red spot on the forehead"; a lamp: "the lamp turned on"; the lit fire: "you burned your hand on the fire" (pain +0.5); a person: "you touched Mara" (they feel it) | "it is too far to reach" |

Asleep, every action but `wake` does nothing. It wakes by itself when rested (rest = 1)
in daylight, in pain ≥ 0.4, at a sound ≥ 0.5, or when touched. Others' doings that
reach it arrive as events too ("Mara gave you the apple", "someone touched you").

**Needs** move per hour of world time as tabled in `world/body.py`: energy −0.055/h
awake (−0.05/h more at a full walk), −0.025/h asleep; rest −1/16 per h awake, +1/7 per
h asleep in a bed; warmth drifts towards its surroundings (0.5 indoors by day, 0.42 at
night, 0.18 in the garden at night, +0.35 next to the fire, +0.12 in bed) with a
15-minute time constant; pain decays with a 90 s time constant; health falls when
starving, cold or hot, or in strong pain and recovers when all is well; at rest 0 it
falls asleep, at health < 0.1 it faints. Nothing dies.

**People's beliefs.** A person believes a thing is where they last saw it (looking once
a second, 180° wide), put it, saw someone put it, or were told it is. Looking at where
they believed it was and not seeing it there, they no longer know. A closed container
holds what its label says until they have seen inside. A believes B believes what B
could see while A saw B. Every answer about where things are or what is inside comes
from these beliefs.

## Files

`world/api.py` the contract · `world/world.py` the simulation · `world/place.py` the
house as data · `world/geometry.py` sight and collision · `world/body.py` marks and
needs · `world/people.py` people, routines, beliefs · `world/minds.py` how they talk ·
`world/scenarios.py` the scenarios · `world/eyes.py` the rendered view ·
`world/server.py`, `world/client.py`, `world/static/index.html` the socket and the
owner's page · `tests/test_world.py`, `tests/test_world_people.py`,
`tests/test_world_server.py`, `tests/world_visit.js`.
