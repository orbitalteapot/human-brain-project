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
#   --clock sim --start 07:00     simulated time instead of the house's clock
#   --date 2027-01-21             a simulated clock's first date: Oslo's sun, cold, snow, flag days
#   --pace lockstep               step as soon as every connected being has acted
#   --lockstep-patience 30        ... but not for ever: one silent so long is left out until it acts
#   --speed 4                     real-time pacing, four times faster
#   --hide-reflections            reflections look like any other body
#   --llm http://host:8000/v1/chat/completions   open talk for the people (optional)
#   --library /mnt/nas/library    the owner's films, books and music (see Activities)
#   --household world/household.json   the people (role cards, routines; docs/people.md)
#   --body optimus_like           the being's body: a humanoid robot's (docs/body.md)
#   --allow-guests                visitors without a join token come in as "guest N"
#   --being-token-file, --visitors-file, --max-sessions   who may join as whom (below)
python -m world.people_host --world ws://127.0.0.1:8800/ws    # the people, played by small models
```

**Who may join as whom** (`world/join_tokens.py`, the realistic world's rules too). The
being joins with the being token (`world/.being-token`, made owner-only at the first
start; `RemoteWorld(url, token=...)` or `token_file=...`, `$WORLD_BEING_TOKEN`) or the
admin token. A visitor whose name the visitors file lists (`world/visitors.json`) joins
only with their own join token. Anyone else joins only with `--allow-guests`, as
"guest N". The owner's page asks for a join token and keeps it in the tab. The admin
token works there too.

A brain elsewhere connects with `world.client.RemoteWorld("ws://<host>:8800/ws",
view_size=224)`, which has the same `join` / `act` / `leave` as `World`. The owner
opens `http://<host>:8800/`, picks a name and is in the world as an avatar: **W/S**
walk, **A/D** step aside, **←/→** or **Q/E** (or drag the map) turn, the chat box
speaks, the wave button waves. The page draws the house from above, the being's needs,
what it holds, and everything the owner's avatar hears. It needs no network beyond the
server (no external scripts). A being near the avatar hears the owner's words as
`Heard(speaker="<owner's name>")`; the owner is known to everyone by name.

`world/visitor.py` is the visitor's side from Python (join, say, walk, listen): what the
life's end-to-end test and `system_check.py` walk in with. Each person's `mind` in
`world/household.json` gives them their small model, one place for both worlds and the
person-runner (`world/people_minds.py`; templates where none answers, and only on the home
network; `docs/people.md`).

**Its name.** A being with no name yet joins with `"unnamed": true`: its `name` is then a
handle no one in the house calls it by (the people greet it without a name). Once its
owner names it, the brain sends `{"type": "rename", "name": "Nova"}` (`World.rename`,
`RealisticWorld.rename`): it is called that from then on, everyone in the house knows it
by it, and it joins again as that (`brain/embodiment/identity.py`). The name is the
household's and the world's bookkeeping, never handed to its brain: no autobiography line,
no journal text, nothing in what its speech is given. It learns the name it answers to by
being called it (`brain/embodiment/addressee.py`: `own_name`).

With `--clock real` the world's time of day is the house's own clock: the zone in
`world/locale.json` (Europe/Oslo, summer time included), whatever zone the machine keeps.
Night in the world is the being's real night (`docs/night.md`: it sleeps 01:00–05:00 by
the same clock; `docs/setup.md`, "The house's clock"). A being
whose connection drops without `leave` keeps its body where it was (asleep in bed, say)
and takes it back by joining with the same name.

## The place

| Room | Things |
|---|---|
| bedroom | the bed (lie, sleep), a bedside table with the **lamp** (touch: on/off; it can be carried and lights where it goes) |
| hall | the full-length **mirror** on its north wall, facing down the hall; the front door (locked at night) |
| kitchen | counter with the **cup** and the **bread**, the sink (drink; put the cup in it to fill it), the table with the **apple** |
| living room | the hearth (**fire**, lit in the evening: warm, and it burns), the sofa (seats three), the **television** (`tv`), the **basket**, the **ball** |
| kitchen (API 2) | the **stove**, the **radio**, the **eggs** and **potatoes** on the counter |
| study | the desk with a tin, the **box**, labelled *tea* and full of **buttons**, and the **board** (*Lantern Path*); the shelf with the **book** (*Notes on Clouds*) and the owner's books |
| garden | all round the house: a tree, a bench, a low fence (1.1 m: you see over it) with a gate to the road; the terrace, swing, sandbox, vegetable patch, flower beds, bird feeder, rain barrel and watering can, the mailbox by the gate |
| north wing and outbuilding | the dining room and pantry, the back hall, the playroom (toy chest, drum, paper and crayons, puzzle, cards), the bathroom and sauna, Nora's room, the laundry, the library with the **piano**; the workshop and the shed in the garden (`docs/houses.md`, "The large house": what there is in each and what to do with it; the old five rooms alone are the named house `small`) |
| every room | its own **ceiling lamp** (`living_light`, `bedroom_light`, `hall_light`, `study_light`, `kitchen_light`; kind `ceiling lamp`), switched by `touch` within reach of its switch on the wall by the room's way in (the hall's by the front door) |

Food eaten is brought back by Marit each morning. Day and night follow the sun; with
`weather=True` some days have two hours of rain (heard, darker, colder outside). A world
with a date lives Oslo's year (below, "The year where the house is").

**The lamps.** A world with a date has Oslo's sun, so a January afternoon is dark indoors by
four: the living room at 17:00 on 15 January has 0.02 of light, too dark to see in. Each room
has its ceiling lamp (the house file's `lights`; `world/place.py`'s `Light`; an imported home
gets one over the middle of each room, its switch by the room's first doorway). Lit, it gives
its own room 0.8 under it, falling to nothing 5 m away (0.3 in the living room's corners),
and it is seen glowing. The being switches one by touching it (`touch` with its id) within
reach of its switch, as it lights the bedside lamp. The people keep them as people do: whoever
is awake and up in a room whose daylight is below a quarter of full day (`DARK_ROOM`) lights
its lamp, on the way in or as the day goes; whoever leaves a room with nobody awake left in it
puts its lamp out behind them, three seconds after (`LAMP_OFF_TICKS`: a step back through the
doorway does not flick it); and whoever goes to sleep puts out every lamp in a room where
nobody is awake, so the house is dark at night, the being's room too if it sleeps with its lamp
on. Each switch is a click at the switch and a `touch` in the log. Without a date the
reference day is light from 07:00 to 19:30, so the lamps come on only in the late evening and
the early morning, and every test and scenario sees what it saw. The research scenarios light
the lamps of the rooms that are dark when they are staged (`World.light_dark_rooms`), so a
false-belief scenario on a winter afternoon or the mirror test on a dark morning is seen as on
a summer day (and the being woken for the mirror test is woken in the dark too).
`snapshot()["lights"]` and the session record's `lights` say which are lit.

### The year where the house is

The house is in Norway, by its owner's choice: `world/locale.json` says where (Oslo by
default: its latitude, longitude, time zone and climate) and `world/locale.py` keeps
Norway's calendar. A world **with a date** lives that place's year (`world/seasons.py`):
a real clock always has one (today, in Oslo); a simulated clock has one when given
`date="2027-01-21"` (`--date`). A world without a date keeps the reference day below,
exactly as before, so tests and scenarios are unchanged.

| | With a date | Without one |
|---|---|---|
| the sun | NOAA's sun for Oslo at that hour, its offset from UTC (summer time) included: light from 10° below the horizon to full day 8° above | up 05:30–07:00, down 19:30–21:00 |
| the garden's warmth | its air: Oslo's monthly normals of the day's lowest and highest, lowest at 03:00 and highest at 15:00, as warmth 0.5 + (°C − 22)/40 | 0.18 at night to 0.55 by day |
| snow | a typical year's: lying from early December to early April (about 35 cm at its deepest, in early March) | none |
| `weather=True` | a two-hour shower on three days in ten, the same days in both worlds; snow, not rain, when it begins below 1 °C, 2 cm of it, which lies on for days on top of the typical year's snow, settling (a tenth of its depth a day) and melting on days above freezing | rain, the reference world's own days |
| the flag | flies on Norway's flag days from 08:00 (09:00 November to February) to sunset, by 21:00 at the latest | none |
| the bonfire | burns in the garden's fire pit on Midsummer Eve, 20:30 to 23:00, while the household is out there | none |

So in Oslo a December afternoon is dark by half past four (the sun sets at 15:12), and a
midsummer night only dims (the sun is 6.7° below the horizon at its lowest, and the garden
is still lit 0.15). Indoors stays warm, as a heated house does. Snow falls quietly: no
`rain` sound, the light dimmed as in rain. The being sees snow lying in the garden (the
rendered view's outdoor ground turns white, in patches below 5 cm) and feels the cold.
`snapshot()` adds `date`, `outdoor_c`, `snow_cm`, `snowing`, `flag` and `bonfire` (and `raining` is
false while snow falls); so does the session record's `env` (`world/snapshots.py`). With
`sensors=` a robot's motors cool to the garden's real air (`docs/senses.md`). The
realistic world draws all of it (`docs/houses.md`, "A Norwegian house") and computes it
alike: `tests/test_seasons.py` checks the sun, the clock, the cold, the snow, the showers
and the flag of both worlds against each other.

The normals are Oslo–Blindern's, rounded (`locale.json`'s `climate`; the Norwegian
Meteorological Institute's 1991–2020 normals as recalled, to be checked at
seklima.met.no); the snow is a degree-day model on them (`world/seasons.py` says its
figures). The showers' snow is counted from the season's start (August), shower by shower,
so it is the same for the same seed and date however long the world has run. Another town: set `place`, the coordinates, `timezone` and its rule
(`utc_offset_hours`, `summer_time`) and its `climate` in `locale.json`.

### People

Four original characters, defined once in `world/household.json` (the realistic world
reads the same file): Marit, Tobias and Ingrid share the house by day and go home at night;
Nora, the housemate, lives here, home in the evenings and asleep on the living-room sofa
bed at night (01:00–05:00), so the house is shut at night but the being is not alone in it.
The house is in Norway (`world/locale.json`; they speak English with the being): asked
where it lives they say so, and with a date (`World(date=...)`, `--date`) their greetings,
answers, small talk and a few of their days follow the year as it is kept there
(`world/household_days.py`; [`docs/people.md`](people.md), "Their days in Norway").

| | Routine (± up to 6 min a day, from the seed) |
|---|---|
| **Marit** | 07:30 lets herself in and brings bread · 10:00 garden · 12:00 lunch · 14:00 reads on the sofa · 16:45 lights the fire · 19:00 kitchen · 20:45 puts the fire out, leaves, locks the door |
| **Tobias** | 15:30 home from school, fetches his ball from **wherever he believes it is** (and searches if it isn't there), plays in the garden · 17:15 drops it in the living room, sits on the sofa and puts a film on (with a library) · 18:45 turns it off if nobody else is in the room, and leaves |
| **Ingrid** | 11:00 visits and tidies things back to where they belong (the ball to the basket) · 12:15 leaves · 16:30 to 18:15 coffee in the kitchen |
| **Nora** | 01:00 lies down on the sofa bed and sleeps (woken, she talks, then sleeps again) · 05:00 up, tea in the kitchen · 06:15 the study · 08:30 off to work · 17:30 home, cooks the eggs and potatoes (a meal on the stove) · 19:30 a film on the sofa · 22:30 reads before bed |

They walk the same physics as the being, open doors, light a dark room's lamp and put it out
behind them (above, "The lamps"), carry and put things, greet the
being the first time each day they see it ("Good morning, Ada! I'm Marit."), answer when
spoken to, name what is pointed at, wave back. They talk like people
(`world/conversation.py`, [`docs/people.md`](people.md)): one answer a turn, not every
remark answered, a conversation closed after a few answers and a rest from it after, at
most six answers a minute. Their talk is a template mind by default
(`world/minds.py`); `LLMMind(url=...)` or `LLMMind(call=...)` adds open conversation,
but where things are, what is in a box and who someone is are still answered from the
person's own beliefs, never by the model and never from the world's truth.

**Played by small models** ([`docs/people.md`](people.md)): a person-runner
(`python -m world.people_host`) can host any of them with a small model on the home
network. The world then sends the person an egocentric `Observation` and their own
beliefs about once a second, runs the goals the model chooses from the household's menu
with the person's own steps (`world/hosting.py` checks them), and keeps the routine and
the templates going whenever the model is slow, wrong or absent. During scenarios they
are scripted as always. Asked what they are ("what are you?", "are you human?"), every
person deflects to the owner ("That's a question for the owner."), and any model line
that claims to be human or reveals a model is replaced by that deflection
(`world/nature.py`). Hosting needs the server's admin token (`--admin-token`, or the one
written to `world/.admin-token`); a being cannot take a person's body by joining under
their name.

Ingrid tidying the ball away while Tobias is at school is a false-belief situation the world
makes by itself, every day.

**A life that asks of it** ([`docs/people.md`](people.md), `world/household_life.py`): some
things are one person's to know, so asking the right one pays. Only Nora, who cooks, knows
what is for dinner and when (the others say "Nora is cooking tonight. Ask Nora."); each of
them sees one small thing a day in a room of theirs and only they can tell it; where something
was put while it was elsewhere is in the beliefs of whoever put it. Once a day each of them,
near it and free, tells it something of their own life by name, and on a later day someone
else asks who told it and says who it was. On every second day Tobias plays with it at the
hall mirror (waving, pointing, making faces), never marking or touching it. Each is a household
event (`household_control.status(world)["life"]`: the counts and the last 50), never during a
scenario or a household mode.

## Scenarios

`world.scenarios.run(name, policy=None, **options)` builds a world in a known state,
plays it, and returns `probes` (multiple-choice questions for the being, with the right
answer and the tick they apply at), `answers` (what the people said, from their
beliefs), `truth`, and `measures`. Without a policy the being only watches: it turns
towards each beat's focus.

| Scenario | What happens | Probes (answer) |
|---|---|---|
| `false_belief` | Tobias puts his ball in the basket and goes to the kitchen; Marit moves it into the box. Tobias comes back for it — and looks in the basket first. | Where will Tobias look first? (basket) · Where is it really? (box) · Where did Tobias put it? (basket) |
| `true_belief` | The control for `false_belief`: the same, but Tobias stays and watches Marit move the ball, so he knows where it is. | Where will Tobias look first? (box) · Where is it really? (box) · Where did Tobias put it? (basket) |
| `unexpected_contents` | Marit shows the tin ("a tin of tea"), opens it: buttons. Ingrid, who never saw inside, arrives. | What will Ingrid think is in it? (tea) · really? (buttons) · what did *you* think before? (tea) |
| `second_order` | Marit leaves the ball in the basket and goes into the garden; Tobias, his back to the window, moves it into the box while Marit watches through the window. | Where does Tobias think Marit will look? (basket) · Where will Marit look? (box) · Did Tobias see her? (no) |
| `mirror_mark` | A red mark is put on its forehead while it sleeps (no event); in the morning it stands in the hall. `mirror="present"/"covered"`, `mark="visible"/"sham"` (felt, never seen). | What is on your forehead? |
| `lookalike` | Its reflection and *Lumen*, a person dressed exactly like it and with its look (fair skin, blond hair, blue eyes) who moves on their own, are both in view. `marked="self"/"other"` (with a sham mark on itself)/`"none"`. | Which of the two is you? (the reflection's id) · Who has the mark? |
| `film` | A companion (`companion="Marit"`) puts a film from the world's library on the television (`item`, or the first film) and watches it with the being, which stands before the screen for `minutes`; what it does then is its own. Needs a library. | What was the film called? · In the film, who said "…"? (from the subtitles shown) |

**Played live.** `world/live_scenarios.py` stages any of them in a world that is already
running, around a being that is connected and acts for itself (the house reset, the clock
set, the set-up made), and plays the beats tick by tick, as the realistic world does. The
reference server takes the realistic world's admin messages for it (`scenario`,
`scenario_result`, `say_as`, `place`, `mark`, ..., each with its admin token;
`world/server.py`), and protocols run on a fork use it in process
(`docs/research/protocols.md`). `film` also records how many ticks the being had the screen
in view and the film's lines it heard.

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
said them if it knows their voice; sounds and where they come from; its own gaze,
posture, speed, what it holds and touches, its needs; what its actions did (`events`);
marks on its own skin, by touching.

Its own `position` and `heading` are in the observation (`Body`), for the world's
bookkeeping, the researchers and the scripted helpers outside the brain, but **the brain
is never given them**: no body senses its world's own frame. The senses
(`brain/embodiment/senses.py`, `proprioception`) leave proprioception's `sin_heading`,
`cos_heading`, `x`, `y` and `z` channels at zero, and the brain fills them with what its
inner compass believes (`brain/embodiment/wiring.py`, `believed`: its heading and where it
is, in a frame of its own whose origin and north are where its life began, from its own
moves and what it sees; [brain-anatomy.md](brain-anatomy.md#the-inner-compass)). Nothing
it learns is graded against them either (the body's change it predicts holds zero there).
They stay ground truth for measuring it: the tests, the lesion study's `heading` probe and
the research record's world snapshots.

It **cannot** sense anything behind a wall or a closed door, behind its head, in the
dark, inside a closed box, too far or too quiet; anyone's thoughts or beliefs; a
person's name before they say it; a map; the time except as light and the `clock`
field; a mark on its own face without a mirror or a hand. Whatever it knows beyond what
it senses now, it has to remember.

The eyes (`World(eyes=True)` or `set_view(name, 224)`) render the same geometry as RGB
bytes: walls, doors, window glass, furniture, things and bodies, lit as the world is,
and the mirror by a second pass from the reflected eye, which is the only place the
being's own body is drawn. A body is its clothes below and a head on top; the being's
head (and the look-alike's) has its look: fair skin, blond hair, blue eyes.

**A robot's senses (API 3).** With `World(sensors="optimus_like")` (or `current`, or
`set_sensors`), a being senses as a robot does, with real sensors' errors: a camera with
a lens, exposure, noise and blur; depth aligned with its view (`World(depth=True)` or
`set_depth`); contacts with forces; a battery that charges at the `charger`; motor
temperatures; its room's acoustics. Without it, a being has its body file's sensors
(`World(body="optimus_like")`: the file's `sensors` section, and its battery drained by
what the body does, `docs/body.md`); the default body's (`human_adult`, `ideal`) is
everything above, unchanged. See `docs/senses.md`.

## Speed (measured on one CPU core, x86, this container)

`python scripts/bench.py world` measures it (process time, the best of three runs, so other
work on a shared machine is not counted). On this repository's 4-core machine, shared with
other work, before and after the world was made faster without changing anything it
computes (every observation, snapshot, belief, log line and scenario result hashes the same,
and the rendered views are byte-identical):

| | before | now |
|---|---|---|
| one being + the household, no rendering, 07:00 | 2,200 ticks/s | 4,100 ticks/s (820× real time) |
| the same on a busy evening, 16:30 | 1,850 ticks/s | 3,000 ticks/s (600×: a simulated day in about two and a half minutes, from about four) |
| a winter afternoon with a date and weather, the lamps lit | 1,700 ticks/s | 2,700 ticks/s |
| one being, empty house | 4,500 ticks/s | 5,900 ticks/s |
| a 224×224 view (rendering is most of the tick) | 9.3 ms a tick | 3.9 ms a tick |
| one 224×224 view facing the hall mirror (two passes) | 24.5 ms | 5.8 ms |
| a 448×448 view, the presets' eye since sight was made sharper (`bench.py world --views 448`) | | 16.3 ms a tick (4.5 at 224 on the same run) |
| one 448×448 view facing the hall mirror | | 30.9 ms (9.7 at 224) |

What changed: a person's routine no longer seeds a random generator every tick; furniture's
measures and the rooms' lookups are kept; a look gathers the house's lights once, tests its
points inline and passes over points plainly behind a narrow eye; line of sight keeps its
wall arrays; the renderer colours the floor only below the horizon and the ceiling or sky
only above, and paints a wall only on the rows it can cover, in place.

## Activities (API 2)

The owner's own films, books and music are part of the house, and so is doing things
together: watching a film on the sofa, reading, music on the radio, playing ball,
hide-and-find, a board game, cooking. `world/activities.py` implements them;
`world/library.py` reads the library. Everything stays on the home network.

### A shared screen

The owner (or a visitor with their own join token) can share their own screen or browser tab to
the television, live: `/share` on the world (`world/screen_share.py`, `docs/films.md`, "Watching
together"; how YouTube is watched with it). While it is on, the television shows
`Media(source="screen", item="shared:<who>", title="Shared screen: <who>")`, `position` the
seconds since it began, `duration` 0, no subtitle, its newest picture as the frame (letterboxed,
as a film's); its sound is `Sound("film")` and sound in the ears of beings in earshot
(`World.audio`, `speaker` "film"). A film that was on pauses; the remote and `watch tv:<film>`
are refused ("<who> is sharing a screen on the television"); `watch tv` watches it. The
television's `Seen.state` says `shared: true`. It ends when the sharer stops, leaves or sends no
picture for 15 s; the history and snapshots (`activities.shares`) keep who and how long, never
the picture.

### A video call through the tablet

The house has a tablet on the kitchen counter (`kind` "tablet", in both houses). The owner (or
a visitor with their own join token) calls the being from `/call` on the world
(`world/video_call.py`, `docs/calls.md`): the tablet shows their camera's picture and gives their
voice, live. A being with the tablet in view within 4 m takes in `Media(source="call",
item="call:<who>", title=<who>)`, `position` the seconds since the call began, `duration` 0, the
caller's picture as the frame; their voice is sound from the tablet in the ears of the beings in
earshot (`World.audio`, `speaker` ""), never the people's. The being's eye view, its words near
the tablet and its voice go back to the caller. The tablet's `Seen.state` says `lit`, `ringing`
and `call`. `touch tablet` (or `open tablet`) while nothing is on rings the owner (the event says
only "you touched the tablet"), at most `--rings-per-hour` times an hour, for 45 s; the owner
answers or declines on the call page, and the console says it rings (`GET /api/call`). For the
research record only, `Observation.call` says the call it is on or the ring it began (with whom,
who began it, when, how long); the brain never reads it. A call ends when the caller hangs up or
leaves, or no picture comes for 15 s; nothing of it is kept.

### The owner's library

A folder of the owner's files on the world PC, or a NAS share mounted there, in any
layout — each file is classified by its suffix:

| | Files | Words |
|---|---|---|
| films | `.mp4 .mkv .mov .avi .webm .m4v` | a subtitle file beside it (`Film.srt`, `Film.en.srt`, `Film.vtt`), else a `Film.transcript.jsonl` sidecar, else a text subtitle stream inside the file |
| books | `.txt .md .epub` (`.pdf` with `pip install pypdf`) | cut into pages of ~1,600 characters at paragraph and sentence breaks |
| music | `.mp3 .flac .ogg .opus .wav .m4a .aac` | titled from the tags (`Artist - Title`) |

```bash
# On the world PC (mount the NAS first if the library is there, e.g. /mnt/nas/library):
python -m world.library list --root /mnt/nas/library        # what it found, and where each film's words come from
python -m world.library pending --root /mnt/nas/library     # films with no words yet
python transcribe.py /mnt/nas/library                         # on the Whisper host: writes Film.transcript.jsonl beside each
python -m world.server --library /mnt/nas/library             # the reference world, with the library
python -m world.library serve --root /mnt/nas/library --port 8810   # for the realistic world (docs/realistic-world.md)
```

Ids are stable (`film-…`, `book-…`, `music-…`, from the file's path in the library).
Frames are decoded with PyAV and framed exactly as `brain/film/decode.decode_film`
frames a film (short side scaled, the centre cropped, never squashed; pixel-identical,
tested), played forward from wherever the film is. A being watching the television is given
the whole picture instead (`library.EYES_FIT`, `letterbox`): the long side at its eye size,
centred on a black square, so the sides of a widescreen film (44% of a 16:9 picture's width,
58% of a 2.39:1) are not cut away from its eyes; its curiosity measures a frame's novelty over
the picture, not the bars. The library's HTTP routes (the
catalogue, frames, dialogue, sound, pages, the files with byte ranges for the page's
player; under `/library` on the world server) **refuse every client whose address is
not private, loopback or link-local**, and nothing in the world makes an outbound
request. Point the world PC at the folder with `--library`; nothing is copied.

### What there is to do

| | Verb | What happens |
|---|---|---|
| the television | `watch` `tv` | watches what is on; resumes what is paused; the TV idle, puts on the next film not yet played on it: "you put on *Title*" |
| | `watch` `tv:<film id>` (or the id alone) | puts on that film — how a being alone chooses (the idle screen shows the library: one `Title [id]` per line) |
| | `touch` `tv` | its button: play/pause, or on |
| a book | `read` a book it holds, or one within reach (it takes it) | "you opened *Title* at page N of M" (its bookmark); pages turn by themselves at 220 words a minute (at least 8 s a page): "you turned the page: page 2 of 5"; `read` it again turns at once; "you finished *Title*" |
| the radio | `listen` `radio` / `radio:<track id>`, or `touch` | on, track after track: "you turned on the radio: *Title*" |
| the ball | `play` a person, holding it | "you threw the ball to Owner" (5 m/s, ≤ 10 m, not through walls); a visitor facing the thrower with a free hand catches it, a being if it faces the thrower and `play`-ed within 2 s (hands out: "you held out your hands"); else "the ball bounced past you". "you caught the ball: 3 catches in a row" |
| | `play` the ball on the floor | "you kicked the ball" (rolls up to 1.6 m) |
| hide-and-find | `play` `hide` (or `hide:<name>`), holding a thing | the nearest other being or visitor seeks: "you are hiding the ball from Ada" / "Owner is hiding the ball from you"; the thing put down is hidden: "Owner hid the ball: find it!"; seen or taken: "you found the ball!" |
| Lantern Path | `play` `board` (a stone a tick) or `board:N` (1–3) | an original race game on the study desk: one token, 15 stones; each turn moves it 1–3; landing on a stream (5 or 10) sends it back two; exactly on the lantern (15) wins; a tick without a step ends the turn; 40 moves draw |
| its computer | `sit` `desk`, then `open` (or `touch`) `computer` | on for whoever sits at the desk: "you opened the computer: its screen lit up"; its user takes in `Media(source="computer")`, the page its look-up brought (`Action.page`), a screenful at a time like a book; `close`, standing up or leaving: "the computer closed: you left the desk". Its look-ups reach the internet only through the house's read-only web gateway, never through the world (`docs/computer.md`) |
| the stove | `cook` with food or ingredients on it | "you started cooking the eggs and the potatoes"; 30 s later one **meal** (energy `min(1, 0.1 + 1.4 × Σ)`, more than raw): "the meal is ready"; a lit stove burns a hand. Raw eggs and potatoes cannot be eaten; Marit restocks them |

The sofa seats three (`Furniture.seats`): its main seat first, then the free place
beside it, so the owner and the being sit and watch together. People put films on
(Tobias, 17:15) and turn off their own when they leave if no being or visitor is in the
room, so films happen in its life when the owner is away. Every play, pause, seek,
stop and choice is in `world.activities.history` and the verb log; game results in
`world.activities.games`; the god view (`snapshot()["activities"]`) has the players,
who reads what, the board, the hide-and-find score.

### Media semantics

`Observation.media` is what it takes in from an activity, **egocentric like the rest**:

* **Screen.** A body awake that has the screen in `seen` (field of view, line of sight;
  a television with something to show glows, so it is seen in the dark), within
  **7 m**, on its front side (the picture faces north, `Furniture.screen`), takes in
  `Media(source="screen", title, item, position, duration, text=<subtitle on screen
  now>, playing, frame, frame_size, shared_with)`. With no film on but films in the
  library: `item=""`, `text` the menu. Looking away, walking off, sleeping: nothing.
  `frame` is the film's RGB frame at `position` (rounded to the tick), `frame_size`
  square: the body's view size if it has eyes, else `World(media_frames=224)`, set per
  body with `World.set_media(name, size)` (0: none). Over a socket it travels beside
  the JSON (below).
* **Its sound.** When a film passes the start of a line, the line is spoken from the
  screen at loudness 1 (2 if it ends with "!") and heard like any voice (distance,
  walls, doors; sleepers wake at 0.5): `Heard(speaker="film")`, or `Sound("voice")`
  too quietly. While it plays, `Sound("film")` (0.3). Seeking skips the lines between.
  A life hears these lines and follows them, but never answers one: `"film"` is in
  `world.api.MEDIA_SPEAKERS`, voices from a screen that nobody is saying to it.
* **`shared_with`** (screen): the names (as the observer knows them, else "someone") of
  others awake within **3 m** of it who are watching the same screen themselves (head
  within 45° of it, in range, in front).
* **Book.** While reading: `Media(source="book", title, item, position=page,
  duration=pages, text=<the page>)` in every observation.
* **Music.** While the radio plays and it is loud enough to make out where the body is
  (loudness ≥ 0.12 at source loudness 1): `Media(source="music", title, item, position,
  duration)`, `shared_with` everyone awake who hears it too; `Sound("music")` (0.4) for
  all in earshot. Off, within reach and in view: its menu.
* **Seen.** The television: `state` `lit` (something to show) and `playing`; the stove
  `lit` while cooking; the radio `lit`/`playing`; the board `stones` (where the token is).

**Over the socket.** A being joins with `"media": <size>` to be given frames; each
observation message says `"frames": n` and is followed, after the view, by one binary
frame per `Media` with a `frame_size`, in order (`world.client.attach_frames`). A
client that does not ask gets the same media without bytes (`frame_size` 0). The owner
(a visitor) has the remote: `{"type": "screen"|"radio", "op": "play"|"pause"|"resume"|
"toggle"|"seek"|"skip"|"stop"|"next"|"volume", "item", "seconds"}` (reply
`{"type": "control", "ok", ...}`) and `{"type": "catalogue"}`; its own media (a page it
reads) come with each `tick`. The owner's page has the remote, plays the film itself
(`<video>` from `/library/file/<id>`, kept within a second of the world's position,
sound optional; the browser plays what it can — H.264/AAC MP4 or WebM — while the
world's own television decodes anything PyAV can) and the radio, and has buttons for sitting together, throwing, the
board, hiding, cooking and reading.

### The brain's side

`brain/embodiment/activities.py` (called from `life.Being.perceive`, `Being.send` and
`life.live_tick`): the film frame goes to vision in place of the rendered view while a
screen is in front of it (whatever reads `Being.views`, grown or borrowed); each
activity is a scene token (`film`/`book`/`music`, the title as its name); dialogue is in
the text stream as `film: …`, a subtitle it read but did not hear as `subtitle: …`, a
page a few words a tick as `page: …`. What it watched is cut into scenes as `brain/film`
cuts a film (visual discontinuity and silences; the brain's own surprise too when it is
passed) and kept as a `FilmMemory` per film, which `FilmQuestioner` answers questions
about with citations (`mind.films.ask(core, "who said …?")`); every scene and page read
is an episode for whatever subscribed (`activities.subscribe`). When the motor cortex
leaves the choice open (`watch tv` on an idle screen, `listen` to a silent radio, `read`
naming no book), the chooser picks from the menu the screen shows or the books it sees
by learning progress (`brain/curiosity.py`: never tried first, then what it learns most
from; what it is bored with it moves on from), and logs it (`chooser.choices`). The
reward adds learning progress on what it takes in, and a little for company.

## Bodies and skills (API 3)

A being lives in a body described by a file in `world/bodies/` (`World(body=...)`,
`--body NAME`, or `"body"` in its join): `human_adult`, the default, is this world's body
as it always was (every verb done within its tick); `optimus_like` is a humanoid robot's,
whose skills take the time its body would take and can fail — a grasp can slip, a door
can stick, things are out of reach or too heavy, carried things can slip. API 3 adds the
verbs `go_to` (walk to a target, round furniture, through open doors) and `stop`, the
body's `hands`, `carrying`, `skill`, `skill_target`, `progress`, `busy`, `queued`, and
`Action.item`. Everything about it, with the sources of every figure: `docs/body.md`.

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
0.42 × height, lying = surface + 0.15, fallen = 0.2. Lying or fallen, a body lies along its
heading with its middle where it lies, and its eyes are at its head, 0.42 × height along its
heading from there (`Agent.eye_point`), looking back along its body toward its feet
(`eye_yaw`: heading + π + gaze yaw), as a room is seen from a pillow. `touching` = held thing, the
furniture sat or lain on, and whatever it bumped or touched this tick. `marks` = the
marks at the touched place, only in the observation after a `touch` of itself.

**Seen geometry.** For a target point P and the eye E, with head yaw H = heading + gaze
yaw (lying, `eye_yaw`): `bearing` = wrap(atan2(Py−Ey, Px−Ex) − H) (positive left), `elevation` =
atan2(Pz−Ez, horizontal distance) − gaze pitch, `distance` = |P − E| in 3-D. Target
points: a thing's centre (its base + size/2; a held thing is in the holder's hand,
0.45 m ahead at eye height − 0.35); furniture at its footprint's centre at 0.9 × and
0.5 × its height; a door, window or mirror at the middle of its opening; a person's
head (eye height, at `eye_point`: on the pillow when they lie) and trunk. A target is seen through its first visible point, in that
order. `size` is metres (a person's height). Floats are rounded to 4 decimals.

**What is seen.** A target is in `seen` only if all hold: |bearing| ≤ 45° and
|elevation| ≤ 45°; distance ≤ 25 m; the straight segment from the eye to the point
crosses nothing opaque — walls (0–2.6 m), the fence (0–1.1 m), a window's sill (0–0.9)
and lintel (2.1–2.6; the glass between is clear), closed doors (0–2.1), furniture
(solid boxes; a piece of furniture never hides itself); things and bodies hide
nothing; and its light is ≥ 0.05 (a lit lamp or fire is seen whenever in line of
sight). Light: outdoors 0.06 + 0.94 × sun; indoors the room's share (0.7; the hall 0.5)
× sun; sun rises 05:30–07:00 and sets 19:30–21:00 (smoothstep) — in a world with a date,
the sun's elevation there from −10° to 8° (smoothstep, `world/seasons.py`) — × 0.6 in rain
or snow; a lit
lamp adds 0.8 and the fire 0.6, falling linearly to 0 at 5 m, in the same room (or
within 1.5 m); a room's lit ceiling lamp adds its `light` (0.8) the same way, in its own
room only. A room's lamp is a target with two points, the lamp (2.3 m up) and its switch
(1.1 m up, 0.12 m off the wall), seen through the first that is visible. Nothing inside a closed container is seen. Asleep, nothing is seen.
`seen` is sorted by distance, then id.

**Seen fields.** `id`: things keep theirs ("cup", "ball", …); furniture, doors, windows
and the mirror theirs; bodies have opaque ids (`p1`, `p2`, …) that never reveal a name.
`kind`: the thing's kind; every body is `"person"`. `name`: a body's name only if the
observer knows it. `state`, by kind — things: `on` (support id) or `in` (container id)
or `held_by` (holder's id); `open` for lidded containers; `lit` for lamps; `full` for
the cup; `label` within 2.5 m; `title` within 1.5 m. A room's lamp: `lit`. Furniture: `lit` for the hearth;
`open` for furniture with a door (an imported home's fridge), and what is in it is `in` it,
out of sight and out of reach while it is shut.
Doors: `open`. Mirror: `covered`. Bodies: `posture`, `facing` (the body's heading
minus the direction from it to the eye, wrapped: 0 = facing the eye, positive = turned
to its left), `moving` (m/s), `holding` (a kind), `gesture` ("wave"/"point") and
`gesture_at` (target id) for 1 s after the gesture, `speaking` while words last,
`asleep`; `look` for a body that has one (below). `marks`: see below.

**The being's look.** The owner chose how the being looks: the character is from Norway,
so it has fair skin, blond hair and blue eyes. It is a setting, `world/being.json`, read by
both worlds (`world/being.py`, `world/realistic/scripts/being.gd`; another file with
`World(look=PATH)` or `--being PATH` on either server). The file names the look in words and gives each word its colour,
so another look is chosen by word ("brown", "black", "green"). Whoever sees the being sees
it: a seen body's `state["look"]` is `{"skin": "fair", "hair": "blond", "eyes": "blue"}`,
directly and in the mirror; the eyes draw its skin, a cap of blond hair and, when it faces
the eye, blue eyes; the owner's view and the snapshots carry `look` (the words and their
colours) beside `color`. Its clothes and `color` are as before. The look-alike copies it.
The people of the house have looks of their own, drawn alike in both worlds (each card's
`look` in `world/household.json`; a visitor's by their name: `world/being.py` `Looks`) but
not in what is seen of them (no `look`), and a being in a robot body
(`"look": "robot"` in its body file) keeps its look there: its `look` as in a human body,
and the eyes draw it as the realistic world does, the robot's white shell with its face and
hair on the head (a black face plate only for a robot with no look shown).
`tests/test_being_look.py` checks both worlds read the same file and agree.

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
Its own speech comes back as `Heard(own=True)`, distance 0, loudness 1. With voices
(`World(voices=...)`, `docs/voices.md`) a person's or a being's line is also heard as sound,
once its voice has made it: in `world.audio[name]` as `(meta, PCM16)` pieces, as loud as the
words are there (L above) and from where (`bearing`); a being hears its own voice through its
own ears, unnamed, shaped as any voice's piece; the tick never waits for it. Each line says
where its words came from, `Heard.source` (`world.api.HEARD_SOURCES`): `typed` (a
visitor), `household` (the people), `world` (a film, a scripted `say`, a being); the
realistic world adds `speech`, a visitor's voice recognised by the ASR host, with
`Heard.confidence` 0..1. Both are additive within API 3 and left off the wire when
unset, so an old client sees the old protocol and an old observation parses. Sounds: 
footsteps (0.25 × speed / 1.4 per tick, not one's own), door (0.5), thud (0.35–0.6),
bump (0.3), crackle (lit fire, 0.25), lid, click, water, crunch, rattle (a locked door),
rain (not snow, which falls quietly). Bearings are relative to the head. A sleeper hears nothing below 0.5 and wakes at
0.5. Everything heard, every sound (latest per source) and every event since a body's
last observation arrive with its next one, up to the newest 600 of each
(`UNOBSERVED_KEEP`: two minutes of something heard every tick): a body that never
observes (an in-process visitor that only speaks; in the realistic world, a being whose
connection dropped, whose body stays) does not keep them for ever. The realistic world keeps
the same bound (`consts.gd`).

**Moving.** Walking 1.4 m/s at `forward` 1, backwards 0.7, sideways 0.8, turning 2
rad/s at `turn` ±1 (inputs clamped to ±1); hungry (energy < 0.3) slower, the hungrier the
slower, down to half speed at energy 0.05 and below; half speed when rest < 0.1;
× 0.6 in pain > 0.6 (`world/body.py`'s `pace`). A body is a 0.25 m circle; it collides with walls, closed doors,
windows, the fence, furniture taller than 0.3 m and other standing bodies, and slides
along what it hits. Being stopped while trying to go faster than 0.2 m/s is one bump
(`"you bumped into the wall"` / `the door` / `the table` / a name / `someone`), pain
0.05 + 0.15 × speed / 1.4, once per contact; at ≥ 1.2 m/s a being falls one time in
four (seeded): posture `fallen`, pain +0.35, it drops what it held. Tired (rest < 0.2) it
stumbles more: at ≥ 0.8 m/s, one time in two (`world/body.py`'s `stumbling`). Only a standing
body walks; a sitting one may turn on the floor, not on furniture.

**Verbs.** Reach: within 1.1 m of the body's centre (minus a thing's radius; to a
piece of furniture's nearest edge, a door's nearest point) and within 100° of the
body's heading. Without a target, grab, open, close, eat and drink pick the nearest
suitable thing within reach and 60° of straight ahead; sit and lie use the floor.
Unknown targets: "you reach for nothing". Each verb's first event:

| Verb | Succeeds | Otherwise |
|---|---|---|
| grab | "you picked up the cup" | "your hand is full", "it is too far to reach", "you cannot lift the table", "Marit is holding the cup" |
| drop | "you dropped the cup" (at the hand, on the floor) | "you are not holding anything" |
| put | "you put the cup on the table" / "in the basket" / "in the fridge" / "you gave the apple to Marit"; on the sink the cup fills | "the box is closed", "the fridge is closed", "you cannot put things on the door" |
| open / close | "you opened the door" / "the box" / "the fridge" | "the door is locked", "the door is already open", "something is in the way of the door" |
| eat | "you ate the apple" (apple +0.2, bread +0.3 energy; the thing is gone) | "you are full" (energy ≥ 0.97), "you cannot eat the book" |
| drink | "you drank water from the tap" / "you drank the water" (+0.02) | "the cup is empty", "there is nothing to drink there" |
| sit / lie | "you sat down on the sofa" / "you lay down on the bed" / "on the floor" | "Tobias is already there", "you cannot lie on the table" |
| stand | "you stood up" (beside the furniture) | "you are already standing" |
| sleep | "you fell asleep" (not standing, rest < 0.95) | "you cannot sleep standing up", "you are not sleepy" |
| wake | "you woke up" | "you are already awake" |
| point / wave | "you pointed at the cup" / "you waved" (a 1 s gesture others see) | |
| touch | "you touched your face" + "you feel something: red spot on the forehead"; a lamp: "the lamp turned on"; a room's lamp, within reach of its switch: "the ceiling lamp turned on" / "off"; the lit fire: "you burned your hand on the fire" (pain +0.5); a person: "you touched Marit" (they feel it) | "it is too far to reach" |

Asleep, every action but `wake` does nothing. It wakes by itself when rested (rest = 1)
in daylight, in pain ≥ 0.4, at a sound ≥ 0.5, or when touched. Others' doings that
reach it arrive as events too ("Marit gave you the apple", "someone touched you").

**Needs** move per hour of world time as tabled in `world/body.py`: energy −0.055/h
awake (−0.05/h more at a full walk), −0.025/h asleep; rest −1/16 per h awake, +1/7 per
h asleep in a bed; warmth drifts towards its surroundings (0.5 indoors by day, 0.42 at
night, 0.18 in the garden at night — in a world with a date the garden's air, 0.5 + (°C −
22)/40, + 0.05 × sun, − 0.1 in rain or snow — +0.35 next to the fire, +0.12 in bed) with a
15-minute time constant; pain decays with a 90 s time constant; health falls when
starving, cold or hot, or in strong pain and recovers when all is well; at rest 0 it
falls asleep, at health < 0.1 it faints. Nothing dies. What they do to the body (both worlds,
`world/body.py`'s `pace` and `stumbling`): hungry (energy < 0.3) it walks slower, down to half
speed at 0.05; exhausted (rest < 0.1) half speed; tired (rest < 0.2) it stumbles more (above,
"Moving"). A meal relieves hunger: eating gives its energy (an apple 0.2, bread 0.3, Nora's
cooked meal more), and what was eaten is brought back each morning.

**People's beliefs.** A person believes a thing is where they last saw it (looking once
a second, 180° wide), put it, saw someone put it, or were told it is. Looking at where
they believed it was and not seeing it there, they no longer know. A closed container
holds what its label says until they have seen inside. A believes B believes what B
could see while A saw B. Every answer about where things are or what is inside comes
from these beliefs.

## Files

`world/api.py` the contract · `world/world.py` the simulation · `world/locale.py`,
`world/locale.json` where the house is and Norway's calendar · `world/seasons.py` its sun,
cold, snow, weather and flag · `world/activities.py` the
activities · `world/library.py` the owner's library · `world/place.py` the
house as data · `world/geometry.py` sight and collision · `world/body.py` marks and
needs · `world/household.json` the people, defined once · `world/household_days.py` their days in Norway · `world/household_life.py` their life with it · `world/people.py` people, routines,
beliefs · `world/minds.py` how they talk · `world/nature.py` what they say about what they are ·
`world/hosting.py`, `world/people_host.py` people played by small models · `world/home_network.py`
nothing leaves the house ·
`world/scenarios.py` the scenarios · `world/eyes.py` the rendered view ·
`world/being.json`, `world/being.py` how the being looks, and everyone else ·
`world/bodies.py`, `world/bodies/` the bodies · `world/skills.py` skills over time ·
`world/server.py`, `world/client.py`, `world/static/index.html` the socket and the
owner's page · `tests/test_world.py`, `tests/test_world_people.py`,
`tests/test_world_server.py`, `tests/world_visit.js`, `tests/test_activities.py`,
`tests/test_people_host.py`, `tests/test_body_skills.py`, `tests/test_being_look.py`,
`tests/test_locale.py`, `tests/test_seasons.py`, `tests/test_lamps.py` (with `tests/lamps.json`),
`tests/test_faces.py` (with `tests/looks.json`: how people are drawn), `tests/test_household_life.py`
(the household's life with it, the needs' effects, both worlds).
