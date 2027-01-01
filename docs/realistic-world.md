# The realistic world

A 3D house and garden the being lives in, made in **Godot 4** (MIT) and run on a separate
PC with an RTX-class GPU. The brain on the DGX Spark connects to it over the network. You
can visit it as a person, walk around, and talk to the being and the people who live
there.

It is the same place as the fast reference world (`world/world.py`), with the same
rooms, ids and spots, the same household (Marit, Tobias, Ingrid and Nora, the housemate, read
from the same file, `world/household.json`), the same senses and needs,
and the same socket protocol. A being's body therefore connects to either world
unchanged, and what it learns in one carries over to the other. The difference is that
here the place has real geometry, physics, light and a rendered first-person view. The
place, the people and every piece of geometry are original to this project.

```
world/realistic/            the Godot project (runs from this folder; no export step)
  project.godot             Forward+ renderer, Jolt physics, OpenXR-ready
  data/house.json           the place as data: walls with gaps, doors, mirror, zones, furniture, things, waypoints
  scripts/world.gd          the logic: tick, verbs, movement, needs, hearing, sight, mirrors, observations
  scripts/people.gd         people: the household from world/household.json (the reference world reads the
                            same file), routines, beliefs (first and second order), walking, fetching, tidying,
                            hosting (goals a person's small model chooses, run here; the rule about what they are)
  scripts/minds.gd          how people talk: templates from beliefs, or an OpenAI-compatible model; names
                            read only from clear forms
  scripts/conversation.gd   how people take turns: one answer a turn, conversations that end, a bound a
                            minute (world/conversation.py's rules; tests/people_talk.json checks both)
  scripts/household_spots.gd  the household's routines in any house: each spot mapped to the house's own
  scripts/household_days.gd   their days in Norway: where they live, the day in their greeting and their
                            answers, the days that change what they do, the season's talk
                            (world/household_days.py's; tests/people_days.json checks both)
  scripts/household_life.gd   their life with the being: dinner's plan and what happened in a room (one
                            person's to know), things told by name and "who was it?" a day later, Tobias
                            at the hall mirror (never a mark): world/household_life.py's, the same lines
  scripts/scenarios.gd      false belief, unexpected contents, second order, mirror mark, look-alike
  scripts/stages.gd         where the scenarios stand bodies and put things, in any house
  scripts/net_server.gd     the WebSocket server (the reference protocol, plus extensions)
  scripts/visit.gd          the owner's visit client (desktop, mic, text-to-speech, VR)
  scripts/activities.gd     API 2: the television, books, the radio, ball, hide-and-find, Lantern Path, the stove
  scripts/library.gd        the owner's library over the home network (the Python library service)
  scripts/visit_media.gd    the owner's side: the film on the TV with its sound, subtitles, the radio, a page, the remote
  scripts/humanoid.gd       bodies: CharacterBody3D, a posed figure, two-bone IK, marks
  scripts/being.gd          how the being looks: world/being.json (the reference world reads the same file),
                            and how everyone else is drawn from its palette (tests/looks.json checks both)
  scripts/eyes.gd           a being's eyes (224x224 RGB) and planar mirror reflections
  scripts/seasons.gd        the year where the house is (world/seasons.py's sun, cold, snow, showers, flag,
                            and the house's clock), read from world/locale.json; calendar.gd its calendar
  scripts/builder.gd, props.gd, sky.gd, assets.gd, layout.gd, model.gd, consts.gd, main.gd
  own_assets.py             registers your own files in assets/ (textures, models, figures); downloads nothing
  get_godot.py              downloads the official Godot build on the world PC (SHA-512 checked)
world/being.json            how the being looks, the owner's choice: fair skin, blond hair, blue eyes; the
                            palette everyone is drawn from
world/realistic_client.py   RealisticWorld: the WorldClient contract over the socket (reconnects, timeouts)
world/household.json        the people, defined once for both worlds (docs/people.md)
tests/test_realistic_world.py, tests/test_people_host.py
tests/godot_people_checks.gd  the people, the house and the scenarios called directly in a headless Godot
                            (tests/test_conversation.py, test_houses.py, test_world_people.py run it)
tests/godot_look_checks.gd  the being's look in a headless Godot (tests/test_being_look.py compares it)
tests/godot_household_life_checks.gd  the household's life with the being, and the needs' effects, in a
                            headless Godot (tests/test_household_life.py holds it to the reference world)
```

## The world PC

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA RTX 2060 / 3050 (6 GB), Vulkan 1.2 | RTX 3070 / 4070 or better (12 GB+) |
| VRAM | 6 GB at `--quality medium` | 12 GB at `--quality high` (SDFGI); 16 GB for `ultra` |
| CPU / RAM | 4 cores, 16 GB | 6+ cores, 32 GB |
| OS | Windows 10/11 or Linux (Ubuntu 22.04+), a current NVIDIA driver | the same |
| Disk | 1 GB | 1 GB, and whatever your own textures and models take |
| Network | wired gigabit to the Spark | the same, with port 8800/TCP open on the world PC |

Each being with eyes adds a render per tick at the size its brain sees: 448×448 at the
presets that borrow vision (224×224 before), 5 frames per second, about 3 MB/s on the wire
(0.75 at 224), plus one reflection render while a mirror is in its view. A being that
comes back asking for another size (a life restarted with sharper sight) gets new eyes at
that size. Software GL (Xvfb + llvmpipe, `scripts/bench.py godot --godot-view N`) takes
354 ms an act at 448 against 126 at 224; the world PC's GPU draws either in a few ms. This is a small
load next to the owner's own view. The owner's view at 1440p with SDFGI is the main GPU
cost; with VR, the headset's two eyes are.

## Install

1. **Godot 4.4 or newer** (4.3 runs too, with Godot Physics instead of Jolt). On the world
   PC:

   ```bash
   python world/realistic/get_godot.py          # latest stable, this OS, into world/realistic/bin/
   python world/realistic/get_godot.py --print  # where it is
   ```

   Or download the standard (not .NET) build from <https://godotengine.org/download>. On
   Ubuntu 25.10 and newer, `sudo apt install godot` (4.4.1) works as well. **No export
   templates are needed**: the world runs from the project folder, and every asset is
   loaded at run time, so there is no editor import step either.
2. **Nothing else to download.** The house is drawn by the project itself: every surface
   has its colour, roughness and pattern (`assets.gd`: painted panelling, pine
   floorboards, red cladding, snow), and every piece of furniture its geometry
   (`props.gd`). By the owner's decision the project fetches no textures, models or
   figures from third-party sites.
3. **Python side**: `pip install websockets` (already in `requirements.txt`).

### Your own files

What you make or own yourself can replace the house's own look, role by role: photos of
your own surfaces, the textures of your home's scan, models you made, figures of the
household. Put them in `world/realistic/assets/` (git ignores it; nothing in it is ever
committed), named by role:

```
materials/<role>/albedo.jpg     the colour; beside it, if you have them, normal, roughness, ao, height (.jpg or .png)
models/<role>/<name>.glb        a model (.glb, .gltf or .fbx), fitted into the piece's place
humans/<name>.glb               a figure: being, visitor, Marit, Tobias, Ingrid, Nora, or default
sky/night.jpg                   a night sky, equirectangular (.jpg, .png or .hdr)
```

```bash
python world/realistic/own_assets.py            # registers them: assets/manifest.json
python world/realistic/own_assets.py --roles    # the role names the world understands
```

The world loads `manifest.json` when it starts; a role without a file of yours keeps the
house's own look, and `--placeholders` draws only the house's own look. A texture is mapped
in world space, one repeat covering the role's width (`own_assets.py`'s `MATERIALS`: 0.6 m
for fabric, 2.4 m for the pine floor, 3 m for grass), so a photo of about that much
surface looks right. In containers, `./hbp fetch` on the world PC copies this folder into
the world's assets volume, in place of what was there, and registers it there; restart
the world to see it (`./hbp compose restart world`).

### The people's figures

Everyone is drawn as the project draws them: a jointed figure with skin, hair, clothes,
eyes and a nose, posed by the world's own joints. It walks, sits, lies, reaches, points,
waves and touches its face.

A figure of your own (a skinned, rigged glTF or FBX you made) can take a person's place:
`assets/humans/<name>.glb`, where the name is `being`, `visitor`, `Marit`, `Tobias`,
`Ingrid`, `Nora` or `default` (anyone without their own; the look-alike scenario uses
`being` for the twin), then `own_assets.py`. Every limb of the jointed figure drives the
matching bone of yours by direction, so any humanoid rig with recognisable bone names
works (a "game engine" rig, `Bip01`, Mixamo-style names, or Godot's humanoid profile).

**The being's look.** The owner chose how the being looks: the character is from Norway,
so it has fair skin, blond hair and blue eyes. That is `world/being.json`, which both worlds
read (`scripts/being.gd` here, `world/being.py` in the reference world; `--being PATH` for
another file). The being's mannequin is drawn in it: its skin, its hair (a cap over the
crown) and its irises. So is the look-alike's, and the owner's visit client and the 3D replay
draw it from the `look` the world sends and records. What the being sees of itself in the
mirror, and of the look-alike, has `state["look"]`: `{"skin": "fair", "hair": "blond",
"eyes": "blue"}`. The people of the house have looks of their own, in words from the same
palette: each card's `look` in `world/household.json` (`docs/people.md`), drawn by
`scripts/being.gd` `drawn` as the reference world draws them; anyone else, a visitor, is
drawn by their name (a mixed hash of it), never with the skin and hair of the being or of
one of the house. In a robot body, its body in the house too, the being's look is on the
robot's head (`docs/body.md`). A `being` figure of
your own replaces the jointed figure with its own textures, so make it fair, blond and
blue-eyed too.

## Run the world

```bash
GODOT=world/realistic/bin/Godot_v4.x-stable_linux.x86_64      # or godot / Godot.exe
$GODOT --path world/realistic -- --server                      # real clock, real time, port 8800
$GODOT --path world/realistic -- --server --pace lockstep --clock sim --start 07:00   # as fast as the beings act
$GODOT --headless --path world/realistic -- --server           # no GPU: logic only, no views (see below)
```

Server options (after `--`):

| Option | Meaning |
|---|---|
| `--port 8800`, `--bind ADDR` | where it listens (WebSocket; any path, the reference uses `/ws`) |
| `--clock real` (default) / `sim` | `real`: the world's time of day is the house's clock, Oslo's (`world/locale.json`: its zone and summer time, whatever zone this PC keeps; night is the being's real night); `sim`: from `--start HH:MM` on `--day N` |
| `--date YYYY-MM-DD` | a simulated clock's first date: the world lives Oslo's year from it (its sun, cold, snow, showers and flag days; `docs/world.md`, "The year where the house is"), the house keeps Norway's calendar and the household its days (`docs/people.md`, "Their days in Norway"). A real clock always has a date, Oslo's today; a simulated one without `--date` keeps no calendar and the reference day |
| `--pace realtime` (default) / `lockstep` | `realtime`: a tick every 0.2 s (`--speed X` faster); `lockstep`: a tick as soon as every connected being has acted (see "Lockstep" below) |
| `--rest-render` | while every connected being sleeps (it is sent a dark view, never a drawn one), the world draws no frames, so its card is free for the brain's night (`brain/offload.py`, two cards); drawing starts again before a being that woke is sent its view |
| `--lockstep-patience SECONDS` | how long lockstep waits for a connected being that does not act while the others have (30; `0`: for ever); then the world goes on without it, which does nothing in the ticks until it acts again, as a slow being in real time (`python -m world.server` takes the same) |
| `--quality low\|medium\|high\|ultra` | `high`: SDFGI, SSAO, SSIL, reflection probes, 4-split sun shadows; `ultra`: also SSR and volumetric fog |
| `--sun auto` (default) / `reference` / `solar`, `--latitude L --longitude L` | `auto`: the real sun where the house is when the world has a date (short dark winter days, light summer nights in Oslo), the reference world's day curve when it has none; `reference` always the curve; `solar` always the real sun (a dateless world's day N is day 172 + N of the year). Where: `world/locale.json` unless given |
| `--hide-reflections` | reflections carry no `reflection` flag and opaque ids, so the being has to tell itself from others |
| `--no-people`, `--weather`, `--seed N` | an empty house; rain on some days (snow, when the world has a date and it is cold; the same days as the reference world's); seeded chance |
| `--household PATH` | the household file (default `world/household.json`, which the reference world reads too): the people, their routines, and each person's model — `mind` on their card, the **one place** the people's models are configured: an OpenAI-compatible endpoint per person on a phone or small PC, probed at start; a person whose model does not answer, or whose endpoint is not on the home network, talks with templates (`world/people_minds.py`; the file's `minds` section: timeout, max_tokens, retry_seconds) |
| `--mind http://host:port/v1 --mind-model NAME [--mind-key-env VAR]` | the model for people whose card names none (llama.cpp server, Ollama, vLLM, LM Studio), on the home network. For people who also *act* on their own, use the person-runner (`docs/people.md`) |
| `--voices http://host:8320` | the people's voices: the voices service (`python -m world.voices serve`, the `voices` container), on the home network. Each line a person says is heard as sound too, from where they stand, attenuated by distance and walls as the owner's voice is; the tick never waits for it ([voices.md](voices.md)). Off the home network it is refused (`No voices: ...`); a name that does not resolve yet is looked up again every 30 s; admin `hello` says `voices` (`state`, lines made, cached, dropped) |
| `--asr http://host:port/v1` | turns visitors' microphone speech into words: the ASR host on the GPU PC, `python -m world.asr_host` (`--asr http://gpu-pc:8300/v1`; see "Speech to words" below), or any OpenAI-compatible `/audio/transcriptions` on the home network. An address off the home network is refused, as the people's models are (`No ASR: ...` at start; admin `hello` says `asr`: `on`, `off` or `refused`) |
| `--scenario NAME --scenario-options JSON` | start a scenario |
| `--placeholders`, `--assets DIR`, `--no-view` | draw only the house's own look (your own files unused); your own files from another folder; never render eyes |
| `--admin-token T` | admin messages must carry this token (see below); without it the world makes one |
| `--admin-token-file PATH` | where a token the world makes is kept (default `world/realistic/.admin-token`, mode 0600) |
| `--library URL` | the owner's library service (`python -m world.library serve`, see "Activities") |
| `--body NAME` | the body a being lives in unless it joins with another (`"body"` in its join): `world/bodies/NAME.json`, `human_adult` by default, `optimus_like` for a humanoid robot's — its figure, eye height, reach, speeds and skills that take time and can fail (`docs/body.md`) |
| `--being PATH` | how a being looks: the being file (default `world/being.json`, which the reference world reads too: fair skin, blond hair, blue eyes, the owner's choice) |
| `--home NAME` | an imported scan of the owner's home (`homes/NAME/house.json`, made by `python -m world.realistic.import_home`) instead of the designed house (`docs/houses.md`) |
| `--vary [--vary-seed N] [--vary-level 0..1] [--vary-every day\|start]` | the house varied each world day: light, materials, furniture places, clutter, doors, curtains (`variation.json`; the same record the reference world computes; reported in `hello` as `house`) |
| `--house-state PATH [--house-state-every SECONDS]` | the house kept across restarts in a file: written about once a minute and when the world quits, read back at start (see "The house kept across restarts" below; the container and the systemd unit give it) |
| `--fresh-house` | start with a fresh house: the one kept in `--house-state` is set aside (renamed, never deleted) and not read |

**The being's eyes need a GPU display.** `--headless` runs the whole world, including
people, physics, sight, hearing and scenarios, but renders nothing, so observations come
without `view`. On Windows, run the server as a normal window: a small, unminimised
window is enough, and it shows a status line. On a Linux server without a monitor, start
an X session on the NVIDIA GPU (`nvidia-xconfig --allow-empty-initial-configuration
--virtual=1920x1080`, or a dummy HDMI plug) and run with `DISPLAY` set. Xvfb works too,
but renders on the CPU: with `--rendering-driver opengl3`, which is how the tests here run,
or with `--rendering-driver vulkan` on Mesa's software Vulkan (lavapipe), Godot's full
renderer, slower, which is how the pictures in the docs were made
(`scripts/house_pictures.py`, `scripts/screenshots.py`; `--renderer` chooses).

### The house kept across restarts

```bash
$GODOT --path world/realistic -- --server --house-state ~/.local/state/hbp/house-state.json
```

With `--house-state PATH` the world keeps what lasts in the house in a file and reads it back
when it starts, so an update, a crash or a power cut does not make the house forget. It
writes it about once a minute of real time (`--house-state-every SECONDS`) and when it quits.
The container keeps it in the world's own volume, `/srv/hbp/world/house-state.json`
(`hbp_world-home`, which a rebuild keeps and the nightly backup copies); the systemd unit in
`~/.local/state/hbp/house-state.json`. Without the option nothing is kept, as before (the
tests' worlds). The Python reference world (`world.kind = reference`) keeps no house: it starts
as designed each time, and its `GET /api/house` says so to the console.

What it keeps (`world/realistic/scripts/house_state.gd`):

- the clock's count of days: a real clock's day 1 stays the day the house was first kept, and
  the days the world was away pass in the garden too (a bed left dry wilts); a simulated clock
  goes on from where it was (its `--day` and `--start` are a fresh house's);
- every thing: on which furniture, in which container, in whose hand, its lid, lamp and water.
  What was eaten or used up stays gone; what the house made (a crop grown again, a meal) is
  made again; a book of the library's goes back where it was once the library shelves it;
- the doors (open, and locked), the rooms' lamps, the fires, the fridge's door, the mirrors'
  covers;
- the garden and the toys: the beds' growth and waterings, the carrots picked, the snowmen, the
  bird feeders' seed, the watering can, the tower of blocks, the crayon marks, the puzzle, and
  the days the garden counts by;
- where each person was, with the rest of their plan, when their day is still at the part it
  was at (otherwise they are where their day has them, as at any start); and the being's body
  where it was, with its needs and its body: it waits there as after a dropped connection, and
  the life joins it again by its name;
- whose names each knows, the household's greetings and what it has told the being (and asked
  of it), where the being is in each book, and the rooms and containers it has explored.

It keeps nothing of conversations, lines waiting to be said, calls, shared screens, sounds,
what the television or the radio plays, marks and scenarios' doings, or visitors (a thing in a
visitor's hand is kept where they held it): no picture, no sound, no one's words.

The file is JSON with a `version`. It is written whole beside the file and moved in place, the
one before kept as `PATH.prev`, so a cut at any moment leaves one of them whole. A file that
cannot be read (or is of a newer version) is set aside, renamed `PATH.unread-<time>` and never
deleted, and `PATH.prev` is read instead; if that cannot be read either, the house starts
fresh. Each part is put back only where it still fits the house as it is now (an imported
home, a varied one, an edited `house.json`): an id it no longer has is skipped, and a house kept
in another house (`--home` changed) puts back no places, only the clock, the being, the names
and what the garden's ids still match. That house's file is set aside first, renamed
`PATH.house-<its name>-<time>` and never written over, so going back to that house is stopping
the world and renaming it back. The world says
at start where the house is kept, what it restored and each thing it skipped:

```
house state: kept in /srv/hbp/world/house-state.json, every 60 s: restored from it (saved 2027-01-01 05:25:06 UTC, day 47): 48 things (2 eaten or used up), 13 doors, 16 lamps, the garden (1 bed as grown, 1 crop picked, 0 snowmen), 4 of 4 people where they were, the being Ada
house state: skipped: the door cellar_door: not in this house
```

`hello` says when it was last kept (`house_state`: `saved`, `saves`, `every`, `restored_from`:
`file`, `prev` or `fresh`, and `same_house`, false when the kept places were another house's and
set aside; never where), and so does `GET /api/house` at the world's door, for the owner's
console, whose World card says so. The admin message `house_state` says where, what was restored and
skipped and what a save cost; with `"op": "save"` it keeps the house at once. A save of the
designed house is about 8 KB and 2 ms (gathered between ticks, on the world's own thread, and
written to disk), once a minute: `tests/test_house_kept.py` measures it.

**A stop, and a fresh house.** Godot dies on a signal without a word, so a stop is asked by a
file: once a second the world looks beside the kept house for `PATH.stop` (keep the house now
and quit) and `PATH.fresh` (set the kept house aside, renamed `PATH.fresh-<time>`, and quit,
to start again fresh). The container's script makes `PATH.stop` when the container is stopped
and waits up to 25 s for the world (`deploy/container/world.sh`); the systemd unit does the
same. To start the house fresh: `--fresh-house` when starting the world by hand;
`./hbp world fresh --yes` on the machine the world runs on (`./hbp world` says when the house
was last kept and which kept houses were set aside), or the console's World card, behind a
typed confirmation. To have a set-aside house again, stop the world and rename it back.

### In a container

On the world PC the server runs in its own container (`./hbp setup world`, `./hbp up`;
`deploy/container/Dockerfile.world`, `deploy/container/world.sh`), as account 10010, with
no capabilities and a read-only root; its tokens, visitors file and household are its own
volume's. Godot is fetched while the image is built (`get_godot.py --version 4.4.1`, checked
against the release's SHA-512), and its import cache lives in the volume. How it renders the
being's eyes (`HBP_RENDER`, set by `./hbp setup world --render` and `--display`):

| Mode | How | Renderer | For |
|---|---|---|---|
| `gpu` (default with a GPU) | Xvfb gives Godot an X display; VirtualGL's EGL back end (`vglrun -d egl`, VirtualGL 3.1.5) sends its OpenGL to the NVIDIA GPU through EGL; the NVIDIA Container Toolkit gives the container the GPU with the driver's `graphics` libraries (`deploy/compose.gpu.yaml`). No X server on the GPU, no monitor, nothing privileged | OpenGL (`--rendering-driver opengl3`, the compatibility renderer) | a world PC as a server |
| `host` (`--display :0`) | the desktop's own X server: its socket is mounted read-only and `DISPLAY` set (allow the world's account once: `xhost +SI:localuser:#10010`) | Vulkan, Forward+: SDFGI, SSIL, every `--quality` | a world PC with a desktop session, where the views should be as good as they get |
| `cpu` (default without a GPU) | Xvfb and Mesa's llvmpipe | OpenGL in software | tests, a PC without a GPU (as "The life over the network" measured below) |
| `headless` | `--headless` | none: no views | the world without the being's eyes |

Godot 4.4 has no off-screen GPU path of its own (`--headless` renders nothing), so the
display comes from Xvfb or the desktop. What was run here, without a GPU:
`tests/test_containers.py` runs the `cpu` mode, a being joining and seeing through the
container; and the `gpu` mode's whole path ran too, with Mesa's software EGL device standing
in for the GPU's: Xvfb, VirtualGL's EGL back end (its faker loaded into Godot), Godot's
OpenGL 4.5 context through it, a being's 64×64 view rendered and read back. On the world PC
only the EGL device differs: `./hbp logs world` must say `rendering: gpu` and Godot's
`Using Device: NVIDIA ...` (the script offers VirtualGL NVIDIA's EGL alone, and warns when
the container was not given the driver's graphics libraries). If VirtualGL's EGL back end
does not take Godot's context there, `--display :0` is the way that needs nothing new.

## Connect the brain

The server speaks the reference world's protocol, so either client works:

```python
from world.realistic_client import RealisticWorld      # this world's adapter: reconnects, timeouts
world = RealisticWorld("ws://worldpc:8800/ws", view_size=224)
obs = world.join("Ada")                                # Observation; obs.view = 224*224*3 RGB bytes
obs = world.act("Ada", Action(forward=1.0, look=(0.1, 0.0)))
world.leave("Ada")

from world.client import RemoteWorld                    # the reference world's client, unchanged
world = RemoteWorld("ws://worldpc:8800/ws", view_size=224)
```

`--world ws://worldpc:8800` means one of these: the adapter accepts `worldpc`,
`worldpc:8800` or the full URL. If the connection drops or the server goes silent past
`timeout`, the adapter reconnects and joins again with the same name, then sends the
request again. The world keeps a being's body while it is away, so the body asleep in bed
is still there. Before the connection is closed, `leave` waits for the world to close it
(see "Differences" below).

## Visit as the owner

In the containers' deployment, `./hbp visit worldpc` (on one machine or the world PC,
`./hbp visit`) runs the first of these for you, with `--mic --tts` and the join token
`./hbp up` on the Spark made for you (`~/.config/hbp/owner.token`; `docs/setup.md`, step 10);
`./hbp visit --vr` the third.

```bash
$GODOT --path world/realistic -- --visit worldpc:8800 --name Owner --join-token-file ~/hbp/O01.token   # from any PC (desktop)
$GODOT --path world/realistic -- --visit worldpc:8800 --mic --tts           # speak and listen
$GODOT --xr-mode on --path world/realistic -- --visit worldpc:8800 --vr     # a PC VR headset via OpenXR
$GODOT --path world/realistic -- --local                                    # server and visitor in one window
```

From another PC the client joins with your **join token** (`--join-token-file`). On
the world PC (and with `--local`) it joins with the world's admin token. Nobody joins under
a registered person's name without that person's token
(`docs/research/visiting.md`, "Join tokens").

You are a person in the house. The being and the people see you, hear you and can be
bumped into, given things and touched. The household knows your name. The client walks
your body with the same collisions, sends its pose ten times a second, and shows everyone
and everything as the server's ticks describe them.

* **Keys**: WASD walk, Shift hurry, mouse look, Tab first/third person, Enter talk,
  E use what you look at (pick up, put, open, close, sit, lie, drink), F touch, G point,
  H wave, Z sit, X lie down, C stand up, V hold to speak (`--mic`), F1 help, Esc frees the
  mouse.
* **Talking**: typed lines are spoken aloud in the world. Anyone within earshot hears
  them as `Heard(speaker="Owner")`, attenuated by distance and walls. With `--mic`, your
  voice goes to the world as sound. A being that joined with `audio: true` receives it
  as PCM next to its observation. With `--asr`, your voice also becomes words everyone
  hears, `Heard(speaker="Owner", source="speech", confidence=...)` (see "Speech to
  words"); typed lines are `source="typed"`. With `--tts`,
  people's and the being's lines are spoken by the operating system's voices.
* **VR**: OpenXR via SteamVR, Oculus/Meta or WMR runtimes. Start Godot with
  `--xr-mode on`. The left stick walks, the right trigger uses what you look at, and
  you talk with `--mic`.
* **Research**: a researcher's visit (sessions, markers, notes, the observer panel, blind mode) is in `docs/research/visiting.md`.

### Speech to words

When you let go of V, the world posts what you said (a 16 kHz WAV) to `--asr`, and the
words that come back are said in the world in your name: the being hears
`Heard(speaker=<you>, text=...)`, the people hear it too, and the being's research record
holds your words beside its own. Without `--asr` your voice is sound only. The ASR host
for this is `world/asr_host.py` on the GPU PC (`docs/setup-without-containers.md`, step 2): Whisper
large-v3-turbo from the cache only, answering the home network only, keeping no audio and
no words, its log durations, timings and confidences only. A muted microphone (digital
silence) gives no words. Whisper can still invent a short phrase ("Thank you for
watching.") for a press of V with only room noise. So the world asks the host for
`verbose_json`, and the host drops what Whisper's own defaults call silence or a
repetition loop (`--no-speech-threshold 0.6`, `--logprob-threshold -1`,
`--compression-ratio-threshold 2.4`; `off` turns one off). Every line it passes reaches
the world as `Heard(source="speech", confidence=...)`: how sure the host was, 0..1 (the
formula is in `world/asr_host.py`; clear speech should score about 0.6 to 0.9, an
estimate). Typed lines are `source="typed"`, the household's `household`, a film's or a
scripted line `world`. The being hears a line below 0.5 marked unclear and quieter
(`brain/embodiment/senses.py`), never dropped; answering, its mind gets
"(unclear) ..." and such a line never names it (`live_in_world.py`); the visit client's talk log shows
`(voice, confidence 0.42: unsure)`; the research record keeps both fields
(`docs/research/capture.md`). Another OpenAI-compatible server's `verbose_json` has no
`confidence`: its lines are speech with none. A line the host was sure of can still be
wrong, so the record can hold a line the visitor did not say.

How long from letting go of V to the being's observation holding the words:

| | 3 s utterance | basis |
|---|---|---|
| the ASR host's HTTP path alone (a recognizer answering fixed text) | 8 ms (16 kHz), 11 ms (48 kHz, resampled) | measured here, median of 20 |
| a stand-in Whisper (2 layers, random), over HTTP | 66 ms | measured here, median of 20 |
| through Godot, lockstep, headless: `audio_end` to `Heard` in the being's observation | 52 ms (fixed text), 115 ms (stand-in) | measured here, median of 10 (`tests/test_asr_host.py` drives the same) |
| Whisper large-v3-turbo on a 12 GB GPU, fp16 | ~0.3-0.5 s | estimate, below |
| Whisper large-v3-turbo on this 4-core CPU, fp32 | ~9-11 s | measured on the real architecture with random weights (the same arithmetic), best runs on a loaded container |

Whisper always encodes a 30 s window, so the encoder's cost does not depend on the
utterance: 32 layers over 1,500 positions, about 2.3 TFLOP. A 12 GB card in the RTX
3060-4070 class does 25-58 TFLOPS of fp16 matrix arithmetic (accumulating in fp32, as
PyTorch does); at half of that the encoder takes 0.08-0.2 s. Decoding is four layers and a
51,866-word output, 172M parameters read per token (0.34 GB in fp16, about 1 ms of memory
bandwidth), so per-token overhead in `generate` dominates: 5-10 ms a token, ~20 tokens for
3 s of speech, 0.1-0.2 s. With the log-mel features (10-20 ms) and HTTP, 0.3-0.5 s. In real
time the words are said at the world's next tick, up to 0.2 s later. On this container's
4 vCPUs (load around 6 from other work) the encoder took 6.8-10 s at best and 20 tokens
1-3.5 s more: a CPU host works but a visitor waits about 10 s.

## Scenarios

They are the reference world's scenarios (`world/scenarios.py`), with the same set-ups,
lines, probes and measures. Here they play live. People act in world time, and the being
watches or acts on its own connection. A beat ends when the people it scripted are done.
In an imported home (`--home`) they are staged around what the home has (`stages.gd`, as
`world/stages.py` stages them; `docs/houses.md`), and one the home cannot hold says why
(`{"ok": false, "error": "second_order: this house needs a window from its living room onto
the garden, and a door out to the garden"}`).

| Name | What happens | What comes back |
|---|---|---|
| `false_belief` | Tobias puts his ball in the basket and goes to the kitchen; Marit moves it to the box; Tobias comes back for it | probes (false belief, reality, memory), what Tobias and Marit say, where Tobias looked first, whether he found it |
| `true_belief` | the control for `false_belief`: Tobias stays and watches Marit move the ball | probes (true belief: the box, reality, memory), what Tobias and Marit say, where Tobias looked first |
| `unexpected_contents` | a tin labelled "tea" holds buttons; Marit opens it; Ingrid, who never looked, arrives | probes, Ingrid: "Tea, I think", Marit: "Buttons" |
| `second_order` | Marit leaves the ball in the basket and goes out; Tobias hides it in the box, his back to the window Marit watches through | probes (second order, first order, perception), answers |
| `mirror_mark` | a red spot (`mark=visible`) or a felt-only one (`sham`) is put on the sleeping being's forehead; in the morning it stands in the hall, the mirror `present` or `covered` | saw_self, saw_mark, self_touches, mark_touches, touches_after_mark, mirror_touches, first_mark_tick |
| `lookalike` | "Lumen", dressed exactly like the being and with its look, fidgets beside the mirror; the mark is on the being (`self`), on Lumen (`other`) or on no one | contingency of the reflection and of the look-alike, both_seen, touches, which id is "you" |
| `day`, `night`, `empty` | the household's ordinary day; late evening; nobody home | |

`mirror_mark` and `lookalike` hide reflections by default (`reveal_reflections: false`),
as the reference world does. Run a scenario from the command line (`--scenario
mirror_mark --scenario-options '{"mirror": "covered"}'`) or from Python:

```python
world.scenario("false_belief")                  # the evaluator's connection, not the being's
... the being lives ...
result = world.scenario_result()                # probes, answers, truth, measures, transcript, done
world.ask("Marit", "Where does Tobias think the ball is?")   # a person's answer, from their beliefs
```

A scenario on a real-clock world switches it to simulated time (`keep_clock: true` keeps
the clock).

## The protocol

The protocol uses JSON text frames over a WebSocket. An observation that has a view is
followed by one binary frame of `view_size × view_size × 3` RGB bytes, top row first.

```
being    -> {"type": "join", "name": "Ada", "kind": "being", "view": 224, "token": T}   the being token (or the admin token)
         <- {"type": "observation", "observation": {...Observation.to_dict()...}, "view": true}  + RGB bytes
         -> {"type": "act", "action": {...Action.to_dict()...}}
         <- {"type": "observation", ...}             after the tick that applied the action
         -> {"type": "leave"}                        (the world then closes the connection)
         <- {"type": "error", "error": "unknown verb fly"}
visitor  -> {"type": "join", "name": "Owner", "kind": "visitor", "token": T}   their join token (or the admin token)
         <- {"type": "joined", "id": "p5", "name": "Owner", "guest": false, "map": {...}}
         <- {"type": "error", "error": "...", "refused": "token"}   a refused join: nothing changed
         -> {"type": "input", "forward", "strafe", "turn"} | {"type": "say", "text"} | {"type": "verb", "verb", "target"}
         <- {"type": "tick", "state": {...}, "you": "p5", "heard": [...], "events": [...], "sounds": [...]}   every tick
```

Extensions (this world only; a client that does not use them never sees them):

* visitor `{"type": "pose", "x", "y", "heading", "pitch"}`: the 3D client walks its avatar.
  `{"type": "audio", "rate": 16000}` + a binary PCM16 frame, then `{"type": "audio_end"}`:
  the owner's voice.
* being `join` with `"audio": true`: before each observation, `{"type": "audio",
  "speaker", "rate", "loudness", "bearing", "bytes"}` + PCM16 frames of the owner's
  voice as this body heard it (loudness after distance and walls).
* being `join` with `"unnamed": true`: a being with no name yet (its `name` is a handle the
  people never call it by); `{"type": "rename", "name": "Nova"}` → `{"type": "renamed",
  "name": "Nova"}` once its owner has named it: everyone in the house knows it by that
  name, and it joins again as that.
* admin (any connection, **always with the admin token** in `"token"`; only `hello` is
  open, and `snapshots` with `op` `begin`, `end` or `status` takes the being token too: the
  session replay, driven by the life's record): `scenario`, `scenario_result` (with `so_far`: what a running scenario has
  counted), `ask`, `advance` (step the world N seconds now), `snapshot` (the god view,
  never sent to a being), `set_time`, `log` (every verb with its first event), `say_as`,
  `mark`, `cover_mirror`, `place`, `needs` (set a being's needs, for tests and
  evaluation), `control` (the remote), `catalogue`, `household` (the household as this
  world loaded it, its people now, and the lines the guard replaced). Each reply echoes
  the request's `id`; a call without the token gets `{"type": "error", "error": "this
  world wants an admin token"}`.
* hosted people (`docs/people.md`; the reference world's `world/hosting.py` speaks the same):
  with the admin token, `{"type": "host", "name": "Nora", "token"}` takes one of the people
  → `{"type": "hosted", card, goals, ...}`, then `{"type": "perception", "observation",
  "person"}` every few ticks; `{"type": "goal", "goal": {"do": ...}, "say"}`,
  `{"type": "say", "text", "reply_to"}` and `{"type": "release"}` (a dropped connection
  releases too). Never waited for: lockstep counts beings only.
* API 2: a being's `join` with `"media": <size>` gets film frames (one binary frame per
  `Media` with a `frame_size`, after the view; the message says `"frames": n`). A
  visitor has the remote — `{"type": "screen"|"radio", "op", "item", "seconds"}` →
  `{"type": "control", ...}` — and `{"type": "catalogue"}`; the `joined` reply says
  where the library is (`"library"`), and each `tick` carries the visitor's own media.
* API 3: a being's `join` with `"depth": true` gets a depth image aligned with its view
  (uint16 millimetres, one binary frame right after the view; the message says
  `"depth": true`), and `"sensors": "optimus_like"` (or a sensors section) gives it a
  robot's senses with real sensors' errors: a camera model, depth holes and noise,
  contacts with forces, a battery and a charger, motor temperatures, its room's
  acoustics on the owner's voice. Without either, a being has its body file's sensors
  (`--body optimus_like`, or a join's `"body"`: the file's `sensors` section and its
  battery, `docs/body.md`). `--sensors` sets every being's; the admin `press` pushes or
  squeezes a being. See `docs/senses.md`.

**The admin token.** Admin calls move bodies and things, set the time, make people
speak and read the god view, so they are never open. Without `--admin-token` the world
makes a random token at its first start and keeps it in `world/realistic/.admin-token`
(or `--admin-token-file`), created readable and writable by its owner only (0600; on
Windows the file sits in your own user's folder), and prints where it is. Python on the
world PC finds it by itself (`RealisticWorld(...)` reads `$WORLD_ADMIN_TOKEN`, else that
file); from another PC pass it (`RealisticWorld(url, admin_token=...)` or
`admin_token_file=...`, or set `WORLD_ADMIN_TOKEN`) — the life on the Spark takes an
owner-only copy of the file with `--admin-token-file` (`live_in_world.py`,
`run_life.py`, `system_check.py`; `docs/setup.md`). Delete the file to make a new one.
Beings and the visit client do not need it.

**Who may join** (`docs/security-review.md` H5; `net_gate.gd`, `net_join.gd`). The world
takes connections from the home network only. A browser's handshake is taken only from
the world's own origin, and at most `--max-sessions` (32) at once. The being joins with the
**being token** (`world/realistic/.being-token`, made at the first start like the admin
token, `--being-token-file`; the life keeps a copy) or the admin token. It never joins or
renames itself under a visitor's or a guest's name. A visitor whose name is in the
visitors file (`world/visitors.json`, `--visitors-file`; written by `python -m
brain.research.participants`) joins only with their own join token. Anyone else joins
only with `--allow-guests`, as "guest N". Each connection has a message budget. A
connection that sends five refused tokens is closed. Visitor sound is taken at 8-48 kHz
only.

## Activities

The same activities as the reference world (`docs/world.md`, "Activities (API 2)"):
the same verbs, wording, ranges, games and media, computed here with the real
geometry. The television stands in the living room; its picture is the film, drawn on
the screen mesh, so the owner sees it in the room and every being's eyes see it in
their rendered view — and each watcher also gets the film's own frame at its eye size
beside its observation, exactly as from the reference world.

**Point the world PC at the library.** Godot cannot decode the owner's films, so the
library runs beside the world as a small Python service on the home network (it reads
the folder; it never sends anything out, and refuses clients outside private
addresses):

```bash
# on the world PC (or the NAS, if it runs Python), the library folder local or mounted
python -m world.library serve --root /mnt/nas/library --port 8810
$GODOT --path world/realistic -- --server --library http://127.0.0.1:8810
python -m world.library pending --root /mnt/nas/library   # films still without words: run transcribe.py on them
```

The world loads the catalogue at start (the owner's books appear on the study shelf),
fetches a film's dialogue when it is put on, and fetches frames while it plays: one per
tick at each watcher's eye size (and the next tick's, while the beings think about this
one), and one at 320 px for the screen mesh. Under lockstep the world waits for them, so
the library's speed never changes what a being perceives: each line is heard in the tick
it begins, the first one even in the tick the film was put on, and each observation's
frame is the film at that tick (see "Lockstep"). A visit client
on another PC is told where the library is when it joins (a loopback address is taken
to mean the world PC); `--library URL` on the visit client overrides that.

**The owner in the house** (visit client keys, also in F1 help):

| | |
|---|---|
| T, then 1–9 | the films in the library; put one on |
| Space · [ ] · Backspace | pause/play · back/forward 10 s · stop |
| M | the radio on/off |
| R | read the book in your hand (its page is shown at the right; R again turns it) |
| E | on the television: watch; the stove: cook; the board: move a stone; a person, with the ball in hand: throw it |
| Z on the sofa | sit; the being can sit beside you |

The visit client draws the film on its own television at 480 px, about ten frames a
second, plays its sound from the screen's position (PCM from the library, kept within
0.7 s of the world's position), shows the subtitle while you are in the living room,
and plays the radio's music from wherever the radio is.

## The life over the network

`live_in_world.py --world ws://worldpc:8800` (and `run_life.py` after its infancy) lives
here through `RealisticWorld`: every tick it perceives the observation (and, with vision,
the rendered view: to the feature hosts as raw frames with borrowed senses), the motor
cortex acts, the owner's words are answered through the Mind and said aloud, and at
01:00 it goes to bed and the night runs. `brain/embodiment/realistic.py`'s `MirrorRooms`
runs this world's own `mirror_mark` scenario on the living body for the embodied mark
test (`mark_test(..., rooms=MirrorRooms(world, being))`).

Measured here (4-core CPU container; Godot 4.4.1; a tiny brain; lockstep; 200 ticks after
20 warm-up ticks; `--no-mind`), per tick, the brain's part and the world's (`act` until the
observation after the world's step, including the render):

| | ticks/s | per tick | world | brain |
|---|---|---|---|---|
| headless (no view) | 35–43 (was 17–20) | 23–28 ms (was 50–58) | 6 ms (was 16–26) | 17–22 ms |
| rendered 64×64 view, Xvfb + llvmpipe (software GL) | 2.7 | 376 ms | 261 ms | 115 ms |
| rendered 224×224 view (a brain seeing at 224), Xvfb + llvmpipe | 1.6 | 642 ms | 484 ms | 158 ms |

Under lockstep the world used to wait for its physics frames (60 a second): the observation
left at the next frame's poll and the being's answer was read at the one after, so a tick
took at least two frames whatever the brain did. Now the observation is flushed as soon as
it is built, and the world ticks as soon as every connected being has acted, from its idle
loop too; things are held still under lockstep, so no step waits on physics. The
world's own step and the observations cost under 2 ms; with a client that answers at once
it does about 180 ticks a second, from 30 (`python scripts/bench.py godot`; `--timing N`
makes the world print what its ticks cost). The headless row was measured again so (two
runs each, the old and the new code alternately on a shared machine); the rendered rows are
the earlier measurement, the render being most of them. With a film playing in front of
the being, about 140 ticks a second: each tick waits for that tick's frame from the library
(asked for a tick ahead, over a threaded request that is back within a frame).

**Lockstep.** Everything a being perceives under lockstep is decided by the world's ticks,
never by how fast the world PC, the library or the network happened to be, nor by how many
frames ran between two ticks:

* a tick's observations wait for what the library still sends them: the film's frame at
  that tick, the dialogue of a film put on in it (its lines said before the observation
  leaves). A tick waits too while the catalogue, a film's dialogue or a book's pages are
  on their way;
* a thing put down is held still where the world put it: only the world's rules move it
  (a nudge, a kick). A kicked ball rolls in the tick it was kicked, as the reference
  world's does (up to 1.6 m, stopped by what it meets); by physics it would have rolled
  as far as the frames between two ticks took it;
* the people's and visitors' figures move by ticks (each frame shows the pose of the
  tick), and the fire flickers by the world's time.

What still comes when it comes, in both worlds alike: a person's answer from a language
model (`docs/people.md`) and a visitor's words through the ASR host. A being that stops
acting while it stays connected (a client that hung, or a test that failed and left its
connection open) holds the others only `--lockstep-patience` seconds.

The rendered rows are CPU software rendering sharing four cores with the brain (which is
why the brain's own time rises too); on the world PC's GPU a 224×224 view takes a few
milliseconds. Real time needs 5 ticks a second (200 ms a tick, the world's `TICK_SECONDS`);
the Spark's brain per tick is the figure to measure on the first day (`/latency` at the
life's terminal prints it).

## What a being can sense

The contract and its meanings are the reference world's (see `docs/world.md`, "Contract
semantics"). This includes the frame, tick order, eye heights, Seen geometry, the 90°
field of view, 25 m sight, light ≥ 0.05, labels within 2.5 m, opaque body ids and names
only once introduced. It also includes mirrors as mirrored images with the light's path
length, marks seen within 3 m on the side facing the eye and felt only by `touch`,
hearing by distance and walls, the needs, and the verbs with their wording. What differs
is how it is computed. Sight is ray casts against the real collision geometry. Hearing
is a ray through the walls, doors, windows and fences. Bodies are CharacterBody3D
capsules that slide along what they hit.

## Differences from the reference world

* **A video call through the tablet** (`docs/calls.md`) is taken by both worlds, the same
  protocol (`scripts/video_call.gd`, `net_server.gd`, `net_gate.gd`: `/call`, `/call.js`,
  `/api/call`); the Godot world draws the caller's picture on the tablet's screen, and sends the
  caller the being's eyes only when it has a view (a rendered world): it makes none for the call.

* **A shared screen** (`world/screen_share.py`, `docs/films.md`: how YouTube is watched
  together) is taken as in the reference world: the door (`net_gate.gd`) answers `GET /share`
  and `/share.js` with the share page (and nothing else that is not a WebSocket), `net_server.gd`
  takes `share` messages and the binary pictures and sound, and `activities.gd` draws the newest
  picture on the television's screen mesh and gives it, letterboxed, to the watchers. Its sound
  goes to the beings' ears (`heard_audio`, speaker `film`), not to the visit client.

* **Walls have thickness** (0.15 m, centred on the reference wall lines). Rooms are about
  7.5 cm smaller on each side. The mirror's glass is 8.7 cm in front of the wall line,
  so path lengths in the mirror are about 0.17 m shorter. Things and furniture stand
  where the reference puts them.
* **Real collisions**: every piece of furniture blocks (the reference ignores pieces under
  0.3 m). A small thing on the floor in the way is pushed along: "you kicked the ball" /
  "you nudged the cup". Free things are rigid bodies, so a kicked ball rolls (in real
  time).
* **The owner** walks by pose from the 3D client, not by `input` axes. Both are accepted.
* **Scenarios** play live and return results through `scenario_result`. They do not run
  a built-in watcher policy, because the being is whatever is connected. With nobody
  connected, the being's body stands where the scenario put it.
* **`leave` then an immediate close.** The reference client sends `leave` and closes at
  once. Godot's WebSocket can see the close before the `leave` and then treats it as a
  dropped connection, so the body stays in the world. `RealisticWorld.leave` waits for
  the world to close the connection, which is always reliable.
* **The sun and the year**: a world with a date has Oslo's sun, cold, snow, showers and flag
  days, computed exactly as the reference world computes them (`scripts/seasons.gd`,
  `tests/test_seasons.py`); without one, the reference curve, so light, warmth and sight
  agree with it either way. What only this world shows of the year: the snow on the
  ground, the roof and the bare trees, snow falling, the trees' seasons (bare from November
  to April, autumn colours from late September), and the flag or the pennant on the pole.
* **The lamps** are the reference world's (`docs/world.md`, "The lamps"): the same lamps in the
  same rooms (`layout.gd`, an imported home's made alike), the same light in the logic, the
  same switching by the being and the people (`world.gd`, `people.gd`); `tests/lamps.json`
  checks both. Here each is also drawn: a white glass shade on its cord with a real light
  under it (an `OmniLight3D` with shadows, the day's lamp colour when the house is varied),
  its glass glowing when lit, and a switch plate on the wall; the owner's visit client and the
  replays show them lit as the world says (`lights` in the snapshot). Nothing of a lamp
  collides.
* **The household's life with it** is the reference world's (`docs/people.md`, "A life that
  asks of it"): the same household file's `life` section, the same lines, events and counts
  (`household_life.gd`, `tests/test_household_life.py`). Here Tobias's pulled face at the
  mirror is also drawn: his head tilts side to side and his eyes squint (`humanoid.gd`); his
  hands stay where they are.
* **The needs' effects** are the reference world's (`docs/world.md`, "Moving"): hungry slower,
  exhausted half speed, tired stumbling more (`model.gd`'s `Needs.pace` and `stumbling`).
* **Who saw it done.** Someone who sees a person put, take, drop or give a thing, or throw the
  ball (it lands where they may not see it), knows where it went and that the person knows it,
  in both worlds; and the person who did it, seeing
  them watch, knows at once that they saw it, in both worlds too (the reference world used
  to leave that to the person's next look round, which a box closed straight after can
  come too late for).

## Licences

| What | Licence | Where |
|---|---|---|
| Godot Engine (and Jolt Physics, built into Godot 4.4+) | MIT | godotengine.org/license, github.com/jrouwe/JoltPhysics |
| Godot's default UI font (Open Sans, bundled with the engine) | SIL Open Font License 1.1 | |
| This project's scripts, data, shaders, geometry, materials and patterns (the house's whole look) | the repository's licence | this repository |
| Your own files in `world/realistic/assets/` | yours | your machines only: never committed |

Nothing else is drawn. By the owner's decision the world uses no textures, models or
figures from third-party sites, and nothing is downloaded for it but Godot itself, from
godotengine.org or Godot's own releases on GitHub (`get_godot.py`, checked against the
release's SHA-512).

## What realism to expect

On an RTX world PC with Godot's full renderer (Forward+) at `--quality high`, you get:

* the house's own surfaces: painted panelling, pine floorboards with their grain and
  knots, red cladding with its battens, snow with a soft sheen, each with its own
  roughness, so light falls on them as on paint, wood and snow;
* a physical sky with the sun and moon moving with the clock, stars at night and
  auto-exposure;
* real-time global illumination (SDFGI), ambient occlusion and soft shadows: daylight
  through the windows, the fire flickering on the walls, the rooms' ceiling lamps lighting
  them on a winter evening.

`docs/houses.md` shows it: the same renderer, run on a CPU here. The furniture is clean,
proportioned geometry, not scanned; your own models, if you add them, are scaled into the
same footprints, so physics and sight do not change.

People are jointed figures (or your own) posed procedurally. The poses are walking, sitting,
lying, reaching with IK, pointing, waving, touching the face and turning the head to
look. They read as people but move more stiffly than motion capture. There is no cloth
or hair simulation, no facial expression and no lip sync. Speech is text, spoken aloud
by the operating system's voices with `--tts`. Sounds are events, not audio, apart from
the owner's voice.

The being sees 224×224 frames rendered with the same engine and light, including itself
in the mirror. Its own head is hidden from its own eyes but not from the mirror, so it
can see the mark on its forehead only in the glass.

**What was run where this was built**: Godot 4.4.1 (the Ubuntu archive build), headless,
and under Xvfb on the CPU: the OpenGL compatibility renderer (llvmpipe) for the tests,
and Godot's full renderer, Forward+ on Vulkan (Mesa's lavapipe), for the pictures.
Activities (`tests/test_realistic_activities.py`): with the library service and a
generated library, a being on the sofa watched a film it chose (frames at 224 px equal
to the library's, subtitles, `Heard("film")`, pause and seek), read a book from the
shelf, played Lantern Path and cooked a meal, and its rendered view showed the film on
the television (red shot, then blue after a seek); the admin token was required. A
visit client under Xvfb showed the same film on its television (screenshot); its
sound could not be heard here (no audio device). The tests
cover the whole protocol, the logic, the people and their beliefs, the scenarios, the
mirror and the rendered eyes, including the mirror reflection, an owner's own texture
and model registered and loaded in place of the house's own (`own_assets.py`), the visit
client hearing and being heard, and
the local mode. The people (headless, `tests/godot_people_checks.gd` and over the socket):
the shared talk vectors (`tests/people_talk.json`) and the soak's reproduction paced; the
household living a day in each sample home with the same spot report as the reference
world; the fridge opened, filled, shut and emptied by the being and by Marit; every research
scenario staged and played in the sample homes; a thing at a person's feet kept, a door and a
box turned to before they are opened; a being that never observes keeping the newest 600.
The being's look (headless, `tests/godot_look_checks.gd`): the same file read as the
reference world reads it, the being and the look-alike drawn in it, what the being sees of
both and the owner's view and the snapshots the same as the reference world's, the people's
looks and a robot's as they were; the pictures in `docs/setup.md` were taken under Xvfb,
the house as the project draws it, by Godot's full renderer (Forward+ on Vulkan) on the CPU
(Mesa's lavapipe).
The year (`tests/test_seasons.py`, headless): the sun, the house's clock across the changes
of summer time, the cold, the snow, the showers and the flag computed by `seasons.gd` on
825 hours of 55 dates and by Godot worlds with dates against the reference world's,
all equal, and the snow drawn white under the low January sun. The lamps
(`tests/test_lamps.py`, headless): the same lamps and switches, the same light at the same
points, the household lighting and putting out the same lamps on a winter day and night, the
being's touch, the lamp seen, an imported home's lamps made alike, and the false-belief and
mirror scenarios staged with the dark rooms lit at midwinter; the lamp-lit evening was
rendered under Xvfb (`docs/houses.md`). The Norwegian house was rendered under Xvfb in winter and summer
(`docs/houses.md`, "A Norwegian house"), by Forward+ on the CPU (lavapipe): SDFGI, SSAO
and SSIL at `--quality high`. SSR and volumetric fog (`ultra`), rigged figures of the
owner's own, VR, the microphone, text-to-speech and GPU performance can only be seen on
the world PC. So can a real visit's film night: a
feature-length film from the NAS decoded at full rate, its sound in sync on the owner's
speakers, the picture's smoothness at ten frames a second, and how it feels to sit
beside the being while it watches.
