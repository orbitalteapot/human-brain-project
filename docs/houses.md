# Houses: the designed house, varied, and the owner's real home

The being lives in a house before it lives in a robot body, and the house is getting it
ready for that body. It happens in stages:

1. **It grows up in the designed house, varied constantly.** The house of
   `world/realistic/data/house.json` (the reference world's house, the same rooms, ids
   and spots), with the light, the materials, the furniture's places, the clutter on the
   surfaces, which doors stand open and how far the curtains are drawn changed every day
   by a seeded variation. What it learns is rooms, beds and doors, not one picture of
   them.
2. **It moves into a scan of its owner's real home** before the robot arrives: a phone
   scan, imported once (`python -m world.realistic.import_home`), loaded by both worlds
   instead of the designed house. It learns the rooms it will really live in.
3. **The robot arrives** in a home whose rooms, doors and furniture it already knows, in
   the same metres and the same places.

Both worlds read one house description (the JSON format of `house.json`): the realistic
world draws it (`scripts/layout.gd`, `builder.gd`), the reference world builds its
`Place` from it (`world.place.place_from_house`, `load_place`). For the designed house the
two are identical to the reference world's own `default_place()` (`tests/test_houses.py`).

## A Norwegian house

The being is from Norway (the owner's choice; `world/locale.json`), so the designed house
is drawn as a Norwegian house: the same plan, rooms, ids and spots as the reference
world's, only its look changed (`house.json`'s `look`, visual only). Inside, the walls are
painted wood panelling, each room its own light colour (warm white, pale blue in the
bedroom, pale green in the hall, ochre in the study), with white trim, and the floors are
pine boards (the kitchen keeps its tiles). The open fireplace is a wood-burning stove
(vedovn): a black cast-iron stove with a glass door, on a slate floor plate, its flue going
into a white chimney, birch logs beside it. It is still the furniture `hearth`, with the
same footprint and spot: lit, the fire glows behind the glass and its light falls into the
room, and the routines and scenarios that light it are unchanged. Outside, the house is
clad in red-painted boards with battens over the joints, the roof is dark, the fence
white. Inside the front door stand a shoe and boot shelf and coats on their pegs. In the
garden a white flagpole flies the Norwegian flag on Norway's flag days (from 08:00, 09:00
in the dark months, to sunset and by 21:00) and the pennant (vimpel) the rest of the time,
and an iron fire pit holds the Midsummer Eve bonfire (sankthansbål), lit from 20:30 to 23:00
on 23 June while the household is out in the garden. The flagpole, the fire pit and the
shelf are scenery, drawn only (the bonfire is light, not a fire in the logic): they block nobody and hide nothing, in
either world. An imported home has no `look`, and is drawn as before.

The garden follows the year where the house is when the world has a date (`docs/world.md`,
"The year where the house is"): snow on the ground (in patches below 5 cm; the gravel
path stays clear, as swept), on the roof and on the bare trees, snow falling in a snow
shower; the trees bare from November to April, in leaf from May (a lighter green), in
autumn colours from late September. Without a date it is summer, as the house was drawn.

![The house in winter: 21 January, a flag day, 22 cm of snow, noon](house-winter.png)

![The same in summer: 15 July, the pennant flying](house-summer.png)

![The garden through the living-room window in a snow shower, 22 January](house-window-snow.png)

![The wood-burning stove lit on a winter evening, 17:30 on 21 January](house-stove.png)

![The hall: the shoe and boot shelf and the coats inside the front door, pine floorboards](house-hall.png)

![Midsummer Eve, 21:45: the bonfire in the fire pit, the light evening, the pennant](house-midsummer.png)

![A winter evening, 17:30 on 21 January: the living room lit by its ceiling lamp, the stove lit](house-lamps.png)

Every room has its ceiling lamp, a white glass shade on a cord with a real light under it
and a switch plate on the wall by the room's way in (`docs/world.md`, "The lamps"). Snow is
drawn white in winter light: the sun is warm only near the horizon (Oslo's January noon sun,
8° up, is white), the snow's own colour is a near-white with a soft sheen, and lying snow
turns a share of the sky's ambient a cool blue-white, so its shade is blue-grey, not beige.

This is the house as the project draws it, rendered by Godot's full renderer (Forward+ on
Vulkan, `--quality high`: SDFGI, SSAO, SSIL, soft shadows), the one a world PC draws with on
its GPU from a desktop (`./hbp setup world --display`), but run here on a CPU (Mesa's
lavapipe, under Xvfb), by `python scripts/house_pictures.py --xvfb`
(`scripts/house_pictures.gd` places the cameras). Every surface is the house's own (`assets.gd`: each role's colour and roughness, and the
panelling, floorboards and cladding drawn as patterns at start); nothing is downloaded.
Textures of the owner's own for these roles (`wall_panel`, `floor_pine`, `wall_cladding`,
`trim_white`, `fence_white`, `roof_dark`, `snow`), if they register any
(`docs/realistic-world.md`, "Your own files"), take their place. A role the day's variation
swaps (`--vary`) is drawn with the swapped material; one it keeps as drawn keeps the
house's look.

## The large house

The designed house is a large one-storey Norwegian house of 12 x 18 m (216 m²) in a garden all
round (26 x 33 m inside the fence), so there is much to do and to explore. Its first five rooms
are the old house's, with the same ids, spots and paths (the scenarios, the routines and what was
learned there carry over); behind them a north wing and, in the east garden, an outbuilding:

| Room | What there is |
|---|---|
| hall | the front door, the boot and shoe shelf and the coats; the mirror |
| living room | the wood-burning stove, the sofa (Nora's sofa bed), the television, the basket and ball |
| bedroom | **the being's own**: its bed, the bedside lamp, a chest of drawers (`dresser`: a teddy, socks); a window to the west |
| kitchen | as before, and a window to the east; an arch to the dining room |
| study | the owner's study: the desk, its computer, the tea tin, *Lantern Path*, the shelf of books |
| dining room | the dining table with four places, the sideboard (candles, a tablecloth); the pantry off it |
| pantry | a shelf of jam and flour, and a cookie jar with a lid and cookies in it |
| back hall | the corridor of the north wing, with the back door to the terrace |
| playroom | the toy chest (blocks, a toy car, a doll), a low table with paper and crayons, a toy shelf (a jigsaw puzzle, cards), the drum, a beanbag |
| bathroom | the bath (lie in it), the toilet, the basin (drink), a cabinet (a rubber duck, a towel); the sauna off it |
| sauna | its slatted bench (sit, lie) and its stove |
| Nora's room | her bed, her wardrobe (a scarf, mittens), a desk with a bike lamp |
| laundry | the washing machine (a shirt in it), the laundry basket, a cupboard (pegs) |
| library | two bookcases (the owner's books past the study shelf's), the reading armchair and its lamp, and the music corner: **the piano** |
| workshop | the workbench (a hammer, a birdhouse), the tool cupboard (screws, the bird seed) |
| shed | the woodpile and its firewood, the sledge |
| garden | the terrace and garden table by the back door, the swing, the sandbox, the vegetable patch (carrots), two flower beds, the bird feeder, the rain barrel and the watering can, the mailbox by the gate (a letter each morning), the bench, the tree, an apple tree and two more, a football; hedges, bushes, flowers along the house, gravel paths and stepping stones; beyond the fence the forest edge and the hills |

Every room has its ceiling lamp and switch, and every room but the two halls a window. Cupboards,
drawers, the toy chest, the wardrobe, the washer, the mailbox and the tool cupboard open like the
fridge: what is in them is out of sight and reach until opened.

**Things to do, with the being's own verbs** (`world/pastimes.py`; the realistic world's
`scripts/pastimes.gd` is its twin, and `tests/test_large_house.py` plays the same steps in both):
`play` or `touch` the **piano** sounds a note (the next of a C major scale, or `piano:G4`), a
`piano` sound heard through the house as the radio's music is; the **drum** booms. `play`
`blocks` stacks a tower (it falls at 8, with a crash), `play` `puzzle` fits a piece (24 make the
picture), `play` `cards` deals a card to it and to whoever is near (the highest wins); holding the
crayons, `touch` or `play` the `paper` draws on it. Holding the watering can, `touch` the rain
barrel or a tap fills it and `touch` a flower bed or the vegetable patch waters it; holding the
bird seed, `touch` the bird feeder fills it (it empties over four days, and birds sing at it by
day). `play` the swing, the sandbox (a sand castle; when snow lies, a snowman of its snow, a ball
at a time: three make it, and it melts with the snow) and the sledge (only on snow). The beds and
the patch follow the year: under snow, bare, growing, in flower, ripe in August and September.
**Watered, they grow**: from April to October (no snow), each day a bed was watered it grows a
quarter (`growth`, 0 to 1), and left dry two days or more it wilts (`wilting`), losing a tenth a
day; the garden is tended (grown) when the house begins. The **carrots** on the vegetable patch are
picked (`grab`) when grown: the patch then grows again from nothing, and watered over days (four,
from nothing) a new crop is on it (`carrots`: `ready` or `growing`). `Seen.state` says what each is
now (`tower`, `pieces`, `marks`, `season`, `watered`, `growth`, `wilting`, `carrots`, `seed`,
`birds`, `swinging`, `castles`, `snowman`, `full`). The Godot world draws what changes, in the
house's built-in look (`house_props.gd` `show_thing`, `show_furniture`): the tower as high as it
is, the crayon marks on the paper, the snowman in the sandbox, and the beds' plants as grown
(smaller, lower) and wilted (yellowed, drooping); `tests/test_garden_growth.py` plays the same
garden in both worlds.

**Exploring is logged** with the household's other life events (`household_life`'s log, the
household status's `life`): `explored` the first time a being comes into a room, `found` each time
it opens a container (which, what it is, the kinds of things in it, and whether it was the first
time). The world's snapshot has `pastimes`: what was played, the toys' and the garden's state
(the beds' growth, the crops picked, the snowmen), and the rooms and containers each being has
been in.

**The old house** is kept as the named house `small` (`world/realistic/data/houses/small.json`;
`--home small` in both worlds, `world.place.load_place("small")`, `small_place()`): five rooms and
the front garden, for tests and small PCs. The household lives in it as in any house, the steps
that need what it has not (the post, the drum) left out; the scenarios stand where they were
written, as in the designed house.

**Cheap on a small PC.** What the large house adds is drawn in the house's own look, with no files
of any kind (`scripts/house_props.gd`, `decor.gd`). Small parts (the piano's keys, books, plants,
chair legs, the garden's flowers and stones) and every decor item are drawn only near the eye
that looks (Godot's visibility ranges: each eye its own), the pictures, plants, wall shelves,
flowers and stepping stones are left out at `--quality low`, and the far hills and forest are a
few low-poly shapes without shadows. `tests/test_large_house.py` measures the frame time and
memory of both houses in the realistic world (below, "What the large house costs").

### What the large house costs

Measured on this repository's shared 4-core machine (no GPU: Godot's Vulkan renderer on Mesa's
lavapipe, under Xvfb, a 480 x 270 window, `--quality low`), by `tests/test_large_house.py`
(`tests/godot_house_checks.gd cost`): a camera at the rooms and garden spots both houses have,
turning, 24 frames each; and the reference world's ticks with one being and three people.

| | the small house | the large house |
|---|---|---|
| shapes drawn in the scene (geometry instances) | 1,178 | 3,201 |
| draw calls a frame, median (90th centile) | 1,130 (2,166) | 2,646 (5,373) |
| frame time on the CPU renderer, median (the machine busy with other work) | 1.8 s | 2.4 s |
| Godot's static memory / video memory | 121 / 105 MB | 155 / 118 MB |
| reference world, ticks a CPU second (one being, three people) | about 980 | about 600 |

So the large house costs about 2.3 times the draws and 25 % more memory; on a GPU the frame is
a few milliseconds either way. The reference world looks at more than three times as much in
it: a look leaves out what a full-height wall of the eye's own room hides before testing it
(exact: `tests/test_large_house.py` checks that what is seen is the same), which halved its
cost; the old house is the named house `small` for a small PC (`--home small`).

## Varying the designed house

Off unless asked for — tests and scenarios that need a fixed house get the house as drawn.

```bash
# the realistic world: a new variation each world day (the default), or only at start
godot --path world/realistic -- --server --vary --vary-seed 7 --vary-level 0.6 [--vary-every day|start]

# the reference world served (the same flags; the house is varied at start)
python -m world.server --vary --vary-seed 7 --vary-level 0.6        # or --home flat
# the life in the reference world in process (each copy of the house its own seed)
python live_in_world.py --world inprocess --vary --vary-level 0.6 ...
python run_life.py ... --vary            # growing up: the copies varied anew each accelerated day
```

`--vary-seed` defaults to `--seed`. `--vary-level` (0..1, default 0.5) scales every range
towards the house as drawn: level 0 is no variation at all, level 1 the full ranges below.

**One record, both worlds.** The variation is pure arithmetic on a hash of (seed, day,
name) — `world/variation.py` and `scripts/variation.gd` compute exactly the same record,
so the reference world and the realistic world, given one seed and day, are one varied
house (`tests/test_houses.py` checks the Godot record against the Python one). The
reference world takes it at construction (`world.variation.varied_place(house, seed, day,
level)`) and can be varied anew in place (`vary_world(world, seed, day, level)`, which
`run_life.py --vary` calls at each accelerated day); the realistic world varies itself at
each new day.

**The ranges** (`world/realistic/variation.json`, what level 1 reaches):

| what | range | the house as drawn | notes |
|---|---|---|---|
| sun azimuth | −70 .. +70° | 0 | the house turned against the sun: light comes in through other windows |
| sun elevation | ×0.65 .. ×1.3 | ×1 | a low winter sun or a high summer one |
| day shift | −1 .. +1 h | 0 | sunrise and sunset earlier or later |
| sky turbidity | 2 .. 9 | 4 | clear to hazy |
| cloud | 0 .. 0.65 | 0 | the share of direct sun lost |
| sun colour | 4300 .. 6800 K | 5800 K | also the daylight bounced indoors |
| lamp colour | 2300 .. 4300 K | 2900 K | |
| indoor intensity | ×0.7 .. ×1.3 | ×1 | the daylight fill and the lamps |
| a lamp lit at the day's start | 50 % | off | each lamp among the things (the bedside lamp); the rooms' ceiling lamps start off and are the people's |
| an inner door open | 60 % | shut | the front door never (`doors.never`) |
| curtains | 25 .. 100 % open | no curtains | never fully shut |
| materials swapped | 85 % per surface | as drawn | floors per room, walls, exterior, fabric, wood |
| colour shade | ±20 % per channel | none | each floor, the walls, each piece of furniture |
| furniture moved | up to 0.35 m | in place | sliding along the wall it stands against; built-ins fixed |
| clutter | 0 .. 10 small things | none | mugs, plates, bottles, vases, plants, magazines, toys, keys, remotes, candles |

What the light changes is **what is seen**, never the logic: the reference world's sun
level, waking and needs are those of the house as drawn. The curtains are drawn in the
realistic world only (visual: sight and light in the logic pass the window as before).

**Materials** are swapped among the house's own: beside each role the house uses, it
draws alternatives for the variation (`floor_wood_dark`, `floor_oak`, `floor_carpet`,
`floor_tiles_dark`, `wall_paint`, `wall_paint_warm`, `wall_wallpaper`,
`wall_exterior_brick`, `wall_exterior_wood`, `fabric_wool`, `fabric_velvet`,
`fabric_linen`, `wood_oak`, `wood_walnut`), each with its own colour and roughness. Where
the owner registered a texture of their own for a role but not for its alternative, the
alternative is drawn with that texture, coloured like the alternative.

**Furniture moves within its room and never blocks.** Each movable piece tries up to 8
seeded displacements and takes the first that keeps it inside its room, clear of the
other furniture (5 cm), out of every doorway and the 0.9 m before it, at least 0.45 m
from every research scenario spot (`designed_spots`: where scenarios stand bodies and put
things; a spot "on" a piece — the tin on the desk, the box on the sofa — stays on it),
from where bodies appear, and 0.3 m from the waypoint paths people walk; its approach
stays reachable, and what stands on it moves with it. A piece in a corner, a built-in
(`fixed`: the counter, sink, stove, hearth, shelf, and an imported home's fridge, toilet,
bath...) or one someone is sitting or lying on when the day changes stays where it is.
The scenarios play the same in a varied house (`tests/test_houses.py`).

**The research scenarios in a home.** In the designed house, varied or not, a scenario
stands bodies and puts things exactly where it was written to. In any other house
(`world/stages.py`) the same staging is laid out around what the house has: the free floor
of the room it calls the living room for the ball, the basket and the box, with the being
where it sees them and another room Tobias goes to that has no sight of them (even with every
door open); the tin where the house keeps it, and a room Ingrid comes in from; the mirror and
the floor before it; the television; a window of the living room onto the garden, with a
door out, for the second-order scenario (whose answers then follow what Tobias actually saw:
`truth.tobias_saw_marit`). A house without what a scenario needs is told so ("film: this house
has no television"). A fork's world is built in the house the life lives in
(`docs/research/protocols.md`). Tested on the sample imports: false and true belief,
unexpected contents, the mirror and the look-alike play in the two-room scan; second order
in the scan with its front door labelled. The realistic world (Godot) stages them the same
way (`stages.gd`, with its own walls and furniture for free floor and sight, so a spot may sit
a grid cell or two from the reference world's, always in the same room) and says the same of
what a house lacks; the same scenarios play there in the same homes (`tests/test_houses.py`).
Playing them there needed two more things the reference world already had: people who see
someone put a thing somewhere know where it went even when the thing is out of their sight
(`witness`, behind a table in the scan), and a person turns to a shut door on their way
before opening it (Tobias stood by the bedroom door, "too far to reach", for ever).

**The variation is reported** so the research record can store it: the realistic world's
`hello` (and admin `house`, with the last 30 days) has `house: {name, source, vary,
variation}`; each new variation is a `house` entry in its log (admin `log`) and a printed
line; its snapshot carries `house` (`designed/<seed>/<day>/<level>`). In process,
`world.variation.house_info(world)` / `world.homes.house_of(world)` give the same, and
`vary_world` logs a `house` entry. The visit client draws whatever house the world says
it is, and follows it when the day's variation changes.

## Scanning your home

Any iPhone or iPad with LiDAR: an app built on Apple's **RoomPlan** that exports the room
as **USDZ** (RoomPlan's own export: parametric walls, doors, windows, openings and
categorised furniture), or as RoomPlan's **JSON** (the CapturedRoom/CapturedStructure
data many RoomPlan-based apps can export). Without LiDAR or RoomPlan, a mesh-scanning app
(Polycam and others) that exports **glTF/GLB**, with a labels file (below).

What to scan:

* every room the being will live in, in one session where the app can (RoomPlan joins
  rooms into one structure), including the hall and the front door;
* doors and windows (shut or open: RoomPlan sees both; the house's doors start shut);
* the furniture as it really stands: beds, sofa, tables, chairs, cabinets, fridge, stove,
  sink, TV. Small things are not scanned: the household's things (the cup, the book, the
  tea tin, the ball...) are put on the right surfaces by the importer;
* walk slowly, keep the phone level, finish each wall's ends so the corners close.

RoomPlan does not see mirrors: say where yours hangs in the labels file, or the importer
assigns one (and says so).

**Privacy.** The scan is the plan of the owner's home. It stays on the owner's machines:
the importer reads a local file and writes a local folder; nothing is uploaded, and the
running system never reaches the internet. `world/realistic/homes/` is git-ignored, so a
home is never committed. Copy the home's folder to the world PC yourself. The research
record stores the house's *name* and the day's variation, not the plan.

## Importing it

```bash
pip install usd-core          # once, to read RoomPlan's USDZ (JSON and glTF need nothing)
python -m world.realistic.import_home ~/Downloads/Room.usdz --out world/realistic/homes/flat/
python -m world.realistic.import_home ~/Downloads/room.json --out world/realistic/homes/flat/
python -m world.realistic.import_home ~/Downloads/scan.glb --out world/realistic/homes/flat/ --labels labels.json
```

It writes `homes/flat/house.json` (and, for a mesh scan, `scan.glb`) and prints what it
did:

* **found** — every piece of furniture with its kind and room, the front door;
* **assigned (not in the scan)** — what it had to place itself (a mirror on the longest
  free stretch of wall in a hall, bedroom or bathroom);
* **missing** — the research spots it could not find (a desk, a shelf, a hearth, a
  window to the outside, a door to the outside...) and what happens instead (the tea
  tin goes on the table);
* **notes** — the rooms and their areas, where each of the household's things went, the
  rooms the household's routines name that this home calls something else.

The same report is kept in `house.json` (`import`). What it does:

1. **Straightens the scan**: turns it so the walls run along x and y (the length-weighted
   mean direction of the walls), moves it so the house starts at (0, 0) — `source.rotate_deg`
   and `source.offset` in `house.json` are that transform, so the robot's map can be
   registered to the scan's own frame later. Walls within 6° of the axes are made exact;
   other angles are kept.
2. **Walls**: the two faces of a partition scanned from both rooms become one wall
   between them; a wall broken at a junction becomes one; ends near another wall meet it.
3. **Rooms**: the floor inside the walls (doors counted shut) split into its enclosed
   spaces, each a room drawn as rectangles; named from the labels, then RoomPlan's own
   room labels (living room, bedroom, bathroom, kitchen, dining room), then what is in
   it (a bed: a bedroom; a fridge, stove or oven: a kitchen; a toilet or bath: a
   bathroom; a sofa, TV or fireplace: a living room), else a hall (long and narrow) or a
   room. Spaces under 0.6 m² are scan gaps.
4. **Doors, windows, openings** go on the wall they are in; a door opens into the house,
   into a room off a hall, else into the smaller room. A door with outside on one side
   is the **front door**; outside it the importer puts the porch, a garden band, the
   gate and "away" (where people come and go).
5. **Furniture** becomes the world's kinds, the first of each with the designed house's
   id: bed `bed`, sofa `sofa` (a seat and a back, three seats), the first table in a
   kitchen or dining room `table` (a second table elsewhere is the `desk`), a low kitchen
   cabinet `counter`, a cabinet 0.5–1.7 m high outside a kitchen `shelf`, refrigerator
   `fridge` (its door opens: what is put in it is inside, unseen while it is shut), stove `stove`, oven `oven`, sink `sink` (`drink`), television `tv` (its
   screen facing the room: films play on it), fireplace `hearth` (a fire to light),
   chairs, toilet and bench with a seat, the bath to lie in, storage, washer, dishwasher,
   stairs. Each faces away from the wall it stands against; each gets a place to stand at
   it.
6. **The household's things** (from the designed house: the cup, apple, bread, ball,
   book, lamp, the tea tin with the buttons in it, basket, radio, board, eggs, potatoes)
   go on the surfaces they belong on, or the nearest equivalent.
7. **Waypoints** in every room and at both sides of every doorway, with turns where
   furniture is in the way; the rooms the household's routines name (living room,
   kitchen, bedroom, study, hall, garden) are mapped to this home's (`room_aliases`).
8. **Research spots** (`spots`): the mirror and where to stand before it, the bed, sofa,
   kitchen table, counter, shelf, desk, TV, sink, stove, fridge, hearth, the front door,
   a window to the outside, the living room, kitchen and bedroom.

**The household.** Its routines were written for the designed house: they name its spots
(the porch, the front door, the kitchen, the study, the hearth, the stove, the sofa). In
an imported home each is mapped to the home's own (`world/household_spots.py`), so the
household lives in any house (`"household": true` in `house.json`; `false` keeps them out,
and real people visit):

* a spot the home has under that name is itself; one it has under another name is that
  (the door to the outside for `front_door`, a fireplace for `hearth`, the stove, another
  seat for `sofa`, the same kind of thing for a thing);
* a room the home does not have is the room the importer names for it (`room_aliases`:
  no kitchen here, so the kitchen is the living room);
* the porch and the garden only if a door leads outside; a scan without its front door is
  entered and left by the room nearest the gate, as if by a door the scan missed (label
  the front door and they use it, and Marit locks it at night);
* a spot it has nothing like is left out of the routines, with the lines about it: with
  no hearth Marit lights no fire and does not say "There, the fire is lit"; with no stove
  Nora cooks nothing and does not call dinner. A model hosting a person asking for a goal
  that needs it is told so ("cook: there is no stove in this house").

The days the year keeps in Norway (`docs/people.md`, "Their days in Norway") are made of the
same spots, so they map the same way: Christmas Eve dinner is in the room the home calls
the kitchen; on the seventeenth of May and Midsummer Eve, in a home with no door to a garden,
the household stays in and the lines about the garden go unsaid.

The importer's report says what each became (`the household's routines here`, also in
`house.json`'s `import.household`). The designed house, varied or not, is unchanged:
every spot is its own. A home imported before this says `"household": false`: set it to
`true`, or import it again. The realistic world (Godot) maps them the same way
(`household_spots.gd`, read by `people.gd`), so both worlds live in a home with the same
household: `tests/test_houses.py` checks that the two say the same of every sample home,
and lives a day in them in Godot. Its admin `household` reply has the same report
(`spots`).

### The labels file

For a plain mesh scan it draws the rooms and says where the doors and things are; for a
RoomPlan scan it can name rooms, add or correct things, and say where the mirror and the
front door are. Coordinates are the **scan's own plan coordinates**: metres, x = the
scan's X, y = −Z (a Y-up scan seen from above — what Blender's top view shows after
importing the glTF). Optional `"up": "z"` and `"scale"` (metres per unit) for meshes
exported otherwise.

```json
{
  "rooms": [
    {"name": "living room", "polygon": [[3.0, -2.0], [7.7, -0.3], [6.3, 3.5], [1.6, 1.8]]},
    {"name": "bedroom", "rect": [7.7, -0.3, 10.5, 0.7]},
    {"name": "study", "mesh": "Floor_study"},
    {"name": "kitchen", "at": [5.0, 1.0]}
  ],
  "doors": [{"at": [7.2, 1.1], "width": 0.9}],
  "windows": [{"at": [5.3, -1.1], "width": 1.2}],
  "openings": [{"at": [6.0, 2.0], "width": 1.4}],
  "things": [
    {"mesh": "Mesh_017", "kind": "sofa"},
    {"kind": "table", "at": [5.1, 0.9], "size": [1.2, 0.8, 0.75], "facing": -70},
    {"kind": "fridge", "box": [3.2, -1.2, 3.9, -0.5, 1.8]},
    {"kind": "desk", "at": [9.0, 0.2], "size": [1.4, 0.7, 0.75], "id": "desk"}
  ],
  "mirror": {"at": [8.4, 0.6], "width": 1.0, "bottom": 0.2, "top": 2.0},
  "front_door": [6.0, -1.0],
  "show_scan": true
}
```

* `rooms`: a `polygon`, a `rect` [x0, y0, x1, y1] or a mesh node's footprint (`mesh`) —
  for a mesh scan the walls are these outlines' edges (a shared edge is one wall); `at`
  only names the room around that point.
* `things`: a mesh node by its name (`mesh`), a box [x0, y0, x1, y1, height], or `at`
  with `size` [width across its front, depth, height] and `facing` (degrees, the
  direction its front faces in scan coordinates). `kind` is the world's kind (sofa, bed,
  table, desk, chair, fridge, stove, oven, sink, counter, shelf, storage, television,
  fireplace, toilet, bathtub, ...); `id` overrides the id.
* `front_door`: a point near the door that leads outside, when there are several;
  `rotate_deg`: the turn that straightens the scan, if the walls' own direction is not
  the one wanted; `wall_height` (mesh scans, default 2.5 m).
* `show_scan` (mesh scans; default true): the realistic world shows the scanned mesh —
  walls, floor and furniture as photographed — with collisions, doors and things from the
  description (its own walls and furniture are not drawn; `--hide-scan` draws the
  description instead).

## Living in it

```bash
# the realistic world, on the world PC (the home's folder copied to world/realistic/homes/flat/)
godot --path world/realistic -- --server --home flat [--vary --vary-level 0.3]
# the reference world in process, and the life
python live_in_world.py --world inprocess --home flat ...
python run_life.py ... --home flat
```

`--home` also takes a path to a home's folder. The visit client needs no flag: it draws
the house the world says it is (an imported home's description comes with the join; to
see a mesh scan's own mesh on the visiting PC, copy the home's folder there too —
without it the house is drawn from its description).
`--vary` works in a home too: the real rooms, in other light and with things moved a
little, so it does not learn one picture of its real home either.

In Python: `world.place.load_place("flat")` (or `world.homes.place_for("flat", vary=...)`)
and `World(place=..., people=False)`. Each world takes its own copy of the place's doors,
mirrors, furniture and rooms (`Place.own`), so one loaded home can build many worlds: a door
opened or locked in one is shut and unlocked, as built, in the next.

## Moving in

The procedure for the move from the designed house to the real home:

1. **Scan** the home (above) and **import** it on the owner's machine.
2. **Read the report**; fix what it got wrong in a labels file (a room's name, a desk the
   scan called a table, where the mirror and the front door are) and import again.
3. **Look at it**: start the realistic world with `--home NAME` and visit it
   (`--visit` / `--local`); walk the rooms, open the doors, sit on the sofa.
4. **Stop the life** at a night's end (it is saved), restart the world PC's world with
   `--home NAME` (the same `--vary` settings at a lower level if wanted), and **start
   the life with `--home NAME`**. A world served elsewhere is asked what house it is
   (`hello`): the life warns if it is not the one `--home` names.
5. **The move is noted**: the life keeps its house history beside the checkpoint
   (`<checkpoint>.houses.json`: each house, from when, in which world) and says the move
   when it starts. The research record gets the house in the life's `life.start` row
   (`house`: its name, where it came from, the day's variation) and the move as a `world`
   row of kind `house.move` (`world.homes.move_record`: from, to). Nothing is erased: its memories of
   the designed house are kept — it remembers where it grew up, and rooms with the same
   names and things with the same ids carry what it learned over.
6. **Before the robot**: live in the home long enough to know it, by day and by night.
   The home's plan is the real home's, in metres, aligned to its walls; `source.rotate_deg`
   and `source.offset` give the way back to the scan's frame for the robot's map.

## Limits

* One storey (the large house too); walls are straight (oblique walls are kept, curved ones become their
  chords); rooms are unions of rectangles in the aligned frame (a room at an odd angle
  is its bounding rectangles).
* A scanned object turned off the walls' axes is its axis-aligned bounding box.
* The fridge opens and closes like the box's lid (`opens` in `house.json`; a fridge
  imported before is openable all the same): the being and the people open it, put
  things in and take them out, and what is in it is out of sight and reach while it is
  shut. The realistic world (Godot) does the same: its door swings open (drawn as a cabinet
  with shelves behind a hinged door, `props.gd`), what is in it is drawn only while it is
  open, the snapshot says `opened` and marks what is in it `hidden`, and the visit
  client's E opens and shuts it (or puts in it what you hold).
* RoomPlan does not see mirrors, small things, lamps or curtains: the importer assigns or
  places them, and says so. A home whose description has no `lights` gets a ceiling lamp in
  each room when either world loads it (`world/place.py`'s `room_lights`, `layout.gd`): over
  the middle of the room's largest rectangle, 0.3 m below the ceiling, its switch 0.25 m past
  the room's first doorway, 0.12 m off the wall. To put them where the home's own lamps
  hang, add `lights` to its `house.json` (`id`, `kind`, `room`, `at`, `z`, `switch`, `light`;
  the designed house's are an example).
