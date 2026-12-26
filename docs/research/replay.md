# Research: watching a session again

The research record holds the entity's side of a session: what it heard, said and did,
and its inside. Researchers also need the world's side, to code behaviour and to check a
claim ("it walked up to her after she said its name"). Where was everyone? How did they
stand? What did they hold? Which doors stood open, which lights were on, what time was it?
The world writes that as **world snapshots** while a session is open. The record seals
each snapshot file into its chain, and two replays play it back. One runs in a browser,
from above, beside the record's words and traces. The other runs in the realistic world,
in 3D, from any angle.

| Part | What it does |
|---|---|
| `world/snapshots.py` | The format. The reference world's writer (`SnapshotWriter`). A reader for both worlds' files. |
| `world/realistic/scripts/snapshots.gd` | The realistic world's writer (`--snapshots DIR`). |
| `brain/research/replay.py` | Seals files into the record (`replay` rows) and checks them against it. Builds the browser replay and the 3D replay's folder. Forgets a person in the files. |
| `world/realistic/scripts/replay.gd` | The 3D replay (`--replay DIR`). |

## Recording

**In the life.** The life does this itself: once `live_in_world.py` has its record and
its world, it calls

```python
from brain.research import replay
snapshots = replay.wire(record, world)      # ... and snapshots.close() when the life ends
```

and closes the writer when the life ends (a segment still open then is sealed and gets
its `replay` row before `life.stop`). A world it cannot record (the fake room, a robot
body) gets nothing.

**The life under its own account** (`--research-socket`: the record written by its writer
process, `brain/research/recorder.py`, under another account). The life cannot write into
the record's folder, and the writer cannot read the life's. So the life writes its
snapshot segments into its own research folder (`--research-root`, `replay/`), and as
each is sealed (a session's end, the life's end) **sends it through the writer**
(`replay.send`; the writer's op `replay`, in 512 kB pieces): the writer keeps it in the
record's `replay/` folder (0640, the readers' group), checks that its bytes hash to what
the life sealed, refuses a different file of the same name, and writes its `replay` row
itself. The life's copy is then removed. So the files sit with the record, the readers
read them, and a withdrawal's record pass, which runs inside the writer
(`governance.record_pass`), rewrites them there. A segment still open when someone
withdraws is in the life's folder until its session ends.

- **The reference world in process.** `wire` attaches a `SnapshotWriter` that writes to
  the record's `replay/` folder (`research/replay/`) while a research session is open.
- **The realistic world** (and the reference world served, `python -m world.server`).
  `wire` drives the world's own writer over its admin socket (the admin message
  `snapshots`, with the life's being token: the one admin message it may send, ops
  `begin`, `end` and `status`; `world/join_tokens.py`, `BEING_MAY`). Start the world with
  the writer:

  ```bash
  godot --path world/realistic -- --server --snapshots /data/snapshots --snapshots-when session
  python -m world.server --snapshots /data/snapshots --snapshots-when session
  ```

  The being's token is bounded in the sessions it begins (each begin seals a segment and
  starts a file, so code that began session after session would fill the disk): at most
  20 begun in any hour, 4 open at once, and none while the folder's segments hold
  `--snapshots-max-gb` (20 by default) or more. A begin past them is answered with an
  error saying which, and the record notes that the world's snapshots could not be begun.
  The owner's admin token is not bounded.

When the record writes a `session.begin` row, the world starts a new segment. When it
writes the `session.end` row, the world seals the segment: it writes the last line, takes
the SHA-256 and adds a line to `index.jsonl`. The record then writes one `replay` row per
sealed file. Each row is written while the session is still open, so it carries the
session's id. If the world cannot be reached, the record writes a `note` and loses nothing.

**Without a life**, either world can record everything:

```bash
godot --path world/realistic -- --server --snapshots DIR [--snapshots-rate 5]   # always
python -m world.server --snapshots DIR [--snapshots-rate 5]                     # the reference world
```

`--snapshots-when session` (realistic world) or `mode="session"` (`SnapshotWriter`)
records only between the admin messages `{"type": "snapshots", "op": "begin" | "end",
"session": id}`. A relative `DIR` is taken from where you started Godot.

**Rate and size.** The writer takes 5 frames per second of world time by default, one
every tick. Frames fall on ticks divisible by `1 / (rate × 0.2 s)`. Positions are kept to
the centimetre and angles to the milliradian. A keyframe holds the whole state, once a
minute of world time. Every other frame holds only what changed. Lines are gzip-compressed,
a member every 5 seconds, so a crash loses at most 5 seconds. Measured at 5 Hz:

| What | Size |
|---|---|
| Reference world, a full hour of the household and the being (morning, afternoon) | 0.13 MB |
| Realistic world, the household and the being (4 and 8 times real time) | 0.16–0.25 MB per hour of world time |
| The scripted research session in the tests: a researcher walks up, they talk, a lamp, a door | 0.19 MB per hour |

That is a few hundred kB an hour, well under the target of a few MB. The writer costs a
fraction of a millisecond per tick.

## What a frame holds

`world/snapshots.py`'s docstring is the reference. In short, each frame has the world
tick (`n`) and the Unix time (`t`), the same clock the record's rows use, plus:

- `env`: the time of day (seconds since midnight), the day, the sun (0 to 100), rain,
  and the house variation in force (`var`, empty for the house as drawn).
- `bodies`, for the being, the people and the visitors: name, kind, present, position
  (`x`, `y`, `z`), heading `h`, gaze (`gy`, `gp`), posture (`pose`), asleep, held thing
  (`hold`), speaking now (`say`), gesture (`gest`) and what it is at (`at`), room
  (`zone`), what a person is doing (`doing`), height and colour. A being in a body file
  adds the skill under way (`skill`, `""` for none; `docs/body.md`), and a body with a
  battery its charge (`bat`, whole percent; `docs/senses.md`).
- `things`: kind, position, what it is on, who holds it (`by`), open, lit, full, hidden
  and colour. The realistic world adds a resting rotation (`q`).
- `doors` (open, locked), `mirrors` (covered), `lights` (lamps and fires: on), and `media`
  (the television and the radio: what plays, playing, position).

Each file's first line holds the house from above: walls, doors, mirrors, furniture,
rooms and bounds. It also names the house (with a hash of its description) and the
variation, so a file can be replayed without anything else.

**Words are not in the snapshots.** What was said is in the record (`heard`, `said`),
which can forget a person's words. A frame says only that someone was speaking. The
replays take the words from the record.

**Alignment.** Every record row with a tick has a frame with the same tick and the same
moment (to the millisecond) while a session is recorded. The tests check this: where the
`state` row says the being was, and who was speaking when it heard or said something.

## Checking a replay against the chain

```bash
python -m brain.research.replay SESSION_ID --root research --verify
```

This walks the record's chain. Then, for each snapshot file of the session, it checks
that the file's bytes still hash to what the file's latest `replay` row says. A changed
file, a changed row (the chain breaks) or a missing file is reported, and the command
exits with 1. The browser replay shows the same verdict at the top. `replay.verify(root,
sid)` gives it in Python.

A `replay` row's data: `path` (relative to the record's folder when the file is inside
it), `file`, `hash` (SHA-256), `bytes`, `frames`, `keyframes`, `first_tick`,
`last_tick`, `t0`, `t1`, `sessions`, `world`, `format` and `version`. A row written when
a file was rewritten to forget someone adds `supersedes` (the old hash) and
`"reason": "forget"`. The latest row for a file is the one that counts.

Files recorded with `--snapshots` always (outside any session) are listed in the folder's
`index.jsonl`. `replay.seal_index(record, folder)` writes their rows. That needs the
record's writer, so do it while the life is stopped.

## Watching in a browser

```bash
python -m brain.research.replay SESSION_ID --root research --out replay.html
python -m brain.research.report SESSION_ID --root research --out session.html --replay   # both, linked
```

The page is one file with no external resources. It opens offline, in light or dark.
It holds:

- **The house from above** with everyone in it. Each body shows its heading, the being's
  gaze, a ring while someone speaks and the thing in its hand. Posture shows in the shape
  (sitting, lying, fallen) and a "z" marks sleep. Things, lit lamps and fires show too,
  and doors swing open. Trails show the last 20 seconds. *Follow the entity* zooms in on
  the being.
- **Subtitles**: the last lines heard and said, from the record.
- **A timeline** with every line heard (coloured by speaker; films as rings), its words
  (thoughts as rings), the numbered markers, scenarios and welfare rules. Click or drag
  to seek.
- **Controls**: play and pause, speed (0.25× to 16×), a frame back or on, ±5 s.
  Keyboard: Space plays, the arrow keys step a frame, Shift and an arrow move 5 s, and
  Home and End jump to either end. `#t=90` in the address starts at 90 s.
- **Now**: a table of each body's room, posture, held thing and what it is doing, with
  its distance from the being. It also lists the open doors, the lit lights and what is
  playing.
- **Its inside**: the state traces from the record, with the moment marked and the
  values at it.
- **Words and markers**: everything in order. Click a line to go there.

The page is pseudonymised unless `--identified`, as the reports are. Body names, words,
markers and what people were doing all go through the same pseudonyms
(`export.Pseudonymiser`). A session longer than about two hours at 5 Hz is thinned
evenly to 40,000 frames, and the page says so.

## Watching in 3D

```bash
python -m brain.research.replay SESSION_ID --root research --bundle /tmp/s1   # the session's files + its words
godot --path world/realistic -- --replay /tmp/s1 [--from T --to T] [--speed X] [--camera free|eyes|third|top]
```

The replay builds the house as the realistic world does, using the same builder, props
and sky. It plays the frames with the same avatars. `--replay` also takes a world's
`--snapshots` folder directly. Add `--session ID` to pick one session's files, and
`--record research` to read the words and markers from a record folder.

`T` is seconds from the start (`90`), a UTC time of day (`14:02:30`) or Unix seconds.

| Key | What it does |
|---|---|
| Space | pause or play |
| Left / Right | a frame back or on (with Shift: 5 s) |
| Up / Down | speed ×2 or ÷2 |
| Home / End | the start or the end |
| 1 | free camera: WASD to move, Q/E down and up, right mouse drag or IJKL to look, Shift faster |
| 2 | through the followed body's eyes (its gaze, its posture's eye height) |
| 3 | behind it (the camera stops at walls) |
| 4 | from above (orthographic, from just under the ceilings) |
| Tab | follow the next body |
| F1 | help |

Click the timeline to seek. Names float above the bodies, with "(speaking)" while they
speak. They are not drawn in mirrors.

The bundle is pseudonymised unless `--identified`: the bodies' names in its copies of
the files are pseudonyms, and so is its `timeline.json`. Files from the reference world
play here too, on the same plan. The replay notes it when the house description has
changed since the recording.

## Coding behaviour from the frames

```python
from brain.research import replay
from math import hypot

frames = replay.session_frames("research", "s-20270105-140200-a1b2")   # verified, full states
for t, state in zip(frames.times, frames.states):
    bodies = {b["name"]: b for b in state["bodies"].values() if b["present"]}
    if "Lumen" in bodies and "Anna" in bodies:
        a, b = bodies["Lumen"], bodies["Anna"]
        print(t, hypot(a["x"] - b["x"], a["y"] - b["y"]) / 100, a["zone"], a["hold"])
```

`world.snapshots.read(path)` reads one file. `world.snapshots.lines(path)` gives the lines
as written. `python -m world.snapshots DIR` lists a folder's files and checks them against
its index.

## Forgetting

The snapshots hold names and movement, which are among the things a person consents to
(`recorded: ["movement"]`). When someone withdraws, `participants withdraw` also runs
`replay.forget`:

- their body and its whole track leave every frame;
- what pointed at them is cleared (a thing they held, a gesture at them);
- their name is removed from what others were doing.

Each rewritten file gets a new `replay` row with `supersedes`, so the files still verify
against the chain. The withdrawal report counts the files and bodies
(`world_snapshots`). Snapshot files are kept for the life of the project, with the record.

## Limits

- The 3D replay draws the house the file names (the designed house, or an imported home
  whose folder is on this machine) with the recorded variation applied (`docs/houses.md`:
  furniture moved, doors, clutter), but in the materials as drawn. A session that spans a
  new day's variation is drawn in its first. The browser replay draws each file's own
  plan. A varied house starts a new snapshot file each time it is varied anew.
- `t` is wall-clock time. A world running faster than real time plays back at the speed
  it was lived.
- A session still open when the life stops has its last segment sealed by `close()`; the
  life gives it its `replay` row then. Outside a life, a writer's files have no row until
  `seal_index`.
- A file cut short by a crash still reads up to its last complete member. It has no `end`
  line and no index entry.
