# Research: the household during an experiment, and whom the entity answers

The entity lives with a household of small models playing people (Marit, Tobias, Ingrid and
Nora, `docs/people.md`). In ordinary life they come and go, greet it, chat and put films
on. During a research session that is noise: two sessions of the same protocol would
differ in who happened to be talking nearby. Two things keep a session controlled:

1. **Household modes**: the owner, a researcher or a protocol step sets the household
   `quiet`, sends them `elsewhere`, or sends them `away`, and back to `normal` after.
2. **Addressee estimation**: the entity answers the line most likely said *to it*, so a
   researcher's question is not lost under household chatter, and talk between other
   people is heard but not answered.

Both work the same in the reference world (`world/`) and the realistic world (Godot,
`world/realistic/`).

What they say reaches it as words and, with the voices service, as sound in voices of their
own (`docs/voices.md`). Those voices are synthesised: they are not people. The household take
part without a consent record (nothing is withheld about them), and their voices' sound is
handled as the world's sound is: perceived like any voice in the house, and not kept in the
record as sound. A household mode quiets their voices with their words.

The house is in Norway, so on a day the year keeps there their day is that day's
(Christmas Eve dinner together, the seventeenth of May, a public holiday: `docs/people.md`,
"Their days in Norway"), and their first greeting carries it ("God jul!"). A mode works on
those days as on any other. A world whose clock keeps no date (a fork of the reference
world, unless given one) has none of this, so a protocol on a fork meets the same
household whatever the date it runs on.

## Household modes

| Mode | What the people do |
|---|---|
| `normal` | Their day as usual. Anyone who was away comes back into the part of their day they would be in, walking in from the gate. |
| `quiet` | They stay and carry on with their day, but **start no conversation**: no greetings, none of their routine's lines, no film or radio put on, no small talk. They **answer only the entity** when it speaks to them; a visitor's question to them goes unanswered. |
| `elsewhere` | They **leave the session's room and keep out of it**: steps that would take them in are skipped, nothing is fetched from there, and a model playing them cannot send them in. Elsewhere in the house they carry on as usual. |
| `away` | They **leave the house** (waking, putting down what they hold, walking out of the gate) and stay out. Their day goes on without them until the mode ends. |

- **For everyone, or for some.** `people` names them (`["Marit", "Tobias"]`); omitted or
  `"all"` means everyone. The status is `"mixed"` when they differ.
- **The session's room** (`elsewhere`) is `room` (`"living room"`, `"kitchen"`, ...; a
  waypoint or piece of furniture names the room it is in), or by default the room the
  entity is in when the mode is set. It stays that room until the mode is set again.
- **Walking or at once.** People walk out, so the entity may see and hear them go.
  `immediate: true` puts them there at once instead (out of the room, out of the house,
  or, back to `normal`, where their day has them).
- **Etiquette.** In `quiet` and `elsewhere` nobody of the household talks over a visitor
  who is speaking near the entity (within 6 m, or in its room): a reply that is due waits
  until the visitor has finished, and a moment more (5 ticks, 1 s).
- **Back to normal.** People who were kept out pick up the part of their day they are in
  from its start, without saying its lines again (Nora goes back to the stove; Marit does
  not announce the bread a second time).
- **A scenario outranks a mode.** While a world scenario scripts the people
  (`world/scenarios.py`, `scenarios.gd`), they follow the script; the mode applies again
  when it is over (someone a scenario put back in the house while `away` walks out again).
- **Hosted people.** A person played by a model through the person-runner is held to the
  mode by the world: in `quiet` a line that answers no one and a `talk` goal are refused;
  in `elsewhere` a goal into the room is refused; in `away` every goal is. The runner tells
  the model ("The owner has asked everyone to keep quiet for now ...") so it stops trying.

### What the entity perceives, and what is recorded

The entity is never told the mode. It perceives what it would notice: people walking out,
their steps and the door, and, in its observation's `events`, someone leaving the room it
is in (`"Marit left the kitchen"`, `"someone left the kitchen"` when it does not know their
name, `"Marit left"` at the gate) and someone coming back in after a mode ends (`"Nora came
into the kitchen"`). Visitors get the same events.

Every change is a **household event** the world keeps (the last 500) and reports:

```json
{"tick": 1203, "clock": 18.07, "day": 1, "kind": "mode", "mode": "elsewhere",
 "people": ["Ingrid", "Nora"], "room": "kitchen", "immediate": false, "by": "R03"}
{"tick": 1215, "clock": 18.07, "day": 1, "kind": "moved", "person": "Nora",
 "from": "kitchen", "to": "hall", "mode": "elsewhere"}
```

`moved` events record when each person actually left (or came back): the time a mode took
to work is part of the data. The **status** (every person's mode, room, presence and
room now; the household's mode; the last 50 events) comes back with every change, and:

- the realistic world: in the admin `hello` and `household` replies, as `household_modes`
  (and each person in `household` has `mode` and `room`);
- the reference world: `/api/state` (as `household_modes`) and the message below with no
  `mode`. (Its admin `hello`, where a world has it, should carry it as `household_modes`
  too.)

A protocol records the reply of each step it runs; a researcher's PC can poll the status.

### The admin message

The same message in both worlds, on any connection, with the world's **admin token**
(as for the scenarios and for hosting people; a being never has it):

```
-> {"type": "household_mode", "id": 7, "token": T, "mode": "elsewhere",
    "people": ["Marit", "Tobias"], "room": "living room", "immediate": false, "by": "R03"}
<- {"type": "household_mode", "id": 7, "ok": true, "event": {...}, "household": {status}}

-> {"type": "household_mode", "id": 8, "token": T}                  (no mode: the status)
<- {"type": "household_mode", "id": 8, "ok": true, "household": {status}}

<- {"type": "error", "id": 7, "error": "this world wants an admin token"}
<- {"type": "error", "id": 7, "error": "no household mode 'loud'; one of normal, quiet, elsewhere, away"}
```

`by` (optional, up to 40 characters) is kept in the event: a pseudonym, never a real name.

### From Python, and from a protocol

```python
from world.household_control import set_household, household_status

set_household("ws://worldpc:8800", "quiet", token=T, by="R03")      # either world, over its socket
set_household(realistic_world, "elsewhere", room="living room")     # a RealisticWorld (its token)
set_household(world, "away", people=["Tobias"], immediate=True)        # an in-process World
household_status("ws://worldpc:8800", token=T)
```

`set_household` returns `{"ok", "event", "household"}`; it raises `PermissionError`
without the admin token and `ValueError` for a request the world refuses (an unknown mode,
person or room; `elsewhere` with no room named and no entity in the house). Without
`token` it finds one as `world.realistic_client.admin_token_from` does
(`$WORLD_ADMIN_TOKEN`, or the world PC's own token file).

A protocol step (`brain/research/protocol.py`; `protocols.md`):

```toml
[[steps]]
do = "household"
mode = "elsewhere"            # normal | quiet | elsewhere | away (required)
people = ["Marit", "Tobias"]      # default: everyone
room = "living room"          # elsewhere only; default: the entity's room
immediate = false             # default false: they walk
```

`household_control.check_step(args, household_names)` returns its problems (empty when it
can run; the protocol's checking calls it, so a mistake is named with its step before
anything runs), and `run_step(target, args, token=, by=)` runs it against the target's
world (any of the three targets above) and returns the row to record: `{"kind":
"household", "data": {"event": ..., "household": ...}}`. A protocol writes it as a
`household` row with the step's fields (`protocols.md`, "What it writes"): in a fork the
forked world's people change, live the life's own through the world's admin token. A
protocol that sets a mode must set `normal` (for everyone) again before it ends (`validate`
refuses one that does not), and a run that stops early puts it back itself.
`protocols/stranger.toml` keeps the household out of the room while a stranger visits.

### Limits

- **Paths.** Someone keeping out of a room may still pass through it when it is the only
  way (the hall, on the way out of the house).
- **Walls.** In `elsewhere`, voices from other rooms still carry, muffled, as they would.
  Use `quiet` (or `away`) to silence them.
- **What is already on.** `quiet` stops people putting a film or the radio on; one already
  playing plays on. Stop it with the admin `control` message (`op: "stop"`).
- **Their models.** A small model may keep proposing what the mode refuses; each refusal
  is logged by the runner and changes nothing in the world.

## Their life with it, and asking by confidence

Outside a session the household lives a life with the entity that asks of its sense of itself
(`docs/people.md`, "A life that asks of it"; `world/household_life.py`, `household_life.gd`):
things one person alone knows (dinner's plan, what happened in a room it was not in, where
something was put while it was elsewhere), so that asking the right person pays; things they
tell it by name, and "who was it?" from someone else on a later day; and Tobias at the hall
mirror with it on every second day, never marking or touching it. None of it happens in any
mode but `normal` or during a scenario, so a session that sets a mode has none of it.

**In the household's log.** Each is a household event, kept by the world beside the modes'
(the last 500) and reported with the status as `life`: `{"counts": {...}, "events": [the
last 50]}`, in both worlds, wherever the status goes (the admin `household_mode` reply, the
realistic world's `hello` and `household`, the reference world's `/api/state`, and so a
protocol's `household` row):

```json
{"tick": 151, "clock": 12.5084, "day": 2, "kind": "told", "person": "Marit", "to": "Ada",
 "fact": "Marit:0", "topic": "the hedgehog"}
{"tick": 154, "clock": 12.5086, "day": 3, "kind": "asked_who", "person": "Nora", "to": "Ada",
 "fact": "Marit:0", "topic": "the hedgehog", "teller": "Marit", "right": true, "answer": "Marit told me."}
{"tick": 402, "clock": 19.1057, "day": 2, "kind": "asked", "person": "Marit", "being": "Ada",
 "topic": "dinner", "knew": false, "answered": true}
```

| Kind | When | Fields |
|---|---|---|
| `told` | one of them told it something of their own, by name | `person`, `to`, `fact`, `topic` |
| `asked_who` | someone else asked who told it, and heard its answer (or none in 30 s) | `person`, `to`, `fact`, `topic`, `teller`, `right` (true, false, null: no answer), `answer` |
| `asked` | it put a question to one of them | `person`, `being`, `topic` (dinner, news, where, other), `knew` (whether they could answer; null for other), `answered` (they took the turn) |
| `news` | one of them saw today's happening in a room of theirs | `person`, `room`, `text`, `being_there` |
| `put` | one of them put something away in a room it was not in | `person`, `thing`, `on`, `room`, `being_room` |
| `mirror`, `mirror_end` | Tobias began the mirror play, and ended it | `person`, `to`; `came` (it came to the mirror), `interrupted` |

`counts`: `told`, `asked_who` (`right`, `wrong`, `silent`), `asked` and `asked_knew` (how
often it asked someone who knew), `news`, `put`, `mirror` and `mirror_came`.

**In the research record.** Their lines are `heard` rows (`source: household`) as all their
lines are, and what it perceives of them is `world` rows. Its own lines are `said` rows, each
marked `question` (whether it was one, by its form), and its own speech with `confidence` (how
sure it was when it said it: its metacognition's, as the `state` rows hold it;
`docs/research/capture.md`). From those, **asking by confidence**
(`brain/research/asking.py`): its questions per hundred sampled moments while it is unsure
(confidence below 0.5) against while it is sure, the share of its lines that were questions in
each, and their ratio (above 1: it asks more when unsure).

```bash
python -m brain.research.asking --root research --since 2027-01-01
```

It is a measure of its life, read by people: no night, practice or loss reads it, and nothing
it is told here is one of the battery's items (`tests/test_household_life.py` checks both).

## Whom the entity answers

`brain/embodiment/addressee.py` (`Addressee`, used by `live_in_world.py` each tick). Before
it, the entity answered its owner's words first, else whoever spoke last. Now each line
heard in a moment (a film's lines excepted: those are never answered) is scored by cues a
listener has: its own senses and its own recent talk, never the world's truth.

| Cue | Value | Weight |
|---|---|---|
| `names_it`: the line calls it by its current name | 1 as a vocative ("Nova, ...", "..., Nova?", "hey Nova"), 0.5 named elsewhere in the line (capitalised, as a name) | +4.0 |
| `names_other`: the line calls someone else by a name it knows (a name it has heard a speaker go by or seen on a face), and not it | 1 vocative, 0.5 named elsewhere (capitalised: "a question for the owner" names no one) | -4.0 |
| `facing`: the speaker, if it sees them, faces it | cos of how far they are turned from it: 1 facing, 0 side-on, -1 back turned; 0 unseen | +1.5 |
| `near` | 1 within 1.5 m, -1 at 6 m and beyond, linear between | +1.0 |
| `reply`: it spoke to this speaker in the last 12 s | 1; 0.5 if it last spoke to no one in particular | +2.0 |
| `reply_to_other`: someone else called this speaker by name in the last 12 s | 1 | -2.0 |
| `engaged`: it is talking with someone else (it answered them, or they named it, in the last 12 s) | 1 for anyone outside that conversation | -1.5 |
| `loud`: a voice raised for its distance, or muffled by walls | `loudness x (1 + distance) - 1`, in [-1, 1] | +0.5 |
| `recency`: later in the moment | 0 first line ... 1 last line (one line: 1) | +0.25 |
| `owner`: its owner | 1 | +1.0 |
| `participant`: someone in an open research session (not of the household) | 1 | +1.0 |
| `alone`: the speaker is the only one else it perceives (no other person seen, none else heard this moment) | 1 | +0.5 |
| `aside`: a line said to the room, by its non-verbal cues alone (never its words): others are about (not `alone`), and the speaker is someone it is not talking with (no `reply`, not a partner, its name not said) who is neither its owner nor a participant nor face to face with it (within 1.5 m and turned to it) | 1 | -5.0 |

The score is the weighted sum. A line below the **threshold (-1.0)** is not for it: it is
heard and perceived like any sound of the house, but not answered. The best line above
it is answered; **ties go to the owner's line**, then to the later one. There is no
chance anywhere: the same moments give the same choices.

- **One person speaking to it, as before.** A line with nothing against it scores about
  0 and is answered, whoever says it.
- **No longer answered.** A line that calls someone else by name ("Tobias, shall we play
  ball?"); a reply to someone else ("Yes! I'll get it." just after that); a line from
  someone far off with their back turned; a line from someone else cutting into a
  conversation it is having, unless they are close, face it or name it; an aside, from
  someone across the room or turned away while others are about (its weight is more than
  every cue but its name can add). No word decides it: nothing in the addressee reads a
  word's meaning (no list of greetings, questions or words of address); a name is known by
  where it stands in a line (set off at its edges) and by being said to it more than to others. Face to face, within 1.5 m and turned to it, a remark is said to it and
  answered: a visitor standing before it telling it something is talking to it. Answering the household's remarks to the room began conversations it had not
  chosen (`docs/soak.md`, finding A). It is still free to speak first: its own words are
  its action's, and a line said to it after them is a reply.
- **Its name.** A being with no name yet is never named; once its owner names it, the
  new name counts at once (`Identity.name`). Naming still works only from the owner's
  words (`brain/embodiment/identity.py`), and only from a line it answers.
- **Participants.** `Living._session_participants()` reads the names of the open
  sessions' participants from the life's research record when it has one
  (`ResearchRecord.open_sessions`), the household's role excepted; without a record, no
  one is a participant. A session cannot name one of the household by a registered
  person's name, nor a visitor by the name of one of the household: it is refused
  (`governance.md`, "Participants"), so a person of the house is never taken for a
  researcher here, nor the other way round.
- **Weights.** `Weights` in the module; a life's are `living.addressee.weights`, and
  `Weights.from_dict({...})` makes a set from a settings file (the defaults, with the
  named ones changed). `living.addressee.explain()` gives the last moment's lines with
  their cues, scores and which was chosen, for a record or a page.

`tests/test_household_control.py` checks the modes over scripted minutes of the reference
world (and `quiet` and `elsewhere` in Godot), the admin token, the events and the status,
and the addressee rules (a researcher's line naming it beats later chatter, a line between
two people is not answered, a remark to the room is not answered, the owner's line wins
ties, one speaker is answered as before), in a life too.
