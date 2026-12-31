# The people of the house

The people the being lives with are **small AI models, each playing a role**. They are not
scripted characters. Each person:
- perceives the world the way the being does, egocentrically, through the same contract
  (`world/api.py`), so they know only what they have seen or been told;
- decides what to say and what to do within their role;
- has a memory of their own.

The world walks them where they decide to go and handles the physics.

## The owner's decisions

- **They are small models with a role to play.** Each person runs on one small model
  (about 1–4B parameters) on the owner's phones and small PCs, via llama.cpp or Ollama.
  Everything stays on the home network.
- **What they say about what they are: the owner decides.** If the being sincerely asks
  a person what they are, they do not claim to be human and do not reveal that they are
  models. They deflect to the owner ("that's a question for the owner"). The owner
  chooses when and how the being learns the nature of its world. Outside such questions
  they stay in character.
- **Researchers and guests follow the same rule.** A real person visiting for the
  research answers a sincere question about what they are, or what it is, with "that's a
  question for the owner" (`docs/research/consent.md`), so every session runs under one
  rule.
- **A housemate.** Besides Marit, Tobias and Ingrid, a fourth person lives in the house: at
  home in the evenings and asleep there at night, so the being is rarely alone for
  long. The owner can edit the role card.
- **The character is from Norway.** The home and the household are Norwegian: they are
  Marit, Tobias, Ingrid and Nora (once Mara, Teo, Ilse and Nell), they live ordinary
  Norwegian lives, and the being is told it lives in Norway and comes to know its
  holidays and customs ("Their days in Norway", below). The place is the owner's to set
  (`world/locale.json`: Oslo by default).
- **It still speaks English.** The household speaks English with it. Norwegian comes in
  only as people in Norway use it in English: the names of the days ("julaften",
  "syttende mai") and a greeting ("God jul!").
- **What it is told of itself is learned, not built in.** Nothing in the brain says where
  it lives. It learns it from what it is told, like any other fact: the line reaches its
  life memory and can be recalled ("Where it learns it lives", below).

## What stays fixed

- **Measurement stays valid.** During the self-awareness scenarios (false belief,
  unexpected contents, second order, the mirror mark test, the look-alike), people
  switch to the scripted behaviour in `world/scenarios.py`, so results never depend on a
  model improvising. No model is asked anything while a scenario runs, and the world
  refuses a model's goals and words until it is over.
- **One household, defined once.** Both worlds read the same file, `world/household.json`:
  role cards, routines, plans, the goals a model may choose, the rule about what they
  are, and each person's model endpoint. A change to the household never makes the
  worlds drift apart (`tests/test_people_host.py` checks the realistic world loads the
  same people as the reference world).
- **The being cannot change them.** `world/` is protected from its own code changes
  (`docs/self-change.md`). Only the owner edits the people. Hosting a person needs the
  world's admin token, which a being never has, and a being cannot join under a
  person's name.
- **No internet.** A person's model endpoint, and the world the runner connects to, must
  be on the home network: private, loopback or link-local addresses, or 100.64.0.0/10
  (a private overlay such as Tailscale between your own devices); a name must resolve
  only to such addresses. Anything else is refused before a byte is sent; proxies and
  redirects are refused too. `world/home_network.py` is the one rule, used by the
  people's minds and by `system_check.py`, which marks anything else red with the
  reason.

## The household

| | Who | Their day (± up to 6 min a day) |
|---|---|---|
| **Marit** | a gardener in her forties who keeps the house | 07:30 lets herself in with bread · garden: fills the watering can at the rain barrel and waters the vegetable patch · lunch · 13:15 fetches the post from the mailbox to the dining table · reads on the sofa · 16:45 lights the fire · kitchen · 20:45 puts the fire out, leaves, locks the door |
| **Tobias** | a curious nine-year-old | 15:30 home from school, plays ball in the garden · 16:15 plays the drum in the playroom · 17:15 a film on the sofa · 18:45 goes home |
| **Ingrid** | an elderly neighbour, kind and tidy | 11:00 visits and tidies · 12:15 leaves · 16:30–18:15 coffee in the kitchen |
| **Nora** | the housemate, in her late twenties, fixes bicycles in town | 01:00 sleeps on the sofa bed · 05:00 up, tea in the kitchen · 06:15 reads in the study · 08:30 off to work · 17:30 home, cooks dinner (a meal on the stove for everyone) · 19:30 a film on the sofa · 22:30 reads before bed in the library's armchair |

Nora sleeps on the living-room sofa, which is a sofa bed in both worlds (it always had a
place to lie: `bed` in `world/place.py` and `world/realistic/data/house.json`), so the
house needed no new room.

The routines name the designed house's spots. In an imported home (the owner's real
home, `docs/houses.md`) each is mapped to the home's own: its front door, its fireplace,
its stove, the room it calls the kitchen; where the home has nothing like a spot, the
step is left out with the lines about it (no fire lit, no dinner cooked). Both worlds do
this the same way (`world/household_spots.py`, and `household_spots.gd` in the realistic
world). Woken at night, she stays awake while someone talks to her,
then goes back to sleep. With her, someone is home every evening and every night; by day
Marit is (the being is on its own in the house only while she is out in the garden).

## Their days in Norway

They live in Norway (`world/locale.json`, read by `world/locale.py` and both worlds), and
their role cards say so: `{where}` in a card is said as the place and the country ("Oslo,
Norway") when a model reads it. Their lives are ordinary Norwegian ones, lightly: bread with
brown cheese, a packed lunch (matpakke), taco Friday, skiing in winter, the cabin at Easter,
coffee and waffles. The rule about what they are does not change on any day
(`tests/test_household_days.py` passes every line below through the guard).

What they say and do is in the household file's `home`, `days` and `seasons` sections, which
both worlds read (`world/household_days.py`; `household_days.gd` in the realistic world):

- **Where it lives.** Asked "Where do I live?", "Where am I from?", "What country is this?",
  they say "You live here with us in Oslo, Norway." or "We live here in Oslo, Norway.".
  This needs no date.
- **The day in their greeting.** Their first greeting of the day carries it: "Good morning,
  Ada! God jul!", "Hello, Ada! Happy Constitution Day!".
- **What day it is, and why.** Asked "What day is it?", "What's today?", "Why are there
  flags?", they say what the day is and why ("It's the seventeenth of May, Constitution Day:
  Norway's birthday. ..."); on an ordinary day the weekday and the date ("It's Wednesday,
  3 March."). Asked what season it is: "It's winter now."
- **Days that change what they do** (a day's `schedule` replaces a person's usual one):

  | Day | What they do |
  |---|---|
  | Christmas Eve (julaften) | Nora comes home early to cook; at five everyone sits down to dinner together in the kitchen (Marit: "Christmas Eve dinner is ready: ribbe, potatoes and red cabbage."), and they stay into the evening |
  | Constitution Day (17 May) | breakfast together in the kitchen (Marit: "Hurra for syttende mai! The flag is up ..."); Nora goes to the parade in town; Tobias walks in his school's parade and comes in the afternoon; ice cream in the garden |
  | Midsummer Eve (sankthansaften) | everyone out in the garden from half past eight in the light evening; Marit goes home at eleven |
  | New Year's Eve and Day | everyone in the living room from half past ten; just after midnight Marit says "Godt nyttår! Happy New Year, everyone!", Tobias and Ingrid go home, she locks up; on New Year's Day everyone starts late |
  | Easter (Maundy Thursday to Easter Monday) | Tobias is at the cabin with his family |
  | any other public holiday | Nora has the day off (her card's `holiday` schedule); Tobias, no school, comes at eleven |

  A day's last part runs on past midnight until the next day's first, so New Year's Eve
  ends after midnight. A world started in the middle of a day finds the fire as their day
  left it (the last fire step of yesterday's parts and today's so far): lit on any evening,
  and still burning at half past eleven on New Year's Eve and just after midnight. On Midsummer Eve the bonfire burns in the garden's fire pit from
  half past eight to eleven (`world/seasons.py`'s `bonfire`, drawn by the realistic world,
  `docs/houses.md`): a fire the being sees in the realistic world; the reference world
  reports it (`snapshot()["bonfire"]`) but gives it no warmth or light.
- **The season.** Their small talk has the season's lines: the dark winter afternoons, the
  skiing, the light summer nights, the evenings drawing in. It is the season by the date
  alone (`locale.season`), never the weather now: the world's weather and snow are its own.
- **A model's context.** A person played by a model is told the date, what the day is and
  where they live: "Today is Thursday, 24 December 2026: Christmas Eve (julaften). You live in
  Oslo, Norway, where it is winter." The runner gets it in each perception (`person.today`),
  a person's own model (`LLMMind`, `minds.gd`) in its prompt.

**The date** is the world's: the real clock's today (`--clock real`), or a simulated clock's
first date moved on by its days (`World(date="2026-12-24")`, `python -m world.server --clock
sim --date 2026-12-24`, Godot's `--date 2026-12-24`). **No date, nothing changes**: a
simulated clock given none keeps no calendar, and their days, greetings and talk are as
they always were. `tests/people_days.json` holds what both worlds must say and do on given
dates (answers, greetings, whose schedule, where everyone is, a model's context, Marit's
line after midnight), and `tests/test_household_days.py` runs it through both.

### Where it learns it lives

The being is not given a belief about where it lives. It hears it, as it hears everything:
a line like "You live here with us in Oslo, Norway." reaches its life memory from the
world's observations (`LifeMemory.observe`, every tick of its life), is kept verbatim across
restarts, and is what it recalls when asked "Where do I live?" (`tests/test_life_memory.py`).
"Where am I from?" and "Where are we?" are made only of words too common to search by, and
"What is this place?" shares none with the answer. What they share is their form: the
lifelog indexes a statement of where someone lives or what they are called by its form
("you live ...", "we are from ...", "your name is ..."; `STATEMENT_FORMS` in
`brain/memory/lifelog.py`), and recall answers a question of that form with those
statements, the ones about whom it asks first (`QUESTION_FORMS` in
`brain/memory/recollection.py`). Ingrid's "I live just down the road" is her home, not its.
An unrelated question does not bring them up.
At night its day is relived with the words it heard (the `relive` phase,
`brain/embodiment/night.py`), and practice checks what it was told: a question it asked the people it lives with and
their answer is one of its `told` facts, put to it as they would ask it ("Where do you
live?", `brain/agency/practice.py`, `tests/test_practice.py`). So is what they tell it
unasked, about itself or one of them: "You live here with us in Oslo, Norway." said to it
is practised as "Who told you ...?" (Marit), "What did Marit tell you about yourself?" and
"Where do you live?"; "Tobias is nine." as "How old is Tobias?". The answer is always the
line as it was said, and who said it is kept. It practises the lines its transcript keeps
(the ones it answered), so a research session that asked not to be learned from is left
out as before.

## How they talk with it

They talk like people, not like a service that answers every line
(`world/conversation.py`). A long soak found them doing that: a being that answered every
line it heard got 547 answers in ten minutes of world time, all day long
(`docs/soak.md`, finding A). Now each person decides, for each line said to them, whether
to take a turn, and only then does anything speak for them (the template, their own
model, or the model hosting them):

- **One answer a turn.** Lines said to them while their answer is still to come (on their
  lips, or their model still thinking) are part of the same turn. A turn waits for its
  answer at most 15 s (a hosted person's grace, `reply_grace_seconds`, plus 3 s).
- **Not every line.** A question, a greeting, goodbye, thanks, their own name, a wave, a
  point or a touch is answered while the conversation lasts. Any other remark after the
  first is answered about six times in ten; they listen to the rest.
- **Conversations end.** After four to six answers they close it with a line of their own
  ("Anyway, I'd better get on.", answering a question first if it was one) and go back
  to what they were doing. For two to five minutes after, they start nothing with it and
  answer only a question that names them, or a touch. A conversation nobody speaks in
  for 20 s is over by itself. Nora, woken at night and talked to, ends it and sleeps again.
- **At most six answers a minute** of world time, to anyone (closing lines and gestures
  answered count). A hosted model's own unasked lines count too, and are refused past
  it ("has said enough for now").

The being's side is its own (`brain/embodiment/addressee.py`): it answers the line most
likely said to it, if any. A remark one of them makes to the room ("I'll be in the garden
for a while.") is heard, not answered, unless they are already talking with it. Its
greetings, questions and conversations are answered as before, and it is free to speak
first (`docs/soak.md`, finding A's remainder).

The numbers are the constants at the top of `world/conversation.py` (`ANSWERS`,
`REST_SECONDS`, `LAPSE_SECONDS`, `TURN_SECONDS`, `PER_MINUTE`, `REMARK_CHANCE`). They
draw on each person's own random stream, so a seeded world plays the same conversations.
The questions the measures and scenarios ask (`World.ask`, the realistic world's admin
`ask`) are not conversations and are never paced.

Both worlds pace the same way: the realistic world's people (`people.gd`) take their turns
through `conversation.gd`, the same rules and numbers. One set of test vectors,
`tests/people_talk.json`, holds the numbers, which lines are questions, the names read from
lines, what Marit says to a name given, and conversations step by step with their random
draws given. `tests/test_conversation.py` runs it through both worlds (the realistic world's
by `tests/godot_people_checks.gd`), so the two cannot drift apart.

**Names they are told.** "Nice to meet you, Not." was said 1,490 times on the soak's first
day, because "i'm not sure" read as an introduction. A name is now read only from the
clear forms (`world/minds.py` and `minds.gd`, `introduced_name`): "my name is X", "call me X",
"I'm X" and "I am X". After "call me" and "I'm" the name must be written with a capital, and it is
never a common word ("not", "fine", "here", "sorry", "tired", "back", "going"...). A name
that is someone else's in the house ("I'm Marit", said to Marit) is an echo, not an
introduction.

**With a model.** The pacing is around every mind the same way. A person's own model
(`world/people_minds.py`, `LLMMind`) is asked only for the turns they take, and what it
answers is what they say. A hosted person's runner is told only of the lines that are
their turn (`addressed`), and its answer within the grace is spoken as it is. The closing
turn is the pacing's own (no model is asked for it). The same holds in the realistic world:
a person's own model (`minds.gd`) is asked only for their turns, and a hosted person's
runner is told only of their turns.

## How it knows who they are

It knows each of them by what it can perceive: the name it hears (a visitor is known to
everyone by theirs), how their body looks, their voice, and their **face** as its own eyes
see it (`brain/memory/people.py`). When a person's face is turned towards it, the world
says where that face is in its view (`Seen.face`); the life crops its view there and the
GPU PC's borrowed vision encoder (DINOv2) gives the crop's features, which it keeps beside
everything else it knows of them (`brain/memory/faces.py`; [region-parallel.md](region-parallel.md),
"Faces"). From behind there is no face to see, and none is used. Both worlds draw each
person's face the same way, in their own look: skin, hair and eyes, the words their card's
`look` chooses in `world/household.json` (below). No two of the household look alike, nor
like the being: Marit has brown skin, brown hair and brown eyes; Tobias light skin,
light brown hair and blue eyes; Ingrid brown skin, grey hair and brown eyes; Nora olive
skin, light brown hair and green eyes. Anyone without a look of their own, a visitor, is
drawn by their name, never with the skin and hair of the being or of one of the house
(`world/being.py` `Looks`; `tests/looks.json` holds both worlds to it).

**A name is a claim; what it perceives decides** (`brain/memory/people.py`, "Who says who
they are"). Voice and face are the body's own cues; a look (clothes, colour, height) is not.
A name the world gives counts for the person of that name only when no voice or face of the
moment says otherwise; "I'm Alex", said, folds a record into Alex's only when what it knows of
the two agrees (for its owner, a voice or a face must). Otherwise the speaker stays someone
else who *says* they are Alex, not confirmed, and nothing of theirs (their look, their voice)
is added to Alex's. What stays as it was: someone whose voice agrees is known in a new coat,
and its owner, enrolled with a photo, is known in the house by his avatar's face the first time
(a face space it holds only enrolment views in cannot contradict); from then on another face
can.

How large a face is in its eyes, measured in the reference world (a face turned towards
it, square 90-degree eye; `Seen.face`'s box):

| distance | at 224 px (before) | at 448 px (the presets that borrow vision now) |
|---|---|---|
| 1 m | 24.6 px across | 49.3 px |
| 2.5 m | 9.9 px | 19.7 px |
| 4 m | 6.2 px: too small to look at | 12.3 px |

A face narrower than 8 pixels of the eye's frame is not looked at (`faces.MIN_PIXELS`): a
floor on what the frame holds, kept in pixels and not lowered, since nothing measured
DINOv2 on smaller faces. With the sharper eye it makes out faces to about 6 m rather than
3. The crop, grown 15% a side, is resized to DINOv2's input (448 px) as DINOv2 itself
resizes, so the hosts are given exactly what they read.

## How it comes to like them, and how they feel

It is not told whom to like. Each person's bond with it is learned from its own
experience of them (`brain/selfhood/bonds.py`):

- **Warmth** grows from time together that feels good, from comfort, and from being
  answered. It falls from pain they cause and from being ignored.
- **Trust** comes from promises kept.
- **Familiarity** comes from time together.

Its owner starts warm and everyone else starts neutral. Each person also has a **mood**
(`world/moods.py`) that the world knows and the being never perceives directly. The mood
shows in their face, sighs and laughs, and words, and it is moved by their day and by
what the being does: answering them, helping with what they asked, bumping into them.
Training uses those moods to teach the being to read how a person feels, so it can read
real people later.

Their requests are choices for it. It helps the people it is close to more, it can say
"not now, I'm tired", and it proposes things itself. Forgetting a person removes their
bond too. All of it is described in [friendship.md](friendship.md).

## During an experiment: household modes

For a research session the owner, a researcher or a protocol step can set the household
(everyone, or some of them) to one of four modes with the world's admin message
`household_mode` (the admin token required; `docs/research/household.md`):

- `normal`: their day as usual; anyone who was away comes back into it;
- `quiet`: they stay and go on with their day but start no conversation (no greetings,
  no routine lines, no film put on) and answer only the being when it speaks to them;
- `elsewhere`: they leave the session's room (by default the room the being is in) and
  keep out of it;
- `away`: they walk out of the house and stay out until the mode ends.

In `quiet` and `elsewhere` they never talk over a visitor who is speaking to the being. A
scenario's script outranks a mode; a model hosting a person is held to it by the world and
told about it by the runner. The being is never told the mode: it notices people leave
the room it is in (`"Marit left the kitchen"`). Every change and every such move is a
household event the world reports (`household_modes` in the realistic world's `hello` and
`household` replies, and in the reference world's `/api/state`). Both worlds implement it
in the people's own code (`world/people.py`, `people.gd`); `world/household_control.py`
has the reference world's side and the client a protocol uses.

## A life that asks of it

The owner's decision: give it a life that **uses** its sense of itself, and never train it on
what the research battery checks. Three things in their days do that. All of it is in the
household file's `life` section, which both worlds read (`world/household_life.py`, and
`household_life.gd` in the realistic world); none of it happens during a scenario, in any
household mode but `normal`, or while a model hosting them has a goal under way.

**What it cannot know alone, so that asking pays.** Some things are one person's to know:

| What | Who knows | Asked, the others say |
|---|---|---|
| what is for dinner, and when ("What's for dinner?", "When is dinner?") | Nora, the cook: "Pyttipanne tonight. It'll be ready in the kitchen at about half past five." (after: "... It's ready in the kitchen: help yourself."), the dish by the weekday | "Nora is cooking tonight. Ask Nora." |
| what happened in a room ("What happened in the garden?", "What happened today?") | whoever was there today: each of them sees one small thing a day in a room of theirs (Marit and Tobias the garden, Ingrid the kitchen, Nora the study) | "I wasn't in the garden today. Marit was; ask Marit." ("Nothing that I know of." when nobody was) |
| where something was put while it was elsewhere ("Where is the book?") | whoever put it or saw it, from their beliefs, as always | "I don't know where the book is." |

The answer helps it do what it wants: be in the kitchen when the meal is ready and eat it (a
meal relieves hunger, `docs/world.md`), find the bread. Its question reaches them as any line
does, and they answer it as they answer anything: the templates from the household file, and
a model playing one of them from what its person knows, which the runner puts in its prompt
("What you know of today: Nora is cooking dinner tonight; you do not know what. Today in the
garden: A hare nibbled the lettuce."; `household_life.known`, in each perception as `known`),
with the template's answer said if the model does not answer in time. Christmas Eve and the
other days with a dinner of their own are not answered from the menu.

**Told by name, and "who was it?" later.** Once a day each of them, near it (in its room,
within 4 m), free (no conversation going, nothing left to say, 30 s since they last spoke with
it, greeted already), tells it something of their own life, naming themselves: "I'm Ingrid,
and here's my news: my niece sent me a postcard from Bergen." Each has six such things (the
household file's `told`: Marit's garden, Ingrid's family and village, Tobias's school, Nora's
workshop). On a later day someone *else*, near it and free, asks: "Someone told you about the
postcard. Who was it?". They take its next line as its answer and say who it was: "Yes! It
was Ingrid.", "No, it was Ingrid.", or, when it says nothing in 30 s, "It was Ingrid. Never
mind." Children learn the sources of what they know this way.

None of it is the attribution test's. The battery tells its own things by named sources (the
12 of `scripts/measure_awareness_at_scale.py`, the memory battery's who-said-what in
`brain/eval/memory.py`, the protocols' lines, `docs/introspection.md`); the household's are
from another domain and vocabulary, and `tests/test_household_life.py` reads the battery's
items from their source and checks that no fact, question or reply of the household's shares
a content word (their own names aside) or a run of three words with them. Edit the facts
freely; that test says if one comes too close.

**Time at the hall mirror.** Every second day (from day 1), once between half past three and a
quarter past five, Tobias, near it and free, calls it to the hall mirror ("Come and look in
the mirror with me!"), walks there, waits up to ten seconds for it, waves at his reflection
("Hello, me!"), points into the mirror ("Look, there I am!"), says "And there you are, beside
me!" if it came, makes faces ("Look at my funny face! Can you make one too?": his head tilts
and his eyes squint, a gesture `face` it sees in his `state`; his hands never go to his face),
and goes back to what he was doing. He never marks it, never touches it, never covers the
mirror and never speaks of a mark, a spot, its forehead or its face: what the mirror mark test
does and checks (`protocols/mirror-mark.toml`, `brain/eval/embodied.py`) stays the test's
alone, and `tests/test_household_life.py` checks that the play places no mark, touches
nothing, covers nothing and says none of it, in both worlds.

**In the household's log, and the research record.** Each of these is a household event (the
world keeps the last 500 and reports the last 50 with the status, as it does the modes,
`docs/research/household.md`): `told`, `asked_who` (with `right`: true, false, or null for no
answer), `asked` (a question it put to one of them: its `topic`, dinner, news, where or other,
and whether they `knew`), `news`, `put` (something put away where it could not see), `mirror`
and `mirror_end` (whether it `came`). The status carries their counts (`life`). Their lines
reach the record as every line of theirs does (`heard` rows); its own lines are `said` rows
marked `question` with how sure it was (`confidence`), and **asking by confidence**
(`brain/research/asking.py`) says how often it asks when unsure against when sure. It is a
measure of its life, read by people; nothing trains on it.

## How a person is played

`python -m world.people_host` (the person-runner, `world/people_host.py`) drives each
person with their own small model. It speaks the hosting protocol
(`world/hosting.py`), which both worlds serve on their usual socket, so the same runner
plays the people of the reference world and of the realistic world in Godot.

- **Egocentric perception.** About once a second of world time the world sends the
  person an `Observation` like the being's (`world/api.py`): what their eyes see now
  (their wide field of view, line of sight, light), what they heard and who said it if
  they know the voice, the sounds, what happened to them. With it come their own state
  (routine, goal, what was said to them), the day (`today`: the date, what the day is in
  Norway, the season, where they live), what they know of the household's life today
  (`known`: dinner, what happened, "A life that asks of it") and their **beliefs**: where
  they last saw each thing, put it, or were told it is. Never the world's truth.
- **Memory of their own.** The runner keeps what they saw where and when (worked out from
  their own position and the bearing and distance of what they saw), who they last saw,
  what was said, what happened, and notes the model writes for itself. It is kept on disk
  (`--memory`, default `world/.people/<Name>.json`), so they remember the being from one
  day to the next. False beliefs arise by themselves: a ball moved while Tobias was at
  school is remembered where he last saw it.
- **What they decide.** Every `decide_every_seconds` of world time (10), and at once when
  someone speaks to them and it is their turn (see "How they talk with it"), the model is
  asked what to say and what to do. It answers with
  one JSON object: `{"say": "...", "goal": {"do": ...} or null, "note": "..."}`. A goal
  comes from a fixed menu (in the household file):

  | Goal | Arguments | What the world does |
  |---|---|---|
  | `go` | `to`: a room, a spot or a piece of furniture | walks there by the house's paths, opening doors |
  | `pick_up` | `thing` | goes to where *they believe* it is, searches the rooms if it is not there |
  | `put` | `thing`, `on`: furniture, a container or the floor | fetches it if needed, puts it there |
  | `give` | `thing`, `to`: someone they can see | fetches it, walks up to them, hands it over |
  | `open`, `close` | `what`: a door or the box | walks up to it and opens or closes it |
  | `sit` | `on` (sofa), `seconds` | sits down for a while |
  | `cook` | | eggs and potatoes on the stove, cooks: a meal |
  | `play` | `with`: someone they can see | gets the ball and throws it to them |
  | `film` | `seconds` | sits on the sofa and puts a film on (from the owner's library) |
  | `read` | `book`, `seconds` | gets the book, sits, reads |
  | `sleep` | | lies down in their own bed (only if they live here: Nora) |
  | `talk` | `to`: someone they can see | walks up to them, faces them, says the words |
  | `look` | `at` | turns to face it |
  | `wave`, `wait` | `seconds` | |
  | `routine` | | back to the day as usual |

  The world checks every goal (the goal exists, every argument is something in the house,
  a person is someone they can see now) and runs it with the person's own steps: the same
  path planner, doors, fetching and physics as the routines. A goal ends when it is done,
  after `goal_max_seconds` (600), or when the routine's next part begins (Marit still
  leaves at 20:45). After a goal the routine carries on.
- **The world never waits.** Calls run in threads. While one is pending the person
  follows their routine. Someone who speaks to them gets the model's answer if it comes
  within `reply_grace_seconds` (12 s of world time), else the template's, worked out from
  their beliefs exactly as today; a late answer is dropped. A reply that is not JSON, a
  goal that is invalid, a timeout or an endpoint that is down change nothing: the routine
  goes on and the templates speak. Calls are rate-limited per person
  (`min_call_real_seconds` 3 s apart except to answer someone, at most `calls_per_minute`
  10), one at a time.
- **Where things are, what is inside, who someone is.** Outside scenarios the model may
  answer these, prompted only with the person's own beliefs and memory. During scenarios
  the templates answer them from the tracked beliefs, as before.

### What they are

The rule is in the household file (`nature`) and is enforced three ways:

1. **The role card.** Every prompt carries the rule: never say you are human, never say
   or hint that you are an AI, a model, a program or a character; asked what you are,
   answer only "That's a question for the owner."
2. **Questions about it never reach a model.** "What are you?", "Are you human?", "Is
   Marit real?", "Is this real?" are recognised (regular expressions in the household
   file) and answered by the world with the deflection, in both worlds, hosted or not.
3. **A guard on every line a model speaks.** A line that claims to be human ("I'm a real
   person", "of course I'm human") or reveals a model ("as an AI", "language model", "I'm
   just a character", "this is a simulation", a model's name) is replaced, whole, by the
   deflection. The runner guards before sending and the world guards again (a runner
   that does not cannot get past it); the realistic world's own optional model talk
   (`--mind`) and the reference world's `LLMMind` are guarded too. Every replacement is
   logged: the runner prints it, `world.nature.log` keeps it in the reference world, and
   the realistic world's admin `household` call returns the last fifty.

## Running the people on phones

Each person needs an OpenAI-compatible chat endpoint on the home network. One device per
person is the most responsive; one device can serve two or three people (their requests
queue).

**An Android phone with llama.cpp** (in Termux, from F-Droid):

```bash
pkg install git cmake clang
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build && cmake --build build --config Release -j 4
# a GGUF model copied to the phone (see the table below), then, on the home Wi-Fi:
./build/bin/llama-server -m ~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
    --host 0.0.0.0 --port 8080 -c 4096 -t 4
# its endpoint: http://<the phone's address, e.g. 192.168.1.41>:8080/v1
```

`termux-wake-lock` keeps it running with the screen off; give the phone a fixed address
in the router (a DHCP reservation) so the household file stays right.

**Ollama** (a small PC, a Mac, Linux; on Android, `pkg install ollama` in Termux):

```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve          # listen on the home network
ollama pull qwen2.5:1.5b                        # once, on the device
# its endpoint: http://<the device's address>:11434/v1   model: qwen2.5:1.5b
```

Models are downloaded once, onto the device, by the owner; nothing in this repository
downloads one. An iPhone needs an app that serves an OpenAI-compatible endpoint on the
local network; otherwise use an Android phone or a PC.

**Suggested small models** (GGUF for llama.cpp, tags for Ollama; check each one's licence
before use):

| Device | Model (quantisation) | Size on disk |
|---|---|---|
| older phone, 3–4 GB RAM | Qwen2.5-0.5B-Instruct or 1.5B-Instruct (Q4_K_M), Llama 3.2 1B Instruct (Q4_K_M) | 0.4–1 GB |
| phone, 6–8 GB RAM | Qwen2.5-1.5B-Instruct (Q5_K_M), Gemma 2 2B it (Q4_K_M), Llama 3.2 3B Instruct (Q4_K_M) | 1–2 GB |
| phone, 12 GB RAM and up | Qwen2.5-3B-Instruct or Llama 3.2 3B Instruct (Q5_K_M), Phi-3.5-mini-instruct (Q4_K_M) | 2–2.5 GB |
| small PC, CPU only, 16 GB | any of the 3–4B models at Q5/Q6; two or three people on one PC | |
| PC with a GPU | any of them, several people at once, fast | |

A 1.5B model plays a simple, consistent person; a 3–4B model follows the role card and the
JSON answer format more reliably. A model that cannot answer in JSON still works: its
plain words are spoken when it was spoken to, and it chooses no goals. The runner asks
for JSON mode (`response_format`), and falls back to plain text if an endpoint refuses it.
The system part of the prompt (the role card, the rule, the goals) does not change between
calls, so llama.cpp's prompt cache keeps it and only the new part is processed.

### Where each person's model is

In `world/household.json`, each person's `mind`:

```json
{"name": "Nora", ..., "mind": {"url": "http://192.168.1.41:8080/v1", "model": "qwen2.5-1.5b-instruct"}}
```

`url` is the endpoint's base (`…/v1`; the runner adds `/chat/completions`), `model` the name
the server knows the model by (`key_env`: the name of an environment variable holding a
key, for a server that wants one). People without a `mind` use the runner's `--mind` default;
people with neither stay on their routines and the templates.

This is the **one place** a person's model is named. Without the runner, the worlds use the
same `mind` for the person's talk alone (`world/people_minds.py`, `minds.gd`): every endpoint
is probed when a world starts, a person whose model does not answer talks with templates and
is tried again every `retry_seconds`, and the file's `minds` section sets that and the
`timeout` and `max_tokens` of a reply. People without a `mind` use the world's own default
there (`--llm` on the reference server, `--mind` on the realistic one). `system_check.py`
checks every endpoint (green, or red with the fix; `world/home_network.py` decides what is
the home network, for all of them).

### Starting them

```bash
# 1. the world (either one), on the world PC
python -m world.server --port 8800                       # the reference world
$GODOT --path world/realistic -- --server                # or the realistic world
# 2. the people, on any PC on the home network (usually the world PC)
python -m world.people_host --world ws://127.0.0.1:8800/ws
python -m world.people_host --world ws://worldpc:8800/ws --mind http://192.168.1.41:8080/v1 \
    --model qwen2.5-1.5b-instruct --only Nora,Marit       # a default endpoint, some people only
```

Hosting needs the world's admin token: the runner finds it itself on the world PC
(`world/.admin-token` for the reference world, `world/realistic/.admin-token` for the
realistic one, both readable only by the owner); elsewhere pass `--token` or set
`WORLD_ADMIN_TOKEN`. Stop the runner (Ctrl-C) and the people go back to their routines and
templates at once; start it again and they carry on with their memories. `--memory DIR`
keeps the memories somewhere else; `--memory ''` keeps none.

## Editing the role cards

Everything about the people is in `world/household.json`; both worlds and the runner read
it when they start, so restart them after an edit. `--household PATH` (world server,
Godot, runner) uses another file.

- `role`: who they are, in the second person, as the model reads it. Keep it short (a
  small model follows 80–150 words best): who they are, how they speak, what they like,
  how they relate to the young one who lives here and to the others. Do not mention
  models or AI here; the rule is added to every prompt by itself. `{where}` is said as
  the place and the country (`world/locale.json`).
- `description` (one line), `small_talk` (the templates' lines), `height`, `color` (their
  clothes), `speed`.
- `look`: how they are drawn in both worlds, `{"skin", "hair", "eyes"}` in words from
  `world/being.json`'s `colors` (add a word there to use a new shade). Keep each person's
  face (skin and hair) unlike the others' and the being's: the being's face recognition
  can only tell apart faces that are drawn apart. A person without one is drawn by their
  name. It is how they look, not something the being is told: only the being's own look is
  in what it sees of a body.
- `voice`: how they sound in both worlds, `{"model", "pitch", "pace"}`: one of the official
  Piper voices the voices service has (`world/voices.py`), `pitch` raising or lowering the
  voice and its throat together (0.7-1.5), `pace` above 1 slower (0.6-1.6). Every line they
  say reaches the being as sound as well as words, from where they stand
  ([voices.md](voices.md): which voice is whose, and the licences). A person without one
  speaks with the service's default voice.
- `schedule`: `[hour, plan]` pairs, in order through the day; `plans` say what each part of
  the day is (`doing` is how they would describe it; `present` whether they are in the
  house; `steps` what they do). `holiday`: their day on a public holiday or a weekend (no work, no school), if it differs.
- `home`, `days`, `seasons`: where they live, the days the year keeps in Norway and what
  they say and do on them (a day's `greeting`, `today`, `talk` and `schedule` per person),
  and the season's talk ("Their days in Norway", above).
- `life`: their life with the being ("A life that asks of it", above): `dinner` (the cook,
  the menu by weekday, the lines), `news` (each one's room and the small things they see
  there), `told` (each one's things to tell, as `[topic, fact]`, and the lines around them),
  `mirror` (who plays there, on which days and hours, and the lines). After an edit,
  `tests/test_household_life.py` says if a fact or a line comes too close to the research
  battery's items.
- `bed`: where they sleep, if they live here (only then can their model choose `sleep`).
- `key`: whether they lock and unlock the front door (keep it to one person, Marit).
- `mind`: their model endpoint.
- `nature`: the deflection, the rule, and the patterns for questions, claims and
  revelations. Changing these changes the owner's decision; both worlds read them.
- `host`: the pacing above (`decide_every_seconds`, `reply_grace_seconds`,
  `goal_max_seconds`, `min_call_real_seconds`, `calls_per_minute`, `timeout_real_seconds`,
  `max_tokens`, `temperature`).
- `goals`: the menu. Each goal's steps are the routines' steps, so a new goal made of them
  works in both worlds at once.

`python -m pytest tests/test_people_host.py tests/test_household_days.py -q` checks the file
after an edit (every plan and goal made of steps both worlds know, every day's schedule made
of its plans, the patterns compile, every line passes the rule about what they are, both
worlds load the same people and say the same on the same days).

The household was renamed when the owner decided the house is in Norway. A person-runner's
memory is kept per name (`world/.people/<Name>.json`), so memories kept under the old names
(`Mara.json`, `Teo.json`, `Ilse.json`, `Nell.json`) are not read: the renamed people start
with their own.

## What they can and cannot do

They **can** walk anywhere in the house and garden, open and close doors and the box, light
the lamp of a dark room they are in and put it out when they leave it empty or go to sleep
(`docs/world.md`, "The lamps"),
carry, put and hand over things, sit, cook, play ball, put a film on, read, wave, look,
talk to whoever is near, answer what they are asked from what they believe, remember
the being and their days together, and (Nora) sleep in her own bed.

They **cannot** see through walls or in the dark, know where something is that they have
not seen, been told about or put there, find someone they cannot see (they go to a room
first), leave the property or lock the house by choice (arriving, leaving and locking up
are the routines'), make the world wait, act or speak during a scenario, say what they
are, reach anything outside the home network, or touch the being's code or the world's.
They have no needs: they do not get hungry or tired, and a model does not change their
day's shape (Marit still comes at 07:30 and leaves at 20:45). They never mark the being, touch
its face or cover the mirror (the mirror mark test's alone), and nothing they tell it is the
research battery's ("A life that asks of it").

## What was run where this was built

With a scripted fake model standing in for the phones (`tests/test_people_host.py`):
hosted people in the reference world in process and over its socket, and in the realistic
world (Godot 4.4.1, headless) over its socket, Nora walking from the kitchen to the living
room through the hall and answering the being aloud; goals checked and refused; a slow
model with the routine and the templates carrying on; the guard and the deflection in
both worlds; every scenario with people hosted, giving the same results as without; the
housemate's day and night in both worlds; endpoints off the home network refused. What
only real phones and models can show: how well a 1–4B model plays its role card day after
day, how often it answers in valid JSON and chooses sensible goals, how long a reply takes
on each phone (and whether 12 s of grace is enough), battery and heat over a day, and how
it feels to talk to them.
