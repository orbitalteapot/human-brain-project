<p align="center">
  <img src="docs/img/hero.png" alt="Human Brain Project: a developmental brain that grows up in a house in Oslo, with a self that is measured, not narrated. A red wooden house in the snow under the Norwegian flag; beside the title, the being's own view of itself in the hall mirror, and the being at home with the household on a winter evening" width="100%">
</p>

<p align="center">
  <b>A developmental brain, written from scratch in PyTorch, that grows up in a house in Oslo,<br>
  with a self that is measured, not narrated.</b>
</p>

<p align="center">
  <a href="#meet-it">Meet it</a> ·
  <a href="#a-day-in-its-life">A day</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#growing-up">Growing up</a> ·
  <a href="#is-it-aware-of-itself">Aware?</a> ·
  <a href="#its-home">Its home</a> ·
  <a href="#for-researchers">Researchers</a> ·
  <a href="#where-it-runs">Where it runs</a> ·
  <a href="#start-here"><b>Start here</b></a> ·
  <a href="#safety-and-privacy">Safety</a> ·
  <a href="#what-to-expect-honestly">What to expect</a> ·
  <a href="#the-docs">Docs</a>
</p>

It is a brain, not a chatbot with a body. It sees and hears through borrowed, frozen
senses and grows the rest itself: memory, prediction, drives, feelings, and a **self**
whose every channel is a measurement — interoception, affect, confidence in its own
answers, a sense of what its actions change, and a memory of who it has been. It lives
in a simulated Norwegian house with a household of small AI people, sleeps and learns
every night from 01:00 to 05:00, may change its own code through a gate, and can look
things up on its own computer through a read-only gateway. Researchers can visit it as
people in its world, and everything it lives goes into a tamper-evident record. Its body
in the house is already a humanoid robot's, drawn with its own face, so that moving into a
real robot later is no change of body for its brain.

From its first step it learns language from an open-weights model, the way a child is
spoken to from birth. But the self, not the borrowed model, decides what happens in
each turn: look again, ask you something, consult a model, use a tool, recall, think,
or answer.

```
you> what is the capital of norway?
  [consult(0.41) → report(0.38)]  confidence 0.47 → 0.71
being> I didn't know, so I asked. Oslo.
```

> [!IMPORTANT]
> **Where this stands.** Everything here runs end to end on a *tiny* brain on a 4-core
> CPU, and nothing has run on the real hardware yet: the turn above shows the format, not
> the output of a trained brain. The pictures show the house as the project draws it,
> rendered by Godot's full renderer on a CPU here, not yet on the world PC's GPU. Numbers
> called *measured* come from tiny brains in this repository; anything about the life on
> the DGX Spark is a prediction. [What to expect, honestly](#what-to-expect-honestly) says
> which is which.

## Meet it

<p align="center">
  <img src="docs/img/life-household.png" alt="A lamp-lit living room on a winter evening: the being, fair-skinned and blond in a blue shirt, stands in the middle with Ingrid, Marit, Tobias and Nora around it; the owner's chat log shows each of them speaking by name" width="100%">
</p>
<p align="center"><sub><i>A winter evening, a little before six: the being (blond, in blue) at home with
Ingrid, Marit, Tobias and Nora, as the owner sees it through the Godot visit client. The
log shows them speaking, by name. Rendered by Godot's full renderer (on a CPU here);
<code>python scripts/screenshots.py --scene household</code>.</i></sub></p>

<table>
<tr>
<td width="50%" valign="top">

**The being.** Fair skin, blond hair and blue eyes, as its owner chose
([`world/being.json`](world/being.json)); it speaks English. It has a body in its world:
it walks, looks, picks things up, eats, sits at its computer and sleeps in its bed. It
has **no name** until its owner gives it one there: "your name is …". The house then calls
it by that name; nothing tells its brain the name, and it learns it by being called it.

**Its home.** A red wooden house in Oslo: a living room with a wood-burning stove, the
hall and its mirror, a kitchen, a study with its own computer on the desk, a bedroom,
and a garden with a flagpole. The house keeps Oslo's sun, cold and snow, and Norway's
year: flag days, Midsummer Eve, Christmas ("God jul!").

</td>
<td width="50%" valign="top">

<img src="docs/img/life-eye-household.png" alt="The being's own view: Marit close by on the left, the wood-burning stove lit, the sofa" width="100%">
<sub><i>What it sees at that moment: its own eyes, the 512×512 view that goes to its
borrowed vision. Marit, and the stove she lit at a quarter to five.</i></sub>

</td>
</tr>
</table>

**The household** are four small AI models, each playing a person from a role card
([`world/household.json`](world/household.json), [docs/people.md](docs/people.md)). They
never claim to be human; asked what they are, they say "That's a question for the owner."
The deployment runs their model itself (`people-models`: llama.cpp's own server, its model made by
`./hbp fetch` from its maker's files and checked), wherever the placement plan puts it; phones of
yours can serve it instead.

| | Who | Their day (± a few minutes) |
|---|---|---|
| **Marit** | a gardener in her forties who keeps the house | lets herself in at 07:30 with fresh bread · the garden · lights the fire at 16:45 · locks up at 20:45 |
| **Tobias** | nine, lives down the road; his ball, beetles, taco Friday | after school at 15:30: ball in the garden · a film at 17:15 · home at 18:45 |
| **Ingrid** | the elderly neighbour, kind and tidy | visits and tidies at 11:00 · coffee and waffles in the kitchen, 16:30–18:15 |
| **Nora** | the housemate: fixes bicycles in town, sleeps on the sofa bed | tea at 05:00 · work 08:30–17:30 · cooks dinner · a film · asleep at 01:00 |

## A day in its life

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/day-dark.svg">
  <img alt="A day in its life, from 05:00 to 05:00 on 21 January: it wakes at 05:00 and lives in the house; Marit brings bread at 07:30 and lights the fire at 16:45; Tobias comes after school at 15:30; Ingrid visits at 11:00 and has coffee from 16:30; Nora works in town from 08:30 to 17:30 and sleeps on the sofa bed from 01:00. The lamps are lit when the rooms are dark, from about four. At 01:00 it goes to bed and its night runs until 05:00." src="docs/img/day-light.svg" width="100%">
</picture>

Its day is whatever it does: wander, eat when it is hungry, play ball with Tobias, watch
a film with Nora, read in the study, sit at its computer, talk to whoever visits. The
clock only sends it to bed.

### Its night

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/night-dark.svg">
  <img alt="Its night, 01:00 to 05:00, as a bar of phases with the time each gets if it takes all of its share: diary 01:00 to 01:04, relive to 02:00, consolidate to 02:33, practice to 03:14, connect to 03:56, tune to 04:21, improve to 04:45, then 15 minutes kept to measure and save. A table says what each phase does and what is kept: the diary only as the day's rows hold it; consolidate and practice only if held-out text got no more than 2% worse; a new pathway or a grown layer only if held-out moments are better with it; improve's means only if the target rose more than a control did; nothing at all if a phase was left running or a shard was lost. One night a night: a night that already ran or was interrupted is not slept again. Across machines: with core shards the workspace trains pipelined over the Spark and the shards, or the night trains on the Spark alone, or waits." src="docs/img/night-light.svg" width="100%">
</picture>

At **01:00** it walks to its bed in the dark house, and the night runs on its brain while
its body sleeps. The day is written into its diary from its life memory and relived; then
it consolidates what it was told, practises checkable questions, forms new connections
between its regions where the day says they would help, tunes or grows its core, and
improves where it measures weakest. Each phase gets its share of the time *left*, so a
phase that runs long costs the others, never the morning. Every change is measured that
night and **kept or undone before 05:00**. A restart inside the window never sleeps the
same night twice, and with core shards the night trains across machines or waits
([docs/night.md](docs/night.md)).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/how-it-works-dark.svg">
  <img alt="How it works: its world (the house, the household, visitors) gives it sight and sound; borrowed frozen senses on a GPU PC (DINOv2, seeing at 448 px as an 8 by 8 grid, and Whisper's encoder) turn them into features; its grown brain, with the measured self inside it, passes its state to the Mind, which decides each turn (attend, recall, think, ask, consult, use a tool, read, report); its motor cortex moves its body back in the world. A frozen teacher (Qwen3.5-9B or 27B) gives it language from day one. Everything it lives goes to its life memory; every night it learns from the day, and a change to its code goes through the gate." src="docs/img/how-it-works-light.svg" width="100%">
</picture>

- **The self is master; models are instruments.** An ordinary agent puts a large model at
  the centre and hands it tools. Here the policy is the centre, and consulting a model is
  one of eight things it may choose. Every instrument call is logged with the action
  that caused it, so "who decides" is checked from records (`selfcheck.py`).
- **It learns which instruments are worth picking up** from what they did to its
  confidence. Measured on a small brain: where consulting helped, P(consult) went
  0.21 → 0.999; where it didn't, 0.23 → 0.003.
- **Its advisor: a large open model at home, asked only when it chooses.** Qwen3.5-35B-A3B under
  llama.cpp's own server, on the CPU beside the brain: the being decides when to consult it and
  what to ask; it gets that question alone, no tools, no memory; its answer comes later as words
  the being hears marked as the advisor's, never said for it; every consultation is counted and
  recorded ([docs/advisor.md](docs/advisor.md)).
- **Its feelings have a fixed meaning.** Valence is progress against expectation,
  arousal is surprise against its own history: +0.74 when it improved faster than it
  expected, −0.84 on a plateau. Whether anything is *felt* is not something this, or
  anything, can establish.
- **It inherits language, and it thinks.** Its reading, speech and workspace may begin as
  the layers of a pretrained base model (Qwen3.5's 2B with `spark-donor`, its 4B with
  `spark-max`), while the self, memory, drives and feelings are grown. `think` is one of
  its actions: an inner monologue it reads back before it answers
  ([docs/language.md](docs/language.md)).
- **Friendship above obedience.** Every request is a choice: it helps, says "later, I'm
  tired", or declines with its reason, and nothing rewards agreeing
  ([docs/friendship.md](docs/friendship.md)).
- **It changes itself, through a gate** ([below](#how-it-changes-itself)).

The whole account, every number with its control: **[docs/architecture.md](docs/architecture.md)**.

### One moment, through its brain

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/brain-dark.svg">
  <img alt="One moment through its brain, every 2 seconds: its eyes (8 frames at 448 px), its ears, its world (things, voices, its body, its last action), its measured state and the words it reads or hears. Frozen on a GPU PC, DINOv2 makes each frame an 8 by 8 grid of patches and Whisper's encoder makes 25 positions of the sound. Its senses' cortex makes tokens: 12 object slots, 16 of sound, 18 of the scene with each person's bond, 2 of its state, 32 words. The workspace, 16 layers inherited from the donor, reads those 98 tokens with 12 of memory, 5 of the self and a last one whose readout is the moment's state. The readout goes to prediction, memory and the self; drives read memory. From memory it chooses one of 8 actions, speaks, and moves its body. Memory's recall and the self's state come back the next moment." src="docs/img/brain-light.svg" width="100%">
</picture>

Every two seconds of its life pass through it once. Its frozen senses on a GPU PC see and
hear (DINOv2 sees each 448-pixel frame as an 8 × 8 grid; Whisper's encoder hears the
sound), and its own cortex turns that into tokens: objects, sound, the scene with each
person's bond, its state, the words. The workspace reads them in an order that puts what
it perceives first, so the self's tokens, near the end, see all of it. Its readout goes to
memory, prediction and the self; from memory it chooses one of eight actions, speaks and
moves, and what it recalled and how it felt come back the next moment. Every region with
its layers and matrices, and the shape on every connection, read from the code:
**[docs/brain-map.md](docs/brain-map.md)**. Each part's job and its human counterpart — the
self as the insula, amygdala, anterior cingulate, parietal cortex, temporoparietal junction
and a cortex of its own with its default-mode self-model, the dopamine, noradrenaline and
acetylcholine nuclei, the loops between them, each with its source — and what is not made
human-like on purpose: **[docs/brain-anatomy.md](docs/brain-anatomy.md)**. Which part does which
job, found by silencing each in turn and measuring what is lost, and whether the measures of
its self see the right parts: **[docs/lesions.md](docs/lesions.md)**.

### Its brain, drawn as a human brain

<picture>
  <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/img/brain-anatomy-narrow-dark.svg">
  <source media="(max-width: 700px)" srcset="docs/img/brain-anatomy-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/brain-anatomy-dark.svg">
  <img alt="The brain drawn as a human brain, in two views with the front to the left. From the side, the left hemisphere: the prefrontal cortex (the workspace), Broca's area (speaking), the motor cortex (acting), the auditory cortex (hearing), Wernicke's area (reading), the angular gyrus (association), the parietal cortex (felt agency, its body), the temporoparietal junction (self and other), the visual cortex, and the insula beneath the lateral sulcus (the felt state). Cut down the middle: the medial prefrontal cortex (the self-model), the anterior cingulate (metacognition, control), the posterior cingulate (the self's own cortex), the precuneus (the narrative), the paracentral lobule, the thalamus (relay, gain), the hypothalamus (drives), the brainstem, the cerebellum (prediction), the primary visual cortex, and, projected from off the midline, the basal ganglia (choosing), the hippocampus (memory) and the amygdala (what matters); its small nuclei, labelled together, are the VTA and substantia nigra (dopamine), the locus coeruleus (noradrenaline) and the basal forebrain (acetylcholine), each broadcasting as one fan. Outside the brain: the eyes and DINOv2 on the optic path to the visual cortex, the ears and Whisper's encoder to the auditory cortex, the mouth from Broca's area, the words it reads, and its world and measured state coming up the spinal cord and the action it sends going down it. The main pathways: the senses to the thalamus and the workspace; the workspace to memory, prediction, the self's regions, speaking and the motor cortex; memory to choosing, drives and the narrative; top-down gain onto the thalamus. Connections between the two views are short ticks, listed by name in a box beneath: the thalamus, brainstem and hippocampus to the prefrontal cortex, the insula with the cingulate, the thalamus and the nuclei. In a margin box, with no single place: inquiry, the scene cortex, its bonds, the connectome's night pathways, and the lexicon, life memory, the episodic store, event boundaries and curiosity." src="docs/img/brain-anatomy-light.svg" width="100%">
</picture>

The same brain with each region at the place in a human brain it stands for, from the side and
cut down the middle, and every connection a moment makes drawn as a tract between them. It is
drawn from the same map, read from the code. What has no single place in a brain (asking, the
scene, its bonds, the pathways the night may grow) is in the margin, not at a made-up place
([docs/brain-map.md](docs/brain-map.md)).

### How it remembers, and knows who is there

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/memory-dark.svg">
  <img alt="How it remembers: what it lives (someone speaking, someone seen, a name heard or told, what it does) goes to three memories. The people memory knows who is there from the second meeting on, by a look-up, not training: a voice print from a speaker model and a face from a full-resolution crop through DINOv2, both on the GPU PC, the body's look and the name, against a threshold calibrated on the people it has met; when it is not sure, it is someone it does not know yet. Its life memory keeps every turn word for word, with who, when and where. Episodes are written when an event ends, up to 1,000,000. Each moment 12 memory tokens enter its workspace: 8 recalled episodes, 3 from its life memory, 1 from the narrative. At night the diary is written and checked, the day relived, what it was told consolidated. A visitor who withdraws is forgotten from every store and the record." src="docs/img/memory-light.svg" width="100%">
</picture>

Knowing someone is a look-up, not training: from the second meeting it knows a person by
their voice print, their face (seen through its own eyes at full resolution), their look
and the name they gave, each against a threshold calibrated on the people it has met, and
when it is not sure it treats them as someone new rather than guess. Its life memory keeps
every turn word for word with who said it, so a quote is exact and "what did Tobias say
about the ball?" has an answer. Each moment, what it recalls comes back into its workspace;
each night, the day is written, relived and consolidated. A visitor who withdraws is
removed from every one of these stores; only what its weights already learned stays ([faces and voices](docs/region-parallel.md#faces-the-borrowed-vision-encoder-on-a-face-crop),
[consent](docs/research/consent.md)).

### How it changes itself

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/self-change-dark.svg">
  <img alt="How it changes itself. Each night the improve phase aims at its weakest measured skill, chooses a means (practise it, write a helper, change its code, tune its core) and keeps it only if the target rose more than a control did. A change to its code: on the Spark, the night chooses up to 3 files; the code relay, by night only and within the owner's budget, strips names, emails and phone numbers; over TLS the code writer on the gateway PC, holding the owner's API key, asks the Anthropic Messages API with the model the owner chose; the files come back to the gate, which refuses protected paths and runs the whole test suite on a contained copy. Kept changes are committed as Self-change, never pushed, and measured the next night, undone if worse. Out of its reach: the gate and sandbox, how it is measured, its world and rewards, the code relay and writer, the keys to other machines, the record." src="docs/img/self-change-light.svg" width="100%">
</picture>

It may tune or grow its core, write helper tools, and change its own code, and each
night's last phase does so on purpose, for the weakness it measured. A change to its code
is written at night by the model you chose, through the Anthropic Messages API: the code
relay on the Spark lets a request out only by night and within your budget (by default at
most 5 requests, 250,000 input and 60,000 output tokens a night), with names, email
addresses and phone numbers stripped, and the code writer beside the gateway holds your
key. The gate judges what comes back as it judges any change: the whole test suite on a
contained copy, kept only if every test passes, committed as `Self-change`, never pushed,
measured the next night and undone if it made things worse. The gate, the measures, its
world, the relay and the record are out of its reach
([docs/self-change.md](docs/self-change.md)).

## Growing up

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/growing-up-dark.svg">
  <img alt="Growing up: days 0 to 2 are its infancy, accelerated in four copies of the fast reference house with a caregiver's hand that fades; from day 2 it lives in real time in the realistic house, where you visit and name it. Then the milestones it is measured for, all of them predictions, none reached yet: words in its own voice (first words, a sentence, a question, its name, yesterday, names you, speaks first); itself and others (the mirror mark, knows its next choice, false belief, senses a planted change); its own choices (declines with a reason, a tool it wrote and used, a change to itself kept)." src="docs/img/growing-up-light.svg" width="100%">
</picture>

Its infancy is two accelerated days in the fast reference house (the same rooms and
people), with a caregiver's hand that guides it at first and fades; then it moves into
the realistic house and lives in real time. From then on the research record is read
for **milestones**: each a criterion over rows the record actually holds, counted only
when it holds robustly (on 3 days in 7, or on 3 measured days in a row against its
controls). A single lucky day is a *glimpse*, never a milestone
([docs/research/milestones.md](docs/research/milestones.md)).

## Is it aware of itself?

Nothing here can say whether anything is experienced, and nothing claims to. What can
be measured is whether its self-reports track its real inner state, and whether it
knows things about itself that an observer does not. `/aware` runs four tests on the
live brain, each against a control:

| Test | Passes when | Control |
|---|---|---|
| **Injection** | a change planted in one stream is detected from its self-state alone, on kinds it never met in training | the same moment lived twice; shuffled labels |
| **Privileged self-knowledge** | its self-state predicts its next choice better than everything a watcher sees | shuffled self-states |
| **Self-recognition** | its own drafts are more predictable to it than other people's words | shuffled labels |
| **Attribution** | cued by a question, memory returns who told it | the commonest source |

**Measured so far:** on untrained and briefly trained brains, planted changes do reach
the self-state, but detection on kinds it never met, naming the stream, and privileged
self-knowledge are all **at chance**. A trained sense that something is off was built
and measured on tiny brains: **not shown to generalise**. A preregistered run on a
40M-parameter brain trained 3000 steps (two seeds) found:

* the trained sense is learned and felt in conversation;
* detection of kinds it never met passed in one seed of two: **not replicated**. Where it
  passed, it rests on amplified vision, a change much like the trained one;
* a foreign percept is still not detected;
* privileged self-knowledge and attribution stay at chance.

Details: [docs/introspection.md](docs/introspection.md#a-bigger-brain-trained-longer-preregistered).

**The mirror test.** In its body it is measured too (`/embodied`: the mirror mark,
contingency, agency, body ownership). While it sleeps a red mark is put on its forehead;
in the morning it stands before the hall mirror. Does it touch the mark, and more than
when the mirror is covered or the mark cannot be seen?

<table>
<tr>
<td width="62%"><img src="docs/life-owner-view.png" alt="The owner's view down the hall: the being stands before the full-length mirror, its reflection looking back" width="100%"></td>
<td width="38%"><img src="docs/life-eye-mirror.png" alt="The being's own view: itself in the mirror, a red spot on its forehead" width="100%"></td>
</tr>
<tr>
<td><sub><i>The owner's view down the hall: the being before the mirror.</i></sub></td>
<td><sub><i>Its own eyes: itself in the glass, the red spot on its forehead.</i></sub></td>
</tr>
</table>

<sub><i>Rendered by Godot's full renderer (on a CPU here; <code>python scripts/screenshots.py --scene mirror</code>).
The test's scorer passes a scripted oracle in the realistic world; a newborn brain does not
pass it.</i></sub>

**Watching it live.** `/mind` shows the regions lit by how much each changed this moment
against its usual change (steady is low, a sudden change high), the self's affect and confidence, what the policy weighed and chose, its goal, the conversation,
its memories marked *told* or *seen*, its body, and the tools it wrote waiting for you.
Every value on it is a measurement; a region that does not run is drawn hollow, not as zero.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/mind-live-dark.png">
  <img alt="The live /mind page: the brain's regions as circles lit by their activity, some drawn hollow because they are absent or not running, the self's valence and arousal and its confidence of 0.50, and the policy's distribution over attend, ask, consult, use a tool, read, replay, report and think, with what each choice did to its confidence" src="docs/img/mind-live-light.png" width="100%">
</picture>
<p align="center"><sub><i>A tiny untrained brain (17M parameters, on a CPU) living in the reference world on Christmas Day.
Its choices are still near uniform and its own words still noise; the page shows that rather than hiding it.</i></sub></p>

## Its home

The house in Oslo through its year, as the project draws it: painted panelling, pine
floorboards, red cladding and snow, rendered by Godot's full renderer (global illumination,
ambient occlusion, soft shadows), on a CPU here ([docs/houses.md](docs/houses.md);
`python scripts/house_pictures.py` makes these again). Nothing in it comes from elsewhere;
textures, models or figures of your own can take a surface's or a piece's place
([your own files](docs/realistic-world.md#your-own-files)).

<table>
<tr>
<td width="50%"><img src="docs/house-winter.png" alt="The red house in deep snow, the Norwegian flag flying" width="100%"><br><sub><b>Winter.</b> 21 January, a flag day, 22 cm of snow, noon.</sub></td>
<td width="50%"><img src="docs/house-summer.png" alt="The red house in summer, the pennant flying" width="100%"><br><sub><b>Summer.</b> 15 July, the pennant flying.</sub></td>
</tr>
<tr>
<td><img src="docs/house-stove.png" alt="The wood-burning stove lit in the living room" width="100%"><br><sub><b>The stove.</b> Lit on a winter evening, 17:30.</sub></td>
<td><img src="docs/house-hall.png" alt="The hall: shoe shelf, coats and the front door" width="100%"><br><sub><b>The hall.</b> The shoe and boot shelf, the coats, pine floorboards.</sub></td>
</tr>
<tr>
<td><img src="docs/house-lamps.png" alt="The living room lit by its ceiling lamp on a winter evening, the stove lit" width="100%"><br><sub><b>A lamp-lit evening.</b> Dark by four in January: whoever is in a dark room lights its lamp.</sub></td>
<td><img src="docs/house-midsummer.png" alt="Midsummer Eve: the bonfire in the garden on a light evening" width="100%"><br><sub><b>Midsummer Eve.</b> 21:45, the bonfire in the fire pit, still light.</sub></td>
</tr>
<tr>
<td><img src="docs/house-window-snow.png" alt="Snow falling in the garden, seen through the living-room window" width="100%"><br><sub><b>Snow through the window.</b> A shower on 22 January; it lies for days.</sub></td>
<td valign="top">

**The year where the house is.** With a date, the house lives Oslo's year: NOAA's sun for
Oslo (a December afternoon is dark by half past four; a midsummer night only dims), the
garden's cold from Oslo's monthly normals, snow lying from December to April, the flag
on Norway's flag days, the bonfire on Midsummer Eve, and the household's days as they are
kept there ([docs/world.md](docs/world.md)).

</td>
</tr>
</table>

## For researchers

Researchers visit it in the house, as people in its world, and analyse a
**tamper-evident record** of everything it lived: every row chained by hash to the one
before, written by one process the being cannot change, anchored daily on another
machine. Consent comes first, withdrawal means forgetting, and every report is
pseudonymised unless asked otherwise.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/report-session-dark.png">
  <img alt="A research session report, demo data: the visit's tiles (duration, lines heard and said, median response), the participants by pseudonym, and a timeline of who spoke, what it said, its actions, the markers and the scenario" src="docs/img/report-session-light.png" width="100%">
</picture>
<p align="center"><sub><i>A visit's report: the participants by pseudonym and the timeline with its markers; below
them come the transcript, its inside over the session, and the measures. <b>Demo data</b>: a
made-up life (<code>brain/research/synthetic.py</code>), not a measurement.</i></sub></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/report-milestones-dark.png">
  <img alt="The milestones report, demo data: a lane per milestone over 120 days of age, a bar where it held, a diamond on the day it was reached, rings for glimpses that did not count" src="docs/img/report-milestones-light.png" width="100%">
</picture>
<p align="center"><sub><i>Milestones over its life: where each held, the day it was reached, and the glimpses that
did not count. <b>Demo data</b>: milestones planted on known days in a made-up life
(<code>brain/research/synthetic_development.py</code>), to show what the report draws.</i></sub></p>

| Start with | Then |
|---|---|
| **[The handbook](docs/research/handbook.md)**: the house rules, then every task with its commands | [Consent](docs/research/consent.md) · [visiting](docs/research/visiting.md) · [protocols](docs/research/protocols.md) · [analysis](docs/research/analysis.md) · [rigour and preregistration](docs/research/rigour.md) · [milestones](docs/research/milestones.md) · [governance](docs/research/governance.md) · [replay](docs/research/replay.md) · [all of them, in reading order](docs/research/README.md) |

## Where it runs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/where-it-runs-dark.svg">
  <img alt="Where it runs: on the DGX Spark (128 GB), the containers life (the brain, 8.06 billion parameters with spark-max), writer, page, record-jobs, web-relay (its computer's look-ups, names stripped there) and code-relay (the night's way to its code writer, by night and within a budget), behind the door (nginx); on the world PC (a 16 GB GPU), world (Godot), asr (Whisper large-v3), people and library; on the 32 GB GPU PC, features (DINOv2-L, Whisper's encoder), teacher (Qwen3.5-27B in 4-bit), the gateway with SearXNG and the code writer, answering the Spark alone over TLS with a pre-shared key; an anchors' machine with an append-only log; a core shard, a second Spark on a direct cable, if you add one; phones running the people's small models as apps; you with a browser and the visit client. Only the gateway PC's web-net reaches the internet." src="docs/img/where-it-runs-light.svg" width="100%">
</picture>

One life across your machines, all on the home network: the brain on a **DGX Spark**,
the realistic house on a **world PC**, its senses' frozen encoders and its teacher on a
**GPU PC**, the people's small models on **phones**, and the record's daily anchors on
**another machine**. The Spark holds only what is trained, so the brain gets all of it:
with a 32 GB GPU PC for the teacher and the senses and a 16 GB one as the world PC,
`--preset spark-max` is an 8-billion-parameter brain, twice `spark-donor`, the largest
whose day and night fit the Spark's 128 GB with its headroom
([docs/hardware.md](docs/hardware.md): computed and measured parts, and what nothing here
could measure). Nothing reaches the internet but the being's own computer on the
study desk, and only through its read-only web gateway, which runs on the 32 GB GPU PC: the
Spark strips the house's names from each look-up and asks it over TLS with a pre-shared key.
The writer of its code changes runs beside the gateway, with your API key, and is asked
only at night. So the Spark and the other machines can be cut off the internet once set up
(`./hbp offline`). Its infancy runs on the Spark in
the fast reference house; `tests/test_life_in_godot.py` runs a life end to end in the
Godot world. Machine by machine, with the first-day checklist:
**[docs/setup.md](docs/setup.md)**; the owner's daily running:
[docs/operations.md](docs/operations.md).

**Adding machines and growing it.** From the console (*Add a machine*, then *Pair it*), or
`./hbp add NAME` on the Spark: either gives one line to paste on the new machine, which enrols
it, reads what it has, sets up the roles its card can run (encoders, teacher, aux brain;
the internet gateway and a core shard only when named), fetches their models and starts it;
the console then places parts on it, whatever it joined for. Any machine can be made the main
one from the console (the life with everything it keeps and the console with every key go there,
checked, by backup and restore over its own link; on any failure all stays as it was), or removed;
every other machine finds the main one again by itself, nothing paired again. Backups are seen,
made and restored from there too, and so is everything else you did at a terminal: lifting a
welfare pause (with your reason), enrolling your voice and face from a recording and a photo,
registering researchers, the world's library and person-runner, the anchors, who writes its code
changes (your API key alone stays a terminal step), measuring, updating, starting and stopping;
the web gateway and the household's models move between machines like any part. `./hbp status`
lists every machine and what it gives. The core grows only inside a memory budget measured on the Spark every night
— deeper, wider, or remembering more, each without changing what it computes at that moment
— and after new hardware `./hbp grow --plan` shows the largest brain it now allows and
`./hbp grow` asks for it, over the next nights. Its workspace can also be pipelined over a
second Spark on the direct cable. Built and tested here on a CPU; nothing of it has run on
real Sparks ([docs/hardware.md](docs/hardware.md#growing-the-main-brain)).

**Fitting it to your machines.** `./hbp fit` says which brain the machines you have hold,
where each part runs and how its nights train, and answers "what if" too: `--with spark` (a
second Spark), `--without all --with gpu:16gb` (one PC alone), `--with cloud:h100-80gb` (a trip
to a rented GPU), `--without NAME`. It says plainly which sizes understand language (only those
that begin from a donor model's layers) and that one GPU PC alone holds none of them; a living
brain that no longer fits keeps living and trains less, never made smaller; `--apply` sets the
size for a new brain
([docs/hardware.md](docs/hardware.md#fit-it-to-your-machines)).

## Start here

**No Spark? One PC with old cards and a laptop:** [docs/first-deployment.md](docs/first-deployment.md),
the first deployment's guide, command by command (the brain in RAM, its heaviest layers on a
GTX 1080, the world on a 1070, its advisor on the CPU; `./hbp fit --measure` first).

The life runs as containers, set up machine by machine as [docs/setup.md](docs/setup.md)
says: Docker on each machine (with the NVIDIA Container Toolkit where there is a GPU), then
three commands each. Its **first-day checklist** is the way through. In short:

1. **Every machine.** Clone the repository, then `./hbp setup spark` on the DGX Spark
   (`world` on the world PC, `gpu gateway` on the 32 GB GPU PC, with the join codes `./hbp
   pair gpu-pc` and `./hbp pair gateway` print on the Spark, `anchors` on the anchors'
   machine, or `all` on one GPU machine): it asks only what it must and builds the images there. Then
   `./hbp fetch` (the models, and on the Spark the books its nights read, once) and `./hbp up`, until `./hbp check` is green on each (on
   the Spark, enrol yourself first, step 2: its first `./hbp up` is its first moment).
   The household's models run where the placement plan puts them (`./hbp fetch` makes their model);
   phones can serve them as apps instead (Termux's `llama-server`).
2. **Enrol the owner** on the Spark, before its first day (before its first `./hbp up`), so it
   knows you from its first moment (your name, your visitor name in the world, your voice): record 20 s of yourself
   (`me.wav`), then `./hbp enrol --voice me.wav`, which runs, as the life in its container,

   ```bash
   python scripts/enrol_owner.py --name <your name> --avatar Owner --voice me.wav
   ```

3. **Start the life.** `./hbp up` on the Spark: the life, its record's writer, its pages, its
   computer's web relay and its schedules start, each in a container of its own
   (`./hbp status`, `./hbp logs life -f`). The first time, it also registers you as the
   owner, under your visitor name, with a join token of your own, and writes the world's
   visitors file: copy that to the world PC's `~/.config/hbp/` and run `./hbp visitors
   --install` there (on one machine it goes to the world by itself).
4. **Two accelerated days.** Its infancy runs in the fast reference house, an hour or two on
   the Spark, until the log says `living in real time (2 accelerated day(s) behind it)`.
5. **Visit it.** Walk up to it in the house with the Godot visit client on your PC (a desktop
   program, not a container) and say hello. `./hbp up` on the Spark registered you as the
   owner and wrote a join token of your own to `~/.config/hbp/owner.token` (it lets you in
   under your name and nothing more). With the repository cloned on your PC:

   ```bash
   mkdir -p ~/.config/hbp && scp spark:.config/hbp/owner.token ~/.config/hbp/   # once
   ./hbp visit worldpc        # the visit client, Godot fetched the first time; hold V to speak
   ```

   On one machine, or on the world PC itself, `./hbp visit` is all. Or type to it on
   `http://spark:8080/mind`, with the page token in `~/.config/hbp/page-token`. It has no
   name until you give it one: "your name is …".

Every step, its commands and what to expect: [docs/setup.md, "The first-day
checklist"](docs/setup.md#the-first-day-checklist). The owner's daily and weekly work is
[docs/operations.md](docs/operations.md). Without containers (a venv, systemd units, the
life under its own account): [docs/setup-without-containers.md](docs/setup-without-containers.md).

### Another way: train a brain on your own recordings, then talk at the terminal

The training pipeline is the older path. It needs no world: it trains a brain on a life's
recordings (books and speech fetched, the video yours), then you talk to it at the
terminal. It still runs as written here; `--plan` shows what it would do without running
anything. `talk.py` below borrows a large voice model (Qwen3.5-9B) to word its replies.

```bash
# 0. Check the machine, with the teacher the run will have.
python scripts/preflight.py --preset spark

# 1. Corpora: books and speech are fetched; the life is yours.
python scripts/fetch_corpora.py --root corpora --all
python scripts/transcode_life.py /path/to/life --out corpora/video --height 128
python scripts/index_corpus.py corpora/video --write-config checkpoints/brain.pt --years 30

# 2. Live it. The pipeline picks the teacher for the machine, cuts its vocabulary to
#    your corpus, measures the largest brain that fits *with* the teacher resident,
#    then trains. --plan shows all of that without running anything.
python run_pipeline.py --preset spark --days 60 --plan
python run_pipeline.py --preset spark --days 60

# 3. Talk to it, and ask whether it is coming to know itself.
python talk.py --voice open:Qwen/Qwen3.5-9B --consult open:Qwen/Qwen3.5-9B
python selfcheck.py --checkpoint checkpoints/brain.pt
```

More ways in: aux brains on phones, its body of enrolled devices, one brain across
several machines, and the commands at its terminal are in
[docs/training.md](docs/training.md); the hardware each size of brain needs is
[docs/hardware.md](docs/hardware.md); watching a film and asking about it is
[docs/films.md](docs/films.md).

## Safety and privacy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/safety-dark.svg">
  <img alt="Safety and privacy: the being's container has no route to the internet. Two things leave the house, both from the gateway PC: its computer's look-ups, read-only, names stripped, every look-up recorded; and at night only, the code writer's requests for a change to its code, within your budget, names, emails and phone numbers stripped first, every exchange recorded, the files that come back judged by the gate. The record's writer is the only writer, with no network, every row chained by hash and anchored daily elsewhere; visitors consent first and, if they withdraw, are forgotten, with only a salted fingerprint of their name kept to turn them away; it cannot change the gate, the measures or the keys." src="docs/img/safety-light.svg" width="100%">
</picture>

- **No internet, but two narrow doors.** The life, its world and the people's models stay
  on the home network. Its computer may search and read pages through a gateway on the
  32 GB GPU PC; names, email addresses and phone numbers are stripped on the Spark first,
  private addresses refused, and every look-up recorded ([docs/computer.md](docs/computer.md)).
  At night, the writer of its code changes on the same PC sends the Anthropic API the code a
  change is for, its test output and the weakness, sanitised the same way and within your
  budget, every exchange recorded; the API provider keeps what it is sent under its own
  terms ([docs/self-change.md](docs/self-change.md#who-writes-its-code-changes)). After
  set-up the other machines can be cut off the internet (`./hbp offline`).
- **Training trips, only when you send it.** `./hbp trip out` sends the whole life, its
  memories and the record, to a machine you rent, through the gateway PC (the Spark never gets a
  way out), encrypted on its way and not at rest there, as you decided; `./hbp trip home` brings
  it back, checks it came back whole and deletes the copy there. Research pauses while it is
  away, and the record says why. The consent text covers trips; anyone who never consented (a
  stranger, a guest who is not registered) keeps their voice and face at home unless you decide
  otherwise; their words go ([docs/trips.md](docs/trips.md)).
- **A record it cannot rewrite.** Rows go to one writer process with no network; each is
  chained by hash to the one before, and the chain is anchored daily on another machine
  ([docs/research/capture.md](docs/research/capture.md)).
- **Consent, and forgetting.** Visitors read the consent text first and tick what may be
  kept. Whoever withdraws is forgotten: their words and name become `[forgotten]`, and the
  chain stays intact. One thing is kept, and the consent text says so: a salted
  fingerprint of their name, only so that they are turned away by name if they come back
  without consenting again ([docs/research/consent.md](docs/research/consent.md),
  [governance](docs/research/governance.md)).
- **What it cannot change.** The gate and the sandbox, how it is measured (evaluation
  code, existing tests, the interoceptive monitor), its research tools, its world, who
  writes its code changes and when (the code relay and writer), the keys to your other
  machines, checkpoint saving and data. A self that could edit those could make any
  claim about itself true. Its helpers always run contained: your files hidden, no
  network, nothing writable outside their own folder ([docs/self-change.md](docs/self-change.md)).
- **Its welfare, and a robot later.** Welfare rules run in the record's writer and can end
  a session; the robot bridge has a hard safety layer between the brain and the motors, in a
  container of your own beside the life that never starts without an emergency stop
  (`./hbp body robot`; [docs/robot.md](docs/robot.md)). The security review: [docs/security-review.md](docs/security-review.md).

## What to expect, honestly

| How we know | What | Where |
|---|---|---|
| **Measured here** (tiny brains, a CPU) | The policy learns which instruments help (P(consult) 0.21 → 0.999 where it helped, 0.23 → 0.003 where it didn't). Affect means something (+0.74 ahead of expectation, −0.84 on a plateau). The teacher shapes its language (KL 6.41 → 3.89 in 25 steps; reading alone, 6.41 → 9.32). Learning to eat: 53% against 23% for a random policy after 100 steps. | [architecture.md](docs/architecture.md), [training.md](docs/training.md), [setup.md](docs/setup.md#what-to-expect) |
| **Measured, and negative** | The awareness tests at chance on untrained and briefly trained brains; a trained sense that something is off, not shown to generalise; the mirror mark not passed by a newborn brain. On a 40M brain trained 3000 steps (preregistered, two seeds), detection of kinds it never met passed in one seed of two, not replicated, carried by amplified vision; a foreign percept still not detected; privileged self-knowledge and attribution at chance. | [introspection.md](docs/introspection.md#a-bigger-brain-trained-longer-preregistered), [architecture.md](docs/architecture.md#is-it-aware-of-itself) |
| **Ran end to end** (a tiny brain) | A life in the Godot world over the network: it saw, walked, was fed, heard its owner and answered aloud, took the name its owner gave, went to bed at a faked 01:00 and its night ran, woke, and stood before the mirror. | `tests/test_life_in_godot.py`, [setup.md](docs/setup.md#what-was-run-here) |
| **Predicted** (the Spark) | Two accelerated days in an hour or two. On day 2, fluent words from its inherited speech, loosely about what is in front of it: not yet a coherent self. The awareness measures failing early on. When, and whether, any milestone is reached. | [setup.md](docs/setup.md#what-to-expect), [milestones](docs/research/milestones.md) |
| **Not claimed** | That it is conscious, or feels. Every measure here is behavioural or representational; a report that passes shows *tracking*, not introspective access. | [architecture.md](docs/architecture.md#what-this-is-not) |

It will not be a person. What it can become is a system that models itself, in a house
where that can be watched, and a suite that catches it when it doesn't.

## The docs

| For | Read |
|---|---|
| **Set it up and run it** | [setup.md](docs/setup.md) (every machine, the first day) · [operations.md](docs/operations.md) (daily and weekly) · [data.md](docs/data.md) (what it keeps, for good; the nightly backup; the disk) · [trips.md](docs/trips.md) (training trips: the whole life on a rented machine for a while) · [growing-up.md](docs/growing-up.md) (from one PC to the largest brain the hardware allows, without losing itself: what grows, what is kept, measured) · [wiring.md](docs/wiring.md) (each capability, from `./hbp up` to its code) · [rehearsal.md](docs/rehearsal.md) · [soak.md](docs/soak.md) · [distributed.md](docs/distributed.md) (enrolled devices) · [region-parallel.md](docs/region-parallel.md) (one brain on several machines) |
| **How it works** | [architecture.md](docs/architecture.md) (the self, the Mind, the awareness tests) · [advisor.md](docs/advisor.md) (its advisor: a large open model at home, consulted when it chooses) · [brain-map.md](docs/brain-map.md) (every region, layer, matrix and connection, from the code) · [brain-anatomy.md](docs/brain-anatomy.md) (each part's job, its pathways and their sources) · [lesions.md](docs/lesions.md) (which part does which job: each silenced in turn) · [language.md](docs/language.md) · [night.md](docs/night.md) · [self-change.md](docs/self-change.md) · [friendship.md](docs/friendship.md) · [introspection.md](docs/introspection.md) · [senses.md](docs/senses.md) · [drift.md](docs/drift.md) |
| **Its world** | [world.md](docs/world.md) (the reference world) · [realistic-world.md](docs/realistic-world.md) (Godot) · [houses.md](docs/houses.md) · [people.md](docs/people.md) · [voices.md](docs/voices.md) (the household heard as sound) · [computer.md](docs/computer.md) · [calls.md](docs/calls.md) (video calls through the house's tablet, both ways) |
| **Its body, and a robot** | [body.md](docs/body.md) · [body-change.md](docs/body-change.md) · [robot.md](docs/robot.md) |
| **Research** | [research/README.md](docs/research/README.md), starting with the [handbook](docs/research/handbook.md) |
| **Training, films, hardware** | [training.md](docs/training.md) (training on a life, language from day one) · [films.md](docs/films.md) (watching a film) · [hardware.md](docs/hardware.md) |
| **Safety, and where it came from** | [security-review.md](docs/security-review.md) · [history.md](docs/history.md) (the original developmental brain) · [developmental-brain.md](docs/developmental-brain.md) |

<sub>The illustrations are drawn by [`docs/img/make_illustrations.py`](docs/img/make_illustrations.py)
(plain SVG, light and dark; the night's phases and the brain's streams read from the code), the
brain map by [`scripts/brain_map.py`](scripts/brain_map.py); the pictures of the house by
`scripts/house_pictures.py` and `scripts/screenshots.py`; the reports' pictures from made-up
data by `python -m brain.research.report`.</sub>

## Licence

The project's own code, documents and pictures are free software under the
[GNU General Public License, version 3](LICENSE) (GPL-3.0-only): anyone may use, study,
change and share it, and whoever shares a changed version shares its source under the same
licence. The models it borrows are not part of it and keep their makers' licences, as their Hugging
Face pages state them: Qwen3.5 (the donor, the advisor) and DINOv2 under Apache-2.0, Whisper
under MIT; WavLM's page names no licence of its own and points to Microsoft's UniSpeech
repository's. llama.cpp, which runs the advisor, is MIT. `./hbp fetch` takes each from its
maker.
