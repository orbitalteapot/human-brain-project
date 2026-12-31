# The night: 01:00–05:00

The brain changes at night. The day supplies the material: what it lived, heard and was
told. Between 01:00 and 05:00 (the house's time, Oslo's: `docs/setup.md`), `night.py` puts that into the
brain, and the brain is done by morning. **Nothing waits for a week of training.** Every
change made in a night is measured that same night and kept or undone before the
window closes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/night-dark.svg">
  <img alt="A life's night, 01:00 to 05:00, as a bar of phases with the time each gets if it takes all of its share: diary 01:00 to 01:04, relive to 02:00, consolidate to 02:33, practice to 03:14, connect to 03:56, tune to 04:21, improve to 04:45, then 15 minutes to measure and save; a table of what each does and what is kept; one night a night; and the night across machines with core shards." src="img/night-light.svg" width="100%">
</picture>

| Phase | Share of the night | What it does | Kept only if |
|---|---|---|---|
| **consolidate** | 20% | What it was told reaches the weights, mixed with replay of what it already knew | Held-out text got no worse than 2% |
| **practice** | 25% | It answers checkable questions — who said it, how it knows, what it was told (asked or not, and by whom), what it read, what someone who did not see believes — by its own likelihood, then learns the right answers, its self-predictions, and when its confidence is right | As above; its confidence training only if its error on held-back items did not rise |
| **connect** | 25% | **New connections form between regions** where the evidence says they would help; mature ones that never came to matter are pruned | As above, for the round that trained them |
| **tune** | 15% | It trains its core the way it has learned works for it, or grows it — a layer deeper, its feed-forward wider (both trained on the night's text read as moments, as connect trains its pathways), or its memory larger — inside the memory budget measured that night; a step of the owner's growth plan (`./hbp grow`) comes first | As above; a grown layer or units only if held-out moments are better with them than without them; growth past the budget is undone whoever grew it |
| **improve** | 15% | It aims at its weakest measured domain and chooses how to get better: practise it, write a helper tool, change its own code, or tune its core (`brain/agency/improve.py`, [self-change.md](self-change.md#improving-itself-every-night)) | The target rose more than a control domain did (or, with no control, beyond chance); a code change is measured the next night and undone if it made things worse |

That is a brain that only talks (`night.py`). **A life's night** (`run_life.py`,
`live_in_world.py`; the picture above) writes the day's **diary** first (2%), then
**relives** the day (25%), and gives the five phases above three quarters of their shares
(`brain/embodiment/night.py`, `EMBODIED_PHASES`).

Each phase gets its share of the time *left*, so a phase that runs long leaves the
others less, not the morning. The last 15 minutes are kept for measuring and saving. A
phase with under a minute left is skipped and says so, and none starts once the night's
time is up. A phase that fails is reported, and the night goes on.

## First, what the day learned

The big learning is the night's. By day the brain acts, and only two small parts learn from
what just happened, as in a human brain ([brain-anatomy.md](brain-anatomy.md#day-learning),
`brain/day_learning.py`): the **cerebellum's predictor** of the next moment, from its
prediction error, and the **striatum's critic**, from dopamine's error. Everything else waits
for the night. What the day changed is a separate, bounded delta on top of the night's weights
(at most 2% of each group's norm), and **the night's first act is to check it**, before the
diary and before any phase trains:

* each group's error on **held-out moments of the day** (every 8th moment is never learned
  from; a reservoir keeps 512 of them from across the whole day) is measured with the delta and
  without it: the cerebellum's prediction error, and its world loss as the night trains it
  (smooth L1), both against the target the night trains on (the moment as the EMA copy
  perceived it); the critic's error against dopamine's;
* where it **lowered** that group's error (both of the cerebellum's), on at least 16 moments,
  the delta is **kept**: folded into the weights the night then trains;
* otherwise it is **dropped**: the night's weights come back exactly, and the night trains from
  them;
* either way a `night` row says so (`phase: "day"`: what was kept and dropped, both errors per
  group, the delta's size, the day's steps; [research/capture.md](research/capture.md)), and the
  log a line (`[night] day: cerebellum kept (...); critic dropped (...)`).

A night that saves its checkpoint saves what was folded into it. One that saves nothing (it
trained nothing, or was left behind) leaves the fold beside the checkpoint
(`<checkpoint>.day.pt`), so a restart on that checkpoint takes it back. A night that does not
run at all leaves the day's delta as it is: the next day goes on learning within the same bound
of the same night's weights, so it never grows past it. `--day-learning off` (the owner's
setting) means nothing learns by day; `frozen` keeps what was learned today for the night's
check and learns nothing new. An accelerated day of its infancy is checked the same way at its
end, before its compressed night (`run_life.py`, `growing.py`).

**An accelerated day's night learns from what that day lived, as a real day's does.** A real
day's night relives its stretches and consolidates, practises and tunes on the journal of what
it was told. An accelerated day learns from each stretch as it lives it, but nothing of it
reached the journal: no Mind lives in its house to write one, so its compressed night's
consolidate, practice and tune each said "nothing new in the journal since the last sleep"
(docs/local-test-report.md, issue 30). Now what the people of the house said to it that day goes
to the journal at the day's end, before its night (`growing.DayWords`): each line once, as
`Nora: Good morning, Nova! I'm Nora.`, a passage each, the copy of the house it lived in named
as itself, at most 64 KB a day; the log says how many lines went (`[grow] day 1: 37 lines said to
it went to the journal its night learns from`). Its night's consolidate, tune and connect read
them from the journal's marker, as any night does, and a `grow` phase in a real night
(`--grow-when night`) writes them for the phases after it.

Practice and improve learn through sleep too, from a file of their own written just before:
sleep reads a journal only to its last blank line (one may be in the middle of a passage), and
under a subword vocabulary — an inherited language's — that file had none, so they learned
nothing and said the same. Their material now ends with a blank line (`practice.pack`).

Connect still says `it cannot read yet` in an infancy: its round reads the night's text as
moments only once the curriculum's reading or grounding gate opens (from a year of age), and an
infancy of a few accelerated days is days old. That is by design: connections form while it lives.

## Then, what the day connected

By day, connections also form at once between its regions: fast traces on its main pathways,
written every moment, added to the night's weights and never changing them, and tentative pathways
that open where co-activity says so ([brain-anatomy.md](brain-anatomy.md#fast-connections-by-day-kept-by-sleep),
`brain/plasticity.py`). **Sleep decides what stays**, right after day learning's check
(`live_in_world.py`'s `_fast_at_night`, before the night's trainer takes the living brain's weights):

* each trace is decayed to the night's hour and scored on **held-out moments of the day** (one in
  eight, at random, never written; up to 128 a trace from across the day): the target's input
  against what the trace reads from the moment before, against nothing added, and against the trace
  read from an unrelated held-out moment (chance);
* where it **lowered** that error by at least 2% and beat chance, on at least 16 moments, it is
  **consolidated** into the connectome: a new pathway reproducing it exactly, or, where a pathway
  formed before, distilled into that pathway's output weights on the day's held-out moments; the
  night then trains it with everything else, and the connectome's pruning removes it later if it
  never comes to matter;
* the consolidation is taken under the continuity-of-self battery (`kind: consolidation`), undone
  past its thresholds (unjudged, and said so, until the battery has thresholds);
* everything else is **let go** (downscaled to nothing: the synaptic homeostasis hypothesis's
  renormalisation in sleep); a tentative pathway becomes permanent or closes;
* **every layer's** trace (`brain/plasticity_layers.py`: one on every weight matrix of every part by
  day, [brain-anatomy.md](brain-anatomy.md#every-layer-by-day)) is judged the same way on its own
  held-out moments, importance-weighted, beyond what a trace of its rank gives any moment: what
  helped is **made permanent** in the layer's own weight (`W + lambda F`), what did not is
  **removed**; a language layer's that raised the speech's held-out loss past 5% is taken back;
* then the night **turns down** what grew: every consolidation, a pathway's and a layer's, is a tenth
  weaker than the day made it, and no layer's weight grows by more than 5% of its norm in a night, so
  nothing saturates;
* a `night` row says so (`phase: "fast"`: per trace its three errors, its norm, writes, tag, its
  good and bad writing, whether it was kept and how; what opened and closed by day; under `layers`,
  every written layer's numbers, what was made permanent and how much it was turned down, the speech
  measured before and after, the guard's measurements by day, the plan and what it cost), and the log
  a line (`[night] fast: the day's fast connections (... moments): 2 kept, 7 let go; ...; every
  layer: 159 traced, 94 written, 12 made permanent (turned down by 10%), 82 removed`).

Then the day's traces are gone; the morning begins with none. A night that does not run leaves them
decaying. `--fast-connections off` (the owner's setting) means none form by day.

**Born over-connected: the nights prune.** A young brain opens every connectome candidate pathway at
once, weakly (a gate of 0.05), as an infant brain's exuberant connections spread early signals
widely ([brain-anatomy.md](brain-anatomy.md#how-its-wiring-forms)). The night judges each with the
same keep or let-go test as any trace: one that helped becomes a pathway (consolidated, as above);
of those let go, **as many as its age allows stay open** for the next day (all of them at birth,
half at six years, none from twelve: `plasticity.born_share`), those that came closest to helping
first, and the rest are **pruned** for good (one may still open again by day on its own evidence).
The `fast` row's `born` says how many became pathways, stayed open and were pruned, and each pruned
trace's verdict says so. What stays open is kept beside the checkpoint, so a restart does not reopen
what a night pruned.

**Each part at its own rate.** The night trains each part at the night's learning rate times its
plasticity at the life's age (`brain/sensitive_periods.py`, `install_night`): the senses settle
first, the front of the brain (the workspace, the self, the anterior cingulate, the default mode)
stays plastic longest, the hippocampus for life. An optimizer has one rate a group, and Adam's step
does not scale with its gradient, so each step is taken once per distinct plasticity with only that
class's gradients present (every parameter stepped once, at its own rate, its moments its own). An
infant's night has every part at full rate and nothing changes; the log says the rates
(`[periods] the night trains each part at its plasticity (at 20.00 years: senses 0.15, ...)`). A sense
trained on another machine keeps its own optimizer's rate.

**Its own waves in the quiet before it wakes.** With `--spontaneous-waves infancy+night` the morning
begins (its fast connections' new day open) with a short phase of its own spontaneous waves
(`brain/spontaneous.py`: retinal waves and cochlear bursts, never words), at every age; with the
default (`infancy`) only while it is in its first year, each morning and at a life's start.

## Ending on time, whatever the brain's size

Every phase looks at its own deadline between the items of its work, never after a
batch of them, so its time is kept on a small brain and on the largest the Spark holds
alike. Where its time cuts its work short, it uses what it did and says how much:

* **improve** surveys every family by turns, an item of each, until its deadline (a third
  of its time): a survey cut short has nearly as many items of every family, the report
  says how many of how many (`3-4 of 24 items per family scored, in 5 of 5 families`),
  only a domain with enough items can be its target, and before and after a means are
  compared on the items both measurements scored. Its lived tool session, the measuring
  of an earlier code change and the gate's test run each have a deadline of their own
  (the gate's suite gets what is left once its voice has written the change);
* **practice** does not begin learning with less than a second left (sleep's measuring
  before and after would only run past it), and says so;
* **relive** relives the day as far as its time goes and says how many of its stretches
  that was; **connect**, **consolidate** and **tune** stop training at their budget and
  keep time for their measuring; the **diary** is one entry.

A phase that does not keep to its time anyway (a bug, a stuck process) cannot keep the
night past its end: each phase runs in a thread of its own while the night watches the
clock, and one still running when half the margin is left (and at least half a minute of
real time after that) is **left behind**. Nothing starts after it, nothing of that night
is saved (what it was changing may be half changed: `night.py` saves nothing and exits 1,
the life keeps the brain it has), and the night ends. The life wakes its body when the
window closes even if the night has not ended, and does not take what that night does
afterwards. An accelerated day's night (`run_life.py`) waits for a late phase instead
(its next day trains the same weights at once) and starts nothing after the end.

What was cut short is in the night's report beside the phase (`cut short: ...`), in its
`night` row in the research record (`cut_short`), and in the night's `report` row
(`cut_short`: the phases; `abandoned`: the phase left behind).

## One night a night: a restart inside the window

A night is one set of phases, at most one of the owner's growth steps, and one report. So a
life (or `night.py`) started again between 01:00 and 05:00 — by `./hbp update`, `./hbp
backup`, `./hbp restore`, a crash and its restart — does not sleep that night again.

**What it knows, and from where.** Every night writes beside the checkpoint
(`<checkpoint>.night.json`, `brain/agency/night.py`'s `NightLedger`) as it begins, as each
phase starts and when it ends. The night is named by the house's date twelve hours earlier,
as the code writer counts its budget (`world/code_writer.py`): 01:00–05:00 on the 6th is the
night of the 5th. The research record confirms it where the ledger says nothing: its writer
keeps the newest night a real night's `report` arrived in, by its own clock (`lived_night`;
an accelerated day's report does not count), and a life rests on that too.

**The rule**, as the life goes to bed:

| Tonight's entry | What it does |
|---|---|
| none (or another night's) | it sleeps its night |
| **ended**: finished, abandoned (a shard lost), left behind, failed | it goes to bed and **rests** until the window closes: no phase runs, nothing trains or grows, no second report (`[night] bedtime: the night of 2027-01-05 ran 01:00-04:45 ... it rests in bed until 05:00`; the record's `night` rows say `bedtime`, `resting`, `waking`, `awake`) |
| **interrupted**: begun, a phase started, never ended (the process stopped in the middle) | it rests until the window closes too, and the next night takes up what this one did not keep |
| begun, **no phase started** (stopped while its phases were being made: the shards awaited, the trainer loaded) | nothing of it happened, so it begins again |

**Why an interrupted night is not resumed.** A night saves only in the morning, so nothing
of an interrupted night was kept: resuming "the remaining phases" would train the later
phases on a brain without the earlier ones, and running all of them again would be a full
night in what is left of the window. Some of what a night does is kept at once outside the
checkpoint — the day's diary entry, the helpers and code changes improve wrote, the code
writer's budget for the night, the research record's rows — and running those phases again
would be a second set. Nothing is lost by waiting: the journal's marker did not move, so the
next night consolidates what this one did not; the owner's growth step waits a night (the
plan steps by the brain's shape, so the step not kept is the one taken next); and the day's
relived stretches went with the process anyway. A night stopped before any phase began left
nothing behind, so that one begins again.

**Told once.** The life that starts after an interrupted night says so in its log, and, with
a research record, writes that night's one `report` row (`interrupted: true`, `saved: false`,
`abandoned`: the phase it was in) unless the record already has one; the ledger then marks
it `interrupted`, so a second restart says nothing more. A night that finished wrote its
report; a restart writes none, so the welfare pause is not lifted again (the writer also
counts only a night's first report: [research/capture.md](research/capture.md)).

`night.py` follows the same rule: run again inside the window after tonight's night ended or
was interrupted, it says so (`Not sleeping again: ...`) and exits 0.

**A training trip's rounds** (`night.py --stretch`, [trips.md](trips.md)): on a rented machine,
by day, the same phases run in rounds of a night's length at most, each in a window of its own,
and are recorded as `accelerated`. A round is not a night of the house: it neither reads nor
writes the ledger, so the real night that follows, inside the house's window, is slept under
this rule as any night is.

**What it does not touch.** The accelerated infancy's compressed nights (`run_life.py`,
`brain/embodiment/growing.py`) are not the house's nights: they neither read nor write the
ledger, and its record rows carry `accelerated`. With `--grow-when night` the accelerated
days are lived in the `grow` phase of a real night, which the rule covers like any phase.

A shard lost in the middle of a night is said once, plainly, in the report and the record
(`shard1 was lost during relive: it stopped answering (Connection closed by peer ...)`); the
phases after it say only `skipped: the night was abandoned in relive`, and the error in full
is in the log once.

## Practice

Practice is the main training for the self (`brain/agency/practice.py`). Every question
is multiple choice, so it is answered from the first night by the likelihood its own
language gives each option; its confidence is its metacognition head reading that
answer. Each family has structures it practises and structures it never does — second-
order belief and deception for false belief, quotes cut to fragments, things you said in
conversation for "how do you know", the reverse direction for told facts, continuing a
passage, and "will I ask for help?". What it was told is not only what it asked: a
statement someone made to it about itself or someone it knows ("Your name is Nova.",
"Tobias is nine.") is practised as who told it, what that person told it, and the
question its form plainly answers ("How old is Tobias?"), always as it was said and by
whom. `/selfother` in `talk.py` measures only those, each
against controls (chance; true-belief versions where answering "where it was" is wrong;
the options shuffled; for self-prediction, an observer who knows only the item type and
the same words with its self taken out), and reports what it practised separately, as
practised. `/practice [N]` practises while you watch. `selfcheck.py` reads both logs
(`<checkpoint>.practice.jsonl`, `.selfother.jsonl`).

## Setting it up

From cron, every night at 01:00:

```cron
0 1 * * *  cd /path/to/human-brain-project && python night.py --checkpoint checkpoints/brain.pt --corpora corpora >> checkpoints/night.log 2>&1
```

Or a systemd timer (`~/.config/systemd/user/brain-night.timer` with `OnCalendar=*-*-* 01:00`,
and a matching `.service` that runs the same command). `--window 23:30-04:00` moves the
night, and `--wait` starts now and sleeps when the window opens.

**A being that lives in a world sleeps inside its life** (`run_life.py`,
`live_in_world.py`): at 01:00 it goes to bed in the dark house, and the same phases run on
its brain while its body sleeps — **improve** included, with the owner's `--voice`,
`--self-change` and `--self-approve-tools` as for `night.py` — after the day's **diary**
(written from its life memory, `brain/memory/diary.py`) and **relive** (the day it lived,
replayed through the world step); the tuner, the practice logs, what improving has
learned and its autobiography carry from night to night beside the checkpoint. Its infancy's accelerated days each end with the same night
compressed into minutes (`--accelerated-night-minutes`, `brain/embodiment/night.py`'s
`compressed`: every phase keeps its share). `deploy/systemd/hbp-life.service` runs the
life; `hbp-night.timer` is for a brain that only talks, and does nothing while the life
runs.

`night.py` will not touch a checkpoint a training run is writing. A conversation left
open overnight keeps talking with the brain it loaded. Restart `talk.py` in the morning
to talk to the rested one.

## What a night on the small test brain did (CPU, a 21-minute window)

```
Night 17:15-17:36: slept 17:15 to 17:17
  consolidate   1.6 min  Slept 1999 steps in 96s on 477 new bytes of the journal
  connect       0.0 min  not part of this brain yet
  tune          0.1 min  Tuned with 'gentle' (not tried yet): 100 steps, learned +0.0062 nats, forgetting -0.51% — kept
```

On the Spark, four hours is roughly 10–40 thousand text steps, or a few thousand media
steps, depending on the batch. That figure is an estimate; the first real night will
measure it.

## How much a night's reading changes its speech

`scripts/measure_night_speech.py` grafts a tiny made-up donor into a small brain, as a new life
inherits one. The donor is a decoder of the real donor's architecture at toy widths, with random
weights, and its tokenizer is trained on a paragraph of prose. The script then takes the night's own text steps
(`trainer.step("text", ...)`, as `consolidate` does) and measures how far each group of speech's
weights moved: `||W_after - W_before|| / ||W_before||`. It runs on the CPU in under a minute:

```
python scripts/measure_night_speech.py --steps 10
```

| Steps | Language loss | Inherited decoder (209,584) | Word table and head (19,500) | Prefix projections (8,384) |
|---|---|---|---|---|
| 10 | 5.71 → 5.38 | 3.3% | 6.9% | 0.00% |
| 30 | 5.71 → 4.82 | 8.6% | 21.0% | 0.00% |

(AdamW, learning rate 1.5e-4 after a 2-step warm-up, 4 windows of 64 tokens a step, a newborn's
full plasticity.)

- **The inherited speech's own weights move.** Its decoder and its word table are copied from the
  donor and never frozen, so a night's reading trains them directly, a few percent in ten steps.
- **The prefix projections do not move at all.** The text step reads prose through
  `language_hidden`, the donor's path with no prefix: its gradient never reaches the projections
  that put the brain's state and workspace into speech.
- **Where the prefix learns instead.** It learns from the moment steps (media, and a world's lived
  moments): the `production` term describes what it perceives from its workspace, through the
  prefix, once the curriculum's grounding gate is open.

What a tiny random donor cannot show is how a pretrained donor moves under the same steps. Its
weights have another scale, so the percentages will differ; the zero for the prefix will not.

## Growing, inside the budget

The tune phase measures the room the core has to grow before it chooses
(`brain/growth/budget.py`: the device's memory, less what stays resident and a headroom —
[hardware.md](hardware.md#growing-the-main-brain)), every night, so a machine with more
memory raises it by itself. Its summary ends with the figure, e.g. `room to grow: 8.5 GB, about
7 more workspace layers on NVIDIA GB10`.

* **Where it is needed** ([brain/growth/need.py](../brain/growth/need.py)). Every growable part
  has a need, measured each night from its own signals: the workspace, the self cortex, every
  anatomical region with layers of its own, the episodic stores and the pathways between regions.
  A part is **stalled** when its own objective's error stays high and has stopped falling (each
  objective a step reports is a region's own: the world model's error the cerebellum's, recall the
  hippocampus', speech the speech cortex's; a ledger beside the checkpoint, `<checkpoint>.need.json`,
  keeps each one's first error and its last sixteen, fed by every step of the night: how much of
  the first error remains, times how far its progress has fallen below 2%); **saturated** when its
  activations on the night's held-out moments use nearly all of its width (their effective rank,
  over half of the width counting, nine tenths full; measured only with twice as many rows as the
  width); **full** when a store is 90% of its capacity or more; and a **pathway is due** when the
  connectome's evidence that a region's error lines up with what another region carries reaches
  its threshold. Saturated asks for more units, stalled for a layer of its own, full for more
  memory. The whole brain's plateau (below) is the workspace's own stall, so when nothing else
  needs more the workspace grows as it always did. The tune phase ranks the needs and grows the
  neediest that fits the budget (one at least half; before practice stops paying, only one of
  0.8 or more): **a region gains units or a layer of its own** ([brain/growth/regions.py](../brain/growth/regions.py):
  a block appended to its stack, units in its hidden layer, a residual layer of its own at the end
  of a feed-forward, all born silent), **two regions gain a pathway** (the connectome's, below), or
  the workspace, the self cortex or the stores grow. A part the night's moments do not reach (the
  senses: its eyes and ears are closed at night) cannot be trained or judged then, and waits, as
  a pathway from a sense does. Its summary ends with the neediest parts (`need: its cerebellum
  0.63 (deepen); its workspace 0.50 (deepen)`), its result carries each need, and a growth's
  research row the need that chose it.
* **What it may choose.** Once ordinary tuning has stopped paying (three rounds that
  learned under 0.01 nats), the growth plans that fit are offered first: `grow` (a layer
  deeper), `widen` (a quarter more feed-forward units in every workspace layer) and
  `remember` (half again the episodic stores' capacity, only when they are nearly full); and
  where a measured need asks, `grow_region`, `widen_region` and `connect`, each with the part it
  grows. **No ceiling but the budget**: no count of layers, no widest width and no count of
  pathways limits growth; the measured budget is the only limit on size, and the continuity
  battery the only one on change.
  Untried ones first, then by the same credit as every plan. Each is function-preserving at
  the moment it happens (`brain/growth/ops.py`) and refuses past the budget it measures
  itself. The night's text steps never pass through the workspace, so after every text step
  the round takes a step on the same rows read as *moments* (as the connect phase does) that
  moves only what grew: the new layer, or the new units, tried as a feed-forward of their own
  beside each layer's. What grew stays only if the round is kept **and** held-out moments are
  better with it than without it (a lesion); new units are then folded into the
  feed-forward, their Adam moments with them. More memory has nothing to train and stays if
  the round is kept. A tuner without a measured budget does not grow (a conversation's
  `/tune` measures one at its start).
* **What it must end with.** After the round, the night checks the brain against the
  budget it measured and undoes any growth that does not fit, whatever code grew it, and
  across cards or machines cuts the stages again (each card's share by its speed, within what
  its memory holds).
* **When everything is full** it does not stop silently. When what a part needs fits nowhere —
  the brain's cards, its RAM, its core shards — the night says so and what would let it grow
  (`full: about 3 GB more for its training state: add a card of 3 GB or more beside NVIDIA H100,
  or move it to a machine with 83 GB or more, or add a core shard over a direct cable`), beside
  the checkpoint (`<checkpoint>.full.json`); `./hbp grow --plan` (the console's growth view) and
  `./hbp fit` say the same. The budget is measured again every night, so when hardware is added
  the next night finds room, grows, and clears it: growth resumes by itself.
* **The owner's plan first.** When the owner asked (`./hbp grow`, `<checkpoint>.growth.json`),
  the phase takes the plan's next step before it chooses — one layer, a quarter more width
  or more memory, as the plan orders them — and the round (`steady`) trains what it added
  on its moments, as above. No lesion judges it and the guard may undo the round's weights,
  never the growth: the owner asked, and a grown part at birth computes nothing new. The step
  counts as a change, so the night saves it even when nothing else that night was kept (such
  a step was lost before, and taken again the next night). A step that no longer fits waits
  and says so.
* **Told as growth.** A kept growth is a `growth` episode in its autobiography ("I grew in
  the night: its workspace grew from 24 to 25 layers." / "I grew, as my owner asked: …"),
  and in a life with a research record a `night` row with phase `growth` (who asked, what,
  how many parameters, before and after). The living brain takes the grown shape in the
  morning before the night's weights load into it (`ops.follow`).

## Across machines

**A machine's own cards first.** A machine with more than one card that trains the brain
(Ampere or newer) spans them all with no setting (`--brain-cards auto`, the default; `off`
keeps it on its first card): **the whole brain** is cut across them in the life's own process
(`brain/growth/stages.py`'s device map, [brain/regionparallel/devicemap.py](../brain/regionparallel/devicemap.py)):
every stack in layers — the donor's reading and speech, the self cortex, the workspace, the senses'
encoders — and every region whole on some card, each card's share by its speed within what its
memory holds (each at what its helpers leave free). The night's brain is placed before its trainer
is made, so no card ever holds the whole of it; each card keeps its parts' weights, gradients,
optimizer moments, slow copy and living copy; one global clip covers them all. After every growth
step the grown layer or unit takes its card, and the map is made again (`ops.recut`): whole layers
and regions move with their slow copy and moments, and nothing about what the brain computes
changes. A card added or taken away is used or left at the next night's start. `--brain-cards
stages` keeps the older way: the workspace's layers alone, a process a card, the rest on the first
card. A spread brain is bigger, not faster a moment; at night its rows in flight keep the cards busy
([hardware.md](hardware.md#a-machines-cards-one-brain), [region-parallel.md](region-parallel.md#the-whole-brain-across-cards-and-machines)).

Where the owner added core shards (`./hbp add NAME --roles core`; the life is started with
`--core-shard NAME --core-link CIDR --core-address IP`, as `./hbp` writes them into its
settings), the night trains the workspace on the Spark and the shards at once
(`brain/regionparallel/lifecore.py`; [hardware.md](hardware.md#adding-machines-raises-the-ceiling),
[region-parallel.md](region-parallel.md#the-core-across-machines)). The living brain stays
whole on the Spark all night, as by day; the night's trainer holds only the Spark's stage.

**At its start, it decides** — and never starts a night it cannot finish. The Spark's core
door opens on the core link and waits up to two minutes (`--core-wait`) for the shards,
which wait at it all day; the budget across the machines is measured from those that came.

* **Across them**, when the brain as it is fits the Spark and the shards that came: each
  shard builds its stage and is given its part of the checkpoint by name; a shard that came
  but is not needed is let go.
* **The whole brain across them** (`decision: map`), when the workspace's stages alone do not hold
  it (the rest of the brain does not fit the Spark) but the whole brain's map does: its regions and
  the stacks that grow stay on the Spark, the other stacks' layers (speech's, reading's, the
  senses', and regions the life does not reach directly) go to the shards as parts of the brain
  (`brain/regionparallel/remote.py`), hollow on the Spark, trained there with one global clip, saved
  whole by name. The living copy's share of them goes too for the night and comes home in the morning
  (from the checkpoint the night started from, if a shard is lost). Tonight those layers do not grow.
* **On the Spark alone**, when no shard came (or none can hold a layer) and the brain fits
  the Spark: as every night did before shards; it grows only within the Spark's room.
* **Part of it, on the Spark alone**, when even the shards that came cannot hold the brain
  but some of its workspace layers can train on the Spark beside the rest of it: those train
  tonight and the others are frozen, and the next nights train them in turn (below, "A brain
  larger than its machines"); where not one fits beside its whole language, the language's
  layers take turns too. The shards that came are let go; nothing grows tonight.
* **It waits**, only when not one workspace or language layer fits even at one row a step:
  nothing trains tonight, each training phase says why
  (`waits: its training state needs …; not one workspace layer can train …; spark2 did not
  come: nothing trains tonight`), and the research record has a `core` night row with the
  decision, the shards that came and the cut (and `plan`, below). The diary is still written.

A shard that is offline shrinks that night's budget: the night trains on what is there if
the brain still fits (the owner's next growth step waits, and says so), the layers the Spark
holds if only some fit, or it waits. (A night that used to wait whenever a shard was missing
now trains part of the brain when it can.)

**What each phase does with the shards:**

| Phase | With core shards |
|---|---|
| **relive** | Through the pipeline: the day's world steps run the workspace stage by stage, each stage training its own layers, one clip over all of them. |
| **consolidate** | Its text steps never pass through the workspace, so the shards' layers rest; their slow copies follow every step as one machine's do, and its undo point is taken on every shard too (a round that forgot is undone there as well). |
| **practice** | The same: text steps and its own heads on the Spark; answering its questions runs the workspace through the pipeline without gradients; undo points on every stage. |
| **connect** | Through the pipeline: the moments it replays run every stage; its new pathways are on the Spark, and what the shards computed for a pass that trains only them is dropped. |
| **tune** | Grows where the layers are — a layer on the last stage, units on every stage from the same draws — trains what grew on moments on every stage, lesions it everywhere, and **cuts the stages again** after it, so each machine holds its share of its room. The owner's step comes first, checked against the machines that came. |
| **improve** | Uses all of these (practise, tune, undo points); a code change is measured on the brain wherever its layers are. |

**A shard lost in the middle ends the night.** The brain is then half-changed across the
machines, so the night is abandoned as when a phase is left behind: nothing of it is saved,
the living brain keeps the brain it had, and the report says why, once and plainly (`tune
abandoned: spark2 was lost during tune: it stopped answering (Connection closed by peer …)`;
the phases after it: `skipped: the night was abandoned in tune`; the research record's
`report` row has `abandoned` and `lost`), with the error in full in the log once. The next
night decides again; a restart inside the same window does not (it rests: "One night a
night", above). An accelerated run (`run_life.py`) stops at its last saved day and decides
again when it starts.

**In the morning** the brain is saved whole by parameter name (the shards' stages come
through files on disk, never all into the Spark's memory) and the living brain takes its
grown shape and its weights from that checkpoint.

## A brain larger than its machines: it trains less

The owner's decision for a living brain that no longer fits its hardware — a machine taken
away, or the brain moved to a smaller one — is **keep it whole, train less**. It keeps living
by day as long as running it fits (day inference is not changed by any of this). Its nights
train only what fits, or wait until the hardware is back. Nothing it learned is lost.

**At its start, every night decides how it trains** (`brain/growth/partial.py`'s
`plan_night`, from the budget measured then: `brain/growth/budget.py`), with core shards or
without (`lifecore.night_plan`; `live_in_world.py` and `night.py` alike), before the night's
trainer is built:

| How | When | What trains |
|---|---|---|
| **whole** | the whole brain's training state fits this machine | everything, as always |
| **across** | it fits the Spark and the core shards that came | everything, across them (above) |
| **partial** | it fits neither, but some workspace layers can train beside the rest of the brain | the rest of the brain, and **k of its L workspace layers** (and, where that trains every layer sooner, some of its language's layers); the others are frozen all night |
| **partial, the smallest part** | not one layer can train beside the rest of the brain training, even at one row a step | **only tonight's layers**: the rest of the brain is frozen too (a PC with little memory) |
| **rest** | not even one layer can, with everything else frozen | nothing; each training phase says why |

**What fits** is counted with the cost model growth uses, at the bytes per parameter of the
optimizer the trainer builds. What may reach the device is what the budget leaves after its
headroom and what stays resident (activations, both episodic stores, the living brain's own
copy, undo snapshots; the owner's limit, `--memory-budget-gb`, can lower it). Inside that:

* the rest of the brain, training: weights, gradients, optimizer moments, its slow copy;
* each workspace layer that trains: its weights, gradients, moments and whole slow copy;
* each frozen layer: its weights and slow copy only. Every forward pass still runs through
  it, and gradients flow *through* it to the layers below, but it gets none of its own.

**Which layers** — by rotation. Tonight's k layers follow on from where the last partial
night stopped, wrapping round past the last layer (on 8 layers, 3 a night: 0–2, 3–5, 6–7 and
0, …), so over ⌈L / k⌉ nights every layer has trained. Where the rotation stands is kept
beside the checkpoint (`<checkpoint>.rotation.json`), as the night's ledger is. It moves on
only when the night's training is saved: a night abandoned, or one that kept nothing, leaves
the same layers for the next.

**Nothing is lost while a layer is frozen.** Its optimizer moments are not on the device:
the night's trainer reads the checkpoint mapped from disk and takes them out of it by name
(`brain/growth/frozen.py`), and the morning's checkpoint has them back, by name and in their
place, bit for bit. The next night that trains the layer loads them as it loads any, its
Adam step count where it stopped: a layer's state is never reset by having been frozen. Its
slow copy keeps following it, as every night (towards weights that do not move).

**What trains besides the workspace.** The rest of the brain — the readers, speech, memory,
self, choosing, drives and the pathways between them — trains on every partial night: the
night's text phases (consolidate, practice) train those parts (a text step never passes
through the workspace). The language's stacks of like layers (speech's decoder, reading's
encoder) may take turns as well, in a rotation of their own kept beside the workspace's
(`language_next`), the vocabulary, the heads and every region training every night.

**Every layer trains within the fewest nights, so more room never trains less**
(`Costs.best`). Of every way to split tonight between workspace layers and language layers
that fits, the night takes the one under which the stack that trains least tonight trains
the largest share of its layers (every layer of both has trained within ⌈1 / that share⌉
nights), then the most of both. Its whole language trains when that is best; otherwise its
language takes turns too. Before, the language took turns only where not one workspace layer
fitted beside it, so a card with more room could train less: small-donor on the owner's RTX
5080 trained 1 of its 12 workspace layers with nothing beside it, and 4 of 12 and 5 of its 28
language layers with 1.5 GB taken (docs/local-test-report.md, issue 5). Now it trains 7 of 12
and 17 of 28 with nothing beside it, 3 and 7 with 1.5 GB taken, and less only as less room is
left (`tests/test_night_turns.py`). Every split that fits in less room fits in more, so the
choice can only improve with room; ``partial.trained`` compares two plans the same way where
the advisor may yield its memory for a night.

**Fewer rows, then the smallest useful part.** Where nothing fits at the night's rows a step,
the night plans fewer rows (down to one; the plan says so, and the night trains at them).
Where even one row leaves no layer room beside the rest of the brain training — a PC with
little memory: a 16 GB PC whose 4 GB card holds the 6gb preset — the night no longer rests for
ever: **only the smallest useful part trains**. The rest of the brain is frozen too (its
weights and slow copy stay, without gradients or moments on the device, as a frozen layer's),
and the layers that then fit train, in turns, as many as fit, chosen as above. The report says
so (`trained 2 of 2 layers … and 3 of its 3 language layers, the rest of the brain frozen too;
the rest on the next nights`), and `./hbp fit` counts such nights the same way. A phase whose
steps read through none of tonight's layers (a text phase, on a night whose layers are
reading's or the workspace's) learns nothing and says `nothing that trains tonight is on its
reading path`; the journal's marker does not move, so a later night learns what it held. Only
when not one layer fits, with everything else frozen, at one row, does the night rest.

**What it may count as beside it.** On a PC whose card holds the brain resident, the night's
budget counts the card less its reserve and whatever else is placed on that card. `./hbp`
writes the second into the life's settings (`HBP_NEIGHBOURS_GB` in its `life.env`): every
part the placement plan puts on the brain's card, by `./hbp fit`'s own figures — the world at
medium quality (6.0 GB), the senses' frozen encoders (3.9), the speech recogniser (2.7), the
household's models (4.0), a teacher host (11.2 for small-donor's; one by night in the senses'
place counts the larger of the two), the advisor's and its night teacher's layers
(`brain/placement.py`, `card_neighbours`). Before, it was a fixed 3.9 GB whenever the senses
shared the card, and nothing for the rest (issue 4). A card with memory of its own is never
budgeted as the Spark's pool, whatever the life's container mounts (issue 3, `on_the_spark`).

**Growth waits** on a night that cannot train the whole brain: it does not fit, so it has no
room to grow into. The tune phase's budget counts the whole brain (its room is none) and says
`growth waits: tonight trains 3 of 8 workspace layers (layers 2..4)`; every way to grow
refuses (`ops.check`), the owner's step of `./hbp grow` too, which waits and says why
(`./hbp grow --status`).

**Said plainly.** The night's report has one line for it — `trained 3 of 8 layers (layers
2..4); the rest on the next nights`, or `rested: its training state needs …` — and so do the
research record's `report` row (`trained`, and `plan`: the mode, the layers, the reason) and
`./hbp status` (`Last night (…): trained 3 of 8 layers …`; with core shards, under `Core, last
night: partial — …`). The core's status file says what each night decided from the first night
that could not train the whole brain on.

**Not for the accelerated infancy.** `run_life.py` lives its accelerated days with one
trainer from start to end; a brain whose training does not fit waits there, as before, and a
life's `grow` phase (its accelerated days lived at night, `--grow-when night`) waits on a
partial night and says so.

`tests/test_night_partial.py` holds it on a tiny brain of four workspace layers: with a budget
that fits all the night is bit for bit the night it was before plans; with one that fits two,
exactly those two change, the other two and their Adam moments are bit-identical in the
morning's checkpoint, and the next night trains those two with their moments back on their
parameters; the rotation covers every layer in ⌈L / k⌉ nights; a budget that fits nothing
rests and says why; and a core shard that did not come, where the Spark alone holds three of
the four layers, trains those three instead of waiting.

## New connections

The region wiring is no longer fixed. `brain/regions/connectome.py` lets any region grow a
pathway to any region the anatomy does not already connect it to:

- **A pathway carries the source's activity from the previous moment** into the
  target's input. It is a long-range connection with a delay, so it can never form a
  loop within a moment.
- **It is born silent.** Its output weights start at zero, so at birth the brain
  computes exactly what it did. It only comes to matter as training gives it a use.
- **Where to grow is measured.** For every candidate, the night tracks how consistently
  the source's activity lines up with the target's error signal. That is the gradient a
  new connection would receive (the rule sparse training uses to grow synapses), here
  applied to whole regions.
- **It grows only on evidence.** The score is compared with the same statistic computed
  on rows paired at random, so an unrelated pair scores about 1. On synthetic data, the
  one real relation scored 9.6× chance and every unrelated pair 0.8–1.5×. A pathway
  forms only above 3×.
- **Pruning.** Once a pathway is mature, if its output is still a negligible fraction of
  its target's input, it is removed.
- **Development.** Up to four new pathways a night in childhood, one in adulthood.
  Pruning grows stricter through adolescence. No count caps the total (it was 32): every
  candidate the evidence supports may form, and the memory budget refuses what does not fit.
- **Where a region needs one.** Besides the connect phase, the tune phase forms a pathway as
  growth where a region's need asks for one (`connect`, `brain/growth/regions.py`'s `pathway`):
  the most promising candidate into the neediest region, tried, lesioned and kept or taken out
  like every growth, refused past the budget.

### In the brain

The connectome is part of `Brain.encode` (`cfg.connectome`, on by default).

- **Sources** are per-moment summaries: vision's slots, hearing, reading, the
  workspace, memory's readout, the narrative, the cerebellum's prediction, the self's
  tokens, the basal ganglia's choice and value, the hypothalamus' drive change. A sense
  that did not work in a moment (no video, a closed gate) is absent, not zero.
- **Targets** are additive inputs: the senses' top-down context, the thalamic relay,
  the hippocampus' input, the cerebellum's input, the basal ganglia's, the
  hypothalamus', the self's tokens in the workspace, and the state language
  production speaks from. The wiring `encode` already has (and `/mind` draws) is
  never a candidate: 51 candidates remain.
- **The delay is real.** The previous moment's sources ride in the recurrent state:
  across the windows of a training sequence, and across moments of a conversation in
  `MindState` (saved with it). The first moment has none.
- **Exactness.** A brain with nothing formed computes bit-for-bit what a brain without
  a connectome does, and so does a brain the moment a pathway forms — every output of
  `encode` and the loss of a whole media step (`tests/test_connectome_brain.py`).
- **Evidence while it lives.** Every `connectome_evidence_every`-th training step (4 by
  default; 0 turns it off) the gradient on each target's input is read off the
  backward pass beside the previous moment's sources. It changes nothing computed and
  is saved with the brain, so the night starts from the day's evidence.
- **Forming while it lives** is optional: `connect_every` steps (0 by default: only at
  night), on the developmental clock.

### The connect phase

The night's material is text, and a text step never passes through `encode`. So the
round reads the material as *moments*: each row of a window is one moment, perceived
with sight and hearing blank (neither sense is trained), memory and sources carried
row to row, and scored on what a media step scores that needs no senses — describing
what it just read, predicting the next workspace, recalling the words.

1. **Evidence** on replayed moments, at most a quarter of the phase, added to what
   life training gathered and saved.
2. **Form** the most promising candidates (silent) among those tonight's moments
   reached. A pathway from a sense is never formed at night: with the eyes closed it
   could be neither trained nor measured, so it forms while it lives
   (`connect_every`).
3. **A guarded round**: `sleep(..., since=)` as tuning uses it — journal and replay,
   held-out text measured, everything undone if it forgot — and after every text step
   a step on the same rows that moves *only the pathways*. Nothing else in the brain is
   trained by an objective the guard does not measure.
4. **Kept or undone**, per pathway, by lesion on held-out moments (never trained on):
   the loss with it against the loss with it silenced. One that trained and does not
   help is taken out; one the round never moved stays silent for life training to
   train or prune. An undone round takes every pathway it formed with it.
5. **Prune** mature pathways that never came to matter.

What it did on the tiny test brain (CPU; `tests/test_connectome_brain.py`), on a
setting with one relation known to exist — what it expects of the next moment must
equal a reading of what it read a moment ago:

```
Formed reading->hypothalamus (4.5x chance); kept reading->hypothalamus (held-out
moments +0.4676 nats worse without it); 20 steps, held-out moments 1.4575 -> 0.9963
nats, text forgetting -30.27% — kept
```

Across five seeds the pathway formed came from reading every time (into the
hypothalamus four times, into the hippocampus that feeds it once) and was kept with a
positive lesion gain every time. With errors that are pure noise nothing formed in any
seed (the best candidate scored 1.5–2.8x chance against a threshold of 3). On the
tiny brain's own objective nothing crossed 3x in 40 batches either (best 2.3x,
reading->production): whether real nights form pathways that help, and which, is for
the first real nights to show. A 12-second phase finished in 10 seconds.

`/connections` in `talk.py` lists what it formed, since when, how much each moves its
target, the most promising candidates and the history; `/mind` draws formed pathways as
dashed curves, thicker the more each contributes.
