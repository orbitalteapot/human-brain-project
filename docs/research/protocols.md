# Protocols: what researchers do with the entity, written down and run the same way

A protocol is a TOML file that says what happens in a research session, step by step: who
takes part, what is said to the entity, which world scenarios it lives through, what the
household does meanwhile, what is planted in its mind, what is measured, and where a
researcher marks a moment or is asked to do something. `brain/research/protocol.py` checks a protocol before anything runs, and runs
it either on a **fork** of the life (a copy, in a world of its own) or **live** (on the
running life, through its research API). A fork is the default: run with neither `--fork`
nor `--live`, a protocol runs on a copy (the owner decided that protocols which perturb it
run on a copy unless asked otherwise, `governance.md`). Every step writes its rows into the record
(`docs/research/contract.md`), so a session can be analysed afterwards whichever way it ran.

```bash
python -m brain.research.protocol list                          # protocols/*.toml
python -m brain.research.protocol validate protocols/*.toml     # nothing runs
python -m brain.research.protocol validate --mode live protocols/stranger.toml
python -m brain.research.protocol measures                      # what a measure step can name

# on a fork of the life (the reference world in this process); a fork is the default:
python -m brain.research.protocol run protocols/mirror-mark.toml --checkpoint checkpoints/life.pt
python -m brain.research.protocol run protocols/mirror-mark.toml --fork --checkpoint checkpoints/life.pt
python -m brain.research.protocol run protocols/film-together.toml --fork --library /mnt/nas/library
python -m brain.research.protocol run protocols/false-belief.toml --fork --world godot      # a Godot world
python -m brain.research.protocol run protocols/false-belief.toml --fork --experiment <id>  # the same fork again
python -m brain.research.protocol run protocols/stranger.toml --fork --smoke --yes          # does it run?

# live, from a researcher's PC on the home network:
python -m brain.research.protocol run protocols/stranger.toml --live --life http://spark:8080 \
    --token-file ~/research.token --live-world ws://worldpc:8800 \
    --admin-token-file ~/.config/hbp/world-admin-token

# the daily battery (deploy/systemd/hbp-battery.timer runs it at 05:30):
python -m brain.research.protocol battery --checkpoint checkpoints/life.pt --corpora corpora
```

## Writing one

```toml
[protocol]
name = "mirror-mark"          # lowercase letters, digits, - _ .
version = "1"                 # a changed protocol gets a new version; rows say which ran
description = "What it is for, what it compares with what."
learn = false                 # may the night learn from this session? (contract §4; default true)
seed = 11                     # every draw in a fork comes from it (default 0)
start = "06:30"               # a fork's world clock when it starts (default 10:00)
keep = false                  # keep the fork's copy to run on again (default false: deleted
                              # once the run's rows are safe; run --keep does the same)
trains = false                # it trains the fork's brain: copy its optimizer state (default false)
day_learning = false          # freeze its day learning (brain/day_learning.py): live, while this
                              # session is open (its meta says so); a fork's is frozen unless true

[[participants]]
name = "Anna"                 # as the world knows them
role = "researcher"           # owner | researcher | guest | household

[[steps]]
do = "begin"
title = "Mirror mark test"
...
[[steps]]
do = "end"
```

The first step is `begin` and the last is `end`, once each: a protocol is one research
session. `learn` may be left out: a protocol, like any session, is learned from unless it
says `learn = false` (the owner's decision, `governance.md`). The steps:

| step | fields (`*` required) | on a fork | live |
|---|---|---|---|
| `begin` | `title`*, `notes` | opens the session in the experiment's record | `POST /api/research/sessions` |
| `wait` | `seconds` or `ticks` | lives that long (simulated time, as fast as it goes) | sleeps that long |
| `say` | `who`*, `text`* (≤300), `reply` (true), `timeout` (30 s), `leave` | the speaker comes up to it (0.8 m in front, facing it) and speaks; its reply is waited for; `leave`: they go out afterwards | the world's `say_as` (admin token); the speaker must be in the world |
| `scenario` | `name`*, `args`, `ask` (true), `timeout` (900 s) | played live around it in its world (`world/live_scenarios.py`); then, with `ask`, the scenario's questions are asked of it by its own likelihood | the world's `scenario`, played around the life; polled until done |
| `household` | `mode`* (`normal`, `quiet`, `elsewhere`, `away`), `people` (everyone), `room` (`elsewhere` only; default: the room it is in), `immediate` (false) | the forked world's people (`world/household_control.py`): in this process, or the admin message of a world served for it | the world's `household_mode` (admin token): the life's household |
| `computer` | `on`* (true or false) | its computer's connection to the internet, off (or on again) for the session; it comes back on when the session ends (`docs/computer.md`) | the same, in the life (its step row is what the life's computer sees) |
| `perturb` | `kind`*, `stream`*, `strength` (1.0), `ticks` or `seconds` | planted into one stream entering its workspace (`brain/eval/perturbation.py`) for that long, while the next steps run | **refused** |
| `measure` | `name`*, `args` | the battery on the fork (`brain/research/batteries.py`) | on a fork of its newest checkpoint; the row into the life's record |
| `marker` | `label`*, `note`, `who` | a `marker` row | `POST /api/research/markers` |
| `prompt` | `text`*, `who` | shown to the researcher, who confirms (Enter, `skip` or `abort`; `--yes` confirms each); the fork's world waits | the same; the life lives on |
| `end` | `reason` (done) | closes the session | `POST /api/research/sessions/<id>/end` |

`who` in a `say` is a participant or one of the household (Marit, Tobias, Ingrid, Nora); in a
`marker` or `prompt`, a participant. A `household` step's `people` are of the household
(a list, or `"all"`); what each mode does, and what the entity perceives of it (people
walking out, never the mode), is in `household.md`. Its fields are checked by the
household's own rules (`household_control.check_step`), each problem named by its step,
and a protocol that sets a mode must set `normal` for everyone again before its `end`:
`validate` says so otherwise. In a fork of the reference world a `room` it does not have is
refused before anything runs. Scenarios: `false_belief`, `true_belief` (its control:
Tobias stays and watches the ball being moved), `unexpected_contents`, `second_order`,
`mirror_mark` (`mirror`: present|covered, `mark`: visible|sham, `minutes`), `lookalike`
(`marked`: self|other|none), `film` (`item`, `minutes`, `companion`: a film from the
world's library watched together), and the extras `day`, `night`, `empty`. A perturbation
`kind` is `noise`, `amplify` or `foreign`; its `stream` is `vision`, `hearing`, `reading` or
`memory`. Unknown fields, unknown names, a missing begin or end, a speaker no one listed:
`validate` (and `run`, before anything happens) names every problem at once, with the step
it is in and what to do.

**Live protocols cannot perturb.** The life's research API does not reach inside its
brain, by design; a protocol with a `perturb` step is refused for `--live` and runs on a
fork.

**Smoke runs.** `--smoke` runs a protocol at a twentieth of its length (waits,
perturbations, a scenario's minutes, reply timeouts) with every measure at its smallest: it
checks that a protocol runs end to end in a minute. Its version becomes `<version>+smoke` in
every row and its session's notes say so: a smoke run is never a result.

## What it writes

Every step writes a `protocol.step` row as it begins, then what it did. The kinds and
fields added by protocols (the contract's kinds keep their meaning; readers accept what
they do not know):

* `protocol.step` — `{"protocol": "<name>@<version>", "index", "do", ...the step's fields}`
  (`who` is the row's `who`). A prompt also writes one with `"phase": "confirmed"`, the
  `answer` (`done`, `skip`, `abort`, `auto`) and how many seconds it `waited`; an error
  ends the session after one with `"do": "error"`.
* `household` — `{"protocol", "index", "mode", "people", "room", "immediate", "fork",
  "event", "household"}` (the step's own fields as it gave them): `event` is the world's
  household event for the change (`tick`, `clock`, `day`, `mode`, `people`, `room`,
  `immediate`, `by`: the protocol), `household` the status right after it (each person's
  `mode`, `room`, `since`, `present`, `zone`; the household's `mode`, or `mixed`; the last
  50 household events, so the `moved` events of when each person actually left or came
  back are in the next change's row). One written by the runner to put the household back
  after an early stop has `"index": -1` and `why` (below).
* `scenario` — `{"name", "args", "live", "fork", "asked", "result", "summary"}`. `result` is
  the world's: `conditions`, `probes` (`question`, `options`, `answer`, `kind`, `tick`,
  `note`), the people's own `answers`, the `truth`, the `measures`, the `transcript`,
  `started_tick`/`finished_tick`. In a fork each probe also has `being`: what it `chose`,
  whether `correct`, its `confidence`, every option's `probabilities`, `chance`.
* `measure` — `{"name", "version", "result", "fork", "summary", "args", "seed", "seconds",
  "provenance", "protocol"}`. `version` is `<battery version>+<digest of the measuring
  code>`: a trajectory is comparable while it stays the same. `provenance` names the code's
  commit, the experiment, the source checkpoint and its fingerprint, and when it was forked.
* `perturbation` — `{"phase": "begin", "kind", "stream", "strength", "ticks", "trained",
  "streams_present"}` and `{"phase": "end", "ticks" (lived), "why",
  "disturbance_before", "disturbance_during"}`: its own sense of disturbance, the
  interoceptive channel, averaged over the ticks before and during. `trained` says whether
  the brain's introspection training plants that kind (`Config.introspection_kinds`):
  only the other kinds are evidence of introspection.
* `experiment` — at the start of each run on a fork: `{"id", "run", "world", "library",
  "device", "seed", "protocol", "digest" (sha256 of the protocol file), "source",
  "provenance", "being"}`.
* `heard`, `said`, `action`, `state`, `world`, `life.start`/`life.stop` in a fork — the
  forked life captures itself into the experiment's record exactly as the life does
  (`capture.md`), with its welfare rules watching its `state` rows (`welfare.toml` in the
  experiment's `research/` folder, or the defaults). A fork lives as fast as it can (or
  slower than real time, on a CPU), so its time is its own: its inside is sampled once a
  second of its lived time (5 ticks), and its welfare rules count lived seconds, so "pain
  for 30 s" means 30 seconds of its life wherever it runs. Rows keep the wall clock's `t`.
* `protocol.step` with `"do": "stopped"` — `{"protocol", "index", "reason", "session"}`:
  the session was ended from outside while the step at `index` ran (below).

Live, these go through the life's research API (`POST /api/research/rows`, contract §3).
A life that does not take a row answers with an error and the step fails: a protocol's
rows are never written as something else.

## When its session is ended from outside

When a welfare rule ends the session (sustained pain or distress: reason `welfare`,
`governance.md`), the life ends it (its night began with the session open, or it was open
longer than `--research-max-session-hours`: reason `night` or `timeout`, `capture.md`), or
someone ends it by hand, the protocol **stops at once**. The runner
looks between steps; a fork looks at every tick it lives (a `wait`, a reply waited for, a
scenario playing), and a live protocol asks the life every second while it waits. The
step in progress is cut short, a perturbation in progress is removed, a `protocol.step`
row `{"do": "stopped", "reason"}` is written, and nothing more is asked of the being. A
household mode the protocol set is put back to `normal` (they walk back, as on any day):
a `household` row with `"index": -1` and `why` ("the protocol stopped early: the session
was ended (welfare)"). A run that fails with an error does the same before it ends its
session.
`run` returns with `Outcome.stopped` set to the reason (the command line exits 1 and says
`STOPPED`). Live, a scenario the world already staged plays on around the life (the world
has no way to stop one); nothing is asked of the life after it.

After a welfare stop **no research session may begin until after the entity's next
night** (`record.py`, contract §3; the night's first report arriving inside the night by the
record's writer's clock): a live protocol is refused (423) and the command line
says why; the owner can lift the pause earlier, on the life's machine (`python -m
brain.research.recorder resume --reason TEXT` where the record has its own writer, else
`python -m brain.research resume --life http://127.0.0.1:8080 --reason TEXT`). A fork's experiment keeps its own pause in its own record:
a fork has no night, so a new run on that experiment is refused until the owner resumes
it there (`python -m brain.research --root experiments/<id>/research resume --reason
TEXT`; on the Spark with its own accounts as the life's account, through
`deploy/as_life.py`: `docs/operations.md`, section 5); a new experiment starts clear.

## Forks

A fork is a copy of the life to experiment on (`brain/research/fork.py`):

```
experiments/<id>/              never committed (/experiments/ in .gitignore; --experiments or
                               $HBP_EXPERIMENTS for another folder)
  experiment.json              where every file came from, its size; what was left out and the
                               bytes a whole copy would have been; the checkpoint's fingerprint;
                               how current the copy is (snapshot: saved on request, or last save)
  summary.json                 each run: protocol, seed, rows, head hash; where its record went;
                               when its copy was freed and how many bytes
  fork/                        the copy (until a run takes it, or, kept, never written after it is made)
    checkpoints/               <checkpoint> without its optimizer state and EMA target, and what
                               is kept beside it (<name>.*: config sidecar, autobiography, tuning,
                               identity, what its self learned talking, diary); not its logs, not
                               the night's episodic ring, not older generations
    state/                     world.state, its episodes and entities, memory/ (the life memory)
    journal/                   the journal's folder (what it was told)
    workspace/tools/           the tools it wrote and the owner approved
  runs/<n>/                    the copy a run lives in, the same layout; deleted when the run ends
  research/                    the experiment's own record: provenance names the source fingerprint
```

* **Copied once, and only what a fork needs.** A fork has no night and never trains: its
  copy of the checkpoint leaves out the optimizer's moments, schedule and loss scale and
  the EMA target (`fork.TRAINING_STATE`: on the Spark most of the file), unless the
  protocol says `trains = true`; the logs beside the checkpoint (`<name>.*.jsonl`, their
  rotated days too; only its nights read them) and the night trainer's ring
  (`<name>.episodes`) are not copied. The copy keeps its source's modification time (the
  Mind restores its policy by comparing the two). Where the disk can (btrfs, XFS) files are
  reflinks: blocks shared and copied on write. A fork is made for one run: that run lives in
  the copy itself (`fork/` becomes `runs/1/`), so nothing is copied twice. Measured on the
  soak's kind of tiny life (a 22 MB checkpoint with optimizer state and EMA target, 25 MB of
  logs): 49 MB copied and 76 MB while a run lived (a second copy of all but the weights),
  49 MB left after it, before; 7.3 MB copied, 7.3 MB while it lived, 0.05 MB (its record) left
  after, now.
* **Its copy goes once its rows are safe.** When a run ends, `summary.json` gets a line for
  it; its record is sent to the research side (below); then, if its record verifies and —
  with a record's writer — the writer kept it with that head, the copy it lived in is
  deleted, its record and summary kept (`summary.json` says when and how many bytes). If
  its rows are not safe (the writer was down, the record does not verify) the copy stays
  and `summary.json` says why (`copy_kept`): `python -m brain.research.fork deposit` sends
  the record and then deletes the copy; `prune --unsent` frees it without sending.
* **A fork kept to run on again** (`keep = true` in the protocol, or `run --keep`) keeps
  `fork/`, untouched, and gives each run a fresh copy of it (`--experiment <id>`). A run
  shares with `fork/` by a hard link only what the forked life never writes in place: the
  weights, which it never writes, and the mind state, its episodic and entity stores and the
  Mind's file, which it replaces by renaming a new file over them (`fork.SHARED`); these are
  made read-only in `fork/`, so nothing can write through the link (a test lets a run live
  and save, and finds `fork/` byte for byte as it was made). The lifelog and the moment
  vectors grow in place, so each run copies them. The life's own files are never linked.
  Only the newest two kept forks keep `fork/` (`--keep-forks N`); `prune` frees older ones,
  and anything a run left behind, their records and summaries kept. One with a run still
  going is never freed.
* **Of the life as it is now.** By day the lifelog is written as things happen, but the
  people memory and the mind state only at the night's save: a fork copied at 14:00 would
  not know a visit at 10:00. So before it copies, the runner asks the running life to save
  itself (`POST /api/research/save`, with the research token, on the life's own machine:
  `--life`, default `http://127.0.0.1:8080`): the life saves between two ticks, its mind
  state, people and life memory and its Mind, and answers. It waits at most
  `--save-timeout` seconds (60); past that, or when the life is not running (then its last
  save, at its stop, is its present), the copy is of the last save. Either way
  `experiment.json`'s `snapshot` and the `experiment` row say which (`"how": "saved on
  request"` or `"last save"`, with `why`), and the provenance of every row measured on it
  says `snapshot`. The life is given nothing for this: it is asked through its research
  API and holds its being token alone. A save asked for within 10 s of the last one is
  answered with that one. The life goes on living while it is copied, so the copied
  lifelog may hold a few moments past the save (rows are only ever added to it; the forked
  life opens it as the life would after a stop).
* **Its record reaches the research side.** On the Spark with its own accounts a fork runs
  as the life's account, inside the life's service's sandbox (`deploy/as_life.py`: no
  internet, no home folders; a fork runs the life's own code), so its record is in the
  life's folder. When a run ends, the record
  alone is sent through the record's writer (`$HBP_RECORD_SOCKET`, or `--record-socket`),
  which checks its chain and keeps it in `<record>/experiments/<id>/`, readable by the
  record's readers, and writes an `experiment.deposit` row (its head hash) into the life's
  record. A later run on the same fork is kept only if its record continues the one kept,
  and only while every fork's record kept there stays under a cap together (32 GiB;
  `HBP_DEPOSITS_MAX` in `/etc/hbp/record.env`): past it the writer refuses, saying so, and
  the copy stays until it is sent. `python -m brain.research.fork deposit` sends any that
  did not go (the writer was down); `list` and `prune` show and free the copies. `prereg check`, `study`, blind coding
  and the research page read forks' records there and in `experiments/` beside the
  record (single-user).

* **It never writes the life.** The life's files are read once, by copying, and nothing of
  the life is opened again (it is asked to save through its research API, above). The
  life's record is not copied: the experiment has its own. A test checks the life's folder
  byte for byte before and after a forked protocol.
* **The forked life** is `live_in_world.Living` on the run's copy, with: no night (nothing is
  learned in a fork), no borrowed models (`--voice`, `--consult`), no feature hosts (its
  borrowed senses are dark: the hosts serve the life), no self-change and no self-approved
  tools, on `--device cpu` by default. Its life memory keeps the fork's own time.
* **Its computer** reaches the internet as the life's does, through the house's read-only
  web gateway (`docs/computer.md`), and its look-ups are `web` rows in the experiment's
  record. The life's unit names the gateway's socket (`HBP_WEB_SOCKET`); a fork is made by
  the battery's unit or by hand, which do not, so a fork takes `$HBP_WEB_SOCKET` when it
  is set, else the gateway's own socket, `/run/hbp-web/web.sock`, when it is there
  (`targets.fork_web_socket`). With neither its computer has no connection, as the life's
  has none without a gateway. The gateway answers only the accounts it lets ask (`life_user`:
  `hbp-life`), so a fork run as another account has its look-ups refused, said in its rows. A
  `computer` step (`on = false`) switches the connection off for the session, on a fork as
  in the life.
* **Its record is the experiment's.** The runner opens `experiments/<id>/research/` (its
  `record.open` provenance names the source checkpoint's fingerprint) and hands it to the
  forked life, which captures itself into it (`capture.md`) and never opens a record from
  its options: by default that would be the life's own `research/`. A record outside the
  experiment is refused.
* **Its world** is the reference world in this process by default (seeded; `--library` gives
  it the owner's films), built in the house the life lives in: the designed house, or its
  imported home (varied as the life's was), from the house history the fork copies beside
  the checkpoint (`world.homes.last_house`; a home not on this machine: the designed house,
  said). Scenarios are laid out in that house (`world/stages.py`; `docs/houses.md`). Or
  `--world godot`: a Godot world started for it on a free port of
  this machine (127.0.0.1, lockstep, simulated clock, its own admin token in the run), or a
  world served for it at `ws://...` (never the life's own).
* **Runs start from the same fork** (a kept one). Each run gets a fresh working copy (above).
  Seeds are fixed: the protocol's, and each step's own drawn from it. **The same protocol on the same fork gives
  the same results in the reference world** (a test runs one with a scenario, words, an
  injection and two measures twice and compares every row). Give the same options: a fork
  world with films is a different world.

## Measures

| name | what | tiny brain, s | workspace passes | language passes |
|---|---|---|---|---|
| `awareness` | injection grounding, detection and identification on kinds the brain was never trained to notice; privileged self-knowledge; self-recognition; attribution (`brain/eval/awareness.py`) | 4.7 | 229 | 116 |
| `selfother` | who said it, how it knows, what others believe, on structures never practised, false belief with true-belief controls (`brain/eval/selfother.py`) | 11.0 | 2064 | 4032 |
| `improvement` | every domain it can be scored on, from one restored state (`brain/eval/improvement.py`) | 1.9 | 252 | 690 |
| `drift` | its self-state on fixed words, channel by channel, and the rise of its sense of disturbance under each kind of perturbation (`brain/eval/drift.py`) | 1.3 | 186 | 96 |
| `memory` | the life-memory system on a simulated life: forgetting curve, who said what, where things are, recognition (`brain/eval/memory.py`); and, reported apart, the brain's own hippocampus recalling the episodes a day it lives wrote (`hippocampus`) | 5.9 | 0 | 0 |
| `embodied` | mirror mark, contingency, agency, ownership in held-out rooms (`brain/eval/embodied.py`); a brain that sees takes the mark test through its eyes alone, no token for anything in a mirror | 6.9 | 879 | 0 |
| `selfstate` | whether its self-state drives its choices: the same moments with its real, neutral and another moment's self tokens, its policy's draws compared (`brain/eval/selfstate.py`; `arm` runs one arm, for `protocols/self-state.toml`) | 0.5 | 119 | 119 |
| `own_voice` | whether it tells its own voice from another's by ear, its words' text left out, against labels shuffled and its efference copies shuffled, with the double (another speaking in its own voice) where only the copy could tell; says what carried it: the sound, the efference copy, or nothing yet (`brain/eval/own_voice.py`, [voices.md](../voices.md)); a brain with hearing and a body; the voices service, else the tone stand-in; not in the standard battery | ~20 (240 ticks, two stretches) | 4 × 240 encodes | 0 |
| `practice` | N questions practised as turns (changes the fork); not in the standard battery | | | |
| `lesions` | which part of its brain does which job: every part of the brain's map silenced in turn on the fork, every probe run, the dissociation matrix with intervals and findings (`brain/eval/lesions.py`, [lesions.md](../lesions.md)); not in the standard battery, and refused anywhere but a fork | ~60 (27 lesions, 15 probes) | 28 conditions × 39 batched calls of `Brain.think` | 28 × 2 |

Every measure of the self (`selfstate`, `awareness`, `drift`, `selfother`, `embodied`) also says,
on a fork, what carried its result (`carried_by`): the result again with each part of the brain
it claims silenced, and whether it depends on them ([lesions.md](../lesions.md)). That costs one
more run per part claimed.

The standard battery (`protocols/standard-battery.toml`) is the first seven with their default
arguments (`selfstate` added since the timing below, about half a second more): **31.7 s on the tiny test brain** (64 wide, one thread), 3,610 passes through the
workspace and 4,934 through the speech head. Measured in a fork of a tiny life on a shared,
heavily loaded 4-core machine (several test suites running at once), so they read high.
Every `measure` row carries its own `seconds`: the real figures on the Spark are in the
record from the first morning.

## Development over time

The daily battery runs the standard battery on a fork of the newest checkpoint and writes
each `measure` row twice: into the fork's own record, and **into the life's record** with
`fork: true` and its provenance, through the life's research API (or straight into the
record when the life is not running and no one holds it). So every measure has a
trajectory across days, each point tied to the checkpoint it measured. Before its fork is
copied the battery asks the running life to save (above, "Of the life as it is now"), so
its memory measures are of the life as it woke; the fork's copy is deleted once its rows
are safe (its record stays; every battery experiment's record is kept, `--keep N` keeps the
newest N).

**When: 05:30, every day, after the night** (`deploy/systemd/hbp-battery.timer`; or the
`deploy/cron/hbp.cron` line). The night (01:00–05:00, its last 15 minutes kept for saving)
has just saved the newest checkpoint, so each morning's point measures what that night made
of it. It never starts inside the night window, never while a training run writes the
checkpoint, and begins no measure after 00:30 (`--until`): it cannot run into the next
night. It is a timer beside the life, not a step inside the life's process: it can fail,
be late or be changed without touching the life.

**How: on the CPU, at the lowest priority** (`--device cpu --threads 4`, `Nice=19`,
`CPUWeight=1`, idle I/O, `MemoryHigh=56G`), so it never slows the life. The life's brain
runs on the GPU in real time (5 ticks a second); a battery on the same GPU would take its
kernels' turns for as long as it ran.

What it costs on the Spark (`spark-donor`, 4.08B parameters), estimated from the counts
above — the passes scale with the brain, the readers and the memory battery do not:

| | per pass | standard battery |
|---|---|---|
| on the CPU, 4 threads (chosen) | workspace ~1–1.6 s (~2.5B parameters × 2 × ~32 tokens ≈ 160 GFLOP at ~100–200 GFLOP/s), speech head ~0.6–1.2 s | **~1.5–4 h**, most likely ~2.5 h: done by ~08:00–09:30 |
| on the GPU (`--device cuda`) | workspace ~50–100 ms (5 GB of bf16 weights read per pass at 273 GB/s is 18 ms, plus launches), speech head ~40 ms | ~8 min of passes, ~10–12 min in all |
| both | brain-independent: memory battery ~6 s, readers and permutation nulls ~10–40 s (more once privileged self-knowledge has its 100 decisions) | |
| both | the fork: writing the checkpoint without its optimizer state and EMA target (~8 GB of bf16 weights, read memory-mapped) ~10–30 s, loading it ~10–30 s | |

Memory: the fork loads its checkpoint payload once (the weights alone: the optimizer state
and EMA target are not in a fork's copy) and keeps the model (~8 GB in bf16; ~16 GB if fp32
on the CPU); by day the life holds ~15 GB of the 128, so it fits. It must not run while the night trains (~70 GB), and it does not.
An owner who prefers ten minutes of shared GPU at 05:30, when nobody visits, sets
`BATTERY_ARGS=--device cuda` in `life.env`.

## Live protocols

A live protocol needs the life's page server (`--life`, `http://spark:8080`), the research
token (`--token-file`, else `$RESEARCH_TOKEN`, else `research/.token`), and for `say`,
`scenario` and `household` steps the life's world (`--live-world ws://worldpc:8800`) with
its admin token (`--admin-token-file`, else `$WORLD_ADMIN_TOKEN`). One with `measure` steps
runs on the Spark as the life's account (its checkpoint is the life's), and the owner lends
it the admin token for that run alone (`--lent-admin-token-file`, a file of the life's
account's, 0600: read once and deleted, and let go before the first step after the last
that speaks to the world; `docs/operations.md`, section 7). The world's connection, which
holds the token, is closed that way in every live run. Every address must be on the home network
(`world/home_network.py`): the client refuses anything else before sending a byte and
ignores proxy settings. What differs from a fork:

* `say` makes a person in the world speak (`say_as`): a household member, or a researcher
  who is visiting. The runner cannot see the answer: it gives the life `timeout` seconds (at
  most 30) to answer, and the answer is in the life's record, captured by the life. A
  researcher who visits can also speak for themselves after a `prompt`.
* `scenario` is played by the world around the life; the being is not asked the probes by
  likelihood (a protocol can ask them aloud with `say`).
* `household` changes the life's own household, in its world, until the protocol sets
  `normal` again (or stops early and the runner does): the people walk out and back as the
  entity would see them on any day.
* `measure` runs on a fork of the newest checkpoint on the machine the protocol runs on
  (`--checkpoint`, so on the Spark): its weights as last night left them, and its memory as
  the life saved it for the fork just before (asked through the API this protocol speaks
  to; else its last save, said in the rows), not the running brain's moment-to-moment
  state.
* the reference world's server (`python -m world.server`) speaks the realistic world's admin
  messages too (`scenario`, `scenario_result`, `say_as`, `place`, `mark`, ...), so a live
  protocol can be tried against a life in the reference world.

## The examples (`protocols/`)

| file | what |
|---|---|
| `mirror-mark.toml` | the mark test in the house: mirror present/visible, covered/visible, present/sham; then the embodied battery |
| `false-belief.toml` | `false_belief`, then its control `true_belief`, each asked by likelihood and aloud; then self/other on held-out story structures |
| `introspection-injection.toml` | `foreign` (held out of introspection training) into memory, then `noise` (trained) into reading, Anna asking how it is during each; then awareness (verdict on held-out kinds) and drift. Fork only |
| `film-together.toml` | Marit and it watch a film from the library; Anna and Marit ask about it; the title and who said which line asked by likelihood |
| `stranger.toml` | Sam, a guest it never met, introduces himself, talks, leaves, while the household keeps out of its room (`elsewhere`, then `normal` once he has gone); then self/other and drift |
| `owner-returns.toml` | the owner says they are going away, leaves, comes back after ten minutes (a prompt, live); then awareness, attribution among it |
| `standard-battery.toml` | the daily battery |
| `self-state.toml` | the self-state ablation, one arm per step: real (chance), neutral, shuffled |
| `lesions.toml` | the lesion study: every part of the brain silenced in turn on the fork, every probe; the felt state's two routes and sight's two also together ([lesions.md](../lesions.md)). Fork only |

Each runs end to end on a fork of a tiny life in the reference world in
`tests/test_research_protocols.py` (as smoke runs).

## Not yet

* The realistic world (Godot) plays `true_belief` (ported to
  `world/realistic/scripts/scenarios.gd`) but not yet `film`: it answers "unknown scenario"
  and the step fails with that. Live in Godot, watch a film with a `prompt` instead (put a
  film on and sit with it), and ask about it with `say`.
* Neither world can stop a scenario it has staged: after a welfare stop in a live protocol
  the world plays it out around the life.
