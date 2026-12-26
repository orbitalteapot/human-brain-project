# The soak: a life left on, compressed

Before the owner leaves the real life running for a week, `scripts/soak.py` leaves a small
one running for as many simulated days as fit in a couple of hours, with everything on, and
measures what grows. This page is what it found: the setup, the per-day table, each finding
with its status (fixed here, or for whoever owns the file, with a reproduction), and what the
numbers mean for the Spark.

```bash
nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python scripts/soak.py --out SOAKDIR --hours 2 --day-minutes 8 --night-minutes 3 --withdraw-day 3
python scripts/soak.py --out SOAKDIR2 --hours 0.75 ... --recorder    # the record through its writer process
python scripts/soak.py --out SOAKDIR --table                         # the table again, from days.jsonl
BRAIN_SLOW_TESTS=1 python -m pytest tests/test_soak.py              # one simulated day, both ways
```

## Setup

One process, one torch thread, `nice -n 19`. A tiny brain (`tests/test_embodiment.py` `tiny()`:
text and a body, 64 wide, ~1M parameters) is born, grows up for one accelerated day in the fast
reference house (`run_life.grow_now`, 24 stretches and a 30-second night, its research record
already open), then lives (`live_in_world.Living`) in the in-process reference world with the
whole household on a **simulated clock**: the waking day, 05:00 to 01:00, passes in 8 real
minutes (150 simulated seconds a second) and the night, 01:00 to 05:00, in 3 (`--night-minutes`:
the night's phases compressed; 80 simulated seconds a second). The ticks are not paced: it lives
as fast as the brain runs (the real life is paced at 5 a second); while it sleeps the body is
paced at 5 a second, as the real life's is, so the night's thread has the processor. The clock
stops while the soak does what the real life leaves to other processes, so a simulated day
keeps its shape however long they take.

Each simulated day, by its clock:

| when | what | how |
|---|---|---|
| 07:00 | the daily battery | `python -m brain.research.protocol battery`'s function: a fork of the newest checkpoint, the six standard measures, each delivered into the live record through the life's research API |
| 08:00 | the anchor | `anchor.push` to a folder standing in for the other machine, then `anchor.check` |
| 09:00 (day 1) | its owner names it | the owner visits, says "your name is Nova", leaves |
| 10:00–11:00 | a research session | through the research API (token, loopback): two registered researchers as participants, markers at its start, middle and end, a note, the state and the alerts polled as the research page does; they visit it in the world and talk to it every 40 ticks; every other day it asks not to be learned from |
| 12:00 (day 3) | a withdrawal | the life stopped; `python -m brain.research.participants withdraw Quinlan`; every store scanned for their name and for what only they said; the life started again; their begin refused from then on |
| 14:00 | a protocol on a fork | the examples in `protocols/` in turn (smoke length), each its own experiment |
| 01:00–05:00 | the night | diary, relive, consolidate, practice, connect, tune, improve — and, inside the improve phase's budget, self-change through the gate (`auto`, contained) on a clone of the repository: night 1, 3, … a change that passes (a test of its own under `tests/self/`) and is committed, and one to `brain/research/record.py`, refused; night 2, 4, … the last applied change undone and one whose test fails |

Measured on waking (`<out>/days.jsonl`; the table below is `<out>/table.md`): the process's
RSS and peak, open descriptors by kind, threads by name; the writer process's too with
`--recorder`; bytes per store (the record, the lifelog, the rest of the life memory, the
checkpoint folder by kind of file, the workspace, the journal, the experiments, the gate's
repository); ticks per second awake; every night phase's minutes against its budget and when
the night ended; `verify` of the chain and its time; the anchor's push and check; welfare rows
and the pause; the session and whether it was refused; tracebacks, "failed" and errors in the
log; rows and bytes per kind of row; the lengths of what the life keeps appending to; every
container reachable from the life that grew, by its path (`census`); and object counts by
type.

**What it does not cover.** The brain is tiny (a tick costs it ~17-30 ms on one core; the Spark's
costs what a 4B model costs), so it measures what grows per tick, per turn and per day, not how
fast the Spark keeps up; GPU memory is not exercised. The world is the reference world in
process, not Godot on the world PC over the network. Without a borrowed voice the improve
phase never writes code itself: the gate is driven by the soak's own proposals. The record's
clock is real time, so in two hours its day files never roll over at UTC midnight (the tests
cover that). Ticks are not paced while it is awake, so a simulated day has 13,000-31,000
ticks, not the 360,000 of a real one: per-tick rates are what the projections scale.

## The runs

Three runs, one after another on a shared machine (4 cores, other work on it: the tick rates
are a floor):

* **Run A** (2.6 simulated days, stopped): the first, before fixes 3 to 7. It found the
  battery growing (40 s, 170 s, then 129 s for its awareness measure alone on the third
  morning) and was stopped to fix it.
* **Run C** (the main one, 10 simulated days in 2 h 7 min): fixes 1 to 5 in, 6 and 7 not yet
  (they were found during it), and the soak's own first version: the session it admitted for
  the withdrawn researcher was left open from day 4 (finding K: every row after carries its
  id, ~35 B), and the life stopped for the withdrawal stayed in memory through FastAPI's
  caches (+320 MB on day 3). Test files ran beside it on days 1 to 3 (their tick rates are
  lower).
* **Run R** (the record written by its writer process, `--recorder`): everything in.

### Run C, per simulated day

RSS is the process's resident memory on waking; "night ended" is the night's own clock (the
window closes at 05:00, its phases must end by 04:45); every phase ended inside its budget
every night (minutes against budget in `days.jsonl`). The anchor's push and check were 0
(intact) every morning, the chain verified every day, and the log had no traceback, no
"failed" and no error line on any day.

| day | wall min | RSS MB | fds | threads | ticks/s awake | ticks awake | record MB | lifelog MB | ck folder MB | experiments MB (n) | verify s (rows) | battery s | protocol | night ended | phases over budget | welfare rows | session | gate | log: tracebacks/failed/errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10.9 | 1659.2 | 17 | 3 | 31.0 | 13161 | 16.9 | 3.8 | 65 | 23 (2) | 0.81 (35869) | 30.7 | mirror-mark | 04:31 | none | 2 | done | applied/refused | 0/0/0 |
| 2 | 23.7 | 1677.6 | 17 | 3 | 30.7 | 15052 | 33.8 | 6.2 | 100 | 86 (4) | 1.89 (72347) | 89.2 | false-belief (stopped: welfare) | 04:27 | none | 1 | ended by welfare, no learning | undone/failed | 0/0/0 |
| 3 | 37.0 | 1996.6 | 17 | 2 | 50.7 | 24929 | 56.0 | 6.5 | 117 | 178 (6) | 2.87 (123870) | 110.1 | stranger | 04:29 | none | 0 | done; withdrawal | applied/refused | 0/0/0 |
| 4 | 49.1 | 2072.2 | 17 | 3 | 54.6 | 26808 | 80.2 | 7.1 | 124 | 274 (7) | 3.99 (179666) | 78.7 | owner-returns | 03:10 | none | 1 | done, no learning | undone/failed | 0/0/0 |
| 5 | 61.9 | 2107.0 | 17 | 3 | 55.3 | 28915 | 106.4 | 7.2 | 127 | 377 (8) | 5.02 (238942) | 88.4 | introspection-injection | 02:59 | none | 0 | done | applied/refused | 0/0/0 |
| 6 | 74.4 | 2329.8 | 18 | 12 | 58.7 | 30971 | 136.1 | 7.3 | 128 | 483 (9) | 8.78 (302500) | 97.5 | film-together | 03:09 | none | 0 | done, no learning | undone/failed | 0/0/0 |
| 7 | 87.9 | 2456.0 | 17 | 7 | 57.7 | 30173 | 166.8 | 7.4 | 131 | 591 (10) | 7.35 (364834) | 89.6 | mirror-mark | 04:30 | none | 0 | done | applied/refused | 0/0/0 |
| 8 | 101.1 | 2536.1 | 17 | 7 | 54.1 | 26574 | 196.5 | 8.2 | 137 | 706 (11) | 7.94 (421429) | 93.9 | false-belief (stopped: welfare) | 04:28 | none | 0 | done, no learning | undone/failed | 0/0/0 |
| 9 | 112.9 | 2554.7 | 17 | 7 | 60.4 | 29668 | 229.8 | 8.3 | 139 | 829 (12) | 10.91 (482743) | 86.7 | stranger | 03:01 | none | 0 | done | applied/refused | 0/0/0 |
| 10 | 127.4 | 2440.9 | 17 | 7 | 42.5 | 22345 | 257.7 | 9.2 | 145 | 957 (13) | 13.43 (531061) | 101.3 | owner-returns | 04:29 | none | 0 | done, no learning | undone/failed | 0/0/0 |

What the life keeps adding to (finding B), counted on waking. On day 3 the life was stopped and
started again for the withdrawal: `replies`, kept only in memory, began again from nothing; the
others are loaded from disk and carry on. The world's log is bounded at 200,000 (reached on day
9) and the autobiography at 20,000; the rest has no bound.

| day | replies | decisions | transcript | episodic | moment index | lifelog rows | autobiography | world log | objects | checkpoint MB | ck logs MB | episodes MB | mind state MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2929 | 4498 | 5857 | 1274 | 8190 | 9215 | 2344 | 11659 | 528662 | 19.7 | 9.1 | 0.9 | 0.5 |
| 2 | 5142 | 7680 | 10279 | 2323 | 13717 | 15000 | 4061 | 25598 | 563507 | 20.6 | 15.7 | 1.6 | 0.8 |
| 3 | 33 | 7982 | 10709 | 2549 | 12882 | 15891 | 4236 | 48911 | 791722 | 20.8 | 17.1 | 1.9 | 0.9 |
| 4 | 485 | 8637 | 11612 | 2928 | 13930 | 17222 | 4591 | 73562 | 809136 | 21.0 | 18.9 | 2.3 | 1.9 |
| 5 | 525 | 8704 | 11692 | 3005 | 14033 | 17579 | 4624 | 100184 | 820385 | 21.1 | 19.6 | 2.5 | 1.9 |
| 6 | 567 | 8747 | 11776 | 3080 | 14144 | 17897 | 4653 | 129412 | 873727 | 21.2 | 20.4 | 2.7 | 1.9 |
| 7 | 647 | 8865 | 11935 | 3212 | 14333 | 18212 | 4719 | 158074 | 887897 | 21.2 | 21.5 | 3.0 | 1.9 |
| 8 | 1380 | 9942 | 13400 | 3825 | 16101 | 20099 | 5287 | 183358 | 879410 | 21.5 | 24.4 | 3.5 | 2.1 |
| 9 | 1440 | 10037 | 13520 | 3938 | 16240 | 20335 | 5342 | 200000 | 895074 | 21.6 | 25.1 | 3.7 | 2.2 |
| 10 | 2267 | 11264 | 15172 | 4385 | 18309 | 22529 | 5985 | 200000 | 856709 | 21.9 | 28.0 | 4.1 | 2.4 |

### Run R: the record through its writer process, per simulated day

`--recorder`: `python -m brain.research.recorder` in its own process (the life's account may
write; welfare runs there), the life sending every row over its socket; the withdrawal on day
2 stopped both, forgot, and started both again. 4 simulated days in 49 minutes, every fix in;
the slow test files ran beside its first day. The chain (135,627 rows) and the four anchors
were intact at the end, and nothing was found in the log.

| day | wall min | RSS MB | fds | threads | ticks/s awake | ticks awake | record MB | lifelog MB | ck folder MB | experiments MB (n) | verify s (rows) | battery s | protocol | night ended | phases over budget | welfare rows | session | gate | log: tracebacks/failed/errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 11.2 | 1377.7 | 16 | 3 | 23.2 | 9741 | 13.5 | 3.2 | 62 | 22 (2) | 0.8 (28165) | 46.7 | mirror-mark | 04:29 | none | 1 | done | applied/refused | 0/0/0 |
| 2 | 23.0 | 1560.5 | 16 | 2 | 24.7 | 12138 | 28.2 | 6.1 | 93 | 85 (4) | 1.45 (60563) | 83.1 | false-belief (stopped: welfare) | 03:07 | none | 2 | done, no learning; withdrawal | undone/failed | 0/0/0 |
| 3 | 36.1 | 1453.7 | 16 | 3 | 29.8 | 15623 | 46.1 | 9.0 | 116 | 164 (6) | 2.27 (100619) | 89.4 | stranger | 04:30 | none | 2 | done | applied/refused | 0/0/0 |
| 4 | 49.2 | 1354.4 | 16 | 3 | 27.6 | 13509 | 61.8 | 11.7 | 129 | 263 (7) | 3.63 (135626) | 82.1 | owner-returns | 04:29 | none | 2 | done, no learning | undone/failed | 0/0/0 |

| day | RSS MB | RSS after `malloc_trim` MB | the writer: RSS MB (peak) | its fds | its threads |
|---|---|---|---|---|---|
| start | 1,070 | | | | |
| 1 | 1,378 | 1,049 | 21.1 (21.1) | 7 | 2 |
| 2 | 1,561 | 1,067 | 27.5 (74.8) | 7 | 2 |
| 3 | 1,454 | 1,121 | 27.7 (74.8) | 7 | 2 |
| 4 | 1,354 | 1,135 | 27.7 (74.8) | 7 | 2 |

What the life process holds in use grows ~30 MB a day (finding B's lists, the world's log
filling to its 200,000, the lifelog's open block); the rest of its RSS is the C heap the forks
left free. The writer process is flat at 28 MB, 7 descriptors and 2 threads (its peak was the
forget's restart). A tick cost the life 33-39 ms with the record through the socket, against
17-30 ms in run C; how much of that is the socket cannot be told apart here from how much the
household talked and what else ran on the machine.



## Findings

Status: **fixed** here (with a regression test in `tests/test_soak.py`), or **for others**: in
a file someone else is editing, or a design decision, with a reproduction. Sizes for the Spark
are worked out in the projections below.

### Fixed

**1. The episodic and entity stores saved their whole capacity** (`brain/memory/episodic.py`,
`brain/memory/entities.py`). `save` wrote `self.vectors[:count].cpu()`: on the CPU a slice is a
view and `.cpu()` returns it unchanged, and `torch.save` writes a view's whole storage. Ten
episodes of the tiny brain made a 96 MB `world.episodes` (250,000 x (64 + 128) halves) and the
night's trainer a second one (`life.pt.episodes`); the entity bank is always 33.5 MB (4,096 x
16 x 128 floats). The stores are on the CPU on every machine, the Spark included (nothing
gives them a device), so there each save was 5.4 GB (spark: 1,000,000 x (2560 + 128) x 2 B) or
4.4 GB (spark-donor) from the first day: at the start of every night, at every stop, and copied
twice into every fork. Now the slices are copied before saving: the file is as big as what it
holds (6.5 KB for ten). Test: `test_an_episodic_store_saves_only_what_it_holds`,
`test_an_entity_store_saves_only_what_it_holds`.

**2. A closed life kept its life memory open, and with it its whole brain** (`live_in_world.py`
`Living.close`). The life memory is kept open per folder for the whole process
(`recollection._OPEN`); its voice listener holds the session's model. Nothing closed it: every
`ForkLife` (each battery, each protocol on a fork) left its brain, its stores (the 96 MB ring and
33.5 MB bank above, for a tiny brain), its lifelog's lock and six files open. In the first trial
the process grew by ~300 MB and 6 descriptors per fork, two forks a day, the descriptors pointing
at deleted files (the battery removes its fork's folder). In a process that runs several forks
(a study, the protocol runner, the soak) on the Spark that is a 4B-parameter brain and two
5.4 GB rings per fork. It also kept the lifelog's writer lock, so a life stopped and forgotten
in-process (`participants withdraw`) was refused with `LifeIsRunning`. `Living.close` now closes
it. Since: 17 descriptors from the first morning to the last. Test:
`test_a_closed_life_lets_go_of_its_memory_and_its_brain`.

**3. Every moment vector added to the life memory stayed in memory** (`brain/memory/recollection.py`
`EpisodeVectors`). Reads were cached up to 4,096; `add` cached every vector, as float32, for the
life of the process: 8-9 thousand a simulated day here (one per conversational moment), 256 B
each at the tiny width, 10 KB each at the Spark's 2,560. Now reads and writes share one cache of
the newest 4,096. Test: `test_the_moment_vectors_kept_in_memory_are_bounded`.

**4. The awareness battery was quadratic in its decisions** (`brain/eval/awareness.py`
`privileged_self_knowledge`). Each fold's held-out set was rebuilt for every decision it looked
at, across 4 folds and 42 fits. The battery's awareness measure took 7 s on the first morning,
89 s on the second and 129 s on the third (5,558 and 9,498 decisions); at the 20,000 a mind
keeps, ~10 minutes. Now the set is built once per fold: 64 s at 9,498 (what is left is fitting
the readers, linear and bounded by the 20,000), the same results. Test:
`test_privileged_self_knowledge_builds_each_fold_once`.

**5. Every measure deep-copied the whole conversation for every item it asked**
(`brain/agency/practice.py` `SessionSnapshot`, `brain/eval/awareness.py` `_Snapshot`).
`copy.deepcopy(session.state)` copies the transcript, which grows all its life: on the third
morning 143 of the self/other measure's 172 s were deep copies (337 restores of 12,540 turns,
~34 us per turn per item). The battery's self/other, improvement and drift measures, and every
measure on a fork, got slower by the day. `brain/memory/state.py` `copy_state` deep-copies all
of the state but the transcript, whose list is copied and whose turns are shared (a turn is
only ever appended). Same state: self/other 25.6 s, improvement 4.7 s (was 18), drift 1.7 s
(was 14). Test: `test_a_measure_restores_the_mind_without_deep_copying_its_whole_conversation`.

**6. Turns in the world queued the Mind's policy inputs for ever** (`live_in_world.py`). Every
turn the Mind takes appends the policy's input state, action and reward to
`Mind._pending_*`; only `Mind.improve`, which the page server calls after a turn on the page,
trains on them and empties them (and a research session that switches learning off or on
drops them). A life that is only spoken to in the world kept one state a turn: 42 to 477 in
a simulated day here, a 10 KB state per turn at the Spark's width, and the first page turn
after a quiet week would train on all of them at once. `Living` now keeps the newest 4,096
(`PENDING_TURNS`). Turns in the world now train the policy by day as the page's do (10, which
fixes I); the bound stays for the turns of a session that asked not to be learned from. Test:
`test_the_policy_inputs_queued_by_turns_in_the_world_are_bounded`.

**7. A fork that watched a film kept it open, and the welfare module kept the last fork alive**
(`brain/research/targets.py` `ForkLife`, `brain/research/welfare.py` `attach`). The fork's world
gets a `Library` whose film reader holds the file and PyAV's decoder threads; nothing closed it.
And `attach` kept the newest monitor in a module global (`_CURRENT`, read by nothing), whose
`time_of` closure holds the fork's whole life: brain, world, library. On the sixth morning, after
`film-together`, the process had five more threads (`av:mpeg4:df0..4`) and the film open, until
the next fork replaced the global. Now `ForkLife.close` closes its library and only a life's
monitor (one without `time_of`) becomes the process's. Test:
`test_a_fork_lets_go_of_its_films_and_of_the_welfare_global`.

**8. What the life adds to all its life is kept on disk; only the newest is in memory** (finding
B; `brain/agency/mind.py`, `brain/agency/logs.py`, `brain/memory/state.py`,
`brain/memory/recollection.py`, `live_in_world.py`). The owner's rule: nothing it remembers is
dropped, the newest is held in memory, and the rest is read from disk when asked for.

* `Mind.decisions` (`Decisions`): `len` counts every choice and positions count from its
  first, so `decisions[start:]` (`InstrumentAudit`) and `decisions[-12:]` (`/mind`) read as they
  did. The newest 1,024 are in memory (~2.4 KB each: ~2.5 MB, flat); each decision is appended,
  as it is made, to `<checkpoint>.mind.decisions.log` (JSON lines) beside `mind.pt` (~1.15 KB a
  row; not `.jsonl`, so a fork copies it with the rest of the Mind, not leaving it out as a log), cut
  back to the newest 20,000 (`MAX_DECISIONS`) once it holds twice that. Iterating gives those
  20,000, read from the file: what `mind.pt` always kept, so what the battery reads on a fork,
  `/aware`, `instrument_value` and the night's status give the same results as before. `mind.pt`
  no longer carries them (here 737 KB went to 99 KB); an old one's list starts the file. The
  decision log beside the checkpoint keeps every choice for good.
* The logs beside the checkpoint (`brain/agency/logs.py`): `<checkpoint>.<kind>.jsonl` holds the
  current day; an append on a later day, or past 64 MB, first moves it whole to
  `<checkpoint>.logs/<kind>/<day>.jsonl`. `load_records` and `selfcheck.py` read the days back in
  order: the same rows as the one file. A fork copies the files beside the checkpoint and not the
  folder of days (for D: a fork can skip `<checkpoint>.logs/` and the logs beside it too; none of
  its measures reads them). Rows that wait for a save (`MAX_LOG`, 20,000 a kind) are appended
  when the queue is full, instead of the oldest being dropped: a talkative day on the Spark
  makes more than that before its night.
* The transcript: a `*.state` keeps its turns in `memory/episodes/transcripts/<name>.<n>.jsonl`,
  one line a turn (~130 B), and a save appends the ones said since the last; the turns are
  flushed before the state file that counts them (turns and bytes) is replaced, so a crash
  leaves the previous state and its turns. A transcript that is not the saved one plus new
  turns (forgetting, a measure's restore after other saves) is written whole as the next `<n>`.
  Here `world.state` went from 134 KB (all 1,512 turns, rewritten at every save) to 3 KB. Under
  `memory/` a fork copies it; `memory/episodes/` is a store the forgetting pass reaches through
  `MindState` (it rewrites every `*.state`), not through its sweep of other files, so a dry run
  and a real one count the same. The night's `.learnable` copy keeps its turns inside it as
  before, for the sweep. Old state files load as they did. In memory the transcript is still
  whole (~300 B a turn): practice draws its questions from all of it (left open).
* The moment index (`EpisodeVectors.slot`): rows are appended in the order the lifelog numbers
  them, so a row is found by bisection over `rows.i64`, stepping over forgotten ones; nothing
  per moment is held in memory (it was a dict, ~83 B a moment, measured).
* `Living.replies` (`Recent`): the newest 1,024 in memory, `len` counting all, so `ForkLife`'s
  `replies[seen:]` reads what came since. Each reply is also in the transcript, the lifelog and
  the record.

Tests: `test_a_mind_keeps_its_newest_decisions_in_memory_and_the_rest_beside_mind_pt`,
`test_the_logs_beside_the_checkpoint_are_kept_a_day_a_file`,
`test_log_rows_waiting_for_a_save_are_written_not_dropped`,
`test_a_save_appends_the_turns_said_since_the_last_one`,
`test_an_old_state_file_with_its_turns_inside_still_loads`,
`test_the_moment_index_is_read_from_its_file_not_kept_in_memory`,
`test_the_replies_kept_in_memory_are_the_newest_counted_from_the_first`.

**9. The episodic and entity stores take memory as they fill** (finding F;
`brain/memory/episodic.py`, `brain/memory/entities.py`). A store starts at 1,024 rows (the entity
bank at 64 identities) and doubles when a write needs the next, up to its capacity. Until the
ring is full it is a prefix either way, and once full it holds the whole capacity and
overwrites the oldest, so what is written, searched, recognised and saved is the same (checked
against the old store, write by write); `prune` and `forget` rebuild it at the size the
survivors need, and old files load as they did. The night's throwaway sessions (practice,
improve) now hold the few episodes they write, and the session's and the night trainer's hold
what the life has written: on the Spark ~16-135 MB a day of episodes each, 5.4 GB each only
once full. Tests: `test_an_episodic_store_takes_memory_as_it_fills_with_the_same_ring`,
`test_an_old_episodic_file_loads_into_a_store_that_grows`,
`test_an_entity_store_takes_memory_as_it_meets_them`.

**10. Turns in the world train the policy** (finding I; `live_in_world.py`
`Living._learn_from_turns`). After every `learn_every`-th turn in the world (4, `--learn-every`,
which the page is given too) the life calls `Mind.improve`, with its own minimum batch of 4, as
the page and `talk.py` do, and only while learning is on: while a research session that asked
not to be learned from is open, nothing trains it, and its queued turns are dropped when it ends
(`_learning_changed`), as before. One step cost 2.7 ms on average (4.4 at most) on the tiny
brain on one core, every fourth turn, against a tick's ~30 ms; the mean tick did not change.
Test: `test_turns_in_the_world_train_the_policy_unless_a_session_asks_not_to`.

Measured for 8 to 10 with a short scripted life (`scripts/soak.py`'s setup: the tiny brain in the
in-process house with its household, the record and the page on; 6,000 ticks, a save every
1,000, then the night's phases run directly at 15 s each), the same script before and after.
The life behaves differently once its policy learns by day (it answered 756 times before and
1,013 after), so counts are per thing.

| | before | after |
|---|---|---|
| RSS on starting | 891 MB | 763 MB |
| the session's episodic ring, entity bank | 96.0 MB, 33.6 MB | 0.4 MB, 0.5 MB |
| the night's peak RSS (rise over the day's end) | 1,511 MB (+488) | 947 MB (+50) |
| the night trainer's ring | 96.0 MB | 0.4 MB |
| decisions in memory | all 1,245 (2.95 MB) | the newest 1,131 of 1,518 (bounded at 1,024 + 128) |
| moment index in memory | 2,580 entries (0.22 MB) | none (3,132 moments, in `rows.i64`) |
| policy steps by day | 0 (1,245 queued) | 213 (3 queued) |
| `world.state` | 134 KB (1,512 turns, rewritten whole) | 3.2 KB (2,022 turns appended to 260 KB) |
| `life.pt.mind.pt` | 737 KB | 99 KB (+1.75 MB of decisions beside it, appended) |
| mean tick | 29.8 ms | 29.1 ms |

**The soak's own** (`scripts/soak.py`, not the life's): a visitor that never leaves hears for
ever (G); FastAPI keeps every endpoint it has classified in module-level caches (4,096 each,
`fastapi.dependencies.models`), and the page's endpoints close over the session, the Mind and
the record, so a life stopped and started again *in one process* stays alive through them (run
C's day 3: +320 MB). A real restart is a new process; the soak now clears those caches when it
stops a life.

### For others

**A. The household talks with it without end, and greets "Not"** (`world/people.py`,
`world/minds.py`). While a person is "conversing" with the being (any line within 100 ticks)
every line it says is addressed to the nearest person within 6 m, who answers it; the life's
Mind answers every line said to it. Nothing ends the exchange. With a babbling newborn the
house heard ~0.2 lines a tick and it took a Mind turn on ~0.3 ticks in ten, all day; "Nice to
meet you, Not." was said 1,490 times on the first day, because the template reads "i'm not ..."
as an introduction. At 5 ticks a second that is a turn every couple of seconds, all day: on the
Spark every turn is the 4B brain deliberating (it cannot keep 5 Hz), and it is most of what
grows below (said and heard rows, the transcript, the decisions, the moment vectors).
Reproduction:

```python
from world import World
from world.api import Action
w = World(seed=0, start="10:00"); w.join("Kit", "being"); w.step(50)
marit = w.person("Marit").agent
heard, pending = [], True
for tick in range(3000):                       # 10 minutes of world time
    w.place_agent("Kit", marit.x + 0.8, marit.y, 3.14)
    obs = w.act("Kit", Action(say="i'm not sure what you mean" if pending else None))
    new = [h.text for h in obs.heard if h.text and not h.own]
    heard += new; pending = bool(new)
print(len(heard), set(heard))                  # 547 {'Nice to meet you, Not.'}
```

Suggested: a person tires of a conversation (a few exchanges, then a cooldown), and the
introduction pattern refuses words that are not names ("not", "going", "sure", ...).

**Fixed** (the household's side). The people take turns (`world/conversation.py`):
one answer a turn, not every remark answered, a conversation closed after four to six answers
and two to five minutes' rest from it, at most six answers a minute, around the templates,
a person's own model and a hosting model alike. Names are read only from clear forms
(`world/minds.py`, `introduced_name`). The reproduction above now hears 5 lines, the last
her closing one; a being saying something every tick hears at most six a minute. Tests:
`tests/test_conversation.py`; how they talk: `docs/people.md`, "How they talk with it".

**The remainder, the being's side: fixed.** The life no longer answers every line it hears.
Since the soak it answers only the line its addressee chooses
(`brain/embodiment/addressee.py`): never a film, a line calling someone else, a reply to
someone else, someone far off with their back turned, or someone cutting into a
conversation it is having. Measured again in the reference world (seed 0, 23 December, the
being kept 0.8 m from Marit all its waking day, answering every line the addressee chose
at once): silent, it heard 46 lines and answered 39 of them. Five of those were the
household's routine remarks to the room ("I'll be in the garden for a while.", "This book is all about
clouds.", "That was a good lunch.", "There, the fire is lit. That's warmer.", "I'll leave
my ball here."), and each began a conversation it had not chosen. A remark that asks
nothing, greets or thanks no one, says neither "you" nor "everyone" and calls no one, from
someone it is not talking with who is neither its owner nor a session participant, and
not face to face with it (within 1.5 m and turned to it), is now an aside: heard, not
answered (`aside`, weight -5). The same day it heard 31 lines and
answered 20: greetings, questions and the conversations they began. Every remark in a
long exchange is no longer possible with the household. It answers each line of a
conversation, but a person closes it after four to six answers, rests two to five minutes,
and gives at most six answers a minute. Saying something itself every ten seconds or so
(its freedom to start talking: its own words are its action's, untouched here), it took
46 turns in 30 minutes, about one every 40 s, against a turn every couple of seconds in the
soak. Its owner and a researcher are answered as before: they come to talk with it. Test:
`tests/test_household_control.py`, `test_a_remark_said_to_the_room_is_heard_not_answered`.

**B. What the life keeps adding to, for as long as the process lives** (`brain/agency/mind.py`,
`live_in_world.py`, `brain/memory/state.py`, `brain/memory/recollection.py`). The per-day table's
`watch` columns: `Mind.decisions` (kept whole in memory; trimmed to the newest 20,000 only in
`mind.pt`), `Living.replies`, `MindState.transcript` (in memory, and the whole of it in
`world.state`, rewritten at every save and filtered whole at the start of every night), the
moment index `EpisodeVectors.slot` (one dict entry per moment of the whole life), and the
logs beside the checkpoint, appended for ever (and copied into every fork, until D):
`life.pt.decisions.jsonl` (1.5 KB a decision), `.competence.jsonl`, `.instruments.jsonl`,
`.thoughts.jsonl`. None is a leak in a week at a calm house's pace; with A they are, and all of
them are linear in the life's length. **Fixed** (8): each is kept on disk and only its newest
in memory, the transcript and the decisions appended rather than rewritten, the logs a file a
day; nothing is dropped. The transcript is still whole in memory (open).

**C. The research record and its checks grow with the whole life** (`brain/research/record.py`,
`anchor.py`). **The checks: fixed** (after the soak, `brain/research/verified.py`; below). ~1 KB of rows per awake tick (an `action` row of 460-520 B every tick, a `world`
row of 365-425 B for most ticks while a newborn bumps into things, and the conversation's
`said`/`heard` rows), and a 1.6 KB `state` row a second. `verify` walks the whole chain: 0.8 s
at 36,000 rows on day 1, 13.4 s at 531,000 on day 10 (~22 us a row), and `anchor.push` and
`anchor.check` each verify it whole: the morning's anchor took 0.1 s on day 1 and 22.8 s on day
10. See the projections: about 0.5 GB of record a day on the Spark, and after a
year a daily anchor costs hours. Suggested: verify from the newest anchor that still holds (the
anchors prove the prefix; `hashes_at` already reads only to the anchored rows), compress day
files once closed, and fold an `action` row into the next when nothing changed.

*Fixed:* routine checks no longer walk what is already verified. A *verified prefix*
(`research/verified.jsonl`) keeps, for each closed day, its size, SHA-256, rows, first seq,
link and last hash; each daily anchor carries the prefix's newest entry, so whoever rewrites a
day and the prefix together is caught by the other machine's anchors. Each anchor push and
check, `analysis.check` (and so the research page), `python -m brain.research verify`,
governance's checks, the writer as it starts and `system_check` confirm closed days by their
digest and walk only the rest; forgetting re-verifies the days it rewrites inside the writer
and says so in a `record.verified` row; the whole walk runs weekly (`hbp-verify.timer`) and on
demand (`--full`). On a synthetic record of a million rows over ten days, a check went from 26
s to 1.8 s and a push from 35 s to 2.1 s (`docs/research/capture.md`, "Checking the chain";
the threat model: `docs/security-review.md`, M8). The record's size is unchanged: compressing
closed days would save about three quarters of it, and is measured there but not done; folding
`action` rows is still open.

**D. A fork copies everything, twice** (`brain/research/fork.py`). `Experiment.create` copies
the checkpoint (weights and optimizer state), the two episodic rings, the mind, the
autobiography, every log beside the checkpoint, the mind state, the whole lifelog and the
journal into `fork/`; each run copies all of it again but the weights (hard-linked) into
`runs/<n>/`. The battery deletes its copies after; a protocol's are kept for ever. Here a
protocol's experiment was ~95 MB (a 20 MB checkpoint, 25 MB of logs twice) and they came to
0.96 GB in ten days; on the Spark it is the checkpoint (31 GB with the 8-bit optimizer, 73
GB without) plus four ring files of up to 5.4 GB plus the logs, and the battery writes and
deletes as much every morning. Suggested: hard-link (or reflink) what the life only ever
replaces by renaming (the checkpoint, the rings, the mind), leave the logs out, and remove a
protocol experiment's `fork/` and `runs/` once its record is verified, as the battery does.

*Fixed* (`brain/research/fork.py`, `targets.py` `ForkTarget._finish`; `protocols.md`,
"Forks"). The copy is made once and holds what a fork needs: the checkpoint without its
optimizer state and EMA target (`TRAINING_STATE`; kept for a protocol that says `trains =
true`), no logs (`<name>.*.jsonl`, rotated days too), no night trainer's ring; reflinks
where the disk can. A fork is made for one run, which lives in that copy (`fork/` renamed to
`runs/1/`). When the run ends and its rows are safe (its record verifies and, with a
record's writer, was kept with that head) the copy is deleted; its record, summary and
results stay. Otherwise it stays, said in `summary.json`, until `fork deposit` sends the
record (then it goes) or `fork prune --unsent`. A fork is kept only when asked (`keep =
true`, `run --keep`), the newest two by default (`--keep-forks`, `fork prune`); its runs
share by hard link only the weights and the stores replaced by renaming, made read-only in
`fork/`, and copy the lifelog and moment vectors. On the soak's kind of tiny life (a 22 MB
checkpoint with optimizer state and EMA target, 25 MB of logs, both rings): **49 MB copied,
76 MB while the run lived, 49 MB left after, before; 7.3 MB copied, 7.3 MB while it lived,
0.05 MB left (the record), after** — three protocol runs left 99 MB before and 0.15 MB
after. On the Spark that is the weights in bf16 (~8 GB of `spark-donor`'s ~40 GB
checkpoint) and the memory, while a run lives, and nothing after. Tests:
`tests/test_research_fork.py` (`test_a_fork_copies_once_only_what_it_needs_and_goes_when_its_rows_are_safe`,
`test_a_forks_copy_stays_until_its_rows_reach_the_research_side`,
`test_a_kept_forks_runs_share_only_what_they_cannot_write_through`).

**E. Forgetting does not reach the experiments** (`brain/research/governance.py`). After the
withdrawal on day 3 the scan found their name or their words in 20 files, all in the one
protocol experiment made after their first visit had been saved (`experiments/false-belief-*/`,
`fork/` and `runs/1/`: the lifelog, the people memory, the diary, the decisions log, the mind,
both episodic rings, the mind state); every store of the life itself was clean, and the record's
redactions verified. `Stores.sweep` is empty by default and the withdraw command does not name
`experiments/`. Reproduction: the soak (`--withdraw-day 3`), or by hand: a visit by them, a
night, `python -m brain.research.protocol run protocols/stranger.toml --fork --smoke --yes ...`,
`python -m brain.research.participants withdraw NAME --yes ...`, `grep -rl NAME experiments/`.
Suggested: the withdraw command sweeps `experiments/` too (a fork's copies removed or redacted,
each experiment's own record forgotten like the life's), and its report names the experiments
made since their first visit.

*Fixed* (`brain/research/governance.py`, `participants.py`, `system_check.py`; `governance.md`,
"Forks of the life"). The life pass already forgot every fork in the folder it was given
(copies, and each experiment's own record with a `forget` row of its own); the soak's
withdrawal gave none, and the default, `experiments/` where the command ran, was not where
its forks were. Now withdraw looks where forks are made: `$HBP_EXPERIMENTS`, else
`experiments/` (between two accounts, `HBP_EXPERIMENTS` in the life's own settings, as its
protocol and battery units read it), and its `forks` check names the folder ("no fork
experiments at ..." when there is none); the soak passes `--experiments`. A copy's stores kept
beside its checkpoint (the diary, an older fork's night ring) are forgotten as stores, not
only as text. The forks' records kept on the research side (`research/experiments/<id>/`)
are forgotten in place by the record pass, by erasure alone (no row added, every hash kept),
so a withdrawal no longer reports them as residue until they are sent again, and the
life's forgotten copy still continues them when it is (`fork deposit`: the redacted copies
come back). `system_check.py` counts files that still name someone whose withdrawal did not
finish in the forks too. And since D, most forks hold no copy of the life by the time
anyone withdraws. Tests: `tests/test_research_governance.py`
(`test_withdraw_reaches_the_forks_where_the_life_makes_them`,
`test_a_forks_record_on_the_research_side_is_forgotten_and_can_still_be_sent_again`,
`test_forks_of_the_life_are_forgotten_too`).

**F. Every episodic store allocates its whole capacity when it is made** (`brain/memory/episodic.py`
and its callers). The live session's, the night trainer's, and a new one in each night's
practice and improve phases (`practice.py`, `improve.py`: their throwaway sessions), and every
fork's: 1,000,000 x (2,560 + 128) halves = 5.4 GB each on the Spark before a moment is written,
four of them during a night, and on the CPU in a fork. **Fixed** (9): the ring grows on demand up
to its capacity, the entity bank too; the throwaway sessions hold what they write.

**G. A visitor that never observes hears for ever** (`world/world.py`). Every present agent's
`heard`, `events` and `sounds` grow until someone calls `observe` for it. The served world's
clients do; an in-process script, scenario or test that joins a visitor and only speaks (the
soak's first version, its owner) makes a list that grows every tick.

**Fixed.** A body that has not observed keeps the newest `UNOBSERVED_KEEP` (600, in
`world/world.py`: two minutes of world time with something heard every tick) of each; the
oldest are dropped and counted (`Agent.dropped`). Test:
`test_a_visitor_that_never_observes_keeps_only_the_newest` (`tests/test_world_people.py`).
The realistic world had the same accumulation (a being whose connection drops keeps its body,
and its lines, events, sounds and the owner's voice as it heard it piled up until it came
back) and keeps the same bound (`consts.gd`, `world.gd`;
`test_godot_keeps_only_the_newest_for_a_body_that_never_observes`).

**H. A fork knows the life as of its last save.** The lifelog is written as things happen, but
the people memory and the mind state only at the night's save: a protocol at 14:00 on a fork
does not know the visit at 10:00. Worth saying to researchers (`docs/research/protocols.md`).

*Fixed* (`brain/research/service.py` `POST /api/research/save`, `targets.py` `life_snapshot`,
a one-line hook in `live_in_world.py` `Living`; `protocols.md`, "Of the life as it is now").
Before a fork is copied (`protocol run`, a live protocol's measures, the battery, the soak's
protocols) the runner asks the running life, through its research API with the research
token and on its own machine only, to save itself: it saves between two ticks (its mind
state, people and life memory, its Mind) and answers. The runner waits `--save-timeout`
seconds (60); past that, or when the life does not answer (not running: its last save is
its present) or refuses, the copy is of its last save. `experiment.json`, the `experiment`
row and the provenance of every row measured on it say which (`snapshot`: `saved on request`
or `last save`, and why). The life holds its being token alone, as before: it is asked, and
given nothing. Tests: `tests/test_research_fork.py`
(`test_a_fork_knows_the_lifes_day_when_the_running_life_saves_for_it`,
`test_a_save_is_asked_for_with_the_token_on_the_lifes_own_machine_only`).

**I. Turns in the world never train the Mind's policy by day** (`live_in_world.py`,
`brain/agency/mind.py`). `talk.py` and the page call `Mind.improve()` after a turn; the life's
tick does not, so what it learns about when to think, ask or consult in conversation comes only
from the page (and the night's practice). **Fixed** (10): turns in the world train it every
fourth turn, as the page's do, unless a research session asked not to be learned from.

**J (fixed). One who withdrew is admitted again, as a stranger** (`brain/research/participants.py`,
`record.check_participants`). Withdrawing re-keys their entry `[forgotten] R02`, so the
registry no longer knows the name, and `begin` with them as a participant is accepted with a
note ("Quinlan is not in the participants registry ... taking part without a pseudonym or a
consent record"): on days 4, 5 and 6 here. Reproduction: `participants add Quinlan --role
researcher --consent-version 1`, `participants withdraw Quinlan --yes ...`, then
`POST /api/research/sessions {"title": "x", "participants": [{"name": "Quinlan"}]}` answers 200.
Suggested: keep a keyed digest of each withdrawn name (an HMAC with a secret kept beside the
registry, not the name) and refuse a `begin` that matches one.
*Fixed:* withdrawing keeps a salted digest of the name in the registry (`withdrawn_names`,
apart from the `[forgotten]` entry: no pseudonym, no date beside it) and in the visitors file.
A session naming them is refused (403, saying they withdrew; `Registry.check`, through
`record.check_participants`), and so is a visitor's join under the name, in both worlds
(`world/join_tokens.py`, `net_join.gd`). They come back only by consenting again
(`participants add`): a new pseudonym, never the old one, and the digest goes. The salt is in
the files, not in a secret apart: the world PC must test names too, and the visitors file is
read where the registry is. One of the household under a registered person's name, or the
other way round, is refused too. Docs: `docs/research/governance.md`, "Someone who withdrew". Tests:
`tests/test_research_join.py` (`test_one_who_withdrew_is_refused_by_name_until_they_consent_again`,
`test_one_of_the_house_is_not_taken_for_a_registered_person`), `tests/test_security_join.py`
(`test_a_join_under_the_name_of_one_who_withdrew_is_refused_saying_so`).

**K (fixed). A session nobody ends stays open for ever** (`brain/research/record.py`, `service.py`). The
soak's first version left the session that admitted the withdrawn researcher open: from then on
every row carries it (`session` becomes a list, one id more each day), `/api/research/sessions`
lists it as open, and had it asked not to be learned from, nothing would have been learned from
again: the night does not end sessions and nothing expires them. A researcher whose browser
closes does the same. Suggested: the night (or a maximum length) ends open sessions with reason
`"expired"`, said in the record.
*Fixed:* the night ends every open session at bedtime, before it learns, and one begun while
it slept as it wakes (`session.end`, reason `night`, `who` empty: `Living._night_moved`,
`Capture.end_open`); a session open longer than `--research-max-session-hours` (12 by
default) ends with reason `timeout`, looked for once a minute and when the life starts, which
also ends one a night came for while no life ran (`Capture.close_stale`; `talk.py` too, for
the longest). So `learn: false` never carries past its night. The analysis's `sessions` table
has `ended_by`, and the research page and the report say "ended by the night"; a person's
`end` may not give `night`, `timeout` or `welfare` as its reason. Docs:
`docs/research/capture.md`, "No session outlives its night"; the handbook, section 2. Tests:
`tests/test_research_capture.py` (`test_the_night_ends_every_open_session_before_it_learns`,
`test_a_session_open_too_long_or_over_a_night_the_life_missed_is_ended`),
`tests/test_research_join.py` (`test_a_person_cannot_end_a_session_with_the_lifes_own_reasons`).

## Projections to the Spark

What a day of the soak measured, per awake tick or per second, applied to the Spark: 5 ticks a
second for 20 waking hours (360,000 ticks), its inside sampled once a second (86,400 state
rows), the `spark` preset (model width 2,560; episodic capacity 1,000,000; identity width
128). Two regimes were seen: **talkative** (run C's day 2: the household's endless exchange,
finding A) and **calm** (days 4 to 9, after its name changed and the exchange stopped). The
tiny brain's body bumps into things all day, so a `world` row comes with nearly every tick; a
practised body would write far fewer. Sizes of rows do not depend on the brain's width; the
moment vectors and the episodic rings do (scaled below).

| what | measured | Spark, a day | Spark, a year | note |
|---|---|---|---|---|
| record: `action` rows | 1.0 a tick, 460-520 B | 165-185 MB | 60-68 GB | one per tick, whatever happens |
| record: `world` rows | 1.0 a tick, 365-425 B | 130-160 MB | 48-58 GB | a newborn's failed verbs; fewer with a practised body |
| record: `said` + `heard` | 0.01-0.37 a tick, ~600 B | 3-80 MB | 1-30 GB | conversation (A) |
| record: `state` rows | 1 a second, 1.5-1.65 KB | 130-140 MB | 48-52 GB | 1 Hz, the default |
| **record, all** | ~1 KB a tick + 1.6 KB a second | **0.5 GB** | **~180 GB** | 0.3 GB/day with a practised body and a quiet house |
| record rows | | 0.8-0.95 M | 300-350 M | |
| the whole walk (`verify --full`, weekly) | 21-26 us a row, linear | +19-25 s per day lived | ~2 h after a year, once a week (`hbp-verify.timer`) | finding C |
| a routine check (each anchor push and check, the page, analysis) | hashing ~1 GB/s over closed days; 25 us a row after the prefix | +0.5 s of hashing per day lived | ~3 min of hashing and ~30 s of rows after a year, once a day for the anchor | finding C, fixed |
| lifelog | 10-160 B a tick | 4-60 MB | 1.5-21 GB | its embedder is 128 wide on any brain |
| moment vectors (`memory/episodes/d2560`) | 0.02-0.37 moments a tick | 7k-132k moments: 35 MB-0.7 GB | 13-245 GB | 5 KB each at width 2,560; the index is `rows.i64` (8 B each), nothing per moment in memory (8) |
| logs beside the checkpoint (`*.jsonl`) | 47-436 B a tick | 17-157 MB | 6-57 GB | a file a day, earlier days in `<checkpoint>.logs/` (8); not copied into forks (D, fixed) |
| `Mind.decisions` | 0.01-0.21 a tick | 4k-76k | | in memory the newest 1,024 (~2.5 MB, flat); the newest 20,000 in `.mind.decisions.log` (23-46 MB: cut back at twice that); every one in the decision log (8) |
| transcript (`memory/episodes/transcripts`) | 0.02-0.29 turns a tick | 6k-106k turns: 1-14 MB | 0.3-5 GB | ~130 B a turn, appended at a save (8); in memory whole, ~300 B a turn: 2-32 MB a day, until a restart (open) |
| episodic ring (`world.episodes`) | 0.008-0.07 episodes a tick | 3k-25k | full (1M) in 40 days to a year | then 5.4 GB a file at every save; two files (fix 1, F); what it lets go of goes to `world.episodes.archive/` ([data.md](data.md)) |
| checkpoint generations | 3 kept | | | 3 x (31-73 GB) with optimizer state; and since [data.md](data.md), the history: a checkpoint a night for 7 nights, a week for 52 weeks, a month for good (hard links: 67 checkpoints after a year) |
| a protocol experiment | 10-100 MB here (before D); its record after | the weights without optimizer state + the memory, while it runs | its record | was kept for ever (D, fixed: deleted once its rows are safe) |
| episodic rings in RAM | | as written: 3k-25k episodes, 16-135 MB each | 5.4 GB each once full | the session's and the night trainer's; practice's and improve's hold the few they write; a fork's what it copied (9) |

**RAM.** Since 8 and 9 (after the runs above), a night no longer allocates four rings whole:
on the Spark that was 21.6 GB before a moment was written, and is now what the session and the
night trainer hold (a few hundred MB in the first weeks, 10.8 GB once both are full), and a fork
the same. What B's lists added is flat: ~2.5 MB of decisions, ~0.3 MB of replies, no moment
index; the transcript in memory is what still grows with the conversation.

With the fixes 1 to 7, run C's process (the life, its page, and two forks a day in the same
process) went from 1.66 GB on the first morning to 2.55 GB on the ninth: +320 MB of it the
stopped life kept by FastAPI's caches (the soak's own, now cleared), the rest the C heap after
forks (each fork allocates a 96 MB ring and a 33.5 MB bank and frees them) and finding B's
lists. Run R measured the difference: after `malloc_trim` the life process held 1,049 MB on its
first morning and 1,135 MB on its fourth, while its RSS went up and down between 1,354 and
1,561 MB. Before fix
2, the first trial kept ~300 MB and six descriptors per fork; before fixes 3 to 7, run A grew
263 MB a day. Descriptors stayed at 17 for the whole of run C (18 on day 6: the film, fix 7) and
Python threads at 3; the process's native threads went from 3 to 12 on day 6 (five of them
PyAV's decoders, fix 7) and stayed at 7 after, threads no Python code names.

**The night** ran its seven phases inside their budgets every night: relive took its whole
share, practice nearly all, connect and tune finished early when there was nothing new in the
journal, and the self-change attempts took 3 s of the improve phase's budget. It ended by
04:31 by its own clock (the window closes at 05:00, the phases at 04:45). The compressed night
gives each phase seconds; on the Spark the same shares are tens of minutes.

**The daily battery** took 31 s on the first morning and 80-110 s on every morning after
(flat), against 170 s on run A's second morning and a projected ~10 minutes at 20,000
decisions before fixes 4 and 5.
