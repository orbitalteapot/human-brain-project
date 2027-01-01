# What the life keeps, and what may ever delete it

The owner's rule: **nothing is lost unless we want it lost.** This page is the audit behind
that rule (written 26 December 2026, before the first deployment): every kind of data the
life, its record and its machines keep, where it lives, how fast it grows, what may delete
it, and how it is backed up. Where something used to go on its own, the table says what it
was and what it is now.

Three kinds of deletion remain, and only these:

- **(a) Deliberate**: someone asked for it. The owner (`./hbp moved --remove-replaced` once a
  restore has kept aside what it replaced, `--off`, the
  retention they set), a participant who withdraws (the forgetting procedure,
  [operations.md](operations.md) section 6), a research session that asked not to be learned
  from, the night's measured undo of a change that made things worse, the owner's
  `/changes` undo of a self-change, a trip's cleanup once the life is home and checked.
  Each does what was asked and no more (below).
- **(b) A cap on something derived**: a bounded cache, a window of recent items kept in
  memory, a working copy, whose source is kept elsewhere for good. The table names where.
- **(c) Automatic loss of primary data**: none is left that the audit found. What there was
  is listed with what it is now.

## The life's data at a glance

```
the Spark
├── Docker volume hbp_life-home (/srv/hbp/life)                    nightly backup ✓
│   ├── human-brain-project/checkpoints/
│   │   ├── life.pt, .1 .2 .3          the brain: the last saves
│   │   ├── history/life.pt/<when>.pt  every night for 7, a week for 52, a month for good
│   │   ├── world.state, world.episodes (+ .archive/), *.entities, diary, logs, .logs/
│   │   └── memory/  lifelog, episodes (moment vectors, transcripts), people, activities
│   ├── human-brain-project/experiments/   forks' and batteries' records
│   ├── human-brain-project/workspace/, corpora/text/learned/journal.txt
│   ├── day-frames/<day>/              what it saw: H.264, kept for good
│   ├── .cache/hbp/day-frames/         the day's raw frames, until archived
│   └── logs/life/, logs/battery/      its own output, a file a day, gzipped
├── hbp_record (/srv/hbp/research)     the record: append-only, hash-chained   nightly backup ✓
├── hbp_record-home                    the anchor key                          nightly backup ✓
├── hbp_web-state, hbp_web-config      the gateway's or relay's audit log      nightly backup ✓
├── hbp_selfchange-state               the self-change gate's record            nightly backup ✓
├── hbp_world-home, hbp_people-home    the house's state, visitors, the household's memories:
│                                      nightly backup ✓ where the world runs on this machine
│                                      (./hbp setup all); on a world PC of its own, that PC's own
│                                      nightly backup ✓ (its agent takes the setting: below)
└── ~/.config/hbp                      settings, tokens, the backup's state    nightly backup ✓
        │
        │  05:20, after the night: rsync over ssh, through the door's relay only
        ▼
another machine of the house: <PATH>/<night>/ … the last 30 nights, unchanged files hard-linked
```

## The audit

Sizes per day are for one life on the Spark at 448 px, from the soak measurements
([soak.md](soak.md)) and the measurements below; `./hbp status` measures the real rate
(below, "When the disk fills").

| Data | Where | Grows a day | Before | Now | Deleted only by |
|---|---|---|---|---|---|
| **The brain** (weights, optimizer state, its self) | `checkpoints/life.pt` | rewritten each night (~40 GB `spark-donor`, up to ~100 GB `spark-max`) | the newest 4 saves (`.1`-`.3`); older ones deleted by the rotation | **every save kept in `checkpoints/history/`** (a hard link, no copy): the newest of each of the last 7 days, 52 weeks, and every month for good (`HBP_CHECKPOINT_HISTORY`); the rotation never deletes the only copy; loading falls back through the history | (a) the history's policy, which the owner sets |
| Milestones | `checkpoints/milestones/` (training runs) | per stage | kept | kept | nothing |
| The night's undo snapshots | a temporary file during a night | — | deleted with the snapshot | the same: (a) the night's measured undo, (b) a working copy of the brain, whose state is saved after | the night |
| **Episodes** (vector, face signature, words) | `world.episodes` (the session's ring, 1 M on the Spark) | 3k-25k episodes, 16-135 MB once the ring is full | the oldest overwritten past capacity (~40 days to a year in); `prune` and an undone growth dropped more | **kept**: what the ring lets go of goes to `world.episodes.archive/` at the next save, one segment a save; `search(deep=True)` reaches it (the session's recall, after the life memory) | (a) a withdrawal (through the store) |
| The night trainer's episodes | `life.pt.episodes` | up to its capacity | stops writing once full | (b) unchanged: its episodes are traces of what it read and heard, which the corpora and the lifelog keep; it grows with `./hbp grow` | (a) a withdrawal |
| Whom it saw | `*.entities` (4,096 identities) | | none past 4,096 | (b) unchanged: the faces are in the frames (now kept) and the people memory | (a) a withdrawal |
| **The lifelog** (everything it lived, and said) | `memory/lifelog/` | 4-60 MB | append-only; crash recovery cuts back to the last committed row only | the same | (a) a withdrawal (redacted in place) |
| Moment vectors | `memory/episodes/d*/` | 35 MB-0.7 GB | append-only | the same | (a) a withdrawal |
| The conversation | `memory/episodes/transcripts/` | 1-14 MB | appended; an older file removed once the state points past it (a forgetting, a measure's restore) | the same: (a) | (a) a withdrawal; a protocol's restore |
| The people memory | `memory/people/` | small | views kept 16 per person and cue, voice meetings 32, places, aliases and claims 8, facts 500, score windows | (b) unchanged: these are derived (from the frames, now kept; from its words, in the lifelog and the record; the sound itself is never kept, see below) | (a) a withdrawal |
| Its bonds | `memory/people/bonds.json` | small | rewritten as they change (current state) | the same; their history is in the record | (a) a withdrawal |
| The diary | `life.pt.diary.jsonl` (+ `.md`, derived) | an entry a night | appended | the same | (a) a withdrawal |
| Films, books, choices | `memory/activities/` | small | rewritten as state; the last 200 choices saved | (b) unchanged: what it watched and read is in the lifelog, every action in the record | (a) a withdrawal |
| The Mind's logs (decisions, thoughts, requests) | `life.pt.*.jsonl`, earlier days in `life.pt.logs/` | 17-157 MB | a file a day, moved whole, never deleted; 20,000 decisions in `.mind.decisions.log` | the same: (b) for the in-memory window | nothing |
| The journal it learns from | `corpora/text/learned/journal.txt` (+ `.unlearned`) | small | appended; lines of a no-learning session held apart | the same | (a) a withdrawal |
| Its tools, its self-changes | `workspace/`, the clone's git history | small | git keeps every commit; a trial's workspace removed (a copy) | the same | (a) `/changes` undo, the night's undo: a new commit, history kept |
| **What it saw** (the day's frames) | `~/day-frames/<day>/` | **~1.2 GB** (every frame, Godot world; 0.2 GB reference world); ~66 MB for the night's sample only | **deleted**: after the night relived them; a stretch let go from the night's sample during the day; at a stop; a crashed life's by the next | **kept for good**, compressed (below); raw files deleted only once the archive holds them, checked; a crash at any point loses nothing | (a) a withdrawal (the stretches lived while they were there); the owner's `HBP_DAY_FRAMES_KEEP=sample` or `HBP_DAY_ARCHIVE_DIR=` |
| Frames during a no-learning research session | not recorded | — | not recorded | the same: (a) the session asked | — |
| The sound it heard | not kept as sound | — | its words (lifelog, record) and voice views and prints are kept | the same: an open decision for the owner (16 kbps Opus would be ~140 MB a day) | — |
| Voice clips and face crops, by consent | `memory/people/clips/<pid>/` | under 1 MB a person | a few seconds of a voice (16 kHz, 8 clips) and a robot camera's sharper face crops (at most 224 px, 16), for the owner and anyone who ticked them (consent text version 2): so a new speaker model or new eyes can make their prints and views again (`brain/memory/clips.py`, `./hbp grow --senses`) | (b) the people memory's backup, with it; held back on a trip for anyone whose biometrics stay home | (a) a withdrawal |
| **Its own output** (nights, battery, saves, failures) | Docker's log; now also `~/logs/life/`, `~/logs/battery/` | a few MB (gzipped) | Docker's log only, capped at 100 MB: the oldest lines deleted | **a file a day**, gzipped once the day is over and checked before the plain file goes (`deploy/container/keep_log.py`); Docker's capped log as before | nothing |
| Other containers' output (writer, record's jobs, page, door, gateway; the world PC's) | Docker's log, capped | small | capped | (b) unchanged: diagnostics; what they do is in the record, `anchors.jsonl` and the gateway's audit log | Docker's cap |
| **The record** | `hbp_record`: `days/`, `sessions/`, `anchors.jsonl`, `verified.jsonl`, the registry | 0.43-0.58 GB | append-only, hash-chained; a torn last line repaired | the same | (a) a withdrawal (fields erased, every hash kept) |
| Forks' records | `experiments/<id>/research` | 10-100 MB a fork | kept; the fork's copy of the life deleted once its rows are safe | the same: (b) the copy is of the life, which is kept | (b) `fork prune` (copies only) |
| **The daily battery's records** | `experiments/battery-*` | a few MB | **deleted past the newest 7** | **every one kept** (`--keep 0`; its copy of the life is freed once its rows are safe) | (a) `--keep N` |
| The anchors | `hbp_anchor-home` on another machine | a line a day | append-only (`chattr +a`) | the same | nothing |
| Settings, tokens | `~/.config/hbp` | — | kept | kept | the owner |
| Disk samples | `~/.config/hbp/disk.jsonl`, `backup/disk.jsonl` | a line an hour | — | the newest 25,000-50,000 kept: (b) measurements | the cap |
| The nightly backup's own outcome | `~/.config/hbp/backup/status.json`, `history.jsonl` | a line a night | — | kept | nothing |
| **Backups** | another machine of the house: `<PATH>/<night>/` | what changed (a night's brain, its new frames, its new rows) | by hand only (`./hbp backup DIR`) | **every night, checked**, the last 30 kept (below) | (a) the owner's 30 nights (so a withdrawal reaches every backup within a month) |
| On a trip | the rented machine | — | the copy there cleared once the life is home and checked | the same: (a). The frames and the checkpoints' history stay home and are never overwritten by what comes back | (a) the owner, after a checked return |
| The house as it was left (`house-state.json`: the garden, where things are, the doors and lamps, where the people and the being were), the world's household memories, visitors | `hbp_world-home`, `hbp_people-home` | small | `./hbp backup DIR` there, by hand | where the world runs on the life's machine (`./hbp setup all`), the nightly backup holds them; on a machine of its own, that machine backs them up itself every night, to the same backup machine, under the same rules (below, "The world on a machine of its own") | (a) a withdrawal |

## What it saw: the day's frames

The life keeps each tick's newest frame for its night (five a second). Every closed
stretch's frames go to a raw file in the spill folder; the night relives a sample of the
day (20,000 ticks). Now every stretch it closed, relived or not, is archived before its raw
file goes (`brain/embodiment/day_frames.py`):

    ~/day-frames/2027-01-05/index.jsonl     a line a segment: which stretches, when, relived or not
    ~/day-frames/2027-01-05/000001.mp4      H.264, one frame a tick

**The codec**: H.264 (libx264 through PyAV, already in the images), CRF 20, preset medium,
4:2:0, a key frame every 10 s, MP4: every player and browser plays it, and a replay can
seek. Measured on 1,500 frames (5 minutes of life) at 448 px:

| Sample | Raw | Archived | PSNR (mean, worst) | Encode + check |
|---|---|---|---|---|
| The reference world, the caregiver guiding (`world/eyes.py`) | 588 KiB a frame | **0.57 KiB a frame** | 44.1 dB, 42.5 | 259 frames/s on 2 threads |
| The Godot world's own renders through a moving camera (`docs/house-*.png`, `life-eye-*.png`) | 588 KiB a frame | **3.21 KiB a frame** | 41.1 dB, 37.8 | 163 frames/s |

So a day: **~66 MB** for the night's sample (20,000 ticks), **~1.2 GB** for every frame of a
20-hour waking day (360,000 ticks) in the Godot world (12 MB and 0.21 GB in the reference
world). Every frame is kept by default; `HBP_DAY_FRAMES_KEEP=sample` keeps only the night's
sample. Above 40 dB the frames look the same; CRF 18 cost 40% more for 0.2 dB, CRF 23 saved
38% for 0.5 dB; 4:4:4 is sharper in colour but no browser plays it.

**Never deleted before it is kept.** A segment is written to a hidden partial file, decoded
whole and checked (every frame there, each the right size, the first and last of each
stretch within 30 dB of what was written), flushed and renamed; its line is appended to the
index and flushed; only then are its raw files deleted. A crash anywhere leaves the raw
files, which the next run archives again (a segment the index does not name is a leftover
copy and is removed; a stretch already in the index only loses its raw file). A life that
ended before its night leaves its folder, and the next life archives it as it starts; a
file it cannot read is left where it is, and said. With the disk full, a stretch's frames
stay in memory until there is room.

`python -m brain.embodiment.day_frames check` reads every segment again (its SHA-256, decoded
whole); `list` says each day's segments, frames and size.

**A shared screen is never archived.** The frames of the ticks when a screen someone shares to
the television (`world/screen_share.py`) was before its eyes are named in their stretch's
description (`unarchived`) and archived black: the segment keeps its length and the index its
ticks, and nothing of the shared picture is kept (`life.Recorder(private=...)`,
`activities.shows_shared_screen`). They are black from the moment they are kept: in the life's
memory, in the raw stretches spilled to disk, in the frames that lead the next stretch, and in
what the night relives; nothing of the picture reaches the disk at all. **A video call is never
archived either** (`docs/calls.md`):
every tick of a call it is on, and every tick the tablet with a call on it is in view, is
archived black the same way (`activities.private_view`).

## The brain's history

Every save is kept in `checkpoints/history/life.pt/<when>.pt` as a hard link to the file just
written: no copy is made, and it costs disk only once the next save replaces the
checkpoint. The policy (`HBP_CHECKPOINT_HISTORY="DAYS,WEEKS,MONTHS"`, default `7,52,all`;
`off` for the four generations alone) keeps the newest save of each of the last 7 days that
had one, of each of the last 52 weeks, and of every month for good. It is the only thing that
deletes a saved brain; the rotation hands the history any generation it holds alone; the
history never removes its newest. After a year that is 67 brains, then 12 more a year.

| Preset | A checkpoint | After 8 weeks | After a year | Each year after |
|---|---|---|---|---|
| `spark-max` | ~100 GB | 1.5 TB | 6.7 TB | +1.2 TB |
| `spark` | ~48 GB | 0.7 TB | 3.2 TB | +0.6 TB |
| `spark-donor` | ~40 GB | 0.6 TB | 2.7 TB | +0.5 TB |
| `32gb` | ~16 GB | 0.24 TB | 1.1 TB | +0.2 TB |
| `24gb` | ~11 GB | 0.17 TB | 0.75 TB | +0.13 TB |
| `16gb`, `12gb` | ~7 GB | 0.1 TB | 0.5 TB | +0.08 TB |
| `8gb`, `6gb` | ~2.5-3.5 GB | 0.05 TB | 0.2 TB | +0.04 TB |

The Spark presets' sizes are measured (with optimizer state: [soak.md](soak.md),
`brain/research/fork.py`); the others are scaled by their trainable parameters (~11.5 GB a
billion). **On a 4 TB Spark, `spark-max` with the default policy fills the disk within the
first year**, and `spark-donor` comes close: choose a policy the disk holds, for example
`HBP_CHECKPOINT_HISTORY=7,8,all` (`spark-max`: 2.7 TB after a year, then +1.2 TB a year) or
`7,8,0` (15 brains: 1.5 TB, flat): `"checkpoint_history": "7,8,all"` in `~/.config/hbp/hbp.json`
under `spark`, then `./hbp up` (beside it: `"day_frames_keep"`, `"disk_floor_gb"`), and watch
`./hbp status`. The history stays home on a trip.

## The nightly backup

```bash
./hbp backup --schedule nightly --to me@nas.lan:/volume1/hbp   # once: makes its key, says how to let it in
./hbp up                                                       # starts its clock
./hbp backup --now                                             # one now (--full: compare every file)
./hbp status                                                   # nightly backup: last good backup: ...
./hbp restore --from me@nas.lan:/volume1/hbp --night 2027-01-14
./hbp backup --off                                             # no more (the nights there stay)
```

At 05:20 (the house's time; `--at`), after the night (it waits for a night that overran,
three hours at most), the `backup` container copies everything above marked "nightly
backup ✓" to `<PATH>/<night>/` on the machine you chose (`brain/backup.py`):

- **Home network only.** The machine must have a home address (one on the internet is
  refused). The container is on an internal network of its own whose one way out is the
  door's relay to that machine's ssh port; it has its own key (`~/.config/hbp/backup/key`),
  which you let in there once with `restrict` (and `from=` the Spark).
- **Incremental, with snapshots.** `rsync --link-dest` against the night before: a file that
  did not change is a hard link to it there, so 30 nights cost one full copy plus what
  changed each night: mostly a night's brain (the checkpoint is new every night), its frames
  and its new rows. For `spark-donor` about 30 × 40 GB + everything else ≈ 1.5-2 TB on the
  backup machine, plus the brain's history (which `rsync -H` keeps as one copy). Owners and
  modes are kept there in extended attributes (`--fake-super`): its account need not be
  root, and its disk must keep user xattrs (ext4, XFS, btrfs, ZFS do).
- **Checked.** rsync checks what it sends; then the files sent tonight and the whole record
  are compared again by checksum (every file on Sundays), a file written by the life during
  the copy is sent again, and the record's hash chain is walked on the backup's own copy.
  Only then is `.partial-<night>` renamed `<night>`: a folder named by a night is whole.
  The newest 30 whole nights are kept.
- **Said.** `~/.config/hbp/backup/status.json` holds the outcome; `./hbp status` prints
  `last good backup: <when>, <size> (the night of …, … new; 30 nights kept at …)`, and warns
  (status exits 1, `./hbp check` is red) when the last one failed or the last good one is
  older than 36 hours. The record gets a note when a backup fails, when it is stale, and
  when it works again. `history.jsonl` keeps a line a night.
- **Restored.** `./hbp restore --from USER@HOST:PATH --night DATE` (the newest without
  `--night`; the backup machine set here without `--from`), or from the console's Data, each
  night *Restore…*: on a new disk your settings and tokens first (with your own ssh to that
  machine), then, with nothing running but the door, each volume emptied and filled from that
  night as root, every file its owner back, but the keys a night never holds, which stay as this
  machine has them (no device is paired again). It refuses where a life lives already, unless
  `--force` (on the page: *replace it*, and the words `replace the life`): the life that is here
  is then replaced, **but never lost**. Before anything is replaced, each volume it replaces is
  copied aside and the copy checked file by file: into a Docker volume of its own beside it
  (`hbp_<volume>_replaced-<when>`), or, where Docker's disk has no room, into the folder for full
  backups (`hbp-replaced-<when>/`, tars the owner's alone); with room for neither, it refuses,
  before anything stops, and says how much it needs. The record's rows lived since the backup are
  sealed apart too (`~/.config/hbp/replaced/<when>/record-since.jsonl`, exactly as written,
  read-only, its SHA-256 and its last row's hash beside it). `./hbp moved` and the console's Data
  list each copy; only the owner removes one (`./hbp moved --remove-replaced <when>`). A
  withdrawal does not reach these copies: run it again on them, or remove them, once the life
  restored is as you want it. Then, as after any restore: run every withdrawal made since that night again,
  and re-baseline the anchors ([operations.md](operations.md), section 9); the page then offers
  *Start it*.

**The world on a machine of its own** (a world PC, or the world moved there: `./hbp move world`).
The main machine's nightly backup holds what is on its own disk; the world's volumes are on that
machine's. So that machine backs them up itself, every night, by the same rules: when the main
machine has a backup machine set, its agent link gives each machine the setting (the same backup
machine, a folder of its own there: `<PATH>/machine-<NAME>/<night>/`, the same time and nights),
and where the world lives, `./hbp up` there starts its `backup-machine` container
([deploy/compose.backup-machine.yaml](../deploy/compose.backup-machine.yaml)): `rsync` over ssh with
that machine's own key (made there; `./hbp up` there, and the console's Data, show the one line to let
it in on the backup machine, from that machine's address alone), only to a backup machine whose
every address is on the home network (there is no door there to relay it: the job checks, and
refuses, said as a failed night), unchanged files linked, each night checked, the last 30 kept.
Its outcome is in `~/.config/hbp/backup/status.json` there (`./hbp status` there), and its agent
reports it: the console's Data lists each such machine, its last good night, and any failure. With
the backup off on the main machine, it is off there too.

**Full backups, the keys included.** A night holds no key, by design: the backup machine is
another machine, and a month of nights stays there. So a night restored on a new machine has every
machine and device paired again. A full backup holds them: `./hbp backup --set-folder
/mnt/backup/hbp` once (a disk of yours, a NAS mounted on the main machine), then the console's *Full
backup now* (`./hbp backup --folder`): the life pauses at a quiet moment while each volume and your
whole settings folder (the console token, every machine's agent key, the backup's key) are written
there, `hbp-DATE/`, the owner's alone. Restored on a new machine (`./hbp restore DIR`, or the
console's *Restore…*), every other machine finds it by itself with the key it already has: nothing is
paired again ([setup.md](setup.md), "When the main machine is gone"). Keep that folder as you keep
the keys of the house: encrypted, at home, on a short rotation (a withdrawal does not reach it).

A backup is outside the forgetting until it ages out: a person who withdraws is still in
the nights made before, for 30 nights at most. Tell participants so.

## When the disk fills

Nothing above is deleted to make room, so the disk fills as the life lives. Two things
keep that from costing anything (`brain/diskspace.py`):

- **Warned well before.** `./hbp status` and `./hbp check` measure the disk the volumes are
  on each time they run (and the nightly backup each night), and say the free space, how
  fast it fills over the last days measured, and the days left at that rate; under 30 days
  they warn (and the record gets a note from the backup). Add disk, or move what is old off
  it to another machine; or choose a lighter checkpoint history.
- **Paused, never dropped.** Under `HBP_DISK_FLOOR_GB` (10 GB) free, or when a write fails
  for want of space, the life stops living: no tick is lived, so nothing new is made that
  could not be kept, and what it holds stays in memory. It says so in its log every ten
  minutes, and lives on by itself once there is room. Its saves refuse rather than
  half-write.

## What is still open

- **The sound it heard** is not kept as sound (only its words, and voices as views and
  prints; and short clips of the voices of the owner and of those who ticked them, above).
  Keeping all of it is a decision for the owner and the participants: about 140 MB a day as
  Opus at 16 kbps for a 20-hour day.
- **A world PC's household memories** are backed up by hand (`./hbp backup DIR` there);
  the nightly backup covers the Spark, and the world too where it runs on the same machine.
- **The night trainer's episodic ring** stops writing when full instead of archiving: what
  it would write is a trace of what it read and heard, which is kept; letting it write on
  would change what the night trains on.
- **The checkpoint history's size** on the Spark presets (above): with the default, plan
  disk for it, or choose a lighter policy.
