# Research: capture

What the living entity writes into the research record while it lives, the API
researchers use to run sessions against it, and how a session that asks not to be
learned from is kept out of its nights. The parts every research tool shares (the record,
the participants registry, the API's shape, what `learn: false` means) are fixed in
[contract.md](contract.md); this page documents what capture adds.

Code: `brain/research/capture.py` (the writer the life uses), `brain/research/service.py`
(the API routes), `brain/research/client.py` (the researcher's commands); the life writes
from `live_in_world.py` (`Living`), `run_life.py` and `talk.py`.

## Who writes the record

| Process | What it writes |
|---|---|
| `live_in_world.py` (real time) | everything below, from its first tick to `life.stop` |
| `run_life.py` | one record for the whole run: its infancy (`life.start`/`life.stop` with `stage: "growing"`, a `night` row for each accelerated night, the self-change gate's decisions), then real time exactly as `live_in_world.py` |
| `talk.py` | its own conversation: `heard`/`said`, its inside after each turn, the measures it runs, its tools and the gate |
| a fork (`brain/research/targets.py`, `ForkLife`) | the forked life, exactly as `live_in_world.py`, into its experiment's record (`experiments/<id>/research/`), never the life's (`protocols.md`) |

One process writes a record. A life that cannot open its record (another process holds
it) **refuses to start** and says why: a research life that silently records nothing is
worse than one that does not run. `talk.py` is the other way round: while a life writes
the record, the conversation goes on unrecorded and says so (give it its own
`--research-root` to record it elsewhere). Not recorded: `live_in_world.py --accelerated`
(headless training) and `night.py` (a brain that does not live in a world).

Recording never stops the life: a row that cannot be written (a full disk) is reported
once a minute in the log, counted (`life.stop`'s `failures`), and skipped.

**Welfare.** The life attaches the welfare rules (`brain/research/welfare.py`,
`governance.md`) to its record as soon as it is open (`open_research`, and so
`run_life.py`'s record too; one monitor per record): every `state` row passes through
them. A mistake in `research/welfare.toml` stops the start, said plainly. The rules'
actions (a `welfare` row, an alert, ending the open sessions with reason `welfare`) go
through the record alone and never take the life's lock: a record listener runs inside
the record's lock while the tick holds the life's lock. So a session a welfare rule ends
is noticed by the life at its next tick or turn (`Living._learning_now`), which then
switches back what may be learned from, as when a session ends through the API.
`talk.py` attaches the same rules when it holds the record (its `open_research`): its
inside after each turn is a `state` row like the life's, so sustained pain or distress in
a conversation ends the open sessions (reason `welfare`) and starts the welfare pause
there too, and a mistake in `welfare.toml` stops it before it starts. While a life holds
the record, the life's own rules are the ones watching.

## The record's writer process

On the Spark set up with `deploy/accounts.sh` (`docs/setup-without-containers.md`, step 5; the owner's
decision on `docs/security-review.md` H1 and M8) the life does not write the record
itself. It runs as `hbp-life`; the record (`/srv/hbp/research`) belongs to `hbp-record`,
whose one process, `python -m brain.research.recorder` (`hbp-record.service`), writes it.
The life's units set `HBP_RECORD_SOCKET=/run/hbp-record/record.sock` (or give
`--research-socket PATH`), and the life writes through a `RemoteRecord`
(`brain/research/recorder.py`): the same calls as the record's (`event`, `begin`, `end`,
`mark`, `note`, the open sessions, the pause, whether learning is on), each a request on
a Unix socket.

* **Who may write** is the peer's account, read from the socket by the kernel
  (`SO_PEERCRED`): the life's account writes; the owner's also lifts the welfare pause
  (`python -m brain.research.recorder resume --reason TEXT`, as the owner on the Spark;
  `python -m brain.research resume` without `--life` does the same with
  `HBP_RECORD_SOCKET` set); any other account is refused before a byte of it is read. The
  life cannot write the writer's own rows (`record.open`, `day.begin`, sessions other than
  through `begin`/`end`, `welfare`, `welfare.resume`, `welfare.lifted`, `forget`) nor
  choose a row's time. Whether its night's `report` lifts the welfare pause is the writer's
  to judge, by its own clock (`--night-window`, `$HBP_NIGHT_WINDOW`; default 01:00-05:00 in
  the house's time).
  Through the life's research API, `resume` answers 423 with how the owner lifts it.
* **Welfare runs in the writer**, attached to the record there (`/etc/hbp/welfare.toml`,
  else the defaults): every `state` row passes through the rules whoever wrote it; their
  `welfare` rows, alerts (`alerts.jsonl`) and the sessions they end are the writer's; and
  `begin` is refused there while the pause holds. Every reply carries the writer's view
  (the open sessions, the pause, whether learning is on) and the rows the request wrote,
  consequences included, so the life's `_learning_now` and its listeners see a session a
  welfare rule ended on its very next tick, as before. `Living.welfare` is None: the
  monitor is not in the life.
* **The connection is named in the record**: its first write is preceded by a
  `record.open` row with the peer's pid and uid (from the socket), `"via": "recorder"`,
  its role and the provenance it reported.
* **The life's `--research-root`** is then its own folder (`research/` beside its
  checkpoints) and holds only the research API's token (the same token as the record's
  `.token`, which `accounts.sh` copies there). The life reads nothing of the record: the
  sessions and the alerts its API serves come from the writer.
* **Readers** (analysis, the research page, reports, exports, `verify`) read the files as
  before: a record folder that is setgid (2750, group `hbp-research`) makes the writer
  share every file with the group (0640, `record.shared_with_group`); otherwise
  everything stays owner-only.
* **A writer that does not answer**: the life refuses to start, as with a record it
  cannot open; once living, a request that the writer does not answer is a row not
  written (counted by kind, and said in the life's log at least once a minute for each
  kind) and the next request connects again.
* **A connection the writer closed, and never a row twice.** The writer closes a
  connection idle for an hour. The next request finds it closed and connects again
  first; a request whose send fails because the connection was already closed (EPIPE,
  ECONNRESET) is sent once more on a new one: the writer had read none of it. A row
  (`event`, `mark`, `note`) carries an id, random, that the writer keeps in the row
  (`request`, outside the hash, as the salts are) and checks: when the request went and
  its answer never came (the writer died mid-request), the client sends it once more, and
  the writer answers with the row it already wrote instead of writing it again, also after
  it was started again (it reads the ids back from the end of the record). Other requests
  whose answer was lost (`begin`, `end`) are not sent again: they raise, saying they may
  have been carried out. The chain never gets a row twice.

Each day `hbp-anchor.timer` appends the record's newest `{seq, hash, t, day}` to a log on
another machine (`brain/research/anchor.py`), and `python -m brain.research.anchor check`
checks the chain through every anchor: a rewrite since one is reported plainly.

## Checking the chain: routine and whole

The whole walk reads and hashes every row of the life, about 22 µs a row: at the Spark's
~0.9 million rows a day, about two hours after a year (`docs/soak.md`, finding C). So the
routine checks do not walk what is already verified (`brain/research/verified.py`):

* **The verified prefix** (`research/verified.jsonl`, beside the local anchors) holds one
  entry per closed day: its size, the SHA-256 of its bytes, its rows, its first seq, its link
  to the day before and its last hash. Each daily anchor also carries the hash of the
  prefix's newest entry (`"verified"`), and an entry counts only as far as an anchor vouches
  for it (`docs/security-review.md`, M8, says why and what it catches).
* **A routine check** confirms each closed day the anchored prefix holds by its digest
  (hashing runs at about 1 GB/s, against about 25 MB/s for reading rows) and walks row by
  row only the rest: today's file, and yesterday's until the next anchor. It is what each
  anchor push and check, `analysis.load` and the research page, `python -m brain.research
  verify`, governance's checks after forgetting, the writer as it starts, and `system_check`
  do. Without an anchored prefix (a new record, or one never anchored) it is the whole walk.
  The research page keeps each closed day's digest by the file's identity (device, inode,
  size, modification and change times), so it hashes a closed day again only when that file
  changed.
* **The checks of forgetting** (`governance.verify_redactions`, and `system_check`'s
  withdrawals) read only forget rows, notes and the rows that hold a redacted copy. Each
  entry of the prefix keeps where those rows are in its day (`indexed`), so in a closed day
  confirmed by its digest they are read there and nowhere else (`verified.read_indexed`). A
  copy changed in a closed day changes its digest, and the day is read row by row again; when
  the chain does not verify, they read every row, as before. An entry made before there was
  an index has none: that day is read whole for them.
* **The push** adds an entry for each day it walked that has closed since, and commits to
  the prefix in its anchor. **Forgetting** rewrites closed days: the writer walks each again,
  adds an entry for its new bytes, and says so in a `record.verified` row; those days are
  walked row by row until the next push.
* **The whole walk** stays: `python -m brain.research verify --full`,
  `python -m brain.research.anchor check --full` (and `push --full`), and `record.verify(root)`
  itself, unchanged. `hbp-verify.timer` runs `anchor check --full` each Sunday at 07:20, as
  `hbp-record` at idle priority, keeps its result in the prefix (a `full` entry), and
  `system_check` warns when the last is more than 8 days old.

Measured on a synthetic record of 1,000,011 rows over ten days (made with the record's own
API: an `action` row a tick, a `world` row on most ticks, a `state` row every third, some
words; 630 MB), on this repository's shared 4-core machine:

| | before | after |
|---|---|---|
| `verify` (the whole walk) | 24.8 s | 23.7-31.6 s (the same code path; the machine's load varies) |
| `anchor push` | 35.3-35.9 s (two walks) | 31.2 s the first time (no prefix yet: the whole walk), then 2.1 s |
| `anchor check` | 26.3 s | 1.8 s |
| `analysis.check` (each report, export and page refresh) | 25.2 s | 2.0 s |
| `anchor check --full` | | 33.5 s |

The routine check's 2 s are 0.6 s of hashing the nine closed days (566 MB, 930 MB/s) and
1.6 s of walking the last day's 62,000 rows (25 µs a row). On the Spark, after a year (~180
GB, ~330 million rows), a routine check is about 3 minutes of hashing and half a minute of
rows, against two hours.

## Flags

The life (`live_in_world.py`, `run_life.py`) and `talk.py` take:

| Flag | Default | |
|---|---|---|
| `--research-root PATH` | `research/` beside the checkpoints' folder (`checkpoints/life.pt` -> `research/`), as `docs/setup.md` runs it | the record's folder; with `--research-socket`, the life's own folder for the API's token |
| `--research-socket PATH` | `$HBP_RECORD_SOCKET` (the system units set `/run/hbp-record/record.sock`); unset: none | the record's writer process: rows go there instead of into `--research-root` |
| `--research-state-hz HZ` | `1.0` | how many times a second of real time its inside is sampled (`state` rows); `0`: never |
| `--research-max-session-hours H` | `12` | a research session open this long is ended (reason `timeout`), whoever began it; `0`: no longest. Its night ends every open session anyway (below) |
| `--no-research` | | no record |

`talk.py` also takes `--who NAME` (default `you`): who is typing, as the record (and its
memory) knows them. Options made by hand without `research_root` (tests, scripts that
build a `SimpleNamespace`) record nothing; the command line records by default.

## What is captured

Rows are as `record.py` defines them (`seq`, `t`, `day`, `kind`, `who`, `tick`, `session`,
`data`, the chain). `who` is a person's name as the world knows them, `entity` for the
entity, `""` for the system. `tick` is the world's tick of the observation the row is
about. Fields marked **+** are added by capture (readers must accept fields they do not
know, as the contract says); the rest are the contract's.

**`life.start` / `life.stop`** — `name`, `world`, `preset`, `modalities`, `provenance`
(code commit, dirty tree, checkpoint fingerprint) **+** `stage` (`growing` | `realtime`),
`days`; `talk.py`: `world: "terminal"`, **+** `via: "talk.py"`. `life.stop`: **+**
`reason`, `ticks`, `latency` (ms per tick: whole, world, brain), `nights`, `failures`;
`turns` (`talk.py`).

**`heard`** — every line it heard on a tick, except its own voice heard back (that is in
`said`): `text`, `speaker`, `media` (true for a film's line: `world.api.MEDIA_SPEAKERS`;
such a row has no `who`), `distance`, `loudness` **+** `bearing`; **+** `night` (the
night's state, for a line that reached it while the night's routine had its body and the
brain was not perceiving); **+** `via` (`page` for the page's `/api/say` and microphone,
`terminal` for `talk.py`) for words that reached it outside the world; **+** `source`
(where the words came from, when the world says: `typed`, a person typed them; `speech`,
a person's voice recognised by the ASR host; `household`, the household's people;
`world`, a film, a scripted line or another being; `talk.py`'s lines are `typed`; the
page's are `typed` from `/api/say` and its socket's `say`, and `speech` from its
microphone; a robot body's words are `speech`, from its own recogniser (ROS 2
`speech/text`) or the bridge's transcriber, unless the transcriber said otherwise);
**+** `confidence` (for speech, how sure the recogniser was, 0..1: the ASR host's formula,
in `world/asr_host.py`; the page's borrowed ear gives the same, its learned ear the mean
probability of the symbols it chose; none from a robot's recogniser); **+** `ear` (the
page's microphone only: `whisper` or `learned`, which ear heard it). A row the world gave
neither has neither. A fork's rows hold the same, with a
record of its own or without (`targets.ForkLife`).

**`said`** — `text`, `kind`, `to`:

* `kind: "reply"` — the Mind's answer, `to` whom **+** `answers` (the `seq` of the `heard`
  row it answers), `deliberation` (`[{action, p, confidence: [before, after]}]`, what it
  did before answering), `confidence`, `policy` (the self's policy over its actions when
  it chose to answer: `{attend, recall, consult, think, ask, report, ...: p}`),
  `aloud_chars` (when the words said aloud were the reply cut to 200 characters), `via`,
  `question` (whether the reply was a question, by its form);
* `kind: "thought"` — each thought it had while deciding (its inner speech);
* **+** `kind: "draft"` — its own words, when a borrowed voice then worded the reply
  differently (what it would have said itself);
* `kind: "speech"` — words its motor cortex chose to say that were not a reply **+**
  `question` (whether they were a question, by their form) and `confidence` (how sure it
  was when it said them: its metacognition's, as the `state` rows hold it).

`question` and `confidence` are what **asking by confidence** reads
(`brain/research/asking.py`, `python -m brain.research.asking`): how often it asks when it is
unsure (confidence below 0.5) against when it is sure, per hundred `state` rows of each. It is a
measure of its life with the household (`docs/research/household.md`), read by people; nothing
trains on it.

**`action`** — every tick it decided: `verb`, `target`, `move` (`[forward, strafe]`),
`turn`, `guided` **+** `look` (`[yaw, pitch]`), `own` (`{verb}`: the verb it chose itself,
when a caregiver's hand was sent instead — not its target, which can be a person and is
sealed only in `target`), `by: "night"` (the night's routine: to bed, waking; recorded
only when it does something, not each tick it rests), `by: "errand"` (a step of
something it chose to help with, carried out by its skills: `docs/friendship.md`).

**`request`** — friendship (`docs/friendship.md`). A label, for the research record only:
a line said to it that looks like a request (`Living._label_request`, `requests.detect`).
Nothing in its brain reads it. `direction` is `"asked"`; `who` is the asker. The row holds
`text` (their words), `kind`, `action`, `thing`, `reply` (what it said back, in its own words,
`""` for nothing), `silent`, `label_only` (true) and `answers` (the `heard` row).

What it then did is in its `action` rows. Older records also hold the choices a hand-made
appraisal used to make for it (`choice`, `reason`, `because`, `values`, `probabilities`,
`kept_later`, `proposed`, `done`). Nothing makes those now, and the analysis no longer reads them.

`brain.research.analysis.request_table` counts, per person, what it said back and what it
then did.

**`world`** — `text`, `kind`: `kind: "event"` for each event its observation reports
("you picked up the cup"); `kind: "media"` when what it watches, reads or listens to
changes **+** `media` (`[{source, title}]`).

**`state`** — sampled `--research-state-hz` times a second of real time, from what the
tick computed (no extra forward pass):

| Field | From |
|---|---|
| `needs` | the body's needs, 0 satisfied .. 1 (`hunger`, `fatigue`, `cold`, `heat`, `pain`, `injury`) |
| `interoception` | every channel of the self's interoceptive state (`brain/selfhood/interoception.py`: `surprise`, `learning_progress`, `confidence`, `familiarity`, `control`, the drives, `disturbance`, the body's channels, ...) |
| `valence`, `arousal`, `confidence`, `disturbance` | the same state's channels, as the contract names them |
| `policy` | the motor cortex's distribution it sampled this tick's action from: `{verb: p}` over `world.api.VERBS` (sums to 1) and `speak: p` |
| `regions` | each region's activity on that tick: the mean absolute value of what the region and its direct parts output during the tick's forward passes — raw, not normalised as `/mind` draws it; absent when nothing ran the brain |
| `compass` | a body's inner compass (`entorhinal`), read part by part on that tick (`Compass.readings`): the head-direction ring's `heading` (degrees) and `heading_certainty`; path integration's `x`, `y` (metres); both in its own frame, where its life began, never its world's; how much it is `at_known_place`, how many `places` and `goals` it knows, its `way_back` push, the `gain` and `stride` it learned of its own moves, the parts `silenced`; absent when nothing ran the brain |
| `asleep`, `night`, `place`, `posture`, `holding` | the body; the night's state (`awake`, `bedtime`, `sleeping`, `waking`); the place its life memory says it is in |
| **+** `body` | the world body's felt channels (`energy`, `rest`, `warmth`, `pain`, `health`) |
| **+** `value`, `agency` | the motor critic's value of the moment; the agency its cerebellum felt for its last action |
| **+** `learning` | whether what it lives now may be learned from (false inside a `learn: false` session) |
| **+** `bonds`, `felt_for_others` | its bonds by the names it knows: `{name: {warmth, trust, familiarity, hurt, care}}` for the closest and most familiar dozen (sealed, forgettable: `record.MAY_NAME`); how the people it cares about seem to feel, care-weighted (`docs/friendship.md`) |

While the night's routine has its body, a `state` row holds only the body's part (needs,
body, asleep, night, place, posture, holding): the brain is not running. In `talk.py` a
`state` row (after a turn) holds the interoceptive part, the self's `policy` and `regions`.

**`night`** — `phase`, `summary`, `kept`, `provenance`:

* `phase: "bedtime" | "sleeping" | "waking" | "awake"` **+** `from` — each change of the
  night's state;
* `phase: "begin"` **+** `held_back` (`{ticks, turns, journal, journal_bytes}`: what the
  night will not learn from — see below);
* `phase: "day"` — the day learning checked before any phase trains: `summary`, `kept` (did a
  group's delta stay) **+** `report`: `kept` and `dropped` (the groups), `why` (each group's
  reason), `errors` (each group's held-out error `with` and `without` the delta, and its
  `moments`), `delta`, `limit`, `steps`, `moments`, `reverted`, `bounded`, `mode`; an accelerated
  day's **+** `accelerated: true`, `accelerated_day`;
* `phase: "fast"` — what the day connected, decided right after (`brain/plasticity.py`): `summary`,
  `kept` (did a trace become a pathway) **+** `report`: `kept` and `let_go` (the traces), `traces`
  (each one's `errors`: its held-out error `with` it, `without` it and by `chance`, and its
  `moments`; `why`, `norm`, `writes`, `tag`, `reverted`, `gate`, `tentative`, `evidence` for a
  tentative one, and `consolidated`: `kind` exact or distilled, with the `residual` of a
  distillation), `opened` (the tentative pathways the day opened), `moments`, `reverted`, `cost`
  (its bytes and the seconds a moment took), `continuity` (the battery's verdict on the
  consolidation, or why it was not judged);
* one row per phase as it ends (`relive`, `diary`, `consolidate`, `practice`, `connect`,
  `tune`, `improve`, `grow`): `summary`, `kept` **+** `minutes`, `budget`, `report` (the
  phase's numbers), `cut_short` (what its time cut short, in words: an improve survey's
  items per family, a day not wholly relived; absent when nothing was), `late: true` for a
  phase the night left behind, whose row comes when it ends (docs/night.md, "Ending on
  time");
* `phase: "report"` after the morning's save: `summary` (the whole night), `kept` (did
  anything kept change the brain), `provenance` (of the checkpoint it saved) **+** `saved`,
  `window`, `began`, `ended`, `phases` (each with its `cut_short`), `cut_short` (the phases
  whose work was cut short), `abandoned` (the phase left behind still running when the
  night had to end, or null: then nothing of that night was saved); an accelerated night
  (`run_life.py`) **+** `accelerated: true`, `day`. A night that ended without its report
  (it failed) gets a `report` row saying so, and one the body woke from with the night
  still running (its window closed) a `report` row with `abandoned: "the night"`.

**`selfchange`** — every decision the self-change gate records: `id`, `status`
(`refused`, `failed`, `new` (waiting for the owner), `applied`, `undone`), `files`,
`reason` **+** `detail`, `commit`. The gate is protected; it is not edited — the life
observes its record keeper on the one instance it makes.

**`day`** — its day learning ([brain-anatomy.md](../brain-anatomy.md#day-learning),
`brain/day_learning.py`), written as the entity's: `event: "steps"` every 100 day steps —
`steps` and `moments` today, `losses` (the cerebellum's mean prediction error and the critic's
smooth L1 of dopamine's error over the steps since the last row), `delta` (each group's change
as a share of the norm of the night's weights) and its `limit`, `reverted` (steps not taken on
NaN or Inf), `bounded` (steps projected back inside the limit), `deferred` (stages that waited
for a tick with room), `held_out` (moments kept for the night's check), `seconds` (each stage
here); `event: "frozen"` / `"thawed"` with the `reason` (`research`, `protocol`, `fork`, `owner`);
`event: "reverted"` with `what` was not finite. An accelerated day's rows **+** `accelerated:
true`. The night's check is a `night` row, `phase: "day"` (below).

**`fast`** — its fast connections by day ([brain-anatomy.md](../brain-anatomy.md#fast-connections-by-day-kept-by-sleep)),
written as the entity's: `event: "opened"` when a tentative pathway opens on the day's co-activity
(`pathway`, `evidence`: its co-variation over chance, `moment`), `event: "broken"` when three writes
in a day were not finite (`why`). The night's decision is a `night` row, `phase: "fast"` (above).
A thought its mind wandered to is a `said` row of kind `thought`.

**`advice`** — every consultation of its advisor ([advisor.md](../advisor.md)), one row each,
written by the life when the answer (or its failure) is taken in: `advisor`, `asked` (when it
was asked), `answered`, `seconds` (wall time: the world never waited for it), `text` (the
question it asked: sealed, as every person's words), `reply` (the answer: sealed), `chars`,
`reason` (why it did not answer: busy, slow, down; sealed), `tokens` (`read`, `written`, as
its server counted them), `model`. A question still under way when the life closes is
written as unanswered, never left out.

**`code_writer`** — every exchange with the writer of its code changes
(`world/code_relay.py`, [self-change.md](../self-change.md#who-writes-its-code-changes)), written
by the code relay's account, which may write these rows and nothing else (the life may not
write them): `op` (`choose`, `write`, or `check`, your key check), `night`, `refused`, `code`,
`reason` (sealed), `by` (`relay`: refused on the Spark before anything left; `gateway PC`: asked;
`owner`: your check), `paths` (the files sent), `answered` (the files that came back),
`removed` (names, emails and phones stripped before it left, how many of each, never what),
`model` (yours), `served_by`, `usage` (`input_tokens`, `output_tokens`,
`cache_read_input_tokens`, `cache_creation_input_tokens`), `tonight` (the night's use after
it), `stop_reason`, `category` (a declined answer's), `summary` (sealed), `seconds`, and
`exchange` (sealed: `{"request": what left the house, "answer": the files that came back}`).
A refusal on the Spark keeps no `exchange`; a day's refusals are capped at 50 rows. Every
exchange is one row: the relay gives the life no answer whose row the writer did not take.
The key is never in a row.

**`tool`** — `name`, `ok`, `approved_by` **+** `event`: by day `used` (every call, with
`seconds`, `timed_out`, `error`), `written`, `approved` (`approved_by` `owner` or `self`,
`network`), `rejected`; at night, from what the toolbox saved (`when: "night"`): `written`,
`approved`, `rewritten`.

**`measure`** — `name`, `result` **+** `text`: the measures run where it lives —
`embodied` (the life's `/embodied`; `talk.py`), `aware`, `practice`, `selfother`,
`memory` (`talk.py`). `result` keeps only the numbers (and true/false) of what was found;
what the measure printed is in `text`.

**`session.begin` / `session.end` / `marker` / `note`** — through the API (below). A
`session.end` no person wrote has `who` empty and one of three reasons: `night` (its night
ended the session, below), `timeout` (open longer than `--research-max-session-hours`) or
`welfare` (a welfare rule, `governance.md`).

### People's words stay forgettable

`erase` forgets a person by their row's sealed fields (`record.PERSONAL`: `text`,
`speaker`, `to`, `label`, `note`, `name`, ... and `who`). Capture never copies anyone's
words or name into another field: a reply cut short to be said aloud is recorded by its
length (`aloud_chars`), not as a second copy; a measure's printout goes in `text`, never
in `result`; a guided action's own choice keeps its verb, not its target; the owner's name
is not in `life.start`. Tool errors and the gate's reasons
are the entity's and the gate's own words.

## The research API

On the life's page server (`--port`), exactly as [contract.md](contract.md) section 3:
`GET /api/research/head`, `GET|POST /api/research/sessions`,
`POST /api/research/sessions/<id>/end`, `POST /api/research/markers`,
`POST /api/research/notes`, `GET /api/research/state`, `POST /api/research/rows` (a
protocol's rows, through `brain.research.rows.accept`), `GET /api/research/alerts`,
`POST /api/research/resume` and `POST /api/research/save` (a fork asks the life to save
before it is copied; `Living` hands its `save` to its capture as `save_life`).

* **The token** is `research/.token`: made at the life's first start, owner-only (0600;
  made owner-only again if someone loosened it), and reused after
  (`world.hosting.owner_token`, as the owner's other token files). Give each researcher a
  copy, owner-only on their PC too (`scp spark:human-brain-project/research/.token
  ~/hbp/research.token && chmod 600 ~/hbp/research.token`; under the life's own account
  the record's copy is `/srv/hbp/research/.token`). `talk.py` makes none: it serves no API.
* **Every call** needs `Authorization: Bearer <token>` (compared in constant time); 401
  without it.
* **The home network only** (`world/home_network.py`: private, loopback, link-local and
  the owner's overlay addresses, 100.64.0.0/10). The address checked is the connection's
  own, never a header a client could write; a caller off the home network gets 403
  before its token is looked at. Nothing here reaches out: the API only answers.
* Bodies are JSON objects: `title` (sessions) and `label` / `text` (markers / notes) are
  required; `learn` and `live` must be a literal `true` or `false`; `participants` is
  `[{"name", "role"}]`; `who` (optional) is who did it; `meta` (optional, an object such
  as `{"blind": true}`) is passed to `ResearchRecord.begin(meta=...)` and kept in the
  session's file. Fields the API does not know are ignored. 400 for a malformed field,
  404 for a session that is not open.
* **The welfare pause.** After a welfare rule ended sessions (sustained pain or distress),
  beginning a session answers 423 with the reason in words until the entity's next night,
  or until the owner lifts it: `POST /api/research/resume` with a `reason`, answered only on
  the life's own machine (loopback; 403 elsewhere, 409 when nothing is paused), writes a
  `welfare.resume` row. The night counts as the record's writer sees it: the night's first
  `report` row arriving inside the night (01:00-05:00 in the house's time) by the writer's
  own clock, which then writes a `welfare.lifted` row; a report at another hour lifts
  nothing, and a note says so (`record.py`, "The night that lifts it"). The pause is read
  from the writer's own rows, so a restart keeps it.
* **Participants** are checked against `research/participants.json` when it exists: one
  who withdrew is refused (403), by pseudonym or by the salted digest the registry keeps
  of their name, and the answer says they withdrew and come back only by consenting
  again; so is one of the household named by a registered person's name, or the other
  way round (`governance.md`, "Participants"). A name the registry does not have may take
  part, with a `note` row in the session saying so.
* **Ending a session**: `reason` is the person's own words. `night`, `timeout` and
  `welfare` are refused (400): they say that no person ended it (below, and the welfare
  rules).
* `GET /api/research/alerts?n=20`: `{"alerts": the welfare monitor's newest alerts,
  "paused": the pause or null}`.
* `POST /api/research/rows` takes only `scenario`, `measure`, `protocol.step`,
  `perturbation`, `experiment`, `household`, `prereg` and `coding` (`rows.py`); any other
  kind is 400.
* Rows come back without their salts (the salts never leave the record: they are what
  makes forgotten words unrecoverable). `state` is the newest `state` row, or `{}`.
* Beginning or ending a session takes the life's lock, so what may be learned from
  switches between two ticks and two turns.

The researcher's commands (`python -m brain.research`, beside `verify|sessions|head`):

```bash
LIFE="--life http://spark:8080 --token-file ~/.hbp/research-token --who Anna"
python -m brain.research begin $LIFE --title "first visit" --protocol greeting-v1 \
    --participant Anna:researcher --no-learn          # prints the session's id
python -m brain.research mark  $LIFE "it turned to look" --note "after the door"
python -m brain.research note  $LIFE "the television was on"
python -m brain.research state $LIFE                  # its newest sampled inside
python -m brain.research alerts $LIFE                 # the newest welfare alerts; paused or not
python -m brain.research end   $LIFE s-20270105-140200-a1b2 --reason "done"
# the owner, on the Spark itself: lift the welfare pause before its next night
python -m brain.research resume --life http://127.0.0.1:8080 --reason "I sat with it; it is calm"
```

The address must be on the home network and is reached with no proxy and no redirect
(`brain/research/client.py`: one client for these commands and for protocols' live mode
and the daily battery). The token is `--token-file`, else `$RESEARCH_TOKEN`, else
`<root>/.token`. `$RESEARCH_LIFE` can stand for `--life`. Without `--life`,
`begin|end|mark|note|resume|alerts` work on the record at `--root` directly — for when no
life is running (a session prepared before a `talk.py` conversation); while a life holds
the record they refuse and say to use `--life`. Directly, `begin` keeps the same rules as
the API: refused while the welfare pause holds, and for a participant who withdrew.

## `learn: false`

A session begun with `"learn": false` asks that the night not learn from what happens
while it is open ([contract.md](contract.md) section 4). The life keeps to that for every
way the day reaches the night:

| What the night learns from | How it is kept out |
|---|---|
| **the relived day** (`relive`: the Recorder's stretches, trained through the world step) | no tick goes to the Recorder while learning is off. At each switch the stretch in progress is dropped (shorter than a stretch, it can be neither closed nor trained) and the next one starts fresh, so memory is not carried across the gap (`Recorder.gap`). |
| **the journal** (`consolidate`, `tune`, `connect`, `improve`, `practice`'s told family; and a full training run) | what it is told (`Mind._learn`) and its naming go to `journal.txt.unlearned` beside the journal instead. Not a text file, so neither the night nor a training run ever reads it; it is kept, so its owner can decide later. |
| **practice drawn from its conversation** (`practice` and `improve` make questions from the transcript in `--state`) | at night the life writes `<state>.learnable`, the state without the turns spoken inside any `learn: false` session (by their timestamps against the sessions' spans), and gives that to `practice` and `improve`. |
| **the policy, by day** | while learning is off the every-fourth-turn policy update is skipped, for turns in the world (`Living._learn_from_turns`) as for turns on the page (and `talk.py`'s), and the Mind's queued policy rewards are dropped at each switch, so no turn inside the session trains it; `talk.py`'s `/practice` and `/selfother` are not logged for the night's calibration. |

What was lived is still **recorded** (every row, with the session's id) and
**remembered**: its life memory (lifelog, people, the diary written from them), episodic
memory, the transcript in its state, its autobiography and its name all keep it. The
night's `begin` row says what it held back (`held_back`: ticks not relived, turns not
practised, the held journal and its size); `state` rows carry `learning`.

A session left open across a restart still applies: the record reloads open sessions,
and the life starts with learning off. Several sessions may overlap; learning is off
while any open one asked for it.

**No session outlives its night.** A session nobody ended (a browser closed, an `end`
forgotten) would otherwise stay open for ever: every row would carry its id, and, had it
asked not to be learned from, nothing would be learned from again (`docs/soak.md`, K). So
the life ends them itself, with a `session.end` row whose `who` is empty and whose reason
says why:

| When | Which sessions | Reason |
|---|---|---|
| its night begins (bedtime, 01:00 by default; `--window`), before the night learns | every open one | `night` |
| it wakes (the night's routine gives its body back) | every open one: begun while it slept | `night` |
| once a minute, and when the life starts | open longer than `--research-max-session-hours` (12 h by default) | `timeout` |
| when the life starts | one a night came for while no life was running (its night could not end it) | `night` |

Learning comes back on at once (the night's own relive, practice and improve still
leave out what was lived while the session was open: its span ends where it was ended).
A protocol running live in such a session stops, as for any session ended from outside
(`protocols.md`). Researchers see it: the analysis's `sessions` table has `ended_by`
(`night`, `timeout` or `welfare`; empty when a person ended it), and the research page
and the session's report say "ended by the night". To go on watching after it woke,
begin a new session. `talk.py` has no night: it ends a session open too long, at its
start and before each turn. A fork has no night either (`protocols.md`), only the
longest session.

**Limits, plainly.** The boundary is time. A line heard after the session ended —
someone answering, a moment later, what it said inside — is learnable. The ticks of the
stretch in progress when learning switches off (fewer than `sequence_length`) are lost to
learning, not kept. The diary is memory, not learning, and is written from the whole
day, the session included.

## Cost

Measured with `scripts/measure_capture_cost.py` on this repository's 4-core CPU
container (shared with other test runs), with the tests' tiny embodied brain living as
fast as it can (`--fast`), 300 ticks after 20 of warm-up, five repeats per setting in
alternating order, after a discarded warm-up run. "Writer" is the time spent inside the
record's writer per tick, measured directly (making, hashing, writing and syncing rows):

| World | not recording | recording, state 1 Hz | recording, state every tick | writer, state 1 Hz | writer, state every tick |
|---|---|---|---|---|---|
| reference (`world.World`, `--world inprocess`) | 52.5 ticks/s (19.0 ms) | 54.1 ticks/s (18.5 ms) | 53.1 ticks/s (18.8 ms) | **0.30 ms/tick** | 0.55 ms/tick |
| fake (`FakeWorld`, Ada talking) | 32.2 ticks/s (31.0 ms) | 31.7 ticks/s (31.6 ms) | 28.3 ticks/s (35.4 ms) | **0.42 ms/tick** | 0.72 ms/tick |

Rows per tick: in the reference world `action` 1.00, `said` 0.13, `world` 0.48 (nobody
spoke near it); in the fake room `action` 1.00, `heard` 0.25, `said` 0.44, `world` 0.41.
An earlier identical run put the 1 Hz medians at +1.3 ms (reference) and +3.4 ms (fake)
over not recording, and this one at -0.5 ms and +0.6 ms: the swing between runs is
larger than the cost. "Every tick" adds the region hooks' measuring (one
`mean(|x|)` per hooked module) on every tick, the most a tick can pay.

Ticks per second on that machine vary more from run to run (±20%) than recording costs,
so the medians above bound the cost rather than pin it; the writer's own time is the
direct measure. A life in real time ticks every 200 ms, so recording takes well under 1%
of its tick; on the Spark the brain's part of a tick is larger and the writer's the same,
so the share is smaller still.

**Size.** At 1 Hz state, a real-time hour of life writes **18 MB** in the reference
world and **24 MB** in the fake room, where someone talks with it (0.43-0.58 GB a day). Most of a row is the
chain (`prev` and `hash`, 64 hex characters each, and a salt per sealed field): an
`action` row is ~420 bytes of which ~110 are its data (~465 once `target` is a sealed
field, as the record now has it: about 0.8 MB more an hour); a `state` row ~1.8 kB (the 21-verb
policy, ~25 interoceptive channels and ~16 regions). Day files are plain JSON lines;
`gzip -9` shrinks one about 5x (a fake-room day file here: 78 kB to 16 kB), but
`record.rows` and `verify` read only `.jsonl`, so a compressed day has to be unpacked to
be read.

**Compressing closed days: measured, not done.** On a 62.7 MB day of the synthetic record
above, `gzip -1` gives 18.8 MB (3.3x) in 0.5 s, `-6` 15.6 MB (4.0x) in 1.5 s, `-9` 15.3 MB
in 3.2 s; unpacking takes 0.22-0.28 s. Hashing the packed file would take a quarter of the
time (0.015 s against 0.058 s), so a routine check after a year would hash ~45 GB instead of
~180 GB; reading every row from a packed day took 1.05 s against 0.64 s (+60% on reading,
about +18% on the whole walk). It would save ~135 GB a year on the Spark. It is not done:
every reader of `days/*.jsonl` would have to read it (rows, the pause, analysis, replay,
exports, a fork's copy, the writer's resume and deposit), forgetting would have to unpack,
rewrite and pack each day it touches, and governance's scan for a forgotten name reads the
files' bytes, where a packed day hides it. A disk that compresses (btrfs or ZFS with zstd)
gets most of the space without any of that.

## Tests

`tests/test_research_capture.py`: a life in the fake world writes every kind above and the
chain verifies; state is sampled at the rate asked, with the region hooks measuring only
then; a film's lines are `media: true` and never answered; a heard line keeps its
`source` and `confidence`, and one without them is written as before; the page's typed lines
are `typed` and its microphone's `speech`, with the ear's confidence and name; the borrowed
ear's confidence is the ASR host's; a life refuses a record
another process writes; the API refuses without the token, with a wrong one, from a public
address and from a name, accepts from loopback and the home network, and the sessions,
markers and notes it took are in the record; the command line runs a session against a
live server, and writes the record itself when no life does; a `learn: false` session's
ticks are not relived while a `learn: true` session's are, its journal lines and naming go
aside, its turns are not practised, and the night's `relive` relives exactly the rest; a
session left open across a restart still holds; a night writes `begin`, each phase and its
report with provenance; transitions and resting ticks are recorded; the gate and the tools
are recorded; a measure keeps numbers and seals its words; a row that cannot be written
does not stop the life; `run_life.py` keeps one record from infancy into real time;
`talk.py` writes `heard`/`said`/`state`, and goes on unrecorded while a life holds the
record.

`tests/test_research_recorder.py`: the same through the record's writer process — rows
identical to the in-process record's, the writer's refusals, `SO_PEERCRED`, welfare and the
pause in the writer, bounded messages, a short life recording through it, the daily
anchors, the accounts script and the system units.

`tests/test_research_verified.py`: the routine check against the whole walk, and each
tamper it must catch (`docs/security-review.md`, M8, "The verified prefix"); the page hashes
a closed day once and again for each way it can change; the checks of forgetting read only
the rows the prefix indexes, and still find a changed redacted copy.

`tests/test_heard_source.py`: a robot's recognised words are `speech`; a fork's heard rows
are the life's, source and confidence included.

`tests/test_research_join.py` (where capture meets protocols and governance): the API
takes a protocol's rows and only those; sustained pain ends the session with reason
`welfare` and a live protocol waiting in it stops at once; sessions then answer 423 until
the next night's report (inside its night) or the owner's `resume`, through a restart and from the command
line; a withdrawn participant is refused and an unknown one noted; one who withdrew is
refused by name (the registry keeps only a salted digest of it) until they consent again,
under a new pseudonym; one of the household is not taken for a registered person; a person
cannot end a session with the life's own reasons. `tests/test_research_capture.py` also:
the night ends every open session before it learns (and one begun while it slept as it
wakes), learning comes back on, and analysis and the page say so; a session open too
long, or over a night no life lived, is ended (`timeout`, `night`).
