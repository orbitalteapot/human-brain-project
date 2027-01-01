# Research: analysing the record

Researchers visit the entity to see how it reacts. Afterwards they analyse what happened.
This page covers the analysis tools. They read the record (`brain/research/record.py`,
[contract](contract.md)) into tables, derive the common measures, export the data,
and write reports. They also serve a read-only page on the home network. They only
read: they never take the writer's lock and never change a file, so they can run
while the life is writing. They live in `brain/research/`, which the entity cannot
change (`brain/guard/selfchange.py`).

| Module | What it does |
|---|---|
| `brain/research/analysis.py` | Loads the record into pandas tables after walking its chain. Derives the measures and runs the comparisons. |
| `brain/research/export.py` | Exports CSV (and Parquet), the data dictionary and the manifest. Pseudonymises by default. |
| `brain/research/report.py` | Writes self-contained HTML reports: one per session, and one across days. |
| `brain/research/page.py` | Serves the read-only research page: sessions, reports, exports and the chain's verdict. |
| `brain/research/synthetic.py` | Writes a made-up life for trying all of this. Nothing in it is a measurement. |
| `brain/research/milestones.py` | Developmental milestones and trajectories by age, and their report ([milestones](milestones.md)). |

## Try it

```bash
python scripts/research_example.py            # writes outputs/research-example/
```

The script writes a synthetic record: three days, three visits, one visitor forgotten on
request. It then does each step below and leaves an export and two reports beside the
record. On the Spark, point the same calls at `research/`. For a fork, point them at
`experiments/<id>/research/` (on the Spark with its own accounts, the copy the record's
writer keeps: `/srv/hbp/research/experiments/<id>/research/`).

## Loading

```python
from brain.research import analysis as an

data = an.load("research")                                  # everything
data = an.load("research", session="s-20270105-140200-a1b2")  # one session (or a list)
data = an.load("research", start="2027-01-05T14:00Z", end="2027-01-05T15:00Z")
data = an.load("research", kinds=["state", "marker"])       # only some row kinds
data = an.load("research", min_confidence=0.5)               # without speech the ASR host was unsure of
data = an.load("research", sources=["typed", "speech"])      # only the lines visitors typed or spoke
print(data.verdict.describe())                               # intact: 51234 rows, head 3f9a...
```

**The chain is checked before anything is read.** `load` checks the whole chain:
every row's hash, every link, and every seq in order. Closed days that the anchored
verified prefix vouches for are confirmed by the SHA-256 of their bytes instead of being
read again (`brain/research/verified.py`; `check(root, full=True)` walks every row). If the chain does not verify,
`load` raises `BrokenRecord` and reads nothing. Use `allow_broken=True` to read a
broken record anyway. Rows before the break then have `verified=True`, and rows from
the break on have `verified=False`. Exports and reports say so in red.

- `anchor="<hash>"` checks that the chain still passes through a head hash you copied
  earlier (`python -m brain.research head`).
- A last line the life is still writing is not a break (`an.check`). The verdict covers
  the rows before that line.
- `data.subset(session=..., start=..., end=..., sources=..., min_confidence=...)` narrows
  data you have already loaded.
- `sources` and `min_confidence` touch heard lines only, in `utterances` and `events`
  (`an.heard_kept` says which). `sources` keeps the lines from those sources: `typed`,
  `speech`, `household`, `world`, and `""` for a row that names none (its world did
  not say). `min_confidence` drops speech the ASR host (or the
  life's page's ear) recognised with a confidence below it. A line without a confidence (typed,
  a row whose world gave none, an ASR server that gave none) is never dropped for its confidence: nothing
  says it was unsure. The filters are kept in `data.filters` and the export's manifest.
- `data.people()` lists everyone the data names as a person.

Times can be given as Unix seconds, ISO text or datetimes. Text without a timezone is
taken as UTC. The tables are in UTC.

## The tables

Every table except `sessions` has these columns:

- `seq`: the row's place in the chain.
- `t`: Unix seconds, UTC.
- `datetime`: UTC, to the millisecond.
- `day`
- `sessions`: the ids of the sessions open when the row was written, joined by `;`.
- `verified`

`an.in_sessions(table, ids)` selects rows by session.

| Table | One row per | Main columns |
|---|---|---|
| `events` | record row | `kind`, `who`, `tick`, `forgotten` (personal fields erased on request). Each data field is a `data.<key>` column: a flat value as it is, a nested one as JSON. |
| `utterances` | `heard` or `said` row | `kind` (heard/said), `speaker` (a person, `entity`, or a film character), `to`, `text`, `media` (a film's line), `said_as` (reply/speech/thought), `distance`, `loudness`, `source` (a heard line's: typed, speech, household, world; `""` when the row names none), `confidence` (a heard speech line's: how sure the ASR host was; a reply's: the Mind's own) |
| `actions` | `action` row | `who`, `verb`, `target`, `move`, `turn`, `guided`, `behaviour` (the verb; `move`/`turn` when it only moved or turned; `none`) |
| `states` | `state` row | `valence`, `arousal`, `confidence`, `disturbance`, `asleep`, `place`, `posture`, `holding`, `needs.*`, `interoception.*`, `policy.*`, `regions.*`, `compass.*` (a body's) |
| `markers` | `marker` row | `who`, `label`, `note` |
| `measures` | `measure` row | `name`, `version`, `fork`, `result.*` (flattened), `provenance` (its own, as JSON), plus the `commit` and `checkpoint_fingerprint` in effect when it was written |
| `sessions` | session | `id`, `title`, `protocol`, `participant_names`, `participant_roles`, `learn`, `live`, `started`, `ended`, `duration_s`, `end_reason`, `ended_by`, `open`, `rows`, `source` |
| `nights` | `night` row | `phase`, `summary`, `kept`, `commit`, `checkpoint_fingerprint` |
| `welfare` | `welfare` row | `channel`, `value`, `rule`, `action` |
| `scenarios` | `scenario` row | `name`, `args` (JSON), `live` |
| `provenance` | row that says what produced the record | `kind`, `commit`, `dirty`, `checkpoint`, `checkpoint_fingerprint`. It includes the provenance in effect when the loaded range starts. |

Every field in the record's contract is optional, and fields the contract does not
list are kept. A column may therefore be missing or empty. Each measure below checks
for a column before it uses it.

**Sessions come from the chain.** A session's details are read from its
`session.begin` row, which is hash-chained. The file `sessions/<id>.json` is not
chained, so it is used only when the chain says nothing (`source` is `file`). If a
participant list was forgotten in the chain, it stays `[forgotten]` in the table, even
if the session file still has the names.

**Forgotten words stay forgotten.** An erased field reads `[forgotten]` in every
table, export and report. The row's `forgotten` column lists which fields were erased.

## Derived measures

Each measure takes the loaded data and returns a DataFrame. To measure one session,
use `data.subset(session=...)`.

### `marker_locked(data, columns, before=30, after=60, step=1, label=None, baseline=False)`

State columns around each marker. The offsets run from `-before` to `+after` seconds
in steps of `step`. The result has two parts:

- `.summary`: the `mean`, `sd`, `sem` and `n` (markers with a value) at each offset,
  averaged across markers.
- `.traces`: one row per marker, offset and column.

How each value is found:

- A trace's value at an offset is linearly interpolated between the two samples
  around it.
- A point is left empty when either sample is more than `max_gap` away (by default,
  three times the median sampling interval). A gap is never drawn over.
- `label` is a regular expression, for averaging one kind of marker.
- With `baseline=True`, each trace's mean before its marker is subtracted from it.

### `latency(data, max_wait=60)`

The time from a person's words to the entity's next words to them. There is one row
per *prompt*:

- A prompt is the person's consecutive lines before the entity answers.
- `latency_s` runs from the last of those lines, and `since_first_s` from the first.
- A prompt not answered within `max_wait` seconds is `answered=False` and has no
  latency.

What counts:

- Lines from films are not prompts.
- Thoughts are not answers.
- A `said` row without `to` is taken as addressed to the last person heard.

### `turns(data, gap=60)`

Conversational turns per person:

- A turn is an unbroken run of lines from one side: the person, or the entity to them.
- A silence longer than `gap` starts a new conversation.
- `exchanges` counts the person's turns that the entity answered with a turn.
- `entity_initiated` counts the conversations the entity opened.
- `answered_fraction`, `median_latency_s` and `mean_latency_s` come from `latency`.

### `attention(data)`

Whom and what it acted toward. There is one row per action target, with:

- how many actions named it, by verb;
- how many moved toward it (a non-zero `move` with that target);
- how many state samples named it, if the life writes `looking_at`, `attending`,
  `gaze`, `near` or `facing` in its state rows;
- `person`, true for targets the data names as people.

### `time_in_place(data, max_gap=None)`

Seconds in each `place`, from the state samples, with the fraction of time and the
number of visits. Each sample counts for the time until the next one, but for at most
`max_gap` seconds (by default, three times the median interval). A gap in the record
is therefore not counted as time anywhere.

### Traces, ethogram, daily summaries

- `traces(data, columns=None, every=None)`: the needs and affect over time. With
  `every`, the samples are averaged into bins of that many seconds.
- `trace_columns(data)`: the drawable columns, grouped as affect, confidence, needs and
  interoception.
- `ethogram(data, by=None)`: the action distribution, as counts and fractions.
  `by="day"` or `by="sessions"` gives a column per day or session.
- `daily(data)`: one row per day: rows, words heard (from people and from films), words
  said, actions, markers, sessions, state samples, mean valence and arousal, and time
  asleep.

### Development: `development(data)` and `measure_values(data)`

`measure_values` lists every numeric result of every `measure` row, one row per field.
Booleans count as 0 or 1.

`development` gives, for each measure, result field and day: n, mean, min, max, the
last value, and the versions and forks used. A new version is a new instrument, so
compare within one version. The development report draws one line per version.

## Comparisons

```python
result = an.compare_sessions(data, "s-a", "s-b", "valence", block=15)   # or lists of sessions
result = an.compare(values_a, values_b, permutations=10_000, seed=0)
print(result.describe())
```

`compare` gives these numbers, for b relative to a:

- the difference of means;
- Hedges' g (a standardised difference, corrected for small samples);
- Cliff's delta (P(b > a) − P(b < a), with no assumption about distributions);
- a two-sided permutation p-value for the difference of means: `permutations` seeded
  relabellings, with p = (k + 1) / (permutations + 1).

The tests check that p is close to uniform when there is no effect and small when
there is one.

**Do not claim more than the numbers show.** State samples a second apart are not
independent. Two choices help:

- `block=` permutes contiguous blocks instead of single samples. Choose a block several
  times longer than the time over which neighbouring samples stay alike.
- `compare_sessions(..., unit="session")` compares one mean per session. This is the
  honest unit when each condition has several sessions. With one session per
  condition, no permutation can say anything, and p is 1.

`describe()` prints the caveat beside the numbers.

## Exports

```bash
python -m brain.research.export OUT_DIR --root research [--session ID] [--start ...] [--end ...] \
    [--source typed --source speech] [--min-confidence 0.5]
```

In Python: `export.export(data, out)` writes the folder and `export.export_zip(data)`
returns the same files as a zip.

The export contains:

- one CSV per table;
- `data_dictionary.csv`: every column of every table, with its type, how many values it
  has, and what it means;
- `manifest.json`: the chain's verdict and head hash, `head.json`, the code commits and
  checkpoint fingerprints that produced the rows, the time range, the filters, each
  table's rows and columns, each file's SHA-256, and notes;
- Parquet beside each CSV when `pyarrow` is installed (it is not required; the manifest
  says when Parquet was skipped).

**Pseudonymised is the default for anything leaving the Spark.**

- Every name in `research/participants.json` becomes its pseudonym. This applies to
  every cell (`who`, `speaker`, `to`, an action's `target`, `participant_names`) and to
  column names.
- Names are also replaced inside free text, wherever the name stands as a whole word, in
  any spelling: "hello anna" becomes "hello R01", and so do "WEISS" for "Weiß" and "Jose"
  for "José" (`brain/research/names.py`, the folding forgetting uses too).
- A registry entry may list `aliases` (nicknames). They are replaced the same way.
- A person the data names but the registry does not list gets `U01`, `U02` and so on,
  numbered afresh for each export. The manifest says how many there were.
- Film characters are not people and keep their names.
- If a name is also an ordinary word ("Will"), the word is replaced too. The rule
  replaces more than needed, never less.
- A fork's record uses the main record's registry when it has none of its own. With no
  registry at all, every person becomes a U-number.

`--identified` keeps the names. Use it only for work on the Spark itself.

## Reports

```bash
python -m brain.research.report SESSION_ID --root research --out session.html
python -m brain.research.report --development --root research --out development.html
```

Each report is one HTML file that fetches nothing (no CDN, fonts or scripts from
elsewhere). It opens offline, follows the reader's light or dark setting, and has a
button to switch. Reports are pseudonymised unless `--identified`.

The **session report** contains:

- The header: title, id, protocol, times, whether it was live and whether it is
  learned from at night, with badges for the chain's verdict and for pseudonymisation.
- Headline numbers.
- Participants, with their registry role, their consent (the version of the consent text
  they agreed to, or when they withdrew; "not needed" for the owner and the household),
  and their lines, exchanges and latencies.
- A timeline: people's words coloured by speaker, films, its words and thoughts,
  actions, scenarios and welfare rules. The markers are numbered dashed lines.
- The transcript, with the markers between the lines. Its last column says how each
  heard line came: `typed`, `speech 0.83` (recognised from a voice, with the ASR host's
  confidence; `, unsure` below 0.5), `household` or `world`. The timeline's tips say the
  same.
- State traces: affect, confidence and disturbance, needs and interoception, each on its
  own scale, with the markers.
- The state around the markers: one line per marker label, with the spread when a label
  repeats.
- The ethogram, time in each place, and whom it acted toward.
- Measures, welfare events, and the record and provenance: the verified head hash,
  `head.json`, and which commit and checkpoint produced the rows.

The **development report** contains:

- each measure's result fields across days;
- mean affect and median response latency per day;
- the daily table;
- sessions, nights, welfare events, and the record and provenance.

Every chart has a table view under it, and hovering a chart or using the arrow keys
reads out the values.

## The research page

```bash
python -m brain.research.page --root research --port 8090
```

On the Spark it runs as `deploy/systemd/hbp-research-page.service` (or the
`deploy/cron/hbp.cron` lines), with `--allow-identified`: the owner decided that every
enrolled researcher may ask for names (`governance.md`, decision 7). Everything is still
pseudonymised unless a request asks with `identified=1`.

Open `http://<spark>:8090/` from a PC on the home network and paste the research token
(`research/.token`). The token file is the life's (contract section 3). If it is
missing, the page makes it, owner-only (0600). The token is kept in the browser tab
only.

The page shows:

- the head hash, to copy as an anchor;
- the verdict of a walk of the chain, repeated whenever the record has grown, or on
  request with "Walk the chain again";
- the sessions, each with a report (opened in a new tab, or saved) and an export (a zip
  of the CSVs, data dictionary and manifest). A session's state is `open`, `ended`, or,
  when no person ended it, what did: "ended by the night" (its night began, or it woke,
  with the session open), "ended: open too long, nobody ended it" (longer than the life's
  `--research-max-session-hours`) or "ended by a welfare rule". The report's header says
  the same. These come from the `sessions` table's `ended_by` (`night`, `timeout`,
  `welfare`, or empty), read from the `session.end` row: its reason, and no one's name in
  `who` (`capture.md`, "No session outlives its night");
- the development report and an export of the whole record.

Access rules:

- Every request must come from the home network (`world/home_network.py`). Any other
  address gets 403.
- Every `/api` request needs `Authorization: Bearer <token>`. Without it, the answer is
  401.
- The page itself (`/`) holds no data, only the form that asks for the token.
- Everything served is pseudonymised. Names are served only if the page was started
  with `--allow-identified` and the request asks with `identified=1`.
- If the chain does not verify, reports and exports are refused (409) unless the request
  asks with `allow_broken=1`.

| Path | Answer |
|---|---|
| `GET /api/head` | `head.json` and the chain's verdict |
| `GET /api/verify` | a fresh check of the chain (routine: closed days by their digest) |
| `GET /api/sessions` | the sessions (pseudonymised) |
| `GET /api/sessions/<id>/report` | the session report |
| `GET /api/development/report` | the development report |
| `GET /api/export.zip?session=&start=&end=&min_confidence=` | the export as a zip (`min_confidence`: without the speech the ASR host was unsure of) |

## What these tools do not do

- **They do not hide a person's name everywhere.** The export replaces names that are
  in the registry, or that the record shows acting as people. A nickname nobody
  registered, inside someone else's sentence, is not caught. Add it to the registry's
  `aliases`.
- **The session files are not chained.** Sessions are read from the chain wherever the
  chain has them.
- **Checking the chain reads the whole record's bytes.** Closed days are hashed, not read
  row by row, but that still takes minutes on a long life. The page walks the chain again
  only when the files changed, and keeps each closed day's digest by the file's identity
  (device, inode, size, modification and change times): it hashes a closed day again only
  when that file changed, so while the life writes a re-check costs today's rows.
  `load(..., verdict=...)` reuses a verdict already taken.
