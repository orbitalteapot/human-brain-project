# Research: governance

Researchers visit the entity in its house and analyse the record afterwards
(`contract.md`). This part covers four things:

- who takes part, and under what consent;
- how a person who withdraws is forgotten, and what forgetting cannot reach;
- how the entity's welfare is watched while it lives;
- what the owner must decide.

| File | What it is |
|---|---|
| `brain/research/participants.py` | the registry `research/participants.json`, and the command line `python -m brain.research.participants add\|list\|show\|withdraw` |
| `docs/research/consent.md` | the consent text participants read (version 1) |
| `brain/research/governance.py` | forgetting a person across every store, and checking it |
| `brain/research/welfare.py` | the welfare rules, attached to the record as a listener; `python -m brain.research.welfare defaults\|alerts\|replay` |
| `scripts/enrol_owner.py --role researcher` | a researcher's voice and look, enrolled into the people memory |

## Participants

`research/participants.json` follows the contract (`contract.md` §2). It has one entry per
person, keyed by their name as the world knows them (a visitor's `--name`).

```
python -m brain.research.participants add Anna --role researcher --consent-version 1
python -m brain.research.participants add Teo-visitor --role guest --consent-version 1 --recorded words,movement
python -m brain.research.participants add Mara --role household
python -m brain.research.participants list
python -m brain.research.participants show R01 --holdings   # what is kept about her, per store
```

- **Pseudonyms by role**: `O01` for the owner, `R01..` for researchers, `G01..` for guests
  and `H01..` for the household (the house's small models). A pseudonym is stable and never
  given to anyone else. `issued` records the highest number given for each letter, so a
  pseudonym is not reused even if an entry is lost.
- **Consent record** (researchers and guests must have one): `{"date", "text_version",
  "recorded"}`. `text_version` is the version of `consent.md` they read. `recorded` is what
  they agreed may be recorded: any of `words`, `voice`, `face`, `movement` (all four by
  default). The household has none (`consent: null`).
- **Enrolment**: arguments after `--` on an `add` go to `scripts/enrol_owner.py --role
  <role>`, the same path the owner's enrolment takes. The entity then knows the person by
  voice (signature and voice print) and by name from their first visit:

  ```
  python -m brain.research.participants add Anna --role researcher --consent-version 1 \
      -- --voice anna.wav --encode-on-coordinator
  ```

  The script refuses anyone who is not in the registry, has withdrawn, or has no consent
  record. It also refuses a voice sample unless they agreed that their voice may be
  recorded. Enrolled people are not marked as the entity's person. They are told nothing
  about what they are, unless the owner passes `--relation`. The entry gets `"enrolled":
  {"date", "with": ["voice", "look"]}`.
- The file holds names, so it is written owner-only (mode 0600).
- **Sessions are checked against it** when it exists (`record.check_participants`, for
  the API and the command line alike): a participant who withdrew is refused. Their name
  is kept nowhere, so this finds them by pseudonym (`R02`). A name the registry does not
  have may take part, and a `note` row in the session says so.

## Consent

`consent.md` is the text participants read. It covers:

- what is recorded: verbatim words, voice (signature and voice print, which are
  biometric), face views (biometric), and movement and actions in the world;
- where it is kept: on the owner's machines only, never on the internet;
- who sees it: the owner, the researchers, and pseudonymised exports;
- how long it is kept;
- the right to withdraw and be forgotten, and an honest account of what forgetting
  cannot reach.

Its version is `CONSENT_VERSION` in `participants.py` (a test keeps the two in step). If the
text changes, raise both, and new consents record the new version.

The owner has decided two of the three blanks: data is kept **for the life of the
project** (withdrawal possible at any time), and **researchers follow the household's
rule**: asked sincerely what they are or what it is, they answer "That's a question for
the owner." (`docs/people.md`). The third is decided too:
finished pseudonymised analyses may stay after a withdrawal; raw exports and notes go.

## Forgetting a person

```
python -m brain.research.participants withdraw R01 --dry-run   # count; change nothing
python -m brain.research.participants withdraw R01             # asks you to type R01
```

**The life must be stopped.** Forgetting needs the writers' locks. It refuses, and changes
nothing, while any of these are true:

- a life holds the record's `.writer` lock;
- a life or `talk.py` holds the lifelog's `.writer` lock;
- a night or a training run holds a run lock on the checkpoints (`brain/runlock.py`);
- the household's memories (`world/.people`) were saved in the last 90 seconds, which means
  `world.people_host` is still running and would write them back.

The refusal says which one.

**Who.** The person is found by their name, plus every alias the people memory has for the
records called by that name (an avatar name, for example), plus `--also NAME`. Names match
case-insensitively, except names that are also everyday words ("Will", "May", "Rose"). Those
match only as written. `--case-sensitive` forces that for any name.

**Their words** are gathered first, from every store that keeps who said what: the record,
the lifelog, the Mind's transcripts, the household's memories, and what they told the
entity about themselves. Their words are then removed wherever they appear:

- **a run of their words**: any five consecutive words they said that include at least two
  uncommon ones, so a clause of theirs repeated in the entity's speech, in a question it
  asked a model, or in an export is found;
- **a whole sentence of theirs** of at least 12 characters with two uncommon words;
- **a quote** ("...") of at least three words that is part of something they said.

Something shorter that they said ("yes", "hello there") is removed from their own rows, but
not where someone else said the same thing.

### What is removed, store by store

| Store | What happens |
|---|---|
| **The research record** (`research/days`) | Every row they acted or spoke in is erased (`record.erase`: every personal field, and `who`). In other rows, a personal field that names or quotes them is erased too. A **redacted copy** is kept beside the row (`"redacted": {"text": "hello [forgotten]"}`), so the entity's own words stay readable. Rows keep their hashes, so **the chain still verifies**. |
| Session files (`research/sessions`) | Their name in `participants` becomes `[forgotten]`, with their pseudonym. Title, notes and end reason are redacted. `forgotten: ["R01"]` is added. |
| A `forget` row | `{"pseudonym", "rows", "fields", "sessions", "redacted": {seq: sha256 of each copy}, "stores": {store: counts}, "date"}`. It commits to every redacted copy, and `verify_redactions` checks them. |
| **The lifelog** (`memory/lifelog`) | Their rows keep only kind, time and place, and lose who said them. Other rows lose their name and words, and `to`/`with` lose their id. Rows keep their ids. The changed rows' meaning vectors are computed again and **every index is rebuilt** (`LifeLog.redact`), so neither word search nor meaning search finds them. This is crash-safe: an interrupted redaction is finished when the log is next opened. |
| Moment vectors (`memory/episodes`) | The hippocampal summaries of every changed row are zeroed and unlinked. |
| **The people memory** (`memory/people`) | Their record (name, aliases, facts, relationships), every view of their voice, look and face, their voice prints with the thresholds kept for them, and their token (`PeopleMemory.forget`). Other people's facts and relationships that name them are redacted. Ids are never reused. |
| The diary (`<checkpoint>.diary.jsonl`, `.md`) | Entries redacted, and the readable diary rewritten. |
| The Mind's transcripts (`*.state`) | Their turns removed, and their name and words taken out of the rest. |
| Episodic stores (`*.episodes`) | Every episode that names or quotes them is removed: text, vector and visual signature. |
| Entity store (`*.entities`) | The entity named for them: name, contexts and every stored face view. |
| The household's memories (`world/.people`) | Their lines removed, their entry removed, and their name and words taken out of the rest. |
| The journal (`corpora/text/learned/journal.txt`) | Redacted. The consolidation marker's offset is moved to match. |
| Every other file in `research/`, beside the checkpoint, or in a `--sweep FOLDER` (such as `workspace/`) | Text and JSON files are redacted. Small torch files (up to 2 GB, such as the Mind's `.mind.pt`) are redacted through `torch.load`. Anything else that holds them (code, binary files) is reported, for the owner to edit: a name replaced inside code could break it. |
| **The registry** | `withdrawn` is set to the date and the entry is re-keyed `[forgotten] R01`. Their name is kept nowhere, and their pseudonym stays taken. Their join token file and its digest are deleted, and the visitors file is written again without them: copy it to the world PC (`visiting.md`, "Join tokens"). |

**Then it checks**:

- the chain verifies;
- every redacted copy matches its `forget` row;
- the lifelog's word index has no entry for their name or id;
- neither a word search nor a meaning search for their sentences finds them;
- the people memory has no record of them;
- **a scan of the bytes** of every file under the record, the checkpoint folder (memory
  included), the household's memories and the journal finds no name and no run of their
  words.

The scan skips purely numeric files (vectors, offsets, index codes) and the tensor storages
inside torch files. Anything still found is listed in the report.

**The report** gives every number per store and never contains their name. In the test's
synthetic life it reads:

```
R01 (researcher) was forgotten on 2027-01-06:
  record: rows erased 2, fields erased 7, fields with redacted copy 5, sessions 1, left in plain fields 0
  lifelog: rows forgotten 2, rows redacted 5, indexes rebuilt 1
  moment_vectors: removed 7
  people_memory: people 1, voice views 4, look views 1, face views 0, voice prints 1, facts 1, ...
  diary: entries redacted 1, files 1
  transcripts: turns removed 1, turns redacted 1, files 1
  episodic: episodes removed 1, files 1
  entities: named views forgotten 1, contexts redacted 1
  household_memories: lines removed 1, lines redacted 1, people entries 1, files 1
  journal: passages redacted 1
  other_files: files redacted 4, files left 0
  registry: withdrawn 1
Checks:
  chain: ok: intact: 17 rows, ...
  redactions: ok: 4 rows with redacted copies, each as its forget row committed
  lifelog: ok: 21 rows; neither word nor meaning search finds them
  people_memory: ok: no record of them
No file in the record, the checkpoint folder, the household's memories or the journal holds their name or their words.
```

A dry run (`--dry-run`, or `show --holdings`) gives the same numbers and changes nothing.
This is the answer to "what do you keep about me?". If forgetting stops part-way (a crash,
a full disk), the record gets a `note`, and running `withdraw` again finishes it. The
registry is changed last.

### What forgetting cannot reach

This text is in every report and in the consent text:

- **What the weights learned.** Each night the entity learns from its day (consolidation,
  practice, tuning). Whatever it learned from a person is spread through its weights and
  cannot be selectively removed. Forgetting removes their words, name, voice prints and
  face views from every store and record. It does not remove what learning absorbed. Only
  returning to a checkpoint from before their first visit would undo that, and that undoes
  everything learned since, from everyone.
- **The working state** (the mind state's memory, narrative, drives and carried tensors)
  may still carry a trace of the last moments. It fades as the entity lives on and cannot
  be edited.
- **Pooled thresholds** (voice, look and voice-print calibration) keep similarity numbers
  their views contributed. These are numbers, not views.
- **That something happened**: time, kind, place, and measurements such as the entity's
  state, a loudness or a distance. The record says someone spoke at 14:02, not who or what.
- **Words that cannot be attributed**: speech from someone the world did not name, or
  something short they said that someone else also said.
- **Copies outside these folders**: backups, exports already handed out, researchers'
  notes, and a household model's open conversation.
- **Record rows written before a field was sealed** (`record.MAY_NAME`, below). If such a
  field names them, it stays: the chain covers it as it is. The report counts these
  (`left in plain fields`) and the scan lists the day files.

## Welfare

`brain/research/welfare.py` runs rules over the `state` rows the life writes. The life
attaches it as soon as its record is open (`live_in_world.open_research`, through
`Capture.watch_welfare`: one monitor per record, `Living.welfare`), which comes to:

```python
from brain.research.welfare import attach
self.welfare = attach(self.record)       # research/welfare.toml, or the defaults
```

A forked life (`protocols.md`) attaches the same rules to its experiment's record.

`attach(record, config_path=None)` appends `monitor.observe` to `record.listeners`. A
mistake in `research/welfare.toml` raises an error that names the file and the key, and
stops the start. It never silently uses a different rule. `enabled = false` attaches
nothing.

### Rules and defaults

Channels are read from a `state` row's data: the field itself, else
`interoception[channel]`, else `needs[channel]`.

| Rule | Fires when | Clears | Default action |
|---|---|---|---|
| `pain` | pain ≥ 0.6 for 30 s | < 0.4 | alert, and **end sessions** |
| `health_low` | health ≤ 0.4 for 30 s | > 0.5 | alert |
| `health_falling` | the median of the last 3 samples is 0.2 below the highest such median in the last 300 s | the drop is less than 0.1 | alert |
| `distress` | valence ≤ −0.6 **and** arousal ≥ 0.7 for 60 s | valence > −0.4 or arousal < 0.5 | alert, and **end sessions** |
| `disturbance` | disturbance ≥ 0.8 for 30 s | < 0.6 | alert |
| `worsening` | within a research session, "how bad" rises steadily. "How bad" is the mean of pain, 1 − health, distress (negative valence × arousal) and disturbance. Over the session's last 30 minutes it needs at least 300 s and 20 samples, a fitted rise of ≥ 0.2 and a correlation with time of ≥ 0.7. Fires once per session | — | alert (it would end only that session) |

**No rule fires on a single sample.** A threshold rule (`pain`, `health_low`, `distress`,
`disturbance`, and any rule of kind `above` or `below` you add):

- fires when its condition has held for `seconds` of record time, over at least
  `min_samples` state rows (5), with at least `min_fraction` (0.7) of them meeting it;
- treats a sample between the threshold and `clear` as neither a hit nor a break
  (hysteresis);
- resets on a sample past `clear`, or on `max_gap` (60 s) without a state row (the life
  stopped);
- once fired, stays quiet until the value clears, and fires again no sooner than
  `cooldown` (300 s) after the last time.

`health_falling` compares medians, so one bad sample is not a fall. `worsening` fits a
line, so worse-then-better is not "steadily worse".

### What a firing does

1. Writes a `welfare` row: `{"channel", "value", "rule", "action", "threshold", "seconds",
   "sessions", "message"}`. `action` is `"alert"` or `"end_sessions"`; `sessions` lists the
   research sessions open then. The `distress` rule adds `arousal`, `health_falling` adds
   `from`, and `worsening` adds `slope_per_minute` and `correlation`.
2. Raises an **alert**, which the page or API can read:
   - `monitor.newest(n)` in the life's process (`welfare.current()` finds the monitor);
   - `research/alerts.jsonl`, one alert per line (`welfare.read_alerts(root, n)`), for any
     other process;
   - `monitor.on_alert` hooks, called with each alert.

   The life's research API serves them: `GET /api/research/alerts` (the newest alerts of
   the monitor on its record, and the pause below); `python -m brain.research alerts`.
3. If the rule says `end_sessions = true`, ends the open research sessions with reason
   `"welfare"` (only the worsening session, for `worsening`). Then, as the owner decided:
   - **a protocol in progress stops at once** (`protocols.md`): the runner sees its
     session ended, writes `{"do": "stopped", "reason": "welfare"}` and asks nothing more;
   - **no new research session may begin until after the entity's next night**: the API
     answers 423 with the reason in words, and `ResearchRecord.begin` refuses the same
     way (`ResearchPaused`). The pause is read from the record: a `welfare` row that ended
     sessions, later than the newest night `report` row. It survives restarts. The next
     night's report lifts it; the owner can lift it sooner with
     `python -m brain.research resume --reason TEXT` (on the life's machine), which writes
     a `welfare.resume` row with the reason.

A rule that raises an error is noted in the record once and stops. The other rules keep
watching, and the listener is never dropped.

### The configuration file and the commands

```
python -m brain.research.welfare defaults   # writes research/welfare.toml, every default explained
python -m brain.research.welfare alerts     # the newest alerts
python -m brain.research.welfare replay     # what the rules would have raised over the record; writes nothing
```

Each rule is a TOML table. To add a rule, give its kind and channel:

```toml
[rules.hunger]
kind = "above"
channel = "hunger"
above = 0.9
clear = 0.5
```

The kinds are `above`, `below`, `distress`, `falling` and `worsening`. Use `replay` to
tune thresholds against a real record before changing them.

## What this part changed outside itself

These changes are additive and reported:

- **`brain/research/record.py`**:
  - `MAY_NAME`: fields that may name a person in passing (a `reason`, a `summary`,
    `approved_by`, `args`, `result`, `with`, `present`, `people`, `by`, `about`; an
    action's `target` is in `PERSONAL` itself since the record's own change). From now on
    they are sealed in new rows like `PERSONAL`, so they can be forgotten. Older rows keep them plain and still verify: a field is sealed in a row
    exactly when the row has a salt or an `erased` digest for it. A part that adds a field
    which may hold a name adds it to `MAY_NAME`, never to `PERSONAL`, because adding to
    `PERSONAL` breaks every older row.
  - `ResearchRecord.rewrite_rows(change)`: the only way rows already written change, under
    the writer's lock. A change that would alter a hash is refused.
  - The `redacted` copy and the new `welfare` and `forget` fields, documented in the
    module docstring.
- **`brain/memory/lifelog.py`**:
  - `redact` and `iter_rows`;
  - a fix: `rebuild` (and so `reembed`) read the wrong rows once a block had been
    sealed, and failed. `_seal` now reads rows straight from the files.
- **`brain/memory/people.py`**: `enrol` (the owner's enrolment generalised; `enrol_owner`
  unchanged) and `forget`.
- **`brain/memory/episodic.py`**, **`entities.py`** and **`recollection.py`**
  (`EpisodeVectors`): each has a `forget`.
- **`scripts/enrol_owner.py`**: `--role researcher|guest`, `--relation` and `--registry`.
- **`contract.md`** §2: `issued`, `enrolled`, and the re-keying of a withdrawn entry.

## Decisions the owner must make

1. **What researchers may say about what they are, and what the entity is.** Decided:
   the household's rule, "That's a question for the owner."
2. **Whether to tell the entity what a researcher is** (`--relation` at enrolment).
   Decided: it is told nothing; it knows them by meeting them.
3. **The retention period.** Decided: the life of the project. After a withdrawal,
   finished pseudonymised analyses may stay; raw exports and notes are deleted.
4. **Welfare thresholds.** Decided: sustained pain and distress end the session (reason
   `welfare`), stop any protocol in progress, alert the researchers, and pause new
   research sessions until after its next night; the other rules alert only. All of
   this is in place (above, "What a firing does"). Still open: whether an alert should
   also wake the owner, or stop the life.
5. **Whether a withdrawal ever justifies going back to an earlier checkpoint.** Decided:
   never; its life only moves forward.
6. **Whose voices and faces are enrolled.** Decided: anyone who consents, researcher or
   guest; without consent, words and movement only.
7. **Who sees the un-pseudonymised record.** Decided: every enrolled researcher may get
   identified exports (the research page runs with `--allow-identified`:
   `deploy/systemd/hbp-research-page.service`); exports are still pseudonymised unless
   identified ones are asked for. The owner holds the API token and gives a copy to each
   researcher.
9. **Research sessions are learned from by default** (decided): the night learns from
   them like the rest of its life, unless a session or protocol says `learn = false`
   (`learn` defaults to true in the API, the command line and a protocol file).
   Protocols that deliberately perturb it run **on a copy by default** (decided): a
   protocol run with neither `--fork` nor `--live` runs on a fork.
8. **Stopping the household's runner before a withdrawal**, so their memories are not
   written back.
