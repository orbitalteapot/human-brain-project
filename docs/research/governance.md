# Research: governance

Researchers visit the entity in its house and analyse the record afterwards
(`contract.md`). This part covers four things:

- who takes part, and under what consent;
- how a person who withdraws is forgotten, and what forgetting cannot reach;
- how the entity's welfare is watched while it lives;
- what the owner must decide.

| File | What it is |
|---|---|
| `brain/research/participants.py` | the registry `research/participants.json`, and the command line `python -m brain.research.participants add\|list\|show\|withdraw\|refuse` |
| `docs/research/consent.md` | the consent text participants read (version 3) |
| `brain/research/governance.py` | forgetting a person across every store, and checking it |
| `brain/research/welfare.py` | the welfare rules, attached to the record as a listener; `python -m brain.research.welfare defaults\|alerts\|replay` |
| `scripts/enrol_owner.py --role researcher` | a researcher's voice and look, enrolled into the people memory |

## Participants

`research/participants.json` follows the contract (`contract.md` §2). It has one entry per
person, keyed by their name as the world knows them (a visitor's `--name`).

```
python -m brain.research.participants add Anna --role researcher --consent-version 3
python -m brain.research.participants add Tobias-visitor --role guest --consent-version 3 --recorded words,movement
python -m brain.research.participants add Marit --role household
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
  default). The household has none (`consent: null`). What they did not tick is not
  recorded (`participants.withheld`, `Consents`), and everything is withheld while their
  consent is to an older text: the record's writer replaces their words in a heard line or
  a request, and a world event naming one who did not agree to their movement, with
  `[not recorded: no consent to record their words]` (the row's `withheld` says which);
  the life does not hear their words, drops their voice's sound and their face box, and
  keeps no look of them (`capture.withhold`; the writer tells the life in every answer,
  since the life cannot read the registry); and one without consent to their movement is
  turned away at the world's door (the visitors file's `refused`, `visiting.md`).
- **Enrolment**: arguments after `--` on an `add` go to `scripts/enrol_owner.py --role
  <role>`, the same path the owner's enrolment takes. The entity then knows the person by
  voice (signature and voice print) and by name from their first visit:

  ```
  python -m brain.research.participants add Anna --role researcher --consent-version 3 \
      -- --voice anna.wav --encode-on-coordinator
  ```

  The script refuses anyone who is not in the registry, has withdrawn, or has no consent
  record. It also refuses a voice sample unless they agreed that their voice may be
  recorded. Enrolled people are not marked as the entity's person. They are told nothing
  about what they are, unless the owner passes `--relation`. The entry gets `"enrolled":
  {"date", "with": ["voice", "look"]}`.
- The file holds names, so it is written owner-only (mode 0600).
- **Sessions are checked against it** when it exists (`record.check_participants`, for
  the API and the command line alike; `Registry.check`):
  - a participant who withdrew is refused, found by pseudonym (`R02`) or by name through
    the salted digest the registry keeps of it (below, "Someone who withdrew"). The
    refusal says they withdrew and come back only by consenting again;
  - one given the role `household` under a name the registry has for a person (owner,
    researcher, guest) is refused, and so is a person's role under the name of one of the
    household. The record knows people by name: an in-world person of the house who
    shares a researcher's name would be taken for the researcher, in the record, in its
    exports (their pseudonym) and when the researcher is forgotten. Rename one of them.
    A researcher, a guest and the owner are not told apart this way: the visit client
    gives every visitor the role `researcher`;
  - a name the registry does not have may take part, and a `note` row in the session
    says so.

### Someone who withdrew

Withdrawing re-keys their entry `[forgotten] R02`: the name is kept nowhere in clear. On
its own that made them a stranger: a session naming them was admitted with a note
(`docs/soak.md`, J). So the registry also keeps `withdrawn_names` (`contract.md` §2): the
SHA-256 of a random salt and their name (stripped and lower-cased, and, where it differs,
folded as every check of names folds it: `world.join_tokens.fold_name`, so any spelling of
the name is found), for each person who withdrew, sorted, with neither their pseudonym nor
the date beside it. The same folding is used by the registry's `find`, forgetting (the
`Redactor`) and pseudonymising (`brain/research/names.py`). It is written by
the record pass with the re-keying (and, for someone never registered, with their new
pseudonym), and copied into the visitors file, so the world refuses a join under their
name too (`visiting.md`, "Join tokens"). The scan after forgetting finds no name: a digest
is not one.

- **What it is not.** The digest is not the name: neither the registry nor the visitors
  file can be read for who withdrew. But whoever can read either file and guesses a name
  can test it, since that is exactly how a session or a join that names them is
  recognised. Names are few and guessable. That is why nothing else sits beside it: a
  guess tells only that someone of that name withdrew, not which pseudonym they had
  (with a single withdrawal, the one `[forgotten]` entry says it anyway).
- **Coming back.** Only by consenting again, which is an ordinary registration:
  `participants add NAME --role researcher --consent-version N`. They get a new
  pseudonym, never the old one, and the digest of their name leaves the list. The old
  pseudonym stays with what was forgotten: finished pseudonymised analyses that carry it
  may stay (`consent.md`), and if the new registration took it, or kept anything that
  ties the two, those analyses would be theirs by name again. The command says when the
  name was one of someone who withdrew. Registering one of the household under that name
  takes the digest away the same way: the registry then has the name as theirs, and a
  session that names it as a researcher is refused for the role.
- **Withdrawals from before.** A withdrawal made before digests were kept left none. The
  owner, who knows the name, adds it: `participants refuse NAME` (refused for anyone in
  the registry). Then copy the visitors file to the world PC.
- `participants list` says how many names are kept this way; `participants show NAME`
  says when a name is one of them. Enrolment (`scripts/enrol_owner.py`) refuses them too.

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
text changes, raise both. New consents record the new version (`participants add` takes
only the current one). A researcher or guest who agreed to an older version takes part
again only once they have read the new one and agreed: until then a session that names
them is refused, saying so, and `participants list` marks their consent `(old)`. The owner
records it, keeping their entry and pseudonym, with

```bash
python -m brain.research.participants consent R01 --consent-version 3   # --recorded as before
```

The consent before is kept in their entry's `consent_history`. Version 2 (December 2026)
added that a salted digest of a withdrawn person's name is kept (decision 10, below).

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

The same command works in both setups. It looks for the record's writer (`--socket`, else
`$HBP_RECORD_SOCKET`) and picks how to run:

- **One account** (a single-user setup, no writer): both passes below run in this
  process, which holds the record's and the lifelog's locks from the start.
- **Two accounts** (`deploy/accounts.sh`: the life as `hbp-life`, the record written by
  `hbp-record`'s writer): run it as yourself, the owner, with the life stopped and the
  writer running (`docs/operations.md`, section 6). Nothing runs as root, and no account
  touches the other's files. Where systemd does not run the machine, add `--no-sandbox`
  (below).

### Two passes, one plan

Forgetting is done in two passes. Each is run by the account that owns what it changes,
and both share one **plan**: who the person is (their names and aliases, their ids in the
people memory, their pseudonym) and everything they said, gathered from both sides. The
plan holds their name and their words, so it is never written to a file. It travels over
the writer's socket and on the life pass's standard input.

| Step | Who does it | What |
|---|---|---|
| 1. Plan | the writer (`hbp-record`) | Finds them in the registry and gathers their words from the record. From now until step 4 ends, it **refuses any new row that names them**, whoever sends it. |
| 2. Gather | the life pass (`hbp-life`) | Adds every alias the people memory has for them, and their words from the life's stores. The writer then gathers the record's words again for the new names. |
| 3. **The life pass** | `hbp-life`, through `deploy/as_life.py`: in a transient unit with the life's service's sandbox | The life's own stores and its forks (the table below, all but the record and the registry). Then their checks and a scan of their bytes. It never touches the record's folder. |
| 4. **The record pass** | inside the writer process, under the record's lock | Rows, redacted copies, session files, world snapshots (`replay.py`, when present), the forks' records it keeps (`research/experiments/<id>/`), other files in `research/`. Each closed day it rewrites is walked again and gets a new entry in the verified prefix, said in a `record.verified` row. Then the `forget` row, carrying the life pass's counts, and only then the registry and their join token. Then the chain, the redactions and a scan of `research/`. |

The writer's `forget` operation (`brain/research/recorder.py`) is the owner's alone: the
writer reads the caller's account from the socket (`SO_PEERCRED`) and refuses the life's.
It does nothing while the life's account has a connection open to it.

**The life pass runs first**, so the registry, which alone still knows their name, changes
last. A withdrawal that stops anywhere (a full disk, the writer restarted, Ctrl-C) is
**finished by running the same command again**: each pass finds done what is done and
does the rest. The report says plainly what happened:

```
R01 (researcher) is only PARTLY forgotten (2027-01-06):
  ...
Passes:
  the life's stores (the life pass): done
  the record (the record pass): not run (the writer did not do it: RecorderUnavailable: ...)
Run withdraw R01 again to finish: each pass finds done what is done and does the rest; ...
```

If the life pass stops part-way, the record is not touched and the writer writes a `note`
row saying so. If the record pass stops part-way, it writes the same kind of `note`. The
life pass leaves a **receipt** beside the checkpoint (`forgetting/R01.json`). It holds the
number of runs and the counts summed over them, never a name, so the `forget` row of a
finishing run still carries everything the life pass did. Each `forget` row commits to
every redacted copy that no earlier `forget` row committed to, so copies made by a run that
stopped are covered by the run that finishes. One limit: a rerun gathers their words again
from what is left. A phrase that only a finished pass's stores held is no longer looked for
in the other's.

`python system_check.py --role spark` reports a withdrawal that did not finish (a `note`
row or a receipt without a `forget` row after it). For each one it counts the files it can
read that still hold their name (in the record, the life's checkpoint folder and its forks,
`$HBP_EXPERIMENTS` or `experiments/`), until a finishing run has cleaned them; the registry
still knows it. It also reports a withdrawn
person with no `forget` row, a join token left behind, a visitors file that still lists
them, and redacted copies that no longer match.

**Pickles are loaded only by the account that wrote them.** The Mind's state, the episodic
and the entity stores are torch pickles written by the living process. Loading one runs
whatever its code put in it. So governance unpickles a file only when the account running
it owns that file (`_loadable`; anything else is refused). Between two accounts that is
the life pass, as `hbp-life`. Neither you, nor the writer, nor root ever loads them, and
the writer cannot even see them. Every other file is read as text, JSON or bytes, or
through `torch.load(weights_only=True)`. And since loading one runs what the life's code put
there, the life pass runs inside the life's own sandbox (`deploy/as_life.py`, a transient
unit with `hbp-life.service`'s settings: no internet, no home folders), so it can do no more
than the life itself. Where systemd does not run, the wrapper refuses and `withdraw`
says so; `withdraw ... --no-sandbox` runs the life pass through `sudo -u` as before, which
the wrapper says and logs.

**Where the life's stores are.** Between two accounts the life pass reads the life's own
settings, which only its account can read (`/etc/hbp/life.env`: `CHECKPOINT`, `CORPORA`
for the journal, and `HBP_EXPERIMENTS` for its forks, where its protocol and battery units
make them). It looks in its checkout (`--life-dir`, default
`/srv/hbp/life/human-brain-project`) for those paths and for `workspace/` and
`experiments/`. `--checkpoint`, `--journal`, `--experiments`, `--sweep` and
`--household-memory` override any of them; `''` means none. In one account, the defaults
are `checkpoints/life.pt`, `corpora/text/learned/journal.txt`, `world/.people` and
`$HBP_EXPERIMENTS`, else `experiments/`, in the checkout (where `protocol run` and the
battery make forks: `fork.default_experiments`). The report's `forks` check names the
folder it looked in ("no fork experiments at ..." when there is none): forks made with
`--experiments` somewhere else are reached only with the same `--experiments`. Only the
checkpoint's folder matters, which is the same for `life.pt` and `brain.pt`.

**The household's memories** live on the world PC, beside `world.people_host`. When they
are not on the machine running the withdrawal, the report says so ("Not reached from
here") and names the pass to run on the world PC, with the host stopped:

```
python -m brain.research.governance household NAME --pseudonym R01 --household-memory world/.people --dry-run
python -m brain.research.governance household NAME --pseudonym R01 --household-memory world/.people
```

It removes their lines and their entry, and takes their name and words out of the rest.
It knows their words only as the household's memories record them. Run it before the
Spark's withdrawal, while you still have their name at hand; the registry forgets it.

**Nothing is changed while the life runs.** Each pass refuses, and changes nothing, while
any of these are true:

- a life holds the record's `.writer` lock (one account), or the life's account has a
  connection open to the writer (two accounts: the life, `talk.py`, a battery);
- a life or `talk.py` holds the lifelog's `.writer` lock;
- a night or a training run holds a run lock on the checkpoints (`brain/runlock.py`);
- a protocol runs on a fork (its record's lock), or a fork's copy is living (its lifelog's
  lock);
- the household's memories (`world/.people`), when they are here, were saved in the last
  90 seconds. That means `world.people_host` is still running and would write them back.
  Forgetting keeps their modification times, so a rerun is not mistaken for the host.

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
| A `forget` row | `{"pseudonym", "rows", "fields", "sessions", "redacted": {seq: sha256 of each copy}, "stores": {store: counts}, "passes": {"life", "record"}, "date"}`. `stores` holds the life pass's counts, summed over its runs. It commits to every redacted copy no earlier `forget` row committed to, and `verify_redactions` checks them. It reads only the forget rows and the rows with redacted copies: in each closed day the anchored verified prefix vouches for, where the day's entry says they are (`brain/research/verified.py`, `read_indexed`); a copy changed there changes the day's digest, and that day is read row by row again. |
| **The lifelog** (`memory/lifelog`) | Their rows keep only kind, time and place, and lose who said them. Other rows lose their name and words, and `to`/`with` lose their id. Rows keep their ids. The changed rows' meaning vectors are computed again and **every index is rebuilt** (`LifeLog.redact`), so neither word search nor meaning search finds them. This is crash-safe: an interrupted redaction is finished when the log is next opened. |
| Moment vectors (`memory/episodes`) | The hippocampal summaries of every changed row are zeroed and unlinked. |
| **The people memory** (`memory/people`) | Their record (name, aliases, facts, relationships), every view of their voice, look and face, their voice prints with the thresholds kept for them, and their token (`PeopleMemory.forget`). Other people's facts and relationships that name them are redacted. Ids are never reused. |
| The diary (`<checkpoint>.diary.jsonl`, `.md`) | Entries redacted, and the readable diary rewritten. |
| The Mind's transcripts (`*.state`, their turns in `memory/episodes/transcripts/`) | Their turns removed, and their name and words taken out of the rest. |
| Episodic stores (`*.episodes`) | Every episode that names or quotes them is removed: text, vector and visual signature. |
| Entity store (`*.entities`) | The entity named for them: name, contexts and every stored face view. |
| Their bond (`memory/people/bonds.json`, `brain/selfhood/bonds.py`) | How warm it felt toward them and how far it trusted them: all of it removed. |
| The household's memories (`world/.people`) | Their lines removed, their entry removed, and their name and words taken out of the rest. On the world PC: `python -m brain.research.governance household` (above). |
| The journal (`corpora/text/learned/journal.txt`) | Redacted. The consolidation marker's offset is moved to match. |
| **Forks of the life** (`experiments/<id>/`, `brain/research/fork.py`) | Each copy of the life (`fork/` and every `runs/<n>/`) as the life's own stores above: lifelog, people memory and voice prints, transcripts, episodic and entity stores (those in `state/` and any kept beside its checkpoint in `checkpoints/`), diary, bond, journal, other files. Each experiment's own record as the record: rows erased, redacted copies, sessions, and a `forget` row of its own (`"fork": true`). The report counts `forks` (experiments and copies that held them, and the main numbers). A fork's copies no longer match the sizes in its `experiment.json`. Most forks hold no copy by then: a fork's copy is deleted once its run's rows are safe (`protocols.md`, "Forks"); its record stays, and is forgotten here. |
| **Forks' records on the research side** (`research/experiments/<id>/`, kept by the writer: `fork.deposit`) | The record pass forgets each in place, by erasure alone: rows they acted in erased, other rows' fields that name or quote them erased, session files redacted. No row is added and no redacted copy made (there is no `forget` row in it to commit to one), so every hash and its head stay: its chain verifies, and the life's copy of the same record, forgotten by the life pass with its own `forget` row and redacted copies, still continues it. `python -m brain.research.fork deposit` sends that copy again, as the life's account, and the writer replaces this one with it ("hello [forgotten]" readable again). The report counts `deposited_forks`. |
| Every other file in `research/`, beside the checkpoint, or in a `--sweep FOLDER` (such as `workspace/`) | Text and JSON files are redacted. Small torch files (up to 2 GB, such as the Mind's `.mind.pt`) are redacted through `torch.load`. Anything else that holds them (code, binary files) is reported, for the owner to edit: a name replaced inside code could break it. |
| **The registry** | `withdrawn` is set to the date and the entry is re-keyed `[forgotten] R01`. Their name is kept nowhere in clear, and their pseudonym stays taken. A salted digest of their name goes into `withdrawn_names`, apart from the entry ("Someone who withdrew", above). Their join token file and its digest are deleted, and the visitors file is written again without them, with the digest: copy it to the world PC (`visiting.md`, "Join tokens"). |

**Then it checks**:

- the chain verifies (the routine check: the closed days it rewrote are walked row by row,
  the others confirmed by their digest; `capture.md`, "Checking the chain");
- every redacted copy matches its `forget` row;
- the lifelog's word index has no entry for their name or id;
- neither a word search nor a meaning search for their sentences finds them;
- the people memory has no record of them;
- every fork's record verifies, and so do its redacted copies; so does every fork's record
  kept on the research side;
- **a scan of the bytes** of every file under the record, the checkpoint folder (memory
  included), the forks, the household's memories (when here), the journal and every
  `--sweep` folder finds no name and no run of their words. Between two accounts the
  record pass scans `research/` and the life pass the rest.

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
Passes:
  the life's stores (the life pass): done
  the record (the record pass): done
Checks:
  chain: ok: intact: 17 rows, ...
  redactions: ok: 4 rows with redacted copies, each as its forget row committed
  lifelog: ok: 21 rows; neither word nor meaning search finds them
  people_memory: ok: no record of them
No file it reached (the record, the life's checkpoint folder and memory, its forks, its journal, and the household's memories if they are here) holds their name or their words.
```

A dry run (`--dry-run`, or `show --holdings`) gives the same numbers and changes nothing.
Between two accounts it runs both passes too, and needs neither the life stopped nor
anything held. This is the answer to "what do you keep about me?". If forgetting stops
part-way, running `withdraw` again finishes it (above, "Two passes, one plan"). The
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
     way (`ResearchPaused`). The pause is read from the record, from rows only the writer
     writes: a `welfare` row that ended sessions, unless a `welfare.lifted` or
     `welfare.resume` row came after it. It survives restarts.
   - **the next night lifts it, by the writer's clock.** The night's `report` row is the
     life's own, so it lifts nothing by being there: the record's writer judges it as it
     arrives, by its own clock on the house's wall clock (Europe/Oslo, `world/locale.json`).
     Only the first report of a night that arrives inside the night (01:00-05:00, or the
     window the writer is given: `--night-window`, `$HBP_NIGHT_WINDOW`), after the welfare
     row, lifts the pause; the writer then writes a `welfare.lifted` row (`{"by": "night",
     "night", "report", "at", "zone", "window", "paused_by", "rule"}`). A report at another
     hour, or a second one the same night, is kept as a plain row, and the writer adds a
     `note` saying it lifted nothing, and why. A time in the row itself is never read: the
     writer gives every row its time (`docs/security-review.md`, H1). A night run outside
     the window (accelerated days, a shrunk window for a test) does not lift it.
   - **the owner can lift it sooner**, on the life's machine, with
     `python -m brain.research.recorder resume --reason TEXT` where the record has its own
     writer, else `python -m brain.research resume --life http://127.0.0.1:8080 --reason
     TEXT`; either writes a `welfare.resume` row with the reason. Only the owner can.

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
- **`scripts/enrol_owner.py`**: `--role researcher|guest`, `--relation` and `--registry`
  (`--registry -` reads one entry on standard input, from `participants show NAME
  --as-registry`, so the life's account can enrol without reading the record's folder).
- **`brain/research/recorder.py`**: the owner-only `forget` operation (plan, record pass,
  release), and the hold on rows that name a person being forgotten.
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
   written back. The household pass on the world PC refuses while it runs (above).
10. **The consent text says that a salted digest of a withdrawn person's name is kept**
    (decided). Since `docs/soak.md` J, withdrawing keeps one ("Someone who withdrew",
    above), so they are not taken in again as a stranger. `consent.md` version 1 said
    their name is removed; the owner chose to say so in the text, which is now version 2
    (`CONSENT_VERSION`), and to ask everyone who agreed to version 1 to read it and agree
    again before their next session (above, "Consent").
