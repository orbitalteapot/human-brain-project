# Research: the shared contract

Researchers visit the entity in its house to see how it reacts, and analyse what
happened afterwards. Four parts build on one record. This page fixes what they share;
each part documents itself beside it (`capture.md`, `protocols.md`, `analysis.md`,
`governance.md`).

## 1. The record

`brain/research/record.py` is the record: rows, kinds, fields, sessions, the hash chain,
forgetting (`erase`), listeners. Its module docstring is the reference. Parts add new
row kinds or fields when they need them, and document them in their own page. They never
change what an existing kind or field means. A new data field that may hold a person's
name goes into `record.MAY_NAME` (sealed in new rows, so it can be forgotten; older rows
still verify), never into `PERSONAL`.

The record lives in `research/` beside the checkpoints (on the Spark), is never
committed, and is protected from self-change. One process writes it: the life.

**The world's side** (`replay` rows, `docs/research/replay.md`). While a session is open
the world records its global state (who is where, posture, what they hold, doors, lights,
a robot body's skill and battery) as snapshot files in `research/replay/` (the reference
world in process) or on the world PC (the realistic world, `--snapshots DIR`; the
reference server likewise). The life wires this up itself (`replay.wire(record, world)`
in `live_in_world.py`): a session's `session.begin` row starts a segment, its
`session.end` row seals it, and each sealed file gets a `replay` row — its SHA-256, so
the file verifies against the chain (`python -m brain.research.replay SID --verify`).
A file still open when the life stops is sealed then, and gets its row before
`life.stop`.

## 2. The participants registry: `research/participants.json`

```json
{
  "version": 1,
  "people": {
    "Anna": {
      "pseudonym": "R01",
      "role": "researcher",
      "consent": {"date": "2027-01-05", "text_version": "1",
                  "recorded": ["words", "voice", "face", "movement"]},
      "withdrawn": null
    },
    "Owner": {"pseudonym": "O01", "role": "owner", "consent": {...}, "withdrawn": null},
    "Marit":  {"pseudonym": "H01", "role": "household", "consent": null, "withdrawn": null},
    "[forgotten] R02": {"pseudonym": "R02", "role": "researcher", "consent": {...}, "withdrawn": "2027-02-01"}
  },
  "withdrawn_names": {"salt": "9f1c...", "names": ["4be0..."]}
}
```

- The key is the person's name as the world knows them: the visitor's `--name`, or a
  household member's card name.
- `role` is one of `owner`, `researcher`, `guest` or `household` (the household are the
  house's small models, not people).
- `pseudonym` is stable and never reused. Exports replace names with pseudonyms.
- `withdrawn` is null, or the date the person withdrew and was forgotten. A withdrawn
  person's entry is re-keyed `"[forgotten] R01"`: their name is kept nowhere in clear,
  their pseudonym stays taken, and their rows in the record are erased (`governance.md`).
- `withdrawn_names` (top level, once someone has withdrawn): `{"salt", "names"}`, the
  SHA-256 of `salt:name` of each person who withdrew, twice where the two differ: the name
  stripped and lower-cased (`world.join_tokens.name_digest`, as the realistic world computes
  it), and its folded form (`fold_name`: letter case, folded letters such as `ß` as `ss`,
  accents composed, decomposed or left out), which every spelling of it shares; sorted, with neither their pseudonym nor a
  date beside it. A session or a join that names them is refused by it (section 3). They
  come back only by consenting again (`participants add`): a new entry and a new
  pseudonym, never the old one, and their digest leaves the list.
- `issued` (top level): the highest number given per pseudonym letter, so a pseudonym is
  never given twice. `enrolled` (an entry's, optional): when and what was enrolled into
  the people memory (`{"date", "with": ["voice", "look"]}`). `join` (an entry's, for
  people who visit): the SHA-256 of their join token and when it was issued; the token
  itself is in `research/join/<pseudonym>.token` (`visiting.md`, "Join tokens").
- Governance (`brain/research/participants.py`) writes this file; analysis reads it.

## 3. The life's research API

The research API is served by the life's page server (`--port`, 8080 on the Spark). The
life owns the record's writer lock, so every write while it lives goes through this API.

- Every call needs `Authorization: Bearer <token>`. The token is read from
  `research/.token`: made at the life's first start, owner-only (0600), and reused after
  that. A copy goes to each researcher.
- Callers must be on the home network (`world/home_network.py`). Anyone else is refused.

| Method and path | Body | Answer |
|---|---|---|
| `GET /api/research/head` | | `{"seq", "hash", "day", "t"}` |
| `GET /api/research/sessions` | | `[session info, ...]` (as in `sessions/<id>.json`) |
| `POST /api/research/sessions` | `{"title", "protocol", "participants": [{"name","role"}], "learn", "notes", "live", "who", "meta"}` | `{"id"}` |
| `POST /api/research/sessions/<id>/end` | `{"reason", "who"}` | session info |
| `POST /api/research/markers` | `{"label", "note", "who"}` | the row |
| `POST /api/research/notes` | `{"text", "who"}` | the row |
| `GET /api/research/state` | | the newest `state` row, or `{}` |
| `POST /api/research/rows` | `{"kind", "data", "who", "tick", "request"}` | the row |
| `GET /api/research/alerts?n=20` | | `{"alerts": [alert, ...], "paused": pause or null}` |
| `POST /api/research/resume` | `{"reason", "who"}` | the `welfare.resume` row |
| `POST /api/research/save` | `{}` | `{"saved", "t", "seconds", "recent"}` |

- `title` (sessions), `label` (markers), `text` (notes) and `reason` (resume) are
  required. `learn` and `live` are a literal `true` or `false`, and both default to
  `true`: a session is learned from unless it asks not to be (section 4). `who` is who
  did it (a name), on any call that takes it. `meta` is an object kept in the session's
  file as it is given (for example `{"blind": true}`). Fields the API does not know are
  ignored.
- `POST /api/research/rows` (added by protocols, `docs/research/protocols.md`) takes only
  the rows a protocol or the daily battery writes from outside the life: `scenario`,
  `measure`, `protocol.step`, `perturbation`, `experiment`, `household` (a protocol set the
  household's mode, `household.md`), and a study's `prereg` and `coding` (`rigour.md`). The server hands the body to
  `brain.research.rows.accept(record, body)`, which checks it and writes it; a refusal is
  400 with its reason. Every other row is the life's own, or has its own call. `request`
  (optional, 32 hexadecimal digits) names the delivery: the record writes a request id
  once, so a row sent again (its answer was lost, or it went round the life into the record
  directly, as the daily battery's measures do) is answered with the row already written.
- `GET /api/research/alerts`: the newest welfare alerts, newest last (`governance.md`,
  "Welfare"; each is the `welfare` row's data with its `t`, `seq` and the `state` row it
  fired on), and the welfare pause in force, if any.
- **The welfare pause.** When a welfare rule ends sessions (reason `welfare`: sustained
  pain or distress), no research session may begin until after the entity's next night
  (the owner's decision, `governance.md`). `POST /api/research/sessions` then answers
  **423** with the reason in words (`{"error", "paused": {"seq", "t", "rule", "sessions",
  "message"}}`). The pause is read from the record (`brain/research/record.py`), from rows
  only the record's writer writes: a `welfare` row with `"action": "end_sessions"` later
  than the newest `welfare.lifted` and `welfare.resume` rows. It survives restarts. The
  writer writes `welfare.lifted` when the night's first `report` row arrives inside the
  night (01:00-05:00 in the house's time, or the writer's `--night-window`) by its own
  clock; a report at another hour lifts nothing (a `note` says so). The owner can lift it sooner
  with `POST /api/research/resume`, which is answered only on the life's own machine
  (loopback) and writes a `welfare.resume` row with the reason (409 when nothing is
  paused).
- `POST /api/research/save` asks the life to save itself now (its mind state, people and
  life memory, its Mind; between two ticks), so that a fork copied next is of its present
  (`protocols.md`, "Forks"). Answered only on the life's own machine (loopback), like
  `resume`; at most once every 10 s (sooner: the last save, `"recent": true`); 409 from a
  page with no living life, 503 when the save failed. It writes no row.
- **Participants** are checked against the registry (section 2) when it exists: a
  participant who withdrew is refused (403), by pseudonym or by the digest of their name
  (`withdrawn_names`), with a message that says they withdrew and come back only by
  consenting again. So is one given the role `household` under the name the registry has
  for a person (owner, researcher, guest), and a person's role under the name of one of
  the household: the record knows people by name and would take one for the other. A
  name the registry does not have may take part, and a `note` row in the session says so.
- **Sessions nobody ends.** The life ends every open session as its night begins
  (bedtime), and one begun while it slept as it wakes (`session.end` with reason `night`,
  `who` empty); and one open longer than `--research-max-session-hours` (default 12; reason
  `timeout`), looked for once a minute and when the life starts, as is a session a night
  came for while no life ran (reason `night`). `night`, `timeout` and `welfare` say that no
  person ended the session: `end` refuses them as a person's reason (400).
- 400 for a malformed field, 404 for a session that is not open, 401 without the token,
  403 off the home network.

`python -m brain.research begin|end|mark|note|state|alerts|resume --life http://spark:8080`
calls this API from any researcher's PC (`resume` from the life's own machine only).
Without `--life` the same commands write the record at `--root` directly, when no life
holds it, under the same rules (the pause, the registry).

## 4. Learning from a session

`learn: false` on a session means the night does not learn from what happened while it
was open. That covers its relived stretches, the journal lines written during it, and
practice drawn from it. The session is still recorded and remembered. The rows carry the
session's id, and `ResearchRecord.learning()` says whether anything open asked not to
be learned from.

No session outlives its night (section 3): the night ends it before it learns, so a
`learn: false` session covers at most the rest of the day it began in (or, begun while it
slept, the rest of that night).
