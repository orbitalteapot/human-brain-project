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
    "Mara":  {"pseudonym": "H01", "role": "household", "consent": null, "withdrawn": null}
  }
}
```

- The key is the person's name as the world knows them: the visitor's `--name`, or a
  household member's card name.
- `role` is one of `owner`, `researcher`, `guest` or `household` (the household are the
  house's small models, not people).
- `pseudonym` is stable and never reused. Exports replace names with pseudonyms.
- `withdrawn` is null, or the date the person withdrew and was forgotten. A withdrawn
  person's entry is re-keyed `"[forgotten] R01"`: their name is kept nowhere, their
  pseudonym stays taken, and their rows in the record are erased (`governance.md`).
- `issued` (top level): the highest number given per pseudonym letter, so a pseudonym is
  never given twice. `enrolled` (an entry's, optional): when and what was enrolled into
  the people memory (`{"date", "with": ["voice", "look"]}`).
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
| `POST /api/research/sessions` | `{"title", "protocol", "participants": [{"name","role"}], "learn", "notes", "live"}` | `{"id"}` |
| `POST /api/research/sessions/<id>/end` | `{"reason"}` | session info |
| `POST /api/research/markers` | `{"label", "note", "who"}` | the row |
| `POST /api/research/notes` | `{"text", "who"}` | the row |
| `GET /api/research/state` | | the newest `state` row, or `{}` |
| `POST /api/research/rows` | `{"kind", "data", "who", "tick"}` | the row |

`POST /api/research/rows` (added by protocols, `docs/research/protocols.md`) takes only the
rows a protocol or the daily battery writes from outside the life: `scenario`, `measure`,
`protocol.step`, `perturbation` and `experiment`. The server hands the body to
`brain.research.rows.accept(record, body)`, which checks it and writes it (a refusal is
`RowRefused`: answer 400 with its text). A life without this call answers 404, and the
protocol client then writes the row as a `note` holding its JSON.

`python -m brain.research begin|end|mark|note --life http://spark:8080` calls this API
from any researcher's PC.

## 4. Learning from a session

`learn: false` on a session means the night does not learn from what happened while it
was open. That covers its relived stretches, the journal lines written during it, and
practice drawn from it. The session is still recorded and remembered. The rows carry the
session's id, and `ResearchRecord.learning()` says whether anything open asked not to
be learned from.
