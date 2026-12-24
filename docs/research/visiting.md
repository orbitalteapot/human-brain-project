# Research: visiting the entity

A researcher visits the entity the way the owner does: as a person in its house, through
the realistic world's visit client (`docs/realistic-world.md`, "Visit as the owner"). In
research mode the same client also writes to the research record: it begins and ends
**sessions**, drops **markers** at the moments that matter, and writes **notes**. An
**observer panel** shows the entity's inner state while you watch it react. Everything
goes through the life's research API (`contract.md`, section 3). The code is
`world/realistic/scripts/visit_research.gd`.

## Before the visit

- **The token.** The life makes `research/.token` on the Spark at its first start. Copy
  it to your PC once and keep it owner-only (`chmod 600`). Give the client the file, not
  the token itself: a token typed on the command line can be seen in the process list.
- **Your name.** `--name` is the name the world, the household and the record know you
  by. It is the key of your entry in `research/participants.json` (`contract.md`,
  section 2), so use the name governance registered with your consent.
- **The network.** The life's address must be on the home network: a private, loopback,
  link-local or private-overlay (Tailscale) address, or a name that resolves only to
  those. These are the ranges in `world/home_network.py` and `minds.gd`. The client
  refuses any other address and the visit goes on without research.

## Start

```bash
# A researcher's visit, the observer panel open from the start
$GODOT --path world/realistic -- --visit worldpc:8800 --name Anna \
    --research http://spark:8080 --research-token-file ~/hbp/research.token \
    --research-with "Ben,Cleo:guest" --protocol mirror-mark \
    --marker-labels "mark placed,looked at mirror,touched mark" --observer

# A blind observer: no view of its inner state, and the session says so
$GODOT --path world/realistic -- --visit worldpc:8800 --name Ben \
    --research http://spark:8080 --research-token-file ~/hbp/research.token --blind

# A scripted protocol: begin when the visit joins, two markers, end
$GODOT --path world/realistic -- --visit worldpc:8800 --name Anna \
    --research http://spark:8080 --research-token-file ~/hbp/research.token \
    --research-begin "Mirror mark, visit 1" --protocol mirror-mark --no-learn \
    --research-mark "mark placed" --research-mark-after 30 \
    --research-mark "looked at mirror" --research-end --research-end-after 120
```

| Option | |
|---|---|
| `--research URL` | the life's page server (`http://spark:8080`; `http://` is assumed when no scheme is given) |
| `--research-token-file PATH` | a copy of `research/.token` (or `--research-token TOKEN`) |
| `--research-with "Ben,Cleo:guest"` | more participants in the sessions you begin. Each is a researcher unless a role is named after `:` (`owner`, `researcher`, `guest`) |
| `--protocol NAME` | the protocol the sessions follow |
| `--no-learn` | sessions are begun with `learn: false`, so the night does not learn from them (`contract.md`, section 4) |
| `--marker-labels "a,b,c"` | the marker palette: up to nine labels, on the number keys |
| `--observer` | open the observer panel at start |
| `--blind` | no observer panel at all, and sessions are begun with `"meta": {"blind": true}` |
| `--research-begin "title"` | begin a session as soon as the visit is in the world (as `--say` speaks) |
| `--research-mark "label"` | a marker, after the session began. Repeat it for more, in order. Each waits `--research-mark-after` seconds (the nearest such option before it on the command line, else the first one given, else 1 s) after the step before it |
| `--research-end` | end the session after the last marker, `--research-end-after` seconds later (default 1) |

Your participants are you (role `researcher`) and the names in `--research-with`.

## Keys

The research keys are also in the F1 help. While you type in a research line, walking
and the other keys pause, as they do while you talk.

| Key | |
|---|---|
| F2 | the observer panel on/off (never with `--blind`) |
| F3 | begin a session: type its title, Enter (Esc cancels) |
| F4 | end the open session. Press it twice within 3 s, so a stray key does not end it |
| F5 | a marker: then 1–9 for a palette label, or 0 (or Enter) to type a label. Esc closes the palette |
| F6 | a note: type it, Enter |

The palette takes the number keys only while it is open, so they still choose films
when the film list (T) is open instead.

## What you see

Everything for research is at the top right, away from the status line, the help, the
film list (left) and the talk (bottom left).

- **The session line**: `RESEARCH   session s-20270105-140212-a1b2   12:34`. The
  session's id and how long it has been open. It also says `not learned from` with
  `--no-learn` and `blind` with `--blind`. It reads `no session (F3 begins one)` when
  none is open.
- **Confirmations** under it, for 8 s each, with the record's row number. For example
  `marker 'mark placed' · seq 10432`, `note · seq 10433`, and
  `session s-... ended, rows 10398 to 10441`. A marker dropped with no session open
  says so.
- **Errors**, plainly, for 15 s, prefixed `error:`, such as
  `error: begin session: HTTP 401, the token was refused: ...` or
  `error: marker: cannot connect (http://spark:8080)`. The full line of every
  confirmation and error is also in the talk log, bottom left.
- **The welfare pause.** After a welfare rule ended a session for sustained pain or
  distress, no session may begin until after the entity's next night (`governance.md`),
  and the life's API answers a begin with 423 and the reason in words. The session line
  then reads `PAUSED: no session until after its next night (F3 tries again)`, the
  reason itself stays under it in orange, word for word, until a session begins (for
  example `Research is paused. No research session may begin until after its next
  night: the welfare rule 'pain' ended the research sessions at 2027-01-05 14:02 UTC
  (...). The owner can lift this sooner: ...`), and the talk log has the same line
  (`research paused: begin session refused. ...`). No status code is shown. F3 tries
  again: the owner may have lifted the pause.
- **The observer panel**, below them: its inner state from the newest `state` row
  (`GET /api/research/state`, asked once a second, only while the panel is open). It
  shows:
  - the row's number and age (`STALE` past 10 s, when the life has stopped sampling);
  - awake or ASLEEP, and the night's phase;
  - valence, a bar from the middle from -1 to 1 with its value and a word
    (`+0.32 pleasant`, `-0.31 unpleasant`);
  - arousal, confidence and disturbance;
  - each need, 0 met to 1 pressing;
  - the top three actions of its policy, with their probabilities;
  - where it is, its posture and what it holds.

  Every bar has a text label and its number beside it. Colour never carries meaning
  alone: needs and the other bars are one colour, and valence is blue above zero and
  orange below, which the sign and the word also say. While a book's page is open on
  the right, the panel moves to its left.

## Blind mode

A blind observer must not see the entity's inner state. `--blind` removes the observer
panel: F2 only says it is off, and the client never asks for `/api/research/state`.
Sessions you begin carry `"meta": {"blind": true}` in the request, which the record
keeps in the session's file (`sessions/<id>.json`), so analysis can tell blind ratings
from sighted ones.

## What is recorded

Each call is one row in the record (`brain/research/record.py`):

| You | Row | Data |
|---|---|---|
| begin (F3, `--research-begin`) | `session.begin` | `title`, `protocol`, `participants`, `learn`, `notes` (empty), `live: true`; `who` is you; `meta` goes to the session's file |
| end (F4, `--research-end`) | `session.end` | `reason`: `ended from the visit` or `scripted end` |
| marker (F5, `--research-mark`) | `marker` | `label`, `note` (empty); `who` is you |
| note (F6) | `note` | `text`; `who` is you |

While your session is open, everything the life records anyway carries the session's
id. That covers what it heard (you included), what it said and did, its sampled state,
the world's events and its nights. Titles, labels, notes, participants and `who` are
personal fields, so a participant can be forgotten later without breaking the chain.
`reason` is not, so the client never puts a name in it.

## Safety and failures

- The token goes only in the `Authorization: Bearer` header, only to the research
  address that was checked, and redirects are not followed. It is never shown on screen
  or logged; an error that echoed it would show `[token]` instead.
- Every call is asynchronous (Godot's HTTPRequest), so the visit never waits for the
  API. Writes go one at a time and in order, so a session is begun before its markers
  are sent.
- If the session does not begin (a wrong token, the life not running, the welfare
  pause), the scripted markers and end are not sent: there is no session to put them
  in. The client says so, and the visit goes on.
- At start the client lists the record's sessions (`GET /api/research/sessions`). If
  one you are a participant of is still open (your client closed mid-session), it is
  taken up, so F4 or `--research-end` can end it. Nothing new is begun while it is
  open. Without the client, `python -m brain.research end` ends a session.

## Tested

`tests/test_research_visit.py` runs the realistic world under Godot headless and the
visit client against a stand-in research API that checks the token and keeps every call.
It covers:

- a scripted session (begin, two markers, end): exactly those calls, in order, with the
  bodies above and the token on every call, with the panel's state requests;
- `--blind`: `meta.blind` is sent and `/api/research/state` is never asked for;
- a wrong token: the 401 is shown, no marker is sent without its session, and the
  visit goes on;
- an address off the home network: refused, with no call made;
- a session left open: taken up and ended, and another researcher's session is left
  open;
- the welfare pause: the begin answered 423 is said in the API's own words (no status
  code), no scripted step is taken, and the visit goes on.

Under Xvfb the HUD, the panel, the palette and the typed line were rendered and looked
at for overlaps, and so was the welfare pause (the session line, the reason under it,
the panel below that). A real researcher's PC, VR and the life's own API (another part)
were not run here.
