# Research: visiting the entity

A researcher visits the entity the way the owner does: as a person in its house, through
the realistic world's visit client (`docs/realistic-world.md`, "Visit as the owner"). In
research mode the same client also writes to the research record: it begins and ends
**sessions**, drops **markers** at the moments that matter, and writes **notes**. An
**observer panel** shows the entity's inner state while you watch it react. Everything
goes through the life's research API (`contract.md`, section 3). The code is
`world/realistic/scripts/visit_research.gd`.

## Before the visit

- **Your join token.** Nobody can join the world under your name but you. When the owner
  adds you (`./hbp participants add Anna --role researcher --consent-version 2` in the
  containers; `python -m brain.research.participants add ...` without), you are given a
  *join token*, a file (`research/join/R01.token` on the Spark, owner-only), which the
  owner hands you with the research token (`./hbp participants handover R01 DIR`:
  `DIR/R01.token` and `DIR/research.token`). Keep your copy owner-only
  (`chmod 600`) and give it to the visit client with `--join-token-file`. Without it, the
  world refuses to let anyone in under a registered researcher's name, and refuses you
  too. Lost it, or think someone saw it? The owner runs
  `python -m brain.research.participants token R01`, which issues a new one and stops the
  old one (see "Join tokens" below).
- **The research token.** The life makes `research/.token` on the Spark at its first start. Copy
  it to your PC once and keep it owner-only (`chmod 600`). Give the client the file, not
  the token itself: a token typed on the command line can be seen in the process list.
  The join token lets you into the world. The research token lets you write to the record.
  They are different files.
- **Your name.** `--name` is the name the world, the household and the record know you
  by. It is the key of your entry in `research/participants.json` (`contract.md`,
  section 2), so use the name governance registered with your consent. It must be the
  name your join token was issued for (case does not matter).
- **The network.** The life's address must be on the home network: a private, loopback,
  link-local or private-overlay (Tailscale) address, or a name that resolves only to
  those. These are the ranges in `world/home_network.py` and `minds.gd`. The client
  refuses any other address and the visit goes on without research. Any name will do,
  short ones too (`--visit pc:8800`, `--research http://vm:8080`): Godot's web client
  takes no host shorter than four letters, so the client resolves such a name once,
  checks that address, and sends its calls there with the name in their `Host` header
  (`world/realistic/scripts/address.gd`).

## Start

With the repository cloned on your PC (no set-up and no Docker needed there), `./hbp visit`
starts the visit client with the files the owner handed you. It fetches Godot the first
time, and passes anything after `--` to the client:

```bash
./hbp visit worldpc --name Anna --token ~/hbp/R01.token --research http://spark:8080 \
    -- --observer --protocol mirror-mark --marker-labels "mark placed,looked at mirror,touched mark"
```

`--research` is the life's page server on the Spark, port 8080, which serves the research
API (`/api/research/...`; the research page on port 8090 only reads the record). The research
token is taken from `research.token` beside your join token, or `--research-token FILE`.
`--no-mic` if you have no microphone, `--vr` for a headset. The same visits with the Godot
client itself:

```bash
# A researcher's visit, the observer panel open from the start
$GODOT --path world/realistic -- --visit worldpc:8800 --name Anna --join-token-file ~/hbp/R01.token \
    --research http://spark:8080 --research-token-file ~/hbp/research.token \
    --research-with "Ben,Cleo:guest" --protocol mirror-mark \
    --marker-labels "mark placed,looked at mirror,touched mark" --observer

# A blind observer: no view of its inner state, and the session says so
$GODOT --path world/realistic -- --visit worldpc:8800 --name Ben --join-token-file ~/hbp/R02.token \
    --research http://spark:8080 --research-token-file ~/hbp/research.token --blind

# A scripted protocol: begin when the visit joins, two markers, end
$GODOT --path world/realistic -- --visit worldpc:8800 --name Anna --join-token-file ~/hbp/R01.token \
    --research http://spark:8080 --research-token-file ~/hbp/research.token \
    --research-begin "Mirror mark, visit 1" --protocol mirror-mark --no-learn \
    --research-mark "mark placed" --research-mark-after 30 \
    --research-mark "looked at mirror" --research-end --research-end-after 120
```

| Option | |
|---|---|
| `--join-token-file PATH` | your join token: you join the world under `--name` with it, and nobody else can |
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

## Your voice

With `--mic` (hold V to speak) and a world started with `--asr`, what you say becomes
words through the ASR host (`world/asr_host.py`: Whisper on the GPU PC). Whisper can
invent a phrase from silence or room noise ("Thank you for watching."). So:

- The host drops what Whisper's own defaults call silence or a repetition loop. If you
  press V and say nothing, usually nothing is heard. That is the filter working.
- Every line it passes is marked as recognised (`source: "speech"`) and carries how sure
  the host was (`confidence`, 0 to 1; clear speech should score about 0.6 to 0.9, an
  estimate). Typed lines are
  `source: "typed"` and carry no confidence.
- Your talk log shows it: `you (voice, confidence 0.83): is the kettle on?`, with
  `: unsure` added below 0.5. If the words are wrong, say it again, type it, or add a note
  (F6).
- The entity hears a line below 0.5 marked unclear, and a little quieter. It is never
  dropped.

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
the world's events and its nights. A `heard` row says where its words came from
(`source`: `typed`, `speech`, `household` or `world`) and, for speech, how sure the ASR
host was (`confidence`). Titles, labels, notes, participants and `who` are
personal fields, so a participant can be forgotten later without breaking the chain.
`reason` is not, so the client never puts a name in it.

## Join tokens

Who may join the world under which name (both worlds, the same rules:
`world/join_tokens.py`, `world/realistic/scripts/net_join.gd`; `docs/security-review.md` H5):

| Who | Joins with | Under |
|---|---|---|
| the being (the life) | the world's **being token** (`world/realistic/.being-token` on the world PC; the life keeps a copy), or the admin token | its own name, never a visitor's or a guest's |
| a registered person (owner, researcher, guest of the record) | their own **join token** | the name it was issued for |
| the owner, as a visitor (`./hbp visit`) | their own **join token** (`~/.config/hbp/owner.token`: `./hbp up` registers them) | their visitor name |
| the owner's tools (scenarios, the remote, the raw client on the world PC) | the world's admin token | any name |
| anyone else | nothing | "guest 1", "guest 2", ... and only if the world was started with `--allow-guests` (off by default) |

How a join token gets from the owner to the world and the visit client:

1. **Issued.** `python -m brain.research.participants add NAME --role researcher ...`
   (or `--role owner|guest`) writes a fresh token to `research/join/<pseudonym>.token`
   (0600, in a 0700 folder) and keeps only its SHA-256 in the registry (`"join"`). It
   prints the file's path, never the token. The household's models are not given one: they
   do not visit.
2. **To the world PC.** The same command writes the **visitors file**,
   `research/visitors.json` beside the registry (names and digests, no tokens; owner-only,
   or readable by the record's readers' group on the Spark with its own accounts), again on
   every change, together with the registry. The owner copies it to the world PC, to
   `world/visitors.json` there, as the admin token is copied the other way:
   `scp research/visitors.json worldpc:human-brain-project/world/visitors.json`
   (`/srv/hbp/research/visitors.json` with the record's own account). The world
   reads it again whenever it changes. No restart is needed. A world started with
   `--visitors-file PATH` reads that file instead.
3. **To the researcher.** The owner gives the researcher their token file (a USB stick,
   or `scp` to their own account). They keep it owner-only and start the visit client with
   `--join-token-file`.
4. **Joining.** The visit client sends the token in its `join` message, and only there.
   The world compares its SHA-256 with the visitors file's and lets them in under the
   registered spelling of their name. A wrong or missing token gets a refusal, and the
   client shows it. The world closes a connection after five refused tokens.

**A new token.** `python -m brain.research.participants token R01` issues a new token and
rewrites the visitors file. The old token stops working once the new file is on the
world PC. **Withdrawing** (`participants withdraw R01`) deletes the token file and the
digest, and takes the name out of the visitors file, which keeps instead a salted digest
of it (`"withdrawn": {"salt", "names"}`; never the name). Copy the file to the world PC
again so the name leaves the world PC too. From then on a visitor's join under that name
is refused, with any token (the owner's too) and with guests let in, and the refusal says
they withdrew. They come back only by consenting again: a new registration, a new
pseudonym and a new token, and the digest leaves the file (`governance.md`, "Someone who
withdrew"). `participants visitors` rewrites the file on its own.

**Guests.** A guest of the record (someone who consented, role `guest`) is a registered
person and joins with their own token. `--allow-guests` is for unregistered visitors. They
take part only as "guest N": their words are recorded under that name, not their own.

**The owner** visits with a join token of their own, as everyone else does. `./hbp up` on
the Spark registers them once, under their visitor name (the life's `--owner`: the avatar
`./hbp setup spark` asked for, `Owner` by default), with the role `owner` (`O01`; no consent
record for that role), as the record's account, and writes the token to
`~/.config/hbp/owner.token` (0600) and the visitors file with it: straight into the world on
one machine; otherwise copy it to the world PC (`./hbp visitors --install` there). A later
`./hbp up` only looks; if `owner.token` is missing it issues a new one (`participants
token`, which stops the old one) and says so. `./hbp visit [WORLD]`, on the owner's PC, the
world PC or the one machine, joins with that file (copied from the Spark once: `scp
spark:.config/hbp/owner.token ~/.config/hbp/`; it says so when it is missing), never with
the world's admin token: a visit needs no more than to be let in under one's name. The raw
client given no `--join-token-file` still joins with the world's admin token file
(`--admin-token-file`, default `world/realistic/.admin-token`): the world PC without
containers, and `--local`.

**Who may not visit in person.** A registered researcher or guest who did not agree that
their movement may be recorded, or whose consent is to an older version of the text, is
listed in the visitors file under `refused` (`{name: why}`); both worlds refuse a join under
that name, with their own token, the admin token or as a guest, and say why. They visit
once they have agreed (`participants consent`) and the visitors file is copied again.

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
  open. Without the client, `python -m brain.research end` ends a session. One left open
  is ended by the life at its night, or after 12 hours (`capture.md`, "No session
  outlives its night"); the client then finds nothing to take up.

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

Every visit there joins with its own join token. `tests/test_visit_address.py` checks the
client's addresses under Godot: short, long and IPv6 hosts split and joined, the world's
WebSocket address for each, and a real call to a short name arriving at its address with
the name in its one `Host` header (a short name the test's own table resolves: this
machine has no `pc` to resolve). `tests/test_security_join.py` covers the
join rules on both worlds (the being without its token, a researcher without theirs or
with another's, guests only with `--allow-guests`, a browser from another origin, the
cap on sessions, a flood, a guesser), the visit client joining with its token and refused
without it, and the participants command issuing, reissuing and withdrawing tokens.
`tests/test_hbp.py` covers the owner's registration in `./hbp up` (once; a missing token
issued anew, the old one refused; 0600) and `./hbp visit`'s command line for each PC, and
`tests/test_hbp_visit.py` runs that command line headless against the Godot world: the owner
let in under their name with their own join token, another token refused.

Your voice: `tests/test_asr_host.py` checks the host's confidence and what it drops with
a fake recogniser (no Whisper is loaded), and, under Godot, that a spoken line reaches the
entity as `source: "speech"` with its confidence, a typed one as `typed`, and that the
world tells the visit client the same of your own lines. The talk log's
`(voice, confidence ...)` note was checked by calling it under Godot, not on screen. The
real Whisper's confidences on real voices were not measured here.

Under Xvfb the HUD, the panel, the palette and the typed line were rendered and looked
at for overlaps, and so was the welfare pause (the session line, the reason under it,
the panel below that). A real researcher's PC, VR and the life's own API (another part)
were not run here.
