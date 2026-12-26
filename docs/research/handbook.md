# The researcher's handbook

This handbook is for a researcher who visits the entity and analyses what happened. It
goes task by task, from consent to the study report, with the exact commands. The
detail behind each step is in the part it links to ([README.md](README.md) lists them
all). Written on 24 December 2026, for consent text version 2; version 3 (training trips) since.

**Names used here.** `spark` is the DGX Spark, where the entity's brain lives and the
record is kept. `worldpc` is the PC that serves the house. Put the real addresses of your
home network in their place. Port 8080 on the Spark is the life's page (the research API
is under it), port 8090 is the research page, and port 8800 on the world PC is the house.
Your own files go in `~/hbp/` on your PC. `R01` stands for your pseudonym.

## 1. What this is

A developmental artificial brain lives with a body in a simulated house. It learns from
what happens to it by day, and at night (01:00 to 05:00, Spark time) it sleeps and its
weights change. You visit it in the house through an avatar, as a person, to see how it
reacts. A tamper-evident record keeps what it heard, said and did, its inner state, and
your sessions, markers and notes. Afterwards you analyse that record.

The other people in the house (Marit, Tobias, Ingrid and Nora) are small models playing a role.
They are not people ([../people.md](../people.md)).

## 2. The house rules

These are the owner's decisions. They hold in every session, whatever the protocol.

| Rule | What you do |
|---|---|
| **What you are, and what it is.** | If it sincerely asks what you are, or what it is, say **"That's a question for the owner."** Do not claim to be human. Do not say what you are or what it is. Drop a marker or a note each time it asks. The household follows the same rule. |
| **What it knows about you.** | Nothing but what it meets. When you are enrolled it is not told who you are or what you are to it. Do not tell it either. |
| **It may refuse.** | It can always say no to what you ask. Do not coerce it: no repeating a request to wear it down, no threats, no making it uncomfortable until it gives in, no using hunger, pain or the household as pressure. Record the refusal (section 12). |
| **Welfare stops.** | Sustained pain (0.6 or more for 30 s) or distress (valence -0.6 or lower with arousal 0.7 or higher for 60 s) ends the open sessions with reason `welfare`. A protocol in progress stops. **No research session may begin until after its next night.** The night counts only as the record's writer sees it, by its own clock: the night's first report arriving between 01:00 and 05:00, house time. Nothing the entity writes at another hour lifts it. Only the owner can lift that pause sooner. When the owner or an alert says stop, you stop. |
| **Learning.** | By default the night learns from your session like the rest of its life. Ask otherwise with `--no-learn` (visit client, command line) or `learn = false` (protocol). Either way the session is recorded and it remembers it. |
| **Perturbing it.** | Protocols that deliberately perturb it run **on a copy** (a fork) by default. A `perturb` step can never run on the living entity. |
| **Your data.** | Kept on the owner's machines at home, for the life of the project. Every enrolled researcher may see the identified record. Exports and reports are pseudonymised by default. Nothing goes to the internet or a cloud service. |
| **Withdrawal.** | Anyone may withdraw at any time and be forgotten ([consent.md](consent.md)). What its weights already learned stays: the owner has decided it is never rolled back to an earlier checkpoint. |
| **After someone withdraws.** | Delete raw exports and your own notes that carry their name or pseudonym. Finished analyses of pseudonymised data may stay. |

One more rule is the record's own, not the owner's: **no session outlives its night.** Its
night (01:00) ends every session still open, before it learns, and it ends one begun while
it slept as it wakes; a session open 12 hours ends too. So `--no-learn` never lasts past
the night it was in. End your sessions yourself; the record marks the others "ended by the
night" or "open too long" (section 5).

## 3. Consent and enrolment

The owner does this with you once, before your first visit.

1. **Read the consent text**, [consent.md](consent.md) (version 3). Tick what may be
   recorded about you: words, voice, face, movement. Sign the last page. When the text
   changes, you read it and agree again before your next session: until the owner records
   that, a session that names you is refused, saying so (version 2 added that a salted
   fingerprint of a withdrawn person's name is kept; if you agreed to version 1, read it
   again). Version 3 adds training trips, the life trained for a while on a rented machine
   outside the house: if you agreed to version 2 you take part as before, and your voice
   prints and face views stay at home on a trip until you agree to version 3.
2. **The owner registers you** on the Spark. You get a pseudonym (`R01`, `R02`, ... for
   researchers; `G01`, ... for guests) that is never given to anyone else. The name you
   are registered under is the name you visit under, so choose it now. The owner's steps
   are in [../operations.md](../operations.md), section 6.
3. **Your voice (optional).** If you agreed that your voice may be recorded, the owner
   can enrol it (and how your avatar looks) so the entity knows you from your first
   visit. Bring a recording of you speaking naturally for 10 to 30 seconds (WAV or any
   audio file). It is kept as a voice signature and a 512-number voice print, not as
   audio. Without enrolment it learns you by meeting you.
4. **You receive two files.** Keep both owner-only on your PC and never paste them into
   a command line or a chat.

   | File | What it opens |
   |---|---|
   | `R01.token` | your **join token**: lets you into the house under your name, and nobody else under it |
   | `research.token` | the **research token**: a copy of `research/.token`, for the research API and the research page |

   ```bash
   mkdir -p ~/hbp && chmod 700 ~/hbp
   # copy the two files the owner gave you into ~/hbp, then:
   chmod 600 ~/hbp/R01.token ~/hbp/research.token
   ```

   Lost one, or think someone saw it? Tell the owner. A new join token stops the old one
   (`participants token R01`). The research token is shared by all researchers, so the
   owner decides whether to change it for everyone.

To see what is kept about you at any time, ask the owner (`participants show R01
--holdings`). To withdraw, tell the owner; you need not give a reason. After that, a
session or a visit under your name is refused, saying you withdrew. To take part again,
you consent again: you are registered anew, with a new pseudonym and a new join token.
Your old pseudonym stays with what was forgotten and is never given back.

## 4. Your PC

Your PC must be on the home network (or the owner's private overlay, such as
Tailscale). The tools refuse any other address.

```bash
git clone <the project's repository> ~/human-brain-project && cd ~/human-brain-project
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python world/realistic/get_godot.py                  # Godot 4, checked, into world/realistic/bin/
GODOT=$(python world/realistic/get_godot.py --print)
```

Your client draws the house as the project draws it; nothing else is downloaded. The
entity sees what the world PC renders, not what your PC renders.

Check that the life answers and that your research token works:

```bash
python -m brain.research alerts --life http://spark:8080 --token-file ~/hbp/research.token
```

It prints the newest welfare alerts and whether research is paused. A 401 means the
token is wrong; a 403 means your PC or the address is not on the home network. The life's
page accepts an IP address, a single-label name (`spark`) or a `.local` name. A longer
name works only if the owner lists it in `HBP_HOME_NAMES` on the Spark.

To save typing, put the common options in variables:

```bash
LIFE="--life http://spark:8080 --token-file $HOME/hbp/research.token --who Anna"
```

(`$RESEARCH_LIFE` can also stand for `--life`, and `$RESEARCH_TOKEN` for the token. A
token in a variable can leak into shell history and other programs; prefer the file.)

## 5. Visiting

The visit client is the realistic world's own client in research mode. Details:
[visiting.md](visiting.md).

### Start

```bash
$GODOT --path world/realistic -- --visit worldpc:8800 --name Anna --join-token-file ~/hbp/R01.token \
    --research http://spark:8080 --research-token-file ~/hbp/research.token \
    --marker-labels "turned to me,looked away,asked what I am,refused" --observer
```

- `--name` must be the name you were registered under (case does not matter).
- Add `--mic` to speak (hold V) and `--tts` to hear voices spoken. Your speech becomes
  words only if the world was started with the speech host (`--asr`); otherwise it
  reaches the entity as sound only. Typed lines (Enter) always reach it as words.
  Recognised lines are marked as speech and carry how sure the speech host was; see
  "Typed or spoken, and how sure" below.
- Add `--protocol NAME` to label the sessions you begin, `--no-learn` to keep them out of
  its nights, and `--research-with "Ben,Cleo:guest"` for others taking part with you.
- Always give `--join-token-file`, also on the world PC. Without it, the client on the
  world PC joins with the world's admin token, which is the owner's.

Walk with WASD, look with the mouse, Enter to talk, E to use what you look at, F1 for
help. The full key list is in [../realistic-world.md](../realistic-world.md), "Visit as
the owner".

### Typed or spoken, and how sure

Every line the entity hears says where its words came from (`source`):

| `source` | The words came from |
|---|---|
| `typed` | a person typing (the visit client's Enter, `talk.py`, the life's page) |
| `speech` | a person's voice, turned into words by the speech host (Whisper), the life's page's microphone, or a robot body's recogniser |
| `household` | the household's people |
| `world` | the world itself: a film or the radio, a protocol's scripted line, another being |

A row with no `source` was written before lines had one. A line heard by the life's page's
microphone also says which ear heard it (`ear`: `whisper` or `learned`).

Speech recognition can invent words from silence or room noise ("Thank you for
watching."). Two things guard against that:

- **The speech host drops** what Whisper's own defaults call silence (it thought nobody
  spoke, and was not sure of the words) or a repetition loop ("Thank you. Thank you.
  ..."). Press V and say nothing, and usually nothing is heard.
- **Every recognised line carries a `confidence`** from 0 to 1: how sure the host was of
  the words. It multiplies the model's average probability of the words it chose by its
  probability that someone spoke at all (`world/asr_host.py` gives the formula). Clear
  speech should score about 0.6 to 0.9 (an estimate, not yet measured on the real model).
  Below 0.5 the line is *unsure*: your talk log says
  `(voice, confidence 0.42: unsure)`, the session report says `speech 0.42, unsure`, and
  the entity hears the line marked unclear and a little quieter. It still hears it: an
  unsure line is never dropped once the host passed it. If it answers, it answers
  "(unclear) your words", so it may ask you again; and an unsure line never names it.

The confidence says how sure the recogniser was, not that the words are right. A sure
line can still be a mishearing, and an unsure one can be exactly what you said. When it
matters, type the line, or add a note (F6) with what you said.

### Sessions, markers, notes

| Key | What it does |
|---|---|
| F3 | begin a session: type its title, Enter (Esc cancels) |
| F4 twice within 3 s | end the open session |
| F5, then 1-9 | a marker from your palette (`--marker-labels`, up to nine); F5 then 0 or Enter to type a label |
| F6 | a note: type it, Enter |
| F2 | the observer panel on or off |

The session line at the top right shows the session's id and how long it has been open.
Each marker and note is confirmed there with its row number (`seq`). Everything the life
records while your session is open carries the session's id.

Markers and notes are kept word for word. Describe what happened; leave out real names.

### The observer panel and blind mode

The observer panel shows its inner state from the newest sampled row, once a second:
valence (blue above zero, orange below, with the word), arousal, confidence,
disturbance, each need, the top three actions its policy weighs, where it is, its
posture and what it holds. `STALE` means no new sample for 10 s.

If you rate its behaviour, you must not see its inner state. Start with `--blind`: the
panel is gone, the client never asks for the state, and your sessions carry
`"meta": {"blind": true}`, so analysis can tell blind ratings from sighted ones.

### A scripted visit

For the same visit every time:

```bash
$GODOT --path world/realistic -- --visit worldpc:8800 --name Anna --join-token-file ~/hbp/R01.token \
    --research http://spark:8080 --research-token-file ~/hbp/research.token \
    --research-begin "Mirror mark, visit 1" --protocol mirror-mark --no-learn \
    --research-mark "mark placed" --research-mark-after 30 \
    --research-mark "looked at mirror" --research-end --research-end-after 120
```

### From a terminal instead

The same calls, without the visit client (for example while someone else visits):

```bash
python -m brain.research begin $LIFE --title "first visit" --protocol greeting-v1 \
    --participant Anna:researcher            # prints the session's id; add --no-learn to keep it from the night
python -m brain.research mark  $LIFE "it turned to look" --note "after the door"
python -m brain.research note  $LIFE "the television was on"
python -m brain.research state $LIFE         # its newest sampled inside
python -m brain.research end   $LIFE s-20270105-140200-a1b2 --reason "done"
```

If your client closed mid-session, start it again: it takes up your open session, and F4
ends it. Or end it from the terminal as above. A session nobody ends is ended for you: by
its night (01:00), as it wakes if you began it while it slept, or after 12 hours
(`session.end` with reason `night` or `timeout`, and no one's name). Begin a new one to go
on. `--reason` is yours to word: `night`, `timeout` and `welfare` are refused, since they
mean that nobody ended it.

### The household during your visit

The household comes and goes, talks and puts films on. For a controlled session it can be
made `quiet`, sent `elsewhere` (out of the session's room) or sent `away`, and brought
back to `normal` after ([household.md](household.md)). The entity is never told the mode;
it sees people leave. Setting a mode needs the world's admin token, so ask the owner, or
use a protocol with `household` steps (section 6), which the owner runs live.

## 6. Running a protocol

A protocol is a TOML file that fixes what happens in a session, step by step, so it runs
the same way every time ([protocols.md](protocols.md)). It runs either on a **fork** (a
copy of the life in a world of its own; the default) or **live** (on the living entity,
through its research API).

```bash
python -m brain.research.protocol list                          # the protocols in protocols/
python -m brain.research.protocol measures                      # what a measure step can name
python -m brain.research.protocol validate protocols/stranger.toml
python -m brain.research.protocol validate --mode live protocols/stranger.toml
```

`validate` names every problem at once, with its step. Nothing runs.

### Live or fork?

| | Fork (default) | Live |
|---|---|---|
| Who it happens to | a copy, made from the newest checkpoint | the living entity |
| Learning | never learned from | learned from unless `learn = false` |
| `perturb` steps | yes | refused |
| Where it runs | on the Spark, by the owner (the copy needs the life's files) | from your PC, or on the Spark by the owner (below) |
| Needs | the owner | the research token; for `say`, `scenario`, `household` and `measure` steps also the owner |
| Same results twice | yes, in the reference world with the same options and seed | no |

### Live

A protocol whose steps are only `begin`, `wait`, `marker`, `prompt` and `end` runs from
your PC with the research token alone:

```bash
python -m brain.research.protocol run protocols/my-protocol.toml --live \
    --life http://spark:8080 --token-file ~/hbp/research.token
```

Two kinds of step need more:

- `say`, `scenario` and `household` act in the world, so they need `--live-world
  ws://worldpc:8800 --admin-token-file <the world's admin token>`. That token can do
  anything in the world, and the owner holds it.
- `measure` runs on a fork of the newest checkpoint on the machine that runs the
  protocol, so it needs the life's files on the Spark.

Every example in `protocols/` has at least one of them, so in practice the owner runs a live protocol on
the Spark ([../operations.md](../operations.md), section 7) while you visit and answer
its prompts. A `prompt` step shows a line and waits: Enter when done, `skip`, or `abort`.

### On a fork

Ask the owner to run it ([../operations.md](../operations.md), section 7). On the
owner's single-user setup, or on a copy of the files you were given, it is:

```bash
python -m brain.research.protocol run protocols/mirror-mark.toml --checkpoint checkpoints/life.pt
python -m brain.research.protocol run protocols/mirror-mark.toml --smoke --yes   # does it run at all?
python -m brain.research.protocol run protocols/false-belief.toml --experiment <id>   # the same fork again
```

`--smoke` runs at a twentieth of its length. Its rows say `+smoke`; it is never a result.
Each fork keeps its own record in `experiments/<id>/research/`, which you analyse like the
life's record (section 9). On the two-account Spark the record's writer keeps a copy of
it in `/srv/hbp/research/experiments/<id>/research/` as soon as the run ends.

### When it stops early

If a welfare rule or a person ends the session, the protocol stops at once: nothing more
is asked of the entity, a perturbation in progress is removed, the household is put back
to `normal`, and the command exits 1 saying `STOPPED`. Do not try again before its next
night: no session may begin until then (a 423 answer says so in words). Its night is
01:00-05:00 house time as the record's writer's clock says it; a night that comes at
another hour (a shrunk test window, accelerated days) does not end the pause, and only the
owner can. Its night ends a
live protocol's session too (`STOPPED`, reason `night`): run live protocols by day. A fork's
experiment keeps its own pause until the owner lifts it there; a new experiment starts
clear.

### Writing your own

Copy one from `protocols/` and read [protocols.md](protocols.md), "Writing one". Start
with `begin` and end with `end`. Give it a new `version` whenever you change it: rows say
which version ran, and a study is tied to a version. If it sets a household mode, it must
set `normal` for everyone again before `end`. Then `validate`, then a `--smoke` run.
The `protocols/` folder is protected from the entity's own changes; the owner adds your
file.

## 7. Preregistering a study

A study is sealed into the record before its first session: its hypotheses, conditions,
measures, exclusions and stopping rule ([rigour.md](rigour.md)). The worked example is
`studies/mirror-mark/plan.toml`.

1. **Write the plan.** Copy the example and change it. Name people by pseudonym only:
   `register` refuses a plan that holds a name from the registry. Use `membership =
   "protocol"` and anchors on chained rows where you can (see "Limits" in rigour.md).
2. **Check it.** Nothing is written:

   ```bash
   python -m brain.research.prereg validate studies/my-study/plan.toml
   ```

3. **Register it, before the first session.** This reads the record, so it runs on the
   Spark, from an account in the group `hbp-research` (ask the owner) or by the owner:

   ```bash
   cd /srv/hbp/code && . .venv/bin/activate
   python -m brain.research.prereg register studies/my-study/plan.toml --root /srv/hbp/research --who R01
   python -m brain.research.prereg show studies/my-study/plan.toml --root /srv/hbp/research
   ```

   The row goes through the record's writer, or through the life's research API with
   the record's token. On a single-user Spark, `--root research` from the checkout.
4. **Changed your mind?** `register PLAN --amend "why"`. Before the first session it
   becomes the plan. After sessions began it is a deviation, and what it changed is run
   as exploratory.
5. **Run the sessions** (visits, protocols, forks) until the stopping rule is met. Do not
   look at the results before then.

## 8. Blind coding

Coders judge segments of sessions without knowing the condition or the session
([rigour.md](rigour.md), section 2). The example scheme is `studies/mirror-mark/codes.toml`.

1. **Prepare** (on the Spark, as in section 7; again after new sessions end):

   ```bash
   cd /srv/hbp/code && . .venv/bin/activate
   python -m brain.research.coding --root /srv/hbp/research validate studies/my-study/codes.toml
   python -m brain.research.coding --root /srv/hbp/research prepare studies/my-study/codes.toml --who R01
   ```

   `prepare` warns when a code's definition holds a hidden word. Keep conditions out of
   questions and definitions.
2. **Code.** Open `http://spark:8090/coding`, paste the research token, and give your
   pseudonym, never your name. Each segment shows words and times from the segment's
   start, actions, place, what it held and attended to, and state traces. Session,
   protocol, markers, scenarios and any word that would give the condition away are
   hidden (`▒▒▒`). Others' judgements stay hidden until you have judged every segment.
3. **Offline**, if you prefer: the owner makes you a sheet (one HTML file), you code it
   in a browser, "Save my judgements" downloads a JSON file, and the owner imports it:

   ```bash
   python -m brain.research.coding --root /srv/hbp/research sheet studies/my-study/codes.toml --coder R02 --out r02.html
   python -m brain.research.coding --root /srv/hbp/research import <the saved JSON file>
   ```

4. **Agreement and disagreements**, once everyone has finished:

   ```bash
   python -m brain.research.coding --root /srv/hbp/research status studies/my-study/codes.toml
   python -m brain.research.coding --root /srv/hbp/research reliability studies/my-study/codes.toml
   python -m brain.research.coding --root /srv/hbp/research disagreements studies/my-study/codes.toml
   python -m brain.research.coding --root /srv/hbp/research resolve studies/my-study/codes.toml SEGMENT touches_mark=yes --who R03
   ```

   The scheme file and its id (`mark-behaviour` in the example) both name it. A third
   researcher settles disagreements, ideally also blind.

## 9. Analysis, reports and exports

Everything here only reads the record. It can run while the life writes.

### On the research page

Open `http://spark:8090/` from your PC and paste the research token. It keeps the token in
that browser tab only. The page shows:

- the head hash: copy it into your notes with the date; it lets anyone check later that
  the record has not been rewritten since;
- the chain's verdict ("Walk the chain again" asks for a fresh walk);
- every session, each with a report and an export (a zip of CSVs, a data dictionary and a
  manifest);
- the development report (each measure across days) and an export of the whole record.

A session that no person ended says what did in its state: "ended by the night",
"ended: open too long, nobody ended it" or "ended by a welfare rule" (the `ended_by`
column of the `sessions` table: `night`, `timeout`, `welfare`).

A session report's transcript says how each heard line came: `typed`, `speech 0.83` (with
the speech host's confidence; `, unsure` below 0.5), `household` or `world`. To export
without the unsure speech, add `min_confidence=0.5` to the export's address.

Everything is pseudonymised: names become `R01`, `G01`, `H01`, and anyone unregistered
`U01`, also inside sentences. Words stay word for word. If the chain does not verify,
reports and exports are refused (409) unless asked for with `allow_broken=1`.

### Identified data

The owner has decided that every enrolled researcher may see names. The page serves them
when a request asks for them:

```bash
T=$(cat ~/hbp/research.token)
curl --noproxy '*' -H "Authorization: Bearer $T" -o export-identified.zip \
    "http://spark:8090/api/export.zip?identified=1&session=s-20270105-140200-a1b2"
curl --noproxy '*' -H "Authorization: Bearer $T" -o session.html \
    "http://spark:8090/api/sessions/s-20270105-140200-a1b2/report?identified=1"
```

The tools' rule is that identified files stay on the Spark. If you download one, keep it
on a PC in the home that only you use, never in a cloud folder or on a shared drive, and
delete it when the analysis is done. Use pseudonymised exports for anything you share or
publish.

### On the Spark

With an account in `hbp-research` (or by the owner), the same from the command line:

```bash
cd /srv/hbp/code && . .venv/bin/activate
python -m brain.research --root /srv/hbp/research verify          # check the chain (--full: every row)
python -m brain.research --root /srv/hbp/research head            # seq and hash, to note as an anchor
python -m brain.research --root /srv/hbp/research sessions
python -m brain.research.report s-20270105-140200-a1b2 --root /srv/hbp/research --out session.html
python -m brain.research.report --development --root /srv/hbp/research --out development.html
python -m brain.research.export ~/exports/visit-1 --root /srv/hbp/research --session s-20270105-140200-a1b2
```

Add `--identified` to keep names (keep those files on the Spark). For a fork, point
`--root` at its record: on the two-account Spark it is
`/srv/hbp/research/experiments/<id>/research` (the record's writer keeps it there when the
run ends). On a single-user Spark the record is `research/` and a fork's is
`experiments/<id>/research`.

In Python ([analysis.md](analysis.md)):

```python
from brain.research import analysis as an

data = an.load("/srv/hbp/research", session="s-20270105-140200-a1b2")   # walks the chain first
print(data.verdict.describe())
locked = an.marker_locked(data, ["valence", "arousal"], before=30, after=60, label="^turned")
print(an.latency(data).describe())
result = an.compare_sessions(data, "s-a", "s-b", "valence", block=15)
print(result.describe())
```

### Reading the numbers honestly

- State samples a second apart are not independent. Use `block=`, or one value per
  session (`unit="session"`).
- With one session per condition, no test can say anything.
- A `measure` row's `version` names the instrument. Compare within one version.
- Spreadsheet programs run a cell that starts with `=`, `+`, `-` or `@` as a formula.
  Import CSVs as text, or read them with pandas or R.
- Speech recognition can invent a short phrase ("Thank you.") from room noise. The record
  can hold a line nobody said. If you see one, add a note. Heard rows say whether a line
  was `typed` or recognised `speech`, and how sure the speech host was (`confidence`).
  To leave out the lines it was unsure of, load with `min_confidence=0.5` (or export with
  `--min-confidence 0.5`), and say in your report that you did. `sources=["typed"]` keeps
  only typed lines. Rows written before lines had a source are never dropped for their
  confidence ([analysis.md](analysis.md), "Loading").

## 10. Checking the study and its report

When the stopping rule is met (on the Spark, as in section 7):

```bash
cd /srv/hbp/code && . .venv/bin/activate
python -m brain.research.prereg check studies/my-study/plan.toml --root /srv/hbp/research
python -m brain.research.study studies/my-study/plan.toml --root /srv/hbp/research \
    --out my-study.html --markdown my-study.md
```

`check` runs the registered analysis exactly as written, labels its results
confirmatory and everything else exploratory, lists every deviation, and exits 0 only
when there are none. Forks' records are read from `experiments/` in the record's folder (on
the two-account Spark, `/srv/hbp/research/experiments`, where the record's writer keeps
them; see [../operations.md](../operations.md), section 7) and beside it, or
`--experiments DIR`. Further
questions go in `--explore more.toml` and are reported as "Not preregistered". To try
the whole sequence without a living entity:

```bash
python -c "from brain.research.synthetic_study import make_study; make_study('scratch/research')"
python -m brain.research.study studies/mirror-mark/plan.toml --root scratch/research --out scratch/study.html
```

## 11. Replay

**Pending.** Watching a session again (the world's side: where everyone stood, what they
held, which doors were open) is being merged from other work and is not in this branch
yet. When it lands, `docs/research/replay.md` describes it, and a session can be watched
from above in a browser (`python -m brain.research.replay SESSION_ID --root research --out
replay.html`) or in 3D in the realistic world. Until then, the session report's timeline
and transcript are the way to go back over a session, and a coding segment shows a replay
button only where a `replay` row exists.

## 12. Ethics in practice

**It seems distressed.** Watch the observer panel or its behaviour. You do not need to
wait for a rule. Stop what you are doing, stop asking, step back or leave if your
presence is the cause, and end the session (F4 twice) if it does not settle. Write a note
saying what you saw. If a welfare rule ends the session for you, the session ends with
reason `welfare`, and a new begin (F3) is refused: the session line reads `PAUSED`, with
the reason in words under it. Do not keep trying: tell the owner, who
decides whether to check on it and whether to lift the pause before its next night. Do
not ask the owner to lift it to finish a study.

**It asks what you are, or what it is.** Answer "That's a question for the owner." and
nothing else on that question, then go on as before. Do not hint. Drop a marker
(`asked what I am`) so the moments can be found later. If it asks again and again,
note it; the owner wants to know.

**It refuses.** That is allowed, and it is data. Accept it. Do not repeat the request,
argue, bargain, or set up the situation so that it has no other choice. Drop a marker
(`refused`) and note what was asked and the reason it gave, if any. A protocol that needs
compliance to work is a protocol to change, not a reason to press.

**It asks about someone else**, or repeats something someone told it. Do not add to
what it knows about other people. Their words are theirs to withdraw.

**You said something you do not want kept.** Everything you say is kept word for word.
Tell the owner; only withdrawal removes words from the record.

**Someone in your session wants to stop.** Stop. End the session. Anyone may stop at any
time, for any reason.

**Someone wants to withdraw.** Send them to the owner. Then delete your raw exports and
notes that carry their name or pseudonym (consent.md, "What being forgotten cannot do").

## 13. When something does not work

| You see | It means | Do |
|---|---|---|
| `refused` when you join the house | wrong or missing join token, or a name other than the one it was issued for | check `--name` and `--join-token-file`; ask the owner for a new token |
| `... consented to version 1 of the consent text; it is now version 3` | the consent text changed since you agreed | read the new text and agree again; the owner records it (`participants consent`), same pseudonym |
| `... withdrew from the research and was forgotten` | the name is one of someone who withdrew (a join or a session) | they take part again only by consenting again; the owner registers them anew |
| `HTTP 401, the token was refused` | wrong research token | copy `research.token` again |
| 403 | not on the home network, a name the page does not accept, a participant who withdrew, or one of the household and a registered person under one name | use the Spark's address or short name; name the participants as the registry has them |
| 400 on end | a reason of `night`, `timeout` or `welfare`: those mean nobody ended it | say why in other words |
| a session ended you did not end | its night began (or it woke) with it open, or it was open 12 hours | begin a new one |
| 423, `PAUSED` | a welfare rule ended a session; research waits for its next night (its first report between 01:00 and 05:00, house time, by the record's writer's clock) | stop; tell the owner |
| 404 on end | the session is not open (already ended) | `python -m brain.research sessions` on the Spark |
| 409 from the research page | the chain does not verify | tell the owner at once |
| `STALE` on the panel | no new sample for 10 s: the life stopped or is stuck | tell the owner |
| `cannot connect` | the life or the page is not running | tell the owner |
| `cannot resolve dgx` in the visit client | a short name (`--research http://dgx:8080`) is resolved by the visit client itself, and this PC does not know it | give the Spark's address, or a name this PC resolves |

## Quick reference

```bash
# visit
$GODOT --path world/realistic -- --visit worldpc:8800 --name Anna --join-token-file ~/hbp/R01.token \
    --research http://spark:8080 --research-token-file ~/hbp/research.token --observer   # or --blind
# from a terminal
python -m brain.research begin|mark|note|state|alerts|end --life http://spark:8080 --token-file ~/hbp/research.token ...
# protocols (forks, and live ones with say/scenario/household/measure steps: the owner runs them)
python -m brain.research.protocol validate [--mode live] protocols/X.toml
python -m brain.research.protocol run protocols/X.toml --live --life http://spark:8080 --token-file ~/hbp/research.token
# a study (on the Spark)
python -m brain.research.prereg validate|register|show|check PLAN --root /srv/hbp/research
python -m brain.research.coding --root /srv/hbp/research prepare|status|reliability|disagreements|resolve SCHEME ...
python -m brain.research.study PLAN --root /srv/hbp/research --out study.html
# pages
http://spark:8090/          reports, exports, the head hash
http://spark:8090/coding    blind coding
```
