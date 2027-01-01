# Video calls: the owner and the being, face to face through the house's tablet

The house has a **tablet** on the kitchen counter (`kind` "tablet", in both houses and both
worlds; the television stays the television). It is how the owner and the being see and hear
each other when the owner is not in the house:

* **the owner calls the being**: from the world's call page, with the browser's camera and
  microphone; the tablet shows the owner's face and gives their voice, and the being sees and
  hears them there, as it perceives a person through a screen; the page shows what the being's
  eyes see and plays what it says;
* **the being calls the owner**: nothing in it knows what the tablet is for. It is a thing in
  the house, and touching it (or opening it) while nothing is on makes it **ring** the owner: the
  call page and the console say so, and the owner answers or declines. Whether the being learns
  that the tablet brings the owner is its own learning.

`world/video_call.py` (the reference world) and `world/realistic/scripts/video_call.gd` (the
Godot world) hold it; both speak one protocol on the world's one WebSocket.

## Calling the being

Open the world's call page in Chrome, Edge or Firefox on your own PC (not inside a sandboxed
viewer: the page needs your camera):

* through the door's HTTPS, `https://<the main machine>:8801/call`: the door relays the world,
  on its own PC or beside the life on one machine, as for the share page (`docs/films.md`: on one
  machine the world believes the door's own address on the life's network, and no other, about
  which browser it relays); or
* on the world's own PC, `http://localhost:8800/call`, with a world run there directly.

Browsers lend a camera and a microphone only to a secure context (`https://`, or
`http://localhost`). Type your name and your join token (the owner's admin token, or a
visitor's own join token; never a guest's), press **Call the being**, and allow the camera and
the microphone. The console's Talk section links the page ("Call").

What happens:

| | from the caller | to the caller |
|---|---|---|
| picture | `b"F"` + a JPEG of the camera, five a second, at most 640 px | `b"V"` + a JPEG of the being's eye view, five a second, at most 320 px |
| sound | `b"A"` + PCM16 mono at 16 kHz, a fifth of a second a piece | `b"A"` + the rate (uint32 LE) + PCM16: the being's voice |
| words | | `{"type": "call", "said": "..."}`: what it said near the tablet |

The tablet's screen shows the caller's newest picture (the Godot world draws it on the
tablet's screen mesh). A being whose eyes have the tablet in view, within 4 m, takes in
`Media(source="call", item="call:<who>", title=<who>)`, `position` the seconds since the call
began, `duration` 0, and the caller's picture as its frame (letterboxed, as a film's); facing
it, that picture is what its eyes see (`brain/embodiment/activities.py attend`), and its scene
has a lit "tablet" thing with the caller's name. Their voice reaches **the beings in earshot
only**, from the tablet, unnamed (`speaker` ""), as loud as it is where each one is
(`World.audio`, `heard_audio` in Godot): the people of the house never hear a call.

**Their words** reach it as anyone's voice in earshot does: the voice is cut into utterances (a
piece at least `VOICE_RMS` loud begins one, 0.6 s of quiet ends it, 15 s at most;
`video_call.Utterances`, the same in `video_call.gd`), and each goes to the speech recogniser,
the one the Godot world sends its visitors' voices to (`--asr`; the reference world's `--asr` is
for its callers alone, its visitors type). The words come back as a heard line said from the
tablet at the call's loudness: unnamed (`speaker` ""), `source` "speech", with how sure the
recogniser was (`confidence`: below 0.5 the being hears it marked unclear), heard by the beings in
earshot alone, never the household. Without a recogniser the voice stays sound only, and so does
a recogniser that does not answer, or more than 8 utterances waiting. Words that come back after
the call ended are not said. A shared screen's sound stays sound only (`docs/films.md`): it is a
film's or a tab's sound, not one person talking, and cut into utterances it would hand the being
a film's dialogue without its subtitles' timing.

Its own side goes back: its eye view (its newest view; the reference world makes one for the
call when it has none), its words when the tablet hears them (loud enough there to be
understood), and its voice once the voices service has made it (`docs/voices.md`), as loud as
it is at the tablet. Nothing of anyone else in the house is sent to the caller.

A call ends when the caller hangs up, closes the page or its connection, or no picture has come
for 15 s, or **the being hangs up**: touching (or opening) the tablet during a call ends it. The
being is told only "you touched the tablet", as for a ring; the caller's page is told the call
ended (`why` "hung_up"), and the tablet goes dark. One call at a time; a connection either shares
a screen or calls.

## The being rings

`touch tablet` (or `open tablet`) while no call is on and it is not ringing: the being is told
only "you touched the tablet". The tablet lights and rings (its state `ringing`, a `ring`
sound at the tablet) for at most 45 s. Who is told:

* the **owner**, always: on the call page after **Be told when it rings** (a connection with
  the owner's token: `{"type": "call", "op": "listen", ...}`), and on the console, whose Talk
  notice says "The being is ringing you" with a link to the call page;
* **listed visitors**, only when the owner allows it: `--call-visitors` (the reference world's
  `python -m world.server`, and the Godot world's command line).

**Answer** starts the call (begun by the being); **Decline** ends the ring; a ring nobody
answers is **missed**. It rings **at most `--rings-per-hour` times in any hour of real time**
(4 unless the owner sets another number, 0 for never): a touch past them does nothing at all.

The protocol (both worlds):

    -> {"type": "call", "op": "listen", "name": "Owner", "token": T}
    <- {"type": "call", "ok": true, "listening": "Owner", "ringing": null | {...}, "on": ...}
    <- {"type": "call", "ring": {"by": "<the being>", "since": <unix time>}}
    <- {"type": "call", "ring": null, "why": "answered" | "declined" | "missed"}
    -> {"type": "call", "op": "answer" | "decline", "name", "token", "rate": 16000}
    -> {"type": "call", "op": "start", "name", "token", "rate": 16000}       the owner calls
    <- {"type": "call", "ok": true, "calling": "Owner", "item": "call:Owner", "by": "owner" | "being"}
    -> {"type": "call", "op": "stop"}    <- {"type": "call", "ok": true, "ended": {...}}

`GET /api/call` (both worlds; the home network only, as `/api/state`) says whether it rings
and whether a call is on, `{"ringing": true | false, "on": true | false}`, and nothing else; with
the owner's admin token (`Authorization: Bearer <token>`) it says who rang and since when, who is
on a call (with whom, who began it, when, how long), the rings left this hour and the last calls:
never a picture or a sound. The console's manager asks it every few seconds (`brain/console/manager.py
world_call`: whether it rings is what it shows).

## Privacy and security

* **Nothing of a call's picture or sound is kept.** The caller's newest picture is held in
  memory while the call is on, and let go at the next one and when it ends; their voice goes to
  the being's ears and nowhere else; the being's eye view and voice go down the caller's socket
  and are kept nowhere. The world's history and snapshots say that a call was on, with whom, who
  began it and for how long.
* **Who called is the owner's to know** (and the caller's own). A snapshot sent to anyone else — a
  guest's or a listed visitor's tick, `/api/state` or `/api/call` without the owner's token, a listed
  visitor listening for rings — says only whether the tablet rings and whether a call is on
  (`video_call.told`, `state_for`).
* **Day frames during a call are archived black** (`docs/data.md`): every tick of a call it is
  on, and every tick a tablet with a call is in its view, is `unarchived` in its stretch, as a
  shared screen's (`brain/embodiment/activities.py private_view`, `life.Recorder`); its frame is black
  from the moment it is kept, so nothing of the call's picture reaches the disk (not even the raw
  spill the night relives from) and the night relives it black.
* **The research record** keeps one `world` row a call (`kind` "call"): with whom (`with`), who
  began it (`by`: "owner" or "being"), when (`began`, unix time), how long (`seconds`), and
  whether it was answered; a ring nobody answered is a row too. The world puts these in the
  being's observation as `Observation.call`, a field the brain never reads
  (`brain/research/capture.py`).
* **Tokens are as for a shared screen**: the owner's admin token or a listed visitor's own join
  token, sent over the page's connection, never in an address; never a guest. The page's
  policy runs its own script only, connects to its own world only, frames nothing, and lends
  the camera and microphone to this page alone. The door serves it over TLS.
* **The household cannot listen in**: the caller's voice and words are delivered to beings
  only, and the people's minds are never given a call's words or sound; nothing of the
  household's own speech is sent to the caller.
* **A caller's words are kept as a visitor's are, no more.** An utterance is held in memory
  until the recogniser answers (or the call ends), sent to the recogniser on the home network
  alone, which keeps nothing (`world/asr_host.py`), and never written anywhere by the world.
  The words reach the being as a heard line, and the research record keeps of it what it keeps
  of a visitor's recognised line: the words, `speaker` "" (never the caller's name: it is in the
  call's own row), how far and how loud, `source` "speech" and `confidence`. A caller who did not
  agree that their words may be recorded (`docs/research/consent.md`) is withheld as a visitor in
  the room is: while a call is on, an unnamed line of speech is taken as the caller's
  (`brain/research/capture.py withhold`), and the record says only that they spoke.
* Each call's bytes have the share's budget (2 MB a second, 4 MB at once): past it the
  connection is closed.

## Settings

| where | setting | what |
|---|---|---|
| `python -m world.server` | `--rings-per-hour N` | rings at most N times an hour (4; 0: never) |
| | `--call-visitors` | ring the listed visitors too |
| | `--asr URL` | a caller's words through the speech recogniser (`http://HOST:8300/v1`); without it, sound only |
| the Godot world | `--rings-per-hour N`, `--call-visitors`, `--asr URL` | the same (`--asr` its visitors' voices too) |
| `./hbp` (the world PC) | `"world": {"args": "--rings-per-hour 2 --call-visitors"}` in `hbp.json` | passed to whichever world runs (`world_args`), then `./hbp up` |

## Tests

`tests/test_video_call.py` (the reference world, its socket, its page and API, the being's
senses, the rings and their bound, the archive and the record, the console's link and notice)
and `tests/test_realistic_call.py` (the Godot world, with `GODOT_BIN`, under xvfb);
`tests/test_call_words.py` (a caller's words through the recogniser and the record, and the being
hanging up, in both worlds); `tests/test_one_machine_pages.py` (the door on one machine).
