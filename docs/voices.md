# The household's voices

The people of the house (Marit, Tobias, Ingrid and Nora) used to reach the being as text
only: the Godot world sent sound for the owner's voice alone, and the reference house of its
first days sent none. Its hearing (Whisper's features, then the auditory cortex) grew up
almost in silence. Now every person of the house, and anyone else who speaks in a world as a
person, has a computer voice, and each line they say reaches the being **as sound as well as
words**:

* the words go as before (`world.api.Heard`, the scene cortex's text, the addressee, the
  research record);
* the sound goes where a real voice would: from where the speaker stands, as loud as their
  words are where the being is (distance, and each wall, door or window between).

The being's own words are text only: **it does not speak aloud** (nothing synthesises its
voice; it hears its own lines back as text, `own: true`). A visitor's typed lines are not
voiced either: a visitor is a real person, whose voice is their own, through the visit
client's microphone.

## The synthesiser and the voices

**Piper**, from its makers' own release: `piper-tts` **1.9.2**
([OHF-Voice/piper1-gpl](https://github.com/OHF-voice/piper1-gpl), GPL-3.0-or-later, published
by its makers on PyPI), which carries eSpeak NG for its phonemes, with Microsoft's
`onnxruntime` **1.32.0** (MIT) running its voices, on the CPU. It runs as a service of its own
(below), so its licence stays with it: nothing of it is linked into the life.

**The voices** come from the official [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices)
repository on Hugging Face, at the revision `6992629d6fdfcf57cbf19cae34e747a532a390f6`, every
file pinned by its SHA-256 in `world/voices.py` (`VOICES`). Each candidate's licence was read
in its own model card (`MODEL_CARD`, fetched beside it), and only voices whose licence allows
this use were kept:

| who | voice | what it is | licence (its model card) |
|---|---|---|---|
| **Marit**, a gardener in her forties | `en_US-kristin-medium` | a woman, US English (LibriVox recordings) | public domain |
| **Tobias**, nine years old | `en_US-ljspeech-medium`, pitch 1.18, pace 0.95 | a woman, US English (the LJ Speech dataset), raised to a child's | public domain |
| **Ingrid**, an elderly neighbour | `en_GB-cori-medium`, pitch 0.94, pace 1.15 | Cori Samuel, a British woman (LibriVox reader, Hi-Fi TTS reader 92), lower and slower | CC BY 4.0 (Hi-Fi Multi-Speaker English TTS Dataset, NVIDIA Corporation) |
| **Nora**, the housemate, in her late twenties | `en_GB-alba-medium` | a young Scottish woman (the Alba corpus) | CC BY 4.0 (University of Edinburgh, CSTR) |
| anyone else who speaks as a person | `en_US-john-medium` | a man, US English (LibriVox recordings) | public domain |

CC BY 4.0 asks that the source be named: the voices of Ingrid and Nora are made from the
Hi-Fi Multi-Speaker English TTS Dataset (Bakhturina, Lavrukhin, Ginsburg and Zhang, NVIDIA,
Interspeech 2021; <https://www.openslr.org/109/>) and the Alba corpus (the University of
Edinburgh's CSTR; <https://datashare.ed.ac.uk/handle/10283/3270>). The repository itself is
MIT.

**Left out**, by their model cards: voices whose data is for non-commercial use only
(`en_US-ryan`, `en_US-hfc_female`, `en_US-hfc_male`, `en_GB-semaine`, `en_US-l2arctic`), all
rights reserved (`en_GB-alan`), or whose card only says "see URL" for its terms
(`en_US-amy`, `en_GB-jenny_dioco`, `en_US-danny`, `en_US-kusal`) or names a licence of its
own (`en_US-lessac`, the Blizzard Challenge's). This is a private home, but the owner's rule
is to take only what may be used freely. Other voices whose cards allow it (CC0, CC BY,
CC BY-SA: `en_US-kathleen`, `en_GB-vctk`, `en_GB-northern_english_male`, ...) were not needed.

**No Norwegian accent.** No official Piper voice speaks Norwegian-accented English: its two
Norwegian voices (`no_NO-talesyntese`, `no_NO-nvcc`) speak Norwegian, and English text read
through them is Norwegian spelling read aloud, not an accent. So the household speak plain
English, US and British voices, each matched to who they are. **There is no child's voice**
among the official English voices: Tobias's is a woman's voice raised by 18% with its throat
shortened with it, as a child's is (a voice's `pitch`: the line is made that much slower and
played that much faster, so it lasts as long, higher; `pace` above 1 is slower speech). All
five voices are of adults reading aloud: a warmer, more varied household would need voices
that do not exist officially yet.

Which voice is whose is the household file's (`world/household.json`: `"voice"` on each card:
`model`, `pitch` 0.7-1.5, `pace` 0.6-1.6); both worlds read it. A model the service does not
have is never looked for anywhere else: the default voice speaks for that person instead, and
the service says so once.

## How the sound reaches the being

**In the Godot world** (`--voices URL`, `world/realistic/scripts/voices.gd`): a person's line
(`world.gd _say`, any person: the household, a hosted person's model, a scenario's line) is
sent to the voices service; when its sound comes back, `deliver_voice` gives it to every being
in earshot from where the speaker stands **then**, attenuated by distance and walls
(`loudness`, the world's own), from where (`bearing`), named only to a being that knows them,
through its own ears where its body has real ones (`Sensors.hear_audio`: the room's echo, a
door's detour), exactly as the owner's voice is delivered. A being that joined with
`"audio": true` gets it beside its next observation (`{"type": "audio", speaker, rate,
loudness, bearing}` and the PCM); the life (`live_in_world.py _hear_sound`) puts it into its
ear (`session.listen`), as loud as it was there.

**In the reference world** (`world/world.py`, the practice house of its first days:
`World(voices=...)`): a person's line is given to the voices in the background
(`world.voices.Voices`); each tick, what is ready is delivered to every being present and near
enough from where the speaker stands, as loud as their words would be there, into
`world.audio[name]` (the realistic client's shape). In its infancy (`Life`,
`brain/embodiment/life.py`) each being has an **ear** (`brain/embodiment/hearing.py`) that
mixes each piece into what it hears from that moment on and moves on a tick's worth (0.2 s)
each tick: its audio window (2 s at 16 kHz) is the moment's audio, so a line of two seconds is
heard over the ten ticks it takes to say, two people talking at once are heard together, and
the being further away hears it quieter. Those windows are trained with the stretch
(`audio`, and `audio_present` wherever there is sound), where they were silence before.

**The world never waits for a voice.** Lines are synthesised in wall time beside the world's
ticks, lockstep or not: the words arrive as now, and the sound when it is ready (how long a
line takes on the owner's CPU is not measured yet; while the infancy's accelerated ticks
outrun the synthesiser, a line heard for the first time comes some ticks after its words).
Lines are **cached by their text
and voice** (in the world, and in the service): the household say the same things often, and
a line said before is heard at once. At most 32 lines wait for their sound; one past them is
heard as words only, and said so.

## The service

`python -m world.voices serve --root /srv/hbp/models/voices` (port 8320). In containers it is
the **`voices`** service (`deploy/compose.yaml`, profile `world`): its own account (uid 10015,
`hbp-voices`), read-only, no capabilities, the models volume read-only, on the world's network
alone (on one machine also the life's, as the world is: `deploy/compose.all.yaml`, so the
life's own reference house hears the household in its infancy through `HBP_VOICES_URL`). A
quarter of the CPU weight and two cores a line, so the brain's moments keep their share. It
answers the home network only, never a browser's page; it keeps no words and no sound on disk,
and its log says how long each line was and how long it took, never the words.

`POST /speak` `{"text", "model", "pitch", "pace"}` answers the line as 16-bit mono PCM
(`audio/L16`, its rate in `X-Sample-Rate`); `GET /voices` the voices, their licences and the
cast; `GET /health`. `python -m world.voices say --voice Marit "Good morning!" --out line.wav`
makes one line into a file, to listen to; `serve --stand-in` gives a tone per voice and needs
no model (the tests, a rehearsal).

**Fetched and checked by `./hbp`.** `./hbp fetch` (world role) runs `python -m world.voices
fetch`: Piper's wheels from PyPI and the voices from Hugging Face, each downloaded into its own
empty folder, its size and SHA-256 checked, and only then moved into place; the synthesiser is
installed from those checked wheels alone (`pip --no-index --no-deps`). About 450 MB in the
models volume. `./hbp check` runs `python -m world.voices status` in a container with no
network (every file checked again) and asks the service from the world. Until the voices are
fetched the service waits instead of failing, and the world, refused nothing, hears the
household as words; a service whose name does not resolve yet is looked up again every 30 s.

## The research record and consent

Synthesised voices are not people. The household take part without a consent record
(`brain/research/participants.py`: nothing is withheld about them), and their voices' sound is
handled as the world's sound is today: it reaches the being's ear as any voice in the house
does, its memory of people may keep views of their voices as of any voice it hears, and
nothing of it is kept in the record as sound. A visitor's own voice is theirs, and handled
as their consent says (`docs/research/consent.md`).

## Not measured here

The voices' own models were not run in this repository's sandbox: their files are fetched from
Hugging Face's storage, which this sandbox cannot reach. The synthesiser's runtime (the pinned
wheels) was installed and imported here, and every test runs the stand-in synthesiser (a tone
per voice) through the same paths. How fast a line is made on the owner's Xeon, and how the
voices sound, are for the first deployment's rehearsal (`./hbp check`, then `python -m
world.voices say ...`).
