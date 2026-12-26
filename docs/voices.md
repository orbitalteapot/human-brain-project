# The voices: the household's, and the being's own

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

**The being speaks aloud too** (the owner's choice), in a voice of its own: its lines become
sound in both worlds, from where it stands; the others hear it, the owner's visit client plays
it, and **its own ears hear it, as they hear any voice**: nothing in the sound or beside it says
whose voice it is (below, "Its own voice"). A visitor's typed lines are not voiced: a visitor
is a real person, whose voice is their own, through the visit client's microphone.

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
| **the being** itself | `en_GB-vctk-medium`, reader `p226` | a young man of the British Isles (the VCTK corpus: 109 readers, 18 to 38) | CC BY 4.0 (CSTR VCTK Corpus, University of Edinburgh) |

CC BY 4.0 asks that the source be named: the voices of Ingrid and Nora are made from the
Hi-Fi Multi-Speaker English TTS Dataset (Bakhturina, Lavrukhin, Ginsburg and Zhang, NVIDIA,
Interspeech 2021; <https://www.openslr.org/109/>) and the Alba corpus (the University of
Edinburgh's CSTR; <https://datashare.ed.ac.uk/handle/10283/3270>), and the being's from the
CSTR VCTK Corpus (Yamagishi, Veaux and MacDonald, the University of Edinburgh;
<https://datashare.ed.ac.uk/handle/10283/3443>). The repository itself is MIT.

**Why that voice for the being.** No one else in the house speaks with it, its licence allows
this use, and it suits a young adult: VCTK's readers were all 18 to 38. Of the readers tried
(`p225`, `p226`, `p228`, `p232`, `p243`, `p254`, `p258`), `p226` is a young man's voice (its
median pitch here 110 Hz): apart from the household's women's voices (Marit's 150 Hz) and from
the older man's voice anyone else speaks with (94 Hz). The being has no sex of its own in its
settings; this is one line of `world/being.json` ("voice", beside its look) for the owner to
change, to any reader of the 109 or any voice above.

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
ear (`session.listen`), as loud as it was there. A being's own lines go the same way, in its
own voice. The owner's visit client (`scripts/visit.gd`) joins asking for voices
(`"audio": true`) and is sent each one it heard after the tick (with `from`, the speaker's id):
it plays it once at the speaker's figure, as loud as the world says it is there (Godot adds no
attenuation of its own), and `--tts` no longer speaks over voices that come as sound.

**In the reference world** (`world/world.py`, the practice house of its first days:
`World(voices=...)`): a person's or a being's line is given to the voices in the background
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
installed from those checked wheels alone (`pip --no-index --no-deps`). About 560 MB in the
models volume. `./hbp check` runs `python -m world.voices status` in a container with no
network (every file checked again) and asks the service from the world. Until the voices are
fetched the service waits instead of failing, and the world, refused nothing, hears the
household as words; a service whose name does not resolve yet is looked up again every 30 s.

## Its own voice

Its lines go to the voices service like anyone's (`world/world.py _say`, `world.gd _say`), in
the being file's voice. Its own ears hear the sound through its own head, or from its body's
microphones (`sensing.own_voice`, `Sensors.own_voice`): as loud as its own mouth is near, from
straight ahead, **unnamed**, in a piece shaped exactly as any voice's (`speaker` "", `rate`,
`loudness`, `bearing`). What the brain takes of a piece is its sound and how loud it is; no
token, flag or name in the scene says it is its own. (Its *words* still come back to it as
text marked as its own, "me: ..." and the voice token's `own` feature, as they always have:
the text path is unchanged. The measure below hears by ear alone.)

What it has instead is what a person has: **the efference copy** of its own action
(`brain/embodiment/senses.py efference`), which the scene cortex's efference encoder and the
cerebellum read. It carries the speaking decision as one bit (`say`, 1 on the moment after the
words were sent) and nothing else of them: not the words, not how long they take to say, and
not when their sound begins (when the voice has made it: at once from the cache, or some
moments later). Relating that bit to the voice that follows is the brain's to learn.

**Own-voice recognition** (`brain/eval/own_voice.py`, in the self-awareness report): the being
and a person take turns to say the same lines aloud; each moment is labelled from the world's
side by whose voice its ear's window holds, and the moments are perceived again by ear alone
(the words' text left out). A linear reader of the auditory pathway, and one of the self's own
reading, is cross-validated against shuffled labels and against **the efference copies
shuffled**, and the result says what carries it: *the sound* (told apart with the copy
shuffled: its voice is unlike the other's, which is telling voices apart, not knowing its own),
*its efference copy* (only with the true copy), or *nothing yet*. **The double** (the other
speaking in the being's own voice, every window at one level) leaves only the copy: that
condition tests self-recognition. Measured here on a small untrained brain: with the tone
stand-in and with the real voices, the sound carries it (AUROC 1.00, also with the copy
shuffled); the double is at chance, carried by nothing yet, as an untrained brain should be.

## The research record and consent

Synthesised voices are not people. The household take part without a consent record
(`brain/research/participants.py`: nothing is withheld about them), and their voices' sound is
handled as the world's sound is today: it reaches the being's ear as any voice in the house
does, its memory of people may keep views of their voices as of any voice it hears, and
nothing of it is kept in the record as sound. A visitor's own voice is theirs, and handled
as their consent says (`docs/research/consent.md`).

## Measured here, with the real voices

All six voices were fetched as `./hbp fetch` does (`python -m world.voices fetch`: every file's
SHA-256 matched its pin; about 560 MB with the being's) and run with Piper 1.9.2 on this
repository's CPU (a Xeon of the Sapphire Rapids class, 4 vCPUs at 2.3 GHz, AVX-512, shared with
other work while measured). `tests/test_voices_real.py` holds what follows, opt in:
`HBP_REAL_MODEL_TESTS=1 HBP_VOICES_ROOT=DIR HF_HOME=DIR python -m pytest tests/test_voices_real.py`.

* **Speed.** 18 household and being lines (35 s of speech, 1.3 to 4.6 s each), three takes
  each, on one thread: a median **0.16 s a line** (the longest 0.37 s), a real-time factor of
  **0.09**; on two threads, with the machine busy, 0.25 s. **On the owner's Xeon** (an E5-2697
  v2 class, Ivy Bridge: AVX without FMA, 2.7 GHz) a core does a quarter to a half of this one's
  arithmetic (16 FLOPs a cycle against 32-64, the project's own scaling in
  `brain/growth/speed.py`): an estimated **0.4 to 0.7 s for a two-second line** on one free
  core, a real-time factor of 0.2 to 0.4. With the brain using the CPU and the service at a
  quarter of its weight it will be slower, but a household speaks a line every few seconds at
  most, and lines said before come from the cache at once.
* **Real speech.** Every clip had sound (RMS 0.11 to 0.21), lasted as long as its words take
  (0.2 to 0.45 s a word), and came at the rates the worlds take (22,050 Hz; Tobias 26,019 and
  Ingrid 20,727, their pitch).
* **The being's ears.** Whisper large-v3-turbo's encoder, through the project's frozen-encoder
  path (`brain/regions/frozen.py`, the preset's spec: 2 s windows, 635M parameters, frames 25 x
  1280), gives every voiced line features unlike silence's (mean difference 0.26 to 0.33 a
  value) and no two voices the same features for one line (cosine 0.79 to 0.92). They are
  mostly the words: told from each other across four different lines, the six voices were
  named right 1 time in 24 (chance 4), and 6 in 24 with what each line says taken out.
  Whisper's last layer carries what is said far more than who says it (the people memory
  tells voices apart with its own speaker model, `brain/memory/voiceprint.py`).
* **Intelligible.** The speech recogniser the world uses (`world/asr_host.py`, Whisper
  large-v3-turbo, fp32 on the CPU) wrote back all 14 household lines word for word (word error
  rate 0.000; confidence 0.84 to 0.997), each heard at 16 kHz as the being's ear has it, and the
  being's own line too. A voice's take differs each time it is made: in a later run one word
  in 42 was wrong ("put" heard as "print"), so the opt-in test allows at most a word in four a
  line and one in ten over all. (The recogniser itself refuses a WAV at Tobias's 26,019 Hz: an odd rate's
  resampling kernel is over its bound. The world never sends the household's voices to it.)
