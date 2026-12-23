"""Its person, known before it is born: your name, your voice, your face in the world.

    python scripts/enrol_owner.py --name Alex --voice me.wav
    python scripts/enrol_owner.py --name Alex --record 15          # from the microphone
    python scripts/enrol_owner.py --name Alex --avatar Alex --voice a.wav --voice b.wav

A newborn knows its mother's voice from the womb, and turns to it over a stranger's in
its first days. This gives the being the same start: before its first moment it holds a
record of you in its people memory (``brain/memory/people.py``) — your name, a voice
signature from a sample of you speaking (cut into utterance-length pieces, each kept as
one view of your voice), the name your avatar has in the world (a visitor is known to
everyone by it), optionally how your avatar looks — marked as its person, "the one who
made me". From its first conversation it recognises you, and a stranger is a stranger.

Where it goes: ``<state dir>/memory/people/`` (the ``checkpoints/`` folder by default,
beside the checkpoint, where ``talk.py`` and ``live_in_world.py`` look). Nothing is sent
anywhere: this script opens no network connection, and the recording stays as a voice
signature (pitch and spectral statistics), not as audio.

Speak naturally for 10–30 seconds — reading anything aloud is fine; more, in different
moods, is better. Enrolling again adds to what it knows of your voice.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.memory import voice as voices  # noqa: E402
from brain.memory.people import PeopleMemory  # noqa: E402


def read_audio(path: Path) -> Tuple[np.ndarray, int]:
    """Mono float32 samples and their rate, from a WAV file (or anything PyAV reads)."""
    try:
        with wave.open(str(path), "rb") as handle:
            rate, width, channels = handle.getframerate(), handle.getsampwidth(), handle.getnchannels()
            data = handle.readframes(handle.getnframes())
        kind = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
        samples = np.frombuffer(data, dtype=kind).astype(np.float32)
        if width == 1:
            samples = (samples - 128.0) / 128.0
        else:
            samples /= float(2 ** (8 * width - 1))
        return samples.reshape(-1, channels).mean(axis=1), rate
    except (wave.Error, KeyError, EOFError):
        import av

        container = av.open(str(path))
        stream = container.streams.audio[0]
        rate = stream.rate
        chunks = [frame.to_ndarray().astype(np.float32).mean(axis=0) for frame in container.decode(stream)]
        container.close()
        return np.concatenate(chunks), rate


def record(seconds: float, rate: int = 16_000) -> Tuple[np.ndarray, int]:
    try:
        import sounddevice
    except ImportError as error:
        raise SystemExit("--record needs the sounddevice package (pip install sounddevice); "
                         "or record a WAV yourself and pass --voice FILE") from error
    print(f"Recording {seconds:.0f} s — speak naturally now...")
    samples = sounddevice.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="float32")
    sounddevice.wait()
    print("Done.")
    return samples.reshape(-1), rate


def held_out_check(memory: PeopleMemory, samples: List[Tuple[np.ndarray, int]]) -> str:
    """Leave one piece of the sample out, enrol from the rest, and see if it is you."""
    pieces = []
    for audio, rate in samples:
        audio = voices.resample(audio, rate)
        step = int(2.5 * voices.RATE)
        pieces += [audio[i:i + step] for i in range(0, max(len(audio) - step // 2, 1), step)]
    pieces = [p for p in pieces if voices.signature(p) is not None]
    if len(pieces) < 3:
        return "(too little speech for a held-out check: record at least ten seconds)"
    trial = PeopleMemory()
    trial.calibration = memory.calibration
    owner = trial.enrol_owner("you", [(np.concatenate(pieces[:-1]), voices.RATE)])
    found = trial.identify({"voice": voices.signature(pieces[-1])})
    if found.person is not None and found.person.pid == owner.pid:
        return f"a held-out piece of the sample is recognised as you (evidence {found.evidence:+.1f})"
    return (f"a held-out piece of the sample was NOT recognised (evidence {found.evidence:+.1f}): "
            f"record more, in a quiet room")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="your name, as you will tell it")
    parser.add_argument("--voice", type=Path, action="append", default=[],
                        help="a recording of you speaking (WAV or any audio file); repeatable")
    parser.add_argument("--record", type=float, default=0.0, metavar="SECONDS",
                        help="record this many seconds from the microphone instead")
    parser.add_argument("--avatar", default="", help="your visitor name in the world (default: --name)")
    parser.add_argument("--look", default="", metavar="R,G,B,HEIGHT",
                        help="your avatar's colour (0..1) and height (m), if the world shows it")
    parser.add_argument("--state", type=Path, default=Path("checkpoints/mind.state"),
                        help="the mind state it lives beside (memory goes to <its dir>/memory)")
    args = parser.parse_args(argv)

    samples = [read_audio(path) for path in args.voice]
    if args.record > 0:
        samples.append(record(args.record))
    look = None
    if args.look:
        values = [float(v) for v in args.look.split(",")]
        if len(values) != 4:
            raise SystemExit("--look is R,G,B,HEIGHT")
        look = np.asarray(values[:3] + [values[3] / 2.0, 0.0], dtype=np.float32)

    root = args.state.parent / "memory" / "people"
    memory = PeopleMemory.load(root)
    owner = memory.enrol_owner(args.name, samples, avatar=args.avatar or args.name,
                               appearance_vector=look)
    memory.save(root)
    views = len(memory.banks.get(owner.pid, {}).get("voice", []))
    print(f"Enrolled {owner.name} as its person ({owner.relation_to_me}).")
    print(f"  voice: {views} view{'s' if views != 1 else ''} of your voice"
          + ("" if views else " — none: it will know you by name in the world and at the keyboard"))
    print(f"  in the world: known as {', '.join([owner.name] + owner.aliases)}")
    if look is not None:
        print("  avatar: appearance stored")
    if samples:
        print("  check: " + held_out_check(memory, samples))
    print(f"Stored in {root} (nothing was sent anywhere).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
