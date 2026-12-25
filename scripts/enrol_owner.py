"""Its person, known before it is born: your name, your voice, your face in the world.

    python scripts/enrol_owner.py --name Alex --voice me.wav
    python scripts/enrol_owner.py --name Alex --record 15          # from the microphone
    python scripts/enrol_owner.py --name Alex --avatar Alex --voice a.wav --voice b.wav
    python scripts/enrol_owner.py --name Alex --voice me.wav --encode-on-coordinator

A newborn knows its mother's voice from the womb, and turns to it over a stranger's in
its first days. This gives the being the same start: before its first moment it holds a
record of you in its people memory (``brain/memory/people.py``) — your name, a voice
signature from a sample of you speaking (cut into utterance-length pieces, each kept as
one view of your voice), the name your avatar has in the world (a visitor is known to
everyone by it), optionally how your avatar looks — marked as its person, "the one who
made me". From its first conversation it recognises you, and a stranger is a stranger.

**Your voice print** (``brain/memory/voiceprint.py``): the same pieces go through the
speaker model the conversation will use (``--voice-model``, WavLM Base+ x-vector by
default), served by your feature hosts like DINOv2 and Whisper — this machine builds it
only with ``--encode-on-coordinator``. A dozen made-up voices are scored against your
new print too, as a floor under its threshold. With no machine serving the model you
are enrolled by signature alone (said); enrol again when one does.

Where it goes: ``<state dir>/memory/people/`` (the ``checkpoints/`` folder by default,
beside the checkpoint, where ``talk.py`` and ``live_in_world.py`` look). Nothing is sent
anywhere: this script opens no connection beyond your own feature hosts' port (and
none at all with ``--encode-on-coordinator``), the model loads from the local cache
only, and the recording stays as a voice signature (pitch and spectral statistics) and
a voice print (512 numbers), not as audio.

Speak naturally for 10–30 seconds — reading anything aloud is fine; more, in different
moods, is better. Enrolling again adds to what it knows of your voice.

**A researcher or a guest** (``--role researcher`` / ``--role guest``) is enrolled the
same way, so the being knows them by voice and name from their first visit, but is not
marked as its person, and is told nothing about what they are unless ``--relation``
says so. They must be in the research registry first, with their consent recorded
(``python -m brain.research.participants add NAME --role researcher ...``, which runs
this for you with everything after ``--``): a voice sample is refused unless they
agreed that their voice may be recorded, and anyone who withdrew is refused.
"""

from __future__ import annotations

import argparse
import os
import sys
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.memory import voice as voices  # noqa: E402
from brain.memory import voiceprint  # noqa: E402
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


def held_out_check(memory: PeopleMemory, samples: List[Tuple[np.ndarray, int]],
                   embed=None, made_up=()) -> str:
    """Leave one piece of the sample out, enrol from the rest (through the speaker
    model too, when there is one), and see if it is you."""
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
    owner = trial.enrol_owner("you", [(np.concatenate(pieces[:-1]), voices.RATE)], embed=embed,
                              made_up=made_up)
    cues = {"voice": voices.signature(pieces[-1])}
    found = embed(pieces[-1], voices.RATE) if embed is not None else None
    if found is not None:
        cues[found[0]] = found[1]
    by = "voice print" if found is not None and trial.prints.has(found[0], owner.pid) else "signature"
    found = trial.identify(cues)
    if found.person is not None and found.person.pid == owner.pid:
        return (f"a held-out piece of the sample is recognised as you by its {by} "
                f"(evidence {found.evidence:+.1f})")
    return (f"a held-out piece of the sample was NOT recognised by its {by} (evidence "
            f"{found.evidence:+.1f}): record more, in a quiet room")


def speaker_source(args, log=print):
    """``(embed, stop, where)``: the speaker model the conversation will use, reached
    the way a conversation reaches it — your feature hosts, or this machine only with
    ``--encode-on-coordinator`` — or ``(None, stop, why not)``."""
    from brain.regions.frozen import SPEAKER, speaker_spec

    def nothing():
        return None

    spec = speaker_spec(args.voice_model)
    if spec is None:
        return None, nothing, "no speaker model (--voice-model off)"
    if args.encode_on_coordinator:
        from brain.regions.sources import LocalFeatures

        source, server, where = LocalFeatures({SPEAKER: spec}, "cpu"), None, "this machine"
    else:
        from brain.distributed.devices import Registry

        if not [d for d in Registry().devices() if not d.revoked]:
            if os.environ.get("HBP_CONTAINER"):      # ./hbp enrol: the owner's commands are ./hbp's
                return None, nothing, ("no feature host is enrolled to serve it yet (on the Spark "
                                       "`./hbp pair gpu-pc`, then `./hbp setup gpu --join CODE` and "
                                       "`./hbp up` on the GPU PC; then `./hbp enrol` again)")
            return None, nothing, ("no device is enrolled to serve it (pair one, start "
                                   "`python -m brain.regionparallel host` there, or pass "
                                   "--encode-on-coordinator)")
        import time

        import torch

        from brain.config import Config
        from brain.regionparallel.launch import start_features

        source, server = start_features(args, Config(), torch.device("cpu"), None, log=log,
                                        raw_only=True, specs={SPEAKER: spec})
        where = "your feature hosts"
        deadline = time.monotonic() + float(args.feature_wait)
        while source is not None and not source.available(SPEAKER) and time.monotonic() < deadline:
            time.sleep(0.2)

    def stop():
        pool = getattr(source, "pool", None)
        if pool is not None:
            pool.stop()
        if server is not None:
            server.stop()

    name = spec.get("name") or "the stand-in"
    if source is None or not source.available(SPEAKER):
        stop()
        return None, nothing, f"no machine served {name} within {args.feature_wait:.0f} s"
    try:                                     # built (or reached) now, not mid-enrolment
        import torch

        tone = 0.1 * np.sin(np.arange(voices.RATE, dtype=np.float32) * 0.07)
        if not source.encode(SPEAKER, torch.from_numpy(tone).reshape(1, -1), wait=False):
            raise RuntimeError("no embedding came back")
    except Exception as error:
        stop()
        return None, nothing, f"{name} could not be used ({type(error).__name__}: {str(error)[:300]})"
    listener = voiceprint.VoiceListener(log=log)
    listener.attach(source)
    return listener.embed, stop, where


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
    parser.add_argument("--role", choices=("owner", "researcher", "guest"), default="owner",
                        help="who they are to the research (default: its owner, its person)")
    parser.add_argument("--relation", default="",
                        help="for a researcher or guest: what they are to it, if you decide to "
                             "tell it (default: nothing)")
    parser.add_argument("--registry", type=Path, default=Path("research/participants.json"),
                        help="the research registry a researcher or guest must be in, with "
                             "consent (default %(default)s); - reads it from standard input "
                             "(python -m brain.research.participants show NAME --as-registry: the "
                             "life's account cannot read the record's folder)")
    from brain.config import Config
    from brain.regionparallel.launch import add_feature_arguments

    parser.add_argument("--voice-model", default=Config().speaker_encoder,
                        help="the speaker model for your voice print — the brain's "
                             "speaker_encoder (default %(default)s), stand-in, or off")
    add_feature_arguments(parser)
    args = parser.parse_args(argv)

    if args.role != "owner":
        from brain.research.participants import Registry

        voiced = bool(args.voice) or args.record > 0
        registry = (Registry.from_text(sys.stdin.read()) if str(args.registry) == "-"
                    else Registry(args.registry))
        allowed, why = registry.allows(args.name, "voice" if voiced else None)
        if not allowed:
            print(f"Not enrolled: {why}. Register them with their consent first: "
                  f"python -m brain.research.participants add {args.name} --role {args.role} ...")
            return 2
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
    embed, stop, where = (speaker_source(args) if samples else (None, lambda: None, ""))
    try:
        made_up = []
        if embed is not None:
            from brain.eval.voices import made_up_voices

            made_up = [(m, voices.RATE) for m in made_up_voices()]
        if args.role == "owner":
            owner = memory.enrol_owner(args.name, samples, avatar=args.avatar or args.name,
                                       appearance_vector=look, embed=embed, made_up=made_up)
        else:
            owner = memory.enrol(args.name, samples, avatar=args.avatar or args.name,
                                 appearance_vector=look, embed=embed, made_up=made_up,
                                 relation=args.relation)
        memory.save(root)
        if args.role == "owner":
            # Friendship (docs/friendship.md): its bond with its person starts warm, as a
            # child's with the one who raises it; anyone else's starts neutral when met.
            from brain.selfhood.bonds import beside_people

            bonds = beside_people(root)
            bonds.enrol_owner(owner.pid)
            bonds.save()
        views = len(memory.banks.get(owner.pid, {}).get("voice", []))
        if args.role == "owner":
            print(f"Enrolled {owner.name} as its person ({owner.relation_to_me}); "
                  f"its bond with you starts warm.")
        else:
            print(f"Enrolled {owner.name} ({args.role}"
                  + (f"; to it: {owner.relation_to_me}" if owner.relation_to_me else "") + ").")
        print(f"  voice: {views} view{'s' if views != 1 else ''} of your voice"
              + ("" if views else " — none: it will know you by name in the world and at the keyboard"))
        prints = [(cue, table[owner.pid]) for cue, table in memory.prints.prints.items()
                  if owner.pid in table]
        for cue, found in prints:
            print(f"  voice print: {int(found.counts.sum())} pieces through the speaker model "
                  f"({args.voice_model}, fingerprint {cue.split(':', 1)[1]}) on {where}")
        if samples and not prints:
            print(f"  voice print: none — {where}. It knows your voice by its signature "
                  f"until a machine serves the speaker model; enrol again then.")
        print(f"  in the world: known as {', '.join([owner.name] + owner.aliases)}")
        if look is not None:
            print("  avatar: appearance stored")
        if samples:
            print("  check: " + held_out_check(memory, samples, embed=embed, made_up=made_up))
    finally:
        stop()
    print(f"Stored in {root} (nothing was sent anywhere).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
