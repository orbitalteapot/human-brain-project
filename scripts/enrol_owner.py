"""Its person, known before it is born: your name, your voice, your face.

    python scripts/enrol_owner.py --name Alex --voice me.wav
    python scripts/enrol_owner.py --name Alex --record 15          # from the microphone
    python scripts/enrol_owner.py --name Alex --avatar Alex --voice a.wav --voice b.wav
    python scripts/enrol_owner.py --name Alex --voice me.wav --encode-on-coordinator
    python scripts/enrol_owner.py --name Alex --face me.jpg --face me-side.jpg
    python scripts/enrol_owner.py --name Alex --face-camera 8      # 8 views from the camera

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
beside the checkpoint, where ``talk.py`` and ``live_in_world.py`` look). Not while a life (or
``talk.py``) lives on that memory: it would save its own people memory over the enrolment, so
it is refused then (``./hbp enrol`` stops the life, enrols and starts it again). Nothing is sent
anywhere: this script opens no connection beyond your own feature hosts' port (and
none at all with ``--encode-on-coordinator``), the model loads from the local cache
only, and the recording stays as a voice signature (pitch and spectral statistics) and
a voice print (512 numbers), not as audio.

Speak naturally for 10–30 seconds — reading anything aloud is fine; more, in different
moods, is better. Enrolling again adds to what it knows of your voice.

**Your face** (``brain/memory/faces.py``): a photo of you (``--face``, repeatable: a few,
in different light, are better than one) or views from a camera on this machine
(``--face-camera N``), each cropped to your face (``--face-box``, else the picture's
middle square: a photo cropped to your face, or you sitting facing the camera), go
through the borrowed vision encoder the life sees with (DINOv2 on your feature hosts; the
preset's, ``--preset``, so the views are in the same space as what its eyes will see),
and each is kept as one view of your face. A robot's camera knows you by them from its
first moment; in the house it learns your avatar's face the first time it meets you.
The pictures stay as numbers (one vector each), not as images.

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
    """``seconds`` from the microphone (``sounddevice``) as mono float32 samples, with their rate."""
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


def read_image(path: Path) -> np.ndarray:
    """An RGB picture as ``[h, w, 3]`` uint8 (anything Pillow reads)."""
    from PIL import Image

    with Image.open(path) as picture:
        return np.asarray(picture.convert("RGB"), dtype=np.uint8).copy()


def camera_views(count: int, device: str = "/dev/video0", every: int = 10) -> List[np.ndarray]:
    """``count`` pictures from a camera on this machine, ``every`` frames apart (PyAV)."""
    try:
        import av
    except ImportError as error:
        raise SystemExit("--face-camera needs PyAV (pip install av); or take a photo and pass "
                         "--face FILE") from error
    print(f"Taking {count} views from {device} — look at the camera, turn a little between them...")
    container = av.open(device, format="v4l2" if device.startswith("/dev/") else None)
    views: List[np.ndarray] = []
    try:
        for index, frame in enumerate(container.decode(video=0)):
            if index % max(int(every), 1) == every - 1:
                views.append(frame.to_ndarray(format="rgb24"))
                if len(views) >= count:
                    break
    finally:
        container.close()
    print("Done.")
    return views


def face_crop(image: np.ndarray, box: str = ""):
    """The face in a picture: ``box`` (``LEFT,TOP,RIGHT,BOTTOM`` in 0..1 of the picture),
    else the picture's middle square — as a crop the vision encoder is given."""
    from brain.memory.faces import crop

    height, width = image.shape[:2]
    if box:
        values = [float(v) for v in box.split(",")]
        if len(values) != 4:
            raise SystemExit("--face-box is LEFT,TOP,RIGHT,BOTTOM, each 0..1 of the picture")
    else:
        side = min(height, width)
        values = [(width - side) / 2 / width, (height - side) / 2 / height,
                  (width + side) / 2 / width, (height + side) / 2 / height]
    return crop(image, values, margin=0.0, min_pixels=8)


def vision_spec(args):
    """The vision encoder the life sees with: ``--vision-model`` (a name, ``stand-in``,
    or a JSON spec), else the life's own (its checkpoint's architecture, or the preset's)."""
    import dataclasses
    from brain.config import Config
    from brain.regions.frozen import VISION, specs_for

    cfg = Config()
    if getattr(args, "preset", None) or getattr(args, "checkpoint", None):
        from brain.cli import load_config

        checkpoint = args.checkpoint if args.checkpoint is not None else None
        cfg = load_config(checkpoint, [], args.preset)
    if args.vision_model:
        cfg = dataclasses.replace(cfg, vision_encoder=args.vision_model)
    cfg = dataclasses.replace(cfg, modalities="text,vision")
    return specs_for(cfg)[VISION]


def encoder_source(args, specs, probe, log=print):
    """``(source, stop, where)``: the frozen encoders in ``specs``, reached the way the
    life reaches them — your feature hosts, or this machine only with
    ``--encode-on-coordinator`` — or ``(None, stop, why not)``. ``probe(source)`` builds or
    reaches each now, not mid-enrolment."""
    def nothing():
        return None

    if args.encode_on_coordinator:
        from brain.regions.sources import LocalFeatures

        source, server, where = LocalFeatures(specs, "cpu"), None, "this machine"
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
                                        raw_only=True, specs=specs)
        where = "your feature hosts"
        deadline = time.monotonic() + float(args.feature_wait)
        while source is not None and not all(source.available(n) for n in specs) \
                and time.monotonic() < deadline:
            time.sleep(0.2)

    def stop():
        pool = getattr(source, "pool", None)
        if pool is not None:
            pool.stop()
        if server is not None:
            server.stop()

    names = ", ".join(spec.get("name") or "the stand-in" for spec in specs.values())
    if source is None or not all(source.available(n) for n in specs):
        stop()
        return None, nothing, f"no machine served {names} within {args.feature_wait:.0f} s"
    try:                                     # built (or reached) now, not mid-enrolment
        probe(source)
    except Exception as error:
        stop()
        return None, nothing, f"{names} could not be used ({type(error).__name__}: {str(error)[:300]})"
    return source, stop, where


def speaker_source(args, log=print):
    """``(embed, stop, where)``: the speaker model the conversation will use, reached
    the way a conversation reaches it — your feature hosts, or this machine only with
    ``--encode-on-coordinator`` — or ``(None, stop, why not)``."""
    embed, _, stop, where = sources(args, voice=True, face=False, log=log)
    return embed, stop, where


def sources(args, voice: bool, face: bool, log=print):
    """``(embed voice, embed face, stop, where)``: the speaker model and the vision encoder
    the life will use, from one source (one feature port); each None when not asked for,
    not configured, or not served (``where`` says why)."""
    import torch

    from brain.memory.faces import FaceListener
    from brain.regions.frozen import SPEAKER, VISION, speaker_spec

    def nothing():
        return None

    specs = {}
    spec = speaker_spec(args.voice_model) if voice else None
    if voice and spec is None and not face:
        return None, None, nothing, "no speaker model (--voice-model off)"
    if spec is not None:
        specs[SPEAKER] = spec
    if face:
        specs[VISION] = vision_spec(args)
    if not specs:
        return None, None, nothing, ""

    def probe(source):
        if SPEAKER in specs:
            tone = 0.1 * np.sin(np.arange(voices.RATE, dtype=np.float32) * 0.07)
            if not source.encode(SPEAKER, torch.from_numpy(tone).reshape(1, -1), wait=False):
                raise RuntimeError("no embedding came back")
        if VISION in specs:
            if not source.encode(VISION, torch.full((1, 1, 3, 32, 32), 0.5), wait=False):
                raise RuntimeError("no features came back")

    source, stop, where = encoder_source(args, specs, probe, log=log)
    if source is None:
        return None, None, stop, where
    voice_embed = face_embed = None
    if SPEAKER in specs:
        listener = voiceprint.VoiceListener(log=log)
        listener.attach(source)
        voice_embed = listener.embed
    if VISION in specs:
        looker = FaceListener(log=log)
        looker.attach(source)
        face_embed = looker.embed
    return voice_embed, face_embed, stop, where


def clip_allowed(args) -> bool:
    """Whether clips of this person's voice may be kept: the owner always (their decision); a
    researcher or guest only if the registry says they ticked voice clips under version 2 of the
    consent text (``brain.research.participants.keeps``)."""
    if args.role == "owner":
        return True
    try:
        from brain.research.participants import Registry, keeps

        registry = Registry(args.registry) if str(args.registry) != "-" else None
        _, entry = registry.find(args.name) if registry is not None else (None, None)
    except (KeyError, OSError, ValueError):
        return False
    return keeps(entry, "voice_clips")


def main(argv=None) -> int:
    """The command line (the module docstring): check a researcher's or guest's consent, read the voice
    samples, the face pictures and the look, enrol the person in the people memory beside ``--state``
    (as its person, with a warm bond, or as a researcher or guest) and say what it now knows of them.
    Returns 2 when the registry does not allow them, 3 while the life is running on that memory."""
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
    parser.add_argument("--face", type=Path, action="append", default=[],
                        help="a photo of your face (any picture Pillow reads); repeatable")
    parser.add_argument("--face-camera", type=int, default=0, metavar="N",
                        help="take N views of your face from a camera on this machine instead")
    parser.add_argument("--camera-device", default="/dev/video0",
                        help="the camera for --face-camera (default %(default)s)")
    parser.add_argument("--face-box", default="", metavar="LEFT,TOP,RIGHT,BOTTOM",
                        help="where your face is in each picture, 0..1 (default: its middle square)")
    parser.add_argument("--preset", default=None,
                        help="the life's preset: its vision encoder makes your face's views "
                             "(default: the checkpoint's, else the default brain's)")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="the life's checkpoint, whose vision encoder makes your face's views")
    parser.add_argument("--vision-model", default="",
                        help="the vision encoder for your face instead (a model name, or stand-in)")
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

    # The life (or talk.py) keeps its people memory in its own memory and saves it over this
    # one's at its next night or stop: an enrolment while it lives would be lost. ./hbp enrol
    # stops the life first; here it is refused.
    from brain.memory.lifelog import being_written

    lifelog = args.state.parent / "memory" / "lifelog"
    if being_written(lifelog):
        print(f"Not enrolled: the life is running on {args.state.parent} (its memory is being written: "
              f"{lifelog / '.writer'} is locked), and would write over the enrolment. Stop it "
              f"(./hbp enrol stops it, enrols and starts it again), then enrol.")
        return 3

    if args.role != "owner":
        from brain.research.participants import Registry

        voiced = bool(args.voice) or args.record > 0
        faced = bool(args.face) or args.face_camera > 0
        registry = (Registry.from_text(sys.stdin.read()) if str(args.registry) == "-"
                    else Registry(args.registry))
        allowed, why = registry.allows(args.name, "voice" if voiced else None)
        if allowed and faced:
            allowed, why = registry.allows(args.name, "face")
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

    pictures = [read_image(path) for path in args.face]
    if args.face_camera > 0:
        pictures += camera_views(args.face_camera, args.camera_device)
    crops = [c for c in (face_crop(p, args.face_box) for p in pictures) if c is not None]
    if pictures and not crops:
        raise SystemExit("no face to keep: each picture (or its --face-box) is smaller than 8 pixels")

    root = args.state.parent / "memory" / "people"
    memory = PeopleMemory.load(root)
    if samples or crops:
        embed, face_embed, stop, where = sources(args, voice=bool(samples), face=bool(crops))
    else:
        embed, face_embed, stop, where = None, None, (lambda: None), ""
    try:
        made_up = []
        if embed is not None:
            from brain.eval.voices import made_up_voices

            made_up = [(m, voices.RATE) for m in made_up_voices()]
        faces = [f for f in (face_embed(c) for c in crops) if f is not None] if face_embed else []
        if args.role == "owner":
            owner = memory.enrol_owner(args.name, samples, avatar=args.avatar or args.name,
                                       appearance_vector=look, embed=embed, made_up=made_up,
                                       faces=faces)
        else:
            owner = memory.enrol(args.name, samples, avatar=args.avatar or args.name,
                                 appearance_vector=look, embed=embed, made_up=made_up,
                                 relation=args.relation, faces=faces)
        memory.save(root)
        # Short clips of their voice, kept as sound where they agreed (the owner's own decision;
        # a researcher's or guest's tick under version 2 of the consent text: participants.keeps),
        # so a new speaker model can make their voice print again (brain/memory/clips.py).
        if samples and clip_allowed(args):
            from brain.memory.clips import VOICE_SECONDS, Clips

            clips = Clips(root)
            for waveform, rate in samples:
                step = int(VOICE_SECONDS * rate)
                for start in range(0, max(len(waveform) - step // 2, 1), step):
                    clips.add_voice(owner.pid, waveform[start:start + step], rate)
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
        kept = {c: len(b) for c, b in memory.banks.get(owner.pid, {}).items() if c.startswith("face:")}
        for cue, count in kept.items():
            print(f"  face: {count} view{'s' if count != 1 else ''} of your face through the vision "
                  f"encoder ({cue}) on {where}")
        if crops and not faces:
            print(f"  face: none — {where}. It learns your face when it first meets you; enrol "
                  f"again when a machine serves the vision encoder.")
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
