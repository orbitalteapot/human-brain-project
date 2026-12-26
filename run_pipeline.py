"""Run the whole thing, unattended, for as long as it takes.

Fetches the corpora, grows each organ in turn, assembles them into one brain, and lives
the lifecycle — resuming exactly where it left off if anything interrupts it. Designed
to be started once and left alone for a fortnight.

    python run_pipeline.py --days 14 --preset 32gb --gpu-decode --workers 8
    python run_pipeline.py --status                  # where is it up to?
    python run_pipeline.py --plan                    # what it would do, without doing it
    python run_pipeline.py --days 14 --own-senses yes  # also train its own ear
    python run_pipeline.py --days 14 --distributed    # count the vocabulary on the
                                                      # owner's enrolled devices too
    python run_pipeline.py --days 14 --modalities text,hearing   # made without sight

**Transcoding is not a stage.** Shrinking a 1080p archive to the 128p the brain looks at
(``scripts/transcode_life.py``, which can also run on the owner's enrolled devices with
``--distributed``) is a separate step the owner runs first, on the originals, into
``corpora/video``; this pipeline reads what it produced and never touches the archive.

It checks the machine first and refuses to start on a blocking problem — a dead driver,
a full disk — because those cost days rather than minutes when found late.

Three things make it safe to walk away from:

**It resumes.** Every stage's completion is recorded, so restarting after a crash, a
reboot, or a deliberate stop picks up at the stage that was interrupted rather than at
the beginning.

**It cannot lose progress.** Each stage keeps rotating checkpoint generations and copies
a permanent milestone on completion, outside the rotation. A save that would write
non-finite weights is refused rather than allowed to overwrite the last good one.

**It stops rather than wasting a week.** If a stage produces unusable weights or its
metric flatlines, the pipeline halts and says so instead of burning the remaining budget.

Video is the one corpus you supply. Everything else — reading, speech, and the optional
modern text behind ``--modern-text`` — is downloaded, resumed and verified without you.
The run stops immediately if there is no footage, before spending hours on downloads
that would only be followed by a stage it cannot run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

# Relative shares of the time budget. The critical path comes first; a brain you can
# talk to exists at the end of `lifecycle`, with Whisper covering hearing. The share
# that once trained a voice went to hearing: the being has no motor output at all, so
# there is nothing left to train on the way out.
STAGES = [
    ("preflight", 0.0, "Check the GPU, disk, and corpora before committing"),
    ("corpora", 0.0, "Fetch Gutenberg and LibriSpeech; check your footage is there"),
    ("vocabulary", 0.0, "Cut the teacher's vocabulary to the tokens the corpus uses"),
    ("probe", 0.0, "Measure the largest brain that fits — the run that will actually train"),
    ("reading", 0.26, "Reading and writing — the critical path"),
    ("vision", 0.21, "Seeing and object separation — the critical path"),
    ("merge", 0.0, "Assemble the trained organs into one brain"),
    ("lifecycle", 0.30, "Live the lifecycle: grounding, memory, dialogue"),
    ("hearing", 0.23, "Its own ear (CTC from scratch) — off unless asked for"),
    ("remerge", 0.0, "Fold the learned ear back in"),
]

# Stages behind the confirmation gate: expensive, and Whisper already covers hearing.
OWN_SENSES = {"hearing", "remerge"}

# What each stage needs the brain to be made with (``--modalities``); a stage for a sense
# it is made without is skipped, said plainly, and its share of the time goes to the
# lifecycle, which trains everything the brain does have.
STAGE_NEEDS = {"vision": "vision", "hearing": "hearing", "remerge": "hearing"}
SENSE_WORDS = {"vision": "sight", "hearing": "hearing"}
ALL_MODALITIES = ("text", "hearing", "vision")


def modalities_of(overrides) -> tuple:
    """The modalities named among ``--set`` pairs (``--modalities`` adds one), parsed
    without importing torch; all three when none is named. Validated by the trainers."""
    found = ALL_MODALITIES
    for item in overrides or ():
        key, sep, raw = str(item).partition("=")
        if sep and key.strip() == "modalities":
            named = {part.strip().lower() for part in raw.replace("+", ",").split(",")}
            found = tuple(m for m in ALL_MODALITIES if m in named | {"text"})
    return found


# Kept in step with brain/data/media.py, but spelled out here so the pipeline stays
# importable without torch — `--plan` and `--status` must answer instantly.
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
TRANSCRIPT_SUFFIX = ".transcript.jsonl"

_FETCHER: object = None


def load_fetcher():
    """Import ``scripts/fetch_corpora.py`` as a module — it is a script, not a package.

    Sharing its idea of "this corpus is already here" is what stops the pipeline
    re-downloading 12 GiB it already has. If it cannot be loaded the pipeline simply
    runs the fetcher, which is a no-op for a corpus that is already complete.
    """
    global _FETCHER
    if _FETCHER is None:
        import importlib.util

        path = ROOT / "scripts" / "fetch_corpora.py"
        try:
            spec = importlib.util.spec_from_file_location("fetch_corpora", path)
            module = importlib.util.module_from_spec(spec)
            # Registered before it is executed: @dataclass resolves annotations through
            # sys.modules, and a module missing from there fails on its first dataclass.
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            _FETCHER = module
        except Exception as error:  # noqa: BLE001
            print(f"  (could not load {path}: {error})")
            _FETCHER = False
    return _FETCHER or None


def video_files(folder: Path) -> List[Path]:
    """The videos under ``folder`` (``VIDEO_SUFFIXES``), sorted; none when it is not a folder."""
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)


def video_problem(corpora: Path) -> Optional[str]:
    """The one thing nothing here can fetch for you. Returns what to say, or None.

    Checked before any download: finding an empty video folder after 20 GiB have come
    down wastes hours, and filling it takes the owner longer than the download does.
    """
    video = corpora / "video"
    files = video_files(video)
    kinds = " ".join(sorted(VIDEO_SUFFIXES))
    what_to_do = (
        "  What to do:\n"
        f"    1. put your footage in {video}   ({kinds})\n"
        f"    2. python transcribe.py {video}\n"
        "    3. re-run this same command — finished stages are skipped\n\n"
        "  To run anyway, without vision or grounding, add --allow-no-video."
    )
    if not files:
        return (
            f"  {video} is empty.\n\n"
            "  Video is the one corpus you supply; everything else is fetched\n"
            "  automatically. Vision, grounding and the lifecycle all read from it.\n\n"
            + what_to_do
        )
    if not any(f.with_suffix(TRANSCRIPT_SUFFIX).exists() for f in files):
        return (
            f"  {len(files)} video file(s) in {video}, and not one transcript sidecar.\n\n"
            "  Grounding is what film is for: it needs the words beside the pictures,\n"
            f"  as {TRANSCRIPT_SUFFIX} files written by transcribe.py.\n\n"
            + what_to_do
        )
    return None


@dataclass
class FetchJob:
    """One corpus the pipeline will fetch. Video is never one of these."""
    corpus: str
    command: List[str]
    fatal: bool
    needed: bool


@dataclass
class StageState:
    """One stage's record: its status (pending, running, done, failed or skipped), when it
    started and finished, the hours it has run, and a note (why it failed or was skipped)."""
    status: str = "pending"  # pending | running | done | failed | skipped
    started: Optional[str] = None
    finished: Optional[str] = None
    hours: float = 0.0
    note: str = ""


@dataclass
class PipelineState:
    """The run's record (pipeline.state.json beside the checkpoints): when it started, the
    owner's answer about its own ear, and each stage's ``StageState``."""
    started: Optional[str] = None
    own_senses: Optional[bool] = None
    stages: Dict[str, StageState] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "PipelineState":
        """The record at ``path``, or a new one when there is none."""
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text())
        return cls(
            started=raw.get("started"),
            own_senses=raw.get("own_senses"),
            stages={k: StageState(**v) for k, v in raw.get("stages", {}).items()},
        )

    def save(self, path: Path) -> None:
        """Writes the record to ``path`` whole (a temporary file moved into place)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "started": self.started,
            "own_senses": self.own_senses,
            "stages": {k: asdict(v) for k, v in self.stages.items()},
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(path)

    def stage(self, name: str) -> StageState:
        """Stage ``name``'s record, made (pending) the first time it is asked for."""
        return self.stages.setdefault(name, StageState())


def now() -> str:
    """The local time now, to the second, as ISO text."""
    return datetime.now().isoformat(timespec="seconds")


def banner(text: str) -> None:
    """Prints ``text`` between two rules, so a stage's start stands out in the log."""
    print(f"\n{'=' * 72}\n  {text}\n{'=' * 72}", flush=True)


def run(command: List[str], log: Path, budget_hours: float = 0.0) -> int:
    """Run a stage, streaming to a log, stopping it gracefully when its time is up.

    SIGINT rather than SIGKILL: every trainer catches it, saves, and exits cleanly, so a
    stage that runs out of budget still contributes everything it learned.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"  $ {' '.join(str(c) for c in command)}")
    print(f"  log: {log}")
    if budget_hours:
        print(f"  budget: {budget_hours:.1f}h (stops gracefully and saves)")

    started = time.time()
    with log.open("a") as handle:
        handle.write(f"\n\n=== {now()} :: {' '.join(str(c) for c in command)}\n")
        handle.flush()
        process = subprocess.Popen(
            [str(c) for c in command], stdout=handle, stderr=subprocess.STDOUT, cwd=ROOT
        )
        deadline = started + budget_hours * 3600 if budget_hours else None
        try:
            while True:
                try:
                    return process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                if deadline and time.time() > deadline:
                    print("  budget reached — stopping gracefully")
                    process.send_signal(signal.SIGINT)
                    try:
                        return process.wait(timeout=600)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        return process.wait()
        except KeyboardInterrupt:
            print("\n  interrupted — stopping this stage cleanly")
            process.send_signal(signal.SIGINT)
            process.wait(timeout=600)
            raise


def ask_own_senses(state: PipelineState, approve_file: Path) -> bool:
    """The gate before the from-scratch ear.

    Worth a deliberate decision: it adds a large block of compute for something Whisper
    already does well. What it buys is a being whose hearing is entirely its own —
    authenticity rather than capability.

    Answerable from the terminal, or by creating the approval file from anywhere,
    which is what makes it work when nobody is sitting at the machine.
    """
    banner("Decision: train its own ear?")
    print(
        "  The critical path is finished — you have a brain you can talk to, using\n"
        "  Whisper to hear. It answers in writing; it has no voice and no other motor\n"
        "  output, which is deliberate and not a stage that is missing.\n\n"
        "  Training its own ear from scratch adds roughly 165 GPU-hours (~7 days).\n"
        "  It buys authenticity, not capability: the parts that make it *understand*\n"
        "  are already trained.\n\n"
        f"  Approve later from anywhere with:  touch {approve_file}\n"
        f"  Decline with:                      touch {approve_file}.no\n"
    )

    if approve_file.exists():
        print("  approval file present — proceeding")
        return True
    if Path(str(approve_file) + ".no").exists():
        print("  decline file present — stopping after the lifecycle")
        return False

    if not sys.stdin.isatty():
        print("  Not attached to a terminal. Waiting for one of the files above.")
        print("  (Nothing is being wasted — the pipeline is idle, not spinning.)")
        while True:
            if approve_file.exists():
                return True
            if Path(str(approve_file) + ".no").exists():
                return False
            time.sleep(60)

    try:
        answer = input("  Train its own ear? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


class Pipeline:
    """The unattended run: each stage's share of the --days budget (a sense the brain is made
    without gives its share to the lifecycle), the teacher and vocabulary every stage shares, and the
    stages themselves, run by ``run_all``."""
    def __init__(self, args):
        self.args = args
        self.corpora = args.corpora
        self.checkpoints = args.checkpoints
        self.logs = args.logs
        self.milestones = self.checkpoints / "milestones"
        self.state_path = self.checkpoints / "pipeline.state.json"
        self.state = PipelineState.load(self.state_path)
        self.modalities = modalities_of(getattr(args, "set", None))
        self.budget = {name: share * args.days * 24 for name, share, _ in STAGES}
        for name in stages_skipped(self.modalities):
            # Its time goes to the lifecycle, the stage that trains the whole brain.
            self.budget["lifecycle"] += self.budget[name] if name not in OWN_SENSES else 0.0
            self.budget[name] = 0.0

        # Chosen once, for every stage: the teacher's tokenizer becomes the brain's
        # vocabulary for life, so the organs trained separately and the brain they are
        # merged into must all be built in the same token space.
        from brain.teachers import choose_teacher

        flag = getattr(args, "teacher", "auto") or "auto"
        self.teacher = None if (flag == "auto" and not args.preset) else choose_teacher(args.preset, flag)
        vocabulary = getattr(args, "vocabulary", None)
        if vocabulary is None:
            self.vocabulary = self.checkpoints / "vocabulary.json"
        elif str(vocabulary).strip().lower() == "none":
            self.vocabulary = None                      # the full vocabulary, chosen deliberately
        else:
            self.vocabulary = Path(vocabulary)

    def absent_reason(self, name: str) -> Optional[str]:
        """Why stage ``name`` does not run for this brain, or None."""
        needed = STAGE_NEEDS.get(name)
        if needed is None or needed in self.modalities:
            return None
        return f"made without {SENSE_WORDS[needed]}"

    def teacher_overrides(self) -> List[str]:
        """``--set`` lines that pin the teacher and vocabulary for every stage."""
        if self.teacher is None:
            return ["--set", "teacher="]
        trimmed = str(self.vocabulary) if self.vocabulary and self.vocabulary.exists() else None
        return ["--set", f"teacher={self.teacher.name}",
                "--set", f"teacher_quantize={self.teacher.quantize}",
                "--set", f"tokenizer={self.teacher.tokenizer(trimmed)}"]

    def user_overrides(self) -> List[str]:
        """The owner's choices, as every stage is given them: --preset, each --set,
        --gpu-decode, then the teacher and vocabulary (``teacher_overrides``)."""
        overrides = ["--preset", self.args.preset] if self.args.preset else []
        overrides += sum((["--set", o] for o in (self.args.set or [])), [])
        if self.args.gpu_decode:
            overrides += ["--set", "gpu_decode=true"]
        return overrides + self.teacher_overrides()

    # ------------------------------------------------------------------ stages
    def _common(self, budget: float) -> List[str]:
        return self.user_overrides() + [
            "--workers", str(self.args.workers),
            "--batch-size", str(self.args.batch_size),
            "--device", self.args.device,
            "--save-every", str(self.args.save_every),
            "--log-every", "50",
            "--viz", "--port", str(self.args.port), "--host", self.args.host,
            "--max-steps", "0",
        ] + (["--encode-on-coordinator"] if getattr(self.args, "encode_on_coordinator", False)
             else [])

    def stage_preflight(self, budget: float) -> int:
        """Fail here rather than four hours in.

        Blocking problems stop the pipeline: a run that starts on a machine without a
        working GPU will still be running a fortnight later with almost nothing to show,
        and the cause will be a line lost near the top of a log file.
        """
        command = [PYTHON, "scripts/preflight.py",
                   "--corpora", self.corpora, "--checkpoints", self.checkpoints,
                   "--device", self.args.device, "--days", str(self.args.days)]
        if self.args.preset:
            command += ["--preset", self.args.preset]
        command += sum((["--set", o] for o in (self.args.set or [])), [])
        command += self.teacher_overrides()
        if self.args.gpu_decode:
            command += ["--gpu-decode"]
        if self.args.modern_text:
            command += ["--modern-text"]
        if getattr(self.args, "encode_on_coordinator", False):
            command += ["--encode-on-coordinator"]

        code = run(command, self.logs / "preflight.log")
        print((self.logs / "preflight.log").read_text().split("Preflight")[-1].strip()[:2000])
        return code

    def fetch_jobs(self) -> List[FetchJob]:
        """Everything the pipeline will download, and whether it can do without it.

        Reading is the critical path, so a text corpus that will not download stops the
        run. Speech only matters if you asked for its own ear — otherwise Whisper hears
        for it, and an OpenSLR outage should not cost you the fortnight. The optional
        modern text is never fatal.
        """
        fetcher = load_fetcher()
        base = [PYTHON, "scripts/fetch_corpora.py", "--root", str(self.corpora)]
        shards = self.args.modern_text_shards
        wanted = [("text", True),
                  ("speech", self.args.own_senses == "yes" and "hearing" in self.modalities)]
        if self.args.modern_text:
            wanted.append(("modern_text", False))

        jobs = []
        for corpus, fatal in wanted:
            command = base + ["--" + corpus.replace("_", "-")]
            if corpus == "modern_text":
                command += ["--modern-text-shards", str(shards)]
            needed = True
            if fetcher is not None:
                try:
                    needed = not fetcher.is_ready(corpus, self.corpora, shards)
                except Exception:  # noqa: BLE001 — an unreadable corpus is a missing one
                    needed = True
            jobs.append(FetchJob(corpus, command, fatal, needed))
        return jobs

    def stage_corpora(self, budget: float) -> int:
        """Fetch everything except video, and refuse to start without video.

        The footage check comes first on purpose. It is the only thing here a machine
        cannot do for you, and finding it undone is much cheaper before the downloads
        than after them.
        """
        # With text alone the life's footage is not read at all; with hearing only its
        # sound is, so it is still the one corpus the owner supplies.
        senseless = not ({"hearing", "vision"} & set(self.modalities))
        problem = (None if (self.args.allow_no_video or senseless)
                   else video_problem(self.corpora))
        if problem:
            banner("No footage yet — stopping before anything is downloaded")
            print(problem)
            return 2

        video = self.corpora / "video"
        video.mkdir(parents=True, exist_ok=True)
        files = video_files(video)
        untranscribed = [f for f in files if not f.with_suffix(TRANSCRIPT_SUFFIX).exists()]
        if untranscribed:
            print(f"  NOTE: {len(untranscribed)} of {len(files)} video(s) have no transcript;")
            print(f"  grounding only uses transcribed footage. {PYTHON} transcribe.py {video}")

        if self.args.skip_fetch:
            print("  --skip-fetch given")
            return 0

        for job in self.fetch_jobs():
            if not job.needed:
                print(f"  {job.corpus}: already present")
                continue
            code = run(job.command, self.logs / "corpora.log")
            if code == 0:
                continue
            if job.fatal:
                print(
                    f"\n  Could not fetch {job.corpus} (exit {code}).\n"
                    f"  See {self.logs / 'corpora.log'}. Nothing was marked complete, so\n"
                    f"  re-running this command resumes the download rather than restarting it."
                )
                return code
            print(f"  {job.corpus} could not be fetched (exit {code}) — continuing without it")

        command = self.model_command()
        if command is not None:
            code = run(command, self.logs / "models.log")
            if code != 0:
                print(f"\n  Could not fetch the models (exit {code}); see {self.logs / 'models.log'}.\n"
                      f"  Every model is read from this machine's cache with the hub offline, so\n"
                      f"  nothing can load until they are here. Re-running this command retries.")
                return code
        return 0

    def model_command(self) -> Optional[List[object]]:
        """The one-time fetch of the models this machine reads, or None: the teacher (whole
        when it runs here, its tokenizer when it runs on another machine) and the preset's
        donor. Every later load reads them from the cache with the hub offline
        (``brain/hub.py``), so this stage is the only one that downloads a model."""
        from brain.teachers import model_id

        if self.teacher is None or self.teacher.name.startswith("scratch:"):
            return None
        command = [PYTHON, "scripts/fetch_models.py", "--role", "spark",
                   "--teacher", self.teacher.name]
        if self.args.preset:
            command += ["--preset", self.args.preset]
        if not self.teacher.name.startswith("remote:"):
            command.append(model_id(self.teacher.name))       # it runs here: all of it
        return command

    def vocabulary_command(self) -> Optional[List[object]]:
        """The command that cuts the teacher's vocabulary, or None if nothing to cut."""
        if self.teacher is None or self.vocabulary is None:
            return None
        roots = [r for r in (self.corpora / "text", self.corpora / "video") if r.exists()]
        if not roots:
            return None
        command = [PYTHON, "scripts/build_vocabulary.py", *roots,
                   "--teacher", self.teacher.tokenizer(), "--out", self.vocabulary]
        if getattr(self.args, "distributed", False):
            command.append("--distributed")      # same counts, also on enrolled devices
        return command

    def stage_vocabulary(self, budget: float) -> int:
        """Cut the teacher's vocabulary to what this corpus uses — before anything trains.

        The vocabulary is fixed for the brain's life, so this runs before the probe and
        every training stage, and a failure stops the pipeline rather than letting the
        run start in the full 248k-token vocabulary it could never leave. Pass
        ``--vocabulary none`` to choose the full vocabulary deliberately.
        """
        if self.vocabulary is not None and self.vocabulary.exists():
            print(f"  {self.vocabulary} exists — keeping it (the vocabulary is for life)")
            return 0
        command = self.vocabulary_command()
        if command is None:
            print("  no teacher, or no corpus to count — nothing to cut")
            return 0
        code = run(command, self.logs / "vocabulary.log")
        if code != 0:
            print(f"  could not build the vocabulary (see {self.logs / 'vocabulary.log'}).\n"
                  f"  Fix it, or pass --vocabulary none to use the teacher's full vocabulary.")
        return code

    def probe_command(self) -> List[object]:
        """The probe measures the run that will train: same preset, overrides, teacher."""
        return [PYTHON, "scripts/vram_probe.py", "--write",
                "--out", self.checkpoints / "brain.pt.config.json", *self.user_overrides()]

    def stage_probe(self, budget: float) -> int:
        """Advisory, not required.

        Measuring the largest configuration that fits is an optimization. Failing to
        measure — no GPU yet, a driver mismatch — is not a reason to refuse to start a
        two-week run; the shipped defaults are workable and the user can re-probe later.
        """
        code = run(self.probe_command(), self.logs / "probe.log")
        if code != 0:
            print(
                "  probe did not complete — continuing with the configured defaults.\n"
                f"  (see {self.logs / 'probe.log'}; re-run scripts/vram_probe.py later)"
            )
        return 0

    def _train(self, name: str, script: str, corpus: Path, budget: float) -> int:
        if not corpus.exists() or not any(corpus.iterdir()):
            print(f"  {corpus} is empty — skipping {name}")
            return 0
        return run(
            [PYTHON, script, corpus,
             "--checkpoint", self.checkpoints / f"{name}.pt", *self._common(budget)],
            self.logs / f"{name}.log", budget,
        )

    def stage_reading(self, budget: float) -> int:
        """Trains reading and writing (train_reading.py) on corpora/text within ``budget`` hours."""
        return self._train("reading", "train_reading.py", self.corpora / "text", budget)

    def stage_vision(self, budget: float) -> int:
        """Trains seeing (train_vision.py) on corpora/video within ``budget`` hours."""
        return self._train("vision", "train_vision.py", self.corpora / "video", budget)

    def stage_hearing(self, budget: float) -> int:
        """Trains its own ear (train_hearing.py) on corpora/speech within ``budget`` hours."""
        return self._train("hearing", "train_hearing.py", self.corpora / "speech", budget)

    def _merge(self, modules=("reading", "vision", "hearing"), base: Optional[Path] = None) -> int:
        """scripts/merge_brains.py into checkpoints/brain.pt: from ``modules``' checkpoints,
        into a new brain, or into ``base`` (kept but for those modules' regions)."""
        return run(
            [PYTHON, "scripts/merge_brains.py", *(["--base", base] if base is not None else []),
             *sum(([f"--{m}", self.checkpoints / f"{m}.pt"] for m in modules), []),
             "--out", self.checkpoints / "brain.pt"],
            self.logs / "merge.log",
        )

    def stage_merge(self, budget: float) -> int:
        """Assembles the module checkpoints trained so far into checkpoints/brain.pt
        (``_merge``); merging is quick, so ``budget`` is not used."""
        return self._merge()

    def stage_remerge(self, budget: float) -> int:
        """Folds its own ear, once trained, into the brain the lifecycle made: checkpoints/brain.pt
        keeps everything it has (its other regions, its steps, its self) and takes the auditory
        cortex from hearing.pt (``scripts/merge_brains.py --base``)."""
        return self._merge(("hearing",), base=self.checkpoints / "brain.pt")

    def stage_lifecycle(self, budget: float) -> int:
        """Lives the lifecycle (train.py) on checkpoints/brain.pt within ``budget`` hours."""
        return run(
            [PYTHON, "train.py", self.corpora,
             "--checkpoint", self.checkpoints / "brain.pt", *self._common(budget)],
            self.logs / "lifecycle.log", budget,
        )

    # ------------------------------------------------------------------- drive
    def milestone_for(self, name: str) -> Path:
        """Where stage ``name``'s permanent copy is kept: checkpoints/milestones/NAME.pt."""
        return self.milestones / f"{name}.pt"

    def preserve(self, name: str) -> None:
        """Copy the stage's result somewhere rotation will never reach it."""
        for candidate in (self.checkpoints / f"{name}.pt", self.checkpoints / "brain.pt"):
            if candidate.exists():
                self.milestones.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate, self.milestone_for(name))
                sidecar = Path(str(candidate) + ".config.json")
                if sidecar.exists():
                    shutil.copy2(sidecar, str(self.milestone_for(name)) + ".config.json")
                print(f"  milestone: {self.milestone_for(name)}")
                return

    def run_all(self) -> None:
        """Runs every stage not yet done, in order, each within its share of the time, recording
        each one's status as it goes, so the same command resumes at the stage that was interrupted. A
        stage for a sense the brain is made without is skipped; the own-ear stages ask first
        (``ask_own_senses``) unless --own-senses answered; a failed stage stops the run, nothing after it
        running. Ctrl-C leaves the stage pending."""
        if self.state.started is None:
            self.state.started = now()
        approve_file = self.checkpoints / "approve_own_senses"
        finish = datetime.now() + timedelta(days=self.args.days)

        banner(f"Human Brain Project — {self.args.days:.1f} day plan")
        print(f"  corpora     {self.corpora}")
        print(f"  checkpoints {self.checkpoints}")
        print(f"  dashboard   http://{self.args.host}:{self.args.port}")
        print(f"  expected    ~{finish:%Y-%m-%d %H:%M}")
        print("  resume any time with the same command; finished stages are skipped")

        for name, _, description in STAGES:
            stage = self.state.stage(name)
            budget = self.budget[name]

            if stage.status == "done":
                print(f"\n[{name}] already done ({stage.hours:.1f}h) — skipping")
                continue
            if stage.status == "skipped":
                print(f"\n[{name}] skipped earlier — skipping")
                continue
            absent = self.absent_reason(name)
            if absent is not None:
                stage.status, stage.note = "skipped", absent
                self.state.save(self.state_path)
                print(f"\n[{name}] skipped — {absent}")
                continue

            if name in OWN_SENSES:
                if self.state.own_senses is None:
                    self.state.own_senses = (
                        True if self.args.own_senses == "yes"
                        else False if self.args.own_senses == "no"
                        else ask_own_senses(self.state, approve_file)
                    )
                    self.state.save(self.state_path)
                if not self.state.own_senses:
                    stage.status = "skipped"
                    stage.note = "borrowed ear kept"
                    self.state.save(self.state_path)
                    print(f"\n[{name}] declined — Whisper stays in place")
                    continue

            banner(f"[{name}] {description}")
            stage.status, stage.started = "running", now()
            self.state.save(self.state_path)

            began = time.time()
            try:
                code = getattr(self, f"stage_{name}")(budget)
            except KeyboardInterrupt:
                stage.status = "pending"
                stage.hours += (time.time() - began) / 3600
                self.state.save(self.state_path)
                print("\nStopped. Re-run the same command to continue from here.")
                return

            stage.hours += (time.time() - began) / 3600
            stage.finished = now()

            if code != 0:
                stage.status = "failed"
                stage.note = f"exit code {code}"
                self.state.save(self.state_path)
                banner(f"[{name}] FAILED (exit {code})")
                print(
                    f"  See {self.logs / (name + '.log')}\n"
                    f"  Nothing later runs, so nothing already learned is at risk.\n"
                    f"  Fix the cause and re-run the same command."
                )
                return

            stage.status = "done"
            self.preserve(name)
            self.state.save(self.state_path)
            print(f"\n[{name}] done in {stage.hours:.1f}h")

        banner("Pipeline complete")
        self.report()
        print(f"\n  Talk to it:  {PYTHON} live.py")
        print(f"  Keep it developing:  {PYTHON} live.py --autonomous --library ~/documents")

    # ------------------------------------------------------------------ report
    def report(self) -> None:
        """Prints, from the saved record, each stage's status, hours and note, the total, and the
        milestones kept."""
        state = PipelineState.load(self.state_path)
        if not state.stages:
            print("Not started yet.")
            return
        print(f"\n{'stage':<12} {'status':<9} {'hours':>7}  note")
        print("-" * 60)
        total = 0.0
        for name, _, _ in STAGES:
            stage = state.stages.get(name, StageState())
            total += stage.hours
            mark = {"done": "OK", "failed": "FAIL", "running": "...", "skipped": "--"}.get(
                stage.status, ""
            )
            print(f"{name:<12} {mark:<9} {stage.hours:>7.1f}  {stage.note}")
        print("-" * 60)
        print(f"{'total':<12} {'':<9} {total:>7.1f}h")
        milestones = sorted(self.milestones.glob("*.pt")) if self.milestones.exists() else []
        if milestones:
            print(f"\nmilestones kept ({len(milestones)}):")
            for path in milestones:
                print(f"  {path.name:<16} {path.stat().st_size / 2**30:.1f} GiB")

    def plan(self) -> None:
        """Prints what the run would do: each stage's budget (or why it is skipped), the teacher,
        the vocabulary, the modalities, and how transcoding is left to the owner."""
        banner(f"Plan for {self.args.days:.1f} days")
        print(f"{'stage':<12} {'budget':>9}  what")
        print("-" * 68)
        for name, _, description in STAGES:
            hours = self.budget[name]
            gate = "  (asks first)" if name in OWN_SENSES else ""
            absent = self.absent_reason(name)
            if absent is not None:
                print(f"{name:<12} {'—':>9}  skipped: {absent}")
                continue
            print(f"{name:<12} {hours:>8.1f}h  {description}{gate}")
        print("-" * 68)
        print(f"{'total':<12} {sum(self.budget.values()):>8.1f}h")
        from brain.teachers import describe

        print(f"\nteacher     {describe(self.teacher)}")
        if self.teacher is not None:
            print(f"vocabulary  {self.vocabulary or 'the teacher’s full vocabulary'} — fixed for life"
                  + (" · counted here and on the enrolled devices"
                     if getattr(self.args, "distributed", False) else ""))
        print(f"modalities  {', '.join(self.modalities)}")
        if not ({"hearing", "vision"} & set(self.modalities)):
            print("transcoding none: made with text alone, the footage is not read")
        elif "vision" not in self.modalities:
            print("transcoding not a stage: run scripts/transcode_life.py ARCHIVE --out "
                  f"{self.corpora / 'video'} --modalities text,hearing first — the sound "
                  "only, no video is transcoded")
        else:
            print("transcoding not a stage: run scripts/transcode_life.py ARCHIVE --out "
                  f"{self.corpora / 'video'} [--distributed] first, on the originals")


def stages_skipped(modalities) -> List[str]:
    """The stages a brain made with ``modalities`` does not run."""
    return [name for name, needed in STAGE_NEEDS.items() if needed not in modalities]


class _ModalitiesFlag(argparse.Action):
    """``--modalities X`` is ``--set modalities=X`` for every stage (as in brain/cli.py,
    without importing torch)."""

    def __call__(self, parser, namespace, values, option_string=None):
        items = list(getattr(namespace, self.dest, None) or [])
        items.append(f"modalities={values}")
        setattr(namespace, self.dest, items)


def build_parser() -> argparse.ArgumentParser:
    """The pipeline's command line."""
    parser = argparse.ArgumentParser(
        description="Run the whole pipeline unattended.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--days", type=float, default=18.0, help="total time budget")
    parser.add_argument("--corpora", type=Path, default=Path("corpora"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=500,
                        help="steps between checkpoints — lower loses less to a crash")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--own-senses", choices=["ask", "yes", "no"], default="no",
                        help="train its own ear (adds ~7 days); off by default, "
                             "Whisper covers hearing in the meantime")
    parser.add_argument("--preset", default=None,
                        help="size the brain for your card: 16gb / 24gb / 32gb / cpu")
    parser.add_argument("--encode-on-coordinator", action="store_true",
                        help="borrowed senses: let this machine run DINOv2/Whisper (one "
                             "machine). Off: they run on feature hosts only")
    parser.add_argument("--gpu-decode", action="store_true",
                        help="decode video on NVDEC; pair with few --workers")
    parser.add_argument("--skip-fetch", action="store_true",
                        help="assume the corpora are already in place")
    parser.add_argument("--modern-text", action="store_true",
                        help="also fetch FineWeb-Edu, so reading is not limited to "
                             "pre-1928 public domain prose (~4.4 GiB by default, "
                             "needs pyarrow; never fatal if it fails)")
    parser.add_argument("--modern-text-shards", type=int, default=2, metavar="N",
                        help="how many FineWeb-Edu shards, ~2.2 GiB each (default 2)")
    parser.add_argument("--allow-no-video", action="store_true",
                        help="start without footage: reading only, no vision or grounding")
    parser.add_argument("--teacher", default="auto",
                        help="auto (per preset) | none | a model name — chosen once, for life")
    parser.add_argument("--vocabulary", default=None,
                        help="trimmed vocabulary path (default checkpoints/vocabulary.json); "
                             "'none' keeps the teacher's full vocabulary")
    parser.add_argument("--modalities", dest="set", action=_ModalitiesFlag,
                        default=argparse.SUPPRESS, metavar="text[,hearing[,vision]]",
                        help="what the brain is made to take in (default all three); "
                             "stages for a sense it is made without are skipped")
    parser.add_argument("--set", action="append", metavar="field=value",
                        help="override any Config field, passed to every trainer")
    parser.add_argument("--distributed", action="store_true",
                        help="count the vocabulary on the owner's enrolled devices as well "
                             "(build_vocabulary.py --distributed; same result). Transcoding "
                             "is not a stage: run scripts/transcode_life.py [--distributed] "
                             "yourself, before this")
    parser.add_argument("--status", action="store_true", help="report progress and exit")
    parser.add_argument("--plan", action="store_true", help="show the plan and exit")
    parser.add_argument("--reset", metavar="STAGE", help="mark a stage pending and re-run it")
    return parser


def main() -> None:
    """Runs the pipeline; or, with --plan, --status or --reset STAGE, says the plan, says where it is,
    or marks a stage to run again."""
    args = build_parser().parse_args()

    pipeline = Pipeline(args)
    if args.plan:
        return pipeline.plan()
    if args.status:
        return pipeline.report()
    if args.reset:
        pipeline.state.stage(args.reset).status = "pending"
        pipeline.state.save(pipeline.state_path)
        print(f"{args.reset} will run again.")
        return
    pipeline.run_all()


if __name__ == "__main__":
    main()
