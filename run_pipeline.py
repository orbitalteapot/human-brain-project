"""Run the whole thing, unattended, for as long as it takes.

Fetches the corpora, grows each organ in turn, assembles them into one brain, and lives
the lifecycle — resuming exactly where it left off if anything interrupts it. Designed
to be started once and left alone for a fortnight.

    python run_pipeline.py --days 14 --preset 32gb --gpu-decode --workers 8
    python run_pipeline.py --status                  # where is it up to?
    python run_pipeline.py --plan                    # what it would do, without doing it
    python run_pipeline.py --days 14 --own-senses yes  # also train its own ear and voice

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

Video is the one corpus you supply. Everything else is fetched.
"""

from __future__ import annotations

import argparse
import json
import os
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
# talk to exists at the end of `lifecycle`, with Whisper and Piper covering speech.
STAGES = [
    ("preflight", 0.0, "Check the GPU, disk, and corpora before committing"),
    ("corpora", 0.0, "Fetch LibriSpeech, LJSpeech, and Gutenberg"),
    ("probe", 0.0, "Measure the largest brain that fits"),
    ("reading", 0.26, "Reading and writing — the critical path"),
    ("vision", 0.21, "Seeing and object separation — the critical path"),
    ("merge", 0.0, "Assemble the trained organs into one brain"),
    ("lifecycle", 0.30, "Live the lifecycle: grounding, memory, dialogue"),
    ("hearing", 0.17, "Its own ear (CTC from scratch) — off unless asked for"),
    ("voice", 0.06, "Its own voice (mel + Griffin-Lim) — off unless asked for"),
    ("remerge", 0.0, "Fold the learned senses back in"),
]

# Stages behind the confirmation gate: expensive, and Whisper/Piper already cover them.
OWN_SENSES = {"hearing", "voice", "remerge"}


@dataclass
class StageState:
    status: str = "pending"  # pending | running | done | failed | skipped
    started: Optional[str] = None
    finished: Optional[str] = None
    hours: float = 0.0
    note: str = ""


@dataclass
class PipelineState:
    started: Optional[str] = None
    own_senses: Optional[bool] = None
    stages: Dict[str, StageState] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "PipelineState":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text())
        return cls(
            started=raw.get("started"),
            own_senses=raw.get("own_senses"),
            stages={k: StageState(**v) for k, v in raw.get("stages", {}).items()},
        )

    def save(self, path: Path) -> None:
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
        return self.stages.setdefault(name, StageState())


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def banner(text: str) -> None:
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
                    print(f"  budget reached — stopping gracefully")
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
    """The gate before the from-scratch ear and voice.

    Worth a deliberate decision: it roughly doubles the remaining compute for something
    Whisper and Piper already do well. What it buys is a being whose senses are entirely
    its own — authenticity rather than capability.

    Answerable from the terminal, or by creating the approval file from anywhere,
    which is what makes it work when nobody is sitting at the machine.
    """
    banner("Decision: train its own ear and voice?")
    print(
        "  The critical path is finished — you have a brain you can talk to, using\n"
        "  Whisper to hear and Piper to speak.\n\n"
        "  Training its own senses from scratch adds roughly 190 GPU-hours (~8 days).\n"
        "  It buys authenticity, not capability: the parts that make it *understand*\n"
        "  are already trained. Its own voice will be robotic — that is Griffin-Lim,\n"
        "  not undertraining.\n\n"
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
        answer = input("  Train its own ear and voice? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.corpora = args.corpora
        self.checkpoints = args.checkpoints
        self.logs = args.logs
        self.milestones = self.checkpoints / "milestones"
        self.state_path = self.checkpoints / "pipeline.state.json"
        self.state = PipelineState.load(self.state_path)
        self.budget = {name: share * args.days * 24 for name, share, _ in STAGES}

    # ------------------------------------------------------------------ stages
    def _common(self, budget: float) -> List[str]:
        overrides = sum((["--set", o] for o in (self.args.set or [])), [])
        if self.args.preset:
            overrides = ["--preset", self.args.preset] + overrides
        if self.args.gpu_decode:
            overrides += ["--set", "gpu_decode=true"]
        return overrides + [
            "--workers", str(self.args.workers),
            "--batch-size", str(self.args.batch_size),
            "--device", self.args.device,
            "--save-every", str(self.args.save_every),
            "--log-every", "50",
            "--viz", "--port", str(self.args.port), "--host", self.args.host,
            "--max-steps", "0",
        ]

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
        if self.args.gpu_decode:
            command += ["--gpu-decode"]

        code = run(command, self.logs / "preflight.log")
        print((self.logs / "preflight.log").read_text().split("Preflight")[-1].strip()[:2000])
        return code

    def stage_corpora(self, budget: float) -> int:
        if self.args.skip_fetch:
            print("  --skip-fetch given")
            return 0
        code = run(
            [PYTHON, "scripts/fetch_corpora.py", "--all", "--root", self.corpora],
            self.logs / "corpora.log",
        )
        video = self.corpora / "video"
        video.mkdir(parents=True, exist_ok=True)
        if not any(video.iterdir()):
            print(
                f"\n  NOTE: {video} is empty. Vision and grounding need your footage.\n"
                f"  Drop videos there and run: {PYTHON} transcribe.py {video}\n"
            )
        return code

    def stage_probe(self, budget: float) -> int:
        """Advisory, not required.

        Measuring the largest configuration that fits is an optimization. Failing to
        measure — no GPU yet, a driver mismatch — is not a reason to refuse to start a
        two-week run; the shipped defaults are workable and the user can re-probe later.
        """
        code = run(
            [PYTHON, "scripts/vram_probe.py", "--write",
             "--out", self.checkpoints / "brain.pt.config.json"],
            self.logs / "probe.log",
        )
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
        return self._train("reading", "train_reading.py", self.corpora / "text", budget)

    def stage_vision(self, budget: float) -> int:
        return self._train("vision", "train_vision.py", self.corpora / "video", budget)

    def stage_hearing(self, budget: float) -> int:
        return self._train("hearing", "train_hearing.py", self.corpora / "speech", budget)

    def stage_voice(self, budget: float) -> int:
        return self._train("voice", "train_voice.py", self.corpora / "voice", budget)

    def _merge(self) -> int:
        return run(
            [PYTHON, "scripts/merge_brains.py",
             *sum(([f"--{m}", self.checkpoints / f"{m}.pt"]
                   for m in ("reading", "vision", "hearing", "voice")), []),
             "--out", self.checkpoints / "brain.pt"],
            self.logs / "merge.log",
        )

    def stage_merge(self, budget: float) -> int:
        return self._merge()

    def stage_remerge(self, budget: float) -> int:
        return self._merge()

    def stage_lifecycle(self, budget: float) -> int:
        return run(
            [PYTHON, "train.py", self.corpora,
             "--checkpoint", self.checkpoints / "brain.pt", *self._common(budget)],
            self.logs / "lifecycle.log", budget,
        )

    # ------------------------------------------------------------------- drive
    def milestone_for(self, name: str) -> Path:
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
        if self.state.started is None:
            self.state.started = now()
        approve_file = self.checkpoints / "approve_own_senses"
        finish = datetime.now() + timedelta(days=self.args.days)

        banner(f"Human Brain Project — {self.args.days:.1f} day plan")
        print(f"  corpora     {self.corpora}")
        print(f"  checkpoints {self.checkpoints}")
        print(f"  dashboard   http://{self.args.host}:{self.args.port}")
        print(f"  expected    ~{finish:%Y-%m-%d %H:%M}")
        print(f"  resume any time with the same command; finished stages are skipped")

        for name, _, description in STAGES:
            stage = self.state.stage(name)
            budget = self.budget[name]

            if stage.status == "done":
                print(f"\n[{name}] already done ({stage.hours:.1f}h) — skipping")
                continue
            if stage.status == "skipped":
                print(f"\n[{name}] skipped earlier — skipping")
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
                    stage.note = "borrowed ear and voice kept"
                    self.state.save(self.state_path)
                    print(f"\n[{name}] declined — Whisper and Piper stay in place")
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
        banner(f"Plan for {self.args.days:.1f} days")
        print(f"{'stage':<12} {'budget':>9}  what")
        print("-" * 68)
        for name, share, description in STAGES:
            hours = self.budget[name]
            gate = "  (asks first)" if name in OWN_SENSES else ""
            print(f"{name:<12} {hours:>8.1f}h  {description}{gate}")
        print("-" * 68)
        print(f"{'total':<12} {sum(self.budget.values()):>8.1f}h")


def main() -> None:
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
                        help="train its own ear and voice (adds ~8 days); off by default, "
                             "Whisper and Piper cover speech in the meantime")
    parser.add_argument("--preset", default=None,
                        help="size the brain for your card: 16gb / 24gb / 32gb / cpu")
    parser.add_argument("--gpu-decode", action="store_true",
                        help="decode video on NVDEC; pair with few --workers")
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--set", action="append", metavar="field=value",
                        help="override any Config field, passed to every trainer")
    parser.add_argument("--status", action="store_true", help="report progress and exit")
    parser.add_argument("--plan", action="store_true", help="show the plan and exit")
    parser.add_argument("--reset", metavar="STAGE", help="mark a stage pending and re-run it")
    args = parser.parse_args()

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
