"""Sleep: turning episodes into knowledge without losing what was already known.

Continuous gradient updates on live input overwrite corpus training within hours.
Catastrophic forgetting is not solved, and what follows are mitigations rather than a
fix — they need tuning, and slow drift over long unattended runs should be expected
rather than assumed away.

Four defences, layered:

1. **Replay ratio** — the workhorse. Live experience never dominates a batch.
2. **Plasticity mask** — sensory encoders stay largely frozen while awake; the
   hippocampus and association cortex stay plastic. This mirrors the difference between
   adult cortical and hippocampal plasticity, and it is why the awake loop can afford
   to learn at all.
3. **Anchor penalty** — L2 toward a slowly-updated copy, so weights that matter to what
   was already learned are expensive to move.
4. **Regression alarm** — held-out benchmarks every cycle, with automatic rollback.

The fourth is the one that makes leaving this running overnight reasonable. Build it
before the first unattended run, not after losing a checkpoint to its absence.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from ..eval.benchmark import Benchmark, RegressionAlarm

# Modules that keep learning while the being is awake. Everything else is frozen until
# sleep, when consolidation can afford to touch it under replay.
#
# The self-system belongs here and was missing: metacognition and affect are exactly
# the things that should track the situation as it changes, and freezing them until
# the next sleep cycle means the being's confidence in itself is stale for hours at a
# time. "amygdala" was in this list and no longer exists — a name matched by nothing,
# which is silent rather than loud because the check below is a membership test.
AWAKE_PLASTIC = (
    "hippocampus", "association", "basal_ganglia", "hypothalamus",
    "self_system", "inquiry",
)


class Consolidator:
    """Runs sleep cycles: replay, consolidate, benchmark, and roll back if worse."""

    def __init__(
        self,
        trainer,
        checkpoint_path: Path,
        replay_ratio: float = 0.2,
        anchor_strength: float = 0.01,
        alarm: Optional[RegressionAlarm] = None,
    ):
        self.trainer = trainer
        self.checkpoint_path = Path(checkpoint_path)
        # Live experience is a fifth of a batch at most; the rest is corpus. Raising
        # this is the fastest way to make the being forget what it was taught.
        self.replay_ratio = replay_ratio
        self.anchor_strength = anchor_strength
        self.alarm = alarm or RegressionAlarm()
        self.anchor = self._snapshot()
        self.cycles = 0

    def _snapshot(self) -> Dict[str, torch.Tensor]:
        return {
            name: param.detach().clone()
            for name, param in self.trainer.model.named_parameters()
        }

    def anchor_penalty(self) -> torch.Tensor:
        """L2 back toward the last consolidated state — resistance, not prohibition."""
        model = self.trainer.model
        total = torch.zeros((), device=self.trainer.device)
        for name, param in model.named_parameters():
            reference = self.anchor.get(name)
            if reference is not None and reference.shape == param.shape:
                total = total + (param - reference.to(param.device)).pow(2).sum()
        return self.anchor_strength * total

    @staticmethod
    def set_plasticity(model: nn.Module, awake: bool) -> int:
        """Freeze or unfreeze by region. Returns the number of trainable parameters."""
        trainable = 0
        for name, param in model.named_parameters():
            region = name.split(".", 1)[0]
            param.requires_grad_(not awake or region in AWAKE_PLASTIC)
            if param.requires_grad:
                trainable += param.numel()
        return trainable

    def sleep(
        self,
        corpus_batches: Callable[[int], List[tuple]],
        rounds: int = 32,
        evaluate: Optional[Callable[[], Dict[str, float]]] = None,
    ) -> Dict[str, object]:
        """One consolidation cycle.

        ``corpus_batches(n)`` supplies ``(source, batch)`` pairs from the original
        corpora; episodes are replayed against them so the being cannot drift toward
        whatever it happened to see today.
        """
        model = self.trainer.model
        self.set_plasticity(model, awake=False)
        before = self._snapshot()

        losses: List[float] = []
        for source, batch in corpus_batches(rounds):
            metrics = self.trainer.step(source, batch)
            losses.append(metrics.get("loss", 0.0))

        self.cycles += 1
        result: Dict[str, object] = {
            "cycle": self.cycles,
            "rounds": len(losses),
            "mean_loss": sum(losses) / max(len(losses), 1),
            "episodes": len(self.trainer.episodic),
            "rolled_back": False,
        }

        if evaluate is not None:
            benchmark = Benchmark(
                step=self.trainer.steps,
                age_years=self.trainer.curriculum.age_years,
                metrics=evaluate(),
            )
            verdict = self.alarm.check(benchmark)
            result["benchmark"] = benchmark.metrics
            result["regressions"] = verdict["regressions"]

            if verdict["should_rollback"]:
                # Restore rather than merely warn. An unattended run that notices it is
                # degrading and continues anyway is worse than one that never checked.
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        saved = before.get(name)
                        if saved is not None and saved.shape == param.shape:
                            param.copy_(saved)
                result["rolled_back"] = True
            else:
                self.anchor = self._snapshot()

        # Episodes that have been consolidated have served their purpose; keeping every
        # one forever would grow the store without bound and crowd out replay material
        # that still has something to teach.
        kept = max(len(self.trainer.episodic) // 2, 1024)
        result["pruned"] = self.trainer.episodic.prune(kept)

        self.set_plasticity(model, awake=True)
        return result
