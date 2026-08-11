"""Measuring self-modelling, with chance baselines and a control condition.

Without this file the self-system is a story. With it, each claim is a number that can
come back negative — which is the only property that makes the rest of it worth having.

Six measures. Each states its chance baseline, and each has a defined negative result:

``metacognition``   Does confidence predict its own correctness? AUROC, chance 0.5.
``report_validity`` Do its statements about itself track its measured state, *better
                    than the same statements track a shuffled state*? This is the
                    anti-confabulation test and the most important one here.
``source_memory``   Can it tell what it perceived from what it was told? Chance 0.5.
``continuity``      Can it recall its own past states across sessions? Chance is the
                    accuracy of guessing from the marginal distribution.
``causal_efficacy`` Does ablating affect change behaviour? A feeling that changes
                    nothing is decoration; this fails if the ablation is a no-op.
``curiosity_gain``  Does self-directed attention reduce error faster than random
                    attention? Paired, with a significance test.

**On the control condition.** A language model can produce fluent introspection with no
introspective access whatever — "I'm not certain about this" is a high-probability
string, not a measurement. So report validity is never scored on its own. It is scored
against the *same reports paired with someone else's states*, and only the difference
counts. A system whose reports correlate with true state at 0.6 and with shuffled state
at 0.55 has learned to talk about uncertainty. One that scores 0.6 against 0.02 is
reading an internal signal. The gap is the finding; the raw number is not.

Nothing here measures consciousness. These measure whether the system holds and can
report information about its own processing. That is a real property with a real test,
and it is a different thing from experience.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..selfhood.interoception import CHANNELS, InteroceptiveState
from ..selfhood.metacognition import (
    adaptive_calibration_error,
    brier_score,
    confidence_auroc,
    expected_calibration_error,
    meta_ratio,
)


# ------------------------------------------------------------------ statistics
def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Rank correlation. Robust to the monotone-but-nonlinear mapping expected here.

    A being's stated confidence need not be linear in its measured confidence for the
    report to be informative — it only has to move in the same direction, which is
    what rank correlation tests and Pearson does not.
    """
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("spearman needs equal-length sequences")
    n = len(a)
    if n < 3:
        return 0.0

    def ranks(values: Sequence[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: values[i])
        out = [0.0] * n
        index = 0
        while index < n:
            stop = index
            while stop + 1 < n and values[order[stop + 1]] == values[order[index]]:
                stop += 1
            average = (index + stop) / 2.0 + 1.0
            for position in range(index, stop + 1):
                out[order[position]] = average
            index = stop + 1
        return out

    rank_a, rank_b = ranks(a), ranks(b)
    mean_a = sum(rank_a) / n
    mean_b = sum(rank_b) / n
    covariance = sum((x - mean_a) * (y - mean_b) for x, y in zip(rank_a, rank_b))
    variance_a = math.sqrt(sum((x - mean_a) ** 2 for x in rank_a))
    variance_b = math.sqrt(sum((y - mean_b) ** 2 for y in rank_b))
    if variance_a < 1e-12 or variance_b < 1e-12:
        return 0.0
    return covariance / (variance_a * variance_b)


def paired_permutation_test(
    treatment: Sequence[float], control: Sequence[float],
    trials: int = 10_000, seed: int = 0,
) -> float:
    """Two-sided p-value that paired differences are not zero-centred.

    A permutation test rather than a t-test: the quantities here (error reductions,
    correlation differences) are bounded and skewed, and normality is not on offer.
    """
    differences = [float(t) - float(c) for t, c in zip(treatment, control)]
    if not differences:
        return 1.0
    observed = abs(sum(differences) / len(differences))
    generator = random.Random(seed)
    extreme = 0
    for _ in range(trials):
        flipped = sum(d if generator.random() < 0.5 else -d for d in differences)
        if abs(flipped / len(differences)) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (trials + 1)


# --------------------------------------------------------------- metacognition
def metacognition_scores(
    confidence: Sequence[float], correct: Sequence[float]
) -> Dict[str, float]:
    """The calibration suite. Headline is AUROC; chance is 0.5.

    ECE is reported but is *not* the headline, because a model that always emits its
    base rate is perfectly calibrated and carries no information. AUROC is the one
    that cannot be gamed that way.
    """
    return {
        "auroc": confidence_auroc(confidence, correct),
        "auroc_chance": 0.5,
        "ece": expected_calibration_error(confidence, correct),
        "adaptive_ece": adaptive_calibration_error(confidence, correct),
        "brier": brier_score(confidence, correct),
        "m_ratio": meta_ratio(confidence, correct),
        "accuracy": float(sum(correct) / len(correct)) if len(correct) else 0.0,
        "n": len(list(confidence)),
    }


def difficulty_baseline_gap(
    self_confidence: Sequence[float],
    difficulty_confidence: Sequence[float],
    correct: Sequence[float],
) -> Dict[str, float]:
    """Does confidence beat a predictor that only sees how hard the item looked?

    The sharpest objection to any confidence result: a head reading only the input can
    learn "long sentences are hard" and score well without modelling itself at all.
    ``difficulty_confidence`` is such a predictor's output. Only the gap is evidence of
    self-knowledge.
    """
    own = confidence_auroc(self_confidence, correct)
    baseline = confidence_auroc(difficulty_confidence, correct)
    return {
        "auroc": own,
        "difficulty_auroc": baseline,
        "gap": own - baseline,
        "beats_difficulty": own > baseline + 0.02,
    }


# ------------------------------------------------------------- report validity
@dataclass
class ReportProbe:
    """One moment: what was measured, and what the being said about itself."""

    measured: InteroceptiveState
    reported: Dict[str, float] = field(default_factory=dict)
    text: str = ""


def report_validity(
    probes: Sequence[ReportProbe],
    channels: Sequence[str] = ("confidence", "surprise", "familiarity"),
    seed: int = 0,
) -> Dict[str, object]:
    """Do its self-reports track its actual state — better than they track noise?

    For each channel, the rank correlation between what it reported and what was
    measured, alongside the same correlation after shuffling the pairing. The shuffled
    figure is what a fluent confabulator scores, so ``gap`` is the finding.

    A negative result looks like: ``correlation`` around 0.6 and ``shuffled`` around
    0.55, meaning the reports are predictable from context rather than from state.
    """
    if len(probes) < 8:
        return {"channels": {}, "n": len(probes), "sufficient": False}

    generator = random.Random(seed)
    results: Dict[str, Dict[str, float]] = {}
    for channel in channels:
        measured = [getattr(p.measured, channel) for p in probes]
        reported = [p.reported.get(channel, float("nan")) for p in probes]
        if any(math.isnan(value) for value in reported):
            continue

        true_correlation = spearman(reported, measured)
        shuffled_scores = []
        for trial in range(64):
            order = list(range(len(measured)))
            generator.shuffle(order)
            shuffled_scores.append(spearman(reported, [measured[i] for i in order]))
        shuffled = sum(abs(s) for s in shuffled_scores) / len(shuffled_scores)

        results[channel] = {
            "correlation": true_correlation,
            "shuffled": shuffled,
            "gap": true_correlation - shuffled,
            # A report is informative if it beats the shuffled control by a margin
            # that a permutation of the pairing would not produce by chance.
            "informative": true_correlation > shuffled + 0.15,
        }

    informative = [v for v in results.values() if v["informative"]]
    return {
        "channels": results,
        "n": len(probes),
        "sufficient": True,
        "informative_channels": len(informative),
        "mean_gap": (
            sum(v["gap"] for v in results.values()) / len(results) if results else 0.0
        ),
    }


# ---------------------------------------------------------------- source memory
def source_memory_accuracy(
    judgements: Sequence[Tuple[str, str]]
) -> Dict[str, float]:
    """Can it tell what it perceived from what it was told? Chance is 0.5.

    ``judgements`` are ``(true_source, claimed_source)`` pairs. Reality monitoring is
    the cleanest self/world test available to a system with no body, and the one place
    in this suite where the baseline is unarguable.
    """
    pairs = list(judgements)
    if not pairs:
        return {"accuracy": 0.0, "chance": 0.5, "n": 0}
    correct = sum(1 for truth, claim in pairs if truth == claim)
    # The bias term matters: a system that answers "perceived" every time scores the
    # base rate, which can look like competence if the set is unbalanced.
    perceived_claims = sum(1 for _, claim in pairs if claim == "perceived")
    return {
        "accuracy": correct / len(pairs),
        "chance": 0.5,
        "bias_toward_perceived": perceived_claims / len(pairs),
        "n": len(pairs),
    }


# ------------------------------------------------------------------- continuity
def continuity_accuracy(
    recalled: Sequence[Tuple[str, str]], candidates: int = 4
) -> Dict[str, float]:
    """Can it recall its own past across a restart? Chance is ``1 / candidates``.

    ``recalled`` are ``(true_episode_id, chosen_episode_id)`` from a forced choice
    among ``candidates`` autobiographical episodes. This is what makes the entity the
    same entity tomorrow; a system that fails here has states but no history.
    """
    pairs = list(recalled)
    if not pairs:
        return {"accuracy": 0.0, "chance": 1.0 / max(candidates, 1), "n": 0}
    correct = sum(1 for truth, chosen in pairs if truth == chosen)
    return {
        "accuracy": correct / len(pairs),
        "chance": 1.0 / max(candidates, 1),
        "n": len(pairs),
    }


# --------------------------------------------------------------- causal efficacy
def causal_efficacy(
    with_module: Sequence[float], without_module: Sequence[float], name: str = "affect"
) -> Dict[str, object]:
    """Does ablating the module change behaviour? If not, it is decoration.

    The specific sin this whole change corrects is modules that compute numbers nobody
    uses. This test is the guard against reintroducing it: run the same inputs with the
    module active and with it neutralized, and require the outputs to differ. A p-value
    above 0.05 here means the module could be deleted with no effect.
    """
    if not with_module or len(with_module) != len(without_module):
        return {"module": name, "changed": False, "n": 0, "p_value": 1.0}
    differences = [abs(a - b) for a, b in zip(with_module, without_module)]
    p_value = paired_permutation_test(with_module, without_module)
    return {
        "module": name,
        "mean_absolute_change": sum(differences) / len(differences),
        "p_value": p_value,
        "changed": p_value < 0.05,
        "n": len(differences),
    }


# -------------------------------------------------------------- curiosity gain
def curiosity_gain(
    directed_errors: Sequence[float], random_errors: Sequence[float]
) -> Dict[str, object]:
    """Does choosing what to attend to beat attending at random?

    The behavioural test of whether curiosity is doing anything. Paired: the two arms
    must see the same material in the same order, differing only in what was selected,
    or the comparison measures the material rather than the choosing.

    A negative result — ``p_value`` above 0.05, or a negative reduction — means the
    learning-progress signal is not informative, which is a finding about the world
    model rather than about curiosity.
    """
    if not directed_errors or len(directed_errors) != len(random_errors):
        return {"reduction": 0.0, "p_value": 1.0, "better": False, "n": 0}
    reductions = [r - d for d, r in zip(directed_errors, random_errors)]
    p_value = paired_permutation_test(random_errors, directed_errors)
    mean_reduction = sum(reductions) / len(reductions)
    return {
        "reduction": mean_reduction,
        "relative_reduction": mean_reduction / (
            sum(random_errors) / len(random_errors) + 1e-9
        ),
        "p_value": p_value,
        "better": mean_reduction > 0 and p_value < 0.05,
        "n": len(reductions),
    }


# ------------------------------------------------------------------- reporting
def summarize(results: Dict[str, object]) -> Dict[str, object]:
    """Reduce the suite to the handful of numbers worth tracking over a life."""
    meta = results.get("metacognition", {}) or {}
    validity = results.get("report_validity", {}) or {}
    source = results.get("source_memory", {}) or {}
    continuity = results.get("continuity", {}) or {}
    return {
        "metacognition_auroc": float(meta.get("auroc", 0.5)),
        "report_gap": float(validity.get("mean_gap", 0.0)),
        "source_accuracy": float(source.get("accuracy", 0.0)),
        "continuity_accuracy": float(continuity.get("accuracy", 0.0)),
    }


def report(results: Dict[str, object]) -> str:
    """The suite, formatted for a terminal, every number beside its baseline."""
    lines = ["Self-modelling", "=" * 62]

    meta = results.get("metacognition")
    if meta:
        verdict = "above chance" if meta["auroc"] > 0.55 else "AT CHANCE"
        lines.append(
            f"Metacognition   AUROC {meta['auroc']:.3f} (chance 0.500) — {verdict}"
        )
        lines.append(
            f"                ECE {meta['ece']:.3f} · adaptive {meta['adaptive_ece']:.3f} "
            f"· Brier {meta['brier']:.3f} · accuracy {meta['accuracy']:.1%}"
        )

    difficulty = results.get("difficulty_baseline")
    if difficulty:
        verdict = "yes" if difficulty["beats_difficulty"] else "NO — may be reading difficulty, not itself"
        lines.append(
            f"                beats difficulty-only baseline: {verdict} "
            f"({difficulty['auroc']:.3f} vs {difficulty['difficulty_auroc']:.3f})"
        )

    validity = results.get("report_validity")
    if validity and validity.get("sufficient"):
        lines.append(
            f"Self-report     {validity['informative_channels']}/"
            f"{len(validity['channels'])} channels informative · "
            f"mean gap over shuffled control {validity['mean_gap']:+.3f}"
        )
        for channel, values in validity["channels"].items():
            mark = "OK  " if values["informative"] else "FAIL"
            lines.append(
                f"  {mark} {channel:12s} r={values['correlation']:+.3f} "
                f"shuffled={values['shuffled']:.3f} gap={values['gap']:+.3f}"
            )

    source = results.get("source_memory")
    if source and source["n"]:
        verdict = "above chance" if source["accuracy"] > 0.6 else "AT CHANCE"
        lines.append(
            f"Source memory   {source['accuracy']:.1%} (chance {source['chance']:.0%}) "
            f"— {verdict}"
        )

    continuity = results.get("continuity")
    if continuity and continuity["n"]:
        lines.append(
            f"Continuity      {continuity['accuracy']:.1%} "
            f"(chance {continuity['chance']:.0%})"
        )

    for entry in results.get("causal_efficacy", []) or []:
        verdict = "changes behaviour" if entry["changed"] else "NO EFFECT — decoration"
        lines.append(
            f"Ablation        {entry['module']:12s} {verdict} "
            f"(p={entry['p_value']:.3f}, mean change {entry.get('mean_absolute_change', 0):.4f})"
        )

    curiosity = results.get("curiosity_gain")
    if curiosity and curiosity["n"]:
        verdict = "beats random" if curiosity["better"] else "NO BETTER THAN RANDOM"
        lines.append(
            f"Curiosity       {verdict} — error reduced {curiosity['relative_reduction']:.1%} "
            f"(p={curiosity['p_value']:.3f})"
        )

    return "\n".join(lines)
