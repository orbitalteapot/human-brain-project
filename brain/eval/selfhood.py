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

Four more arrived with the deciding self (``brain/agency/mind.py``), each a claim the
code makes about itself and each scored against a control:

``affect_meaning``  Does valence track progress against expectation, and arousal
                    track surprise, better than the same series with the pairing
                    shuffled? This is what ``affect_anchor_loss`` is meant to fix.
``instrument_use``  Is ``consult`` reached for more when confidence is low, and does
                    confidence rise more after consulting than after ``attend``?
``wanting_to_improve`` Does competence in the goal domain rise more than in the
                    domains it is not pursuing, over the same periods?
``who_decides``     Of the turns where a language model ran, how many ran it without
                    the policy having chosen ``consult`` or ``use_tool``? Required: 0.

Each of these says ``not enough data`` rather than guess, and says what was missing.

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
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union


from ..selfhood.interoception import InteroceptiveState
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
        for _ in range(64):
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


# ===================================================== the self that decides
# The Mind (brain/agency/mind.py) makes four claims about itself: its affect has a
# fixed meaning, it reaches for a borrowed model when that helps, it wants to get
# better at what it is worst at, and it, not the borrowed model, decides when a model
# runs. Each is measured below against a control. None of them is established by the
# code being written to do it; each can come back at chance, and says so.

ABOVE = "above chance"
AT = "at chance"
BELOW = "below chance"
INSUFFICIENT = "not enough data"
HOLDS = "holds"
VIOLATED = "VIOLATED"

# The actions whose selection is what licenses a language-model call.
GATING_ACTIONS: Tuple[str, ...] = ("consult", "use_tool", "change")
# Calls one decision licenses. Writing a change to its own code takes two: choosing
# which files, then the diff against them. Everything else takes one.
CALLS_PER_ACTION: Dict[str, int] = {"change": 2}


def _get(record: Any, name: str, default: Any = None) -> Any:
    """Read a field from a dataclass, an object or a dict (a log read back from JSON)."""
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _combine(verdicts: Sequence[str]) -> str:
    """One verdict from several parts. A claim passes only if every part was measured
    and passed; a part measured the wrong way round is reported over a missing one."""
    if BELOW in verdicts:
        return BELOW
    if INSUFFICIENT in verdicts:
        return INSUFFICIENT
    return ABOVE if all(v == ABOVE for v in verdicts) else AT


def two_sample_permutation_test(
    treatment: Sequence[float], control: Sequence[float],
    trials: int = 2_000, seed: int = 0,
) -> float:
    """One-sided p-value that ``treatment`` exceeds ``control`` on average.

    The unpaired counterpart of :func:`paired_permutation_test`, for groups made of
    different moments — decisions after consulting against decisions after attending —
    where there is no pairing to keep. Group labels are shuffled; the p-value is the
    fraction of shuffles whose difference in means reaches the observed one.
    """
    a = [float(x) for x in treatment]
    b = [float(x) for x in control]
    if not a or not b:
        return 1.0
    observed = _mean(a) - _mean(b)
    pooled = a + b
    generator = random.Random(seed)
    extreme = 0
    for _ in range(trials):
        generator.shuffle(pooled)
        if _mean(pooled[: len(a)]) - _mean(pooled[len(a):]) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (trials + 1)


def shuffled_correlation(
    a: Sequence[float], b: Sequence[float], trials: int = 200, seed: int = 0
) -> Dict[str, float]:
    """Spearman of ``a`` against ``b``, beside the same with the pairing shuffled.

    ``shuffled`` is the mean absolute correlation over shuffles — the level a pairing
    with no meaning reaches, the same convention :func:`report_validity` uses.
    ``p_value`` is one-sided for a positive relation (the fraction of shuffles reaching
    the observed correlation); ``p_negative`` is the same for a negative one.
    """
    a, b = list(a), list(b)
    observed = spearman(a, b)
    generator = random.Random(seed)
    order = list(range(len(b)))
    scores = []
    for _ in range(trials):
        generator.shuffle(order)
        scores.append(spearman(a, [b[i] for i in order]))
    return {
        "correlation": observed,
        "shuffled": _mean(abs(s) for s in scores),
        "gap": observed - _mean(abs(s) for s in scores),
        "p_value": (sum(1 for s in scores if s >= observed - 1e-12) + 1) / (trials + 1),
        "p_negative": (sum(1 for s in scores if s <= observed + 1e-12) + 1) / (trials + 1),
    }


# ----------------------------------------------------------- affect has a meaning
def affect_meaning(
    states: Sequence[object], trials: int = 200, seed: int = 0, minimum: int = 12,
) -> Dict[str, object]:
    """Does valence mean progress against expectation, and arousal mean surprise?

    ``affect_anchor_loss`` pins those meanings in training. This checks whether they
    held, on the self-states a run actually logged: the rank correlation between
    valence and *learning progress minus expected progress*, and between arousal and
    surprise, each beside the same correlation with the pairing shuffled. Rank
    correlation because the anchor maps both through a squashing function.

    *Progress minus expected progress* is read as ``-progress_error``. The monitor
    stores that residual raw; its ``learning_progress`` and ``expected_progress``
    channels are each squashed against their own running scale, so their difference
    is not the anchored quantity. ``surprise`` is the monitor's normalized channel,
    monotone in raw surprise at any one running scale.

    ``states`` are :class:`InteroceptiveState` or dicts of the same fields — a
    ``SelfEpisode.state`` read back from a checkpoint is one. A negative result is a
    correlation near the shuffled level; ``below chance`` means the sign is inverted,
    so the words ``Affect.describe`` attaches to a state are backwards.
    """
    rows = [s for s in states if s is not None]
    axes = {
        "valence": ("progress - expected progress",
                    lambda s: -float(_get(s, "progress_error")), "progress_error"),
        "arousal": ("surprise", lambda s: float(_get(s, "surprise")), "surprise"),
    }
    results: Dict[str, object] = {}
    for axis, (meaning, read, needed) in axes.items():
        usable = [s for s in rows if _finite(_get(s, axis)) and _finite(_get(s, needed))]
        felt = [float(_get(s, axis)) for s in usable]
        measured = [read(s) for s in usable]
        entry: Dict[str, object] = {"measured_against": meaning, "n": len(usable)}
        if len(usable) < minimum:
            entry.update(verdict=INSUFFICIENT,
                         missing=f"{len(usable)} logged states with {axis} and {needed}; "
                                 f"need {minimum}")
        elif len(set(felt)) < 2 or len(set(measured)) < 3:
            entry.update(verdict=INSUFFICIENT,
                         missing=f"{axis} or {needed} does not vary across the log")
        else:
            entry.update(shuffled_correlation(felt, measured, trials=trials, seed=seed))
            entry["control"] = entry["shuffled"]
            if entry["correlation"] > 0 and entry["p_value"] < 0.05:
                entry["verdict"] = ABOVE
            elif entry["correlation"] < 0 and entry["p_negative"] < 0.05:
                entry["verdict"] = BELOW
            else:
                entry["verdict"] = AT
        results[axis] = entry
    results["n"] = len(rows)
    results["verdict"] = _combine([results["valence"]["verdict"], results["arousal"]["verdict"]])
    return results


# ------------------------------------------------- instruments, used when they help
def instrument_use(
    decisions: Sequence[object],
    instrument: str = "consult",
    control: str = "attend",
    trials: int = 2_000,
    seed: int = 0,
    minimum: int = 20,
) -> Dict[str, object]:
    """Is the instrument reached for when unsure, and does reaching for it help?

    Read from a ``Mind.decisions`` log (``Decision`` objects or their dicts). Two
    questions, each with its own control:

    **when** — is ``instrument`` chosen more often in the less-confident half of the
    decisions than in the more-confident half? The null shuffles which decisions chose
    it, keeping the confidences; the p-value is one-sided. If the log carries each
    decision's full ``probabilities`` (it does not yet), the policy's own P(instrument)
    is also rank-correlated with confidence, which is the sharper reading.

    **helps** — is the change in confidence across the action larger after
    ``instrument`` than after ``control``? A two-sample permutation test, one-sided.
    In the current Mind ``attend`` perceives nothing new, so its change is zero and the
    control amounts to "did consulting raise confidence at all". Perceiving *any* text
    moves confidence, so a sharper control is ``replay``, which also perceives text;
    pass ``control="replay"`` for it. Every action's mean change is reported.

    The log holds only the actions that ran — ``report`` ends deliberation without a
    record — so rates are among non-report choices.
    """
    rows = [d for d in decisions
            if _finite(_get(d, "confidence_before")) and _finite(_get(d, "confidence_after"))]
    confidence = [float(_get(d, "confidence_before")) for d in rows]
    chosen = [1.0 if _get(d, "action") == instrument else 0.0 for d in rows]
    n = len(rows)

    # ------------------------------------------------------------------ when
    when: Dict[str, object] = {"n": n, "chosen": int(sum(chosen))}
    if n < minimum or sum(chosen) < 3 or n - sum(chosen) < 3:
        when.update(verdict=INSUFFICIENT,
                    missing=f"{n} decisions, {int(sum(chosen))} of them {instrument}; "
                            f"need {minimum} with at least 3 of each kind")
    elif len(set(confidence)) < 2:
        when.update(verdict=INSUFFICIENT, missing="confidence does not vary across the log")
    else:
        order = sorted(range(n), key=lambda i: (confidence[i], i))
        half = n // 2
        low, high = order[:half], order[n - half:]

        def rise(labels: Sequence[float]) -> float:
            return _mean(labels[i] for i in low) - _mean(labels[i] for i in high)

        observed = rise(chosen)
        generator = random.Random(seed)
        labels = list(chosen)
        above = below = 0
        for _ in range(trials):
            generator.shuffle(labels)
            value = rise(labels)
            above += value >= observed - 1e-12
            below += value <= observed + 1e-12
        p_value, p_negative = (above + 1) / (trials + 1), (below + 1) / (trials + 1)
        when.update(
            rate_when_unsure=_mean(chosen[i] for i in low),
            rate_when_sure=_mean(chosen[i] for i in high),
            rise=observed, control=0.0, p_value=p_value,
            verdict=(ABOVE if observed > 0 and p_value < 0.05
                     else BELOW if observed < 0 and p_negative < 0.05 else AT),
        )
        probability = [
            (_get(d, "probabilities") or {}).get(instrument) for d in rows
        ]
        if all(_finite(p) for p in probability):
            when["policy_correlation"] = spearman(confidence, probability)

    # ----------------------------------------------------------------- helps
    gains: Dict[str, List[float]] = {}
    for d in rows:
        gains.setdefault(str(_get(d, "action")), []).append(
            float(_get(d, "confidence_after")) - float(_get(d, "confidence_before"))
        )
    treated, untreated = gains.get(instrument, []), gains.get(control, [])
    helps: Dict[str, object] = {
        "n": len(treated), "control_n": len(untreated),
        "mean_gain_by_action": {a: _mean(g) for a, g in sorted(gains.items())},
    }
    if len(treated) < 3 or len(untreated) < 3:
        helps.update(verdict=INSUFFICIENT,
                     missing=f"{len(treated)} {instrument} and {len(untreated)} {control} "
                             "decisions; need 3 of each")
    else:
        gain, baseline = _mean(treated), _mean(untreated)
        p_value = two_sample_permutation_test(treated, untreated, trials=trials, seed=seed)
        p_negative = two_sample_permutation_test(untreated, treated, trials=trials, seed=seed)
        helps.update(
            gain=gain, control=baseline, control_action=control,
            difference=gain - baseline, p_value=p_value,
            verdict=(ABOVE if gain > 0 and gain > baseline and p_value < 0.05
                     else BELOW if gain < baseline and p_negative < 0.05 else AT),
        )

    return {"instrument": instrument, "when": when, "helps": helps,
            "verdict": _combine([when["verdict"], helps["verdict"]])}


# --------------------------------------------------------------- wanting to improve
def competence_snapshot(self_model, goal: str = "", timestamp: Optional[float] = None
                        ) -> Dict[str, object]:
    """What :func:`wanting_to_improve` needs at one moment: the goal and the counts.

    Counts, not accuracies, because accuracy *during* a period is the change in
    correct answers over the change in attempts — which running accuracies alone
    cannot recover.
    """
    return {
        "timestamp": time.time() if timestamp is None else timestamp,
        "goal": goal or "",
        "competence": {
            domain: {"attempts": int(entry.attempts), "correct": float(entry.correct)}
            for domain, entry in self_model.competence.items()
        },
    }


def _counts(snapshot: object) -> Dict[str, Tuple[float, float]]:
    table = _get(snapshot, "competence", {}) or {}
    out = {}
    for domain, entry in table.items():
        attempts, correct = _get(entry, "attempts"), _get(entry, "correct")
        if _finite(attempts) and _finite(correct):
            out[domain] = (float(attempts), float(correct))
    return out


def _goal_epochs(
    snapshots: Sequence[object], min_attempts: int
) -> List[List[Tuple[float, float]]]:
    """Runs of consecutive periods under one goal: per period, the goal domain's
    accuracy *during* it and the mean during-accuracy of the domains not pursued.

    A domain counts in a period only with ``min_attempts`` new attempts in it. A
    period with nothing to compare, or a change of goal, ends the run; runs shorter
    than three periods have no trend to measure and are dropped.
    """
    snapshots = list(snapshots)
    epochs: List[List[Tuple[float, float]]] = []
    current: List[Tuple[float, float]] = []
    holding: Optional[str] = None
    for start, end in zip(snapshots, snapshots[1:]):
        goal = str(_get(start, "goal", "") or "")
        before, after = _counts(start), _counts(end)
        during = {}
        for domain, (attempts, correct) in after.items():
            old_attempts, old_correct = before.get(domain, (0.0, 0.0))
            if attempts - old_attempts >= min_attempts:
                during[domain] = (correct - old_correct) / (attempts - old_attempts)
        others = [value for domain, value in during.items() if domain != goal]
        usable = bool(goal) and goal in during and bool(others)
        if not usable or goal != holding:
            if len(current) >= 3:
                epochs.append(current)
            current, holding = [], (goal if usable else None)
        if usable:
            current.append((during[goal], _mean(others)))
    if len(current) >= 3:
        epochs.append(current)
    return epochs


def _pooled_slope(series: Sequence[Sequence[float]]) -> float:
    """Least-squares slope per period, with each series centred on its own mean."""
    numerator = denominator = 0.0
    for values in series:
        middle, level = (len(values) - 1) / 2.0, _mean(values)
        for position, value in enumerate(values):
            numerator += (position - middle) * (value - level)
            denominator += (position - middle) ** 2
    return numerator / denominator if denominator else 0.0


def wanting_to_improve(
    snapshots: Sequence[object],
    control_snapshots: Optional[Sequence[object]] = None,
    min_attempts: int = 5,
    minimum: int = 5,
    trials: int = 2_000,
    seed: int = 0,
) -> Dict[str, object]:
    """Does competence rise faster where it is trying than where it is not?

    ``snapshots`` are a run's competence counts over time, each with the goal held at
    that moment (:func:`competence_snapshot`). Within each stretch under one goal, the
    goal domain's accuracy during each period minus the others' is a series; ``gap``
    is its slope per period — how much faster the goal domain is rising. The control
    is the same slope with each stretch's periods shuffled in time: what the same
    accuracies score when their order means nothing. The p-value is one-sided.

    Accuracy *during* each period, not running accuracy, keeps the periods
    independent, and measuring the trend *after* the goal was chosen keeps the
    choice itself — weakest by bad luck as much as by skill — out of the number.

    **The confounds this cannot remove on its own.** The weakest domain has the most
    room to rise whether or not it is wanted, and a stretch ends when the goal stops
    being the weakest, which favours a lucky last period. The control that separates
    wanting from both is a run with the goal drive ablated — the weakest domain still
    recorded as ``goal`` but not pursued — passed as ``control_snapshots``. Without it
    the verdict stands against the time-shuffled null only and ``caveat`` says so.

    The Mind does not record these snapshots yet: competence is kept as running
    totals and the goal is not logged over time. With no snapshots this returns
    ``not enough data`` and says what is missing rather than reconstruct anything.
    """
    snapshots = list(snapshots or [])
    epochs = _goal_epochs(snapshots, min_attempts)
    n = sum(len(epoch) for epoch in epochs)
    result: Dict[str, object] = {"n": n, "stretches": len(epochs), "snapshots": len(snapshots)}
    if n < minimum:
        result.update(
            verdict=INSUFFICIENT,
            missing=(
                "no competence snapshots were recorded" if not snapshots else
                f"{n} periods in stretches of 3+ under one goal, with the goal and "
                f"another domain each scored {min_attempts}+ times; need {minimum}"
            ),
        )
        return result

    def contrasts(stretches):
        return [[goal - other for goal, other in epoch] for epoch in stretches]

    def shuffled(stretches, generator):
        out = []
        for values in stretches:
            values = list(values)
            generator.shuffle(values)
            out.append(values)
        return out

    series = contrasts(epochs)
    gap = _pooled_slope(series)
    generator = random.Random(seed)
    null = [_pooled_slope(shuffled(series, generator)) for _ in range(trials)]
    p_value = (sum(1 for s in null if s >= gap - 1e-12) + 1) / (trials + 1)
    p_negative = (sum(1 for s in null if s <= gap + 1e-12) + 1) / (trials + 1)
    verdict = (ABOVE if gap > 0 and p_value < 0.05
               else BELOW if gap < 0 and p_negative < 0.05 else AT)
    result.update(
        goal_gain=_pooled_slope([[g for g, _ in epoch] for epoch in epochs]),
        other_gain=_pooled_slope([[o for _, o in epoch] for epoch in epochs]),
        gap=gap, control=_mean(abs(s) for s in null), p_value=p_value,
        caveat=("the goal is its weakest domain, with the most room to rise, and a "
                "stretch ends when it stops being weakest; only a run with the goal "
                "drive ablated (control_snapshots) separates wanting from that"),
    )

    if control_snapshots is not None:
        control_series = contrasts(_goal_epochs(list(control_snapshots), min_attempts))
        if sum(len(values) for values in control_series) < minimum:
            result["control_run"] = INSUFFICIENT
        else:
            control_gap = _pooled_slope(control_series)
            observed = gap - control_gap
            exceed = sum(
                1 for _ in range(trials)
                if _pooled_slope(shuffled(series, generator))
                - _pooled_slope(shuffled(control_series, generator)) >= observed - 1e-12
            )
            p_control = (exceed + 1) / (trials + 1)
            result.update(control_run_gap=control_gap, p_vs_control_run=p_control,
                          caveat="")
            if verdict == ABOVE and (observed <= 0 or p_control >= 0.05):
                verdict = AT          # no faster than when it was not trying
    result["verdict"] = verdict
    return result


# ----------------------------------------------------------------- who decides
@dataclass
class TurnAudit:
    """One turn: what the policy chose, and every language-model call made in it.

    ``calls`` holds the calls that could bring knowledge into the turn — consulting a
    model, proposing a tool call, or any call the Mind did not log — each as the action
    being carried out when it ran (``""`` when none was). ``expression`` holds the calls
    that only worded what the self supplied (a reply or a question), the same way.
    """

    actions: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    expression: List[str] = field(default_factory=list)
    label: str = ""


def who_decides(
    turns: Sequence[object], calls_per_decision: int = 1
) -> Dict[str, object]:
    """Fraction of turns in which knowledge entered without the policy choosing it.

    A knowledge call is licensed when it runs while a ``consult`` or ``use_tool`` the
    policy chose in that turn is being carried out, one call per such decision. Every
    other knowledge call — an instrument invoked by code rather than chosen, or a call
    the Mind never logged — is unlicensed. The required value is exactly 0; this is a
    check, not a statistic, and a single unlicensed call fails it.

    Expression calls — the voice wording a reply or a question from the content the
    self supplied — are reported as ``expression_calls`` and are not violations: the
    claim being checked is that knowledge enters only by the self's choice, not that
    the self has no voice. ``by_context`` says where unlicensed calls happened.
    """
    records = list(turns)
    total = licensed = 0
    flagged_turns = 0
    by_context: Counter = Counter()
    for turn in records:
        budget = Counter(
            a for a in (_get(turn, "actions") or []) if a in GATING_ACTIONS
        )
        for action in budget:
            budget[action] *= calls_per_decision * CALLS_PER_ACTION.get(action, 1)
        flagged = False
        for context in _get(turn, "calls") or []:
            total += 1
            if context in GATING_ACTIONS and budget[context] > 0:
                budget[context] -= 1
                licensed += 1
                continue
            flagged = True
            by_context[
                "wording the reply" if context == "" else
                "wording a question (ask)" if context == "ask" else
                f"during {context}, not chosen"
                if context in GATING_ACTIONS else f"during {context}"
            ] += 1
        flagged_turns += flagged

    n = len(records)
    expressed = sum(len(_get(turn, "expression") or []) for turn in records)
    result: Dict[str, object] = {
        "turns": n, "calls": total, "licensed_calls": licensed,
        "expression_calls": expressed,
        "unlicensed_calls": total - licensed, "by_context": dict(by_context),
        "required": 0.0,
        "unlicensed_turn_fraction": flagged_turns / n if n else 0.0,
    }
    result["verdict"] = (
        INSUFFICIENT if n == 0 else VIOLATED if flagged_turns else HOLDS
    )
    if n == 0:
        result["missing"] = "no audited turns"
    return result


class InstrumentAudit:
    """Counts every language-model call a :class:`Mind` makes, and why it was made.

    Attaches to instances only, so ``mind.py`` is untouched and an un-audited mind
    pays nothing. It wraps each distinct model's ``generate_text``, ``complete`` and
    ``submit`` — the three ways a borrowed model is asked anything (token ids, text, and a
    question whose answer comes later: the advisor, ``brain/agency/advisor.py``, counted when
    it is asked, on the thread that chose to ask), so a call by any route is counted — the
    mind's ``_act``, to know which chosen action is running when a call happens, its
    ``turn``, to cut the record into turns whose chosen actions are read back from the
    decision log, and its ``write_change`` where it has one, so a self-change is a record
    of its own. ``detach`` restores everything.

        with InstrumentAudit(mind) as audit:
            mind.turn("hello")
        who_decides(audit.turns)
    """

    def __init__(self, mind):
        self.mind = mind
        self._logged = len(getattr(mind.instruments, "log", []))
        self.turns: List[TurnAudit] = []
        self._current: Optional[TurnAudit] = None
        self._acting: List[str] = []
        self._restore: List[Tuple[object, str, bool, object]] = []
        self.attach()

    def __enter__(self) -> "InstrumentAudit":
        return self

    def __exit__(self, *exc) -> None:
        self.detach()

    def _wrap(self, owner: object, name: str, make: Callable) -> None:
        original = getattr(owner, name)
        own = name in vars(owner)
        self._restore.append((owner, name, own, vars(owner).get(name)))
        setattr(owner, name, make(original))

    def attach(self) -> None:
        """Wrap the mind's borrowed models (``generate_text``, ``complete`` and ``submit``), its
        ``_act``, ``turn`` and, where it has one, ``write_change``. Attaching twice does
        nothing."""
        if self._restore:
            return
        instruments = self.mind.instruments
        models: List[object] = []
        for model in [instruments.voice, *instruments.consultants.values()]:
            if model is not None and all(model is not seen for seen in models):
                models.append(model)
        for model in models:
            # Every way a borrowed model is run: token ids (``generate_text``), text
            # (``complete``, how an aux brain on a phone answers) and a question it answers
            # later (``submit``, the advisor). Counting only the first let every call to a
            # text-native model pass the audit unseen.
            for method in ("generate_text", "complete", "submit"):
                if callable(getattr(model, method, None)):
                    self._wrap(model, method, self._counted)
        self._wrap(self.mind, "_act", self._acting_as)
        self._wrap(self.mind, "turn", self._in_turn)
        if hasattr(self.mind, "write_change"):
            # Changing its own code is its own act: the calls it makes are licensed by
            # the decision to change, and by nothing else.
            self._wrap(self.mind, "write_change", self._changing)

    def detach(self) -> None:
        """Undo every wrap, newest first, so each attribute is as it was before ``attach``."""
        for owner, name, own, value in reversed(self._restore):
            if own:
                setattr(owner, name, value)
            else:
                delattr(owner, name)
        self._restore.clear()

    def _counted(self, original: Callable) -> Callable:
        """A wrapper for a borrowed model's method that records each call: the chosen action
        running at the time, and whether the Mind's own instrument log says it was for
        expression (a reply or a question) or something else. A call outside any turn gets a
        record of its own."""
        def counted(*args, **kwargs):
            # The context is what the audit itself saw running, not what any log says.
            context = self._acting[-1] if self._acting else ""
            # The purpose comes from the Mind's own instrument log: the entry it wrote
            # just before this call. A call with no new entry is one the Mind did not
            # account for, and is treated as knowledge — so a route around the log can
            # only ever fail the check, never pass it.
            log = getattr(self.mind.instruments, "log", [])
            purpose = "unlogged"
            if len(log) > self._logged:
                purpose = str(log[-1].get("purpose", "unlogged"))
                self._logged = len(log)
            expressive = purpose in {"reply", "question"}
            if self._current is not None:
                (self._current.expression if expressive else self._current.calls).append(context)
            else:
                # Not inside a turn, so no decision of the policy's can license it.
                self.turns.append(TurnAudit(
                    calls=[] if expressive else [context],
                    expression=[context] if expressive else [],
                    label="outside a turn",
                ))
            return original(*args, **kwargs)
        return counted

    def _acting_as(self, original: Callable) -> Callable:
        def acting(action, *args, **kwargs):
            self._acting.append(action)
            try:
                return original(action, *args, **kwargs)
            finally:
                self._acting.pop()
        return acting

    def _changing(self, original: Callable) -> Callable:
        def change(*args, **kwargs):
            record = TurnAudit(actions=["change"], label="self-change")
            self._current = record
            try:
                return original(*args, **kwargs)
            finally:
                self._current = None
                self.turns.append(record)
        return change

    def _in_turn(self, original: Callable) -> Callable:
        def turn(*args, **kwargs):
            start = len(self.mind.decisions)
            record = TurnAudit()
            self._current = record
            try:
                return original(*args, **kwargs)
            finally:
                record.actions = [d.action for d in self.mind.decisions[start:]]
                self._current = None
                self.turns.append(record)
        return turn

    def records(self) -> List[Dict[str, object]]:
        """The audit as plain dicts, for a JSON-lines log."""
        return [asdict(turn) for turn in self.turns]


# ------------------------------------------------------------------------- logs
def load_records(path: Union[str, Path]) -> List[Dict[str, object]]:
    """A log written as a JSON list or as JSON lines, read back as dicts.

    Used for the decision log, the competence snapshots and the instrument audit.
    A line that does not parse is skipped rather than guessed at. A log the Mind keeps
    beside its checkpoint holds the current day, its earlier days kept beside it
    (``brain/agency/logs.py``): they are read too, oldest first, so the rows are the
    ones the single file used to hold.
    """
    from ..agency import logs

    if not logs.segments(path):
        raise FileNotFoundError(f"no log at {path}")
    return logs.read_rows(path)


def wanting_lines(results: Dict[str, object]) -> List[str]:
    """The four measures above, formatted like the rest of :func:`report`."""
    lines: List[str] = []

    def verdict_of(entry: Dict[str, object]) -> str:
        verdict = str(entry.get("verdict", INSUFFICIENT))
        return verdict.upper() if verdict in (AT, BELOW, VIOLATED) else verdict

    affect = results.get("affect_meaning")
    if affect:
        label = "Affect meaning"
        for axis in ("valence", "arousal"):
            entry = affect.get(axis) or {}
            head = f"{label:15s} {axis} ~ {entry.get('measured_against', ''):28s}"
            if entry.get("verdict") == INSUFFICIENT:
                lines.append(f"{head} not enough data ({entry.get('missing', '')})")
            else:
                lines.append(
                    f"{head} ρ={entry['correlation']:+.3f} shuffled={entry['shuffled']:.3f} "
                    f"(p={entry['p_value']:.3f}, n={entry['n']}) — {verdict_of(entry)}"
                )
            label = ""

    use = results.get("instrument_use")
    if use:
        instrument = use.get("instrument", "consult")
        when, helps = use["when"], use["helps"]
        if when["verdict"] == INSUFFICIENT:
            lines.append(f"Instruments     when unsure: not enough data ({when.get('missing', '')})")
        else:
            lines.append(
                f"Instruments     {instrument} chosen {when['rate_when_unsure']:.0%} of the time "
                f"when unsure vs {when['rate_when_sure']:.0%} when sure: rise "
                f"{when['rise']:+.0%} (shuffled {when['control']:+.0%}, p={when['p_value']:.3f}, "
                f"n={when['n']}) — {verdict_of(when)}"
            )
            if "policy_correlation" in when:
                lines.append(
                    f"                policy P({instrument}) vs confidence ρ={when['policy_correlation']:+.3f}"
                )
        if helps["verdict"] == INSUFFICIENT:
            lines.append(f"                does it help: not enough data ({helps.get('missing', '')})")
        else:
            lines.append(
                f"                confidence change after {instrument} {helps['gain']:+.4f} vs "
                f"{helps['control_action']} {helps['control']:+.4f} "
                f"(p={helps['p_value']:.3f}) — {verdict_of(helps)}"
            )

    wanting = results.get("wanting")
    if wanting:
        if wanting["verdict"] == INSUFFICIENT:
            lines.append(f"Wanting         not enough data ({wanting.get('missing', '')})")
        else:
            lines.append(
                f"Wanting         goal domain {wanting['goal_gain']:+.3f}/period vs "
                f"{wanting['other_gain']:+.3f} elsewhere: gap {wanting['gap']:+.3f} "
                f"(time-shuffled {wanting['control']:.3f}, p={wanting['p_value']:.3f}, "
                f"{wanting['n']} periods) — {verdict_of(wanting)}"
            )
            if "control_run_gap" in wanting:
                lines.append(
                    f"                goal drive ablated: gap {wanting['control_run_gap']:+.3f} "
                    f"(p={wanting['p_vs_control_run']:.3f} that wanting adds to it)"
                )
            elif wanting.get("control_run") == INSUFFICIENT:
                lines.append("                goal drive ablated: not enough data in that run")
            if wanting.get("caveat"):
                lines.append(f"                caveat: {wanting['caveat']}")

    decides = results.get("who_decides")
    if decides:
        if decides["verdict"] == INSUFFICIENT:
            lines.append(f"Who decides     not enough data ({decides.get('missing', '')})")
        else:
            lines.append(
                f"Who decides     knowledge entered unchosen in {decides['unlicensed_turn_fraction']:.1%} "
                f"of {decides['turns']} turns (required 0) · {decides['licensed_calls']}/"
                f"{decides['calls']} knowledge calls chosen, {decides.get('expression_calls', 0)} "
                f"wordings of its own content — {verdict_of(decides)}"
            )
            for context, count in sorted(decides["by_context"].items()):
                lines.append(f"                {count:4d} unchosen: {context}")
    return lines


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

    lines.extend(wanting_lines(results))
    return "\n".join(lines)
