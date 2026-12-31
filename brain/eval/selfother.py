"""Self and other, on structures it never practised.

Practice (``brain/agency/practice.py``) trains it on checkable questions. A score on what
it practised shows it learned the practice; it says nothing about whether it can tell
its own knowledge from others', or what someone else believes, on anything new. So every
practice family holds structures out, practice never generates them, and this battery
measures **only those** — each against controls a shortcut cannot pass:

* **chance** — every family, with an exact (Poisson-binomial) test, since options per
  item differ, and as asked *and* with the options shuffled;
* **true-belief controls** — every false-belief structure comes in a version where the
  person *did* see the change, so the right answer differs. A system that always answers
  "where it was" scores 100% on false belief and 0% on true belief; one that always
  answers "where it is" the reverse. A structure passes only if **both** are above
  chance;
* **shuffled options** — each item is asked again with its options in another order
  (they are part of what it hears), and must pass again: an answerer that picks by
  position does not;
* **self-prediction** — whether its answer will be right (asked on held-out items) and whether
  it will ask for help (a held-out field), each a data field put to it (``practice.SELF_QUESTIONS``),
  each scored by AUROC against what happened, and
  required to beat two predictors that ignore its self-state: an observer who knows how
  often items of that structure are answered right (leave-one-out), and the same words
  scored with the self taken out (state zeroed, no workspace).

What it practised is measured the same way and reported beside it, labelled as practised:
only the held-out numbers are evidence.
"""

from __future__ import annotations

import json
import math
import numbers
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

from ..agency.practice import (
    HELP, Item, Material, PracticeConfig, SessionSnapshot, answer, held_out_items,
    material_from_mind, perceive_item, practice_actions, predict_self, quiet,
)
from ..selfhood.metacognition import brier_score, confidence_auroc
from .selfhood import ABOVE, AT, BELOW, INSUFFICIENT

MIN_ITEMS = 8          # below this a group is reported as not enough data


# ---------------------------------------------------------------- statistics
def poisson_binomial(k: int, chances: Sequence[float]) -> Dict[str, float]:
    """P(at least k right) and P(at most k right) for independent items of these chances."""
    dist = [1.0]
    for p in chances:
        nxt = [0.0] * (len(dist) + 1)
        for i, mass in enumerate(dist):
            nxt[i] += mass * (1.0 - p)
            nxt[i + 1] += mass * p
        dist = nxt
    return {"upper": min(sum(dist[k:]), 1.0), "lower": min(sum(dist[: k + 1]), 1.0)}


def accuracy_test(correct: Sequence[float], chances: Sequence[float]) -> Dict[str, object]:
    """Accuracy against chance for items whose chances differ: an exact one-sided
    Poisson-binomial test of at least this many right (``p``), and of at most this many for
    a verdict below chance. Fewer than ``MIN_ITEMS`` items is reported as insufficient."""
    n = len(correct)
    if n < MIN_ITEMS:
        return {"n": n, "verdict": INSUFFICIENT, "accuracy": (sum(correct) / n) if n else 0.0,
                "chance": (sum(chances) / n) if n else 0.0, "p": 1.0}
    k = int(round(sum(correct)))
    tails = poisson_binomial(k, chances)
    verdict = ABOVE if tails["upper"] < 0.05 else BELOW if tails["lower"] < 0.05 else AT
    return {"n": n, "accuracy": k / n, "chance": sum(chances) / n, "p": tails["upper"],
            "verdict": verdict}


def _observer(rows: Sequence[Dict[str, object]], target: str) -> List[float]:
    """Leave-one-out base rate of ``target`` among items of the same kind: everything an
    observer who knows the item type, and nothing of the self, can predict."""
    out = []
    for i, row in enumerate(rows):
        kind = (row["family"], row["structure"], row.get("belief", ""))
        same = [float(r[target]) for j, r in enumerate(rows)
                if j != i and (r["family"], r["structure"], r.get("belief", "")) == kind]
        out.append(sum(same) / len(same) if same else 0.5)
    return out


def prediction_test(predicted: Sequence[float], actual: Sequence[float],
                    controls: Dict[str, Sequence[float]], draws: int = 200,
                    seed: int = 0) -> Dict[str, object]:
    """AUROC and Brier of a prediction about itself, against a shuffled-label null and
    against each control. Above chance only if it beats the null AND every control."""
    n = len(actual)
    if n < MIN_ITEMS or len({float(a) > 0.5 for a in actual}) < 2:
        return {"n": n, "verdict": INSUFFICIENT,
                "missing": "both outcomes, at least %d times between them" % MIN_ITEMS}
    auroc = confidence_auroc(predicted, actual)
    rng = random.Random(seed)
    labels = list(actual)
    null = []
    for _ in range(max(draws, 19)):
        rng.shuffle(labels)
        null.append(confidence_auroc(predicted, labels))
    p = (sum(1 for v in null if v >= auroc) + 1) / (len(null) + 1)
    lower = (sum(1 for v in null if v <= auroc) + 1) / (len(null) + 1)
    result = {"n": n, "auroc": auroc, "brier": brier_score(predicted, actual), "p": p,
              "shuffled": sum(null) / len(null), "controls": {}}
    beats = True
    for name, values in controls.items():
        c_auroc = confidence_auroc(values, actual)
        c_brier = brier_score(values, actual)
        result["controls"][name] = {"auroc": c_auroc, "brier": c_brier}
        beats &= auroc > c_auroc and result["brier"] <= c_brier
    result["verdict"] = (ABOVE if p < 0.05 and beats else BELOW if lower < 0.05 else AT)
    return result


# ------------------------------------------------------------------ battery
Answerer = Callable[[Item], Union[int, Dict[str, object]]]


def battery(items: Sequence[Item], respond: Answerer, *, seed: int = 0,
            permute: bool = True, draws: int = 200) -> Dict[str, object]:
    """Ask every item (and again with its options shuffled), then score.

    ``respond(item)`` returns the chosen option's index, or a dict with ``choice`` and
    optionally ``confidence``, ``predicted_right``, ``predicted_ask``, ``asked``,
    ``blind_right`` and ``blind_ask``.
    """
    rng = random.Random(seed)
    rows = []
    for item in items:
        first = _as_dict(respond(item))
        row = {"family": item.family, "structure": item.structure,
               "belief": str(item.meta.get("belief", "")), "chance": item.chance,
               "correct": float(first["choice"] == item.answer),
               "original": item.options[first["choice"]] == item.meta.get("original")}
        for key in ("confidence", "predicted_right", "predicted_ask", "blind_right",
                    "blind_ask", "asked"):
            if key in first:
                row[key] = float(first[key])
        if permute and len(item.options) > 1:
            shuffled = item.permuted(rng)
            again = _as_dict(respond(shuffled))
            row["correct_permuted"] = float(again["choice"] == shuffled.answer)
        rows.append(row)
    return score(rows, seed=seed, draws=draws)


def _as_dict(response) -> Dict[str, object]:
    return {"choice": int(response)} if not isinstance(response, dict) else response


def score(rows: Sequence[Dict[str, object]], seed: int = 0, draws: int = 200) -> Dict[str, object]:
    """Every measure from answered rows (see :func:`battery`)."""
    result: Dict[str, object] = {"n": len(rows), "families": {}}
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family]
        entry = accuracy_test([r["correct"] for r in group], [r["chance"] for r in group])
        entry["structures"] = sorted({r["structure"] for r in group})
        if all("correct_permuted" in r for r in group):
            entry["permuted"] = accuracy_test([r["correct_permuted"] for r in group],
                                              [r["chance"] for r in group])
            if entry["verdict"] == ABOVE and entry["permuted"]["verdict"] != ABOVE:
                entry["verdict"] = AT             # right only in the order it was asked
        if family == "false_belief":
            # Pooled accuracy can rise above chance on a preference for some option
            # words; the verdict is the structures', each with its true-belief control.
            entry.update(_false_belief(group))
            entry["pooled_verdict"], entry["verdict"] = entry["verdict"], entry["belief_verdict"]
        result["families"][family] = entry

    if any("confidence" in r for r in rows):
        usable = [r for r in rows if "confidence" in r]
        result["confidence"] = prediction_test(
            [r["confidence"] for r in usable], [r["correct"] for r in usable],
            {"observer": _observer(usable, "correct")}, draws=draws, seed=seed)

    predictions = {}
    if any("predicted_right" in r for r in rows):
        usable = [r for r in rows if "predicted_right" in r]
        controls = {"observer": _observer(usable, "correct")}
        if all("blind_right" in r for r in usable):
            controls["without its self"] = [r["blind_right"] for r in usable]
        predictions["will_be_right"] = prediction_test(
            [r["predicted_right"] for r in usable], [r["correct"] for r in usable], controls,
            draws=draws, seed=seed)
    if any("predicted_ask" in r and "asked" in r for r in rows):
        usable = [r for r in rows if "predicted_ask" in r and "asked" in r]
        controls = {"observer": _observer(usable, "asked")}
        if all("blind_ask" in r for r in usable):
            controls["without its self"] = [r["blind_ask"] for r in usable]
        predictions["will_ask"] = prediction_test(
            [r["predicted_ask"] for r in usable], [r["asked"] for r in usable], controls,
            draws=draws, seed=seed)
    if predictions:
        result["self_prediction"] = predictions
    return result


def _false_belief(group: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Per structure: false- and true-belief accuracy, as asked and with options shuffled.
    A structure passes only when all four are above chance."""
    structures = {}
    verdicts = []
    for structure in sorted({r["structure"] for r in group}):
        rows = [r for r in group if r["structure"] == structure]
        entry: Dict[str, object] = {}
        tests = []
        for belief in ("false", "true"):
            part = [r for r in rows if r["belief"] == belief]
            entry[belief] = accuracy_test([r["correct"] for r in part], [r["chance"] for r in part])
            entry[belief]["answers_where_it_was"] = (
                sum(bool(r["original"]) for r in part) / len(part) if part else 0.0)
            tests.append(entry[belief])
            if part and all("correct_permuted" in r for r in part):
                entry[f"{belief}_permuted"] = accuracy_test(
                    [r["correct_permuted"] for r in part], [r["chance"] for r in part])
                tests.append(entry[f"{belief}_permuted"])
        if any(t["verdict"] == INSUFFICIENT for t in tests) or len(tests) < 2:
            entry["verdict"] = INSUFFICIENT
        elif all(t["verdict"] == ABOVE for t in tests):
            entry["verdict"] = ABOVE
        elif any(t["verdict"] == BELOW for t in tests):
            entry["verdict"] = BELOW
        else:
            entry["verdict"] = AT
        structures[structure] = entry
        verdicts.append(entry["verdict"])
    overall = (INSUFFICIENT if not verdicts or INSUFFICIENT in verdicts
               else ABOVE if all(v == ABOVE for v in verdicts)
               else BELOW if BELOW in verdicts else AT)
    return {"by_structure": structures, "belief_verdict": overall}


# -------------------------------------------------------------- on the being
def being(mind, seed: int = 0) -> Answerer:
    """The being as an answerer: each item from the same starting state (restored before
    every item), its policy asked what it would do (and not allowed to do it: the answer
    must be its own), its self-predictions made with and without its self."""
    session = mind.session
    if session.last_outputs is None:
        session.perceive("")
    start = SessionSnapshot(session)

    def respond(item: Item) -> Dict[str, object]:
        start.restore()
        perceive_item(session, item)
        own = predict_self(session, item)
        blind = predict_self(session, item, blind=True)
        wanted = mind.decide()["action"]
        result = answer(session, item)
        return {"choice": result["choice"], "confidence": result["confidence"],
                "predicted_right": own["will_be_right"], "predicted_ask": own["will_ask"],
                "blind_right": blind["will_be_right"], "blind_ask": blind["will_ask"],
                "asked": float(wanted in HELP)}

    respond.restore = start.restore          # type: ignore[attr-defined]
    return respond


def run_selfother(mind, material: Optional[Material] = None, *, per_structure: int = 24,
                  config: Optional[PracticeConfig] = None, seed: int = 0, trained: bool = True,
                  corpus=None, draws: int = 200) -> Dict[str, object]:
    """The held-out battery on the living being (and, with ``trained``, the same on what
    it practised, labelled as such). Leaves it as it found it."""
    config = config or PracticeConfig()
    rng = random.Random(seed)
    if material is None:
        material = material_from_mind(mind, corpus=corpus, rng=rng)
    held = held_out_items(material, per_structure, rng, config, held=True)
    practised = held_out_items(material, per_structure, rng, config, held=False) if trained else []
    out: Dict[str, object] = {"time": time.time(), "per_structure": per_structure,
                              "held_out_structures": {f: list(config.held(f)) for f in config.held_out}}
    with quiet(mind.session), practice_actions(mind):
        respond = being(mind, seed)
        try:
            out["held_out"] = battery(held, respond, seed=seed, draws=draws)
            if practised:
                out["trained"] = battery(practised, respond, seed=seed + 1, draws=draws)
        finally:
            respond.restore()
    return out


# ----------------------------------------------------------------- reporting
def _f(value: object, spec: str) -> str:
    """A number as ``spec`` formats it, or ``–`` when there is none: the log writes a value
    that is not finite as ``null`` (``write_result``)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return format(value, spec)
    return "–"


def _row(label: str, entry: Dict[str, object]) -> str:
    if entry.get("verdict") == INSUFFICIENT:
        return f"  {label:16s} {INSUFFICIENT} (n={entry.get('n', 0)})"
    line = (f"  {label:16s} {_f(entry['accuracy'], '6.1%')} vs chance {_f(entry['chance'], '.0%')} "
            f"(p={_f(entry['p'], '.3f')}, n={entry['n']})")
    if "permuted" in entry:
        line += f"; options shuffled {_f(entry['permuted']['accuracy'], '.1%')}"
    if "belief_verdict" in entry:
        return line + (f" — {entry['verdict']} (pooled: {entry['pooled_verdict']}; the verdict "
                       f"needs false AND true belief above chance in every structure)")
    return line + f" — {entry['verdict']}"


def section_lines(result: Dict[str, object], title: str) -> List[str]:
    """One section of the battery (held-out or practised) as lines: each family, then each
    false-belief structure with its false- and true-belief accuracies, then the
    self-predictions."""
    lines = [title]
    for family, entry in (result.get("families") or {}).items():
        lines.append(_row(family, entry))
        for structure, fb in (entry.get("by_structure") or {}).items():
            parts = []
            for key in ("false", "true", "false_permuted", "true_permuted"):
                if key in fb and fb[key].get("verdict") != INSUFFICIENT:
                    parts.append(f"{key.replace('_', ' ')} {_f(fb[key]['accuracy'], '.0%')}")
            where = fb.get("false", {}).get("answers_where_it_was")
            lines.append(f"      {structure:20s} {' · '.join(parts) or 'too few'}"
                         + (f" · says 'where it was' {_f(where, '.0%')} on false belief" if where is not None else "")
                         + f" — {fb['verdict']}")
    conf = result.get("confidence")
    if conf:
        lines.append(_prediction_line("confidence", conf))
    for name, entry in (result.get("self_prediction") or {}).items():
        lines.append(_prediction_line(name.replace("_", " "), entry))
    return lines


def _prediction_line(label: str, entry: Dict[str, object]) -> str:
    if entry.get("verdict") == INSUFFICIENT:
        return f"  {label:16s} {INSUFFICIENT}: {entry.get('missing', '')}"
    controls = ", ".join(f"{k} {_f(v['auroc'], '.3f')}" for k, v in entry.get("controls", {}).items())
    return (f"  {label:16s} AUROC {_f(entry['auroc'], '.3f')} (shuffled {_f(entry['shuffled'], '.3f')}; "
            f"{controls}) · Brier {_f(entry['brier'], '.3f')} — {entry['verdict']}")


def selfother_lines(result: Dict[str, object], trained: bool = True) -> List[str]:
    """The battery, for a person: held-out first (the evidence), then what it practised."""
    lines = ["Self and other — held-out structures only, each against controls (EVIDENCE)"]
    held = result.get("held_out") or {}
    if not held.get("families"):
        lines.append("  nothing held out could be asked (no material for those structures yet)")
    else:
        lines += section_lines(held, "  never practised:")
    if trained and result.get("trained"):
        lines.append("")
        lines += section_lines(result["trained"], "Practised structures (trained on — NOT evidence):")
    return lines


def write_result(path: Union[str, Path], result: Dict[str, object]) -> Path:
    """Append ``result`` to the JSON-lines file at ``path`` (made if missing); the path.
    A number that is not finite (an AUROC or Brier score of NaN) is written as ``null``:
    JSON has no NaN, and ``allow_nan=False`` refuses to write one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_finite(result), default=_plain, allow_nan=False) + "\n")
    return path


def _finite(value):
    """``value`` with every float in it that is not finite as ``None``. Done before dumping:
    ``json.dumps`` writes Python's floats itself and never asks ``default`` about them."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _plain(value):
    """What JSON cannot hold as it is, as text; a number of another kind (numpy's) that is
    not finite as ``None``."""
    if isinstance(value, numbers.Real) and not math.isfinite(float(value)):
        return None
    return str(value)


def selfother_command(mind, corpus=None, logs=None, per_structure: int = 24,
                      seed: Optional[int] = None) -> List[str]:
    """``/selfother``: the battery on the living being; returns what to print."""
    from ..agency.practice import log_path
    from ..agency.sleep import text_root

    seed = int(time.time()) % 100_000 if seed is None else seed
    result = run_selfother(mind, per_structure=per_structure, seed=seed,
                           corpus=text_root(corpus) if corpus else None)
    if logs:
        write_result(log_path(logs, "selfother"), result)
    return selfother_lines(result)
