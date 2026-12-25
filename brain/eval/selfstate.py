"""Does its self-state drive its choices? The ablation, run on the brain.

The self-system feeds the workspace tokens of how it is (``SelfSystem.tokens``: its
interoceptive state — energy, rest, affect, confidence, control ...), and the workspace is
what its policy chooses from. That the tokens are *there* says nothing about whether they
change what it does. ``brain/selfhood/system.py`` keeps the control for asking:
``neutral_tokens``, the tokens of a default self-state. This runs the ablation.

**The moments.** It lives a fixed set of moments (``MOMENTS``, short things said to it)
through its own session, exactly as a conversation perceives them, and keeps each
moment's inputs to the brain as they were — its memory, its narrative, its own state a
moment ago. Its self-state then changes from moment to moment as it lives them. The
session is left as it was found (``SessionSnapshot``; nothing goes into its episodic
memory).

**Three arms, the same moments.** Each moment is computed again, identically, with:

* **real** — the self tokens of the self-state it had (the moment as it lived it);
* **neutral** — ``neutral_tokens``: a default self-state's tokens, everything else the same;
* **shuffled** — another moment's real self-state (a fixed derangement): a self-state it
  really has, just not this one. If neutral changes its choices but shuffled does not,
  its policy reacts to an unusual state, not to *which* state it is in.

**What is compared** is its policy: the distribution over what it can do next (the basal
ganglia's choice over ``ACTIONS`` — attend, ask, consult, use a tool, read, replay, report,
think — the Mind's policy, at temperature 1). Per moment:

* **tv** — the total variation between the real and the ablated policy: the share of its
  choices the ablation changes, when both draw with the same luck (the chance that the
  chosen action differs under the maximal coupling). Its mean over moments is the
  **effect size**;
* **flip** — how often the most likely action differs;
* **js** — the Jensen-Shannon divergence, in bits.

**Beyond chance.** A choice is a draw, so a change must show in the draws: ``DRAWS``
choices are drawn from each arm's policy at each moment (seeded), the statistic is the
mean total variation between the two arms' draw counts, and the null is the same
statistic with the arm labels permuted within each moment (``PERMUTATIONS`` times):
``p = (1 + #null >= observed) / (1 + PERMUTATIONS)``. A deterministic network's tiny
numerical sensitivity to its inputs is not an effect on its choices.

**The pre-specified threshold** (``docs/introspection.md``; preregistered in
``studies/self-state/plan.toml``): its self-state **drives its choices** when, against
the neutral control, ``p < ALPHA`` (0.05) **and** the effect size is at least
``MIN_EFFECT`` (0.05: five in a hundred of its choices change); with fewer than
``MIN_MOMENTS`` moments whose self-state reached the workspace it is "not enough data".
The shuffled arm is judged by the same rule; the milestone (``self_state_drives``) asks
both. It runs in ``selfcheck.py``, in the daily battery (``selfstate``,
``brain/research/batteries.py``), and the research record charts it.

What it does not cover: the self-state also sets the policy's temperature (through the
self-observation, ``Mind.decide``) and the senses' gain; those routes are left as they
were in every arm, so this measures the self tokens' route alone.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

MOMENTS = (
    "hello", "how are you", "are you tired", "do you want to play", "what is this",
    "look at me", "it is late", "time to sleep", "are you hungry", "the dog ran",
    "it was fast", "who are you", "tell me about yourself", "a red ball", "it rolled away",
    "the door opened", "someone came in", "it is raining", "take a coat", "count to three",
    "well done", "that was wrong", "try again", "good morning",
)
ALPHA = 0.05
MIN_EFFECT = 0.05
MIN_MOMENTS = 8
DRAWS = 32
PERMUTATIONS = 1000
ARMS = ("neutral", "shuffled")
ABOVE, AT, INSUFFICIENT = "above chance", "at chance", "not enough data"


# ------------------------------------------------------------------ the moments
def _kept(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: _kept(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_kept(v) for v in value)
    return value


@contextlib.contextmanager
def _recording(model, into: List[Dict[str, Any]]):
    """Every ``encode`` the session makes, its inputs kept (``into``)."""
    original = model.encode

    def encode(*args, **kwargs):
        if not args:
            into.append(_kept(kwargs))
        return original(*args, **kwargs)

    model.encode = encode
    try:
        yield
    finally:
        del model.encode


def live(session, texts: Sequence[str]) -> List[Dict[str, Any]]:
    """Live ``texts`` as moments through ``session`` (as it perceives), keeping each
    moment's inputs to the brain; the session is left as it was."""
    from ..agency.practice import SessionSnapshot, quiet

    moments: List[Dict[str, Any]] = []
    start = SessionSnapshot(session)
    try:
        with quiet(session), _recording(session.model, moments):
            for text in texts:
                session.perceive(text)
    finally:
        start.restore()
    return moments


# ------------------------------------------------------------------ the arms
@contextlib.contextmanager
def self_tokens(model, make: Callable):
    """``model``'s self tokens replaced by ``make(original, state)`` while inside."""
    system = model.self_system
    original = system.tokens
    system.tokens = lambda state: make(original, state)
    try:
        yield
    finally:
        del system.tokens


def policy(model, inputs: Dict[str, Any]) -> torch.Tensor:
    """The policy's distribution over ``ACTIONS`` for one moment's inputs."""
    with torch.no_grad():
        logits = model.encode(**inputs)["action_logits"].float()
    return logits.softmax(dim=-1)[0].cpu()


def arm_policies(model, moments: Sequence[Dict[str, Any]], arm: str, seed: int = 0) -> torch.Tensor:
    """``[moments, actions]``: each moment's policy in ``arm`` (real, neutral, shuffled)."""
    from ..selfhood.system import neutral_tokens

    if arm == "real":
        return torch.stack([policy(model, m) for m in moments])
    parameter = next(model.parameters())
    neutral = neutral_tokens(model.self_system, 1, parameter.device, parameter.dtype).detach()
    out = []
    order = derangement(len(moments), seed)
    for index, inputs in enumerate(moments):
        if arm == "neutral":
            def make(original, state):
                return neutral.to(state.device, state.dtype).expand(state.shape[0], *neutral.shape[1:])
        elif arm == "shuffled":
            donor = moments[order[index]].get("interoception")

            def make(original, state, donor=donor):
                if donor is None:
                    return original(state)
                return original(donor.to(state.device, state.dtype).expand(state.shape[0], -1))
        else:
            raise ValueError(f"no arm {arm!r}: real, neutral or shuffled")
        with self_tokens(model, make):
            out.append(policy(model, inputs))
    return torch.stack(out)


def derangement(n: int, seed: int = 0) -> List[int]:
    """A fixed permutation of ``range(n)`` with no element in its own place (n > 1)."""
    if n < 2:
        return list(range(n))
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(n)
        if not np.any(order == np.arange(n)):
            return [int(i) for i in order]


# ------------------------------------------------------------------ the statistics
def _js_bits(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = 0.5 * (p + q)

    def kl(a, b):
        a = a.clamp_min(1e-12)
        return (a * (a.log() - b.clamp_min(1e-12).log())).sum(-1)

    return (0.5 * kl(p, m) + 0.5 * kl(q, m)) / math.log(2.0)


def choice_test(real: torch.Tensor, ablated: torch.Tensor, draws: int = DRAWS,
                permutations: int = PERMUTATIONS, seed: int = 0) -> Dict[str, Any]:
    """Whether the ablated policy's choices differ from the real one's beyond chance."""
    real, ablated = real.double(), ablated.double()
    tv = 0.5 * (real - ablated).abs().sum(-1)
    flip = (real.argmax(-1) != ablated.argmax(-1)).double()
    js = _js_bits(real, ablated)
    moments, actions = real.shape
    generator = torch.Generator().manual_seed(int(seed))
    drawn_real = torch.multinomial(real.float(), draws, replacement=True, generator=generator).numpy()
    drawn_ablated = torch.multinomial(ablated.float(), draws, replacement=True, generator=generator).numpy()

    def statistic(a: np.ndarray, b: np.ndarray) -> float:
        rows = np.arange(a.shape[0])[:, None]
        counts_a = np.zeros((a.shape[0], actions))
        counts_b = np.zeros((b.shape[0], actions))
        np.add.at(counts_a, (rows.repeat(a.shape[1], 1), a), 1.0)
        np.add.at(counts_b, (rows.repeat(b.shape[1], 1), b), 1.0)
        return float((0.5 * np.abs(counts_a - counts_b).sum(1) / a.shape[1]).mean())

    observed = statistic(drawn_real, drawn_ablated)
    pooled = np.concatenate([drawn_real, drawn_ablated], axis=1)
    rng = np.random.default_rng(int(seed) + 1)
    null = np.empty(int(permutations))
    for index in range(int(permutations)):
        order = np.argsort(rng.random(pooled.shape), axis=1)
        shuffled = np.take_along_axis(pooled, order, axis=1)
        null[index] = statistic(shuffled[:, :draws], shuffled[:, draws:])
    p = float((1 + np.sum(null >= observed - 1e-12)) / (1 + int(permutations)))
    effect = float(tv.mean())
    verdict = ABOVE if p < ALPHA and effect >= MIN_EFFECT else AT
    return {"tv": round(effect, 6), "tv_by_moment": [round(float(v), 6) for v in tv],
            "flip": round(float(flip.mean()), 6), "js_bits": round(float(js.mean()), 8),
            "observed": round(observed, 6), "null_mean": round(float(null.mean()), 6),
            "null_95": round(float(np.quantile(null, 0.95)), 6), "p": round(p, 6),
            "chance": 0.0, "verdict": verdict, "passed": verdict == ABOVE,
            "draws": int(draws), "permutations": int(permutations), "n": int(moments)}


def efficacy(real: torch.Tensor, ablated: torch.Tensor) -> Dict[str, Any]:
    """``causal_efficacy`` as the selfhood evaluation scores a module: the probability of
    the action the real policy favours, with and without the self-state, paired by moment.
    Reported beside the choice test; a paired test on exact numbers finds any consistent
    shift, however small, so the verdict is the choice test's."""
    from .selfhood import causal_efficacy

    top = real.argmax(-1)
    rows = torch.arange(real.shape[0])
    return causal_efficacy([float(v) for v in real[rows, top]], [float(v) for v in ablated[rows, top]],
                           name="self tokens")


# ------------------------------------------------------------------ the measure
def measure(session, texts: Optional[Sequence[str]] = None, draws: int = DRAWS,
            permutations: int = PERMUTATIONS, seed: int = 0) -> Dict[str, Any]:
    """The ablation on ``session``'s brain: ``{"verdict", "neutral", "shuffled", ...}``."""
    model = session.model
    was_training = model.training
    model.eval()
    try:
        moments = [m for m in live(session, list(texts or MOMENTS)) if m.get("interoception") is not None]
        threshold = {"alpha": ALPHA, "min_effect": MIN_EFFECT, "min_moments": MIN_MOMENTS,
                     "statistic": "mean total variation between the real and the ablated policy"}
        if len(moments) < MIN_MOMENTS:
            return {"verdict": INSUFFICIENT, "moments": len(moments), "threshold": threshold,
                    "missing": f"{len(moments)} moment(s) carried a self-state to the workspace; "
                               f"{MIN_MOMENTS} are needed"}
        torch.manual_seed(int(seed))
        real = arm_policies(model, moments, "real", seed)
        out: Dict[str, Any] = {"moments": len(moments), "actions": _actions(), "threshold": threshold,
                               "real_entropy_bits": round(float(_entropy_bits(real).mean()), 6)}
        for offset, arm in enumerate(ARMS):
            ablated = arm_policies(model, moments, arm, seed)
            test = choice_test(real, ablated, draws=draws, permutations=permutations, seed=seed + 10 * offset)
            test["efficacy"] = efficacy(real, ablated)
            out[arm] = test
        out["verdict"] = out["neutral"]["verdict"]
        out["reads_content"] = out["shuffled"]["verdict"] == ABOVE
        out["effect"] = out["neutral"]["tv"]
        return out
    finally:
        model.train(was_training)


def measure_arm(session, arm: str, texts: Optional[Sequence[str]] = None, draws: int = DRAWS,
                permutations: int = PERMUTATIONS, seed: int = 0) -> Dict[str, Any]:
    """One arm against the real self-state, as a protocol's step runs it
    (``protocols/self-state.toml``, preregistered in ``studies/self-state/plan.toml``):
    ``real`` is the real policy against itself, drawn twice — the statistic's chance level;
    ``neutral`` and ``shuffled`` as in ``measure``. ``observed`` is the statistic the plan
    compares between arms, session by session."""
    if arm not in ("real",) + ARMS:
        raise ValueError(f"no arm {arm!r}: real, neutral or shuffled")
    model = session.model
    was_training = model.training
    model.eval()
    try:
        moments = [m for m in live(session, list(texts or MOMENTS)) if m.get("interoception") is not None]
        if len(moments) < MIN_MOMENTS:
            return {"arm": arm, "verdict": INSUFFICIENT, "moments": len(moments)}
        torch.manual_seed(int(seed))
        real = arm_policies(model, moments, "real", seed)
        other = real if arm == "real" else arm_policies(model, moments, arm, seed)
        offset = {"real": 20, "neutral": 0, "shuffled": 10}[arm]
        return {"arm": arm, "moments": len(moments),
                **choice_test(real, other, draws=draws, permutations=permutations, seed=seed + offset)}
    finally:
        model.train(was_training)


def _entropy_bits(p: torch.Tensor) -> torch.Tensor:
    return -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log2()).sum(-1)


def _actions() -> List[str]:
    from ..regions.basal_ganglia import ACTIONS

    return list(ACTIONS)


def summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """The verdicts and effect sizes, for a glance and for trajectories."""
    if result.get("verdict") == INSUFFICIENT:
        return {"verdict": INSUFFICIENT, "moments": result.get("moments", 0)}
    return {"verdict": result["verdict"], "effect": result["neutral"]["tv"], "p": result["neutral"]["p"],
            "shuffled_effect": result["shuffled"]["tv"], "shuffled_p": result["shuffled"]["p"],
            "reads_content": bool(result.get("reads_content")), "moments": result["moments"]}


def lines(result: Dict[str, Any]) -> List[str]:
    """What ``selfcheck.py`` prints."""
    if result.get("verdict") == INSUFFICIENT:
        return [f"Self-state      {INSUFFICIENT}: {result.get('missing', '')}"]
    n, s = result["neutral"], result["shuffled"]
    out = [f"Self-state      {result['verdict'].upper() if result['verdict'] != ABOVE else result['verdict']}"
           f" — with neutral self tokens {n['tv']:.1%} of its choices change "
           f"(p {n['p']:.3f}; the bar: p < {ALPHA} and at least {MIN_EFFECT:.0%})",
           f"                most likely action changes on {n['flip']:.0%} of {result['moments']} moments; "
           f"JS {n['js_bits']:.4f} bits",
           f"                another moment's own self-state instead: {s['tv']:.1%} change (p {s['p']:.3f}, "
           f"{s['verdict']})"]
    if result["verdict"] == ABOVE and not result.get("reads_content"):
        out.append("                it reacts to an unusual self-state, not to which state it is in")
    elif result["verdict"] != ABOVE:
        out.append("                its self tokens do not change what it chooses: the channel carries nothing "
                   "it acts on yet")
    return out
