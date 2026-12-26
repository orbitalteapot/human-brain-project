"""Does its self-state drive its choices? The ablation (``brain/eval/selfstate.py``), run on
tiny brains: an untrained one, and one whose policy is built to read its self tokens."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain import Brain  # noqa: E402
from brain.eval import selfstate  # noqa: E402
from brain.interface import InteractionSession  # noqa: E402
from test_embodiment import tiny  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _session(seed: int = 0):
    torch.manual_seed(seed)
    cfg = tiny("text")
    model = Brain(cfg).eval()
    return InteractionSession(model, cfg, torch.device("cpu"))


class ReadsItself(torch.nn.Module):
    """A policy built to read the self tokens: the basal ganglia's choice, plus a strong
    linear reading of the mean self token the workspace was given this moment."""

    def __init__(self, model, gain: float = 30.0, seed: int = 1):
        super().__init__()
        self.inner = model.basal_ganglia
        width, actions = model.cfg.model_dim, self.inner(torch.zeros(1, model.cfg.memory_dim))[0].shape[-1]
        self.read = torch.randn(width, actions, generator=torch.Generator().manual_seed(seed))
        self.gain = gain
        self.seen = None
        self.hook = model.prefrontal_cortex.register_forward_pre_hook(self._saw, with_kwargs=True)

    def _saw(self, module, args, kwargs):
        self.seen = kwargs.get("self_tokens")

    def forward(self, x):
        logits, value = self.inner(x)
        if self.seen is not None:
            logits = logits + self.gain * (self.seen.float().mean(1) @ self.read).to(logits.dtype)
        return logits, value

    def policy(self, memory, temperature: float = 1.0):
        logits, value = self(memory)
        probabilities = (logits / max(temperature, 1e-6)).softmax(dim=-1)
        return {"logits": logits, "value": value, "probabilities": probabilities,
                "choice": probabilities.argmax(dim=-1)}


def _reads_itself(seed: int = 0):
    session = _session(seed)
    session.model.basal_ganglia = ReadsItself(session.model)
    return session


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_untrained_brain_shows_no_effect_of_its_self_state_beyond_chance(seed):
    result = selfstate.measure(_session(seed), seed=0, permutations=300)
    assert result["moments"] == len(selfstate.MOMENTS)
    neutral = result["neutral"]
    assert result["verdict"] == selfstate.AT and not neutral["passed"]
    assert neutral["p"] > selfstate.ALPHA and neutral["tv"] < selfstate.MIN_EFFECT
    assert neutral["observed"] <= neutral["null_95"] + 0.05, "the draws differ as two draws of one policy do"
    assert result["shuffled"]["verdict"] == selfstate.AT and not result["reads_content"]


def test_a_policy_built_to_read_its_self_tokens_shows_the_effect():
    result = selfstate.measure(_reads_itself(), seed=0, permutations=300)
    neutral, shuffled = result["neutral"], result["shuffled"]
    assert result["verdict"] == selfstate.ABOVE and neutral["passed"]
    assert neutral["p"] < selfstate.ALPHA and neutral["tv"] >= selfstate.MIN_EFFECT
    assert neutral["observed"] > neutral["null_95"]
    assert shuffled["p"] < selfstate.ALPHA, "another moment's state changes its choices too"
    assert neutral["efficacy"]["module"] == "self tokens" and neutral["efficacy"]["changed"]
    lines = selfstate.lines(result)
    assert lines[0].startswith("Self-state      above chance")


def test_the_measure_is_deterministic_under_a_seed_and_leaves_the_session_as_it_was():
    session = _reads_itself()
    state = copy.deepcopy(session.state.__dict__)
    first = selfstate.measure(session, seed=3, permutations=200)
    second = selfstate.measure(session, seed=3, permutations=200)
    assert first == second
    after = session.state.__dict__
    assert set(after) == set(state) and after["steps"] == state["steps"]
    assert (after["memory"] is None) == (state["memory"] is None)


def test_another_seed_draws_other_choices_from_the_same_policies():
    session = _session()
    first = selfstate.measure(session, seed=3, permutations=200)
    other = selfstate.measure(session, seed=4, permutations=200)
    assert other["neutral"]["tv"] == first["neutral"]["tv"], "the policies are the same; only the draws move"
    assert other["neutral"]["observed"] != first["neutral"]["observed"]


def test_the_arms_change_only_the_self_tokens():
    session = _session()
    moments = selfstate.live(session, selfstate.MOMENTS[:4])
    assert len(moments) == 4 and all(m["interoception"] is not None for m in moments)
    real = selfstate.arm_policies(session.model, moments, "real")
    again = selfstate.arm_policies(session.model, moments, "real")
    assert torch.equal(real, again), "a moment computed again is the moment it lived"
    assert "tokens" not in session.model.self_system.__dict__, "the self tokens are its own again"
    order = selfstate.derangement(10, seed=5)
    assert sorted(order) == list(range(10)) and all(i != j for i, j in enumerate(order))
    with pytest.raises(ValueError):
        selfstate.arm_policies(session.model, moments, "upside-down")


def test_too_few_moments_is_not_enough_data():
    result = selfstate.measure(_session(), texts=["hello", "who are you"], permutations=50)
    assert result["verdict"] == selfstate.INSUFFICIENT and "moment" in result["missing"]


def test_selfcheck_loads_the_brain_and_says_whether_its_self_state_drives_its_choices(tmp_path, capsys):
    import importlib.util

    from brain.config import write_config_sidecar

    session = _session()
    checkpoint = tmp_path / "brain.pt"
    torch.save({"model": session.model.state_dict(), "steps": 5}, checkpoint)
    write_config_sidecar(session.cfg, checkpoint)
    spec = importlib.util.spec_from_file_location("selfcheck", ROOT / "selfcheck.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(["--checkpoint", str(checkpoint)])
    out = capsys.readouterr().out
    assert "What its self-state does to its choices" in out and "Self-state      AT CHANCE" in out
    module.main(["--checkpoint", str(checkpoint), "--no-self-state"])
    assert "Self-state" not in capsys.readouterr().out


def test_selfcheck_never_guesses_a_brain_to_measure(tmp_path, capsys):
    """A checkpoint of records only, or weights without the architecture beside them: the
    self-state is not measured, and selfcheck says why, rather than build the default brain
    with random weights and report its choices as this one's (which also took 7 to 18
    minutes a call on a CPU)."""
    import importlib.util
    import time

    spec = importlib.util.spec_from_file_location("selfcheck", ROOT / "selfcheck.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records = tmp_path / "records.pt"
    torch.save({"steps": 3, "self_model": {}, "correctness": {}}, records)
    started = time.monotonic()
    module.main(["--checkpoint", str(records)])
    out = capsys.readouterr().out
    assert "Self-state      not measured: the checkpoint holds no brain weights" in out

    bare = tmp_path / "bare.pt"
    torch.save({"model": _session().model.state_dict(), "steps": 3}, bare)   # no sidecar
    module.main(["--checkpoint", str(bare)])
    out = capsys.readouterr().out
    assert "Self-state      not measured: no architecture beside the checkpoint (bare.pt.config.json)" in out
    assert time.monotonic() - started < 60


def test_the_battery_measures_it_and_its_milestone_reads_the_result():
    from brain.research import batteries, milestones

    assert "selfstate" in batteries.STANDARD
    from brain.agency.mind import Mind

    mind = Mind(_reads_itself())
    row = batteries.measure("selfstate", batteries.Context(mind=mind, seed=0), {"permutations": 200})
    assert row["name"] == "selfstate" and row["version"].startswith("1+")
    assert row["summary"]["verdict"] == selfstate.ABOVE and row["summary"]["effect"] >= selfstate.MIN_EFFECT
    one = batteries.measure("selfstate", batteries.Context(mind=mind, seed=0), {"arm": "real", "permutations": 100})
    assert one["result"]["arm"] == "real" and one["result"]["tv"] == 0.0
    spec = milestones.load_definitions().spec("self_state_drives")
    judged = milestones.judge(row["result"], spec)
    assert judged["passed"] is True and judged["statistic"] == row["result"]["neutral"]["tv"]
    untrained = batteries.measure("selfstate", batteries.Context(mind=Mind(_session()), seed=0),
                                  {"permutations": 200})
    assert milestones.judge(untrained["result"], spec)["passed"] is False


def test_the_self_state_study_is_preregistered_with_its_protocol():
    from brain.research import prereg, protocol

    plan = prereg.load_plan(ROOT / "studies" / "self-state" / "plan.toml")
    assert plan.protocols == ["self-state@1"]
    assert {h.id for h in plan.hypotheses} == {"H1", "H2"}
    loaded = protocol.load(ROOT / "protocols" / "self-state.toml")
    arms = [s.args.get("args", {}).get("arm") for s in loaded.steps if s.do == "measure"]
    assert arms == ["real", "neutral", "shuffled"] and loaded.learn is False
