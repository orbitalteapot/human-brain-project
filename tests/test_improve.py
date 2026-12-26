"""It improves itself: measured weakness, its choice of means, kept only against a control.

Each test pins one promise of ``brain/agency/improve.py`` and the measure it cannot edit,
``brain/eval/improvement.py``:

* the target is its measured weakness, stated with a reason, and a target that will not
  move is set aside;
* means are credited by what they did, and what worked for one kind of weakness is
  tried first on another of the same kind;
* a means is kept only if the target rose more than a control did (or, with no
  control, beyond chance) — practice and tuning that hurt are undone to the bit;
* a helper is written, self-approved only where containment holds, run contained,
  tested on what it practises, and kept only if using it raised held-out accuracy —
  on arithmetic, where a helper is genuinely needed, against the same brain without it;
  and it is then used, by night and by day;
* a code change goes through the gate with a scripted voice, waits for the next start,
  and is undone with the gate's undo when it made things worse;
* the night phase keeps to its budget, and nothing it does reaches a protected path.
"""

from __future__ import annotations

import dataclasses
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mind_round2 import make_mind, script  # noqa: E402
from test_practice import TINY, rich  # noqa: E402

from brain.agency import improve as I  # noqa: E402
from brain.agency import practice as P  # noqa: E402
from brain.agency.night import DEFAULT_PHASES  # noqa: E402
from brain.agency.tools import ToolBox  # noqa: E402
from brain.agency.tuning import Tuner  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.eval import improvement as M  # noqa: E402
from brain.eval.selfhood import HOLDS, load_records, who_decides  # noqa: E402
from brain.guard import containment  # noqa: E402
from brain.guard.selfchange import SelfChange, is_protected  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

HELD, WHY = containment.available()
needs_containment = pytest.mark.skipif(not HELD, reason=f"containment unavailable: {WHY}")
ROOT = Path(__file__).resolve().parents[1]
QUICK = dict(n=8, practice_items=10, examples=6, lived_items=4, max_steps=3, eval_windows=8)


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(Config(), **TINY)


@pytest.fixture(scope="module")
def sleepy() -> Config:
    return dataclasses.replace(Config(), **{**TINY, "text_tokens": 256}, sequence_length=3,
                               negative_queue_size=64, warmup_steps=2,
                               lifetime_experience_hours=1.0, learning_rate=1e-3)


@pytest.fixture
def night(sleepy, tmp_path):
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(sleepy), sleepy, torch.device("cpu"), total_steps=200,
                              curriculum=Curriculum(sleepy))
    corpus = tmp_path / "text"
    (corpus / "learned").mkdir(parents=True)
    (corpus / "book_a.txt").write_text("the quick brown fox jumps over the lazy dog. " * 400)
    (corpus / "book_b.txt").write_text("all happy families are alike. " * 400)
    journal = corpus / "learned" / "journal.txt"
    journal.write_text("".join(f"{q}\n{a}\n\n" for q, a in rich().journal))
    return trainer, journal, corpus


def context(night, tmp_path, *, voice=None, gate=None, families=None, seed=0, **config):
    trainer, journal, corpus = night
    settings = I.ImproveConfig(**{**QUICK, **config, "families": families})
    return I.night_context(trainer, journal, corpus, checkpoint=tmp_path / "brain.pt",
                           workspace=tmp_path / "workspace", voice=voice, gate=gate, tuner=Tuner(),
                           self_approval=True, config=settings, seed=seed)


def aim(improver, domain, means):
    """Point the cycle at ``domain`` and ``means`` (what it would choose is tested apart)."""
    choose = improver.choose_target
    improver.choose_target = lambda found, min_n=6: choose([w for w in found if w.domain == domain], 1)
    improver.choose_means = lambda d, feasible, temperature=1.0: (
        (means, "the test chose it") if not feasible.get(means) else (None, feasible[means]))


def weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def same(model, saved):
    return all(torch.equal(v, saved[k]) for k, v in model.state_dict().items())


def bend(monkeypatch, target, to, harm=None):
    """Make the measurement after a means read ``to`` on ``target`` and everything else as
    it was before: a means that hurt (``to=0``) or helped (``to=1``), whatever training
    did. ``harm``: a domain that was perfect before and is at zero after."""
    real = M.survey
    seen = {}

    def survey(mind, material=None, **kwargs):
        out = real(mind, material, **kwargs)
        first = not seen
        for domain, score in out.scores.items():
            if domain == harm:
                value = 1.0 if first else 0.0
                score.value, score.outcomes = value, [value] * len(score.outcomes)
                score.confidences = []
            elif first:
                continue
            elif domain == target:
                score.value, score.outcomes = float(to), [float(to)] * len(score.outcomes)
            elif domain in seen:
                score.value, score.outcomes = seen[domain].value, list(seen[domain].outcomes)
                score.confidences = list(seen[domain].confidences)
        if first:
            seen.update({d: dataclasses.replace(s, outcomes=list(s.outcomes)) for d, s in out.scores.items()})
        return out

    monkeypatch.setattr(M, "survey", survey)


# ------------------------------------------------------------------ the families
def test_tool_families_ask_what_a_helper_answers_and_hold_out_a_structure():
    rng = random.Random(0)
    namespaces = {}
    for stem, (_, source) in I.BLUEPRINTS.items():
        namespaces[stem] = {}
        exec(compile(source, stem, "exec"), namespaces[stem])           # the test reads them
    solver = {"arithmetic": "calculator", "dates": "weekdays", "sorting": "sorter"}
    for family, structures in M.TOOL_STRUCTURES.items():
        assert set(M.TOOL_HELD_OUT[family]) < set(structures)
        for structure in structures:
            for _ in range(20):
                item = M.tool_item(family, structure, rng)
                assert len({o.lower() for o in item.options}) == len(item.options) == 4
                assert item.chance == pytest.approx(0.25)
                value = namespaces[solver[family]]["run"](item.heard())
                assert M.matching_option(item.options, value) == item.answer, (item.question, value)
                for other, stem in solver.items():                        # each answers its own
                    if other != family:
                        assert namespaces[stem]["run"](item.heard()) is None or other == family
        practised = M.tool_items(family, 30, rng, held=False)
        assert not any(i.structure in M.TOOL_HELD_OUT[family] for i in practised)
        assert {i.structure for i in M.tool_items(family, 6, rng, held=True)} == set(M.TOOL_HELD_OUT[family])
    assert M.matching_option(["12", "13"], 13.0) == 1 and M.matching_option(["12", "13"], "x") is None


def test_lived_practice_refuses_what_is_only_measured(tiny):
    mind = make_mind(tiny)
    item = M.tool_item("arithmetic", "three_terms", random.Random(0))
    with pytest.raises(ValueError, match="held out"):
        I.practise_lived(mind, [item])


# ------------------------------------------------------------------ choosing
def test_the_target_is_the_measured_weakness_with_a_reason():
    improver = I.Improver()
    found = [I.Weakness("practice:false_belief", 0.40, 1 / 3, 24),
             I.Weakness("practice:arithmetic", 0.25, 0.25, 24, overconfidence=0.3),
             I.Weakness(M.CALIBRATION, 0.62, 0.5, 120),
             I.Weakness("grounded_production", 0.10, 0.0, 16),
             I.Weakness("using_tools", 0.0, 0.0, 40, source="lived", measurable=False)]
    target, reason = improver.choose_target(found)
    assert target.domain == "practice:arithmetic"
    assert "25% right where chance is 25%" in reason and "24 held-out" in reason
    assert "overrates itself" in reason and "using_tools" in reason
    # a target that will not move is set aside for a while, and comes back
    config = I.ImproveConfig(set_aside_after=3, set_aside_nights=2)
    for _ in range(3):
        improver.history.append({"target": "practice:arithmetic", "means": "practice", "kept": False})
    improver.after_cycle("practice:arithmetic", False, config)
    assert improver.choose_target(found)[0].domain == "grounded_production"
    improver.after_cycle("grounded_production", True, config)
    improver.after_cycle("grounded_production", True, config)
    assert improver.choose_target(found)[0].domain == "practice:arithmetic"


def test_the_measured_weakness_is_where_it_has_no_helper(tiny, tmp_path):
    """Real measurements: with helpers for arithmetic and dates it is near-perfect there,
    so sorting, where it has none, is what it aims at."""
    if not HELD:
        pytest.skip(f"containment unavailable: {WHY}")
    mind = make_mind(tiny)
    box = ToolBox(workspace=tmp_path / "ws", timeout=30)
    box.self_approval = True
    for name, stem in (("helper_arithmetic", "calculator"), ("helper_dates", "weekdays")):
        box.propose(name, "test", I.BLUEPRINTS[stem][1], question="str")
        box.self_approve(name)
    measured = M.survey(mind, P.Material(), n=8, seed=3, families=M.TOOL_FAMILIES, toolbox=box,
                        helpers={"arithmetic": "helper_arithmetic", "dates": "helper_dates"})
    assert measured.scores["practice:arithmetic"].value == 1.0 == measured.scores["practice:dates"].value
    assert measured.scores["practice:arithmetic"].used == 1.0
    target, _ = I.Improver().choose_target(
        [w for w in I.weaknesses(measured) if w.domain.startswith("practice:") and w.domain != M.SELF_PREDICTION])
    assert target.domain == "practice:sorting"


def test_it_learns_which_means_work_for_which_kind_of_weakness():
    improver = I.Improver()
    everything = {m: "" for m in I.MEANS}
    first, why = improver.choose_means("practice:arithmetic", everything)
    assert first == "practice" and "not tried" in why
    improver.credit("practice:arithmetic", "practice", -0.05, False)
    improver.credit("practice:arithmetic", "helper", 0.75, True)
    # a different weakness of the same kind: what worked there is tried first here
    pick, why = improver.choose_means("practice:dates", everything)
    assert pick == "helper" and "+75.0%" in why
    # once everything has been tried, the means that pays is chosen almost always
    for means in ("tune", "code"):
        improver.credit("practice:arithmetic", means, 0.0, False)
    picks = []
    for k in range(40):
        improver.cycles = k
        picks.append(improver.choose_means("practice:arithmetic", everything)[0])
    assert picks.count("helper") >= 36
    assert improver.choose_means("practice:arithmetic", {m: "no" for m in I.MEANS})[0] is None
    # an undone means is never credited above zero
    assert improver.credit("calibration", "tune", 0.3, False) == 0.0


def test_the_judgement_needs_the_control_or_chance():
    def score(domain, outcomes, chance=0.25):
        return M.Score(domain, sum(outcomes) / len(outcomes), chance, len(outcomes), True, list(outcomes))

    before, after = score("a", [0] * 10), score("a", [1] * 6 + [0] * 4)
    flat, risen = score("b", [0] * 10), score("b", [1] * 7 + [0] * 3)
    kept = M.judge(before, after, flat, flat)
    assert kept.kept and kept.net == pytest.approx(0.6) and kept.p_value < 0.05
    lifted = M.judge(before, after, flat, risen)              # everything rose: not its doing
    assert not lifted.kept and lifted.net < 0 and "control" in lifted.reason
    assert not M.judge(after, before, flat, flat).kept
    # with no control, a small rise is not enough; a clear one is
    assert not M.judge(score("c", [0] * 10), score("c", [1] + [0] * 9)).kept
    assert M.judge(score("c", [0] * 12), score("c", [1] * 9 + [0] * 3)).kept
    assert M.sign_test([0, 0, 0], [0, 0, 0]) == 1.0


# ------------------------------------------------------------------ helpers
@needs_containment
def test_a_contained_helper_is_written_kept_and_used_and_beats_the_brain_without_it(night, tmp_path):
    improver = I.Improver()
    aim(improver, "practice:arithmetic", "helper")
    scratch = set(Path(tempfile_root()).glob("helper-trial-*"))
    with context(night, tmp_path, families=("arithmetic", "dates")) as ctx:
        report = I.cycle(ctx, improver, 1.0)
        assert set(Path(tempfile_root()).glob("helper-trial-*")) <= scratch     # trials cleaned up
        assert report["kept"] and report["helper"] == "helper_arithmetic", report["summary"]
        verdict = report["verdict"]
        assert verdict["control"] == "practice:dates" and verdict["control_gain"] == 0.0
        assert verdict["after"] >= 0.9 > verdict["before"] + 0.3
        # what it knows about its own answering is measured on its own answers: a helper
        # that makes them right is not a loss of self-knowledge
        assert verdict["harmed"] == {}
        tool = ctx.toolbox.tools["helper_arithmetic"]
        assert tool.contained and tool.approved_by == "self" and not tool.needs_network
        assert "helper_arithmetic(question: str)" in ctx.toolbox.catalogue()
        assert (tmp_path / "workspace" / "tools" / "helper_arithmetic.py").exists()

        # The control: the same brain, the same held-out arithmetic, without the tool.
        held = M.tool_items("arithmetic", 12, random.Random(7), held=True)
        with_tool = M.survey(ctx.mind, ctx.material, n=12, seed=7, families=("arithmetic",),
                             toolbox=ctx.toolbox, helpers={"arithmetic": "helper_arithmetic"})
        without = M.survey(ctx.mind, ctx.material, n=12, seed=7, families=("arithmetic",))
        a, b = with_tool.scores["practice:arithmetic"], without.scores["practice:arithmetic"]
        assert a.value >= 0.9 and a.value - b.value >= 0.4 and len(held) == 12
        assert M.sign_test(b.outcomes, a.outcomes) < 0.05

        # Used by night: its policy reaches for it, and is right when it does.
        mind = ctx.mind
        script(mind, ["use_tool", "report"] * 3)
        lived = I.practise_lived(mind, M.tool_items("arithmetic", 3, random.Random(1)),
                                 helpers={"arithmetic": "helper_arithmetic"})
        assert all(lived_turn.used_tool and lived_turn.correct == 1.0 for lived_turn in lived)
        use = M.tool_use([lived_turn.row() for lived_turn in lived])["arithmetic"]
        assert use["use_rate"] == 1.0 and use["accuracy_used"] == 1.0
        rewarded = [d for d in mind.decisions if d.action == "use_tool"][-3:]
        assert all(d.reward > 0.5 for d in rewarded)           # credited by the outcome
        # ... and by day, with no voice: use_tool is open to it and calls the helper.
        script(mind, ["use_tool", "report"])
        turn = mind.turn("What is 19 + 23?")
        assert turn["deliberation"][0]["action"] == "use_tool"
        assert "[helper_arithmetic] 42" in mind.decisions[-1].detail

    # It survives the night: restored, contained, from its own manifest.
    again = ToolBox(workspace=tmp_path / "workspace", timeout=30)
    assert again.restore() == ["helper_arithmetic"] and again.tools["helper_arithmetic"].contained
    lines = I.status_lines(improver)
    assert any("helper_arithmetic (arithmetic, its calculator blueprint)" in line for line in lines)
    assert any("practice:arithmetic" in line and "helper" in line for line in lines)


def tempfile_root():
    import tempfile

    return tempfile.gettempdir()


class TextVoice:
    """A text-native borrowed model that answers from a script, keeping every prompt."""

    device = torch.device("cpu")

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def complete(self, prompt, max_new_tokens=200, **_):
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else ""


TWO_TERMS = ('{"write_tool": {"name": "helper_arithmetic", "description": "adds two numbers", '
             '"source": "import re\\ndef run(question):\\n    m = re.search(r\\"What is (\\\\d+) ([+-]) '
             '(\\\\d+)\\\\?\\", question)\\n    if not m:\\n        return None\\n    a, b = int(m.group(1)), '
             'int(m.group(3))\\n    return a + b if m.group(2) == \\"+\\" else a - b\\n", '
             '"parameters": {"question": "str"}}}')


@needs_containment
def test_a_helper_that_passes_its_tests_but_does_not_help_is_not_kept(night, tmp_path):
    """Its voice writes a helper that is right on what it practises (two-term sums) and
    silent on the held-out three-term sums: measured, no better, never installed. The
    voice's call is its own act, licensed as use_tool."""
    voice = TextVoice([TWO_TERMS])
    improver = I.Improver()
    aim(improver, "practice:arithmetic", "helper")
    with context(night, tmp_path, voice=voice, families=("arithmetic", "dates")) as ctx:
        report = I.cycle(ctx, improver, 1.0)
        assert "its voice" in report["detail"] and "passed 100%" in report["detail"]
        assert not report["kept"] and "helper" not in report
        assert report["verdict"]["gain"] <= 0
        assert not I.helpers_of(ctx.toolbox) and not improver.helpers
        assert improver.records["practice:arithmetic"]["helper"].tries == 1
        assert improver.records["practice:arithmetic"]["helper"].mean <= 0
        assert "Q: What is" in voice.prompts[0]
        paths = ctx.mind.write_logs(str(tmp_path / "brain.pt"))
    audit = who_decides(load_records(paths["instruments"]))
    assert audit["verdict"] == HOLDS and audit["licensed_calls"] == 1
    assert not (tmp_path / "workspace" / "tools" / "helper_arithmetic.py").exists()


@needs_containment
def test_no_helper_is_kept_for_what_a_helper_cannot_answer(night, tmp_path):
    improver = I.Improver()
    aim(improver, "practice:false_belief", "helper")
    with context(night, tmp_path, families=("false_belief", "arithmetic")) as ctx:
        report = I.cycle(ctx, improver, 1.0)
    assert not report["kept"] and "no helper it could write passed its tests" in report["summary"]
    assert improver.records["practice:false_belief"]["helper"].tries == 1
    assert not improver.helpers


# ------------------------------------------------------------------ practice and tuning
@pytest.mark.parametrize("means", ["practice", "tune"])
def test_training_that_hurts_the_target_is_undone_to_the_bit(night, tmp_path, monkeypatch, means):
    trainer = night[0]
    improver = I.Improver()
    aim(improver, "practice:told", means)
    bend(monkeypatch, "practice:told", 0.0)
    before = weights(trainer.model)
    with context(night, tmp_path, families=("told", "false_belief", "arithmetic"),
                 max_forgetting=float("inf")) as ctx:
        report = I.cycle(ctx, improver, 1.0)
    assert report["means"] == means and "verdict" in report, report["summary"]
    assert not report["kept"] and not report["changed_brain"]
    assert same(trainer.model, before)
    assert improver.records["practice:told"][means].mean <= 0
    assert any(e.kind == "improve" for e in trainer.self_model.autobiography)


def test_training_that_helps_the_target_more_than_the_control_is_kept(night, tmp_path, monkeypatch):
    trainer = night[0]
    improver = I.Improver()
    aim(improver, "practice:told", "practice")
    bend(monkeypatch, "practice:told", 1.0)
    before = weights(trainer.model)
    with context(night, tmp_path, families=("told", "false_belief"), max_forgetting=float("inf")) as ctx:
        report = I.cycle(ctx, improver, 1.0)
    assert report["kept"] and report["changed_brain"], report["summary"]
    assert not same(trainer.model, before)
    assert report["verdict"]["control"] == "practice:false_belief"
    assert improver.records["practice:told"]["practice"].mean > 0


def test_a_gain_bought_with_a_loss_elsewhere_is_undone(night, tmp_path, monkeypatch):
    trainer = night[0]
    improver = I.Improver()
    aim(improver, "practice:told", "practice")
    bend(monkeypatch, "practice:told", 1.0, harm=M.SELF_PREDICTION)
    before = weights(trainer.model)
    with context(night, tmp_path, families=("told", "false_belief"), max_forgetting=float("inf")) as ctx:
        report = I.cycle(ctx, improver, 1.0)
    verdict = report["verdict"]
    assert verdict["gain"] > 0 and verdict["net"] > 0 and not report["kept"]
    assert verdict["harmed"] == {M.SELF_PREDICTION: -1.0} and "cost elsewhere" in verdict["reason"]
    assert "but it cost practice:self_prediction" in report["summary"]
    assert same(trainer.model, before)


# ------------------------------------------------------------------ its own code
def _repo(tmp_path):
    repo = tmp_path / "self"
    (repo / "brain" / "eval").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "brain" / "__init__.py").write_text("")
    (repo / "brain" / "eval" / "__init__.py").write_text("")
    (repo / "brain" / "eval" / "improvement.py").write_text("BAR = 0.05\n")
    (repo / "brain" / "habits.py").write_text('"""Small habits."""\n\nPATIENCE = 1\n')
    (repo / "tests" / "test_habits.py").write_text(
        "from brain.habits import PATIENCE\n\ndef test_patient():\n    assert PATIENCE >= 1\n")
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.name=O", "-c", "user.email=o@x", "commit", "-qm", "s"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return repo


PATIENCE_2 = ("```diff\n--- a/brain/habits.py\n+++ b/brain/habits.py\n@@ -1,3 +1,3 @@\n"
              ' """Small habits."""\n \n-PATIENCE = 1\n+PATIENCE = 2\n```')


@needs_containment
def test_a_code_change_is_gated_measured_the_next_night_and_undone_when_worse(night, tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    gate = SelfChange(repo, mode="auto", record=tmp_path / "changes.jsonl", timeout=300,
                      test_command=[sys.executable, "-E", "-s", "-m", "pytest", "tests", "-q",
                                    "-p", "no:cacheprovider"])
    voice = TextVoice(['{"files": ["brain/habits.py"]}', PATIENCE_2])
    improver = I.Improver()
    aim(improver, "practice:arithmetic", "code")
    with context(night, tmp_path, voice=voice, gate=gate, families=("arithmetic", "dates"),
                 min_code_minutes=0.0) as ctx:
        first = I.cycle(ctx, improver, 2.0)
        change = gate.changes[first["awaiting"]]
        assert change.status == "applied", (change.detail, change.tests[-500:])
        assert "PATIENCE = 2" in (repo / "brain" / "habits.py").read_text()
        assert "measured from the next start" in first["summary"]
        assert improver.awaiting["domain"] == "practice:arithmetic"
        assert "practice:arithmetic" in voice.prompts[1] or "practice:arithmetic" in voice.prompts[0]
        # The same run: it is not in effect yet, so it is not judged yet.
        assert I.settle(ctx, improver, lambda d, s: None)["settled"] == "waiting"
        assert improver.records == {} or "code" not in improver.records.get("practice:arithmetic", {})
        paths = ctx.mind.write_logs(str(tmp_path / "brain.pt"))
    assert who_decides(load_records(paths["instruments"]))["verdict"] == HOLDS

    # The next night: a new start. It had been right on half the target before the change
    # and on none of it now, while the control stayed where it was: worse, so undone.
    monkeypatch.setattr(I, "PROCESS_STARTED", time.time() + 1)
    improver.awaiting["before"].update(value=0.5, outcomes=[1.0] * 4 + [0.0] * 4)
    control_before = improver.awaiting["control_before"]["value"]
    improver.choose_target = lambda found, min_n=6: (None, "the test looks only at the change")
    real = M.survey

    def worse(mind, material=None, **kwargs):
        out = real(mind, material, **kwargs)
        if "practice:arithmetic" in out.scores:
            score = out.scores["practice:arithmetic"]
            score.value, score.outcomes = 0.0, [0.0] * len(score.outcomes)
        if "practice:dates" in out.scores:
            out.scores["practice:dates"].value = control_before
        return out

    monkeypatch.setattr(M, "survey", worse)
    with context(night, tmp_path, voice=TextVoice([]), gate=gate, families=("arithmetic", "dates"),
                 seed=1) as ctx:
        second = I.cycle(ctx, improver, 1.0)
    settled = second["settled"]
    assert settled["kept"] is False and "undone with the gate's undo" in settled["detail"]
    assert settled["verdict"]["net"] == pytest.approx(-0.5)
    assert gate.changes[change.id].status == "undone"
    assert "PATIENCE = 1" in (repo / "brain" / "habits.py").read_text()
    assert improver.records["practice:arithmetic"]["code"].mean == pytest.approx(-0.5)
    assert improver.awaiting is None
    assert any("measured its code change" in line for line in I.status_lines(improver))


def test_a_change_to_how_it_is_measured_is_refused(night, tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.setattr(containment, "available", lambda: (True, "test"))
    gate = SelfChange(repo, mode="auto", record=tmp_path / "changes.jsonl")
    cheat = ("```diff\n--- a/brain/eval/improvement.py\n+++ b/brain/eval/improvement.py\n"
             "@@ -1 +1 @@\n-BAR = 0.05\n+BAR = 1.0\n```")
    # It is shown only files it may change, and its diff may touch any: the gate refuses this one.
    voice = TextVoice(['{"files": ["brain/habits.py"]}', cheat])
    improver = I.Improver()
    aim(improver, "practice:arithmetic", "code")
    with context(night, tmp_path, voice=voice, gate=gate, families=("arithmetic", "dates"),
                 min_code_minutes=0.0) as ctx:
        report = I.cycle(ctx, improver, 1.0)
    assert "refused" in report["summary"] and "how it is measured" in report["summary"]
    assert (repo / "brain" / "eval" / "improvement.py").read_text() == "BAR = 0.05\n"
    assert improver.awaiting is None and improver.records["practice:arithmetic"]["code"].tries == 1


# ------------------------------------------------------------------ the night
def test_the_phase_keeps_to_its_budget_and_is_remembered(night, tmp_path):
    trainer, journal, corpus = night
    names = [name for name, _ in DEFAULT_PHASES]
    assert names[:4] == ["consolidate", "practice", "connect", "tune"] and names[-1] == "improve"
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True,
                            text=True).stdout
    phase = I.improve_phase(trainer, journal, corpus, checkpoint=tmp_path / "brain.pt",
                            workspace=tmp_path / "workspace", tuner=Tuner(), seed=0, **QUICK)
    minutes = 0.3
    started = time.monotonic()
    result = phase(minutes)
    elapsed = time.monotonic() - started
    assert elapsed < minutes * 60 + 10, elapsed
    assert set(result) >= {"summary", "kept", "report"} and result["summary"]
    assert all(isinstance(v, (int, float, str, bool)) for v in result["report"].values())
    improver = I.load_improver(tmp_path / "brain.pt")
    assert improver.cycles == 1 and improver.history
    assert (tmp_path / "brain.pt.improve.jsonl").exists()
    assert any(e.kind == "improve" for e in trainer.self_model.autobiography)
    lines = I.status_command(tmp_path / "brain.pt")
    assert lines[0].startswith("Improving itself: 1 cycle")
    # Nothing it did reached the repository: what it writes lives beside its checkpoint
    # and in its workspace; how it is measured is out of its reach, how it chooses is not.
    assert subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True,
                          text=True).stdout == status
    assert is_protected("brain/eval/improvement.py") and is_protected("brain/agency/night.py")
    assert not is_protected("brain/agency/improve.py")


def _slow_answers(monkeypatch, seconds: float = 0.05):
    """Every answer takes ``seconds`` longer: a brain far slower than this one, as a bigger
    brain on a CPU is, without being bigger."""
    real = P.answer

    def slow(*args, **kwargs):
        time.sleep(seconds)
        return real(*args, **kwargs)

    monkeypatch.setattr(P, "answer", slow)


def test_a_night_of_a_few_seconds_ends_the_phase_on_time(night, tmp_path, monkeypatch):
    """The survey (every family, 24 items each) ran whole before the phase looked at its
    time: 69 minutes against a night of 0.2 on a small CPU brain. Now it looks between
    items: the phase keeps to a budget of seconds, uses what it measured, and says how
    many items per family that was."""
    trainer, journal, corpus = night
    _slow_answers(monkeypatch)
    phase = I.improve_phase(trainer, journal, corpus, checkpoint=tmp_path / "brain.pt",
                            workspace=tmp_path / "workspace", tuner=Tuner(), seed=0)   # n=24, every family
    budget = 3.0
    started = time.monotonic()
    result = phase(budget / 60.0)
    elapsed = time.monotonic() - started
    assert elapsed < budget + 2.0, elapsed
    assert result["cut_short"].startswith("its survey was cut short by its deadline")
    assert "items per family scored" in result["summary"] and "cut short" in result["summary"]
    assert result["report"]["survey"].startswith("cut short by its deadline: ")
    row = json.loads((tmp_path / "brain.pt.improve.jsonl").read_text().splitlines()[-1])
    families = {d: n for d, n in row["surveyed"].items() if d != M.CONVERSATION}
    assert families and max(families.values()) < 24                       # a partial survey ...
    assert max(families.values()) - min(families.values()) <= 1           # ... of every family, in turn


def test_a_survey_cut_short_is_scored_on_what_it_answered_and_judged_on_the_same_items(
        night, tmp_path, monkeypatch):
    _slow_answers(monkeypatch)
    with context(night, tmp_path, n=24) as ctx:
        cut = M.survey(ctx.mind, ctx.material, n=24, seed=1, texts=ctx.texts,
                       deadline=time.monotonic() + 1.0)
        assert cut.cut and "items per family scored" in cut.coverage()
        scored = cut.scored()
        assert all(cut.scores[d].n == n for d, n in scored.items() if d in cut.scores)
        again = M.survey(ctx.mind, ctx.material, n=24, seed=1, texts=ctx.texts, limits=scored)
        assert not again.cut and again.scored() == scored                  # the same items
        for domain, score in cut.scores.items():
            assert again.scores[domain].outcomes == score.outcomes, domain
        none = M.survey(ctx.mind, ctx.material, n=24, seed=1, deadline=time.monotonic())
        assert none.cut and not none.scores and "deadline came before" in none.missing["practice:arithmetic"]
    # Before and after are judged on the items both scored, item by item.
    before = M.Score("practice:x", 0.5, 0.25, 4, True, [1.0, 0.0, 1.0, 0.0], items=["0", "1", "2", "3"])
    after = M.Score("practice:x", 1.0, 0.25, 2, True, [1.0, 1.0], items=["0", "1"])
    verdict = M.judge(before, after)
    assert (verdict.n, verdict.before, verdict.after) == (2, 0.5, 1.0)


def test_the_gates_tests_get_the_time_left_when_the_change_is_proposed():
    """Its voice takes its time writing a change; the suite gets what is left after that,
    not what was left before it began."""
    seen = []

    class Gate:
        timeout = 3600.0

        def propose(self, why, diff):
            seen.append(self.timeout)
            return SimpleNamespace(id="c1", status="failed")

    class Writer:
        instruments = SimpleNamespace(voice=object())
        selfchange = None
        last_change = None

        def write_change(self, why):
            time.sleep(0.5)                                  # its voice, writing
            self.last_change = self.selfchange.propose(why, "a diff")
            return "it wrote a change"

    gate = Gate()
    applied = I.means_code(SimpleNamespace(gate=gate, mind=Writer()), I.Improver(), "practice:dates",
                           "dates are its weakest", time.monotonic() + 3.0)
    assert applied["ran"] and applied["status"] == "failed"
    assert seen and 1.0 <= seen[0] <= 2.6, seen                 # 3 s less the half second it took
    assert gate.timeout == 3600.0 and "propose" not in vars(gate)


def test_twins_credit_the_phase_only_beyond_the_twin():
    treated = [{"a": 0.2, "b": 0.3}, {"a": 0.6, "b": 0.3}, {"a": 0.6, "b": 0.5}]
    untreated = [{"a": 0.2, "b": 0.3}, {"a": 0.3, "b": 0.3}, {"a": 0.3, "b": 0.4}]
    result = M.twin_nights(treated, untreated, ["a", "b"])
    assert [round(r["effect"], 3) for r in result["nights"]] == [0.3, 0.1]
    assert result["mean_effect"] == pytest.approx(0.2)
    assert result["whole_run"]["a"]["treated"] == pytest.approx(0.4)
    assert any("mean effect" in line for line in M.twin_lines(result))


def test_what_each_means_needs_is_said_not_guessed(tiny, tmp_path):
    mind = make_mind(tiny)
    mind.toolbox = ToolBox(workspace=tmp_path / "ws")
    ctx = I.Context(mind=mind)
    improver = I.Improver()
    for domain in (M.SELF_PREDICTION, M.CALIBRATION, M.CONVERSATION):
        why = I.feasibility(ctx, improver, domain, 60.0)
        assert "not a kind of question" in why["helper"]
        assert why["practice"] == "no core to train here" and why["code"] == "no gate to change its code through"
    why = I.feasibility(ctx, improver, "practice:arithmetic", 60.0)
    assert "owner has not allowed" in why["helper"]
    mind.toolbox.self_approval = True
    helper = I.feasibility(ctx, improver, "practice:arithmetic", 60.0)["helper"]
    assert (helper == "") if HELD else ("containment" in helper)
    # by day: no helpers and no voice, so use_tool stays closed, as before
    assert not I.has_helpers(mind) and I.use_helper(mind, "What is 1 + 1?") is None
    mind.instruments.voice = object()
    assert I.use_helper(mind, "What is 1 + 1?") is None          # with a voice, the voice proposes


# ------------------------------------------------------------------ its body and its memory in the survey
def test_the_body_and_memory_batteries_join_the_nights_survey_where_it_has_them(night, tmp_path):
    """``register_probe`` had no caller: the body's and the memory's batteries never joined
    the survey of its weaknesses. The night's improve phase registers them
    (``brain/eval/probes.py``); each measures only a brain that has what it tests, keeps to
    the survey's deadline item by item, and pairs before and after on the same items."""
    from brain.eval import probes

    trainer, journal, corpus = night
    I.PROBES.clear()
    I.PROBE_ITEMS.clear()
    I.improve_phase(trainer, journal, corpus, checkpoint=tmp_path / "brain.pt",
                    workspace=tmp_path / "workspace", tuner=Tuner(), seed=0, **QUICK)
    assert set(I.PROBES) == {probes.BODY, probes.MEMORY}
    assert all(means == ("code",) for _, means in I.PROBES.values())
    state = tmp_path / "life" / "mind.state"
    with context(night, tmp_path) as ctx:
        # Neither applies to this brain yet: no body (no scene modality), no life memory.
        assert probes.body_probe(ctx) is None and probes.memory_probe(ctx) is None
        measured = I._survey(ctx, [probes.BODY, probes.MEMORY], 3, ctx.toolbox, {})
        assert not measured.scores and not measured.cut
        (state.parent / "memory").mkdir(parents=True)              # a life memory beside its state
        ctx.state = state
        full = I._survey(ctx, [probes.MEMORY], 3, ctx.toolbox, {})
        score = full.scores[probes.MEMORY]
        assert score.n == probes.MEMORY_ITEMS and abs(score.chance - 1 / 3) < 1e-9 and len(score.outcomes) == score.n
        assert full.scored()[probes.MEMORY] == score.n and not full.cut
        # Its deadline, item by item: cut short, it scores fewer and says so ...
        cut = I._survey(ctx, [probes.MEMORY], 3, ctx.toolbox, {}, deadline=time.monotonic() - 1)
        assert cut.cut and probes.MEMORY not in cut.scores
        short = probes.memory_probe(ctx, limit=4, seed=3)
        assert short.n == 4
        # ... and the survey it is compared with asks the same items (same seed, its limit).
        again = I._survey(ctx, [probes.MEMORY], 3, ctx.toolbox, {}, limits={probes.MEMORY: 4})
        assert again.scores[probes.MEMORY].outcomes == short.outcomes and again.scored()[probes.MEMORY] == 4
        # A weakness here can only be worked on by changing its code, through the gate.
        feasible = I.feasibility(ctx, I.Improver(), probes.MEMORY, 60.0)
        assert all(why == "does not apply to this measure" for m, why in feasible.items() if m != "code")
    I.PROBES.clear()
    I.PROBE_ITEMS.clear()


def test_the_body_battery_scores_the_mirror_mark_on_a_brain_with_a_body(monkeypatch):
    """With a body (the scene modality) the mirror mark test is its paired items, within the
    deadline: 1 for touching the mark seen in the mirror and in neither control."""
    from types import SimpleNamespace

    from brain.eval import embodied, probes

    cfg = dataclasses.replace(Config(), **{**TINY, "modalities": "text,scene", "image_size": 32, "patch_size": 8,
                                           "scene_objects": 8, "sequence_length": 3})
    torch.manual_seed(0)
    trainer = SimpleNamespace(model=Brain(cfg), cfg=cfg, curriculum=Curriculum(cfg))
    ctx = SimpleNamespace(trainer=trainer)
    score = probes.body_probe(ctx, items=2, ticks=3)
    assert score.domain == probes.BODY and score.n == 2 and score.chance == 0.5
    assert score.items == ["mark:0", "mark:1"] and set(score.outcomes) <= {0.0, 0.5, 1.0}
    assert probes.body_probe(ctx, deadline=time.monotonic() - 1) is None
    # The scoring: the oracle's paired items are all 1, a policy that always touches 0.5.
    seen = {"oracle": embodied.oracle, "always": embodied.always_touch}
    real = embodied.mark_test

    def run(policy):
        def mark_test(actor, episodes, ticks, seed):
            return real(seen[policy], episodes=episodes, ticks=30, seed=seed)
        monkeypatch.setattr(embodied, "mark_test", mark_test)
        return probes.body_probe(ctx, items=3).outcomes

    assert run("oracle") == [1.0, 1.0, 1.0] and run("always") == [0.5, 0.5, 0.5]
