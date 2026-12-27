"""The advisor yields its memory for a night where it would keep the night from training what it
could (``brain/night_teacher.py``, ``brain/growth/frozen.py``): the owner's rules are to use what is
free, be flexible, and a brain always trains at night.

* ``./hbp fit``: spark-donor in the owner's 128 GB PC trains at night with the advisor yielding (it
  would rest beside it); small-donor keeps its advisor all night (its night trains whole beside it);
* the night's plan (``plan_tonight``) does the same, and says so in its reason and report line;
* the life tells the advisor (a file its servers watch), a consult meanwhile says it is asleep
  tonight, the night's teacher is the teacher host's alone, and it is back before it wakes;
* the advisor's and the night teacher's containers stop their servers while the file is there.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain import night_teacher as nt  # noqa: E402

OWNER = ("owner=cpu:128gb+1080+1070:12x2.7avx", "laptop=2060")


def owners_row(preset):
    from brain.growth import fit

    machines = [fit.parse_spec(s) for s in OWNER]
    request = fit.request(machines, fit.place(machines))
    where = fit._where(request)
    return fit._count(fit.new_life(preset), preset, machines[0], [], where["roles"], "8bit", True,
                      **{k: v for k, v in where.items() if k != "roles"}), where


def test_spark_donor_trains_at_night_with_the_advisor_yielding_and_small_donor_keeps_it():
    from brain.growth import fit

    big, _ = owners_row("spark-donor")
    night = big["night"]
    assert big["lives"] and night["mode"] == "partial" and night["advisor_yields"]
    assert night["layers"] and "the advisor yields its memory these nights" in night["reason"]
    assert "its advisor yields its memory on these nights" in "\n".join(fit.brain_lines(dict(big, checkpoint="x",
                                                                                              grow=None, asked="")))
    assert fit._night_words(big).endswith("the advisor yielding")
    small, _ = owners_row("small-donor")
    assert small["night"]["mode"] == "whole" and not small["night"]["advisor_yields"]


def test_the_nights_plan_lets_the_advisor_yield_only_where_it_trains_more():
    from brain import compute
    from brain.growth import fit
    from brain.growth.budget import planned_memory
    from brain.growth.frozen import advisor_share, plan_tonight

    _, where = owners_row("small-donor")
    owner = fit.parse_spec(OWNER[0])
    beside = fit._host_neighbours(where["roles"], where["on_cpu"])
    memory = planned_memory(owner.name, owner.memory, gpu=False, unified=False, neighbours=beside)
    assert advisor_share(memory) > 20                                  # its weights and working memory
    plans = {}
    for preset in ("spark-donor", "small-donor"):
        cfg = compute.adapt(fit.new_life(preset), "offload", owner.cpu)
        plans[preset] = plan_tonight(cfg, "cpu", memory=memory, optimizer="AdamW (fp32 state)")
    assert plans["spark-donor"].advisor_yields and plans["spark-donor"].trains
    assert "the advisor yields its memory tonight" in plans["spark-donor"].reason
    assert plans["spark-donor"].line().endswith("the advisor yielded its memory for it")
    assert not plans["small-donor"].advisor_yields and plans["small-donor"].mode == "whole"


def test_the_budget_counts_the_neighbours_less_what_the_advisor_yields(monkeypatch):
    from brain.growth import budget

    monkeypatch.setenv("HBP_NEIGHBOURS_GB", "40")
    assert sum(budget.neighbours({}).values()) == pytest.approx(40e9)
    with budget.yielding(25):
        assert sum(budget.neighbours({}).values()) == pytest.approx(15e9)
    assert sum(budget.neighbours({}).values()) == pytest.approx(40e9)


def test_the_life_tells_it_a_consult_says_it_is_asleep_and_it_is_back_by_morning(tmp_path, monkeypatch):
    from brain.agency.advisor import Advisor

    monkeypatch.setenv(nt.CONTROL_ENV, str(tmp_path / "missing"))
    assert not nt.advisor_yields("tonight", log=lambda line: None)        # no control folder: nothing said
    monkeypatch.setenv(nt.CONTROL_ENV, str(tmp_path))
    advisor = Advisor(SimpleNamespace(), log=lambda line: None)
    assert advisor.available and nt.advisor_asleep() == ""
    assert nt.advisor_yields("with it resident the night would rest", log=lambda line: None)
    assert (tmp_path / nt.YIELD_FILE).exists()
    assert not advisor.available and advisor.unavailable_reason().startswith("it is asleep tonight")
    assert advisor.submit("what is a comet?") == {"unavailable": advisor.unavailable_reason()}
    assert nt.advisor_back(log=lambda line: None) and not (tmp_path / nt.YIELD_FILE).exists()
    assert advisor.available and not nt.advisor_back(log=lambda line: None)


def test_on_a_night_it_yields_the_teacher_is_the_hosts_alone(monkeypatch):
    from brain import teacher as teacher_module

    loaded = []

    def load(spec):
        loaded.append(spec.name)
        return SimpleNamespace(ready=True, core=SimpleNamespace(), agrees_with=lambda student: True,
                               describe=lambda: spec.name)
    monkeypatch.setattr(teacher_module.LanguageTeacher, "load", staticmethod(load))
    monkeypatch.setenv(nt.HOST_ENV, "remote:auto:Qwen/Qwen3.5-2B")
    monkeypatch.setenv(nt.ADDRESS_ENV, "llama:http://night-teacher:8091#/m.gguf")
    trainer = SimpleNamespace(teacher=None, tokenizer=object(), cfg=SimpleNamespace(distillation_temperature=2.0))
    tonight = nt.attach(trainer, log=lambda line: None, advisor=False)
    assert loaded == ["remote:auto:Qwen/Qwen3.5-2B"] and tonight.governor is None


def test_its_servers_stop_while_the_life_says_so(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    import test_wiring
    from test_advisor import owner_cfg

    from brain import placement as P

    cfg, home = owner_cfg(tmp_path, monkeypatch)
    deployed = test_wiring.render(cfg, home)
    for name in ("advisor", "night-teacher"):
        service = deployed["services"][name]
        assert service["volumes"]["/run/hbp-advisor"] == {"source": "advisor-yield", "read_only": True}
        script = service["entrypoint"][2]
        assert "/run/hbp-advisor/yield" in script and "kill" in script
        assert "[ -f /run/hbp-advisor/yield ] ||" in " ".join(service["healthcheck"]["test"])
    assert deployed["services"]["life"]["volumes"]["/run/hbp-advisor"]["source"] == "advisor-yield"
    env = P.life_memory_env(cfg["placement"], {"owner"})
    assert float(env["HBP_ADVISOR_NIGHT_GB"]) > 20
