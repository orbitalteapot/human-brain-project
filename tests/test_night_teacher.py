"""The night teacher (``brain/night_teacher.py``): where it runs, a GPU first, and how it keeps
from slowing the night's own training past its limit.

* ``choose``: the teacher host's card first; else the advisor's model on a card of its machine
  with room for its layers (the roomiest); else that machine's CPU; nothing on a trip or without
  an advisor;
* ``Governor``: no request before a baseline of teacher-free steps; a cheap teacher is asked at
  nearly every step; a costly one (cores the training needs, slow answers) only as often as its
  limit allows, and more as soon as it costs less; each kind of step is judged by its own baseline.
"""

from __future__ import annotations

from brain import night_teacher as nt


def test_a_gpu_first_then_the_cpu_and_nothing_on_a_trip():
    advisor = {"machine": "xeon", "threads": 6}
    cards = [{"index": 0, "free_gb": 1.0}, {"index": 1, "free_gb": 4.5}, {"index": 2, "free_gb": 3.6}]
    host = nt.choose({"machine": "gpu-pc", "card": 0}, advisor, cards, 3.3)
    assert host["kind"] == "host" and host["machine"] == "gpu-pc"
    on_card = nt.choose(None, advisor, cards, 3.3)
    assert on_card["kind"] == "llama" and on_card["card"] == "1" and on_card["threads"] == 6
    on_cpu = nt.choose(None, advisor, cards[:1], 3.3)
    assert on_cpu["card"] == "cpu" and "CPU" in on_cpu["why"]
    assert nt.choose(None, None, cards, 3.3)["kind"] == ""
    assert nt.choose({"machine": "gpu-pc", "card": 0}, advisor, cards, 3.3, trip=True)["kind"] == ""
    assert "card 1" in nt.words(on_card) and "CPU" in nt.words(on_cpu) and "off" in nt.words({"off": True})


def night(governor, steps, teach_cost, answer_steps=1):
    """``steps`` text steps of 1 s each; a request is answered ``answer_steps`` steps after it was
    made, and every step it touched costs ``teach_cost`` seconds more. Returns the taught steps."""
    taught_steps, pending = 0, []
    for _ in range(steps):
        if governor.allow():
            pending.append(answer_steps)
        taught = bool(pending) and pending[0] <= 1
        touched = bool(pending) or governor.in_flight > 0
        governor.observe("text", 1.0 + (teach_cost if touched else 0.0), taught)
        if pending:
            pending[0] -= 1
            if pending[0] <= 0:
                pending.pop(0)
                governor.done()
        taught_steps += taught
    return taught_steps


def test_it_waits_for_a_baseline_and_teaches_at_every_step_when_it_costs_little():
    governor = nt.Governor(limit=0.10, log=lambda line: None)
    assert not governor.allow()                                    # no baseline yet
    taught = night(governor, 1000, teach_cost=0.02)                # a card of its own
    assert governor.baseline("text") == 1.0 and governor.share <= 0.10
    assert taught > 900                                            # all but the baseline and the probes


def test_a_costly_teacher_is_asked_only_as_often_as_the_limit_allows():
    governor = nt.Governor(limit=0.10, log=lambda line: None)
    taught = night(governor, 2000, teach_cost=2.0, answer_steps=3)  # cores the training needs, slow
    assert governor.share <= 0.10 + 6.0 / governor.elapsed          # within its limit (a request's overshoot)
    assert 20 < taught < 200 and governor.report()["over_limit"] > 0
    freed = nt.Governor(limit=0.10, log=lambda line: None)
    assert night(freed, 2000, teach_cost=0.2, answer_steps=3) > taught * 3   # cores free: it takes more


def test_steps_of_another_kind_are_judged_by_their_own_baseline():
    governor = nt.Governor(limit=0.10, log=lambda line: None)
    for _ in range(nt.BASELINE_STEPS):
        governor.observe("text", 1.0, False)
        governor.observe("media", 5.0, False)
    assert governor.allow()
    governor.observe("media", 5.0, False)                          # run while it computed: no cost
    governor.done()
    assert governor.cost == 0.0 and governor.baseline("media") == 5.0


def test_the_limit_comes_from_the_setting():
    import os

    os.environ[nt.LIMIT_ENV] = "0.25"
    try:
        assert nt.Governor.from_env(log=lambda line: None).limit == 0.25
    finally:
        del os.environ[nt.LIMIT_ENV]
    assert nt.Governor.from_env(log=lambda line: None).limit == nt.LIMIT


# ------------------------------------------------------------------ fit, the plan, ./hbp
OWNER = "owner=cpu:128gb+1080+1070:12x2.7avx"
ROOMY = "owner=cpu:128gb+1080ti+1070+1080+1080+1080+1080:12x2.7avx"


def test_fit_places_it_on_a_card_with_room_first_else_the_advisors_cpu():
    from brain.growth import fit

    owner = fit.parse_spec(OWNER.replace("+1080+1070", "+1080+1070+1080"))
    placement = fit.place([owner])
    # The 1080 trains, the 1070 is the night's too, the other 1080 holds the senses (and cannot host a
    # teacher: older than Turing): the CPU. (With the laptop's 2060, a teacher host by night there:
    # tests/test_night_teacher_gpu.py.)
    assert placement.night_teacher == {"kind": "llama", "machine": "owner", "card": "cpu", "threads": 6,
                                       "why": placement.night_teacher["why"]}
    lines = "\n".join(fit.placement_lines([owner], placement))
    assert "by night, its teacher: the advisor's model on owner's CPU, 6 threads" in lines
    roomy = fit.parse_spec(ROOMY)
    placement = fit.place([roomy])
    night = placement.night_teacher
    assert night["kind"] == "llama" and night["card"] == "5" and "a GPU first" in night["why"]
    assert placement.loads["owner:5"]["need_gb"] > 6.0                  # the advisor's layers and its own
    spark = fit.place([fit.parse_spec("spark"), fit.parse_spec("gpu-pc=gpu:32gb")])
    assert spark.night_teacher["kind"] == "host" and spark.night_teacher["machine"] == "gpu-pc"


def test_the_plan_keeps_it_and_the_owner_moves_it_or_turns_it_off():
    from brain import placement as P
    from brain.growth import fit

    roomy = fit.parse_spec(ROOMY)
    result = {"machines": [roomy.as_dict()], "placement": fit.place([roomy]).as_dict(),
              "tuning": {"night": {"rows": 4}, "infancy": {"beings": 4}, "teacher": {"limit": 0.15}}}
    plan = P.from_fit(result, "small-donor")
    assert plan["night_teacher"] == {"kind": "llama", "machine": "owner", "card": "5", "threads": 6}
    assert plan["tuning"]["night_teacher_limit"] == 0.15 and P.check(plan) == []
    assert P.card_pins(plan, {"owner"})["night-teacher"] == "5"
    overlay = P.cards_overlay(plan, {"owner"}, "pascal")["services"]["night-teacher"]
    assert "server-cuda" in overlay["image"] and overlay["environment"]["LLAMA_ARG_CPU_MOE"] == "1"
    machine = roomy.as_dict()
    on_cpu = P.set_night_teacher(plan, machine, None, "owner")
    assert on_cpu["night_teacher"]["card"] == "cpu" and "night-teacher" not in P.card_pins(on_cpu, {"owner"})
    off = P.set_night_teacher(plan, None, None)
    assert off["night_teacher"] == {"off": True} and P.night_teacher_here(off, {"owner"}) is None
    import pytest

    with pytest.raises(P.PlanError, match="beside the advisor"):
        P.set_night_teacher(plan, dict(machine, name="laptop"), 0, "owner")
    assert P.check(dict(plan, night_teacher={"kind": "remote"}))


def test_hbp_starts_it_beside_the_advisor_and_tells_the_life(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    import pytest

    pytest.importorskip("yaml")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_wiring
    from test_advisor import owner_cfg
    from test_hbp import hbp

    cfg, home = owner_cfg(tmp_path, monkeypatch)
    assert hbp.night_teacher_here(cfg) and "night-teacher" in hbp.role_profiles(cfg)
    assert hbp.NIGHT_TEACHER_PORT == nt.PORT
    env = hbp.life_env(cfg)
    assert env["HBP_NIGHT_TEACHER"] == (f"llama:http://night-teacher:{nt.PORT}#"
                                        "/srv/hbp/models/advisor/Qwen3.5-35B-A3B-Q4_K_M.gguf")
    deployed = test_wiring.render(cfg, home)
    service = deployed["services"]["night-teacher"]
    command = service["command"]
    assert command[0] == "/srv/hbp/models/advisor/Qwen3.5-35B-A3B-Q4_K_M.gguf"
    assert "--embeddings" in command and command[command.index("--pooling") + 1] == "none"
    assert command[command.index("--threads") + 1] == "6" and command[command.index("--port") + 1] == str(nt.PORT)
    assert list(service["networks"]) == ["advisor"] and service["read_only"] and service["cap_drop"] == ["ALL"]
    assert "advisor" in deployed["services"]["life"]["networks"]
    cfg["placement"]["night_teacher"] = {"off": True}
    assert not hbp.night_teacher_here(cfg) and "HBP_NIGHT_TEACHER" not in hbp.life_env(cfg)


def test_the_console_shows_where_it_runs_by_night():
    from brain.console import views

    status = {"plan": {"roles": {}, "night_teacher": {"kind": "llama", "machine": "owner", "card": "cpu", "threads": 6},
                       "tuning": {"night_teacher_limit": 0.12}},
              "fit_machines": [{"name": "owner", "source": "here", "cards": [], "counted": True}]}
    view = views.machines_view(status)
    assert view["machines"][0]["by_night"].startswith("by night, its teacher: the advisor's model on owner's CPU")
    assert "12%" in view["night_teacher"]["words"]
