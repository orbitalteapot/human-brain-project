"""CI's shards (``scripts/ci_shards.py``, ``.github/workflows/ci.yml``): every test file runs in
exactly one shard of one job, the files that run Godot in the Godot job, the shards balanced by
the files' timings, and the workflow asks for the shards the script deals."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

_spec = importlib.util.spec_from_file_location("ci_shards", ROOT / "scripts" / "ci_shards.py")
ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci)


def test_every_test_file_runs_in_exactly_one_shard():
    for of, godot_of in ((1, 1), (4, 2), (5, 3)):
        assert ci.check(of, godot_of) == []
    main, godot = ci.split_sets(ci.test_files())
    assert "tests/test_ci_shards.py" in main and not set(main) & set(godot)
    assert sorted(main + godot) == ci.test_files()


def test_the_files_that_run_godot_go_to_the_godot_job():
    _, godot = ci.split_sets(ci.test_files())
    for name in ("tests/test_realistic_world.py", "tests/test_life_in_godot.py", "tests/test_research_visit.py",
                 "tests/test_research_protocols.py", "tests/test_houses.py"):
        assert name in godot, name
    for name in ("tests/test_research_record.py", "tests/test_world_server.py", "tests/test_hbp.py",
                 "tests/test_security_welfare_pause.py"):
        assert name not in godot, name
    # A file that says it skips without Godot runs where Godot is (a second reading of the
    # same thing: a full run without Godot skipped tests in these files and no others).
    says = re.compile(r"no Godot 4\.3\+ binary|no Godot binary|needs a Godot|rendering needs a Godot")
    for name in ci.test_files():
        if name != "tests/test_ci_shards.py" and says.search((ROOT / name).read_text(encoding="utf-8")):
            assert name in godot, name
    assert "tests/test_research_replay.py" in godot                # its GODOT is test_research_visit's


def test_shards_are_dealt_longest_first_to_the_lightest_and_the_same_every_time():
    seconds = {"a": 10.0, "b": 7.0, "c": 6.0, "d": 3.0, "e": 2.0}
    # a -> 1st (10); b -> 2nd (7); c -> 2nd (13); d -> 1st (13); e -> 1st, the lower on a tie (15).
    assert ci.deal(list(seconds), seconds, 2) == [["a", "d", "e"], ["b", "c"]]
    assert ci.deal(list(reversed(list(seconds))), seconds, 2) == [["a", "d", "e"], ["b", "c"]]
    # A file with no timing yet counts as the median of the rest, and is placed all the same.
    assert ci.deal(["a", "b", "new"], {"a": 10.0, "b": 2.0}, 2) == [["a"], ["b", "new"]]
    assert ci.deal(["x"], {}, 3) == [["x"], [], []]
    with pytest.raises(ValueError):
        ci.shard(5, 4)


def test_the_committed_timings_balance_the_suite():
    seconds = ci.read_durations()
    main, godot = ci.split_sets(ci.test_files())
    assert len(set(seconds) & set(main)) >= 0.9 * len(main)        # refreshed with the suite
    shards = ci.deal(main, seconds, 4)
    times = [sum(seconds.get(name, 0.0) for name in names) for names in shards]
    assert max(times) - min(times) <= max(max(seconds.values()), 0.1 * sum(times))


def test_timings_are_read_from_junit_reports(tmp_path):
    report = tmp_path / "report.xml"
    report.write_text('<?xml version="1.0"?><testsuites><testsuite name="pytest">'
                      '<testcase classname="tests.test_a" name="t1" time="1.5"/>'
                      '<testcase classname="tests.test_a.TestThings" name="t2" time="2.0"/>'
                      '<testcase classname="tests.test_b" name="t3[x]" time="0.25"><skipped/></testcase>'
                      '<testcase classname="conftest" name="odd" time="9"/>'
                      '</testsuite></testsuites>')
    assert ci.junit_seconds([report]) == {"tests/test_a.py": 3.5, "tests/test_b.py": 0.25}


@pytest.mark.skipif(not WORKFLOW.exists(), reason="the workflow is committed on its own (.github/workflows/ci.yml)")
def test_the_workflow_asks_for_the_shards_the_script_deals():
    yaml = pytest.importorskip("yaml")
    flow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = flow.get("on", flow.get(True))                     # YAML 1.1 reads a bare "on" as true
    assert {"push", "pull_request", "workflow_dispatch"} <= set(triggers)
    assert flow["env"]["OMP_NUM_THREADS"] == "1"
    text = WORKFLOW.read_text(encoding="utf-8")
    for job, flag in (("tests", ""), ("godot", "--godot ")):
        matrix = flow["jobs"][job]["strategy"]["matrix"]["shard"]
        assert matrix == list(range(1, len(matrix) + 1)), job
        assert f"scripts/ci_shards.py {flag}--shard ${{{{ matrix.shard }}}} --of {len(matrix)}" in text, job
    godot = json.dumps(flow["jobs"]["godot"])
    assert "get_godot.py --version 4.4.1" in godot and "xvfb-run" in godot
    docker = flow["jobs"]["docker"]
    assert docker["if"] == "github.event_name == 'workflow_dispatch'"
    assert "HBP_DOCKER_TESTS" in json.dumps(docker)
    for job in flow["jobs"].values():
        uses = [step.get("uses", "") for step in job["steps"]]
        python = [step for step in job["steps"] if step.get("uses", "").startswith("actions/setup-python")]
        assert python and python[0]["with"]["python-version"] == "3.13" and python[0]["with"]["cache"] == "pip", uses
    assert re.search(r"--index-url https://download\.pytorch\.org/whl/cpu", text)
