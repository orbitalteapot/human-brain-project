"""./hbp fit: which brain fits the machines there are (brain/growth/fit.py, docs/hardware.md).

No GPU and no Docker: the machines are simulated as ./hbp sees them (what nvidia-smi and
/proc/meminfo say, what an enrolled machine reported, what the owner describes with --with),
and the sizes are counted on the meta device, as the life's container counts them. Held here:

* the owner's real machines (a DGX Spark, a 32 GB and a 16 GB GPU PC, two GTX 1080s): the
  life and its core on the Spark, the teacher and the world on the PCs, the 1080s as
  helpers, inference only; spark-max the largest that fits;
* "what if": one 16 GB card alone (nothing that understands language fits, said plainly),
  one 32 GB card alone, two Sparks (a core shard, a larger grown brain), a rented H100 (a
  training trip);
* a living brain that grew into a second Spark and lost it: it trains part of itself a night,
  and nothing offers to make it smaller;
* --apply writes only what it says, and nothing without a yes; --json is stable;
* the night's budget on a machine the owner describes is the one the night measures;
* what runs on the host (./hbp) imports no torch.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from brain.growth import budget as B
from brain.growth import fit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hbp import _run, hbp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOW = 1_800_000_000.0

#: The owner's machines as ./hbp finds them: the Spark here (nvidia-smi says [N/A] for its
#: unified memory), and four enrolled PCs as they last reported.
SPARK = {"host": "spark", "cores": 20, "memory_gib": 119.7,
         "gpus": [{"name": "NVIDIA GB10", "memory_gib": 119.7, "unified": True, "capability": "12.1"}]}
PCS = {
    "pc32": {"memory_gib": 64.0, "cores": 16,
             "gpus": [{"name": "NVIDIA GeForce RTX 5090", "memory_gib": 31.8, "capability": "12.0"}]},
    "pc16": {"memory_gib": 32.0, "cores": 12,
             "gpus": [{"name": "NVIDIA GeForce RTX 5080", "memory_gib": 15.9, "capability": "12.0"}]},
    "gtx1080-a": {"memory_gib": 16.0, "cores": 8,
                  "gpus": [{"name": "NVIDIA GeForce GTX 1080", "memory_gib": 8.0, "capability": "6.1"}]},
    "gtx1080-b": {"memory_gib": 16.0, "cores": 8,
                  "gpus": [{"name": "NVIDIA GeForce GTX 1080", "memory_gib": 8.0, "capability": "6.1"}]},
}


def real_set():
    """The Spark here and the four PCs, each as it reported an hour ago."""
    here = fit.from_resources("spark", SPARK, source="here")
    enrolled = [fit.from_resources(name, res, source="enrolled", reported=NOW - 3600, online=True)
                for name, res in PCS.items()]
    return here, enrolled


def answer(adds=(), removes=(), checkpoint=None, optimizer="8bit", enrolled_too=()):
    """What ./hbp fit answers for the real set (and ``enrolled_too``) with these changes:
    (machines, placement, sizes)."""
    here, enrolled = real_set()
    machines = fit.inventory(here, enrolled + list(enrolled_too), adds, removes)
    placement = fit.place(machines)
    request = json.loads(json.dumps(fit.request(machines, placement, optimizer=optimizer)))   # as sent
    return machines, placement, fit.sizes(request, checkpoint=checkpoint)


def rows(sizes):
    return {r["preset"]: r for r in sizes["rows"]}


@pytest.fixture(scope="module")
def owners():
    """The owner's real set, counted once (the first count measures every preset's FLOPs)."""
    return answer()


# ------------------------------------------------------------------ the machines
def test_specs_name_the_machines_the_owner_means():
    spark = fit.parse_spec("spark")
    assert spark.kind == "spark" and spark.memory == 128e9 and spark.capability == (12, 1)
    card = fit.parse_spec("gpu:32gb")
    assert card.kind == "gpu" and card.device == 32 * 2**30 and card.capability is None and card.name == "gpu-32gb"
    assert fit.parse_spec("gpu:32gb:8.9").capability == (8, 9)
    old = fit.parse_spec("1080")
    assert old.helper_only() and old.capability == (6, 1) and old.plan() == "8gb-pascal"
    assert "Turing" in old.can("teacher") and "Ampere" in old.can("core") and not old.can("senses")
    rented = fit.parse_spec("cloud:h100-80gb")
    assert rented.kind == "cloud" and rented.capability == (9, 0) and rented.name == "cloud-h100-80gb"
    assert fit.parse_spec("cpu:64gb").kind == "cpu"
    named = fit.parse_spec("worldpc=5080")
    assert named.name == "worldpc" and named.capability == (12, 0)
    assert fit.parse_spec("spark", taken=["spark"]).name == "spark-2"
    for bad in ("tpu:v5", "gpu", "gpu:lots", "gpu:32gb:fast", "spark:2", "cpu:big"):
        with pytest.raises(ValueError, match="--with"):
            fit.parse_spec(bad)


def test_with_and_without_change_the_machines_and_an_unknown_name_is_said():
    here, enrolled = real_set()
    names = [m.name for m in fit.inventory(here, enrolled, ["spark"], ["gtx1080-b"])]
    assert names == ["spark", "pc32", "pc16", "gtx1080-a", "spark-2"]
    assert [m.name for m in fit.inventory(here, enrolled, ["gpu:16gb"], ["all"])] == ["gpu-16gb"]
    assert "spark" not in [m.name for m in fit.inventory(here, enrolled, [], ["this"])]
    with pytest.raises(ValueError, match="no such machine.*these are: spark, pc32"):
        fit.inventory(here, enrolled, [], ["gpu-pc"])
    # A machine that never reported is listed and not counted; --with NAME=SPEC describes it.
    absent = fit.Machine(name="worldpc", kind="gpu", memory=0.0, source="enrolled", counted=False,
                         why="it has not reported what it has")
    listed = fit.inventory(here, enrolled + [absent])
    assert not next(m for m in listed if m.name == "worldpc").counted
    assert fit.report_words(listed[-1]).startswith("absent")
    described = fit.inventory(here, enrolled + [absent], ["worldpc=5080"])
    assert next(m for m in described if m.name == "worldpc").counted


def test_each_report_says_how_old_it_is():
    here, enrolled = real_set()
    assert fit.report_words(here, NOW) == "this machine, now"
    assert fit.report_words(enrolled[0], NOW) == "reported 60 min ago"
    gone = dataclasses.replace(enrolled[0], online=False, reported=NOW - 3 * 86400)
    assert fit.report_words(gone, NOW) == "not reporting now (last report 3 days ago)"
    assert fit.report_words(fit.parse_spec("spark"), NOW) == "as you describe it (--with)"
    assert "--card 32gb" in fit.report_words(fit.from_card_plan("pc32", "32gb"), NOW)


# ------------------------------------------------------------------ the owner's real set
def test_the_owners_machines_give_spark_max_with_the_1080s_as_helpers(owners):
    machines, placement, sizes = owners
    assert placement.core == "spark" and not placement.trip and not placement.shards
    roles = placement.roles
    assert roles["spark"] == ["life"]
    assert "teacher" in roles["pc32"] and "world" in roles["pc16"]
    # The 1080s: one helper role each, inference only; never the teacher, the life or a core shard.
    assert roles["gtx1080-a"] == ["senses"] and roles["gtx1080-b"] == ["asr"]
    assert all(placement.loads[name]["fits"] for name in ("pc32", "pc16", "gtx1080-a", "gtx1080-b"))
    assert placement.loads["gtx1080-a"]["plan"] == "8gb-pascal"
    assert not placement.on_core and placement.phones == ["people"]
    # The advisor (docs/advisor.md) is not put on the Spark, which holds only what is trained.
    assert set(placement.unplaced) == {"advisor"} and "only what is trained" in placement.unplaced["advisor"]
    table = rows(sizes)
    assert sizes["largest"] == "spark-max"
    assert table["spark-max"]["fits"] and table["spark-max"]["night"]["mode"] == "whole"
    assert table["spark-max"]["language"] and table["spark-donor"]["language"] and not table["32gb"]["language"]
    # spark-max fits whole with little to spare at night: recommended, and the roomier one named.
    assert sizes["language_fits"] and sizes["recommended"] == "spark-max" and not sizes["recommended_roomy"]
    assert sizes["roomier"] == "spark-donor" and table["spark-donor"]["headroom"]
    assert sizes["grown"]["from"] == "spark-max" and sizes["grown"]["trainable"] >= table["spark-max"]["trainable"]
    assert "-chat" not in " ".join(table) and "cpu" not in table           # the twins and the plumbing preset
    text = "\n".join(fit.result_lines({"machines": [m.as_dict() for m in machines],
                                       "placement": placement.as_dict(), "sizes": sizes}, NOW))
    assert "gtx1080-a  the senses' frozen encoders" in text and "inference only" in text
    assert "largest that fits" in text and "yes: Qwen3.5-4B-Base's layers" in text
    assert "no: grown from nothing" in text


def test_without_the_8bit_optimizer_spark_max_no_longer_trains_whole_and_spark_donor_does(owners):
    _, _, sizes = answer(optimizer="plain")
    table = rows(sizes)
    assert table["spark-max"]["lives"] and not table["spark-max"]["fits"]
    assert table["spark-max"]["night"]["mode"] in ("partial", "rest")
    assert "spark alone holds" in table["spark-max"]["night"]["reason"]
    assert table["spark-donor"]["fits"] and sizes["largest"] != "spark-max"
    assert table["spark-max"]["optimizer"] == "AdamW (fp32 state)"


# ------------------------------------------------------------------ what if
def test_one_16gb_card_alone_holds_a_language_brain_by_day_once_its_helpers_move(owners):
    """docs/local-test-report.md, issue 5: fit said small-donor needs 34 GB by day of a 16 GB card and that
    nothing that understands language fits; 24 GB of that were the teacher, the world, the senses and the
    speech recogniser it put on the brain's card. Before a size is rejected they move: the teacher is left out,
    the recogniser and the world go to the machine's CPU, as the owner's PC ran small-donor."""
    machines, placement, sizes = answer(["pc=cpu:31gb+5080"], ["all"])
    assert placement.core == "pc"
    assert set(placement.on_core) == {"teacher", "world", "senses", "asr"}          # as placed, before any brain
    table = rows(sizes)
    donor = table["small-donor"]
    assert donor["lives"] and donor["day_gb"] <= donor["device_gb"] and donor["ram_fits"]
    assert [(m["part"], m["to"]) for m in donor["moved"]] == [("teacher", "out"), ("asr", "cpu"), ("world", "cpu")]
    assert set(donor["neighbours_gb"]) == {"the senses' frozen encoders"}         # the senses stay beside it
    text = "\n".join(fit.verdict_lines({"sizes": sizes}))
    assert "Nothing that understands language fits" not in text
    assert "Understands language and lives here by day: small-donor" in text
    # The recommended brain fits whole, and the placement shown and written follows what it moved.
    best = table[sizes["recommended"]]
    assert best["fits"] and best["day_gb"] <= best["device_gb"]
    result = {"machines": [m.as_dict() for m in machines], "placement": placement.as_dict(), "sizes": sizes}
    shown = fit.chosen_placement(result)
    assert not set(shown["on_core"]) & {m["part"] for m in best["moved"]}
    from brain import placement as P

    plan = P.from_fit(result, "small-donor", "")
    assert plan["roles"]["teacher"] is None and plan["roles"]["world"]["card"] == "cpu"
    assert plan["roles"]["asr"]["card"] == "cpu" and plan["roles"]["senses"]["machine"] == "pc"


def test_one_32gb_card_alone(owners):
    machines, placement, sizes = answer(["pc=gpu:32gb:12.0"], ["all"])
    assert placement.core == "pc" and "world" in placement.on_core
    table = rows(sizes)
    # With its helpers moved off the card (no RAM is known, so it is not counted), a donor fits whole.
    assert sizes["language_fits"] and table[sizes["recommended"]]["language"]
    assert table[sizes["largest"]]["trainable"] > table["6gb"]["trainable"]
    assert not table["spark-donor"]["fits"] and not table["spark-max"]["lives"]
    # More card than the 16 GB one: a larger size fits.
    _, _, small = answer(["gpu:16gb:12.0"], ["all"])
    fitting = [r["trainable"] for r in small["rows"] if r["fits"]]
    assert table[sizes["largest"]]["trainable"] > max(fitting, default=0)


def test_two_sparks_train_across_their_cable_and_grow_further(owners):
    _, alone, one = owners
    machines, placement, sizes = answer(["spark"])
    assert placement.shards == ["spark-2"] and placement.roles["spark-2"] == ["shard"]
    max_row = rows(sizes)["spark-max"]
    assert max_row["fits"] and max_row["night"]["mode"] == "across"
    assert sizes["recommended"] == "spark-max"                     # room to spare across the two
    assert sizes["grown"]["trainable"] > one["grown"]["trainable"]


def test_a_rented_h100_is_a_training_trip(owners):
    """One H100: its teacher (at most 30% of the card) and the senses' encoders share it with the brain,
    counted. One machine with two: the brain spans both (its teacher and senses beside its last stage),
    spark-max trains whole across them and grows further than on one."""
    machines, placement, sizes = answer(["cloud:h100-80gb"])
    assert placement.trip and placement.core == "cloud-h100-80gb"
    assert placement.roles["cloud-h100-80gb"] == ["trip"] and placement.roles["spark"] == []
    assert any("./hbp trip out" in note for note in placement.notes)
    table = rows(sizes)
    beside = table["spark-max"]["neighbours_gb"]
    assert any("the trip's teacher" in k for k in beside) and any("senses" in k for k in beside)
    _, two, both = answer(["cloud:h100-80gb*2"])
    assert two.trip and two.cards["cloud-h100-80gb-x2"]["1"] == ["brain", "teacher", "senses"]
    whole = rows(both)
    assert whole["spark-max"]["fits"] and whole["spark-max"]["night"]["mode"] == "across"
    assert both["largest"] == "spark-max" and not whole["spark-max"]["neighbours_gb"]
    assert both["grown"]["trainable"] > 1.5 * sizes["grown"]["trainable"]      # room on both cards
    assert whole["spark-max"]["spare_gb"] > table["spark-max"]["spare_gb"] + 20


def test_cards_that_cannot_train_leave_no_core():
    placement = fit.place([fit.parse_spec("1080"), fit.parse_spec("gpu-2=1080")])
    assert placement.core is None and "Ampere" in placement.why
    request = fit.request([], placement)
    assert fit.sizes(request)["rows"] == []
    # A machine without a GPU holds the brain in its RAM, on its CPU (brain/compute.py): the
    # senses, the recogniser, the household's models and the advisor on its CPU too, the teacher nowhere.
    office = fit.place([fit.parse_spec("office=cpu:64gb")])
    assert office.core == "office" and office.path == "cpu" and not office.brain_card
    assert set(office.cpu_roles["office"]) == {"world", "senses", "asr", "people", "advisor"}
    assert set(office.unplaced) == {"teacher"}


# ------------------------------------------------------------------ a living brain
@pytest.fixture()
def grown_brain(tmp_path):
    """A spark-max life that grew into a second Spark: 24 workspace layers, a checkpoint and its
    config sidecar (nothing else is read), and the rotation of its partial nights at layer 5."""
    from brain.config import write_config_sidecar

    path = tmp_path / "life.pt"
    path.write_bytes(b"")
    write_config_sidecar(dataclasses.replace(fit.new_life("spark-max"), transformer_layers=24), path)
    path.with_name(path.name + ".rotation.json").write_text(json.dumps({"next": 5, "total": 24}))
    return path


def test_a_brain_too_big_after_a_machine_goes_trains_less_and_is_never_shrunk(owners, grown_brain):
    second = fit.from_resources("spark-2", SPARK, source="enrolled", reported=NOW, online=True)
    _, _, both = answer(checkpoint=grown_brain, enrolled_too=[second])
    assert both["brain"]["night"]["mode"] == "across" and both["brain"]["layers"] == 24
    _, _, alone = answer([], ["spark-2"], checkpoint=grown_brain, enrolled_too=[second])
    brain = alone["brain"]
    assert brain["trainable"] == both["brain"]["trainable"] and brain["layers"] == 24   # whole
    assert brain["lives"]
    night = brain["night"]
    assert night["mode"] == "partial" and night["layers"][0] == 5                       # where it stood
    assert 0 < len(night["layers"]) < 24 and night["every"] == -(-24 // len(night["layers"]))
    # Beside its whole language (speech's 32 inherited layers, reading's 4) not one workspace layer
    # fits one Spark: its language's layers take turns too, so it never rests.
    assert night["language_total"] == 36 and 0 < len(night["language"]) < 36, night["reason"]
    assert "its language's layers take turns too" in night["reason"]
    assert night["language_every"] == -(-36 // len(night["language"]))
    assert brain["grow"] is None                                    # growth waits
    text = "\n".join(fit.brain_lines(brain))
    assert "never cut down" in text and "every layer trains once in" in text
    assert "growth waits" in text
    for word in ("shrink", "smaller", "prune", "fewer layers"):
        assert word not in text.lower(), word
    assert not any(word in json.dumps(brain).lower() for word in ("shrink", "smaller"))


# ------------------------------------------------------------------ ./hbp fit
def _counted(monkeypatch):
    """./hbp's counting, in this process (the containers' command, without them)."""
    monkeypatch.setattr(hbp, "fit_count", lambda cfg, home, docker, request, checkpoint="":
                        (fit.sizes(json.loads(json.dumps(request))), ""))
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(SPARK))


def _spark_settings(tmp_path, monkeypatch, preset="spark-donor"):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "pc16",
         "--no-build", "--cpu", "--owner-uid", "1000", "--preset", preset)
    stamp = "2027-01-15T10:00:00"
    hbp.save_machines(tmp_path / "hbp", {name: {"roles": [], "reported": dict(res, at=stamp)}
                                         for name, res in PCS.items()})


def test_hbp_fit_reads_the_enrolled_machines_and_says_what_fits(tmp_path, monkeypatch, capsys, owners):
    _counted(monkeypatch)
    _spark_settings(tmp_path, monkeypatch)
    capsys.readouterr()
    code, ran = _run(tmp_path, monkeypatch, "fit")
    out = capsys.readouterr().out
    assert code == 0
    assert "Machines:" in out and "reported" in out and "pc32" in out
    assert "Where each part runs:" in out and "gtx1080-b" in out
    assert "Brain sizes on spark" in out and "spark-max" in out and "largest that fits" in out
    assert "./hbp fit --apply would set (spark-max): spark.preset spark-donor -> spark-max" in out
    assert "on gtx1080-a: ./hbp setup gpu --serves spark-max --hosts features" in out
    assert all(c[:3] == ["docker", "network", "ls"] for c in ran)   # nothing else asked of Docker
    # The world PC named in the settings is pc16, enrolled: not listed twice.
    assert out.count("\n  pc16 ") == 2


def test_apply_writes_only_what_it_says_and_nothing_without_a_yes(tmp_path, monkeypatch, capsys, owners):
    _counted(monkeypatch)
    _spark_settings(tmp_path, monkeypatch)
    before = json.loads((tmp_path / "hbp" / "hbp.json").read_text())
    capsys.readouterr()
    _run(tmp_path, monkeypatch, "fit", "--apply", "--preset", "spark-max")           # no terminal, no --yes
    assert json.loads((tmp_path / "hbp" / "hbp.json").read_text()) == before
    assert "Nothing changed" in capsys.readouterr().out
    code, _ = _run(tmp_path, monkeypatch, "fit", "--apply", "--preset", "spark-max", "--yes", "--json")
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert code == 0 and result["apply"]["applied"]
    assert result["apply"]["changes"] == [{"setting": "spark.preset", "from": "spark-donor", "to": "spark-max",
                                           "why": "the brain a new life is made as (./hbp setup spark --preset)"}]
    assert "spark.preset: spark-donor -> spark-max" in captured.err
    after = json.loads((tmp_path / "hbp" / "hbp.json").read_text())
    changed = {(section, key) for section in after if isinstance(after[section], dict)
               for key in after[section] if after[section][key] != before.get(section, {}).get(key)}
    changed |= {(section, None) for section in after if not isinstance(after[section], dict)
                and after[section] != before.get(section)}
    assert changed == {("spark", "preset")}
    # What the other machines would run is said, never run.
    assert any(c.startswith("on gtx1080-a: ./hbp setup gpu --serves spark-max --hosts features")
               for c in result["apply"]["commands"])
    with pytest.raises(SystemExit, match="--preset nonsense"):
        _run(tmp_path, monkeypatch, "fit", "--apply", "--preset", "nonsense")
    # A "what if" without this machine (or a trip) changes nothing of this machine's settings.
    for what_if in (["--without", "all", "--with", "gpu:32gb:12.0"], ["--with", "cloud:h100-80gb"]):
        _run(tmp_path, monkeypatch, "fit", "--apply", "--yes", "--json", *what_if)
        result = json.loads(capsys.readouterr().out)
        assert not result["apply"]["changes"] and not result["apply"]["applied"]
        assert json.loads((tmp_path / "hbp" / "hbp.json").read_text()) == after


def test_apply_never_changes_a_living_brains_size(tmp_path, monkeypatch, capsys, owners, grown_brain):
    _counted(monkeypatch)
    monkeypatch.setattr(hbp, "fit_count", lambda cfg, home, docker, request, checkpoint="":
                        (fit.sizes(json.loads(json.dumps(request)), checkpoint=grown_brain), ""))
    _spark_settings(tmp_path, monkeypatch)
    before = (tmp_path / "hbp" / "hbp.json").read_text()
    capsys.readouterr()
    code, _ = _run(tmp_path, monkeypatch, "fit", "--apply", "--yes")
    out = capsys.readouterr().out
    assert code == 0 and (tmp_path / "hbp" / "hbp.json").read_text() == before
    assert "The living brain" in out and "keeps its size" in out and "never cut down" in out


def test_json_is_stable(tmp_path, monkeypatch, capsys, owners):
    _counted(monkeypatch)
    _spark_settings(tmp_path, monkeypatch)
    capsys.readouterr()
    _run(tmp_path, monkeypatch, "fit", "--json", "--with", "spark")
    first = capsys.readouterr().out
    _run(tmp_path, monkeypatch, "fit", "--json", "--with", "spark")
    assert capsys.readouterr().out == first
    result = json.loads(first)
    assert result["schema"] == fit.SCHEMA == "hbp-fit/1"
    assert set(result) == {"schema", "machines", "placement", "sizes", "sizes_why", "apply"}
    assert set(result["apply"]) == {"preset", "changes", "commands", "applied"}
    assert {"rows", "largest", "recommended", "grown", "brain", "language_fits",
            "smallest_language"} <= set(result["sizes"])
    row = result["sizes"]["rows"][0]
    assert {"preset", "trainable", "language", "donor", "day_gb", "night_gb", "fits", "lives",
            "headroom", "night"} <= set(row)
    assert {"mode", "layers", "total", "reason", "every"} <= set(row["night"])
    assert first == json.dumps(result, indent=2, sort_keys=True) + "\n"


def test_status_keeps_what_each_machine_reported_for_fit(tmp_path, monkeypatch):
    home = tmp_path / "hbp"
    hbp.save_machines(home, {"pc32": {"roles": ["teacher"]}, "phone": {"roles": ["aux"]}})
    rows = [{"name": "pc32", "connected": True, "capabilities": {
        "cpu_cores": 16, "memory": {"total": 64 * 2**30},
        "gpus": [{"kind": "cuda", "name": "RTX 5090", "memory": 32 * 2**30, "compute_capability": "12.0"}]}},
            {"name": "stranger", "connected": True, "capabilities": {"gpus": []}}]
    listed = hbp.remember_reports(home, rows, now=NOW)
    saved = listed["pc32"]["reported"]
    assert saved["gpus"][0]["capability"] == "12.0" and saved["gpus"][0]["memory_gib"] == pytest.approx(32)
    assert "stranger" not in listed and "reported" not in listed["phone"]
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    machines = {m.name: m for m in hbp.fit_enrolled(cfg, home, None, fit)}
    assert machines["pc32"].counted and machines["pc32"].capability == (12, 0)
    assert machines["pc32"].reported == pytest.approx(NOW)
    assert not machines["phone"].counted and "has not reported" in machines["phone"].why


# ------------------------------------------------------------------ the budget and the host
def test_a_planned_machine_is_budgeted_as_the_night_measures_it(monkeypatch, tmp_path):
    cfg = fit.new_life("16gb")
    card = {"name": "a card", "total": 32 * 2**30, "free": None, "unified": False, "gpu": True}
    monkeypatch.setattr(B, "device_memory", lambda device: dict(card))
    measured = B.measure_config(cfg, "cpu", life_copy=True, optimizer="AdamW8bit")
    planned = B.measure_config(cfg, memory=B.planned_memory("a card", card["total"], gpu=True, unified=False),
                               life_copy=True, optimizer="AdamW8bit")
    assert planned.for_state == pytest.approx(measured.for_state) and planned.state == pytest.approx(measured.state)
    # A planned card is a card even where this process runs among the Spark's containers; and so is a
    # card this process finds there with memory of its own (a PC's: docs/local-test-report.md, issue 3).
    sign = tmp_path / "life.env"
    sign.write_text("")
    monkeypatch.setattr(B, "CONTAINER_SIGN", sign)
    assert not B.on_the_spark({"gpu": True, "unified": False}) and B.on_the_spark({"gpu": False})
    planned_card = B.planned_memory("a card", 32 * 2**30, gpu=True, unified=False, neighbours={"the world": 6e9})
    assert not B.on_the_spark(planned_card)
    assert B.neighbours(planned_card) == {"the world": 6e9}
    assert B.on_the_spark(B.planned_memory("spark", 128e9, gpu=True, unified=True))


def test_what_runs_on_the_host_imports_no_torch():
    block = "import sys\nfor name in ('torch', 'numpy', 'tokenizers', 'transformers'):\n    sys.modules[name] = None\n"
    code = block + (
        "from brain.growth import fit\n"
        "here = fit.parse_spec('spark')\n"
        "machines = fit.inventory(here, [fit.parse_spec('pc32=5090'), fit.parse_spec('1080')], ['spark'])\n"
        "placement = fit.place(machines)\n"
        "print('\\n'.join(fit.placement_lines(machines, placement)))\n"
        "print(fit.dumps(fit.request(machines, placement)))\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "the teacher" in done.stdout and '"core"' in done.stdout


def test_a_new_card_beside_old_ones_is_the_brains_and_the_old_cards_take_the_rest():
    """A 5080 put in the Xeon PC beside its 1080 and 1070: the brain is on the 5080, alone; the world, the
    senses and the recogniser go to the older cards, where each fits, not onto the brain's card, which
    left the older cards idle and the brain a third of its card. The plan names the 5080's own index,
    whatever nvidia-smi numbers it."""
    from brain import placement as PL

    for spec, brain_index in (("xeon=cpu:128gb+5080+1080+1070:12x2.7avx", "0"),
                              ("xeon=cpu:128gb+1070+1080+5080:12x2.7avx", "2")):
        xeon = fit.parse_spec(spec)
        placed = fit.place([xeon]).as_dict()
        on_cards = placed["cards"].get("xeon") or {}
        old = {i for i, c in enumerate(xeon.cards) if "GTX" in c.name}
        moved = {part for index, parts in on_cards.items() if int(index) in old for part in parts}
        # One helper a Pascal card: the world and the senses take the two; the recogniser, the smallest
        # (2.7 GB in fp16 there), is the one left beside the brain.
        assert {"world", "senses"} <= moved, on_cards
        assert set(placed["on_core"]) <= {"asr", "teacher"}, placed["on_core"]
        assert all(load["fits"] for key, load in placed["loads"].items() if key.startswith("xeon:"))
        plan = PL.from_fit({"placement": placed, "machines": [xeon.as_dict()]}, "small-donor")
        assert plan["brain"]["card"] == brain_index and plan["brain"]["mode"] == "resident"
        assert {plan["roles"][p]["card"] for p in ("world", "senses")} <= {str(i) for i in old}


def test_a_one_card_pc_still_shares_its_card_as_before():
    """Its parts share the brain's card, as before; the card is named now (the card way fills ``cards``)."""
    pc = fit.parse_spec("pc=gpu:32gb:8.9")
    placed = fit.place([pc]).as_dict()
    assert placed["cards"]["pc"] == {"0": ["brain"]} and {"world", "senses"} <= set(placed["on_core"])


# ------------------------------------------------------------------ the senses, both ways, several cards
def test_the_senses_are_counted_where_they_run():
    """A live moment's senses (one new frame, a 2 s window of sound) on the old Xeon's CPU take most of a
    second of it and come after their deadline; on the brain's own card the same card does both in turn;
    on another machine's card the moment waits for them, at most the deadline, over the network."""
    from brain.growth import speed

    xeon = fit.parse_spec("xeon=cpu:128gb+1080+1070:12x2.7avx")
    on_cpu = speed.senses_cost({"vision": "cpu", "hearing": "cpu"}, xeon.cpu)
    assert 0.6 < on_cpu["seconds"] < 1.2 and on_cpu["adds"] == on_cpu["seconds"] and on_cpu["late"]
    assert on_cpu["serial"] and on_cpu["precision"] == {"vision": "fp32", "hearing": "fp32"}
    small = speed.senses_cost({"vision": "cpu", "hearing": "cpu"}, xeon.cpu, image_size=224)
    assert small["each"]["vision"] < on_cpu["each"]["vision"] / 3 and small["each"]["hearing"] == on_cpu["each"]["hearing"]
    pascal = fit._card_info(xeon.cards[0])
    own = speed.senses_cost({"vision": "brain_card", "hearing": "brain_card"}, xeon.cpu, pascal)
    assert own["precision"]["vision"] == "fp32" and own["adds"] == own["seconds"] < on_cpu["seconds"] / 5
    laptop = fit._card_info(fit.parse_spec("2060").cards[0])
    away = speed.senses_cost({"vision": "other", "hearing": "other"}, None, laptop)
    assert away["precision"]["vision"] == "fp16" and not away["serial"]
    assert away["adds"] == pytest.approx(away["seconds"] + speed.LAN_SECONDS, abs=1e-3)
    assert away["adds"] <= speed.LIVE_DEADLINE and not away["late"]
    slow = speed.senses_cost({"vision": "other", "hearing": "other"}, None, laptop, live_ms=400.0)
    assert slow["adds"] == speed.LIVE_DEADLINE and slow["late"]
    # Counted in a moment: the brain's own figure kept beside it; a night step waits for its features.
    brain = speed.estimate_for("small-donor", None, "offload", xeon.cpu, dict(pascal), 0.0)
    moment, night = brain.moment, brain.night_window
    counted = speed.with_senses(brain, on_cpu)
    assert counted.brain_moment == moment and counted.moment == pytest.approx(moment + on_cpu["adds"])
    assert counted.night_window == pytest.approx(night + on_cpu["night"]) and counted.as_dict()["senses"]["late"]
    assert speed.with_senses(speed.estimate_for("small-donor", None, "offload", xeon.cpu, dict(pascal), 0.0),
                             away).night_window == pytest.approx(night + away["night"])
    assert away["night"] < on_cpu["night"] / 10
    # The placement says where they are, and that they are counted, and that a standby keeps them.
    placed = fit.place([xeon])
    site = fit.senses_site([xeon], placed)
    assert site["sites"] == {"vision": "cpu", "hearing": "cpu"} and site["standby"]["on"]
    assert any("counted in the speeds" in n for n in placed.notes) and any("standby" in n for n in placed.notes)
    with_laptop = [xeon, fit.parse_spec("laptop=2060")]
    moved = fit.place(with_laptop)
    assert "senses" in moved.cards.get("laptop", {}).get("0", []), moved.cards
    assert fit.senses_site(with_laptop, moved)["sites"]["vision"] == "other"


def test_a_modern_card_with_ram_counts_both_ways_and_the_plan_follows_the_one_recommended():
    """A 5090 in a PC with 128 GB: its card trains the brain, and its RAM could hold it with its heaviest
    layers on that card. Both ways are placed and counted; a brain that understands language is
    recommended over one grown from nothing, then the faster; the placement plan follows that way."""
    from brain import placement as PL

    gamer = fit.parse_spec("gamer=cpu:128gb+5090:16x4.5avx2")
    placed = fit.place([gamer])
    assert placed.path == "card" and set(placed.alternatives) == {"offload"}
    offload = placed.alternatives["offload"]
    assert offload["path"] == "offload" and offload["brain_card"] == "gamer:0"
    # The world and the senses share the 5090 beside its layers; the heavy parts do not.
    assert set(offload["cards"]["gamer"]["0"]) == {"brain", "world", "senses"}
    request = json.loads(json.dumps(fit.request([gamer], placed)))
    assert request["alternatives"]["offload"]["path"] == "offload"
    assert request["alternatives"]["offload"]["brain_card"]["memory"] < gamer.cards[0].memory
    assert offload["advisor"] and "advisor" not in offload["unplaced"]                 # 128 GB: room beside it
    # In 64 GB held in RAM the brain needs the advisor's 22 GB: that way leaves it out, and says so.
    small = fit.place([fit.parse_spec("gamer=cpu:64gb+5080:16x4.5avx2")])
    assert "advisor" in small.alternatives["offload"]["unplaced"] and small.advisor
    # A cheap old card is the brain's alone: nothing shares a 1080.
    old = fit.place([fit.parse_spec("xeon=cpu:128gb+1080+1070:12x2.7avx")])
    assert old.cards["xeon"]["0"] == ["brain"] and not old.alternatives

    def way(preset, language, moment):
        row = {"preset": preset, "trainable_b": 1.0, "language": language, "fits": True, "lives": True,
               "language_words": "yes" if language else "no", "night": {"mode": "whole"}, "trainable": 1,
               "speed": {"moment": moment}}
        return {"rows": [row], "recommended": preset, "largest": preset, "language_fits": language}

    chosen, why = fit.choose_path({"card": way("32gb", False, 0.03), "offload": way("spark-donor", True, 0.3)})
    assert chosen == "offload" and "understands language" in why
    chosen, why = fit.choose_path({"card": way("small-donor", True, 0.05), "offload": way("spark-donor", True, 0.3)})
    assert chosen == "card" and "faster" in why
    nothing = {"rows": [], "recommended": None, "largest": None, "language_fits": False}
    assert fit.choose_path({"card": nothing, "offload": way("small-donor", True, 0.5)})[0] == "offload"
    # A 5080 with 64 GB: nothing that understands language trains whole either way, but in its RAM
    # small-donor lives by day, its nights training it in turn: language over a grown 6gb on the card.
    in_ram = way("16gb", False, 0.76)
    in_ram["rows"].append(dict(in_ram["rows"][0], preset="small-donor", language=True, fits=False,
                               night={"mode": "partial", "layers": [0, 1, 2], "total": 12}, speed={"moment": 0.22}))
    chosen, why = fit.choose_path({"card": way("6gb", False, 0.02), "offload": in_ram})
    assert chosen == "offload" and "small-donor understands language" in why and "in turn" in why
    assert fit.path_pick(in_ram)["preset"] == "small-donor"
    # Language both ways: whole nights over nights in turn, before speed.
    on_card = way("small-donor", True, 0.13)
    on_card["rows"][0].update(fits=False, night={"mode": "partial", "layers": [0], "total": 12})
    on_card["recommended"] = None
    chosen, why = fit.choose_path({"card": on_card, "offload": way("small-donor", True, 0.2)})
    assert chosen == "offload" and "trains whole every night" in why
    result = {"machines": [gamer.as_dict()], "placement": placed.as_dict(), "sizes": {"chosen_path": "offload"}}
    plan = PL.from_fit(result, "spark-donor")
    assert plan["brain"]["mode"] == "offload" and plan["brain"]["card"] == "0" and plan["pace"] == "lockstep"
    assert plan["roles"]["world"]["card"] == "0" and plan["roles"]["asr"]["card"] == "cpu"
    assert fit.chosen_placement(result)["path"] == "offload"
    result["sizes"]["chosen_path"] = "card"
    assert PL.from_fit(result, "32gb")["brain"]["mode"] == "resident" and fit.chosen_placement(result)["path"] == "card"
    assert PL.from_fit(result, "small-donor", "offload")["brain"]["mode"] == "offload"     # the owner's --path


def test_both_ways_counted_on_a_5090_the_language_brain_resident_once_its_helpers_move(monkeypatch):
    """Counted both ways. Resident on the 5090, small-donor fits whole once the parts beside it move off the card
    (the teacher left out, the recogniser and the world on the CPU: docs/local-test-report.md, issue 5); in its
    128 GB of RAM, its layers on the card, it fits too. Resident is faster: fit recommends it, says why, and what
    the RAM way would hold."""
    monkeypatch.setattr(fit, "presets", lambda kind, in_ram=False: ["small-donor", "24gb"])
    gamer = fit.parse_spec("gamer=cpu:128gb+5090:16x4.5avx2")
    placed = fit.place([gamer])
    sized = fit.sizes(json.loads(json.dumps(fit.request([gamer], placed))))
    assert sized["chosen_path"] == "card" and sized["recommended"] == "small-donor"
    row = rows(sized)["small-donor"]
    assert row["fits"] and row["path"] == "card" and {m["part"] for m in row["moved"]} >= {"teacher"}
    assert row["ram_fits"] and row["ram_gb"] <= row["ram_of_gb"]
    assert sized["paths"]["offload"]["recommended"]["preset"] == "small-donor"
    result = {"schema": fit.SCHEMA, "machines": [gamer.as_dict()], "placement": placed.as_dict(), "sizes": sized}
    text = "\n".join(fit.result_lines(result))
    assert "Counted both ways" in text and "For small-donor to fit here:" in text


def test_what_fit_applies_measures_and_says_to_run_follows_the_way_it_recommends():
    """Fit counts a modern card both ways and recommends one; the cards --measure leaves to the world, the
    advisor it times and the hosts it says to run on the other machines are that way's (or the owner's
    --path), never the card way's just because it is the result's own placement."""
    card_way = {"path": "card", "core": "pc", "cards": {"pc": {"0": ["brain", "world"]}},
                "advisor": {"machine": "pc", "card": "0"},
                "alternatives": {"offload": {"path": "offload", "core": "pc", "brain_card": "pc:0",
                                             "cards": {"pc": {"0": ["brain"], "1": ["world", "senses"]}},
                                             "advisor": {"machine": "pc", "card": "cpu"}}}}
    result = {"machines": [{"name": "pc", "source": "here", "counted": True}], "placement": card_way,
              "sizes": {"chosen_path": "offload"}}
    assert hbp.taken_cards(result) == {"1": ["world", "senses"]}                     # the way it recommends
    assert hbp.fit_way(result)["advisor"] == {"machine": "pc", "card": "cpu"}
    assert hbp.fit_way(result) is card_way["alternatives"]["offload"]               # a measured card lands there
    assert fit.chosen_placement(result)["cards"] == hbp.fit_way(result)["cards"]     # as it prints it
    result["sizes"]["chosen_path"] = "card"
    assert hbp.taken_cards(result) == {"0": ["world"]} and hbp.fit_way(result) is card_way
    assert hbp.taken_cards(result, "offload") == {"1": ["world", "senses"]}          # the owner's --path


def test_a_rented_machine_of_several_cards_gives_the_brain_room_on_every_card():
    """cloud:h100-80gb*2 is one machine with two H100s: the brain spans both (a stage a card), the teacher
    and the senses beside its last stage. On one card they share the brain's. Two rented machines of one
    card each do not train one brain: said plainly. More cards buy room for the brain itself."""
    one, two, three = (fit.parse_spec(f"cloud:h100-80gb{'' if n == 1 else f'*{n}'}") for n in (1, 2, 3))
    assert [len(m.cards) for m in (one, two, three)] == [1, 2, 3] and two.name == "cloud-h100-80gb-x2"
    with pytest.raises(ValueError):
        fit.parse_spec("cloud:h100-80gb*0")
    placed = {n: fit.place([m]) for n, m in ((1, one), (2, two), (3, three))}
    assert placed[2].cards["cloud-h100-80gb-x2"] == {"0": ["brain"], "1": ["brain", "teacher", "senses"]}
    assert placed[3].cards["cloud-h100-80gb-x3"]["2"] == ["brain", "teacher", "senses"]
    assert any("every card gives the brain itself room" in note for note in placed[3].notes)
    assert any("shares it with its teacher" in note for note in placed[1].notes)
    assert not any("adds little" in note or "on one card" in note for note in placed[3].notes)
    request = fit.request([three], placed[3])
    assert [c["index"] for c in request["brain_cards"]] == [1, 2]
    assert request["brain_cards"][-1]["helpers_gb"]["teacher"] > 0 and not request["brain_cards"][0]["helpers_gb"]
    assert [c["link"] for c in request["span"]] == ["", "nvlink", "nvlink"]
    cfg = dataclasses.replace(fit.new_life("small-donor"))
    beside = fit._trip_neighbours(cfg, one)
    assert sum(beside.values()) > 0.3 * one.card.memory and not fit._trip_neighbours(cfg, two)
    apart = fit.place([fit.parse_spec("a=cloud:h100-80gb"), fit.parse_spec("b=cloud:h100-80gb")])
    assert any("no fast link joins two rented machines" in note for note in apart.notes)


def test_the_card_way_places_every_part_card_by_card_across_the_machines():
    """The owner's machines: a 5080 PC that trains the brain on its card, the Xeon with a 1080 and a
    1070 and 128 GB, the laptop's 2060. The card way places each part on a card of its own across all
    of them, by memory (never more than a card holds), names each card's parts, uses the 1070, and puts
    the advisor in the RAM with the most room: the Xeon's."""
    listed = [fit.parse_spec(s) for s in ("xeon=cpu:128gb+1080+1070:12x2.7avx", "laptop=2060",
                                         "orbital=cpu:32gb+5080:12x3.7avx2")]
    placement = fit.place(listed)
    assert placement.core == "orbital" and placement.path == "card"
    assert placement.cards["orbital"] == {"0": ["brain"]}
    assert placement.cards["xeon"].keys() == {"0", "1"}                 # both of the Xeon's cards used
    placed = {part: f"{m}:{i}" for m, by in placement.cards.items() for i, parts in by.items() for part in parts}
    assert placed["world"].startswith("xeon:") and "senses" in placed and "asr" in placed
    assert placement.loads and all(load["fits"] for load in placement.loads.values())
    assert set(placement.loads) == {f"{m}:{i}" for m, by in placement.cards.items() for i in by if m != "orbital"}
    assert "teacher" not in placement.roles.get("laptop", []) and "teacher" in placement.unplaced
    assert placement.advisor["machine"] == "xeon" and placement.advisor["speed"]
    assert "advisor" not in placement.unplaced
    # Never a compute-only card for the world.
    rented = fit.place([fit.parse_spec("pc=cpu:64gb+5090+p40")])
    assert rented.cards["pc"].get("1", []) != ["world"] and "world" not in rented.cards["pc"].get("1", [])


def test_a_living_brain_that_is_full_is_told_what_would_let_it_grow():
    """No size caps it: when nothing more fits these machines fit says so, what would let it grow, what
    its nights grew where they were needed, and what the last night said when it was full."""
    brain = {"checkpoint": "life.pt", "trainable_b": 8.17, "layers": 16, "hidden": 9216, "language_words": "yes",
             "lives": True, "day_gb": 41.0, "device_gb": 80.0,
             "night": {"mode": "whole", "words": "trains the whole brain", "reason": "it fits"}, "grow": None,
             "next": "about 3 GB more for its training state: add a card of 3 GB or more beside H100",
             "grown_regions": ["cerebellum.passive_world_model: 96 to 128 units"],
             "full": {"wanted": [{"part": "cerebellum", "asks": "deepen"}], "why": "it does not fit",
                      "next": "about 3 GB more"}}
    lines = fit.brain_lines(brain)
    assert any("room to grow: none on these machines (no size caps it" in line for line in lines)
    assert any(line.strip().startswith("next: about 3 GB") and "resumes by itself" in line for line in lines)
    assert any("grown at night where it was needed: cerebellum" in line for line in lines)
    assert any("full: the last night could not grow its cerebellum (deepen)" in line for line in lines)


# ------------------------------------------------------------------ little memory
def _alone(spec):
    machines = fit.inventory(None, [], [spec], [])
    placement = fit.place(machines)
    sizes = fit.sizes(json.loads(json.dumps(fit.request(machines, placement)))) if placement.core else None
    result = {"machines": [m.as_dict() for m in machines], "placement": placement.as_dict(), "sizes": sizes}
    return placement, sizes, result


@pytest.fixture(scope="module")
def small_pcs():
    """Each small PC alone, counted once: 8 GB and 16 GB without a GPU, 16 GB with a 6 GB Turing card (a 2060,
    which cannot train the brain) and with a 4 GB Ampere laptop card, the owner's 64 GB with a 16 GB laptop card,
    and the same as Docker Desktop saw it (31 GB)."""
    return {spec: _alone(spec) for spec in ("pc=cpu:8gb", "pc=cpu:16gb", "pc=cpu:16gb+2060",
                                            "pc=cpu:16gb+3050-laptop", "pc=cpu:64gb+5080", "pc=cpu:31gb+5080")}


def _never_over(placement, sizes, result):
    """Never more than a machine or a card holds: the brain recommended fits by day where it is held (its RAM
    counted beside a card), and the plan fit writes puts the advisor only where the RAM holds it."""
    if not sizes or not sizes.get("recommended"):
        return
    row = rows(sizes)[sizes["recommended"]]
    assert row["lives"] and row["day_gb"] <= row["device_gb"], row["preset"]
    if row.get("ram_gb") is not None:
        assert row["ram_gb"] <= row["ram_of_gb"]
    shown = fit.chosen_placement(result)
    if shown.get("advisor"):
        assert fit.plans.advisor_gb() + fit.ADVISOR_SPARE_GB <= result["machines"][0]["memory"] / fit.GB


def test_a_small_pc_gets_the_largest_brain_that_fits_and_leaves_out_what_does_not(small_pcs):
    """docs/local-test-report.md, issues 5 and 15, and the owner's "must work on any PC, even one with little
    memory". Each machine gets a place for the life (never "nothing trains the brain"), the largest brain that
    fits it (the small presets and the cpu one counted too), the optional parts that do not fit left out with
    why, and never more than it holds."""
    for spec, (placement, sizes, result) in small_pcs.items():
        assert placement.core == "pc", spec
        _never_over(placement, sizes, result)
        # The advisor's 22 GB: the same room check with a card or without (on 31 GB without a card it was put
        # beside everything else); not on any of these.
        assert "advisor" in placement.unplaced and not placement.advisor or spec == "pc=cpu:64gb+5080", spec
    # 8 GB, no GPU: nothing lives, and fit says what the least of them needs.
    placement, sizes, result = small_pcs["pc=cpu:8gb"]
    assert placement.path == "cpu" and sizes["recommended"] is None
    text = "\n".join(fit.verdict_lines({"sizes": sizes}))
    assert "No preset lives on these machines. The one that needs least, cpu" in text
    # 16 GB, no GPU, and 16 GB with a 2060: the plumbing preset fits whole; its senses are grown (no feature
    # host), and the household's models are left out (the people speak from their templates).
    for spec in ("pc=cpu:16gb", "pc=cpu:16gb+2060", "pc=cpu:16gb+3050-laptop"):
        placement, sizes, result = small_pcs[spec]
        assert sizes["recommended"] == "cpu" and rows(sizes)["cpu"]["fits"], spec
        moved = {(m["part"], m["to"]) for m in sizes["moved"]}
        assert ("people", "out") in moved and ("senses", "out") in moved, spec
        shown = fit.chosen_placement(result)
        assert "people" in shown["unplaced"] and "templates" in shown["unplaced"]["people"]
        assert "people" not in (shown["cpu_roles"].get("pc") or [])
    assert small_pcs["pc=cpu:16gb+2060"][0].path == "offload"                # the 2060 computes its layers
    assert small_pcs["pc=cpu:16gb+3050-laptop"][1]["chosen_path"] in ("offload", "cpu")   # 4 GB holds no brain
    # The owner's PC as Docker Desktop saw it (31 GB): a brain resident on the card fits whole, its helpers moved
    # off it; small-donor lives there by day, with the senses beside it, as the owner ran it.
    placement, sizes, result = small_pcs["pc=cpu:31gb+5080"]
    assert sizes["chosen_path"] == "card" and rows(sizes)[sizes["recommended"]]["fits"]
    donor = rows(sizes)["small-donor"]
    assert donor["lives"] and "the senses' frozen encoders" in donor["neighbours_gb"]
    # With 64 GB: small-donor, the language brain, fits whole.
    placement, sizes, result = small_pcs["pc=cpu:64gb+5080"]
    assert sizes["recommended"] == "small-donor" and rows(sizes)["small-donor"]["fits"]
    assert sizes["language_fits"]


def test_fit_counts_on_one_thread_and_measures_each_config_once(monkeypatch):
    """docs/local-test-report.md, issue 10: the count stalled for minutes where it could use every core. It is
    counted on one thread, and the FLOPs of a config measured once for both ways it is counted (in RAM in fp32
    with plain AdamW, on a card in bf16)."""
    import torch

    from brain import compute, modalities

    seen = []
    real = fit._sizes
    monkeypatch.setattr(fit, "_sizes", lambda req, checkpoint=None: seen.append(torch.get_num_threads()) or {})
    before = torch.get_num_threads()
    fit.sizes({})
    assert seen == [fit.COUNT_THREADS] == [1] and torch.get_num_threads() == before
    monkeypatch.setattr(fit, "_sizes", real)
    cfg = fit.new_life("16gb")
    in_ram = compute.adapt(cfg, "cpu", {"bf16": False})
    assert modalities._counted_as(json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)) == \
        modalities._counted_as(json.dumps(dataclasses.asdict(in_ram), sort_keys=True, default=str))
    assert hbp.FIT_THREADS == 1
