"""A card's abilities by its compute capability, and the GTX 1080s as helpers.

The images' PyTorch (CUDA 13.2) carries code for Turing (7.5) and newer only, so a GeForce
GTX 1080 (Pascal, 6.1, 8 GB) cannot run them at all; and Pascal has no bf16 and slow fp16, so
it trains nothing. It serves inference: the senses' frozen encoders, the speech recogniser or
the household's small models, one at a time, in fp32, from the Pascal helpers' image (PyTorch
2.7.1, CUDA 12.6). Here, with no GPU (capabilities simulated as the other machine tests do):

* each card's abilities follow its capability: its architecture, image, precision, plan;
* a role a card cannot run is refused with why ("needs Turing or newer: this card is Pascal (6.1)");
* ``./hbp add`` and ``./hbp setup gpu`` place the helper roles on a 1080 and refuse the rest;
* ``./hbp`` builds and runs the Pascal image there, and only there;
* the helper roles fit an 8 GB card, by the models' sizes counted from their configurations and
  their working memory measured; two of them do not;
* ``./hbp status`` shows each machine's card, capability and what it runs.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hbp import REPO, _cfg, _run, hbp  # noqa: E402

from brain import machines  # noqa: E402

GTX1080 = {"host": "gtx1", "cores": 8, "memory_gib": 32.0,
           "gpus": [{"name": "NVIDIA GeForce GTX 1080", "memory_gib": 8.0, "unified": False, "capability": "6.1"}]}
RTX5080 = {"host": "pc16", "cores": 12, "memory_gib": 32.0,
           "gpus": [{"name": "NVIDIA GeForce RTX 5080", "memory_gib": 16.0, "unified": False, "capability": "12.0"}]}
PASCAL = "the teacher needs Turing or newer: this card is Pascal (6.1)"


def _join(tmp_path, name="gtx1"):
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    return registry.join_code(registry.add(name), "spark.lan:47475")


# ------------------------------------------------------------------ profiles by capability
def test_each_card_is_known_by_its_capability_not_only_its_memory():
    assert machines.describe_card((6, 1)) == "Pascal (6.1)"
    names = {cap: machines.architecture(cap) for cap in ((3, 7), (5, 2), (6, 1), (7, 0), (7, 5), (8, 6), (8, 7),
                                                         (8, 9), (9, 0), (12, 0), (12, 1))}
    assert names == {(3, 7): "Kepler", (5, 2): "Maxwell", (6, 1): "Pascal", (7, 0): "Volta", (7, 5): "Turing",
                     (8, 6): "Ampere", (8, 7): "Ampere", (8, 9): "Ada", (9, 0): "Hopper", (12, 0): "Blackwell",
                     (12, 1): "Blackwell"}
    assert machines.parse_capability("6.1") == (6, 1) and machines.parse_capability(" 12.0 ") == (12, 0)
    assert machines.parse_capability("[N/A]") is None and machines.parse_capability("") is None
    # The image each runs: the main one from Turing on (the Spark's GB10, 12.1, runs its sm_120
    # code), the helpers' for older cards, none for a card older than Maxwell.
    assert [machines.image_for(cap) for cap in ((6, 1), (5, 2), (7, 0), (7, 5), (8, 9), (12, 1), (3, 7))] == \
        ["pascal", "pascal", "pascal", "gpu", "gpu", "gpu", ""]
    # Its precision: fp32 where fp16 is slow (consumer Maxwell and Pascal), fp16 where it is not.
    assert [machines.inference_precision(cap) for cap in ((6, 1), (5, 2), (6, 0), (7, 5), (12, 0))] == \
        ["fp32", "fp32", "fp16", "fp16", "fp16"]
    assert not machines.has_bf16((7, 5)) and machines.has_bf16((8, 0))
    # The same memory, another plan: a 1080 is the helpers' plan whatever its memory says.
    assert machines.card_for(8.59, (6, 1)) == "8gb-pascal" == machines.card_for(11.8, (6, 1))
    assert machines.card_for(17.18, (12, 0)) == "16gb" == machines.card_for(16.0)       # as before without one
    assert machines.card_for(12.0, (3, 7)) == ""


def test_a_1080_serves_inference_only_and_a_5080_everything():
    pascal = machines.card_abilities((6, 1), 8.59)
    assert pascal["architecture"] == "Pascal" and pascal["image"] == "pascal" and pascal["card"] == "8gb-pascal"
    assert not pascal["trains"] and not pascal["bf16"] and pascal["precision"] == "fp32"
    # The advisor's layers too (docs/advisor.md): llama.cpp's CUDA 12 image, as the household's models.
    assert pascal["roles"] == ["features", "asr", "people", "advisor"] and set(pascal["refused"]) == {"teacher", "core"}
    blackwell = machines.card_abilities((12, 0), 17.18)
    assert blackwell["trains"] and blackwell["bf16"] and blackwell["image"] == "gpu" and blackwell["card"] == "16gb"
    assert set(blackwell["roles"]) == {"features", "asr", "people", "advisor", "teacher", "core"} and not blackwell["refused"]


def test_the_images_architectures_are_what_their_torch_carries():
    # The main image: Turing and newer only (CUDA 13 has no older code); the helpers' image:
    # Maxwell to Hopper, read from torch 2.7.1's own CUDAConfig.h (brain/machines.py IMAGES).
    assert min(machines.IMAGES["gpu"]["arches"]) == (7, 5) and machines.IMAGES["gpu"]["cuda"] == "13.2"
    assert (6, 0) in machines.IMAGES["pascal"]["arches"] and machines.IMAGES["pascal"]["torch"] == "torch==2.7.1"
    assert machines.runs("pascal", (6, 1)) and not machines.runs("gpu", (6, 1))       # sm_60's code runs on 6.1
    assert machines.runs("gpu", (12, 1)) and not machines.runs("pascal", (12, 0))
    if (torch.version.cuda or "").startswith("13.2"):
        # The main image's torch is the one installed here: its arch list, read from it.
        flags = torch._C._cuda_getArchFlags().split()
        assert flags == [f"sm_{a}{b}" for a, b in machines.IMAGES["gpu"]["arches"]]


# ------------------------------------------------------------------ refusals
def test_each_role_a_card_cannot_run_is_refused_with_why():
    assert machines.refusal("teacher", (6, 1)).startswith(PASCAL)
    assert "has code for 7.5 and newer only" in machines.refusal("teacher", (6, 1))
    assert machines.refusal("core", (6, 1)).startswith("a core shard needs Ampere or newer: this card is Pascal (6.1)")
    assert "bf16" in machines.refusal("core", (7, 5)) and "Turing (7.5)" in machines.refusal("core", (7, 5))
    assert machines.refusal("train", (6, 1)).startswith("training a sense needs Turing or newer")
    assert machines.refusal("train", (7, 5)) == ""            # a Turing region host trains as before
    for role in ("features", "encoders", "asr", "people"):
        assert machines.refusal(role, (6, 1)) == "", role
    assert "Kepler (3.7)" in machines.refusal("features", (3, 7))
    # A capability not known refuses nothing (an older driver's nvidia-smi, a test's machine).
    assert machines.refusal("teacher", None) == "" and machines.refusal("gateway", (6, 1)) == ""


def test_a_region_host_on_a_1080_measures_in_fp32_and_trains_nothing(monkeypatch):
    from brain.regionparallel.host import RegionHost
    from brain.regionparallel.runner import RegionError

    capability = {"now": (6, 1)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability["now"])
    cuda = SimpleNamespace(device=torch.device("cuda"))
    assert machines.host_dtype("cpu") == torch.float32
    assert machines.host_dtype(torch.device("cuda")) == torch.float32           # Pascal: fp16 is slow
    assert RegionHost._throughput_dtype(cuda) == torch.float32
    with pytest.raises(RegionError, match="needs Turing or newer: this card is Pascal"):
        RegionHost._assign(cuda, {"region": "vision", "cfg": {}}, {})
    capability["now"] = (12, 0)
    assert machines.host_dtype(torch.device("cuda")) == torch.float16
    assert RegionHost._throughput_dtype(cuda) == torch.bfloat16                  # as before on a card that trains
    assert RegionHost._throughput_dtype(SimpleNamespace(device=torch.device("cpu"))) == torch.float32


# ------------------------------------------------------------------ role placement on a 1080
def test_a_1080_is_offered_the_helper_roles_and_takes_the_senses_by_default():
    assert [role for role, _ in hbp.suggest_roles(GTX1080)] == ["encoders", "asr", "people", "gateway"]
    why = dict(hbp.suggest_roles(GTX1080))
    assert "fp32" in why["encoders"] and "Pascal (6.1)" in why["asr"] and "llama.cpp" in why["people"]
    assert hbp.choose_roles(GTX1080, [], yes=True) == ["encoders"]       # one helper role a card unless named
    assert hbp.card_of(GTX1080) == "8gb-pascal"
    assert "GTX 1080 (8 GB, Pascal (6.1))" in hbp.describe_resources(GTX1080)
    with pytest.raises(SystemExit) as refused:
        hbp.choose_roles(GTX1080, ["teacher", "core"], yes=True)
    said = str(refused.value)
    assert "cannot run teacher, core" in said and PASCAL in said and "Ampere" in said
    # A newer card is offered what it was before (no helper roles by default), and may name them.
    assert [role for role, _ in hbp.suggest_roles(RTX5080)] == ["encoders", "gateway"]
    assert hbp.choose_roles(RTX5080, ["asr"], yes=True) == ["asr"]


def test_add_sets_a_1080_up_as_a_helper_from_the_pascal_image(tmp_path, monkeypatch, capsys):
    join = _join(tmp_path)
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(GTX1080))
    monkeypatch.setattr(hbp, "has_nvidia", lambda docker: True)          # Docker has NVIDIA's runtime there
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--roles", "encoders", "--yes",
                   "--no-build")
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["gpu"]["card"] == "8gb-pascal" and cfg["gpu"]["features_join"] == join
    assert hbp.gpu_hosts(cfg) == ["features"] and hbp.role_profiles(cfg) == ["features"]
    assert hbp.image_tag(cfg) == "pascal" and hbp.images_for(cfg) == ["hbp:pascal"]
    assert hbp.compose_env(cfg, tmp_path / "hbp")["HBP_IMAGE"] == "hbp:pascal"
    out = capsys.readouterr().out
    assert "Pascal (6.1): the 8gb-pascal plan, inference only in fp32" in out and "580 branch" in out


def test_add_gives_the_second_1080_the_speech_recogniser(tmp_path, monkeypatch, capsys):
    join = _join(tmp_path, "gtx2")
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(GTX1080, host="gtx2"))
    monkeypatch.setattr(hbp, "has_nvidia", lambda docker: True)
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--roles", "asr", "--yes", "--no-build")
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["gpu"]["card"] == "8gb-pascal" and hbp.gpu_hosts(cfg) == ["asr"]
    assert hbp.role_profiles(cfg) == ["gpu"] and hbp.image_tag(cfg) == "pascal"
    assert hbp.compose_env(cfg, tmp_path / "hbp")["HBP_ASR_ARGS"] == ""            # Whisper turbo: its default
    assert "./hbp setup world --asr THIS_MACHINE" in capsys.readouterr().out


def test_two_helper_roles_on_one_1080_are_refused_with_the_numbers(tmp_path, monkeypatch):
    join = _join(tmp_path)
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(GTX1080))
    with pytest.raises(SystemExit) as refused:
        _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--roles", "encoders,asr", "--yes",
             "--no-build")
    said = str(refused.value)
    assert "encoders and asr do not fit this card together" in said and "GB usable" in said
    assert not (tmp_path / "hbp" / "hbp.json").exists()


def test_the_households_models_on_a_1080_are_run_by_the_deployment_once_placed_there(tmp_path, monkeypatch, capsys):
    """The household's models are the deployment's own service (people-models), run where the plan places them:
    ./hbp add --roles people on a 1080 says so, and asks nothing to be run by hand (no docker run line, no model
    file to fetch oneself, no mind to write on a card)."""
    join = _join(tmp_path)
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(GTX1080))
    code, ran = _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--roles", "people", "--yes",
                     "--no-build")
    assert code == 0 and not ran                                   # placed from the main machine, then run
    out = capsys.readouterr().out
    assert "docker run" not in out and "place people" in out and "570 or newer" in out
    assert "fetches the model" in out and "names it" in out
    assert not (tmp_path / "hbp" / "hbp.json").exists()           # no ./hbp setup gpu
    # On a card, its server is llama.cpp's own CUDA 12 image (code for Pascal), pinned by digest.
    overlay = hbp.placement_module().cards_overlay({"roles": {"people": {"machine": "gtx1", "card": "0"}}}, {"gtx1"},
                                                   "pascal")
    assert overlay["services"]["people-models"]["image"] == hbp.machines().ADVISOR_RUNTIME["images"]["server-cuda"]


def test_the_spark_refuses_to_enrol_a_1080_for_what_it_cannot_run(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w",
         "--no-build", "--cpu", "--owner-uid", "1000")
    with pytest.raises(SystemExit, match=re.escape("gtx1's 8gb-pascal card cannot run what was named: " + PASCAL)):
        _run(tmp_path, monkeypatch, "--dry-run", "add", "gtx1", "--card", "8gb-pascal", "--roles", "teacher")
    assert "gtx1" not in hbp.load_machines(tmp_path / "hbp")
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "gtx1", "--card", "8gb-pascal", "--roles", "encoders")
    assert code == 0 and hbp.load_machines(tmp_path / "hbp")["gtx1"]["card"] == "8gb-pascal"
    assert "not the teacher, so the Spark's preset" in capsys.readouterr().out      # the preset does not follow it


# ------------------------------------------------------------------ ./hbp setup gpu
def _smi(monkeypatch, *gpus):
    monkeypatch.setattr(hbp, "_nvidia_gpus", lambda: [dict(g) for g in gpus])


def test_setup_gpu_on_a_1080_takes_the_helpers_plan_by_itself(tmp_path, monkeypatch, capsys):
    _smi(monkeypatch, GTX1080["gpus"][0])
    code, _ = _run(tmp_path, monkeypatch, "setup", "gpu", "--yes", "--no-build", "--gpu", "--owner-uid", "1000")
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["gpu"]["card"] == "8gb-pascal" and hbp.image_tag(cfg) == "pascal"
    out = capsys.readouterr().out
    assert "NVIDIA GeForce GTX 1080, Pascal (6.1): the 8gb-pascal plan" in out and "pascal images" in out


def test_setup_gpu_refuses_what_a_1080_cannot_run_and_saves_nothing(tmp_path, monkeypatch):
    for words, said in ((["--card", "8gb-pascal", "--hosts", "teacher"], PASCAL),
                        (["--card", "8gb-pascal", "--core-join", "brain1.x"], "a core shard needs Ampere or newer"),
                        (["--card", "32gb"], "--card 8gb-pascal")):
        _smi(monkeypatch, *([GTX1080["gpus"][0]] if words[1] == "32gb" else []))     # else judged by its plan
        with pytest.raises(SystemExit) as refused:
            _run(tmp_path, monkeypatch, "setup", "gpu", "--yes", "--no-build", "--gpu", "--owner-uid", "1000", *words)
        assert said in str(refused.value) and "nothing was saved" in str(refused.value), words
        assert not (tmp_path / "hbp" / "hbp.json").exists()
    # The life on a 1080 (one machine for everything) without the RAM to hold it there: refused, for
    # its bf16 (with the RAM it lives in RAM: tests/test_cpu_life.py).
    _smi(monkeypatch, GTX1080["gpus"][0])
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(GTX1080, memory_gib=16.0))
    with pytest.raises(SystemExit, match="the life needs Ampere or newer: this card is Pascal"):
        _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--no-build", "--gpu", "--owner-uid", "1000",
             "--owner-name", "Kari", "--anchors", "")


def test_setup_gpu_on_a_newer_card_is_as_before(tmp_path, monkeypatch):
    _smi(monkeypatch, RTX5080["gpus"][0])
    code, _ = _run(tmp_path, monkeypatch, "setup", "gpu", "--yes", "--no-build", "--gpu", "--owner-uid", "1000")
    cfg = hbp.load(tmp_path / "hbp")
    assert code == 0 and cfg["gpu"]["card"] == "" and hbp.gpu_card(cfg) == "12gb" and hbp.image_tag(cfg) == "gpu"


def test_nvidia_smi_says_the_capability_and_an_older_driver_is_still_read(monkeypatch):
    asked = []

    def smi(command, **_):
        asked.append(command[1])
        if "compute_cap" in command[1] and len(asked) == 1 and monkeypatch.old_driver:
            return subprocess.CompletedProcess(command, 2, "", 'Field "compute_cap" is not a valid field to query.')
        rows = "NVIDIA GeForce GTX 1080, 8192, 6.1\nNVIDIA GB10, [N/A], 12.1\n"
        if "compute_cap" not in command[1]:
            rows = "NVIDIA GeForce GTX 1080, 8192\n"
        return subprocess.CompletedProcess(command, 0, rows, "")

    monkeypatch.setattr(hbp.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hbp.subprocess, "run", smi)
    monkeypatch.old_driver = False
    gpus = hbp._nvidia_gpus()
    assert gpus[0] == {"name": "NVIDIA GeForce GTX 1080", "memory_gib": 8.0, "unified": False, "capability": "6.1"}
    assert gpus[1]["unified"] and gpus[1]["capability"] == "12.1"
    asked.clear()
    monkeypatch.old_driver = True
    gpus = hbp._nvidia_gpus()
    assert len(asked) == 2 and gpus == [{"name": "NVIDIA GeForce GTX 1080", "memory_gib": 8.0, "unified": False,
                                         "capability": ""}]


# ------------------------------------------------------------------ the Pascal image
def test_hbp_builds_the_pascal_image_there_and_only_there(monkeypatch):
    monkeypatch.setattr(hbp, "bundle", lambda repo, dest, dirty=False: "c0ffee")
    pascal = _cfg("gpu", gpu={"card": "8gb-pascal"})
    docker = hbp.Docker(dry=True)
    hbp.build(pascal, docker, ["gpu"])
    build = next(c for c in docker.ran if c[:2] == ["docker", "build"])
    assert build[build.index("-t") + 1] == "hbp:pascal-next"
    assert {"VARIANT=pascal", "TORCH_SPEC=torch==2.7.1", "TORCH_INDEX="} <= set(build)        # PyPI's 2.7.1
    for cfg in (_cfg("gpu", gpu={"card": "32gb"}), _cfg("gpu"), _cfg("gpu", variant="cpu", gpu={"card": "8gb-pascal"})):
        docker = hbp.Docker(dry=True)
        hbp.build(cfg, docker, ["gpu"])
        build = next(c for c in docker.ran if c[:2] == ["docker", "build"])
        assert not any(w.startswith("TORCH_SPEC=") for w in build) and "VARIANT=pascal" not in build
    # Its GPU is reserved as on any GPU PC, and the hosts run from it.
    assert "compose.gpu.yaml" in [p.name for p in hbp.compose_files(pascal)]
    assert hbp.image_tag(_cfg("world", "gpu", gpu={"card": "16gb"})) == "gpu"


def test_the_dockerfile_builds_the_pascal_variant_for_inference_only():
    text = (REPO / "deploy" / "container" / "Dockerfile").read_text()
    # The torch chosen stays (a requirement wanting another fails the build), bitsandbytes only
    # in the main image, and the Pascal image checks its torch has Pascal code and transformers
    # keeps it on.
    assert "> /opt/hbp/torch-constraint.txt" in text
    assert "pip install -c /opt/hbp/torch-constraint.txt -r /tmp/rest.txt" in text
    assert 'if [ "$VARIANT" = gpu ]; then pip install -c /opt/hbp/torch-constraint.txt bitsandbytes' in text
    pascal = text[text.index('if [ "$VARIANT" = pascal ]'):]
    assert "_cuda_getArchFlags" in pascal and 'startswith("sm_6")' in pascal and "is_torch_available" in pascal
    assert "pascal  the helpers' image" in text and "580 branch" in text


def test_the_pascal_machines_are_wired_with_their_image(tmp_path):
    pytest.importorskip("yaml")
    import test_wiring

    for gpu in ({"card": "8gb-pascal", "features_join": "hbp1.features"}, {"card": "8gb-pascal", "hosts": "asr"}):
        deployed = test_wiring.render(test_wiring._cfg("gpu", gpu=gpu), tmp_path / gpu.get("hosts", "features"))
        hosts = {name: s for name, s in deployed["services"].items() if name in ("features", "teacher", "asr")}
        assert list(hosts) == [gpu.get("hosts", "features")]
        for service in hosts.values():
            assert service["image"] == "hbp:pascal"
            assert service["deploy"]["resources"]["reservations"]["devices"][0]["driver"] == "nvidia"


# ------------------------------------------------------------------ what fits on 8 GB
def test_the_models_sizes_are_counted_from_their_configurations():
    import transformers

    def count(config):
        name, shape = config
        model_class = getattr(transformers, name)
        config_class = getattr(transformers, name.replace("ForConditionalGeneration", "Config")
                               .replace("ForXVector", "Config").replace("ForCausalLM", "Config").replace("Model", "Config"))
        with torch.device("meta"):
            model = model_class(config_class(**shape))
        encoder = model.model.encoder if hasattr(getattr(model, "model", None), "encoder") else model
        return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in encoder.parameters())

    for name, info in machines.FROZEN.items():
        whole, encoder = count(info["config"])
        assert encoder == info["parameters"], name
        assert whole == info.get("whole", info["parameters"]), name
    whole, _ = count(machines.HOUSEHOLD["config"])
    assert whole == machines.HOUSEHOLD["parameters"]
    # The household's cache, exact from its shape (fp16 keys and values).
    shape = machines.HOUSEHOLD["config"][1]
    assert machines.HOUSEHOLD["kv_bytes_per_token"] == \
        shape["num_hidden_layers"] * 2 * shape["num_key_value_heads"] * shape["head_dim"] * 2


def test_one_helper_role_fits_a_1080_and_two_do_not():
    usable = 8.0 * (1 - machines.CARD_HEADROOM)
    need = {}
    for hosts in (["features"], ["asr"], ["people"]):
        fits, need[hosts[0]], room = machines.card_fits("8gb-pascal", hosts)
        assert fits and room == pytest.approx(usable), hosts
    # The measured sizes: spark-max's senses 6.0 GB, Whisper turbo with four uploads 5.7, the
    # household's four people 4.0, each with its CUDA context.
    assert need == {"features": pytest.approx(6.01, abs=0.01), "asr": pytest.approx(5.72, abs=0.01),
                    "people": pytest.approx(4.03, abs=0.01)}
    for hosts in (["features", "asr"], ["asr", "people"], ["features", "people"]):
        assert not machines.card_fits("8gb-pascal", hosts)[0], hosts
    # Whisper large-v3 whole in fp32 does not fit even for one upload: the helpers serve turbo.
    assert machines.frozen_gb("openai/whisper-large-v3", whole=True, precision="fp32") + machines.CUDA_CONTEXT_GB > usable
    assert machines.GPU_PCS["8gb-pascal"]["asr"] == "openai/whisper-large-v3-turbo"
    # fp32 is what a 1080 runs them in: every part of the plan says so.
    assert all("(fp32)" in what or "CUDA context" in part or "llama.cpp" in what
               for part, _, what in machines.card_plan("8gb-pascal", ["features", "asr"]))
    # The fp16 plans' allowances are not under what was measured (in fp32, twice fp16's bytes).
    for name, info in machines.FROZEN.items():
        for measured in (info.get("fp32_working_gb"), info.get("fp32_whole_working_gb")):
            if measured is not None:
                assert measured <= 2 * info["working_gb"], name


def test_what_the_1080s_take_off_the_32gb_and_16gb_pcs():
    with_senses = machines.card_fits("32gb")[1]
    teacher_alone = machines.card_fits("32gb", ["teacher"])[1]
    assert with_senses - teacher_alone == pytest.approx(4.9, abs=0.05)              # DINOv2-L, Whisper, WavLM
    with_asr = machines.card_fits("16gb")[1]
    world_alone = machines.card_fits("16gb", [])[1]
    assert with_asr - world_alone == pytest.approx(5.2, abs=0.05)                   # Whisper large-v3 whole
    # With the recogniser on a 1080 the world PC renders at high quality (12 GB), which it could not beside it.
    assert world_alone - machines.WORLD_GB["medium"] + machines.WORLD_GB["high"] <= 16.0 * (1 - machines.CARD_HEADROOM)
    assert with_asr - machines.WORLD_GB["medium"] + machines.WORLD_GB["high"] > 16.0 * (1 - machines.CARD_HEADROOM)


def test_the_plans_numbers_are_the_code_s():
    from world import asr_host

    assert machines.ASR_AT_ONCE == asr_host.MAX_UPLOADS
    household = json.loads((REPO / "world" / "household.json").read_text())
    assert machines.HOUSEHOLD["people"] == len(household["household"])
    assert "qwen3-1.7b" in (REPO / "docs" / "setup.md").read_text().lower()
    assert hbp.CARDS == tuple(machines.GPU_PCS) and machines.PRESET_FOR_CARD["8gb-pascal"] == "spark-max"
    assert set(machines.GPU_PCS["8gb-pascal"]["hosts"]) <= set(machines.HOSTS)


# ------------------------------------------------------------------ ./hbp status and check
def test_status_shows_each_machines_card_capability_and_roles(tmp_path, monkeypatch, capsys):
    hbp.save_machines(tmp_path, {"gtx1": {"roles": ["encoders"], "card": "8gb-pascal"},
                                 "gtx2": {"roles": ["asr"], "card": "8gb-pascal"}})
    rows = [{"name": "gtx1", "connected": True, "revoked": False,
             "capabilities": {"gpus": [{"name": "NVIDIA GeForce GTX 1080", "memory": 8 * 2**30,
                                        "compute_capability": "6.1"}]},
             "feature_host": ["vision", "hearing"]}]
    lines = hbp.machines_lines(rows, hbp.load_machines(tmp_path))
    gtx1 = next(line for line in lines if line.strip().startswith("gtx1"))
    assert "connected" in gtx1 and "card 8gb-pascal (inference only)" in gtx1
    assert "NVIDIA GeForce GTX 1080 8 GB Pascal (6.1)" in gtx1 and "feature host" in gtx1
    gtx2 = next(line for line in lines if line.strip().startswith("gtx2"))
    assert "for the world PC" in gtx2 and "speech recogniser" in gtx2
    # On the 1080 itself: its card, its plan, its image and what it runs.
    _smi(monkeypatch, GTX1080["gpus"][0])
    cfg = _cfg("gpu", gpu={"card": "8gb-pascal", "hosts": "asr"})
    said = "\n".join(hbp.card_status_lines(cfg, {}))
    assert "Its card: NVIDIA GeForce GTX 1080, 8 GB, Pascal (6.1): the 8gb-pascal plan, inference only in fp32" in said
    assert "plan 8gb-pascal, image hbp:pascal, running: asr" in said
    assert hbp.card_status_lines(_cfg("spark"), {}) == []


def test_check_says_whether_the_card_runs_its_image_and_hosts(monkeypatch):
    _smi(monkeypatch, GTX1080["gpus"][0])
    monkeypatch.setattr(hbp, "card_memory_gb", lambda: 8.59)
    for gpu, ok, said in (({"card": "8gb-pascal"}, True, "runs hbp:pascal and features"),
                          ({"card": "32gb"}, False, "hbp:gpu has no code for it; " + PASCAL)):
        report = hbp.Report()
        hbp.check_card(_cfg("gpu", gpu=gpu), report)
        rows = {name: (state, detail) for name, state, detail in report.rows}
        state, detail = rows[f"GPU architecture ({gpu['card']})"]
        assert state == ("ok" if ok else "FAIL") and said in detail and "Pascal (6.1)" in detail, detail
        assert rows[f"GPU plan ({gpu['card']})"][0] == ("ok" if ok else "FAIL")
