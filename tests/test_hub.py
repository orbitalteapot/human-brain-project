"""Every pretrained model is read from the machine's cache, and only the fetch downloads.

The being is kept isolated: the frozen senses (DINOv2, Whisper), the teacher, its
tokenizer and the donor load with the hub offline, and a model that is not cached fails
with ``NotFetched``, which names ``scripts/fetch_models.py``. No connection is opened,
even with the hub switched back online around the load.

The senses' fingerprints are taken in fp32, before the cast for the device, so a GPU
host in fp16 and a CPU host in fp32 serve one function and the coordinator takes both.
"""

from __future__ import annotations

import importlib.util
import socket
import sys
from pathlib import Path

import pytest
import torch

from brain import hub
from brain.regions import frozen

ROOT = Path(__file__).resolve().parents[1]
ABSENT = "hbp-tests/not-a-cached-model"


@pytest.fixture
def no_network(monkeypatch):
    """Sockets refuse, and the hub is online again: only the loads' own offline switch
    can keep them on this machine."""
    import huggingface_hub  # noqa: F401 — imported before the network goes
    import transformers  # noqa: F401
    from huggingface_hub import constants

    calls = []

    def refused(*args, **kwargs):
        calls.append(args)
        raise AssertionError("tried to open a network connection")

    monkeypatch.setattr(socket, "socket", refused)
    monkeypatch.setattr(socket, "create_connection", refused)
    monkeypatch.setattr(socket, "getaddrinfo", refused)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    return calls


def test_in_the_containers_the_owner_is_told_to_run_hbp_fetch(monkeypatch):
    """The life's log, in its container, names the owner's command (./hbp fetch on the host:
    the models volume is read-only in there), and still the script it runs."""
    monkeypatch.setenv("HBP_CONTAINER", "1")
    said = f"fetch it once with `{hub.fetch_command(ABSENT)}`"
    assert "`./hbp fetch` on the host" in said and f"`scripts/fetch_models.py {ABSENT}`" in said
    assert said.count("`") == 4
    monkeypatch.delenv("HBP_CONTAINER")
    assert hub.fetch_command(ABSENT) == f"python scripts/fetch_models.py {ABSENT}"


def test_a_model_not_fetched_is_refused_from_the_cache_without_a_connection(no_network):
    from huggingface_hub import constants
    from transformers import AutoConfig, AutoTokenizer

    for load in (AutoConfig.from_pretrained, AutoTokenizer.from_pretrained):
        with pytest.raises(hub.NotFetched) as refused:
            hub.cached(load, ABSENT)
        assert "scripts/fetch_models.py" in str(refused.value)
    assert not no_network, "a load reached for the network"
    assert constants.HF_HUB_OFFLINE is False, "offline only while loading"
    # The errors a missing model raised before, so callers that caught them still do.
    assert issubclass(hub.NotFetched, OSError) and issubclass(hub.NotFetched, ValueError)


@pytest.mark.parametrize("kind", ["dinov2", "whisper"])
def test_the_frozen_senses_load_from_the_cache_only(no_network, kind):
    with pytest.raises(hub.NotFetched):
        frozen.build_encoder({"kind": kind, "name": ABSENT})
    assert not no_network


def test_the_teacher_and_its_tokenizer_load_from_the_cache_only(no_network):
    from brain.core.backend import estimate_footprint
    from brain.core.tokenizer import HFTokenizer

    with pytest.raises(hub.NotFetched):
        HFTokenizer.load(ABSENT)
    with pytest.raises(hub.NotFetched):
        estimate_footprint(ABSENT)
    assert not no_network


def test_the_donor_is_never_downloaded_while_the_brain_lives(no_network):
    from brain.regions.donor import DonorError, locate

    with pytest.raises(DonorError, match="fetch_models.py"):
        locate(ABSENT)
    assert not no_network


@pytest.mark.parametrize("sense", [frozen.VISION, frozen.HEARING])
def test_a_sense_has_one_fingerprint_in_fp16_and_fp32(sense):
    spec = frozen.stand_in_specs(seed=3)[sense]
    cls = frozen.KINDS[spec["kind"]]
    full = frozen.build_encoder(spec)                                # fp32, as on a CPU host
    half = cls(cls.build(spec).model, spec, "cpu", torch.float16)    # fp16, as on a GPU host
    assert next(full.model.parameters()).dtype == torch.float32
    assert next(half.model.parameters()).dtype == torch.float16
    assert half.digest() == full.digest()
    other = frozen.build_encoder(frozen.stand_in_specs(seed=4)[sense])
    assert other.digest() != full.digest(), "other weights, another fingerprint"


# ------------------------------------------------------------------ the one fetch
def _fetch_models():
    spec = importlib.util.spec_from_file_location("fetch_models", ROOT / "scripts" / "fetch_models.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("fetch_models", module)
    spec.loader.exec_module(module)
    return module


def test_each_machine_fetches_what_it_serves():
    fetch = _fetch_models()
    gpu = {name: what for name, what, _ in fetch.plan("gpu-pc")}
    assert gpu == {"facebook/dinov2-base": "whole", "openai/whisper-large-v3-turbo": "whole",
                   frozen.SPEAKER_MODEL: "whole", "Qwen/Qwen3.5-9B": "whole"}
    spark = {name: what for name, what, _ in fetch.plan("spark", "spark-donor")}
    assert spark == {"Qwen/Qwen3.5-9B": "tokenizer", "Qwen/Qwen3.5-2B-Base": "whole"}
    chat = {name: what for name, what, _ in fetch.plan("spark", "spark-donor-chat")}   # friendship
    assert chat == {"Qwen/Qwen3.5-9B": "tokenizer", "Qwen/Qwen3.5-2B": "whole"}
    assert {n for n, _, _ in fetch.plan("spark", "spark")} == {"Qwen/Qwen3.5-9B"}


def test_the_pipeline_fetches_its_models_once_at_the_start():
    spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "run_pipeline.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("run_pipeline", runner)
    spec.loader.exec_module(runner)

    remote = runner.Pipeline(runner.build_parser().parse_args(["--preset", "spark-donor"]))
    command = [str(part) for part in remote.model_command()]
    assert command[1:] == ["scripts/fetch_models.py", "--role", "spark", "--teacher",
                           "remote:auto:Qwen/Qwen3.5-9B", "--preset", "spark-donor"]
    local = runner.Pipeline(runner.build_parser().parse_args(["--preset", "16gb"]))
    assert [str(part) for part in local.model_command()][-1] == "Qwen/Qwen3.5-2B"
    plain = runner.Pipeline(runner.build_parser().parse_args([]))
    assert plain.model_command() is None


def test_missing_fetches_only_what_is_not_here_and_a_full_machine_needs_no_network(monkeypatch, tmp_path, capsys):
    """``fetch_models.py --missing`` (what a machine's agent runs before it starts a part placed from the
    console): a model already here whole is only named, the others fetched; with everything here nothing is
    asked of the network. Without ``--missing`` every model is fetched, as before."""
    fetch = _fetch_models()
    here = {"maker/one"}
    got = []
    monkeypatch.setattr(fetch, "present", lambda name, what: name in here)
    monkeypatch.setattr(fetch, "check", lambda name, what: "loads")
    monkeypatch.setattr(hub, "fetch", lambda name, patterns=None, revision=None: got.append(name) or str(tmp_path))
    wanted = [("maker/one", fetch.WHOLE, "a sense"), ("maker/two", fetch.WHOLE, "the teacher")]
    assert fetch.fetch_all(wanted, missing=True) == 0 and got == ["maker/two"]
    assert "maker/one (whole): already here" in capsys.readouterr().out
    here.add("maker/two")
    got.clear()
    assert fetch.fetch_all(wanted, missing=True) == 0 and got == []
    assert "nothing fetched" in capsys.readouterr().out
    assert fetch.fetch_all(wanted) == 0 and got == ["maker/one", "maker/two"]


def test_a_model_not_in_the_cache_is_missing_without_a_connection(no_network):
    fetch = _fetch_models()
    assert fetch.present(ABSENT, fetch.WHOLE) is False and fetch.present(ABSENT, fetch.TOKENIZER) is False
