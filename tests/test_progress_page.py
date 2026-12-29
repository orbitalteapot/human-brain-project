"""The page the door shows while a life grows up (deploy/container/progress.py)."""

import importlib.util
from datetime import datetime
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "progress", Path(__file__).resolve().parents[1] / "deploy" / "container" / "progress.py")
progress = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(progress)

LOG = """[grow] growing up: accelerated day 1 of 4 (0/100 steps; lived now)
[grow] day 1: step 20/100 · 10.20h · loss 11.797 · reward +0.000 · guidance 1.78 · 15.00s/step
[grow] day 1: step 100/100 · 23.00h · loss 9.500 · reward +0.001 · guidance 1.70 · 10.00s/step
[grow] day 1 done in 1300 s; saved checkpoints/life.pt
[grow] growing up: accelerated day 2 of 4 (0/100 steps; lived now)
[grow] day 2: step 50/100 · 15.00h · loss 8.000 · reward +0.001 · guidance 1.60 · 10.00s/step""".splitlines()


def test_it_reads_the_day_the_step_and_what_is_left():
    state = progress.read(LOG)
    assert (state["day"], state["days"], state["step"], state["steps"]) == (2, 4, 50, 100)
    assert state["losses"] == {1: 9.5, 2: 8.0} and state["night"] == 300.0
    assert progress.left(state, 100.0) == (500 + 300 - 100) + 2 * 1300
    text = progress.page(state, "Nova <b>", datetime(2026, 1, 1, 20, 0), 100.0)
    assert "2 of 4" in text and "38% done" in text and "About 21:00" in text and "<b>" not in text


def test_it_says_when_it_starts_stops_and_wakes():
    now = datetime(2026, 1, 1, 20, 0)
    assert "starting up" in progress.page(progress.read([]), "Nova", now, 0.0)
    assert "has stopped" in progress.page(progress.read(LOG + ["CUDA out of memory"]), "Nova", now, 0.0)
    assert "has stopped" not in progress.page(progress.read(["Traceback (most recent call last)"] + LOG), "Nova", now, 0.0)


def test_a_compressed_day_is_read(tmp_path):
    import gzip
    (tmp_path / "2026-01-01.log.gz").write_bytes(gzip.compress("\n".join(LOG[:3]).encode()))
    (tmp_path / "2026-01-02.log").write_text("\n".join(LOG[3:]), encoding="utf-8")
    assert progress.read(progress.lines_of(tmp_path))["day"] == 2


def test_it_is_a_service_the_door_shows_in_place_of_502():
    """docs/local-test-report.md, issue 29: it was started by hand (docker run, host network). Now the service
    progress: the life's account, its home read-only, an address of its own on the life's network, which the
    door's 502 page is taken from (the status stays 502)."""
    import importlib.machinery

    yaml = __import__("pytest").importorskip("yaml")
    root = Path(__file__).resolve().parents[1]
    loader = importlib.machinery.SourceFileLoader("hbp_progress", str(root / "hbp"))
    hbp = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(hbp)
    service = yaml.safe_load((root / "deploy" / "compose.yaml").read_text())["services"]["progress"]
    assert service["profiles"] == ["spark"] and service["user"] == "10001:10001"
    assert service["volumes"] == ["life-home:/srv/hbp/life:ro"]
    assert service["networks"]["life"]["ipv4_address"].startswith("${HBP_PROGRESS_IP")
    assert "network_mode" not in service and "ports" not in service           # no way in but the door's
    assert service["command"][:3] == ["run", "python", "/opt/hbp/code/deploy/container/progress.py"]
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    cfg["nets"] = hbp.choose_nets([])
    conf = hbp.door_conf(cfg)
    assert "error_page 502 @growing;" in conf and "127.0.0.1:8071" not in conf
    env = hbp.compose_env(cfg, Path("/h"))
    assert env["HBP_PROGRESS_IP"] == hbp.progress_ip(cfg) and env["HBP_PROGRESS_IP"].endswith(".11")
    assert f"proxy_pass http://{env['HBP_PROGRESS_IP']}:8071;" in conf
    assert "progress" in hbp.SERVICES_BY_PROFILE["spark"]
