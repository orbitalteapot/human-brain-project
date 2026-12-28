"""A review of the deployment (./hbp, deploy/, brain/console/, brain/placement.py) against the first
deployment's guide (docs/first-deployment.md): the owner's PC (two Pascal cards, 128 GB, one machine for
every role) and what moves between the house's machines. Each test pins a defect found in review: it
failed on the code as it was, for the reason its docstring gives.

No Docker, no GPU: ./hbp runs dry (its commands recorded), nvidia-smi and the machine's memory are
stand-ins, as tests/test_cpu_life.py and tests/test_moves.py do.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hbp import _run, hbp  # noqa: E402

from brain.growth import fit  # noqa: E402

#: The owner's PC as nvidia-smi says it: a GTX 1080 (card 0) and a GTX 1070 (card 1), both Pascal.
OWNER_GPUS = [{"name": "NVIDIA GeForce GTX 1080", "memory_gib": 8.0, "unified": False, "capability": "6.1"},
              {"name": "NVIDIA GeForce GTX 1070", "memory_gib": 8.0, "unified": False, "capability": "6.1"}]


def _owner_machine(monkeypatch):
    """This test's machine is the owner's PC: two Pascal cards, 128 GB, an old 12-core Xeon."""
    monkeypatch.setattr(hbp, "_nvidia_gpus", lambda: [dict(g) for g in OWNER_GPUS])
    monkeypatch.setattr(hbp, "machine_resources", lambda: {
        "host": "owner", "cores": 24, "memory_gib": 128.0, "gpus": [dict(g) for g in OWNER_GPUS], "docker": True,
        "cpu": fit._cpu_spec("12x2.7avx")})
    monkeypatch.setattr(hbp.socket, "gethostname", lambda: "owner")


def _join_code(address: str = "10.231.1.10:47475") -> str:
    """A join code as ``python -m brain.distributed pair`` prints one (brain/distributed/devices.py's
    layout: version, device id, secret and beacon key, the address, a checksum)."""
    text = address.encode()
    raw = bytes([1]) + bytes(range(8)) + bytes(64) + bytes([len(text)]) + text
    raw += hashlib.sha256(raw).digest()[:4]
    return "brain1." + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _set_up_the_pc(tmp_path, monkeypatch):
    """docs/first-deployment.md, step 1 on the owner's PC: ./hbp setup all with the Pascal cards, then the
    senses' feature host beside it, joined by the code ./hbp pair gpu-pc printed."""
    _owner_machine(monkeypatch)
    code, _ = _run(tmp_path, monkeypatch, "setup", "all", "--gpu", "--preset", "small-donor", "--owner-name", "Kari",
                   "--address", "owner", "--anchors", "", "--yes", "--no-build", "--owner-uid", "1000")
    assert code == 0
    code, _ = _run(tmp_path, monkeypatch, "setup", "all", "--join", _join_code(), "--no-build")
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    cfg["_home"] = str(tmp_path / "hbp")
    assert "features" in hbp.role_profiles(cfg)          # the feature host runs here, beside the life
    return cfg


# ------------------------------------------------------------------ step 5: ./hbp enrol on one machine
def test_enrol_on_one_machine_starts_the_feature_host_that_makes_the_voice_print(tmp_path, monkeypatch):
    """Step 5 (before the life's first moment): "The voice print is made by the senses' speaker model:
    on the PC's CPU now". The enrolment's speaker model is served by the feature host, which connects
    to the enrolment's feature port (scripts/enrol_owner.py ``encoder_source``). On one machine that host
    is a container here (profile features), which nothing has started before the first ./hbp up: ./hbp
    enrol started only the door, so the enrolment waited its 30 s for a host that never came and
    enrolled the owner by signature alone, with no voice print. It must start the feature host here too,
    before the enrolment, and wait for it long enough to connect (its backoff is up to 45 s)."""
    _set_up_the_pc(tmp_path, monkeypatch)
    voice = tmp_path / "me.wav"
    voice.write_bytes(b"RIFF")
    _, ran = _run(tmp_path, monkeypatch, "enrol", "--voice", str(voice))
    enrol = next(i for i, c in enumerate(ran) if "scripts/enrol_owner.py" in c)
    started = [c for c in ran[:enrol] if "up" in c and "-d" in c]
    assert any("features" in c[c.index("up"):] for c in started), started
    words = ran[enrol]
    assert "--feature-wait" in words and float(words[words.index("--feature-wait") + 1]) >= 60


# ------------------------------------------------------------------ step 4: ./hbp fit --measure --apply
def _measured(fastest_card):
    """What ``fit --measure`` found on the owner's PC: the CPU, then the offload path on each card, the
    one on ``fastest_card`` a little faster (the 1070 can time faster than the 1080, as when the 1080
    drives the desktop's display, or its slot is the slower one)."""
    from brain.growth import speed

    rows = [{"label": "cpu", "card": None, **speed.Speed("cpu", 2.5, 15.0, "measured").as_dict()}]
    for card in (0, 1):
        moment = 0.30 if card == fastest_card else 0.34
        rows.append({"label": f"offload on card {card}", "card": card,
                     **speed.Speed("offload:cuda:0", moment, 3.0, "measured").as_dict()})
    return rows


def test_fit_measure_apply_never_puts_the_brains_day_card_on_the_worlds(tmp_path, monkeypatch, capsys):
    """Step 4: ``./hbp fit --measure --apply`` "takes the fastest path". It took the fastest card as the
    brain's day card even where that card is the world's (card 1, the 1070: fit places the world there,
    6 of its 8 GB), so by day the brain's offloaded layers and the world's rendering shared one 8 GB card
    (CUDA out of memory for one of them, as the guide's table says) and the world lost --rest-render. The
    brain's day card is the fastest card no other part runs on here; a faster one that is another part's
    is said, not taken."""
    _set_up_the_pc(tmp_path, monkeypatch)
    monkeypatch.setattr(hbp, "fit_measure", lambda cfg, docker, preset: _measured(1))
    monkeypatch.setattr(hbp, "measure_advisor", lambda cfg, docker, advisor: None)
    code, _ = _run(tmp_path, monkeypatch, "fit", "--measure", "--apply", "--yes")
    assert code == 0
    plan = hbp.load_placement(tmp_path / "hbp")
    world = plan["roles"]["world"]
    assert world["machine"] == plan["brain"]["machine"] == "owner"
    assert plan["brain"]["mode"] == "offload" and plan["brain"]["card"] != world["card"], plan
    out = capsys.readouterr().out
    assert "the world's" in out


# ------------------------------------------------------------------ moving the life to another machine
class _Compose:
    """``./hbp`` as brain/console/volumes.py uses it (``H``), its compose commands recorded, not run."""

    def __init__(self, profiles=("spark", "gate", "advisor", "world", "gpu", "gateway")):
        self.profiles = list(profiles)

    def compose(self, cfg, home, profiles):
        return ["docker", "compose", "--project-name", cfg["project"]]

    def role_profiles(self, cfg):
        return list(self.profiles)


def test_a_move_of_the_life_keeps_the_door_that_carries_its_own_link(tmp_path, monkeypatch):
    """``./hbp move brain MACHINE``: every step after the pause is asked of the destination's agent over
    its link, which reaches the console's manager through the door (the door's stream on agent.PORT to
    the manager on the host's loopback: ``commands.door_stream``). The source's ``stop`` stopped every
    container of the brain's (``placement.SERVICES``), the door among them: the link dropped with it, the
    next step found the agent "not connected", and the life started again where it was. No move of the
    life from the main machine could get past its pause. The door stays up while the life moves (it holds
    nothing of the life; ``./hbp up`` there keeps it from starting once the life has moved away)."""
    from brain.console import agent as AG
    from brain.console import commands, volumes

    assert f":{AG.PORT};" in commands.door_stream("0.0.0.0", "") and f"127.0.0.1:{AG.DOOR}" in \
        commands.door_stream("0.0.0.0", "")                     # the agents' link comes in through the door
    ran = []
    monkeypatch.setattr(volumes.subprocess, "run", lambda command, **kw: ran.append(list(command)) or
                        volumes.subprocess.CompletedProcess(command, 0, "", ""))
    source = volumes.DockerSource(_Compose(), {"project": "hbp", "owner": {"uid": 1000, "gid": 1000}}, tmp_path,
                                  lambda step, data: "")
    source.stop("brain")
    stopped = [w for c in ran if "stop" in c for w in c[c.index("stop") + 1:]]
    assert "life" in stopped and "writer" in stopped
    assert "door" not in stopped, stopped
    source.start("brain")
    started = [w for c in ran if "start" in c for w in c[c.index("start") + 1:]]
    assert "life" in started and "door" not in started


def _xeon_with(tmp_path, monkeypatch, enrolled):
    """The owner's PC (the demo's xeon, where the life lives) with ``enrolled`` other machines, as
    ./hbp place and ./hbp fit list them; its settings saved, nothing run."""
    import time

    from brain.console.demo import owner_set, spark_set

    machines = {m["name"]: m for m in owner_set(time.time())["fit"]["machines"]}
    machines.update({m["name"]: m for m in spark_set(time.time())["fit"]["machines"]})
    cfg = hbp.defaults()
    cfg.update(roles=["all"], variant="gpu", nets=hbp.choose_nets([]))
    cfg["owner"].update(name="Kari", uid=1000, gid=1000)
    cfg["spark"]["address"] = "xeon"
    hbp.save(cfg, tmp_path / "hbp")
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    monkeypatch.setattr(hbp, "fit_here", lambda f, resources=None: fit.Machine.from_dict(machines["xeon"]))
    listed = [fit.Machine.from_dict(machines[name]) for name in enrolled]
    monkeypatch.setattr(hbp, "fit_enrolled", lambda cfg, home, docker, f: list(listed))
    return listed


def test_place_auto_never_moves_the_life_without_its_data(tmp_path, monkeypatch, capsys):
    """``./hbp place --auto`` (the console's "place every part as ./hbp fit would") wrote fit's placement
    whole: once a machine fit prefers for the brain is enrolled (a Spark), the plan said the brain is
    there while its life (its checkpoint, its record, its memories) stayed in this machine's volumes,
    and ./hbp up here then ran the life with another machine's settings (no offload, no lockstep). The
    life and the world go to another machine only with their data (./hbp move); a plan that would place
    either elsewhere is refused, saying so, and nothing is saved."""
    from brain import placement as P

    _xeon_with(tmp_path, monkeypatch, ["laptop"])
    assert hbp.main(["--dry-run", "place", "--auto", "--yes", "--no-apply"]) == 0
    before = P.load(tmp_path / "hbp", strict=True)
    assert before["brain"]["machine"] == "xeon"
    _xeon_with(tmp_path, monkeypatch, ["laptop", "spark"])
    capsys.readouterr()
    with pytest.raises(SystemExit, match="hbp move brain"):
        hbp.main(["--dry-run", "place", "--auto", "--yes", "--no-apply"])
    assert P.load(tmp_path / "hbp", strict=True) == before


def test_fit_apply_never_moves_the_life_without_its_data(tmp_path, monkeypatch, capsys):
    """``./hbp fit --apply`` (the console's "set the size a new brain is born with") wrote fit's placement
    whole as well: with a Spark enrolled it put the brain there (and the world on another machine) in the
    plan, without their data. As ``place --auto``: nothing is written, and it says ./hbp move."""
    from brain import placement as P

    _xeon_with(tmp_path, monkeypatch, ["laptop"])
    monkeypatch.setattr(hbp, "fit_count", lambda *a, **k: (None, "not counted here"))
    assert hbp.main(["--dry-run", "place", "--auto", "--yes", "--no-apply"]) == 0
    before = P.load(tmp_path / "hbp", strict=True)
    _xeon_with(tmp_path, monkeypatch, ["laptop", "spark"])
    capsys.readouterr()
    assert hbp.main(["--dry-run", "fit", "--apply", "--yes"]) == 0
    assert P.load(tmp_path / "hbp", strict=True) == before
    assert "./hbp move brain" in capsys.readouterr().out


def test_a_moves_destination_is_told_to_set_up_without_filling_the_volumes_it_must_find_empty(tmp_path, monkeypatch):
    """A move lands only in empty volumes there (``DockerLanding.check``: "never overwritten"), and told an
    owner whose machine was not set up for the part to run "./hbp setup ROLE here first, without ./hbp up".
    But ./hbp setup provisions (its tokens, the life's clone of the code, the world's tokens into the
    volumes), so following the advice filled the very volumes the move then refused: no move of the life
    or the world to a new machine could land. The advice is setup with --no-build and ./hbp build, neither
    of which provisions."""
    from brain.console import volumes

    _, ran = _run(tmp_path, monkeypatch, "setup", "world", "--yes", "--owner-uid", "1000", "--cpu")
    assert any("provision-world" in c for c in ran)             # ./hbp setup fills the world's volumes
    _, ran = _run(tmp_path, monkeypatch, "setup", "world", "--yes", "--owner-uid", "1000", "--cpu", "--no-build")
    _, built = _run(tmp_path, monkeypatch, "build")
    assert not any("provision" in " ".join(c) for c in ran + built)   # these leave them empty

    class H:
        """./hbp on a machine set up for nothing the move needs."""

        @staticmethod
        def load(home):
            return {"project": "hbp", "roles": ["gpu"]}

        @staticmethod
        def roles_of(cfg):
            return list(cfg["roles"])

    said = volumes.DockerLanding(H, tmp_path).check({"role": "world", "volumes": ["world-home"]})
    assert not said["ok"] and "--no-build" in said["why"] and "./hbp build" in said["why"], said


def test_a_moved_life_starts_on_its_new_machine_as_the_move_places_it_and_a_failed_one_is_put_back(tmp_path,
                                                                                                    monkeypatch):
    """The move's ``start`` step there ran ``./hbp up`` with that machine's copy of the plan as it was,
    which still placed the brain on the old machine (the main machine saves the new plan only once the
    move is done): the life started there without its placement (no --compute offload on its card, no
    lockstep), on a card older than Ampere as a resident brain, and the move failed or ran it wrongly.
    The move now gives the destination the plan it moves to: ./hbp up there places the life on its card,
    in its mode; and a move that fails after that puts the destination's plan back as it was, so a
    later ./hbp up there never starts the copy it kept."""
    from brain import placement as P
    from brain.console import move as MV
    from brain.console import volumes

    home = tmp_path / "laptop"
    (home / "agent").mkdir(parents=True)
    (home / "agent" / "agent.json").write_text(json.dumps({"name": "laptop"}))     # ./hbp agent join's
    old = {"brain": {"machine": "xeon", "mode": "offload", "card": "0"}, "roles": {}, "shards": [], "pace": "lockstep"}
    P.save(home, old, by="the main machine, through its agent")
    new = P.assign(old, "brain", {"name": "laptop", "cards": [{"name": "GeForce RTX 2060", "memory": 6 * 2 ** 30,
                                                                "capability": "7.5"}]}, 0, "offload")
    seen = []

    def run(command, **kw):
        if command[-1:] == ["up"]:
            seen.append(P.load(home))
        return volumes.subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(volumes.subprocess, "run", run)

    class H:
        """./hbp on the destination (nothing of it runs here)."""

        REPO = tmp_path

        @staticmethod
        def load(where):
            return {"project": "hbp", "roles": ["spark"]}

        @staticmethod
        def role_profiles(cfg):
            return ["spark"]

        @staticmethod
        def compose(cfg, where, profiles):
            return ["docker", "compose"]

    landing = volumes.DockerLanding(H, home)
    assert landing.step("start", {"role": "brain", "card": 0, "mode": "offload", "head": {}, "plan": new})["ok"]
    assert seen and seen[-1]["brain"]["machine"] == "laptop" and seen[-1]["brain"]["mode"] == "offload"
    assert landing.step("discard", {"volumes": list(MV.VOLUMES["brain"])})["ok"]          # the move failed after
    assert P.load(home)["brain"]["machine"] == "xeon"

    # The engine gives the destination that plan with its start step.
    import test_moves

    a, b, _ = test_moves._pair(tmp_path / "pair")
    there = test_moves.FakeDestination(b)
    asked = []
    real = there.ask
    there.ask = lambda step, data, body=b"": asked.append((step, data)) or real(step, data, body)
    moving = MV.Move("m", "brain", "laptop", 0, "offload")
    moving.plan = new
    MV.run(moving, test_moves.FakeSource(a), there, tmp_path / "pack", say=lambda text: None, sleep=lambda s: None)
    assert moving.state == "done"
    assert next(data for step, data in asked if step == "start").get("plan") == new


# ------------------------------------------------------------------ step 3: ./hbp check on the owner's PC
def test_check_judges_the_pcs_cards_by_what_the_plan_puts_on_each(tmp_path, monkeypatch):
    """Step 3: "./hbp check: every row green, or a fix under each red". On the owner's PC ./hbp check
    counted the feature host, the speech recogniser and the world all on one 8 GB card ("GPU plan
    (8gb-pascal): features, asr and the world: ~17.7 GB estimated of 7.2 usable ... ./hbp setup gpu
    --card 12gb"): red, though the placement plan runs the first two on the CPU and the world alone on
    card 1; and its fix (the 12 GB plan runs the main image, which has no Pascal code) is one setup
    refuses. Each card is judged by the parts the plan puts on it, the CPU's by none."""
    cfg = _set_up_the_pc(tmp_path, monkeypatch)
    monkeypatch.setattr(hbp, "card_memory_gb", lambda: 8.0)
    report = hbp.Report()
    hbp.check_card(cfg, report)
    rows = {name: (state, detail) for name, state, detail in report.rows}
    plans = {name: row for name, row in rows.items() if name.startswith("GPU plan")}
    assert plans and all(state == "ok" for state, _ in plans.values()), rows
    assert any("the world" in detail and "features" not in detail for _, detail in plans.values()), plans
    assert not any("features" in detail or "asr" in detail for state, detail in rows.values()
                   if "runs" in detail), rows                     # nothing claims they run on its card


# ------------------------------------------------------------------ never lose the life by a command meant for elsewhere
@pytest.mark.parametrize("step", [["clear"], ["leave", "--out", "back"],
                                  ["arrive", "--pack", "pack", "--host", "me@gpu"]])
def test_the_rented_machines_steps_of_a_trip_never_run_at_home(tmp_path, monkeypatch, step):
    """``./hbp trip clear`` (and leave, arrive) are the rented machine's side of a trip, which ./hbp trip
    home runs there over ssh, but nothing kept them from running here: at home ``clear`` ran ``docker
    compose down --volumes`` and removed the life's home, its record and the models, without a question
    (the owner's first rule: never lose data unless we want to); ``leave`` stopped the life and emptied
    the folder --out names; ``arrive`` wrote a pack's settings over the owner's. They run only where the
    settings are a trip's (hbp.json's "trip", which ./hbp trip out sends: ``trip_settings``)."""
    _owner_machine(monkeypatch)
    _run(tmp_path, monkeypatch, "setup", "all", "--gpu", "--preset", "small-donor", "--owner-name", "Kari",
         "--address", "owner", "--anchors", "", "--yes", "--no-build", "--owner-uid", "1000")
    settings = (tmp_path / "hbp" / "hbp.json").read_text()
    pack = tmp_path / "pack" / "settings"                        # a pack beside the settings, as there
    pack.mkdir(parents=True)
    (pack / "hbp.json").write_text(json.dumps(hbp.trip_settings(hbp.load(tmp_path / "hbp"))))
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    ran = []
    real = hbp.Docker.__init__
    monkeypatch.setattr(hbp.Docker, "__init__", lambda self, dry=False, verbose=False:
                        real(self, dry=True, verbose=False) or ran.append(self))
    with pytest.raises(SystemExit, match="rented machine"):
        hbp.main(["trip", *step])
    assert not [c for docker in ran for c in docker.ran if "down" in c or "rm" in c or "stop" in c]
    assert (tmp_path / "hbp" / "hbp.json").read_text() == settings
    # There (its settings are the trip's), the same step runs.
    there = tmp_path / "there" / "settings"
    there.mkdir(parents=True)
    (there / "hbp.json").write_text(json.dumps(hbp.trip_settings(hbp.load(tmp_path / "hbp"))))
    monkeypatch.setenv("HBP_HOME", str(there))
    code, ran = _run_here(monkeypatch, "--dry-run", "trip", "clear")
    assert code == 0 and any("--volumes" in c for c in ran)


def _run_here(monkeypatch, *argv):
    """./hbp with HBP_HOME as it is set, every docker command recorded and none run."""
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    return hbp.main(list(argv)), [command for docker in ran for command in docker.ran]


# ------------------------------------------------------------------ the door's rules reach the door
def test_a_change_of_the_doors_rules_makes_up_start_the_door_again(tmp_path, monkeypatch):
    """The door (nginx) reads door.conf through a bind mount of the one file, and ./hbp writes it anew
    (a new file moved into place), so a running door keeps the rules it started with; ``docker compose
    up -d`` starts it again only when its configuration changes, which the file's content is not part
    of. Rules added later never reached it: ``./hbp backup --schedule nightly`` adds the backup's relay
    (its only way out), ./hbp up started the backup's clock, and every night's backup found no relay;
    the same for an anchors' machine named later. The door's configuration now carries its rules'
    digest, so ./hbp up starts it again with them whenever they change, and only then."""
    pytest.importorskip("yaml")
    import test_wiring

    _owner_machine(monkeypatch)
    _run(tmp_path, monkeypatch, "setup", "all", "--gpu", "--preset", "small-donor", "--owner-name", "Kari",
         "--address", "owner", "--anchors", "", "--yes", "--no-build", "--owner-uid", "1000")
    home = tmp_path / "hbp"

    def door():
        cfg = hbp.load(home)
        cfg["_home"] = str(home)
        return test_wiring.render(cfg, home)["services"]["door"]

    before = door()
    assert door() == before                                         # nothing changed: nothing to start again
    cfg = hbp.load(home)
    cfg["backup"]["to"] = "kari@nas:/backups/hbp"
    hbp.save(cfg, home)
    after = door()
    assert "47423" in (home / "door.conf").read_text()               # the backup's relay, in the rules
    assert after != before, "the door's configuration is the same: docker compose up leaves it running as it was"


def test_the_nightly_backup_holds_every_volume_of_the_life_that_a_backup_keeps(tmp_path, monkeypatch):
    """The nightly backup (the backup service, brain/backup.py) copies what is mounted under its
    sources; ./hbp backup DIR, ./hbp restore and a move of the life all keep the self-change gate's state
    (``selfchange-state``: its record of the changes to the life's code, what waits for you, what was
    undone) as part of the life, but the backup service never mounted it: a lost disk lost it with every
    nightly backup intact. Every volume ./hbp backup keeps for the life is in the nightly backup."""
    pytest.importorskip("yaml")
    import test_wiring

    _owner_machine(monkeypatch)
    _run(tmp_path, monkeypatch, "setup", "all", "--gpu", "--preset", "small-donor", "--owner-name", "Kari",
         "--address", "owner", "--anchors", "", "--yes", "--no-build", "--owner-uid", "1000")
    home = tmp_path / "hbp"
    cfg = hbp.load(home)
    cfg["backup"]["to"] = "kari@nas:/backups/hbp"
    hbp.save(cfg, home)
    cfg = hbp.load(home)
    cfg["_home"] = str(home)
    backup = test_wiring.render(cfg, home)["services"]["backup"]
    sources = {mount["source"] for where, mount in backup["volumes"].items()
               if where.startswith("/srv/hbp/backup-sources/") and mount["read_only"]}
    from brain.console import move as MV

    assert set(hbp.BACKUP_VOLUMES["spark"]) <= sources, sorted(set(hbp.BACKUP_VOLUMES["spark"]) - sources)
    assert set(MV.VOLUMES["brain"]) <= sources


# ------------------------------------------------------------------ the advisor: llama.cpp's own flags
#: The options each llama.cpp tool ./hbp runs takes, as llama.cpp's own source has them at the pinned
#: release b13719 (git tag b13719: common/arg.cpp, tools/llama-bench/llama-bench.cpp,
#: convert_hf_to_gguf.py, .devops/tools.sh, .devops/cpu.Dockerfile), read for this review.
LLAMA_B13719 = {
    # common/arg.cpp, LLAMA_EXAMPLE_SERVER: -a/--alias, --host, --port, -t/--threads, -c/--ctx-size,
    # -np/--parallel, -rea/--reasoning [on|off|auto], --no-ui/--no-webui; the server image's entrypoint
    # /app/llama-server, its healthcheck curl.
    "server": {"--alias", "--host", "--port", "--threads", "--ctx-size", "--parallel", "--reasoning", "--no-webui"},
    # convert_hf_to_gguf.py: --outtype {f32,f16,bf16,q8_0,tq1_0,tq2_0,auto}, --outfile, --no-nextn/--no-mtp
    # (Qwen3_5MoeTextModel inherits Qwen3NextModel's supports_mtp_export = True).
    "convert": {"--outtype", "--no-mtp", "--outfile"},
    "quantize": set(),                         # llama-quantize IN OUT TYPE NTHREADS: positional only
    # llama-completion (tools.sh --run-legacy): -m, -p, -n, -no-cnv, --temp, -t.
    "run-legacy": {"-m", "-p", "-n", "-no-cnv", "--temp", "-t"},
    # llama-bench: -m, -p/--n-prompt, -n/--n-gen, -t/--threads, -r/--repetitions, -o/--output.
    "bench": {"-m", "-p", "-n", "-t", "-r", "-o"},
}
#: tools.sh's first argument at b13719 (the full image's entrypoint), each to its tool.
LLAMA_TOOLS = {"--convert": "convert", "--quantize": "quantize", "--run-legacy": "run-legacy", "--bench": "bench"}


def test_every_llama_cpp_flag_hbp_uses_is_one_the_pinned_release_has(tmp_path, monkeypatch):
    """Review item: ``--no-mtp`` (the converter) and ``--reasoning off`` (the server) could not be checked
    offline. They were checked against llama.cpp's own source at b13719, with every other option ./hbp
    gives its tools there (``LLAMA_B13719``): all are real, ``--reasoning`` takes on, off or auto, and
    ``--outtype`` takes bf16. This pins them: a flag that release does not have fails here, not on the
    owner's PC after an hour of download."""
    pytest.importorskip("yaml")
    import test_wiring
    from types import SimpleNamespace

    from brain import machines

    cfg = _set_up_the_pc(tmp_path, monkeypatch)
    images = machines.ADVISOR_RUNTIME["images"]
    assert machines.ADVISOR_RUNTIME["release"] == "b13719" and all("b13719@sha256:" in i for i in images.values())

    def options(words):
        return {w for w in words if w.startswith("-") and not w.lstrip("-").replace(".", "").isdigit()}

    service = test_wiring.render(cfg, tmp_path / "hbp")["services"]["advisor"]
    assert "/app/llama-server" in " ".join(service["entrypoint"])
    assert options(service["command"]) <= LLAMA_B13719["server"], options(service["command"]) - LLAMA_B13719["server"]
    assert service["command"][service["command"].index("--reasoning") + 1] in ("on", "off", "auto")
    _, ran = _run(tmp_path, monkeypatch, "fetch")

    class Bench(hbp.Docker):
        def run(self, command, check=True, input=None, capture=False, cwd=None):
            self.ran.append(list(command))
            return SimpleNamespace(returncode=0, stderr="", stdout="{\"verified\": true}")

    bench = Bench()
    hbp.measure_advisor(cfg, bench, {"machine": "owner", "threads": 6})
    used = 0
    for command in ran + bench.ran:
        image = next((i for i in images.values() if i in command), None)
        if image is None or command[:2] == ["docker", "pull"]:
            continue
        tail = command[command.index(image) + 1:]
        tool = LLAMA_TOOLS[tail[0]]
        assert options(tail[1:]) <= LLAMA_B13719[tool], (tool, options(tail[1:]) - LLAMA_B13719[tool])
        if tool == "convert":
            assert tail[tail.index("--outtype") + 1] in ("f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0", "auto")
        used += 1
    # convert, quantize and the sample for the advisor and for the household's model, and the bench
    assert used == 7
    overlay = hbp.placement_module().cards_overlay(
        {"roles": {"advisor": {"machine": "owner", "card": "1"}}}, {"owner"}, "pascal")
    assert set(overlay["services"]["advisor"]["environment"]) <= {"LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_CPU_MOE"}


# ------------------------------------------------------------------ the Pascal image's own versions
def test_the_pascal_image_installs_versions_that_take_its_torch(tmp_path, monkeypatch):
    """The Pascal image keeps torch 2.7.1 (the last PyPI build with Pascal's code), but took every other
    requirement at its newest: the day transformers or accelerate asks for a newer torch, the build stops
    at its own check ("transformers turns off torch") on the owner's machine. Everything that image installs
    beside torch is pinned (deploy/container/pascal-pins.txt: resolved by pip against torch==2.7.1 and
    Python 3.13; transformers 5.27.1 and accelerate 1.16.0 ask for torch>=2.6), given to the build and added
    to the constraints its pip install keeps; the other images are as they were."""
    monkeypatch.setattr(hbp, "bundle", lambda repo, dest, dirty=False: "c0ffee")
    import re

    pins = {}
    for line in (hbp.DEPLOY / "container" / "pascal-pins.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, _, version = line.strip().partition("==")
            pins[re.sub(r"[-_.]+", "-", name).lower()] = version
    assert pins.get("transformers") == "5.27.1" and pins.get("accelerate") == "1.16.0"
    assert "torch" not in pins
    wanted = [re.split(r"[\s#<>=]", line.strip(), maxsplit=1)[0].lower()
              for line in (hbp.REPO / "requirements.txt").read_text().splitlines()
              if line.strip() and not line.startswith("#")]
    assert {w for w in wanted if w not in ("torch", "bitsandbytes")} | {"cryptography"} <= set(pins)
    from test_hbp import _cfg

    docker = hbp.Docker(dry=True)
    hbp.build(_cfg("gpu", gpu={"card": "8gb-pascal"}), docker, ["gpu", "world"])
    builds = [c for c in docker.ran if c[:2] == ["docker", "build"] and "VARIANT=pascal" in c]
    assert builds and all(f"PINS={' '.join(f'{k}=={v}' for k, v in sorted(pins.items()))}" in c for c in builds)
    docker = hbp.Docker(dry=True)
    hbp.build(_cfg("gpu", gpu={"card": "32gb"}), docker, ["gpu"])
    assert not any(w.startswith("PINS=") for c in docker.ran for w in c)
    text = (hbp.DEPLOY / "container" / "Dockerfile").read_text()
    assert "printf '%s\\n' $PINS >> /opt/hbp/torch-constraint.txt" in text
    assert text.index("ARG PINS") < text.index("pip install -c /opt/hbp/torch-constraint.txt -r /tmp/rest.txt")


def test_on_one_machine_the_nightly_backup_holds_the_world_beside_the_life(tmp_path, monkeypatch):
    """Where the world runs on the life's own machine (./hbp setup all: the owner's PC), its volumes (the
    house's state, the visitors, the household's memories: ``world-home``, ``people-home``) are on the
    same disk, and ./hbp backup DIR and ./hbp restore keep them (``BACKUP_VOLUMES['world']``), but the
    nightly backup copied only the Spark's: a lost disk lost the world with every night backed up. Where
    the world runs beside the life, the nightly backup holds them too; where it runs on a world PC of its
    own, nothing of it is mounted on the Spark."""
    pytest.importorskip("yaml")
    import test_wiring

    _owner_machine(monkeypatch)
    _run(tmp_path, monkeypatch, "setup", "all", "--gpu", "--preset", "small-donor", "--owner-name", "Kari",
         "--address", "owner", "--anchors", "", "--yes", "--no-build", "--owner-uid", "1000")
    home = tmp_path / "hbp"
    cfg = hbp.load(home)
    cfg["backup"]["to"] = "kari@nas:/backups/hbp"
    hbp.save(cfg, home)

    def sources(cfg, where):
        cfg["_home"] = str(where)
        backup = test_wiring.render(cfg, where)["services"]["backup"]
        return {m["source"] for p, m in backup["volumes"].items() if p.startswith("/srv/hbp/backup-sources/")}

    assert set(hbp.BACKUP_VOLUMES["spark"]) | set(hbp.BACKUP_VOLUMES["world"]) <= sources(hbp.load(home), home)
    from test_hbp import _cfg

    spark = _cfg("spark", backup={"to": "kari@nas:/backups/hbp"})            # the world on a PC of its own
    assert not {"world-home", "people-home"} & sources(spark, tmp_path / "spark")


# ------------------------------------------------------------------ a part moved off this machine stops here
def test_up_removes_the_container_of_a_part_the_plan_no_longer_runs_here(tmp_path, monkeypatch):
    """docs/first-deployment.md step 8: the senses move to the laptop (./hbp fit --with laptop=2060 --apply,
    then ./hbp up). The PC's feature host is then in no profile this machine starts, and Compose does not
    count a container of a service whose profile is off as an orphan (``--remove-orphans`` keeps it), so the
    PC's CPU went on serving the senses beside the laptop: what moved kept running where it left. The same
    for anything ./hbp place or a machine's agent moves away. ./hbp up now removes the containers of the
    parts that keep nothing of a life and that this machine no longer runs (their volumes stay: docker rm
    without -v, never a volume), and never the life's, the record's or the world's."""
    _set_up_the_pc(tmp_path, monkeypatch)
    _run(tmp_path, monkeypatch, "fit", "--with", "laptop=2060", "--apply", "--yes")
    cfg = hbp.load(tmp_path / "hbp")
    cfg["_home"] = str(tmp_path / "hbp")
    assert "features" not in hbp.role_profiles(cfg)                     # the senses: the laptop's now
    existing = {"features": "f00d01", "asr": "a5a501", "life": "11fe01", "world": "3041d1", "writer": "3e1101"}

    def output(self, command, check=True):
        self.ran.append(list(command))
        if command[:2] == ["docker", "ps"]:
            service = next((w.rsplit("=", 1)[1] for w in command if w.startswith("label=com.docker.compose.service=")),
                           "")
            return existing.get(service, "") + "\n"
        return ""

    monkeypatch.setattr(hbp.Docker, "output", output)
    code, ran = _run(tmp_path, monkeypatch, "up")
    assert code == 0
    removed = [c for c in ran if c[:2] == ["docker", "rm"]]
    assert removed and all("-v" not in c and "--volumes" not in c for c in removed)
    gone = {w for c in removed for w in c[2:] if not w.startswith("-")}
    assert gone == {"f00d01"}, gone                                     # the feature host alone
    assert not any("volume" in c and "rm" in c for c in ran)


# ------------------------------------------------------------------ hardening
def test_a_landing_takes_only_the_volumes_a_move_carries(tmp_path, monkeypatch):
    """The destination's agent checked the volume a piece arrives for (``receive``), but ``land``,
    ``verify``, ``swap`` and ``discard`` took any name the frame gave: ``land`` wrote
    ``incoming/<name>.manifest.json`` (a name with ``../`` writes outside it) and made volumes of any name,
    ``swap`` and ``discard`` created and removed ``<project>_<name>`` and ``<project>_moving-<name>``. Each
    takes only the volumes a move carries (``move.VOLUMES``), and refuses anything else before it acts."""
    from brain.console import move as MV
    from brain.console import volumes

    ran = []
    monkeypatch.setattr(volumes.subprocess, "run", lambda command, **kw: ran.append(list(command)) or
                        volumes.subprocess.CompletedProcess(command, 0, "", ""))

    class H:
        """./hbp on the destination."""

        @staticmethod
        def load(where):
            return {"project": "hbp", "roles": ["spark"]}

        @staticmethod
        def role_profiles(cfg):
            return ["spark"]

        @staticmethod
        def compose(cfg, where, profiles):
            return ["docker", "compose"]

        @staticmethod
        def images_for(cfg):
            return ["hbp:pascal"]

    home = tmp_path / "laptop"
    landing = volumes.DockerLanding(H, home)
    bad = "../../escaped"
    for step, data in (("land", {"manifests": {bad: {"volume": bad}}}), ("verify", {"manifests": {bad: {}}}),
                       ("swap", {"volumes": [bad]}), ("discard", {"volumes": ["life-home", "x:/etc"]})):
        said = landing.step(step, data)
        assert not said["ok"] and "not a volume a move carries" in said["why"], (step, said)
    assert not ran and not (tmp_path / "escaped.manifest.json").exists()
    assert landing.step("discard", {"volumes": list(MV.VOLUMES["brain"]), "staging_only": True})["ok"]


def test_an_agents_assignment_carries_when_its_plan_was_written(tmp_path):
    """The manager tells each agent its part with a ``seq`` (the agent says it back with what it applied,
    and ./hbp status shows which plan a machine runs), taken from the plan's ``updated``, which nothing
    ever writes: every assignment said None. It is the plan's ``written`` (``placement.save``), which
    changes with every plan saved."""
    from brain import placement as P
    from brain.console import agent as AG

    P.save(tmp_path, {"brain": {"machine": "xeon", "mode": "offload", "card": "0"}, "roles": {}, "shards": []})
    door = AG.Door(tmp_path, record=lambda step, data: "")
    sent = door.assignment_for("xeon")
    assert sent["seq"] and sent["seq"] == P.load(tmp_path)["written"]


def test_the_speech_recogniser_is_published_only_where_its_users_are(tmp_path, monkeypatch):
    """The speech recogniser's port (8300) was published on every address of the machine. On one machine
    its one user is the world beside it, which reaches it on their own network (``asr:8300``): the home
    network had a port to it for nothing. It is published on the loopback address there, and on the home
    network only where a world on another machine uses it (a GPU PC of its own)."""
    pytest.importorskip("yaml")
    import test_wiring
    from test_hbp import _cfg

    cfg = _set_up_the_pc(tmp_path, monkeypatch)
    services = test_wiring.render(cfg, tmp_path / "hbp")["services"]
    assert services["asr"]["ports"] == ["127.0.0.1:8300:8300"]
    assert "--asr http://asr:8300/v1" in services["world"]["environment"]["WORLD_ARGS"]
    gpu_pc = _cfg("gpu", gpu={"card": "12gb", "hosts": "asr"})               # the world on a PC of its own
    assert test_wiring.render(gpu_pc, tmp_path / "gpupc")["services"]["asr"]["ports"] == ["0.0.0.0:8300:8300"]


def test_the_owners_tools_in_the_lifes_network_mount_only_the_tokens_they_need(tmp_path, monkeypatch):
    """``owner-live`` (./hbp check's system_check, ./hbp owner --live) runs in the life's own network
    namespace and mounted the owner's whole settings folder: the console token, the machines' agents' keys,
    the gateway's pairing key, the code writer's API key, beside a life whose code can change itself. It
    needs the life's page token and the world's two tokens: only those are mounted (copies ./hbp keeps in
    ~/.config/hbp/live), and the owner's other tools (``owner``, no network) still have the whole folder."""
    pytest.importorskip("yaml")
    import test_wiring

    cfg = _set_up_the_pc(tmp_path, monkeypatch)
    home = tmp_path / "hbp"
    for name in ("page-token", "world-admin-token", "world-being-token", "console-token", "gateway.key"):
        hbp.write_private(home / name, "x" * 40 + "\n")
    cfg = hbp.load(home)
    cfg["_home"] = str(home)
    deployed = test_wiring.render(cfg, home)
    import yaml

    services = {}
    for path in hbp.compose_files(cfg):
        for name, service in (yaml.safe_load(path.read_text()).get("services") or {}).items():
            services.setdefault(name, {}).update(service)
    services = {name: test_wiring.interpolate(services[name], deployed["env"]) for name in ("owner", "owner-live")}
    live = [v for v in services["owner-live"]["volumes"] if v.endswith(":/srv/hbp/owner/.config/hbp:ro")]
    assert live == [f"{home / 'live'}:/srv/hbp/owner/.config/hbp:ro"], services["owner-live"]["volumes"]
    assert sorted(p.name for p in (home / "live").iterdir()) == ["page-token", "world-admin-token",
                                                                 "world-being-token"]
    owner = [v for v in services["owner"]["volumes"] if v.endswith(":/srv/hbp/owner/.config/hbp:ro")]
    assert owner == [f"{home}:/srv/hbp/owner/.config/hbp:ro"]


def test_join_codes_reach_their_hosts_as_files_never_in_an_environment_or_on_a_command_line(tmp_path, monkeypatch,
                                                                                           capsys):
    """A join code carries the device's secret and beacon key (its link to the life is TLS with that
    pre-shared key). The feature host's and the teacher's were in compose.env, in their containers'
    environment (``docker inspect`` shows it) and on their command line (``entry.sh``: ``--join "$CODE"``,
    which ``ps`` shows every account on the machine), and ``./hbp compose config`` (the guide's trouble table
    asks for it) printed them. Each now reaches its host as a file of its own (``~/.config/hbp/joins/NAME``,
    mounted read-only, the host reading ``--join file:...``), its digest alone in compose.env (so a new code
    starts the host again), and ./hbp compose config redacts any code it would print."""
    pytest.importorskip("yaml")
    import test_wiring

    cfg = _set_up_the_pc(tmp_path, monkeypatch)
    home = tmp_path / "hbp"
    code = cfg["gpu"]["features_join"]
    deployed = test_wiring.render(cfg, home)
    features = deployed["services"]["features"]
    assert code not in (home / "compose.env").read_text()
    assert code not in json.dumps(features["environment"])
    mount = features["volumes"]["/run/hbp-join"]
    assert mount["read_only"] and (Path(mount["source"]) / "join").read_text().strip() == code
    line = test_wiring.entry_command("features", "brain.regionparallel host")
    assert '--join "file:$JOIN"' in line and "HBP_FEATURES_JOIN" not in line
    assert "\nJOIN=/run/hbp-join/join\n" in test_wiring.ENTRY
    from brain.distributed.devices import read_join

    assert read_join(f"file:{Path(mount['source']) / 'join'}") == code
    monkeypatch.setattr(hbp.Docker, "run", lambda self, command, check=True, input=None, capture=False, cwd=None:
                        hbp.subprocess.CompletedProcess(command, 0, f"HBP_X: {code}\nok: hbpgw1.{'A' * 40}\n", ""))
    _run(tmp_path, monkeypatch, "compose", "config")
    out = capsys.readouterr().out
    assert code not in out and "hbpgw1.AAAA" not in out and "redacted" in out


# ------------------------------------------------------------------ a move timing out while the life starts
class _Volumes:
    """Docker for brain/console/volumes.py, standing in: each volume a folder under ``root``, a container
    of the image the same command run here with its mounts' paths in place of theirs (the move's own
    command line in this process, a shell's here), compose's commands and ./hbp up recorded."""

    def __init__(self, root: Path):
        import subprocess

        self.root = Path(root)
        self.ran = []
        self.shell = subprocess.run              # the real one, before the test stands in for docker

    def folder(self, name: str) -> Path:
        return self.root / "volumes" / name

    def run(self, command, **kw):
        import subprocess

        self.ran.append(list(command))
        if command[:3] == ["docker", "volume", "inspect"]:
            return subprocess.CompletedProcess(command, 0 if self.folder(command[3]).exists() else 1, "", "")
        if command[:3] == ["docker", "volume", "create"]:
            self.folder(command[-1]).mkdir(parents=True, exist_ok=True)
        elif command[:3] == ["docker", "volume", "rm"]:
            import shutil

            shutil.rmtree(self.folder(command[-1]), ignore_errors=True)
        return subprocess.CompletedProcess(command, 0, "", "")

    def in_image(self, H, cfg, mounts, words, entry="python"):
        import contextlib
        import io
        import re
        import subprocess

        places = {}
        for mount in mounts:
            source, target = mount.split(":")[:2]
            places[target] = str(source if source.startswith("/") else self.folder(source))

        def here(text: str) -> str:
            return re.sub(r"(?<![\w/])(/v|/from|/to|/in|/out)(?=/|\s|$)", lambda m: places.get(m.group(1), m.group(1)),
                          text)

        words = [here(w) for w in words]
        if entry == "sh":
            return self.shell(["sh", *words], capture_output=True, text=True)
        from brain.console import move as MV

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = MV.main(words[2:])
        return subprocess.CompletedProcess(words, code, out.getvalue(), "")


class _H:
    """./hbp on the destination, standing in."""

    REPO = Path("/nonexistent")

    @staticmethod
    def load(where):
        return {"project": "hbp", "roles": ["spark"], "spark": {}}

    @staticmethod
    def roles_of(cfg):
        return list(cfg["roles"])

    @staticmethod
    def role_profiles(cfg):
        return ["spark"]

    @staticmethod
    def compose(cfg, where, profiles):
        return ["docker", "compose"]

    @staticmethod
    def images_for(cfg):
        return ["hbp:pascal"]


def _landing(tmp_path, monkeypatch):
    """The destination's side of a move over the stand-in, and the stand-in."""
    from brain.console import volumes

    docker = _Volumes(tmp_path / "laptop")
    monkeypatch.setattr(volumes.subprocess, "run", docker.run)
    monkeypatch.setattr(volumes, "_in_image", docker.in_image)
    return volumes.DockerLanding(_H, tmp_path / "laptop" / "settings"), docker


def _send(landing, volumes_dir: Path, names, ident: str):
    """What a move sends, as the destination receives it: each volume packed, its tar in the incoming
    folder; its manifests landed (``land``)."""
    from brain.console import move as MV

    landing.incoming.mkdir(parents=True, exist_ok=True)
    manifests = {v: MV.pack_volume(volumes_dir / v, landing.incoming / f"{v}.tar", v) for v in names}
    assert landing.step("land", {"manifests": manifests, "id": ident})["ok"]
    return manifests


def test_a_move_waits_for_the_life_as_long_as_its_health_check_does(monkeypatch):
    """A move waited 900 s for the life to write its first row there; the life's own health check gives
    it 15 minutes to start and three checks a minute apart (deploy/compose.yaml), and a newborn brain at
    its real size, loaded on a PC's CPU, can take them: the move called the life that was starting a
    failure, stopped it there and started it again here. It waits as long as the health check allows."""
    yaml = pytest.importorskip("yaml")
    from brain.console import move as MV

    def seconds(text):
        return int(text[:-1]) * {"s": 1, "m": 60, "h": 3600}[text[-1]]

    services = yaml.safe_load((hbp.DEPLOY / "compose.yaml").read_text())["services"]
    for role, service in (("brain", "life"), ("world", "world")):
        check = services[service]["healthcheck"]
        allows = seconds(check["start_period"]) + seconds(check["interval"]) * int(check.get("retries", 3))
        assert MV.START_WAIT[role] >= allows, (role, MV.START_WAIT[role], allows)
    clock = [0.0]
    monkeypatch.setattr(MV.time, "monotonic", lambda: clock[0])

    class Slow(MV.Destination):
        def ask(self, step, data, body=b""):
            if step == "running":
                return {"ok": clock[0] > 1000.0, "why": "no new row yet"}
            return {"ok": True, "tar": None}

    class Here(MV.Source):
        def quiet(self, role): return ""
        def stop(self, role): pass
        def start(self, role): pass
        def head(self): return {}
        def record(self, step, data): return ""
        def pack(self, volume, folder): return {"tar": None, "size": 0}

    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        for volume in MV.VOLUMES["brain"]:
            (Path(folder) / f"{volume}.tar").write_bytes(b"")
        move = MV.run(MV.Move("m", "brain", "laptop"), Here(), Slow(), Path(folder), say=lambda text: None,
                      sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    assert move.state == "done", move.steps[-1]


def test_a_retried_move_takes_the_place_of_its_own_copy_and_a_diverged_copy_is_never_started(tmp_path,
                                                                                            monkeypatch):
    """When a move fails after its copy is put in place there (the life did not show it ran in time), the
    destination stopped it and the life started again here; the copy stayed in the part's own volumes
    there, so the same move asked again was refused ("it holds a brain already"), and nothing kept a later
    ./hbp up there from starting that copy: a second life. Now that copy is kept, marked with the move's id,
    and held: ./hbp up there never starts it. The same move asked again (its id, ``volumes.move_id``)
    recognises it as its own and puts the life as it is now in its place, if the copy never lived on; a
    copy that did is never started and never overwritten."""
    pytest.importorskip("torch")
    import test_moves
    from brain.console import move as MV
    from brain.console import volumes
    from brain.research.record import ResearchRecord

    source = tmp_path / "xeon" / "volumes"
    test_moves._life(source)
    landing, docker = _landing(tmp_path, monkeypatch)
    names = list(MV.VOLUMES["brain"])
    real = {v: docker.folder(f"hbp_{v}") for v in names}

    # The first try: checked, landed, put in place; then the life did not show it ran in time.
    assert landing.step("check", {"role": "brain", "volumes": names, "id": "m1"})["ok"]
    _send(landing, source, names, "m1")
    assert landing.step("swap", {"volumes": names, "id": "m1"})["ok"]
    assert all((real[v] / MV.MARK).exists() for v in names)
    assert landing.step("discard", {"volumes": names, "id": "m1"})["ok"]
    assert volumes.held(landing.home)["brain"]["id"] == "m1"
    assert "life=0" in " ".join(volumes.scale_away(landing.home))       # ./hbp up there never starts it
    assert not landing.step("start", {"role": "brain", "id": "other"})["ok"]

    # Here it lived on; the same move asked again goes by its id and takes the copy's place.
    volumes.set_pending(tmp_path / "xeon", "brain", {"id": "m1", "machine": "laptop"})
    assert volumes.move_id(tmp_path / "xeon", "brain", "laptop") == "m1"
    assert volumes.move_id(tmp_path / "xeon", "brain", "other-machine") != "m1"
    with ResearchRecord(source / "record") as record:
        record.event("note", {"text": "lived on here"}, who="entity")
    assert not landing.step("check", {"role": "brain", "volumes": names, "id": "m2"})["ok"]   # another move
    assert landing.step("check", {"role": "brain", "volumes": names, "id": "m1"})["ok"]
    _send(landing, source, names, "m1")
    assert landing.step("swap", {"volumes": names, "id": "m1"})["ok"]
    assert "lived on here" in "".join(p.read_text() for p in (real["record"] / "days").glob("*.jsonl"))
    calls = len(docker.ran)
    assert landing.step("start", {"role": "brain", "id": "m1"})["ok"]
    assert "brain" not in volumes.held(landing.home) and len(docker.ran) > calls

    # A copy that lived on there after a failed start: never overwritten, never started.
    assert landing.step("discard", {"volumes": names, "id": "m1"})["ok"]
    (real["record"] / "days" / "lived-there.jsonl").write_text("{}\n")
    _send(landing, source, names, "m1")
    said = landing.step("swap", {"volumes": names, "id": "m1"})
    assert not said["ok"] and "lived on" in said["why"]
    assert (real["record"] / "days" / "lived-there.jsonl").exists() and volumes.held(landing.home)["brain"]


# ------------------------------------------------------------------ the old machine's copy, after a move
def test_after_a_move_the_old_machines_copy_is_never_acted_on_as_the_life(tmp_path, monkeypatch, capsys):
    """After ./hbp move brain, the old machine keeps its copy (never deleted). Only ./hbp up knew (it kept
    the life's containers down); ./hbp trip out sent that stale copy on a trip, ./hbp enrol enrolled into it,
    ./hbp backup and the nightly backup backed it up as the life (its nights pushing the living one's out
    of the backups), and ./hbp restore brought a backup back into it: a second life. Now the move leaves a
    note beside the data (each volume's .hbp-move.json, state moved) as well as in the settings, and each
    of those refuses, saying where the life lives now; ./hbp up says so too. The owner removes the copy
    only by asking (./hbp moved --remove brain, the machine typed or --yes), and only volumes whose note
    says they are that move's copy."""
    from brain.console import move as MV
    from brain.console import volumes

    _set_up_the_pc(tmp_path, monkeypatch)
    home = tmp_path / "hbp"
    cfg = hbp.load(home)
    cfg["_home"] = str(home)
    # The move, done: its note beside the data (the source's own step) and in the settings.
    docker = _Volumes(tmp_path / "owner")
    for volume in MV.VOLUMES["brain"]:
        docker.folder(f"hbp_{volume}").mkdir(parents=True)
    monkeypatch.setattr(volumes, "_in_image", docker.in_image)
    volumes.DockerSource(hbp, cfg, home, lambda step, data: "").mark_moved("brain", "bigbox", "m7")
    note = json.loads((docker.folder("hbp_life-home") / MV.MARK).read_text())
    assert note == {"id": "m7", "role": "brain", "state": "moved", "to": "bigbox"}
    volumes.mark_moved(home, "brain", "bigbox", "m7")
    voice = tmp_path / "me.wav"
    voice.write_bytes(b"RIFF")
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "life-home.tar").write_bytes(b"")
    for words in (["trip", "out", "--host", "me@gpu.example"], ["enrol", "--voice", str(voice)],
                  ["backup", str(tmp_path / "dir")], ["backup", "--now"], ["restore", str(tmp_path / "old")]):
        with pytest.raises(SystemExit, match="lives on bigbox now"):
            _run(tmp_path, monkeypatch, *words)
    assert "backup" not in hbp.role_profiles(dict(cfg, backup={"to": "kari@nas:/b"}))
    code, ran = _run(tmp_path, monkeypatch, "up")
    assert code == 0 and "lives on bigbox now" in capsys.readouterr().out
    up = next(c for c in ran if "up" in c and "-d" in c)
    assert "life=0" in up and "writer=0" in up

    # The settings lost (or restored from before the move): the note beside the data still says it.
    (home / "move" / "moved.json").unlink()

    class Docker(hbp.Docker):
        def __init__(self):
            self.dry, self.verbose, self.ran = False, False, []     # real, but every command stood in for

        def run(self, command, check=True, input=None, capture=False, cwd=None):
            self.ran.append(list(command))
            exists = command[:3] == ["docker", "volume", "inspect"] and docker.folder(command[3]).exists()
            return hbp.subprocess.CompletedProcess(command, 0 if exists or command[:3] != ["docker", "volume", "inspect"]
                                                   else 1, "", "")

        def output(self, command, check=True):
            self.ran.append(list(command))
            if "-v" in command and command[-1].startswith("cat /v/"):
                volume = command[command.index("-v") + 1].split(":")[0]
                path = docker.folder(volume) / MV.MARK
                return path.read_text() if path.exists() else ""
            return ""

    monkeypatch.setattr(hbp, "images_for", lambda cfg: ["hbp:pascal"])
    real = Docker()
    assert hbp.moved_parts(cfg, home, real)["brain"]["to"] == "bigbox"
    assert volumes.moved_away(home)["brain"]["to"] == "bigbox"                    # written back
    # Removed only when asked, and only what the note says is that move's copy.
    monkeypatch.setattr(hbp, "prepared", lambda args: (cfg, home, real))
    assert hbp.main(["moved", "--remove", "brain"]) == 1                          # no terminal, no --yes
    assert not [c for c in real.ran if c[:3] == ["docker", "volume", "rm"]]
    assert hbp.main(["moved", "--remove", "brain", "--yes"]) == 0
    removed = {c[-1] for c in real.ran if c[:3] == ["docker", "volume", "rm"]}
    assert removed == {"hbp_life-home", "hbp_selfchange-state", "hbp_record", "hbp_record-home"}   # the gateway's kept
    assert volumes.moved_away(home)["brain"]["to"] == "bigbox"                    # still never started here


# ------------------------------------------------------------------ the world, moved off a one-machine install
def test_a_world_moved_off_one_machine_is_reached_through_the_door(tmp_path, monkeypatch):
    """On one machine (./hbp setup all) the life reaches its world beside it by name, and nothing could
    point it elsewhere: after ./hbp move world BIGBOX the world's containers were kept down here, the door
    had no relay (one machine: no world target), the life's ``world`` named the one beside it that no
    longer ran, and ./hbp visit and the speech recogniser kept to this machine: the life had no world. Now
    the move checks first that the machine resolves to a home address (else it refuses, saying the command
    that gives it), records it (``spark.world``), and ./hbp up here makes the life reach it through the door,
    the speech recogniser answer the home network, ./hbp visit go there, and the nightly backup leave the
    copy kept here out."""
    pytest.importorskip("yaml")
    import test_wiring
    from brain.console import volumes

    cfg = _set_up_the_pc(tmp_path, monkeypatch)
    home = tmp_path / "hbp"

    def resolver(table):
        def resolve(host, port):
            if host not in table:
                raise OSError("no such name")
            return [(2, 1, 6, "", (table[host], port))]
        return resolve

    # Refused, saying how, where the machine does not resolve to the home network from here.
    for table in ({}, {"bigbox": "93.184.216.34"}):
        address, why = volumes.world_address(cfg, "bigbox", resolver(table))
        assert not address and "./hbp setup all --world ADDRESS" in why and "./hbp move world bigbox" in why
    assert volumes.world_address(cfg, "bigbox", resolver({"bigbox": "192.168.1.30"})) == ("bigbox", "")
    _run(tmp_path, monkeypatch, "setup", "all", "--world", "192.168.1.30", "--no-build")       # its address given
    cfg = hbp.load(home)
    assert volumes.world_address(cfg, "bigbox", resolver({"192.168.1.30": "192.168.1.30"})) == ("192.168.1.30", "")
    before = test_wiring.render(dict(cfg, _home=str(home)), home)
    assert before["services"]["asr"]["ports"] == ["127.0.0.1:8300:8300"]

    # Moved (the move's own steps here: the settings, then ./hbp up).
    volumes.mark_moved(home, "world", "bigbox", "w1")
    volumes.after_world_move(hbp, home, "192.168.1.30")
    cfg = hbp.load(home)
    cfg["_home"] = str(home)
    deployed = test_wiring.render(cfg, home)
    gateway = hbp.net_hosts(cfg["nets"]["life"])[0]
    assert f"listen {gateway}:8800; allow {cfg['nets']['life']}; deny all; proxy_pass 192.168.1.30:8800;" in deployed["door"]
    life = deployed["services"]["life"]
    assert deployed["env"]["HBP_WORLD_ALIAS"] == "world" and f"world:{gateway}" in life["extra_hosts"]
    assert life["environment"]["WORLD"] == "ws://world:8800"
    assert deployed["services"]["asr"]["ports"] == ["0.0.0.0:8300:8300"]      # the world there asks it
    assert hbp.visit_world(cfg) == "192.168.1.30:8800"
    assert "world-home" not in hbp.backup_volumes(cfg)
    cfg["backup"]["to"] = "kari@nas:/b"
    assert "compose.backup-world.yaml" not in [p.name for p in hbp.compose_files(cfg)]
    _, ran = _run(tmp_path, monkeypatch, "up")
    up = next(c for c in ran if "up" in c and "-d" in c)
    assert "world=0" in up and "people=0" in up and "life=0" not in up
