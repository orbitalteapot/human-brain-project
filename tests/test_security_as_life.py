"""What the owner runs as the life's account runs inside the life's own sandbox
(``deploy/as_life.py``; docs/security-review.md, H1; found in the deployment rehearsal).

``sudo -u hbp-life`` gave a fork, a live protocol with measures, ``fork deposit``, git in
the life's clone and the life pass of a withdrawal none of ``hbp-life.service``'s sandbox:
the internet was open to code the life may have written. The wrapper runs them in a
transient systemd unit with the unit's own settings. systemd is not PID 1 here, so a fake
``systemd-run`` (and ``sudo``, ``systemctl``) on ``PATH`` takes the call: it records the
command line, and runs the command as systemd would, reading ``$`` the way PID 1 reads a
service's command line. What can only be seen on a machine with systemd (the sandbox
holding, the internet refused) is in docs/rehearsal.md's checklist."""

from __future__ import annotations

import importlib.util
import json
import os
import pwd
import re
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "deploy" / "as_life.py"
UNIT = REPO / "deploy" / "systemd" / "system" / "hbp-life.service"


def _load():
    spec = importlib.util.spec_from_file_location("as_life", WRAPPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


as_life = _load()

FAKE_SYSTEMD_RUN = r'''#!{python}
# systemd-run, as far as these tests need it: --version; the call recorded; the command run
# as PID 1 would run a service's command line (${NAME} and $NAME expanded, $$ read as $),
# unless --expand-environment=no, which only systemd 254 and later take.
import json, os, re, signal, subprocess, sys, time
version = int(os.environ.get("FAKE_SYSTEMD_VERSION", "255"))
args = sys.argv[1:]
if args == ["--version"]:
    print(f"systemd {version} (fake)")
    sys.exit(0)
with open(os.environ["FAKE_CAPTURE"], "a") as out:
    out.write(json.dumps(args) + "\n")
options, command = args[:args.index("--")], args[args.index("--") + 1:]
if version < 254 and any(o.startswith("--expand-environment") for o in options):
    print("systemd-run: unrecognized option '--expand-environment=no'", file=sys.stderr)
    sys.exit(1)
if "--expand-environment=no" not in options:
    def expand(word):
        return re.sub(r"\$\$|\$\{(\w+)\}|\$(\w+)",
                      lambda m: "$" if m.group(0) == "$$" else os.environ.get(m.group(1) or m.group(2), ""), word)
    command = command[:1] + [expand(w) for w in command[1:]]
if os.environ.get("FAKE_INTERRUPT"):
    os.kill(os.getppid(), signal.SIGINT)        # Ctrl-C, as the terminal sends it to the group
    time.sleep(0.3)
if os.environ.get("FAKE_RUN", "1") == "1":
    sys.exit(subprocess.call(command))
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
'''

FAKE_SUDO = r'''#!{python}
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_SUDO_CAPTURE"], "a") as out:
    out.write(json.dumps(args) + "\n")
if args[:1] == ["-u"]:
    args = args[2:]
if args[:1] == ["--"]:
    args = args[1:]
os.execvp(args[0], args)
'''

FAKE_SYSTEMCTL = r'''#!{python}
import json, os, sys
with open(os.environ["FAKE_SYSTEMCTL_CAPTURE"], "a") as out:
    out.write(json.dumps(sys.argv[1:]) + "\n")
'''

#: Prints its arguments, folder, umask and two variables, as JSON.
SHOW = ("import json, os, sys; m = os.umask(0); os.umask(m); print(json.dumps({'argv': sys.argv[1:], "
        "'cwd': os.getcwd(), 'umask': m, 'FOO': os.environ.get('FOO'), 'HOME': os.environ.get('HOME')}))")


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """systemd-run, sudo and systemctl on PATH, each recording how it was called."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, text in (("systemd-run", FAKE_SYSTEMD_RUN), ("sudo", FAKE_SUDO), ("systemctl", FAKE_SYSTEMCTL)):
        path = bin_ / name
        path.write_text(text.replace("{python}", sys.executable, 1))
        path.chmod(0o755)
    captures = {name: tmp_path / f"{name}.jsonl" for name in ("systemd-run", "sudo", "systemctl")}
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_CAPTURE", str(captures["systemd-run"]))
    monkeypatch.setenv("FAKE_SUDO_CAPTURE", str(captures["sudo"]))
    monkeypatch.setenv("FAKE_SYSTEMCTL_CAPTURE", str(captures["systemctl"]))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    def calls(name):
        path = captures[name]
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return calls


@pytest.fixture
def systemd(monkeypatch):
    monkeypatch.setattr(as_life, "systemd_runs", lambda: True)


def _service(path: Path):
    """The [Service] settings, read here as plainly as possible (not with the wrapper's reader)."""
    out, section = [], ""
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line
        elif section == "[Service]" and line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out.append((key, value))
    return out


def _properties(call):
    return [call[i + 1] for i, word in enumerate(call[:call.index("--")]) if word == "-p"]


# ------------------------------------------------------------------ the unit's own sandbox
def test_the_run_gets_exactly_the_life_units_sandbox(fakes, systemd, monkeypatch, capfd):
    monkeypatch.setenv("FAKE_RUN", "0")
    monkeypatch.setenv("FAKE_EXIT", "7")
    assert as_life.main(["--unit-file", str(UNIT), "--", "/bin/true"]) == 7      # its exit code, passed on
    (call,) = fakes("systemd-run")
    options = call[:call.index("--")]
    assert call[call.index("--") + 1:] == ["/bin/true"]
    for flag in ("--uid=hbp-life", "--gid=hbp-life", "--pipe", "--wait", "--collect", "--expand-environment=no"):
        assert flag in options, flag
    # Every setting of the unit but how it starts and restarts, in its order, word for word.
    unit = _service(UNIT)
    expected = [f"{k}={v}" for k, v in unit if k not in as_life.NOT_FOR_A_RUN]
    assert _properties(call) == expected
    for setting in ("IPAddressDeny=any",
                    "IPAddressAllow=localhost link-local multicast 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 "
                    "100.64.0.0/10 fc00::/7",
                    "ProtectSystem=strict", "ProtectHome=yes",
                    # Its code read-only (the self-change gate's), its own folders in it its own.
                    "ReadOnlyPaths=/srv/hbp/life/human-brain-project",
                    "NoNewPrivileges=yes", "PrivateTmp=yes", "UMask=0077",
                    "InaccessiblePaths=-/srv/hbp/research -/srv/hbp/record -/etc/hbp/record.env",
                    "EnvironmentFile=/etc/hbp/life.env", "WorkingDirectory=/srv/hbp/life/human-brain-project",
                    "ProtectKernelTunables=yes", "ProtectControlGroups=yes", "LockPersonality=yes"):
        assert setting in expected, setting                 # the unit has it, so the run has it
    assert any(p.startswith("ReadWritePaths=/srv/hbp/life -/srv/hbp/life/human-brain-project/checkpoints ")
               for p in expected)
    assert any(p.startswith("Environment=") and "HBP_RECORD_SOCKET=/run/hbp-record/record.sock" in p
               and "HOME=/srv/hbp/life" in p for p in expected)
    # What a run must not take: its command line, Restart=always (it would run again), the
    # life's priority; the account goes by --uid and --gid.
    keys = {p.split("=", 1)[0] for p in _properties(call)}
    assert not keys & {"ExecStart", "Restart", "RestartSec", "Type", "Nice", "User", "Group"}
    assert {k for k, _ in unit} - keys <= as_life.NOT_FOR_A_RUN
    # The unit's description names nobody's arguments (every local account can read it).
    description = next(o for o in options if o.startswith("--description="))
    assert "/bin/true" not in description
    unit_name = next(o for o in options if o.startswith("--unit="))
    assert re.fullmatch(r"--unit=hbp-as-life-\d+-[0-9a-f]{6}\.service", unit_name)


def test_the_sandbox_is_read_from_the_unit_each_time_so_the_two_cannot_drift(fakes, systemd, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_RUN", "0")
    unit = tmp_path / "hbp-life.service"
    text = UNIT.read_text().replace("LockPersonality=yes", "LockPersonality=yes\nProtectProc=invisible\n"
                                    "SystemCallFilter=@system-service \\\n    ~@privileged")
    unit.write_text(text)
    drop_ins = tmp_path / "hbp-life.service.d"
    drop_ins.mkdir()
    (drop_ins / "10-tighter.conf").write_text("[Service]\nIPAddressAllow=\nIPAddressAllow=192.168.1.0/24\n")
    assert as_life.main(["--unit-file", str(unit), "--", "/bin/true"]) == 0
    properties = _properties(fakes("systemd-run")[-1])
    assert "ProtectProc=invisible" in properties
    assert "SystemCallFilter=@system-service      ~@privileged" in properties   # a continued line, joined
    # A drop-in comes after the unit, as systemd reads it: an empty value resets the list.
    assert properties[-2:] == ["IPAddressAllow=", "IPAddressAllow=192.168.1.0/24"]
    # By default the unit is asked of systemd itself (its file and every drop-in).
    monkeypatch.setattr(as_life.subprocess, "run", lambda line, **_: subprocess.CompletedProcess(
        line, 0, stdout=f"# {unit}\n{text}" if line[1] == "cat" else "systemd 255 (fake)\n", stderr=""))
    assert as_life.main(["--", "/bin/true"]) == 0
    assert "ProtectProc=invisible" in _properties(fakes("systemd-run")[-1])


def test_a_unit_that_runs_as_another_account_or_needs_specifiers_is_refused(fakes, systemd, tmp_path, capfd):
    other = tmp_path / "other.service"
    other.write_text(UNIT.read_text().replace("User=hbp-life", "User=hbp-record"))
    assert as_life.main(["--unit-file", str(other), "--", "/bin/true"]) == as_life.REFUSED
    assert "runs as 'hbp-record', not hbp-life" in capfd.readouterr().err
    special = tmp_path / "special.service"
    special.write_text(UNIT.read_text().replace("ReadWritePaths=/srv/hbp/life", "ReadWritePaths=%h"))
    assert as_life.main(["--unit-file", str(special), "--", "/bin/true"]) == as_life.REFUSED
    assert "specifier" in capfd.readouterr().err
    assert fakes("systemd-run") == []                                              # nothing ran


# ------------------------------------------------------------------ the command, word for word
TRICKY = ["$HOME", "${PATH}", "$$", "a b", "'single'", '"double"', "; touch /tmp/as-life-injected",
          "$(id)", "`id`", "%h %n", "back\\slash", "--", "-p", "ExecStartPre=/bin/false", "x=y", "\n", ""]


@pytest.mark.parametrize("version", [255, 249])
def test_the_command_reaches_the_run_word_for_word(fakes, systemd, monkeypatch, capfd, version):
    """No shell reads it, and PID 1's own reading of $ is turned off (systemd 254 and
    later) or undone ($$, before): the words arrive as they were given."""
    monkeypatch.setenv("FAKE_SYSTEMD_VERSION", str(version))
    command = [sys.executable, "-c", SHOW, *TRICKY]
    assert as_life.main(["--unit-file", str(UNIT), "--", *command]) == 0
    shown = json.loads(capfd.readouterr().out.strip().splitlines()[-1])
    assert shown["argv"] == TRICKY
    assert not Path("/tmp/as-life-injected").exists()
    (call,) = fakes("systemd-run")
    assert ("--expand-environment=no" in call) == (version >= 254)
    assert call[call.index("--") + 1:] == (command if version >= 254
                                           else command[:1] + [w.replace("$", "$$") for w in command[1:]])
    # The fake does read $ as PID 1 does: unescaped, a word would have changed.
    monkeypatch.setenv("FAKE_SYSTEMD_VERSION", "249")
    done = subprocess.run(["systemd-run", "--", sys.executable, "-c", SHOW, "$HOME"], capture_output=True,
                          text=True)
    assert json.loads(done.stdout)["argv"] == [os.environ.get("HOME", "")]


def test_its_own_options_end_where_the_command_begins():
    assert as_life._split(["--cwd", "/srv/hbp/code", "python", "--cwd", "x"]) == \
        (["--cwd", "/srv/hbp/code"], ["python", "--cwd", "x"])
    assert as_life._split(["--no-sandbox", "--", "--dry-run"]) == (["--no-sandbox"], ["--dry-run"])
    assert as_life._split(["--unit-file=u", "git", "log"]) == (["--unit-file=u"], ["git", "log"])
    for program in ("$HOME/x", "A=1", "-p"):
        with pytest.raises(as_life.Refused):
            as_life._plain_program([program])


def test_through_sudo_unless_it_is_root_and_in_another_folder_when_asked(monkeypatch):
    settings = [("WorkingDirectory", "/srv/hbp/life/human-brain-project"), ("UMask", "0077")]
    monkeypatch.setattr(as_life.os, "geteuid", lambda: 1000)
    line = as_life.sandboxed_command(["git", "log"], "hbp-life", "hbp-life", settings, "/usr/bin/systemd-run",
                                     cwd="/srv/hbp/code", sudo="/usr/bin/sudo")
    assert line[:3] == ["/usr/bin/sudo", "--", "/usr/bin/systemd-run"]
    assert ["-p", "WorkingDirectory=/srv/hbp/code"] == line[line.index("-p"):line.index("-p") + 2]
    assert "WorkingDirectory=/srv/hbp/life/human-brain-project" not in line
    monkeypatch.setattr(as_life.os, "geteuid", lambda: 0)
    assert as_life.sandboxed_command(["git"], "hbp-life", "hbp-life", settings, "/usr/bin/systemd-run")[0] == \
        "/usr/bin/systemd-run"


def test_its_standard_input_and_output_pass_through(fakes, systemd, tmp_path):
    """A withdrawal's life pass reads its plan on standard input and answers on standard
    output; enrolment pipes in a registry entry."""
    done = subprocess.run([sys.executable, "-c",
                           "import importlib.util, sys; s = importlib.util.spec_from_file_location('a', sys.argv[1]); "
                           "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                           "m.systemd_runs = lambda: True; sys.exit(m.main(sys.argv[2:]))",
                           str(WRAPPER), "--unit-file", str(UNIT), "--", "cat"],
                          input='{"plan": "theirs"}\n', capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout == '{"plan": "theirs"}\n'


def test_ctrl_c_stops_the_runs_unit_too(fakes, tmp_path, monkeypatch):
    """Ctrl-C reaches systemd-run, which may stop waiting while the run goes on: the wrapper
    waits for it, then stops the unit by name (the life's KillSignal: SIGINT, time to save)."""
    monkeypatch.setenv("FAKE_INTERRUPT", "1")
    monkeypatch.setenv("FAKE_RUN", "0")
    done = subprocess.run([sys.executable, "-c",
                           "import importlib.util, sys; s = importlib.util.spec_from_file_location('a', sys.argv[1]); "
                           "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                           "m.systemd_runs = lambda: True; sys.exit(m.main(sys.argv[2:]))",
                           str(WRAPPER), "--unit-file", str(UNIT), "--", "/bin/true"],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 130, done.stderr
    (call,) = fakes("systemd-run")
    unit_name = next(o for o in call if o.startswith("--unit=")).split("=", 1)[1]
    assert fakes("systemctl") == [["stop", "--", unit_name]]
    assert f"stopping {unit_name}" in done.stderr


# ------------------------------------------------------------------ without systemd
def test_without_systemd_it_refuses_and_runs_nothing(fakes, monkeypatch, capfd):
    monkeypatch.setattr(as_life, "systemd_runs", lambda: False)
    assert as_life.main(["--unit-file", str(UNIT), "--", "/bin/echo", "hello"]) == as_life.REFUSED
    err = capfd.readouterr().err
    assert "systemd is not running this machine" in err and "Nothing was run" in err and "--no-sandbox" in err
    assert fakes("systemd-run") == [] and fakes("sudo") == []
    # Here, for real: systemd is not PID 1 in this container.
    if not Path("/run/systemd/system").is_dir():
        done = subprocess.run([sys.executable, str(WRAPPER), "--unit-file", str(UNIT), "--", "/bin/true"],
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == as_life.REFUSED and "not PID 1" in done.stderr
    # systemd, but no systemd-run.
    monkeypatch.setattr(as_life, "systemd_runs", lambda: True)
    monkeypatch.setenv("PATH", "/nonexistent")
    assert as_life.main(["--unit-file", str(UNIT), "--", "/bin/true"]) == as_life.REFUSED
    assert "no systemd-run" in capfd.readouterr().err
    assert as_life.main(["--unit-file", str(UNIT)]) == as_life.USAGE                  # no command


def test_no_sandbox_runs_as_before_with_a_warning_that_is_logged(fakes, monkeypatch, capfd, tmp_path):
    monkeypatch.setattr(as_life, "systemd_runs", lambda: False)
    me = pwd.getpwuid(os.geteuid()).pw_name
    work = tmp_path / "clone"
    work.mkdir()
    unit = tmp_path / "hbp-life.service"
    unit.write_text(f"[Service]\nUser={me}\nUMask=0077\nWorkingDirectory={work}\n"
                    f"Environment=FOO=bar HOME={tmp_path}\nIPAddressDeny=any\n")
    command = [sys.executable, "-c", SHOW, *TRICKY, "--name", "Anna"]
    assert as_life.main(["--no-sandbox", "--account", me, "--unit-file", str(unit), "--", *command]) == 0
    out, err = capfd.readouterr()
    shown = json.loads(out.strip().splitlines()[-1])
    assert shown["argv"] == [*TRICKY, "--name", "Anna"]                      # through sh, word for word
    assert shown["cwd"] == str(work) and shown["umask"] == 0o077
    assert shown["FOO"] == "bar" and shown["HOME"] == str(tmp_path)
    assert not Path("/tmp/as-life-injected").exists()
    assert "WARNING" in err and "WITHOUT its sandbox" in err and "internet" in err
    log = tmp_path / "state" / "hbp" / "as-life.log"
    assert f"logged in {log}" in err
    (line,) = log.read_text().splitlines()
    assert f"as {me} WITHOUT its sandbox" in line and "systemd is not running here" in line and str(work) in line
    assert line.endswith(f": {sys.executable} (and {len(command) - 1} more arguments)")   # never the arguments
    assert "Anna" not in line
    assert stat.S_IMODE(log.stat().st_mode) == 0o600 and stat.S_IMODE(log.parent.stat().st_mode) == 0o700
    assert fakes("systemd-run") == []

    # Another account: through sudo -u, the shell's script fixed, everything else its arguments.
    try:
        other = pwd.getpwnam("nobody").pw_name
    except KeyError:
        pytest.skip("no account 'nobody' here")
    unit.write_text(unit.read_text().replace(f"User={me}", f"User={other}"))
    assert as_life.main(["--no-sandbox", "--account", other, "--unit-file", str(unit), "--", *command]) == 0
    (call,) = fakes("sudo")
    assert call[:5] == ["-u", other, "--", "sh", "-c"]
    assert call[5] == 'umask "$1" && cd -- "$2" && shift 2 && exec env "$@"'
    assert call[-len(command):] == command
    assert json.loads(capfd.readouterr().out.strip().splitlines()[-1])["argv"] == [*TRICKY, "--name", "Anna"]


def test_the_dry_run_prints_the_line_and_runs_nothing(fakes, monkeypatch, capfd):
    monkeypatch.setattr(as_life, "systemd_runs", lambda: False)
    assert as_life.main(["--dry-run", "--unit-file", str(UNIT), "--", "git", "log", "a b"]) == 0
    out, err = capfd.readouterr()
    words = shlex.split(out)
    # Through sudo unless this is root (a CI runner is not): `sudo -- systemd-run ... -- git ...`.
    start = next(i for i, word in enumerate(words) if Path(word).name == "systemd-run")
    assert words[:start] == ([] if os.geteuid() == 0 else [shutil.which("sudo"), "--"])
    run = words[start:]
    assert run[run.index("--") + 1:] == ["git", "log", "a b"] and "-p" in run
    assert "it would refuse" in err and fakes("systemd-run") == [] and fakes("sudo") == []


# ------------------------------------------------------------------ the life pass of a withdrawal
def test_the_life_pass_runs_through_the_wrapper_in_the_owners_checkout(tmp_path):
    from brain.research import governance as gov

    runner = gov.LifeRunner(account="nobody-here-42", python="/venv/bin/python", code=tmp_path,
                            home="/srv/hbp/life")
    command = runner.command("forget")
    assert command[:8] == ["/venv/bin/python", str(tmp_path / "deploy" / "as_life.py"), "--account",
                           "nobody-here-42", "--cwd", str(tmp_path), "--", "env"]
    assert command[8:13] == ["HOME=/srv/hbp/life", "PYTHONDONTWRITEBYTECODE=1", "/venv/bin/python", "-m",
                             "brain.research.governance"]
    assert "--no-sandbox" not in command and "sudo" not in command
    loose = gov.LifeRunner(account="nobody-here-42", python="/venv/bin/python", code=tmp_path,
                           home="/srv/hbp/life", sandbox=False).command("forget")
    assert loose[:loose.index("--")] == command[:command.index("--")] + ["--no-sandbox"]


def test_withdraw_no_sandbox_reaches_the_life_pass(monkeypatch, tmp_path):
    from brain.research import governance as gov
    from brain.research import participants as p

    seen = {}

    class Runner:
        def __init__(self, paths, account, sandbox=True):
            seen.update(account=account, sandbox=sandbox)

    monkeypatch.setattr(gov, "LifeRunner", Runner)
    monkeypatch.setattr(gov, "withdraw_split", lambda *a, **k: "report")
    for given, sandbox in (([], True), (["--no-sandbox"], False)):
        parser = __import__("argparse").ArgumentParser()
        p._store_arguments(parser)
        args = parser.parse_args(given)
        assert p._withdraw_between_accounts(args, "/run/x.sock", "R01", True) == "report"
        assert seen == {"account": "hbp-life", "sandbox": sandbox}


# ------------------------------------------------------------------ the documented commands
DOCS = ("docs/operations.md", "docs/setup.md", "docs/research/protocols.md", "docs/research/governance.md",
        "deploy/README.md", "deploy/accounts.sh", "deploy/systemd/system/hbp-coordinator.service")


def test_every_documented_command_as_the_life_goes_through_the_wrapper():
    for doc in DOCS:
        text = (REPO / doc).read_text()
        # A command, that is: the prose may still name sudo -u hbp-life, to say it is not used.
        assert not re.search(r"sudo (--preserve-env\S* )?-u hbp-life\s+(sh|git|env|python|rm|cat|/)", text), doc
        # The admin token is no longer lent through the environment (tests/test_security_life_account.py).
        assert "preserve-env" not in text and "export WORLD_ADMIN_TOKEN" not in text, doc
    operations = (REPO / "docs/operations.md").read_text()
    assert "IN_LIFE=/srv/hbp/code/deploy/as_life.py" in operations
    assert "--lent-admin-token-file" in operations
    checklist = (REPO / "docs/rehearsal.md").read_text().split("## Checklist for the real machines", 1)[1]
    assert "as_life.py" in checklist and "internet" in checklist
    # The sudo -u hbp-life left there are probes, on purpose without the sandbox: files read by
    # their modes alone, and the internet open to curl where the wrapper's run is refused.
    for line in checklist.splitlines():
        for found in re.finditer(r"sudo -u hbp-life (\S+)", line):
            assert found.group(1) in ("cat", "curl"), line
