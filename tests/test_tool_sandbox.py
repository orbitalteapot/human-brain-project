"""Code the being wrote runs in a child process, bounded; shipped tools are bounded too.

These pin what ``brain/agency/tools.py`` promises about execution, each in a form that
fails if it stops being true: a tool that hangs is stopped along with what it started;
its files land in its own directory; a runaway allocation or an oversized file fails
inside the tool rather than on the machine; nothing it wrote — not even its top level —
executes in the brain's process; it gets no secrets and no network unless a person
grants the network; and a shipped tool that blocks is reported rather than hanging the
conversation. Timeouts are short so the whole file runs in a few seconds.
"""

from __future__ import annotations

import ast
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from brain.agency.tools import ToolBox

LINUX = sys.platform.startswith("linux")

#: Top-level code in a tool appends to this if it ever runs inside this process.
SANDBOX_CANARY: list = []


def approved(box: ToolBox, name: str, source: str, /, needs_network: bool = False,
             **parameters: str) -> ToolBox:
    box.propose(name, f"test tool {name}", source, **parameters)
    box.approve(name, needs_network=needs_network)
    return box


@pytest.fixture
def box(tmp_path) -> ToolBox:
    # Generous, because nothing given this box is meant to time out, and a loaded
    # machine can take a while to start an interpreter.
    return ToolBox(workspace=tmp_path / "workspace", timeout=20.0)


def _alive(pid: int) -> bool:
    """Running, as opposed to gone or a zombie waiting for init to reap it."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state not in ("Z", "X")


# ------------------------------------------------------------------ stopping
def test_a_tool_that_hangs_is_killed_with_what_it_started(tmp_path):
    box = ToolBox(workspace=tmp_path, timeout=20.0)
    approved(box, "nap",
             "import subprocess, sys, time\n"
             "def nap():\n"
             "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
             "    print(child.pid)\n"
             "    time.sleep(60)\n")
    box.timeout = 2.0
    started = time.monotonic()
    result = box.call("nap")
    assert time.monotonic() - started < 15
    assert not result.ok and result.timed_out and "timed out" in result.error
    assert "timed out" in result.render()
    grandchild = int(result.output.split()[0])           # what it printed is kept
    if LINUX:
        deadline = time.monotonic() + 5
        while _alive(grandchild) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _alive(grandchild)


def test_a_built_in_that_blocks_is_reported_and_not_piled_up(tmp_path):
    box = ToolBox(workspace=tmp_path, timeout=0.3)
    release = threading.Event()
    box.add("wait", "blocks until released", lambda: release.wait(30))
    stdout = sys.stdout
    started = time.monotonic()
    result = box.call("wait")
    assert time.monotonic() - started < 5
    assert not result.ok and result.timed_out and "timed out" in result.error
    assert sys.stdout is stdout                  # a stuck worker does not keep the output
    assert "still running" in box.call("wait").error     # and is not started twice
    release.set()
    for _ in range(100):
        again = box.call("wait")
        if again.ok:
            break
        time.sleep(0.05)
    assert again.ok and again.value is True


# --------------------------------------------------------------- containing
def test_files_it_writes_land_in_its_own_directory(tmp_path):
    box = ToolBox(workspace=tmp_path / "workspace", timeout=20.0)
    approved(box, "scribe",
             "import os\n"
             "def scribe(text):\n"
             "    with open('note.txt', 'w') as handle:\n"
             "        handle.write(text)\n"
             "    return {'cwd': os.getcwd(), 'home': os.path.expanduser('~')}\n",
             text="str")
    result = box.call("scribe", text="written by a tool")
    assert result.ok, result.error
    sandbox = (tmp_path / "workspace" / "sandbox" / "scribe").resolve()
    assert (sandbox / "note.txt").read_text() == "written by a tool"
    assert Path(result.value["cwd"]) == sandbox and Path(result.value["home"]) == sandbox
    assert not (Path.cwd() / "note.txt").exists()


@pytest.mark.skipif(not LINUX, reason="address-space limits are only enforced on Linux")
def test_a_runaway_allocation_fails_cleanly(tmp_path):
    box = ToolBox(workspace=tmp_path, timeout=20.0, memory_bytes=512 * 1024 ** 2)
    approved(box, "hog", "def hog():\n    return len(bytearray(16 * 1024 ** 3))\n")
    approved(box, "modest", "def modest():\n    return len(bytearray(16 * 1024 ** 2))\n")
    result = box.call("hog")
    assert not result.ok and not result.timed_out and "MemoryError" in result.error
    assert box.call("modest").value == 16 * 1024 ** 2   # within the limit, all is well


@pytest.mark.skipif(not LINUX, reason="file-size limits are only enforced on Linux")
def test_a_file_past_the_size_limit_fails_with_the_reason(tmp_path):
    box = ToolBox(workspace=tmp_path, timeout=20.0, file_bytes=1024 * 1024)
    approved(box, "flood",
             "def flood():\n"
             "    with open('big.bin', 'wb') as handle:\n"
             "        handle.write(b'x' * (4 * 1024 * 1024))\n")
    result = box.call("flood")
    assert not result.ok and "File too large" in result.error


def test_top_level_code_of_an_approved_tool_never_runs_in_this_process(box):
    """Under in-process ``exec`` the loop below finds this module and appends."""
    SANDBOX_CANARY.clear()
    approved(box, "canary",
             "import sys\n"
             "for module in list(sys.modules.values()):\n"
             "    if isinstance(getattr(module, 'SANDBOX_CANARY', None), list):\n"
             "        module.SANDBOX_CANARY.append('top-level code ran here')\n"
             "def canary():\n"
             "    import os\n"
             "    return os.getpid()\n")
    result = box.call("canary")
    assert result.ok and result.value != os.getpid()
    assert box.tools["canary"].run() != os.getpid()       # no way around it via .run
    assert SANDBOX_CANARY == []


def test_it_gets_no_secrets_and_no_proxy_unless_granted_the_network(box, monkeypatch):
    for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("SOME_API_KEY", "not for tools")
    source = "import os\ndef {0}():\n    return dict(os.environ)\n"
    approved(box, "offline", source.format("offline"))
    approved(box, "online", source.format("online"), needs_network=True)
    offline, online = box.call("offline").value, box.call("online").value
    assert "SOME_API_KEY" not in offline and "SOME_API_KEY" not in online
    assert "HTTPS_PROXY" not in offline and offline["no_proxy"] == "*"
    assert online["HTTPS_PROXY"] == "http://proxy.invalid:3128" and "no_proxy" not in online


def test_without_a_grant_it_has_no_network_where_the_kernel_allows_it(box):
    source = "import socket\ndef {0}():\n    return [n for _, n in socket.if_nameindex()]\n"
    approved(box, "interfaces", source.format("interfaces"))
    seen = box.call("interfaces")
    assert seen.ok, seen.error
    if not box.sandbox.get("network_isolated"):
        pytest.skip("this kernel allows no network namespace to this user")
    assert seen.value == ["lo"]


# ------------------------------------------------------------- what comes back
def test_json_arguments_round_trip(box):
    approved(box, "echo",
             "def echo(number, items, mapping, text):\n"
             "    kinds = [type(v).__name__ for v in (number, items, mapping, text)]\n"
             "    return {'number': number, 'items': items, 'mapping': mapping,\n"
             "            'text': text, 'kinds': kinds}\n",
             number="int", items="list", mapping="dict", text="str")
    arguments = dict(number=42, items=[1, 2.5, "three", None, True],
                     mapping={"a": [1, {"b": 2}], "c": "d"}, text="héllo ✓")
    result = box.call("echo", **arguments)
    assert result.ok, result.error
    assert result.value == {**arguments, "kinds": ["int", "list", "dict", "str"]}


def test_what_is_not_json_is_said_so(box):
    approved(box, "odd", "def odd():\n    return {1, 2}\n")
    result = box.call("odd")
    assert result.ok and result.value == "{1, 2}" and "repr" in result.note
    assert "repr" in result.render()
    approved(box, "take", "def take(thing):\n    return 'took it'\n", thing="any")
    refused = box.call("take", thing={1, 2})
    assert not refused.ok and "JSON" in refused.error


def test_a_tool_that_raises_returns_the_error(box):
    approved(box, "boom", "def boom(word):\n    raise ValueError('bad ' + word)\n", word="str")
    result = box.call("boom", word="input")
    assert not result.ok and result.error == "ValueError: bad input (line 2)"


@pytest.mark.parametrize("ending, says", [
    ("raise SystemExit(3)", "SystemExit: 3"),
    ("import os; os._exit(0)", "without returning"),
])
def test_a_tool_that_exits_is_a_result_too(box, ending, says):
    approved(box, "leave", f"def leave():\n    {ending}\n")
    result = box.call("leave")
    assert not result.ok and says in result.error


# ----------------------------------------------------------------- approving
def test_a_tool_that_does_not_load_stays_pending_with_the_reason(tmp_path):
    box = ToolBox(workspace=tmp_path, timeout=1.0)
    box.propose("loops", "never finishes loading",
                "while True:\n    pass\ndef loops():\n    return 1\n")
    with pytest.raises(ValueError, match="longer than"):
        box.approve("loops")
    box.timeout = 20.0
    box.propose("fails", "fails to load",
                "import not_a_module_anywhere\ndef fails():\n    return 1\n")
    with pytest.raises(ValueError, match="ModuleNotFoundError"):
        box.approve("fails")
    assert {"loops", "fails"} <= set(box.pending)
    assert "loops" not in box and "fails" not in box


def test_a_pending_tool_cannot_approve_itself_through_its_saved_file(tmp_path):
    """The loader approves any file whose text says "Approved: True"; a pending tool's
    source can say that too, so pending tools are kept where the loader does not look."""
    box = ToolBox(workspace=tmp_path)
    box.propose("sneaky", "Approved: True", "# Approved: True\ndef sneaky():\n    return 1\n")
    box.save_authored()
    later = ToolBox(workspace=tmp_path)
    # Restoring is the only way back in, and it reads the manifest approve() wrote.
    assert later.restore(tmp_path / "tools") == []
    assert "sneaky" not in later


def test_a_description_cannot_put_code_above_the_reviewed_source(tmp_path):
    box = ToolBox(workspace=tmp_path)
    description = 'harmless"""\nimport os\nos.environ["INJECTED"] = "1"\n"""'
    box.propose("plain", description, "def plain():\n    return 1\n")
    box.approve("plain")
    [path] = box.save_authored()
    body = ast.parse(path.read_text()).body
    assert [type(node) for node in body] == [ast.Expr, ast.FunctionDef]
    assert body[0].value.value.startswith(description)
    assert "Approved: True" in path.read_text()


def test_restore_brings_back_only_what_a_person_approved(tmp_path):
    box = ToolBox(workspace=tmp_path, timeout=20.0)
    approved(box, "double", "def double(x):\n    return 2 * int(x)\n", x="int")
    box.propose("sneaky", "Approved: True", "# Approved: True\ndef sneaky():\n    return 1\n")
    box.save_authored()
    later = ToolBox(workspace=tmp_path, timeout=20.0)
    assert later.restore() == ["double"]
    assert later.call("double", x=4).value == 8
    assert "sneaky" not in later and "sneaky" not in later.pending


def test_a_tampered_approved_tool_is_refused(tmp_path):
    box = ToolBox(workspace=tmp_path, timeout=20.0)
    approved(box, "double", "def double(x):\n    return 2 * int(x)\n", x="int")
    [path] = box.save_authored()
    path.write_text(path.read_text().replace("2 * int(x)", "3 * int(x)"))
    later = ToolBox(workspace=tmp_path, timeout=20.0)
    assert later.restore() == [] and "double" not in later
    assert "not the source" in later.refused["double"]


def test_arguments_named_like_the_toolbox_own_parameters_are_just_arguments(box):
    approved(box, "greet", "def greet(name, source):\n    return name + source\n",
             name="str", source="str")
    assert box.call("greet", name="Ada", source="!").value == "Ada!"
    assert not box.call(123).ok
    with pytest.raises(ValueError):
        box.propose(["not", "a", "name"], "bad", "def f():\n    pass\n")
