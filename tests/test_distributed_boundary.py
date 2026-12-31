"""The boundary around the distributed layer, checked from the source.

The being can write its own tools (``brain/agency/``). It must not be able to reach the
layer that talks to other machines, and that layer must not be able to run code anyone
sends it. Both are properties of the source, so they are tested by reading it.
"""

from __future__ import annotations

import ast
import inspect
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

from brain.distributed import tasks

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "brain" / "distributed"


def _imports(path: Path, package: str):
    """Every module a file imports, with relative imports resolved."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            yield module
            for alias in node.names:
                yield f"{module}.{alias.name}"
        elif isinstance(node, ast.Call):
            # importlib.import_module("brain.distributed") / __import__("...")
            if node.args and isinstance(node.args[0], ast.Constant) and \
                    isinstance(node.args[0].value, str):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if name in ("import_module", "__import__"):
                    yield node.args[0].value


def test_nothing_under_agency_imports_the_distributed_layer():
    agency = ROOT / "brain" / "agency"
    files = sorted(agency.rglob("*.py"))
    assert files, "brain/agency should exist"
    for path in files:
        package = "brain.agency"
        for module in _imports(path, package):
            assert not (module == "brain.distributed"
                        or module.startswith("brain.distributed.")), (
                f"{path.relative_to(ROOT)} imports {module}")
        # Nor by any string a dynamic import could be built from.
        assert "distributed" not in path.read_text(encoding="utf-8"), path


def _module_level_imports(path: Path, package: str):
    """The imports that run when the module is imported: everything outside a function
    body (a class body runs at import, a method body does not)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield from _imports_of(ast.Module(body=[node], type_ignores=[]), package)
            continue
        stack.extend(ast.iter_child_nodes(node))


def _imports_of(tree, package: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - node.level + 1]
                yield ".".join(base + ([node.module] if node.module else []))
            else:
                yield node.module or ""


def test_the_distributed_layer_imports_only_the_standard_library_and_itself():
    """At import time: the standard library and itself, nothing else — a phone with
    neither torch nor the brain runs it. Inside functions, called only on a device that
    has them: torch and tokenizers (optional), and the brain's model code, which a worker
    hosting a teacher loads its model through (``models.py``)."""
    allowed_lazy = {"tokenizers", "torch"}
    allowed_brain = ("brain.teacher", "brain.data.subvocab")
    stdlib = set(sys.stdlib_module_names)
    for path in sorted(PACKAGE.glob("*.py")):
        for module in _module_level_imports(path, "brain.distributed"):
            top = module.split(".")[0]
            assert module.startswith("brain.distributed") or top in stdlib, (
                f"{path.name} imports {module} at module level")
        for module in _imports(path, "brain.distributed"):
            top = module.split(".")[0]
            if module.startswith("brain.distributed") or top in stdlib:
                continue
            if module.startswith(allowed_brain):
                continue
            assert top in allowed_lazy, f"{path.name} imports {module}"


def test_no_task_kind_runs_supplied_code_or_commands():
    assert set(tasks.KINDS) == {"transcode", "vocab_count", "teacher_targets", "generate",
                                "complete", "release_models"}
    for name, kind in tasks.KINDS.items():
        assert not set(name.split("_")) & tasks.FORBIDDEN_WORDS
        source = inspect.getsource(kind.handler)
        for forbidden in ("eval(", "exec(", "compile(", "__import__", "os.system",
                          "shell=True", "pickle", "marshal", "importlib"):
            assert forbidden not in source, f"{name} uses {forbidden}"
    package_source = "\n".join(p.read_text(encoding="utf-8") for p in PACKAGE.glob("*.py"))
    for forbidden in ("shell=True", "os.system(", "pickle.load", "marshal.load",
                      "eval(", "exec("):
        assert forbidden not in package_source, forbidden


def test_package_runs_standalone_without_torch_or_the_brain(tmp_path):
    """Copied to a phone as a top-level ``distributed`` package, with no torch, no numpy
    and no ``brain``: every module imports and the device can be probed."""
    shutil.copytree(PACKAGE, tmp_path / "distributed",
                    ignore=shutil.ignore_patterns("__pycache__"))
    script = textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {str(tmp_path)!r})
        for blocked in ("torch", "numpy", "brain"):
            sys.modules[blocked] = None          # importing it now raises ImportError
        import distributed.cli, distributed.coordinator, distributed.worker
        from distributed import capabilities, devices, limits
        caps = capabilities.probe({str(tmp_path)!r})
        assert caps["gpus"] == []
        assert distributed.cli.build_parser().parse_args(
            ["worker", "--join", "x"]).command == "worker"
        loaded = [m for m in sys.modules if m.split(".")[0] in ("torch", "numpy", "brain")
                  and sys.modules[m] is not None]
        print(json.dumps({{"loaded": loaded, "cores": caps["cpu_cores"]}}))
    """)
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True,
                          text=True, timeout=60, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert '"loaded": []' in done.stdout


def test_the_agency_reaches_remote_models_only_through_one_owner_named_adapter():
    """``load_instrument`` may hand the self a model on another machine — when the owner
    typed ``--voice remote:...``. It does so through ``brain/remote.py``, which lives
    outside ``brain/agency`` (so nothing there names the layer, which the test above
    still checks word for word) and outside ``brain/distributed`` (it needs the brain's
    tokenizers, which the layer must not import). Sound because: it is the only module
    outside the layer that imports it; the agency imports it lazily, only for a
    ``remote:`` spec; and what it returns offers ``generate_text`` with the owner's model
    on the owner's device — not ``submit``, not a device, not enrollment.

    The one other importer is ``brain/regionparallel`` — the owner's split training
    (``train.py --split`` and the region host), which uses the layer's encrypted
    transport and registry. Nothing the agency imports loads it (checked below, and in
    ``tests/test_region_placement.py``)."""
    brain_root = ROOT / "brain"
    owners_training = brain_root / "regionparallel"
    # The owner's console: its machines' agents use the layer's encrypted transport, as the
    # owner's account; nothing of the being's loads it (checked below), and its self-change
    # cannot change it (brain/guard/selfchange.py PROTECTED).
    owners_console = brain_root / "console"
    importers = set()
    for path in sorted(brain_root.rglob("*.py")):
        if PACKAGE in path.parents or owners_training in path.parents or owners_console in path.parents:
            continue
        package = ".".join(path.relative_to(ROOT).with_suffix("").parts[:-1])
        if any(m == "brain.distributed" or m.startswith("brain.distributed.")
               for m in _imports(path, package)):
            importers.add(path.relative_to(ROOT).as_posix())
    assert importers == {"brain/remote.py"}, importers

    # The agency names the adapter only inside load_instrument, never at import time.
    for path in sorted((brain_root / "agency").rglob("*.py")):
        package = "brain.agency"
        assert "brain.remote" not in set(_module_level_imports(path, package)), path
    build = ast.parse((brain_root / "agency" / "build.py").read_text(encoding="utf-8"))
    loader = next(n for n in build.body
                  if isinstance(n, ast.FunctionDef) and n.name == "load_instrument")
    assert "brain.remote" in set(_imports_of(loader, "brain.agency"))

    # Nothing of it is loaded by importing the agency.
    probe = textwrap.dedent("""
        import json, sys
        import brain.agency.build, brain.agency.mind, brain.agency.tools
        import brain.agency.sleep
        print(json.dumps(sorted(m for m in sys.modules
                                if m.startswith(("brain.distributed", "brain.remote",
                                                 "brain.regionparallel", "brain.console")))))
    """)
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                          timeout=120, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[]"

    # What the self would hold: text generation. The coordinator it submits to is a
    # private attribute the owner's code set — and code the being writes never runs in
    # this process at all (brain/agency/tools.py runs it in a fresh interpreter).
    from brain.remote import RemoteModel

    public = {name for name in dir(RemoteModel) if not name.startswith("_")}
    assert "generate_text" in public
    assert not public & {"submit", "coordinator", "pair", "revoke", "use", "register"}
    source = inspect.getsource(RemoteModel.__init__)
    assert "self._coordinator =" in source and "self.coordinator =" not in source


def test_an_aux_brain_offers_the_self_text_completion_only():
    """``remote:<device>:aux:<NAME>`` gives the self a ``RemoteAuxBrain``: it completes a
    text prompt on the one aux brain of the one device the owner named. Not ids, not a
    tokenizer, not other work, not a choice of device; and the URL of the server is not
    something it can name — the task carries the aux brain's name, which the worker's
    owner declared, and the worker accepts only loopback URLs for it."""
    from brain.remote import RemoteAuxBrain, RemoteModel

    public = {name for name in dir(RemoteAuxBrain) if not name.startswith("_")}
    assert "complete" in public
    assert not public & {"submit", "coordinator", "pair", "revoke", "use", "register",
                         "generate_text", "request_text", "tokenizer", "capable", "wait",
                         "cancel", "url", "address"}
    assert not issubclass(RemoteAuxBrain, RemoteModel)
    source = inspect.getsource(RemoteAuxBrain.__init__)
    assert "self._coordinator =" in source and "self.coordinator =" not in source
    # It asks for one kind of work, with its own aux brain's name and nothing else.
    complete = inspect.getsource(RemoteAuxBrain.complete)
    assert complete.count("self._submit(") == 1 and '"complete"' in complete
    assert '"aux": self.aux' in complete

    # On the worker: the kind's parameters name no URL, host or path, and its relay
    # refuses anything but this device's loopback address.
    handler = inspect.getsource(tasks.KINDS["complete"].handler)
    for word in ("url", "host", "path", "port"):
        assert f'p.text("{word}"' not in handler
    from brain.distributed import auxbrain as aux

    assert aux.LOOPBACK_NAMES == ("127.0.0.1", "::1", "localhost")
    source = inspect.getsource(aux)
    assert "ProxyHandler({})" in source and "_NoRedirect" in source


def test_the_self_knows_its_body_and_cannot_reach_it():
    """The body schema (``brain/selfhood/body.py``) gives the self its parts and what
    each can do; it gives it no way to enroll, revoke, start or command one. Sound
    because: the schema imports neither the device layer nor its adapter (the importer
    check above still finds ``brain/remote.py`` alone); what the self holds is a
    ``BodyView`` whose every public member reads, and which refuses assignment; the
    owner's ``Nerves`` keep the coordinator to themselves and the body holds none; and
    the Mind and the session call nothing on the body but the view's readers."""
    from brain.remote import Nerves
    from brain.selfhood.body import Body, BodyView

    for path in (ROOT / "brain" / "selfhood" / "body.py",):
        for module in _imports(path, "brain.selfhood"):
            assert not module.startswith(("brain.distributed", "brain.remote")), module

    # ``senses``: which borrowed senses are usable now — a reader. Saying a sense went
    # dark is the owner's code's (``Body.sense``), never the view's.
    readers = {"version", "parts", "part", "channels", "offered", "offer", "usable",
               "prior", "events_since", "recent_events", "describe", "snapshot", "senses"}
    public = {name for name in dir(BodyView) if not name.startswith("_")}
    assert public == readers
    assert not public & {"update", "coordinator", "submit", "pair", "revoke", "enroll",
                         "start", "stop", "cancel", "use", "register", "command", "view"}

    class Coordinator:
        """Stands in for the owner's coordinator: Nerves only read its status."""

        def status(self):
            return [{"name": "phone", "connected": True, "available": True,
                     "capabilities": {"cpu_cores": 8}, "limits": {}, "kinds": []}]

    coordinator = Coordinator()
    nerves = Nerves(Body(local={"cpu_cores": 4}), coordinator=coordinator)
    nerves.refresh()
    assert nerves.body.part("phone") is not None
    assert "coordinator" not in {n for n in dir(Nerves) if not n.startswith("_")}
    assert not any(value is coordinator for value in vars(nerves.body).values())
    view = nerves.body.view()
    for name in ("update", "parts", "_coordinator"):
        try:
            setattr(view, name, None)
        except AttributeError:
            continue
        raise AssertionError(f"the view let {name} be assigned")
    assert not hasattr(view, "update") and not hasattr(view, "__dict__")

    # What the Mind and the session do with a body: read it through the view, only.
    def calls_on_body(path: Path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value
                if (isinstance(owner, ast.Attribute) and owner.attr == "body") or \
                        (isinstance(owner, ast.Name) and owner.id in ("body", "view")):
                    yield node.func.attr

    for path in (ROOT / "brain" / "agency" / "mind.py",
                 ROOT / "brain" / "interface" / "session.py"):
        used = set(calls_on_body(path))
        assert used and used <= readers, (path.name, used - readers)
    # The assembly turns the owner's Body into the view it hands the Mind, and reads.
    used = set(calls_on_body(ROOT / "brain" / "agency" / "build.py"))
    assert "view" in used and used <= readers | {"view"}, used
