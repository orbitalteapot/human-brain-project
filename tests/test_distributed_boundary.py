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


def test_the_distributed_layer_imports_only_the_standard_library_and_itself():
    allowed_lazy = {"tokenizers", "torch"}     # optional, imported inside functions
    stdlib = set(sys.stdlib_module_names)
    for path in sorted(PACKAGE.glob("*.py")):
        for module in _imports(path, "brain.distributed"):
            top = module.split(".")[0]
            if module.startswith("brain.distributed") or top in stdlib:
                continue
            assert top in allowed_lazy, f"{path.name} imports {module}"


def test_no_task_kind_runs_supplied_code_or_commands():
    assert set(tasks.KINDS) == {"transcode", "vocab_count"}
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
