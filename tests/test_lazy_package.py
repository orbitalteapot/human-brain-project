"""Importing the package costs nothing until a name is used.

A worker on a phone has the standard library and nothing else. It must be able to run
``python -m brain.distributed`` from the repository as-is.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BLOCK = (
    "import sys\n"
    "for name in ('torch', 'numpy', 'tokenizers', 'transformers'):\n"
    "    sys.modules[name] = None\n"
)


def run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", BLOCK + code], cwd=ROOT,
                          capture_output=True, text=True, timeout=120)


def test_the_distributed_layer_imports_without_torch():
    done = run("import brain.distributed, brain.distributed.worker; print('ok')")
    assert done.returncode == 0, done.stderr
    assert "ok" in done.stdout


def test_the_worker_cli_starts_without_torch():
    done = run("import runpy, sys; sys.argv = ['brain.distributed', '--help'];"
               "runpy.run_module('brain.distributed', run_name='__main__')")
    assert done.returncode == 0, done.stderr
    assert "worker" in done.stdout


def test_package_names_still_resolve():
    import brain
    from brain import Brain, Config, LifespanTrainer  # noqa: F401
    assert "Brain" in dir(brain) and brain.Config is Config
