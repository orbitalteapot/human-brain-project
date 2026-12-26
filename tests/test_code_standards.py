"""The standard the code is held to, checked with the rest of the suite.

* Every module, class and public function is explained (``scripts/explain_check.py``: PEP 257
  as this project applies it, and the matching rule for the Godot world's GDScript where the
  checker reads it).
* The lint rules the project names (``ruff.toml``) find nothing, where ruff is installed: it
  is a developer's tool, not a dependency, so without it this part is skipped.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _checker():
    """``scripts/explain_check.py`` as a module."""
    spec = importlib.util.spec_from_file_location("explain_check", ROOT / "scripts" / "explain_check.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["explain_check"] = module
    spec.loader.exec_module(module)
    return module


def test_every_module_class_and_public_function_is_explained():
    gaps = _checker().gaps()
    assert not gaps, f"{len(gaps)} unexplained (python scripts/explain_check.py):\n" + "\n".join(gaps[:40])


def test_the_rule_finds_what_it_should_and_nothing_else():
    check = _checker()
    source = '''"""A module."""

def public(x):
    return x


def _short(x):
    return x


class Thing:
    """A thing."""

    def __init__(self):
        self.x = 1

    def method(self):
        """Explained."""

        def nested():
            return 1
        return nested()
'''
    assert check.gaps_in(source, "m.py") == ["m.py:3 function public"]
    assert check.gaps_in("x = 1\n", "n.py") == ["n.py:1 module"]
    long_private = '"""M."""\n\ndef _long():\n' + "    x = 1\n" * 12 + "    return x\n"
    assert check.gaps_in(long_private, "p.py") == ["p.py:3 function _long"]


def test_a_docstring_change_is_the_same_code_and_a_real_change_is_not():
    check = _checker()
    before = 'def f(x):\n    """Old."""\n    return x + 1\n'
    explained = 'def f(x):\n    """New, longer, and right."""\n    # a comment\n    return x + 1\n'
    changed = 'def f(x):\n    """Old."""\n    return x + 2\n'
    assert check._without_docstrings(before, "f.py") == check._without_docstrings(explained, "f.py")
    assert check._without_docstrings(before, "f.py") != check._without_docstrings(changed, "f.py")


@pytest.mark.skipif(shutil.which("ruff") is None, reason="ruff is a developer's tool, not installed here")
def test_the_named_lint_rules_find_nothing():
    done = subprocess.run(["ruff", "check", "--no-cache", "--output-format", "concise", "."], cwd=ROOT,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
