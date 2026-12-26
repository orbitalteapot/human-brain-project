"""No parameter taken and never read, in the body, agency and memory code.

A parameter nothing reads looks like a choice the caller makes and is not: ``confirmed`` in
``PeopleMemory._learn`` and ``teleport`` in ``FakeWorld._carry`` were passed for a year and
changed nothing. This scan reads every function and method of ``brain/embodiment``,
``brain/agency`` and ``brain/memory`` (not the functions nested inside them, whose shape is
usually a callback's) and lists each parameter its body never reads. ``SHARED`` names the
few whose parameter is part of a signature they share with others that do read it.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("brain/embodiment", "brain/agency", "brain/memory")

#: ``file:function`` -> the parameters it takes for a signature it shares, and why.
SHARED = {
    # improve's four means are called alike (``MEANS``); practice and helper read the improver.
    "brain/agency/improve.py:means_tune": {"improver"},
    "brain/agency/improve.py:means_helper": {"improver"},
    "brain/agency/improve.py:means_code": {"improver"},
    # The world contract (``world/api.py``): another world answers per observer.
    "brain/embodiment/fake_world.py:moods": {"observer"},
    # ``rooms(seed, condition)`` for the embodied measures: the reference rooms use the seed.
    "brain/embodiment/realistic.py:__call__": {"seed"},
}


def _stub(function: ast.AST) -> bool:
    """A body that only says it is not there (a docstring, ``pass``, ``...``, a raise)."""
    body = [n for n in function.body
            if not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant))]
    return all(isinstance(n, (ast.Pass, ast.Raise)) for n in body)


def unread_parameters() -> List[str]:
    """``file:function parameter`` for each parameter a function takes and never reads."""
    found = []
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).glob("*.py")):
            name = path.relative_to(ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"))
            functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
                functions += [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for function in functions:
                if _stub(function):
                    continue
                arguments = function.args.posonlyargs + function.args.args + function.args.kwonlyargs
                taken = [a.arg for a in arguments if a.arg not in ("self", "cls") and not a.arg.startswith("_")]
                read = {n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                allowed = SHARED.get(f"{name}:{function.name}", set())
                found += [f"{name}:{function.name} {arg}" for arg in taken if arg not in read and arg not in allowed]
    return found


def test_no_parameter_is_taken_and_never_read():
    assert unread_parameters() == []
