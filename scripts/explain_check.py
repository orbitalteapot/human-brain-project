"""Is every part of the code explained? And did a documentation change leave the code alone?

    python scripts/explain_check.py                      # every gap in the repository
    python scripts/explain_check.py brain/memory world   # only these folders or files
    python scripts/explain_check.py --same-code HEAD~1   # only docstrings/comments changed since?

**The rule** (PEP 257, applied as this project applies it). Every Python file outside
``tests/`` (and ``./hbp``) has a module docstring that says what the file is for. Every class has a
docstring. Every function or method that is public (its name does not start with ``_``) has
one, however short, and so does every private one longer than 12 lines. Not required:
``__init__`` and the other dunder methods (the class docstring says what the object is),
functions nested inside a function (a comment says what they are for where it is not plain),
``typing.overload`` stubs, and tests (``tests/``: their names are the sentence that says what
they show).

**Same code.** ``--same-code REV`` compares each Python file changed since ``REV`` with its
version there, as Python parses it with every docstring removed (comments never reach the
parse). A file whose code differs is listed: a change meant to touch only explanations must
list none.

Exit status 0 when nothing is listed, 1 otherwise. ``tests/test_code_standards.py`` runs both.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]

#: A private function longer than this many lines (its ``def`` to its last line) is explained.
PRIVATE_LINES = 12

#: Python programs without the ``.py`` ending: the owner's one command.
SCRIPTS = ("hbp",)


def python_files(paths: Sequence[str] = ()) -> List[Path]:
    """The tracked Python files outside ``tests/`` (under ``paths`` when given), as paths
    relative to the repository's root."""
    listed = subprocess.run(["git", "ls-files", "*.py", *SCRIPTS], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.split()
    files = [Path(f) for f in listed if not f.startswith("tests/")]
    if paths:
        wanted = [Path(p).as_posix().rstrip("/") for p in paths]
        files = [f for f in files
                 if any(f.as_posix() == w or f.as_posix().startswith(w + "/") for w in wanted)]
    return sorted(files)


def _is_overload(node: ast.AST) -> bool:
    """Whether a function is a ``typing.overload`` stub (its body is the real one's)."""
    for decorator in getattr(node, "decorator_list", []):
        name = decorator.attr if isinstance(decorator, ast.Attribute) else getattr(decorator, "id", "")
        if name == "overload":
            return True
    return False


def gaps_in(source: str, name: str = "<source>") -> List[str]:
    """What the rule finds unexplained in one file's source: ``file:line kind name`` each."""
    tree = ast.parse(source, filename=name)
    found: List[str] = []
    if not ast.get_docstring(tree):
        found.append(f"{name}:1 module")

    def visit(node: ast.AST, inside_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                if not inside_function and not ast.get_docstring(child):
                    found.append(f"{name}:{child.lineno} class {child.name}")
                visit(child, inside_function)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not inside_function and needs_docstring(child) and not ast.get_docstring(child):
                    found.append(f"{name}:{child.lineno} function {child.name}")
                visit(child, True)
            else:
                visit(child, inside_function)

    visit(tree, False)
    return found


def needs_docstring(function: ast.AST) -> bool:
    """The rule for one function that is not nested in another (see the module docstring)."""
    title = function.name
    if title.startswith("__") and title.endswith("__"):
        return False
    if _is_overload(function):
        return False
    if title.startswith("_"):
        return function.end_lineno - function.lineno + 1 > PRIVATE_LINES
    return True


def gaps(paths: Sequence[str] = ()) -> List[str]:
    """Every gap in the repository's Python files (or under ``paths``)."""
    found: List[str] = []
    for path in python_files(paths):
        found += gaps_in((ROOT / path).read_text(encoding="utf-8"), path.as_posix())
    return found


def _without_docstrings(source: str, name: str) -> str:
    """The file's parse with every docstring taken out: what the code does, and nothing it
    says about itself."""
    tree = ast.parse(source, filename=name)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None),
                                                                     ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def code_changed(revision: str, paths: Sequence[str] = ()) -> List[str]:
    """The Python files (under ``paths`` when given) whose code differs from ``revision``'s,
    docstrings and comments aside. A file that is new or gone counts as changed."""
    listed = subprocess.run(["git", "diff", "--name-only", revision, "--", "*.py", *SCRIPTS], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.split()
    changed: List[str] = []
    for name in listed:
        if paths and not any(name == p.rstrip("/") or name.startswith(p.rstrip("/") + "/") for p in paths):
            continue
        before = subprocess.run(["git", "show", f"{revision}:{name}"], cwd=ROOT, capture_output=True,
                                text=True)
        now = ROOT / name
        if before.returncode != 0 or not now.exists():
            changed.append(f"{name} (new or removed)")
            continue
        if _without_docstrings(before.stdout, name) != _without_docstrings(now.read_text(encoding="utf-8"), name):
            changed.append(name)
    return changed


def main(argv: Optional[Iterable[str]] = None) -> int:
    """The command line: list the gaps (or, with ``--same-code``, the files whose code changed)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="folders or files to look at (default: all)")
    parser.add_argument("--same-code", metavar="REV",
                        help="list the files whose code (docstrings and comments aside) changed since REV")
    args = parser.parse_args(list(argv) if argv is not None else None)
    listed = code_changed(args.same_code, args.paths) if args.same_code else gaps(args.paths)
    for line in listed:
        print(line)
    what = "files whose code changed" if args.same_code else "unexplained"
    print(f"{len(listed)} {what}", file=sys.stderr)
    return 1 if listed else 0


if __name__ == "__main__":
    sys.exit(main())
