"""Is every part of the code explained? And did a documentation change leave the code alone?

    python scripts/explain_check.py                      # every gap in the repository
    python scripts/explain_check.py brain/memory world   # only these folders or files
    python scripts/explain_check.py --same-code HEAD~1   # only docstrings/comments changed since?

It reads the Python and the GDScript (the Godot world's ``.gd`` files) alike.

**The rule for Python** (PEP 257, applied as this project applies it). Every Python file outside
``tests/`` (and ``./hbp``) has a module docstring that says what the file is for. Every class has a
docstring. Every function or method that is public (its name does not start with ``_``) has
one, however short, and so does every private one longer than 12 lines. Not required:
``__init__`` and the other dunder methods (the class docstring says what the object is),
functions nested inside a function (a comment says what they are for where it is not plain),
``typing.overload`` stubs, and tests (``tests/``: their names are the sentence that says what
they show).

**The rule for GDScript** (the same rule, in Godot 4's documentation comments). Every ``.gd``
file outside ``tests/`` starts with a comment that says what the file is for. Every ``func``
and every inner ``class`` has an explanation directly above it: one or more ``##`` lines
(Godot's documentation comments, which its editor shows as the member's description), with
nothing between them and the ``func`` but annotations such as ``@warning_ignore``. A plain
``#`` comment above does not count: it is how a section heading or a note on the code is
written, and ``##`` says this one is the function's explanation. Not required: a private
``func`` (its name starts with ``_``, Godot's callbacks such as ``_ready`` and ``_init``
included) of 12 lines or fewer, lambdas (they live inside a function), and tests.

**Same code.** ``--same-code REV`` compares each Python file changed since ``REV`` with its
version there, as Python parses it with every docstring removed (comments never reach the
parse); and each GDScript file with every comment removed (``#`` and ``##`` alike, but not a
``#`` inside a string) and blank lines left out. A file whose code differs is listed: a
change meant to touch only explanations must list none.

Exit status 0 when nothing is listed, 1 otherwise. ``tests/test_code_standards.py`` runs both.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, NamedTuple, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]

#: A private function longer than this many lines (its ``def`` or ``func`` to its last line) is
#: explained.
PRIVATE_LINES = 12

#: Python programs without the ``.py`` ending: the owner's one command.
SCRIPTS = ("hbp",)


def python_files(paths: Sequence[str] = ()) -> List[Path]:
    """The tracked Python files outside ``tests/`` (under ``paths`` when given), as paths
    relative to the repository's root."""
    return _tracked(["*.py", *SCRIPTS], paths)


def gdscript_files(paths: Sequence[str] = ()) -> List[Path]:
    """The tracked GDScript files outside ``tests/`` (under ``paths`` when given), as paths
    relative to the repository's root."""
    return _tracked(["*.gd"], paths)


def _tracked(patterns: Sequence[str], paths: Sequence[str]) -> List[Path]:
    """The tracked files matching ``patterns``, outside ``tests/`` and under ``paths`` when
    given."""
    listed = subprocess.run(["git", "ls-files", *patterns], cwd=ROOT, capture_output=True,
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


class GDLine(NamedTuple):
    """One physical line of a GDScript file, as :func:`gdscript_lines` reads it."""

    number: int          # counted from 1
    text: str            # the line as written
    code: str            # the line with its comment cut off (a ``#`` inside a string is kept)
    starts: bool         # whether a statement starts here (not inside a string, a bracket or
                         # a line continued with ``\``)
    string_before: bool  # whether the line starts inside a string left open above
    string_after: bool   # whether a string runs on past the line's end


def gdscript_lines(source: str) -> List[GDLine]:
    """The file's lines with comments told apart from code. A ``#`` starts a comment only
    outside a string; strings are ``"..."``, ``'...'``, their triple-quoted forms (which may
    run over several lines) and the ``r``, ``&`` and ``^`` prefixed kinds, and a backslash
    inside one escapes the character after it. Brackets left open and a line ending in a
    backslash carry a statement on to the next line."""
    lines: List[GDLine] = []
    raw = source.split("\n")
    quote = ""          # the open string's delimiter, "" outside a string
    depth = 0           # brackets open
    continued = False   # the last line ended in a backslash
    for number, text in enumerate(raw, start=1):
        starts = not quote and depth == 0 and not continued
        began_in_string = bool(quote)
        code: List[str] = []
        i = 0
        continued = False
        while i < len(text):
            ch = text[i]
            if quote:
                if ch == "\\":
                    code.append(text[i:i + 2])
                    i += 2
                    continue
                if text.startswith(quote, i):
                    code.append(quote)
                    i += len(quote)
                    quote = ""
                    continue
                code.append(ch)
                i += 1
                continue
            if ch == "#":
                break
            if ch in "\"'":
                quote = ch * 3 if text.startswith(ch * 3, i) else ch
                code.append(quote)
                i += len(quote)
                continue
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == "\\" and not text[i + 1:].strip():
                continued = True
            code.append(ch)
            i += 1
        if quote and len(quote) == 1:
            quote = ""      # a one-quote string cannot run over a line: GDScript reports it
        lines.append(GDLine(number, text, "".join(code), starts, began_in_string, bool(quote)))
    return lines


_GD_FUNC = re.compile(r"^(\s*)(?:static\s+)?func\s+([A-Za-z_]\w*)\s*\(")
_GD_CLASS = re.compile(r"^(\s*)class\s+([A-Za-z_]\w*)")


def _indent(code: str) -> int:
    """How far a line is indented (a tab or a space counts one: a file keeps to one)."""
    return len(code) - len(code.lstrip(" \t"))


def gdscript_gaps_in(source: str, name: str = "<source>") -> List[str]:
    """What the GDScript rule finds unexplained in one ``.gd`` file's source: ``file:line kind
    name`` each, as :func:`gaps_in` reports Python's."""
    lines = gdscript_lines(source)
    found: List[str] = []
    first = next((line for line in lines if line.text.strip()), None)
    if first is None or not first.text.lstrip().startswith("#"):
        found.append(f"{name}:1 script")
    for index, line in enumerate(lines):
        if not line.starts:
            continue
        function = _GD_FUNC.match(line.code)
        kind, match = ("function", function) if function else ("class", _GD_CLASS.match(line.code))
        if match is None:
            continue
        title = match.group(2)
        if kind == "function" and title.startswith("_") \
                and _gd_length(lines, index) <= PRIVATE_LINES:
            continue
        if not _gd_explained(lines, index):
            found.append(f"{name}:{line.number} {kind} {title}")
    return found


def _gd_length(lines: Sequence[GDLine], index: int) -> int:
    """How many lines the ``func`` at ``lines[index]`` takes, its ``func`` line to its body's
    last line (comments and blank lines after the body are not its)."""
    indent = _indent(lines[index].code)
    last = index
    for later in range(index + 1, len(lines)):
        line = lines[later]
        if line.starts and line.code.strip() and _indent(line.code) <= indent:
            break
        if line.code.strip() or not line.starts:
            last = later
    return last - index + 1


def _gd_explained(lines: Sequence[GDLine], index: int) -> bool:
    """Whether a ``##`` documentation comment stands directly above ``lines[index]`` (only
    annotations may come between)."""
    above = index - 1
    while above >= 0 and lines[above].starts and lines[above].code.strip().startswith("@"):
        above -= 1
    return above >= 0 and lines[above].starts and lines[above].text.strip().startswith("##")


def gdscript_without_comments(source: str) -> str:
    """The file's code with every comment taken out and blank lines left out: what the code
    does, and nothing it says about itself. A string's lines are kept as they are, blank or
    not, since they are its text."""
    kept: List[str] = []
    for line in gdscript_lines(source):
        if line.string_after:
            kept.append(line.code)
        elif line.string_before or line.code.strip():
            kept.append(line.code.rstrip())
    return "\n".join(kept)


def gaps(paths: Sequence[str] = ()) -> List[str]:
    """Every gap in the repository's Python and GDScript files (or under ``paths``)."""
    found: List[str] = []
    for path in python_files(paths):
        found += gaps_in((ROOT / path).read_text(encoding="utf-8"), path.as_posix())
    for path in gdscript_files(paths):
        found += gdscript_gaps_in((ROOT / path).read_text(encoding="utf-8"), path.as_posix())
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


def _code_of(source: str, name: str) -> str:
    """What :func:`code_changed` compares: a Python file's parse without docstrings, or a
    GDScript file's code without comments."""
    if name.endswith(".gd"):
        return gdscript_without_comments(source)
    return _without_docstrings(source, name)


def code_changed(revision: str, paths: Sequence[str] = ()) -> List[str]:
    """The Python and GDScript files (under ``paths`` when given) whose code differs from
    ``revision``'s, docstrings and comments aside. A file that is new or gone counts as
    changed."""
    listed = subprocess.run(["git", "diff", "--name-only", revision, "--", "*.py", "*.gd", *SCRIPTS],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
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
        if _code_of(before.stdout, name) != _code_of(now.read_text(encoding="utf-8"), name):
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
