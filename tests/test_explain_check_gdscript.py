"""scripts/explain_check.py on GDScript: the rule for ``.gd`` files and its ``--same-code``.

The Godot world's scripts are held to the rule the Python is held to: each file says what it
is for, and each ``func`` (but a short private one) and inner ``class`` has a ``##``
documentation comment directly above it. A comment-only change must read as no change to
the code, and a ``#`` inside a string is code, not a comment.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("explain_check", ROOT / "scripts" / "explain_check.py")
explain_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(explain_check)

HEADER = "# What this script is for.\nextends Node\n\n"


def gaps(source: str):
    return explain_check.gdscript_gaps_in(source, "x.gd")


def test_a_func_without_an_explanation_is_found():
    source = HEADER + "func speak(words: String) -> void:\n\tprint(words)\n"
    assert gaps(source) == ["x.gd:4 function speak"]


def test_a_doc_comment_directly_above_explains_a_func():
    source = HEADER + "## Says the words aloud.\nfunc speak(words: String) -> void:\n\tprint(words)\n"
    assert gaps(source) == []


def test_annotations_may_stand_between_the_doc_comment_and_the_func():
    source = (HEADER + "## Says the words aloud.\n@warning_ignore(\"unused_parameter\")\n"
              "static func speak(words: String) -> void:\n\tpass\n")
    assert gaps(source) == []


def test_a_plain_comment_or_a_gap_above_does_not_explain_a_func():
    plain = HEADER + "# ------------------------------------------- talking --\nfunc speak():\n\tpass\n"
    apart = HEADER + "## Says the words aloud.\n\nfunc speak():\n\tpass\n"
    assert gaps(plain) == ["x.gd:5 function speak"]
    assert gaps(apart) == ["x.gd:6 function speak"]


def test_a_short_private_func_is_exempt_and_a_long_one_is_not():
    short = HEADER + "func _ready() -> void:\n" + "\tpass\n" * 11
    long = HEADER + "func _ready() -> void:\n" + "\tpass\n" * 12
    assert gaps(short) == []
    assert gaps(long) == ["x.gd:4 function _ready"]


def test_comments_and_blank_lines_after_a_private_func_are_not_its_length():
    source = (HEADER + "func _tidy() -> void:\n" + "\tpass\n" * 10
              + "\n\n# a heading\n## The next one.\n" + "\n" * 5 + "## Real.\nfunc tidy():\n\tpass\n")
    assert gaps(source) == []


def test_inner_classes_and_their_methods_are_held_to_the_rule():
    source = HEADER + "class Body:\n\tvar x = 0\n\n\tfunc move(dx):\n\t\tx += dx\n"
    assert gaps(source) == ["x.gd:4 class Body", "x.gd:7 function move"]


def test_a_script_must_start_with_a_comment_saying_what_it_is_for():
    assert gaps("extends Node\n") == ["x.gd:1 script"]
    assert gaps("\n# A node that waits.\nextends Node\n") == []


def test_a_lambda_is_not_a_func_of_its_own():
    source = HEADER + "## Sorts them.\nfunc order(xs: Array) -> void:\n\txs.sort_custom(func(a, b): return a < b)\n"
    assert gaps(source) == []


def test_a_func_word_inside_a_string_or_a_bracket_is_not_a_func():
    source = HEADER + 'var text = "func fake():"\nvar xs = [\n\tfunc(a): return a,\n]\n'
    assert gaps(source) == []


def test_a_comment_only_edit_is_the_same_code():
    before = HEADER + "func speak(words):\n\tprint(words)   # out loud\n"
    after = ("# What this script is for, said better.\nextends Node\n\n\n"
             "## Says the words aloud.\n##\n## Over several lines.\nfunc speak(words):\n"
             "\t# a note\n\n\tprint(words)\n")
    strip = explain_check.gdscript_without_comments
    assert strip(before) == strip(after)
    assert strip(before) != strip(before.replace("print(words)", "print(words, words)"))


def test_a_hash_inside_a_string_is_not_a_comment():
    strip = explain_check.gdscript_without_comments
    source = 'var colour = "[color=#9ab]%s" % name  # a note\nvar mark = \'#\'\n'
    assert strip(source) == 'var colour = "[color=#9ab]%s" % name\nvar mark = \'#\''
    assert strip(source) != strip(source.replace("#9ab", "#abc"))
    escaped = 'var said = "a \\" # still the string"\n'
    assert strip(escaped) == escaped.rstrip("\n")


def test_a_triple_quoted_string_keeps_its_lines_and_hashes():
    strip = explain_check.gdscript_without_comments
    source = 'var poem = """first # not a comment\n\nthird"""  # a comment\n'
    assert strip(source) == 'var poem = """first # not a comment\n\nthird"""'


def test_same_code_lists_a_gdscript_file_only_when_its_code_changed(tmp_path, monkeypatch):
    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.gd").write_text(HEADER + "func speak(words):\n\tprint(words)\n")
    (tmp_path / "b.gd").write_text(HEADER + "func speak(words):\n\tprint(words)\n")
    git("add", ".")
    git("commit", "-q", "-m", "start")
    (tmp_path / "a.gd").write_text(HEADER + "## Says the words aloud.\nfunc speak(words):\n\tprint(words)  # out\n")
    (tmp_path / "b.gd").write_text(HEADER + "func speak(words):\n\tprint(words.to_upper())\n")
    monkeypatch.setattr(explain_check, "ROOT", tmp_path)
    assert explain_check.code_changed("HEAD") == ["b.gd"]
    assert explain_check.gdscript_files() == [Path("a.gd"), Path("b.gd")]
