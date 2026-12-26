"""What leaves the house when the being looks something up: never a name, an email or a phone.

The being's computer reaches the internet through one door, the web gateway
(``world/web_gateway.py``). Before a search or an address leaves the house, the gateway
passes it through ``Sanitiser``: the names of everyone the house knows are replaced by
"someone", email addresses by "an email address", phone numbers by "a phone number".
What was removed is counted (never kept) and the count goes into the research record
with the look-up (``sanitised``, ``removed``), so researchers can see that it happened
without seeing what it was.

**Whose names.** Every name in the name sources the gateway is given (``names`` in its
configuration), read again whenever a file changes:

* the **participants registry** (``research/participants.json``): everyone registered,
  the owner, researchers, guests and the household; a forgotten person's entry
  (``[forgotten] R03``) carries no name and adds none;
* the **household file** (``world/household.json``): the household's names;
* a **plain names file**: one name per line, ``#`` for comments (the owner's full name,
  the family's, a pet's: whatever the owner wants kept in);
* a **visitors file** (``world/visitors.json``): the names in it.

A name is matched whole, in any letter case, where it stands alone (between anything but
letters and digits, so ``Anna's`` and ``Anna_Berg`` match ``Anna``, ``Annaberg`` does not).
A name of several words is matched whole and also word by word (words of three letters
or more), so "Anna" alone is stripped when "Anna Berg" is registered.

**Emails** are anything shaped ``x@y.z``. **Phone numbers** are runs of digits with spaces,
dots, dashes, slashes or brackets between them that have at least nine digits, or at
least seven when they begin with ``+``, ``(`` or ``0``, or eight written as a Norwegian
number is (the house's country, ``world/locale.json``: ``91234567``, ``912 34 567``,
``22 33 44 55``, ``4123 4567``) and not a date: years (``1999``), dates (``2024-12-24``,
``24.12.2024``, ``20241224``) and other numbers (``10 000 000``) stay. A false match costs
a search a word; a missed one would cost someone their privacy, so the rules lean towards
removing.

On the Spark the gateway runs as ``hbp-web`` and cannot read the record's folder: the
registry's names reach it through a names-only file that ``hbp-web-names.service`` writes
whenever the registry changes (``python -m world.web_privacy names``; ``deploy/``). It
holds names and nothing else, and a withdrawn person's name leaves it at the next change.

    python -m world.web_privacy names --from research/participants.json \\
        --from world/household.json --out /run/hbp-web-names/names.txt
    python -m world.web_privacy check --names /etc/hbp/web-names.txt "ask Anna at anna@example.org"

The standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit

PathLike = Union[str, Path]

#: What each kind of personal detail becomes.
REPLACEMENT = {"names": "someone", "emails": "an email address", "phones": "a phone number"}
#: A registry entry of someone forgotten is keyed ``[forgotten] R03``: no name in it.
FORGOTTEN = "[forgotten]"
#: Words of a several-word name shorter than this are not matched alone.
MIN_PART = 3

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_PHONE = re.compile(r"(?<![^\W_])[+(]?\d[\d\s().\-/]{4,}\d(?![^\W_])")
_EDGE_BEFORE = r"(?<![^\W_])"           # not after a letter or digit (an underscore is a gap)
_EDGE_AFTER = r"(?![^\W_])"


#: How an eight-digit Norwegian number is grouped when it is written (the digits of each group).
NORWEGIAN = ((8,), (2, 2, 2, 2), (3, 2, 3), (4, 4))


def _is_phone(text: str) -> bool:
    """Whether a run of digits ``_PHONE`` found is a phone number (see the module)."""
    digits = sum(ch.isdigit() for ch in text)
    if digits >= 9:
        return True
    if digits >= 7 and text.lstrip()[:1] in ("+", "(", "0"):
        return True
    groups = re.findall(r"\d+", text)
    if digits != 8 or tuple(len(g) for g in groups) not in NORWEGIAN:
        return False
    return len(groups) > 1 or not _is_date(groups[0])


def _is_date(digits: str) -> bool:
    """Whether eight digits in a row are a date, ``yyyymmdd``."""
    year, month, day = int(digits[:4]), int(digits[4:6]), int(digits[6:])
    return 1800 <= year <= 2199 and 1 <= month <= 12 and 1 <= day <= 31


@dataclass
class Cleaned:
    """A text as it may leave the house, and how much was taken out of it (counts only)."""

    text: str
    removed: Dict[str, int] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        """Whether anything was taken out."""
        return any(self.removed.values())


# ------------------------------------------------------------------ the names
def names_in(path: PathLike) -> List[str]:
    """The names a source file holds: a participants registry, a household file, a
    visitors file (JSON), or a plain list (one a line, ``#`` comments). A file that is
    missing or unreadable holds none."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            data = json.loads(text)
        except ValueError:
            return []
        return _names_of(data)
    out = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def _names_of(data) -> List[str]:
    """The names in a source file's parsed JSON: a participants registry's people (not a
    forgotten one's), a household file's people, a visitors file's visitors, a JSON names
    list, or a bare list of strings; each with its spaces made single."""
    out: List[str] = []
    if isinstance(data, dict):
        if isinstance(data.get("people"), dict):                 # the participants registry
            out += [str(k) for k in data["people"] if not str(k).startswith(FORGOTTEN)]
        if isinstance(data.get("household"), list):              # the household file
            out += [str(p.get("name")) for p in data["household"] if isinstance(p, dict) and p.get("name")]
        if isinstance(data.get("visitors"), dict):               # the world's visitors file
            out += [str(k) for k in data["visitors"]]
        if isinstance(data.get("names"), list):                  # a names file in JSON
            out += [str(n) for n in data["names"] if isinstance(n, str)]
    elif isinstance(data, list):
        out += [str(n) for n in data if isinstance(n, str)]
    return [n for n in (" ".join(n.split()) for n in out) if n and not n.startswith(FORGOTTEN)]


def _pattern(names: Iterable[str]) -> Optional[re.Pattern]:
    """One regular expression for all of ``names``, matched whole, in any letter case, where
    they stand alone (see the module): each name of two letters or more, and each word of
    three letters or more of a name of several words. Longest first, so a full name is taken
    before a word of it; the words of a name may be joined in the text by spaces, underscores
    or dashes. None when there is no name to match."""
    forms = set()
    for name in names:
        name = " ".join(str(name).split())
        if len(name) < 2:
            continue
        forms.add(name)
        words = re.split(r"[\s\-]+", name)
        if len(words) > 1:
            forms.update(w for w in words if len(w) >= MIN_PART and any(ch.isalpha() for ch in w))
    if not forms:
        return None
    alternatives = sorted(forms, key=lambda f: (-len(f), f.casefold()))
    body = "|".join(r"[\s_\-]+".join(re.escape(part) for part in re.split(r"\s+", f)) for f in alternatives)
    return re.compile(f"{_EDGE_BEFORE}(?:{body}){_EDGE_AFTER}", re.IGNORECASE)


class Sanitiser:
    """Strips the house's names, email addresses and phone numbers from what leaves it.

    ``sources``: files to read names from (``names_in``), read again when one changes;
    ``names``: names given directly (the owner's, in the gateway's configuration)."""

    def __init__(self, sources: Sequence[PathLike] = (), names: Sequence[str] = ()):
        self.sources = [Path(p) for p in sources]
        self.given = [str(n) for n in names if str(n).strip()]
        self._lock = threading.Lock()
        self._seen: Optional[Tuple] = None            # the sources' stamp when last read; None: never
        self._names: List[str] = []
        self._regex: Optional[re.Pattern] = None
        self._load()

    def _stamp(self) -> Tuple:
        stamp = []
        for path in self.sources:
            try:
                info = path.stat()
                stamp.append((str(path), info.st_mtime_ns, info.st_size, info.st_ino))
            except OSError:
                stamp.append((str(path), None))
        return tuple(stamp)

    def _load(self) -> None:
        with self._lock:
            stamp = self._stamp()
            if stamp == self._seen:                   # no file changed: what was read stands, names or none
                return
            names = list(self.given)
            for path in self.sources:
                names += names_in(path)
            self._names = sorted(set(names), key=str.casefold)
            self._regex = _pattern(self._names)
            self._seen = stamp

    @property
    def count(self) -> int:
        """How many names it strips (never which)."""
        self._load()
        return len(self._names)

    def clean(self, text: str) -> Cleaned:
        """``text`` with every personal detail replaced, and how many of each kind."""
        self._load()
        removed = {"names": 0, "emails": 0, "phones": 0}
        out = str(text or "")

        def email(match: re.Match) -> str:
            removed["emails"] += 1
            return REPLACEMENT["emails"]

        def phone(match: re.Match) -> str:
            if not _is_phone(match.group(0)):
                return match.group(0)
            removed["phones"] += 1
            return REPLACEMENT["phones"]

        def name(match: re.Match) -> str:
            removed["names"] += 1
            return REPLACEMENT["names"]

        out = EMAIL.sub(email, out)
        out = _PHONE.sub(phone, out)
        if self._regex is not None:
            out = self._regex.sub(name, out)
        return Cleaned(out, {k: v for k, v in removed.items() if v})

    def clean_url(self, url: str) -> Cleaned:
        """A web address with the same details taken out of its path, query and fragment
        (never its host: a different host would be a different site). The path is cleaned as
        one text, its segments decoded, so a detail written across them (``/912/34/567``) is
        found as it would be in words; an encoded ``/`` inside a segment stays one."""
        parts = urlsplit(str(url or ""))
        removed: Dict[str, int] = {}

        def take(text: str) -> str:
            cleaned = self.clean(text)
            for key, value in cleaned.removed.items():
                removed[key] = removed.get(key, 0) + value
            return cleaned.text

        inner = "\x00"                       # an encoded slash inside a segment, kept apart
        decoded = "/".join(unquote(segment).replace("/", inner) for segment in parts.path.split("/"))
        path = "/".join(quote(segment.replace(inner, "/"), safe="@:+,;=!$&'()*~-._")
                        for segment in take(decoded).split("/"))
        query = urlencode([(take(k), take(v)) for k, v in parse_qsl(parts.query, keep_blank_values=True)]) \
            if parts.query else ""
        fragment = take(unquote(parts.fragment)) if parts.fragment else ""
        if not removed:
            return Cleaned(str(url), {})
        return Cleaned(urlunsplit((parts.scheme, parts.netloc, path, query, quote(fragment, safe=""))), removed)


# ------------------------------------------------------------------ the command line
def write_names(sources: Sequence[PathLike], out: PathLike, mode: int = 0o640) -> int:
    """Write the names the sources hold to ``out`` (one a line, nothing else), atomically;
    returns how many."""
    names: List[str] = []
    for source in sources:
        names += names_in(source)
    names = sorted(set(names), key=str.casefold)
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write("# names the web gateway strips from what leaves the house (written by "
                         "python -m world.web_privacy names)\n")
            handle.write("".join(f"{name}\n" for name in names))
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return len(names)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``names`` writes the names-only file, ``check`` prints what a text
    would become and how much of each kind was taken out. Returns the exit status."""
    parser = argparse.ArgumentParser(prog="python -m world.web_privacy",
                                     description="The names the web gateway strips, and a check of a text.")
    sub = parser.add_subparsers(dest="command", required=True)
    names = sub.add_parser("names", help="write a names-only file from the registry, household and lists")
    names.add_argument("--from", dest="sources", action="append", default=[], type=Path, metavar="FILE",
                       help="a participants registry, household file, visitors file or names list (repeat)")
    names.add_argument("--out", type=Path, required=True, help="the names file to write")
    names.add_argument("--mode", default="640", help="its mode, octal (default 640)")
    check = sub.add_parser("check", help="what a text would become")
    check.add_argument("--names", dest="sources", action="append", default=[], type=Path, metavar="FILE")
    check.add_argument("text")
    args = parser.parse_args(argv)
    if args.command == "names":
        count = write_names(args.sources, args.out, int(args.mode, 8))
        print(f"{args.out}: {count} names")
        return 0
    cleaned = Sanitiser(args.sources).clean(args.text)
    print(json.dumps({"text": cleaned.text, "removed": cleaned.removed}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
