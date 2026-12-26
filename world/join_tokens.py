"""Who may join a world, and as whom: the being's token, visitors' join tokens, guests.

Both worlds take a ``join`` the same way (the reference world here, through ``JoinRules``;
the realistic world in ``world/realistic/scripts/net_join.gd``):

* **As the being** (``"kind": "being"``): with the *being token* or the world's admin
  token. The being token is made owner-only (0600) at the world's first start, beside the
  admin token (``world/.being-token``, ``world/realistic/.being-token``); a copy goes to
  the machine the life runs on, as the admin token's does (``--being-token-file``). It lets
  its holder live in the world and nothing more: no hosting, never a name the visitors file
  lists or a guest's ("guest 3"), so the being's code cannot speak in a researcher's name,
  and no admin message but one (``BEING_MAY``): the session replay's ``snapshots``
  (begin, end, status), which the life's record drives for its research sessions. The
  admin token may join as anything and send every admin message (it is the owner's).
* **As a named visitor** (``"kind": "visitor"``: a researcher, the owner, anyone in the
  research registry): with that person's *join token*. ``python -m
  brain.research.participants add`` issues one when the person is added (a file for them,
  ``research/join/<pseudonym>.token``) and keeps only its SHA-256, in the registry and in
  the *visitors file*, ``world/visitors.json`` (``write_visitors``), which the owner copies
  to the world PC like the admin token. The world re-reads the file when it changes. A
  name the file lists is joined only with that name's token; the joined body is called by
  the name as the file spells it.
* **Not as someone who withdrew.** The visitors file also keeps a salted digest of the name
  of each person who withdrew and was forgotten (``"withdrawn": {"salt", "names"}``,
  ``name_digest``; never the name). A visitor's join under such a name is refused, with
  any token and with guests allowed, and the refusal says they withdrew. They come back
  only by consenting again: that registers them anew, with a new pseudonym and join token,
  and the name leaves the withdrawn digests.
* **Not as someone who may not visit in person.** A registered person who did not agree
  that their movement may be recorded, or whose consent is to an older text, is listed
  under ``"refused"`` (``{name: why}``, ``brain.research.participants.refused_visitors``):
  a join under their name is refused, saying why, with any token and with guests allowed.
* **As nobody in particular**: only if the owner started the world with ``--allow-guests``
  (off by default). The visitor is called "guest 1", "guest 2", ... whatever name they
  asked for, and the ``joined`` reply says which (``"name"``).

A refused join is answered ``{"type": "error", "error": <why>, "refused": "token"}`` and
changes nothing (nobody already in the world is taken over). After ``MAX_FAILURES`` refused
tokens a connection is closed. Tokens are compared as SHA-256 digests of both sides, with
``hmac.compare_digest``.

For clients: ``being_tokens`` and ``visitor_tokens`` list the tokens a client tries, in
order (an explicit token or file, the environment, the admin token, the world PC's own
files); every file is read through ``world.hosting.owner_token(create=False)`` (a file of
its own, not a link, made owner-only).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
#: The visitors file both worlds read by default (names and SHA-256 of join tokens).
VISITORS_FILE = HERE / "visitors.json"
#: The being token's file name, beside each world's admin token.
BEING_TOKEN_NAME = ".being-token"
REFERENCE_BEING_TOKEN = HERE / BEING_TOKEN_NAME
REALISTIC_BEING_TOKEN = HERE / "realistic" / BEING_TOKEN_NAME
#: Environment variables a client may be given a token in instead of a file.
BEING_TOKEN_ENV = "WORLD_BEING_TOKEN"
JOIN_TOKEN_ENV = "WORLD_JOIN_TOKEN"
#: Refused tokens a connection may send before it is closed.
MAX_FAILURES = 5
#: What a refusal for a missing or wrong token carries, so a client can try its next one.
REFUSED = "token"
_GUEST = re.compile(r"\s*guest\s*\d+\s*", re.IGNORECASE)
#: The admin messages the being's token may send too, and with which ``op``: the session
#: replay's snapshots of the world (``brain/research/replay.py``: its record begins and ends
#: them with its research sessions). Every other admin message wants the admin token.
BEING_MAY: Dict[str, Tuple[str, ...]] = {"snapshots": ("begin", "end", "status")}
#: A visitor's join under the name of someone who withdrew is refused with this.
WITHDREW = ("{name} withdrew from the research and was forgotten: they visit again only after "
            "consenting again, with the new join token that gives them (and the visitors file "
            "copied to the world PC again)")


def digest(token: Optional[str]) -> str:
    """SHA-256 of a token, in hex ("" for no token)."""
    token = (token or "").strip()
    return hashlib.sha256(token.encode("utf-8")).hexdigest() if token else ""


def same_token(given: Optional[str], stored_digest: str) -> bool:
    """Whether ``given`` is the token whose digest is ``stored_digest`` (constant time)."""
    mine = digest(given)
    return bool(mine) and bool(stored_digest) and hmac.compare_digest(mine, stored_digest)


_TAG = re.compile(r"\[[^\]]*\]")


def clean_name(name: Optional[str]) -> str:
    """A being's name as both worlds keep it (``net_join.gd`` clean_name): one line of
    words, at most 40 characters. Control characters and every space or line break become
    one space, and markup goes: a bracketed tag ("[b]", "[color=...]") and any bracket left.
    A name is shown in the owner's talk log and said to everyone: "Ada<U+2028>Owner" or
    "Ada[/b]: hi [b]Owner" read there as someone else speaking."""
    spaced = "".join(" " if c.isspace() or unicodedata.category(c) == "Cc" else c for c in str(name or ""))
    spaced = _TAG.sub("", spaced).replace("[", "").replace("]", "")
    return " ".join(spaced.split())[:40].strip()


def is_guest_name(name: str) -> bool:
    """Whether ``name`` is a guest's name as the world gives them ("guest 2", in any letter
    case)."""
    return bool(_GUEST.fullmatch(name or ""))


def fold_name(name: Optional[str]) -> str:
    """A name as every check of names compares it (the registry's ``find``, the digests of
    withdrawn names, forgetting and pseudonymising): whatever its letter case, its
    letters' folded forms (``ß`` as ``ss``, ``İ`` and ``ı`` as ``i``), its accents written
    composed or decomposed, or written at all (``José``, ``Jose``), and its spaces. More
    names compare equal so than strictly needed, never fewer: a spelling of a name that
    withdrew is still theirs."""
    text = unicodedata.normalize("NFKD", unicodedata.normalize("NFKD", str(name or "")).casefold())
    text = "".join(c for c in text if not unicodedata.combining(c)).replace("\u0131", "i")
    return " ".join(text.split())


def name_digest(name: Optional[str], salt: str) -> str:
    """A name as the registry and the visitors file keep the names of people who withdrew:
    the SHA-256 of ``salt:name`` (the name stripped and lower-cased; "" for no name or no
    salt). It is not the name, so neither file can be read for who withdrew; whoever
    holds the salt and guesses a name can test it, which is what lets a session or a join
    that names them be refused. ``net_join.gd`` computes the same."""
    folded = str(name or "").strip().lower()
    if not folded or not salt:
        return ""
    return hashlib.sha256(f"{salt}:{folded}".encode("utf-8")).hexdigest()


def withdrawn_names(value: object) -> Tuple[str, frozenset]:
    """``(salt, digests)`` from a ``withdrawn`` value (``{"salt", "names"}``, as the
    registry and the visitors file hold it); ``("", frozenset())`` for anything else."""
    if not isinstance(value, dict):
        return "", frozenset()
    salt = str(value.get("salt") or "").strip()
    names = value.get("names") if isinstance(value.get("names"), list) else []
    digests = frozenset(str(n).strip().lower() for n in names if re.fullmatch(r"[0-9a-fA-F]{64}", str(n).strip()))
    return (salt, digests) if salt and digests else ("", frozenset())


def name_digests(name: Optional[str], salt: str) -> List[str]:
    """Every digest a withdrawn name is kept and looked for by: as ``net_join.gd`` computes
    it (``name_digest``: stripped and lower-cased), and of its folded form (``fold_name``),
    which every other spelling of it shares. One entry when the two are the same."""
    found = [name_digest(name, salt), name_digest(fold_name(name), salt)]
    return [d for i, d in enumerate(found) if d and d not in found[:i]]


def withdrew(name: Optional[str], withdrawn: Tuple[str, frozenset]) -> bool:
    """Whether ``name`` is one of the names ``withdrawn`` (``withdrawn_names``) keeps, in any
    spelling (``name_digests``)."""
    salt, digests = withdrawn
    return any(hmac.compare_digest(mine, d) for mine in name_digests(name, salt) for d in digests)


# ------------------------------------------------------------------ the visitors file
def write_visitors(path: os.PathLike, visitors: Dict[str, Dict[str, str]],
                   withdrawn: Optional[Dict[str, object]] = None,
                   refused: Optional[Dict[str, str]] = None) -> Path:
    """Write the visitors file: ``{name: {"sha256": digest, "pseudonym": ...}}`` for each
    person who may join under their name, ``withdrawn`` (``{"salt", "names"}``: the
    digests of the names of people who withdrew, ``name_digest``), so a join under one of
    those names is refused as theirs, and ``refused`` (``{name: why}``: registered people
    who may not visit in person, for want of consent), whose joins are refused with why.
    Owner-only (0600), through a temporary file, never through a link."""
    path = Path(path)
    if path.is_symlink():
        raise PermissionError(f"{path} is a symbolic link: the visitors file must be a file of its own")
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"version": 1,
            "about": "who may join the world under their own name: SHA-256 of each person's join "
                     "token (python -m brain.research.participants); and, under withdrawn, a "
                     "salted SHA-256 of the name of each person who withdrew, whose joins are "
                     "refused. Copy it to the world PC; keep it owner-only.",
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "visitors": {str(name): {"sha256": str(entry["sha256"]),
                                     **({"pseudonym": str(entry["pseudonym"])} if entry.get("pseudonym") else {})}
                         for name, entry in sorted(visitors.items())}}
    salt, digests = withdrawn_names(withdrawn)
    if digests:
        body["withdrawn"] = {"salt": salt, "names": sorted(digests)}
    if refused:
        body["refused"] = {str(name): str(why) for name, why in sorted(refused.items()) if str(name).strip()}
    temporary = path.with_name(path.name + ".tmp")
    if temporary.is_symlink():
        temporary.unlink()
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        os.fchmod(out.fileno(), 0o600)
        out.write(json.dumps(body, ensure_ascii=False, indent=1) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)
    return path


def _read_file(path: Optional[os.PathLike]) -> Dict[str, object]:
    """A visitors file's JSON, or {} if there is none. A link, a file of another user or a
    file that is not JSON is refused (PermissionError, ValueError); a file others could
    read is made owner-only."""
    if not path:
        return {}
    path = Path(path)
    if path.is_symlink():
        raise PermissionError(f"{path} is a symbolic link: the visitors file must be a file of its own")
    if not path.exists():
        return {}
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError(f"{path} is not a regular file")
        if hasattr(os, "getuid") and info.st_uid != os.getuid():
            raise PermissionError(f"{path} belongs to another user: not trusted")
        if info.st_mode & 0o077:
            os.fchmod(handle.fileno(), 0o600)
        data = json.loads(handle.read(4 << 20))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a visitors file")
    return data


def _visitors_in(data: Dict[str, object]) -> Dict[str, Tuple[str, str]]:
    out: Dict[str, Tuple[str, str]] = {}
    listed = data.get("visitors") if isinstance(data.get("visitors"), dict) else {}
    for name, entry in listed.items():
        sha = str((entry or {}).get("sha256", "")).strip().lower() if isinstance(entry, dict) else ""
        if str(name).strip() and re.fullmatch(r"[0-9a-f]{64}", sha):
            out[str(name).strip().casefold()] = (str(name).strip(), sha)
    return out


def _refused_in(data: Dict[str, object]) -> Dict[str, Tuple[str, str]]:
    """``{casefolded name: (name, why)}`` of the people a visitors file says may not visit
    in person."""
    listed = data.get("refused") if isinstance(data.get("refused"), dict) else {}
    return {str(name).strip().casefold(): (str(name).strip(), str(why)) for name, why in listed.items()
            if str(name).strip()}


def read_visitors(path: Optional[os.PathLike]) -> Dict[str, Tuple[str, str]]:
    """``{casefolded name: (name, sha256)}`` from a visitors file; {} if there is none.
    A link, a file of another user or a file that is not JSON is refused (PermissionError,
    ValueError); a file others could read is made owner-only."""
    return _visitors_in(_read_file(path))


def read_withdrawn(path: Optional[os.PathLike]) -> Tuple[str, frozenset]:
    """``(salt, digests)`` of the names of people who withdrew, from a visitors file
    (``withdrawn_names``), with ``read_visitors``' checks."""
    return withdrawn_names(_read_file(path).get("withdrawn"))


# ------------------------------------------------------------------ the world's side
@dataclass
class Admission:
    """A join's verdict: ``ok`` and the name to join as, or ``error``."""

    ok: bool
    name: str = ""
    error: str = ""
    guest: bool = False
    admin: bool = False
    about_token: bool = True                 # refused for its token (a client may try another)


class JoinRules:
    """The reference world's join rules (the realistic world's are ``net_join.gd``).

    ``admin_token``: the owner's; ``being_token``: the life's; ``visitors_file``: names and
    digests of join tokens, and the digests of the names of people who withdrew (re-read
    when it changes); ``allow_guests``: unknown visitors may join as "guest N".

    A visitor's join under the name of someone who withdrew is refused, whatever token it
    brings (the admin token too) and whether or not guests are let in, and the refusal says
    so: they come back only by consenting again, which lists their name with a new join
    token, and a name the file lists as a visitor is joined as before. So is a join under
    the name of a registered person who may not visit in person (the file's ``refused``),
    saying why."""

    def __init__(self, admin_token: str, being_token: str = "",
                 visitors_file: Optional[os.PathLike] = None, allow_guests: bool = False):
        self._admin = digest(admin_token)
        self._being = digest(being_token)
        self.visitors_file = Path(visitors_file) if visitors_file else None
        self.allow_guests = bool(allow_guests)
        self.guests = 0
        self._stamp: Optional[Tuple[int, int]] = None
        self._table: Dict[str, Tuple[str, str]] = {}
        self._withdrawn: Tuple[str, frozenset] = ("", frozenset())
        self._refused: Dict[str, Tuple[str, str]] = {}
        self.problem = ""                    # why the visitors file could not be read, if so

    def visitors(self) -> Dict[str, Tuple[str, str]]:
        """The visitors file's table, ``{casefolded name: (name, sha256)}``, read again only
        when the file changed (its modification time or size). A file that cannot be used
        lists no one, and ``problem`` says why."""
        path = self.visitors_file
        try:
            info = os.lstat(path) if path is not None else None
            stamp = (info.st_mtime_ns, info.st_size) if info is not None else None
        except OSError:
            stamp = None
        if stamp != self._stamp:
            try:
                data = _read_file(path) if stamp is not None else {}
                self._table, self._withdrawn = _visitors_in(data), withdrawn_names(data.get("withdrawn"))
                self._refused = _refused_in(data)
                self.problem = ""
            except (OSError, ValueError) as error:
                self._table, self._withdrawn, self._refused = {}, ("", frozenset()), {}
                self.problem = f"the visitors file {path} cannot be used: {error}"
            self._stamp = stamp
        return self._table

    def withdrew(self, name: str) -> bool:
        """Whether ``name`` is the name of someone who withdrew and is not listed again."""
        listed = self.visitors()
        return str(name).strip().casefold() not in listed and withdrew(name, self._withdrawn)

    def is_admin(self, token: Optional[str]) -> bool:
        """Whether ``token`` is the owner's admin token."""
        return same_token(token, self._admin)

    def being_may(self, kind: str, message: Dict[str, object]) -> bool:
        """Whether ``message`` (an admin message of type ``kind``) is one the being's token
        may send (``BEING_MAY``), with the being's token."""
        ops = BEING_MAY.get(str(kind))
        return ops is not None and str(message.get("op") or "status") in ops and \
            same_token(str(message.get("token") or ""), self._being)

    def refused(self, name: str) -> str:
        """Why the visitors file says ``name`` may not visit in person (a registered person
        without the consent it takes), or ""."""
        self.visitors()
        found = self._refused.get(str(name).strip().casefold())
        return found[1] if found else ""

    def registered(self, name: str) -> bool:
        """Whether the visitors file lists ``name`` (in any letter case), as a visitor or as
        one who may not visit in person."""
        folded = str(name).strip().casefold()
        return folded in self.visitors() or folded in self._refused

    def taken(self, name: str) -> bool:
        """A name the being may not take (a visitor's or a guest's)."""
        return self.registered(name) or is_guest_name(name)

    def admit(self, kind: str, name: str, token: Optional[str]) -> Admission:
        """Whether a join of ``kind`` ("being" or "visitor") under ``name`` with ``token`` is
        let in, and under what name (a being's cleaned: ``clean_name``). A being needs the
        life's token or the admin token, and may not take a visitor's or a guest's name. A visitor is refused under the name of
        someone who withdrew; the owner (the admin token) joins under any name; a listed
        visitor only with their own join token; anyone else, without a token, as the next
        "guest N" when guests are let in."""
        name = clean_name(name) if kind == "being" else str(name or "").strip()[:40]
        admin = self.is_admin(token)
        if kind == "being":
            if not admin and not same_token(token, self._being):
                return Admission(False, error="joining as the being needs the life's token (the being "
                                              "token, or the admin token)")
            if not name:
                return Admission(False, error="a body needs a name", about_token=False)
            if not admin and self.taken(name):
                return Admission(False, error=f"{name} is a visitor's name: the being cannot take it")
            return Admission(True, name, admin=admin)
        if kind != "visitor":
            return Admission(False, error="a body joins as a 'being' or a 'visitor'", about_token=False)
        if name and self.withdrew(name):
            return Admission(False, error=WITHDREW.format(name=name), about_token=False)
        if name and self.refused(name):
            return Admission(False, error=self.refused(name), about_token=False)
        if admin:
            return Admission(True, name, admin=True) if name else \
                Admission(False, error="a body needs a name", about_token=False)
        known = self.visitors().get(name.casefold()) if name else None
        if known is not None:
            if same_token(token, known[1]):
                return Admission(True, known[0])
            return Admission(False, error=f"{known[0]} joins only with their own join token "
                                          "(--join-token-file)")
        if (token or "").strip():
            return Admission(False, error=f"this join token is not {name or 'anyone'}'s")
        if not self.allow_guests:
            return Admission(False, error="this world takes known visitors only: give your join token "
                                          "(--join-token-file); the owner can let guests in with "
                                          "--allow-guests")
        self.guests += 1
        return Admission(True, f"guest {self.guests}", guest=True)


def refusal(admission: Admission) -> Dict[str, str]:
    """The error a refused join is answered with (``"refused": "token"`` when it was
    refused for its token)."""
    if admission.about_token:
        return token_refusal(admission.error)
    return {"type": "error", "error": admission.error}


class Budget:
    """A connection's message budget: ``rate`` a second, up to ``burst`` at once."""

    def __init__(self, rate: float, burst: float):
        self.rate, self.burst = float(rate), float(burst)
        self.left = float(burst)
        self.at = time.monotonic()

    def spend(self, amount: float = 1.0) -> bool:
        """Take ``amount`` from the budget, refilled at ``rate`` a second since it was last
        asked, up to ``burst``. False (and nothing taken) when there is not that much left."""
        now = time.monotonic()
        self.left = min(self.burst, self.left + (now - self.at) * self.rate)
        self.at = now
        if self.left < amount:
            return False
        self.left -= amount
        return True


#: Messages a second (and at once) from a connection that has not shown a token, or a
#: visitor's (the Godot visit client sends ~70 a second while its owner talks); and from the
#: being, a person-runner or the owner's admin connection (lockstep life acts as fast as the
#: world steps).
VISITOR_BUDGET = (250.0, 500.0)
TRUSTED_BUDGET = (2000.0, 4000.0)
#: Sessions a world serves at once (each holds buffers), unless the owner says otherwise.
MAX_SESSIONS = 32


# ------------------------------------------------------------------ a client's side
def read_token(path: os.PathLike) -> str:
    """A copy of a token, with the owner's token file's checks (never created)."""
    from .hosting import owner_token

    return owner_token(path, create=False)


def _quiet(path: Optional[os.PathLike]) -> str:
    try:
        return read_token(path) if path else ""
    except (OSError, ValueError):
        return ""


def _unique(tokens: Iterable[str]) -> List[str]:
    out: List[str] = []
    for token in tokens:
        token = (token or "").strip()
        if token and token not in out:
            out.append(token)
    return out


def being_tokens(token: str = "", path: Optional[os.PathLike] = None, admin_token: str = "",
                 own_files: Sequence[os.PathLike] = (REALISTIC_BEING_TOKEN, REFERENCE_BEING_TOKEN)) -> List[str]:
    """The tokens a being's client tries, in order: ``token``; the file ``path`` (an error
    if it cannot be read); ``$WORLD_BEING_TOKEN``; the admin token; this PC's own worlds'
    being tokens (when the life runs on the world PC)."""
    first = [token, read_token(path) if path else "", os.environ.get(BEING_TOKEN_ENV, ""), admin_token]
    return _unique(first + [_quiet(f) for f in own_files])


def visitor_tokens(token: str = "", path: Optional[os.PathLike] = None, admin_token: str = "") -> List[str]:
    """The tokens a visitor's client tries, in order: ``token``; the file ``path`` (an error
    if it cannot be read); ``$WORLD_JOIN_TOKEN``; the admin token (the owner, on the world
    PC). Empty: the visitor joins as a guest, if the world lets guests in."""
    return _unique([token, read_token(path) if path else "", os.environ.get(JOIN_TOKEN_ENV, ""), admin_token])


def refused_for_token(message: Dict[str, object]) -> bool:
    """Whether a world's message is a refusal for a missing or wrong token (the one check
    every client and the server make: ``world/client.py``, ``realistic_client.py``,
    ``visitor.py``, ``server.py``)."""
    return isinstance(message, dict) and message.get("type") == "error" and message.get("refused") == REFUSED


def token_refusal(error: str, **extra: object) -> Dict[str, object]:
    """The error an admin call or a join is refused with for its token: what
    ``refused_for_token`` recognises."""
    return {"type": "error", **extra, "error": error, "refused": REFUSED}


class TokenRefused(RuntimeError):
    """The world refused a join (or an admin call) for its token."""
