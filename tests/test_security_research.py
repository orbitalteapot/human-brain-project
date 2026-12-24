"""Security: the research record's files, the tokens, forgetting.

The record holds real people's words and names, and the tokens open it. Here: the
record's folder is its owner's only (0700) and every file in it 0600, also after
forgetting rewrites a day; a token file is never read or written through a symbolic link
(whoever planted one would choose the token, or have it written over a file of theirs)
and a token file others could read is made owner-only again; a forgotten name cannot be
recovered from what the row keeps (its digest is salted, and the salt is gone); and
forgetting never unpickles a file it finds beside the checkpoint (a file the being's own
code may have written: unpickling it ran that code as the owner).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest
import torch

from brain.research import governance as gov
from brain.research.record import FORGOTTEN, ResearchRecord, erase, field_digest, rows, verify
from world.hosting import owner_token

NAME = "Zephyrine"


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


# ------------------------------------------------------------------ tokens --
def test_a_new_token_file_is_owner_only(tmp_path):
    token = owner_token(tmp_path / "deep" / ".token")
    assert len(token) >= 32 and _mode(tmp_path / "deep" / ".token") == 0o600
    assert owner_token(tmp_path / "deep" / ".token") == token


def test_a_token_file_others_could_read_is_made_owner_only(tmp_path):
    path = tmp_path / ".token"
    path.write_text("k" * 48 + "\n")
    os.chmod(path, 0o644)
    assert owner_token(path) == "k" * 48
    assert _mode(path) == 0o600


def test_a_token_file_that_is_a_link_is_refused(tmp_path):
    chosen = tmp_path / "chosen.txt"
    chosen.write_text("c" * 48)                           # a token someone else chose
    link = tmp_path / ".token"
    link.symlink_to(chosen)
    with pytest.raises(PermissionError):
        owner_token(link)
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")                         # too short to be a token: would be overwritten
    other = tmp_path / ".admin-token"
    other.symlink_to(victim)
    with pytest.raises(PermissionError):
        owner_token(other)
    assert victim.read_text() == "precious"


def test_the_research_page_reads_the_token_the_same_way(tmp_path):
    from brain.research.page import research_token

    root = tmp_path / "research"
    root.mkdir()
    (root / ".token").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(PermissionError):
        research_token(root)


# ------------------------------------------------------------------ the record --
def test_the_record_is_its_owners_only(tmp_path):
    root = tmp_path / "research"
    root.mkdir(mode=0o755)
    os.chmod(root, 0o755)                                 # made earlier, readable by all
    with ResearchRecord(root, sync_every=1) as record:
        sid = record.begin("visit", participants=[{"name": NAME, "role": "guest"}])
        record.event("heard", {"text": "my words", "speaker": NAME}, who=NAME)
        record.end(sid)
        record.rewrite_rows(lambda row: bool(erase(row)) if row.get("who") == NAME else False)
    assert _mode(root) == 0o700 and _mode(root / "days") == 0o700 and _mode(root / "sessions") == 0o700
    files = [p for p in root.rglob("*") if p.is_file()]
    assert files and all(_mode(p) == 0o600 for p in files), {str(p): oct(_mode(p)) for p in files}
    assert verify(root).ok


def test_a_forgotten_name_cannot_be_recovered_from_what_is_left(tmp_path):
    root = tmp_path / "research"
    with ResearchRecord(root) as record:
        record.event("heard", {"text": "Hello, I am " + NAME, "speaker": NAME}, who=NAME)
    changed = []

    def forget(row):
        if row.get("who") != NAME:
            return False
        erase(row)
        changed.append(row)
        return True

    with ResearchRecord(root) as record:
        record.rewrite_rows(forget)
    (row,) = [r for r in rows(root) if r["kind"] == "heard"]
    text = json.dumps(row)
    assert NAME not in text and row["who"] == FORGOTTEN and row["data"]["speaker"] == FORGOTTEN
    assert "salt" not in row or not ({"speaker", "text", "@who"} & set(row["salt"]))
    # Guessing does not find it: the kept digests are salted, and the salt is gone.
    for guess in (NAME, "Hello, I am " + NAME):
        for key in ("speaker", "text", "@who"):
            plain = hashlib.sha256(json.dumps(guess, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
            assert row["erased"][key] != plain
            assert field_digest({**row, "erased": {}, "salt": {}, "who": guess,
                                 "data": {**row["data"], key: guess}}, key) != row["erased"][key]
    assert verify(root).ok


# ------------------------------------------------------------------ forgetting --
class _Planted:
    """What the being's code could leave beside the checkpoint: a pickle that runs a
    command when it is loaded."""

    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


def test_forgetting_never_unpickles_what_it_finds(tmp_path):
    marker = tmp_path / "ran-as-the-owner"
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    torch.save({"note": f"{NAME} said hello", "x": _Planted(marker)}, checkpoints / "helper.mind.pt")
    torch.save({"log": [f"what did {NAME} mean?"], "w": torch.zeros(2)}, checkpoints / "plain.mind.pt")
    with ResearchRecord(tmp_path / "research") as record:
        record.event("heard", {"text": "hello there", "speaker": NAME}, who=NAME)
    stores = gov.Stores(record=tmp_path / "research", checkpoint=checkpoints / "brain.pt", household=None,
                        journal=None)
    gov.forget_person(NAME, stores, log=lambda line: None)
    assert not marker.exists()
    plain = torch.load(checkpoints / "plain.mind.pt", weights_only=True)
    assert NAME not in json.dumps(plain["log"])                  # a plain torch file is still redacted
    assert _mode(tmp_path / "research") == 0o700
