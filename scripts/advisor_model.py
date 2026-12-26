"""The advisor's model, made once from its maker's own files (docs/advisor.md).

    python scripts/advisor_model.py download           # the maker's safetensors, at the pinned revision
    python scripts/advisor_model.py inspect FILE       # a GGUF's header: its architecture, its quantization
    python scripts/advisor_model.py record --sample T  # the verified GGUF put in place, with its manifest
    python scripts/advisor_model.py clean              # the intermediate and the source removed (after record)
    python scripts/advisor_model.py status             # what is there, as JSON (./hbp check)

``./hbp fetch`` runs these in the owner's tools container (this repository's image), with
llama.cpp's own converter, quantizer and llama-completion between them, in llama.cpp's own image
(``brain/machines.py`` ``ADVISOR_RUNTIME``, pinned by digest), without a network:

1. ``download``: the advisor's repository (``brain/machines.py`` ``ADVISOR``, its maker's own on
   Hugging Face) at its pinned revision, into the models volume's Hugging Face cache, after
   checking the volume has room for all of it, the intermediate and the GGUF at once;
2. llama.cpp's ``convert_hf_to_gguf.py`` to an intermediate bf16 GGUF (its text model only:
   ``--no-mtp``, and without ``--mmproj`` the vision tower stays out), then ``llama-quantize`` to
   ``ADVISOR_QUANT`` (Q4_K_M) as ``<file>.part``;
3. ``inspect`` (its header: llama.cpp's architecture name for it, the k-quant) and a sample: the
   model loaded and asked to complete "The capital of Norway is" (it must say Oslo);
4. ``record``: the part renamed into place only now (the advisor's server waits for this file, so
   it never loads one half-made) and its manifest beside it: where it came from (repository,
   revision, llama.cpp's release and images), its size, its sha256, its header, the sample;
5. ``clean``: only once the manifest says it verified, the intermediate removed, and the source
   safetensors removed from the cache (huggingface_hub's own cache deletion): they are a cache of
   the maker's files, downloaded again if the GGUF is ever made anew. Said so, with the space freed.

Nothing here runs a model or reaches anything but Hugging Face (``download``). Standard library,
and huggingface_hub for the download and the cache.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain import machines  # noqa: E402

#: The repository's files the converter reads: configs, the weights, the tokenizer, its chat
#: template, the card and licence.
PATTERNS = ("*.json", "*.safetensors", "tokenizer*", "*.txt", "*.jinja", "*.md", "LICENSE")
#: llama.cpp's file type number for each k-quant it may be asked for (gguf-py's LlamaFileType).
FILE_TYPES = {"Q4_K_M": 15, "Q4_K_S": 14, "Q5_K_M": 17, "Q6_K": 18, "Q8_0": 7, "BF16": 32}
#: What the sample asks, and the word its answer must hold.
SAMPLE_PROMPT = "The capital of Norway is"
SAMPLE_WORD = "Oslo"


# ------------------------------------------------------------------ where things are
def paths(name: str = machines.ADVISOR, quant: str = machines.ADVISOR_QUANT,
          folder: str = machines.ADVISOR_DIR, models: str = "/srv/hbp/models") -> Dict[str, str]:
    """Where each file of the making is, in the models volume as the containers see it: the
    ``source`` snapshot in the Hugging Face cache (``HF_HOME`` is the models volume), the ``bf16``
    intermediate, the quantized ``part``, the ``gguf`` in place, its ``manifest``."""
    info = machines.ADVISOR_MODELS[name]
    org, repo = name.split("/")
    gguf = f"{folder}/{machines.advisor_file(name, quant)}"
    return {"source": f"{models}/hub/models--{org}--{repo}/snapshots/{info['revision']}",
            "bf16": f"{folder}/.{repo}-bf16.gguf", "part": gguf + ".part", "gguf": gguf,
            "manifest": gguf[:-len(".gguf")] + ".json", "folder": folder}


def need_gb(name: str = machines.ADVISOR) -> Dict[str, float]:
    """The disk the making needs at its peak, GB: the download, the bf16 intermediate (two bytes
    a weight) and the GGUF, all at once (the first two are removed at the end)."""
    counts = machines.advisor_counts(name)
    return {"download": float(machines.ADVISOR_MODELS[name]["download_gb"]),
            "bf16": counts["total"] * 2 / 1e9, "gguf": machines.advisor_gguf_gb(name)}


# ------------------------------------------------------------------ the GGUF header
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _read(handle: BinaryIO, size: int) -> bytes:
    """``size`` bytes, or ValueError when the file ends first."""
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("the file ends inside its header")
    return data


def _value(handle: BinaryIO, kind: int, keep: bool = True):
    """One value of GGUF type ``kind`` (its spec: numbers, bool, string, array), read; an array's
    items are skipped unless ``keep``, and only its length returned."""
    if kind in _SCALARS:
        fmt = _SCALARS[kind]
        return struct.unpack(fmt, _read(handle, struct.calcsize(fmt)))[0]
    if kind == 8:
        (length,) = struct.unpack("<Q", _read(handle, 8))
        if length > 1 << 24:
            raise ValueError("a string in its header is implausibly long")
        return _read(handle, length).decode("utf-8", errors="replace")
    if kind == 9:
        (item, count) = struct.unpack("<IQ", _read(handle, 12))
        for _ in range(count):
            _value(handle, item, keep=False)
        return count
    raise ValueError(f"unknown GGUF value type {kind}")


def inspect(path: str) -> Dict[str, object]:
    """A GGUF's header (the GGUF spec: magic, version, tensor count, key-value pairs): its
    ``architecture`` (``general.architecture``), ``file_type`` (``general.file_type``), ``name``,
    ``tensors`` and ``bytes``. ValueError for a file that is not a GGUF."""
    wanted = {"general.architecture": "architecture", "general.file_type": "file_type", "general.name": "name"}
    out: Dict[str, object] = {"bytes": os.path.getsize(path)}
    with open(path, "rb") as handle:
        if _read(handle, 4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version, tensors, pairs = struct.unpack("<IQQ", _read(handle, 20))
        out.update(version=version, tensors=tensors)
        for _ in range(pairs):
            (length,) = struct.unpack("<Q", _read(handle, 8))
            key = _read(handle, length).decode("utf-8", errors="replace")
            (kind,) = struct.unpack("<I", _read(handle, 4))
            value = _value(handle, kind)
            if key in wanted:
                out[wanted[key]] = value
            if all(v in out for v in wanted.values()):
                break
    return out


def expected(name: str = machines.ADVISOR, quant: str = machines.ADVISOR_QUANT) -> Dict[str, object]:
    """What the advisor's GGUF's header must say: llama.cpp's architecture name for the model, and
    the k-quant's file type."""
    return {"architecture": machines.ADVISOR_MODELS[name]["gguf"], "file_type": FILE_TYPES[quant]}


def header_problems(header: Dict[str, object], name: str = machines.ADVISOR,
                    quant: str = machines.ADVISOR_QUANT) -> List[str]:
    """What is wrong with a header for the advisor, in words (empty when nothing is)."""
    want = expected(name, quant)
    return [f"its {key} is {header.get(key)!r}, not {value!r}" for key, value in want.items()
            if header.get(key) != value]


def sha256(path: str, chunk: int = 1 << 24) -> str:
    """The file's sha256, read in ``chunk``-byte pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------ the steps
def download(name: str, where: Dict[str, str], models: str) -> int:
    """The maker's repository at its pinned revision into the cache, after checking the disk has
    room for the making's peak (``need_gb``) beyond what is already there; 1 when it has not."""
    need = need_gb(name)
    have = 0.0
    if Path(where["source"]).exists():
        have = sum(p.stat().st_size for p in Path(where["source"]).rglob("*") if p.is_file()) / 1e9
    free = shutil.disk_usage(models).free / 1e9
    short = sum(need.values()) - have - free
    if short > 0:
        print(f"Not enough room in the models volume to make the advisor's model: it needs {sum(need.values()):.0f} GB "
              f"at its peak (the download {need['download']:.0f}, an intermediate {need['bf16']:.0f}, the GGUF "
              f"{need['gguf']:.0f}; the first two are removed at the end), {free:.0f} GB are free. Free "
              f"{short:.0f} GB (docker system df shows what Docker keeps), then ./hbp fetch again.")
        return 1
    from brain import hub

    revision = str(machines.ADVISOR_MODELS[name]["revision"])
    print(f"{name} at revision {revision[:12]} ({need['download']:.0f} GB, the maker's own files on Hugging Face)")
    folder = hub.fetch(name, PATTERNS, revision=revision)
    print(json.dumps({"folder": folder}))
    return 0


def record(name: str, quant: str, where: Dict[str, str], sample: str) -> int:
    """The verified part put in place and its manifest written (the module docstring, step 4);
    1 when its header is not the advisor's or the sample did not answer."""
    part = where["part"]
    if not Path(part).exists():
        print(f"No {part}: the quantizer did not write it.")
        return 1
    header = inspect(part)
    problems = header_problems(header, name, quant)
    if SAMPLE_WORD.lower() not in (sample or "").lower():
        problems.append(f"asked to complete {SAMPLE_PROMPT!r}, it did not say {SAMPLE_WORD}: {sample[-200:]!r}")
    if problems:
        print("The advisor's model did not verify: " + "; ".join(problems) + ". Nothing was put in place, and the "
              "source is kept.")
        return 1
    digest = sha256(part)
    os.replace(part, where["gguf"])
    runtime = machines.ADVISOR_RUNTIME
    manifest = {"model": name, "revision": machines.ADVISOR_MODELS[name]["revision"], "quant": quant,
                "file": Path(where["gguf"]).name, "bytes": header["bytes"], "sha256": digest,
                "header": {k: header.get(k) for k in ("architecture", "file_type", "name", "tensors", "version")},
                "llama_cpp": {"release": runtime["release"], "source": runtime["source"],
                              "converter": runtime["images"]["full"]},
                "made": dt.datetime.now().isoformat(timespec="seconds"),
                "sample": {"prompt": SAMPLE_PROMPT, "answer": " ".join(sample.split())[-400:]},
                "verified": True, "source_removed": False}
    Path(where["manifest"]).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"The advisor's model is made: {where['gguf']} ({header['bytes'] / 1e9:.1f} GB, {quant}, "
          f"{header.get('architecture')}), sha256 {digest[:16]}..., verified (it said {SAMPLE_WORD}).")
    return 0


def _manifest(where: Dict[str, str]) -> Optional[dict]:
    """The manifest beside the GGUF, or None when there is none (or it does not read)."""
    try:
        return json.loads(Path(where["manifest"]).read_text())
    except (OSError, ValueError):
        return None


def clean(name: str, where: Dict[str, str]) -> int:
    """The intermediate and the source removed, only after the GGUF verified (its manifest says so,
    and the file in place is its size): the module docstring, step 5. Says what it removed."""
    manifest = _manifest(where)
    gguf = Path(where["gguf"])
    if not manifest or not manifest.get("verified") or not gguf.exists() or gguf.stat().st_size != manifest.get("bytes"):
        print("The advisor's model has not verified: nothing is removed (its source is kept).")
        return 1
    freed = 0
    for leftover in (where["bf16"], where["part"]):
        if Path(leftover).exists():
            freed += Path(leftover).stat().st_size
            Path(leftover).unlink()
    revision = str(machines.ADVISOR_MODELS[name]["revision"])
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
        held = [r for repo in cache.repos if repo.repo_id == name for r in repo.revisions if r.commit_hash == revision]
        if held:
            strategy = cache.delete_revisions(revision)
            freed += strategy.expected_freed_size
            strategy.execute()
    except Exception as error:  # noqa: BLE001 — the GGUF is made; a cache left behind is said, not fatal
        print(f"The source could not be removed from the cache ({type(error).__name__}: {error}); it is "
              f"kept, and can be removed by hand (huggingface-cli delete-cache).")
        return 0
    manifest["source_removed"] = dt.datetime.now().isoformat(timespec="seconds")
    Path(where["manifest"]).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"Removed the intermediate and the source safetensors ({freed / 1e9:.0f} GB freed): the source is a "
          f"cache of {name}'s own files, downloaded again by ./hbp fetch if the GGUF is ever made anew. The "
          f"advisor's model itself ({where['gguf']}) is kept.")
    return 0


def status(name: str, quant: str, where: Dict[str, str]) -> Dict[str, object]:
    """What is there (``./hbp check``, ``./hbp fetch``): the GGUF and its size, its manifest, whether
    they agree (its size and header the advisor's), and whether the source is still cached."""
    gguf = Path(where["gguf"])
    manifest = _manifest(where)
    out: Dict[str, object] = {"model": name, "quant": quant, "file": str(gguf), "exists": gguf.exists(),
                              "manifest": manifest, "source": Path(where["source"]).exists(),
                              "part": Path(where["part"]).exists()}
    problems: List[str] = []
    if not gguf.exists():
        problems.append("not made yet: ./hbp fetch makes it")
    elif not manifest:
        problems.append("it has no manifest: it was not made by ./hbp fetch, or did not finish")
    else:
        try:
            header = inspect(str(gguf))
        except (OSError, ValueError) as error:
            header = {"bytes": gguf.stat().st_size}
            problems.append(f"it does not read as a GGUF ({error})")
        out["bytes"] = header["bytes"]
        if header["bytes"] != manifest.get("bytes"):
            problems.append(f"its size is {header['bytes']:,} bytes, not the {manifest.get('bytes'):,} it was made with")
        problems += header_problems(header, name, quant)
        if manifest.get("model") != name or manifest.get("quant") != quant:
            problems.append(f"it was made of {manifest.get('model')} ({manifest.get('quant')}), not {name} ({quant})")
    out["problems"] = problems
    out["verified"] = not problems
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("download", "inspect", "record", "clean", "status"))
    parser.add_argument("file", nargs="?", default="", help="inspect: the GGUF to read")
    parser.add_argument("--model", default=machines.ADVISOR)
    parser.add_argument("--quant", default=machines.ADVISOR_QUANT)
    parser.add_argument("--dir", default=machines.ADVISOR_DIR, help="where the advisor's GGUF is kept")
    parser.add_argument("--models", default="/srv/hbp/models", help="the models volume (HF_HOME)")
    parser.add_argument("--sample", default="", help="record: what the model said to the sample")
    args = parser.parse_args(argv)
    if args.model not in machines.ADVISOR_MODELS:
        parser.error(f"--model: one of {', '.join(machines.ADVISOR_MODELS)}")
    where = paths(args.model, args.quant, args.dir, args.models)
    if args.step != "status":
        Path(where["folder"]).mkdir(parents=True, exist_ok=True)
    if args.step == "download":
        return download(args.model, where, args.models)
    if args.step == "inspect":
        header = inspect(args.file or where["part"])
        problems = header_problems(header, args.model, args.quant)
        print(json.dumps(dict(header, problems=problems)))
        return 1 if problems else 0
    if args.step == "record":
        return record(args.model, args.quant, where, args.sample)
    if args.step == "clean":
        return clean(args.model, where)
    print(json.dumps(status(args.model, args.quant, where)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
