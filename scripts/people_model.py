"""The household's small model, made once from its maker's own files (docs/setup.md, the household).

    python scripts/people_model.py download           # the maker's safetensors at the pinned revision, checked
    python scripts/people_model.py inspect FILE       # a GGUF's header: its architecture, its quantization
    python scripts/people_model.py record --sample T  # the verified GGUF put in place, with its manifest
    python scripts/people_model.py clean              # the intermediate and the source removed (after record)
    python scripts/people_model.py status             # what is there, as JSON (./hbp check, ./hbp fetch)

The household's people (world/household.json: Marit, Tobias, Ingrid, Nora) each talk through a
"mind": one llama.cpp server (the ``people-models`` service, deploy/compose.people-models.yaml) with
a slot for each of them, serving ``brain/machines.py`` ``HOUSEHOLD``'s model in llama.cpp's 4-bit
k-quant. ``./hbp fetch`` makes its GGUF exactly as it makes the advisor's (scripts/advisor_model.py),
in the owner's tools container and in llama.cpp's own image (pinned by digest), without a network:

1. ``download``: the maker's own repository (``MODEL``, Qwen's on Hugging Face) at its pinned
   revision, only the files the converter reads (``FILES``), into the models volume's cache; then
   every file checked against its size and SHA-256 written here (``FILES``: read from the
   repository at that revision). A file that does not match is removed, and nothing is made from it;
2. llama.cpp's ``convert_hf_to_gguf.py`` to a bf16 GGUF, then ``llama-quantize`` to ``QUANT``;
3. ``inspect`` (its header: llama.cpp's ``qwen3``, the k-quant) and a sample: asked to complete
   "The capital of Norway is", it must say Oslo;
4. ``record``: put in place (the service waits for this file) with its manifest: where it came
   from, the files' digests, llama.cpp's release and image, its own size and SHA-256, the sample;
5. ``clean``: once verified, the intermediate and the source safetensors removed (a cache of the
   maker's files: downloaded again if it is ever made anew).

No third party's re-upload is ever used: the maker's files, the maker's revision, llama.cpp's own
tools. Standard library, and huggingface_hub for the download and the cache.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for folder in (str(ROOT), str(HERE)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

import advisor_model as A  # noqa: E402 — the advisor's maker: the GGUF header, the sample, sha256
from brain import machines  # noqa: E402

#: The model, as brain/machines.py HOUSEHOLD names it (its maker's repository).
MODEL = str(machines.HOUSEHOLD["model"])
#: The maker's repository at this commit (read on Hugging Face in December 2026).
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
#: Every file the converter reads, with its size and SHA-256 at ``REVISION`` (the weights' and the
#: tokenizer's as the repository's own LFS pointers give them; the others as downloaded and hashed).
FILES: Dict[str, Dict[str, object]] = {
    "config.json": {"bytes": 726, "sha256": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"},
    "generation_config.json": {"bytes": 239,
                               "sha256": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2"},
    "model.safetensors.index.json": {"bytes": 25605,
                                     "sha256": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d"},
    "model-00001-of-00002.safetensors": {"bytes": 3441185608,
                                         "sha256": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"},
    "model-00002-of-00002.safetensors": {"bytes": 622329984,
                                         "sha256": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"},
    "tokenizer.json": {"bytes": 11422654, "sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"},
    "tokenizer_config.json": {"bytes": 9732,
                              "sha256": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"},
    "merges.txt": {"bytes": 1671853, "sha256": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"},
    "vocab.json": {"bytes": 2776833, "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"},
    "LICENSE": {"bytes": 11343, "sha256": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"},
}
#: llama.cpp's architecture name for it, and the quantization made.
ARCHITECTURE = "qwen3"
QUANT = "Q4_K_M"
#: Where the GGUF is kept in the models volume (read-only to the service), and the name it is served as
#: (each person's "mind" asks for it: world/household.json).
FOLDER = "/srv/hbp/models/people"
ALIAS = "qwen3-1.7b"


def file_name() -> str:
    """The GGUF's file name: ``Qwen3-1.7B-Q4_K_M.gguf``."""
    return f"{MODEL.split('/')[-1]}-{QUANT}.gguf"


def paths(folder: str = FOLDER, models: str = "/srv/hbp/models") -> Dict[str, str]:
    """Where each file of the making is, as the containers see them: the ``source`` snapshot in the
    Hugging Face cache, the ``bf16`` intermediate, the quantized ``part``, the ``gguf`` in place, its
    ``manifest``."""
    org, repo = MODEL.split("/")
    gguf = f"{folder}/{file_name()}"
    return {"source": f"{models}/hub/models--{org}--{repo}/snapshots/{REVISION}",
            "bf16": f"{folder}/.{repo}-bf16.gguf", "part": gguf + ".part", "gguf": gguf,
            "manifest": gguf[:-len(".gguf")] + ".json", "folder": folder}


def need_gb() -> Dict[str, float]:
    """The disk the making needs at its peak, GB: the download, the bf16 intermediate (two bytes a
    weight) and the GGUF (``brain/machines.py`` HOUSEHOLD's figures), all at once."""
    weights = float(machines.HOUSEHOLD["parameters"])
    return {"download": sum(float(f["bytes"]) for f in FILES.values()) / 1e9, "bf16": weights * 2 / 1e9,
            "gguf": weights * float(machines.HOUSEHOLD["bits_per_weight"]) / 8 / 1e9}


def expected() -> Dict[str, object]:
    """What the GGUF's header must say."""
    return {"architecture": ARCHITECTURE, "file_type": A.FILE_TYPES[QUANT]}


def header_problems(header: Dict[str, object]) -> List[str]:
    """What is wrong with a header for the household's model, in words (empty when nothing is)."""
    return [f"its {key} is {header.get(key)!r}, not {value!r}" for key, value in expected().items()
            if header.get(key) != value]


def source_problems(folder: str) -> List[str]:
    """Each file of the download that is missing, or whose size or SHA-256 is not the one pinned here."""
    out = []
    for name, want in FILES.items():
        path = Path(folder) / name
        if not path.is_file():
            out.append(f"{name} is missing")
            continue
        size = path.stat().st_size
        if size != want["bytes"]:
            out.append(f"{name} is {size:,} bytes, not {int(want['bytes']):,}")
            continue
        if A.sha256(str(path)) != want["sha256"]:
            out.append(f"{name}'s SHA-256 is not the one pinned")
    return out


# ------------------------------------------------------------------ the steps
def download(where: Dict[str, str], models: str) -> int:
    """The maker's files at the pinned revision into the cache (after checking the room the making
    needs), then each checked against its pinned size and SHA-256; 1 when there is no room, or a file
    does not match (it is removed from the cache, so the next fetch downloads it again)."""
    import shutil

    need = need_gb()
    free = shutil.disk_usage(models).free / 1e9
    if sum(need.values()) > free + (need["download"] if Path(where["source"]).exists() else 0.0):
        print(f"Not enough room in the models volume to make the household's model: it needs "
              f"{sum(need.values()):.1f} GB at its peak, {free:.1f} GB are free. Free some (docker system df), "
              f"then ./hbp fetch again.")
        return 1
    from brain import hub

    print(f"{MODEL} at revision {REVISION[:12]} ({need['download']:.1f} GB, the maker's own files on Hugging Face)")
    folder = hub.fetch(MODEL, list(FILES), revision=REVISION)
    problems = source_problems(folder)
    if problems:
        for name in FILES:
            target = Path(folder) / name
            if not any(p.startswith(name) for p in problems):
                continue
            # The cache's blob behind the snapshot's link too, so the next download fetches it anew.
            blob = target.resolve() if target.is_symlink() else None
            for path in (blob, target):
                if path is not None and (path.exists() or path.is_symlink()):
                    path.unlink()
        print("The household's model's files did not check out: " + "; ".join(problems) + ". They are removed; "
              "nothing is made of them (./hbp fetch downloads them again).")
        return 1
    print(json.dumps({"folder": folder, "checked": len(FILES)}))
    return 0


def record(where: Dict[str, str], sample: str) -> int:
    """The verified part put in place and its manifest written; 1 when its header is not the
    household's model's, or the sample did not answer."""
    part = where["part"]
    if not Path(part).exists():
        print(f"No {part}: the quantizer did not write it.")
        return 1
    header = A.inspect(part)
    problems = header_problems(header)
    if A.SAMPLE_WORD.lower() not in (sample or "").lower():
        problems.append(f"asked to complete {A.SAMPLE_PROMPT!r}, it did not say {A.SAMPLE_WORD}: {sample[-200:]!r}")
    if problems:
        print("The household's model did not verify: " + "; ".join(problems) + ". Nothing was put in place.")
        return 1
    digest = A.sha256(part)
    os.replace(part, where["gguf"])
    runtime = machines.ADVISOR_RUNTIME
    manifest = {"model": MODEL, "revision": REVISION, "quant": QUANT, "file": Path(where["gguf"]).name,
                "alias": ALIAS, "bytes": header["bytes"], "sha256": digest,
                "source_files": {name: f["sha256"] for name, f in FILES.items()},
                "header": {k: header.get(k) for k in ("architecture", "file_type", "name", "tensors", "version")},
                "llama_cpp": {"release": runtime["release"], "source": runtime["source"],
                              "converter": runtime["images"]["full"]},
                "made": dt.datetime.now().isoformat(timespec="seconds"),
                "sample": {"prompt": A.SAMPLE_PROMPT, "answer": " ".join(sample.split())[-400:]},
                "verified": True, "source_removed": False}
    Path(where["manifest"]).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"The household's model is made: {where['gguf']} ({header['bytes'] / 1e9:.2f} GB, {QUANT}), sha256 "
          f"{digest[:16]}..., verified (it said {A.SAMPLE_WORD}).")
    return 0


def _manifest(where: Dict[str, str]) -> Optional[dict]:
    """The manifest beside the GGUF, or None."""
    try:
        return json.loads(Path(where["manifest"]).read_text())
    except (OSError, ValueError):
        return None


def clean(where: Dict[str, str]) -> int:
    """The intermediate and the source removed, only once the GGUF verified and is its size."""
    manifest = _manifest(where)
    gguf = Path(where["gguf"])
    if not manifest or not manifest.get("verified") or not gguf.exists() or gguf.stat().st_size != manifest.get("bytes"):
        print("The household's model has not verified: nothing is removed.")
        return 1
    freed = 0
    for leftover in (where["bf16"], where["part"]):
        if Path(leftover).exists():
            freed += Path(leftover).stat().st_size
            Path(leftover).unlink()
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
        held = [r for repo in cache.repos if repo.repo_id == MODEL for r in repo.revisions if r.commit_hash == REVISION]
        if held:
            strategy = cache.delete_revisions(REVISION)
            freed += strategy.expected_freed_size
            strategy.execute()
    except Exception as error:  # noqa: BLE001 — the GGUF is made; a cache left behind is said, not fatal
        print(f"The source could not be removed from the cache ({type(error).__name__}: {error}); it is kept.")
        return 0
    manifest["source_removed"] = dt.datetime.now().isoformat(timespec="seconds")
    Path(where["manifest"]).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"Removed the intermediate and the source safetensors ({freed / 1e9:.1f} GB freed). The household's model "
          f"itself ({where['gguf']}) is kept.")
    return 0


def status(where: Dict[str, str]) -> Dict[str, object]:
    """What is there: the GGUF and its size, its manifest, whether they agree (its size, its SHA-256 at
    making, its header the household's model's)."""
    gguf = Path(where["gguf"])
    manifest = _manifest(where)
    out: Dict[str, object] = {"model": MODEL, "quant": QUANT, "file": str(gguf), "exists": gguf.exists(),
                              "manifest": manifest, "source": Path(where["source"]).exists(),
                              "part": Path(where["part"]).exists(), "alias": ALIAS}
    problems: List[str] = []
    if not gguf.exists():
        problems.append("not made yet: ./hbp fetch makes it")
    elif not manifest:
        problems.append("it has no manifest: it was not made by ./hbp fetch, or did not finish")
    else:
        try:
            header = A.inspect(str(gguf))
        except (OSError, ValueError) as error:
            header = {"bytes": gguf.stat().st_size}
            problems.append(f"it does not read as a GGUF ({error})")
        out["bytes"] = header["bytes"]
        if header["bytes"] != manifest.get("bytes"):
            problems.append(f"its size is {header['bytes']:,} bytes, not the {manifest.get('bytes'):,} it was made with")
        problems += header_problems(header)
        if manifest.get("model") != MODEL or manifest.get("revision") != REVISION or manifest.get("quant") != QUANT:
            problems.append(f"it was made of {manifest.get('model')} at {str(manifest.get('revision'))[:12]} "
                            f"({manifest.get('quant')}), not {MODEL} at {REVISION[:12]} ({QUANT})")
    out["problems"] = problems
    out["verified"] = not problems
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("download", "inspect", "record", "clean", "status"))
    parser.add_argument("file", nargs="?", default="", help="inspect: the GGUF to read")
    parser.add_argument("--dir", default=FOLDER, help="where the household's GGUF is kept")
    parser.add_argument("--models", default="/srv/hbp/models", help="the models volume (HF_HOME)")
    parser.add_argument("--sample", default="", help="record: what the model said to the sample")
    args = parser.parse_args(argv)
    where = paths(args.dir, args.models)
    if args.step != "status":
        Path(where["folder"]).mkdir(parents=True, exist_ok=True)
    if args.step == "download":
        return download(where, args.models)
    if args.step == "inspect":
        header = A.inspect(args.file or where["part"])
        problems = header_problems(header)
        print(json.dumps(dict(header, problems=problems)))
        return 1 if problems else 0
    if args.step == "record":
        return record(where, args.sample)
    if args.step == "clean":
        return clean(where)
    print(json.dumps(status(where)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
