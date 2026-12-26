"""Register the owner's own files for the realistic world: textures for the house's surfaces
(photos of your own, or the textures of your home's scan), furniture and things, human
figures and a night sky. Nothing is downloaded: the house is drawn as the project draws it,
and a file of yours replaces the matching surface, piece or figure.

    python world/realistic/own_assets.py                 # register what is in world/realistic/assets/
    python world/realistic/own_assets.py --roles         # the names the world understands
    python world/realistic/own_assets.py --from DIR --dir VOLUME   # copy DIR's files there, then register

Put your files in ``world/realistic/assets/`` (git-ignored: never committed), named by what
they are for:

    materials/<role>/albedo.jpg       the colour (.jpg or .png); beside it, if you have them,
                                      normal, roughness, ao and height (.jpg or .png)
    models/<role>/<any name>.glb      a model (.glb, .gltf or .fbx), fitted into the piece's place
    humans/<name>.glb                 a figure (.glb, .gltf or .fbx) for being, visitor, Marit,
                                      Tobias, Ingrid, Nora, or default (anyone without their own)
    sky/night.jpg                     a night sky, equirectangular (.jpg, .png or .hdr)

``manifest.json`` is written beside them; the Godot project loads it the next time the
world starts (``scripts/assets.gd``). A role you leave out keeps the house's own look.
``--from`` is what ``./hbp fetch`` runs on the world PC: it copies your folder into the
world's assets volume (replacing what an earlier run copied there) and registers it.

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Optional

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

#: The surfaces the world draws (assets.gd's LOOKS) and the width, in metres, one repeat of
#: a texture covers on them.
MATERIALS: Dict[str, float] = {
    "floor_wood": 2.0, "floor_tiles": 1.2, "wall_plaster": 2.5, "wall_exterior": 3.0, "ceiling": 2.5,
    "grass": 3.0, "ground": 3.0, "path": 1.5, "roof": 2.0, "fence": 1.5, "wood": 1.0, "wood_dark": 1.0,
    "fabric": 0.6, "linen": 0.6, "countertop": 1.5, "metal": 1.0, "stone": 1.2, "bark": 1.0, "leaves": 1.0,
    # the alternatives the day's variation swaps in (variation.json, docs/houses.md)
    "floor_wood_dark": 2.0, "floor_oak": 2.0, "floor_carpet": 1.0, "floor_tiles_dark": 1.2, "wall_paint": 2.5,
    "wall_paint_warm": 2.5, "wall_wallpaper": 1.0, "wall_exterior_brick": 2.0, "wall_exterior_wood": 2.0,
    "fabric_wool": 0.6, "fabric_velvet": 0.6, "fabric_linen": 0.6, "wood_oak": 1.0, "wood_walnut": 1.0,
    # the Norwegian house's own look (house.json "look")
    "wall_panel": 2.0, "floor_pine": 2.4, "wall_cladding": 2.0, "trim": 1.0, "trim_white": 1.0,
    "fence_white": 1.5, "roof_dark": 2.0, "snow": 3.0,
}
#: The furniture and things a model can replace (house.json "model").
MODELS = ("sofa", "bed", "bedside", "table", "desk", "shelf", "tree", "bench", "cup", "apple", "bread", "ball",
          "book", "lamp", "box", "basket")
HUMANS = ("being", "visitor", "Marit", "Tobias", "Ingrid", "Nora", "default")
SKIES = ("night",)
MAPS = ("albedo", "normal", "roughness", "ao", "height")
FOLDERS = ("materials", "models", "humans", "sky")
FIGURE = (".glb", ".gltf", ".fbx")


def _first(folder: Path, stem: str, suffixes: Iterable[str]) -> Optional[str]:
    for suffix in suffixes:
        if (folder / f"{stem}{suffix}").is_file():
            return f"{stem}{suffix}"
    return None


def scan(root: Path, say=print) -> dict:
    """The manifest of what is in ``root``: only files you put there, each under its role."""
    manifest: dict = {"materials": {}, "models": {}, "humans": {}, "hdri": {}}
    for folder in sorted(p for p in (root / "materials").glob("*") if p.is_dir()):
        entry = {"dir": f"materials/{folder.name}", "tile_m": MATERIALS.get(folder.name, 2.0), "source": "your own"}
        for name in MAPS:
            found = _first(folder, name, (".jpg", ".png"))
            if found:
                entry[name] = found
        if "albedo" not in entry:
            say(f"  materials/{folder.name}: no albedo.jpg or albedo.png, so not used")
            continue
        manifest["materials"][folder.name] = entry
        say(f"  material {folder.name}: {', '.join(n for n in MAPS if n in entry)}"
            + ("" if folder.name in MATERIALS else "  (not a surface the house draws: --roles)"))
    for folder in sorted(p for p in (root / "models").glob("*") if p.is_dir()):
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in FIGURE)
        if not files:
            say(f"  models/{folder.name}: no .glb, .gltf or .fbx, so not used")
            continue
        manifest["models"][folder.name] = {"file": f"models/{folder.name}/{files[0].name}", "source": "your own"}
        say(f"  model {folder.name}: {files[0].name}"
            + ("" if folder.name in MODELS else "  (no piece of the house is called that: --roles)"))
    for path in sorted((root / "humans").glob("*")):
        if path.suffix.lower() in FIGURE and path.stem in HUMANS:
            manifest["humans"][path.stem] = {"file": f"humans/{path.name}", "source": "your own"}
            say(f"  figure {path.stem}: {path.name}")
        elif path.is_file():
            say(f"  humans/{path.name}: not a figure for {', '.join(HUMANS)}, so not used")
    for role in SKIES:
        found = _first(root / "sky", role, (".jpg", ".png", ".hdr"))
        if found:
            manifest["hdri"][role] = {"file": f"sky/{found}", "source": "your own"}
            say(f"  sky {role}: {found}")
    return manifest


#: What ``--from`` clears in ``--dir`` before it copies: these folders, the manifest, and what
#: an earlier version of the project downloaded there (the house no longer uses any of it).
CLEARED = FOLDERS + ("hdri", "manifest.json", "LICENSES.md")


def copy_from(source: Path, root: Path) -> None:
    """Make ``root``'s files a copy of ``source``'s, readable by the world's user."""
    root.mkdir(parents=True, exist_ok=True)
    for name in CLEARED:
        if (root / name).is_dir() and not (root / name).is_symlink():
            shutil.rmtree(root / name)
        elif (root / name).exists() or (root / name).is_symlink():
            (root / name).unlink()
    for name in FOLDERS:
        if not (source / name).is_dir():
            continue
        shutil.copytree(source / name, root / name, symlinks=False)
        for here, dirs, files in os.walk(root / name):
            os.chmod(here, 0o755)
            for file in files:
                os.chmod(os.path.join(here, file), 0o644)


def main(argv: Optional[Iterable[str]] = None) -> int:
    """The command line (the module docstring): copy ``--from``'s files in when asked, then write
    ``manifest.json`` for what is there, or remove it when nothing is. Returns 2 when ``--from`` is not
    a folder."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=str(ASSETS), help="the world's assets folder (default: %(default)s)")
    parser.add_argument("--from", dest="source", default="",
                        help="copy this folder's materials, models, humans and sky into --dir first")
    parser.add_argument("--roles", action="store_true", help="print the names the world understands")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.roles:
        print("materials/<role>/:", " ".join(MATERIALS))
        print("models/<role>/:   ", " ".join(MODELS))
        print("humans/<name>.glb:", " ".join(HUMANS))
        print("sky/<name>.jpg:   ", " ".join(SKIES))
        return 0
    root = Path(args.dir)
    if args.source:
        source = Path(args.source)
        if not source.is_dir():
            print(f"No folder {source}", file=sys.stderr)
            return 2
        if source.resolve() != root.resolve():
            copy_from(source, root)
    root.mkdir(parents=True, exist_ok=True)
    print("Your own files in", root)
    manifest = scan(root)
    n = {k: len(v) for k, v in manifest.items()}
    if not any(n.values()):
        (root / "manifest.json").unlink(missing_ok=True)
        print("None: the house is drawn as the project draws it.")
        return 0
    manifest["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.chmod(root / "manifest.json", 0o644)
    print(f"Registered in {root / 'manifest.json'}: materials {n['materials']}, models {n['models']}, "
          f"figures {n['humans']}, skies {n['hdri']}. The world loads them when it next starts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
