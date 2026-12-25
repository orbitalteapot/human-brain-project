"""Pictures of the designed house as a Norwegian house, in winter and summer, rendered by Godot.

    python scripts/house_pictures.py --xvfb                 # all shots into docs/ (house-*.png)
    python scripts/house_pictures.py --xvfb --keep DIR      # also keep every shot at full size in DIR
    python scripts/house_pictures.py --xvfb stove hall      # only these

A world with a date (``--date``: Oslo's sun, cold, snow and flag days, ``docs/world.md``) is
built in Godot and photographed from cameras placed in it (``scripts/house_pictures.gd``):
the house and garden in snow on a flag day and in summer, the garden through the
living-room window in a snow shower, the wood-burning stove lit on a winter evening, the
hall with its shoe shelf, the Midsummer Eve bonfire, the living room lit by its ceiling lamp
on a winter evening. Rendered with whatever assets are present: on a machine without
``fetch_assets.py``'s downloads that is the placeholder house (say so where they are shown).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from screenshots import PROJECT, godot_binary  # noqa: E402  (the Godot binary, as the other pictures find it)

#: The shots put in docs/, and what they are called there.
DOCS = {"winter-outside": "house-winter", "summer-outside": "house-summer", "snowing-window": "house-window-snow",
        "stove": "house-stove", "hall": "house-hall", "midsummer": "house-midsummer", "lamps": "house-lamps"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    parser.add_argument("--xvfb", action="store_true", help="render under Xvfb (no display)")
    parser.add_argument("--keep", type=Path, default=None, help="keep every shot, full size, here")
    parser.add_argument("--width", type=int, default=960, help="the docs' pictures' width")
    parser.add_argument("names", nargs="*", help="only these shots (house_pictures.gd's names)")
    args = parser.parse_args(argv)
    from PIL import Image

    godot = godot_binary()
    with tempfile.TemporaryDirectory() as folder:
        shots = Path(args.keep) if args.keep else Path(folder)
        shots.mkdir(parents=True, exist_ok=True)
        command = [godot, "--path", str(PROJECT), "--rendering-driver", "opengl3", "--script",
                   str(ROOT / "scripts" / "house_pictures.gd"), "--", str(shots)] + list(args.names)
        if args.xvfb:
            command = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24"] + command
        done = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        for line in done.stdout.splitlines():
            if line.startswith("saved "):
                print(line)
        args.out.mkdir(parents=True, exist_ok=True)
        for shot, name in DOCS.items():
            path = shots / f"{shot}.png"
            if not path.exists():
                if not args.names or shot in args.names:
                    print(f"no {shot}: see the output above", file=sys.stderr)
                continue
            image = Image.open(path).convert("RGB")
            height = round(image.height * args.width / image.width)
            image.resize((args.width, height), Image.LANCZOS).save(args.out / f"{name}.png", optimize=True)
            print(f"saved {args.out / (name + '.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
