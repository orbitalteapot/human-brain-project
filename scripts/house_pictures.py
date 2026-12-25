"""Pictures of the designed house as a Norwegian house, in winter and summer, rendered by Godot.

    python scripts/house_pictures.py --xvfb                 # all shots into docs/ (house-*.png)
    python scripts/house_pictures.py --xvfb --keep DIR      # also keep every shot at full size in DIR
    python scripts/house_pictures.py --xvfb stove hall      # only these
    python scripts/house_pictures.py --renderer opengl3     # the simpler OpenGL renderer instead

A world with a date (``--date``: Oslo's sun, cold, snow and flag days, ``docs/world.md``) is
built in Godot and photographed from cameras placed in it (``scripts/house_pictures.gd``):
the house and garden in snow on a flag day and in summer, the garden through the
living-room window in a snow shower, the wood-burning stove lit on a winter evening, the
hall with its shoe shelf, the Midsummer Eve bonfire, the living room lit by its ceiling lamp
on a winter evening. The house is drawn as the project draws it (files of the owner's own are
not used here), at the world's own ``--quality high``. ``--renderer``: ``vulkan``
is Godot's full renderer (Forward+: global illumination, ambient occlusion, soft shadows),
the one a world PC draws with on its GPU from a desktop; ``opengl3`` the simpler
compatibility renderer; ``auto``
(the default) takes Vulkan where a Vulkan driver works, a GPU's or Mesa's software one
(lavapipe, on a CPU under Xvfb). It says which renderer and device drew the pictures: say
so where they are shown.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from screenshots import choose_driver, godot_binary, godot_command, rendered_with  # noqa: E402

#: The shots put in docs/, and what they are called there.
DOCS = {"winter-outside": "house-winter", "summer-outside": "house-summer", "snowing-window": "house-window-snow",
        "stove": "house-stove", "hall": "house-hall", "midsummer": "house-midsummer", "lamps": "house-lamps"}


#: The docs' pictures stay lean (tests/test_readme_links.py holds the README's to this).
LEAN_BYTES = 400_000


def save_lean(image, path: Path) -> None:
    """A PNG of the picture; over ``LEAN_BYTES``, in 256 colours, dithered."""
    from PIL import Image

    image.save(path, optimize=True)
    if path.stat().st_size >= LEAN_BYTES:
        palette = image.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
        image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG).save(path, optimize=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    parser.add_argument("--xvfb", action="store_true", help="render under Xvfb (no display)")
    parser.add_argument("--keep", type=Path, default=None, help="keep every shot, full size, here")
    parser.add_argument("--width", type=int, default=960, help="the docs' pictures' width")
    parser.add_argument("--renderer", choices=["auto", "vulkan", "opengl3"], default="auto",
                        help="vulkan: Godot's full renderer (Forward+); opengl3: the simpler one; "
                             "auto: vulkan where it works")
    parser.add_argument("--quality", choices=["low", "medium", "high", "ultra"], default="high")
    parser.add_argument("names", nargs="*", help="only these shots (house_pictures.gd's names)")
    args = parser.parse_args(argv)
    from PIL import Image

    godot = godot_binary()
    driver = choose_driver(godot, args.renderer, args.xvfb)
    with tempfile.TemporaryDirectory() as folder:
        shots = (Path(args.keep) if args.keep else Path(folder)).resolve()
        shots.mkdir(parents=True, exist_ok=True)
        command = godot_command(godot, driver, args.xvfb) + [
            "--script", str(ROOT / "scripts" / "house_pictures.gd"), "--", str(shots),
            f"quality={args.quality}"] + list(args.names)
        done = subprocess.run(command, capture_output=True, text=True, timeout=7200)
        for line in done.stdout.splitlines():
            if line.startswith("saved "):
                print(line)
        print(f"rendered with: {rendered_with(done.stdout + done.stderr)}, quality {args.quality}")
        args.out.mkdir(parents=True, exist_ok=True)
        for shot, name in DOCS.items():
            path = shots / f"{shot}.png"
            if not path.exists():
                if not args.names or shot in args.names:
                    print(f"no {shot}: see the output above", file=sys.stderr)
                continue
            image = Image.open(path).convert("RGB")
            height = round(image.height * args.width / image.width)
            target = args.out / f"{name}.png"
            save_lean(image.resize((args.width, height), Image.LANCZOS), target)
            print(f"saved {target} ({target.stat().st_size // 1000} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
