"""Compose the README's banner, docs/img/hero.png, from the house's own renders.

    python docs/img/make_hero.py WINTER_OUTSIDE.png EYE_MIRROR.png HOUSEHOLD.png

The three pictures are Godot's, full size: the red house in the snow on 21 January
(``scripts/house_pictures.py --keep DIR``: ``DIR/winter-outside.png``), the being's own
eyes before the hall mirror and the household on a winter evening
(``scripts/screenshots.py``: ``life-eye-mirror.png``, ``life-household.png``): the house as
the project draws it, rendered by Godot's full renderer (Forward+) on a CPU, which the
banner says in its small print. Inter is the typeface where it is installed
(``/usr/share/fonts/opentype/inter``); otherwise DejaVu Sans.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
W, H = 1600, 560
NAVY = (14, 23, 38)


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """The system's Inter face ``name`` at ``size`` px; DejaVu Sans (bold for a bold name)
    where Inter is not installed, and Pillow's own small font where neither is."""
    for path in (f"/usr/share/fonts/opentype/inter/{name}.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
                 if "Bold" in name else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def rounded(image: Image.Image, radius: int, border: int = 3) -> Image.Image:
    """The picture with rounded corners and a thin light frame, on a transparent ground."""
    w, h = image.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.paste(image.convert("RGB"), (0, 0), mask)
    ImageDraw.Draw(out).rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, outline=(255, 255, 255, 230), width=border)
    return out


def shadow(canvas: Image.Image, box, radius: int) -> None:
    """A soft drop shadow under ``box`` (x0, y0, x1, y1) on ``canvas``, offset down and right,
    for a small picture to sit on."""
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    x0, y0, x1, y1 = box
    ImageDraw.Draw(layer).rounded_rectangle((x0 + 4, y0 + 8, x1 + 4, y1 + 8), radius=radius, fill=(0, 0, 0, 120))
    canvas.alpha_composite(layer.filter(ImageFilter.GaussianBlur(10)))


def main(winter: Path, eye: Path, household: Path, out: Path = HERE / "hero.png") -> None:
    """Compose the banner: the house in the snow on the right fading into navy on the left,
    the title and its line, the being's own eyes and the household as two small framed
    pictures, the renderer's note; saved as a 256-colour PNG to stay small."""
    canvas = Image.new("RGBA", (W, H), NAVY + (255,))
    # the house in the snow, on the right
    house = Image.open(winter).convert("RGB")
    house = house.resize((1200, round(house.height * 1200 / house.width)), Image.LANCZOS)
    canvas.paste(house.crop((0, 70, 1200, 70 + H)), (W - 1200, 0))
    # a navy ground on the left, fading into the picture
    fade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(fade)
    for x in range(W):
        a = 255 if x < 470 else max(0, round(255 * (1 - (x - 470) / 330) ** 1.6)) if x < 800 else 0
        draw.line([(x, 0), (x, H)], fill=NAVY + (a,))
    canvas.alpha_composite(fade)
    draw = ImageDraw.Draw(canvas)
    # the words
    draw.text((56, 44), "Human Brain", font=font("InterDisplay-Bold", 84), fill=(255, 255, 255))
    draw.text((56, 132), "Project", font=font("InterDisplay-Bold", 84), fill=(255, 255, 255))
    sub = font("Inter-Medium", 27)
    for k, line in enumerate(["A developmental brain that grows up", "in a house in Oslo, with a self that",
                              "is measured, not narrated."]):
        draw.text((58, 246 + k * 37), line, font=sub, fill=(214, 225, 240))
    # two small pictures: its own eyes before the mirror, and the household on a winter evening
    seen = Image.open(eye).convert("RGB").resize((150, 150), Image.LANCZOS)
    home = Image.open(household).convert("RGB")
    home = home.crop((150, 60, 150 + 1000, 60 + 562)).resize((267, 150), Image.LANCZOS)
    for picture, (x, y), words in ((seen, (58, 364), "its own eyes"), (home, (224, 364), "at home, a winter evening")):
        shadow(canvas, (x, y, x + picture.width, y + picture.height), 14)
        canvas.alpha_composite(rounded(picture, 14), (x, y))
        draw.text((x + 2, y + picture.height + 8), words, font=font("Inter-Medium", 20), fill=(170, 186, 208))
    small = font("Inter-Medium", 20)
    note = "Rendered by Godot's full renderer, on a CPU here"
    width = draw.textlength(note, font=small)
    draw.rounded_rectangle((W - width - 44, H - 46, W - 12, H - 12), radius=9, fill=(14, 23, 38, 210))
    draw.text((W - width - 28, H - 41), note, font=small, fill=(214, 225, 240))
    image = canvas.convert("RGB")
    palette = image.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
    image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG).save(out, optimize=True)
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:4]))
