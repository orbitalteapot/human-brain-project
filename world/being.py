"""How the being looks: fair skin, blond hair, blue eyes, by the owner's choice
(``world/being.json``).

The owner decided the character is from Norway, and the being looks it. Both worlds read
the one file — the reference world here, the realistic world in
``world/realistic/scripts/being.gd`` — so the being looks the same in either: drawn in its
own eyes and in the mirror (``world/eyes.py``, ``humanoid.gd``), described to whoever sees
it (``Seen.state["look"]``), and in the owner's view, the snapshots and the replays
(``"look"`` beside its ``"color"``).

    from world.being import load_look
    look = load_look()               # world/being.json
    look.words()                     # {'skin': 'fair', 'hair': 'blond', 'eyes': 'blue'}
    look.skin_color                  # (0.96, 0.82, 0.74)

The file names the look in words, and gives each word its colour, so the owner chooses
"fair" and "blond", not numbers. The look is the human body's: a body whose file says
``"look": "robot"`` (``optimus_like``) keeps its robot look, a white shell and a black face
plate (``docs/body.md``; ``ROBOT_SHELL``, ``ROBOT_FACE``), in both worlds' eyes. The people of the house keep their own looks; nothing here
changes them. The look-alike of the ``lookalike`` scenario copies the being's.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

BEING_FILE = Path(__file__).with_name("being.json")
PARTS = ("skin", "hair", "eyes")
RGB = Tuple[float, float, float]
#: A robot body's look, as the realistic world draws it (``humanoid.gd``): its shell white
#: over the crown and the back of the head, the face plate and the hands black.
ROBOT_SHELL: RGB = (0.9, 0.9, 0.88)
ROBOT_FACE: RGB = (0.07, 0.07, 0.08)


@dataclass(frozen=True)
class Look:
    """Skin, hair and eyes: the words the owner chose and the colours they mean."""

    skin: str = "fair"
    hair: str = "blond"
    eyes: str = "blue"
    skin_color: RGB = (0.96, 0.82, 0.74)
    hair_color: RGB = (0.88, 0.74, 0.46)
    eye_color: RGB = (0.27, 0.5, 0.8)

    def words(self) -> Dict[str, str]:
        """What someone who sees it can say of it (``Seen.state["look"]``)."""
        return {"skin": self.skin, "hair": self.hair, "eyes": self.eyes}

    def colors(self) -> Dict[str, RGB]:
        return {"skin": self.skin_color, "hair": self.hair_color, "eyes": self.eye_color}

    def to_dict(self) -> Dict[str, object]:
        """The words and their colours, as the snapshots and the owner's view carry it (the
        colours as the file gives them, so both worlds write the same numbers)."""
        return {**self.words(), "colors": {part: [float(c) for c in rgb] for part, rgb in self.colors().items()}}


def _rgb(value, what: str) -> RGB:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{what}: a colour is [red, green, blue], each 0 to 1, not {value!r}")
    rgb = tuple(float(c) for c in value)
    if not all(0.0 <= c <= 1.0 for c in rgb):
        raise ValueError(f"{what}: each of red, green and blue is 0 to 1, not {value!r}")
    return rgb  # type: ignore[return-value]


def load_look(path: Union[str, Path, None] = None) -> Look:
    """The being's look in ``path`` (default ``world/being.json``); fair, blond and blue if
    there is no file. A file that cannot be read, or a word it gives no colour, is an
    error, not a quiet default: the owner chose this look."""
    path = Path(path) if path is not None else BEING_FILE
    if not path.exists():
        return Look()
    data = json.loads(path.read_text())
    chosen = data.get("look") or {}
    palette = data.get("colors") or {}
    words, colors = {}, {}
    for part in PARTS:
        word = str(chosen.get(part, getattr(Look, part)))
        known = palette.get(part) or {}
        if word not in known:
            raise ValueError(f"{path}: the being's {part} is {word!r}, which 'colors' does not give "
                             f"(it gives {', '.join(sorted(k for k in known if k != 'about')) or 'none'})")
        words[part] = word
        colors[part] = _rgb(known[word], f"{path}: {part} {word!r}")
    return Look(words["skin"], words["hair"], words["eyes"], colors["skin"], colors["hair"], colors["eyes"])


def robot(agent) -> bool:
    """Whether a body is a robot's (its body file says ``"look": "robot"``): drawn in the
    robot's shell and face plate, whatever the being's own look is."""
    spec = getattr(agent, "spec", None)
    return spec is not None and getattr(spec, "look", "human") == "robot"


#: Anyone else's skin and hair (the people of the house, visitors), one of four each by
#: their name, and their eyes: as the realistic world gives them (``humanoid.gd``
#: ``_colors``, from Godot's hash of the name), so a face looks the same in either world.
NAMED_SKINS: Tuple[RGB, ...] = ((0.87, 0.7, 0.58), (0.72, 0.53, 0.4), (0.55, 0.38, 0.27), (0.93, 0.78, 0.67))
NAMED_HAIRS: Tuple[RGB, ...] = ((0.22, 0.15, 0.1), (0.55, 0.4, 0.22), (0.12, 0.1, 0.09), (0.62, 0.6, 0.58))
NAMED_IRIS: RGB = (0.18, 0.13, 0.1)


def name_hash(text: str) -> int:
    """Godot's hash of a string (``String.hash``: djb2 over its characters, 32 bits)."""
    value = 5381
    for character in str(text):
        value = (value * 33 + ord(character)) & 0xFFFFFFFF
    return value


def named(name: str) -> Look:
    """The face of someone without a look of their own, by their name (``NAMED_SKINS``):
    no words, only how they are drawn."""
    tint = name_hash(name)
    return Look("", "", "", NAMED_SKINS[tint % 4], NAMED_HAIRS[(tint // 4) % 4], NAMED_IRIS)


def drawn(agent) -> Optional[Look]:
    """How a human body's head is drawn: its look (``shown``), else its name's (``named``);
    None for a robot body (its shell and face plate)."""
    if robot(agent):
        return None
    return shown(agent) or named(getattr(agent, "name", "") or getattr(agent, "id", ""))


def shown(agent) -> Optional[Look]:
    """The look a body shows: its look (a being's, or a look-alike's copy of it), unless it
    lives in a robot body, which keeps its robot look. None for anyone without one (the
    people of the house, visitors)."""
    look = getattr(agent, "look", None)
    if look is None or robot(agent):
        return None
    return look
