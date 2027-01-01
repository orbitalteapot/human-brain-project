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
"fair" and "blond", not numbers. The look goes with it into any body: a body whose file says
``"look": "robot"`` (``optimus_like``) is the robot's white shell, and its head shows the
being's face, hair and eyes (the owner's choice; with no look, a black face plate:
``docs/body.md``; ``ROBOT_SHELL``, ``ROBOT_FACE``), in both worlds' eyes. The look-alike of the
``lookalike`` scenario copies the being's.

**Everyone else** is drawn from the same palette (``Looks``): each person of the house in
a look of their own, the words their card's ``"look"`` chooses in ``world/household.json``
(no two of them alike, and none the being's), and anyone without one, a visitor, by their
name (``named``: a skin, a hair and eyes by a mixed hash of the name, never with the skin
and hair of the being or of one of the household). The realistic world draws them the same way
(``being.gd`` ``drawn``; ``tests/looks.json`` holds both worlds to it). Those looks are how
people are drawn, not something said of them: only the being's look, and its look-alike's,
is in what is seen of a body (``shown``).

    from world.being import Looks
    looks = Looks.load()             # world/being.json and world/household.json
    looks.person("Ingrid").words()   # {'skin': 'brown', 'hair': 'grey', 'eyes': 'brown'}
    looks.named("Lena")              # a visitor's, by her name
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union

BEING_FILE = Path(__file__).with_name("being.json")
PARTS = ("skin", "hair", "eyes")
RGB = Tuple[float, float, float]
#: A robot body's look, as the realistic world draws it (``humanoid.gd``): its shell white, its
#: hands black; a head with no one's look on it the shell over the crown and a black face plate.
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
        """The colours of skin, hair and eyes, by part."""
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


Palette = Dict[str, Dict[str, RGB]]


def load_palette(path: Union[str, Path, None] = None) -> Palette:
    """The colour the being file (default ``world/being.json``) gives each word, part by part
    (``"colors"``), in the file's order: the one palette everyone is drawn from. Without a
    file, only the default look's own three words."""
    path = Path(path) if path is not None else BEING_FILE
    if not path.exists():
        default = Look()
        return {part: {getattr(default, part): default.colors()[part]} for part in PARTS}
    palette = json.loads(path.read_text()).get("colors") or {}
    return {part: {str(word): _rgb(rgb, f"{path}: {part} {word!r}")
                   for word, rgb in (palette.get(part) or {}).items() if word != "about"}
            for part in PARTS}


def in_words(words: Mapping[str, object], palette: Palette, who: str, where: str = "'colors'",
             default: Optional["Look"] = None) -> "Look":
    """The look ``words`` (``{"skin", "hair", "eyes"}``) chooses, in the colours ``palette``
    gives them. A word it does not give is an error, said with ``who`` and ``where``; a part
    not chosen is ``default``'s (none: an error too)."""
    chosen, colors = {}, {}
    for part in PARTS:
        word = words.get(part, getattr(default, part, None))
        known = palette.get(part) or {}
        if word is None or str(word) not in known:
            raise ValueError(f"{who}'s {part} is {word!r}, which {where} does not give "
                             f"(it gives {', '.join(sorted(known)) or 'none'})")
        chosen[part] = str(word)
        colors[part] = known[str(word)]
    return Look(chosen["skin"], chosen["hair"], chosen["eyes"], colors["skin"], colors["hair"], colors["eyes"])


def load_look(path: Union[str, Path, None] = None) -> Look:
    """The being's look in ``path`` (default ``world/being.json``); fair, blond and blue if
    there is no file. A file that cannot be read, or a word it gives no colour, is an
    error, not a quiet default: the owner chose this look."""
    path = Path(path) if path is not None else BEING_FILE
    if not path.exists():
        return Look()
    chosen = json.loads(path.read_text()).get("look") or {}
    return in_words(chosen, load_palette(path), f"{path}: the being", default=Look())


def robot(agent) -> bool:
    """Whether a body is a robot's (its body file says ``"look": "robot"``): drawn in the
    robot's shell, with the being's face on its head (``shown``), else a face plate."""
    spec = getattr(agent, "spec", None)
    return spec is not None and getattr(spec, "look", "human") == "robot"


def name_hash(text: str) -> int:
    """Godot's hash of a string (``String.hash``: djb2 over its characters, 32 bits)."""
    value = 5381
    for character in str(text):
        value = (value * 33 + ord(character)) & 0xFFFFFFFF
    return value


def mixed_hash(text: str) -> int:
    """``name_hash`` with its bits mixed (MurmurHash3's finaliser), so that every part of a
    look drawn from it depends on the whole name: djb2's low bits are little more than the
    sum of the characters. ``being.gd`` ``mixed_hash`` is the same, in 32 bits."""
    value = name_hash(text)
    value ^= value >> 16
    value = (value * 0x85EBCA6B) & 0xFFFFFFFF
    value ^= value >> 13
    value = (value * 0xC2B2AE35) & 0xFFFFFFFF
    return value ^ (value >> 16)


class Looks:
    """How everyone is drawn, in both worlds alike: a being by its look (``shown``), each
    person of the house by their own (``person``: their card's ``"look"`` in the household
    file), anyone else by their name (``named``). All in the being file's palette."""

    def __init__(self, being: Optional[Look] = None, palette: Optional[Palette] = None,
                 people: Optional[Mapping[str, Look]] = None):
        self.being = being if being is not None else Look()
        self.palette = palette if palette is not None else load_palette()
        self.people: Dict[str, Look] = dict(people or {})
        # Nobody without a look of their own has the face (skin and hair) of the being or of
        # one of the house.
        self.taken = {_face(self.being)} | {_face(look) for look in self.people.values()}
        self._named: Dict[str, Look] = {}

    @classmethod
    def load(cls, being: Union[str, Path, Look, None] = None, household=None) -> "Looks":
        """The looks a world draws: the being file ``being`` (a path; default
        ``world/being.json``; a ``Look`` is the being's look, the palette the default
        file's) and the household ``household`` (the file's data, or its path; default
        ``world/household.json``)."""
        from .people import HOUSEHOLD_FILE, load_household         # world/people.py imports the world

        where = HOUSEHOLD_FILE
        if household is None or isinstance(household, (str, os.PathLike)):
            where = Path(household) if household is not None else HOUSEHOLD_FILE
            household = load_household(where)
        path = None if isinstance(being, Look) else being
        palette = load_palette(path)
        look = being if isinstance(being, Look) else load_look(path)
        return cls(look, palette, household_looks(household, palette, where, path or BEING_FILE))

    def person(self, name: str) -> Optional[Look]:
        """A person of the house's own look, or None for anyone without one."""
        return self.people.get(name)

    def named(self, name: str) -> Look:
        """The look of someone without one of their own, by their name: a skin, a hair and
        eyes from the palette, chosen by ``mixed_hash`` (the skin by its remainder by the
        number of skins, then the hair by what is left, then the eyes). A face is its skin
        and hair (the eyes are a few pixels), so where those two are the being's or one of
        the household's, the next hair is taken, until they are no one's."""
        look = self._named.get(name)
        if look is None:
            look = self._named[name] = self._pick(name)
        return look

    def _pick(self, name: str) -> Look:
        """A look for ``name`` from the palette (see ``named``): its hash read as mixed-radix
        digits for the skin, the hair and the eyes, the hair moved on while that face (skin
        and hair) is already someone's."""
        skins, hairs, eyes = (list(self.palette.get(part) or {}) for part in PARTS)
        if not (skins and hairs and eyes):
            raise ValueError("the being file's 'colors' gives no skin, hair or eyes to draw people in")
        tint = mixed_hash(name)
        skin, tint = tint % len(skins), tint // len(skins)
        hair, tint = tint % len(hairs), tint // len(hairs)
        eye = tint % len(eyes)
        for step in range(len(hairs)):
            if (skins[skin], hairs[(hair + step) % len(hairs)]) not in self.taken:
                hair = (hair + step) % len(hairs)
                break
        return in_words({"skin": skins[skin], "hair": hairs[hair], "eyes": eyes[eye]}, self.palette, name)

    def of(self, name: str) -> Look:
        """How ``name`` is drawn without a look shown: their own, else their name's."""
        return self.person(name) or self.named(name)

    def drawn(self, agent) -> Optional[Look]:
        """How a body's head is drawn: its look (``shown``), else its own (a person of the
        house), else its name's; a robot body with no look shown has none (its shell and face
        plate)."""
        if robot(agent):
            return shown(agent)
        return shown(agent) or self.of(getattr(agent, "name", "") or getattr(agent, "id", ""))


def _face(look: Look) -> Tuple[str, str]:
    return look.skin, look.hair


def household_looks(household: Mapping[str, object], palette: Palette,
                    where: Union[str, Path] = "the household file",
                    palette_file: Union[str, Path] = "the being file") -> Dict[str, Look]:
    """Each person of the house's own look, by name: their card's ``"look"`` in words, in
    ``palette``'s colours. A word it does not give is an error: the owner chose it."""
    out: Dict[str, Look] = {}
    for card in household.get("household", []) or []:
        words = card.get("look") if isinstance(card, Mapping) else None
        if words:
            out[str(card["name"])] = in_words(words, palette, f"{where}: {card['name']}",
                                              f"{palette_file}'s 'colors'")
    return out


_DEFAULT: Dict[str, object] = {}


def default_looks() -> Looks:
    """The looks of the default files (``world/being.json``, ``world/household.json``),
    read again when either changes."""
    from .people import HOUSEHOLD_FILE

    stamp = tuple(p.stat().st_mtime if p.exists() else None for p in (BEING_FILE, HOUSEHOLD_FILE))
    if _DEFAULT.get("stamp") != stamp:
        _DEFAULT.update(stamp=stamp, looks=Looks.load())
    return _DEFAULT["looks"]  # type: ignore[return-value]


def named(name: str) -> Look:
    """The face of someone without a look of their own, by their name (``Looks.named``, the
    default files')."""
    return default_looks().named(name)


def drawn(agent, looks: Optional[Looks] = None) -> Optional[Look]:
    """How a human body's head is drawn (``Looks.drawn``; ``looks``, a world's, default
    the default files'); None for a robot body (its shell and face plate)."""
    return (looks or default_looks()).drawn(agent)


def shown(agent) -> Optional[Look]:
    """The look a body shows: its look (a being's, or a look-alike's copy of it), in whatever
    body it lives (in a robot body, on the robot's head: the owner's choice). None for anyone
    else (the people of the house, visitors): their looks are how they are drawn (``Looks``),
    not shown."""
    return getattr(agent, "look", None)
