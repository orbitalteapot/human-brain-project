"""Where the house is: Norway, by the owner's choice (``world/locale.json``).

Both worlds and the household read this: the country and place the being lives in, where
the sun is (latitude and longitude), what time it is there (the time zone), and the
calendar of the year as it is kept there, its public holidays (``helligdager``) and the
days people keep without being free from work (Christmas Eve, Midsummer Eve, ...).

    from world.locale import load_locale, observances, season
    here = load_locale()                         # world/locale.json
    here.today()                                 # the date in Oslo now
    observances(dt.date(2027, 5, 17))            # [Observance('Constitution Day', 'syttende mai', ...)]
    season(dt.date(2027, 1, 10), here)           # 'winter'

The being speaks English (the owner's choice), so each day has its English name and the
Norwegian one people use for it. Nothing here makes anyone claim what the being is: it
says where it lives, not what it is (docs/people.md, the household's honesty rule).
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Union

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover — Python 3.9+ has it
    ZoneInfo = None  # type: ignore[assignment]

LOCALE_FILE = Path(__file__).with_name("locale.json")


@dataclass(frozen=True)
class Locale:
    """The country and place the house is in, where the sun is, and its time zone."""

    country: str = "Norway"
    place: str = "Oslo"
    latitude: float = 59.91
    longitude: float = 10.75
    timezone: str = "Europe/Oslo"
    language: str = "English"

    def zone(self) -> Optional[dt.tzinfo]:
        if ZoneInfo is None:
            return None
        try:
            return ZoneInfo(self.timezone)
        except Exception:  # noqa: BLE001 — no tz database: the machine's own time
            return None

    def now(self) -> dt.datetime:
        """The time there now (aware, in its zone; the machine's local time if the zone
        database is missing)."""
        zone = self.zone()
        return dt.datetime.now(zone) if zone is not None else dt.datetime.now()

    def today(self) -> dt.date:
        return self.now().date()

    def where(self) -> str:
        """'Oslo, Norway': the place and the country, as said."""
        return ", ".join(part for part in (self.place, self.country) if part)


def load_locale(path: Union[str, Path, None] = None) -> Locale:
    """The locale in ``path`` (default ``world/locale.json``); Oslo, Norway if there is no
    file. A file that cannot be read is an error, not a quiet default."""
    path = Path(path) if path is not None else LOCALE_FILE
    if not path.exists():
        return Locale()
    data = json.loads(path.read_text())
    known = {f: data[f] for f in Locale.__dataclass_fields__ if f in data}
    for name in ("latitude", "longitude"):
        if name in known:
            known[name] = float(known[name])
            if not -90.0 <= known[name] <= 180.0:
                raise ValueError(f"{path}: {name} {known[name]} is not on the earth")
    return Locale(**known)


# ------------------------------------------------------------------ the year in Norway
@dataclass(frozen=True)
class Observance:
    """A day as it is kept in Norway: ``english`` and ``norwegian`` names; ``public``: a
    public holiday (shops and work closed); otherwise a day people keep (Christmas Eve,
    Midsummer Eve)."""

    english: str
    norwegian: str
    public: bool

    def said(self) -> str:
        """'Constitution Day (syttende mai)'."""
        return f"{self.english} ({self.norwegian})"


def easter(year: int) -> dt.date:
    """Easter Sunday in the Gregorian calendar (the anonymous computus)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return dt.date(year, month, day)


def _sunday_on_or_before(day: dt.date) -> dt.date:
    return day - dt.timedelta(days=(day.weekday() + 1) % 7)


def _nth_sunday(year: int, month: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(6 - first.weekday()) % 7 + 7 * (n - 1))


@lru_cache(maxsize=64)
def year_of_days(year: int) -> Dict[dt.date, tuple]:
    """Every day of ``year`` kept in Norway: ``{date: (Observance, ...)}``."""
    e = easter(year)
    days: Dict[dt.date, List[Observance]] = {}

    def add(day: dt.date, english: str, norwegian: str, public: bool) -> None:
        days.setdefault(day, []).append(Observance(english, norwegian, public))

    # Public holidays (helligdager and the two official days of celebration).
    add(dt.date(year, 1, 1), "New Year's Day", "nyttårsdag", True)
    add(e - dt.timedelta(days=3), "Maundy Thursday", "skjærtorsdag", True)
    add(e - dt.timedelta(days=2), "Good Friday", "langfredag", True)
    add(e, "Easter Sunday", "første påskedag", True)
    add(e + dt.timedelta(days=1), "Easter Monday", "andre påskedag", True)
    add(dt.date(year, 5, 1), "Labour Day", "arbeidernes dag", True)
    add(dt.date(year, 5, 17), "Constitution Day", "syttende mai", True)
    add(e + dt.timedelta(days=39), "Ascension Day", "Kristi himmelfartsdag", True)
    add(e + dt.timedelta(days=49), "Whit Sunday", "første pinsedag", True)
    add(e + dt.timedelta(days=50), "Whit Monday", "andre pinsedag", True)
    add(dt.date(year, 12, 25), "Christmas Day", "første juledag", True)
    add(dt.date(year, 12, 26), "Boxing Day", "andre juledag", True)
    # Days people keep.
    add(dt.date(year, 2, 6), "Sámi National Day", "samefolkets dag", False)
    add(_nth_sunday(year, 2, 2), "Mother's Day", "morsdag", False)
    add(e - dt.timedelta(days=49), "Shrovetide Sunday", "fastelavnssøndag", False)
    add(e - dt.timedelta(days=7), "Palm Sunday", "palmesøndag", False)
    add(dt.date(year, 6, 23), "Midsummer Eve", "sankthansaften", False)
    add(_nth_sunday(year, 11, 2), "Father's Day", "farsdag", False)
    advent = _sunday_on_or_before(dt.date(year, 12, 24)) - dt.timedelta(days=21)
    for n in range(4):
        add(advent + dt.timedelta(days=7 * n), f"Advent Sunday {n + 1}", f"{n + 1}. søndag i advent", False)
    add(dt.date(year, 12, 13), "Saint Lucy's Day", "luciadagen", False)
    add(dt.date(year, 12, 23), "Little Christmas Eve", "lille julaften", False)
    add(dt.date(year, 12, 24), "Christmas Eve", "julaften", False)
    add(dt.date(year, 12, 31), "New Year's Eve", "nyttårsaften", False)
    return {day: tuple(kept) for day, kept in days.items()}


def observances(day: dt.date) -> List[Observance]:
    """What ``day`` is in Norway: [] for an ordinary day."""
    return list(year_of_days(day.year).get(day, ()))


def public_holiday(day: dt.date) -> bool:
    """Whether ``day`` is a public holiday there (Sundays are free too, but not holidays)."""
    return any(o.public for o in observances(day))


def season(day: dt.date, locale: Optional[Locale] = None) -> str:
    """The season by the month, as it is felt there: winter December to February, spring
    March to May, summer June to August, autumn September to November (the southern
    hemisphere the other way round)."""
    names = ("winter", "spring", "summer", "autumn")
    index = (day.month % 12) // 3
    if locale is not None and locale.latitude < 0:
        index = (index + 2) % 4
    return names[index]
