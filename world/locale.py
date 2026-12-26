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
from typing import Dict, List, Optional, Tuple, Union

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover — Python 3.9+ has it
    ZoneInfo = None  # type: ignore[assignment]

LOCALE_FILE = Path(__file__).with_name("locale.json")

#: Oslo's climate by month, January first: the mean daily lowest and highest temperature
#: (°C) and the precipitation (mm). About the Norwegian Meteorological Institute's
#: 1991-2020 normals for Oslo-Blindern, rounded (check them at seklima.met.no). The
#: seasons (world/seasons.py) are made from these; world/locale.json can give another
#: place's.
OSLO_MIN_C = (-4.7, -4.8, -2.3, 1.4, 6.0, 10.2, 12.9, 12.1, 8.2, 3.7, -0.1, -3.9)
OSLO_MAX_C = (0.1, 0.9, 4.8, 10.6, 16.0, 19.9, 22.3, 20.9, 16.0, 9.6, 4.4, 0.9)
OSLO_PRECIPITATION_MM = (63.0, 46.0, 46.0, 47.0, 66.0, 80.0, 87.0, 103.0, 86.0, 96.0, 89.0, 66.0)


@dataclass(frozen=True)
class Locale:
    """The country and place the house is in, where the sun is, its time zone and its
    climate.

    ``utc_offset_hours`` and ``summer_time`` say the zone's rule as Godot keeps it (it has
    no zone database): the standard offset from UTC, and ``"eu"`` for the European Union's
    summer time (the last Sunday of March to the last Sunday of October, changing at 01:00
    UTC) or ``""`` for none. Python takes the zone database's word (``timezone``) and
    falls back to the rule; tests/test_seasons.py checks the two agree."""

    country: str = "Norway"
    place: str = "Oslo"
    latitude: float = 59.91
    longitude: float = 10.75
    timezone: str = "Europe/Oslo"
    language: str = "English"
    utc_offset_hours: float = 1.0
    summer_time: str = "eu"
    min_c: Tuple[float, ...] = OSLO_MIN_C
    max_c: Tuple[float, ...] = OSLO_MAX_C
    precipitation_mm: Tuple[float, ...] = OSLO_PRECIPITATION_MM

    def zone(self) -> Optional[dt.tzinfo]:
        """The house's time zone from the zone database; None when this machine has none (or
        does not know the zone), and then the file's own rule (``utc_offset_hours``,
        ``summer_time``) is used."""
        if ZoneInfo is None:
            return None
        try:
            return ZoneInfo(self.timezone)
        except Exception:  # noqa: BLE001 — no tz database: the file's rule
            return None

    def now(self) -> dt.datetime:
        """The time there now (aware, in its zone), whatever zone this machine keeps."""
        return self.at(dt.datetime.now(dt.timezone.utc))

    def at(self, instant: dt.datetime) -> dt.datetime:
        """The house's time at ``instant`` (aware, or naive UTC): aware, in its zone (the
        file's rule when there is no zone database)."""
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=dt.timezone.utc)
        zone = self.zone()
        if zone is not None:
            return instant.astimezone(zone)
        offset = rule_offset_at(self, instant)
        return instant.astimezone(dt.timezone(dt.timedelta(hours=offset)))

    def wall_now(self) -> dt.datetime:
        """The house's wall clock now, naive: what the clock on its kitchen wall says."""
        return self.now().replace(tzinfo=None)

    def utc_offset(self, day: dt.date, hours: float) -> float:
        """The house's offset from UTC (hours) when its wall clock says ``hours`` on
        ``day``. In the hour summer time skips, the offset before it; in the hour it
        repeats, summer time's (the zone database's ``fold=0``)."""
        zone = self.zone()
        if zone is None:
            return rule_offset(self, day, hours)
        seconds = int(round(min(max(hours, 0.0), 24.0) * 3600.0))
        wall = dt.datetime.combine(day, dt.time()) + dt.timedelta(seconds=seconds)
        return wall.replace(tzinfo=zone).utcoffset().total_seconds() / 3600.0

    def today(self) -> dt.date:
        """The date in the house now."""
        return self.now().date()

    def where(self) -> str:
        """'Oslo, Norway': the place and the country, as said."""
        return ", ".join(part for part in (self.place, self.country) if part)


def load_locale(path: Union[str, Path, None] = None) -> Locale:
    """The locale in ``path`` (default ``world/locale.json``); Oslo, Norway if there is no
    file. A file that cannot be read is an error, not a quiet default."""
    path = Path(path) if path is not None else LOCALE_FILE
    try:
        seen = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return Locale()
    # Read again only when the file changed (the night's clock asks every tick).
    key = (str(path), seen.st_mtime_ns, seen.st_size, seen.st_ino)
    kept = _LOADED.get(str(path))
    if kept is not None and kept[0] == key:
        return kept[1]
    locale = _read_locale(path)
    _LOADED[str(path)] = (key, locale)
    return locale


#: The locales read, by path: (the file's stat when read, the locale).
_LOADED: Dict[str, Tuple[Tuple[str, int, int, int], "Locale"]] = {}


def _read_locale(path: Path) -> Locale:
    """The locale a file gives: its known fields (any others are ignored), the latitude and
    longitude as numbers, and the climate's twelve months of each. Raises ValueError for a
    file that is not JSON, a place off the earth, or a climate without twelve months."""
    data = json.loads(path.read_text())
    known = {f: data[f] for f in Locale.__dataclass_fields__ if f in data}
    for name, limit in (("latitude", 90.0), ("longitude", 180.0)):
        if name in known:
            known[name] = float(known[name])
            if not -limit <= known[name] <= limit:
                raise ValueError(f"{path}: {name} {known[name]} is not on the earth")
    if "utc_offset_hours" in known:
        known["utc_offset_hours"] = float(known["utc_offset_hours"])
    climate = data.get("climate", {})
    for name in ("min_c", "max_c", "precipitation_mm"):
        if name in climate:
            months = tuple(float(v) for v in climate[name])
            if len(months) != 12:
                raise ValueError(f"{path}: climate.{name} needs twelve months, not {len(months)}")
            known[name] = months
    return Locale(**known)


# ------------------------------------------------------------- the clock's rule
def _last_sunday(year: int, month: int) -> dt.date:
    """The last Sunday of ``month`` (March or October)."""
    last = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() + 1) % 7)


def rule_offset(locale: Locale, day: dt.date, hours: float) -> float:
    """The offset from UTC by the file's rule, for a wall-clock time there (as
    ``Locale.utc_offset``; scripts/seasons.gd keeps the house's clock with this)."""
    base = float(locale.utc_offset_hours)
    if locale.summer_time != "eu":
        return base
    # The change is at 01:00 UTC: at base + 1 on the wall in March (02:00 in Oslo, which
    # jumps to 03:00), at base + 2 in October (03:00, back to 02:00).
    spring, autumn = _last_sunday(day.year, 3), _last_sunday(day.year, 10)
    after_spring = day > spring or (day == spring and hours >= base + 2.0)
    before_autumn = day < autumn or (day == autumn and hours < base + 2.0)
    return base + 1.0 if after_spring and before_autumn else base


def rule_offset_at(locale: Locale, instant: dt.datetime) -> float:
    """The offset from UTC by the file's rule at an instant (aware, or naive UTC)."""
    utc = (instant.astimezone(dt.timezone.utc) if instant.tzinfo is not None else instant).replace(tzinfo=None)
    base = float(locale.utc_offset_hours)
    if locale.summer_time != "eu":
        return base
    spring = dt.datetime.combine(_last_sunday(utc.year, 3), dt.time(1))
    autumn = dt.datetime.combine(_last_sunday(utc.year, 10), dt.time(1))
    return base + 1.0 if spring <= utc < autumn else base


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
    # The letters are the published algorithm's (Meeus, "Astronomical Algorithms"); its l is
    # written L here, which cannot be misread as 1.
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    L = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * L) // 451
    month = (h + L - 7 * m + 114) // 31
    day = (h + L - 7 * m + 114) % 31 + 1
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


# ------------------------------------------------------------------ the flag days
#: Norway's official flag days (offisielle flaggdager) on fixed dates: (month, day,
#: English, Norwegian). The royal birthdays are those of today's royal family.
FLAG_DAYS = (
    (1, 1, "New Year's Day", "første nyttårsdag"),
    (1, 21, "Princess Ingrid Alexandra's birthday", "prinsesse Ingrid Alexandras fødselsdag"),
    (2, 6, "Sámi National Day", "samefolkets dag"),
    (2, 21, "King Harald V's birthday", "kong Harald Vs fødselsdag"),
    (5, 1, "Labour Day", "offentlig høytidsdag"),
    (5, 8, "Liberation Day", "frigjøringsdagen"),
    (5, 17, "Constitution Day", "grunnlovsdagen"),
    (6, 7, "Union Dissolution Day", "unionsoppløsningen"),
    (7, 4, "Queen Sonja's birthday", "dronning Sonjas fødselsdag"),
    (7, 20, "Crown Prince Haakon's birthday", "kronprins Haakons fødselsdag"),
    (7, 29, "Olsok", "olsokdagen"),
    (8, 19, "Crown Princess Mette-Marit's birthday", "kronprinsesse Mette-Marits fødselsdag"),
    (12, 25, "Christmas Day", "første juledag"),
)


def flag_days(year: int) -> Dict[dt.date, Tuple[str, str]]:
    """Every flag day of ``year``: ``{date: (English, Norwegian)}``. Besides the fixed
    dates, Easter Sunday and Whit Sunday, and the day of the Storting election: by custom
    the second Monday of September, every four years from 2021 (the King in Council sets
    it; a year that sets another day needs it here)."""
    e = easter(year)
    days = {dt.date(year, m, d): (english, norwegian) for m, d, english, norwegian in FLAG_DAYS}
    days[e] = ("Easter Sunday", "første påskedag")
    days[e + dt.timedelta(days=49)] = ("Whit Sunday", "første pinsedag")
    if year >= 2021 and (year - 2021) % 4 == 0:
        days[_nth_monday(year, 9, 2)] = ("Storting election day", "dagen for stortingsvalg")
    return days


def flag_day(day: dt.date) -> Optional[Tuple[str, str]]:
    """``(English, Norwegian)`` if ``day`` is a flag day in Norway, else None."""
    return flag_days(day.year).get(day)


def _nth_monday(year: int, month: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(0 - first.weekday()) % 7 + 7 * (n - 1))
