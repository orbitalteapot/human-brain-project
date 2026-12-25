"""The household's days in Norway: what they say and do on the days the year keeps.

The house is in Norway (``world/locale.json``, the owner's choice), and the people who
live there live ordinary Norwegian lives. From the world's date (``World.date``) and the
household file's ``home``, ``days`` and ``seasons`` sections (``world/household.json``):

* **where they live**: asked "where do I live?", "where are we from?", "what country is
  this?", they say the place (``Locale.where()``: "You live here with us in Oslo, Norway.");
* **the day**: their first greeting of the day carries it ("Good morning, Ada! God jul!");
  asked what day it is, or why there are flags, they say what the day is and why; on an
  ordinary day they say the weekday and the date;
* **their day**: a few days change what they do (Christmas Eve dinner together,
  breakfast together and the parade on the seventeenth of May, the garden on Midsummer
  Eve, up at midnight on New Year's Eve), and on a public holiday with no day of its own
  a person with a ``holiday`` schedule on their card keeps it (no work, no school);
* **the season**: their small talk has the season's lines (the dark winter afternoons,
  the light summer nights); this is the season by the date alone (``locale.season``), not
  the weather now, which is the world's own;
* **a model's context**: a person played by a model is told the date, what the day is and
  where they live (``context``).

**No date, nothing changes**: a world whose clock keeps no calendar (``World.date`` is
None) has no greetings of the day, no changed days and no season talk, and answers what
day it is as it always did. Where they live does not need a date.

Both worlds do this the same way: the realistic world's ``household_days.gd`` reads the
same file, and ``tests/people_days.json`` holds the vectors both are checked against.
Nothing here says what anyone is: the honesty rule (``world/nature.py``) is untouched.
"""

from __future__ import annotations

import datetime as dt
import re
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from .locale import Locale, Observance, load_locale, observances, public_holiday, season

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")


@lru_cache(maxsize=256)
def _pattern(text: str) -> "re.Pattern[str]":
    return re.compile(text)


def _matches(patterns: Sequence[str], text: str) -> bool:
    return any(_pattern(str(p)).search(text) for p in patterns)


def locale_of(world) -> Locale:
    """The world's locale (``World.locale``), or the default file's."""
    here = getattr(world, "locale", None)
    return here if isinstance(here, Locale) else load_locale()


def date_of(world, day: Optional[int] = None) -> Optional[dt.date]:
    """The calendar date of world day ``day`` (today if None); None when the world's
    clock keeps no calendar."""
    today = getattr(world, "date", None)
    if today is None:
        return None
    if day is None or day == world.day:
        return today
    return today + dt.timedelta(days=int(day) - int(world.day))


def kept(data: Dict[str, object], date: Optional[dt.date]) -> List[Tuple[Observance, Dict[str, object]]]:
    """The days ``date`` is in Norway that the household file says something about, in
    the calendar's order."""
    if date is None:
        return []
    days = dict(dict(data.get("days") or {}).get("kept") or {})
    return [(o, days[o.english]) for o in observances(date) if isinstance(days.get(o.english), dict)]


def greeting(data: Dict[str, object], date: Optional[dt.date]) -> str:
    """What their first greeting of the day adds ("God jul!"), or ""."""
    for _, spec in kept(data, date):
        if spec.get("greeting"):
            return str(spec["greeting"])
    return ""


def day_words(data: Dict[str, object], date: dt.date) -> str:
    """What the day is, and why: the household file's words for a day the year keeps,
    else the weekday and the date ("It's Wednesday, 3 March.")."""
    for _, spec in kept(data, date):
        if spec.get("today"):
            return str(spec["today"])
    found = observances(date)
    if found:
        return f"It's {found[0].english}, {found[0].norwegian}."
    ordinary = str(dict(data.get("days") or {}).get("ordinary") or "It's {weekday}, {day} {month}.")
    return ordinary.format(weekday=WEEKDAYS[date.weekday()], day=date.day, month=MONTHS[date.month - 1])


def home_answer(data: Dict[str, object], here: Locale, text: str) -> Optional[str]:
    """Their answer to a question about where it lives, or None if it asks none."""
    for pattern, line in dict(data.get("home") or {}).get("asks") or []:
        if _pattern(str(pattern)).search(text):
            return str(line).format(where=here.where(), place=here.place, country=here.country)
    return None


def day_answer(data: Dict[str, object], date: Optional[dt.date], text: str) -> Optional[str]:
    """Their answer to what day it is (or why the flags), or None: no date, or no such
    question."""
    if date is None:
        return None
    if _matches(dict(data.get("days") or {}).get("asks") or [], text):
        return day_words(data, date)
    return None


def season_answer(data: Dict[str, object], date: Optional[dt.date], here: Locale, text: str) -> Optional[str]:
    """Their answer to what season it is, or None."""
    if date is None:
        return None
    seasons = dict(data.get("seasons") or {})
    if _matches(seasons.get("asks") or [], text):
        return str(seasons.get("answer") or "It's {season} now.").format(season=season(date, here))
    return None


def answer(world, text: str) -> Optional[str]:
    """Where it lives, what day it is, what season: their answer, or None (the reference
    world's templates ask this first, ``world/minds.py``)."""
    data = getattr(world, "household", None) or {}
    here = locale_of(world)
    date = date_of(world)
    return (home_answer(data, here, text) or day_answer(data, date, text)
            or season_answer(data, date, here, text))


def talk(data: Dict[str, object], date: Optional[dt.date], here: Optional[Locale] = None) -> List[str]:
    """Lines for their small talk today: the day's, then the season's ([] without a date)."""
    if date is None:
        return []
    lines: List[str] = []
    for _, spec in kept(data, date):
        lines += [str(line) for line in spec.get("talk") or []]
    lines += [str(line) for line in dict(data.get("seasons") or {}).get(season(date, here)) or []]
    return lines


def schedule_on(data: Dict[str, object], name: str, usual: Sequence[Tuple[float, str]],
                date: Optional[dt.date]) -> List[Tuple[float, str]]:
    """A person's day on ``date``: the schedule a kept day gives them, else on a public
    holiday or a weekend (Saturday, Sunday: no work, no school) their card's ``holiday``
    schedule, else ``usual`` (and ``usual`` without a date)."""
    if date is None:
        return list(usual)
    for _, spec in kept(data, date):
        mine = dict(spec.get("schedule") or {}).get(name)
        if mine is not None:
            return [(float(h), str(p)) for h, p in mine]
    if public_holiday(date) or date.weekday() >= 5:
        for card in data.get("household") or []:
            if card.get("name") == name and card.get("holiday"):
                return [(float(h), str(p)) for h, p in card["holiday"]]
    return list(usual)


def role(card: Dict[str, object], here: Locale) -> str:
    """A role card as a model reads it: ``{where}`` (and ``{place}``, ``{country}``) said."""
    text = str(card.get("role") or "")
    for key, value in (("{where}", here.where()), ("{place}", here.place), ("{country}", here.country)):
        text = text.replace(key, value)
    return text


def today(world) -> Dict[str, object]:
    """For a model's context (a hosted person's perception, a person's own model): the
    date, what the day is, the season and where they live. ``words`` says it in a
    sentence or two."""
    here = locale_of(world)
    date = date_of(world)
    where = here.where()
    out: Dict[str, object] = {"where": where, "date": None}
    if date is None:
        out["words"] = f"You live in {where}."
        return out
    found = observances(date)
    out.update(date=date.isoformat(), weekday=WEEKDAYS[date.weekday()], season=season(date, here),
               observances=[{"english": o.english, "norwegian": o.norwegian, "public": o.public} for o in found])
    out["words"] = context(date, here)
    return out


def context(date: Optional[dt.date], here: Locale) -> str:
    """'Today is Thursday, 24 December 2026: Christmas Eve (julaften). You live in Oslo,
    Norway, where it is winter.'"""
    if date is None:
        return f"You live in {here.where()}."
    said = f"Today is {WEEKDAYS[date.weekday()]}, {date.day} {MONTHS[date.month - 1]} {date.year}"
    found = observances(date)
    if found:
        said += ": " + " and ".join(o.said() for o in found)
    return f"{said}. You live in {here.where()}, where it is {season(date, here)}."
