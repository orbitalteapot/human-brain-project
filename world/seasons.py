"""The year where the house is: the sun, the air outside, snow, the weather, the flag.

The house is in Norway (``world/locale.json``, Oslo by default). When a world has a date
(the real clock always; a simulated clock given one) the sun stands where it stands there
at that hour of that day, so winter afternoons are dark and summer nights stay light; the
air outside is as warm as it usually is there then; snow lies in the garden after cold
weeks; with weather on, what falls when it is cold is snow; and on Norway's flag days the
flag flies. A world without a date keeps the reference day (``reference_level``): the
light and warmth every test and scenario was written for.

Godot's ``scripts/seasons.gd`` is this file in GDScript, the same arithmetic in the same
order, and ``tests/test_seasons.py`` compares the two on many dates and hours.

    import datetime as dt
    from world import seasons
    from world.locale import load_locale
    here = load_locale()
    seasons.sun_angles(here, dt.date(2026, 12, 21), 15.0)   # (elevation, plan heading), radians
    seasons.sun_level(here, dt.date(2026, 12, 21), 15.0)    # 0 night .. 1 day
    seasons.outdoor_c(here, dt.date(2027, 1, 15), 14.0)      # the air in the garden, °C
    seasons.snow_cm(here, dt.date(2027, 2, 1))               # snow lying that morning, cm

**The sun** is NOAA's solar position (the fractional-year series for the declination and
the equation of time), from the wall clock, the house's offset from UTC then (summer time
included) and its longitude. The light it gives (``level_of``) rises from nothing with the
sun 10° below the horizon to full day 8° above it: civil twilight (down to 6° below) is
light enough to see by outdoors, so a midsummer night in Oslo, the sun 6.7° below at its
lowest, is dim, not dark; a December afternoon there is dark by half past four.

**The air outside** follows the place's monthly normals (``Locale.min_c``, ``max_c``),
each taken as the middle of its month's value and drawn straight between months, and
over the day a cosine from the day's lowest at 03:00 to its highest at 15:00.

**Snow** is a typical year's, from the normals alone (no chance in it): counted from the
first day of the month after the warmest one, a day whose mean is below
``SNOW_BELOW_C`` adds its share of the month's precipitation as snow, a day whose mean is
above freezing melts ``MELT_MM_PER_C`` mm of it a degree, and a millimetre of water is
``CM_PER_MM`` cm of settled snow. In Oslo it lies from early December to early April,
deepest (about 35 cm) in early March. With weather on, a shower that begins
below ``SNOW_BELOW_C`` is snow, and adds ``FRESH_CM_PER_HOUR`` while it falls. That fresh
snow lies on, day after day, on top of the typical year's: at each day's end a day above
freezing melts it as it melts the rest, and it settles (``SETTLE_PER_DAY``). It is counted
from the season's start, shower by shower, so it is the same for the same seed and date
whenever the world started.

**The weather** of a world with a date is drawn from the date and the seed with the
house variation's dice (``world/variation.py``), which Godot computes alike: three days in
ten have a two-hour shower starting between 08:00 and 18:00. A world without a date keeps
the reference world's own draw, as before.
"""

from __future__ import annotations

import datetime as dt
import math
from functools import lru_cache
from typing import List, Optional, Tuple

from .locale import Locale, flag_day

#: Below this mean temperature (°C) a day's precipitation is snow (wet snow falls up to
#: about 1 °C in the air near the ground).
SNOW_BELOW_C = 1.0
#: A degree-day melt factor for snow in open ground: mm of water a day per °C of the
#: day's mean above freezing (2.5-4 is typical).
MELT_MM_PER_C = 3.0
#: Snow that has lain a while is 300-500 kg/m³: a millimetre of water is 0.2 cm of it.
CM_PER_MM = 0.2
#: A snow shower's fresh snow, cm an hour while it falls.
FRESH_CM_PER_HOUR = 1.0
#: Fresh snow packs down as it lies: this share of its depth a day (new snow of about
#: 100 kg/m³ settles towards the 300 of old snow over a week or two).
SETTLE_PER_DAY = 0.1
#: The light of day (``level_of``): nothing with the sun this far below the horizon, full
#: day this far above (degrees).
TWILIGHT_DEG = -10.0
DAY_DEG = 8.0
#: The sun's centre at sunset, allowing for the refraction and its disc (degrees).
SUNSET_DEG = -0.833
#: The air in the garden as the world's warmth (0 cold .. 1 hot): the same scale as a
#: robot's thermal model (world/sensors.py's ``ThermalSpec``: 22 °C is 0.5, 40 °C a unit).
COMFORT_C = 22.0
C_PER_WARMTH = 40.0
#: Weather in a world with a date: the share of days with a shower, its hours.
SHOWER_CHANCE = 0.3
SHOWER_FROM, SHOWER_SPAN, SHOWER_HOURS = 8.0, 10.0, 2.0
#: The nominal year of a sun drawn without a date (``sun="solar"`` on a dateless clock:
#: day N of the world is day 172 + N of the year, long light days, as Godot did).
NOMINAL_YEAR = 2027


def smooth(edge0: float, edge1: float, x: float) -> float:
    """Smoothstep: 0 at or below ``edge0``, 1 at or above ``edge1``, an S-curve between."""
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def reference_level(hours: float) -> float:
    """The reference day's light, 0..1: up 05:30-07:00, down 19:30-21:00, every day."""
    return smooth(5.5, 7.0, hours) * (1.0 - smooth(19.5, 21.0, hours))


def nominal_date(day: int) -> dt.date:
    """The date a dateless world's sun is drawn on, if asked to be the real sun."""
    return dt.date(NOMINAL_YEAR, 1, 1) + dt.timedelta(days=171 + int(day))


def _days_in_year(year: int) -> int:
    return 366 if (year % 4 == 0 and year % 100 != 0) or year % 400 == 0 else 365


def _days_in_month(year: int, month: int) -> int:
    if month == 12:
        return 31
    return (dt.date(year, month + 1, 1) - dt.date(year, month, 1)).days


# ------------------------------------------------------------------------ the sun
def _solar_terms(day: dt.date, utc_hours: float) -> Tuple[float, float]:
    """(declination in radians, the equation of time in minutes) at that UTC hour."""
    n = day.timetuple().tm_yday
    g = 2.0 * math.pi / _days_in_year(day.year) * (n - 1 + (utc_hours - 12.0) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2.0 * g) - 0.040849 * math.sin(2.0 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2.0 * g)
            + 0.000907 * math.sin(2.0 * g) - 0.002697 * math.cos(3.0 * g) + 0.00148 * math.sin(3.0 * g))
    return decl, eqtime


def sun_angles(locale: Locale, day: dt.date, hours: float, offset: Optional[float] = None
               ) -> Tuple[float, float]:
    """(elevation, plan heading) of the sun, radians, when the house's wall clock says
    ``hours`` on ``day``. The heading is the world's: 0 east, anticlockwise, north π/2.
    ``offset``: the house's hours from UTC then (its zone's, by default)."""
    if offset is None:
        offset = locale.utc_offset(day, hours)
    utc_hours = hours - offset
    decl, eqtime = _solar_terms(day, utc_hours)
    lat = math.radians(locale.latitude)
    true_solar = utc_hours * 60.0 + eqtime + 4.0 * locale.longitude       # minutes
    hour_angle = math.radians(true_solar / 4.0 - 180.0)
    sin_e = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(hour_angle)
    elevation = math.asin(min(max(sin_e, -1.0), 1.0))
    from_north = math.atan2(math.sin(hour_angle),
                            math.cos(hour_angle) * math.sin(lat) - math.tan(decl) * math.cos(lat)) + math.pi
    return elevation, math.pi / 2.0 - from_north


def level_of(elevation: float) -> float:
    """The light of day, 0..1, with the sun at ``elevation`` (radians)."""
    return smooth(math.radians(TWILIGHT_DEG), math.radians(DAY_DEG), elevation)


def sun_level(locale: Locale, day: dt.date, hours: float, offset: Optional[float] = None) -> float:
    """The light of day there and then, 0 night .. 1 day (before rain dims it)."""
    return level_of(sun_angles(locale, day, hours, offset)[0])


def sunset(locale: Locale, day: dt.date) -> float:
    """When the sun sets on ``day``, in wall-clock hours there. Where it does not set (the
    midnight sun) 24; where it does not rise (the polar night) noon, by the sun."""
    offset = locale.utc_offset(day, 12.0)
    decl, eqtime = _solar_terms(day, 12.0 - offset)
    lat = math.radians(locale.latitude)
    cos_h = (math.sin(math.radians(SUNSET_DEG)) - math.sin(lat) * math.sin(decl)) / (math.cos(lat) * math.cos(decl))
    if cos_h <= -1.0:
        return 24.0
    half_day = math.degrees(math.acos(min(cos_h, 1.0)))
    true_solar = 720.0 + 4.0 * half_day                                     # minutes
    return (true_solar - eqtime - 4.0 * locale.longitude) / 60.0 + offset


# ------------------------------------------------------------------ the air outside
def _monthly(values, day: dt.date) -> float:
    """A month-by-month value (January first) on ``day``: each month's value at its
    middle, drawn straight between months (December to January across the new year)."""
    position = (day.month - 1) + (day.day - 0.5) / _days_in_month(day.year, day.month) - 0.5
    first = math.floor(position)
    part = position - first
    a = float(values[int(first) % 12])
    b = float(values[int(first + 1) % 12])
    return a * (1.0 - part) + b * part


def day_range_c(locale: Locale, day: dt.date) -> Tuple[float, float]:
    """The day's usual lowest and highest temperature there (°C)."""
    return _monthly(locale.min_c, day), _monthly(locale.max_c, day)


def day_mean_c(locale: Locale, day: dt.date) -> float:
    """The day's usual mean temperature there (°C): halfway between its lowest and highest."""
    low, high = day_range_c(locale, day)
    return (low + high) * 0.5


def outdoor_c(locale: Locale, day: dt.date, hours: float) -> float:
    """The air outside at that hour of that day (°C): the day's range, lowest at 03:00 and
    highest at 15:00."""
    low, high = day_range_c(locale, day)
    shape = 0.5 - 0.5 * math.cos(2.0 * math.pi * (hours - 3.0) / 24.0)
    return low + (high - low) * shape


def warmth_of(celsius: float) -> float:
    """The air's warmth on the world's scale (0 cold .. 1 hot; 0.5 is 22 °C)."""
    return 0.5 + (celsius - COMFORT_C) / C_PER_WARMTH


# ------------------------------------------------------------------------- snow
def _season_start(locale: Locale, day: dt.date) -> dt.date:
    """The first day of the month after the warmest month, on or before ``day``: snow
    is counted from there (none lies then, anywhere a house might be)."""
    means = [(float(lo) + float(hi)) * 0.5 for lo, hi in zip(locale.min_c, locale.max_c)]
    month = means.index(max(means)) + 2                    # the month after the warmest, 1..13
    year = day.year
    if month > 12:
        month -= 12
    start = dt.date(year, month, 1)
    return start if start <= day else dt.date(year - 1, month, 1)


@lru_cache(maxsize=16)
def _season(locale: Locale, start: dt.date) -> List[float]:
    """Water in the snow (mm) at the start of each day of a year from ``start``."""
    water, out = 0.0, []
    day = start
    for _ in range(367):
        out.append(water)
        mean = day_mean_c(locale, day)
        if mean < SNOW_BELOW_C:
            water += float(locale.precipitation_mm[day.month - 1]) / _days_in_month(day.year, day.month)
        if mean > 0.0:
            water = max(water - MELT_MM_PER_C * mean, 0.0)
        day += dt.timedelta(days=1)
    return out


def snow_cm(locale: Locale, day: dt.date) -> float:
    """Snow lying in the garden at the start of ``day`` in a typical year there (cm)."""
    start = _season_start(locale, day)
    return _season(locale, start)[(day - start).days] * CM_PER_MM


# ----------------------------------------------------------------------- weather
def _dice(seed: int, day: dt.date, key: str) -> float:
    from .variation import fmix, fnv

    return fmix(fnv(f"{int(seed)}|{day.isoformat()}|{key}")) / 4294967296.0


@lru_cache(maxsize=64)
def shower(seed: int, day: dt.date) -> Optional[float]:
    """When the day's shower begins (wall hours), or None for a dry day (the same for the
    same seed and day: kept, as it is asked for every tick)."""
    if _dice(seed, day, "rain") >= SHOWER_CHANCE:
        return None
    return SHOWER_FROM + SHOWER_SPAN * _dice(seed, day, "rain/start")


def precipitating(seed: int, day: dt.date, hours: float) -> bool:
    """Whether the day's shower is falling at ``hours`` (wall hours)."""
    start = shower(seed, day)
    return start is not None and start <= hours < start + SHOWER_HOURS


def snow_shower(locale: Locale, seed: int, day: dt.date) -> bool:
    """Whether the day's shower, if it has one, is snow (cold when it begins)."""
    start = shower(seed, day)
    return start is not None and outdoor_c(locale, day, start) < SNOW_BELOW_C


@lru_cache(maxsize=16)
def _fresh_season(locale: Locale, seed: int, start: dt.date) -> List[float]:
    """Fresh snow from the showers (cm) lying at the start of each day of a year from
    ``start``: a day's snow shower adds its snow, then at the day's end a day above freezing
    melts some (the typical year's degree-day melt, as settled snow) and the rest settles."""
    lying, out = 0.0, []
    day = start
    for _ in range(367):
        out.append(lying)
        if snow_shower(locale, seed, day):
            lying += FRESH_CM_PER_HOUR * SHOWER_HOURS
        mean = day_mean_c(locale, day)
        if mean > 0.0:
            lying = max(lying - MELT_MM_PER_C * mean * CM_PER_MM, 0.0)
        lying *= 1.0 - SETTLE_PER_DAY
        day += dt.timedelta(days=1)
    return out


def fresh_cm(locale: Locale, seed: int, day: dt.date, hours: float) -> float:
    """Fresh snow from the showers lying now (cm): what the season's earlier snow showers have
    left (melted on mild days, settled as it lay) and what today's has added so far."""
    start = _season_start(locale, day)
    lying = _fresh_season(locale, int(seed), start)[(day - start).days]
    begins = shower(seed, day)
    if begins is not None and hours >= begins and snow_shower(locale, seed, day):
        lying += FRESH_CM_PER_HOUR * min(hours - begins, SHOWER_HOURS)
    return lying


# ------------------------------------------------------------------------ the flag
def flag_hours(locale: Locale, day: dt.date) -> Optional[Tuple[float, float]]:
    """(up, down) wall hours the flag flies on ``day``, None on an ordinary day. Norway's
    rule: up at 08:00 from March to October, at 09:00 from November to February; down at
    sunset, and by 21:00 at the latest."""
    if flag_day(day) is None:
        return None
    up = 8.0 if 3 <= day.month <= 10 else 9.0
    return up, min(21.0, sunset(locale, day))


def flag_flying(locale: Locale, day: dt.date, hours: float) -> bool:
    """Whether the flag is up at ``hours`` (wall hours) on ``day``."""
    hours_up = flag_hours(locale, day)
    return hours_up is not None and hours_up[0] <= hours < hours_up[1]


#: The Midsummer Eve bonfire (sankthansbål) in the garden's fire pit: lit when the household
#: comes out into the garden (world/household_days.py: half past eight) until Marit goes home.
BONFIRE_HOURS = (20.5, 23.0)


def bonfire(day: dt.date, hours: float) -> bool:
    """The fire pit burns: Midsummer Eve (23 June), 20:30 to 23:00."""
    return day.month == 6 and day.day == 23 and BONFIRE_HOURS[0] <= hours < BONFIRE_HOURS[1]
