"""The year where the house is (world/seasons.py, scripts/seasons.gd): Oslo's sun, its time
zone across the changes of summer time, its cold, its snow, its flag days; and the night
window kept by the house's clock."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import subprocess
import time
from pathlib import Path

import pytest

from world import seasons
from world.api import Action
from world.locale import FLAG_DAYS, Locale, flag_day, flag_days, load_locale, rule_offset, rule_offset_at
from world.world import World

OSLO = load_locale()
ZONE = OSLO.zone()
SPRING, AUTUMN = dt.date(2027, 3, 28), dt.date(2027, 10, 31)     # the changes of summer time in 2027


# ------------------------------------------------------------------- the clock --
@pytest.mark.skipif(ZONE is None, reason="no zone database here")
def test_the_zone_rule_godot_keeps_is_the_zone_databases():
    """locale.json's rule (what Godot keeps the clock by) says what the zone database says,
    at every half hour of three years' wall clock and every hour of their instants."""
    day = dt.date(2026, 1, 1)
    while day < dt.date(2029, 1, 1):
        for half in range(48):
            assert rule_offset(OSLO, day, half / 2.0) == OSLO.utc_offset(day, half / 2.0), (day, half / 2.0)
        day += dt.timedelta(days=1)
    instant = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    while instant.year < 2029:
        assert rule_offset_at(OSLO, instant) == instant.astimezone(ZONE).utcoffset().total_seconds() / 3600.0
        instant += dt.timedelta(hours=1)


def test_the_house_keeps_oslo_time_across_the_changes_of_summer_time():
    utc = dt.timezone.utc
    def wall(*t):
        return OSLO.at(dt.datetime(*t, tzinfo=utc)).replace(tzinfo=None)
    # Late March: 02:00 does not happen, the clock jumps to 03:00.
    assert wall(2027, 3, 28, 0, 59, 59) == dt.datetime(2027, 3, 28, 1, 59, 59)
    assert wall(2027, 3, 28, 1, 0, 0) == dt.datetime(2027, 3, 28, 3, 0, 0)
    # Late October: 02:00-03:00 happens twice.
    assert wall(2027, 10, 31, 0, 30) == dt.datetime(2027, 10, 31, 2, 30)
    assert wall(2027, 10, 31, 1, 30) == dt.datetime(2027, 10, 31, 2, 30)
    assert wall(2027, 10, 31, 2, 0) == dt.datetime(2027, 10, 31, 3, 0)
    assert OSLO.utc_offset(SPRING, 2.5) == 1.0 and OSLO.utc_offset(SPRING, 3.0) == 2.0
    assert OSLO.utc_offset(AUTUMN, 2.5) == 2.0 and OSLO.utc_offset(AUTUMN, 3.0) == 1.0
    # Without a zone database, the file's rule keeps the same time.
    no_db = Locale(timezone="Nowhere/Atlantis")
    assert no_db.zone() is None
    assert no_db.at(dt.datetime(2027, 3, 28, 1, 0, tzinfo=utc)).replace(tzinfo=None) == dt.datetime(2027, 3, 28, 3, 0)


def test_a_real_clock_keeps_the_houses_time_whatever_zone_the_machine_keeps(monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("this platform cannot change its zone for a test")
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        assert time.localtime().tm_gmtoff != OSLO.now().utcoffset().total_seconds()   # the machine is elsewhere
        world = World(seed=0, clock="real", people=False)
        oslo = OSLO.wall_now()
        hours = oslo.hour + oslo.minute / 60.0 + oslo.second / 3600.0
        assert min(abs(world.clock - hours), 24.0 - abs(world.clock - hours)) < 0.01
        assert world.date == oslo.date() and world.solar()
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


# ------------------------------------------------------- the night, by the house --
def _night_over(start: dt.datetime):
    """A night run on a clock that each phase moves on by its own budget: how many real
    minutes the phases were given in all."""
    from brain.agency.night import DEFAULT_PHASES, Window, run_night

    now = [start]
    given = []

    def phase(minutes):
        given.append(minutes)
        now[0] = (now[0].astimezone(dt.timezone.utc) + dt.timedelta(minutes=minutes)).astimezone(start.tzinfo)
        return {"summary": "ok"}

    report = run_night({name: phase for name, _ in DEFAULT_PHASES}, Window(), clock=lambda: now[0],
                       log=lambda *_: None)
    return sum(given), report, now[0]


@pytest.mark.skipif(ZONE is None, reason="no zone database here")
def test_the_night_window_is_the_houses_and_its_length_is_real_across_summer_time():
    from brain.agency.night import Window, house_clock, minutes_between

    assert house_clock().utcoffset() == dt.datetime.now(ZONE).utcoffset()
    window = Window()
    ordinary, _, _ = _night_over(dt.datetime(2027, 3, 21, 1, 0, tzinfo=ZONE))
    assert ordinary == pytest.approx(4 * 60 - 15, abs=0.01)                  # four hours, less the margin
    # The night the clocks go forward has three hours between 01:00 and 05:00 ...
    start = dt.datetime(2027, 3, 28, 1, 0, tzinfo=ZONE)
    assert minutes_between(start, window.closes(start)) == pytest.approx(180)
    spring, report, ended = _night_over(start)
    assert spring == pytest.approx(3 * 60 - 15, abs=0.01)
    assert ended.replace(tzinfo=None) == dt.datetime(2027, 3, 28, 4, 45) and report.ended == "04:45"
    # ... and the night they go back has five.
    start = dt.datetime(2027, 10, 31, 1, 0, tzinfo=ZONE)
    assert minutes_between(start, window.closes(start)) == pytest.approx(300)
    autumn, report, ended = _night_over(start)
    assert autumn == pytest.approx(5 * 60 - 15, abs=0.01)
    assert ended.replace(tzinfo=None) == dt.datetime(2027, 10, 31, 4, 45) and report.ended == "04:45"
    # In the hour that repeats, it is still inside the window; 05:00 closes it.
    assert window.contains(dt.datetime(2027, 10, 31, 2, 30, tzinfo=ZONE))
    assert not window.contains(dt.datetime(2027, 10, 31, 5, 0, tzinfo=ZONE))


@pytest.mark.skipif(ZONE is None, reason="no zone database here")
def test_the_embodied_night_goes_to_bed_by_the_houses_clock_across_summer_time():
    from brain.agency.night import Window
    from brain.embodiment.night import Night, compressed

    for day in (SPRING, AUTUMN):
        now = [dt.datetime.combine(day, dt.time(0, 59), tzinfo=ZONE)]
        night = Night(Window(), lambda: {}, clock=lambda now=now: now[0], log=lambda line: None)
        assert not night.due()
        now[0] = dt.datetime.combine(day, dt.time(1, 0), tzinfo=ZONE)
        assert night.due()
    # A night compressed into a minute keeps the real length of that night.
    _, clock = compressed({}, Window(), dt.datetime(2027, 3, 28, 1, 0, tzinfo=ZONE), 1.0)
    assert clock().utcoffset() == dt.timedelta(hours=1)


# ------------------------------------------------------------------------ the sun --
def test_oslos_sun_short_winter_days_and_light_summer_nights():
    winter, summer = dt.date(2026, 12, 21), dt.date(2027, 6, 21)
    assert seasons.sunset(OSLO, winter) == pytest.approx(15.2, abs=0.05)         # 15:12
    assert seasons.sunset(OSLO, summer) == pytest.approx(22.73, abs=0.05)        # 22:44 (summer time)
    noon = max(math.degrees(seasons.sun_angles(OSLO, winter, h / 4.0)[0]) for h in range(96))
    assert noon == pytest.approx(90 - 59.91 - 23.44, abs=0.1)                    # 6.6° at its highest
    def level(day, h):
        return seasons.sun_level(OSLO, day, h)
    assert level(winter, 16.5) < 0.05 and level(winter, 17.0) == 0.0               # dark by half past four
    assert level(winter, 12.0) > 0.9
    assert 0.05 < level(summer, 1.25) < 0.3                                        # dim at midnight's lowest
    assert level(summer, 22.0) > 0.7 and level(summer, 4.0) > 0.4
    # Where it rises and sets: south-east in winter, north-west in summer.
    def heading(day, h):
        return math.atan2(math.sin(seasons.sun_angles(OSLO, day, h)[1]),
                          math.cos(seasons.sun_angles(OSLO, day, h)[1]))
    assert -math.pi / 2 < heading(winter, 9.5) < 0                                 # SE
    assert math.pi / 2 < heading(summer, 22.5) < math.pi                           # NW


def test_a_world_without_a_date_keeps_the_reference_day_exactly():
    world = World(seed=0, people=False)
    assert world.date is None and not world.solar()
    for minutes in range(0, 24 * 60, 7):
        world.set_time(minutes / 60.0)
        h = world.clock
        assert world.sun() == seasons.smooth(5.5, 7.0, h) * (1.0 - seasons.smooth(19.5, 21.0, h))
    assert world.season_state() == {} and world.snow_cm() == 0.0 and world.outdoor_c() is None
    assert set(world.snapshot()) == {"tick", "clock", "day", "sun", "raining", "agents", "things", "doors",
                                     "mirrors", "fire", "lights", "opened", "speech", "activities",
                                     "pastimes"}   # no season


def test_a_world_with_a_date_has_oslos_sun():
    world = World(seed=0, people=False, date="2026-12-21", start="15:30")
    assert world.solar() and world.sun() == pytest.approx(seasons.sun_level(OSLO, dt.date(2026, 12, 21), 15.5))
    world.set_time(16.75)
    assert world.light_at(2.5, 2.0) < 0.05                                     # the living room is dark
    summer = World(seed=0, people=False, date="2027-06-21", start="00:30")
    assert summer.light_at(3.0, -3.0) > 0.15                                   # the garden is not
    assert World(seed=0, sun="reference", date="2026-12-21", start="16:45").sun() == pytest.approx(1.0)


# --------------------------------------------------------------- the air, the snow --
def test_the_air_outside_follows_oslos_normals():
    mid_jan, mid_jul = dt.date(2027, 1, 16), dt.date(2027, 7, 16)
    assert seasons.day_range_c(OSLO, mid_jan) == pytest.approx((-4.7, 0.1), abs=0.05)
    assert seasons.day_range_c(OSLO, mid_jul) == pytest.approx((12.9, 22.3), abs=0.05)
    assert seasons.outdoor_c(OSLO, mid_jan, 3.0) == pytest.approx(-4.7, abs=0.05)   # coldest at 03:00
    assert seasons.outdoor_c(OSLO, mid_jul, 15.0) == pytest.approx(22.3, abs=0.05)  # warmest at 15:00
    # The garden in January is cold to be in; the house stays warm.
    world = World(seed=0, people=False, date="2027-01-16", start="08:00")
    assert world.surroundings(3.0, -3.0) < 0.05 and world.surroundings(2.5, 2.0) > 0.4
    world.join("Ada")
    world.place_agent("Ada", 3.0, -3.0)
    for _ in range(int(20 * 60 / 0.2)):                                        # twenty minutes outside
        obs = world.act("Ada", Action())
    assert obs.body.warmth < 0.25
    july = World(seed=0, people=False, date="2027-07-16", start="15:00")
    assert july.surroundings(3.0, -3.0) == pytest.approx(seasons.warmth_of(22.3) + 0.05, abs=0.01)


def test_a_robots_thermal_sense_feels_the_winter_garden():
    def legs_after_ten_minutes_outside(date):
        world = World(seed=0, people=False, date=date, start="03:00", sensors="current")
        world.join("Ada")
        world.place_agent("Ada", 3.0, -3.0)
        for _ in range(3000):
            world.act("Ada", Action())
        return world, world.agent("Ada").senses.robot.temperatures["legs"]

    winter, cold = legs_after_ten_minutes_outside("2027-01-16")
    assert winter.air_c(3.0, -3.0) == pytest.approx(-4.7, abs=0.05) and winter.air_c(2.5, 2.0) is None
    _, mild = legs_after_ten_minutes_outside("2027-07-16")
    assert cold < mild - 5.0                                                   # its motors cool in the frost


def test_snow_lies_in_a_cold_oslo_winter_and_is_gone_by_summer():
    def cm(*d):
        return seasons.snow_cm(OSLO, dt.date(*d))
    assert cm(2026, 11, 1) == 0.0 and cm(2027, 5, 1) == 0.0 and cm(2027, 8, 1) == 0.0
    assert cm(2026, 12, 20) > 5.0 and cm(2027, 1, 20) > 15.0 and cm(2027, 3, 1) > cm(2027, 1, 20)
    deepest = max(seasons.snow_cm(OSLO, dt.date(2026, 8, 1) + dt.timedelta(days=n)) for n in range(365))
    assert 25.0 < deepest < 50.0
    # A milder place: no snow lies.
    mild = Locale(min_c=tuple(v + 8 for v in OSLO.min_c), max_c=tuple(v + 8 for v in OSLO.max_c))
    assert max(seasons.snow_cm(mild, dt.date(2027, 1, 1) + dt.timedelta(days=n)) for n in range(120)) == 0.0


def test_with_weather_cold_showers_fall_as_snow_and_are_reported_not_heard():
    world = World(seed=3, people=False, weather=True, date="2027-01-01")
    world.join("Ada")
    world.place_agent("Ada", 3.0, -3.0)
    days = [world.date + dt.timedelta(days=n) for n in range(60)]
    snowy = next(d for d in days if seasons.snow_shower(OSLO, 3, d))
    start = seasons.shower(3, snowy)
    world.set_time(start + 1.0, day=(snowy - dt.date(2027, 1, 1)).days + 1)
    obs = world.act("Ada", Action())
    state = world.snapshot()
    assert world.snowing() and not world.raining() and state["snowing"] and not state["raining"]
    assert not [s for s in obs.sounds if s.kind == "rain"]                    # snow falls quietly
    assert world.sun() == pytest.approx(0.6 * seasons.sun_level(OSLO, snowy, world.clock))
    earlier = seasons.fresh_cm(OSLO, 3, snowy, 0.0)                         # what earlier showers left
    assert state["snow_cm"] == pytest.approx(seasons.snow_cm(OSLO, snowy) + earlier + 1.0, abs=0.06)
    assert state["outdoor_c"] < seasons.SNOW_BELOW_C and state["date"] == snowy.isoformat()
    from world.snapshots import state_of
    assert state_of(world)["env"]["snowing"] is True
    # A summer shower is rain, heard.
    summer = World(seed=3, people=False, weather=True, date="2027-07-01")
    summer.join("Ada")
    day = next(d for d in (dt.date(2027, 7, 1) + dt.timedelta(days=n) for n in range(30)) if seasons.shower(3, d))
    summer.set_time(seasons.shower(3, day) + 0.5, day=(day - dt.date(2027, 7, 1)).days + 1)
    obs = summer.act("Ada", Action())
    assert summer.raining() and not summer.snowing() and [s for s in obs.sounds if s.kind == "rain"]


def test_a_showers_snow_lies_for_days_melts_when_mild_and_is_the_same_for_the_same_seed_and_date():
    """Fresh snow from a shower used to lie only until midnight. It lies on, settling, and a
    mild spell melts it; it is counted from the season's start, so a world started on any day
    has what the showers before it left, the same for the same seed."""
    first = dt.date(2026, 11, 1)
    days = [first + dt.timedelta(days=n) for n in range(180)]
    snowy = next(d for d in days if d.month == 1 and seasons.snow_shower(OSLO, 3, d))
    begins = seasons.shower(3, snowy)
    end_of_shower = seasons.fresh_cm(OSLO, 3, snowy, begins + seasons.SHOWER_HOURS)
    assert end_of_shower == pytest.approx(seasons.fresh_cm(OSLO, 3, snowy, 0.0) + 2.0)
    after = snowy + dt.timedelta(days=1)
    if seasons.snow_shower(OSLO, 3, after):
        after += dt.timedelta(days=1)
    next_morning = seasons.fresh_cm(OSLO, 3, snowy + dt.timedelta(days=1), 0.5)
    assert next_morning == pytest.approx(end_of_shower * (1.0 - seasons.SETTLE_PER_DAY))   # a frosty night: it settles
    assert next_morning > 1.5
    # A world started the next day has it lying, with weather; without weather, only the typical year's.
    start = snowy + dt.timedelta(days=1)
    world = World(seed=3, people=False, weather=True, date=start.isoformat(), start="10:00")
    assert world.snow_cm() == pytest.approx(seasons.snow_cm(OSLO, start) + seasons.fresh_cm(OSLO, 3, start, 10.0))
    assert world.snow_cm() > seasons.snow_cm(OSLO, start) + 1.5
    assert World(seed=3, people=False, date=start.isoformat(), start="10:00").snow_cm() == seasons.snow_cm(OSLO, start)
    # The same seed and date, the same snow; another seed, other showers.
    assert [seasons.fresh_cm(OSLO, 3, d, 12.0) for d in days] == [seasons.fresh_cm(OSLO, 3, d, 12.0) for d in days]
    assert [seasons.fresh_cm(OSLO, 4, d, 12.0) for d in days] != [seasons.fresh_cm(OSLO, 3, d, 12.0) for d in days]
    # Mild days melt it: the season's last snow shower's snow is gone within a fortnight of
    # March thaw (settling alone would leave a quarter of it), and none lies by mid-April.
    last = max(d for d in days if seasons.snow_shower(OSLO, 3, d))
    assert last.month == 3 and seasons.fresh_cm(OSLO, 3, last, 23.9) > 1.5
    assert seasons.fresh_cm(OSLO, 3, last + dt.timedelta(days=14), 0.0) == 0.0
    assert seasons.fresh_cm(OSLO, 3, dt.date(2027, 4, 15), 0.0) == 0.0


def test_the_eyes_see_snow_lying_in_the_garden():
    import numpy as np

    n = 64

    def garden(date):
        world = World(seed=0, people=False, date=date, start="12:00", eyes=True, view_size=n)
        world.join("Ada")
        world.place_agent("Ada", 6.0, -2.0, -math.pi / 2)                   # on the path, facing the gate
        world.agent("Ada").gaze_pitch = -0.6
        return np.frombuffer(world.observe("Ada").view, dtype=np.uint8).reshape(n, n, 3)[n // 2:]

    winter, summer = garden("2027-01-20"), garden("2027-07-20")
    assert winter.mean() > summer.mean() + 40
    assert abs(int(winter[..., 2].mean()) - int(winter[..., 0].mean())) < 30     # white, not green


# --------------------------------------------------------------------- the flag days --
def test_norways_flag_days():
    names = {d: e for d, (e, _) in flag_days(2026).items()}
    assert len(names) == len(FLAG_DAYS) + 2                                    # not an election year
    assert names[dt.date(2026, 5, 17)] == "Constitution Day"
    assert names[dt.date(2026, 4, 5)] == "Easter Sunday" and names[dt.date(2026, 5, 24)] == "Whit Sunday"
    assert names[dt.date(2026, 7, 29)] == "Olsok" and names[dt.date(2026, 2, 6)] == "Sámi National Day"
    assert flag_day(dt.date(2026, 12, 24)) is None and flag_day(dt.date(2026, 12, 25))[1] == "første juledag"
    assert flag_day(dt.date(2025, 9, 8)) == ("Storting election day", "dagen for stortingsvalg")
    assert flag_day(dt.date(2029, 9, 10))[0] == "Storting election day" and flag_day(dt.date(2027, 9, 13)) is None
    assert len(flag_days(2029)) == len(FLAG_DAYS) + 3


def test_the_flag_flies_from_eight_until_sunset_and_never_after_nine():
    may17 = dt.date(2027, 5, 17)
    assert seasons.flag_hours(OSLO, may17) == (8.0, 21.0)                     # the sun sets after 21:00
    christmas = dt.date(2026, 12, 25)
    up, down = seasons.flag_hours(OSLO, christmas)
    assert up == 9.0 and down == pytest.approx(15.2, abs=0.05)                # 09:00 in the dark months
    world = World(seed=0, people=False, date="2027-05-17", start="07:59")
    assert not world.flag_up() and world.snapshot()["flag"] is False
    world.set_time(8.0)
    assert world.flag_up() and world.snapshot()["flag"] is True
    world.set_time(21.0)
    assert not world.flag_up()
    assert not World(seed=0, people=False, date="2027-05-18", start="12:00").flag_up()
    assert seasons.flag_hours(OSLO, dt.date(2027, 5, 18)) is None


def test_the_midsummer_eve_bonfire_burns_in_the_garden_from_half_past_eight_to_eleven():
    world = World(seed=0, people=False, date="2027-06-23", start="20:00")
    assert world.snapshot()["bonfire"] is False
    world.set_time(21.0)
    assert world.snapshot()["bonfire"] is True
    world.set_time(23.0)
    assert world.snapshot()["bonfire"] is False
    assert not seasons.bonfire(dt.date(2027, 6, 24), 21.0)


# ------------------------------------------------------------------ Godot, the same --
def test_godot_draws_snow_white_in_low_winter_light():
    """docs/house-winter.png showed the snow beige: the January noon sun (8 degrees up in Oslo)
    was drawn orange, the snow a grey-cream, and its shade the sky's warm grey. The sun is warm
    only near the horizon now, the snow is white, and the sky's ambient on it is a cool white."""
    from test_realistic_world import GODOT, PROJECT

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    path = Path(os.environ.get("TMPDIR", "/tmp")) / f"snow-{os.getpid()}.json"
    path.write_text(json.dumps({"seed": 0, "points": [], "days": [], "instants": [], "worlds": []}))
    try:
        done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script",
                               str(Path(__file__).with_name("godot_seasons_checks.gd")), "--", str(path)],
                              capture_output=True, text=True, timeout=300)
    finally:
        path.unlink()
    line = next(x for x in done.stdout.splitlines() if x.startswith("CHECKS "))
    look = json.loads(line[len("CHECKS "):])["snow_look"]
    assert look["cover"] == 1.0                                     # 22 cm lies
    r, g, b = look["sun"]
    assert b / r > 0.85                                             # a white sun, not an orange one
    assert min(look["snow"]) >= 0.95 and look["roughness"] <= 0.75   # white snow with a sheen
    r, g, b = look["ambient"]
    assert b >= g >= r and look["sky_share"] < 0.7                  # its shade cool, as under a sky



def _queries():
    days = [dt.date(2026, 12, 21), dt.date(2027, 1, 16), dt.date(2027, 2, 13), SPRING, dt.date(2027, 5, 17),
            dt.date(2027, 6, 21), dt.date(2027, 7, 16), dt.date(2027, 9, 23), AUTUMN, dt.date(2028, 2, 29),
            dt.date(2026, 12, 25), dt.date(2025, 9, 8), dt.date(2026, 11, 28), dt.date(2027, 4, 2)]
    days += [dt.date(2026, 8, 1) + dt.timedelta(days=n) for n in range(0, 365, 9)]
    hours = [0.0, 1.25, 2.5, 3.0, 8.0, 9.0, 11.5, 12.0, 15.0, 15.5, 16.75, 19.9, 21.0, 22.5, 23.9]
    points = [(d, h) for d in days for h in hours]
    instants = [dt.datetime(2027, 3, 28, 0, 59, 59), dt.datetime(2027, 3, 28, 1, 0), dt.datetime(2027, 10, 31, 0, 59),
                dt.datetime(2027, 10, 31, 1, 0), dt.datetime(2027, 1, 1), dt.datetime(2027, 7, 1, 12)]
    worlds = [
        {"options": {"date": "2027-01-01", "seed": 3, "weather": True},
         "times": [[h, d] for d in (1, 13, 44, 75, 160) for h in (3.0, 9.5, 12.25, 15.75, 22.0)]},
        {"options": {"date": "2027-03-27", "seed": 5, "weather": False, "start": "23:00"},
         "times": [[1.5, 2], [2.5, 2], [3.5, 2], [12.0, 2], [2.5, 218], [12.0, 52], [21.0, 89], [23.5, 89]]},
        {"options": {"seed": 0}, "times": [[5.75, 1], [12.0, 3], [20.5, 7]]},
        {"options": {"seed": 0, "sun": "solar"}, "times": [[5.75, 1], [22.5, 2]]},
    ]
    return days, points, instants, worlds


def test_godot_has_the_same_sun_clock_cold_snow_weather_and_flag():
    from test_realistic_world import GODOT, PROJECT

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    days, points, instants, worlds = _queries()
    utc = dt.timezone.utc
    asked = {"seed": 3, "points": [[d.isoformat(), h] for d, h in points], "days": [d.isoformat() for d in days],
             "instants": [i.replace(tzinfo=utc).timestamp() for i in instants], "worlds": worlds}
    folder = Path(os.environ.get("TMPDIR", "/tmp"))
    path = folder / f"seasons-{os.getpid()}.json"
    path.write_text(json.dumps(asked))
    try:
        done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script",
                               str(Path(__file__).with_name("godot_seasons_checks.gd")), "--", str(path)],
                              capture_output=True, text=True, timeout=600)
    finally:
        path.unlink()
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said and "Parse Error" not in said, said[-3000:]
    line = next(x for x in done.stdout.splitlines() if x.startswith("CHECKS "))
    out = json.loads(line[len("CHECKS "):])
    assert out["locale"]["latitude"] == OSLO.latitude and out["locale"]["min_c"] == list(OSLO.min_c)
    def close(a, b):
        return a == pytest.approx(b, rel=1e-9, abs=1e-9)
    for (day, hours), got in zip(points, out["points"]):
        e, heading = seasons.sun_angles(OSLO, day, hours)
        where = (day, hours)
        assert got["offset"] == OSLO.utc_offset(day, hours), where
        assert close(got["elevation"], e) and close(got["heading"], heading), where
        assert close(got["level"], seasons.level_of(e)), where
        assert close(got["outdoor_c"], seasons.outdoor_c(OSLO, day, hours)), where
        assert close(got["snow_cm"], seasons.snow_cm(OSLO, day)), where
        assert got["precipitating"] == seasons.precipitating(3, day, hours), where
        assert got["snow_shower"] == seasons.snow_shower(OSLO, 3, day), where
        assert close(got["fresh_cm"], seasons.fresh_cm(OSLO, 3, day, hours)), where
        assert got["flag"] == seasons.flag_flying(OSLO, day, hours), where
    for day, got in zip(days, out["days"]):
        assert close(got["sunset"], seasons.sunset(OSLO, day)), day
        hours_up = seasons.flag_hours(OSLO, day)
        assert (got["flag_hours"] or None) == (pytest.approx(list(hours_up), abs=1e-9) if hours_up else None), day
        assert (got["flag_day"] or None) == (list(flag_day(day)) if flag_day(day) else None), day
        assert got["doy"] == day.timetuple().tm_yday
    for instant, got in zip(instants, out["instants"]):
        local = OSLO.at(instant.replace(tzinfo=utc))
        assert got["offset"] == local.utcoffset().total_seconds() / 3600.0, instant
        epoch = dt.datetime(1970, 1, 1)
        assert got["wall"] == pytest.approx((local.replace(tzinfo=None) - epoch).total_seconds()), instant
    assert out["nominal"] == [seasons.nominal_date(1).isoformat(), seasons.nominal_date(40).isoformat()]
    # The worlds: the same year in the same garden, hour by hour.
    for spec, seen in zip(worlds, out["worlds"]):
        options = dict(spec["options"])
        world = World(seed=options.get("seed", 0), people=False, weather=options.get("weather", False),
                      date=options.get("date"), start=options.get("start", "07:00"), sun=options.get("sun", "auto"))
        for (hours, day), got in zip(spec["times"], seen):
            world.set_time(hours, day=day)
            world.step(1)
            where = (spec["options"], hours, day)
            assert got["date"] == (world.date.isoformat() if world.date else ""), where
            assert close(got["clock"], world.clock) and got["day"] == world.day, where
            assert got["solar"] == world.solar(), where
            assert close(got["sun"], world.sun()), where
            assert (got["raining"], got["snowing"]) == (world.raining(), world.snowing()), where
            mine = world.season_state()
            assert set(got["season"]) == set(mine), where
            for key, value in mine.items():
                if isinstance(value, float):                       # each rounds to a tenth its own way
                    assert got["season"][key] == pytest.approx(value, abs=0.051), (where, key)
                else:
                    assert got["season"][key] == value, (where, key)
            assert close(got["garden"], world.surroundings(3.0, -3.0)), where
            assert close(got["indoors"], world.surroundings(2.5, 2.0)), where
            if world.date is not None:
                assert close(got["air_c"], world.air_c(3.0, -3.0)), where
            for key in ("date", "outdoor_c", "snow_cm", "snowing", "flag", "bonfire"):
                assert (key in got["snapshot_keys"]) == (world.date is not None), (where, key)
