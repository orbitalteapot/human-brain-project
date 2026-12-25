"""Where the house is: Norway (world/locale.json), its calendar and the world's date."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from world.locale import Locale, easter, load_locale, observances, public_holiday, season
from world.world import World


def test_the_house_is_in_norway_by_default():
    here = load_locale()
    assert here.country == "Norway" and here.timezone == "Europe/Oslo" and here.language == "English"
    assert 57 < here.latitude < 72 and 4 < here.longitude < 32           # somewhere in Norway
    assert here.where().endswith("Norway")
    assert isinstance(here.today(), dt.date)


def test_a_locale_file_sets_the_place_and_a_bad_one_is_an_error(tmp_path):
    path = tmp_path / "locale.json"
    path.write_text(json.dumps({"place": "Tromsø", "latitude": 69.65, "longitude": 18.96}))
    here = load_locale(path)
    assert here.where() == "Tromsø, Norway" and here.latitude == 69.65
    assert load_locale(tmp_path / "none.json") == Locale()
    path.write_text(json.dumps({"latitude": 400}))
    with pytest.raises(ValueError, match="not on the earth"):
        load_locale(path)


@pytest.mark.parametrize("year, day", [(2024, (3, 31)), (2025, (4, 20)), (2026, (4, 5)), (2027, (3, 28))])
def test_easter_falls_where_the_church_says(year, day):
    assert easter(year) == dt.date(year, *day)


def test_the_year_as_it_is_kept_in_norway():
    names = lambda d: [o.english for o in observances(d)]
    assert names(dt.date(2026, 5, 17)) == ["Constitution Day"] and public_holiday(dt.date(2026, 5, 17))
    assert observances(dt.date(2026, 5, 17))[0].said() == "Constitution Day (syttende mai)"
    assert names(dt.date(2027, 5, 17)) == ["Constitution Day", "Whit Monday"]   # Easter 2027 + 50 days
    assert names(dt.date(2026, 12, 24)) == ["Christmas Eve"] and not public_holiday(dt.date(2026, 12, 24))
    assert public_holiday(dt.date(2026, 12, 25)) and public_holiday(dt.date(2026, 12, 26))
    assert names(dt.date(2027, 3, 25)) == ["Maundy Thursday"]                 # Easter 2027: 28 March
    assert names(dt.date(2027, 5, 6)) == ["Ascension Day"]
    assert names(dt.date(2027, 6, 23)) == ["Midsummer Eve"]
    assert "Advent Sunday 4" in names(dt.date(2026, 12, 20)) and "Advent Sunday 1" in names(dt.date(2026, 11, 29))
    assert names(dt.date(2027, 2, 14)) == ["Mother's Day"] and names(dt.date(2027, 11, 14)) == ["Father's Day"]
    assert observances(dt.date(2027, 3, 3)) == []


def test_seasons_by_the_month_and_the_hemisphere():
    assert [season(dt.date(2027, m, 1)) for m in (1, 4, 7, 10, 12)] == \
        ["winter", "spring", "summer", "autumn", "winter"]
    assert season(dt.date(2027, 7, 1), Locale(latitude=-33.9)) == "winter"


def test_the_world_keeps_a_date_when_its_clock_has_one():
    assert World(seed=0).date is None                                    # a simulated clock, as before
    world = World(seed=0, start="23:00", date="2026-12-24")
    assert world.date == dt.date(2026, 12, 24) and world.locale.country == "Norway"
    world.set_time(1.0, day=2)
    assert world.date == dt.date(2026, 12, 25)
    fixed = dt.datetime(2027, 5, 17, 9, 30)
    real = World(seed=0, clock="real", now=lambda: fixed)
    assert real.date == dt.date(2027, 5, 17)
