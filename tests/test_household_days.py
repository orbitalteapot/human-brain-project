"""The household lives in Norway: where they live, the days the year keeps, the seasons.

The owner decided the character is from Norway and still speaks English with the people
it lives with (``docs/people.md``). Checked here, in the reference world
(``world/household_days.py``, ``world/people.py``, ``world/minds.py``):

* asked where it lives, they say the place (``world/locale.json``), with or without a date;
* with a date, their first greeting carries the day, they say what the day is and why, a
  few days change what they do (Christmas Eve dinner together, the seventeenth of May,
  Midsummer Eve, New Year's Eve up at midnight, its fire lit whenever the world starts), and
  their small talk has the season;
* without a date nothing of it changes anything;
* a model playing a person is told the date, the day and the place, and its role card
  says where they live;
* nothing they say on any day breaks the rule about what they are;
* the realistic world (Godot: ``household_days.gd``, ``people.gd``, ``minds.gd``) says the
  same on the same days: both run ``tests/people_days.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from world import Action, World
from world import household_days as H
from world.hosting import HostChannel, card_of
from world.locale import load_locale, observances
from world.minds import LLMMind, TemplateMind
from world.people import load_household

VECTORS_FILE = Path(__file__).with_name("people_days.json")
VECTORS = json.loads(VECTORS_FILE.read_text(encoding="utf-8"))
PEOPLE = ("Marit", "Tobias", "Ingrid", "Nora")


def _date(value):
    return None if value is None else dt.date.fromisoformat(value)


def _world(date, start="10:00", **options):
    return World(seed=0, start=start, date=date, **options)


def _schedule(data, name, source):
    """The schedule a vector names: a person's usual one, their holiday one, or a kept day's."""
    card = next(c for c in data["household"] if c["name"] == name)
    raw = card["schedule"] if source == "usual" else card["holiday"] if source == "holiday" \
        else data["days"]["kept"][source]["schedule"][name]
    return [(float(h), str(p)) for h, p in raw]


def _where(world):
    return {p.agent.name: [p.routine, world.place.zone_at(p.agent.x, p.agent.y) if p.agent.present else "away"]
            for p in world.people.values()}


def _greeted(date, start):
    world = _world(date, start)
    world.join("Ada")
    marit = world.person("Marit")
    marit.agent.present = True
    marit.replies = []
    marit._react([(world.agent("Ada"), SimpleNamespace(distance=2.0))])
    return marit.replies[-1][1] if marit.replies else ""


def _midnight(spec):
    """A world started late on New Year's Eve, stepped past midnight: Marit's lines, with
    the date and the hour each was said."""
    world = _world(spec["date"], spec["start"])
    world.join("Ada")
    hours, minutes = (int(v) for v in spec["until"].split(":"))
    said, seen = [], 0
    while not (world.day == 2 and world.clock >= hours + minutes / 60.0):
        world.act("Ada", Action())
        for tick, speaker, text in list(world.transcript)[seen:]:
            if speaker == spec["person"]:
                said.append([world.date.isoformat(), world.clock, text])
        seen = len(world.transcript)
    return said


# ---------------------------------------------------------------- the file --
def test_the_days_are_kept_in_the_household_file():
    """Every kept day is a day of Norway's calendar, every schedule names plans there and
    runs in order, and every pattern reads in Python (Godot reads them too, below)."""
    data = load_household()
    names = {o.english for year in (2026, 2027) for day in range(366)
             for o in observances(dt.date(year, 1, 1) + dt.timedelta(days=day))}
    for name, spec in data["days"]["kept"].items():
        assert name in names, name
        assert spec.get("today"), name                           # they can say what the day is
        for who, schedule in spec.get("schedule", {}).items():
            assert who in PEOPLE, (name, who)
            hours = [h for h, _ in schedule]
            assert hours == sorted(hours) and all(p in data["plans"] for _, p in schedule), (name, who)
    for card in data["household"]:
        assert "{where}" in card["role"], card["name"]            # their role card says where
        for _, plan in card.get("holiday", []):
            assert plan in data["plans"], (card["name"], plan)
    for pattern, line in data["home"]["asks"]:
        re.compile(pattern)
        assert "{where}" in line
    for pattern in data["days"]["asks"] + data["seasons"]["asks"]:
        re.compile(pattern)
    for season in ("winter", "spring", "summer", "autumn"):
        assert data["seasons"][season], season


def test_nothing_they_say_on_any_day_breaks_the_rule_about_what_they_are():
    """Every line of the days, the seasons, the plans and their small talk passes the guard
    whole, and a question about what they are is the owner's on a holiday too."""
    world = _world("2026-12-24", "18:00")
    data = world.household
    lines = [line for _, line in data["home"]["asks"]] + [data["days"]["ordinary"], data["seasons"]["answer"]]
    for spec in data["days"]["kept"].values():
        lines += [spec.get("greeting", ""), spec.get("today", "")] + list(spec.get("talk", []))
    for season in ("winter", "spring", "summer", "autumn"):
        lines += data["seasons"][season]
    for plan in data["plans"].values():
        if isinstance(plan, dict):
            lines += [step[1] for step in plan["steps"] if step[0] == "say"]
    for card in data["household"]:
        lines += card["small_talk"]
    for line in filter(None, lines):
        assert world.nature.guard(line, "Marit") == (line, None), line
    marit, ada = world.person("Marit"), world.join("Ada") and world.agent("Ada")
    for question in ("What are you?", "Are you human?", "Is Marit real?", "Is this real?"):
        assert TemplateMind().grounded(marit, ada, question) == "That's a question for the owner."


# --------------------------------------------------------- the shared vectors --
def test_the_reference_world_runs_the_shared_vectors():
    """``tests/people_days.json``: where they live, the day and the season asked, the day
    in their greeting, whose schedule they keep, where everyone is on given days, a
    model's context, and Marit's line after midnight. Godot runs the same file below."""
    data = load_household()
    here = load_locale()
    assert here.where() == VECTORS["where"]
    for a in VECTORS["answers"]:
        world = _world(a["date"])
        assert H.answer(world, a["text"]) == a["expect"], a
        if a["expect"] is not None:                         # the template mind says it
            assert TemplateMind().grounded(world.person("Marit"), None, a["text"]) == a["expect"], a
    for g in VECTORS["greetings"]:
        assert H.greeting(data, _date(g["date"])) == g["expect"], g
    for g in VECTORS["greeted"]:
        assert _greeted(g["date"], g["start"]) == g["expect"], g
    for s in VECTORS["schedules"]:
        world = _world(s["date"])
        assert world.person(s["person"]).schedule_of(world.day) == _schedule(data, s["person"], s["from"]), s
    for r in VECTORS["routines"]:
        assert _where(_world(r["date"], r["start"])) == r["expect"], r
    for h in VECTORS["hearth"]:
        assert _world(h["date"], h["start"]).furniture["hearth"].lit is h["lit"], h
    for c in VECTORS["context"]:
        assert H.context(_date(c["date"]), here) == c["expect"], c
    m = VECTORS["midnight"]
    said = _midnight(m)
    after = [(date, hour, text) for date, hour, text in said if text == m["expect"]]
    assert len(after) == 1 and after[0][0] == "2027-01-01" and m["after"] <= after[0][1] < m["before"], said


def test_without_a_date_nothing_changes():
    """A simulated clock given no date keeps no calendar: their days are their usual ones,
    their greeting has no day, their small talk no season, and asked what day it is they
    answer as they always did. Where they live does not need a date."""
    world = _world(None, "09:00")
    assert world.date is None
    for person in world.people.values():
        assert person.schedule_of(world.day) == person.character.schedule
    assert H.talk(world.household, None) == [] and H.greeting(world.household, None) == ""
    assert _greeted(None, "09:00") == "Good morning, Ada! I'm Marit."
    marit = world.person("Marit")
    assert TemplateMind().grounded(marit, None, "What day is it?") is None
    assert TemplateMind().grounded(marit, None, "Where do I live?") == "You live here with us in Oslo, Norway."
    assert world.person("Nora").perception()["person"]["today"] == {"where": "Oslo, Norway", "date": None,
                                                                     "words": "You live in Oslo, Norway."}


def test_the_season_and_the_day_are_in_their_small_talk():
    data = load_household()
    winter = H.talk(data, dt.date(2026, 12, 24))
    assert "Ribbe for dinner tonight, and rice pudding after." in winter
    assert set(data["seasons"]["winter"]) <= set(winter) and not set(data["seasons"]["summer"]) & set(winter)
    assert H.talk(data, dt.date(2027, 7, 10)) == data["seasons"]["summer"]
    world = _world("2027-07-10", "10:00")
    world.join("Ada")
    marit, ada = world.person("Marit"), world.agent("Ada")
    said = {TemplateMind().chat(marit, ada, "I like the garden") for _ in range(400)}
    assert said & set(data["seasons"]["summer"])                  # the light summer nights
    assert not said & set(data["seasons"]["winter"])


def test_christmas_eve_dinner_together():
    """Late on Christmas Eve afternoon everyone goes to the kitchen, and Marit calls them to
    the table; Nora came home early to cook."""
    world = _world("2026-12-24", "16:50")
    world.join("Ada")
    seen = 0
    said = []
    while world.clock < 17.6:
        world.act("Ada", Action())
        said += [(s, t) for _, s, t in list(world.transcript)[seen:]]
        seen = len(world.transcript)
    assert {name: zone for name, (_, zone) in _where(world).items()} == {p: "kitchen" for p in PEOPLE}
    assert ("Marit", "Come and sit down, everyone. Christmas Eve dinner is ready: ribbe, potatoes "
                     "and red cabbage.") in said


# ------------------------------------------------------- a model's context --
def test_a_model_playing_them_is_told_the_day_and_the_place():
    """The runner's model reads a role card that says where they live and a prompt with the
    date, the day and the season (``person.today``); a person's own model (``LLMMind``) is
    told the same."""
    from test_people_host import ScriptedModel, host_in, live

    world = _world("2026-12-24", "06:30")                # Nora up early, in the study
    world.join("Ada")
    hello = HostChannel(world, "Nora").hello()
    assert "{where}" not in hello["card"]["role"] and "in this house, in Oslo, Norway" in hello["card"]["role"]
    world.person("Nora").host(False)
    model = ScriptedModel()
    host = host_in(world, {"Nora": model})
    live(world, host, 12)
    today = host.link.channels["Nora"].perception()["person"]["today"]
    words = ("Today is Thursday, 24 December 2026: Christmas Eve (julaften). "
             "You live in Oslo, Norway, where it is winter.")
    assert today["date"] == "2026-12-24" and today["observances"][0]["english"] == "Christmas Eve"
    assert today["words"] == words
    system, user = model.calls[-1][0]["content"], model.calls[-1][-1]["content"]
    assert "in this house, in Oslo, Norway" in system and words in user
    host.close()
    mind = LLMMind(call=lambda messages: "Mm.")
    assert words in mind.prompt(world.person("Marit"), world.agent("Ada"), "Hello")[0]["content"]


# -------------------------------------------------------- the realistic world --
from test_realistic_world import godot_people_checks, needs_godot  # noqa: E402


@needs_godot
def test_godot_says_the_same_on_the_same_days():
    """The realistic world runs ``tests/people_days.json`` (``godot_people_checks.gd``
    'days') and says what the reference world says."""
    out = godot_people_checks("days", VECTORS_FILE)
    data = load_household()
    here = load_locale()
    assert out["where"] == VECTORS["where"]
    for got, a in zip(out["answers"], VECTORS["answers"]):
        assert got["answer"] == a["expect"], (a, got)
        assert got["date_string"] == (a["date"] or ""), a
        if a["expect"] is not None:
            assert got["template"] == a["expect"], (a, got)
    assert out["greetings"] == [g["expect"] for g in VECTORS["greetings"]]
    assert out["greeted"] == [g["expect"] for g in VECTORS["greeted"]]
    for got, s in zip(out["schedules"], VECTORS["schedules"]):
        assert [(float(h), str(p)) for h, p in got] == _schedule(data, s["person"], s["from"]), s
    for got, r in zip(out["routines"], VECTORS["routines"]):
        assert got == r["expect"], (r, got)
    assert out["hearth"] == [h["lit"] for h in VECTORS["hearth"]]
    assert out["context"] == [c["expect"] for c in VECTORS["context"]]
    assert out["talk"] == [H.talk(data, _date(d), here) for d in VECTORS["talk"]]
    world = _world(None)
    assert out["roles"] == {name: H.role(card_of(world, world.person(name)), here) for name in PEOPLE}
    christmas, none = out["today"]
    assert christmas == H.today(_world("2026-12-24"))
    assert none == H.today(_world(None))
    m = VECTORS["midnight"]
    after = [(date, hour, text) for date, hour, text in out["midnight"] if text == m["expect"]]
    assert len(after) == 1 and after[0][0] == "2027-01-01" and m["after"] <= after[0][1] < m["before"], out["midnight"]
