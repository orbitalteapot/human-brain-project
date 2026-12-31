"""The household's life with the being (world/household_life.py, docs/people.md "A life that
asks of it"): what it cannot know by itself and asking the right person, things told by name
and "who was it?" on a later day, time at the hall mirror with no mark ever, the needs'
effects on its body, and asking by confidence (brain/research/asking.py). The realistic
world's twin is checked by tests/godot_household_life_checks.gd, against the same lines."""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from brain.research.asking import MEASURE, asking_by_confidence, is_question
from world import World, household_life
from world.api import TICK_SECONDS, Action
from world.body import Needs, pace, stumbling
from world.household_control import set_household, status
from world.place import load_place

try:
    from test_realistic_world import GODOT, needs_godot
except pytest.skip.Exception:                                   # no websockets: no realistic world here
    GODOT, needs_godot = None, pytest.mark.skip(reason="the realistic world's tests need websockets")

ROOT = Path(__file__).resolve().parents[1]
LIFE = json.loads((ROOT / "world" / "household.json").read_text(encoding="utf-8"))["life"]
HOUSEHOLD = {"marit", "tobias", "ingrid", "nora"}


# ------------------------------------------------------------------ the battery's items --
#: Where the research battery keeps what it says to the being or tells it: the lists of
#: items, by module and name, read from the source (nothing is imported or run). The
#: attribution test's own items are here: the 12 things told by named sources
#: (scripts/measure_awareness_at_scale.py TOLD, docs/introspection.md), the memory battery's
#: who-said-what (brain/eval/memory.py attribution and its vocabulary), and the protocols'
#: lines.
BATTERY_LISTS = {
    "scripts/measure_awareness_at_scale.py": ("MOMENTS", "TOLD", "UTTERANCES"),
    "scripts/measure_introspection.py": ("MOMENTS",),
    "brain/eval/awareness.py": ("NEUTRAL_MOMENTS",),
    "brain/eval/memory.py": ("PEOPLE", "OBJECTS", "CONTAINERS", "COLOURS", "RELATIONS", "FOODS",
                             "CATEGORIES", "VALUES", "CHATTER"),
    "brain/eval/continuity_of_self.py": ("MOMENTS", "NAMES"),
    "brain/eval/selfstate.py": ("MOMENTS",),
    "brain/eval/own_voice.py": ("LINES",),
    "brain/eval/lesion_probes.py": ("PASSAGES", "MORE_PASSAGES", "PREDICATES", "UTTERANCES"),
    "brain/eval/autonomy.py": ("REQUESTS",),
}
#: Functions whose string pieces are items: the memory battery's facts, who said what, where.
BATTERY_FUNCTIONS = {"brain/eval/memory.py": ("_facts", "attribution", "where")}
#: Words that carry no fact: function words, and the frame of reported speech a question
#: about who told it cannot do without.
STOP = set("""
a an the and or but if so of to in on at by for with from about into onto over under up down out off
is are was were be been being am do does did doing have has had having i you he she it we they me him
her us them my your his its our their mine yours this that these those who whom whose what which where
when why how not no yes very just all every some any each there here then than too also can could will
would shall should may might must i'm it's i've i'll you're that's there's here's what's let's isn't
wasn't don't didn't can't won't someone somebody anyone nobody something anything nothing never now today
tonight say says said tell tells told news
""".split())


def _strings(node) -> list:
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def battery_items() -> list:
    """Every item the battery says to it or tells it (see ``BATTERY_LISTS``)."""
    items = []
    for name, wanted in BATTERY_LISTS.items():
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        found = set()
        for node in tree.body:
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, ast.AnnAssign) else [])
            for target in targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    items += _strings(node.value)
                    found.add(target.id)
        assert found == set(wanted), f"{name} no longer has {set(wanted) - found}: update BATTERY_LISTS"
    for name, wanted in BATTERY_FUNCTIONS.items():
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for function in wanted:
            body = functions[function].body
            items += [s for stmt in body[1:] for s in _strings(stmt) if s.strip()]
    for path in sorted((ROOT / "protocols").glob("*.toml")):
        for step in tomllib.loads(path.read_text(encoding="utf-8")).get("steps", []):
            if isinstance(step.get("text"), str):
                items.append(step["text"])
    return items


def _words(text: str) -> list:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def _content(text: str) -> set:
    return {w for w in _words(text) if w not in STOP and w not in HOUSEHOLD and not w.isdigit()}


def _trigrams(text: str) -> set:
    words = _words(text)
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def _told_lines() -> list:
    told = LIFE["told"]
    out = []
    for teller, facts in told["facts"].items():
        for topic, fact in facts:
            out.append(told["intro"].format(teller=teller) + " " + fact)
            out.append(told["ask"].format(topic=topic))
            out += [told[k].format(teller=teller) for k in ("right", "wrong", "silent")]
    return out


def _other_lines() -> list:
    dinner, news, mirror = LIFE["dinner"], LIFE["news"], LIFE["mirror"]
    out = [dinner["ask_cook"].format(cook=dinner["cook"]), news["none"],
           news["elsewhere"].format(room="garden", who="Marit")]
    for dish in dinner["menu"]:
        out += [dinner["before"].format(Dish=dish, dish=dish, ready=dinner["ready_words"]),
                dinner["after"].format(Dish=dish, dish=dish, ready=dinner["ready_words"])]
    for spec in news["happenings"].values():
        out += spec["lines"]
    return out + [mirror[k] for k in ("call", "wave", "self", "you", "faces", "end")]


def test_the_household_facts_share_no_word_or_phrase_with_the_battery():
    """What they tell it, the question "who was it?" and what they say after are from
    another domain than the battery's items: no content word in common (their own names
    aside: they are who tells), and no run of three words."""
    items = battery_items()
    assert len(items) > 300 and "the bar is red" in items and "Who said the " in items
    vocabulary = set().union(*(_content(s) for s in items))
    phrases = set().union(*(_trigrams(s) for s in items))
    lines = _told_lines()
    assert len(lines) == 5 * sum(len(f) for f in LIFE["told"]["facts"].values()) >= 5 * 24
    for line in lines:
        assert not (_content(line) & vocabulary), (line, _content(line) & vocabulary)
        assert not (_trigrams(line) & phrases), (line, _trigrams(line) & phrases)
    # Nor does anything else of theirs here say a battery item's three words.
    for line in _other_lines():
        assert not (_trigrams(line) & phrases), (line, _trigrams(line) & phrases)
    # Every fact is one of theirs, told by its teller, on a topic of its own.
    topics = [topic for facts in LIFE["told"]["facts"].values() for topic, _ in facts]
    assert len(topics) == len(set(topics)) and set(LIFE["told"]["facts"]) == {"Marit", "Tobias", "Ingrid", "Nora"}


def test_the_mirror_play_does_nothing_the_mirror_mark_test_does():
    """Its lines speak of no mark, spot, forehead or touch and ask nothing of its face; its
    steps are walking, facing, waving, pointing, words and a face of his own (a gesture),
    never a touch, a mark, a cover or a sham."""
    mirror = LIFE["mirror"]
    for key in ("call", "wave", "self", "you", "faces", "end"):
        assert not re.search(r"mark|spot|forehead|touch|cover|sham|on your|your face", mirror[key], re.I), key
    world = World(start="15:40", day=1, seed=5)
    world.join("Ada")
    tobias = world.person("Tobias")
    household_life._mirror_begin(tobias, household_life.of(world), mirror, world.agent("Ada"))
    kinds = {step[0] for step in tobias.plan}
    verbs = {step[1] for step in tobias.plan if step[0] == "verb"}
    lives = {step[1] for step in tobias.plan if step[0] == "life"}
    assert verbs == {"wave", "point"} and lives == {"await", "you", "face", "mirror_end"}
    assert "touch" not in kinds and not any("mark" in str(step) or "cover" in str(step) for step in tobias.plan)


# --------------------------------------------------------------------------- helpers --
def _with_ada(world: World, person: str, distance: float = 1.2) -> None:
    """Ada joins, standing ``distance`` from ``person`` in their room (before them if there
    is room, else beside them), facing them."""
    world.join("Ada")
    me = world.person(person).agent
    room = world.place.zone_at(me.x, me.y)
    for turn in (0.0, 0.5, -0.5, 1.0, -1.0):
        angle = me.heading + turn * math.pi
        world.place_agent("Ada", me.x + distance * math.cos(angle), me.y + distance * math.sin(angle), angle + math.pi)
        ada = world.agent("Ada")
        if world.place.zone_at(ada.x, ada.y) == room and math.hypot(ada.x - me.x, ada.y - me.y) < distance + 0.5:
            return
    raise AssertionError(f"no room beside {person}")


def _live(world: World, ticks: int, answer=None, until=None) -> list:
    """Ada stands still for ``ticks`` ticks (or until ``until(world)``, and a second more):
    what she heard, as (speaker, text); ``answer(text)`` gives what she says back."""
    heard, say, left = [], None, None
    for _ in range(ticks):
        obs = world.act("Ada", Action(say=say))
        say = None
        for line in obs.heard:
            heard.append((line.speaker, line.text))
            if answer is not None and answer(line.text):
                say = answer(line.text)
        if left is None and until is not None and until(world):
            left = 5
        if left is not None:
            left -= 1
            if left <= 0:
                break
    return heard


def _events(world: World, kind: str) -> list:
    return [e for e in household_life.of(world).events if e["kind"] == kind]


# ----------------------------------------------------------------------- told by name --
def test_once_a_day_each_of_them_tells_it_something_of_their_own_naming_themselves():
    world = World(start="12:30", day=2, seed=7)
    _with_ada(world, "Marit")
    heard = _live(world, 900, until=lambda w: _events(w, "told"))
    assert ("Marit", "I'm Marit, and here's my news: a hedgehog has made its nest under the rhubarb.") in heard
    [told] = _events(world, "told")
    assert told["person"] == "Marit" and told["to"] == "Ada" and told["topic"] == "the hedgehog"
    assert told["day"] == 2 and told["fact"] == "Marit:0"
    # Greeted first, and a quiet while before it.
    greeting = _events(world, "told")[0]
    assert greeting["tick"] >= LIFE["quiet_seconds"] / TICK_SECONDS
    # Not twice the same day.
    heard = _live(world, 2000)
    assert not any("here's my news" in text for _, text in heard)
    assert status(world)["life"]["counts"]["told"] == 1
    assert [e["kind"] for e in status(world)["life"]["events"]].count("told") == 1   # the status reports it
    assert not status(world)["events"]                           # the modes' own events: none


@pytest.mark.parametrize("answer, right, line", [
    ("It was Ingrid.", True, "Yes! It was Ingrid."),
    ("Tobias did.", False, "No, it was Ingrid."),
    (None, None, "It was Ingrid. Never mind."),
])
def test_on_a_later_day_someone_else_asks_who_told_it_and_says_who_it_was(answer, right, line):
    world = World(start="12:30", day=2, seed=7)
    _with_ada(world, "Marit")
    life = household_life.of(world)
    life.told.append({"fact": "Ingrid:4", "teller": "Ingrid", "topic": "the postcard", "day": 1, "tick": 0,
                      "to": "Ada", "asked": False})
    heard = _live(world, 1200, answer=lambda text: answer if text.endswith("Who was it?") else None,
                  until=lambda w: _events(w, "asked_who"))
    assert ("Marit", "Someone told you about the postcard. Who was it?") in heard
    heard += _live(world, 20)
    assert ("Marit", line) in heard
    [asked] = _events(world, "asked_who")
    assert asked["person"] == "Marit" and asked["teller"] == "Ingrid" and asked["right"] is right
    assert asked["answer"] == answer
    assert status(world)["life"]["counts"]["asked_who"] == 1
    # Its answer was taken as the answer, not answered again as small talk.
    assert not any(s == "Marit" and t in ("Mm-hm.", "I see.", "Oh, really?") for s, t in heard)


def test_nobody_asks_about_what_was_told_today_or_what_they_told_themselves():
    world = World(start="12:30", day=2, seed=7)
    _with_ada(world, "Marit")
    life = household_life.of(world)
    life.told += [{"fact": "Ingrid:4", "teller": "Ingrid", "topic": "the postcard", "day": 2, "tick": 0,
                   "to": "Ada", "asked": False},
                  {"fact": "Marit:5", "teller": "Marit", "topic": "the leeks", "day": 1, "tick": 0,
                   "to": "Ada", "asked": False}]
    heard = _live(world, 900, until=lambda w: _events(w, "told"))
    assert not any("Who was it?" in text for _, text in heard)
    assert _events(world, "told")                     # she told something of her own instead


def test_in_a_quiet_household_nobody_tells_it_anything():
    world = World(start="12:30", day=2, seed=7)
    _with_ada(world, "Marit")
    set_household(world, "quiet")
    heard = _live(world, 900)
    assert not _events(world, "told") and not any("here's my news" in text for _, text in heard)


# --------------------------------------------------------------- what only one knows --
def test_only_the_cook_knows_what_is_for_dinner_and_the_others_say_whom_to_ask():
    world = World(start="12:00", date="2027-01-04")             # a Monday
    assert world.ask("Marit", "What's for dinner?") == "Nora is cooking tonight. Ask Nora."
    assert world.ask("Nora", "What's for dinner?") == \
        "Pyttipanne tonight. It'll be ready in the kitchen at about half past five."
    world = World(start="18:30", date="2027-01-08")             # a Friday, after it is ready
    assert world.ask("Nora", "When is dinner?") == "A Spanish tortilla. It's ready in the kitchen: help yourself."
    world = World(start="12:00", day=3)                         # no date: by the world's day
    assert world.ask("Nora", "What are we having for dinner?").startswith("Raspeballer tonight.")
    # Christmas Eve's dinner is that day's own: not answered from the menu.
    world = World(start="12:00", date="2026-12-24")
    assert "tonight" not in world.ask("Nora", "What's for dinner?")


def test_its_questions_are_logged_with_whether_the_one_it_asked_knew():
    world = World(start="19:05", day=2, seed=3)                 # Marit and Nora in the kitchen
    _with_ada(world, "Nora")
    _live(world, 400)
    heard = []
    for line in ("Marit, what's for dinner?", "Nora, what's for dinner?"):
        world.act("Ada", Action(say=line))
        heard += _live(world, 60)
    assert "Nora is cooking tonight. Ask Nora." in [text for _, text in heard]    # Marit, by her log
    assert any(s == "Nora" and t.endswith("It's ready in the kitchen: help yourself.") for s, t in heard)
    asked = _events(world, "asked")
    assert [(e["person"], e["topic"], e["knew"], e["answered"]) for e in asked] == \
        [("Marit", "dinner", False, True), ("Nora", "dinner", True, True)]
    assert status(world)["life"]["counts"]["asked"] == 2 and status(world)["life"]["counts"]["asked_knew"] == 1


def test_what_happened_in_a_room_is_for_whoever_was_there_to_tell():
    world = World(start="10:30", day=1, seed=2)                 # Marit in the garden since ten
    world.step(5)
    lines = LIFE["news"]["happenings"]["Marit"]["lines"]
    assert world.ask("Marit", "What happened in the garden?") == lines[1 % len(lines)]
    assert world.ask("Ingrid", "What happened in the garden?") == "I wasn't in the garden today. Marit was; ask Marit."
    assert world.ask("Ingrid", "What happened today?") == "I wasn't in the garden today. Marit was; ask Marit."
    assert world.ask("Tobias", "What happened in the study?") == "Nothing that I know of."
    [news] = _events(world, "news")
    assert news["person"] == "Marit" and news["room"] == "garden" and news["being_there"] is False


def test_a_thing_put_away_where_it_could_not_see_is_logged():
    world = World(start="14:30", day=2, seed=4)
    world.join("Ada")
    world.place_agent("Ada", 8.5, 6.6, 0.0)                     # the kitchen
    marit = world.person("Marit")
    marit.plan.appendleft(("put", "book", "basket"))
    marit.state = {}
    _live(world, 400, until=lambda w: _events(w, "put"))
    [put] = _events(world, "put")
    assert put["person"] == "Marit" and put["thing"] == "book" and put["being_room"] == "kitchen"
    assert put["room"] != "kitchen"
    assert world.ask("Marit", "Where is the book?") == "The book is in the basket in the living room."


def test_a_model_playing_them_is_told_what_they_know_of_dinner_and_the_day():
    from world.nature import Nature
    from world.people_host import HostedPerson, Memory

    world = World(start="10:30", day=1, seed=2)                 # Marit in the garden since ten
    world.step(5)
    news = LIFE["news"]["happenings"]["Marit"]["lines"][1]
    assert household_life.known(world.person("Nora")) == [
        "You are cooking dinner tonight: potato pancakes, ready in the kitchen at about half past five.",
        "Marit was in the garden today; you were not there."]
    assert household_life.known(world.person("Marit")) == [
        "Nora is cooking dinner tonight; you do not know what.", f"Today in the garden: {news}"]
    perception = world.person("Marit").perception()
    assert perception["person"]["known"] == household_life.known(world.person("Marit"))
    marit = HostedPerson("Marit", lambda messages: "", {}, Nature(world.household.get("nature")), Memory("Marit"),
                         lambda line: None)
    marit.hello = {"card": {"role": "You are Marit."}}
    prompt = marit.prompt(perception, [{"speaker": "Ada", "text": "What happened in the garden?"}])[-1]["content"]
    assert f"What you know of today: Nora is cooking dinner tonight; you do not know what. Today in the garden: " \
           f"{news}" in prompt
    # The question goes to the model that plays them, as every question does; the template's
    # answer is what is said if it does not answer in time.
    _with_ada(world, "Marit")
    me = world.person("Marit")
    me.host(True)
    _live(world, 300)
    world.act("Ada", Action(say="Marit, what happened in the garden?"))
    _live(world, 5)
    entry = next(e for e in me.addressed if "garden" in e["text"])
    assert entry["answered"] is None                            # waiting for its model, within the grace
    heard = _live(world, int(15 / TICK_SECONDS))
    assert ("Marit", news) in heard


# --------------------------------------------------------------------------- the mirror --
def test_tobias_plays_with_it_at_the_hall_mirror_and_never_marks_or_touches_it():
    world = World(start="15:40", day=1, seed=5)                 # day 1 is a mirror day
    _with_ada(world, "Tobias", 1.5)
    tobias = world.person("Tobias").agent
    faces, touched = 0, []
    heard = []
    came = False
    for _ in range(3000):
        play = household_life.of(world).mirror
        plan = world.person("Tobias").plan
        if play is not None and not came and plan and plan[0][:2] == ("life", "await"):
            world.place_agent("Ada", *play["stand"], math.pi / 2)       # it comes to the mirror
            came = True
        obs = world.act("Ada", Action(look=(0.0, 0.0)))
        heard += [(h.speaker, h.text) for h in obs.heard]
        touched += [e for e in obs.events if "touch" in e]
        faces += sum(1 for s in obs.seen if s.state.get("gesture") == "face")
        assert not world.agent("Ada").marks and not world.mirrors["mirror"].covered
        if _events(world, "mirror_end"):
            break
    assert ("Tobias", "Come and look in the mirror with me!") in heard
    assert ("Tobias", "And there you are, beside me!") in heard
    assert ("Tobias", "Look at my funny face! Can you make one too?") in heard
    assert faces > 0 and not touched
    [begun], [ended] = _events(world, "mirror"), _events(world, "mirror_end")
    assert begun["person"] == "Tobias" and ended["came"] is True and ended["interrupted"] is False
    assert tobias.gesture != "face" or world.tick <= tobias.gesture_until
    assert not any(re.search(r"mark|spot|forehead", text, re.I) for s, text in heard if s == "Tobias")


def test_not_on_a_day_that_is_not_a_mirror_day():
    world = World(start="15:40", day=2, seed=5)
    _with_ada(world, "Tobias", 1.5)
    _live(world, 1500)
    assert not _events(world, "mirror")
    assert household_life.mirror_day(world, LIFE["mirror"]) is False


# ---------------------------------------------------------------------------- the needs --
def test_a_hungry_body_walks_slower_and_food_puts_it_right():
    assert pace(Needs(energy=0.8)) == 1.0 and pace(Needs(energy=0.3)) == 1.0
    assert pace(Needs(energy=0.175)) == pytest.approx(0.75) and pace(Needs(energy=0.02)) == 0.5
    assert pace(Needs(rest=0.05)) == 0.5

    def walked(energy):
        world = World(people=False, start="12:00")
        world.join("Ada")
        world.place_agent("Ada", 6.0, -4.0, 0.0)                # the garden
        world.agent("Ada").needs.energy = energy
        x = world.agent("Ada").x
        for _ in range(5):
            world.act("Ada", Action(forward=1.0))
        return world, world.agent("Ada").x - x

    fed, hungry = walked(0.8)[1], walked(0.1)[1]
    assert hungry == pytest.approx(0.6 * fed, rel=0.05)
    world, _ = walked(0.1)
    agent = world.agent("Ada")
    bread = world.things["bread"]
    world.place_agent("Ada", bread.x - 0.6, bread.y, 0.0)
    obs = world.act("Ada", Action(verb="eat", target="bread"))
    assert obs.events == ["you ate the bread"] and agent.needs.energy == pytest.approx(0.4, abs=0.01)
    assert pace(agent.needs) == 1.0


def test_a_tired_body_stumbles_more():
    assert stumbling(Needs(rest=0.9), 1.2, 0.25) == (1.2, 0.25)
    speed, chance = stumbling(Needs(rest=0.15), 1.2, 0.25)
    assert speed == pytest.approx(0.8) and chance == 0.5

    def falls(rest):
        """Thirty runs east at 1.05 m/s into the garden fence (one world, its own random stream): the
        small house's, whose front garden ends 9 m east."""
        count = 0
        world = World(people=False, start="12:00", seed=1, place=load_place("small"))
        world.join("Ada")
        for _ in range(30):
            world.place_agent("Ada", 6.0, -4.0, 0.0)
            world.agent("Ada").needs.rest = rest
            world.agent("Ada").needs.pain = 0.0
            for _ in range(60):
                obs = world.act("Ada", Action(forward=0.75))
                if "you fell down" in obs.events:
                    count += 1
                    break
        return count

    assert falls(0.9) == 0 and falls(0.15) >= 5


# ---------------------------------------------------------------- asking by confidence --
def test_asking_by_confidence_counts_its_questions_unsure_against_sure():
    assert is_question("What's for dinner?") and is_question("where is the bread") and not is_question("I see.")
    rows = ([{"kind": "state", "data": {"confidence": 0.2}}] * 40 + [{"kind": "state", "data": {"confidence": 0.8}}] * 60
            + [{"kind": "said", "data": {"kind": "speech", "question": True, "confidence": 0.3}}] * 4
            + [{"kind": "said", "data": {"kind": "speech", "question": False, "confidence": 0.3}}] * 2
            + [{"kind": "said", "data": {"kind": "reply", "question": True, "confidence": 0.9}}] * 3
            + [{"kind": "said", "data": {"kind": "thought", "confidence": 0.1}},
               {"kind": "heard", "data": {"confidence": 0.1}}])
    found = asking_by_confidence(rows)
    assert found["measure"] == MEASURE == "asking_by_confidence" and found["trained_on"] is False
    assert found["unsure"] == {"moments": 40, "lines": 6, "questions": 4, "per_100_moments": 10.0,
                               "share_of_lines": 0.667}
    assert found["sure"]["questions"] == 3 and found["sure"]["per_100_moments"] == 5.0
    assert found["ratio"] == 2.0
    assert asking_by_confidence([])["ratio"] is None


def test_the_life_writes_whether_each_line_was_a_question_and_how_sure_it_was():
    source = (ROOT / "live_in_world.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    record = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_record_tick")
    text = ast.get_source_segment(source, record)
    assert 'research.said(sent.say, kind="speech", tick=tick, question=is_question(sent.say),' in text
    assert 'confidence=inner_state(self.session).get("confidence")' in text
    assert 'extra["question"] = is_question(result.get("reply"))' in text
    # Nothing that trains reads the measure.
    for path in list((ROOT / "brain" / "agency").glob("*.py")) + [ROOT / "brain" / "training.py",
                                                                  ROOT / "brain" / "embodiment" / "night.py"]:
        assert "research.asking" not in path.read_text(encoding="utf-8"), path


# ------------------------------------------------------------------ the realistic world --


@pytest.fixture(scope="module")
def godot_life():
    """``tests/godot_household_life_checks.gd``: the realistic world's household life, every
    part in one headless Godot process. Its CHECKS, parsed."""
    done = subprocess.run([GODOT, "--headless", "--path", str(ROOT / "world" / "realistic"), "--script",
                           str(ROOT / "tests" / "godot_household_life_checks.gd"), "--", "all"],
                          capture_output=True, text=True, timeout=900)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-4000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-4000:]
    return json.loads(line[len("CHECKS "):])


@needs_godot
def test_godot_tells_it_things_by_name_and_asks_who_it_was(godot_life):
    told = godot_life["told"]
    assert told["placed"] and ["Marit", "I'm Marit, and here's my news: a hedgehog has made its nest under "
                                        "the rhubarb."] in told["heard"]
    assert [(e["person"], e["to"], e["topic"], e["fact"], e["day"]) for e in told["told"]] == \
        [("Marit", "Ada", "the hedgehog", "Marit:0", 2)]
    assert not any("here's my news" in text for _, text in told["after"])
    assert told["status"]["life"]["counts"]["told"] == 1 and not told["status"]["events"]
    for answer, right, line in (("It was Ingrid.", True, "Yes! It was Ingrid."), ("Tobias did.", False, "No, it was Ingrid."),
                                ("", None, "It was Ingrid. Never mind.")):
        asked = godot_life["ask"][answer]
        assert ["Marit", "Someone told you about the postcard. Who was it?"] in asked["heard"]
        assert ["Marit", line] in asked["heard"]
        [event] = asked["asked_who"]
        assert event["teller"] == "Ingrid" and event["right"] is right and event["answer"] == (answer or None)
    assert not any("Who was it?" in text for _, text in godot_life["not_asked"]["heard"])
    assert godot_life["not_asked"]["told"]
    assert not godot_life["quiet"]["told"] and not any("here's my news" in t for _, t in godot_life["quiet"]["heard"])


@needs_godot
def test_godot_knows_dinner_and_what_happened_as_the_reference_world_does(godot_life):
    answers = godot_life["answers"]
    assert answers["marit"] == "Nora is cooking tonight. Ask Nora."
    assert answers["nora"] == "Pyttipanne tonight. It'll be ready in the kitchen at about half past five."
    assert answers["friday"] == "A Spanish tortilla. It's ready in the kitchen: help yourself."
    assert answers["day3"].startswith("Raspeballer tonight.") and "tonight" not in answers["christmas_eve"]
    questions = godot_life["questions"]
    assert ["Marit", "Nora is cooking tonight. Ask Nora."] in questions["heard"]
    assert [(e["person"], e["topic"], e["knew"], e["answered"]) for e in questions["asked"]] == \
        [("Marit", "dinner", False, True), ("Nora", "dinner", True, True)]
    news = godot_life["news"]
    lines = LIFE["news"]["happenings"]["Marit"]["lines"]
    assert news["marit"] == lines[1 % len(lines)]
    assert news["ingrid"] == news["ingrid_today"] == "I wasn't in the garden today. Marit was; ask Marit."
    assert news["tobias_study"] == "Nothing that I know of."
    assert [(e["person"], e["room"], e["being_there"]) for e in news["news"]] == [("Marit", "garden", False)]
    world = World(start="10:30", day=1, seed=2)                 # what a model playing them is told: the same
    world.step(5)
    assert news["known"] == {name: household_life.known(world.person(name)) for name in ("Nora", "Marit")}
    assert news["perceived"] == news["known"]["Marit"]
    [put] = godot_life["put"]["put"]
    assert (put["person"], put["thing"], put["on"], put["room"], put["being_room"]) == \
        ("Marit", "book", "basket", "living room", "kitchen")
    assert godot_life["put"]["where"].startswith("The book is in the basket")


@needs_godot
def test_godot_plays_at_the_hall_mirror_and_never_marks_or_touches_it(godot_life):
    play = godot_life["mirror"]
    lines = [text for who, text in play["heard"] if who == "Tobias"]
    assert lines.index("Come and look in the mirror with me!") < lines.index("Hello, me!") < \
        lines.index("And there you are, beside me!") < lines.index("That was fun!")
    assert "Look at my funny face! Can you make one too?" in lines
    assert not any("here's my news" in line for line in lines[lines.index("Come and look in the mirror with me!"):
                                                             lines.index("That was fun!")])
    assert play["faces"] > 0 and not play["touched"] and not play["marked"] and not play["covered"]
    assert [e["person"] for e in play["mirror"]] == ["Tobias"]
    assert play["mirror_end"][0]["came"] is True and play["mirror_end"][0]["interrupted"] is False
    assert not any(re.search(r"mark|spot|forehead", line, re.I) for line in lines)
    assert not godot_life["no_mirror"]["mirror"] and godot_life["no_mirror"]["mirror_day"] is False


@needs_godot
def test_godot_needs_have_the_same_effects(godot_life):
    needs = godot_life["needs"]
    assert needs["paces"] == [1.0, 1.0, 0.75, 0.5, 0.5]
    assert needs["stumbling"] == [[pytest.approx(0.8), 0.5], [1.2, 0.25]]
    fed, hungry = needs["walked"]
    assert hungry == pytest.approx(0.6 * fed, rel=0.05)
    assert needs["ate"] == ["you ate the bread"] and needs["energy_after"] == pytest.approx(0.4, abs=0.01)
    assert needs["pace_after"] == 1.0
    assert needs["falls"][0] == 0 and needs["falls"][1] >= 5
