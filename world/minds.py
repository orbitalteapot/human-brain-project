"""How people talk: templates by default, a language model optionally.

The **template mind** is deterministic and needs nothing. It greets, introduces itself,
answers where things are **from the speaker's beliefs** (never the world's truth), says
what it thinks is inside a box, says where *someone else* would think a thing is,
tells the time, names what is pointed at, takes in what it is told, and keeps small talk
going. It says where they live (in Norway: "You live here with us in Oslo, Norway.") and,
when the world keeps a date, what day it is and why, and the season's small talk
(``world/household_days.py``). It reads a name someone gives only from the clear forms
(``introduced_name``).
Whether a person answers at all is not a mind's decision: ``world/conversation.py`` paces
every mind here the same way.

An **LLM mind** (``LLMMind``) adds open conversation through any OpenAI-compatible
endpoint (``url``) or a plain callable. Questions about where things are, what is in a
box and who someone is are still answered by the templates, so a model cannot leak the
truth; the model's prompt carries the person's beliefs, not the world. Calls run in a
background thread and the reply is spoken a few ticks later; any failure falls back to
the templates. It is never required. (The fuller way to give each person a model of
their own is the person-runner, ``world/people_host.py``.)

**What they are** (the owner's decision, ``world/nature.py``): asked what they are —
"what are you?", "are you human?" — every mind answers with the deflection ("That's a
question for the owner."), never a model; a model's line that claims to be human or
reveals a model is replaced by it. An endpoint must be on the home network.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import urllib.request
from typing import Callable, Dict, List, Optional

from . import household_days, household_life

SYNONYMS = {"tin": "box", "toy": "ball", "lantern": "lamp", "mug": "cup", "loaf": "bread",
            "fireplace": "hearth", "fire": "hearth", "tap": "sink"}

#: Words that follow "I'm", "call me" or "my name is" without being a name: "I'm not
#: sure", "I'm fine", "I'm back", "call me later". The soak heard "Nice to meet you, Not."
#: 1,490 times in a day before names were read only from these clear forms (docs/soak.md, A).
NOT_NAMES = frozenset("""
not no yes fine good great ok okay alright right well sure unsure sorry here there back home
tired sleepy hungry thirsty cold hot warm cool sad happy glad bored lost scared afraid worried
busy ready done late early new old just so very really still also only too quite almost
going coming trying looking playing doing getting having being thinking waiting leaving
staying eating sleeping talking walking working reading watching listening sitting standing
a an the in on at to of for from with by up down out off over about into my your his her
its our their me you him them us this that it what who where when why how which
always never sometimes maybe perhaps probably later soon now today tomorrow yesterday
called named sick ill hurt cross angry excited curious confused small big little
""".split())
#: The clear forms: "my name is X", "my name's X", "call me X", "I'm X", "I am X".
_INTRODUCTION = re.compile(r"\b(?:(my name is|my name's)|(call me|i'm|i am))\s+([A-Za-z][A-Za-z'\-]*)",
                           re.IGNORECASE)


def introduced_name(text: str) -> str:
    """The name a speaker gives for themselves, read conservatively, or "".

    Only the clear forms count: "my name is X" (or "my name's X"), "call me X", "I'm X" and
    "I am X". After "call me" and "I'm" the name must be written with a capital ("I'm Kit",
    never "i'm kit" or "I'm not"), and it is never one of the common words in
    ``NOT_NAMES`` ("I'm Fine", "call me Later", "my name is not important")."""
    for match in _INTRODUCTION.finditer(str(text or "")):
        name = match.group(3).strip("'-")
        if not name or name.lower() in NOT_NAMES or (name.islower() and name.endswith("ing")):
            continue                                  # "my name is ... going": not a name
        if match.group(2) is not None and not name[0].isupper():
            continue                                  # "i'm kit", "call me maybe": not a name
        return name[0].upper() + name[1:]
    return ""


def _words(text: str) -> List[str]:
    cleaned = "".join(c.lower() if c.isalnum() or c == "'" else " " for c in text)
    return cleaned.split()


def _a(kind: str) -> str:
    return ("an " if kind[:1] in "aeiou" else "a ") + kind


class TemplateMind:
    """Deterministic talk grounded in one person's beliefs."""

    # ------------------------------------------------------------- reference --
    def thing_in(self, person, words: List[str]) -> Optional[str]:
        """The id of the first thing the words name, by its kind or a synonym of it
        (``SYNONYMS``), plural or not: of the house's own things first, then of those in the
        world now, then furniture by kind or id. None when they name none."""
        world = person.world
        kinds: Dict[str, str] = {}
        for spec in world.place.things:
            kinds.setdefault(spec.kind, spec.id)
        for thing in world.things.values():
            kinds.setdefault(thing.kind, thing.id)
        for furn in world.furniture.values():
            kinds.setdefault(furn.kind, furn.id)
            kinds.setdefault(furn.id, furn.id)
        for word in words:
            word = SYNONYMS.get(word, word)
            if word in kinds:
                return kinds[word]
            if word.endswith("s") and word[:-1] in kinds:
                return kinds[word[:-1]]
        return None

    def agent_in(self, person, words: List[str]):
        """The first body whose name is one of ``words`` (lower case), or None."""
        world = person.world
        for agent in world.agents.values():
            if agent.name.lower() in words:
                return agent
        return None

    def place_words(self, person, belief) -> str:
        """'on the sofa in the living room', 'in the basket', 'with Tobias', ..."""
        world = person.world
        where = belief.where
        zone = belief.zone
        room = "in the garden" if zone == "garden" else f"in the {zone}"
        if where == person.agent.id:
            return "right here with me"
        if where in world.agents:
            return f"with {world.agents[where].name}"
        if where in world.furniture:
            furn = world.furniture[where]
            if furn.kind == "sink" or furn.opens:
                return f"in the {furn.kind} {room}"
            return f"on the {furn.kind} {room}"
        if where in world.things or any(s.id == where for s in world.place.things):
            kind = world.things[where].kind if where in world.things else where
            return f"in the {kind} {room}"
        return f"on the floor {room}" if zone != "garden" else "on the ground in the garden"

    def kind(self, person, thing_id: str) -> str:
        """What kind of thing ``thing_id`` is (a thing, one the house keeps, or furniture);
        the id itself when it is none of these."""
        world = person.world
        if thing_id in world.things:
            return world.things[thing_id].kind
        for spec in world.place.things:
            if spec.id == thing_id:
                return spec.kind
        if thing_id in world.furniture:
            return world.furniture[thing_id].kind
        return thing_id

    def name_of(self, person, pointer, target: str) -> str:
        """What a person says when someone points at something."""
        world = person.world
        if target in ("self",) or target == pointer.id:
            return "That's you!" if pointer.id in person.agent.known else "Yes, you."
        if target == person.agent.id:
            return f"That's me, {person.agent.name}."
        if target in world.agents:
            other = world.agents[target]
            return f"That's {other.name}." if other.id in person.agent.known else "I don't know them."
        if target in world.things:
            return f"That's the {world.things[target].kind}."
        if target in world.furniture:
            return f"That's the {world.furniture[target].kind}."
        if target in world.doors:
            return "That's a door."
        if target in world.mirrors:
            return "That's the mirror."
        if target in world.windows:
            return "That's a window."
        return "Hm? What is it?"

    # --------------------------------------------------------------- answers --
    def grounded(self, person, asker, text: str) -> Optional[str]:
        """Answers that must come from beliefs: where, what is inside, who, when; and
        what they are, which is the owner's to answer. Where it lives, what day it is
        (and why) and the season come from the world's locale and date, as the realistic
        world's say them (``world/household_days.py``)."""
        nature = getattr(person.world, "nature", None)
        if nature is not None and nature.asks(text):
            return nature.deflection
        told = household_days.answer(person.world, text)
        if told is not None:
            return told
        known = household_life.answer(person, asker, text)    # dinner, what happened: theirs to know
        if known is not None:
            return known
        words = _words(text)
        joined = " ".join(words)
        me = person.agent
        world = person.world
        thing = self.thing_in(person, words)
        # second order: "where does Tobias think the ball is?", "where will Tobias look for it?"
        match = re.search(r"where (?:does|do|would|will) (\w+) (?:think|believe|look)", joined)
        if match and thing:
            other = self.agent_in(person, [match.group(1)])
            if other is None:
                return "I don't know who that is."
            kind = self.kind(person, thing)
            if other.id == me.id:
                belief = person.where_is(thing)
                return (f"I think the {kind} is {self.place_words(person, belief)}." if belief
                        else f"I don't know where the {kind} is.")
            belief = person.thinks_where(other.name, thing)
            if belief is None:
                return f"I don't know where {other.name} thinks the {kind} is."
            return f"{other.name} thinks the {kind} is {self.place_words(person, belief)}."
        if re.search(r"what(?:'s| is| are)? (?:in|inside)\b", joined) or "contain" in joined:
            container = thing
            if container is None:
                return None
            kinds = person.believed_inside(container)
            label = world.things[container].label if container in world.things else ""
            ckind = self.kind(person, container)
            if not kinds:
                return "Nothing, I think." if kinds == [] else f"I don't know what's in the {ckind}."
            told_by_label = label and kinds == [label]
            listing = " and ".join(kinds)
            if told_by_label:
                return f"{listing.capitalize()}. It says so on the {ckind}."
            return f"There {'are' if listing.endswith('s') else 'is'} {listing} in the {ckind}."
        if "where" in words or "seen" in words or "find" in words:
            if thing:
                kind = self.kind(person, thing)
                if thing in world.furniture:
                    furn = world.furniture[thing]
                    zone = world.place.zone_at(*furn.center)
                    return f"The {kind} is in the {zone}." if zone != "garden" else f"The {kind} is in the garden."
                belief = person.where_is(thing)
                if belief is None:
                    return f"I don't know where the {kind} is."
                hedge = "I think the" if belief.source in ("assumed", "told") else "The"
                return f"{hedge} {kind} is {self.place_words(person, belief)}."
            if re.search(r"where (?:are|r) you", joined):
                return f"I'm in the {world.place.zone_at(me.x, me.y)}."
            if re.search(r"where am i", joined) and asker is not None:
                return f"You're in the {world.place.zone_at(asker.x, asker.y)}."
        if re.search(r"who are you|what(?:'s| is) your name", joined):
            if asker is not None:
                person.introduced.add(asker.id)
            return f"I'm {me.name}."
        if re.search(r"who am i|what(?:'s| is) my name|do you know me", joined):
            if asker is not None and asker.id in me.known:
                return f"You're {asker.name}."
            return "I don't know your name yet."
        if re.search(r"who is (\w+)", joined):
            other = self.agent_in(person, words)
            if other is not None and other.id != me.id:
                return f"{other.name}? {other.name} lives here with us." if other.kind != "visitor" \
                    else f"{other.name} is visiting."
        if "time" in words and ("what" in words or "what's" in words):
            return f"It's {self.time_words(world.clock)}."
        return None

    @staticmethod
    def time_words(clock: float) -> str:
        """The clock (hours) in words, to the hour from a quarter to it: "about 3 o'clock in
        the afternoon"."""
        hour = int(clock + 0.25) % 24
        twelve = hour % 12 or 12
        part = ("at night" if hour < 5 or hour >= 22 else "in the morning" if hour < 12
                else "in the afternoon" if hour < 17 else "in the evening")
        return f"about {twelve} o'clock {part}"

    def answer(self, person, asker, text: str) -> str:
        """A reply to anything, always (used by ``World.ask`` for measures)."""
        reply = self.reply(person, asker, text)
        return reply if reply else "Hmm."

    def reply(self, person, speaker, text: str) -> Optional[str]:
        """A reply to ``text`` from ``speaker``: the grounded answer when there is one, else
        small talk. Whether they answer at all was decided before (``world/conversation.py``)."""
        grounded = self.grounded(person, speaker, text)
        if grounded is not None:
            return grounded
        return self.chat(person, speaker, text)

    def chat(self, person, speaker, text: str) -> Optional[str]:
        """Small talk: taking in where something is when told ("the ball is in the box"),
        greetings, how they are, thanks, goodbyes, what they are doing, food, the cold,
        tiredness, what is pointed at and a name someone gives; else a word of their own, of
        the day or of the season."""
        words = _words(text)
        joined = " ".join(words)
        me = person.agent
        world = person.world
        name = speaker.name if speaker is not None and speaker.id in me.known else ""
        told = re.search(r"(?:the|my|your) (\w+) (?:is|are) (in|on|inside) (?:the|my|your) (\w+)", joined)
        if told:
            thing = self.thing_in(person, [told.group(1)])
            where = self.thing_in(person, [told.group(3)])
            if thing and where:
                person.tell(thing, where)
                return "Oh, is it? Thank you, I'll remember that."
        if re.search(r"\b(hello|hi|hey|morning|evening|afternoon|hiya)\b", joined):
            line = f"Hello{', ' + name if name else ''}!"
            if speaker is not None and speaker.id not in person.introduced:
                person.introduced.add(speaker.id)
                line += f" I'm {me.name}."
            return line
        if re.search(r"how are you", joined):
            return person.rng.choice(["I'm well, thank you. And you?", "Not bad at all. How are you?",
                                      "A little tired, but happy. And you?"])
        if "thank" in joined or "thanks" in words:
            return "You're welcome."
        if re.search(r"\b(bye|goodbye|good night|goodnight)\b", joined):
            return "Good night. Sleep well." if world.clock >= 19 or world.clock < 5 else "Goodbye!"
        if re.search(r"what are you doing", joined):
            return f"I'm {self.activity(person)}."
        if re.search(r"\b(hungry|food|eat)\b", joined):
            for food in ("bread", "apple"):
                belief = person.where_is(food)
                if belief is not None:
                    return f"There's {_a(food)} {self.place_words(person, belief)}, I think."
            return "I think the food is all gone. I'll bring more tomorrow morning."
        if re.search(r"\b(cold|freezing|chilly)\b", joined):
            lit = any(f.lit for f in world.furniture.values() if f.fire)
            return "Come and sit by the fire, it's warm." if lit else "The fire's out. The bed is warm, though."
        if re.search(r"\b(tired|sleepy)\b", joined):
            return "Your bed is in the bedroom. Sleep is good for you."
        if re.search(r"what is (?:this|that)|what's (?:this|that)", joined):
            if speaker is not None and speaker.gesture == "point" and speaker.gesture_target:
                return self.name_of(person, speaker, speaker.gesture_target)
            return "What do you mean? Point at it."
        name = introduced_name(text)
        others = {a.name.lower() for a in world.agents.values() if speaker is None or a.id != speaker.id}
        if name and speaker is not None and name.lower() not in others:   # not an echo of someone's name
            return f"Nice to meet you, {name}."
        thing = self.thing_in(person, words)
        if thing and len(words) <= 3:
            return f"Yes, the {self.kind(person, thing)}."
        if text.strip().endswith("?"):
            return "Hmm, I'm not sure."
        return person.rng.choice(["Mm-hm.", "I see.", "Oh, really?", "Is that so?", "Tell me more."]
                                 + list(person.character.small_talk)
                                 + household_days.talk(getattr(world, "household", None) or {},
                                                       household_days.date_of(world),
                                                       household_days.locale_of(world)))

    @staticmethod
    def activity(person) -> str:
        """What they are doing, in words: their plan's ``doing`` in the household file, else
        the words for one of the designed house's plans, else "nothing much"."""
        plan = getattr(person.world, "household", {}).get("plans", {}).get(person.doing)
        if isinstance(plan, dict) and plan.get("doing"):
            return str(plan["doing"])
        if str(person.doing).startswith("goal:"):
            return "busy"
        return {
            "read": "reading my book", "garden": "working in the garden", "lunch": "having lunch",
            "light_fire": "keeping the fire going", "evening": "tidying the kitchen",
            "marit_morning": "putting the bread away", "tobias_home": "playing with my ball",
            "tobias_living": "resting", "ingrid_visit": "visiting", "ingrid_afternoon": "having coffee",
            "scripted": "busy", "idle": "nothing much",
        }.get(person.doing, "nothing much")


class LLMMind(TemplateMind):
    """Open conversation through a language model; templates for everything grounded.

    ``url``: an OpenAI-compatible chat completions endpoint (e.g.
    ``http://host:8000/v1/chat/completions``); ``call``: or any callable taking the
    chat messages and returning the reply text. ``api_key``, if the endpoint needs one.
    """

    def __init__(self, url: Optional[str] = None, model: str = "local", api_key: Optional[str] = None,
                 call: Optional[Callable[[List[Dict[str, str]]], str]] = None, timeout: float = 20.0,
                 max_tokens: int = 80):
        if url is None and call is None:
            raise ValueError("an LLM mind needs a url or a callable")
        if url is not None:
            from .home_network import check_url
            check_url(url, "people's model endpoint")        # nothing leaves the house
        self.url, self.model, self.api_key = url, model, api_key
        self.call, self.timeout, self.max_tokens = call, timeout, max_tokens
        self._ready: Dict[str, "queue.Queue[str]"] = {}
        self.failures = 0

    def prompt(self, person, speaker, text: str) -> List[Dict[str, str]]:
        """The chat messages for the model: a system line saying who they are, the day, what
        they are doing, the time, what they believe (never the world's truth) and the honesty
        rule; then the last eight lines said, and ``text`` from its speaker."""
        world = person.world
        beliefs = []
        for thing_id, belief in sorted(person.beliefs.items()):
            if belief.where is not None:
                beliefs.append(f"the {self.kind(person, thing_id)} is {self.place_words(person, belief)}")
        lines = [f"{s}: {t}" for _, s, t in list(world.transcript)[-8:]]
        rule = getattr(getattr(world, "nature", None), "rule", "")
        today = household_days.context(household_days.date_of(world), household_days.locale_of(world))
        system = (
            f"You are {person.agent.name}, a person in a small house with a garden. {today} You are "
            f"{self.activity(person)}. It is {self.time_words(world.clock)}. As far as you know: "
            + "; ".join(beliefs) + ". Answer in one or two short, warm, plain sentences. Never "
            "claim to know where something is beyond what you believe. " + rule)
        who = speaker.name if speaker is not None and speaker.id in person.agent.known else "someone"
        return [{"role": "system", "content": system},
                {"role": "user", "content": "Recent talk:\n" + "\n".join(lines) + f"\n{who} says: {text}"}]

    def _complete(self, messages: List[Dict[str, str]]) -> str:
        """The model's reply to ``messages``: the callable's, else one request to the endpoint
        (no proxies, no redirects: it stays on the home network). Raises on any failure."""
        if self.call is not None:
            return str(self.call(messages)).strip()
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                           "temperature": 0.7}).encode()
        from .home_network import opener

        request = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        with opener().open(request, timeout=self.timeout) as response:   # no proxies, no redirects
            data = json.loads(response.read())
        return data["choices"][0]["message"]["content"].strip()

    def reply(self, person, speaker, text: str) -> Optional[str]:
        """A grounded answer at once when the question has one. Otherwise None now: the model
        is asked on a thread and its reply comes later through ``poll`` (the template's line
        instead when the request fails, counted in ``failures``)."""
        grounded = self.grounded(person, speaker, text)
        if grounded is not None:
            return grounded
        messages = self.prompt(person, speaker, text)
        fallback = TemplateMind.chat(self, person, speaker, text)
        box = self._ready.setdefault(person.agent.id, queue.Queue())

        def work() -> None:
            try:
                answer = self._complete(messages)
                box.put(answer or fallback or "Mm.")
            except Exception:                        # any failure: the template's line
                self.failures += 1
                if fallback:
                    box.put(fallback)

        threading.Thread(target=work, daemon=True).start()
        return None

    def poll(self, person) -> List[str]:
        """The replies for ``person`` that have come since the last poll, each passed through
        the honesty rule (``world/nature.py``)."""
        box = self._ready.get(person.agent.id)
        out = []
        nature = getattr(person.world, "nature", None)
        while box is not None and not box.empty():
            line = box.get_nowait()
            if nature is not None:
                line, _ = nature.guard(line, person.agent.name)     # never human, never a model
            out.append(line)
        return out
