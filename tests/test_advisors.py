"""Which aux brain the self asks is learned from what each answer did to it.

Several small models can be consultants — aux brains on phones and spare PCs. The self
chooses among them the way it chooses whether to consult at all: by the measured change
in its own confidence, per domain. These tests drive that rule with answers whose
effect on confidence is controlled, so they check the learning rather than the noise of
an untrained brain.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mind_round2 import favour, make_mind, tiny  # noqa: E402,F401

from brain.agency.mind import Advisors, Instruments  # noqa: E402


class AuxBrain:
    """A text-native small model, as llama.cpp or Ollama would serve it."""

    def __init__(self, name, answer):
        self.name, self.answer, self.asked = name, answer, 0

    def complete(self, prompt, max_new_tokens=128, temperature=0.4, top_p=0.9):
        self.asked += 1
        return self.answer


def test_an_untried_advisor_is_tried_before_any_is_preferred():
    advisors = Advisors()
    advisors.credit("phone", "general", 0.3)
    assert advisors.choose(["phone", "pc"], "general") == "pc"


def test_the_helpful_advisor_wins_and_domains_are_separate():
    advisors = Advisors()
    for _ in range(5):
        advisors.credit("phone", "general", -0.05)
        advisors.credit("pc", "general", 0.20)
        advisors.credit("phone", "spelling", 0.30)
        advisors.credit("pc", "spelling", 0.01)
    assert advisors.choose(["phone", "pc"], "general", explore=False) == "pc"
    assert advisors.choose(["phone", "pc"], "spelling", explore=False) == "phone"
    generator = torch.Generator().manual_seed(0)
    picks = [advisors.choose(["phone", "pc"], "general", temperature=1.0, generator=generator)
             for _ in range(400)]
    assert picks.count("pc") > picks.count("phone")        # explores, but leans to help


def test_standings_survive_a_save():
    advisors = Advisors()
    advisors.credit("phone", "general", 0.1)
    again = Advisors()
    again.load_state(advisors.state())
    assert again.standing("phone", "general").asked == 1
    assert "phone" in again.describe()


def test_a_text_native_aux_brain_needs_no_tokenizer():
    phone = AuxBrain("phone", "Oslo.")
    instruments = Instruments(consultants={"phone": phone})
    reply = instruments.consult("capital of norway?", who="phone")
    assert reply == {"who": "phone", "answer": "Oslo."}
    assert instruments.log[-1]["purpose"] == "consult" and instruments.log[-1]["who"] == "phone"


def test_the_self_learns_which_aux_brain_helps(tiny, monkeypatch):
    helpful, unhelpful = AuxBrain("pc", "a clear answer"), AuxBrain("phone", "noise")
    mind = make_mind(tiny, instruments=Instruments(consultants={"phone": unhelpful, "pc": helpful}))
    mind.explore = False
    favour(mind, consult=6.0, attend=-6.0, ask=-6.0, use_tool=-6.0, replay=-6.0, report=-6.0)

    # Confidence rises after the helpful advisor's answer is perceived, not otherwise.
    state = {"lift": False}
    original = mind._perceive

    def perceive(text):
        original(text)
        state["lift"] = text == helpful.answer

    monkeypatch.setattr(mind, "_perceive", perceive)
    monkeypatch.setattr(mind, "confidence", lambda: 0.75 if state["lift"] else 0.40)

    for _ in range(6):
        state["lift"] = False
        mind.turn("what is happening?")
    consults = [d for d in mind.decisions if d.action == "consult"]
    assert {d.instrument for d in consults} == {"phone", "pc"}      # both were tried
    # Standings are per domain: when it starts working on a goal, each advisor is tried
    # once there too. Within every domain, once both have been tried, it asks the one
    # whose answers helped — every time.
    by_domain = {}
    for decision in consults:
        by_domain.setdefault(decision.goal, []).append(decision.instrument)
    for domain, asked in by_domain.items():
        assert sorted(asked[:2]) == ["pc", "phone"], (domain, asked)
        assert set(asked[2:]) <= {"pc"}, (domain, asked)
    assert sum(len(a) - 2 for a in by_domain.values()) >= 3     # and it had the chance
    standing = mind.advisors.standing("pc", mind._advice_domain())
    assert standing.gain > mind.advisors.standing("phone", mind._advice_domain()).gain


def test_what_it_learned_about_its_advisors_is_kept(tiny, tmp_path):
    mind = make_mind(tiny, instruments=Instruments(consultants={"phone": AuxBrain("phone", "x")}))
    mind.advisors.credit("phone", "general", 0.25)
    path = mind.save(tmp_path / "brain.pt.mind.pt")
    later = make_mind(tiny, instruments=Instruments(consultants={"phone": AuxBrain("phone", "x")}))
    later.load(path)
    assert later.advisors.standing("phone", "general").gain == 0.25
