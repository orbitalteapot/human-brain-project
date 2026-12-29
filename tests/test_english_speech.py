"""Inherited speech in English letters only (``brain/regions/donor.py``)."""

import torch

from brain.regions import donor


def test_which_tokens_are_english_letters():
    for token in ("Ġthe", "Hello", "Ċ", "'s", "<|im_end|>", "42", None):
        assert donor.in_english_letters(token)
    for token in ("ä½łå¥½", "Ã©", "Ð¡", "Ģ", "你好", "вет"):
        assert not donor.in_english_letters(token)


def test_other_scripts_are_never_said(monkeypatch):
    monkeypatch.setattr(donor, "_token_strings", lambda cfg: (["Ġhi", "ä½łå¥½", None, "Ð¡"], "full"))
    speech = donor.GraftedSpeech.__new__(donor.GraftedSpeech)
    torch.nn.Module.__init__(speech)
    speech.cfg = None
    step = speech._speakable(torch.tensor([[1.0, 9.0, 0.5, 8.0]]))
    assert step.argmax(-1).item() == 0 and torch.isinf(step[0, [1, 3]]).all()
    speech.english_only = False
    assert speech._speakable(torch.tensor([[1.0, 9.0, 0.5, 8.0]])).argmax(-1).item() == 1
    assert not speech.state_dict()                       # nothing new in a checkpoint
