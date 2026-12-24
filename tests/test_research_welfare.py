"""Welfare: rules over the entity's state fire when its state stays bad, never on a
single noisy sample, raise alerts the page can read, and end research sessions only
when configured to. Synthetic state streams, one row a second unless said otherwise."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from brain.research import record as rec
from brain.research import welfare as wf


class Clock:
    def __init__(self, t: float = 1_800_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def monitor(**overrides) -> wf.WelfareMonitor:
    config = wf.load_config(None)
    for rule, values in overrides.items():
        config["rules"][rule].update(values)
    return wf.WelfareMonitor(config, log=lambda text: None)


def feed(m: wf.WelfareMonitor, values, start: float = 0.0, every: float = 1.0, session=None):
    """Feed state rows; returns the times at which alerts were raised, by rule."""
    fired = []
    t = start
    for data in values:
        before = len(m.alerts)
        m.observe({"kind": "state", "t": t, "data": data, "session": session, "seq": 0})
        fired += [(a["rule"], t) for a in list(m.alerts)[before:]]
        t += every
    return fired


def pain(*values):
    return [{"interoception": {"pain": v}} for v in values]


# ------------------------------------------------------------------ sustained pain
def test_sustained_pain_fires_once_then_again_only_after_it_clears_and_cools_down():
    m = monitor()
    fired = feed(m, pain(*[0.0] * 10, *[0.7] * 100))
    assert fired == [("pain", 40.0)], "30 s after it began, once"
    alert = m.newest()[-1]
    assert alert["channel"] == "pain" and alert["value"] == 0.7 and alert["threshold"] == 0.6
    assert alert["seconds"] == 30.0 and "pain at or above 0.60" in alert["message"]
    assert alert["action"] == "alert"                           # no session was open

    # Cleared, then back: not before the cooldown (300 s after the first), then once.
    fired = feed(m, pain(*[0.2] * 5, *[0.7] * 400), start=110.0)
    assert fired == [("pain", 340.0)]


def test_single_spikes_noise_and_gaps_do_not_fire():
    spikes = [0.95 if i % 20 == 0 else 0.0 for i in range(600)]
    assert feed(monitor(), pain(*spikes)) == []
    flicker = [0.7 if i % 2 else 0.45 for i in range(300)]       # half the time: too few hits
    assert feed(monitor(), pain(*flicker)) == []
    m = monitor()                                                # 20 s, a 2-minute gap, 20 s
    assert feed(m, pain(*[0.7] * 20)) + feed(m, pain(*[0.7] * 20), start=140.0) == []
    assert feed(monitor(), pain(*[0.0] * 600)) == []


def test_hysteresis_a_dip_into_the_dead_band_does_not_restart_the_run_a_clear_one_does():
    dip = [0.7] * 15 + [0.5] + [0.7] * 30
    assert feed(monitor(), pain(*dip)) == [("pain", 30.0)]
    clear = [0.7] * 15 + [0.3] + [0.7] * 40
    assert feed(monitor(), pain(*clear)) == [("pain", 46.0)]


# ------------------------------------------------------------------ health, distress, disturbance
def test_health_falling_and_health_low():
    falling = [1.0] * 60 + list(np.linspace(1.0, 0.7, 120)) + [0.7] * 60
    fired = feed(monitor(), [{"interoception": {"health": float(h)}} for h in falling])
    assert [rule for rule, _ in fired] == ["health_falling"]
    noisy = [{"interoception": {"health": 0.3 if i == 50 else 1.0}} for i in range(200)]
    assert feed(monitor(), noisy) == [], "one bad sample is not a fall"
    low = [{"health": 0.35}] * 40
    assert [rule for rule, _ in feed(monitor(), low)] == ["health_low"]


def test_distress_needs_negative_valence_with_high_arousal_held_for_a_minute():
    upset = [{"valence": -0.8, "arousal": 0.9}] * 90
    assert feed(monitor(), upset) == [("distress", 60.0)]
    sad_and_calm = [{"valence": -0.8, "arousal": 0.2}] * 200
    assert feed(monitor(), sad_and_calm) == []
    brief = [{"valence": -0.8, "arousal": 0.9}] * 30 + [{"valence": 0.1, "arousal": 0.3}] * 100
    assert feed(monitor(), brief) == []
    inside = [{"interoception": {"valence": -0.9, "arousal": 0.95}}] * 70     # where else it may be
    assert [rule for rule, _ in feed(monitor(), inside)] == ["distress"]


def test_disturbance_held():
    assert feed(monitor(), [{"disturbance": 0.9}] * 40) == [("disturbance", 30.0)]
    assert feed(monitor(), [{"disturbance": 0.9}] * 20 + [{"disturbance": 0.1}] * 100) == []


# ------------------------------------------------------------------ a session worsening
def test_a_session_whose_state_worsens_steadily_and_only_that():
    rng = np.random.default_rng(0)
    rising = [{"interoception": {"pain": float(min(0.55, max(0.0, 0.5 * i / 600 + rng.normal(0, 0.03))))}}
              for i in range(600)]
    fired = feed(monitor(), rising, session="s-1")
    assert [rule for rule, _ in fired] == ["worsening"], "below the pain threshold, but rising"
    assert 300.0 <= fired[0][1] <= 600.0
    assert feed(monitor(), rising, session=None) == [], "outside a session it is not a session's"
    flat = [{"interoception": {"pain": float(abs(rng.normal(0.2, 0.05)))}} for _ in range(600)]
    assert feed(monitor(), flat, session="s-1") == []
    vee = [{"interoception": {"pain": 0.4 * abs(i - 300) / 300}} for i in range(600)]
    assert feed(monitor(), vee, session="s-1") == [], "worse then better is not steadily worse"
    m = monitor()
    once = feed(m, rising, session="s-1") + feed(m, rising, start=600.0, session="s-1")
    assert len(once) == 1, "once per session"


# ------------------------------------------------------------------ attached to a record
def _session_and_pain(tmp_path, config_text=None, seconds=40):
    clock = Clock()
    if config_text is not None:
        (tmp_path / "welfare.toml").write_text(config_text)
    record = rec.ResearchRecord(tmp_path, clock=clock, provenance_of={})
    m = wf.attach(record, log=lambda text: None)
    sid = record.begin("Visit", participants=[{"name": "Anna", "role": "researcher"}])
    other = record.begin("Overlapping observation")
    for _ in range(seconds):
        clock.t += 1.0
        record.event("state", {"interoception": {"pain": 0.8}, "valence": 0.0}, who="entity")
    return record, m, sid, other


def test_an_alert_is_a_row_in_memory_and_on_disk_and_sessions_stay_open_unless_configured(tmp_path):
    record, m, sid, other = _session_and_pain(tmp_path, "[rules.pain]\nend_sessions = false\n")
    try:
        assert set(record.open_sessions) == {sid, other}
        assert record.listeners == [m.observe] and wf.current() is m
    finally:
        record.close()
    rows = [r for r in rec.rows(tmp_path, kinds=["welfare"])]
    assert len(rows) == 1 and rows[0]["data"]["rule"] == "pain" and rows[0]["data"]["action"] == "alert"
    assert sorted(rows[0]["data"]["sessions"]) == sorted([sid, other])
    assert m.newest(5)[-1]["seq"] == rows[0]["seq"]
    kept = wf.read_alerts(tmp_path)
    assert len(kept) == 1 and kept[0]["message"] == rows[0]["data"]["message"]
    assert rec.verify(tmp_path).ok


def test_with_the_defaults_sustained_pain_ends_the_open_sessions(tmp_path):
    record, m, sid, other = _session_and_pain(tmp_path)
    record.close()
    welfare = next(rec.rows(tmp_path, kinds=["welfare"]))
    assert welfare["data"]["action"] == "end_sessions"
    for s in (sid, other):
        info = rec.session_info(tmp_path, s)
        assert info["ended"] and info["end_reason"] == "welfare"
    ends = list(rec.rows(tmp_path, kinds=["session.end"]))
    assert [e["data"]["reason"] for e in ends] == ["welfare", "welfare"]
    assert ends[0]["seq"] > welfare["seq"]
    assert rec.verify(tmp_path).ok


def test_a_worsening_session_ends_only_itself_when_configured(tmp_path):
    clock = Clock()
    (tmp_path / "welfare.toml").write_text("[rules.worsening]\nend_sessions = true\n")
    record = rec.ResearchRecord(tmp_path, clock=clock, provenance_of={})
    wf.attach(record, log=lambda text: None)
    first = record.begin("First")
    for i in range(400):
        clock.t += 1.0
        if i == 200:
            second = record.begin("Second, joined late")
        record.event("state", {"interoception": {"pain": 0.5 * i / 400}}, who="entity")
    assert first not in record.open_sessions and second in record.open_sessions
    record.close()
    assert rec.session_info(tmp_path, first)["end_reason"] == "welfare"


def test_a_rule_that_breaks_is_noted_and_the_others_keep_watching(tmp_path, monkeypatch):
    clock = Clock()
    record = rec.ResearchRecord(tmp_path, clock=clock, provenance_of={})
    m = wf.attach(record, log=lambda text: None)

    def broken(self, t, data, sessions):
        raise ZeroDivisionError("bad")
    monkeypatch.setattr(wf.Falling, "update", broken)
    for _ in range(40):
        clock.t += 1.0
        record.event("state", {"interoception": {"pain": 0.9, "health": 1.0}}, who="entity")
    assert m.observe in record.listeners and "health_falling" in m.errors
    record.close()
    notes = [r["data"]["text"] for r in rec.rows(tmp_path, kinds=["note"])]
    assert notes == ["welfare rule health_falling stopped after an error: ZeroDivisionError: bad"]
    assert [r["data"]["rule"] for r in rec.rows(tmp_path, kinds=["welfare"])] == ["pain"]


# ------------------------------------------------------------------ configuration
def test_the_written_defaults_are_the_defaults_and_mistakes_are_said_plainly(tmp_path):
    path = tmp_path / "welfare.toml"
    assert wf.write_default_config(path) and not wf.write_default_config(path)
    assert wf.load_config(path) == wf.load_config(None)
    text = path.read_text()
    assert "[rules.pain]" in text and "end_sessions = true" in text and "Sustained pain" in text
    for bad, words in (("[rules.pain]\nabove = \"high\"\n", "must be a number"),
                       ("[rules.pain]\nloudness = 3\n", "does not take loudness"),
                       ("[rules.hunger]\nchannel = \"hunger\"\n", "kind must be one of"),
                       ("verbose = true\n", "unknown setting"),
                       ("[rules.pain\n", "welfare.toml")):
        path.write_text(bad)
        with pytest.raises(ValueError, match=words):
            wf.load_config(path)
    path.write_text("[rules.hunger]\nkind = \"above\"\nchannel = \"hunger\"\nabove = 0.9\nclear = 0.5\n")
    m = wf.WelfareMonitor(wf.load_config(path), log=lambda text: None)
    assert [r for r, _ in feed(m, [{"needs": {"hunger": 0.95}}] * 40)] == ["hunger"]
    path.write_text("enabled = false\n")
    record = rec.ResearchRecord(tmp_path, clock=Clock(), provenance_of={})
    try:
        assert not wf.attach(record).enabled and record.listeners == []
    finally:
        record.close()


def test_replay_shows_what_a_configuration_would_have_raised_and_writes_nothing(tmp_path):
    clock = Clock()
    with rec.ResearchRecord(tmp_path, clock=clock, provenance_of={}) as record:
        for _ in range(50):
            clock.t += 1.0
            record.event("state", {"disturbance": 0.95}, who="entity")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    alerts = wf.replay(tmp_path)
    assert [a["rule"] for a in alerts] == ["disturbance"] and alerts[0]["seq"] is None
    config = wf.load_config(None)
    config["rules"]["disturbance"]["seconds"] = 60.0
    assert wf.replay(tmp_path, config) == []
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert wf.main(["--root", str(tmp_path), "replay"]) == 0
