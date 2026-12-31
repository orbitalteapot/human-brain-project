"""``live.py --autonomous``: what the being does when nobody speaks, on the path live.py runs.

The flag used to set ``session.autonomy``, which nothing read: the loop's methods were
never called and the docs described it as working. Now ``live.py`` builds the loop on the
conversation's own session and ``drive`` runs its ``unprompted`` moments on the page
server's event loop while nobody speaks. Checked here on a tiny untrained brain: a moment
goes through the session (one trace), curiosity hears its surprise and credits the action
before it, a chosen read reads the library a passage at a time, a question waits on the
page until someone speaks, sleep pressure rests it, its curiosity is saved, and the page
server runs the moments by itself and shows them.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import pytest
import torch

from brain.autonomy import AutonomyLoop, drive
from brain.brain import Brain
from brain.config import Config
from brain.interface import InteractionSession
from brain.library import Library
from brain.memory import MindState
from brain.regions.basal_ganglia import ACTIONS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96, modalities="text",
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", episodic_capacity=200,
    )


def _live(tiny, tmp_path, books: bool = True, **options):
    torch.manual_seed(0)
    model = Brain(tiny).eval()
    state = MindState()
    session = InteractionSession(model, tiny, torch.device("cpu"), state=state, ear_backend="learned",
                                 state_path=tmp_path / "mind.state")
    library = None
    if books:
        (tmp_path / "books").mkdir()
        # Longer than a few chunks: the untrained policy's own first choice may be to read too.
        (tmp_path / "books" / "moss.txt").write_text("Moss grows on the north side of old trees. " * 600)
        library = Library(tmp_path / "books")
    loop = AutonomyLoop(model, tiny, torch.device("cpu"), state=state, library=library,
                        segmenter=session.segmenter, curiosity=session.curiosity, **options)
    session.autonomy = loop
    return session, loop


def _choose(loop, action):
    """The policy's choice, fixed: a test of what each choice does, not of the policy."""
    def decide(outputs):
        from brain.autonomy.loop import Decision

        target = next(iter(loop.library.documents)) if action == "read" and loop.library else ""
        loop.last_decision = Decision(action, target)
        return loop.last_decision
    loop.decide = decide


def test_an_unprompted_moment_goes_through_the_session_and_does_what_it_chose(tiny, tmp_path):
    session, loop = _live(tiny, tmp_path)
    steps, heard = session.state.steps, len(session.segmenter.history)
    done = loop.unprompted(session)
    assert session.state.steps == steps + 1                  # the conversation's own trace
    assert len(session.segmenter.history) == heard + 1       # its segmenter hears each moment once
    assert done["action"] in ACTIONS and loop.awake_steps == 1
    assert done["action"] not in ("consult", "use_tool", "think")    # what it cannot carry out
    _choose(loop, "read")
    done = loop.unprompted(session)
    assert done["read"]["name"] == "moss.txt" and loop.passages and loop.reading == "moss.txt"
    passage = loop.passages[0]
    _choose(loop, "attend")
    loop.unprompted(session)                                 # it perceives what it read ...
    assert loop.last_heard == passage
    assert "moss.txt" in loop.library.curiosity.state()["streams"]   # ... and the library hears how hard it was
    # Each action is credited with the surprise of the moment after it.
    assert any(k.startswith("action:read") for k in loop.curiosity.state()["streams"])


def test_a_question_waits_on_the_page_until_someone_speaks(tiny, tmp_path):
    session, loop = _live(tiny, tmp_path)
    _choose(loop, "ask")
    loop.unprompted(session)
    question = loop.pending_question
    # Its own words, or nothing: no ready-made question is written for it.
    assert question is not None and "not sure I understand" not in question
    assert "Can you say more" not in question
    assert session.summary()["autonomy"]["pending_question"] == question       # /api/state shows it
    loop.unprompted(session)
    assert loop.pending_question == question                 # asked once, not again and again
    session.state.remember_turn("you", "moss is a small plant", time.time())
    _choose(loop, "attend")
    loop.unprompted(session)
    assert loop.pending_question is None


def test_sleep_pressure_rests_it_and_its_curiosity_is_saved(tiny, tmp_path):
    session, loop = _live(tiny, tmp_path, sleep_after=3)
    rested = [loop.unprompted(session).get("slept") for _ in range(3)]
    assert rested[:2] == [None, None] and rested[2]["rested_after"] == 3
    assert loop.awake_steps == 0 and session.state.sleep_cycles == 1
    loop.checkpoint_state(tmp_path / "mind.state")
    saved = MindState.load(tmp_path / "mind.state")
    assert saved.curiosity and "world" in saved.curiosity["streams"]
    assert saved.sleep_cycles == 1


def test_the_page_server_runs_its_moments_while_nobody_speaks(tiny, tmp_path):
    from fastapi.testclient import TestClient

    from brain.interface import create_app

    session, loop = _live(tiny, tmp_path, books=False)
    app = drive(create_app(session=session, mode="live", page_token="t" * 48), loop, session,
                every=0.05, quiet=0.0)
    with TestClient(app, headers={"Authorization": "Bearer " + "t" * 48}) as client:
        deadline = time.monotonic() + 30
        while loop.awake_steps < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        state = client.get("/api/state").json()
    assert loop.awake_steps >= 2 and state["autonomy"]["decision"]["action"] in ACTIONS
    steps = loop.awake_steps
    time.sleep(0.3)
    assert loop.awake_steps == steps                         # it stops with the server


def test_live_py_wires_its_autonomy_to_the_page_and_its_saves():
    """live.py --autonomous: the loop on the session, driven by the page it serves, saved with it."""
    source = (ROOT / "live.py").read_text(encoding="utf-8")
    assert "session.autonomy = AutonomyLoop(" in source and "curiosity=session.curiosity" in source
    assert "drive(app, session.autonomy, session" in source
    assert "session.autonomy.checkpoint_state(args.state)" in source
    # The methods the flag once left unused are all on that path now, or gone.
    from brain.autonomy import consolidate, loop

    assert not hasattr(consolidate, "Consolidator")
    unprompted = json.dumps(loop.AutonomyLoop.unprompted.__code__.co_names)
    for used in ("observe_surprise", "decide", "should_sleep", "sleep"):
        assert used in unprompted, used
