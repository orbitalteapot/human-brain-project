"""Defects found by reviewing the life's code (its body, agency and memory, the entry points
and scripts/): each test fails without its fix.

* a person met just before a crash keeps an id no one else is given after it
  (``PeopleMemory``: the ids it has given are kept the moment one is given);
* the same words said again within half a minute are kept again where only one way brings
  them, and a line brought both by the world and by the turn that answers it, once
  (``LifeMemory.heard``, ``LifeMemory.said``), and a line it was not sure it heard once,
  marked unclear; and its moments' summaries are found after every way its brain grows
  (none changes the width they are kept by: checked, nothing to carry across); and its diary
  and recollections keep the house's clock, as its night does (``diary.house_wall``);
* its life memory keeps the last line of what it did lately, not of every page it ever read
  (``LifeMemory._media``), and what it keeps of each thing it saw is bounded where a world
  never gives an id twice (``LifeMemory._things``, ``Perceiver._measured``);
* someone who says, or is said to be, a person it knows (its owner above all) is taken for
  them only when what it perceives of them agrees, and nothing of theirs joins that person
  otherwise (``PeopleMemory``: ``identify``, ``perceive``, ``introduce``);
* a life restarted in a container, where it gets the same process id as the life before it,
  sweeps that life's day frames (``brain/embodiment/life.py``: ``sweep_day_frames``);
* the activity chooser keeps its newest choices, not every one its life made
  (``ActivityChooser.choices``), and counts the words it meets within a bound
  (``ActivityChooser.vocabulary``);
* the toolbox keeps the newest results of its calls, not every one its life made
  (``ToolBox.history``), and a save of its tools cut short keeps the approvals it had
  (``ToolBox.save_authored``);
* an enrolment is refused while the life lives on that memory (``scripts/enrol_owner.py``);
* its computer counts the words it meets within a bound (``Computer.vocabulary``);
* an unreadable record of how it improves itself is kept aside and said, with any change to
  its code that was waiting to be measured (``improve.load_improver``);
* the ordinary corpus practice and improve read never holds the journal, where no link can be
  made too (``practice.corpus_without``: a hard link, else a copy, said);
* the sleep marks what it consolidated at the end of a whole passage, never inside one a turn
  is still appending (``sleep.passage_end``);
* rows practised by day are each taken into the correctness record once, after a redaction
  mid-log too (``practice.ingest_live``: a line marker, not a byte offset), and not lost
  when the morning saves nothing (the count kept in the record, ``CorrectnessLog.taken``);
* the ``change`` action reads and offers its voice only files it may change, never a
  protected one nor one outside its repository (``Mind._change_own_code``);
* a transcription stopped mid-video leaves no sidecar to be skipped as done (``transcribe.py``);
* training saves its last checkpoint while it still holds the run lock (``train.py``);
* a measurement run stopped while writing its resume state resumes
  (``scripts/measure_awareness_at_scale.py``);
* a life whose save fails as it stops still leaves the world and closes its memory and its
  record (``live_in_world.save_and_close``, for ``live_in_world.py`` and ``run_life.py``), and
  every store is saved when one fails, the failures raised (``memory.state.save_each``).
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                   # the entry points
from test_sleep import QUICK, TOLD, journal, tiny, trainer  # noqa: E402,F401  (the sleep's fixtures)


# ------------------------------------------------------------------ people's ids
def test_a_person_met_before_a_crash_keeps_an_id_no_one_else_is_given(tmp_path):
    """The lifelog keeps every row the moment it is lived, by the people memory's id of who
    said it; the people memory was saved only at night and on a clean stop. A life that
    crashed in the day lost the people it met that day, and the next life gave their ids to
    the next people it met: Ingrid's words became Tobias's (his last conversation, what he
    said on Tuesday, and what forgetting him would erase)."""
    from brain.memory.recollection import LifeMemory

    clock = {"t": 1_767_700_000.0}
    root = tmp_path / "memory"
    life = LifeMemory(root, clock=lambda: clock["t"], block=256, lists=16)
    ingrid = life.heard("Ingrid", "I grew up by the sea.").person
    life.log.close()                       # the crash: the rows are on disk, nothing was saved

    clock["t"] += 3600.0
    again = LifeMemory(root, clock=lambda: clock["t"], block=256, lists=16)
    tobias = again.heard("Tobias", "Good morning.").person
    try:
        assert tobias.pid != ingrid.pid
        theirs = again.log.rows(again.log.postings(f"who:{tobias.pid.lower()}").tolist())
        assert [row["text"] for row in theirs] == ["Good morning."]
    finally:
        again.close()


def test_the_same_words_said_again_are_kept_again_and_a_line_by_two_ways_once(tmp_path):
    """A line said in the world reaches its life memory twice, by its observation and by the
    turn that answers it, and was kept once by dropping any line heard or said again within
    30 seconds. Where there is no world (talk.py, the page) that dropped what was really said
    again: the owner's second "yes", its second "I don't know.". A line now comes in by the turn
    as the world's only when the world brought it and no turn has claimed it yet."""
    from brain.memory.recollection import LifeMemory
    from world.api import Body, Heard, Observation

    clock = {"t": 1_767_700_000.0}
    life = LifeMemory(tmp_path / "memory", clock=lambda: clock["t"], block=256, lists=16)
    try:
        def texts(kind):
            return [r["text"] for r in life.log.rows(life.log.postings(f"k:{kind}").tolist())]

        life.heard("Marit", "yes")
        life.said("I don't know.")
        clock["t"] += 5.0
        life.heard("Marit", "yes")
        life.said("I don't know.")
        assert texts("heard") == ["yes", "yes"] and texts("said") == ["I don't know.", "I don't know."]

        # In the world: heard by its observation, then by the turn that answers it (kept once);
        # its own words said by the turn, then heard back from the world (kept once).
        clock["t"] += 60.0
        line = Heard("Tobias", "Where is the ball?", 0.0, 1.0, 1.0)
        life.observe(Observation(agent="Kit", tick=1, clock=10.0, day=0, heard=[line], body=Body()))
        life.heard("Tobias", "Where is the ball?")
        life.said("In the garden.")
        clock["t"] += 0.2
        echo = Heard("Kit", "In the garden.", 0.0, 0.0, 1.0, own=True)
        life.observe(Observation(agent="Kit", tick=2, clock=10.0, day=0, heard=[echo], body=Body()))
        assert texts("heard").count("Where is the ball?") == 1
        assert texts("said").count("In the garden.") == 1
        # Asked again, it is heard again (and its answer kept again).
        clock["t"] += 5.0
        life.observe(Observation(agent="Kit", tick=3, clock=10.0, day=0, heard=[line], body=Body()))
        life.heard("Tobias", "Where is the ball?")
        life.said("In the garden.")
        clock["t"] += 0.2
        life.observe(Observation(agent="Kit", tick=4, clock=10.0, day=0, heard=[echo], body=Body()))
        assert texts("heard").count("Where is the ball?") == 2
        assert texts("said").count("In the garden.") == 2
    finally:
        life.close()


def test_a_line_it_was_not_sure_it_heard_is_kept_once_marked_unclear(tmp_path):
    """The world brings a line its speech host was unsure of, and the life's turn answers it
    as "(unclear) <words>", so it can ask again: the words were kept twice, once as heard and
    once with the mark in them, and what the speaker "said about themselves" learned from it."""
    from brain.memory.recollection import LifeMemory
    from world.api import Body, Heard, Observation

    clock = {"t": 1_767_700_000.0}
    life = LifeMemory(tmp_path / "memory", clock=lambda: clock["t"], block=256, lists=16)
    try:
        def heard():
            return life.log.rows(life.log.postings("k:heard").tolist())

        line = Heard("Tobias", "I'm Hans and I live by the sea.", 0.0, 1.0, 1.0, source="speech",
                     confidence=0.2)
        life.observe(Observation(agent="Kit", tick=1, clock=10.0, day=0, heard=[line], body=Body()))
        life.heard("Tobias", "(unclear) I'm Hans and I live by the sea.")
        rows = heard()
        assert [(r["text"], r.get("unclear")) for r in rows] == [("I'm Hans and I live by the sea.", True)]
        tobias = life.people.by_name("Tobias")
        assert tobias.facts == [] and not tobias.called("Hans") and tobias.claims == []
        assert "not sure it heard right" in life.describe_row(rows[0])
        # With no world to bring it (talk.py, the page), the turn's line is kept once, marked.
        clock["t"] += 60.0
        life.heard("you", "(unclear) good morning")
        assert [(r["text"], r.get("unclear")) for r in heard()][-1] == ("good morning", True)
    finally:
        life.close()


def test_its_diary_and_recollections_keep_the_houses_clock_not_the_machines(tmp_path, monkeypatch):
    """Its night is kept by the house's clock (Europe/Oslo); its diary and its recollections
    were kept by whatever zone the machine keeps. On a machine in UTC its diary's days began an
    hour (two in summer) late, a talk at half past noon in the house was "in the morning", and
    "yesterday" was the machine's yesterday."""
    import datetime as dt
    import time

    from brain.memory.diary import read_diary, verify, write_diary
    from brain.memory.recollection import LifeMemory, parse_time, when_text

    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        oslo = dt.timezone(dt.timedelta(hours=1))                 # winter in the house
        noon = dt.datetime(2026, 1, 6, 12, 30, tzinfo=oslo).timestamp()    # 11:30 on the machine
        row = {"id": 0, "t": noon, "k": "heard", "who": "P0001", "name": "Marit", "text": "Hello there."}
        assert not verify("In the morning I talked with Marit.", [row])["supported"]
        assert verify("In the afternoon I talked with Marit.", [row])["supported"]
        assert "12:30" in when_text(noon)

        clock = {"t": dt.datetime(2026, 1, 7, 1, 0, tzinfo=oslo).timestamp()}
        life = LifeMemory(tmp_path / "memory", clock=lambda: clock["t"], block=256, lists=16)
        try:
            early = dt.datetime(2026, 1, 6, 0, 30, tzinfo=oslo).timestamp()     # 23:30 the 5th, UTC
            life.write({"t": early, "k": "heard", "who": "P0001", "name": "Marit", "text": "Up late."})
            life.write({"t": noon, "k": "heard", "who": "P0001", "name": "Marit", "text": "Hello there."})
            entry = write_diary(life, tmp_path / "life.pt", day=dt.date(2026, 1, 6))
            assert entry["rows"] == 2 and read_diary(tmp_path / "life.pt")[-1]["date"] == "2026-01-06"
            # Written at 01:00 in the house with no day given: the day just lived is the 6th.
            assert write_diary(life, tmp_path / "life.pt")["date"] == "2026-01-06"
        finally:
            life.close()

        # "Yesterday" across the night summer time ends (25 hours in the house).
        now = dt.datetime(2026, 10, 26, 10, 0, tzinfo=oslo).timestamp()
        t0, t1 = parse_time("yesterday", now)
        assert t1 - t0 == 25 * 3600
        assert t0 == dt.datetime(2026, 10, 25, 0, 0, tzinfo=dt.timezone(dt.timedelta(hours=2))).timestamp()
    finally:
        monkeypatch.undo()
        time.tzset()


def test_the_ids_given_are_kept_beside_the_records_and_read_back_with_them(tmp_path):
    from brain.memory.people import PeopleMemory

    root = tmp_path / "people"
    memory = PeopleMemory.load(root)
    first = memory.perceive(name="Marit", when=0.0).person
    memory.save()
    second = memory.perceive(name="Ingrid", when=10.0).person   # not saved: the crash
    loaded = PeopleMemory.load(root)
    assert set(loaded.people) == {first.pid}
    third = loaded.perceive(name="Tobias", when=20.0).person
    assert third.pid not in (first.pid, second.pid)
    # A memory with no folder writes nothing (a measure's, a test's).
    PeopleMemory().perceive(name="Anna", when=0.0)
    assert sorted(p.name for p in root.iterdir()) == sorted(["people.json", "views.npz", "issued.json"])


def test_its_life_memory_keeps_the_last_line_of_what_it_did_lately_not_of_everything(tmp_path):
    """To write a row only when what it is reading or watching changes, its life memory kept
    the last line of every film, book and page it ever took in (each page on its computer
    its own, with its text) for as long as it lived."""
    from brain.memory.recollection import LifeMemory
    from world.api import Body, Media, Observation

    clock = {"t": 1_767_700_000.0}
    life = LifeMemory(tmp_path / "memory", clock=lambda: clock["t"], block=256, lists=16)
    try:
        for n in range(2000):
            clock["t"] += 1.0
            page = Media(source="computer", title=f"Page {n}", item=f"https://example.org/{n}",
                         text=f"what page {n} says")
            life.observe(Observation(agent="Kit", tick=n, clock=10.0, day=0, media=[page], body=Body()))
        assert len(life._media) <= 512, "the last line of every page it ever read"
        rows = life.log.rows(life.log.postings("k:media").tolist())
        assert sum(1 for r in rows if r.get("url") == "https://example.org/1999") == 1
        # What it is doing now is kept however many came before it: a new line, not a first look.
        clock["t"] += 1.0
        page = Media(source="computer", title="Page 1999", item="https://example.org/1999", text="more of it")
        life.observe(Observation(agent="Kit", tick=2000, clock=10.0, day=0, media=[page], body=Body()))
        assert life.log.row(life.last_row)["text"] == "more of it"
    finally:
        life.close()


# ------------------------------------------------------------------ who says who they are
def _two_voices():
    import numpy as np

    from brain.eval import voices
    from brain.memory.voice import signature

    rng = np.random.default_rng(0)
    low = voices.Speaker(f0=105, scale=0.92, tilt=1.3, breath=0.04, jitter=0.01, swing=0.1,
                         bandwidth=1.0, f3=0.02, rate=4.0)
    high = voices.Speaker(f0=215, scale=1.15, tilt=1.2, breath=0.05, jitter=0.01, swing=0.12,
                          bandwidth=1.1, f3=-0.03, rate=4.5)
    return (lambda: signature(voices.utterance(low, rng))), (lambda: signature(voices.utterance(high, rng)))


def _owner(memory, voice):
    """Its owner, Alex, known by voice: as enrolled, then met once."""
    import numpy as np

    owner = memory.enrol_owner("Alex", when=0.0)
    memory.perceive({"voice": voice()}, name="Alex", when=10.0)
    memory.perceive({"voice": voice()}, name="Alex", when=1000.0)
    return owner, {c: np.array(v) for c, v in memory.banks[owner.pid].items()}


def test_a_stranger_who_says_he_is_its_owner_is_not_taken_for_him():
    """ "I'm Alex", said by someone it knew only by their look, folded them into its owner
    (nothing compared said otherwise), their look then one of its owner's; and said in a
    voice that is not Alex's, it named them Alex beside its owner."""
    import numpy as np

    from brain.memory.people import PeopleMemory
    from brain.memory.people import appearance

    low, high = _two_voices()
    memory = PeopleMemory()
    owner, before = _owner(memory, low)
    look = appearance(type("Seen", (), {"color": (0.2, 0.3, 0.9), "size": 1.8})())
    stranger = memory.perceive({"world": look}, when=100.0).person
    said = memory.heard(stranger.pid, "Hi, I'm Alex.", when=101.0)
    assert stranger.pid in memory.people and len(memory) == 2
    assert memory.people[stranger.pid].claims == ["Alex"] and not memory.people[stranger.pid].name
    assert said == {"claims": "Alex"}
    assert set(memory.banks[owner.pid]) == {"voice"}                 # not the stranger's look
    assert memory.by_name("Alex").pid == owner.pid and memory.owner.pid == owner.pid
    assert "says they are Alex (not confirmed)" in memory.describe(memory.people[stranger.pid], now=200.0)

    other = memory.perceive({"voice": high()}, when=300.0).person    # in a voice not his
    memory.heard(other.pid, "I'm Alex.", when=301.0)
    assert not memory.people[other.pid].name and memory.people[other.pid].claims == ["Alex"]
    assert [p.pid for p in memory if p.called("Alex")] == [owner.pid]
    assert all(np.array_equal(memory.banks[owner.pid][c], v) for c, v in before.items())


def test_a_name_the_world_gives_does_not_outweigh_a_voice_that_says_otherwise():
    """Named "Alex" by the world in a voice that is not Alex's, it was Alex (the name's +8
    against the voice's -4), and that voice joined Alex's."""
    import numpy as np

    from brain.memory.people import PeopleMemory

    low, high = _two_voices()
    memory = PeopleMemory()
    owner, before = _owner(memory, low)
    found = memory.perceive({"voice": high()}, name="Alex", when=100.0)
    assert found.person is not None and found.person.pid != owner.pid
    assert not found.person.name and found.person.claims == ["Alex"]
    assert np.array_equal(memory.banks[owner.pid]["voice"], before["voice"])
    # Its owner, named by the world in his own voice, is still its owner.
    again = memory.perceive({"voice": low()}, name="Alex", when=200.0)
    assert again.person.pid == owner.pid


def test_who_they_are_still_wins_over_a_new_coat_and_a_photo_against_an_avatar():
    """What stays: a person whose voice agrees is known in a new look (and the look learned);
    a record made in doubt is folded into theirs when they say their name; and its owner,
    enrolled with a photo of his face, is known in the house, where his face is his avatar's,
    the first time (and his avatar's face learned), then a face other than that one is not his."""
    import numpy as np

    from brain.memory.people import PeopleMemory

    low, high = _two_voices()
    memory = PeopleMemory()
    marit = memory.perceive({"voice": low(), "world": np.array([0.9, 0.1, 0.1, 0.8, 0.0], np.float32)},
                            name="Marit", when=0.0).person
    coat = np.array([0.1, 0.1, 0.9, 0.8, 0.0], np.float32)
    seen = memory.perceive({"voice": low(), "world": coat}, name="Marit", when=1000.0)
    assert seen.person.pid == marit.pid and len(memory.banks[marit.pid]["world"]) == 2
    doubt = memory._new(2000.0)
    memory._learn(doubt, {"voice": low()}, "", when=2000.0)
    assert memory.introduce(doubt.pid, "Marit").pid == marit.pid and doubt.pid not in memory.people

    photo, avatar, other = np.eye(3, 8, dtype=np.float32)
    house = PeopleMemory()
    owner = house.enrol_owner("Alex", faces=[("face:dino", photo)], when=0.0)
    met = house.perceive({"face:dino": avatar}, name="Alex", when=10.0)
    assert met.person.pid == owner.pid and house.people[owner.pid].faces_met == ["face:dino"]
    assert len(house.banks[owner.pid]["face:dino"]) == 2
    stranger = house.perceive({"face:dino": other}, name="Alex", when=20.0)
    assert stranger.person.pid != owner.pid and stranger.person.claims == ["Alex"]


# ------------------------------------------------------------------ growing
@pytest.fixture
def grown_trainer():
    """A tiny brain with two workspace layers, plain AdamW: what the growth ops' own tests grow."""
    import torch

    from brain.brain import Brain
    from brain.config import Config
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    cfg = dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=2,
        frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1, text_encoder_layers=1,
        language_production_layers=1, narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32,
        param_dtype="fp32", sequence_length=3, negative_queue_size=64, warmup_steps=2,
        lifetime_experience_hours=1.0, learning_rate=1e-3, episodic_capacity=200, dropout=0.0,
        use_8bit_optimizer=False)
    torch.manual_seed(0)
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=200,
                           curriculum=Curriculum(cfg))


def test_its_moments_summaries_are_found_after_every_way_the_brain_grows(tmp_path, grown_trainer):
    """The hippocampal summary of each moment is kept by its width (``EpisodeVectors``:
    ``d<width>``) and read back at ``cfg.model_dim`` (``LifeMemory.workspace``). A growth that
    changed that width would leave every earlier moment's summary where nothing reads it. None
    does: deeper, wider (the workspace's own feed-forward width), remembering more, and sharper
    sight where the brain has borrowed vision all keep ``model_dim`` and the summary's width."""
    import torch

    from brain.growth import ops
    from brain.memory.recollection import LifeMemory

    trainer = grown_trainer
    model = trainer.model.eval()

    def summary(seed):
        torch.manual_seed(seed)
        with torch.no_grad():
            return model.hippocampus.summarize(torch.randn(1, trainer.cfg.memory_dim)).reshape(-1).numpy()

    life = LifeMemory(tmp_path / "memory", block=256, lists=16)
    try:
        width = int(trainer.cfg.model_dim)
        kept = summary(0)
        assert kept.size == width
        life._episode_store(kept.size).add(7, kept)
        grown = [ops.deepen(trainer), ops.widen(trainer, units=64), ops.grow_memory(trainer, stores=[])]
        try:
            grown.append(ops.sharpen(trainer))
        except ops.Refused:
            pass                                          # no borrowed vision in this brain
        assert all(g is not None for g in grown) and trainer.cfg.transformer_layers == 3
        assert int(trainer.cfg.model_dim) == width and summary(1).size == width
        found = life._episode_store(int(trainer.cfg.model_dim)).get(7)
        assert found is not None and float(abs(found - kept.astype("float16")).max()) == 0.0
    finally:
        life.close()


def test_what_it_keeps_of_each_thing_it_saw_is_bounded_where_ids_are_never_reused(tmp_path, monkeypatch):
    """A robot's tracker names a thing anew when it sees it again after a while (an id is never
    given twice): the perceiver's last measured distance and the life memory's last place of
    every thing it ever saw were kept for as long as it lived."""
    import numpy as np

    import world.sensors
    from brain.embodiment import senses
    from brain.memory.recollection import LifeMemory
    from world.api import Body, Observation, Seen

    monkeypatch.setattr(senses, "depth_image", lambda obs: np.ones((64, 64), np.float32))
    monkeypatch.setattr(senses, "measured_distance", lambda *args: 2.0)
    monkeypatch.setattr(world.sensors, "lens_of", lambda *args: None)
    perceiver = senses.Perceiver()
    life = LifeMemory(tmp_path / "memory", block=256, lists=16)
    try:
        for n in range(2000):
            cup = Seen(id=f"cup-{n}", kind="cup", distance=1.0, state={"on": "table"})
            obs = Observation(agent="Kit", tick=n, clock=10.0, day=0, seen=[cup], body=Body())
            perceiver._measure(obs)
            life.observe(obs)
        assert len(perceiver._measured) <= 512 and "cup-1999" in perceiver._measured
        assert len(life._things) <= 512 and "cup-1999" in life._things
    finally:
        life.close()


# ------------------------------------------------------------------ day frames
@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="process start times are read from /proc")
def test_a_restarted_life_with_the_same_process_id_sweeps_the_frames_of_the_one_before(tmp_path):
    """In its container the life starts the same way every time, so it gets the same process
    id as the life before it, which crashed. That life's day frames (up to ~17 GB a day) were
    taken for this one's own and kept on the life's volume for ever."""
    from brain.embodiment import life as lives
    from brain.embodiment.life import OWNER_FILE, Recorder, sweep_day_frames

    from test_world_sight import _cfg

    import numpy as np

    before = tmp_path / "kit-before"                  # as the life before wrote it, same pid
    before.mkdir()
    (before / OWNER_FILE).write_text(f"{os.getpid()}\n")
    np.save(before / "0.npy", np.zeros((3, 3, 8, 8), np.uint8))       # frames from before their descriptions
    marked = tmp_path / "kit-marked"                  # same pid, another process's start
    marked.mkdir()
    (marked / OWNER_FILE).write_text(f"{os.getpid()}\n0:1\n")

    recorder = Recorder(_cfg(), 0, "kit", limit=6, spill=tmp_path)
    try:
        assert recorder.archiver.wait(60)
        assert not before.exists() and not marked.exists(), "the life before's frames are archived and swept"
        owner = (recorder.spill / OWNER_FILE).read_text().split()
        assert owner == [str(os.getpid()), lives._started(os.getpid())]
        assert sweep_day_frames(tmp_path) == [], "its own folder is never swept"
    finally:
        recorder.close()


# ------------------------------------------------------------------ choosing activities
def test_the_chooser_keeps_its_newest_choices_not_every_one_its_life_made():
    """A choice of what to read can be made every tick (the motor cortex picks "read" by a
    shelf while the world does not hand it the book); each was kept in memory for as long as
    the process lived, though only the last 200 were ever saved."""
    from brain.embodiment.activities import ActivityChooser
    from world.api import Action, Body, Observation, Seen

    chooser = ActivityChooser(seed=0)
    shelf = [Seen(id="book1", kind="book", distance=1.0, bearing=0.0, state={"title": "Moomins"})]
    for tick in range(1000):
        obs = Observation(agent="Kit", tick=tick, clock=10.0, day=0, seen=shelf, body=Body())
        assert chooser.fill(Action(verb="read"), obs).target == "book1"
    assert len(chooser.choices) <= 200 and chooser.choices[-1][0] == 999
    assert chooser.state()["choices"] == chooser.choices


def test_the_chooser_counts_the_words_it_meets_within_a_bound():
    """How much of what it reads is new is judged against every word the chooser has met:
    every distinct word of every film, book and page was counted, kept and saved for as long
    as it lived."""
    from brain.embodiment.activities import ActivityChooser
    from world.api import Media

    chooser = ActivityChooser(seed=0)
    for _ in range(50):
        chooser.error(Media(source="book", title="Moomins", item="b1", text="zebra"), [])
    for n in range(30_000):                                        # 30,000 different words
        word = "word" + "".join(chr(97 + n // 26 ** k % 26) for k in range(4))
        chooser.error(Media(source="book", title="Moomins", item="b1", text=word), [])
    page = Media(source="book", title="Moomins", item="b1", text="quokka")
    assert chooser.error(page, []) == 1.0                          # a word never met: all new
    assert len(chooser.vocabulary) <= 20_000, "every word it ever met"
    assert chooser.vocabulary["zebra"] == 50 and chooser.vocabulary["quokka"] == 1
    again = ActivityChooser(seed=0)
    again.load_state(chooser.state())
    assert again.vocabulary == chooser.vocabulary


# ------------------------------------------------------------------ the toolbox
def test_the_toolbox_keeps_the_newest_results_not_every_one_its_life_made(tmp_path):
    from brain.agency.tools import ToolBox

    box = ToolBox(workspace=tmp_path)
    box.add("echo", "say it back", lambda text: text, text="str")
    for n in range(1000):
        assert box.call("echo", text=str(n)).ok
    assert len(box.history) <= 256, "every call its life made, kept in memory"
    assert box.history[-1].value == "999"


def test_a_save_of_its_tools_cut_short_keeps_the_approvals_it_had(tmp_path, monkeypatch):
    """The manifest of what a person approved was written in place: a save cut short (a full
    disk) left half of it, which reads as no manifest, so every tool approved before came
    back unapproved, and the next save wrote a manifest without them, for good."""
    from brain.agency.tools import ToolBox

    box = ToolBox(workspace=tmp_path, timeout=20.0)
    box.propose("double", "doubles", "def double(x):\n    return 2 * int(x)\n", x="int")
    box.approve("double")
    box.save_authored()
    box.propose("triple", "triples", "def triple(x):\n    return 3 * int(x)\n", x="int")
    box.approve("triple")
    real_text, real_bytes = Path.write_text, Path.write_bytes

    def cut(real):
        def write(self, data, *args, **kwargs):
            if self.name.startswith("approved.json"):
                real(self, data[: len(data) // 2], *args, **kwargs)
                raise OSError(28, "No space left on device")
            return real(self, data, *args, **kwargs)
        return write

    monkeypatch.setattr(Path, "write_text", cut(real_text))
    monkeypatch.setattr(Path, "write_bytes", cut(real_bytes))
    with pytest.raises(OSError):
        box.save_authored()
    monkeypatch.undo()
    later = ToolBox(workspace=tmp_path, timeout=20.0)
    assert later.restore() == ["double"] and later.call("double", x=4).value == 8


# ------------------------------------------------------------------ enrolment
def test_enrolment_is_refused_while_the_life_is_living_on_that_memory(tmp_path):
    """An enrolment while the life ran was written to the people memory on disk, and the life
    saved its own over it at its next night or stop: its owner (or a researcher) enrolled and
    then forgotten, without a word."""
    import importlib.util

    from brain.memory.lifelog import LifeLog

    spec = importlib.util.spec_from_file_location(
        "enrol_owner", Path(__file__).resolve().parents[1] / "scripts" / "enrol_owner.py")
    enrol_owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enrol_owner)

    state = tmp_path / "checkpoints" / "mind.state"
    life = LifeLog(state.parent / "memory" / "lifelog", dim=32, block=256, lists=16)   # the life
    try:
        code = enrol_owner.main(["--name", "Alex", "--state", str(state), "--look", "0.2,0.3,0.9,1.8"])
        assert code != 0 and not (state.parent / "memory" / "people" / "people.json").exists()
    finally:
        life.close()
    assert enrol_owner.main(["--name", "Alex", "--state", str(state), "--look", "0.2,0.3,0.9,1.8"]) == 0
    assert (state.parent / "memory" / "people" / "people.json").exists()


# ------------------------------------------------------------------ its computer
def test_its_computer_counts_the_words_it_meets_within_a_bound(tmp_path):
    """Every distinct word met on its computer's screen and in what it heard was counted, kept
    and saved for as long as it lived (each page read adds names, places, numbers in words)."""
    from brain.agency.computer import Computer

    computer = Computer()
    computer._meet("zebra " * 50)                                  # met often: kept
    for n in range(30_000):                                        # 30,000 different words
        computer._meet("word" + "".join(chr(97 + n // 26 ** k % 26) for k in range(4)))
    computer._meet("quokka")                                       # met just now: kept
    assert len(computer.vocabulary) <= 20_000, "every word it ever met"
    assert computer.vocabulary["zebra"] == 50 and computer.vocabulary["quokka"] == 1
    assert all(w in computer.vocabulary for w in computer._recent)    # what it wonders about
    again = Computer()
    again.load_state(computer.state())
    assert again.vocabulary == computer.vocabulary


# ------------------------------------------------------------------ improving itself
def test_an_unreadable_record_of_improving_itself_is_kept_aside_and_said(tmp_path, capsys):
    """A record of how it improves itself that could not be read was replaced, silently, by a
    new one, and saved over at the night's end: a change to its own code it kept, waiting to
    be measured the next night (and undone if it made things worse), was lost with nobody told."""
    from brain.agency import improve as I

    checkpoint = tmp_path / "life.pt"
    path = I.improve_path(checkpoint)
    path.write_text('{"records": {}, "awaiting": {"change": "c0ffee12", "domain": "practice:dates", '
                    '"seed": 3, "before": {"dom', encoding="utf-8")         # cut short
    improver = I.load_improver(checkpoint)
    said = capsys.readouterr().out
    assert "c0ffee12" in said and "waiting to be measured" in said, "said, with the change"
    assert improver.awaiting is None and getattr(improver, "unreadable", "")
    assert not path.exists()
    [aside] = list(tmp_path.glob("life.pt.improve.json.unreadable-*"))
    assert aside.read_text(encoding="utf-8").startswith('{"records"')
    I.save_improver(improver, checkpoint)
    assert aside.exists() and I.load_improver(checkpoint).awaiting is None
    assert capsys.readouterr().out == ""


def test_rows_practised_by_day_are_each_taken_in_once_after_a_redaction_mid_log(tmp_path):
    """How far the night had taken in the practice log was a byte offset; forgetting a person
    rewrites the log's lines in place (their name redacted), so the offset fell inside a later
    row (skipped) or before rows already taken (counted twice). And a row still being written
    when it read the log was passed over for good."""
    import json

    from brain.agency.practice import ingest_live

    class Record:
        def __init__(self):
            self.rows, self.taken = [], {}

        def record(self, confidence, correct):
            self.rows.append((confidence, correct))

    log = tmp_path / "life.pt.practice.jsonl"

    def rows(*numbers):
        return "".join(json.dumps({"where": "live", "held_out": False, "confidence": n / 10,
                                   "correct": 1.0, "heard": f"Marit Johansen asked question {n}"}) + "\n"
                       for n in numbers)

    record = Record()
    log.write_text(rows(1, 2, 3), encoding="utf-8")
    assert ingest_live(log, record) == 3
    log.write_text(log.read_text() + rows(4, 5) + rows(6)[:-20], encoding="utf-8")   # 6: half written
    text = log.read_text(encoding="utf-8")
    log.write_text(text.replace("Marit Johansen", "[forgotten]"), encoding="utf-8")   # forgetting Marit
    assert ingest_live(log, record) == 2
    log.write_text(log.read_text().rsplit("\n", 1)[0] + "\n" + rows(6), encoding="utf-8")   # 6 finished
    assert ingest_live(log, record) == 1
    assert [c for c, _ in record.rows] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def test_the_sleep_marks_what_it_consolidated_at_the_end_of_a_whole_passage(trainer, journal, text_dir):
    """A turn by day appends to the journal as the night reads it: the sleep marked all it had
    read as consolidated, the end of a passage still being written included, so the next
    sleep began in the middle of that passage and its question was never learned with its
    answer."""
    from brain.agency.sleep import consolidated_offset, sleep

    with journal.open("a", encoding="utf-8") as handle:
        handle.write("What is ice?\nIce is wa")                      # being written now
    first = sleep(trainer, journal, text_dir, **QUICK)
    whole = len(TOLD.encode("utf-8"))
    assert first["kept"] and first["offset_after"] == whole == consolidated_offset(journal)
    with journal.open("a", encoding="utf-8") as handle:
        handle.write("ter that has frozen solid below zero degrees.\n\n" * 3)
    second = sleep(trainer, journal, text_dir, **QUICK)
    assert second["offset_before"] == whole
    assert journal.read_bytes()[whole:].startswith(b"What is ice?\nIce is water")
    assert second["offset_after"] == len(journal.read_bytes())


def test_rows_practised_by_day_are_not_lost_when_the_morning_saves_nothing(tmp_path):
    """The marker of the practice rows taken into the correctness record moved on at once,
    while the record itself waited for the morning's save: a night that kept nothing saved no
    checkpoint, and those rows were never taken in."""
    import json

    from brain.agency.practice import ingest_live
    from brain.selfhood.metacognition import CorrectnessLog

    log = tmp_path / "life.pt.practice.jsonl"
    log.write_text("".join(json.dumps({"where": "live", "held_out": False, "confidence": n / 10,
                                       "correct": 1.0}) + "\n" for n in (1, 2, 3)), encoding="utf-8")
    saved = CorrectnessLog().state()                              # the checkpoint, as it was saved
    tonight = CorrectnessLog()
    tonight.load_state(saved)
    assert ingest_live(log, tonight) == 3
    assert ingest_live(log, tonight) == 0                         # never twice
    morning_saved_nothing = CorrectnessLog()
    morning_saved_nothing.load_state(saved)                       # the next night's, from the checkpoint
    assert ingest_live(log, morning_saved_nothing) == 3
    kept = CorrectnessLog()
    kept.load_state(morning_saved_nothing.state())                # saved this time
    assert ingest_live(log, kept) == 0 and len(kept) == 3


def test_the_ordinary_corpus_never_holds_the_journal_where_no_link_can_be_made(tmp_path, text_dir,
                                                                             monkeypatch, capsys):
    """Practice and improve read "ordinary" text without the journal (their told family
    trains on its questions verbatim): a directory of links to the corpus but the journal.
    Where no link could be made, the whole corpus was used instead, journal and all, without
    a word."""
    import os
    import shutil

    from brain.agency import practice as P
    from brain.data.text import find_text

    corpus = tmp_path / "text"
    shutil.copytree(text_dir, corpus)
    journal = corpus / "learned" / "journal.txt"
    journal.parent.mkdir()
    journal.write_text("What is a zebra?\nA striped horse.\n\n", encoding="utf-8")

    def refuse(*args, **kwargs):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    monkeypatch.setattr(os, "link", refuse)
    with P.corpus_without(corpus, [journal]) as ordinary:
        found = find_text(ordinary)
        assert found and all("zebra" not in p.read_text(encoding="utf-8") for p in found)
        assert len(found) == len(find_text(corpus)) - 1
    assert "copy" in capsys.readouterr().out


# ------------------------------------------------------------------ changing its code
def test_its_voice_is_shown_only_files_it_may_change(tmp_path, monkeypatch):
    """The ``change`` action asked its voice to pick from the files it may change, then read
    whatever path came back, if it was a file: a protected one, or one outside its repository
    by an absolute path, whose contents went into the voice's next prompt."""
    import torch

    from brain.agency.mind import Instruments
    from brain.config import Config
    from brain.guard import containment
    from brain.guard.selfchange import SelfChange
    from test_mind_round2 import make_mind
    from test_tuning import Voice, _repo

    cfg = dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
        frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1, text_encoder_layers=1,
        language_production_layers=1, narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", episodic_capacity=200)
    repo = _repo(tmp_path)
    outside = tmp_path / "owner-secrets.txt"
    outside.write_text("THE OWNER'S KEY\n")
    monkeypatch.setattr(containment, "available", lambda: (False, "test"))
    diff = ("```diff\n--- a/brain/habits.py\n+++ b/brain/habits.py\n@@ -1,3 +1,3 @@\n"
            ' """Small habits."""\n \n-PATIENCE = 1\n+PATIENCE = 2\n```')
    for picked in (str(outside), "../owner-secrets.txt", "tests/test_habits.py"):
        voice = Voice([f'{{"files": ["{picked}"]}}', diff])
        torch.manual_seed(0)
        mind = make_mind(cfg, instruments=Instruments(voice=voice))
        mind.selfchange = SelfChange(repo, mode="propose", record=tmp_path / "changes.jsonl")
        said = mind.write_change("I give up on questions too quickly.")
        assert said == "[change] the voice did not pick a file it may change", picked
        assert len(voice.prompts) == 1 and "OWNER'S KEY" not in "".join(voice.prompts)
        assert mind.last_change is None


# ------------------------------------------------------------------ saving
def test_every_store_is_saved_when_one_fails_and_the_failure_is_raised(tmp_path, capsys):
    """A save stopped at the first store that failed: a full disk at its episodes (the
    biggest file) cost the people it met, what it watched, its name, its friendships and its
    self as well, and only the first failure was ever seen."""
    import threading
    from types import SimpleNamespace

    import live_in_world
    from brain.interface.session import InteractionSession

    saved = []

    def store(name, fails=False):
        def save(*_args, **_kwargs):
            if fails:
                raise OSError(28, "No space left on device")
            saved.append(name)
        return SimpleNamespace(save=save)

    class Sized(SimpleNamespace):
        def __len__(self):
            return 1

    session = SimpleNamespace(
        state_path=tmp_path / "life.state",
        state=SimpleNamespace(save=lambda path: saved.append("state")),
        curiosity=SimpleNamespace(state=dict), segmenter=SimpleNamespace(state=dict),
        episodic=Sized(save=store("episodes", fails=True).save),
        entities=Sized(save=store("entities").save), life=store("people"))
    with pytest.raises(Exception) as raised:
        InteractionSession.save(session)
    assert saved == ["state", "entities", "people"] and "episodes" in str(raised.value)

    saved.clear()
    living = SimpleNamespace(
        lock=threading.Lock(), session=SimpleNamespace(save=lambda: InteractionSession.save(session)),
        being=SimpleNamespace(activity=store("activities", fails=True)),
        args=SimpleNamespace(state=tmp_path / "life.state", checkpoint=tmp_path / "life.pt"),
        addressee=SimpleNamespace(state=lambda: {"names": []}), computer=None,
        identity=store("identity"), friendship=SimpleNamespace(bonds=SimpleNamespace(
            path=tmp_path / "bonds.json", save=store("bonds").save)), mind=None)
    with pytest.raises(Exception) as raised:
        live_in_world.Living.save(living)
    assert saved == ["state", "entities", "people", "identity", "bonds"]
    assert (tmp_path / "memory" / "addressee.json").exists()
    said = str(raised.value)
    assert "episodes" in said and "watched" in said, "every failure, not the first"
    assert "NOT saved" in capsys.readouterr().out

    from brain.agency.build import save_mind

    saved.clear()
    mind = SimpleNamespace(self_model=store("autobiography", fails=True),
                           toolbox=SimpleNamespace(save_authored=lambda: saved.append("tools")),
                           save=lambda path: saved.append("policy"), tuner=SimpleNamespace(state=dict),
                           requests=None, bonds=None, write_logs=lambda prefix: saved.append("logs"))
    with pytest.raises(Exception, match="autobiography"):
        save_mind(mind, tmp_path / "life.pt")
    assert saved == ["tools", "policy", "logs"]


def test_live_py_saves_the_mind_when_the_sessions_save_fails(tmp_path, monkeypatch):
    """live.py saved the session and then the Mind, one after the other: a session that could
    not be saved (a full disk at its episodes) cost the Mind's policy, autobiography, tools
    and logs too. (Its save was a closure inside main; it is ``save_all`` now.)"""
    from types import SimpleNamespace

    import live

    saved = []
    monkeypatch.setattr(live, "save_mind", lambda mind, checkpoint: saved.append("mind"))

    def fails():
        raise OSError(28, "No space left on device")

    session = SimpleNamespace(autonomy=SimpleNamespace(checkpoint_state=lambda path: saved.append("autonomy")),
                              save=fails)
    with pytest.raises(Exception, match="its session"):
        live.save_all(session, object(), SimpleNamespace(state=tmp_path / "s", checkpoint=tmp_path / "c.pt"))
    assert saved == ["autonomy", "mind"]


# ------------------------------------------------------------------ the entry points
def test_a_transcription_stopped_mid_video_leaves_no_sidecar_to_be_skipped(tmp_path, monkeypatch):
    """transcribe.py wrote a video's sidecar as its words came, and skips every video that has
    one: a run stopped mid-video (Ctrl-C, a crash) left part of its words, taken as done by
    every later run."""
    import importlib.util
    import os
    from types import SimpleNamespace

    monkeypatch.setattr(os, "execv", lambda *args: None)          # its CUDA library re-exec
    monkeypatch.setenv("LD_LIBRARY_PATH", "")
    spec = importlib.util.spec_from_file_location(
        "transcribe_under_test", Path(__file__).resolve().parents[1] / "transcribe.py")
    transcribe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transcribe)

    class Model:
        def transcribe(self, path, **_):
            def segments():
                yield SimpleNamespace(start=0.0, end=1.0, text="Hello there.")
                raise KeyboardInterrupt                            # stopped mid-video
            return segments(), None

    video = tmp_path / "evening.mp4"
    video.write_bytes(b"")
    with pytest.raises(KeyboardInterrupt):
        transcribe.transcribe_file(Model(), "faster", video, None)
    assert not video.with_suffix(".transcript.jsonl").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["evening.mp4"]


def test_training_saves_its_last_checkpoint_while_it_still_holds_the_run_lock(tmp_path, text_dir, monkeypatch):
    """train.py let its run lock go and then saved: for as long as the last save took, a night,
    a sleep or a life could start on the checkpoint (they wait while a training run holds it),
    load the one from before that save, and later save over it."""
    import shutil

    import torch

    import train
    from brain.agency.sleep import training_on
    from test_modalities import tiny

    corpora = tmp_path / "corpora"
    shutil.copytree(text_dir, corpora / "text")
    checkpoint = tmp_path / "checkpoints" / "brain.pt"
    checkpoint.parent.mkdir()
    monkeypatch.setattr(train, "load_config", lambda *args, **kwargs: tiny("text"))
    monkeypatch.setattr(train, "resolve_device", lambda *args: torch.device("cpu"))
    held = []
    save = train.LifespanTrainer.save

    def saving(self, path, *args, **kwargs):
        held.append(training_on(path) is not None)
        return save(self, path, *args, **kwargs)

    monkeypatch.setattr(train.LifespanTrainer, "save", saving)
    monkeypatch.setattr(sys, "argv", ["train.py", str(corpora), "--checkpoint", str(checkpoint),
                                      "--max-steps", "1", "--workers", "0", "--batch-size", "1"])
    train.main()
    assert held == [True] and training_on(checkpoint) is None and checkpoint.exists()


def test_a_measurement_run_stopped_while_writing_its_state_resumes(tmp_path, monkeypatch):
    """scripts/measure_awareness_at_scale.py wrote its resume state in place: a crash while
    writing it left half a file, which the next start could not read, so an hours-long run
    could not resume."""
    import importlib.util
    import json

    import torch

    spec = importlib.util.spec_from_file_location(
        "measure_awareness_at_scale", Path(__file__).resolve().parents[1] / "scripts" / "measure_awareness_at_scale.py")
    scale = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scale)
    torch.set_num_threads(1)
    data = scale.write_data(tmp_path / "data", film_seconds=7)
    cfg = scale.config("tiny", learning_rate=1e-3, warmup=2)
    scale.train(cfg, data, steps=4, seed=0, out=tmp_path, checkpoint_every=2, until=2, log=lambda *a: None)
    write = Path.write_text

    def cut(self, data, *args, **kwargs):
        if self.name.startswith("seed-0.state.json"):
            write(self, data[: len(data) // 2], *args, **kwargs)
            raise OSError(28, "No space left on device")
        return write(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", cut)
    with pytest.raises(OSError):
        scale.train(cfg, data, steps=4, seed=0, out=tmp_path, checkpoint_every=2, log=lambda *a: None)
    monkeypatch.undo()
    assert json.loads((tmp_path / "seed-0.state.json").read_text())["steps"] == 2
    trainer = scale.train(cfg, data, steps=4, seed=0, out=tmp_path, checkpoint_every=2, log=lambda *a: None)
    assert trainer.steps == 4


# ------------------------------------------------------------------ stopping
def test_a_life_whose_save_fails_as_it_stops_still_closes(monkeypatch):
    """A stop runs ``save`` and then ``close``; when ``save`` raised (a full disk, at its
    episodes, the biggest file), ``close`` never ran: its people memory (saved after the
    episodes) was lost, its lifelog not flushed to the disk, the record's ``life.stop`` never
    written, and its body left standing in the world."""
    import argparse

    import live_in_world
    import run_life

    done = []

    class Living:
        def __init__(self, *args, **kwargs):
            self.research = None

        def run(self, ticks=None):
            done.append("lived")

        def save(self):
            done.append("save")
            raise OSError(28, "No space left on device")

        def close(self, reason="closed"):
            done.append("closed")

    monkeypatch.setattr(live_in_world, "Living", Living)
    args = argparse.Namespace(port=0, ticks=1)
    with pytest.raises(OSError):
        run_life.live(args, None, None)
    assert done == ["lived", "save", "closed"]
