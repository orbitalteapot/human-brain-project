"""Watching a film and answering questions about it — the capability itself.

Fixtures build a real four-scene film with a real transcript, so the pipeline is
exercised against an actual container rather than mocks. The language core is two
random layers: these tests check that the machinery is correct, not that the answers
are good. Answer quality is what ``brain/eval/filmqa.py`` measures, and it needs a
trained core.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from brain.core import ByteTokenizer, CoreConfig, ScratchCore
from brain.eval.filmqa import (
    Question,
    grounding_rate,
    load_questions,
    ordering_accuracy,
    retrieval_recall,
)
from brain.film import (
    FilmMemory,
    FilmQuestioner,
    FilmWatcher,
    SceneRecord,
    WatchSettings,
    classify,
    decode_film,
    parse_timecode,
)
from brain.film.align import AlignSettings, ProjectorTrainer, ScenePair, alignment_score
from brain.film.prompt import build_inputs, fit_scenes
from brain.perception import VisionProjector, segment, visual_novelty

av = pytest.importorskip("av")

SHOT_COLOURS = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (220, 220, 30)]
DIALOGUE = [
    (3.0, 8.0, "We should go now before anyone sees us."),
    (20.0, 26.0, "I found the letter hidden under the floorboards."),
    (40.0, 45.0, "He was lying to us the entire time."),
    (52.0, 58.0, "It is finished. We can go home."),
]


@pytest.fixture(scope="module")
def film_file(tmp_path_factory) -> Path:
    """60 s of film in four visually distinct 15 s shots."""
    path = tmp_path_factory.mktemp("film") / "film.mp4"
    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=5)
    stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
    for colour in SHOT_COLOURS:
        for index in range(75):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[:] = colour
            left = 40 + (index % 40) * 5
            frame[60:180, left : left + 50] = (255, 255, 255)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    with path.with_name("film.transcript.jsonl").open("w") as handle:
        for start, end, text in DIALOGUE:
            handle.write(json.dumps({"start": start, "end": end, "text": text}) + "\n")
    return path


class StubVision(torch.nn.Module):
    """A patch embedding standing in for a pretrained tower."""

    output_dim = 64
    image_size = 64

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Conv2d(3, self.output_dim, 16, 16)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        return self.proj(frames).flatten(2).transpose(1, 2)


@pytest.fixture(scope="module")
def stack():
    torch.manual_seed(0)
    tokenizer = ByteTokenizer()
    cfg = CoreConfig(
        vocab_size=tokenizer.vocab_size, dim=64, n_layers=2, n_heads=4,
        n_kv_heads=2, max_position=4096,
    )
    core = ScratchCore(cfg, tokenizer).eval()
    vision = StubVision().eval()
    projector = VisionProjector(
        vision_dim=vision.output_dim, core_dim=cfg.dim, latents=8, resampler_dim=64
    ).eval()
    return core, vision, projector


@pytest.fixture(scope="module")
def memory(stack, film_file) -> FilmMemory:
    core, vision, projector = stack
    watcher = FilmWatcher(
        core, vision, projector,
        WatchSettings(
            fps=1.0, frame_size=64, summary_tokens=10, chapter_tokens=10,
            synopsis_tokens=10, scenes_per_chapter=2,
        ),
    )
    return watcher.watch(film_file)


# ------------------------------------------------------------------- decoding
def test_decode_samples_at_the_requested_rate(film_file):
    film = decode_film(film_file, fps=1.0, size=64)
    assert 55 <= len(film) <= 62               # 60 s of film, one frame a second
    assert film.frames.shape[1:] == (3, 64, 64)
    assert film.frames.min() >= 0.0 and film.frames.max() <= 1.0
    assert len(film.dialogue) == len(DIALOGUE)

    sparse = decode_film(film_file, fps=0.25, size=64)
    assert len(sparse) < len(film) / 2


def test_decode_honours_a_frame_limit(film_file):
    assert len(decode_film(film_file, fps=2.0, size=64, max_frames=10)) == 10


def test_decode_reports_a_missing_file(tmp_path):
    with pytest.raises(OSError):
        decode_film(tmp_path / "nothing.mp4")


# --------------------------------------------------------------- segmentation
def test_novelty_is_zero_for_a_static_shot():
    frames = torch.randn(1, 32).repeat(20, 1)
    assert float(visual_novelty(frames).max()) < 1e-5


def test_segmentation_finds_the_real_shots(stack, film_file):
    core, vision, _ = stack
    from brain.film.decode import encode_frames

    film = decode_film(film_file, fps=1.0, size=64)
    features = encode_frames(vision, film.frames)
    scenes = segment(features.mean(dim=1), film.timestamps, dialogue=film.dialogue)
    assert len(scenes) == len(SHOT_COLOURS)
    # Scenes must tile the film in order, without overlapping.
    for earlier, later in zip(scenes, scenes[1:]):
        assert earlier.end <= later.start + 1e-6
        assert earlier.index < later.index


def test_each_scene_gets_the_dialogue_spoken_during_it(memory):
    for scene, (_, _, line) in zip(memory.scenes, DIALOGUE):
        assert scene.dialogue == line


def test_a_single_shot_is_one_scene():
    frames = torch.randn(1, 32).repeat(40, 1) + 0.02 * torch.randn(40, 32)
    scenes = segment(frames, [float(i) for i in range(40)], min_seconds=3.0)
    assert len(scenes) == 1


def test_a_long_take_is_force_closed():
    frames = torch.randn(1, 32).repeat(400, 1) + 0.01 * torch.randn(400, 32)
    scenes = segment(
        frames, [float(i) for i in range(400)], min_seconds=4.0, max_seconds=60.0
    )
    assert len(scenes) > 1
    assert all(scene.duration <= 61.0 for scene in scenes)


# -------------------------------------------------------------------- watching
def test_watching_produces_a_scene_per_shot(memory):
    assert len(memory) == len(SHOT_COLOURS)
    assert memory.embeddings is not None
    assert memory.embeddings.shape[0] == len(memory)
    assert memory.chapters, "chapters must be built"


def test_progress_is_reported_through_every_stage(stack, film_file):
    core, vision, projector = stack
    seen = []
    FilmWatcher(
        core, vision, projector,
        WatchSettings(fps=1.0, frame_size=64, summary_tokens=6, chapter_tokens=6,
                      synopsis_tokens=6, scenes_per_chapter=4),
    ).watch(film_file, on_progress=lambda event: seen.append(event["stage"]))
    for stage in ("decoded", "encoded", "segmented", "scene", "done"):
        assert stage in seen


def test_memory_round_trips(memory, tmp_path):
    path = tmp_path / "memory.pt"
    memory.save(path)
    restored = FilmMemory.load(path)
    assert len(restored) == len(memory)
    assert restored.synopsis == memory.synopsis
    assert [s.timestamp for s in restored.scenes] == [s.timestamp for s in memory.scenes]
    assert torch.allclose(restored.embeddings, memory.embeddings)


def test_memory_exports_readable_text(memory, tmp_path):
    path = tmp_path / "memory.jsonl"
    memory.export_text(path)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0]["title"] == memory.title
    assert len(lines) == len(memory) + 1


# ------------------------------------------------------------------- retrieval
def _memory_of(summaries) -> FilmMemory:
    memory = FilmMemory(title="test", duration=float(len(summaries) * 10))
    for index, summary in enumerate(summaries):
        memory.add(
            SceneRecord(index=index, start=index * 10.0, end=index * 10.0 + 10.0,
                        summary=summary)
        )
    return memory


def test_lexical_search_finds_a_proper_noun():
    """The failure an embedding reliably has, which term matching covers."""
    memory = _memory_of([
        "two people talk in a kitchen",
        "Aurelio opens the letter",
        "a car drives away at night",
    ])
    found = memory.search(query_text="Aurelio", top_k=1, neighbours=0)
    assert [s.index for s in found] == [1]


def test_search_returns_scenes_in_film_order():
    memory = _memory_of([f"scene {i}" for i in range(8)])
    found = memory.search(query_text="scene", top_k=4, neighbours=1)
    assert [s.index for s in found] == sorted(s.index for s in found)


def test_search_expands_to_neighbours():
    memory = _memory_of(["a", "the letter", "c", "d"])
    indices = [s.index for s in memory.search(query_text="letter", top_k=1, neighbours=1)]
    assert indices == [0, 1, 2]


def test_search_can_be_restricted_to_a_time_range():
    """A range selects scenes that *overlap* it, so a scene straddling the edge counts."""
    memory = _memory_of([f"scene {i}" for i in range(10)])   # scene i spans [10i, 10i+10]
    found = memory.search(query_text="scene", top_k=10, neighbours=0, time_range=(20.0, 45.0))
    assert [s.index for s in found] == [1, 2, 3, 4]
    assert all(s.end >= 20.0 and s.start <= 45.0 for s in found)


def test_search_on_an_empty_memory_is_empty():
    assert FilmMemory().search(query_text="anything") == []


# --------------------------------------------------------------------- routing
@pytest.mark.parametrize(
    "question,expected",
    [
        ("What is the film about?", "global"),
        ("How does it end?", "global"),
        ("How many times does he leave?", "counting"),
        ("What happens after they find the letter?", "temporal"),
        ("Who opened the door?", "local"),
    ],
)
def test_questions_route_to_the_right_strategy(question, expected):
    assert classify(question) == expected


def test_timecodes_are_parsed():
    # A named moment becomes a two-minute window centred on it.
    assert parse_timecode("what happens at 1:23:45", 7200.0) == (4905.0, 5145.0)
    assert parse_timecode("what happens at 12:30", 7200.0) == (630.0, 870.0)

    start = parse_timecode("what happens at the beginning", 7200.0)
    assert start is not None and start[0] == 0.0
    assert parse_timecode("who is he", 7200.0) is None


def test_answers_carry_citations(stack, memory):
    core, _, _ = stack
    answer = FilmQuestioner(core, memory).ask("Who found the letter?", max_new_tokens=6)
    assert answer.citations
    assert all("-" in citation for citation in answer.citations)
    assert answer.kind == "local"


def test_global_questions_use_the_outline(stack, memory):
    core, _, _ = stack
    answer = FilmQuestioner(core, memory).ask("What is the film about?", max_new_tokens=6)
    assert answer.kind == "global"


# ---------------------------------------------------------------------- prompt
def test_build_inputs_concatenates_text_and_vision(stack):
    core, _, _ = stack
    vision = torch.randn(1, 8, core.hidden_size)
    embeds, mask = build_inputs(core, ["describe this:", vision, " now"])
    expected = (
        len(core.tokenizer.encode("describe this:")) + 8
        + len(core.tokenizer.encode(" now"))
    )
    assert embeds.shape == (1, expected, core.hidden_size)
    assert mask.all()


def test_build_inputs_rejects_the_wrong_vision_width(stack):
    core, _, _ = stack
    with pytest.raises(ValueError, match="projector is misconfigured"):
        build_inputs(core, ["x", torch.randn(1, 4, core.hidden_size + 1)])


def test_fit_scenes_drops_the_middle_when_over_budget(stack):
    core, _, _ = stack
    memory = _memory_of([f"scene number {i} with some description text" for i in range(400)])
    rendered = fit_scenes(core, memory.scenes, reserve=64)
    assert "[...]" in rendered
    # The opening and the ending are what a question most often needs.
    assert "scene number 0 " in rendered
    assert "scene number 399 " in rendered


# ------------------------------------------------------------------- alignment
def test_projector_learns_to_identify_scenes():
    """The measure that matters: do a scene's tokens retrieve *that* scene's text?

    Six scenes with distinct visual signatures and distinct lines. An untrained
    projector scores chance (1/6); a working one learns to carry enough about which
    scene it saw for the right line to be the most likely continuation. Loss going
    down would not show this — a projector can lower the loss by emitting generic
    film dialogue while carrying no scene information at all.

    Uses its own core rather than the shared fixture, so the result does not depend
    on what earlier tests did to it.
    """
    torch.manual_seed(0)
    tokenizer = ByteTokenizer()
    cfg = CoreConfig(vocab_size=tokenizer.vocab_size, dim=128, n_layers=2, n_heads=4,
                     n_kv_heads=2, max_position=1024)
    core = ScratchCore(cfg, tokenizer).eval()

    projector = VisionProjector(vision_dim=64, core_dim=cfg.dim, latents=8, resampler_dim=64)
    signatures = [torch.randn(1, 1, 64) * 2 for _ in range(6)]
    lines = ["we should go", "i found the letter", "he was lying",
             "the door is locked", "she never came back", "it is finished"]
    pairs = [
        ScenePair(features=s.repeat(4, 49, 1) + 0.1 * torch.randn(4, 49, 64), text=t)
        for s, t in zip(signatures, lines)
    ]

    before = alignment_score(core, projector, pairs)
    trainer = ProjectorTrainer(
        core, projector, AlignSettings(batch_size=3, learning_rate=3e-4, warmup_steps=20)
    )
    trainer.fit(pairs, steps=250)
    after = alignment_score(core, projector, pairs)

    assert after["accuracy"] > after["chance"] * 3, "must beat chance clearly"
    assert after["accuracy"] > before["accuracy"], "training must improve it"


def test_alignment_freezes_the_core(stack):
    core, _, _ = stack
    projector = VisionProjector(vision_dim=64, core_dim=core.hidden_size, latents=4,
                                resampler_dim=32)
    ProjectorTrainer(core, projector, AlignSettings())
    assert all(not p.requires_grad for p in core.parameters())


def test_projector_state_round_trips(stack, tmp_path):
    core, _, _ = stack
    projector = VisionProjector(vision_dim=64, core_dim=core.hidden_size, latents=4,
                                resampler_dim=32)
    trainer = ProjectorTrainer(core, projector, AlignSettings())
    path = tmp_path / "projector.pt"
    trainer.save(path)

    other = VisionProjector(vision_dim=64, core_dim=core.hidden_size, latents=4,
                            resampler_dim=32)
    ProjectorTrainer(core, other, AlignSettings()).load(path)
    for a, b in zip(projector.state_dict().values(), other.state_dict().values()):
        assert torch.equal(a, b)


# ------------------------------------------------------------------------ eval
def test_retrieval_recall_rewards_finding_the_evidence(stack):
    core, _, _ = stack
    memory = _memory_of([
        "two people talk in a kitchen",
        "Aurelio opens the letter and reads it",
        "a car drives away at night",
        "the house is empty",
    ])
    questions = [Question(question="Aurelio letter", answers=["reads"], evidence=[1])]
    result = retrieval_recall(core, memory, questions, top_k=1)
    assert result["recall"] == 1.0


def test_ordering_is_perfect_on_a_well_formed_memory(memory):
    assert ordering_accuracy(memory)["accuracy"] == 1.0


def test_grounding_counts_only_cited_evidence():
    class FakeAnswer:
        def __init__(self, indices):
            self.scenes = [SceneRecord(index=i, start=0.0, end=1.0) for i in indices]

    questions = [Question(question="q", evidence=[2]), Question(question="q", evidence=[5])]
    result = grounding_rate([FakeAnswer([1, 2]), FakeAnswer([0])], questions)
    assert result["grounded"] == 0.5


def test_question_sets_load_from_jsonl(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps({"question": "who?", "answers": ["her"], "evidence": [1]}) + "\n"
        + json.dumps({"question": "when?", "answers": ["later"]}) + "\n"
    )
    questions = load_questions(path)
    assert len(questions) == 2
    assert questions[0].evidence == [1]


def test_answer_matching_is_lenient_about_phrasing():
    question = Question(question="who?", answers=["the letter"])
    assert question.matches("It was, in fact, THE LETTER!")
    assert not question.matches("a photograph")


def test_watch_says_plainly_when_the_film_memory_to_reopen_is_not_there(tmp_path, monkeypatch, capsys):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import watch

    built = []
    monkeypatch.setattr(watch, "build_stack", lambda args: built.append(args) or (None, None, None))
    monkeypatch.setattr(sys, "argv", ["watch.py", "--memory", str(tmp_path / "gone.pt")])
    with pytest.raises(SystemExit) as stopped:
        watch.main()
    assert stopped.value.code == 2 and not built          # refused before any model is built
    assert "no film memory at" in capsys.readouterr().err


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Who accounts for the missing money?", "local"),       # "count" inside a word
        ("What does the countess say?", "local"),
        ("Count the doors he opens.", "counting"),
        ("How many doors are there?", "counting"),
        ("What is the genre?", "global"),
        ("Why did he prefer the generator?", "local"),          # "genre" is not "generator"
        ("Who is the main character?", "global"),
    ],
)
def test_question_markers_are_whole_words(question, expected):
    """A marker matched anywhere inside a word: "accounts" and "countess" made a question
    a counting one, sent to the wide-recall prompt that asks the core to count scenes."""
    assert classify(question) == expected
