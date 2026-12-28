"""Activities (contract API 2): the owner's library, watching together, books, the radio,
games, cooking — in the reference world — and the brain taking part.

Everything runs against a generated library (``synthetic_library.py``): a 9 s film in
three coloured shots with subtitles (Wren, Osric, Wren), a five-page book, a tone.
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import replace
import threading
import time

import numpy as np

from world.library import EYES_FIT
import pytest
import torch

from synthetic_library import LINES, write_library
from world import Action, World
from world.api import TICK_SECONDS, VERBS, Media, Observation
from world.library import Library, paginate, parse_subtitles, private_address

SOFA_FRONT = (2.8, 2.2, math.pi / 2)        # standing before the sofa, facing it


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> Library:
    return Library(write_library(tmp_path_factory.mktemp("library")))


def _film(library) -> str:
    return library.of_kind("film")[0].id


def _house(library, people=False, start="10:00", **options) -> World:
    return World(people=people, library=library, start=start, **options)


def _on_sofa(world: World, name: str, spot=SOFA_FRONT) -> Observation:
    world.place_agent(name, *spot)
    obs = world.act(name, Action(verb="sit", target="sofa"))
    assert obs.events[0] == "you sat down on the sofa", obs.events
    return obs


def _screen(obs: Observation):
    return next((m for m in obs.media if m.source == "screen"), None)


# ------------------------------------------------------------------ the library --
def test_the_catalogue_indexes_films_books_and_music(library):
    items = library.catalogue()
    assert [i["kind"] for i in items] == ["film", "book", "music"]
    film, book, music = items
    assert film["title"] == "The River Film (2021)" and film["dialogue"] == "srt" and 8.5 < film["duration"] < 9.5
    assert film["id"].startswith("film-") and film["file"] == "films/The.River.Film.2021.mp4"
    assert book["title"] == "The Orchard Keeper" and music["title"] == "The Test Band - Low Hum"
    assert library.pending() == []                              # every film has its words
    assert library.dialogue(film["id"]) == [(s, e, t) for s, e, t in LINES]
    assert library.line_at(film["id"], 4.0) == LINES[1][2] and library.line_at(film["id"], 3.0) == ""
    assert [line[2] for line in library.lines_between(film["id"], 0.0, 4.0)] == [LINES[0][2], LINES[1][2]]
    pages = library.pages(book["id"])
    assert len(pages) == 5 and pages[1].startswith("Chapter 2.") and library.page(book["id"], 9) == ""
    assert np.abs(library.audio(music["id"], 1.0, 0.5)).mean() > 1000            # the tone, not silence


def test_frames_are_framed_exactly_as_the_brain_frames_a_film(library):
    from brain.film.decode import decode_film

    film = library.of_kind("film")[0]
    decoded = decode_film(film.path, fps=1.0, size=64)
    for index, moment in enumerate(decoded.timestamps):
        theirs = (decoded.frames[index].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        assert np.array_equal(library.frame(film.id, moment, 64), theirs)
    assert library.frame(film.id, 1.0, 64)[32, 4].tolist()[0] > 150             # the red shot ...
    assert library.frame(film.id, 7.5, 64)[32, 4].tolist()[2] > 150             # ... and the blue, after a seek
    assert library.frame(film.id, 4.0, 160, "full").shape == (90, 160, 3)        # a screen's whole picture


def test_a_watching_being_sees_the_whole_picture_letterboxed_not_its_middle(library):
    """Its eyes take a square; a widescreen film is letterboxed into it (the whole width, black bars
    above and below), not cut down to its middle, which lost 44% of a 16:9 picture's width."""
    from world.library import EYES_FIT

    film = library.of_kind("film")[0]
    for moment in (0.3, 3.5, 6.5):                                               # the bar left, middle, right
        eyes = library.frame(film.id, moment, 64, EYES_FIT)
        whole = library.frame(film.id, moment, 64, "full")                        # 64 x 36: the whole picture
        assert eyes.shape == (64, 64, 3) and EYES_FIT == "letterbox"
        assert np.array_equal(eyes[14:50], whole)                                 # all of it, every column
        assert not eyes[:14].any() and not eyes[50:].any()                        # the bars
    middle = library.frame(film.id, 0.3, 64)                                     # the old way: the middle only
    assert not np.array_equal(middle, library.frame(film.id, 0.3, 64, EYES_FIT))


def test_subtitle_formats_and_pages():
    vtt = "WEBVTT\n\n00:01.000 --> 00:02.500 line:90%\n<v Wren>Hello there</v>\n\nNOTE x\n\n00:03.000 --> 00:04.000\nBye"
    assert parse_subtitles(vtt) == [(1.0, 2.5, "Hello there"), (3.0, 4.0, "Bye")]
    srt = "1\n00:00:01,500 --> 00:00:03,000\n{\\an8}<i>Two</i>\nlines\n"
    assert parse_subtitles(srt) == [(1.5, 3.0, "Two lines")]
    pages = paginate("A short one.\n\n" + "word " * 1000, 300)
    assert all(len(p) <= 300 for p in pages) and len(pages) > 10 and pages[0].startswith("A short one.")


def test_a_film_without_words_waits_for_the_whisper_host(tmp_path):
    from synthetic_library import write_film

    path = write_film(tmp_path / "Quiet.mp4")
    path.with_suffix(".srt").unlink()
    library = Library(tmp_path)
    assert [i.path for i in library.pending()] == [path]
    (tmp_path / "Quiet.transcript.jsonl").write_text(json.dumps({"start": 1.0, "end": 2.0, "text": "whispered"}) + "\n")
    library = Library(tmp_path)
    assert library.pending() == [] and library.dialogue(library.of_kind("film")[0].id) == [(1.0, 2.0, "whispered")]


def test_the_library_service_is_for_the_home_network_only(library):
    from fastapi.testclient import TestClient

    from world.library import create_app

    assert private_address("192.168.1.20") and private_address("10.0.0.5") and private_address("127.0.0.1")
    assert private_address("::1") and private_address("fe80::1") and private_address("::ffff:192.168.0.2")
    assert not private_address("8.8.8.8") and not private_address("2001:4860::8888") and not private_address("x")
    client = TestClient(create_app(library))
    film = _film(library)
    assert [i["kind"] for i in client.get("/catalogue").json()["items"]] == ["film", "book", "music"]
    frame = client.get(f"/film/{film}/frame", params={"t": 4.0, "size": 32})
    assert frame.status_code == 200 and len(frame.content) == 32 * 32 * 3 and frame.headers["x-width"] == "32"
    assert client.get(f"/film/{film}/dialogue").json()["lines"][1][2] == LINES[1][2]
    assert client.get(f"/file/{film}", headers={"Range": "bytes=0-99"}).status_code == 206
    assert client.get("/film/nothing/frame").status_code == 404
    remote = TestClient(create_app(library), client=("8.8.8.8", 4000))
    assert remote.get("/catalogue").status_code == 403


# ----------------------------------------------------------- watching together --
def test_the_film_is_seen_only_while_looking_at_the_tv(library):
    world = _house(library)
    world.join("Ada")
    _on_sofa(world, "Ada")
    idle = _screen(world.observe("Ada"))
    assert idle.item == "" and f"The River Film (2021) [{_film(library)}]" in idle.text   # the library on the screen
    obs = world.act("Ada", Action(verb="watch", target="tv"))
    assert obs.events == ["you put on The River Film (2021)"]
    assert world.log[-1][2:] == ("watch", "tv", "you put on The River Film (2021)")    # the choice is logged
    screen = _screen(obs)
    assert screen.item == _film(library) and screen.playing and screen.frame_size == 224
    assert screen.frame == library.frame(screen.item, screen.position, 224, EYES_FIT).tobytes()
    tv = next(s for s in obs.seen if s.id == "tv")
    assert tv.kind == "television" and tv.state == {"lit": True, "playing": True}
    obs = world.act("Ada", Action(look=(-1.4, 0.0)))                   # looks away
    assert _screen(obs) is None
    obs = world.act("Ada", Action(look=(1.4, 0.0)))
    assert _screen(obs) is not None
    world.set_media("Ada", 0)
    assert _screen(world.act("Ada", Action())).frame is None             # no frames asked for: the rest still comes
    world.place_agent("Ada", 3.0, 6.0, -math.pi / 2)                     # the bedroom, beyond the wall
    obs = world.act("Ada", Action())
    assert _screen(obs) is None and not [h for h in obs.heard if h.speaker == "film"]


def test_its_dialogue_is_heard_and_pause_and_seek_work(library):
    world = _house(library)
    world.join("Ada")
    _on_sofa(world, "Ada")
    world.act("Ada", Action(verb="watch", target="tv"))
    heard, subtitles, sounds = [], set(), set()
    for _ in range(30):                                                  # 6 s of film
        obs = world.act("Ada", Action())
        heard += [h for h in obs.heard if h.speaker == "film"]
        subtitles.add(_screen(obs).text)
        sounds |= {s.kind for s in obs.sounds}
    assert [h.text for h in heard] == [LINES[0][2], LINES[1][2]]
    assert all(0.12 <= h.loudness < 1.0 and h.distance > 2.0 for h in heard)
    assert {LINES[0][2], LINES[1][2]} <= subtitles and "film" in sounds
    tv = world.activities.control("pause", "tv")
    assert tv["ok"] and not tv["state"]["playing"]
    paused = _screen(world.act("Ada", Action())).position
    for _ in range(10):
        obs = world.act("Ada", Action())
    assert _screen(obs).position == paused and not _screen(obs).playing and not obs.heard
    world.activities.control("seek", "tv", seconds=6.4)
    world.activities.control("resume", "tv")
    for _ in range(3):
        obs = world.act("Ada", Action())
    assert _screen(obs).text == LINES[2][2]
    assert _screen(obs).frame == library.frame(_film(library), _screen(obs).position, 224, EYES_FIT).tobytes()
    world.activities.control("seek", "tv", seconds=0.0)
    assert world.activities.control("stop", "tv")["ok"]
    assert _screen(world.act("Ada", Action())).item == ""


def test_sitting_on_the_sofa_together_is_watching_together(library):
    world = _house(library)
    world.join("Ada")
    world.join("Owner", "visitor")
    _on_sofa(world, "Owner", (2.2, 2.2, math.pi / 2))
    obs = _on_sofa(world, "Ada")                                          # beside the owner: the sofa seats two
    assert obs.body.position[:2] == (2.85, 3.1)
    world.act("Ada", Action(verb="watch", target="tv"))
    assert _screen(world.act("Ada", Action())).shared_with == ["Owner"]
    world.act("Owner", Action(look=(-1.4, 0.0)))                           # the owner looks away
    assert _screen(world.observe("Ada")).shared_with == []


def test_a_being_alone_chooses_a_film_and_people_put_films_on(library):
    world = _house(library)
    world.join("Ada")
    _on_sofa(world, "Ada")
    film = _film(library)
    obs = world.act("Ada", Action(verb="watch", target=f"tv:{film}"))    # chosen from the menu, by id
    assert obs.events == ["you put on The River Film (2021)"] and _screen(obs).frame is not None
    history = world.activities.history[-1]
    assert history[1:4] == ("Ada", "play", film)
    assert world.act("Ada", Action(verb="watch", target="tv:film-nothing")).events == ["there is no film called film-nothing"]
    house = _house(library, people=True, start="17:05", seed=1)
    house.run(35 * 60)                                                      # Tobias is home, sits, puts a film on
    assert ("Tobias", "play", film) in [h[1:4] for h in house.activities.history]
    assert house.activities.screens["tv"].played == [film]
    assert any(text.startswith("Let's put a film on") for _, who, text in house.transcript if who == "Tobias")


def test_reading_turns_pages(library):
    world = _house(library)
    world.join("Ada")
    world.place_agent("Ada", 10.9, 2.0, 0.0)                              # at the study shelf
    book = library.of_kind("book")[0]
    seen = [s for s in world.observe("Ada").seen if s.id == book.id]
    assert seen and seen[0].kind == "book" and seen[0].state.get("title") == "The Orchard Keeper"
    obs = world.act("Ada", Action(verb="read", target=book.id))
    assert obs.events == ["you took The Orchard Keeper", "you opened The Orchard Keeper at page 1 of 5"]
    page = next(m for m in obs.media if m.source == "book")
    assert (page.item, page.position, page.duration, page.text) == (book.id, 1.0, 5.0, library.page(book.id, 1))
    events = []
    for _ in range(int(60 / TICK_SECONDS)):
        obs = world.act("Ada", Action())
        events += obs.events
    assert "you turned the page: page 2 of 5" in events
    assert next(m for m in obs.media if m.source == "book").position >= 2
    assert world.act("Ada", Action(verb="read", target=book.id)).events[0].startswith("you turned the page")
    at = next(m for m in world.observe("Ada").media if m.source == "book").position
    world.act("Ada", Action(verb="drop"))
    assert not [m for m in world.act("Ada", Action()).media if m.source == "book"]
    world.act("Ada", Action(verb="grab", target=book.id))
    obs = world.act("Ada", Action(verb="read"))
    assert obs.events == [f"you opened The Orchard Keeper at page {int(at)} of 5"]   # its bookmark
    world.place_agent("Ada", 10.9, 2.5, 0.0)
    world.act("Ada", Action(verb="drop"))
    world.act("Ada", Action(verb="grab", target="book"))
    obs = world.act("Ada", Action(verb="read"))
    assert obs.events[0].startswith("you opened Notes on Clouds at page 1 of")    # the house's own book


def test_the_radio_plays_the_owners_music(library):
    world = _house(library)
    world.join("Ada")
    world.place_agent("Ada", 10.15, 6.9, math.pi / 2)                     # at the counter, the radio ahead
    menu = next(m for m in world.observe("Ada").media if m.source == "music")
    assert "Low Hum [" in menu.text and not menu.playing
    obs = world.act("Ada", Action(verb="listen", target="radio"))
    assert obs.events == ["you turned on the radio: The Test Band - Low Hum"]
    music = next(m for m in world.act("Ada", Action()).media if m.source == "music")
    assert music.playing and music.title == "The Test Band - Low Hum"
    assert "music" in {s.kind for s in world.act("Ada", Action()).sounds}
    world.place_agent("Ada", 1.0, 6.0, 0.0)                               # the bedroom: too far to make out
    assert not world.act("Ada", Action()).media


def test_playing_ball_throw_and_catch(library):
    world = _house(library)
    world.join("Ada")
    world.join("Owner", "visitor")
    world.place_agent("Ada", 2.0, 1.0, 0.0)
    world.place_agent("Owner", 4.5, 1.0, math.pi)                          # facing each other, 2.5 m apart
    world.move_thing("ball", "floor", (2.3, 1.0))
    assert world.act("Ada", Action(verb="grab", target="ball")).events == ["you picked up the ball"]
    events = world.act("Ada", Action(verb="play", target="Owner")).events
    assert events == ["you threw the ball to Owner"]
    for _ in range(3):
        world.act("Ada", Action())
    assert world.agent("Owner").holding == "ball"                         # a visitor facing it catches
    world.act("Owner", Action(verb="play", target="Ada"))                  # Ada's hands are not out: it drops
    for _ in range(3):
        events = world.act("Ada", Action()).events
        if "the ball bounced past you" in events:
            break
    assert "the ball bounced past you" in events and world.things["ball"].on == "floor"
    world.place_agent("Owner", 4.5, 1.0, math.pi)
    world.move_thing("ball", "floor", (4.2, 1.0))
    world.act("Owner", Action(verb="grab", target="ball"))
    world.act("Ada", Action(verb="play"))                                  # hands out
    world.act("Owner", Action(verb="play", target="Ada"))
    caught = []
    for _ in range(3):
        caught += world.act("Ada", Action(verb="play")).events
    assert "you caught the ball" in caught and world.agent("Ada").holding == "ball"
    assert world.activities.games[-1]["caught"] is True


def test_hide_and_find_is_a_false_belief_game(library):
    """The owner hides the ball while the being is away: it last saw the ball in the
    basket, searches there first, and finds it in the box."""
    world = _house(library)
    world.join("Ada")
    world.join("Owner", "visitor")
    world.move_thing("ball", "basket")
    world.place_agent("Ada", 3.4, 2.2, math.pi / 4)                       # sees the basket and the ball
    assert any(s.id == "ball" for s in world.observe("Ada").seen)
    world.place_agent("Ada", 6.0, 6.5, math.pi / 2)                        # away in the hall, facing the mirror
    world.observe("Ada")
    world.place_agent("Owner", 4.2, 2.8, math.pi / 2)
    world.act("Owner", Action(verb="grab", target="ball"))
    events = world.act("Owner", Action(verb="play", target="hide")).events
    assert events == ["you are hiding the ball from Ada"]
    assert "Owner is hiding the ball from you" in world.observe("Ada").events
    world.place_agent("Owner", 9.8, 2.3, math.pi / 2)                      # at the desk with the box
    world.act("Owner", Action(verb="open", target="box"))
    world.act("Owner", Action(verb="put", target="box"))
    world.act("Owner", Action(verb="close", target="box"))
    assert "Owner hid the ball: find it!" in world.act("Ada", Action()).events
    game = world.activities.hide
    assert game.hidden == "box" and game.last_seen == "basket" and not game.saw_it_hidden
    world.place_agent("Ada", 4.0, 2.9, math.pi / 2)                        # it looks where it last saw it
    for _ in range(4):
        world.act("Ada", Action())
    world.place_agent("Ada", 9.6, 2.4, math.pi / 2)
    world.act("Ada", Action(verb="open", target="box"))
    events = []
    for _ in range(3):
        events += world.act("Ada", Action()).events
    assert "you found the ball!" in events
    score = game.score()
    assert score["found"] and score["first_search"] == "basket" and score["false_belief_search"]
    assert score["searched"][0] == "basket" and "box" in score["searched"] and score["seconds"] > 0


def test_lantern_path_takes_turns_and_has_a_winner(library):
    world = _house(library)
    world.join("Ada")
    world.join("Owner", "visitor")
    world.place_agent("Ada", 10.0, 2.5, math.pi / 2)
    world.place_agent("Owner", 10.6, 2.5, math.pi / 2)
    assert world.act("Ada", Action(verb="play", target="board")).events == ["you moved the token to stone 1"]
    assert world.act("Ada", Action(verb="play", target="board")).events == ["you moved the token to stone 2"]
    world.act("Ada", Action())                                             # a tick without a step: its turn ends
    assert world.act("Ada", Action(verb="play", target="board")).events == ["it is the other player's turn"]
    events = world.act("Owner", Action(verb="play", target="board:3")).events
    assert events == ["you moved the token to stone 3", "you moved the token to stone 4",
                      "you moved the token to stone 5", "the token fell in the stream: back to stone 3"]
    assert "Owner moved the token to stone 3: your turn" in world.observe("Ada").events
    assert world.act("Owner", Action(verb="play", target="board")).events == ["it is Ada's turn"]
    moves = {"Ada": "board:3", "Owner": "board:2"}
    for turn in range(20):
        name = ("Ada", "Owner")[turn % 2]
        board = world.activities.board
        if board.over:
            break
        steps = min(int(moves[name].split(":")[1]), 15 - board.token)
        world.act(name, Action(verb="play", target=f"board:{steps}"))
    board = world.activities.board
    assert board.over and board.winner in ("Ada", "Owner") and board.token == 15
    assert world.activities.games[-1]["game"] == "board"


def test_cooking_makes_a_meal_that_gives_more_energy(library):
    world = _house(library)
    world.join("Ada")
    agent = world.agent("Ada")
    agent.needs.energy = 0.2
    world.place_agent("Ada", 8.4, 6.8, math.pi / 2)
    for thing in ("eggs", "potatoes"):
        assert world.act("Ada", Action(verb="grab", target=thing)).events[0] == f"you picked up the {thing}"
        world.place_agent("Ada", 10.9, 5.5, 0.0)
        assert world.act("Ada", Action(verb="put", target="stove")).events == [f"you put the {thing} on the stove"]
        world.place_agent("Ada", 8.4, 6.8, math.pi / 2)
    world.place_agent("Ada", 10.9, 5.5, 0.0)
    assert world.act("Ada", Action(verb="eat", target="eggs")).events == ["you cannot eat the eggs"]   # not raw
    obs = world.act("Ada", Action(verb="cook", target="stove"))
    assert obs.events == ["you started cooking the eggs and the potatoes"]
    obs = world.act("Ada", Action(look=(0.0, -0.5)))                       # looks down at it
    assert next(s for s in obs.seen if s.id == "stove").state == {"lit": True}
    assert world.act("Ada", Action(verb="touch", target="stove")).events == ["you burned your hand on the stove"]
    events = []
    for _ in range(int(30 / TICK_SECONDS) + 2):
        events += world.act("Ada", Action()).events
    assert "the meal is ready" in events and "eggs" not in world.things and "potatoes" not in world.things
    meal = world.things["meal"]
    assert meal.on == "stove" and meal.food == pytest.approx(min(1.0, 0.1 + 1.4 * (0.25 + 0.2)))
    before = agent.needs.energy
    assert world.act("Ada", Action(verb="eat", target="meal")).events == ["you ate the meal"]
    assert agent.needs.energy - before > 0.25 + 0.2                        # more than the two raw
    assert set(world.restock()) >= {"eggs", "potatoes"}                     # Marit brings more


def test_the_new_verbs_are_appended_and_a_world_without_them_says_so():
    assert VERBS[:16] == ("none", "grab", "drop", "put", "open", "close", "eat", "drink", "sit", "lie", "stand",
                          "sleep", "wake", "point", "wave", "touch")
    assert VERBS[16:21] == ("watch", "read", "play", "listen", "cook")      # API 3 appends after them
    plain = World(people=False, activities=False)
    plain.join("Ada")
    assert plain.act("Ada", Action(verb="watch")).events == ["there is nothing to watch here"]
    bare = World(people=False)                                               # no library: the house still plays
    bare.join("Ada")
    _on_sofa(bare, "Ada")
    assert bare.act("Ada", Action(verb="watch", target="tv")).events == ["there is nothing to watch"]
    assert not bare.observe("Ada").media


# -------------------------------------------------------------- over the socket --
uvicorn = pytest.importorskip("uvicorn")


@contextlib.contextmanager
def _serving(world):
    import socket as sockets

    from world.server import create_app

    with sockets.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    from test_world_server import ADMIN, BEING

    server = uvicorn.Server(uvicorn.Config(create_app(world, "lockstep", admin_token=ADMIN, being_token=BEING),
                                           host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        assert time.time() < deadline
        time.sleep(0.02)
    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(10)


def test_over_the_socket_frames_follow_and_the_owner_has_the_remote(library):
    from websockets.sync.client import connect

    from test_world_server import ADMIN, BEING

    from world.client import RemoteWorld

    world = _house(library)
    with _serving(world) as port:
        remote = RemoteWorld(f"ws://127.0.0.1:{port}/ws", media_size=64, token=BEING)
        remote.join("Ada")
        world.place_agent("Ada", *SOFA_FRONT)
        remote.act("Ada", Action(verb="sit", target="sofa"))
        with connect(f"ws://127.0.0.1:{port}/ws") as owner:
            owner.send(json.dumps({"type": "join", "name": "Owner", "kind": "visitor", "token": ADMIN}))
            assert json.loads(owner.recv(timeout=10))["type"] == "joined"
            owner.send(json.dumps({"type": "catalogue"}))
            owner.send(json.dumps({"type": "screen", "op": "play", "item": _film(library)}))
            replies = {}
            while len(replies) < 2:
                message = json.loads(owner.recv(timeout=10))
                if message["type"] in ("catalogue", "control"):
                    replies[message["type"]] = message
            assert [i["kind"] for i in replies["catalogue"]["items"]] == ["film", "book", "music"]
            assert replies["control"]["ok"] and replies["control"]["state"]["playing"]
        obs = remote.act("Ada", Action())
        screen = _screen(obs)
        assert screen.frame_size == 64 and screen.frame == library.frame(screen.item, screen.position, 64, EYES_FIT).tobytes()
        old = RemoteWorld(f"ws://127.0.0.1:{port}/ws", token=BEING)          # a client from before API 2 ...
        with connect(f"ws://127.0.0.1:{port}/ws") as plain:
            plain.send(json.dumps({"type": "join", "name": "Kit", "kind": "being", "token": BEING}))
            message = json.loads(plain.recv(timeout=10))
            assert message["type"] == "observation" and message["frames"] == 0   # ... gets no bytes it did not ask for
        import urllib.request

        catalogue = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/library/catalogue").read())
        assert len(catalogue["items"]) == 3
        del old


# ----------------------------------------------------------------- the brain --
def _tiny_core():
    from brain.core import ByteTokenizer, CoreConfig, ScratchCore

    torch.manual_seed(0)
    tokenizer = ByteTokenizer()
    cfg = CoreConfig(vocab_size=tokenizer.vocab_size, dim=64, n_layers=2, n_heads=4, n_kv_heads=2,
                     max_position=4096)
    return ScratchCore(cfg, tokenizer).eval()


def test_after_watching_the_film_its_memory_holds_the_scenes_and_answers(library):
    """Plumbing, not quality: the being watches the film on the sofa (through
    ``Being.perceive``, as in life); its memory then holds the film's three scenes, cut
    where the shots change, with what was said in each, and answers a question about
    it through the film-QA path with citations — a tiny random core does the talking."""
    from brain.embodiment.activities import media_frame, mind_of, subscribe, unsubscribe
    from brain.embodiment.life import Being
    from test_embodiment import tiny

    cfg = tiny("text,vision,scene")
    world = _house(library)
    being = Being("Ada", world)
    being.join()
    world.place_agent("Ada", *SOFA_FRONT)
    being.send(Action(verb="sit", target="sofa"), "none")
    being.send(Action(verb="watch", target="tv"), "none")
    episodes = []
    subscribe(episodes.append)
    try:
        texts, foveated = [], 0
        for _ in range(int(9.5 / TICK_SECONDS)):
            moment = being.perceive(cfg)
            texts.append(moment.heard_text)
            screen = _screen(moment.observation)
            if screen is not None and screen.frame is not None:     # its eyes are on the film
                foveated += torch.equal(being.views[-1], media_frame(screen, cfg.image_size))
            being.send(Action(), "none")
        assert foveated >= 40
        assert any(t.kind == "film" and t.name == "The River Film (2021)" for t in moment.tokens)
        assert any(f"film: {LINES[1][2]}" in t for t in texts)                 # the dialogue, in the text stream
        memory = mind_of(being).films.memory("river")
    finally:
        unsubscribe(episodes.append)
    assert memory is not None and memory.title == "The River Film (2021)"
    assert len(memory.scenes) == 3, [(s.start, s.end, s.dialogue) for s in memory.scenes]
    assert [s.dialogue for s in memory.scenes] == [line[2] for line in LINES]
    assert [round(s.start) for s in memory.scenes] == [0, 3, 6]
    assert len(episodes) == 3 and episodes[1]["title"] == "The River Film (2021)"
    answer = mind_of(being).films.ask(_tiny_core(), "Who said the river has it now?", max_new_tokens=6)
    assert answer.kind == "local" and answer.citations
    assert any("Osric" in s.dialogue for s in answer.scenes)
    later = mind_of(being).films.ask(_tiny_core(), "What happened after the lantern?", max_new_tokens=6)
    assert later.kind == "temporal" and later.citations
    assert any("river" in t.lower() for t in mind_of(being).films.recall("lantern river"))


def test_alone_it_chooses_what_to_watch_by_curiosity_and_its_choice_is_logged(library):
    """No visitor: the motor cortex chose ``watch tv`` on an idle television, and the
    chooser filled in a film from the menu the screen shows; the film plays and its
    frames and subtitles reach the being. Learning progress rewards it; a film it is
    bored with, it moves on from."""
    from brain.embodiment.activities import ActivityChooser, mind_of
    from brain.embodiment.life import Being
    from test_embodiment import tiny

    cfg = tiny("text,scene")
    world = _house(library)
    being = Being("Ada", world)
    being.join()
    world.place_agent("Ada", *SOFA_FRONT)
    being.send(Action(verb="sit", target="sofa"), "none")
    being.perceive(cfg)
    obs = being.send(Action(verb="watch", target="tv"), "none")
    film = _film(library)
    assert being.last_action.target == f"tv:{film}" and obs.events == ["you put on The River Film (2021)"]
    assert world.log[-1][2:] == ("watch", f"tv:{film}", "you put on The River Film (2021)")
    tick, verb, item, title, why = mind_of(being).chooser.choices[-1]
    assert (verb, item, title, why) == ("watch", film, "The River Film (2021)", "the television was idle")
    rewards, subtitles = [], set()
    for _ in range(30):
        being.perceive(cfg)
        after = being.send(Action(), "none")
        from brain.embodiment.activities import reward
        rewards.append(reward(being, after))
        subtitles.add(_screen(after).text)
        assert _screen(after).frame is not None
    assert LINES[1][2] in subtitles and min(rewards) >= 0.0
    chooser = mind_of(being).chooser
    assert chooser.curiosity.streams[f"film:{film}"].visits >= 25            # what it took in is tracked
    # Learning progress is what rewards it: error that falls (here the brain's own
    # surprise, passed in) pays; company pays a little on top.
    screen = _screen(after)
    falling = [chooser.reward(replace(after, heard=[], media=[replace(screen, shared_with=[])]), surprise=1.0 / (1 + k))
               for k in range(20)]
    assert max(falling) > 0.0
    together = chooser.reward(replace(after, heard=[], media=[replace(screen, shared_with=["Owner"])]), surprise=0.05)
    assert together >= 0.02
    chooser = ActivityChooser(seed=1)
    chooser.flat["film:a"] = 1000                                           # bored with a
    assert chooser.pick("film", [("a", "A"), ("b", "B")]) == ("b", "B")      # moves on
    chooser.curiosity.observe("film:b", 0.5)
    assert chooser.pick("film", [("b", "B"), ("c", "C")]) == ("c", "C")      # never tried first


def test_the_owners_page_has_the_remote(library):
    """The owner's page (headless Chromium): the films are listed, Put on plays one in
    the world, the subtitle shows, the page's own player follows the film, pause works."""
    import os
    import subprocess

    from test_world_server import ADMIN, ROOT, _node

    node_path = _node()
    world = _house(library)
    with _serving(world) as port:                                    # no being: it ticks in real time
        out = subprocess.run(["node", str(ROOT / "tests" / "world_tv.js"), f"http://127.0.0.1:{port}"],
                             capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, NODE_PATH=node_path, WORLD_JOIN_TOKEN=ADMIN))
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["errors"] == []
    assert report["subtitle"] in [line[2] for line in LINES]
    assert report["source"] == f"/library/file/{_film(library)}"
    assert "paused" in report["status"]
    assert world.activities.history[0][1:4] == ("Owner", "play", _film(library))


def _page(item: str, title: str, page: int, text: str, source: str = "book") -> Observation:
    """An observation with one page of ``item`` in front of it, as a world gives it."""
    return Observation(agent="Kit", tick=page, clock=10.0, day=0,
                       media=[Media(source=source, title=title, item=item, position=float(page),
                                    duration=5.0, text=text)])


def test_the_pages_it_read_are_still_known_after_a_restart(tmp_path):
    """What it read is kept with what it watched: the books and the pages it read on its
    computer (known by their address, which is no file name) come back in a fresh mind,
    each page as it was read."""
    from brain.embodiment.activities import ActivityMind

    address = "http://127.0.0.1:8080/page?q=clouds and rain"
    mind = ActivityMind()
    for number, text in ((1, "The lantern was lit at dusk."), (2, "Wren carried it to the river.")):
        mind.observe(_page("book-notes", "Notes on Clouds", number, text))
    mind.observe(_page(address, "Clouds & Rain", 1, "Clouds are made of droplets.", source="computer"))
    mind.save(tmp_path / "activities")

    fresh = ActivityMind().load(tmp_path / "activities")
    assert fresh.books.order == ["book-notes", address]
    assert fresh.books.titles == {"book-notes": "Notes on Clouds", address: "Clouds & Rain"}
    pages = [(s.start, s.dialogue) for s in fresh.books.books["book-notes"].scenes]
    assert pages == [(1.0, "The lantern was lit at dusk."), (2.0, "Wren carried it to the river.")]
    assert fresh.books.books[address].scenes[0].dialogue == "Clouds are made of droplets."


def test_an_activity_token_says_nothing_of_company_in_a_slot_that_means_its_own():
    """``own`` on a scene token means its own voice or what its own action did; a thing is
    never its own. An activity is a thing token, so watching with someone must not set it
    (it once did: company read as "my own voice" to the scene cortex). The token keeps the
    width the brain was built with."""
    from types import SimpleNamespace

    from brain.embodiment.activities import _tokens
    from brain.embodiment.senses import FEATURES, GEOMETRY

    def token(shared_with):
        moment = SimpleNamespace(tokens=[])
        _tokens(moment, [Media(source="screen", title="The River Film", item="film-1", position=3.0,
                               duration=9.0, shared_with=shared_with)], room=16)
        return moment.tokens[0]

    alone, together = token([]), token(["Ada"])
    assert len(alone.features) == len(together.features) == len(FEATURES)
    assert alone.features[GEOMETRY.index("own")] == together.features[GEOMETRY.index("own")] == 0.0
    assert alone.features == together.features and alone.kind == together.kind == "film"


def test_a_life_keeps_what_it_watched_and_read_across_a_restart(tmp_path, library, monkeypatch):
    """The life (``live_in_world.Living``) watches the film on the sofa and reads a page of
    a book, saves and stops; started again from the same folders, it still knows the film's
    scenes and the page it read (``<state dir>/memory/activities``, beside its life memory).
    A life that never kept any starts with nothing."""
    from types import SimpleNamespace

    import live_in_world
    from test_embodiment import tiny

    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False, **options: (lambda i: _house(library)))
    args = SimpleNamespace(
        world="inprocess", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Ada", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", voice="",
        consult=[], no_mind=True, fast=True, total_steps=100, seed=0, owner="Owner")
    cfg = tiny("text,scene")
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    being, world = living.being, living.world
    assert being.activity is not None and not being.activity.films.films and not being.activity.books.books

    world.place_agent(being.name, *SOFA_FRONT)
    being.send(Action(verb="sit", target="sofa"), "none")
    being.send(Action(verb="watch", target="tv"), "none")
    for _ in range(int(9.5 / TICK_SECONDS)):
        being.perceive(cfg)
        being.send(Action(), "none")
    being.send(Action(verb="stand"), "none")
    book = library.of_kind("book")[0]
    world.place_agent(being.name, 10.9, 2.0, 0.0)                         # at the study shelf
    being.send(Action(verb="read", target=book.id), "none")
    for _ in range(3):
        being.perceive(cfg)
        being.send(Action(), "none")
    living.save()
    living.close()

    again = live_in_world.Living(args, cfg, torch.device("cpu"))
    try:
        films, books = again.being.activity.films, again.being.activity.books
        film = films.memory("river")
        assert film is not None and film.title == "The River Film (2021)"
        assert [line[2] for line in LINES] == [s.dialogue for s in film.scenes]
        assert books.titles[book.id] == "The Orchard Keeper"
        assert books.books[book.id].scenes[0].dialogue == library.page(book.id, 1)
    finally:
        again.close()


def test_a_long_run_of_films_and_pages_keeps_nothing_that_grows_with_it():
    """A life runs for months, and every film scene and page it takes in is an episode.
    Nothing reads them back from the diaries (the lifelog keeps what it watched and read
    from the observations themselves), so a diary holds only what grows with the films and
    books it knows, never with the episodes; every episode still reaches every subscriber,
    as it is made."""
    from collections import deque

    from brain.embodiment.activities import CLOSE_TICKS, ActivityMind, subscribe, unsubscribe

    mind, heard = ActivityMind(), []
    subscribe(heard.append)
    try:
        for number in range(1, 1501):                        # 1,500 pages of three books
            item = f"book-{number % 3}"
            mind.observe(_page(item, f"Book {number % 3}", number, f"Page {number} of {item}."))
        for viewing in range(40):                           # forty sittings, two films
            item, start = f"film-{viewing % 2}", 20.0 * (viewing // 2)
            for tick in range(5):
                mind.observe(Observation(agent="Kit", tick=tick, clock=20.0, day=viewing, media=[
                    Media(source="screen", title=f"Film {viewing % 2}", item=item, position=start + tick,
                          duration=900.0, text=f"Line {viewing}.{tick}")]))
            for tick in range(CLOSE_TICKS):                 # it looks away: the sitting closes
                mind.observe(Observation(agent="Kit", tick=100 + tick, clock=20.0, day=viewing))
    finally:
        unsubscribe(heard.append)

    pages = [e for e in heard if e["kind"] == "book"]
    scenes = [e for e in heard if e["kind"] == "film"]
    assert len(pages) == 1500 and len(scenes) == 40          # every episode handed on, once
    assert pages[-1]["title"] == "Book 0" and pages[-1]["dialogue"] == "Page 1500 of book-0."
    assert scenes[-1]["item"] == "film-1" and "Line 39.0" in scenes[-1]["dialogue"]
    for diary, known in ((mind.books, 3), (mind.films, 2)):
        held = {name: len(value) for name, value in vars(diary).items()
                if isinstance(value, (list, dict, deque))}
        assert all(size <= known for size in held.values()), held
    assert len(mind.books.books["book-0"].scenes) == 500 and len(mind.films.films["film-1"].scenes) == 20
