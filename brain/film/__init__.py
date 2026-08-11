"""Watching a film and answering questions about it — what this project is for."""

from .ask import Answer, FilmQuestioner, ask, classify, parse_timecode
from .decode import FilmFrames, decode_film, encode_frames, find_films
from .memory import Chapter, FilmMemory, SceneRecord
from .prompt import build_inputs, fit_scenes, token_budget
from .watch import FilmWatcher, WatchSettings

__all__ = [
    "Answer",
    "Chapter",
    "FilmFrames",
    "FilmMemory",
    "FilmQuestioner",
    "FilmWatcher",
    "SceneRecord",
    "WatchSettings",
    "ask",
    "build_inputs",
    "classify",
    "decode_film",
    "encode_frames",
    "find_films",
    "fit_scenes",
    "parse_timecode",
    "token_budget",
]
