"""The diary: each night a short entry about its day — and nothing in it that did not happen.

Written at the start of the night (``diary_phase``, run first by ``run_night`` when the
living loop provides it) or on demand (``/diary write`` in ``talk.py``), from the
lifelog of the day:

1. **Grounded claims.** The day's rows become claims, **as data** (no first-person line is
   written for it), each carrying the rows that support it: who it talked with and where,
   one thing each said (verbatim), what it did ("you picked up the cup" -> "picked up the
   cup"), where things were, what it watched or read, how it felt, what it asked a model.
2. **Its own words.** Its own speech (or the voice, if one is configured) is given only
   those claims, as a list under the day's date, with no instruction: what it writes is
   its own.
3. **Checked.** Every sentence of what came back is checked against the day's rows
   (``verify``): each of its content words must occur in the day's rows; a quote must
   be a row's exact words; a person must have been in the place, or with the thing,
   the sentence puts them with; a part of the day must match the rows' times. What
   fails is dropped (or, with ``mark=True``, kept and marked "[not in my memory]"), and
   listed with why — so it cannot write that something happened that did not.
   If nothing it wrote survives, the entry is the claims themselves (data).

Kept beside the checkpoint: ``<checkpoint>.diary.jsonl`` (every entry, with the rows
behind each sentence) and ``<checkpoint>.diary.md`` (readable). ``since_last_visit``
answers "what did you do while I was gone?" from the lifelog between a person's last
meeting and this one, and the diary entries written in between.

Honest limit: the check is lexical and structural. It catches an invented person,
place, thing, quote, time of day, or a person put somewhere they were not; it cannot
catch a sentence that recombines words that each occur in the day into a claim the rows
do not make in a way it does not test (say, swapping who gave what to whom).
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from .lifelog import content_words, row_text, words
from .people import MEETING_GAP, ago

#: Words a diary sentence may use without a row saying them: how sentences are put
#: together, not what happened.
GLUE = frozenset("""
today day morning afternoon evening night later then first after before also again while
saw see seen met meet talked talk spoke speak said say told tell heard hear felt feel
was were went came come did had got spent time times some many few lot little bit long
someone people person thing things together around about during whole quite really
asked ask answered watched watching read reading listened listening played playing
which who whom one two three four five several mostly most once
""".split())
PARTS = {"morning": (5, 12), "afternoon": (12, 17), "evening": (17, 22), "night": (22, 29)}
MARK = "[not in my memory]"


# ------------------------------------------------------------------ the house's clock
def house_wall(t: float) -> dt.datetime:
    """The house's wall clock at Unix time ``t``, naive: what the clock on its kitchen wall
    says (``world/locale.json``: Europe/Oslo, summer time and all), the clock its night is
    kept by, whatever zone this machine keeps. A day, a part of the day and a date in its
    diary and its recollections are the house's."""
    from world.locale import load_locale

    return load_locale().at(dt.datetime.fromtimestamp(float(t), dt.timezone.utc)).replace(tzinfo=None)


def house_stamp(wall: dt.datetime) -> float:
    """The Unix time at which the house's wall clock says ``wall`` (naive). In the hour summer
    time skips, as if it had not; in the hour it repeats, its first time (``Locale.utc_offset``).
    So a day of the house is 23 or 25 hours long when the clocks change, as it is."""
    from world.locale import load_locale

    hours = wall.hour + wall.minute / 60.0 + (wall.second + wall.microsecond / 1e6) / 3600.0
    offset = load_locale().utc_offset(wall.date(), hours)
    return (wall - dt.timedelta(hours=offset)).replace(tzinfo=dt.timezone.utc).timestamp()


# ------------------------------------------------------------------ the day
def span_rows(life, t0: float, t1: float, limit: int = 20_000) -> List[Dict[str, object]]:
    """The lifelog rows from ``t0`` up to ``t1``, at most the last ``limit`` of them, each with
    its id."""
    lo, hi = life.log.time_range(t0, t1)
    return life.log.rows(range(max(lo, hi - limit), hi))


def _as_data(text: str) -> str:
    """An event the world told it ("you picked up the cup") as data about it: "picked up the cup",
    never a first-person line written for it."""
    text = re.sub(r"^you\s+", "", text.strip())
    text = re.sub(r"\byourself\b", "itself", text)
    text = re.sub(r"\byour\b", "its", text)
    return re.sub(r"\byou\b", "it", text)


def claims(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Claims about these rows, as data (no first-person line), each with the row ids that
    support it."""
    out: List[Dict[str, object]] = []

    def add(text: str, support: Sequence[Dict[str, object]]) -> None:
        if text and support:
            out.append({"text": text, "rows": sorted({int(r["id"]) for r in support})})

    talked: Dict[str, List[Dict[str, object]]] = {}
    seen: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        name = str(row.get("name") or "")
        if row.get("k") == "heard" and row.get("who") and name:
            talked.setdefault(name, []).append(row)
        elif row.get("k") == "scene" and row.get("who") and name:
            seen.setdefault(name, []).append(row)
    for name, said in sorted(talked.items(), key=lambda item: -len(item[1])):
        places = Counter(r.get("place") for r in said if r.get("place"))
        place = places.most_common(1)[0][0] if places else ""
        add(f"talked with {name}" + (f" in the {place}" if place else "") + ".",
            [r for r in said if not place or r.get("place") == place])
    for name, rows_ in seen.items():
        if name in talked:
            continue
        places = Counter(r.get("place") for r in rows_ if r.get("place"))
        place = places.most_common(1)[0][0] if places else ""
        add(f"saw {name}" + (f" in the {place}" if place else "") + ".",
            [r for r in rows_ if not place or r.get("place") == place])
    for name, said in list(sorted(talked.items(), key=lambda item: -len(item[1])))[:2]:
        statements = [r for r in said if not str(r.get("text", "")).rstrip().endswith("?")]
        if statements:
            best = max(statements, key=lambda r: (len(content_words(str(r["text"]))), -len(str(r["text"]))))
            quote = str(best["text"]).strip()
            if len(quote) <= 160:
                add(f'{name} said: "{quote}"', [best])
    events = [r for r in rows if r.get("k") == "event"]
    done: Dict[str, Dict[str, object]] = {}
    for row in events:
        text = _as_data(str(row.get("text", "")))
        if text and text not in done and not re.search(r"\bbump|reach for nothing|too far\b", text):
            done[text] = row
    for text, row in list(done.items())[:4]:
        add(text.rstrip(".") + ".", [row])
    things: Dict[str, Dict[str, object]] = {}
    for row in rows:
        if row.get("k") == "scene" and row.get("thing") and row.get("where"):
            things[str(row["thing"])] = row
    for thing, row in list(things.items())[-3:]:
        add(f"The {thing} was {row['where']}.", [row])
    media = [r for r in rows if r.get("k") == "media" and r.get("began")]
    for row in media[:2]:
        add(str(row["text"]).rstrip(".") + ".", [row])
    feelings = Counter(str(r.get("text", "")) for r in rows if r.get("k") == "feel"
                       and "comfortable" not in str(r.get("text", "")))
    if feelings:
        felt, _ = feelings.most_common(1)[0]
        add(felt.rstrip(".") + ".", [r for r in rows if r.get("text") == felt][:5])
    told = [r for r in rows if r.get("k") == "told"]
    if told:
        add(f"asked {told[0].get('source', 'a model')} something it did not know.", told[:1])
    return out


# ------------------------------------------------------------------ checking
def _row_words(row: Dict[str, object]) -> Set[str]:
    text = row_text(row)
    if row.get("k") == "event":
        text = _as_data(text)
    return set(words(text)) | {"i", "me", "my", "it", "its"}


def _part_of(t: float) -> str:
    hour = house_wall(t).hour
    for part, (a, b) in PARTS.items():
        if a <= hour < b or a <= hour + 24 < b:
            return part
    return "night"


def verify(sentence: str, rows: Sequence[Dict[str, object]], people_names: Sequence[str] = ()
           ) -> Dict[str, object]:
    """Is every claim in ``sentence`` in these rows? Returns ``supported``, the
    supporting row ids, and what was ``missing``."""
    lowered = sentence.lower()
    missing: List[str] = []
    support: Set[int] = set()
    for quote in re.findall(r'"([^"]+)"', sentence):
        holders = [r for r in rows if quote.strip() and quote.strip() in str(r.get("text", ""))]
        if not holders:
            missing.append(f'quote "{quote}"')
        support.update(int(r["id"]) for r in holders)
    unquoted = re.sub(r'"[^"]*"', " ", sentence)
    index: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        for word in _row_words(row):
            index.setdefault(word, []).append(row)
    content = [w for w in content_words(unquoted) if w not in GLUE]
    for word in content:
        if word not in index:
            missing.append(word)
        else:
            support.update(int(r["id"]) for r in index[word][:3])

    # Who was where, and with what: a person must co-occur with each place and thing the
    # sentence puts them with, in one row.
    names = {n.lower() for n in people_names if n} | {
        str(r.get("name", "")).lower() for r in rows if r.get("name") and r.get("name") != "me"}
    places = {str(r.get("place", "")).lower() for r in rows if r.get("place")}
    things = {str(r.get("thing", "")).lower() for r in rows if r.get("thing")}
    said = set(words(unquoted))
    mentioned_people = {n for n in names if n and set(words(n)) <= said}
    mentioned_places = {p for p in places if p and re.search(rf"\b{re.escape(p)}\b", lowered)}
    mentioned_things = {t for t in things if t and t in said}
    for person in mentioned_people:
        for other in mentioned_places | mentioned_things:
            if not any(person in str(r.get("name", "")).lower() and not r.get("gone") and (
                    other == str(r.get("place", "")).lower() or other == str(r.get("thing", "")).lower()
                    or other in words(str(r.get("text", "")))) for r in rows):
                missing.append(f"{person} with {other}")
    for part in PARTS:
        if re.search(rf"\b{part}\b", lowered):
            relevant = [r for r in rows if int(r["id"]) in support] or list(rows)
            if not any(_part_of(float(r["t"])) == part for r in relevant):
                missing.append(f"in the {part}")
    return {"supported": not missing, "rows": sorted(support), "missing": missing}


def sentences(text: str) -> List[str]:
    """``text`` cut into sentences: after a ``.``, ``!`` or ``?`` followed by a capital or a quote
    mark. Fragments of one character are dropped."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 1]


# ------------------------------------------------------------------ writing
def diary_paths(prefix: Union[str, Path]) -> Tuple[Path, Path]:
    """The diary's two files beside the checkpoint ``prefix``: every entry (``.diary.jsonl``) and
    the readable copy (``.diary.md``)."""
    prefix = str(prefix)
    return Path(prefix + ".diary.jsonl"), Path(prefix + ".diary.md")


def read_diary(prefix: Union[str, Path], limit: int = 7) -> List[Dict[str, object]]:
    """The latest entry per day, newest last: the last ``limit`` days (none for 0)."""
    path, _ = diary_paths(prefix)
    if not path.exists():
        return []
    latest: Dict[str, Dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            latest[entry["date"]] = entry
    days = sorted(latest)
    return [latest[d] for d in days[max(len(days) - int(limit), 0):]]      # not [-limit:]: 0 is all


def _prompt(claims_: Sequence[Dict[str, object]], date: str) -> str:
    """What its speech (or the voice) is given to write from: the day's facts as data under the
    date, with no instruction and no first-person line written for it."""
    return (f"Diary, {date}.\n" + "\n".join(f"- {c['text']}" for c in claims_) + "\n\n")


def write_diary(life, prefix: Union[str, Path], day: Optional[dt.date] = None,
                voice: Optional[Callable[[str], str]] = None,
                speak: Optional[Callable[[str], str]] = None, mark: bool = False,
                now: Optional[float] = None) -> Dict[str, object]:
    """Write (and keep) the entry for ``day`` — by default the day just lived. Days and parts of
    the day are the house's (``house_wall``)."""
    now = life.now() if now is None else now
    if day is not None:
        start = dt.datetime.combine(day, dt.time())
        t0, t1 = house_stamp(start), house_stamp(start + dt.timedelta(days=1))
    else:
        previous = read_diary(prefix, limit=1)
        t0 = max(float(previous[-1]["span"][1]) if previous else now - 86400.0, now - 36 * 3600.0)
        t1 = now
        day = house_wall(now - 3 * 3600.0).date()
    rows = span_rows(life, t0, t1)
    grounded = claims(rows)
    names = [p.name for p in life.people if p.name]
    source, drafted = "plain", ""
    if grounded:
        prompt = _prompt(grounded, day.isoformat())
        for who, write in (("voice", voice), ("own", speak)):
            if write is None:
                continue
            try:
                drafted = str(write(prompt) or "").strip()
            except Exception as error:  # noqa: BLE001 — the claims still make an entry
                drafted = ""
                print(f"[diary] {who} could not write: {type(error).__name__}: {error}")
            if drafted:
                source = who
                break
    kept, dropped = [], []
    for sentence in sentences(drafted):
        check = verify(sentence, rows, names)
        if check["supported"]:
            kept.append({"text": sentence, "rows": check["rows"]})
        elif mark:
            kept.append({"text": f"{sentence} {MARK}", "rows": check["rows"], "missing": check["missing"]})
            dropped.append({"text": sentence, "missing": check["missing"], "marked": True})
        else:
            dropped.append({"text": sentence, "missing": check["missing"]})
    if not [k for k in kept if MARK not in k["text"]]:
        source = "plain" if source == "plain" or not drafted else f"plain ({source} unsupported)"
        kept = []
        for claim in grounded:
            check = verify(claim["text"], rows, names)
            if check["supported"]:
                kept.append({"text": claim["text"], "rows": claim["rows"]})
    text = " ".join(k["text"] for k in kept) or "nothing recorded."
    entry = {"date": day.isoformat(), "written": now, "span": [t0, t1], "rows": len(rows),
             "source": source, "text": text, "sentences": kept, "dropped": dropped,
             "claims": grounded}
    path, readable = diary_paths(prefix)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    write_readable(prefix)
    life.write({"t": now, "k": "diary", "text": f"diary: {text}"[:2000]})        # data, not its words
    return entry


def write_readable(prefix: Union[str, Path]) -> None:
    """Write ``<prefix>.diary.md`` again from the entries: a heading per day, the entry, and what
    was left out as not in its memory, with why. Written to a temporary file and renamed, so a
    reader never sees half of it. Also called by the research governance after forgetting a person
    rewrites the entries."""
    _, readable = diary_paths(prefix)
    lines = ["# Diary", ""]
    for entry in read_diary(prefix, limit=100_000):
        lines += [f"## {entry['date']}", "", entry["text"], ""]
        if entry.get("dropped"):
            lines.append("*Left out (not in its memory): "
                         + "; ".join(f"\"{d['text']}\" ({', '.join(d['missing'])})"
                                     for d in entry["dropped"]) + "*")
            lines.append("")
    temporary = readable.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(readable)


def diary_phase(life, prefix: Union[str, Path], voice: Optional[Callable[[str], str]] = None,
                speak: Optional[Callable[[str], str]] = None, lock=None):
    """A night phase (``brain/agency/night.py``): write the day's entry. ``lock``: held
    while it reads the lifelog, when the living loop keeps writing to it."""
    import contextlib

    def run(minutes: float) -> Dict[str, object]:
        with (lock or contextlib.nullcontext()):
            entry = write_diary(life, prefix, voice=voice, speak=speak)
        return {"summary": f"wrote {len(entry['sentences'])} sentences about {entry['rows']} "
                           f"moments ({len(entry['dropped'])} left out: not in its memory)",
                "kept": False, "date": entry["date"]}
    return run


def own_speech(session, lock=None) -> Callable[[str], str]:
    """Its own speech, for the diary: it perceives the claims and speaks from there.
    The lifelog does not keep this (it is writing, not living)."""
    def speak(prompt: str) -> str:
        import contextlib

        life = getattr(session, "life", None)
        with (lock or contextlib.nullcontext()):
            paused = getattr(life, "paused", False)
            if life is not None:
                life.paused = True
            try:
                outputs = session.perceive(prompt[-2000:])
                ids = session.model.speak(outputs.get("production_state", outputs["memory_latent"]),
                                          max_len=240, greedy=True,
                                          context=outputs["workspace_tokens"])
                return session.tokenizer.decode(ids[0].tolist()).strip()
            finally:
                if life is not None:
                    life.paused = paused
    return speak


# ------------------------------------------------------------------ since you left
def visit_span(life, pid: str, now: Optional[float] = None) -> Tuple[float, float]:
    """The time since ``pid``'s last visit: from the end of their previous meeting to
    the start of this one (or, if they are not here now, from when they were last seen
    until now)."""
    now = life.now() if now is None else now
    person = life.people.people[pid]
    if person.last_seen and now - person.last_seen <= MEETING_GAP:          # here now
        if not person.previous_meeting[1]:
            return person.meeting_started, person.meeting_started           # first meeting
        return person.previous_meeting[1], person.meeting_started
    return person.last_seen, now


def since_last_visit(life, pid: str, prefix: Optional[Union[str, Path]] = None,
                     now: Optional[float] = None) -> Dict[str, object]:
    """What happened between ``pid``'s last visit and now, from the lifelog."""
    now = life.now() if now is None else now
    t0, t1 = visit_span(life, pid, now)
    person = life.people.people[pid]
    if t1 <= t0:
        return {"span": (t0, t1), "rows": 0, "summary": "nothing: this is our first meeting.",
                "diary": []}
    rows = span_rows(life, t0, t1)
    rows = [r for r in rows if r.get("who") != pid or r.get("k") not in ("heard", "scene")]
    grounded = claims(rows)
    diary = ([e for e in read_diary(prefix, limit=60) if t0 <= float(e.get("written", 0)) <= t1]
             if prefix is not None else [])
    length = ago(t1 - t0).replace(" ago", "")
    summary = (f"{person.label} was away for {length} ({len(rows)} moments kept). "
               + (" ".join(c["text"] for c in grounded[:8]) if grounded else "Nothing much happened.")
               + (" From its diary: " + " ".join(e["text"] for e in diary[-2:]) if diary else ""))
    return {"span": (t0, t1), "rows": len(rows), "claims": grounded, "summary": summary,
            "diary": diary}
