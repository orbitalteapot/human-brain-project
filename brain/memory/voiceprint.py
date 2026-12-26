"""Voice prints: who is speaking, from a borrowed speaker-verification model.

The classic voice signature (``voice.py``: pitch and spectral statistics, nothing to
train) knows a returning person by voice alone about 40% of the time, and takes a
stranger or a sound-alike for someone it knows 25-40% of the time
(``brain/eval/memory.py``). A newborn does better than that with its mother. The fix is
the one the senses already use: a **borrowed, frozen, pretrained** model, served by the
feature hosts like DINOv2 and Whisper (``brain/regions/frozen.py``: ``SpeakerEncoder``),
never trained, never on the coordinator unless its owner says so
(``--encode-on-coordinator``). It turns an utterance's sound into a 512-number
embedding in which one person's utterances lie close together and other people's apart.

**The model, and why** (chosen from what the installed ``transformers`` can load — no
new dependency): ``microsoft/wavlm-base-plus-sv``, WavLM Base+ with an x-vector head
fine-tuned for speaker verification on VoxCeleb1 (``WavLMForXVector``). ~101M parameters
(94.4M WavLM Base+, ~6.7M head; ~0.4 GB in fp32), 16 kHz raw audio in, a 512-d
embedding out.

* *Published accuracy* (not measured here): WavLM Base+ has the lowest speaker-
  verification error of the base-size models in the WavLM paper's SUPERB table
  (Table 3, reproduced in the microsoft/unilm ``wavlm/README.md``): **4.26% equal-error
  rate** on VoxCeleb1's test set, with the model frozen and an x-vector head trained on
  VoxCeleb1 — against 4.69% for WavLM Base, 5.11% HuBERT Base, 6.02% wav2vec 2.0 Base,
  4.04% WavLM Large (3x the size). The ``-sv`` checkpoint fine-tunes that model and head
  on VoxCeleb1; it publishes no error rate of its own that could be read here.
* *Alternatives considered*: ``UniSpeechSatForXVector`` (UniSpeech-SAT Base+ ``-sv``,
  same size and loader — one spec change away); ``Wav2Vec2ForXVector`` checkpoints
  (worse published SUPERB error); SpeechBrain's ECAPA-TDNN (0.8-0.9% published on
  VoxCeleb1-O, far better, but a new dependency — the upgrade if its owner accepts one).
* *Licence, as published*: the model card's licence section points (as recalled — the
  Hugging Face page cannot be reached from where this was written) to the
  microsoft/UniSpeech repository's LICENSE, which was read on GitHub: **Creative
  Commons Attribution-ShareAlike 3.0 Unported**. The WavLM code in microsoft/unilm is
  MIT. Using the weights at home is within it; redistributing them, or an adaptation,
  carries the attribution and share-alike terms. Check the card when fetching
  (``scripts/measure_voices.py --fetch`` prints it).

**A person's print** is the average of their embeddings over meetings: each meeting's
utterances averaged into one view of their voice, and the meetings averaged with equal
weight, so one long evening does not outweigh ten short visits (``Print``). An
utterance is scored by its cosine to each known person's print.

**Thresholds** (``PrintCalibration``), calibrated on the people it actually meets:

* *per person* — every confirmed recognition records how close the utterance was to
  its own person's print (genuine) and to everyone else's (impostor), kept per person as
  well as overall. A person whose print others come close to (a sibling) gets a higher
  threshold; the spread of a person's own scores sets how much evidence a point of
  cosine is worth for them;
* *per number of people known* — the threshold is where the impostor distribution's
  tail leaves a stranger at most ``TARGET_FALSE_ACCEPT`` chance of being taken for
  *any* of the N people known: each comparison may pass a stranger with chance
  1-(1-α)^(1/N), so the bar rises as it knows more people;
* blended with a prior (``PRIOR``) until there are enough meetings;
* never below a *sanity floor* where it has one: at enrolment a dozen made-up voices
  (``brain/eval/voices.py``) are scored against its person's print, and the bar for
  them is at least where those would pass at the same open-set rate. A model that
  cannot tell its person from a synthetic buzz — a random stand-in, wrong weights, a
  broken input — is then "not sure" of everyone instead of sure of everyone. One-sided:
  made-up voices that score low never lower a threshold.

And the rule stays: **not sure → unknown**. Below threshold, or another person nearly
as close, and it is "someone I don't know yet" rather than a wrong name
(``people.PeopleMemory.identify``).

**Fallback, said once**: with no machine serving the speaker model (no host, a host
without it, borrowed senses off), a voice is known by its signature as before, and the
being's log says so once; it says so again when the model is back. The signature is
always kept beside the print, so either works for anyone met while the other was not.

**Isolated**: the weights are fetched once, by its owner, on their own machines
(``scripts/measure_voices.py --fetch``); a host loads them from its local cache only
(``local_files_only``) and the being never downloads anything. Prints are 512 numbers
per meeting kept in ``<state dir>/memory/people/views.npz``, never audio; each model's
prints live in their own space, keyed by the weights' fingerprint
(``speaker:<digest>``), so a different model's prints are never compared with these.

What only real voices can show (``scripts/measure_voices.py`` on the owner's
recordings): the hit and false-accept rates in a home — its rooms, microphones, colds,
whispers, children's growing voices — and, above all, how close family members come
to one another, for which no published number exists.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import voice as voices

SPEAKER = "speaker"                  # the feature hosts' name for it (frozen.SPEAKER)
PREFIX = "speaker:"                  # a print cue: speaker:<the weights' fingerprint>
RATE = 16_000
MIN_SECONDS = 0.5                    # less speech than this is not a voice to know
MEETING_GAP = 600.0                  # as people.MEETING_GAP: a gap starts a new meeting
MEETINGS_KEPT = 32                   # meeting views per print (the most recent)
#: A stranger may be taken for anyone it knows with at most this chance (open set).
TARGET_FALSE_ACCEPT = 0.02
#: WavLM Base+ on SUPERB speaker verification (VoxCeleb1 test): 4.26% equal-error rate
#: — the WavLM paper's Table 3, as published; not measured here.
PUBLISHED_EER = 0.0426
#: The prior before any calibration: 0.86 — the cosine threshold the chosen model's
#: card gives as its example ("dataset-dependent"; recalled, not verified here) — taken
#: as the equal-error point of the published rate, and a spread of 0.03 for genuine and
#: impostor scores alike (assumed: x-vector cosines spread a few hundredths). So the
#: prior expects strangers near 0.81 and the same person near 0.91. Calibration on the
#: people met replaces it.
PRIOR: Tuple[float, float] = (0.86, 0.03)
PRIOR_WEIGHT = 10.0                  # pseudo-observations the prior is worth, overall
PERSON_WEIGHT = 8.0                  # ... and the overall estimate, for one person
RETRY_AFTER = 300.0                  # seconds before a failed local model is tried again


def is_print(cue: str) -> bool:
    """Whether ``cue`` is a voice-print cue (``speaker:<digest>``)."""
    return str(cue).startswith(PREFIX)


def cue_for(digest: str) -> str:
    """The print cue for a speaker model with the weights' fingerprint ``digest``."""
    return PREFIX + str(digest)


def unit(vector) -> np.ndarray:
    """``vector`` flattened to float32 and scaled to unit length."""
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def speech(waveform: np.ndarray, rate: int = RATE) -> Optional[np.ndarray]:
    """The utterance at 16 kHz, trimmed to where there is sound (frames within 40 dB of
    the loudest); None with less than ``MIN_SECONDS`` of it."""
    audio = voices.resample(np.asarray(waveform, np.float32).reshape(-1), int(rate))
    hop = RATE // 100
    if audio.size < MIN_SECONDS * RATE:
        return None
    frames = audio[: audio.size // hop * hop].reshape(-1, hop)
    energy = 10.0 * np.log10((frames * frames).mean(axis=1) + 1e-12)
    loud = np.flatnonzero(energy > energy.max() - 40.0)
    if energy.max() < -70.0 or not len(loud):
        return None
    trimmed = audio[loud[0] * hop:(loud[-1] + 1) * hop]
    return trimmed if trimmed.size >= MIN_SECONDS * RATE else None


def embed_with(encoder, waveform: np.ndarray, rate: int = RATE) -> Optional[Tuple[str, np.ndarray]]:
    """``(cue, embedding)`` from a built ``SpeakerEncoder`` on this machine — what the
    battery and ``scripts/measure_voices.py`` use; a conversation asks the hosts."""
    import torch

    audio = speech(waveform, rate)
    if audio is None:
        return None
    out = encoder(torch.from_numpy(np.ascontiguousarray(audio)).reshape(1, -1))
    return cue_for(encoder.digest()), unit(out["embedding"][0].float().numpy())


# ------------------------------------------------------------------ a print
@dataclass
class Print:
    """One person's voice in one model's space: a view per meeting."""

    meetings: np.ndarray                         # [m, d] mean embedding of each meeting
    counts: np.ndarray                           # [m] utterances in each
    last: float = float("-inf")                  # when it last heard them

    @classmethod
    def first(cls, embedding: np.ndarray, when: float) -> "Print":
        """A print from the first utterance heard: one meeting, one utterance."""
        return cls(unit(embedding)[None, :], np.ones(1, dtype=np.float32), float(when))

    def add(self, embedding: np.ndarray, when: float) -> None:
        """Fold one utterance's embedding in: into the current meeting's mean when it comes within
        ``MEETING_GAP`` of the last, else as a new meeting (the last ``MEETINGS_KEPT`` kept). An
        embedding of another width is ignored."""
        embedding = unit(embedding)
        if embedding.size != self.meetings.shape[1]:
            return
        if len(self.counts) and abs(float(when) - self.last) <= MEETING_GAP:
            n = float(self.counts[-1])
            self.meetings[-1] = (self.meetings[-1] * n + embedding) / (n + 1.0)
            self.counts[-1] = n + 1.0
        else:
            self.meetings = np.concatenate([self.meetings, embedding[None, :]])[-MEETINGS_KEPT:]
            self.counts = np.concatenate([self.counts, [1.0]]).astype(np.float32)[-MEETINGS_KEPT:]
        self.last = max(self.last, float(when))

    @property
    def vector(self) -> np.ndarray:
        """The print: the meetings' views, each of unit length, averaged."""
        views = self.meetings / np.maximum(np.linalg.norm(self.meetings, axis=1, keepdims=True), 1e-9)
        return unit(views.mean(axis=0))


# ------------------------------------------------------------------ thresholds
def _blend(values: Sequence[float], mean: float, sd: float, weight: float,
           wary_above: bool = False) -> Tuple[float, float]:
    """A mean and spread from ``values``, with ``weight`` pseudo-observations of a prior
    (``mean``, ``sd``). Data that disagree with the prior widen the spread — for
    impostor scores (``wary_above``) only when they sit *above* it: strangers coming
    closer than expected is a warning; further away is not."""
    data = np.asarray(list(values), dtype=np.float64)
    n = len(data)
    if n == 0:
        return float(mean), float(sd)
    m, var = float(data.mean()), float(data.var())
    blended = (n * m + weight * mean) / (n + weight)
    spread = n * var + weight * sd * sd
    if not wary_above or m > mean:
        spread += n * (m - blended) ** 2 + weight * (mean - blended) ** 2
    return float(blended), float(math.sqrt(max(spread / (n + weight), 1e-12)))


class PrintCalibration:
    """Same-person thresholds for one model's prints: per person, per number known."""

    def __init__(self, prior: Tuple[float, float] = PRIOR, target: float = TARGET_FALSE_ACCEPT,
                 keep: int = 2000):
        self.prior = (float(prior[0]), float(prior[1]))
        self.target = float(target)
        self.genuine: Deque[float] = deque(maxlen=keep)
        self.impostor: Deque[float] = deque(maxlen=keep)
        self.mine: Dict[str, Deque[float]] = {}       # pid -> their own utterances' scores
        self.against: Dict[str, Deque[float]] = {}    # pid -> others' scores against them
        self.floor: Dict[str, Deque[float]] = {}      # pid -> made-up voices' scores
        self.frozen = False                           # the no-update control

    # The prior as two distributions, equally spread, crossing at the prior threshold
    # with the published equal-error rate.
    @property
    def prior_impostor(self) -> Tuple[float, float]:
        """The prior's impostor scores: ``(mean, spread)``."""
        threshold, spread = self.prior
        return threshold - NormalDist().inv_cdf(1.0 - PUBLISHED_EER) * spread, spread

    @property
    def prior_genuine(self) -> Tuple[float, float]:
        """The prior's genuine scores: ``(mean, spread)``."""
        threshold, spread = self.prior
        return threshold + NormalDist().inv_cdf(1.0 - PUBLISHED_EER) * spread, spread

    def record(self, pid: Optional[str] = None, genuine: Optional[float] = None,
               impostor: Optional[Dict[str, float]] = None, overall: bool = True) -> None:
        """A confirmed utterance of ``pid``: its score against its own print (genuine)
        and against each other person's (impostor, by whose print). ``overall=False``
        keeps a genuine score for the person only (enrolment's held-out pieces, one
        sitting: too kind to judge everyone by)."""
        if self.frozen:
            return
        if pid is not None and genuine is not None:
            self.mine.setdefault(pid, deque(maxlen=64)).append(float(genuine))
            if overall:
                self.genuine.append(float(genuine))
        for other, score in (impostor or {}).items():
            self.against.setdefault(other, deque(maxlen=256)).append(float(score))
            self.impostor.append(float(score))

    def record_floor(self, pid: str, scores: Sequence[float]) -> None:
        """Made-up voices' scores against ``pid``'s print: a bar never to go below."""
        self.floor.setdefault(pid, deque(maxlen=64)).extend(float(s) for s in scores)

    def impostor_for(self, pid: Optional[str]) -> Tuple[float, float]:
        """How others score against ``pid``'s print, ``(mean, spread)``: the prior blended with
        every impostor score, then with those against ``pid`` alone."""
        mean, sd = _blend(self.impostor, *self.prior_impostor, PRIOR_WEIGHT, wary_above=True)
        return _blend(self.against.get(pid, ()), mean, sd, PERSON_WEIGHT, wary_above=True)

    def threshold(self, pid: Optional[str], known: int) -> float:
        """The cosine above which an utterance counts for ``pid`` when ``known`` people
        have prints: the impostor tail at the per-comparison rate that keeps a
        stranger's chance of passing for anyone at ``target``."""
        mean, sd = self.impostor_for(pid)
        alpha = 1.0 - (1.0 - self.target) ** (1.0 / max(int(known), 1))
        z = NormalDist().inv_cdf(1.0 - alpha)
        threshold = mean + sd * z
        made_up = self.floor.get(pid) if pid is not None else None
        if made_up is not None and len(made_up) >= 3:
            floor = np.asarray(made_up, dtype=np.float64)
            threshold = max(threshold, float(floor.mean()) + max(float(floor.std()), 0.005) * z)
        return threshold

    def width(self, pid: Optional[str]) -> float:
        """Cosine per unit of evidence for ``pid``: the spread of their own scores."""
        mean, sd = _blend(self.genuine, *self.prior_genuine, PRIOR_WEIGHT)
        _, sd = _blend(self.mine.get(pid, ()), mean, sd, PERSON_WEIGHT)
        return float(np.clip(sd, 0.005, 0.15))

    def evidence(self, pid: str, score: float, known: int, clip: float = 4.0) -> float:
        """One score as evidence for ``pid``: how far above their threshold, in widths, clipped."""
        return float(np.clip((score - self.threshold(pid, known)) / self.width(pid), -clip, clip))

    def forget(self, pid: str) -> None:
        """Drop every score kept for ``pid``."""
        self.mine.pop(pid, None)
        self.against.pop(pid, None)
        self.floor.pop(pid, None)

    def merge(self, keep: str, gone: str) -> None:
        """Move ``gone``'s scores to ``keep`` (two records found to be one person)."""
        for table in (self.mine, self.against, self.floor):
            if gone in table:
                table.setdefault(keep, deque(maxlen=table[gone].maxlen)).extend(table.pop(gone))

    def state(self) -> Dict[str, object]:
        """What to save: the prior, the target and every score, rounded to 5 places."""
        def rounded(values):
            return [round(float(v), 5) for v in values]

        return {"prior": list(self.prior), "target": self.target, "frozen": self.frozen,
                "genuine": rounded(self.genuine), "impostor": rounded(self.impostor),
                "mine": {p: rounded(v) for p, v in self.mine.items()},
                "against": {p: rounded(v) for p, v in self.against.items()},
                "floor": {p: rounded(v) for p, v in self.floor.items()}}

    @classmethod
    def from_state(cls, state: Dict[str, object]) -> "PrintCalibration":
        """A calibration as ``state`` saved it."""
        made = cls(tuple(state.get("prior", PRIOR)), float(state.get("target", TARGET_FALSE_ACCEPT)))
        made.genuine.extend(state.get("genuine", []))
        made.impostor.extend(state.get("impostor", []))
        for name, table, size in (("mine", made.mine, 64), ("against", made.against, 256),
                                  ("floor", made.floor, 64)):
            for pid, values in (state.get(name) or {}).items():
                table[pid] = deque(values, maxlen=size)
        made.frozen = bool(state.get("frozen", False))
        return made


# ------------------------------------------------------------------ every print
class VoicePrints:
    """Everyone's prints, in each speaker model's space, and their thresholds."""

    def __init__(self):
        self.prints: Dict[str, Dict[str, Print]] = {}             # cue -> pid -> print
        self.calibration: Dict[str, PrintCalibration] = {}
        self.frozen = False                                       # new calibrations frozen

    def calibration_for(self, cue: str) -> PrintCalibration:
        """The calibration for one model's prints, made on first use."""
        if cue not in self.calibration:
            self.calibration[cue] = PrintCalibration()
            self.calibration[cue].frozen = self.frozen
        return self.calibration[cue]

    def has(self, cue: str, pid: str) -> bool:
        """Whether ``pid`` has a print in this model's space."""
        return pid in self.prints.get(cue, {})

    def known(self, cue: str) -> int:
        """How many people have a print in this model's space."""
        return len(self.prints.get(cue, {}))

    def vector(self, cue: str, pid: str) -> Optional[np.ndarray]:
        """``pid``'s print in this model's space, or None."""
        found = self.prints.get(cue, {}).get(pid)
        return found.vector if found is not None else None

    def score(self, cue: str, pid: str, query: np.ndarray) -> Optional[float]:
        """The cosine of an utterance to ``pid``'s print (None when they have none of that width)."""
        vector = self.vector(cue, pid)
        query = unit(query)
        if vector is None or vector.size != query.size:
            return None
        return float(vector @ query)

    def evidence(self, cue: str, pid: str, score: float) -> float:
        """One score as evidence for ``pid``, at the threshold for how many prints are known."""
        return self.calibration_for(cue).evidence(pid, score, self.known(cue))

    def threshold(self, cue: str, pid: Optional[str] = None) -> float:
        """The threshold for ``pid`` (for a stranger when None) with the prints known now."""
        return self.calibration_for(cue).threshold(pid, max(self.known(cue), 1))

    def add(self, cue: str, pid: str, embedding: np.ndarray, when: float) -> None:
        """Fold an utterance into ``pid``'s print, starting one if they have none."""
        table = self.prints.setdefault(cue, {})
        if pid in table:
            table[pid].add(embedding, when)
        else:
            table[pid] = Print.first(embedding, when)

    def confirm(self, cue: str, pid: str, query: np.ndarray) -> None:
        """``pid`` said this, for sure (a name, a track, overwhelming evidence): how close
        it was to their print and to everyone else's, before it joins theirs."""
        others = {other: s for other in self.prints.get(cue, {}) if other != pid
                  for s in [self.score(cue, other, query)] if s is not None}
        self.calibration_for(cue).record(pid, self.score(cue, pid, query), others)

    def newcomer(self, cue: str, query: np.ndarray, others: Iterable[str]) -> None:
        """Someone new who gave a name none of ``others`` has: how close they came to
        each of those people's prints is how close a stranger comes."""
        scores = {other: s for other in others
                  for s in [self.score(cue, other, query)] if s is not None}
        if scores:
            self.calibration_for(cue).record(None, None, scores)

    def merge(self, keep: str, gone: str) -> None:
        """Fold ``gone``'s prints and scores into ``keep``'s (two records found to be one person)."""
        for cue, table in self.prints.items():
            if gone not in table:
                continue
            moved = table.pop(gone)
            if keep not in table:
                table[keep] = moved
            else:
                mine = table[keep]
                if mine.meetings.shape[1:] == moved.meetings.shape[1:]:
                    mine.meetings = np.concatenate([mine.meetings, moved.meetings])[-MEETINGS_KEPT:]
                    mine.counts = np.concatenate([mine.counts, moved.counts])[-MEETINGS_KEPT:]
                    mine.last = max(mine.last, moved.last)
        for calibration in self.calibration.values():
            calibration.merge(keep, gone)

    def forget(self, pid: str) -> None:
        """Remove ``pid``'s prints and scores in every model's space."""
        for table in self.prints.values():
            table.pop(pid, None)
        for calibration in self.calibration.values():
            calibration.forget(pid)

    def summary(self) -> Dict[str, object]:
        """Per model space with prints: how many people, a stranger's threshold, and how many
        scores it was calibrated on."""
        return {cue: {"people": self.known(cue),
                      "threshold_for_a_stranger": round(self.threshold(cue), 3),
                      "calibrated_on": [len(c.genuine), len(c.impostor)]}
                for cue, c in self.calibration.items() if self.known(cue)}

    # ------------------------------------------------------------- disk
    def arrays(self) -> Dict[str, np.ndarray]:
        """The prints as arrays for ``views.npz``: ``<pid>/print=<cue>`` (the meeting views) and
        ``<pid>/printn=<cue>`` (the utterances per meeting, then when last heard)."""
        out = {}
        for cue, table in self.prints.items():
            for pid, found in table.items():
                out[f"{pid}/print={cue}"] = found.meetings.astype(np.float32)
                out[f"{pid}/printn={cue}"] = np.append(found.counts, found.last).astype(np.float64)
        return out

    def takes(self, key: str) -> bool:
        """Whether a ``views.npz`` key (after the person's id) is one of the prints'."""
        return key.startswith(("print=", "printn="))

    def load_array(self, pid: str, key: str, array: np.ndarray) -> None:
        """Take back one array ``arrays`` wrote for ``pid``."""
        kind, cue = key.split("=", 1)
        table = self.prints.setdefault(cue, {})
        found = table.get(pid) or Print(np.zeros((0, 0), np.float32), np.zeros(0, np.float32))
        if kind == "print":
            found.meetings = np.asarray(array, np.float32)
        else:
            found.counts = np.asarray(array[:-1], np.float32)
            found.last = float(array[-1])
        table[pid] = found

    def state(self) -> Dict[str, object]:
        """The calibrations to save (the prints themselves go in ``arrays``)."""
        return {cue: c.state() for cue, c in self.calibration.items()}

    def load_state(self, state: Dict[str, object]) -> None:
        """Take back the calibrations ``state`` saved."""
        for cue, values in (state or {}).items():
            self.calibration[cue] = PrintCalibration.from_state(values)


# ------------------------------------------------------------------ listening
class VoiceListener:
    """How an utterance becomes voice cues: the classic signature always, and the
    speaker model's embedding when a machine serves it — asked of the brain's feature
    source (the hosts; this machine only with ``--encode-on-coordinator``). With no
    model served it says so once, and once more when the model is back."""

    def __init__(self, log: Callable[[str], None] = print):
        self.log = log
        self._holder = None
        self.mode: Optional[str] = None                 # "model" | "signature" | None
        self.reason = ""
        self.digest = ""
        self._retry_at = float("-inf")

    def attach(self, holder) -> None:
        """Where the feature source is: a ``Brain`` (its ``feature_source``, read at each
        utterance — hosts come and go) or a source itself."""
        self._holder = holder

    def source(self):
        """The feature source to ask now: the holder itself when it is one, else the ``Brain``'s
        ``feature_source`` (None when nothing is attached)."""
        holder = self._holder
        if holder is None:
            return None
        if hasattr(holder, "encode") and hasattr(holder, "digests"):
            return holder
        return getattr(holder, "feature_source", None)

    def _fallback(self, reason: str) -> None:
        self.reason = reason
        if self.mode != "signature":
            self.mode = "signature"
            self.log(f"[memory] Voices: {reason}; a voice is known by its signature (pitch "
                     f"and timbre, much weaker) until a machine serves the speaker model.")

    def _served(self, digest: str) -> None:
        if self.mode == "signature":
            self.log(f"[memory] Voices: the speaker model ({digest}) is served again; voices "
                     f"are known by their voice prints.")
        self.mode, self.reason, self.digest = "model", "", digest

    def embed(self, waveform: np.ndarray, rate: int = RATE) -> Optional[Tuple[str, np.ndarray]]:
        """``(cue, unit embedding)`` for an utterance, or None (too little speech, or no
        model served now — said once)."""
        audio = speech(waveform, rate)
        if audio is None:
            return None
        import time

        source = self.source()
        if source is None:
            self._fallback("no machine serves frozen encoders to this conversation")
            return None
        available = getattr(source, "available", None)
        if available is not None and not available(SPEAKER):
            self._fallback("no machine serves the speaker model now")
            return None
        if time.monotonic() < self._retry_at:
            return None
        try:
            import torch

            out = source.encode(SPEAKER, torch.from_numpy(np.ascontiguousarray(audio)).reshape(1, -1),
                                wait=False)
        except Exception as error:     # a model not fetched, a host that left mid-request
            self._retry_at = time.monotonic() + RETRY_AFTER
            self._fallback(f"the speaker model could not be used ({type(error).__name__}: "
                           f"{str(error)[:160]})")
            return None
        digest = (source.digests() or {}).get(SPEAKER) if out else None
        if not out or "embedding" not in out or not digest:
            self._fallback("no machine serves the speaker model now")
            return None
        embedding = out["embedding"]
        embedding = embedding.float().cpu().numpy() if hasattr(embedding, "cpu") else np.asarray(embedding)
        self._served(digest)
        return cue_for(digest), unit(embedding.reshape(-1))

    def cues(self, waveform: np.ndarray, rate: int = RATE) -> Dict[str, np.ndarray]:
        """Every voice cue an utterance gives: ``voice`` (the signature) and
        ``speaker:<digest>`` (the print's space), whichever can be had."""
        waveform = np.asarray(waveform, np.float32).reshape(-1)
        cues: Dict[str, np.ndarray] = {}
        signature = voices.signature(waveform, rate)
        if signature is not None:
            cues["voice"] = signature
        found = self.embed(waveform, rate)
        if found is not None:
            cues[found[0]] = found[1]
        return cues


def leave_one_out(embeddings: List[np.ndarray]) -> List[float]:
    """Each piece's cosine to the average of the others (an enrolment's own spread)."""
    if len(embeddings) < 3:
        return []
    stacked = np.stack([unit(e) for e in embeddings])
    total = stacked.sum(axis=0)
    return [float(unit(total - row) @ row) for row in stacked]
