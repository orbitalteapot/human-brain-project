"""A teacher's vocabulary, cut down to the tokens this brain will actually meet.

The brain distils language from a frozen teacher and so adopts the teacher's vocabulary
for life (``brain/teacher.py``). The planned teacher family has a 248,320-token
vocabulary. At the brain's width of 2,816 the one shared lexicon — reading embedding,
writing embedding and output head are a single tied matrix (``brain/brain.py``) — is
248,320 x 2,816 = 699M parameters, about 18% of the brain. Most of those rows are tokens
for other scripts and for source code, which Gutenberg English and one person's spoken
life will almost never contain. A row that is never the input and never the target
receives no gradient but the softmax's push-down: a parameter that is paid for in
memory, optimizer state and every logit computation, and learns nothing.

Byte-level BPE makes an *exact* reduction possible. Every token of such a vocabulary is
a string over a 256-character alphabet, one character per byte, and each of those 256
characters is itself a token. So a token can always be re-spelled as its bytes. Keep
the tokens the corpus actually uses, plus all 256 byte tokens and every special token,
and any other token becomes a short run of kept tokens. Nothing becomes
unrepresentable; a rare word costs a few more positions instead of a row of its own.

The run is not bytes when it need not be. Every BPE token was made by one merge of two
smaller tokens, so a cut token is re-spelled down its own merge tree and stops at the
first kept pieces: a cut " Ellingsworth" becomes " Ell" + "ings" + "worth" when those
are kept, not thirteen bytes. Bytes are the floor the recursion can always reach, and
the whole path when a backend exposes no merge table. Either way the pieces concatenate
to the token's exact bytes, so decoding is unchanged.

What this file provides:

``SubVocabulary``          which teacher ids are kept, and the id maps both ways.
``SubVocabTokenizer``      the teacher's tokenizer speaking the kept ids, with the same
                           interface as ``brain.data.tokenizer._Adapter``.
``gather_teacher_logits``  the teacher's logits restricted to the kept ids, in student
                           order, so distillation is a KL over the brain's vocabulary.
``dropped_mass``           how much teacher probability fell on tokens that were cut —
                           the price of the cut, measured rather than assumed.
``build_subvocab_tokenizer`` and ``teacher_logits`` / ``student_width``
                           the hooks ``build_tokenizer`` and ``LanguageTeacher`` call.

The cut is chosen by ``scripts/build_vocabulary.py`` from token counts over the corpus.

What distillation loses. Under a sub-vocabulary the teacher reads the brain's token
stream mapped back to teacher ids, so a re-spelled word reaches it in pieces rather
than as its canonical token — slightly off its training distribution, at exactly the
positions the corpus says are rare. And where the teacher's prediction is a token that
was cut, that probability has nowhere to go in the student's space; the kept part is
renormalised (the softmax over gathered logits does this by construction) and the lost
fraction is what ``dropped_mass`` reports. If it is large, the cut was too aggressive.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import weakref
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

FORMAT = "brain-subvocabulary/1"

# Logit given to an id the teacher's head lacks. Matches ``align_vocabulary`` in
# brain/teacher.py: large enough to carry no probability, small enough to stay finite in
# bf16 so a softmax over it never produces NaN.
_ABSENT_LOGIT = -1e4


# ------------------------------------------------------------------ byte alphabet
def byte_alphabet() -> Dict[int, str]:
    """The GPT-2 byte-to-character table every byte-level BPE uses.

    Printable bytes stand for themselves; the rest (control characters, space, and a few
    Latin-1 positions) are shifted to code points 256 and up, so that no token string
    contains whitespace. ``Ġ`` is a space, ``Ċ`` a newline. ``tokenizers``'
    ``ByteLevel.alphabet()`` is the same 256 characters.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    table = {b: chr(b) for b in printable}
    shift = 0
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + shift)
            shift += 1
    return table


_BYTE_OF_CHAR: Dict[str, int] = {char: b for b, char in byte_alphabet().items()}


# --------------------------------------------------------- uniform backend access
class _Vocabulary:
    """The two backends' token tables behind one small interface.

    ``BPETokenizer`` wraps a ``tokenizers.Tokenizer`` (``id_to_token``/``token_to_id``);
    ``HFTokenizer`` wraps a transformers tokenizer (``convert_ids_to_tokens``/
    ``convert_tokens_to_ids``). Re-spelling needs token strings and the reverse lookup,
    and nothing else, so this is all that differs between them.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.backend = getattr(tokenizer, "_backend", tokenizer)
        self.raw = hasattr(self.backend, "id_to_token")  # a tokenizers.Tokenizer

    def tokens(self, ids: Sequence[int]) -> List[Optional[str]]:
        """The token string of each id in ``ids`` (None for an id the tokenizer has no string for)."""
        ids = [int(i) for i in ids]
        if self.raw:
            return [self.backend.id_to_token(i) for i in ids]
        return list(self.backend.convert_ids_to_tokens(ids))

    def id(self, token: str) -> Optional[int]:
        """The id whose token is exactly the string ``token``, or None if there is none."""
        if self.raw:
            found = self.backend.token_to_id(token)
        else:
            found = self.backend.convert_tokens_to_ids(token)
        # A transformers tokenizer answers an unknown string with its unk id rather than
        # None; only an id that names this exact string counts.
        if found is None or self.tokens([found])[0] != token:
            return None
        return int(found)

    def added(self) -> Dict[int, Tuple[str, bool]]:
        """``{id: (content, special)}`` for every token added outside the BPE model."""
        if self.raw:
            table = self.backend.get_added_tokens_decoder()
        else:
            table = getattr(self.backend, "added_tokens_decoder", {}) or {}
        return {int(i): (str(t.content), bool(t.special)) for i, t in table.items()}

    def merges(self) -> Dict[str, Tuple[str, str]]:
        """``{token: (left, right)}`` — the merge that made each BPE token.

        Read from the serialized model, which both backends expose. Empty when there is
        none (not BPE, or an unusual backend); re-spelling then falls back to bytes.
        """
        raw = self.backend if self.raw else getattr(self.backend, "backend_tokenizer", None)
        try:
            model = json.loads(raw.to_str()).get("model", {})
        except Exception:
            return {}
        if model.get("type") != "BPE":
            return {}
        table: Dict[str, Tuple[str, str]] = {}
        for merge in model.get("merges") or []:
            # "a b" in older files, ["a", "b"] in newer. Byte-level tokens hold no
            # spaces (a space is Ġ), so splitting on the first one is unambiguous.
            left, right = merge.split(" ", 1) if isinstance(merge, str) else merge
            # The first merge to produce a string is the one BPE applies; any of them
            # would concatenate to the same bytes.
            table.setdefault(left + right, (left, right))
        return table

    def encode_many(self, texts: Sequence[str]) -> List[List[int]]:
        """Encode several texts at once — the Rust side spreads a batch over cores."""
        if not texts:
            return []
        if self.raw:
            return [e.ids for e in self.backend.encode_batch(list(texts))]
        if callable(self.backend):
            out = self.backend(list(texts), add_special_tokens=False, verbose=False)
            return [list(ids) for ids in out["input_ids"]]
        return [self.tokenizer.encode(t) for t in texts]


def _token_bytes(
    token_id: int, token: Optional[str], added: Dict[int, Tuple[str, bool]]
) -> bytes:
    """The bytes a token decodes to — what its re-spelling must reproduce.

    An ordinary byte-level token is a string over the 256-character alphabet, so its
    bytes are read off character by character. An added token (``<think>``, a run of
    spaces) is stored as the literal text it matched rather than in that alphabet —
    reading ``"  "`` character by character would fail, and ``"é"`` would silently give
    the single byte 0xE9 — so its bytes are its text's UTF-8, which is also what
    ``tokenizers`` decodes it to.
    """
    if token_id in added:
        return added[token_id][0].encode("utf-8")
    if token is None:
        raise ValueError(f"token id {token_id} has no string in this tokenizer")
    try:
        return bytes(_BYTE_OF_CHAR[c] for c in token)
    except KeyError:
        raise ValueError(
            f"token {token!r} (id {token_id}) is not over the byte-level alphabet. "
            f"Sub-vocabularies need a byte-level BPE (GPT-2, Qwen, Llama-3 style); a "
            f"SentencePiece vocabulary with <0x..> byte fallback is not supported."
        ) from None


def always_kept(tokenizer) -> Dict[str, List[int]]:
    """The ids no corpus count can remove: the 256 byte tokens and every special.

    The bytes are what makes the cut lossless — any token can be re-spelled from them.
    The specials carry structure the corpus never shows as text: padding (which is
    also the CTC blank), end of utterance, the ``<|vision|>`` slot the film pipeline
    writes frame features into, and the teacher's turn markers.
    """
    vocab = _Vocabulary(tokenizer)
    alphabet = byte_alphabet()
    base, missing = [], []
    for b in range(256):
        found = vocab.id(alphabet[b])
        if found is None:
            missing.append(b)
        else:
            base.append(found)
    if missing:
        raise ValueError(
            f"{len(missing)} of the 256 byte tokens are missing from this vocabulary "
            f"(first: byte {missing[0]}). Without all of them a cut token could not be "
            f"re-spelled, so a sub-vocabulary cannot be lossless."
        )
    special = {i for i, (_, is_special) in vocab.added().items() if is_special}
    for name in ("pad_id", "eos_id", "vision_id", "user_id", "assistant_id"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            special.add(int(value))
    special.update(int(i) for i in getattr(vocab.backend, "all_special_ids", []) or [])
    # >>> think: a thinking model's markers are not "special" (Qwen3.5 lists <think> as an
    # ordinary added token), yet a corpus never contains them; cut, its own thinking
    # format (brain/agency/thinking.py) would be re-spelled out of existence.
    for marker in THINKING_MARKERS:
        found = vocab.id(marker)
        if found is not None:
            special.add(found)
    # <<< think
    return {"bytes": sorted(set(base)), "special": sorted(special - set(base))}


#: Tokens a thinking model thinks between, kept in every cut that has them.
THINKING_MARKERS = ("<think>", "</think>", "<|im_start|>", "<|im_end|>")


def fingerprint(tokenizer, ids: Sequence[int]) -> str:
    """A digest of the token strings at ``ids``.

    A sub-vocabulary is a list of integers, and integers mean nothing without the
    tokenizer they index. Qwen3.5 and Qwen4 could share a vocabulary size and differ in
    content; this is what notices.
    """
    digest = hashlib.sha256()
    for token_id, token in zip(ids, _Vocabulary(tokenizer).tokens(ids)):
        digest.update(f"{int(token_id)}\t{token}\n".encode("utf-8", "surrogatepass"))
    return "sha256:" + digest.hexdigest()


# ------------------------------------------------------------------- the subset
class SubVocabulary:
    """Which teacher ids the brain keeps, and the maps between the two id spaces.

    Student id ``i`` is the ``i``-th smallest kept teacher id. Sorting keeps the
    teacher's own order — the specials stay at the front of the table, byte tokens stay
    together — and makes the map reproducible from the id list alone.
    """

    def __init__(
        self,
        teacher: str,
        teacher_vocab_size: int,
        kept: Iterable[int],
        counts: Optional[Sequence[int]] = None,
        fingerprint: Optional[str] = None,
        meta: Optional[dict] = None,
    ):
        kept = sorted({int(i) for i in kept})
        if not kept:
            raise ValueError("a sub-vocabulary must keep at least one token")
        if kept[0] < 0 or kept[-1] >= teacher_vocab_size:
            raise ValueError(
                f"kept ids span {kept[0]}..{kept[-1]}, outside the teacher's "
                f"{teacher_vocab_size}-token vocabulary"
            )
        self.teacher = teacher
        self.teacher_vocab_size = int(teacher_vocab_size)
        self.kept: List[int] = kept
        self.counts: Optional[List[int]] = (
            [int(c) for c in counts] if counts is not None else None
        )
        if self.counts is not None and len(self.counts) != len(kept):
            raise ValueError("counts must align with the kept ids")
        self.fingerprint = fingerprint
        self.meta = dict(meta or {})

        self.student_to_teacher = torch.tensor(kept, dtype=torch.long)
        self.teacher_to_student = torch.full((self.teacher_vocab_size,), -1, dtype=torch.long)
        self.teacher_to_student[self.student_to_teacher] = torch.arange(len(kept))
        # Plain-array copies for the tokenizer's hot path, where a tensor per call would
        # cost more than the lookup.
        self._t2s = self.teacher_to_student.numpy()
        self._s2t = self.student_to_teacher.numpy()
        self._verified: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

    @property
    def size(self) -> int:
        """How many teacher tokens are kept: the student's vocabulary size."""
        return len(self.kept)

    def __len__(self) -> int:
        return len(self.kept)

    def __repr__(self) -> str:
        return (
            f"SubVocabulary({self.teacher!r}, {self.size:,} of "
            f"{self.teacher_vocab_size:,} teacher tokens)"
        )

    # ------------------------------------------------------------------ maps
    def is_kept(self, teacher_id: int) -> bool:
        """Whether teacher id ``teacher_id`` is among the kept tokens."""
        return 0 <= teacher_id < self.teacher_vocab_size and bool(self._t2s[teacher_id] >= 0)

    def to_student(self, teacher_ids: torch.Tensor) -> torch.Tensor:
        """Teacher ids to student ids; ``-1`` where the token was cut."""
        table = self.teacher_to_student.to(teacher_ids.device)
        return table[teacher_ids]

    def to_teacher(self, student_ids: torch.Tensor) -> torch.Tensor:
        """Student ids to teacher ids — what the teacher must be fed."""
        table = self.student_to_teacher.to(student_ids.device)
        return table[student_ids]

    def matches(self, tokenizer) -> bool:
        """Whether this sub-vocabulary was cut from ``tokenizer``.

        Width alone would accept any tokenizer of the same size; the fingerprint checks
        the kept tokens are the same strings. Cached per tokenizer object, because the
        teacher asks on every forward pass.
        """
        width = getattr(tokenizer, "vocab_size", None)
        if tokenizer is None or width != self.teacher_vocab_size:
            return False
        try:
            cached = self._verified.get(tokenizer)
        except TypeError:  # not weak-referenceable; check every time
            cached = None
        if cached is not None:
            return cached
        verdict = (
            self.fingerprint is None or fingerprint(tokenizer, self.kept) == self.fingerprint
        )
        try:
            self._verified[tokenizer] = verdict
        except TypeError:
            pass
        return verdict

    # ------------------------------------------------------------------ files
    def to_json(self) -> dict:
        """The sub-vocabulary as a JSON-ready record (what ``save`` writes and ``load`` reads)."""
        return {
            "format": FORMAT,
            "teacher": self.teacher,
            "teacher_vocab_size": self.teacher_vocab_size,
            "size": self.size,
            "fingerprint": self.fingerprint,
            "kept": self.kept,
            "counts": self.counts,
            **({"meta": self.meta} if self.meta else {}),
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Write the sub-vocabulary to ``path`` as JSON, through a temporary file so an interrupted save
        leaves the old one whole; returns ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_json()), encoding="utf-8")
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SubVocabulary":
        """The sub-vocabulary saved at ``path``, with that path noted in its ``meta``. Raises
        ``ValueError`` for a file in another format."""
        path = Path(path)
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} file (format={record.get('format')!r})")
        sub = cls(
            teacher=record["teacher"],
            teacher_vocab_size=record["teacher_vocab_size"],
            kept=record["kept"],
            counts=record.get("counts"),
            fingerprint=record.get("fingerprint"),
            meta=record.get("meta"),
        )
        sub.meta.setdefault("path", str(path))
        return sub


def select_kept(
    counts: np.ndarray, min_count: int, always: Iterable[int]
) -> List[int]:
    """Ids seen at least ``min_count`` times, plus the ones that must always stay."""
    seen = np.flatnonzero(np.asarray(counts) >= max(int(min_count), 1))
    return sorted(set(seen.tolist()) | {int(i) for i in always})


# ------------------------------------------------------------------ re-spelling
class Respeller:
    """How every teacher token is written in a given set of kept tokens.

    Built once per tokenizer: the token strings, the added tokens and the merge table
    are read here, and ``table`` turns them into a spelling for every teacher id under
    a particular cut. A kept token spells as itself. A cut one is split by the merge
    that made it, recursively, until every piece is kept — the 256 byte tokens always
    are, so this always ends. An added token has no merge; it is spelled as the bytes
    of its text.

    The result is flattened — ``flat[offsets[t]:offsets[t + 1]]`` is token ``t``'s
    spelling — because encoding is on the data loader's hot path, and two integer
    arrays let a whole sequence be mapped in a handful of vectorized operations.
    """

    def __init__(self, tokenizer, merges: bool = True):
        self.vocab = _Vocabulary(tokenizer)
        self.size = int(tokenizer.vocab_size)
        self.tokens = self.vocab.tokens(range(self.size))
        self.added = self.vocab.added()
        self.merges = self.vocab.merges() if merges else {}
        alphabet = byte_alphabet()
        self.byte_ids = [self.vocab.id(alphabet[b]) for b in range(256)]
        if any(i is None for i in self.byte_ids):
            always_kept(tokenizer)  # raises with the specific missing byte

    def token_bytes(self, teacher_id: int) -> bytes:
        """The bytes teacher token ``teacher_id`` stands for."""
        return _token_bytes(teacher_id, self.tokens[teacher_id], self.added)

    def table(self, teacher_to_student: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(offsets, flat)``: every teacher id's spelling in student ids."""
        t2s = np.asarray(teacher_to_student)
        byte_students = [int(t2s[i]) for i in self.byte_ids]
        if min(byte_students) < 0:
            raise ValueError("a byte token was cut; nothing could be re-spelled from it")
        # Model tokens by string -> student id, for the merge-tree walk. Added tokens
        # are excluded: their strings are literal text, not byte-level spellings.
        kept_string: Dict[str, int] = {}
        for teacher_id in np.flatnonzero(t2s >= 0).tolist():
            token = self.tokens[teacher_id]
            if token is not None and teacher_id not in self.added:
                kept_string.setdefault(token, int(t2s[teacher_id]))
        memo: Dict[str, List[int]] = {}

        def spell_string(token: str) -> List[int]:
            found = kept_string.get(token)
            if found is not None:
                return [found]
            if token in memo:
                return memo[token]
            pair = self.merges.get(token)
            if pair is None:
                pieces = [byte_students[_BYTE_OF_CHAR[c]] for c in token]
            else:
                pieces = spell_string(pair[0]) + spell_string(pair[1])
            memo[token] = pieces
            return pieces

        spellings: List[List[int]] = []
        for teacher_id in range(self.size):
            student = int(t2s[teacher_id])
            if student >= 0:
                spellings.append([student])
                continue
            token = self.tokens[teacher_id]
            if teacher_id in self.added or token is None:
                raw = self.token_bytes(teacher_id) if token is not None else b""
                # A hole in the id space (no token string) is never produced by the
                # tokenizer, so it is given an empty spelling rather than an error.
                spellings.append([byte_students[b] for b in raw])
                continue
            try:
                spellings.append(spell_string(token))
            except RecursionError:  # a pathological merge chain; bytes still work
                spellings.append([byte_students[b] for b in self.token_bytes(teacher_id)])
            except KeyError:
                self.token_bytes(teacher_id)  # raises the explanatory error
                raise
        lengths = np.fromiter((len(x) for x in spellings), dtype=np.int64, count=self.size)
        offsets = np.zeros(self.size + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        flat = np.fromiter(
            itertools.chain.from_iterable(spellings), dtype=np.int64, count=int(offsets[-1])
        )
        return offsets, flat


# ---------------------------------------------------------------- the tokenizer
class SubVocabTokenizer:
    """The teacher's tokenizer, speaking only the kept ids.

    Encoding runs the teacher's tokenizer unchanged — so the brain segments text
    exactly as the teacher does wherever it can — then maps kept ids straight across
    and re-spells each cut token from kept pieces (``Respeller``). Decoding maps back to
    teacher ids and lets the teacher's own decoder join them, so a re-spelled word comes
    back as the same bytes the whole token would have produced.

    The interface is ``brain.data.tokenizer._Adapter``'s: a padded ``[max_tokens]``
    LongTensor from ``encode``, ``encode_ids`` for the raw list, and ``vocab_size`` /
    ``pad_id`` / ``PAD`` / ``VOCAB_SIZE``, all in the student's id space. The language
    heads size themselves from ``vocab_size``, so this is the whole switch.
    """

    def __init__(
        self, inner, subvocab: SubVocabulary, max_tokens: int = 256,
        respeller: Optional[Respeller] = None,
    ):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if inner.vocab_size != subvocab.teacher_vocab_size:
            raise ValueError(
                f"the sub-vocabulary was cut from a {subvocab.teacher_vocab_size:,}-token "
                f"vocabulary and this tokenizer has {inner.vocab_size:,}. It belongs to a "
                f"different teacher; rebuild it with scripts/build_vocabulary.py."
            )
        if not subvocab.matches(inner):
            raise ValueError(
                f"the sub-vocabulary's tokens differ from this tokenizer's at the same "
                f"ids (fingerprint mismatch) — it was cut from a different tokenizer of "
                f"the same size. Rebuild it with scripts/build_vocabulary.py."
            )
        required = always_kept(inner)
        cut = [i for i in required["bytes"] + required["special"] if not subvocab.is_kept(i)]
        if cut:
            raise ValueError(
                f"{len(cut)} byte or special tokens were cut (first: id {cut[0]}); "
                f"without them some text could not be represented."
            )
        self._inner = inner
        self.subvocab = subvocab
        self.max_tokens = max_tokens
        self._offsets, self._flat = (respeller or Respeller(inner)).table(subvocab._t2s)

        self.vocab_size = subvocab.size
        self.VOCAB_SIZE = subvocab.size
        self.pad_id = self._student(inner.pad_id)
        self.PAD = self.pad_id
        self.eos_id = self._student(getattr(inner, "eos_id", None))
        self.vision_id = self._student(getattr(inner, "vision_id", None))

    def _student(self, teacher_id: Optional[int]) -> Optional[int]:
        if teacher_id is None:
            return None
        return int(self.subvocab._t2s[int(teacher_id)])

    @property
    def teacher_tokenizer(self):
        """The teacher's own tokenizer, which works in the full teacher vocabulary."""
        return self._inner

    # ------------------------------------------------------------ re-spelling
    def spell(self, teacher_id: int) -> List[int]:
        """Student ids for one teacher token: itself if kept, else its kept pieces."""
        start, end = self._offsets[teacher_id], self._offsets[teacher_id + 1]
        return self._flat[start:end].tolist()

    def spelled_lengths(self) -> np.ndarray:
        """Student positions each teacher token costs: 1 if kept, more if cut."""
        return np.diff(self._offsets)

    def to_student_ids(self, teacher_ids: Sequence[int]) -> List[int]:
        """Map a teacher id sequence, re-spelling whatever was cut.

        The common case — every token kept — is one gather; a sequence with cut tokens
        expands each one in place with a repeat-and-offset index, still without a
        Python loop over tokens.
        """
        if not len(teacher_ids):
            return []
        ids = np.asarray(teacher_ids, dtype=np.int64)
        starts = self._offsets[ids]
        lengths = self._offsets[ids + 1] - starts
        if (lengths == 1).all():
            return self._flat[starts].tolist()
        ends = np.cumsum(lengths)
        within = np.arange(int(ends[-1])) - np.repeat(ends - lengths, lengths)
        return self._flat[np.repeat(starts, lengths) + within].tolist()

    def to_teacher_ids(self, student_ids: Sequence[int]) -> List[int]:
        """Student ids back to teacher ids. Ids outside the vocabulary are skipped — an
        untrained head cannot emit them, but a caller's stray value should not crash
        a decode."""
        size = self.subvocab.size
        table = self.subvocab._s2t
        return [int(table[i]) for i in (int(v) for v in student_ids) if 0 <= i < size]

    # -------------------------------------------------------------- interface
    def encode_ids(self, text: str, add_eos: bool = False) -> List[int]:
        """The raw student id list, for callers that want tokens rather than a tensor."""
        ids = self.to_student_ids(self._inner.encode(text))
        if add_eos and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    def encode(self, text: str, max_tokens: Optional[int] = None) -> torch.Tensor:
        """Padded ``[max_tokens]`` LongTensor, the contract ``ByteTokenizer`` has.

        Truncation counts student positions, so a re-spelled word uses its full length
        of the budget — which is the true cost of cutting it.
        """
        limit = self.max_tokens if max_tokens is None else max_tokens
        ids = self.encode_ids(text)[:limit]
        tokens = torch.full((limit,), self.pad_id, dtype=torch.long)
        if ids:
            tokens[: len(ids)] = torch.tensor(ids, dtype=torch.long)
        return tokens

    def decode(self, ids) -> str:
        """The text for a sequence of student ids (a list or a tensor), decoded by the teacher's tokenizer
        after mapping back to teacher ids."""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return self._inner.decode(self.to_teacher_ids(ids))


# ------------------------------------------------------------------ distillation
def gather_teacher_logits(logits: torch.Tensor, subvocab: SubVocabulary) -> torch.Tensor:
    """The teacher's logits at the kept ids, in student order: ``[..., V] -> [..., K]``.

    A softmax over the result is the teacher's distribution renormalised over the kept
    tokens, which is the only distribution the student can match. The teacher's head
    may be wider than its tokenizer (padding rows, dropped by never being kept) or
    narrower (an added ``<|vision|>``); a kept id past the head gets no probability, as
    ``align_vocabulary`` does. Only the gathered width is ever allocated — at a 248k
    vocabulary one 4,096-token row of logits is 2 GB in bf16, and padding it out first
    would copy all of it.
    """
    index = subvocab.student_to_teacher.to(logits.device)
    width = logits.shape[-1]
    if int(subvocab.kept[-1]) < width:
        return logits.index_select(-1, index)
    gathered = logits.index_select(-1, index.clamp_max(width - 1))
    return gathered.masked_fill(index >= width, _ABSENT_LOGIT)


def dropped_mass(
    logits: torch.Tensor, subvocab: SubVocabulary, temperature: float = 1.0
) -> torch.Tensor:
    """Teacher probability on tokens that were cut, per position: ``[..., V] -> [...]``.

    The teacher was trained on its canonical tokenisation, so where the next word is
    rare it predicts the whole rare token, and that mass has no student counterpart.
    Reported, not corrected: a few percent says the cut is sound; tens of percent says
    ``--min-count`` was too high. Rows past the tokenizer (head padding) are excluded,
    since no tokenizer ever produces them.
    """
    logits = logits[..., : subvocab.teacher_vocab_size].float() / float(temperature)
    total = torch.logsumexp(logits, dim=-1)
    kept = torch.logsumexp(gather_teacher_logits(logits, subvocab), dim=-1)
    return (-torch.expm1(kept - total)).clamp(0.0, 1.0)


# ------------------------------------------------------------------ the hooks
# The sub-vocabularies the brain currently speaks, most recent last. ``build_tokenizer``
# is cached per specification so that every caller shares one tokenizer without
# threading it through a dozen signatures; the teacher finds its sub-vocabulary here for
# the same reason. Matching is by fingerprint, so a sub-vocabulary is only ever applied
# to the tokenizer it was cut from.
_ACTIVE: List[SubVocabulary] = []


def register(subvocab: SubVocabulary) -> SubVocabulary:
    """Make ``subvocab`` the most recent sub-vocabulary the brain speaks (``subvocabulary_for``
    looks there first) and return it. Registering one again moves it to the end."""
    if subvocab in _ACTIVE:
        _ACTIVE.remove(subvocab)
    _ACTIVE.append(subvocab)
    return subvocab


def clear_registry() -> None:
    """Forget every registered sub-vocabulary (tests use it to start clean)."""
    _ACTIVE.clear()


def subvocabulary_for(tokenizer) -> Optional[SubVocabulary]:
    """The registered sub-vocabulary cut from ``tokenizer``, if the brain speaks one."""
    for subvocab in reversed(_ACTIVE):
        if subvocab.matches(tokenizer):
            return subvocab
    return None


def student_width(tokenizer) -> Optional[int]:
    """The teacher's vocabulary as the brain sees it: the kept size under a
    sub-vocabulary, the full size otherwise. What ``LanguageTeacher.vocab_size``
    should report, so ``agrees_with`` compares like with like."""
    if tokenizer is None:
        return None
    subvocab = subvocabulary_for(tokenizer)
    return subvocab.size if subvocab is not None else getattr(tokenizer, "vocab_size", None)


@torch.no_grad()
def teacher_logits(core, tokens: torch.Tensor, tokenizer) -> torch.Tensor:
    """The teacher's next-token logits over the brain's tokens, in the brain's width.

    ``tokens`` are student ids. Without a sub-vocabulary they are the teacher's ids too
    and this is exactly the old ``align_vocabulary`` path. With one, they are mapped to
    teacher ids before the forward pass and the logits are gathered back to the kept
    ids after it.
    """
    subvocab = subvocabulary_for(tokenizer)
    if subvocab is None:
        logits = core.forward(input_ids=tokens.to(core.device))
        width = tokenizer.vocab_size
        have = logits.shape[-1]
        if have >= width:
            return logits[..., :width]
        pad = logits.new_full((*logits.shape[:-1], width - have), _ABSENT_LOGIT)
        return torch.cat([logits, pad], dim=-1)
    logits = core.forward(input_ids=subvocab.to_teacher(tokens).to(core.device))
    return gather_teacher_logits(logits, subvocab)


def load_teacher_tokenizer(spec: str, relative_to: Optional[Path] = None):
    """The teacher's own tokenizer from ``bpe:<path>`` or ``hf:<name>``.

    A relative ``bpe:`` path is read relative to the sub-vocabulary file first — that
    is how ``scripts/build_vocabulary.py`` writes it, so a checkpoint folder can move as
    a whole — and from the working directory if nothing is there.
    """
    kind, _, rest = spec.partition(":")
    if kind == "bpe":
        from ..core.tokenizer import BPETokenizer

        path = Path(rest)
        if relative_to is not None and not path.is_absolute():
            beside = Path(relative_to) / path
            if beside.exists():
                path = beside
        return BPETokenizer.load(path)
    if kind == "hf":
        from ..core.tokenizer import HFTokenizer

        return HFTokenizer.load(rest)
    raise ValueError(f"unknown teacher tokenizer {spec!r}; expected bpe:<path> or hf:<name>")


def build_subvocab_tokenizer(spec: str, max_tokens: int = 256) -> SubVocabTokenizer:
    """The registry entry for ``sub:<path-to-json>``.

    Loads the sub-vocabulary, loads the teacher tokenizer it names, checks the two
    belong together, and registers it so the teacher distils into the same ids.
    """
    path = Path(spec[4:] if spec.startswith("sub:") else spec)
    subvocab = SubVocabulary.load(path)
    inner = load_teacher_tokenizer(subvocab.teacher, relative_to=path.parent)
    tokenizer = SubVocabTokenizer(inner, subvocab, max_tokens)
    register(subvocab)
    return tokenizer
