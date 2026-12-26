"""Language from another model, in the loop from the first step.

The forecast this answers: a life recording teaches perception magnificently and
language barely at all. 175,000 hours of watching gives 316M visual windows and, for
language, a 29 GB corpus of pre-1928 fiction — about 6.4B word-equivalent tokens
against the 79B a 3.9B model wants. One pass reads all of it 1.1 times, so further
passes re-read rather than extend. A child does not learn to speak from watching, and
neither will this.

So language is borrowed rather than discovered. A frozen open-weights model sits beside
the brain and teaches it, three ways:

**Distillation.** The brain's next-token distribution is pulled toward the teacher's.
This is the part that needs a shared token space — a KL divergence between
distributions over different vocabularies is undefined — which is why
``cfg.tokenizer`` can be set to the teacher's own. It is also far more sample-efficient
than learning from the corpus alone: a soft distribution over the whole vocabulary
carries more per example than a single correct token does.

**Answers.** The inquiry cortex generates questions about what it cannot resolve, and
nobody ever replied. Now something does — in conversation, where ``brain/agency/mind.py``
lets the self choose to consult a model, keeps the answer as something it was *told*,
and writes it to a journal inside the text corpus that the next training run reads. In
training the teacher's role is distillation only; answering inside the training loop
would cost a generation per step and is not built.

**From day one.** A child is spoken to from birth. The reading gate opens at six
because reading is schooled, but being talked to is not — so the teacher's channel
opens at zero, under its own gate.

What this is not: the teacher's weights are never copied into the brain, and the brain
does not become a wrapper around it. The teacher is frozen, is not saved in the
checkpoint, and can be swapped or removed between runs. What transfers is the shape of
language, which is exactly the thing the corpus cannot supply.

On a 128 GB machine a 7B teacher at 4-bit is about 5 GB beside a 70 GB brain. The cost
is a forward pass per text step, no backward.

**What it loaded as is reported, not assumed.** 4-bit needs bitsandbytes, which has
historically had no aarch64 wheel — and the 128 GB machine is aarch64. If a failed
4-bit load meant no teacher, the brain would learn language from the corpus alone for
months with one line in a log to say so. So the core falls back, 4-bit to 8-bit to
unquantized, printing each step and why, and the teacher prints once what it actually
is and what it measurably occupies. A 7B teacher in bf16 is about 14 GB: room to spare
beside the brain on 128 GB, and more than a 16 GB card has. ``max_resident_gb`` is the
line between those two cases — past it the teacher is refused with a reason rather than
loaded into memory the brain needs.

**Or on another machine.** ``name = "remote:<device|auto>:<model>"`` runs the teacher on
one of the owner's enrolled devices (``brain/distributed``, ``docs/distributed.md``)
instead of beside the brain: a 9B teacher on a 32 GB card gives the training machine
~20 GB back. The brain's side keeps only the model's tokenizer — the vocabulary is
still checked by identity here, and the worker refuses any request whose vocabulary
fingerprint is not the one it loaded. ``request_targets`` asks for a batch's targets
ahead of time (the trainer does so for the next batch while it trains this one), and a
device that vanishes costs those steps their distillation, said once, never the run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.subvocab import (
    dropped_mass, gather_teacher_logits, student_width, subvocabulary_for, teacher_logits,
)

#: ``remote:<device name | auto>:<model>`` — the teacher (or an instrument) on another of
#: the owner's machines. The device is a name from ``python -m brain.distributed pair``
#: (letters, digits, ``.``, ``_``, ``-``: never a colon), so the model is everything after
#: the second colon.
REMOTE_PREFIX = "remote:"
#: ``llama:<url>#<gguf>`` — a teacher served by llama.cpp's server (``brain/llama_teacher.py``).
LLAMA_PREFIX = "llama:"


def split_remote(name: str) -> Optional[tuple]:
    """``"remote:pc-32gb:Qwen/Qwen3.5-9B"`` -> ``("pc-32gb", "Qwen/Qwen3.5-9B")``; None
    for a name that is not remote. A remote name without a model is an error."""
    if not isinstance(name, str) or not name.startswith(REMOTE_PREFIX):
        return None
    device, sep, model = name[len(REMOTE_PREFIX):].partition(":")
    if not device or not sep or not model:
        raise ValueError(f"{name!r}: expected remote:<device|auto>:<model>")
    return device, model


def parse_scratch(name: str) -> tuple:
    """``scratch:<preset>:<seed>[:[bpe:]<tokenizer.json>]`` -> (preset, seed, path).

    A teacher that needs no download: a small randomly initialised core whose weights
    are fixed by the seed, so two machines build the same one. For tests and dry runs.
    """
    parts = name.split(":", 3)
    if len(parts) < 3 or parts[0] != "scratch":
        raise ValueError(f"{name!r}: expected scratch:<preset>:<seed>[:<tokenizer.json>]")
    preset, seed = parts[1], parts[2]
    try:
        seed_value = int(seed)
    except ValueError:
        raise ValueError(f"{name!r}: the seed {seed!r} is not an integer") from None
    path = parts[3] if len(parts) > 3 else ""
    if path.startswith("bpe:"):
        path = path[4:]
    return preset, seed_value, path


def model_tokenizer(name: str):
    """The tokenizer of the model ``name`` names, loaded here without its weights —
    what a remote teacher or instrument reads and writes ids in."""
    from .core.tokenizer import BPETokenizer, ByteTokenizer, HFTokenizer

    if name.startswith("scratch:"):
        _, _, path = parse_scratch(name)
        if not path:
            return ByteTokenizer()
        from pathlib import Path

        if not Path(path).exists():
            raise FileNotFoundError(f"tokenizer {path} does not exist")
        return BPETokenizer.load(path)
    return HFTokenizer.load(name)


def build_named_core(name: str, *, quantize: str = "none", device: str = "auto",
                     max_resident_gb: float = 0.0):
    """The frozen core a teacher ``name`` names: open weights by model id, or
    ``scratch:<preset>:<seed>[:<tokenizer.json>]``. The one path a local teacher and a
    worker hosting it both load through, so the two compute the same thing."""
    from .core.backend import CoreSpec, build_core

    if name.startswith("scratch:"):
        preset, seed, path = parse_scratch(name)
        if path:
            from pathlib import Path

            if not Path(path).exists():
                raise FileNotFoundError(f"tokenizer {path} does not exist")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            core = build_core(CoreSpec(kind="scratch", preset=preset, tokenizer_path=path,
                                       device=device))
    else:
        core = build_core(CoreSpec(kind="open", name=name, quantize=quantize, device=device,
                                   max_resident_gb=max_resident_gb))
    for parameter in core.parameters():
        parameter.requires_grad_(False)
    core.eval()
    return core


@dataclass
class TeacherSpec:
    """Which model teaches, and how hard.

    ``quantize`` is what is asked for. If it cannot be had the core falls back toward
    unquantized and says so, and ``LanguageTeacher.quantization`` is what it got.

    ``max_resident_gb`` is the most the teacher may occupy; 0 means no cap. The teacher
    shares its memory with the brain — on unified memory, with the operating system and
    every data-loader worker as well — and a fallback is always *bigger* than what was
    asked for. A 7B teacher that was planned at 5 GB and falls back to 14 GB is harmless
    on 128 GB and fatal on 16 GB, so the cap turns the second case into a refusal with a
    reason, checked before loading where the size can be estimated.
    """

    name: str = ""                  # "" disables the teacher entirely
    quantize: str = "4bit"          # none | 4bit | 8bit — falls back toward none
    device: str = "auto"
    temperature: float = 2.0        # softens both distributions before the KL
    max_answer_tokens: int = 64
    max_resident_gb: float = 0.0    # refuse a teacher bigger than this; 0 = no cap

    @property
    def enabled(self) -> bool:
        """Whether a teacher is asked for at all (it has a name)."""
        return bool(self.name)


class LanguageTeacher:
    """A frozen open-weights model that teaches the brain to speak.

    Held outside ``Brain`` on purpose. It takes no gradient, is not part of the
    checkpoint, and nothing in the brain's forward pass depends on its presence — so a
    run can start with a teacher and finish without one, or the reverse.
    """

    def __init__(self, spec: TeacherSpec, tokenizer=None):
        self.spec = spec
        self.tokenizer = tokenizer
        self.core = None
        self._warned = False
        # Verdicts of the strong vocabulary check, per student tokenizer. Hashing a
        # 152k-token vocabulary takes a noticeable fraction of a second, and the trainer
        # asks on every text step.
        self._verdicts: Dict[int, tuple] = {}

    # --------------------------------------------------------------- loading
    @classmethod
    def load(cls, spec: TeacherSpec) -> "LanguageTeacher":
        """Build the teacher, or a disabled stand-in if it cannot be had.

        A missing teacher must not end a fortnight's run. It degrades to the corpus
        alone and says so once, which is the same bargain the 8-bit optimizer makes.
        """
        teacher = cls(spec)
        if not spec.enabled:
            return teacher
        if spec.name.startswith(REMOTE_PREFIX):
            return cls._load_remote(teacher, spec)
        if spec.name.startswith(LLAMA_PREFIX):
            return cls._load_llama(teacher, spec)
        from .core.backend import CoreTooLarge

        try:
            core = build_named_core(spec.name, quantize=spec.quantize, device=spec.device,
                                    max_resident_gb=spec.max_resident_gb)
            teacher.core = core
            teacher.tokenizer = core.tokenizer
        except CoreTooLarge as error:
            print(
                f"Teacher {spec.name!r} refused: {error}\n"
                f"  Training continues on the corpus alone, without the language the "
                f"teacher was there to give."
            )
        except Exception as error:
            print(
                f"Teacher {spec.name!r} did not load ({type(error).__name__}: {error}).\n"
                f"  Training continues on the corpus alone — which, for language, is "
                f"the thing the teacher was there to fix."
            )
        else:
            # Once, and measured: what it is, not what the config asked for.
            print(f"Teacher {spec.name}: {teacher.describe()}")
        return teacher

    @staticmethod
    def _load_remote(teacher: "LanguageTeacher", spec: TeacherSpec) -> "LanguageTeacher":
        """A teacher on one of the owner's other machines. Only its tokenizer is loaded
        here; nothing is asked of the device until the first text step, so a device
        that is not yet connected delays distillation, not the start of the run."""
        try:
            from .remote import RemoteTeacherCore

            core = RemoteTeacherCore.from_spec(spec)
        except Exception as error:
            print(
                f"Teacher {spec.name!r} is not available ({type(error).__name__}: {error}).\n"
                f"  Training continues on the corpus alone."
            )
            return teacher
        teacher.core = core
        teacher.tokenizer = core.tokenizer
        print(f"Teacher {spec.name}: {teacher.describe()}")
        return teacher

    @staticmethod
    def _load_llama(teacher: "LanguageTeacher", spec: TeacherSpec) -> "LanguageTeacher":
        """A teacher served by llama.cpp (``llama:<url>#<gguf>``, ``brain/llama_teacher.py``): its
        LM head is read from the GGUF here, its hidden states asked of the server at each text
        step. A GGUF that cannot be read leaves the corpus alone, said once."""
        try:
            from .llama_teacher import GGUFVocabulary, LlamaTeacherCore

            core = LlamaTeacherCore(spec.name)
        except Exception as error:
            print(f"Teacher {spec.name!r} is not available ({type(error).__name__}: {error}).\n"
                  f"  Training continues on the corpus alone.")
            return teacher
        teacher.core = core
        teacher.tokenizer = GGUFVocabulary(core.head.tokens)
        print(f"Teacher {spec.name}: {teacher.describe()}")
        return teacher

    @property
    def ready(self) -> bool:
        """Whether a teacher core was loaded (locally or on another machine)."""
        return self.core is not None

    @property
    def remote(self) -> bool:
        """Whether the teacher runs on another machine (its targets can be requested
        ahead of time, and may not come)."""
        return bool(getattr(self.core, "remote", False))

    @property
    def quantization(self) -> Optional[str]:
        """What the teacher's weights are stored as — ``4bit``, ``8bit`` or ``none`` —
        which after a fallback is not what ``spec.quantize`` asked for."""
        return getattr(self.core, "quantization", "none") if self.ready else None

    @property
    def resident_gb(self) -> Optional[float]:
        """Memory the teacher occupies, measured from its tensors, in GB."""
        if not self.ready:
            return None
        if self.remote:
            return 0.0             # its memory is on the other machine
        from .core.backend import GB, resident_bytes

        return resident_bytes(self.core) / GB

    def describe(self) -> str:
        """What the teacher loaded as and what it costs, e.g. ``4-bit NF4, 4.6 GB resident``."""
        if not self.ready:
            return "not loaded"
        describe = getattr(self.core, "describe", None)
        return describe() if describe else f"{self.resident_gb:.1f} GB resident"

    def vocab_size(self) -> Optional[int]:
        """The teacher's vocabulary as the brain sees it: the kept size when the brain
        speaks a sub-vocabulary cut from it, the full size otherwise."""
        return student_width(self.tokenizer) if self.ready else None

    # ---------------------------------------------------------- distillation
    @torch.no_grad()
    def logits(self, tokens: torch.Tensor) -> Optional[torch.Tensor]:
        """The teacher's next-token logits over ``tokens`` ``[B, L]``, in the shared
        vocabulary's width.

        Open models usually pad their output layer past the tokenizer (Qwen2.5-7B has
        152,064 rows for ~151,666 tokens), and this repository's ``<|vision|>`` token
        can make the tokenizer one longer than the head. Ids past the tokenizer are
        never produced, so the extra rows are dropped; ids the head lacks get no
        probability. Either way the brain and teacher compare the same tokens.
        """
        if not self.ready:
            return None
        if self.remote:
            raise RuntimeError(
                "a remote teacher sends its top-k (targets), never full logits: a text "
                "step's logits over its vocabulary would be gigabytes on the wire")
        # Under a sub-vocabulary the brain's ids are mapped to the teacher's on the way
        # in and the logits gathered to the kept ids on the way out
        # (brain/data/subvocab.py); otherwise this is exactly align_vocabulary.
        return teacher_logits(self.core, tokens, self.tokenizer)

    @torch.no_grad()
    def targets(
        self, tokens: torch.Tensor, k: int = 64, temperature: Optional[float] = None
    ) -> Optional[Dict[str, torch.Tensor]]:
        """The teacher's top-``k`` softened next-token distribution, row by row.

        Sparse distillation: at full size one text step is 10 rows of 4,096 tokens,
        and full teacher logits over a 152k vocabulary would be 12 GB in bf16 before
        the softmax copies. The top 64 tokens of a capable model carry nearly all its
        probability mass on prose, and are 2,400x smaller. Rows are run one at a time
        so the full-width logits of only one row ever exist.

        Top-k is taken on the logits as the teacher produced them and only the ``k``
        survivors are converted to float and divided by the temperature — dividing by a
        positive constant does not change which tokens are on top. A full-width float
        copy of a 4,096-token row over 152k tokens would be 2.5 GB, and the softened
        copy another 2.5 GB, beside the teacher's own 1.2 GB of bf16 logits.
        """
        if not self.ready:
            return None
        temperature = self.spec.temperature if temperature is None else temperature
        if self.remote:
            return self.collect(self.request_targets(tokens, k, temperature),
                                device=tokens.device)
        out = top_k_targets(self.core, self.tokenizer, tokens, k, temperature,
                            subvocabulary_for(self.tokenizer))
        out["indices"] = out["indices"].to(tokens.device)
        out["probabilities"] = out["probabilities"].to(tokens.device)
        return out

    def request_targets(self, tokens: torch.Tensor, k: int = 64,
                        temperature: Optional[float] = None):
        """``targets`` as a ``concurrent.futures.Future``, asked for now.

        A remote teacher starts computing at once on its device and the future resolves
        when the answer arrives (to None if no device can give one); pass it to
        ``collect``. A local teacher computes here and returns a finished future, so a
        caller need not know which it has.
        """
        import concurrent.futures

        temperature = self.spec.temperature if temperature is None else temperature
        if self.ready and self.remote:
            return self.core.request(tokens, k, temperature,
                                     subvocabulary_for(self.tokenizer))
        future: concurrent.futures.Future = concurrent.futures.Future()
        try:
            future.set_result(self.targets(tokens, k, temperature))
        except Exception as error:
            future.set_exception(error)
        return future

    def discard(self, future) -> None:
        """Withdraw a ``request_targets`` future that will not be collected."""
        if future is None:
            return
        if self.ready and self.remote:
            self.core.cancel(future)
        else:
            future.cancel()

    def collect(self, future, device: Optional[torch.device] = None
                ) -> Optional[Dict[str, torch.Tensor]]:
        """The targets a ``request_targets`` future holds, waiting if they are not here
        yet; None if they cannot be had (a remote device gone, or too slow). Never
        raises for a remote failure: a missing teacher costs a step its distillation,
        not the run."""
        if future is None:
            return None
        if self.ready and self.remote:
            out = self.core.wait(future)
        else:
            out = future.result()
        if out is not None and device is not None:
            out = dict(out)
            out["indices"] = out["indices"].to(device, non_blocking=True)
            out["probabilities"] = out["probabilities"].to(device, non_blocking=True)
        return out

    def agrees_with(self, student: Union[int, object]) -> bool:
        """Whether token-level distillation is even defined.

        Checked rather than assumed: a KL divergence between distributions over
        different vocabularies is meaningless, and the failure would be silent — the
        shapes only mismatch if you are lucky.

        Pass the student's *tokenizer* for the check that means something: the two
        vocabularies must be the same ``(token, id)`` pairs, compared by fingerprint.
        Passing an ``int`` compares sizes only, which is the weak check — Mistral-7B
        and Llama-2 both have 32,000 tokens and assign them differently, so a size
        match would let distillation pull every id toward some other token's
        probability, with nothing to show for it but a loss that never falls.
        """
        teacher_vocab = self.vocab_size()
        if teacher_vocab is None:
            return False
        if self.remote and getattr(self.core, "mismatch", None):
            # The device hosting it loaded a model whose vocabulary is not this one.
            return False
        if hasattr(self.core, "agrees") and not isinstance(student, int):
            # A GGUF's tokens, compared with the brain's string for string (llama_teacher.py).
            return self.core.agrees(student)
        if isinstance(student, int):
            return teacher_vocab == student
        known = self._verdicts.get(id(student))
        if known is not None and known[0] is student:
            return known[1]
        verdict = self._same_vocabulary(student, teacher_vocab)
        self._verdicts[id(student)] = (student, verdict)   # holding it keeps the id unique
        return verdict

    def _same_vocabulary(self, student, teacher_vocab: int) -> bool:
        """Whether ``student`` (a tokenizer) reads the same token ids as this teacher. A sub-vocabulary
        agrees only when it was cut from this teacher's tokenizer and is the cut the teacher translates
        with; any other tokenizer must have the same size and the same vocabulary fingerprint. A pair
        whose fingerprints cannot be read is refused, and said so."""
        if student is self.tokenizer:
            return True
        cut = getattr(student, "subvocab", None)
        if cut is not None:
            # A brain speaking a sub-vocabulary shares the teacher's token space by a
            # recorded map, not by identity. It agrees only if that cut was taken from
            # *this* teacher's tokenizer (fingerprint, checked by matches) and is the cut
            # the teacher will translate with — otherwise logits would be gathered to a
            # different id list than the brain reads. The generic fingerprint below would
            # look through the wrapper to the teacher's own tokenizer and agree for the
            # wrong reason, so this case is decided here.
            active = subvocabulary_for(self.tokenizer)
            return (
                cut.matches(self.tokenizer)
                and active is not None
                and active.kept == cut.kept
                and getattr(student, "vocab_size", None) == teacher_vocab
            )
        if getattr(student, "vocab_size", None) != teacher_vocab:
            return False
        ours, theirs = vocabulary_fingerprint(self.tokenizer), vocabulary_fingerprint(student)
        if ours is None or theirs is None:
            # Equal sizes prove nothing, so an unverifiable pair is refused — said once,
            # since refusing silently would look exactly like a teacher that agreed.
            print(
                f"!! Cannot read the {'teacher' if ours is None else 'brain'}'s "
                f"vocabulary, so the two token spaces cannot be shown to be the same. "
                f"Distillation stays off rather than trust a matching size."
            )
            return False
        return ours == theirs

    # ---------------------------------------------------------------- answers
    @torch.no_grad()
    def answer(self, question: str, context: str = "") -> str:
        """Reply to something the brain could not resolve on its own."""
        if not self.ready or not question.strip():
            return ""
        prompt = (
            "A developing mind is learning about the world and asks a question. "
            "Answer it in one or two plain sentences a child could follow.\n"
            + (f"What it is looking at: {context}\n" if context.strip() else "")
            + f"Question: {question}\nAnswer:"
        )
        ids = torch.tensor(
            [self.tokenizer.encode(prompt)], dtype=torch.long, device=self.core.device
        )
        replies = self.core.generate_text(
            input_ids=ids, max_new_tokens=self.spec.max_answer_tokens,
            greedy=False, temperature=0.4, top_p=0.9,
        )
        return replies[0].strip().split("\n")[0] if replies else ""


@torch.no_grad()
def top_k_targets(core, tokenizer, tokens: torch.Tensor, k: int, temperature: float,
                  subvocab=None) -> Dict[str, torch.Tensor]:
    """The teacher's top-``k`` softened distribution over ``tokens`` ``[B, L]``.

    ``LanguageTeacher.targets`` and a worker hosting the teacher both compute this, so
    the two agree by construction. ``subvocab`` is passed rather than looked up, because
    a worker serves whichever cut the request carries (and may share a process with a
    brain that registered another). Results stay on the core's device.
    """
    indices, probabilities, dropped = [], [], []
    width = tokenizer.vocab_size
    for row in tokens:
        if subvocab is None:
            logits = align_vocabulary(
                core.forward(input_ids=row.unsqueeze(0).to(core.device)), width)
        else:
            # The full row is needed once, to measure how much of the teacher's belief
            # fell on tokens the brain does not have: a few percent says the cut is
            # sound, tens of percent says --min-count was set too high.
            full = core.forward(
                input_ids=subvocab.to_teacher(row.unsqueeze(0)).to(core.device)
            )
            dropped.append(float(dropped_mass(full, subvocab, temperature).mean()))
            logits = gather_teacher_logits(full, subvocab)
            del full
        top = logits.topk(min(k, logits.shape[-1]), dim=-1)
        del logits
        indices.append(top.indices)
        probabilities.append((top.values.float() / temperature).softmax(dim=-1))
    out = {
        "indices": torch.cat(indices),
        "probabilities": torch.cat(probabilities),
        "temperature": temperature,
    }
    if dropped:
        out["dropped_mass"] = sum(dropped) / len(dropped)
    return out


def vocabulary_fingerprint(tokenizer) -> Optional[str]:
    """A hash of a tokenizer's ``(token, id)`` pairs, or None if it exposes none.

    Looks through this repository's wrappers — the data pipeline's adapter
    (``_inner``) and the core's tokenizers (``_backend``) — to whatever has
    ``get_vocab``: a ``transformers`` tokenizer or a ``tokenizers.Tokenizer``, both of
    which include added tokens such as ``<|vision|>``.
    """
    seen = 0
    while tokenizer is not None and not hasattr(tokenizer, "get_vocab") and seen < 4:
        inner = getattr(tokenizer, "_inner", None)
        tokenizer = inner if inner is not None else getattr(tokenizer, "_backend", None)
        seen += 1
    if tokenizer is None or not hasattr(tokenizer, "get_vocab"):
        return None
    try:
        vocabulary = tokenizer.get_vocab()
    except Exception:
        return None
    pairs = sorted((int(index), str(token)) for token, index in vocabulary.items())
    return hashlib.sha256(json.dumps(pairs).encode("utf-8")).hexdigest()


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """KL(teacher || student) over the next-token distribution.

    Forward KL — the teacher is the reference and the student is pulled to cover it —
    which is the right direction for imitation: reverse KL lets a student satisfy the
    objective by collapsing onto one mode of the teacher and ignoring the rest.

    Scaled by ``temperature**2``, the standard correction, because softening the
    distributions shrinks the gradient by the same factor and without it the weight
    would silently depend on the temperature.
    """
    if student_logits.shape[-1] != teacher_logits.shape[-1]:
        raise ValueError(
            f"student vocabulary is {student_logits.shape[-1]} and the teacher's is "
            f"{teacher_logits.shape[-1]}. A KL divergence between distributions over "
            f"different vocabularies is undefined — set cfg.tokenizer to the teacher's."
        )
    length = min(student_logits.shape[1], teacher_logits.shape[1])
    student = student_logits[:, :length].float()
    teacher = teacher_logits[:, :length].float().detach()

    student_log = F.log_softmax(student / temperature, dim=-1)
    teacher_prob = F.softmax(teacher / temperature, dim=-1)

    per_token = F.kl_div(student_log, teacher_prob, reduction="none").sum(dim=-1)
    if mask is not None:
        keep = mask[:, :length].to(per_token.dtype)
        if float(keep.sum()) == 0.0:
            return student_logits.sum() * 0.0
        per_token = (per_token * keep).sum() / keep.sum()
    else:
        per_token = per_token.mean()
    return per_token * (temperature ** 2)


def align_vocabulary(logits: torch.Tensor, width: int) -> torch.Tensor:
    """Trim or pad the last dimension to ``width``; padded ids get no probability."""
    have = logits.shape[-1]
    if have == width:
        return logits
    if have > width:
        return logits[..., :width]
    pad = logits.new_full((*logits.shape[:-1], width - have), -1e4)
    return torch.cat([logits, pad], dim=-1)


# What one chunk of reading_losses may hold in logits and their working copies.
READING_CHUNK_BUDGET = int(1.5 * 2 ** 30)


def reading_chunk(batch: int, vocab: int, budget: int = READING_CHUNK_BUDGET) -> int:
    """Positions per chunk so that a chunk's logits stay inside ``budget`` bytes.

    A position costs about five float copies of a vocabulary-wide row per batch row:
    the head's output, its float copy, the log-softmax, the softened logits and their
    log-softmax. At full size — 10 rows, a 152k vocabulary — that is ~30 MB a
    position, so a chunk is ~50 positions; a fixed 512 would hold ~15 GB forward and
    more in the backward recompute. Never below 16 positions, which would spend the
    step on loop overhead, nor above 512, past which nothing is gained.
    """
    per_position = max(1, batch * vocab * 4 * 5)
    return max(16, min(512, budget // per_position))


def reading_losses(
    hidden: torch.Tensor,
    head: nn.Module,
    tokens: torch.Tensor,
    teacher: Optional[Dict[str, torch.Tensor]] = None,
    chunk: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Next-token cross-entropy and sparse distillation, one chunk of logits at a time.

    ``hidden`` ``[B, L, dim]`` is projected through ``head`` a slice of positions at a
    time inside activation checkpointing, so the forward pass keeps no logits and the
    backward pass rebuilds each slice when it needs it. Peak memory is one chunk of
    logits rather than the whole sequence's: the whole sequence at full size with a
    teacher's vocabulary would be well over 100 GB. ``chunk=None`` sizes the chunk to
    the vocabulary (``reading_chunk``), holding a chunk to about 1.5 GB.

    Position ``t`` predicts token ``t + 1``, for the brain and the teacher alike.

    Distillation is the forward KL from the teacher's top-``k`` distribution, written
    as a soft cross-entropy (the teacher's entropy is constant to the student, so the
    gradient is identical) plus that entropy for reporting, and scaled by ``T**2``.
    """
    from torch.utils.checkpoint import checkpoint

    length = tokens.shape[1]
    targets = tokens[:, 1:]
    count = targets.numel()
    if chunk is None:
        vocab = getattr(head, "out_features", None)
        if vocab is None and isinstance(getattr(head, "weight", None), torch.Tensor):
            vocab = head.weight.shape[0]
        chunk = reading_chunk(tokens.shape[0], vocab) if vocab else 512
    use_teacher = teacher is not None
    temperature = float(teacher["temperature"]) if use_teacher else 1.0

    def piece(h, target, index, probability):
        logits = head(h).float()
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="sum"
        )
        if index is None:
            return ce, ce.new_zeros(())
        log_q = F.log_softmax(logits / temperature, dim=-1).gather(-1, index)
        soft = -(probability * log_q).sum()
        return ce, soft

    total_ce = hidden.new_zeros((), dtype=torch.float32)
    total_soft = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, length - 1, chunk):
        end = min(start + chunk, length - 1)
        h = hidden[:, start:end]
        target = targets[:, start:end]
        index = teacher["indices"][:, start:end] if use_teacher else None
        probability = teacher["probabilities"][:, start:end] if use_teacher else None
        if torch.is_grad_enabled() and h.requires_grad:
            ce, soft = checkpoint(piece, h, target, index, probability, use_reentrant=False)
        else:
            ce, soft = piece(h, target, index, probability)
        total_ce = total_ce + ce
        total_soft = total_soft + soft

    out = {"language_model": total_ce / max(count, 1)}
    if use_teacher:
        p = teacher["probabilities"][:, : length - 1].float()
        entropy = -(p * p.clamp_min(1e-12).log()).sum() / max(count, 1)
        out["distillation"] = (total_soft / max(count, 1) - entropy) * temperature ** 2
    return out
