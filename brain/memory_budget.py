"""What a running life holds beside its brain, sized from the memory its machine has.

The brain's own size is the preset's (``./hbp fit`` chooses it, ``brain/growth/partial.py``
decides how much of it a night trains). Around it a life holds other things whose size is a
choice: the beings its infancy lives at once (``--beings``), the rows of its day a night
relives at once (``--night-rows``) and the rows of text its night reads at once, the
session's ring of episodes, the ticks of the day kept for the night, the features in
flight from the senses' hosts, and the C heap's freed memory. On the Spark every one of
these fits at its default. On a PC with 8 or 16 GB of RAM they decide whether the life runs
at all, so they are sized here, in one place, from the memory there is, and the reasons are
said in the log when the life starts (``Sizes.lines``).

**The memory there is** (``read``): the RAM the kernel reports (``/proc/meminfo``), lower when
the life's container has a limit of its own (cgroup v2 ``memory.max``, v1
``memory.limit_in_bytes``); inside Docker Desktop's virtual machine the kernel's total *is*
Docker Desktop's memory limit, so that is what a life there reads. ``HBP_LIFE_MEMORY_GB``,
the owner's word (or ``./hbp``'s), says how much the life may hold and wins over all of
them. The card's own memory, where there is one, is read from the driver.

**The life's share** (``share``): that memory less what the system and Docker keep (a tenth,
at least 2 GB: the night's budget's own headroom, ``brain/growth/budget.py``) and less its
neighbours on the machine (``HBP_NEIGHBOURS_GB``, as the night's budget reads it, where the
brain lives in RAM).

**What scales** (``plan``), each only ever lowered from what was asked:

* the infancy's beings and the night's rows: what is left of the share at the phase's peak
  (the training state, a local teacher, the stores and the day's ticks) divided by one
  row's activations (``brain.hardware.activation_bytes``, an upper bound measured on the
  GPU path; on the CPU it measured lower) and, for a being, its copy of the house; at least
  one each, so a brain that does not fit is said plainly and left to the night's own plan;
* the night's text rows, the same way, by a text row's activations;
* the session's episodic ring: at most ``RING_SHARE`` of the share. Nothing it remembered is
  lost: past its capacity the ring lets its oldest go to the archive beside its file
  (``brain/memory/episodic.py``), which recall still reaches;
* the ticks of the day kept for the night (``Recorder``'s limit, ``DAY_TICKS_KEPT`` at most):
  at most ``DAY_SHARE`` of the share. What it saw is archived either way (its frames go to
  disk as each stretch closes); only the night's sample of its day is smaller;
* the features in flight from the senses' hosts (``LifespanTrainer.feature_depth``): one batch
  ahead instead of four when the night's room holds no more.

**The C heap** (``release``, ``allocator``). PyTorch on the CPU takes its tensors from glibc's
``malloc``, which keeps what is freed for the next allocation rather than giving it back to
the system. Measured on a tiny brain's life (``docs/hardware.md``, "Small PCs"): after its
infancy its trainer was gone, and 1.3 GB of freed heap was still held; after its night, 1.9
GB. ``release`` gives it back (``malloc_trim``) where a life lets go of much at once: after
its infancy and after each night, as it lets go of the night's trainer. ``allocator`` limits
the heap's arenas to two (glibc makes up to eight a core, one for each thread that
allocates, each keeping its own freed memory), set before the threads start.

Nothing here changes what a brain computes: the config, its checkpoint and its sidecar are as
they were; the sizes apply where the life runs (``run_life.py``, ``live_in_world.py``), and a
life made without them (a test's ``Living``) keeps every default.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

GB = 1e9
GIB = 2.0 ** 30

#: The owner's word for the memory the life may hold, in GB (and ``./hbp``'s, where it knows the
#: life's share of the machine): wins over what the machine reports.
LIFE_MEMORY_ENV = "HBP_LIFE_MEMORY_GB"
#: What the other processes and containers beside the life take, in GB (the night's budget reads
#: it too: ``brain/growth/budget.py``). Counted against RAM where the brain lives in RAM.
NEIGHBOURS_ENV = "HBP_NEIGHBOURS_GB"
#: The life's process before its brain: Python and PyTorch (0.52 GB measured after ``import
#: torch``, a CUDA build; a CPU build is smaller), the code it imports, and what its first step
#: keeps (kernels, thread pools, caches: 0.45 GB measured on a 22M brain's first step).
PROCESS_GB = 1.0
#: The heap's slack over a step's transient tensors (freed and taken again within the step).
SLACK = 0.25
#: One copy of the reference house its infancy lives in, with its eyes (17 MB measured for four
#: copies with their household, rendered at 112 px): counted at 30 MB.
HOUSE_COPY_GB = 0.03
#: The most of the life's share the session's episodic ring takes.
RING_SHARE = 0.05
#: The most of the life's share the day's ticks kept for the night take.
DAY_SHARE = 0.10
#: One tick of the day kept for its night (``brain.embodiment.life.TickRecord``: its world
#: tensors, its words, its record; its frame goes to disk): 22 KB of tensors MEASURED on the
#: reference world's tick (the ``cpu`` preset's life), each tensor's and the record's own Python
#: objects beside them; counted at 40 KB.
TICK_BYTES = 40e3
#: The fewest ticks kept for a night: a few stretches for every row it relives.
FEWEST_TICKS = 1_000
#: The fewest episodes the session's ring holds (its first allocation, ``EpisodicStore.FIRST``,
#: four times over).
FEWEST_EPISODES = 4_096
#: The ring's arenas glibc may make (``M_ARENA_MAX``).
ARENAS = 2


# ------------------------------------------------------------------ the machine's memory
@dataclass
class Memory:
    """The memory a life's machine has, as it was read: ``total`` bytes of RAM the life's
    process may use and where that figure came from (``source``), what the kernel calls
    available now (``available``, None where it cannot say), and the card's own memory
    (``card``, 0 without one or where its memory is the RAM, ``card_name``)."""

    total: float
    source: str
    available: Optional[float] = None
    card: float = 0.0
    card_name: str = ""
    given: bool = False          # the owner's word (``HBP_LIFE_MEMORY_GB``): the share itself

    def describe(self) -> str:
        """One line: the RAM, where it was read, what is available, the card."""
        words = f"{self.total / GIB:.1f} GiB of RAM ({self.source})"
        if self.available is not None:
            words += f", {self.available / GIB:.1f} available now"
        if self.card:
            words += f"; {self.card_name or 'a card'} with {self.card / GIB:.1f} GiB of its own"
        return words


def _meminfo(path: Path) -> Dict[str, float]:
    """``/proc/meminfo``'s fields in bytes ({} where it cannot be read)."""
    out: Dict[str, float] = {}
    try:
        for line in Path(path).read_text().splitlines():
            name, _, rest = line.partition(":")
            words = rest.split()
            if words:
                out[name.strip()] = float(words[0]) * (1024 if len(words) > 1 else 1)
    except (OSError, ValueError):
        return {}
    return out


def container_limit(root: Path = Path("/sys/fs/cgroup")) -> Optional[float]:
    """The memory limit of this process's container in bytes, or None where it has none: cgroup
    v2 (``memory.max``) or v1 (``memory/memory.limit_in_bytes``; a v1 cgroup without a limit says
    a number near 2**63)."""
    root = Path(root)
    for path in (root / "memory.max", root / "memory" / "memory.limit_in_bytes"):
        try:
            text = path.read_text().strip()
        except OSError:
            continue
        if not text or text == "max":
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        return value if value < 2.0 ** 60 else None
    return None


def _card() -> tuple:
    """``(bytes, name)`` of the first card's own memory, ``(0, "")`` without one, or where the card
    shares the CPU's memory (a unified pool: the RAM is its memory). Only asked where PyTorch is
    already loaded, so that reading the memory never loads it."""
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        return 0.0, ""
    try:
        if not torch.cuda.is_available():
            return 0.0, ""
        props = torch.cuda.get_device_properties(0)
        if bool(getattr(props, "is_integrated", False)):
            return 0.0, ""
        return float(props.total_memory), str(props.name)
    except Exception:  # noqa: BLE001 — a driver that will not say: no card counted
        return 0.0, ""


def read(environ=None, meminfo: Path = Path("/proc/meminfo"), cgroup: Path = Path("/sys/fs/cgroup"),
         card: Optional[tuple] = None) -> Memory:
    """The memory this life's machine has (the module's docstring): ``HBP_LIFE_MEMORY_GB`` if the
    owner set it, else the kernel's total, lower where the container has a limit; and the card."""
    environ = os.environ if environ is None else environ
    fields = _meminfo(meminfo)
    available = fields.get("MemAvailable")
    total, source = fields.get("MemTotal"), "/proc/meminfo"
    if not total:
        try:
            total = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
            source = "sysconf"
        except (ValueError, OSError, AttributeError):
            total, source = 8.0 * GIB, "unknown: 8 GiB assumed"
    limit = container_limit(cgroup)
    if limit is not None and limit < total:
        total, source = limit, "the container's limit"
        if available is not None:
            available = min(available, limit)
    card_bytes, card_name = _card() if card is None else card
    given = (environ.get(LIFE_MEMORY_ENV) or "").strip()
    if given:
        try:
            value = float(given) * GB
        except ValueError:
            value = 0.0
        if value > 0:
            return Memory(value, f"{LIFE_MEMORY_ENV}={given}", available, card_bytes, card_name, given=True)
    return Memory(float(total), source, available, card_bytes, card_name)


def reserve(total: float) -> float:
    """What the system and Docker keep on a machine of ``total`` bytes: a tenth, at least 2 GB
    (the night's budget's headroom on a CPU, ``brain/growth/budget.py``)."""
    return max(0.10 * float(total), 2.0 * GB)


def neighbours(environ=None) -> float:
    """What the other processes and containers beside the life take, in bytes
    (``HBP_NEIGHBOURS_GB``; 0 when unset)."""
    environ = os.environ if environ is None else environ
    try:
        return max(float(environ.get(NEIGHBOURS_ENV) or 0.0), 0.0) * GB
    except ValueError:
        return 0.0


# ------------------------------------------------------------------ the brain's fixed costs
@dataclass
class Brain:
    """What the brain needs, whatever the sizes here: its weights, its training state at night
    and in its infancy, a local teacher, its day learner, and one row's activations (per window
    of a stretch, ``row``; the part a step holds whatever its rows, ``fixed``), a text row's."""

    weights: float
    state: float
    teacher: float = 0.0
    day: float = 0.0
    row: float = 0.0
    fixed: float = 0.0
    text_row: float = 0.0
    episode: float = 0.0
    capacity: int = 0
    in_ram: bool = True

    @classmethod
    def of(cls, cfg, counts: Optional[dict] = None, in_ram: bool = True) -> "Brain":
        """The brain ``cfg`` builds, counted on the meta device (``brain.hardware.meta_counts``)
        unless ``counts`` are given: ``trainable``, ``mirrored``, ``day``. Plain AdamW's moments
        where the brain lives in RAM (the CPU path has no 8-bit optimizer, ``brain/compute.py``)."""
        from . import hardware
        from .growth.budget import episode_bytes

        with hardware.sized(cfg) as (sized, _):
            counts = counts or hardware.meta_counts(sized)
            seq = max(int(sized.sequence_length), 1)
            whole = hardware.activation_bytes(sized, seq)
            empty = hardware.activation_bytes(sized, 0)
            text = hardware.text_activation_bytes(sized, int(sized.text_tokens))
        P, M = float(counts["trainable"]), float(counts["mirrored"])
        w = 2.0 if getattr(cfg, "param_dtype", "bf16") == "bf16" else 4.0
        eight = getattr(cfg, "use_8bit_optimizer", True) and not in_ram and hardware.eight_bit_available()[0]
        moments = hardware.EIGHT_BIT_MOMENTS if eight else 2.0 * w
        from .day_learning import planned_bytes

        return cls(weights=P * w, state=P * (2.0 * w + moments) + M * w, teacher=teacher_bytes(cfg),
                   day=planned_bytes(cfg, int(counts.get("day", 0))), row=max(whole - empty, 0.0),
                   fixed=max(empty, 0.0), text_row=max(text, 0.0), episode=episode_bytes(cfg),
                   capacity=int(cfg.episodic_capacity), in_ram=in_ram)


def teacher_bytes(cfg) -> float:
    """A teacher held in the life's own process (``cfg.teacher`` neither remote nor empty), in
    bytes, as ``brain/teachers.py`` estimates it; 0 for one on another machine, or none."""
    name = (getattr(cfg, "teacher", "") or "").strip()
    if not name or name.startswith(("remote:", "llama:")):
        return 0.0
    from .teachers import member, resident_gb

    chosen = member(name)
    if chosen is None:
        return 0.0
    gb = resident_gb(chosen, getattr(cfg, "teacher_quantize", "none") or "none")
    cap = float(getattr(cfg, "teacher_max_gb", 0.0) or 0.0)
    return (min(gb, cap) if cap else gb) * GB


# ------------------------------------------------------------------ the sizes
@dataclass
class Sizes:
    """A life's sizes on this machine (``plan``) and why, line by line (``lines``)."""

    memory: Memory
    share: float
    beings: int
    night_rows: int
    text_batch: int
    ring: int
    day_ticks: int
    feature_depth: int = 4
    fits: bool = True
    lines: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        """The sizes and the share, for a record or a test."""
        return {"share_gb": round(self.share / GB, 2), "beings": self.beings, "night_rows": self.night_rows,
                "text_batch": self.text_batch, "ring": self.ring, "day_ticks": self.day_ticks,
                "feature_depth": self.feature_depth, "fits": self.fits}


def _rows(room: float, per: float, fixed: float, wanted: int) -> int:
    """How many rows of ``per`` bytes (beside ``fixed``) fit ``room``, with the heap's slack: at
    least one, at most ``wanted``."""
    if per <= 0:
        return max(int(wanted), 1)
    return max(1, min(int(wanted), int((room / (1.0 + SLACK) - fixed) // per)))


def plan(cfg, brain: Brain, memory: Memory, *, beings: int = 4, night_rows: int = 4, text_batch: int = 4,
         environ=None, senses: bool = False) -> Sizes:
    """The sizes a life of ``cfg`` (``brain``: its fixed costs) holds on ``memory``, each at most
    what was asked (``beings``, ``night_rows``, ``text_batch``, the config's episodic capacity, the
    recorder's ``DAY_TICKS_KEPT``). ``senses``: it borrows its senses (features in flight)."""
    from .hardware import DAY_TICKS_KEPT

    total = memory.total
    if memory.given:
        share, kept = total, 0.0
        why = f"{memory.source}"
    else:
        others = neighbours(environ) if brain.in_ram else 0.0
        kept = reserve(total)
        share = max(total - kept - others, 0.0)
        why = (f"{total / GIB:.1f} GiB less {kept / GIB:.1f} for the system and Docker"
               + (f" and {others / GIB:.1f} for its neighbours ({NEIGHBOURS_ENV})" if others else ""))
    lines = [f"[memory] {memory.describe()}; the life's share {share / GIB:.1f} GiB ({why})"]
    process = PROCESS_GB * GB
    ring = max(min(int(cfg.episodic_capacity), int(RING_SHARE * share // max(brain.episode, 1.0))),
               min(FEWEST_EPISODES, int(cfg.episodic_capacity)))
    store = ring * brain.episode                       # the session's ring, at its fullest
    trainer_store = brain.capacity * brain.episode     # the trainer's store (stops when full)
    ticks = max(min(DAY_TICKS_KEPT, int(DAY_SHARE * share // TICK_BYTES)), min(FEWEST_TICKS, DAY_TICKS_KEPT))
    day = ticks * TICK_BYTES
    # Where a step's activations live: the card, for a brain resident there; else the RAM.
    on_card = bool(memory.card) and not brain.in_ram
    if on_card:
        card_room = memory.card - 1.0 * GIB - neighbours(environ)
        infancy_room = night_room = card_room - brain.state - brain.weights
        where = f"of the card's {memory.card / GIB:.1f} GiB"
    else:
        infancy_room = share - process - brain.state - brain.teacher - brain.day - trainer_store - store
        night_room = (share - process - brain.weights - brain.state - brain.teacher - brain.day
                      - trainer_store - store - day)
        where = f"of {share / GIB:.1f} GiB"
    per_being = brain.row + (0.0 if on_card else HOUSE_COPY_GB * GB)
    chosen_beings = _rows(infancy_room, per_being, brain.fixed, beings)
    chosen_rows = _rows(night_room, brain.row, brain.fixed, night_rows)
    chosen_text = _rows(night_room, brain.text_row, 0.0, text_batch)
    depth = 4 if not senses or night_room > 2 * brain.row * max(chosen_rows, 1) else 1
    fits = min(infancy_room, night_room) > brain.fixed + brain.row
    lines.append(
        f"[memory] its brain: weights {brain.weights / GIB:.2f} GiB, training state {brain.state / GIB:.2f}"
        + (f", a teacher {brain.teacher / GIB:.2f}" if brain.teacher else "")
        + f", one row's activations {brain.row / GIB:.2f} (a stretch of {int(cfg.sequence_length)} moments)"
        + ("" if fits else f"; with one row it does not fit {where}: its nights train what fits, or rest "
                           f"(brain/growth/partial.py)"))
    lines.append(f"[memory] its infancy: {chosen_beings} being{'s' if chosen_beings != 1 else ''} at once"
                 + (f" (of {beings} asked: {max(infancy_room, 0) / GIB:.1f} GiB {where} left beside its "
                    f"training state)" if chosen_beings < beings else ""))
    lines.append(f"[memory] its nights: {chosen_rows} row{'s' if chosen_rows != 1 else ''} of its day a step"
                 + (f" (of {night_rows} asked)" if chosen_rows < night_rows else "")
                 + f", {chosen_text} of text" + (f" (of {text_batch})" if chosen_text < text_batch else "")
                 + (f", {max(night_room, 0) / GIB:.1f} GiB {where} left beside the living brain and the "
                    f"night's trainer" if min(chosen_rows, chosen_text) < min(night_rows, text_batch) else "")
                 + ("; features one batch ahead, not four" if depth < 4 else ""))
    lines.append(f"[memory] its day: {ticks:,} ticks kept for its night"
                 + (f" (of {DAY_TICKS_KEPT:,}: at most {DAY_SHARE:.0%} of its share; every frame is archived "
                    f"all the same)" if ticks < DAY_TICKS_KEPT else "")
                 + f"; its episodic ring {ring:,} episodes"
                 + (f" (of {int(cfg.episodic_capacity):,}: at most {RING_SHARE:.0%} of its share; the oldest "
                    f"go to its archive, still recalled)" if ring < int(cfg.episodic_capacity) else ""))
    return Sizes(memory, share, chosen_beings, chosen_rows, chosen_text, ring, ticks, depth, fits, lines)


def for_life(args, cfg, device=None, log: Callable[[str], None] = print, environ=None) -> Optional[Sizes]:
    """A life's sizes on this machine, decided once as it starts (``run_life.py``, ``live_in_world.py``)
    and kept on ``args`` (``args.memory_sizes``) for the stages after: ``args.beings`` and
    ``args.night_rows`` lowered to what fits, the reasons said. The C heap's arenas are limited
    first (``allocator``). Returns the sizes (None where they could not be counted: the life keeps
    its defaults, and says why)."""
    found = getattr(args, "memory_sizes", None)
    if found is not None:
        return found
    allocator()
    import torch

    device = torch.device(device or getattr(args, "device", "cpu") or "cpu") if not isinstance(
        device, torch.device) else device
    in_ram = device.type != "cuda"
    try:
        memory = read(environ)
        brain = Brain.of(cfg, in_ram=in_ram)
    except Exception as error:  # noqa: BLE001 — sizing is advice: the life lives with its defaults
        log(f"[memory] its sizes could not be counted ({type(error).__name__}: {error}); it keeps the defaults")
        return None
    sizes = plan(cfg, brain, memory, beings=int(getattr(args, "beings", 4) or 4),
                 night_rows=int(getattr(args, "night_rows", 4) or 4), environ=environ,
                 senses=getattr(cfg, "senses", "grown") == "pretrained")
    for line in sizes.lines:
        log(line)
    args.beings, args.night_rows = sizes.beings, sizes.night_rows
    args.memory_sizes = sizes
    return sizes


def sizes_of(args) -> Optional[Sizes]:
    """The sizes ``for_life`` decided for this life, or None (a life made without them keeps every
    default)."""
    return getattr(args, "memory_sizes", None)


# ------------------------------------------------------------------ the C heap
_ALLOCATOR = {"set": False}


def _libc():
    """glibc, or None (another C library, or no ``ctypes``): then nothing here is done."""
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim  # noqa: B018 — glibc has it; musl does not
        return libc
    except (OSError, AttributeError, ImportError):
        return None


def allocator() -> bool:
    """At most ``ARENAS`` arenas in the C heap (glibc's ``M_ARENA_MAX``), once a process, before its
    threads allocate (``MALLOC_ARENA_MAX`` in the environment, the owner's, wins). Returns whether it
    was set."""
    if _ALLOCATOR["set"] or os.environ.get("MALLOC_ARENA_MAX"):
        return False
    libc = _libc()
    if libc is None:
        return False
    M_ARENA_MAX = -8
    _ALLOCATOR["set"] = bool(libc.mallopt(M_ARENA_MAX, ARENAS))
    return _ALLOCATOR["set"]


def rss() -> Optional[float]:
    """This process's resident memory in bytes (``/proc/self/status``), or None."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def release(why: str = "", log: Optional[Callable[[str], None]] = print) -> float:
    """Give back what the life let go of (the module's docstring): Python's cycles collected, the C
    heap's free pages returned to the system (``malloc_trim``), and a card's cached blocks
    (``torch.cuda.empty_cache``). Said in the log with ``why`` when it gave back 64 MB or more.
    Returns the bytes given back (0 where it cannot tell)."""
    before = rss()
    gc.collect()
    libc = _libc()
    if libc is not None:
        libc.malloc_trim(0)
    import sys

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 — a card that will not say: nothing more to give back
            pass
    after = rss()
    given = max((before or 0.0) - (after or 0.0), 0.0) if before is not None and after is not None else 0.0
    if log is not None and given >= 64e6:
        log(f"[memory] {why + ': ' if why else ''}{given / GIB:.2f} GiB given back to the system "
            f"({(after or 0) / GIB:.2f} GiB held)")
    return given
