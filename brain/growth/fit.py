"""Fitting the brain to the machines there are: what ``./hbp fit`` answers.

The owner's question, with the machines they have now or are thinking of: which brain fits,
how its nights train, and where everything runs. Three parts, each a step of the command::

    the machines        this one, every enrolled one as it last reported,   (standard library:
    (inventory)         and --with / --without for "what if"                 ./hbp, on the host)
          |
          v
    where each part     the life and its core; core shards; the teacher,     (standard library)
    runs (place)        the senses, the world, the speech recogniser on
          |             the GPU PCs by their cards' plans (brain/machines.py)
          v
    which brain fits    every preset, and the largest ./hbp grow reaches:    (torch, counted on
    (sizes)             its day, its night, whether it understands           the meta device: in
                        language; and the living brain, if there is one      the life's container)

* **The machines** (``Machine``, ``parse_spec``, ``inventory``). This machine as it probes
  itself, every enrolled machine as it last reported (and how old that report is; one that
  never reported is shown as absent and not counted), and the owner's "what if": ``--with
  SPEC`` adds a machine (``spark``, ``gpu:32gb``, ``1080``, ``cloud:h100-80gb``: ``SPECS``,
  ``CARDS``), ``--without NAME`` takes one away (``all``: every one).
* **Where each part runs** (``place``). The life and its core on the Spark, a second Spark as
  a core shard; without a Spark, on the card with the most memory that trains in bf16 (Ampere
  or newer), the other parts beside it on that card; on a training trip (a rented ``cloud``
  machine), the whole life there. The borrowed models go to the GPU PCs by the plans of their
  cards (``brain/machines.py``): the teacher on the largest card that runs the main image,
  the world on the next, and the cards older than Turing (a GTX 1080) one helper role each,
  inference only — the senses, then the speech recogniser, then the household's models. The
  Spark holds only what is trained: a part no GPU PC takes is said, never put there.
* **Which brain fits** (``sizes``). For every preset (the ``-chat`` twins are the same size),
  and the largest that ``./hbp grow`` reaches from the largest preset that fits: what its day
  needs, what its night needs, how a night trains there — the whole brain, across the core
  shards, ``k`` of its ``L`` workspace layers in turn, or nothing (``partial.plan_night``) —
  and whether it understands language: only a brain whose language begins as a donor
  model's layers does (``language_init donor:``); one grown from nothing does not. The
  night is counted with the budget the night itself measures (``budget.measure_config`` on
  a ``budget.planned_memory``, across the shards with ``budget.core_budget``), so what fit
  says is what the night will do. With a living brain (its checkpoint's config sidecar): its
  own size, whether it lives by day there, how its nights train (where the rotation of
  partial nights stands, ``partial.Rotation``), and its room to grow (``owner.largest``:
  what ``./hbp grow --plan`` shows).

**It never shrinks a living brain.** The owner's decision: keep it whole, train less. A brain
too large for the machines keeps living by day where its weights fit and trains what fits at
night, or rests; nothing here offers a smaller one.

The figures are the plans' (``brain.hardware.life_plan``, ``budget.py``): computed where
they are counts, measured where they were measured, estimated where they are estimates, as
docs/hardware.md says for each. Nothing here has run on the machines it describes.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .. import machines as plans

GB = 1e9
GIB = 2 ** 30
#: What ``./hbp fit --json`` prints is this schema: its keys change only with its name.
SCHEMA = "hbp-fit/1"
#: The kinds of machine: the DGX Spark (one pool shared by its CPU and GPU), a PC with a card
#: of its own, a PC without a GPU, a rented machine (a training trip, ``./hbp trip``).
KINDS = ("spark", "gpu", "cpu", "cloud")
#: Share of a machine's budget a recommended brain leaves unused, for the estimates' error
#: (``owner.SPEND`` spends 85% of the room for the same reason).
MARGIN = 0.10

#: Cards the owner may name (``--with 1080``, ``gpu:5090``, ``cloud:h100-80gb``): what each
#: is, its memory in GiB as its maker sells it (the driver reports a little less; a
#: ``gpu:<GB>gb`` spec gives the exact figure), and its compute capability (NVIDIA's table).
CARDS: Dict[str, Tuple[str, float, Tuple[int, int]]] = {
    "5090": ("GeForce RTX 5090", 32.0, (12, 0)),
    "5080": ("GeForce RTX 5080", 16.0, (12, 0)),
    "4090": ("GeForce RTX 4090", 24.0, (8, 9)),
    "3090": ("GeForce RTX 3090", 24.0, (8, 6)),
    "1080": ("GeForce GTX 1080", 8.0, (6, 1)),
    "1080ti": ("GeForce GTX 1080 Ti", 11.0, (6, 1)),
    "h100-80gb": ("H100", 80.0, (9, 0)),
    "h200": ("H200", 141.0, (9, 0)),
    "a100-80gb": ("A100", 80.0, (8, 0)),
    "a100-40gb": ("A100", 40.0, (8, 0)),
    "l40s": ("L40S", 48.0, (8, 9)),
    "rtx6000-ada": ("RTX 6000 Ada", 48.0, (8, 9)),
    "b200": ("B200", 180.0, (10, 0)),
}
#: Other names for the same cards.
CARD_ALIASES = {"h100": "h100-80gb", "a100": "a100-80gb", "rtx5090": "5090", "rtx5080": "5080",
                "rtx4090": "4090", "rtx3090": "3090", "gtx1080": "1080", "gtx1080ti": "1080ti"}
#: The DGX Spark: its memory as the plans count it (``brain/machines.py``) and its GPU.
SPARK_CARD = ("NVIDIA GB10", (12, 1))
#: ``--with``'s forms, for the owner (``./hbp fit --help`` and docs/hardware.md show them).
SPECS = (("spark", "a DGX Spark: 128 GB shared by its CPU and GPU (GB10, Blackwell 12.1)"),
         ("gpu:32gb[:8.9]", "a PC with one card of that memory (GiB), and its compute capability if known"),
         ("gpu:5090, 5080, 1080 ...", "a PC with a card named in the table (CARDS)"),
         ("cloud:h100-80gb", "a rented machine with that card: a training trip (./hbp trip)"),
         ("cpu:64gb", "a PC without a GPU"),
         ("NAME=SPEC", "the same, named (a machine of that name is described anew)"))

#: The parts ``place`` puts on machines, in words.
ROLE_WORDS = {
    "life": "the life and its core: the brain, its memory, its record and its pages",
    "trip": "the whole life, on a training trip (./hbp trip out)",
    "shard": "a core shard: workspace layers at night, over a direct cable",
    "teacher": "the teacher",
    "senses": "the senses' frozen encoders",
    "world": "the world (Godot: the house, the being's eyes)",
    "asr": "the speech recogniser",
    "people": "the household's models",
    "gateway": "its computer's web gateway",
}
#: What a card older than Turing takes, one role a card, in this order (docs/hardware.md:
#: what the 1080s take off the 32 GB and 16 GB PCs).
HELPER_ORDER = ("senses", "asr", "people")
#: ``./hbp setup gpu --hosts``'s names for the roles a GPU PC's containers run.
HOSTS = {"senses": "features", "teacher": "teacher", "asr": "asr"}


def _gb(value: float) -> float:
    """Bytes as GB, rounded to a tenth (what is printed and what ``--json`` carries)."""
    return round(float(value) / GB, 1)


def _capability(value) -> Optional[Tuple[int, int]]:
    """A compute capability from text or a pair (``brain.machines.parse_capability``)."""
    return plans.parse_capability(value)


# ------------------------------------------------------------------ the machines
@dataclass
class Card:
    """One GPU of a machine: its name, memory in bytes, and compute capability (None when it
    did not say: nothing is refused for want of it)."""

    name: str
    memory: float
    capability: Optional[Tuple[int, int]] = None

    def words(self) -> str:
        """The card in words, its memory as its maker sells it (GiB): ``GeForce GTX 1080 8 GB,
        Pascal (6.1)``."""
        cap = f", {plans.describe_card(self.capability)}" if self.capability else ""
        return f"{self.name} {self.memory / GIB:.0f} GB{cap}"


@dataclass
class Machine:
    """One machine fit plans with.

    ``kind``: one of ``KINDS``. ``memory``: the machine's own memory in bytes (on a Spark the
    pool its CPU and GPU share). ``cards``: its GPUs. ``source``: ``here`` (this machine, as
    it probed itself), ``enrolled`` (as it last reported to the Spark, or as it was enrolled)
    or ``with`` (as the owner describes it). ``reported``: when what it says was reported
    (seconds since the epoch; 0 for now, or for a machine the owner describes). ``online``:
    reporting now (True), not now (False), or not known (None). ``counted``: in the plan; an
    absent machine (it never reported) is listed with ``why`` and not counted. ``roles``: what
    it was enrolled for (``./hbp add --roles``)."""

    name: str
    kind: str
    memory: float
    cards: List[Card] = field(default_factory=list)
    source: str = "with"
    reported: float = 0.0
    online: Optional[bool] = None
    counted: bool = True
    why: str = ""
    roles: List[str] = field(default_factory=list)
    told: str = ""

    @property
    def card(self) -> Optional[Card]:
        """Its largest GPU, or None."""
        return max(self.cards, key=lambda c: c.memory, default=None)

    @property
    def capability(self) -> Optional[Tuple[int, int]]:
        """Its largest GPU's compute capability (None: no GPU, or it did not say)."""
        return self.card.capability if self.card else None

    @property
    def device(self) -> float:
        """Bytes of the memory the core would train in here: the pool on a Spark, the largest
        card's on a PC or a rented machine, the machine's own on one without a GPU."""
        if self.kind == "spark" or self.card is None:
            return float(self.memory)
        return float(self.card.memory)

    def plan(self) -> str:
        """The GPU PC plan its largest card follows (``brain.machines.card_for``: ``32gb``,
        ``16gb``, ``12gb``, ``8gb-pascal``), "" without a card or on a Spark."""
        if self.kind == "spark" or self.card is None:
            return ""
        return plans.card_for(self.card.memory / GB, self.capability)

    def helper_only(self) -> bool:
        """Whether its card runs inference only (older than Turing: the helpers' image)."""
        return self.capability is not None and plans.image_for(self.capability) != "gpu"

    def can(self, role: str) -> str:
        """Why it cannot run ``role`` (``brain.machines.refusal``'s words), "" when it can."""
        if self.kind == "cpu":
            return "it has no GPU" if role in ("life", "core", "teacher", "senses", "asr", "people") else ""
        return plans.refusal(role, self.capability)

    def words(self) -> str:
        """What it is, in a few words: ``DGX Spark, 128 GB unified (NVIDIA GB10, Blackwell
        (12.1))``, ``GeForce RTX 5090 34.4 GB, Blackwell (12.0); 64 GB memory``."""
        if self.kind == "spark":
            card = self.card
            what = f"{card.name}, {plans.describe_card(card.capability)}" if card and card.capability else "GB10"
            return f"DGX Spark, {_gb(self.memory):.0f} GB unified ({what})"
        head = {"cloud": "rented: ", "cpu": "no GPU"}.get(self.kind, "")
        cards = "; ".join(c.words() for c in self.cards)
        ram = f"; {self.memory / GIB:.0f} GB memory" if self.memory and self.kind != "cloud" else ""
        return (head + cards + ram).strip("; ") or "nothing known"

    def as_dict(self) -> Dict[str, object]:
        """The machine, JSON-ready (``from_dict`` reads it back); its capability as text."""
        out = asdict(self)
        out["cards"] = [{"name": c.name, "memory": c.memory,
                         "capability": f"{c.capability[0]}.{c.capability[1]}" if c.capability else ""}
                        for c in self.cards]
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "Machine":
        """A machine from ``as_dict``'s form (unknown keys ignored)."""
        names = set(cls.__dataclass_fields__)
        fields = {k: v for k, v in dict(data).items() if k in names}
        fields["cards"] = [Card(str(c.get("name") or "GPU"), float(c.get("memory") or 0.0),
                                _capability(c.get("capability") or None))
                           for c in fields.get("cards") or []]
        return cls(**fields)


def from_resources(name: str, resources: Dict[str, object], *, source: str = "here",
                   reported: float = 0.0, online: Optional[bool] = None) -> Machine:
    """A machine from what ``./hbp``'s ``machine_resources`` finds (and what ``./hbp`` keeps
    of an enrolled machine's report, in the same form): ``memory_gib``, ``cores`` and
    ``gpus`` (each ``name``, ``memory_gib``, ``unified``, ``capability``). A GPU without
    memory of its own makes it a Spark (``unified``)."""
    gpus = list(resources.get("gpus") or [])
    memory = float(resources.get("memory_gib") or 0.0) * GIB
    unified = any(g.get("unified") for g in gpus)
    cards = [Card(str(g.get("name") or "GPU"), (memory if g.get("unified") else float(g.get("memory_gib") or 0.0) * GIB),
                  _capability(g.get("capability") or None)) for g in gpus]
    kind = "spark" if unified else ("gpu" if cards else "cpu")
    return Machine(name=name, kind=kind, memory=memory, cards=cards, source=source, reported=float(reported),
                   online=online)


def resources_from_capabilities(caps: Dict[str, object]) -> Dict[str, object]:
    """What a device reported to the coordinator (``brain.distributed.capabilities.probe``:
    ``memory.total`` and each GPU's ``memory`` in bytes and ``compute_capability``), in
    ``from_resources``'s form. A GPU as large as the machine's memory, or a GB10, is the
    Spark's unified pool."""
    ram = float(((caps.get("memory") or {}) if isinstance(caps.get("memory"), dict) else {}).get("total") or 0.0)
    gpus = []
    for gpu in caps.get("gpus") or []:
        if gpu.get("kind") not in (None, "cuda"):
            continue
        size = float(gpu.get("memory") or gpu.get("memory_bytes") or 0.0)
        name = str(gpu.get("name") or "GPU")
        unified = "GB10" in name or (ram > 0 and size >= 0.9 * ram)
        gpus.append({"name": name, "memory_gib": size / GIB, "unified": unified,
                     "capability": str(gpu.get("compute_capability") or "")})
    return {"memory_gib": ram / GIB, "cores": int(caps.get("cpu_cores") or 0), "gpus": gpus}


def from_card_plan(name: str, card: str, *, roles: Sequence[str] = ()) -> Machine:
    """An enrolled machine known only by the card it was enrolled with (``./hbp add NAME
    --card 32gb``): the plan's memory, and its capability where the plan is for one
    architecture (``8gb-pascal``: Pascal, 6.1)."""
    plan = plans.GPU_PCS[card]
    return Machine(name=name, kind="gpu", memory=0.0,
                   cards=[Card(f"a {card} card", float(plan["memory_gb"]) * GIB, plans.plan_capability(card))],
                   source="enrolled", roles=list(roles), told=f"as enrolled (--card {card}); it has not reported")


def _known_card(word: str) -> Optional[Tuple[str, float, Tuple[int, int]]]:
    """A card of ``CARDS`` by name or alias (``h100``, ``rtx5090``), or None."""
    key = word.strip().lower().replace(" ", "").replace("_", "-")
    return CARDS.get(CARD_ALIASES.get(key, key))


def _size(word: str) -> Optional[float]:
    """``32gb`` (or ``32``) as GiB; None when it is not a size."""
    found = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:gb|g|gib)?", word.strip().lower())
    return float(found.group(1)) if found else None


def parse_spec(text: str, taken: Sequence[str] = ()) -> Machine:
    """A machine the owner describes (``--with``): ``[NAME=]WHAT``, ``WHAT`` one of
    ``spark``; ``gpu:<GB>gb[:<capability>]``; ``gpu:<card>`` or a card's name alone
    (``CARDS``: ``1080``, ``5090``...); ``cloud:<card>`` or ``cloud:<GB>gb[:<capability>]``
    (a rented machine: a training trip); ``cpu:<GB>gb``. Named after what it is when no name
    is given (``spark-2``, ``gpu-32gb``, ``cloud-h100-80gb``), never taking one in
    ``taken``. ``ValueError``, saying the forms, for anything else."""
    raw = text.strip()
    name, _, what = raw.rpartition("=")
    what = what.strip().lower()
    parts = [p.strip() for p in what.split(":")]
    kind = parts[0]
    if kind not in KINDS:
        if _known_card(kind):
            kind, parts = "gpu", ["gpu", *parts]
        else:
            raise ValueError(f"--with {text!r}: one of " + "; ".join(form for form, _ in SPECS))
    if kind == "spark":
        if len(parts) > 1:
            raise ValueError(f"--with {text!r}: a Spark is `spark` (128 GB, GB10)")
        machine = Machine(name="", kind="spark", memory=plans.SPARK_GB * GB,
                          cards=[Card(SPARK_CARD[0], plans.SPARK_GB * GB, SPARK_CARD[1])])
    else:
        if len(parts) < 2 or not parts[1]:
            raise ValueError(f"--with {text!r}: say its size or card, as {kind}:32gb or {kind}:5090")
        size, known = _size(parts[1]), _known_card(parts[1])
        if kind == "cpu":
            if size is None:
                raise ValueError(f"--with {text!r}: a PC without a GPU is cpu:<GB>gb")
            machine = Machine(name="", kind="cpu", memory=size * GIB)
        elif known is not None:
            label, gib, capability = known
            if len(parts) > 2:
                capability = _capability(parts[2]) or capability
            machine = Machine(name="", kind=kind, memory=0.0, cards=[Card(label, gib * GIB, capability)])
        elif size is not None:
            capability = _capability(parts[2]) if len(parts) > 2 else None
            if len(parts) > 2 and capability is None:
                raise ValueError(f"--with {text!r}: {parts[2]!r} is not a compute capability (8.9, 12.0)")
            machine = Machine(name="", kind=kind, memory=0.0, cards=[Card("a GPU", size * GIB, capability)])
        else:
            raise ValueError(f"--with {text!r}: {parts[1]!r} is neither a size (32gb) nor a card "
                             f"({', '.join(sorted(CARDS))})")
    stem = name.strip() or ("spark" if kind == "spark" else f"{kind}-{parts[1]}")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or kind
    used = {t.lower() for t in taken}
    chosen, count = stem, 1
    while chosen.lower() in used:
        count += 1
        chosen = f"{stem}-{count}"
    machine.name = chosen
    machine.source = "with"
    return machine


def inventory(here: Optional[Machine], enrolled: Sequence[Machine], adds: Sequence[str] = (),
              removes: Sequence[str] = ()) -> List[Machine]:
    """The machines to plan with: ``here`` and ``enrolled``, less ``removes`` (names, ``this``
    or ``here`` for this machine, ``all`` for every one), then ``adds`` (``parse_spec``;
    one named like a machine already listed describes that machine anew). ``ValueError``
    for a name that is not there, saying which are."""
    listed = ([here] if here is not None else []) + list(enrolled)
    gone = [w.strip() for w in removes if w.strip()]
    if any(w.lower() == "all" for w in gone):
        listed = []
    else:
        names = {m.name.lower() for m in listed}
        unknown = [w for w in gone if w.lower() not in names and w.lower() not in ("this", "here")]
        if unknown:
            raise ValueError(f"--without {', '.join(unknown)}: no such machine here (these are: "
                             f"{', '.join(m.name for m in listed) or 'none'}; all removes every one)")
        lowered = {w.lower() for w in gone}
        listed = [m for m in listed if m.name.lower() not in lowered
                  and not (m.source == "here" and lowered & {"this", "here"})]
    for spec in adds:
        machine = parse_spec(spec, taken=[m.name for m in listed if "=" not in spec])
        listed = [m for m in listed if m.name.lower() != machine.name.lower()] + [machine]
    return listed


def age_words(seconds: float) -> str:
    """How old a report is, in words: ``just now``, ``12 min ago``, ``3 h ago``, ``2 days ago``."""
    seconds = max(float(seconds), 0.0)
    if seconds < 90:
        return "just now"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min ago"
    if seconds < 36 * 3600:
        return f"{seconds / 3600:.0f} h ago"
    days = seconds / 86400
    return f"{days:.0f} day{'s' if round(days) != 1 else ''} ago"


def report_words(machine: Machine, now: Optional[float] = None) -> str:
    """Where what a machine says comes from, and how old it is: ``this machine, now``,
    ``reported 3 h ago``, ``not reporting now (last 2 days ago)``, ``as you describe it``,
    or why it is absent."""
    now = time.time() if now is None else now
    if not machine.counted:
        return f"absent: {machine.why}"
    if machine.source == "here":
        return "this machine, now"
    if machine.source == "with":
        return "as you describe it (--with)"
    if machine.told:
        return machine.told
    if not machine.reported:
        return "reported"
    when = age_words(now - machine.reported)
    if machine.online is False:
        return f"not reporting now (last report {when})"
    return f"reported {when}"


# ------------------------------------------------------------------ where each part runs
@dataclass
class Placement:
    """Where each part runs on a machine set (``place``).

    ``core``: the machine the life and its core run on (None: no machine here trains the
    brain, and ``why`` says so); ``trip``: it is a rented machine, the whole life on a training
    trip; ``shards``: the core shards; ``roles``: each machine's parts (``ROLE_WORDS``' keys);
    ``on_core``: the borrowed parts that share the core's own memory (no other machine took
    them); ``unplaced``: the parts nothing here can run, each with why; ``loads``: each GPU
    PC's card, what its parts need of it and what it has usable (GB, by its plan:
    ``brain.machines.card_fits``)."""

    core: Optional[str]
    trip: bool = False
    shards: List[str] = field(default_factory=list)
    roles: Dict[str, List[str]] = field(default_factory=dict)
    on_core: List[str] = field(default_factory=list)
    unplaced: Dict[str, str] = field(default_factory=dict)
    loads: Dict[str, Dict[str, object]] = field(default_factory=dict)
    phones: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    why: str = ""

    def as_dict(self) -> Dict[str, object]:
        """The placement, JSON-ready."""
        return asdict(self)


def _choose_core(counted: Sequence[Machine]) -> Tuple[Optional[Machine], bool, str]:
    """The machine the life and its core run on, whether that is a trip, and why when none:
    the largest rented machine (a trip); else the Spark (this one first); else the card with
    the most memory that trains the brain (bf16: Ampere or newer); else the largest machine
    without a GPU (the ``cpu`` preset only)."""
    clouds = [m for m in counted if m.kind == "cloud" and not m.can("life")]
    if clouds:
        return max(clouds, key=lambda m: m.device), True, ""
    sparks = sorted((m for m in counted if m.kind == "spark"), key=lambda m: (m.source != "here", -m.memory))
    if sparks:
        return sparks[0], False, ""
    able = [m for m in counted if m.kind == "gpu" and not m.can("life")]
    if able:
        return max(able, key=lambda m: (m.device, m.source == "here")), False, ""
    cpus = [m for m in counted if m.kind == "cpu"]
    if cpus:
        return max(cpus, key=lambda m: m.memory), False, ""
    cards = [m for m in counted if m.card is not None]
    if cards:
        return None, False, "no machine here trains the brain: " + "; ".join(f"{m.name}: {m.can('life')}"
                                                                           for m in cards)
    return None, False, "no machine is counted (each one is absent or taken away)"


def place(machine_list: Sequence[Machine]) -> Placement:
    """Where each part runs on these machines (the module docstring says how it is chosen).
    Pure: it reads only the machines."""
    counted = [m for m in machine_list if m.counted]
    core, trip, why = _choose_core(counted)
    out = Placement(core=core.name if core else None, trip=trip, why=why)
    if core is None:
        return out
    if trip:
        out.roles[core.name] = ["trip"]
        out.notes.append(f"a training trip: the whole life goes to {core.name} and trains there "
                         f"(./hbp trip out --host USER@HOST); the machines at home wait, and it comes home "
                         f"whatever size it grew to (docs/trips.md)")
        for m in counted:
            if m is not core:
                out.roles[m.name] = []
        return out
    out.roles[core.name] = ["life"]
    shards = [m for m in counted if m is not core and m.kind == "spark"]
    shards += [m for m in counted if m is not core and m.kind == "gpu" and "core" in m.roles and not m.can("core")]
    out.shards = [m.name for m in shards]
    for m in shards:
        out.roles.setdefault(m.name, []).append("shard")
    pcs = [m for m in counted if m.kind == "gpu" and m is not core]
    main = sorted((m for m in pcs if not m.helper_only()), key=lambda m: -m.device)
    helpers = [m for m in pcs if m.helper_only()]
    placed: Dict[str, str] = {}

    def give(machine: Machine, role: str) -> None:
        placed[role] = machine.name
        out.roles.setdefault(machine.name, []).append(role)

    teachers = [m for m in main if not m.can("teacher") and m.name not in out.shards]
    if teachers:
        give(teachers[0], "teacher")
    worlds = [m for m in main if m.name not in placed.values() and m.name not in out.shards] or \
        [m for m in main if m.name not in out.shards]
    if worlds:
        give(worlds[0], "world")
    for machine, role in zip(helpers, HELPER_ORDER):
        if not machine.can(role):
            give(machine, role)
    if "senses" not in placed and "teacher" in placed:
        give(next(m for m in main if m.name == placed["teacher"]), "senses")
    if "asr" not in placed and ("world" in placed or "teacher" in placed):
        give(next(m for m in main if m.name == placed.get("world", placed.get("teacher"))), "asr")
    others = [m for m in counted if m is not core and m.kind in ("gpu", "cpu") and m.name not in out.shards]
    if others:
        give(next((m for m in others if m.name == placed.get("teacher")), others[0]), "gateway")
    for role in ("teacher", "world", "senses", "asr", "gateway"):
        if role in placed:
            continue
        if core.kind == "spark":
            if role == "gateway":
                give(core, role)
                out.notes.append("its computer's web gateway runs on the Spark itself: it cannot be cut off the "
                                 "internet then (a GPU PC can run it: docs/computer.md)")
            else:
                out.unplaced[role] = ("no GPU PC here runs it, and the Spark holds only what is trained "
                                      "(add a GPU PC: ./hbp add NAME)")
        elif core.kind == "cpu" and role in ("teacher", "senses", "asr"):
            out.unplaced[role] = "no GPU here (a machine without one runs the cpu preset: the plumbing, not a life)"
        elif core.kind == "cpu":
            give(core, role)                    # the reference world, and the gateway: no card to share
        else:
            give(core, role)
            if role != "gateway":
                out.on_core.append(role)
    if "people" not in placed:
        out.phones.append("people")            # on the phones, as before a card older than Turing serves them
    for m in pcs:
        hosts = [HOSTS[r] for r in out.roles.get(m.name, []) if r in HOSTS]
        world = "world" in out.roles.get(m.name, [])
        people = "people" in out.roles.get(m.name, [])
        if not (hosts or world or people) or m.card is None:
            continue
        card = m.plan()
        fits, need, usable = plans.card_fits(card, hosts + (["people"] if people else []), world,
                                             memory_gb=m.card.memory / GB)
        out.loads[m.name] = {"plan": card, "need_gb": round(need, 1), "usable_gb": round(usable, 1), "fits": fits}
        if not fits:
            out.notes.append(f"{m.name}'s card is over by these estimates: {need:.1f} GB of its {usable:.1f} usable "
                             f"({card} plan)")
    spare = [m.name for m in counted if not out.roles.get(m.name)]
    if spare:
        out.notes.append(f"nothing left for {', '.join(spare)}: ./hbp add NAME --roles core makes a PC with an "
                         f"Ampere or newer card a core shard, over a direct cable (docs/region-parallel.md)")
    return out


def placement_lines(machine_list: Sequence[Machine], placement: Placement) -> List[str]:
    """``place``'s answer in lines for the owner: each machine and its parts (with its card's
    load), then what runs nowhere and the notes."""
    if placement.core is None:
        return [f"  {placement.why}"]
    width = max([len(m.name) for m in machine_list] + [6])
    out = []
    for m in machine_list:
        if not m.counted:
            continue
        roles = placement.roles.get(m.name) or []
        own = [ROLE_WORDS[r] for r in roles if r not in placement.on_core]
        shared = [ROLE_WORDS[r] for r in roles if r in placement.on_core]
        said = "; ".join(own) + (f"; and on the same card: {'; '.join(shared)}" if shared else "")
        said = said or ("at home, while it is away" if placement.trip else "nothing")
        load = placement.loads.get(m.name)
        if load:
            said += f"; card {load['need_gb']:.1f} of {load['usable_gb']:.1f} GB ({load['plan']} plan)"
        if m.helper_only() and roles:
            said += ", inference only"
        out.append(f"  {m.name:<{width}}  {said}")
    if placement.phones:
        out.append(f"  {'phones':<{width}}  " + ", ".join(ROLE_WORDS[r] for r in placement.phones))
    for role, why in placement.unplaced.items():
        out.append(f"  not placed: {ROLE_WORDS[role]}: {why}")
    out.extend(f"  note: {n}" for n in placement.notes)
    return out


# ------------------------------------------------------------------ the request
def request(machine_list: Sequence[Machine], placement: Placement, *, modalities: str = "",
            optimizer: str = "8bit") -> Dict[str, object]:
    """What the size counting needs (``sizes``): the core's machine, the shards (each with what
    its card already holds), the parts on the core's own memory, the senses the life has, and
    the optimizer to plan with (``8bit``, as the images install it, or ``plain``)."""
    by_name = {m.name: m for m in machine_list}
    shards = []
    for name in placement.shards:
        machine = by_name[name]
        load = placement.loads.get(name) or {}
        shards.append(dict(machine.as_dict(), busy_gb=float(load.get("need_gb") or 0.0)))
    return {"core": by_name[placement.core].as_dict() if placement.core else None, "trip": placement.trip,
            "shards": shards, "on_core": list(placement.on_core), "modalities": modalities,
            "optimizer": optimizer}


# ------------------------------------------------------------------ which brain fits (torch)
def new_life(name: str, modalities: str = ""):
    """The brain a new life with preset ``name`` makes: the preset, its teacher's vocabulary
    (``brain/teachers.py``), and the life's senses (``modalities``; every sense and a body by
    default: the heaviest the life can be), as ``run_life.py`` builds it."""
    import dataclasses

    from ..config import Config, apply_preset, parse_modalities
    from ..teachers import choose_teacher

    cfg = apply_preset(Config(), name)
    choice = choose_teacher(name, "auto")
    changes = {"modalities": parse_modalities(modalities or "text,hearing,vision,scene")}
    if choice is not None:
        changes["tokenizer"] = choice.tokenizer()
    return dataclasses.replace(cfg, **changes)


def presets(core_kind: str) -> List[str]:
    """The presets a table shows, smallest first: every one but the ``-chat`` twins (the same
    size as their plain donors), and ``cpu`` only where the core has no GPU."""
    from ..config import PRESETS

    names = [n for n in PRESETS if not n.endswith("-chat") and (n != "cpu" or core_kind == "cpu")]
    return names


def donor_of(cfg) -> str:
    """The donor model whose layers its language begins as (``language_init donor:``), or ""
    for a brain whose language is grown from nothing."""
    init = (getattr(cfg, "language_init", "") or "").strip()
    return init[len("donor:"):] if init.startswith("donor:") else ""


def language_words(donor: str) -> str:
    """Whether a brain understands language, in words: a donor's layers do, a language grown
    from nothing (a teacher's targets alone) does not."""
    if donor:
        return f"yes: {donor.split('/')[-1]}'s layers"
    return "no: grown from nothing"


def _neighbours_on_core(preset: Optional[str], cfg, roles: Sequence[str], core: Machine) -> Dict[str, float]:
    """What the borrowed parts placed on the core's own card take there, by part, in bytes:
    the world at medium quality, the senses this brain borrows (none for grown senses), the
    speech recogniser, and the teacher's host where its teacher is served (``remote:``), each
    with its CUDA context (``brain/machines.py``'s figures, in fp16: estimates)."""
    from ..teachers import RECOMMENDED

    out: Dict[str, float] = {}
    if "world" in roles:
        out["the world (Godot, medium quality)"] = plans.WORLD_GB["medium"] * GB
    if "senses" in roles and getattr(cfg, "senses", "grown") == "pretrained":
        names = [cfg.vision_encoder, cfg.hearing_encoder, getattr(cfg, "speaker_encoder", "")]
        out["the senses' frozen encoders"] = (sum(plans.frozen_gb(n) for n in names if n)
                                              + plans.CUDA_CONTEXT_GB) * GB
    if "asr" in roles:
        name = plans.GPU_PCS["12gb"]["asr"]
        out["the speech recogniser"] = (plans.frozen_gb(name, whole=True) + plans.CUDA_CONTEXT_GB) * GB
    choice = RECOMMENDED.get(preset or "")
    if "teacher" in roles and choice is not None and choice.name.startswith("remote:"):
        from ..teachers import model_id

        out["the teacher's host"] = (plans.teacher_gb(model_id(choice.name), choice.quantize)
                                     + plans.CUDA_CONTEXT_GB) * GB
    return {k: v for k, v in out.items() if v}


def _local_teacher_gb(preset: Optional[str], core: Machine) -> float:
    """A card preset's teacher, loaded beside the brain on the core itself (``brain/teachers.py``
    ``RECOMMENDED``: its resident GB); none for a served teacher, on a trip or without a GPU."""
    from ..teachers import RECOMMENDED

    choice = RECOMMENDED.get(preset or "")
    if choice is None or choice.name.startswith("remote:") or core.kind in ("cpu", "cloud"):
        return 0.0
    return float(choice.resident_gb)


def _optimizer(name: str) -> str:
    """The optimizer's name as the budget reads it: the 8-bit path the images install, or
    the plain AdamW fallback."""
    return "AdamW (fp32 state)" if name == "plain" else "AdamW8bit (bitsandbytes)"


def day_need(cfg, memory: Dict[str, object], trainable: int, eight_bit: bool) -> Tuple[float, str]:
    """Bytes the brain needs by day on the core, and what that counts. On the Spark the life's
    plan's day (``hardware.life_plan``: the living brain, its working memory, the session's
    store, a fork for the daily battery and the checkpoint it loads, the gate container, the
    Spark's headroom). On a card: its reserve, the parts beside it, the living brain and a fork
    for the daily battery (two copies of the weights) and the working memory of a moment (the
    stores are in the host's memory). Without a GPU, the same in the machine's memory with the
    session's store."""
    from .. import hardware
    from .budget import episodic_bytes, headroom, neighbours, on_the_spark

    if on_the_spark(memory):
        plan = hardware.life_plan(cfg, eight_bit=eight_bit, machine_gb=float(memory["total"]) / GB)
        return float(plan["phases"]["day"]["total"]) * GB, "the life's plan's day on the Spark"
    weights = 2.0 if cfg.param_dtype == "bf16" else 4.0
    need = (headroom(memory) + sum(neighbours(memory).values()) + 2 * trainable * weights
            + hardware.INFERENCE_GB * GB)
    if not memory.get("gpu"):
        need += episodic_bytes(cfg, 1)
    return need, "the living brain and a fork for the daily battery, a moment's working memory, the parts beside it"


def _count(cfg, preset: Optional[str], core: Machine, shards: Sequence[Dict[str, object]], roles: Sequence[str],
           optimizer: str, life_copy: bool, start: int = 0, where: str = "") -> Dict[str, object]:
    """One brain on these machines: its budget on the core as the night measures it, across
    the shards when there are any, how tonight trains (``plan_night``), its day, and whether
    it understands language. Returns the row, with the budget under ``_budget``."""
    from .budget import StageRoom, core_budget, measure_config, planned_memory
    from .partial import ACROSS, WHOLE, plan_night

    neighbours = _neighbours_on_core(preset, cfg, roles, core)
    memory = planned_memory(core.name, core.device, gpu=core.card is not None,
                            unified=core.kind == "spark", neighbours=neighbours)
    shape: Dict[str, int] = {}
    alone = measure_config(cfg, memory=memory, life_copy=life_copy, optimizer=_optimizer(optimizer),
                           teacher_gb=_local_teacher_gb(preset, core), shape=shape)
    budget = alone
    if shards:
        rooms = []
        for shard in shards:
            machine = Machine.from_dict(shard)
            device = {"total": machine.device, "gpu": machine.card is not None, "unified": machine.kind == "spark"}
            if machine.kind != "spark" and shard.get("busy_gb"):
                device["free"] = machine.device - float(shard["busy_gb"]) * GB
            rooms.append(StageRoom.of(machine.name, device, alone.optimizer, cfg.param_dtype))
        budget = core_budget(alone, rooms, shape["layers"], shape["hidden"] or alone.hidden,
                             shape["dim"] or cfg.model_dim, cfg=cfg, memory=memory)
    plan = plan_night(budget, start=start, where=where or f"{core.name} alone")
    day, day_counts = day_need(cfg, memory, alone.trainable, "8bit" in alone.optimizer.lower())
    night = alone.headroom + sum(alone.neighbours.values()) + sum(alone.resident.values()) + alone.state
    lives = day <= core.device
    fits = lives and plan.mode in (WHOLE, ACROSS)
    if plan.mode == ACROSS:
        roomy = budget.fits(budget.layers, budget.hidden, spend=1.0 - MARGIN)[0]
    else:
        roomy = alone.state <= (1.0 - MARGIN) * alone.for_state
    roomy = fits and roomy and day <= (1.0 - MARGIN / 2) * core.device
    donor = donor_of(cfg)
    row = {"preset": preset or "", "trainable": int(alone.trainable), "trainable_b": round(alone.trainable / 1e9, 2),
           "layers": int(shape.get("layers") or 0), "hidden": int(shape.get("hidden") or alone.hidden),
           "language": bool(donor), "donor": donor, "language_words": language_words(donor),
           "day_gb": _gb(day), "night_gb": _gb(night), "device_gb": _gb(core.device), "lives": lives,
           "fits": fits, "headroom": roomy, "state_gb": _gb(alone.state), "for_state_gb": _gb(alone.for_state),
           "spare_gb": _gb(budget.room if plan.mode == ACROSS else alone.for_state - alone.state),
           "holds_gb": _gb(budget.for_state),
           "night": dict(plan.as_dict(), need=_gb(plan.need), holds=_gb(plan.holds),
                         words=plan.trains_words(), every=_every(plan)),
           "optimizer": alone.optimizer, "neighbours_gb": {k: _gb(v) for k, v in neighbours.items()},
           "day_counts": day_counts, "notes": list(alone.notes)}
    row["_budget"] = budget
    row["_cfg"] = cfg
    return row


def _every(plan) -> int:
    """In how many nights every workspace layer has trained once (1 for a whole night, 0 for
    a night that rests)."""
    from .partial import PARTIAL, REST

    if plan.mode == REST:
        return 0
    if plan.mode == PARTIAL and plan.layers:
        return math.ceil(plan.total / len(plan.layers))
    return 1


def _grown(row: Dict[str, object], memory_filling: bool) -> Optional[Dict[str, object]]:
    """What ``./hbp grow`` reaches from the brain of ``row`` on these machines
    (``owner.largest``, as ``./hbp grow --plan`` plans it): its shape, trainable parameters
    and the steps to it; None when it has no room to grow."""
    from . import owner

    budget, cfg = row["_budget"], row["_cfg"]
    now = owner.shape_of(cfg, budget)
    target = owner.largest(cfg, budget, memory_filling=memory_filling).at_least(now)
    steps = owner.steps_between(now, target)
    if not steps:
        return None
    return {"from": row["preset"], "layers": target.layers, "hidden": target.hidden, "capacity": target.capacity,
            "trainable": int(target.parameters), "trainable_b": round(target.parameters / 1e9, 2),
            "steps": len(steps), "words": target.describe(), "language": row["language"],
            "language_words": row["language_words"], "lines": owner.describe_plan(cfg, budget, target)}


def _public(row: Optional[Dict[str, object]]) -> Optional[Dict[str, object]]:
    """A row without what only the counting needs (its budget and config)."""
    if row is None:
        return None
    return {k: v for k, v in row.items() if not k.startswith("_")}


def living(checkpoint, core: Machine, shards, roles, optimizer: str, life_copy: bool) -> Optional[Dict[str, object]]:
    """The living brain beside ``checkpoint`` on these machines, or None when there is none (no
    config sidecar: a new brain): its size, its day, how its nights train from where the
    rotation of partial nights stands, its room to grow (``owner.largest``, from what its
    stores hold), and the growth the owner already asked for. Nothing in it shrinks the
    brain."""
    from pathlib import Path

    from ..config import read_config_sidecar
    from . import owner
    from .partial import Rotation

    path = Path(checkpoint)
    notes: List[str] = []
    cfg = read_config_sidecar(path, notes)
    if cfg is None:
        return None
    layers = int(cfg.transformer_layers)
    start = Rotation.beside(path).start(layers)
    row = _count(cfg, None, core, shards, roles, optimizer, life_copy, start=start,
                 where=f"{core.name}" + (" and its core shards" if shards else " alone"))
    out = _public(row)
    out["checkpoint"] = str(path)
    out["notes"] = list(out.get("notes") or []) + notes
    filling = True
    episodes = path.with_name(path.name + ".episodes")
    if episodes.exists():
        try:
            import torch

            stored = torch.load(episodes, map_location="cpu", weights_only=False)
            filling = int(stored.get("count", 0)) >= 0.5 * int(stored.get("capacity", 1))
        except Exception:  # noqa: BLE001 — unknown: planned as if its memory were filling, as ./hbp grow does
            filling = True
    grown = _grown(row, filling) if row["night"]["mode"] in ("whole", "across") else None
    out["grow"] = grown
    out["asked"] = owner.status(path)
    return out


def sizes(req: Dict[str, object], checkpoint=None) -> Dict[str, object]:
    """Which brain fits the machines of ``req`` (``request``'s form): a row for each preset
    (``_count``), the largest that fits, the one recommended (the largest that fits with
    ``MARGIN`` to spare, understanding language when one can), what ``./hbp grow`` reaches from
    the largest, the smallest that understands language when none fits, and the living brain
    beside ``checkpoint`` if there is one. JSON-ready."""
    if not req.get("core"):
        return {"rows": [], "largest": None, "recommended": None, "grown": None, "brain": None,
                "language_fits": False, "smallest_language": None}
    core = Machine.from_dict(req["core"])
    shards = list(req.get("shards") or [])
    roles = list(req.get("on_core") or [])
    optimizer = str(req.get("optimizer") or "8bit")
    life_copy = not req.get("trip")
    rows = []
    for name in presets(core.kind):
        rows.append(_count(new_life(name, str(req.get("modalities") or "")), name, core, shards, roles,
                           optimizer, life_copy))
    fitting = [r for r in rows if r["fits"]]
    largest = max(fitting, key=lambda r: r["trainable"], default=None)
    # Recommended: the largest that fits whole and understands language (any that fits, when
    # none does). Fitting keeps the machine's own headroom (on the Spark the system, the other
    # containers, the runtime and the page cache, and the allocator's slack); when its night
    # has less than ``MARGIN`` to spare beyond that, the largest with that room is named too.
    pool = [r for r in fitting if r["language"]] or fitting
    recommended = max(pool, key=lambda r: r["trainable"], default=None)
    roomier = None
    if recommended is not None and not recommended["headroom"]:
        roomier = max((r for r in pool if r["headroom"]), key=lambda r: r["trainable"], default=None)
    grown = _grown(largest, memory_filling=False) if largest is not None else None
    speaking = [r for r in rows if r["language"]]
    smallest = min(speaking, key=lambda r: r["trainable"], default=None)
    language_fits = any(r["language"] for r in fitting)
    brain = living(checkpoint, core, shards, roles, optimizer, life_copy) if checkpoint else None
    return {"rows": [_public(r) for r in rows], "largest": largest["preset"] if largest else None,
            "recommended": recommended["preset"] if recommended else None,
            "recommended_roomy": bool(recommended and recommended["headroom"]),
            "roomier": roomier["preset"] if roomier else None,
            "grown": grown, "brain": brain, "language_fits": language_fits,
            "smallest_language": None if language_fits else _public(smallest), "optimizer": _optimizer(optimizer)}


# ------------------------------------------------------------------ saying it
def _night_words(row: Dict[str, object]) -> str:
    """How a row's night trains, in a few words."""
    night = row["night"]
    if night["mode"] == "partial":
        return f"{len(night['layers'])} of its {night['total']} layers a night, all in {night['every']}"
    if night["mode"] == "rest":
        return "rests: not one layer fits"
    return "whole, across the core shards" if night["mode"] == "across" else "whole"


def _beside(rows: Sequence[Dict[str, object]]) -> str:
    """What shares the core's memory beside the brain, in words: each part with what it takes,
    a range where the presets ask for different ones (a Spark preset's teacher is served beside
    the brain; a card preset's small teacher loads with the brain itself)."""
    seen: Dict[str, List[float]] = {}
    for row in rows:
        for name, gb in (row.get("neighbours_gb") or {}).items():
            seen.setdefault(name, []).append(float(gb))
    parts = []
    for name, values in seen.items():
        low, high = min(values), max(values)
        some = len(values) < len(rows)
        said = f"{high:.1f}" if low == high else f"{low:.1f} to {high:.1f}"
        parts.append(f"{name} {said}" + (" (the presets that borrow it)" if some else ""))
    return ", ".join(parts)


def sizes_lines(result: Dict[str, object], core: str) -> List[str]:
    """The table of brain sizes for the owner: a row for each preset (its trainable
    parameters, whether it understands language, what its day and its night need in GB of
    the core's memory, whether it fits and how its nights train), the largest that fits and
    the one recommended marked, what ./hbp grow reaches, and what shares the core's memory."""
    sized = result.get("sizes") or {}
    rows = sized.get("rows") or []
    if not rows:
        return [f"  {result.get('sizes_why') or 'not counted'}"]
    device = rows[0]["device_gb"]
    trip = bool((result.get("placement") or {}).get("trip"))
    out = [f"  GB of {core}'s {device:.0f}: "
           + ("each round of the stretch, the whole brain training there (no living copy beside it)" if trip else
              f"by day, and by night with the whole brain training on {core} alone")
           + f" ({sized.get('optimizer')})"]
    beside = _beside(rows)
    if beside:
        out.append(f"  beside the brain on {core}'s card: {beside}")
    if (result.get("placement") or {}).get("unplaced"):
        out.append("  (the parts not placed above are not counted)")
    out.append(f"  {'preset':<12} {'size':>6}  {'understands language':<30} {'day':>5} {'night':>6}  "
               f"{'fits':<5} its nights")
    marks: Dict[str, List[str]] = {}
    for key, word in (("largest", "largest that fits"), ("recommended", "recommended")):
        if sized.get(key):
            marks.setdefault(sized[key], []).append(word)
    for row in rows:
        fits = "yes" if row["fits"] else ("day" if row["lives"] else "no")
        mark = f"   <- {', '.join(marks[row['preset']])}" if row["preset"] in marks else ""
        day = "-" if trip else f"{row['day_gb']:.0f}"
        out.append(f"  {row['preset']:<12} {row['trainable_b']:>5.2f}B  {row['language_words']:<30} "
                   f"{day:>5} {row['night_gb']:>6.0f}  {fits:<5} {_night_words(row)}{mark}")
    grown = sized.get("grown")
    if grown:
        out.append(f"  {'grown':<12} {grown['trainable_b']:>5.2f}B  {grown['language_words']:<30} "
                   f"{'':>5} {'':>6}  {'':<5} {grown['from']} grown by ./hbp grow after its birth: "
                   f"{grown['layers']} layers x {grown['hidden']:,} units")
    out.append("  fits: yes (by day and whole at night); day (it lives by day, its nights train part of it or rest);"
               " no")
    return out


def _spare(row: Dict[str, object]) -> str:
    """A row's night to spare, in words."""
    return f"{row['spare_gb']:.1f} GB of its night's {row['holds_gb']:.1f} to spare"


def verdict_lines(result: Dict[str, object]) -> List[str]:
    """What the owner is told: the size recommended (with room to spare, understanding language
    when one can) and how to set it, the largest that fits when that is another, and plainly
    when nothing that understands language fits, with what the smallest that does needs."""
    sized = result.get("sizes") or {}
    rows = {r["preset"]: r for r in sized.get("rows") or []}
    if not rows:
        return []
    out = []
    best, largest = rows.get(sized.get("recommended") or ""), rows.get(sized.get("largest") or "")
    roomier = rows.get(sized.get("roomier") or "")
    if best:
        out.append(f"Recommended: {best['preset']} ({best['trainable_b']:.2f}B trainable; understands language: "
                   f"{best['language_words']}): {_spare(best)}"
                   + ("." if sized.get("recommended_roomy") else
                      ": at the edge of the estimates. If the machine measures more, its nights train part of "
                      "its workspace in turn, and nothing is lost."))
    if roomier:
        out.append(f"With room to spare: {roomier['preset']} ({roomier['trainable_b']:.2f}B; "
                   f"{roomier['language_words']}): {_spare(roomier)} (./hbp fit --apply --preset "
                   f"{roomier['preset']} sets it).")
    if largest and largest is not best:
        out.append(f"The largest that fits is {largest['preset']} ({largest['trainable_b']:.2f}B; "
                   f"{largest['language_words']}): {_spare(largest)}.")
    if not sized.get("language_fits"):
        small = sized.get("smallest_language")
        said = ""
        if small:
            said = (f" The smallest that does, {small['preset']} ({small['trainable_b']:.2f}B: "
                    f"{small['language_words']}), needs {small['day_gb']:.0f} GB by day and {small['night_gb']:.0f} "
                    f"GB by night here, of {small['device_gb']:.0f}"
                    + (f"; its nights would {_night_words(small)}" if small["lives"] else "") + ".")
        out.append("Nothing that understands language fits these machines. A brain whose language is grown from "
                   "nothing learns words from a teacher's targets, but it will not really understand language: "
                   "that takes a donor model's layers." + said)
    if not best:
        out.append("No preset fits these machines whole.")
    return out


def brain_lines(brain: Optional[Dict[str, object]]) -> List[str]:
    """The living brain on these machines: its size, its day, how its nights train and in how
    many nights every layer has trained, its room to grow (and the ./hbp grow that takes it),
    and the promise: it is never cut down."""
    if not brain:
        return []
    night = brain["night"]
    out = [f"The living brain ({brain['checkpoint']}): {brain['trainable_b']:.2f}B trainable, {brain['layers']} "
           f"workspace layers x {brain['hidden']:,} units; understands language: {brain['language_words']}"]
    if brain["lives"]:
        out.append(f"  by day: it lives here ({brain['day_gb']:.0f} of {brain['device_gb']:.0f} GB)")
    else:
        out.append(f"  by day: it needs {brain['day_gb']:.0f} GB and this has {brain['device_gb']:.0f}: it cannot "
                   f"live here; it waits, whole, for a machine that holds it")
    if night["mode"] == "partial":
        out.append(f"  its nights: {night['words']} tonight; every layer trains once in {night['every']} nights, "
                   f"the others frozen (their optimizer moments kept on disk)")
    elif night["mode"] == "rest":
        out.append("  its nights: it rests: nothing trains until the hardware is back")
    else:
        out.append(f"  its nights: {night['words']}")
    out.append(f"    ({night['reason']})")
    grow = brain.get("grow")
    if night["mode"] not in ("whole", "across"):
        out.append("  room to grow: none while its nights cannot train it whole (growth waits)")
    elif grow:
        out.append(f"  room to grow: to {grow['words']}, in {grow['steps']} steps (./hbp grow --plan shows it; "
                   f"./hbp grow asks for it)")
    else:
        out.append("  room to grow: none (it is the largest these machines allow)")
    out.append(f"  the growth you asked for: {brain.get('asked') or 'none'}")
    out.append("  It is never cut down to fit: what it learned stays, and its nights train what fits.")
    return out


def machine_lines(machine_list: Sequence[Machine], now: Optional[float] = None) -> List[str]:
    """Each machine, what it is, and where that comes from and how old it is
    (``report_words``)."""
    width = max([len(m.name) for m in machine_list] + [6])
    out = []
    for m in machine_list:
        what = m.words() if m.counted else "not counted"
        out.append(f"  {m.name:<{width}}  {what}  [{report_words(m, now)}]")
    return out or ["  none"]


def result_lines(result: Dict[str, object], now: Optional[float] = None) -> List[str]:
    """The whole answer of ``./hbp fit`` for the owner (``result``'s form: ``./hbp``'s
    ``fit_result``)."""
    listed = [Machine.from_dict(m) for m in result.get("machines") or []]
    placement = Placement(**result["placement"])
    out = ["Machines:", *machine_lines(listed, now), "", "Where each part runs:",
           *placement_lines(listed, placement)]
    if placement.core is None:
        return out
    out += ["", f"Brain sizes on {placement.core}" + (" (a training trip)" if placement.trip else "") + ":",
            *sizes_lines(result, placement.core)]
    verdict = verdict_lines(result)
    brain = (result.get("sizes") or {}).get("brain")
    if verdict:
        # With a living brain the presets are what a new one would be: it keeps its own size.
        out += ["", *(["For a new brain (the living one keeps its own size, below):"] if brain else []), *verdict]
    if brain:
        out += ["", *brain_lines(brain)]
    return out


def dumps(result: Dict[str, object]) -> str:
    """``result`` as ``./hbp fit --json`` prints it: sorted keys, two-space indents."""
    return json.dumps(result, indent=2, sort_keys=True, default=str)
