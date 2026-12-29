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
  machine), the whole life there. Beside a Spark the borrowed models go to the GPU PCs by the
  plans of their cards (``brain/machines.py``): the teacher on the largest card that runs the
  main image, the world on the next, and the cards older than Turing (a GTX 1080) one helper
  role each, inference only — the senses, then the speech recogniser, then the household's
  models. Where a PC's card trains the brain (the card way, ``_place_cards``) every part goes
  card by card across every machine's cards, never more than a card holds: the world on a card
  that draws, the senses on the fastest, the rest where there is most room, each card's parts
  named (``cards``) and its load counted (``loads``); the advisor in the RAM of the machine with
  the most room (``advisor_anywhere``). The Spark holds only what is trained: a part no GPU PC
  takes is said, never put there. The
  advisor (a large open model the being may consult: docs/advisor.md) runs on the CPU and in
  the RAM of the machine that holds the brain there (``advisor_place``), its threads limited so
  the brain's moments keep their share, its layers on a card only where one has room the brain
  and the world do not need; its RAM is counted in that machine's budget and its speed estimated
  (``brain/growth/speed.py`` ``advisor_speed``).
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
#: The most cards one machine is described with (``cloud:h100-80gb*8``, ``gpu:5090*8``,
#: ``cpu:256gb+5090*8``): what one machine's slots hold, not a limit on the brain.
MAX_CARDS = 16
MAX_CLOUD_CARDS = MAX_CARDS

#: Cards the owner may name (``--with 1080``, ``gpu:5090``, ``cloud:h100-80gb``): what each
#: is, its memory in GiB as its maker sells it (the driver reports a little less; a
#: ``gpu:<GB>gb`` spec gives the exact figure), and its compute capability (NVIDIA's table).
CARDS: Dict[str, Tuple[str, float, Tuple[int, int]]] = {
    "5090": ("GeForce RTX 5090", 32.0, (12, 0)),
    "5080": ("GeForce RTX 5080", 16.0, (12, 0)),
    "4090": ("GeForce RTX 4090", 24.0, (8, 9)),
    "3090": ("GeForce RTX 3090", 24.0, (8, 6)),
    "1080": ("GeForce GTX 1080", 8.0, (6, 1)),
    "1070": ("GeForce GTX 1070", 8.0, (6, 1)),
    "2060": ("GeForce RTX 2060", 6.0, (7, 5)),
    # Small cards of ordinary PCs and laptops (4 to 6 GB): what a small machine has.
    "3050-6gb": ("GeForce RTX 3050 6GB", 6.0, (8, 6)),
    "3050-laptop": ("GeForce RTX 3050 Laptop GPU", 4.0, (8, 6)),
    "1650": ("GeForce GTX 1650", 4.0, (7, 5)),
    "1080ti": ("GeForce GTX 1080 Ti", 11.0, (6, 1)),
    "h100-80gb": ("H100", 80.0, (9, 0)),
    "h200": ("H200", 141.0, (9, 0)),
    "a100-80gb": ("A100", 80.0, (8, 0)),
    "a100-40gb": ("A100", 40.0, (8, 0)),
    "l40s": ("L40S", 48.0, (8, 9)),
    "rtx6000-ada": ("RTX 6000 Ada", 48.0, (8, 9)),
    "b200": ("B200", 180.0, (10, 0)),
    "p40": ("Tesla P40", 24.0, (6, 1)),
    "p100": ("Tesla P100", 16.0, (6, 0)),
}
#: Other names for the same cards.
CARD_ALIASES = {"h100": "h100-80gb", "a100": "a100-80gb", "rtx5090": "5090", "rtx5080": "5080",
                "rtx4090": "4090", "rtx3090": "3090", "gtx1080": "1080", "gtx1080ti": "1080ti",
                "gtx1070": "1070", "rtx2060": "2060", "rtx3050-6gb": "3050-6gb", "rtx3050-laptop": "3050-laptop",
                "gtx1650": "1650"}
#: The DGX Spark: its memory as the plans count it (``brain/machines.py``) and its GPU.
SPARK_CARD = ("NVIDIA GB10", (12, 1))
#: ``--with``'s forms, for the owner (``./hbp fit --help`` and docs/hardware.md show them).
SPECS = (("spark", "a DGX Spark: 128 GB shared by its CPU and GPU (GB10, Blackwell 12.1)"),
         ("gpu:32gb[:8.9]", "a PC with one card of that memory (GiB), and its compute capability if known"),
         ("gpu:5090, 5080, 1080 ...", "a PC with a card named in the table (CARDS)"),
         ("cloud:h100-80gb", "a rented machine with that card: a training trip (./hbp trip)"),
         ("cloud:h100-80gb*2", "one rented machine with two (or more) of that card: the brain spans them all, "
                               "the teacher and the senses beside its last stage"),
         ("gpu:5090*8", "one PC with eight of that card (the brain spans a machine's cards)"),
         ("cpu:64gb", "a PC without a GPU"),
         ("cpu:128gb+1080+1070[:12x2.7avx2]", "a PC with that RAM and those cards (the brain in its RAM: "
                                              "brain/compute.py), and its CPU: cores x GHz and its widest vector"),
         ("cpu:256gb+5090*8", "a PC with that RAM and eight of that card"),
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
    "brain": "the brain's heaviest layers (offload: in fp32, from RAM)",
    "advisor": "the advisor (a large open model the being may consult)",
}
#: Where the brain lives on a machine that holds it in RAM (``Placement.path``), in words.
HOST_WORDS = {"offload": "the life and its core in RAM, trained by the CPU; its heaviest layers computed on {card}",
              "cpu": "the life and its core in RAM, on the CPU alone"}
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
    #: Its CPU (``brain.compute.cpu_info``'s form: model, cores, ghz, flops_per_cycle, bf16), {}
    #: when not known.
    cpu: Dict[str, object] = field(default_factory=dict)
    #: The 95th percentile of its live senses' round trips as the life measured them (ms), None when not
    #: measured (``FeaturePool.latency``, kept in machines.json by ``./hbp status``).
    live_ms: Optional[float] = None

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
        cpu = f"; {_cpu_words(self.cpu)}" if self.cpu and self.kind != "cloud" else ""
        return (head + cards + ram + cpu).strip("; ") or "nothing known"

    def host_path(self) -> str:
        """How it would hold the brain in its RAM (``brain/compute.py``): ``offload`` where it has
        a card an image here runs (Maxwell, 5.0, or newer) with 4 GB or more, else ``cpu``; ""
        for a Spark or a rented machine, or without memory known."""
        if self.kind in ("spark", "cloud") or not self.memory:
            return ""
        return "offload" if _offload_card(self) is not None else "cpu"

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
    cpu = dict(resources.get("cpu") or {})
    if resources.get("cores") and not cpu.get("cores"):
        cpu["cores"] = int(resources["cores"])
    return Machine(name=name, kind=kind, memory=memory, cards=cards, source=source, reported=float(reported),
                   online=online, cpu=cpu if cpu.get("model") or cpu.get("flops_per_cycle") else {})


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
    count = 1
    if kind == "spark":
        if len(parts) > 1:
            raise ValueError(f"--with {text!r}: a Spark is `spark` (128 GB, GB10)")
        machine = Machine(name="", kind="spark", memory=plans.SPARK_GB * GB,
                          cards=[Card(SPARK_CARD[0], plans.SPARK_GB * GB, SPARK_CARD[1])])
    else:
        if len(parts) < 2 or not parts[1]:
            raise ValueError(f"--with {text!r}: say its size or card, as {kind}:32gb or {kind}:5090")
        if kind in ("cloud", "gpu") and "*" in parts[1]:
            # One machine with several of the card (cloud:h100-80gb*2, gpu:5090*8): its cards share the
            # machine's own fast link, which several machines do not.
            parts[1], _, many = parts[1].partition("*")
            if not many.isdigit() or not 1 <= int(many) <= MAX_CARDS:
                raise ValueError(f"--with {text!r}: a machine's cards are counted as {kind}:h100-80gb*2 "
                                 f"(1 to {MAX_CARDS})")
            count = int(many)
        size, known = _size(parts[1]), _known_card(parts[1])
        if kind == "cpu":
            ram, *named = parts[1].split("+")
            size = _size(ram)
            if size is None:
                raise ValueError(f"--with {text!r}: a PC is cpu:<GB>gb, its cards after + (cpu:128gb+1080+1070)")
            cards = []
            for word in named:
                word, _, many = word.partition("*")
                if many and (not many.isdigit() or not 1 <= int(many) <= MAX_CARDS):
                    raise ValueError(f"--with {text!r}: several of a card are 5090*8 (1 to {MAX_CARDS})")
                card = _known_card(word)
                if card is None:
                    raise ValueError(f"--with {text!r}: {word!r} is not a card here ({', '.join(sorted(CARDS))})")
                cards += [Card(card[0], card[1] * GIB, card[2]) for _ in range(int(many or 1))]
            machine = Machine(name="", kind="gpu" if cards else "cpu", memory=size * GIB, cards=cards,
                              cpu=_cpu_spec(parts[2]) if len(parts) > 2 else {})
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
        machine.cards = [Card(c.name, c.memory, c.capability) for c in machine.cards for _ in range(count)]
    stem = name.strip() or ("spark" if kind == "spark" else f"{kind}-{parts[1].split('+')[0]}"
                            + (f"-x{count}" if count > 1 else ""))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or kind
    used = {t.lower() for t in taken}
    chosen, count = stem, 1
    while chosen.lower() in used:
        count += 1
        chosen = f"{stem}-{count}"
    machine.name = chosen
    machine.source = "with"
    return machine


def _cpu_spec(word: str) -> Dict[str, object]:
    """A CPU as the owner describes it: ``12x2.7`` (cores x GHz), with its widest vector after
    (``12x2.7avx2``, ``avx``, ``avx512``; AVX2 when not said), as ``brain.compute.cpu_info``'s
    form. ValueError for anything else."""
    found = re.fullmatch(r"(\d+)x(\d+(?:\.\d+)?)(avx512|avx2|avx)?", word.strip().lower())
    if not found:
        raise ValueError(f"{word!r}: a CPU is cores x GHz, as 12x2.7 or 12x2.7avx (its widest vector)")
    vector = found.group(3) or "avx2"
    return {"model": f"a CPU at {found.group(2)} GHz",
            "cores": int(found.group(1)), "threads": int(found.group(1)), "ghz": float(found.group(2)),
            "flops_per_cycle": {"avx512": 64, "avx2": 32, "avx": 16}[vector], "bf16": False,
            "flags": {"avx512": ["avx", "avx2", "avx512f", "fma"], "avx2": ["avx", "avx2", "fma"],
                      "avx": ["avx"]}[vector]}


def _cpu_words(cpu: Dict[str, object]) -> str:
    """A machine's CPU in a few words (``brain.compute.cpu_words``)."""
    from .. import compute

    return compute.cpu_words(cpu)


def _offload_card(machine: Machine) -> Optional[Card]:
    """The card of ``machine`` that would compute the brain's heaviest layers on the offload
    path: one an image here runs (``brain.machines.image_for``), with 4 GB or more, the most
    fp32 throughput first (its published figure, ``speed.published_tflops``), then memory;
    None without one."""
    from . import speed

    able = [c for c in machine.cards if c.memory >= 4 * GIB
            and (c.capability is None or plans.image_for(c.capability))]
    return max(able, key=lambda c: (speed.published_tflops(c.name, c.capability), c.memory), default=None)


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
    #: How the core holds the brain (``brain/compute.py``): ``spark``, ``card``, ``offload``,
    #: ``cpu`` or ``trip``; and on the offload path the card that computes its heaviest layers.
    path: str = ""
    brain_card: str = ""
    #: The cards of the core's machine the brain takes too while every being sleeps (its nights,
    #: its infancy): those that hold only the world, which then draws nothing (``--rest-render``).
    brain_night: List[str] = field(default_factory=list)
    #: Each machine's cards by index (as nvidia-smi numbers them) and the parts on each; and the
    #: parts each machine runs on its CPU, no card taking them (a machine that holds the brain
    #: in RAM: brain/compute.py).
    cards: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    cpu_roles: Dict[str, List[str]] = field(default_factory=dict)
    #: The advisor (``advisor_place``): its ``machine``, ``card`` (an index, or ``cpu``), the
    #: ``model`` and quantization, the ``threads`` it computes with, the RAM (``ram_gb``) and card
    #: memory (``card_gb``) it holds, and its estimated ``speed``; {} where it is not placed.
    advisor: Dict[str, object] = field(default_factory=dict)
    #: Its teacher by night (``night_teacher_place``, ``brain/night_teacher.py`` ``choose``): ``kind``
    #: (``host``, ``llama`` or "" for none), ``machine``, ``card`` (an index or ``cpu``), ``threads``,
    #: and ``why``.
    night_teacher: Dict[str, object] = field(default_factory=dict)
    #: The other way the core's machine could hold the brain, placed too (a PC whose card trains the
    #: brain and whose RAM could hold it: ``offload``, ``_place_host``), by path; ``sizes`` counts
    #: both and says which it recommends (``chosen``), and ``from_fit`` follows it.
    alternatives: Dict[str, Dict[str, object]] = field(default_factory=dict)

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
    # The brain in a machine's RAM (brain/compute.py): offload where a card computes its
    # heaviest layers, the CPU alone otherwise; the most memory first, a card before none.
    hosts = [m for m in counted if m.kind in ("gpu", "cpu") and m.memory and m.memory >= HOST_MIN_GB * GB]
    if hosts:
        return max(hosts, key=lambda m: (m.memory, m.host_path() == "offload", m.source == "here")), False, ""
    # A smaller machine (16 GB, 8 GB, with or without a card that cannot train): the brain in its RAM too, where
    # the small presets may fit (``sizes`` says which does, or that none does), never "nothing trains it".
    small = [m for m in counted if m.kind in ("gpu", "cpu") and m.memory]
    if small:
        return max(small, key=lambda m: (m.memory, m.host_path() == "offload", m.source == "here")), False, ""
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
    if not trip and core.kind != "spark" and (core.kind == "cpu" or core.can("life")):
        return _place_host(core, counted, out)
    out.path = "trip" if trip else ("spark" if core.kind == "spark" else "card")
    if trip:
        return _place_trip(core, counted, out)
    if core.kind == "gpu" and core.memory and (core.memory < HOST_MIN_GB * GB or _offload_card(core) is not None):
        # Its card trains the brain, and its RAM could hold it too, its heaviest layers computed on
        # that card: both are placed, and ``sizes`` counts both and says which it recommends. On a small
        # machine (less than HOST_MIN_GB) too, its layers on the CPU alone where the card is too small for
        # them: a 4 GB card may hold no brain where its RAM holds a small one.
        other = _place_host(core, counted, Placement(core=core.name), beside_ram=True)
        out.alternatives[other.path] = other.as_dict()
    out.roles[core.name] = ["life"]
    shards = [m for m in counted if m is not core and m.kind == "spark"]
    shards += [m for m in counted if m is not core and m.kind == "gpu" and "core" in m.roles and not m.can("core")]
    out.shards = [m.name for m in shards]
    for m in shards:
        out.roles.setdefault(m.name, []).append("shard")
    if core.kind == "gpu":
        # A PC's card trains the brain: every other part placed card by card across every machine
        # (``_place_cards``), as the offload way does, never by the GPU PCs' whole-machine plans.
        return _place_cards(core, counted, out)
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
    senses_by_latency(main + helpers, placed, out)
    others = [m for m in counted if m is not core and m.kind in ("gpu", "cpu") and m.name not in out.shards]
    if others:
        give(next((m for m in others if m.name == placed.get("teacher")), others[0]), "gateway")
    # The core's other cards (a 1080 and a 1070 beside a 5080): its parts go there before they share the
    # brain's card, which is then the brain's alone.
    beside: Dict[int, float] = {}
    for role in ("teacher", "world", "senses", "asr", "gateway"):
        if role in placed:
            continue
        if role != "gateway" and core.kind == "gpu" and _beside_brain(core, role, beside, out):
            give(core, role)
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
        if core.kind == "gpu" and _beside_brain(core, "people", beside, out):
            give(core, "people")               # a card of the core's own, not the brain's
        else:
            out.phones.append("people")        # on the phones, as before a card older than Turing serves them
    for index, need in beside.items():
        card = core.cards[index]
        usable = card.memory / GB * (1.0 - plans.CARD_HEADROOM)
        out.loads[f"{core.name}:{index}"] = {"plan": plans.card_for(card.memory / GB, card.capability),
                                             "need_gb": round(need, 1), "usable_gb": round(usable, 1),
                                             "fits": need <= usable}
    advisor_place(core, out)
    night_teacher_place(core, out, machines=counted)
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


#: Cards with no display out (data-centre cards): they compute, never draw the world.
COMPUTE_ONLY = ("Tesla", "H100", "H200", "A100", "B200", "L40S")
#: The parts the card way places card by card, in this order: the world (it draws the being's eyes),
#: the teacher, the senses, the speech recogniser, the household's models.
CARD_ORDER = ("world", "teacher", "senses", "asr", "people")


def draws(card: Card) -> bool:
    """Whether a card can draw the world (``COMPUTE_ONLY`` cards cannot: they have no display out)."""
    return not any(word.lower() in card.name.lower() for word in COMPUTE_ONLY)


def _sense_rate(card: Card) -> float:
    """How fast a card runs the senses' encoders, for ranking: its published fp32 rate, twice that
    where it runs them in fp16 (Turing and newer, ``brain.machines.inference_precision``)."""
    from . import speed

    rate = speed.published_tflops(card.name, card.capability) or card.memory / GB
    fast = card.capability is not None and plans.inference_precision(card.capability) == "fp16"
    return rate * (2.0 if fast else 1.0)


def _place_cards(core: Machine, counted: Sequence[Machine], out: Placement) -> Placement:
    """The card way (a PC's card trains the brain): its strongest card is the brain's; every other
    part goes card by card across every machine's cards (``CARD_ORDER``), each where it fits beside
    what that card holds already, never more than a card holds: the world on a card that draws (never
    a compute-only one), the core's own first (its eyes feed the brain); the senses on the fastest card,
    the core's first and never a machine measured too slow for a live moment; the teacher, the
    recogniser and the household's models on the card with the most room. A part no other card holds
    shares the brain's card (``on_core``, counted in its budget), as on a PC of one card; the teacher
    then only where that PC is the only machine (else it is unplaced: the brain learns without
    distillation at home); the household's models go to the phones. The advisor goes to
    the RAM of the machine with the most room for it (``advisor_anywhere``). Every card's parts are in
    ``cards`` and its load in ``loads``."""
    brain_index = core.cards.index(core.card)
    out.cards.setdefault(core.name, {})[str(brain_index)] = ["brain"]
    taken: Dict[Tuple[str, int], float] = {(core.name, brain_index): float("inf")}
    shards = set(out.shards)
    slots = [(m, i, c) for m, i, c in _slots(counted, core)
             if (m.name, i) != (core.name, brain_index) and m.name not in shards]

    def slow(machine: Machine) -> bool:
        return machine.live_ms is not None and machine.live_ms > LIVE_DEADLINE_MS

    def rank(role: str, machine: Machine, card: Card, room: float):
        mine = machine is core
        if role == "world":
            return (mine, room)
        if role == "senses":
            return (mine, not slow(machine), _sense_rate(card), room)
        return (room,)

    placed: Dict[str, str] = {}
    for role in CARD_ORDER:
        best = None
        for machine, index, card in slots:
            used = taken.get((machine.name, index), 0.0)
            need, why = _card_need(role, card)
            usable = card.memory / GB * (1.0 - plans.CARD_HEADROOM)
            if why or used + need > usable or (role == "world" and not draws(card)):
                continue
            key = rank(role, machine, card, usable - used - need)
            if best is None or key > best[0]:
                best = (key, machine, index, need)
        if best is not None:
            _, machine, index, need = best
            taken[(machine.name, index)] = taken.get((machine.name, index), 0.0) + need
            out.cards.setdefault(machine.name, {}).setdefault(str(index), []).append(role)
            out.roles.setdefault(machine.name, []).append(role)
            placed[role] = machine.name
            continue
        if role == "people" and core.memory:
            # On the brain's machine's CPU (llama.cpp's CPU server, as the owner's PC ran them): its RAM is
            # counted with each brain (``sizes``), which leaves them out where it does not hold them.
            out.cpu_roles.setdefault(core.name, []).append(role)
            out.roles[core.name].append(role)
            placed[role] = core.name
        elif role == "people":
            out.phones.append("people")
        elif role == "teacher" and len(counted) > 1:
            out.unplaced[role] = ("no card here holds it (~10 GB or more, Turing or newer) beside what the cards "
                                  "hold: the brain learns without distillation at home, and with it on a training "
                                  "trip (./hbp trip)")
        else:
            out.roles[core.name].append(role)
            out.on_core.append(role)
            placed[role] = core.name
    others = [m for m in counted if m is not core and m.kind in ("gpu", "cpu") and m.name not in shards]
    if others:
        gateway = next((m for m in others if m.name == placed.get("teacher")), None) or \
            max(others, key=lambda m: (m.kind == "cpu" or bool(out.roles.get(m.name)), m.memory))
        out.roles.setdefault(gateway.name, []).append("gateway")
    else:
        out.roles[core.name].append("gateway")
    advisor_anywhere(core, counted, out)
    night_teacher_place(core, out, machines=counted)
    for machine in counted:
        if machine is not core and not out.roles.get(machine.name):
            out.roles[machine.name] = []
    for machine_name, by_card in out.cards.items():
        machine = next(m for m in counted if m.name == machine_name)
        for index, roles in by_card.items():
            if "brain" in roles:
                continue
            card = machine.cards[int(index)]
            need = taken.get((machine_name, int(index)), 0.0)
            usable = card.memory / GB * (1.0 - plans.CARD_HEADROOM)
            out.loads[f"{machine_name}:{index}"] = {"plan": plans.card_for(card.memory / GB, card.capability),
                                                    "need_gb": round(need, 1), "usable_gb": round(usable, 1),
                                                    "fits": need <= usable}
    if out.on_core:
        out.notes.append(f"beside the brain on {core.name}'s card, no other card holding them: "
                         + ", ".join(ROLE_WORDS[r] for r in out.on_core))
    spare = [m.name for m in counted if not out.roles.get(m.name)]
    if spare:
        out.notes.append(f"nothing left for {', '.join(spare)}: ./hbp add NAME --roles core makes a PC with an "
                         f"Ampere or newer card a core shard, over a direct cable (docs/region-parallel.md)")
    return out


def advisor_anywhere(core: Machine, counted: Sequence[Machine], out: Placement) -> None:
    """The advisor (``advisor_place``) on the card way: in the RAM of the machine with the most room
    for it — the core's (beside the life's own, ``ADVISOR_SPARE_GB``) or another PC's (beside its
    containers and the parts it runs, ``HOST_RAM_GB``) — its threads and speed that machine's CPU's;
    unplaced, with why, where no machine's RAM holds it."""
    from . import speed

    ram = plans.advisor_gb()
    best = None
    for machine in counted:
        if machine.kind not in ("gpu", "cpu") or not machine.memory or machine.name in out.shards:
            continue
        if machine is core:
            room = machine.memory / GB - ADVISOR_SPARE_GB
        else:
            room = machine.memory / GB - HOST_RAM_GB["containers"] - sum(
                HOST_RAM_GB.get(r, 0.0) for r in out.roles.get(machine.name, []))
        if room >= ram and (best is None or room > best[0]):
            best = (room, machine)
    if best is None:
        out.unplaced["advisor"] = (f"it needs {ram:.0f} GB of RAM beside what each machine here runs (the most any "
                                   f"has is less)")
        return
    machine = best[1]
    threads = plans.advisor_threads(int((machine.cpu or {}).get("cores") or 0) or 4)
    cpu = machine.cpu or {"cores": 4, "ghz": 2.5, "flops_per_cycle": 32}
    out.advisor = {"machine": machine.name, "card": "cpu", "model": plans.ADVISOR, "quant": plans.ADVISOR_QUANT,
                   "threads": threads, "ram_gb": round(ram, 1), "card_gb": 0.0,
                   "speed": speed.advisor_speed(cpu, threads, plans.advisor_counts()["active"])}
    out.cpu_roles.setdefault(machine.name, []).append("advisor")
    out.roles.setdefault(machine.name, []).append("advisor")


def _place_trip(core: Machine, counted: Sequence[Machine], out: Placement) -> Placement:
    """A training trip to the rented machine ``core``: the whole life there, the machines at home
    waiting. Its cards (``brain/trip.py`` ``trip_cards``): the first the brain's; with a second, the
    teacher and the senses' encoders go there, and the brain has the first whole; with a third, the
    senses have their own. Several rented machines: the largest takes the trip, the others nothing,
    said plainly (a trip goes to one machine: no fast link joins two)."""
    from .. import trip as trips

    out.roles[core.name] = ["trip"]
    out.notes.append(f"a training trip: the whole life goes to {core.name} and trains there "
                     f"(./hbp trip out --host USER@HOST); the machines at home wait, and it comes home "
                     f"whatever size it grew to (docs/trips.md)")
    cards = trips.trip_cards(len(core.cards))
    out.cards[core.name] = {str(index): parts for index, parts in cards.items()}
    if len(core.cards) == 1:
        out.notes.append(f"one card: the brain shares it with its teacher there (at most "
                         f"{trips.TEACHER_SHARE:.0%} of it) and the senses' encoders; a machine with two "
                         f"(--with cloud:{_cloud_word(core)}*2) gives the brain room on both")
    else:
        last = len(core.cards) - 1
        out.notes.append(f"{len(core.cards)} cards in one machine: every card gives the brain itself room, a stage "
                         f"of its workspace on each (brain/growth/cards.py), cut by each card's speed within what its "
                         f"memory holds; its teacher (at most {trips.TEACHER_SHARE:.0%} of card {last}) and its "
                         f"senses' encoders share card {last} with the brain's last stage. More cards buy room for "
                         f"the brain itself; a moment is not faster across them, a night's windows can be (pipelined)")
    others = [m for m in counted if m is not core and m.kind == "cloud"]
    if others:
        out.notes.append(f"several rented machines do not train one brain together: a trip goes to one "
                         f"({core.name}, the largest), and {', '.join(m.name for m in others)} wait"
                         f"{'s' if len(others) == 1 else ''}; no fast link joins two rented machines, while one "
                         f"machine's cards share its own. Rent one machine with several GPUs instead")
    for m in counted:
        if m is not core:
            out.roles[m.name] = []
    return out


def _cloud_word(machine: Machine) -> str:
    """The ``--with cloud:`` word for a rented machine's card (``h100-80gb``), or its size in GB."""
    card = machine.card
    for word, (label, gib, _) in CARDS.items():
        if card is not None and label == card.name and abs(gib * GIB - card.memory) < GIB:
            return word
    return f"{(card.memory if card else 0) / GIB:.0f}gb"


def _beside_brain(core: Machine, role: str, taken: Dict[int, float], out) -> bool:
    """Put ``role`` on one of ``core``'s cards other than the brain's (its strongest: ``Machine.card``),
    the one with the most room left that runs it (``_card_need``), recorded in ``out.cards`` and
    ``taken``; False when none holds it (it then shares the brain's card, as on a one-card PC)."""
    best = None
    for index, card in enumerate(core.cards):
        if card is core.card:
            continue
        need, why = _card_need(role, card)
        usable = card.memory / GB * (1.0 - plans.CARD_HEADROOM)
        used = taken.get(index, 0.0)
        if why or used + need > usable:
            continue
        if best is None or usable - used > best[0]:
            best = (usable - used, index, need)
    if best is None:
        return False
    _, index, need = best
    taken[index] = taken.get(index, 0.0) + need
    out.cards.setdefault(core.name, {}).setdefault(str(index), []).append(role)
    return True


#: The least memory a machine holds the brain in RAM with (``_choose_core``): below it, the
#: ``cpu`` preset's plumbing only.
HOST_MIN_GB = 24.0
#: On the offload path, a card this large or larger (GiB as sold: a 5080's 16, a 5090's 32) lends
#: the other parts what it has beyond ``OFFLOAD_KEEP_GB`` for the brain's layers (``_place_host``);
#: a smaller one (a 1080's 8) is the brain's alone.
OFFLOAD_SHARE_GIB = 15.5
OFFLOAD_KEEP_GB = 8.0
#: The parts that may share the brain's card on the offload path: those a moment waits for (the
#: world's eyes, the senses), which elsewhere would be slow (in software, on the CPU). The teacher,
#: the recogniser, the household's models and the advisor would only take its layers' room.
BESIDE_BRAIN = ("world", "senses")
#: A live moment's deadline for a sense on another machine (ms): ``brain/regions/sources.py``'s
#: ``LIVE_DEADLINE`` (not imported: this module loads without torch).
LIVE_DEADLINE_MS = 100.0


def senses_by_latency(machines: Sequence[Machine], placed: Dict[str, str], out) -> None:
    """The senses moved off a machine measured too slow for a live moment (its live round trips' 95th
    percentile past ``LIVE_DEADLINE_MS``) to the quickest machine that can run them and was measured
    within half of it, with a note saying why. Nothing moves on what was never measured: a machine's
    cards decide, as before, until the life has measured it."""
    where = placed.get("senses")
    current = next((m for m in machines if m.name == where), None)
    if current is None or current.live_ms is None or current.live_ms <= LIVE_DEADLINE_MS:
        return
    quick = [m for m in machines if m is not current and m.live_ms is not None
             and m.live_ms <= LIVE_DEADLINE_MS / 2 and not m.can("senses") and m.name not in out.shards]
    if not quick:
        out.notes.append(f"the senses' machine {current.name} answers a live moment in {current.live_ms:.0f} ms "
                         f"(95th percentile), past its {LIVE_DEADLINE_MS:.0f} ms deadline, and no other machine "
                         f"measured quicker can run them: put it on a wire, or move them from the console")
        return
    best = min(quick, key=lambda m: m.live_ms)
    out.roles[current.name].remove("senses")
    if not out.roles[current.name]:
        del out.roles[current.name]
    placed["senses"] = best.name
    out.roles.setdefault(best.name, []).append("senses")
    out.notes.append(f"the senses on {best.name} (live round trip {best.live_ms:.0f} ms) rather than {current.name} "
                     f"({current.live_ms:.0f} ms, past a live moment's {LIVE_DEADLINE_MS:.0f} ms deadline)")


#: The parts a machine that holds the brain in RAM places, strongest card first, in this
#: order: the brain's layers (offload), the world, the teacher, the senses, the speech
#: recogniser, the household's models (``_place_host``).
HOST_ORDER = ("world", "teacher", "senses", "asr", "people")


def _slots(counted: Sequence[Machine], core: Machine) -> List[Tuple[Machine, int, Card]]:
    """Every card of every counted machine but a Spark or a rented one, as ``(machine, index,
    card)``: the core's own cards first (one machine: everything beside the life), then the
    others', each machine's cards in their order (nvidia-smi's index)."""
    out = [(core, i, c) for i, c in enumerate(core.cards)]
    for m in counted:
        if m is not core and m.kind == "gpu":
            out += [(m, i, c) for i, c in enumerate(m.cards)]
    return out


def _card_need(role: str, card: Card) -> Tuple[float, str]:
    """GB a part needs of ``card`` by its plan (``brain.machines.card_plan``: the senses, the
    recogniser and the household's models in the precision the card runs them, the world at
    medium quality), and why it cannot run there ("" when it can)."""
    if role == "world":
        return plans.WORLD_GB["medium"], ""
    plan = plans.card_for(card.memory / GB, card.capability)
    if not plan:
        return 0.0, "no image here runs on it"
    role_name = {"senses": "features"}.get(role, role)
    why = plans.refusal(role_name, card.capability)
    if why:
        return 0.0, why
    host = {"senses": "features", "asr": "asr", "people": "people", "teacher": "teacher"}[role]
    parts = plans.card_plan(plan, [host], world=False)
    if role == "teacher":
        parts = [(n, gb, w) for n, gb, w in parts if "teacher" in n]
    return sum(gb for _, gb, _ in parts), ""


def _place_host(core: Machine, counted: Sequence[Machine], out: Placement, beside_ram: bool = False) -> Placement:
    """Where each part runs when ``core`` holds the brain in its RAM (``brain/compute.py``):
    on the offload path its strongest able card computes the brain's heaviest layers; every
    other card, the core's first, takes the other parts in ``HOST_ORDER``, each where it fits
    beside what that card holds already; a part no card takes runs on the core's CPU (the
    world in software, the senses, the recogniser and the household's models in fp32, slowly),
    and the teacher on a trip only. The owner's ranking: a card before the CPU, the brain's
    card before every other part's. ``beside_ram``: the other way of a PC whose card could train
    the brain (``place``'s alternative), where the advisor stays only if the RAM holds it beside
    the brain held there (``ADVISOR_BESIDE_BRAIN_GB``): its 22 GB are the brain's otherwise."""
    brain = _offload_card(core)
    out.path = "offload" if brain is not None else "cpu"
    out.roles[core.name] = ["life"]
    taken: Dict[Tuple[str, int], float] = {}
    keep = 0.0
    if brain is not None:
        index = core.cards.index(brain)
        out.brain_card = f"{core.name}:{index}"
        out.cards.setdefault(core.name, {})[str(index)] = ["brain"]
        out.roles[core.name].append("brain")
        # The brain's card is its own; a large one (a 5090's 32 GB) lends what it has beyond
        # OFFLOAD_KEEP_GB to the other parts, as a one-card PC's card does on the card path (the
        # offload keeps resident what the card has free when the life starts: brain/offload.py).
        keep = OFFLOAD_KEEP_GB if brain.memory / GIB >= OFFLOAD_SHARE_GIB else float("inf")
        taken[(core.name, index)] = keep
    slots = _slots(counted, core)
    for role in HOST_ORDER:
        best = None
        for machine, index, card in slots:
            used = taken.get((machine.name, index), 0.0)
            need, why = _card_need(role, card)
            usable = card.memory / GB * (1.0 - plans.CARD_HEADROOM)
            if why or used + need > usable or (card is brain and role not in BESIDE_BRAIN):
                continue
            # The strongest card that holds it: the core's first, a card not the brain's before the
            # brain's own, then the most usable memory left.
            rank = (machine is core, card is not brain, usable - used)
            if best is None or rank > best[0]:
                best = (rank, machine, index, need)
        if best is not None:
            _, machine, index, need = best
            taken[(machine.name, index)] = taken.get((machine.name, index), 0.0) + need
            out.cards.setdefault(machine.name, {}).setdefault(str(index), []).append(role)
            out.roles.setdefault(machine.name, []).append(role)
            continue
        if role == "teacher":
            modern = any(not plans.refusal("teacher", c.capability) for m, _, c in slots)
            out.unplaced[role] = (("no card here has room for it (~10 GB or more) beside the brain's layers and the "
                                   "parts before it" if modern else
                                   "no card here of Turing or newer holds it (~10 GB)")
                                  + ": the brain learns without distillation at home, and with it on a training "
                                    "trip (./hbp trip)")
            continue
        out.cpu_roles.setdefault(core.name, []).append(role)
        out.roles[core.name].append(role)
        out.on_core.append(role)
    if beside_ram and core.memory / GB < ADVISOR_BESIDE_BRAIN_GB:
        out.unplaced["advisor"] = (f"held in RAM the brain needs what the advisor would take ({plans.advisor_gb():.0f} "
                                   f"GB) of {core.name}'s {core.memory / GIB:.0f} GB; it runs beside a brain held "
                                   f"there from {ADVISOR_BESIDE_BRAIN_GB:.0f} GB, or beside one resident on the card")
    else:
        advisor_place(core, out, taken)
    out.roles[core.name].append("gateway")
    if brain is not None:
        out.brain_night = [out.brain_card] + [f"{core.name}:{i}" for i, parts in
                                              sorted((out.cards.get(core.name) or {}).items())
                                              if parts == ["world"]]
        if len(out.brain_night) > 1:
            out.notes.append("by night and in its infancy (every being asleep, the world drawing nothing) the brain "
                             "takes the world's card too: its layers split across both (brain/offload.py)")
    night_teacher_place(core, out, taken, machines=counted)
    for machine in counted:
        if machine is not core and not out.roles.get(machine.name):
            out.roles[machine.name] = []
    for machine_name, by_card in out.cards.items():
        machine = next(m for m in counted if m.name == machine_name)
        for index, roles in by_card.items():
            card = machine.cards[int(index)]
            if roles == ["brain"] or math.isinf(taken.get((machine_name, int(index)), 0.0)):
                continue
            need = taken.get((machine_name, int(index)), 0.0)
            usable = card.memory / GB * (1.0 - plans.CARD_HEADROOM)
            if "brain" in roles:
                need -= keep                         # what the parts beside the brain's layers take
                usable -= keep
            out.loads[f"{machine_name}:{index}"] = {"plan": machine.plan() if len(machine.cards) == 1 else
                                                    plans.card_for(card.memory / GB, card.capability),
                                                    "need_gb": round(need, 1), "usable_gb": round(usable, 1),
                                                    "fits": need <= usable}
    on_cpu = out.cpu_roles.get(core.name) or []
    if on_cpu:
        out.notes.append(f"on {core.name}'s CPU, no card being free for them: "
                         + ", ".join(ROLE_WORDS[r] for r in on_cpu)
                         + (" (the world then renders in software: slow, its eyes at a few frames a second)"
                            if "world" in on_cpu else ""))
    if "senses" in on_cpu:
        from . import speed

        cost = speed.senses_cost({"vision": "cpu", "hearing": "cpu"}, core.cpu or None)
        out.notes.append(f"the senses' encoders on {core.name}'s CPU take ~{cost['seconds']:.2f} s of it a moment "
                         f"(DINOv2 at 448 px and Whisper's encoder, in fp32: estimated), past a live moment's "
                         f"{speed.LIVE_DEADLINE * 1000:.0f} ms, so each moment perceives what they finished last; "
                         f"counted in the speeds below. A card for them gives that back: another machine's (a "
                         f"laptop's: --with laptop=2060) or the brain's own (the console's preview says what each "
                         f"costs)")
    out.notes.append("if the senses' host leaves (a laptop taken away), the life encodes them itself, a "
                     "standby (brain/regionparallel/launch.py): "
                     + ("each encoder on the brain's card where it has room beside its layers, else on "
                        if brain is not None else "on ") + f"{core.name}'s CPU; never blind and deaf")
    return out


#: What a machine whose card trains the brain keeps in its RAM beside the advisor (the life's
#: stores and process, the other containers, the system), GB: an estimate.
ADVISOR_SPARE_GB = 16.0
#: Where the brain is held in RAM (the offload and cpu ways), what the advisor leaves it at the least beside
#: the life's own (``ADVISOR_SPARE_GB``), GB: a small brain's day there. Below that the advisor is not placed;
#: above it ``sizes`` counts each brain with the advisor and leaves the advisor out where that brain does not
#: fit beside it.
ADVISOR_BRAIN_GB = 16.0
#: The RAM a PC whose card could train the brain needs to keep the advisor beside the brain held
#: in its RAM (the offload way, ``_place_host``'s ``beside_ram``), GB: a language brain's day there
#: (``small-donor``'s ~45 GB with its fork), the parts beside it (~25) and the advisor (~22). An
#: estimate; a PC without such a card keeps it as before.
ADVISOR_BESIDE_BRAIN_GB = 96.0


def advisor_place(core: Machine, out: Placement, taken: Optional[Dict[Tuple[str, int], float]] = None) -> None:
    """Where the advisor runs (``brain.machines.ADVISOR``), into ``out``: on ``core``, the machine
    that holds the brain. Where it holds the brain in RAM (``taken``: what ``_place_host`` put on
    each of its cards), on a card of it that has room for all but the advisor's routed experts
    (llama.cpp's ``--cpu-moe``) beside what it holds, its experts in RAM; on its CPU otherwise (the
    owner's PC: the 1080 is the brain's, the 1070 the world's). Where a card trains the brain, on
    the machine's CPU when its RAM holds the advisor with ``ADVISOR_SPARE_GB`` to spare. Never on
    a Spark (it holds only what is trained), nor on a trip (it stays home). Its threads are half
    the cores (``brain.machines.advisor_threads``), its speed estimated (``speed.advisor_speed``)."""
    from . import speed

    if out.trip:
        return
    if core.kind == "spark":
        out.unplaced["advisor"] = ("the Spark holds only what is trained; a PC that holds the brain in its RAM, or "
                                   f"one with {plans.advisor_gb():.0f} GB of RAM to spare, runs it (docs/advisor.md)")
        return
    ram = plans.advisor_gb()
    # The same room check whether a card holds the brain or the RAM does (docs/local-test-report.md, issue 15:
    # on 31 GB without a card it was put beside the brain, the world, the recogniser and the household's
    # models): the life's own beside it, and where the brain is held in RAM, a brain too (``sizes`` leaves it
    # out of a brain's count where that brain does not fit beside it).
    spare = ADVISOR_SPARE_GB if taken is None else ADVISOR_SPARE_GB + ADVISOR_BRAIN_GB
    if not core.memory or core.memory / GB < ram + spare:
        out.unplaced["advisor"] = (f"it needs {ram:.0f} GB of RAM beside the life's own ({spare:.0f} GB"
                                   + (", a brain held in RAM among it" if taken is not None else "")
                                   + f"), and {core.name} has {core.memory / GIB:.0f} GB; no smaller advisor "
                                   f"model is offered here (docs/advisor.md)" if core.memory else
                                   "this machine's RAM is not known (./hbp fit --with NAME=SPEC describes it)")
        return
    threads = plans.advisor_threads(int((core.cpu or {}).get("cores") or 0) or 4)
    entry: Dict[str, object] = {"machine": core.name, "card": "cpu", "model": plans.ADVISOR,
                                "quant": plans.ADVISOR_QUANT, "threads": threads, "ram_gb": round(ram, 1),
                                "card_gb": 0.0}
    best = None
    for index, card in enumerate(core.cards if taken is not None else []):
        used = taken.get((core.name, index), 0.0)
        usable = card.memory / GB * (1.0 - plans.CARD_HEADROOM)
        need = plans.advisor_card_gb()
        # llama.cpp's CUDA 12 image: Maxwell and newer (brain/machines.py ROLE_NEEDS); never the brain's card.
        if math.isinf(used) or plans.refusal("advisor", card.capability) or used + need > usable \
                or f"{core.name}:{index}" == out.brain_card:
            continue
        if best is None or usable - used > best[0]:
            best = (usable - used, index, need)
    if best is not None:
        _, index, need = best
        taken[(core.name, index)] = taken.get((core.name, index), 0.0) + need
        out.cards.setdefault(core.name, {}).setdefault(str(index), []).append("advisor")
        entry.update(card=str(index), card_gb=round(need, 1),
                     ram_gb=round(ram - need + plans.CUDA_CONTEXT_GB, 1))
    else:
        out.cpu_roles.setdefault(core.name, []).append("advisor")
        if taken is not None:
            out.on_core.append("advisor")
    out.roles.setdefault(core.name, []).append("advisor")
    cpu = core.cpu or {"cores": 4, "ghz": 2.5, "flops_per_cycle": 32}
    entry["speed"] = speed.advisor_speed(cpu, threads, plans.advisor_counts()["active"])
    out.advisor = entry


def resting_cards(machines: Sequence[Machine], out: Placement) -> List[Dict[str, object]]:
    """The cards free at night for a teacher host: a card whose parts are the senses' encoders alone
    (``night_teacher.RESTING``: their host lets them go once the day is relived), of a GPU PC, never
    one the night's own training takes, able to run the teacher (Turing or newer); each with the
    largest of the family it holds then in 4-bit beside the resting host's CUDA context
    (``teachers.largest_teacher``), when that is larger than the 0.8B a small brain is born from."""
    from .. import night_teacher, teachers

    out_cards: List[Dict[str, object]] = []
    for m in machines:
        if m.kind != "gpu" or not m.counted:
            continue
        by_card = dict(out.cards.get(m.name) or {})
        if not by_card and m.cards and len(m.cards) == 1 and m.name in out.roles:
            by_card = {"0": [r for r in out.roles[m.name] if r != "gateway"]}      # the card path
        for index, parts in by_card.items():
            key = f"{m.name}:{index}"
            if not parts or not set(parts) <= set(night_teacher.RESTING) or key in (out.brain_night or []) \
                    or key == out.brain_card or not str(index).isdigit() or int(index) >= len(m.cards):
                continue
            card = m.cards[int(index)]
            if plans.refusal("teacher", card.capability):
                continue
            member = teachers.largest_teacher(card.memory / GB, plans.CUDA_CONTEXT_GB, "4bit",
                                              headroom=plans.CARD_HEADROOM)
            if member is None or member.parameters <= 1e9:
                continue
            out_cards.append({"machine": m.name, "index": int(index), "model": member.name,
                              "gb": round(teachers.resident_gb(member, "4bit"), 1)})
    return out_cards


def night_teacher_place(core: Machine, out: Placement, taken: Optional[Dict[Tuple[str, int], float]] = None,
                        machines: Sequence[Machine] = ()) -> None:
    """Its teacher by night (``brain/night_teacher.py``), into ``out``, the owner's way: a GPU first.
    The teacher host where a card was given it; else a teacher host by night on a card whose senses
    rest then (``resting_cards``: the largest of the family it holds), the advisor's model beside it;
    else the advisor's model on a card of the advisor's machine with room for its layers beside what
    it holds (``taken``: never a card the night's own training takes, ``brain_card`` and
    ``brain_night``), its experts in RAM beside the advisor's own; else that machine's CPU, with the
    advisor's threads. Never on a trip (the trip's own teacher)."""
    from .. import night_teacher

    teacher = None
    for machine, by_card in out.cards.items():
        for index, parts in by_card.items():
            if "teacher" in parts:
                teacher = {"machine": machine, "card": index}
    if teacher is None and taken is None and "teacher" not in out.unplaced:
        machine = next((m for m, roles in out.roles.items() if "teacher" in roles and m != core.name), None)
        teacher = {"machine": machine, "card": "0"} if machine else None
    need = plans.advisor_card_gb()
    cards = []
    if out.advisor and out.advisor.get("machine") == core.name:
        for index, card in enumerate(core.cards if taken is not None else []):
            key = f"{core.name}:{index}"
            used = taken.get((core.name, index), 0.0)
            if key == out.brain_card or key in out.brain_night or math.isinf(used) \
                    or plans.refusal("advisor", card.capability):
                continue
            cards.append({"index": index, "free_gb": card.memory / GB * (1.0 - plans.CARD_HEADROOM) - used})
    chosen = night_teacher.choose(teacher, out.advisor or None, cards, need, trip=out.trip,
                                  resting=[] if teacher else resting_cards(machines, out))
    llama = chosen.get("beside") if chosen.get("kind") == "host" else chosen
    if (llama or {}).get("kind") == "llama" and llama.get("card") != "cpu" and taken is not None:
        index = int(llama["card"])
        taken[(core.name, index)] = taken.get((core.name, index), 0.0) + need
    out.night_teacher = chosen


def advisor_words(advisor: Dict[str, object]) -> str:
    """The advisor's placement in a line: its model, where it runs, its threads and memory, and
    how fast it answers (``advisor_place``'s entry)."""
    where = "on its CPU" if advisor.get("card") in (None, "cpu") else \
        f"its layers on card {advisor['card']} ({advisor.get('card_gb')} GB), its experts in RAM"
    pace = advisor.get("speed") or {}
    said = (f"the advisor: {str(advisor.get('model')).split('/')[-1]} ({advisor.get('quant')}) {where}, "
            f"{advisor.get('threads')} threads, {advisor.get('ram_gb')} GB of RAM")
    if pace:
        said += (f"; ~{pace['tokens_per_second']:.0f} tokens/s, ~{pace['answer_seconds']:.0f} s a typical answer "
                 f"({pace.get('how', 'estimated')})")
    return said


def night_teacher_words(entry: Dict[str, object]) -> str:
    """Its teacher by night in a line (``night_teacher.words``)."""
    from .. import night_teacher

    return night_teacher.words(entry)


def placement_lines(machine_list: Sequence[Machine], placement: Placement) -> List[str]:
    """``place``'s answer in lines for the owner: each machine and its parts (with its card's
    load), then what runs nowhere and the notes."""
    if placement.core is None:
        return [f"  {placement.why}"]
    if placement.path in ("offload", "cpu"):
        return _host_lines(machine_list, placement)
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
        if (placement.advisor or {}).get("machine") == m.name:
            out.append(f"  {'':<{width}}  " + advisor_words(placement.advisor))
        if (placement.night_teacher or {}).get("machine") == m.name:
            out.append(f"  {'':<{width}}  " + night_teacher_words(placement.night_teacher))
    if placement.phones:
        out.append(f"  {'phones':<{width}}  " + ", ".join(ROLE_WORDS[r] for r in placement.phones))
    for role, why in placement.unplaced.items():
        out.append(f"  not placed: {ROLE_WORDS[role]}: {why}")
    out.extend(f"  note: {n}" for n in placement.notes)
    return out


def _host_lines(machine_list: Sequence[Machine], placement: Placement) -> List[str]:
    """``placement_lines`` where the core holds the brain in RAM: the core and how, then each
    machine's cards one a line with their parts and load, and what runs on a CPU."""
    out = []
    width = max([len(m.name) for m in machine_list] + [6])
    for m in machine_list:
        if not m.counted:
            continue
        if m.name == placement.core:
            card = ""
            if placement.brain_card:
                index = int(placement.brain_card.rsplit(":", 1)[1])
                card = f"card {index} ({m.cards[index].name})"
            out.append(f"  {m.name:<{width}}  " + HOST_WORDS[placement.path].format(card=card))
        elif not (placement.cards.get(m.name) or placement.cpu_roles.get(m.name)):
            out.append(f"  {m.name:<{width}}  nothing")
            continue
        else:
            out.append(f"  {m.name:<{width}}")
        for index, card in enumerate(m.cards):
            roles = (placement.cards.get(m.name) or {}).get(str(index)) or []
            said = "; ".join(ROLE_WORDS[r] for r in roles) or "free"
            load = placement.loads.get(f"{m.name}:{index}")
            if load:
                said += f"; {load['need_gb']:.1f} of {load['usable_gb']:.1f} GB"
            pascal = card.capability is not None and plans.image_for(card.capability) == "pascal"
            if pascal and set(roles) & {"senses", "asr", "people"}:
                said += ", inference in fp32 (the Pascal image)"
            elif pascal and "brain" in roles:
                said += " (the life runs from the Pascal image, whose PyTorch has this card's code)"
            out.append(f"  {'':<{width}}    card {index} {card.name}: {said}")
        cpu = placement.cpu_roles.get(m.name) or []
        if cpu:
            out.append(f"  {'':<{width}}    its CPU: " + "; ".join(ROLE_WORDS[r] for r in cpu))
        if (placement.advisor or {}).get("machine") == m.name:
            out.append(f"  {'':<{width}}    " + advisor_words(placement.advisor))
        if (placement.night_teacher or {}).get("machine") == m.name:
            out.append(f"  {'':<{width}}    " + night_teacher_words(placement.night_teacher))
    for role, why in placement.unplaced.items():
        out.append(f"  not placed: {ROLE_WORDS[role]}: {why}")
    out.extend(f"  note: {n}" for n in placement.notes)
    return out


# ------------------------------------------------------------------ the request
def _card_word(card: Card) -> Dict[str, object]:
    """A card as the span reads it (``cards.card``'s arguments): name, memory, capability as text."""
    return {"name": card.name, "memory": card.memory,
            "capability": f"{card.capability[0]}.{card.capability[1]}" if card.capability else ""}


def brain_cards(machine_list: Sequence[Machine], placement: Placement) -> List[Dict[str, object]]:
    """The core's own cards after its first that give the brain room (``brain/growth/cards.py``): on a
    trip every one, its teacher and senses on the last (``trip.trip_cards``); on a PC whose card holds
    the brain, its other cards that train it (Ampere or newer), each at what the parts placed there
    leave (``placement.loads``). [] for a Spark, a brain held in RAM, or one card."""
    from .. import trip as trips

    if not placement.core or placement.path not in ("trip", "card"):
        return []
    core = {m.name: m for m in machine_list}[placement.core]
    if len(core.cards) < 2:
        return []
    order = sorted(range(len(core.cards)), key=lambda i: -core.cards[i].memory)
    head, out = order[0], []
    for index in sorted(i for i in range(len(core.cards)) if i != head):
        card = core.cards[index]
        if card.capability is not None and not plans.has_bf16(card.capability):
            continue
        entry = dict(_card_word(card), index=index, helpers_gb={})
        if placement.trip and index == len(core.cards) - 1:
            entry["helpers_gb"] = {"teacher": round(trips.TEACHER_SHARE * card.memory / GB, 2),
                                   "senses": trips.SENSES_GB}
        else:
            load = (placement.loads.get(f"{core.name}:{index}") or {}).get("need_gb")
            if load:
                entry["helpers_gb"] = {"the parts placed there": float(load)}
        out.append(entry)
    return out


def span_cards(machine_list: Sequence[Machine], placement: Placement, link: str = "10gbe") -> List[Dict[str, object]]:
    """Every card of the machines counted, in the order a cut takes them (``cards.order``): the core's
    own first (its brain's card the head), then each other machine's together, joined by ``link`` (the
    core link between machines); what parts placed there hold (``placement.loads``). What ``./hbp fit``
    counts the brain across (``cards.span``)."""
    from . import cards as spanning

    if not placement.core:
        return []
    counted = [m for m in machine_list if m.counted and m.cards]
    core = next((m for m in counted if m.name == placement.core), None)
    if core is None:
        return []
    out: List[Dict[str, object]] = []
    for machine in [core] + [m for m in counted if m is not core]:
        order = sorted(range(len(machine.cards)), key=lambda i: -machine.cards[i].memory)
        for position, index in enumerate(order):
            card = machine.cards[index]
            inside = "nvlink" if machine.kind == "cloud" and card.name in ("H100", "H200", "B200", "A100") \
                else spanning.link_inside(card.capability)
            joined = inside if position else (link if out else "")
            load = (placement.loads.get(f"{machine.name}:{index}") or placement.loads.get(machine.name) or {}) \
                if not (placement.trip and machine is core) else {}
            helpers = {"the parts placed there": float(load["need_gb"])} if load.get("need_gb") else {}
            if placement.trip and machine is core and index == len(core.cards) - 1 and len(core.cards) > 1:
                from .. import trip as trips

                helpers = {"teacher": trips.TEACHER_SHARE * card.memory / GB, "senses": trips.SENSES_GB}
            out.append(dict(_card_word(card), machine=machine.name, index=index, link=joined, helpers_gb=helpers))
    return out


def request(machine_list: Sequence[Machine], placement: Placement, *, modalities: str = "",
            optimizer: str = "8bit", link: str = "10gbe") -> Dict[str, object]:
    """What the size counting needs (``sizes``): the core's machine, the shards (each with what
    its card already holds), the parts on the core's own memory, the senses the life has, and
    the optimizer to plan with (``8bit``, as the images install it, or ``plain``)."""
    by_name = {m.name: m for m in machine_list}
    shards = []
    for name in placement.shards:
        machine = by_name[name]
        load = placement.loads.get(name) or {}
        shards.append(dict(machine.as_dict(), busy_gb=float(load.get("need_gb") or 0.0)))
    brain_card = None
    if placement.brain_card:
        name, index = placement.brain_card.rsplit(":", 1)
        card = by_name[name].cards[int(index)]
        brain_card = {"name": card.name, "memory": card.memory,
                      "capability": f"{card.capability[0]}.{card.capability[1]}" if card.capability else ""}
        # What of it the brain's layers have: the card less the parts beside them (a 5090's world).
        beside = float((placement.loads.get(placement.brain_card) or {}).get("need_gb") or 0.0)
        brain_card["memory"] = max(card.memory - beside * GB, 0.0)
        brain_card["beside_gb"] = beside
    night_cards = []
    for where in placement.brain_night[1:]:
        name, index = where.rsplit(":", 1)
        card = by_name[name].cards[int(index)]
        night_cards.append({"name": card.name, "memory": card.memory,
                            "capability": f"{card.capability[0]}.{card.capability[1]}" if card.capability else ""})
    out = {"core": by_name[placement.core].as_dict() if placement.core else None, "trip": placement.trip,
           "brain_cards": brain_cards(machine_list, placement),
           "span": span_cards(machine_list, placement, link), "link": link,
           "shards": shards, "on_core": list(placement.on_core), "modalities": modalities,
           "optimizer": optimizer, "path": placement.path, "brain_card": brain_card, "night_cards": night_cards,
           "host_roles": [r for r in placement.roles.get(placement.core or "", []) if r not in ("life", "brain")],
           "on_cpu": list(placement.cpu_roles.get(placement.core or "", [])),
           "senses": senses_site(machine_list, placement)}
    for path, other in (placement.alternatives or {}).items():
        out.setdefault("alternatives", {})[path] = request(machine_list, Placement(**other), modalities=modalities,
                                                           optimizer=optimizer, link=link)
    return out


def _card_info(card: Card) -> Dict[str, object]:
    """A card as the speeds read it: its name, memory, capability (as text) and published fp32 TFLOPS."""
    from . import speed

    return {"name": card.name, "memory": card.memory,
            "capability": f"{card.capability[0]}.{card.capability[1]}" if card.capability else "",
            "tflops": speed.published_tflops(card.name, card.capability)}


def senses_site(machine_list: Sequence[Machine], placement: Placement) -> Dict[str, object]:
    """Where the senses' frozen encoders run, as the speeds count them (``speed.senses_cost``): each
    sense's ``sites`` (on the brain's machine's CPU, its brain's own card, another of its cards, another
    machine's card or CPU), the ``cpu`` and ``card`` they run on, the ``machine`` and its measured live
    round trip (``live_ms``), and ``standby``: what the brain's machine encodes them with when their
    host is away (``brain/regionparallel/launch.py``: on a PC holding the brain in RAM, its brain's card
    where it has room, else its CPU; a trip's are its own); {} where they are not placed."""
    by = {m.name: m for m in machine_list}
    core = by.get(placement.core or "")
    if core is None:
        return {}
    standby = {"cpu": core.cpu, "card": None}
    if placement.brain_card:
        standby["card"] = _card_info(core.cards[int(placement.brain_card.rsplit(":", 1)[1])])
    standby["on"] = placement.path in ("offload", "cpu", "trip")

    def site(place: str, machine: Machine, card: Optional[Card]) -> Dict[str, object]:
        return {"sites": {"vision": place, "hearing": place}, "machine": machine.name, "cpu": machine.cpu,
                "card": _card_info(card) if card is not None else None,
                "live_ms": machine.live_ms if place.startswith("other") else None, "standby": standby}

    for name, by_card in (placement.cards or {}).items():
        for index, parts in by_card.items():
            if "senses" not in parts or name not in by:
                continue
            machine = by[name]
            card = machine.cards[int(index)]
            if name != core.name:
                return site("other", machine, card)
            own = "brain" in parts or f"{name}:{index}" == placement.brain_card
            return site("brain_card" if own else "card", machine, card)
    if "senses" in (placement.cpu_roles.get(core.name) or []):
        return site("cpu", core, None)
    for name, roles in placement.roles.items():
        if "senses" in roles and name in by:
            machine = by[name]
            if name == core.name:
                return site("brain_card", core, core.card)
            return site("other" if machine.card is not None else "other_cpu", machine, machine.card)
    return {}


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


def presets(core_kind: str, in_ram: bool = False) -> List[str]:
    """The presets a table shows, smallest first: every one but the ``-chat`` twins (the same
    size as their plain donors), and ``cpu`` only where the core has no GPU or holds the brain in its
    RAM (``in_ram``: a small machine's card may not lift it far enough for another to fit)."""
    from ..config import PRESETS

    names = [n for n in PRESETS if not n.endswith("-chat") and (n != "cpu" or core_kind == "cpu" or in_ram)]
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


def _trip_neighbours(cfg, core: Machine) -> Dict[str, float]:
    """What shares a rented machine's first card with the brain on a trip, in bytes (``brain/trip.py``
    ``trip_cards``): on a machine of one card its teacher (``TEACHER_SHARE`` of the card at most) and
    its borrowed senses' encoders in fp16; nothing on a machine of several, whose other cards hold
    them."""
    from .. import trip as trips

    if len(core.cards) != 1 or core.card is None:
        return {}
    out = {f"the trip's teacher (at most {trips.TEACHER_SHARE:.0%} of the card)": trips.TEACHER_SHARE * core.card.memory}
    if getattr(cfg, "senses", "grown") == "pretrained":
        out["the senses' encoders (fp16, the life's own on a trip)"] = trips.SENSES_GB * GB
    return out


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


def day_need(cfg, memory: Dict[str, object], trainable: int, eight_bit: bool,
             day_bytes: float = 0.0) -> Tuple[float, str]:
    """Bytes the brain needs by day on the core, and what that counts. On the Spark the life's
    plan's day (``hardware.life_plan``: the living brain, its day learner, its working memory, the
    session's store, a fork for the daily battery and the checkpoint it loads, the gate container,
    the Spark's headroom). On a card: its reserve, the parts beside it, the living brain, its day
    learner (``day_bytes``: ``day_learning.planned_bytes``) and a fork for the daily battery (two
    copies of the weights) and the working memory of a moment (the stores are in the host's
    memory). Without a GPU, the same in the machine's memory with the session's store."""
    from .. import hardware
    from .budget import episodic_bytes, headroom, neighbours, on_the_spark

    if on_the_spark(memory):
        plan = hardware.life_plan(cfg, eight_bit=eight_bit, machine_gb=float(memory["total"]) / GB)
        return float(plan["phases"]["day"]["total"]) * GB, "the life's plan's day on the Spark"
    weights = 2.0 if cfg.param_dtype == "bf16" else 4.0
    need = (headroom(memory) + sum(neighbours(memory).values()) + 2 * trainable * weights
            + hardware.INFERENCE_GB * GB + float(day_bytes))
    if not memory.get("gpu"):
        need += episodic_bytes(cfg, 1)
    return need, ("the living brain and a fork for the daily battery, its day learner, a moment's working memory, "
                  "the parts beside it")


#: What the parts beside the life take of a machine's RAM where it holds the brain there, in
#: GB (estimates): each container's process, and the frozen models of a part on the CPU.
HOST_RAM_GB = {"containers": 3.0, "world": 3.0, "senses": 3.0, "asr": 2.0, "people": 1.0}


def _host_neighbours(roles: Sequence[str], on_cpu: Sequence[str], borrowed: bool = True) -> Dict[str, float]:
    """What shares a machine's RAM with a brain held there, in bytes: the other containers,
    each part placed on that machine (``roles``) and, for a part on its CPU (``on_cpu``), its
    models in fp32 there (``brain.machines``' figures: estimates). ``borrowed``: the brain's senses are
    frozen encoders a feature host serves; a brain whose senses are grown has no such host."""
    out = {"the other containers (writer, page, door, ...)": HOST_RAM_GB["containers"] * GB}
    if not borrowed:
        roles, on_cpu = [r for r in roles if r != "senses"], [r for r in on_cpu if r != "senses"]
    for role in roles:
        if role in HOST_RAM_GB:
            out[f"{ROLE_WORDS[role].split(' (')[0]} (its container)"] = HOST_RAM_GB[role] * GB
    if "senses" in on_cpu:
        names = (plans.GPU_PCS["12gb"][k] for k in ("vision", "hearing", "speaker"))
        out["the senses' encoders in fp32"] = sum(plans.frozen_gb(n, precision="fp32") for n in names) * GB
    if "asr" in on_cpu:
        out["the speech recogniser in fp32"] = plans.frozen_gb(plans.GPU_PCS["12gb"]["asr"], whole=True,
                                                              precision="fp32") * GB
    if "people" in on_cpu:
        out["the household's models (llama.cpp)"] = plans.household_gb() * GB
    if "advisor" in roles:
        # Its working memory (caches, buffers), and its weights, mapped from its file: resident day
        # and night, for it is consulted at night too (``advisor_mapped_gb``).
        name = plans.ADVISOR.split('/')[-1]
        out[f"the advisor's working memory ({name}, llama.cpp)"] = \
            (plans.advisor_gb() - plans.advisor_gguf_gb()) * GB
        out[f"the advisor's weights ({name}), mapped from its file"] = advisor_mapped_gb("advisor" in on_cpu) * GB
    return out


#: What the life's own process holds in the RAM of a machine whose card holds the brain, beside its stores
#: (``budget.episodic_bytes``): Python, PyTorch and CUDA's host side, a checkpoint on its way to the card, the
#: frames and sound of a moment, GB: an estimate.
LIFE_RAM_GB = 4.0


def ram_headroom(total: float) -> float:
    """What a machine's RAM keeps for its system (``budget.headroom`` for a CPU): a tenth, 2 GB at least."""
    return max(0.10 * float(total), 2 * GB)


def ram_beside_card(cfg, core: Machine, machine_roles: Sequence[str], on_cpu: Sequence[str],
                    borrowed: bool = True) -> Dict[str, float]:
    """What a machine whose card holds the brain needs of its RAM, in bytes, by what: its system, the life's
    own process and stores, the other containers, each part placed on the machine (``machine_roles``) and
    the models of those on its CPU (``on_cpu``: ``_host_neighbours``' figures). Estimates."""
    from .budget import episodic_bytes

    out = {"the system": ram_headroom(core.memory),
           "the life's own process and its stores": LIFE_RAM_GB * GB + float(episodic_bytes(cfg, 1))}
    out.update(_host_neighbours(machine_roles, on_cpu, borrowed))
    return out


# ------------------------------------------------------------------ what is moved for a brain to fit
#: The parts a life lives without, each with what it does then: where a brain does not fit beside them, they
#: are left out of its count and of the placement fit writes for it, said with why (``relieved``).
OPTIONAL = {
    "teacher": "the brain learns without distillation at home (with it on a training trip: ./hbp trip)",
    "advisor": "the being has no advisor to consult",
    "people": "the household's people speak from their templates (a phone's model can be anyone's mind)",
    "asr": "visitors' speech is not made into words: typed words reach the life",
}
#: What leaves the brain's card where a brain does not fit beside it, in this order, the parts before it
#: kept moved: the teacher (left out), then the speech recogniser and the world to the machine's CPU (in
#: fp32; the world in software, its eyes slower), as the owner's PC ran small-donor (docs/local-test-report.md,
#: issue 5). The senses' encoders go last, and only where the brain could not live by day otherwise.
CARD_RELIEF = (("teacher", "out"), ("asr", "cpu"), ("world", "cpu"))
LAST_RELIEF = (("senses", "cpu"),)
#: What is left out of a machine's RAM where it does not hold a brain beside them, in this order.
RAM_RELIEF = ("advisor", "people", "asr")


def _rank(row: Dict[str, object]) -> Tuple[bool, bool, bool]:
    """How good a count is: it fits whole, it lives by day, its nights train some of it."""
    return bool(row["fits"]), bool(row["lives"]), bool(row["lives"] and row["night"]["mode"] != "rest")


def relieved(cfg, preset: str, core: Machine, shards, req: Dict[str, object], where: Dict[str, object],
             optimizer: str, life_copy: bool) -> Dict[str, object]:
    """``preset``'s row on these machines (``_count``), with what must move for it to fit, said in its
    ``moved`` (each ``{"part", "to": "cpu" | "out", "why"}``): before a size is rejected, the parts beside it
    move off the brain's card to the machine's CPU (``CARD_RELIEF``, then ``LAST_RELIEF``), and the optional
    ones are left out where the machine's RAM does not hold them (``RAM_RELIEF``, ``OPTIONAL``). A brain whose
    senses are grown has no feature host to place. The first state that fits whole is taken; else the best
    that lives by day (its nights training some of it before none); else, where nothing lets it live, the count
    with everything moved (what it needs at the least). Pure but for the counting."""
    host = str(where.get("path") or "") in ("offload", "cpu")
    borrowed = getattr(cfg, "senses", "grown") == "pretrained"
    card = [] if host else list(req.get("on_core") or [])
    machine = list(where.get("roles") or [])
    cpu = list(where.get("on_cpu") or [])
    senses = dict(where.get("senses") or {})
    moved: List[Dict[str, object]] = []
    if not borrowed and "senses" in card + machine:
        why = "its senses are grown, so there are no frozen encoders to serve (voices are enrolled by their signature)"
        moved.append({"part": "senses", "to": "out", "because": "grown", "why": why})
        card, machine, cpu = ([r for r in x if r != "senses"] for x in (card, machine, cpu))
    teacher = True

    def count():
        kw = {k: v for k, v in where.items() if k not in ("roles", "on_cpu", "senses")}
        row = _count(cfg, preset, core, shards, machine if host else card, optimizer, life_copy,
                     own_cards=list(req.get("brain_cards") or []), link=str(req.get("link") or ""),
                     on_cpu=cpu, senses=senses, machine_roles=None if host else machine, teacher=teacher, **kw)
        row["moved"] = [dict(m) for m in moved]
        return row

    def ram_short(row) -> bool:
        # Held in RAM, the brain and every part beside it share it; beside a card, the RAM is counted apart.
        return not row["fits"] if host else bool(row.get("ram_gb") is not None and not row.get("ram_fits"))

    def leave_out_of_ram() -> bool:
        """The next optional part left out of the machine's RAM; whether there was one."""
        for part in RAM_RELIEF:
            if part in machine or part in cpu:
                moved.append({"part": part, "to": "out", "because": "ram",
                              "why": f"{core.name}'s RAM does not hold it beside this brain: {OPTIONAL[part]}"})
                machine[:], cpu[:] = [r for r in machine if r != part], [r for r in cpu if r != part]
                return True
        return False

    def card_step(steps) -> bool:
        """The next part off the brain's card (``steps``); whether there was one."""
        nonlocal teacher, senses
        for part, to in steps:
            local = part == "teacher" and teacher and _local_teacher_gb(preset, core) > 0
            if part not in card and not local:
                continue
            if part == "teacher":
                teacher = False
                moved.append({"part": part, "to": "out", "because": "card",
                              "why": f"{core.name}'s card does not hold it beside this brain: {OPTIONAL[part]}"})
                card[:], machine[:] = [r for r in card if r != part], [r for r in machine if r != part]
                return True
            moved.append({"part": part, "to": to, "because": "card",
                          "why": f"{core.name}'s card does not hold it beside this brain: on its CPU instead, "
                                 + {"world": "drawn in software (its eyes slower; it rests while no being watches)",
                                    "senses": "in fp32 (each moment perceives what they finished last)"}
                                 .get(part, "in fp32")})
            card[:] = [r for r in card if r != part]
            cpu.append(part)
            if part == "senses":
                senses = {"sites": {"vision": "cpu", "hearing": "cpu"}, "machine": core.name, "cpu": core.cpu,
                          "card": None, "live_ms": None, "standby": senses.get("standby") or {}}
            return True
        return False

    row = best = count()
    for steps in (CARD_RELIEF, LAST_RELIEF):
        if steps is LAST_RELIEF and best["lives"]:
            break                                  # the senses move only for a brain that cannot live otherwise
        while not row["fits"]:
            if not (ram_short(row) and leave_out_of_ram()) and not card_step(steps):
                break
            row = count()
            if _rank(row) > _rank(best):           # the fewest moves for the best there is
                best = row
        if best["fits"]:
            break
    return best if best["lives"] else row


def relieve(placement: Dict[str, object], moved: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """``placement`` (``Placement.as_dict``'s form) as a brain's count moved its parts (``relieved``): each moved
    to the core's CPU there, each left out unplaced with why (the advisor's entry, and a night teacher that
    is its model, gone with it). A new dict; the one given is not changed. Pure."""
    out = json.loads(json.dumps(placement))
    core = str(out.get("core") or "")
    if not core or not moved:
        return out
    out.setdefault("roles", {}).setdefault(core, [])
    out.setdefault("cpu_roles", {})
    for move in moved:
        part, to = str(move.get("part")), move.get("to")
        out["on_core"] = [r for r in out.get("on_core") or [] if r != part]
        for machine, by_card in (out.get("cards") or {}).items():
            for index in [i for i, parts in by_card.items() if part in parts]:
                by_card[index] = [r for r in by_card[index] if r != part]
                if not by_card[index]:
                    del by_card[index]
                    (out.get("loads") or {}).pop(f"{machine}:{index}", None)
        if to == "cpu":
            for listed in (out["cpu_roles"].setdefault(core, []), out["roles"][core]):
                if part not in listed:
                    listed.append(part)
            continue
        for listing in (out["roles"], out["cpu_roles"]):
            for name in listing:
                listing[name] = [r for r in listing[name] if r != part]
        out["phones"] = [r for r in out.get("phones") or [] if r != part]
        out.setdefault("unplaced", {})[part] = str(move.get("why") or "left out")
        if part == "advisor":
            out["advisor"] = {}
            night = dict(out.get("night_teacher") or {})
            if night.get("kind") == "llama":
                out["night_teacher"] = {"kind": "", "why": "the advisor, whose model it would be, is left out here"}
            elif night.get("beside"):
                out["night_teacher"] = {k: v for k, v in night.items() if k != "beside"}
    words = [f"{ROLE_WORDS[str(m['part'])].split(' (')[0]} "
             + (f"on {core}'s CPU" if m.get("to") == "cpu" else "left out") for m in moved]
    # The notes that list parts say them as they are now.
    gone = {str(m["part"]) for m in moved if m.get("to") == "out"}
    notes = []
    for note in out.get("notes") or []:
        if note.startswith("beside the brain on "):
            if out.get("on_core") and out.get("path") not in ("offload", "cpu"):
                notes.append(f"beside the brain on {core}'s card, no other card holding them: "
                             + ", ".join(ROLE_WORDS[r] for r in out["on_core"]))
        elif note.startswith(f"on {core}'s CPU, no card being free for them: "):
            on_cpu = [r for r in out["cpu_roles"].get(core) or [] if r != "advisor"]
            if on_cpu:
                notes.append(f"on {core}'s CPU, no card being free for them: " + ", ".join(ROLE_WORDS[r] for r in on_cpu)
                             + (" (the world then renders in software: slow, its eyes at a few frames a second)"
                                if "world" in on_cpu else ""))
        elif "senses" in gone and ("the senses' encoders on " in note or "if the senses' host leaves" in note):
            continue
        else:
            notes.append(note)
    out["notes"] = notes + ["for its brain to fit here: " + "; ".join(words)]
    return out


def advisor_mapped_gb(on_cpu: bool) -> float:
    """The advisor's weights in RAM, GB: the whole GGUF on the CPU, its routed experts with its
    layers on a card. llama.cpp maps them from the file (its default: no --mlock, no --no-mmap), so
    they are the kernel's page cache. They are counted by day and by night alike
    (``_host_neighbours``): the being consults its advisor at night too, and pages the night's
    training had taken back would be read from disk again (some 21 GB) while it trains."""
    if on_cpu:
        return plans.advisor_gguf_gb()
    return plans.advisor_counts()["experts"] * plans.ADVISOR_BITS / 8 / GB


def _speed(preset: Optional[str], cfg, path: str, core: Machine, card: Optional[Dict[str, object]],
           trainable: int, senses: Optional[Dict[str, object]] = None) -> Optional[Dict[str, object]]:
    """A brain's estimated speed on ``path`` on ``core`` (``speed.estimate``: the reference
    CPU's measurements scaled), its borrowed senses' encoders counted where they run (``senses``:
    ``senses_site``'s; ``speed.senses_cost``), JSON-ready; None where nothing is known to scale
    from."""
    from . import speed

    if path not in ("offload", "cpu"):
        card_of = core.card
        tflops = speed.bf16_tflops(card_of.name) if card_of is not None and core.kind != "spark" else 0.0
        known = speed.gpu_estimate(preset or "", cfg, trainable, tflops, "trip" if core.kind == "cloud" else "card")
    else:
        cpu = core.cpu or {"cores": 4, "ghz": 2.5, "flops_per_cycle": 32}
        known = speed.estimate_for(preset or "", cfg, path, cpu, card, trainable)
    if known is None:
        return None
    cost = senses_cost_for(cfg, senses)
    out = speed.with_senses(known, cost).as_dict()
    standby = standby_cost_for(preset, cfg, senses, trainable)
    if standby and cost and (senses or {}).get("sites", {}).get("vision", "").startswith("other"):
        # Its senses' host away (a laptop taken out): the life's standby encodes them meanwhile.
        alone = speed.with_senses(speed.Speed(known.path, known.brain_moment, known.brain_night, known.how), standby)
        out["standby"] = {"moment": round(alone.moment, 3), "night_window": round(alone.night_window, 3),
                          "senses": standby}
    return out


def senses_cost_for(cfg, senses: Optional[Dict[str, object]], sites: Optional[Dict[str, str]] = None,
                    cpu=None, card=None) -> Optional[Dict[str, object]]:
    """``speed.senses_cost`` for ``cfg``'s borrowed senses at ``senses`` (``senses_site``'s; or
    ``sites`` with the ``cpu`` and ``card`` given): its vision encoder at its frame size and its
    frames a window, only the senses it is made with; None for a brain whose senses are grown (no
    frozen encoder) or where they are not placed."""
    from . import speed

    if cfg is None or getattr(cfg, "senses", "grown") != "pretrained":
        return None
    sites = dict(sites or (senses or {}).get("sites") or {})
    made = [m for m in ("vision", "hearing") if m in tuple(getattr(cfg, "modalities", ()) or ())]
    sites = {k: v for k, v in sites.items() if k in made}
    if not sites:
        return None
    return speed.senses_cost(sites, cpu if sites and cpu is not None else (senses or {}).get("cpu"),
                             card if card is not None else (senses or {}).get("card"),
                             vision=str(getattr(cfg, "vision_encoder", "") or "facebook/dinov2-base"),
                             image_size=int(getattr(cfg, "image_size", 448) or 448),
                             frames=int(getattr(cfg, "video_frames", 8) or 8), live_ms=(senses or {}).get("live_ms"))


def standby_cost_for(preset: Optional[str], cfg, senses: Optional[Dict[str, object]],
                     trainable: float) -> Optional[Dict[str, object]]:
    """What the life's standby costs its moments while its senses' host is away
    (``brain/regionparallel/launch.py`` ``standby_device``): each encoder on the brain's card where the
    card has room beside the brain's resident layers (the offload keeps resident what fits
    ``CARD_SHARE`` of the card less its working allowance: ``brain/offload.py``), else on the CPU.
    None where there is no standby (a card or a Spark that trains the brain)."""
    from . import speed

    standby = (senses or {}).get("standby") or {}
    if not standby.get("on"):
        return None
    card = standby.get("card")
    sites = {"vision": "cpu", "hearing": "cpu"}
    if card:
        from .. import machines as plans
        from ..offload import CARD_SHARE, WORKING_BYTES

        ref = speed.reference_for(preset or "", cfg, trainable) or {}
        units = float(ref.get("unit_params") or 0.0) * 4.0
        memory = float(card.get("memory") or 0.0)
        resident = min(units, max(memory * CARD_SHARE - WORKING_BYTES - 0.5e9, 0.0))
        free = memory - plans.CUDA_CONTEXT_GB * GB - resident        # the life's own context: one
        precision = plans.inference_precision(_capability(card.get("capability") or None) or (7, 0))
        size = 4.0 if precision == "fp32" else 2.0
        for sense, model in (("vision", str(getattr(cfg, "vision_encoder", "") or "facebook/dinov2-base")),
                             ("hearing", str(getattr(cfg, "hearing_encoder", "") or "openai/whisper-large-v3-turbo"))):
            params = float((plans.FROZEN.get(model) or {}).get("parameters") or 0.0)
            need = params * size * 1.5 + 0.3e9 + 1.0e9           # launch.py's standby_device
            if params and free >= need:
                sites[sense] = "brain_card"
                free -= need - 1.0e9
    return senses_cost_for(cfg, None, sites=sites, cpu=standby.get("cpu"), card=card)


def _count(cfg, preset: Optional[str], core: Machine, shards: Sequence[Dict[str, object]], roles: Sequence[str],
           optimizer: str, life_copy: bool, start: int = 0, where: str = "", path: str = "",
           card: Optional[Dict[str, object]] = None, on_cpu: Sequence[str] = (),
           language_start: int = 0, senses: Optional[Dict[str, object]] = None,
           own_cards: Sequence[Dict[str, object]] = (), link: str = "",
           machine_roles: Optional[Sequence[str]] = None, teacher: bool = True) -> Dict[str, object]:
    """One brain on these machines: its budget on the core as the night measures it, across
    the shards when there are any, how tonight trains (``plan_night``; at fewer rows a step where
    the night's four leave nothing room, as ``frozen.plan_tonight`` plans it), its day, whether it
    understands language, and, where the core holds it in RAM (``path`` ``offload`` or
    ``cpu``: in fp32, or the CPU's bf16, with plain AdamW, ``brain.compute.adapt``), its
    estimated speed there. Returns the row, with the budget under ``_budget``."""
    import dataclasses as dc

    from .budget import NIGHT_BATCH, StageRoom, core_budget, measure_config, planned_memory
    from .frozen import fewer_rows
    from .partial import ACROSS, WHOLE, plan_night, trained
    from .stages import brain_budget, inventory_of

    host = path in ("offload", "cpu")
    borrowed = getattr(cfg, "senses", "grown") == "pretrained"
    if host:
        from .. import compute

        cfg = compute.adapt(cfg, path, core.cpu or {"bf16": False})
        optimizer = "plain"
        neighbours = _host_neighbours(roles, on_cpu, borrowed)
        memory = planned_memory(core.name, core.memory, gpu=False, unified=False, neighbours=neighbours)
    else:
        neighbours = _neighbours_on_core(preset, cfg, roles, core)
        if core.kind == "cloud":
            neighbours.update(_trip_neighbours(cfg, core))
        memory = planned_memory(core.name, core.device, gpu=core.card is not None,
                                unified=core.kind == "spark", neighbours=neighbours)
    shape: Dict[str, int] = {}
    teacher_gb = 0.0 if host or not teacher else _local_teacher_gb(preset, core)
    alone = measure_config(cfg, memory=memory, life_copy=life_copy, optimizer=_optimizer(optimizer),
                           teacher_gb=teacher_gb, shape=shape)
    budget = alone
    local = [] if host else _own_rooms(core, own_cards, alone, cfg)
    layers, hidden = shape["layers"], shape["hidden"] or alone.hidden
    dim = shape["dim"] or cfg.model_dim
    windows = NIGHT_BATCH * int(cfg.sequence_length)
    if local and not shards:
        # The whole brain cut across this machine's cards (brain/growth/stages.py): nothing has to fit
        # its first card but what is placed there.
        budget = brain_budget(alone, local, inventory_of(cfg), cfg, layers=layers, hidden=hidden, dim=dim,
                              windows=windows, head_speed=_head_speed(core), home_machine=core.name)
    if shards:
        rooms = list(local)
        for shard in shards:
            machine = Machine.from_dict(shard)
            device = {"total": machine.device, "gpu": machine.card is not None, "unified": machine.kind == "spark"}
            if machine.kind != "spark" and shard.get("busy_gb"):
                device["free"] = machine.device - float(shard["busy_gb"]) * GB
            room = StageRoom.of(machine.name, device, alone.optimizer, cfg.param_dtype)
            room.machine, room.link = machine.name, str(link or "")
            rooms.append(room)
        budget = core_budget(alone, rooms, layers, hidden, dim, cfg=cfg, memory=memory)
        budget.head_speed = _head_speed(core) if local else 0.0
        if not host and not budget.fits(layers, hidden)[0]:
            # The workspace's stages alone do not hold it (the rest of the brain must fit this machine):
            # the whole brain cut across every machine's cards, its stacks' layers on the shards as parts
            # (brain/regionparallel/remote.py), its regions on this machine.
            whole = brain_budget(alone, rooms, inventory_of(cfg), cfg, layers=layers, hidden=hidden, dim=dim,
                                 windows=windows, head_speed=budget.head_speed, home_machine=core.name)
            if whole.fits(layers, hidden)[0]:
                budget = whole
    plan = plan_night(budget, start=start, where=where or f"{core.name} alone", language_start=language_start)
    def fewer_rows_plan(memory, plan, alone, budget, smallest=False):
        # The night's rows are tuned (./hbp fit --measure): fewer a step rather than rest; and only then
        # the smallest useful part (``smallest``: partial.plan_night), at as many rows as fit.
        for rows in fewer_rows(NIGHT_BATCH)[0 if smallest else 1:]:
            fewer = measure_config(cfg, memory=memory, life_copy=life_copy, optimizer=_optimizer(optimizer),
                                   teacher_gb=teacher_gb, batch=rows)
            tried = plan_night(fewer, start=start, where=where or f"{core.name} alone", language_start=language_start,
                               smallest=smallest)
            if tried.trains and rows == NIGHT_BATCH:
                return tried, fewer, fewer
            if tried.trains:
                return (dc.replace(tried, rows=rows, reason=f"{tried.reason} (at {rows} row{'s' if rows != 1 else ''} "
                                                            f"a step: {NIGHT_BATCH} do not fit)"), fewer, fewer)
        return plan, alone, budget
    if not plan.trains and not shards and not local:
        plan, alone, budget = fewer_rows_plan(memory, plan, alone, budget)
    if not plan.trains and not shards and not local:      # little memory: the smallest useful part
        plan, alone, budget = fewer_rows_plan(memory, plan, alone, budget, smallest=True)
    yielded = {k: v for k, v in neighbours.items() if "advisor" in k}
    if host and yielded and not shards and plan.mode not in (WHOLE, ACROSS):
        # The advisor yields its memory for the night where that trains more (brain/night_teacher.py):
        # by day it is all there; by night, those nights, it is not.
        night_memory = planned_memory(core.name, core.memory, gpu=False, unified=False,
                                      neighbours={k: v for k, v in neighbours.items() if k not in yielded})
        without = measure_config(cfg, memory=night_memory, life_copy=life_copy, optimizer=_optimizer(optimizer),
                                 teacher_gb=0.0, shape={})
        other = plan_night(without, start=start, where=where or f"{core.name} alone", language_start=language_start)
        other, without_alone, without_budget = (fewer_rows_plan(night_memory, other, without, without)
                                                if not other.trains else (other, without, without))
        if trained(other) > trained(plan):
            plan = dc.replace(other, advisor_yields=True,
                              reason=f"{other.reason}; the advisor yields its memory these nights "
                                     f"({sum(yielded.values()) / GB:.1f} GB), as with it resident the night would "
                                     f"{'rest' if plan.mode == 'rest' else 'train less'}")
            alone, budget = without_alone, without_budget
    from ..day_learning import planned_bytes

    day, day_counts = day_need(cfg, memory, alone.trainable, "8bit" in alone.optimizer.lower(),
                               day_bytes=planned_bytes(cfg, alone.day_parameters))
    if host and "advisor" in roles:
        # Its weights are among the parts beside it, by day and by night (``_host_neighbours``).
        day_counts += "; the advisor's weights, mapped from its file (resident by day and by night)"
    night = alone.headroom + sum(alone.neighbours.values()) + sum(alone.resident.values()) + alone.state
    room = core.memory if host else core.device
    lives = day <= room
    across_day = None
    if not lives and not host and local and core.card is not None:
        # Its day does not fit its first card: the living brain across this machine's cards, a moment
        # at a time, by the day's map (brain/regionparallel/devicemap.py ``living``).
        from . import cards as spanning
        from .stages import INFERENCE_BYTES, day_across, day_rooms, units_weights

        here = [spanning.card(core.name, 0, core.card.name, core.card.memory, core.card.capability)] + [
            spanning.card(core.name, int(c.get("index", i + 1)), str(c["name"]), float(c["memory"]),
                          _capability(c.get("capability")), spanning.link_inside(_capability(c.get("capability"))),
                          {k: float(v) * GB for k, v in dict(c.get("helpers_gb") or {}).items()})
            for i, c in enumerate(own_cards or ())]
        here = [c for c in here if c.trains]
        weights = 2.0 if cfg.param_dtype == "bf16" else 4.0
        units = inventory_of(cfg)
        rooms = day_rooms(here)
        if rooms:
            # What its day needs on its first card beyond the weights (``day_need``: its day learner, ...).
            beyond = day - units_weights(units, weights) - INFERENCE_BYTES
            rooms[0].capacity = max(rooms[0].capacity - max(beyond, 0.0), 0.0)
        across_day = day_across(units, rooms, cfg, weights=weights)
        lives = across_day["how"] in ("whole", "across")
    ram = None
    if not host and machine_roles is not None and core.kind == "gpu" and core.memory:
        # Its card holds the brain; the machine's RAM holds the life's own process and stores, the other
        # containers and what runs on its CPU (docs/local-test-report.md, issue 5: never more than it holds).
        ram = ram_beside_card(cfg, core, machine_roles, on_cpu, borrowed)
        lives = lives and sum(ram.values()) <= core.memory
    fits = lives and plan.mode in (WHOLE, ACROSS)
    if plan.mode == ACROSS:
        roomy = budget.fits(budget.layers, budget.hidden, spend=1.0 - MARGIN)[0]
    else:
        roomy = alone.state <= (1.0 - MARGIN) * alone.for_state
    roomy = fits and roomy and day <= (1.0 - MARGIN / 2) * room
    donor = donor_of(cfg)
    row = {"preset": preset or "", "trainable": int(alone.trainable), "trainable_b": round(alone.trainable / 1e9, 2),
           "layers": int(shape.get("layers") or 0), "hidden": int(shape.get("hidden") or alone.hidden),
           "language": bool(donor), "donor": donor, "language_words": language_words(donor),
           "day_gb": _gb(day), "night_gb": _gb(night), "device_gb": _gb(room), "lives": lives,
           "path": path or ("spark" if core.kind == "spark" else "card"),
           "speed": _speed(preset, cfg, path, core, card, int(alone.trainable), senses),
           "fits": fits, "headroom": roomy, "state_gb": _gb(alone.state), "for_state_gb": _gb(alone.for_state),
           "spare_gb": _gb(budget.room if plan.mode == ACROSS else alone.for_state - alone.state),
           "holds_gb": _gb(budget.for_state),
           "night": dict(plan.as_dict(), need=_gb(plan.need), holds=_gb(plan.holds),
                         words=plan.trains_words(), every=_every(plan), language_every=_every(plan, True)),
           "optimizer": alone.optimizer, "neighbours_gb": {k: _gb(v) for k, v in neighbours.items()},
           "day_counts": day_counts, "notes": list(alone.notes), "moved": []}
    if ram is not None:
        row["ram_gb"] = _gb(sum(ram.values()))
        row["ram_of_gb"] = _gb(core.memory)
        row["ram_fits"] = sum(ram.values()) <= core.memory
    if across_day is not None:
        row["day_across"] = across_day
    if getattr(budget, "units", None) and plan.mode == ACROSS:
        row["map"] = budget.describe_cut()
    row["_budget"] = budget
    row["_cfg"] = cfg
    return row


def _head_speed(core: Machine) -> float:
    """The training rate of the core's brain card (``cards.card_rate``), 0 when not known."""
    from . import cards as spanning

    card = core.card
    return spanning.card_rate(card.name, card.capability)[0] if card is not None else 0.0


def _own_rooms(core: Machine, own_cards: Sequence[Dict[str, object]], alone, cfg) -> list:
    """The core's own other cards as stages beside its first (``request``'s ``brain_cards``): each a
    ``budget.StageRoom`` at what its helpers leave, with its speed and its link."""
    from . import cards as spanning

    found = [spanning.card(core.name, int(c.get("index", i + 1)), str(c["name"]), float(c["memory"]),
                           _capability(c.get("capability")),
                           "nvlink" if core.kind == "cloud" and str(c["name"]) in ("H100", "H200", "B200", "A100")
                           else spanning.link_inside(_capability(c.get("capability"))),
                           {k: float(v) * GB for k, v in dict(c.get("helpers_gb") or {}).items()})
             for i, c in enumerate(own_cards or ())]
    found = [c for c in found if c.trains]
    if not found or core.card is None:
        return []
    head = spanning.card(core.name, 0, core.card.name, core.card.memory, core.card.capability)
    return spanning.rooms([head] + found, alone.optimizer, cfg.param_dtype)


def _span(req: Dict[str, object], row: Dict[str, object]) -> Optional[Dict[str, object]]:
    """``row``'s brain across every card of these machines, from what ``request`` lists (``span``): the
    whole brain cut across every card that trains it (``stages.span_whole``: every stack in layers,
    every region whole on a card of the life's machine), counted with the budget: the head as the life's
    card (the row's own budget where the brain trains on that card, else measured on it). A head older
    than Ampere is counted as before (``cards.span``: fp32 with plain AdamW, said unsupported). None with
    fewer than two cards."""
    import dataclasses as dc

    from . import cards as spanning
    from .budget import NIGHT_BATCH, core_budget, measure_config, planned_memory
    from .stages import brain_budget, inventory_of, span_whole

    listed = list(req.get("span") or [])
    if len(listed) < 2:
        return None
    found = [spanning.card(str(c["machine"]), int(c["index"]), str(c["name"]), float(c["memory"]),
                           _capability(c.get("capability")), str(c.get("link") or "pcie"),
                           {k: float(v) * GB for k, v in dict(c.get("helpers_gb") or {}).items()}) for c in listed]
    budget, cfg = row["_budget"], row["_cfg"]
    alone = getattr(budget, "spark", budget)
    head = found[0]
    if req.get("path") not in ("trip", "card") or head.precision != "bf16":
        cfg = cfg if head.precision == "bf16" else dc.replace(cfg, param_dtype="fp32")
        memory = planned_memory(head.label, head.memory, gpu=True, unified=False, neighbours=head.helpers)
        alone = measure_config(cfg, memory=memory, life_copy=not req.get("trip"),
                               optimizer="AdamW8bit (bitsandbytes)" if head.precision == "bf16" else "AdamW (fp32 state)")
    layers, hidden = int(row["layers"]), int(row["hidden"] or alone.hidden)
    speed = row.get("speed") or {}
    same = req.get("path") in ("trip", "card") and head.precision == "bf16"
    seconds = (speed.get("moment"), speed.get("night_window")) if same and speed else None
    # The whole brain cut across every card that trains it (brain/growth/stages.py): a card older than
    # Ampere (no bf16) stays a helper, and where the life's card is one, its brain is held in RAM (the
    # offload path) and there is no span to count.
    trains = [c for c in found if c.trains]
    if head.precision != "bf16" or len(trains) < 2:
        return None
    rooms = spanning.rooms(trains, alone.optimizer, cfg.param_dtype)
    whole = brain_budget(alone, rooms, inventory_of(cfg), cfg,
                         layers=layers, hidden=hidden, dim=int(cfg.model_dim),
                         windows=NIGHT_BATCH * int(cfg.sequence_length), head_speed=head.tflops,
                         home_machine=head.machine)
    stages_budget = None
    if any(c.machine != head.machine for c in trains):
        # Across machines the workspace's own stages grow where their layers are (the life's night takes
        # them first where they hold the brain): counted beside the whole brain's map.
        stages_budget = core_budget(alone, rooms, layers, hidden, int(cfg.model_dim))
        stages_budget.head_speed = head.tflops
    return span_whole(cfg, trains, whole, preset=str(row.get("preset") or ""), seconds=seconds,
                      stages_budget=stages_budget)


def _every(plan, language: bool = False) -> int:
    """In how many nights every workspace layer (``language``: every language layer, when they take
    turns too) has trained once (1 for a whole night, 0 for a night that rests)."""
    from .partial import PARTIAL, REST

    if plan.mode == REST:
        return 0
    if plan.mode == PARTIAL:
        total, tonight = (plan.language_total, plan.language) if language else (plan.total, plan.layers)
        if total and tonight:
            return math.ceil(total / len(tonight))
        return 0 if total else 1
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


def living(checkpoint, core: Machine, shards, roles, optimizer: str, life_copy: bool,
           where: Optional[Dict[str, object]] = None) -> Optional[Dict[str, object]]:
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
    rotation = Rotation.beside(path)
    start = rotation.start(layers)
    host = {k: v for k, v in (where or {}).items() if k != "roles"}
    row = _count(cfg, None, core, shards, roles, optimizer, life_copy, start=start,
                 language_start=rotation.language_next(),
                 where=f"{core.name}" + (" and its core shards" if shards else " alone"), **host)
    out = _public(row)
    out["checkpoint"] = str(path)
    out["notes"] = list(out.get("notes") or []) + notes
    filling = owner.memory_filling(path)                   # the store's counts, not the store
    grown = _grown(row, filling) if row["night"]["mode"] in ("whole", "across") else None
    out["grow"] = grown
    out["asked"] = owner.status(path)
    # What its nights said when nothing they needed fitted, and what would let it grow (need.py).
    from . import need, regions

    out["full"] = need.read_full(path)
    out["grown_regions"] = regions.describe(cfg)
    if grown is None:
        budget = row["_budget"]
        out["next"] = need.next_step(budget, float(getattr(budget, "layer_cost", 0.0) or 0.0))
    return out


#: The threads the sizes are counted with. The counting builds every preset on the meta device and runs
#: small brains (widths 128 and 256) through PyTorch's FLOP counter: thousands of tiny operations, each of
#: which, on many threads, waits for every thread (more than five minutes on 24 threads, beside a life, for
#: what takes half a minute on one: docs/local-test-report.md, issue 10).
COUNT_THREADS = 1


class counting_threads:
    """While inside, PyTorch computes on ``COUNT_THREADS`` threads (as it did before, after)."""

    def __enter__(self):
        import torch

        self.before = torch.get_num_threads()
        torch.set_num_threads(COUNT_THREADS)
        return self

    def __exit__(self, *_):
        import torch

        torch.set_num_threads(self.before)


def sizes(req: Dict[str, object], checkpoint=None) -> Dict[str, object]:
    """Counted on ``COUNT_THREADS`` threads (``counting_threads``): ``_sizes``."""
    with counting_threads():
        return _sizes(req, checkpoint)


def _sizes(req: Dict[str, object], checkpoint=None) -> Dict[str, object]:
    """Which brain fits the machines of ``req`` (``request``'s form): a row for each preset
    (``_count``), the largest that fits, the one recommended (the largest that fits with
    ``MARGIN`` to spare, understanding language when one can), what ``./hbp grow`` reaches from
    the largest, the smallest that understands language when none fits, and the living brain
    beside ``checkpoint`` if there is one. JSON-ready.

    Where the core's machine could hold the brain two ways (its card trains it, and its RAM could
    hold it with its heaviest layers on that card: ``req["alternatives"]``), both are counted and
    the better recommended (``choose_path``): a brain that understands language over one grown from
    nothing, then the faster; the answer is that way's, with ``chosen_path``, ``path_why`` and the
    other way's summary (``paths``)."""
    first = _sizes_on(req, checkpoint)
    others = {path: _sizes_on(dict(alt, modalities=req.get("modalities"), optimizer=req.get("optimizer")), checkpoint)
              for path, alt in (req.get("alternatives") or {}).items() if alt.get("core")}
    if not others:
        return first
    ways = {str(req.get("path") or "card"): first, **others}
    chosen, why = choose_path(ways)
    out = dict(ways[chosen])
    pick = path_pick(out)
    if pick is not None and pick["preset"] != out.get("recommended"):
        # A brain that understands language, living there by day and trained in turn by night, over
        # one grown from nothing that trains whole.
        out.update(recommended=pick["preset"], recommended_roomy=False, roomier=None, recommended_in_turn=True,
                   moved=list(next((r.get("moved") or [] for r in out.get("rows") or []
                                    if r["preset"] == pick["preset"]), [])))
    out.update(chosen_path=chosen, path_why=why, paths={path: path_summary(sized, path) for path, sized in ways.items()})
    return out


#: The other machine a senses' layout is counted on when none is in the set: the owner's laptop.
LAYOUT_LAPTOP = "2060"


def senses_layouts(req: Dict[str, object], row: Dict[str, object], core: Machine,
                   where: Dict[str, object]) -> List[Dict[str, object]]:
    """Where the senses' encoders could run for the brain of ``row`` held in ``core``'s RAM, each
    with what a moment and a night window then take (``speed.estimate_for`` and
    ``speed.senses_cost``): on its CPU; their host on the brain's own card (its layers then have
    that much less of it: they stream more); on another machine's card (as placed, else a laptop's
    RTX 2060 on the home network); and the standby while that machine is away
    (``standby_cost_for``). Estimates, for ``./hbp fit``'s lines and docs/first-deployment.md."""
    from .. import machines as plans
    from . import speed

    cfg, trainable, path = row.get("_cfg"), float(row["trainable"]), str(where.get("path") or "")
    if cfg is None or getattr(cfg, "senses", "grown") != "pretrained":
        return []
    cpu = core.cpu or {"cores": 4, "ghz": 2.5, "flops_per_cycle": 32}
    card = dict(where.get("card") or {}) or None
    placed = dict(where.get("senses") or {})

    def entry(label: str, brain_card, sites, senses_cpu, senses_card, live_ms=None, standby=False):
        known = speed.estimate_for(row["preset"], cfg, path, cpu, brain_card, trainable)
        if known is None:
            return None
        cost = (standby_cost_for(row["preset"], cfg, {"standby": placed.get("standby")}, trainable) if standby else
                senses_cost_for(cfg, {"live_ms": live_ms}, sites=sites, cpu=senses_cpu, card=senses_card))
        known = speed.with_senses(known, cost)
        return {"label": label, "moment": round(known.moment, 3), "night_window": round(known.night_window, 3),
                "night_windows": known.night_windows(), "late": bool((cost or {}).get("late")),
                "senses_seconds": (cost or {}).get("seconds"), "words": (cost or {}).get("words", ""),
                "real_time": known.real_time}

    out = [entry(f"on {core.name}'s CPU", card, {"vision": "cpu", "hearing": "cpu"}, cpu, None)]
    if card:
        precision = plans.inference_precision(_capability(card.get("capability") or None) or (7, 0))
        host = plans.CUDA_CONTEXT_GB + sum(plans.frozen_gb(str(name), precision=precision) for name in (
            getattr(cfg, "vision_encoder", ""), getattr(cfg, "hearing_encoder", ""),
            getattr(cfg, "speaker_encoder", "")) if name)
        less = dict(card, memory=max(float(card["memory"]) - host * GB, 0.0))
        out.append(entry(f"their host on the brain's card ({_short(card['name'])}; its layers {host:.1f} GB less "
                         f"of it)", less, {"vision": "brain_card", "hearing": "brain_card"}, cpu, card))
    where = str((placed.get("sites") or {}).get("vision", ""))
    if where.startswith("other") or where == "card":
        other = placed.get("card")
        out.append(entry(f"as placed: on {placed.get('machine')}" + (f"'s {_short(other['name'])}" if other else ""),
                         card, placed["sites"], placed.get("cpu"), other, placed.get("live_ms")))
    else:
        label, gib, capability = CARDS[LAYOUT_LAPTOP]
        laptop = _card_info(Card(label, gib * GIB, capability))
        out.append(entry(f"on another machine's card (a laptop's {_short(label)}, wired)", card,
                         {"vision": "other", "hearing": "other"}, None, laptop))
    if placed.get("standby", {}).get("on") and where != "card":
        out.append(entry("that machine away: the life's standby", card, {}, cpu, None, standby=True))
    return [e for e in out if e]


def path_summary(sized: Dict[str, object], path: str) -> Dict[str, object]:
    """One way of holding the brain, in brief: its recommended brain (preset, size, whether it
    understands language, seconds a moment), the largest that fits, and the largest that lives
    there by day and understands language (its nights however they train)."""
    rows = {r["preset"]: r for r in sized.get("rows") or []}
    best = rows.get(sized.get("recommended") or "")
    speaking = [r for r in rows.values() if r["lives"] and r["language"] and r["night"]["mode"] != "rest"]
    most = max(speaking, key=lambda r: r["trainable"], default=None)

    def brief(row):
        if not row:
            return None
        pace = (row.get("speed") or {}).get("moment")
        return {"preset": row["preset"], "trainable_b": row["trainable_b"], "language": row["language"],
                "language_words": row["language_words"], "fits": row["fits"], "night": _night_words(row),
                "moment": round(float(pace), 3) if pace is not None else None, "moved": list(row.get("moved") or [])}

    return {"path": path, "recommended": brief(best), "largest": sized.get("largest"),
            "most_language": brief(most), "language_fits": bool(sized.get("language_fits"))}


def path_pick(sized: Dict[str, object]) -> Optional[Dict[str, object]]:
    """The brain a way of holding it offers (``path_summary``'s form): its recommended brain where
    that understands language; else the largest that understands language and lives there by day,
    its nights training it in turn (the owner's "keep it whole, train less": language over a brain
    grown from nothing); else its recommended brain, grown; None where nothing fits."""
    summary = path_summary(sized, "")
    best, most = summary["recommended"], summary["most_language"]
    if best is not None and best["language"]:
        return best
    return most or best


def choose_path(ways: Dict[str, Dict[str, object]]) -> Tuple[str, str]:
    """Which way of holding the brain fit recommends, of ``ways`` (each a ``sizes`` answer, by path:
    ``card``, ``offload``), and why in words, by the brain each offers (``path_pick``): one that
    understands language over one grown from nothing (a brain grown from nothing learns words, not
    language), then one whose nights train it whole over one whose nights train it in turn, then the
    faster (seconds a moment, its senses counted); a way with nothing is never chosen over one that
    has. Pure."""
    def rank(item):
        path, sized = item
        pick = path_pick(sized)
        moment = (pick or {}).get("moment")
        return (pick is not None, bool(pick and pick["language"]), bool(pick and pick["fits"]),
                -(moment if moment is not None else float("inf")), path == "card")

    ranked = sorted(ways.items(), key=rank, reverse=True)
    chosen, other = ranked[0][0], (ranked[1] if len(ranked) > 1 else None)
    mine = path_pick(ways[chosen])
    theirs = path_pick(other[1]) if other else None
    words = PATH_WORDS
    there = words.get(other[0], other[0]) if other else ""
    if mine is None:
        return chosen, "nothing fits either way"
    if theirs is None:
        return chosen, f"{words[chosen]}: {mine['preset']} fits; {there}, nothing fits whole"
    if mine["language"] and not theirs["language"]:
        trains = "" if mine["fits"] else f" (its nights train it in turn: {mine['night']})"
        return chosen, (f"{words[chosen]}: {mine['preset']} understands language{trains}; {there} holds only "
                        f"{theirs['preset']}, grown from nothing")
    if mine["fits"] and not theirs["fits"]:
        return chosen, (f"{words[chosen]}: {mine['preset']} trains whole every night; {there}, "
                        f"{theirs['preset']}'s nights train it in turn")

    def pace(moment):
        return f"~{moment:.2f} s a moment" if moment is not None else "speed not known"

    return chosen, (f"{words[chosen]}: {mine['preset']} at {pace(mine['moment'])}, faster than "
                    f"{there}'s {theirs['preset']} at {pace(theirs['moment'])}")


#: The ways of holding the brain, in words (``choose_path``).
PATH_WORDS = {"card": "resident on its card", "offload": "in RAM, its heaviest layers on its card",
              "cpu": "in RAM, on the CPU alone", "spark": "on the Spark", "trip": "on the rented machine"}


def _sizes_on(req: Dict[str, object], checkpoint=None) -> Dict[str, object]:
    """``sizes`` for one way of holding the brain (``req``'s path)."""
    if not req.get("core"):
        return {"rows": [], "largest": None, "recommended": None, "grown": None, "brain": None,
                "language_fits": False, "smallest_language": None}
    core = Machine.from_dict(req["core"])
    shards = list(req.get("shards") or [])
    roles = list(req.get("on_core") or [])
    optimizer = str(req.get("optimizer") or "8bit")
    life_copy = not req.get("trip")
    path = str(req.get("path") or "")
    host = path in ("offload", "cpu")
    if host:
        optimizer = "plain"                 # the 8-bit optimizers are GPU kernels: AdamW in RAM
    where = _where(req)
    rows = []
    for name in presets(core.kind, host):
        cfg = new_life(name, str(req.get("modalities") or ""))
        # Before a size is rejected, the parts beside it move off its card or are left out (``relieved``).
        rows.append(relieved(cfg, name, core, shards, req, where, optimizer, life_copy))
    fitting = [r for r in rows if r["fits"]]
    largest = max(fitting, key=lambda r: r["trainable"], default=None)
    # Recommended: the largest that fits whole and understands language (any that fits, when
    # none does). Fitting keeps the machine's own headroom (on the Spark the system, the other
    # containers, the runtime and the page cache, and the allocator's slack); when its night
    # has less than ``MARGIN`` to spare beyond that, the largest with that room is named too.
    pool = [r for r in fitting if r["language"]] or fitting
    recommended = max(pool, key=lambda r: r["trainable"], default=None)
    in_turn = False
    if recommended is None or not recommended["language"]:
        # Language over a brain grown from nothing (the owner's "keep it whole, train less"): the largest that
        # understands language, lives here by day, and whose nights train it in turn (``path_pick``).
        speaking = [r for r in rows if r["lives"] and r["language"] and r["night"]["mode"] != "rest"]
        if speaking:
            recommended, in_turn = max(speaking, key=lambda r: r["trainable"]), True
    if recommended is None:
        # Nothing fits whole: the largest that lives here by day, its nights training some of it, else resting
        # (language first): what a new life here is made as, said plainly with how its nights go.
        alive = [r for r in rows if r["lives"] and r["night"]["mode"] != "rest"] or [r for r in rows if r["lives"]]
        pool = [r for r in alive if r["language"]] or alive
        recommended = max(pool, key=lambda r: r["trainable"], default=None)
        in_turn = recommended is not None
    roomier = None
    if recommended is not None and not recommended["headroom"] and not in_turn:
        roomier = max((r for r in pool if r["headroom"]), key=lambda r: r["trainable"], default=None)
    grown = _grown(largest, memory_filling=False) if largest is not None else None
    speaking = [r for r in rows if r["language"]]
    smallest = min(speaking, key=lambda r: r["trainable"], default=None)
    language_fits = any(r["language"] for r in fitting)
    brain = living(checkpoint, core, shards, where["roles"] if host else roles, optimizer, life_copy,
                   where=where) if checkpoint else None
    more = _more_ram(req, rows, where) if host else None
    learning = _learning(req, rows, core, where) if host else None
    # Where its senses could run, for the brain this way offers (``path_pick``: the recommended one, or
    # the largest that understands language and lives here, its nights training it in turn).
    living_language = [r for r in rows if r["lives"] and r["language"] and r["night"]["mode"] != "rest"]
    offered = recommended if recommended is not None and recommended["language"] else \
        (max(living_language, key=lambda r: r["trainable"], default=None) or recommended)
    layouts = senses_layouts(req, offered, core, where) if host and offered else None
    # Across every card of these machines (brain/growth/cards.py): the brain recommended, the largest,
    # and the Spark's own sizes, each where it could train whole spread over them.
    wanted_spans = [r for r in rows if r["preset"] in {(recommended or {}).get("preset"), (largest or {}).get("preset"),
                                                         "spark-max", "spark-donor"}]
    spans = [entry for entry in (_span(req, r) for r in wanted_spans) if entry is not None]
    nxt = None
    if largest is not None and grown is None:
        from .need import next_step

        budget = largest["_budget"]
        nxt = next_step(budget, float(getattr(budget, "layer_cost", 0.0) or 0.0))
    return {"rows": [_public(r) for r in rows], "largest": largest["preset"] if largest else None,
            "moved": list((recommended or {}).get("moved") or []),
            "spans": spans, "next": nxt, "link": req.get("link") or "",
            "path": path, "more_ram": more, "learning": learning, "senses_layouts": layouts,
            "recommended": recommended["preset"] if recommended else None, "recommended_in_turn": in_turn,
            "recommended_roomy": bool(recommended and recommended["headroom"]),
            "roomier": roomier["preset"] if roomier else None,
            "grown": grown, "brain": brain, "language_fits": language_fits,
            "smallest_language": None if language_fits else _public(smallest), "optimizer": _optimizer(optimizer)}


def _card_dict(card: Card) -> Dict[str, object]:
    """A card as a speed estimate reads it: its name, memory, capability and published fp32 TFLOPS."""
    return _card_info(card)


def _where(req: Dict[str, object]) -> Dict[str, object]:
    """``_count``'s keywords for the request's core: its path, the brain's card on the offload
    path, the parts on its CPU and (as ``roles``) the parts on the machine at all."""
    card = req.get("brain_card") or None
    if card:
        capability = _capability(card.get("capability") or None)
        card = _card_dict(Card(str(card.get("name") or "GPU"), float(card.get("memory") or 0.0), capability))
    return {"path": str(req.get("path") or ""), "card": card, "on_cpu": list(req.get("on_cpu") or []),
            "roles": list(req.get("host_roles") or []), "senses": dict(req.get("senses") or {})}


#: The rented card the learning speeds compare with, when no other is named (``--with cloud:...``
#: makes the whole life go there: its own speeds are in its table).
EXAMPLE_CLOUD = "h100-80gb"


def _learning(req: Dict[str, object], rows: Sequence[Dict[str, object]], core: Machine,
              where: Dict[str, object]) -> List[Dict[str, object]]:
    """How fast each brain that understands language and lives here learns, on each path there
    is: the CPU alone, its card (offload), its card and the world's by night (two cards), and a
    rented GPU (``EXAMPLE_CLOUD``): hours of world time lived an hour by day and in its infancy,
    and windows its nights train an hour (``speed.learning``), each with how it was had."""
    from . import speed

    cpu = core.cpu or {"cores": 4, "ghz": 2.5, "flops_per_cycle": 32}
    card = where.get("card")
    night = list(req.get("night_cards") or [])
    rented = CARDS[EXAMPLE_CLOUD]
    rented_card = _card_info(Card(rented[0], rented[1] * GIB, rented[2]))
    out = []
    for row in rows:
        if not (row["language"] and row["lives"]):
            continue
        cfg, trainable = row.get("_cfg"), float(row["trainable"])
        here = senses_cost_for(cfg, where.get("senses"))          # its senses where they run, at home
        away = senses_cost_for(cfg, None, sites={"vision": "brain_card", "hearing": "brain_card"}, card=rented_card)
        paths = [("the CPU alone", speed.estimate_for(row["preset"], cfg, "cpu", cpu, None, trainable), "cpu")]
        if card:
            paths.append((f"offload: {_short(card['name'])}", speed.estimate_for(row["preset"], cfg, "offload", cpu, card,
                                                                         trainable), "offload"))
        if card and night:
            cards = [card] + [_card_dict(Card(c["name"], float(c["memory"]), _capability(c.get("capability") or None)))
                              for c in night]
            both = {"name": " + ".join(_short(c["name"]) for c in cards), "memory": sum(float(c["memory"]) for c in cards),
                    # The cards compute in turn, each its share of the layers: by memory.
                    "tflops": sum(float(c["tflops"]) * float(c["memory"]) for c in cards)
                    / max(sum(float(c["memory"]) for c in cards), 1.0)}
            paths.append((f"offload, by night: {both['name']}",
                          speed.estimate_for(row["preset"], cfg, "offload", cpu, both, trainable), "offload"))
        paths = [(label, speed.with_senses(s, here), kind) for label, s, kind in paths]
        paths.append((f"a rented {rented[0]} (a trip)",
                      speed.with_senses(speed.gpu_estimate(row["preset"], cfg, trainable, speed.bf16_tflops(rented[0]),
                                                           "trip"), away), "gpu"))
        out.append({"preset": row["preset"], "paths": [dict(speed.learning(s, kind), label=label)
                                                       for label, s, kind in paths if s is not None]})
    return out


def _short(name: str) -> str:
    """A card's name without its maker's line ("GeForce GTX 1080" -> "GTX 1080")."""
    return str(name).replace("NVIDIA ", "").replace("GeForce ", "")


#: What ``_more_ram`` tries: the core's RAM times each of these.
MORE_RAM = (2.0,)


def _more_ram(req: Dict[str, object], rows: Sequence[Dict[str, object]], where: Dict[str, object]
              ) -> List[Dict[str, object]]:
    """Where the brain lives in RAM: the largest brain that would fit with more of it (the
    core's memory times each of ``MORE_RAM``), counted again for the presets that do not fit
    now, with its estimated speed: what adding memory (not cards) buys."""
    core = Machine.from_dict(req["core"])
    out = []
    for factor in MORE_RAM:
        bigger = Machine.from_dict(dict(req["core"], memory=core.memory * factor))
        best = None
        for row in rows:
            if row["fits"]:
                continue
            counted = _count(new_life(row["preset"], str(req.get("modalities") or "")), row["preset"], bigger,
                             [], where["roles"], "plain", not req.get("trip"), path=where["path"],
                             card=where["card"], on_cpu=where["on_cpu"])
            if counted["fits"] and (best is None or counted["trainable"] > best["trainable"]):
                best = _public(counted)
        out.append({"ram_gb": round(bigger.memory / GIB), "largest": best})
    return out


# ------------------------------------------------------------------ saying it
def _night_words(row: Dict[str, object]) -> str:
    """How a row's night trains, in a few words."""
    night = row["night"]
    if night["mode"] == "partial":
        language = (f" and {len(night['language'])} of its {night['language_total']} language layers"
                    if night.get("language_total") else "")
        every = max(int(night.get("every") or 0), int(night.get("language_every") or 0))
        return (f"{len(night['layers'])} of its {night['total']} layers{language} a night, all in {every}"
                + (", the advisor yielding" if night.get("advisor_yields") else ""))
    if night.get("advisor_yields"):
        return "whole, the advisor yielding"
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
        where = "RAM" if sized.get("path") in ("offload", "cpu") else "card"
        out.append(f"  beside the brain in {core}'s {where}: {beside}")
    if (result.get("placement") or {}).get("unplaced"):
        out.append("  (the parts not placed above are not counted)")
    host = sized.get("path") in ("offload", "cpu")
    paced = host or any(r.get("speed") for r in rows)
    if host:
        out.append(f"  (in its RAM: fp32 weights, plain AdamW; speed {sized.get('path')}: s a moment against the "
                   f"0.2 s a tick of the world has, its senses' encoders counted where they run, 2 s windows a "
                   f"{NIGHT_HOURS:.0f} h night trains; estimates until ./hbp fit --measure)")
    out.append(f"  {'preset':<12} {'size':>6}  {'understands language':<30} {'day':>5} {'night':>6}  "
               f"{'fits':<5} its nights" + (f"{'':<13}{'s/moment':>9} {'windows/night':>13}" if paced else ""))
    marks: Dict[str, List[str]] = {}
    for key, word in (("largest", "largest that fits"), ("recommended", "recommended")):
        if sized.get(key):
            marks.setdefault(sized[key], []).append(word)
    for row in rows:
        fits = "yes" if row["fits"] else ("day" if row["lives"] else "no")
        mark = f"   <- {', '.join(marks[row['preset']])}" if row["preset"] in marks else ""
        day = "-" if trip else f"{row['day_gb']:.0f}"
        pace = ""
        if paced:
            speed = row.get("speed") or {}
            pace = (f"{speed['moment']:>9.2f} {speed['night_windows']:>13,}" if speed else f"{'-':>9} {'-':>13}")
            pace = f"{'':<{max(25 - len(_night_words(row)), 1)}}{pace}"
        out.append(f"  {row['preset']:<12} {row['trainable_b']:>5.2f}B  {row['language_words']:<30} "
                   f"{day:>5} {row['night_gb']:>6.0f}  {fits:<5} {_night_words(row)}{pace}{mark}")
    grown = sized.get("grown")
    if grown:
        out.append(f"  {'grown':<12} {grown['trainable_b']:>5.2f}B  {grown['language_words']:<30} "
                   f"{'':>5} {'':>6}  {'':<5} {grown['from']} grown on these machines (./hbp grow, and its "
                   f"nights where it needs it): {grown['layers']} layers x {grown['hidden']:,} units")
        out.append("  (no size cap: it grows while these machines hold it; next: another card, more memory or "
                   "another machine raises it, and it resumes by itself)")
    elif sized.get("next"):
        out.append(f"  full on these machines: {sized['next']}")
    out.append("  fits: yes (by day and whole at night); day (it lives by day, its nights train part of it or rest);"
               " no")
    spans = sized.get("spans") or []
    if spans:
        from . import cards as spanning

        link = spanning.LINKS.get(str(sized.get("link") or ""), (0, 0, ""))[2]
        out.append("  Across every card of these machines (brain/growth/stages.py; the whole brain cut: every stack "
                   "in layers by each card's speed within its memory, every region whole on a card (those the life "
                   "reaches directly on its own machine), a machine's own cards before the network"
                   + (f"; between machines: {link}" if link else "") + "):")
        for entry in spans:
            out.extend(spanning.span_lines(entry))
        out.append("  (more cards make the brain bigger, not a moment faster: a moment passes the stages in turn; at "
                   "night rows in flight keep every card busy. Estimates: nothing here has run on several GPUs)")
    out.extend(path_lines(sized))
    return out


def path_lines(sized: Dict[str, object]) -> List[str]:
    """Where both ways of holding the brain were counted (``sizes``' ``paths``): the one fit
    recommends and why, and what the other holds, each its recommended brain and how fast."""
    paths = sized.get("paths") or {}
    if len(paths) < 2:
        return []
    chosen = sized.get("chosen_path")
    out = [f"  Counted both ways: {PATH_WORDS.get(chosen, chosen)} is recommended ({sized.get('path_why')})."]

    def pace(row):
        return f", ~{row['moment']:.2f} s a moment" if row and row.get("moment") is not None else ""

    for path, summary in paths.items():
        if path == chosen:
            continue
        best, most = summary.get("recommended"), summary.get("most_language")
        said = (f"{best['preset']} ({best['trainable_b']:.2f}B; understands language: {best['language_words']}"
                f"{pace(best)})" if best else "nothing whole")
        more = (f"; it lives there by day understanding more: {most['preset']} ({most['trainable_b']:.2f}B{pace(most)}; "
                f"its nights {most['night']})" if most and (not best or most["preset"] != best["preset"]) else "")
        how = ("./hbp fit --apply --path offload --preset PRESET chooses it" if path == "offload" else
               "the console's move of the brain (mode resident) chooses it")
        out.append(f"  {PATH_WORDS.get(path, path)[0].upper()}{PATH_WORDS.get(path, path)[1:]}, it would be "
                   f"{said}{more}: {how}.")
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
    held = f", {PATH_WORDS[sized['chosen_path']]}" if sized.get("chosen_path") in PATH_WORDS else ""
    if best and sized.get("recommended_in_turn"):
        nights = ("its nights rest here: not one layer fits beside it" if best["night"]["mode"] == "rest" else
                  f"its nights train {_night_words(best)}")
        why = ("nothing that understands language trains whole here every night, and a brain grown from nothing "
               "does not understand it" if best["language"] else "no brain fits here whole")
        out.append(f"Recommended: {best['preset']}{held} ({best['trainable_b']:.2f}B trainable; understands language: "
                   f"{best['language_words']}): it lives here by day, and {nights}: {why}. It is never cut down; "
                   f"more memory trains more of it a night.")
    elif best:
        out.append(f"Recommended: {best['preset']}{held} ({best['trainable_b']:.2f}B trainable; understands language: "
                   f"{best['language_words']}): {_spare(best)}"
                   + ("." if sized.get("recommended_roomy") else
                      ": at the edge of the estimates. If the machine measures more, its nights train part of "
                      "its workspace in turn, and nothing is lost."))
    if best and best.get("moved"):
        out.append(f"For {best['preset']} to fit here: " + "; ".join(moved_words(best["moved"])) + ".")
    if roomier:
        out.append(f"With room to spare: {roomier['preset']} ({roomier['trainable_b']:.2f}B; "
                   f"{roomier['language_words']}): {_spare(roomier)} (./hbp fit --apply --preset "
                   f"{roomier['preset']} sets it).")
    if largest and largest is not best:
        out.append(f"The largest that fits is {largest['preset']} ({largest['trainable_b']:.2f}B; "
                   f"{largest['language_words']}): {_spare(largest)}.")
    speaking = [r for r in rows.values() if r["lives"] and r["language"]]
    if not sized.get("language_fits") and not (best and best["language"]) and speaking:
        # One understands language and lives here by day (beside it what was moved), its nights resting: said,
        # never "nothing that understands language fits" (docs/local-test-report.md, issue 5).
        most = max(speaking, key=lambda r: r["trainable"])
        out.append(f"Understands language and lives here by day: {most['preset']} ({most['trainable_b']:.2f}B: "
                   f"{most['language_words']}), {most['day_gb']:.0f} GB by day of {most['device_gb']:.0f}; its nights "
                   + ("rest here: not one layer fits beside it" if most["night"]["mode"] == "rest" else
                      f"train {_night_words(most)}")
                   + (f"; for it: {'; '.join(moved_words(most['moved']))}" if most.get("moved") else "")
                   + f" (./hbp fit --apply --preset {most['preset']} sets it).")
    elif not sized.get("language_fits") and not (best and best["language"]):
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
        least = min(rows.values(), key=lambda r: (r["day_gb"], r["trainable"]), default=None)
        out.append("No preset lives on these machines." + (
            f" The one that needs least, {least['preset']} ({least['trainable_b']:.2f}B), needs {least['day_gb']:.0f} "
            f"GB by day here, of {least['device_gb']:.0f}"
            + (f", even with {'; '.join(moved_words(least['moved']))}" if least.get("moved") else "")
            + ": more memory, or another machine (./hbp fit --with NAME=SPEC says what it would hold)."
            if least else ""))
    out.extend(_pace_lines(sized, best))
    return out


def moved_words(moved: Sequence[Dict[str, object]]) -> List[str]:
    """What a brain's count moved for it to fit (``relieved``), a phrase each, with why."""
    out = []
    for move in moved:
        what = ROLE_WORDS.get(str(move.get("part")), str(move.get("part"))).split(" (")[0]
        why = str(move.get("why") or "")
        if move.get("because") == "grown":
            out.append(f"no {what.replace('the ', '', 1)}: its senses are grown")
        elif move.get("to") == "cpu":
            out.append(f"{what} on the machine's CPU, {why.rsplit('instead, ', 1)[-1]}")
        else:
            place = "RAM" if move.get("because") == "ram" else "card"
            out.append(f"{what} left out (no room in the {place}): {why.split(': ', 1)[-1]}")
    return out


#: The night's hours, as the speeds count them (brain/growth/speed.py).
NIGHT_HOURS = 4.0


def layout_lines(layouts: Sequence[Dict[str, object]], preset: str) -> List[str]:
    """Where the senses could run for ``preset`` and what a moment and a night take then
    (``senses_layouts``), a line each."""
    if not layouts:
        return []
    out = [f"Its senses, wherever they run ({preset}: s a moment, windows a {NIGHT_HOURS:.0f} h night; estimates):"]
    for layout in layouts:
        out.append(f"  {layout['label']}: ~{layout['moment']:.2f} s a moment"
                   + (" (real time)" if layout.get("real_time") else "")
                   + f", {layout['night_windows']:,} windows a night"
                   + ("; its sight and sound after their deadline, each moment perceiving what came last"
                      if layout.get("late") else ""))
    return out


def learning_lines(learning: Sequence[Dict[str, object]]) -> List[str]:
    """How fast each brain learns on each path, a line a path: hours of world time it lives an
    hour by day (at most one: real time) and in its accelerated infancy, and 2 s windows its
    nights train an hour; estimated or measured."""
    if not learning:
        return []
    out = ["How fast it learns (hours of world time lived an hour, by day and in its infancy; windows "
           "a night trains an hour):"]
    for brain in learning:
        out.append(f"  {brain['preset']}:")
        for p in brain["paths"]:
            out.append(f"    {p['label']:<38} day {p['day']:>5.2f}  infancy {p['infancy']:>6.2f}  "
                       f"night {p['night']:>7,}  [{p['how']}]")
    return out


def _pace_lines(sized: Dict[str, object], best: Optional[Dict[str, object]]) -> List[str]:
    """Where the brain lives in RAM: how the recommended brain keeps up with time (a moment
    against the 0.2 s a tick has; the world in lockstep when slower: ``brain.compute``), how
    much of its day a night trains, the fastest brain that still understands language, what
    more RAM would hold, and the training trip."""
    if sized.get("path") not in ("offload", "cpu") or not best or not best.get("speed"):
        return []
    from .. import compute

    speed = best["speed"]
    senses = speed.get("senses") or {}
    out = [f"By day: {best['preset']} lives a moment in ~{speed['moment']:.2f} s ({speed['how']})"
           + (f": its brain ~{speed['brain_moment']:.2f} s, its senses' encoders ~{senses['seconds']:.2f} s "
              f"({senses['words']}){', their sight and sound late' if senses.get('late') else ''}"
              if senses and speed.get("brain_moment") else "")
           + "; real time needs 0.2 s (a tick of the world, five a second)."]
    if speed.get("day_every"):
        # Day learning (brain/day_learning.py): its step in two stages, each in a tick's spare time.
        spare = speed["moment"] + speed["day_stage"] <= 0.2
        out.append(f"  Day learning (the cerebellum's predictor and the striatum's critic, --day-learning): a step "
                   f"every {speed['day_every']} moments, ~{speed['day_step'] * 1000:.0f} ms on its CPU in two stages, "
                   f"~{speed['day_per_moment'] * 1000:.1f} ms a moment on average; "
                   + ("each stage in the time a tick has to spare, so still real time." if spare else
                      f"a tick with a stage in it takes ~{speed['tick']:.2f} s at most (the world waits no longer)."))
    if not speed["real_time"]:
        slower = (f"about {speed['slowdown']:.0f}x slower than real time" if speed["slowdown"] >= 1.5 else
                  "a little slower than real time")
        out.append(f"  So {compute.LOCKSTEP_WORDS}: {slower}. ./hbp setup runs the world so (--pace lockstep), "
                   f"and the life with --lockstep.")
    out.append(f"By night: ~{speed['night_window']:.1f} s a 2 s window: ~{speed['night_windows']:,} windows a "
               f"{NIGHT_HOURS:.0f} h night ({speed['day_seconds_relived'] / 60:.0f} min of its day relived and "
               f"learned from); the rest of a day is kept and relived on later nights or a training trip.")
    rows = [r for r in sized.get("rows") or [] if r["fits"] and r["language"] and r.get("speed")]
    fastest = min(rows, key=lambda r: r["speed"]["moment"], default=None)
    living = [r for r in sized.get("rows") or [] if r["lives"] and r["language"] and r.get("speed")
              and r["trainable"] > best["trainable"] and r["night"]["mode"] != "rest"]
    more = max(living, key=lambda r: r["trainable"], default=None)
    if more:
        pace = more["speed"]
        keeps = ("real time" if pace.get("real_time") else
                 f"about {pace['slowdown']:.0f}x slower than real time" if pace["slowdown"] >= 1.5 else
                 "a little slower than real time")
        out.append(f"Understands more: {more['preset']} ({more['trainable_b']:.2f}B: {more['language_words']}), "
                   f"~{pace['moment']:.2f} s a moment ({keeps}); its nights here: {_night_words(more)}. A donor is "
                   f"chosen once, at birth (./hbp fit --apply --preset {more['preset']} sets it).")
    if fastest and fastest["preset"] != best["preset"]:
        out.append(f"Faster, still understanding language: {fastest['preset']} ({fastest['trainable_b']:.2f}B: "
                   f"{fastest['language_words']}), ~{fastest['speed']['moment']:.2f} s a moment, "
                   f"~{fastest['speed']['night_windows']:,} windows a night; it understands less (a smaller "
                   f"donor), and a donor is chosen once, at birth.")
    for more in sized.get("more_ram") or []:
        big = more.get("largest")
        if big:
            pace = f", ~{big['speed']['moment']:.2f} s a moment" if big.get("speed") else ""
            out.append(f"With {more['ram_gb']} GB of RAM: up to {big['preset']} ({big['trainable_b']:.2f}B{pace}).")
        else:
            out.append(f"With {more['ram_gb']} GB of RAM: no larger preset (the one recommended is already the "
                       f"largest that fits, or none larger does).")
    out.extend(layout_lines(sized.get("senses_layouts") or [], best["preset"]))
    out.extend(learning_lines(sized.get("learning") or []))
    out.append("Training stretches: a trip takes the whole life to a rented GPU and brings it home (./hbp trip; "
               "./hbp fit --with cloud:h100-80gb shows its sizes there); a newborn's infancy too (./hbp trip out "
               "--infancy, docs/trips.md).")
    out.append("These speeds are estimates from a reference CPU: ./hbp fit --measure times them on this machine.")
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
        out.append(f"  its nights: {night['words']} tonight; every layer trains once in {night['every']} nights"
                   + (f" (its language's in {night['language_every']})" if night.get("language_total") else "")
                   + ", the others frozen (their optimizer moments kept on disk)"
                   + (f", at {night['rows']} rows a step" if night.get("rows") else ""))
    elif night["mode"] == "rest":
        out.append("  its nights: it rests: nothing trains until the hardware is back")
    else:
        out.append(f"  its nights: {night['words']}")
    out.append(f"    ({night['reason']})")
    if night.get("advisor_yields"):
        out.append("  its advisor yields its memory on these nights: after the evening's last consults it lets "
                   "its model go, consults say it is asleep tonight, the night's teacher is the teacher host's "
                   "alone, and it is back before the being wakes")
    grow = brain.get("grow")
    if night["mode"] not in ("whole", "across"):
        out.append("  room to grow: none while its nights cannot train it whole (growth waits)")
    elif grow:
        out.append(f"  room to grow: to {grow['words']}, in {grow['steps']} steps (./hbp grow --plan shows it; "
                   f"./hbp grow asks for it)")
    else:
        out.append("  room to grow: none on these machines (no size caps it: their room does)")
    if not grow and brain.get("next"):
        out.append(f"  next: {brain['next']}; it resumes by itself when they are added")
    for line in brain.get("grown_regions") or []:
        out.append(f"  grown at night where it was needed: {line}")
    from .need import full_lines

    out.extend(f"  {line}" for line in full_lines(brain.get("full")))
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
    placement = Placement(**chosen_placement(result))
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


def chosen_placement(result: Dict[str, object], mode: str = "", preset: str = "") -> Dict[str, object]:
    """The placement of the way fit recommends holding the brain (``sizes``' ``chosen_path``), or of
    ``mode`` where the owner chose one (``offload``, ``cpu``: in RAM): ``result``'s own placement, or
    the alternative it carries for that way (``Placement.alternatives``), with the parts moved as the brain
    recommended (or ``preset``) needs them moved to fit (``moves_for``, ``relieve``). Pure."""
    placement = dict(result.get("placement") or {})
    wanted = mode or str((result.get("sizes") or {}).get("chosen_path") or "")
    others = placement.get("alternatives") or {}
    if wanted in ("cpu", "offload") and placement.get("path") not in ("cpu", "offload"):
        chosen = others.get(wanted) or others.get("offload") or others.get("cpu")
        if chosen:
            placement = dict(chosen)
    return relieve(placement, moves_for(result, placement, preset))


def moves_for(result: Dict[str, object], placement: Dict[str, object], preset: str = "") -> List[Dict[str, object]]:
    """What ``preset``'s count (the one recommended where none is named) moved to fit on ``placement``'s way
    (``relieved``): its row's ``moved`` where the sizes are that way's, else that way's summary's (``paths``);
    [] where it is not known."""
    sized = result.get("sizes") or {}
    preset = preset or str(sized.get("recommended") or "")
    if not preset:
        return []
    if str(placement.get("path") or "") == str(sized.get("path") or placement.get("path") or ""):
        row = next((r for r in sized.get("rows") or [] if r.get("preset") == preset), None)
        return list((row or {}).get("moved") or [])
    summary = (sized.get("paths") or {}).get(str(placement.get("path") or "")) or {}
    for key in ("recommended", "most_language"):
        brief = summary.get(key) or {}
        if brief.get("preset") == preset:
            return list(brief.get("moved") or [])
    return []


def dumps(result: Dict[str, object]) -> str:
    """``result`` as ``./hbp fit --json`` prints it: sorted keys, two-space indents."""
    return json.dumps(result, indent=2, sort_keys=True, default=str)
