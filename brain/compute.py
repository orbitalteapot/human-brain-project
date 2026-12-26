"""Where the life's brain computes, and what that asks of its settings.

Standard library only at import, so ``./hbp`` (any Python 3.9 on a host) reads the same
words and the same CPU as the life does; torch is imported only inside the functions the
life calls. Four **paths**:

==========  ===================================================================================
spark       the DGX Spark: one pool of memory its CPU and GPU share, bf16 (the presets' home)
card        a card that trains the brain itself: Ampere (8.0) or newer, bf16, the brain resident
offload     the machine's RAM holds the brain and the CPU trains it; a card older than that (a
            GTX 1080: no bf16, slow fp16) computes its heaviest layers in fp32, streamed to it
            layer by layer (``brain/offload.py``): the owner's "the parts that need to be fast
            on the GPU"
cpu         the machine's RAM and CPU alone, in fp32 (bf16 where the CPU computes in it:
            ``cpu_info``'s ``bf16``), plain AdamW (the 8-bit optimizers are GPU kernels)
==========  ===================================================================================

**Keeping up with time.** A tick of the world is 0.2 s of world time (``world.api``), and
each one the brain perceives a 2 s window and acts. On a CPU, or a CPU with an old card,
a brain that understands language thinks a moment in seconds, not in 0.2 s
(``brain/growth/speed.py`` measures it). The world then waits for it: the Godot world runs
in **lockstep** (``--pace lockstep``: a tick as soon as the being has acted) with the
house's clock still Oslo's (``--clock real``), and the life paces itself to at most one
tick a ``TICK_SECONDS`` (``--lockstep``), so the world never runs faster than the clock
either. What it perceives is then always the consequence of what it did: it lives every
moment of its world, slowly, and its days and nights are the house's. ``LOCKSTEP_WORDS``
says the same for ``./hbp fit``.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional

#: The paths, in the order ``./hbp fit`` prefers them where each is possible.
PATHS = ("spark", "card", "offload", "cpu")
#: Each path in words.
PATH_WORDS = {
    "spark": "the Spark's unified memory, in bf16",
    "card": "a card that trains it (Ampere or newer), in bf16",
    "offload": "RAM and the CPU, its heaviest layers computed on an old card in fp32 (brain/offload.py)",
    "cpu": "RAM and the CPU alone",
}
#: What the life does where it cannot keep up with real time, in words.
LOCKSTEP_WORDS = ("the world waits for it: the Godot world in lockstep (--pace lockstep), the house's clock "
                  "still Oslo's; it lives every moment, slowly, and never behind its world")
#: The CPU flags that mean bf16 arithmetic in hardware (AVX-512 BF16, AMX).
BF16_FLAGS = ("avx512_bf16", "amx_bf16")


def cpu_info(path: str = "/proc/cpuinfo", text: Optional[str] = None) -> Dict[str, object]:
    """This machine's CPU from ``/proc/cpuinfo`` (or ``text``): its ``model``, physical
    ``cores`` (cores a socket x sockets), logical ``threads``, nominal ``ghz`` (from the
    model's name, else the current MHz), the vector ``flags`` that matter (avx, avx2, fma,
    avx512f, avx512_bf16, amx_bf16), whether it computes in ``bf16``, and the fp32 FLOPs a
    core does a cycle at its widest (``flops_per_cycle``: 64 with AVX-512 and FMA, 32 with
    AVX2 and FMA, 16 with AVX, 8 otherwise). Empty where nothing can be read."""
    if text is None:
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                text = handle.read()
        except OSError:
            return {}
    model, mhz, flags = "", 0.0, set()
    sockets, per_socket, threads = set(), 0, 0
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "processor":
            threads += 1
        elif key == "model name" and not model:
            model = value
        elif key == "cpu MHz" and not mhz:
            try:
                mhz = float(value)
            except ValueError:
                pass
        elif key == "physical id":
            sockets.add(value)
        elif key == "cpu cores" and not per_socket:
            per_socket = int(value) if value.isdigit() else 0
        elif key == "flags" and not flags:
            flags = set(value.split())
    named = re.search(r"@\s*([\d.]+)\s*GHz", model)
    ghz = float(named.group(1)) if named else round(mhz / 1000.0, 2)
    cores = (per_socket * max(len(sockets), 1)) or threads or (os.cpu_count() or 1)
    wanted = ("avx", "avx2", "fma", "avx512f") + BF16_FLAGS
    have = sorted(f for f in wanted if f in flags)
    if "avx512f" in flags and "fma" in flags:
        width = 64
    elif "avx2" in flags and "fma" in flags:
        width = 32
    elif "avx" in flags:
        width = 16
    else:
        width = 8
    return {"model": model, "cores": int(cores), "threads": int(threads or cores), "ghz": ghz, "flags": have,
            "bf16": any(f in flags for f in BF16_FLAGS), "flops_per_cycle": width}


def cpu_words(info: Dict[str, object]) -> str:
    """A CPU in a few words: ``Intel Xeon E5-2697 v2 @ 2.70GHz, 12 cores (24 threads), AVX,
    no bf16``."""
    if not info:
        return "a CPU (not read)"
    flags = list(info.get("flags") or [])
    vector = ("AVX-512" if "avx512f" in flags else "AVX2" if "avx2" in flags else "AVX" if "avx" in flags
              else "no AVX")
    return (f"{info.get('model') or 'a CPU'}, {info.get('cores')} cores ({info.get('threads')} threads), {vector}, "
            + ("bf16" if info.get("bf16") else "no bf16"))


def cpu_dtype(info: Optional[Dict[str, object]] = None) -> str:
    """The weights' dtype a life on this CPU computes in: bf16 where the CPU has bf16
    arithmetic (AVX-512 BF16 or AMX), else fp32 (bf16 emulated would be several times slower)."""
    info = cpu_info() if info is None else info
    return "bf16" if info.get("bf16") else "fp32"


def parse(path: str) -> Dict[str, object]:
    """``--compute``'s value as ``{"path", "device", "devices"}``: ``auto`` (the device decides,
    as before), ``cpu``, ``offload`` (the first card), ``offload:cuda:N``, or several cards
    ``offload:cuda:0,cuda:1`` (by day the first; by night and in its infancy, while the world
    draws nothing, all of them: ``Offload.retarget``); ValueError for any other."""
    path = (path or "auto").strip().lower()
    if path in ("auto", "cpu"):
        return {"path": path, "device": "cpu" if path == "cpu" else "", "devices": []}
    if path == "offload" or path.startswith("offload:"):
        devices = [d.strip() for d in (path.partition(":")[2] or "cuda:0").split(",") if d.strip()]
        for device in devices:
            if not re.fullmatch(r"cuda(:\d+)?|cpu", device):
                raise ValueError(f"--compute {path}: offload:cuda:N[,cuda:M] (the cards' indices)")
        return {"path": "offload", "device": devices[0], "devices": devices}
    raise ValueError(f"--compute {path}: one of auto, cpu, offload, offload:cuda:N[,cuda:M]")


def adapt(cfg, path: str, info: Optional[Dict[str, object]] = None):
    """``cfg`` for a life on ``path``: on the CPU the weights in ``cpu_dtype`` and plain AdamW;
    on the offload path the masters in fp32 (they are what the CPU optimizer steps; the card
    computes in fp32 whatever they cross in) and plain AdamW; on a Spark or a card unchanged."""
    import dataclasses

    if path == "cpu":
        return dataclasses.replace(cfg, param_dtype=cpu_dtype(info), use_8bit_optimizer=False)
    if path == "offload":
        return dataclasses.replace(cfg, param_dtype="fp32", use_8bit_optimizer=False)
    return cfg


#: The life's setting (life.env, written by ./hbp from the placement plan: ``brain/placement.py``
#: ``life_memory_env``) naming what other parts of the life need of the cards the brain borrows
#: by night: ``cuda:1=6.0`` (GB; several joined by commas).
CARD_RESERVE_ENV = "HBP_CARD_RESERVE_GB"


def card_reserves(text: Optional[str] = None) -> Dict[str, float]:
    """``CARD_RESERVE_ENV``'s value (by default this process's) as bytes by card: ``{"cuda:1":
    6e9}``; what does not read is left out."""
    text = os.environ.get(CARD_RESERVE_ENV, "") if text is None else text
    out: Dict[str, float] = {}
    for item in (text or "").split(","):
        name, _, value = item.partition("=")
        try:
            out[name.strip()] = float(value) * 1e9
        except ValueError:
            continue
    return {k: v for k, v in out.items() if re.fullmatch(r"cuda(:\d+)?", k)}


def offload_for(path: Dict[str, object], every_card: bool = False, log=print, rows=None):
    """The ``brain.offload.Offload`` a life on the offload path uses: its first card (by day), or
    ``every_card`` it was given (by night, and in its infancy), for training steps of ``rows`` rows
    (its infancy's beings; None by day), never taking what other parts of the life declared they
    need of a card (``card_reserves``: the world's on the card it borrows by night). None on any
    other path, or when no card is seen (then it runs on the CPU, and says so); a card that is not
    there is left out."""
    if path.get("path") != "offload":
        return None
    import torch

    from .offload import Offload

    devices = [torch.device(d) for d in (path.get("devices") or [path["device"]])]
    if any(d.type == "cuda" for d in devices) and not torch.cuda.is_available():
        log(f"[compute] offload to {', '.join(map(str, devices))}: no card is seen here; the brain computes on "
            f"the CPU alone")
        return None
    seen = [d for d in devices if d.type != "cuda" or (d.index or 0) < torch.cuda.device_count()]
    if len(seen) < len(devices):
        log(f"[compute] offload: {len(devices) - len(seen)} of its cards not seen here; it uses the others")
    return Offload(seen if every_card else seen[:1], rows=rows, reserve=card_reserves()) if seen else None


def cards_of(path: Dict[str, object], every_card: bool) -> List[str]:
    """The cards an offload path uses by day (the first) or by night and in its infancy (all)."""
    devices = list(path.get("devices") or ([path["device"]] if path.get("device") else []))
    return devices if every_card else devices[:1]


def life_args(path: str, device: str = "") -> List[str]:
    """The life's options for a path (``./hbp``'s life.env): ``--device cpu`` and ``--compute``
    on the CPU and offload paths (``device``: its card, or its cards joined by commas); nothing
    on a Spark or a card (``--device auto`` decides)."""
    if path == "cpu":
        return ["--device", "cpu", "--compute", "cpu"]
    if path == "offload":
        return ["--device", "cpu", "--compute", f"offload:{device or 'cuda:0'}"]
    return []
