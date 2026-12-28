"""The region host: the process on an enrolled device that trains one of the senses.

    python -m brain.regionparallel host --join CODE --media /path/to/video \\
        [--speech /path/to/speech] [--coordinator HOST[:PORT]] [--device cuda]

Its owner starts it, with the join code ``python -m brain.distributed pair NAME`` gave
them, on a device that holds a copy of the corpus. It connects *out* to the training
coordinator's region port over TLS-PSK as that device (``brain/distributed``'s
transport; it accepts no connections), says what the device has — cores, memory,
GPUs, and a throughput it measures on its own GPU (or CPU) at start — and which corpora
it holds, and then does only what ``RegionRunner`` does: train the sense it is assigned,
reading that sense's frames from its own copy for the windows each step names — or,
as a feature server (``features.py``), serve the frozen encoders it is told to, encoding
the shards of windows it is sent and returning their features: forward only, stateless,
any number of hosts at once.

A dropped connection is retried with backoff; the sense it holds is kept across the
reconnect, and its hello says at which step, so a coordinator still at that step
carries on with no state sent. At every checkpoint it writes its sense to
``<workdir>/region-<sense>.pt`` and sends the same state to be assembled into the
coordinator's ``brain.pt``.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

import torch

from ..config import Config
from ..distributed.devices import JoinCode, parse_address
from ..distributed.transport import DEFAULT_MAX_BODY, connect, require_psk
from ..regions import senses
from . import wire
from .corpus import MediaReader, SpeechReader, describe_corpus
from .handles import PROTOCOL
from .runner import RegionError, RegionRunner
from .server import DEFAULT_REGION_PORT


def measure_throughput(device: torch.device, dtype: torch.dtype = torch.float32,
                       size: int = 1024, seconds: float = 0.3) -> float:
    """Sustained matmul TFLOPS on ``device`` in ``dtype``: what placement compares."""
    if device.type == "cpu":
        size = min(size, 512)
        dtype = torch.float32
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)
    torch.matmul(a, b)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    count, started = 0, time.perf_counter()
    while time.perf_counter() - started < seconds:
        torch.matmul(a, b)
        count += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return round(2 * size ** 3 * count / elapsed / 1e12, 4)


def _config(data: dict) -> Config:
    import dataclasses

    fields = {f.name for f in dataclasses.fields(Config)}
    return Config(**{k: v for k, v in data.items() if k in fields})


class RegionHost:
    """The region host (the module docstring): connects out to the coordinator's region
    port as the device of ``join`` and trains the sense it is assigned, or serves frozen
    encoders. ``media`` and ``speech`` are this device's corpus copies; ``coordinator``
    defaults to the join code's host on the region port. ``heartbeat`` is the seconds
    between its heartbeats and ``backoff`` the shortest and longest wait before
    reconnecting. It measures the device (and its throughput) when built."""

    def __init__(self, join: Union[str, JoinCode], *, media: Optional[Path] = None,
                 speech: Optional[Path] = None,
                 coordinator: Optional[Union[str, Tuple[str, int]]] = None,
                 device: Optional[str] = None, workdir: Optional[Path] = None,
                 heartbeat: float = 1.0, backoff: Tuple[float, float] = (1.0, 30.0),
                 max_body: int = DEFAULT_MAX_BODY, gpu_probe: bool = True,
                 log: Callable[[str], None] = print):
        require_psk()
        self.join = JoinCode.decode(join) if isinstance(join, str) else join
        if coordinator is None:
            host, _ = parse_address(self.join.address)
            coordinator = (host, DEFAULT_REGION_PORT)
        elif isinstance(coordinator, str):
            coordinator = parse_address(coordinator, DEFAULT_REGION_PORT)
        self.coordinator = coordinator
        self.media = Path(media) if media else None
        self.speech = Path(speech) if speech else None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.workdir = Path(workdir or Path.home() / ".brain" / "regions").expanduser()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.heartbeat = heartbeat
        self.backoff = backoff
        self.max_body = max_body
        self.gpu_probe = gpu_probe
        self.log = log
        self.runner: Optional[RegionRunner] = None
        self.cfg: Optional[Config] = None
        self._media_reader: Optional[MediaReader] = None
        self._speech_reader: Optional[SpeechReader] = None
        # One reading thread: windows announced ahead (``prefetch``) are decoded while
        # the current step trains; ``begin`` takes them from here, or reads them now.
        self._reading = concurrent.futures.ThreadPoolExecutor(1, "region-read")
        self._read_ahead: "collections.OrderedDict[str, concurrent.futures.Future]" = \
            collections.OrderedDict()
        # Feature serving (frozen encoders, forward only): the encoders this host was
        # told to serve, and the shards waiting, each with its windows being read.
        self.encoders: Dict[str, object] = {}
        self._built: Dict[str, object] = {}
        self._encodes: "collections.deque" = collections.deque()
        self._feature_reader: Optional[MediaReader] = None
        self.encoded = 0
        self._stop = threading.Event()
        self.connection = None
        self.connected = threading.Event()
        self.capabilities = self._measure()

    # ------------------------------------------------------------ what it has
    def _measure(self) -> dict:
        from ..distributed.capabilities import probe

        caps = probe(self.workdir, gpu=self.gpu_probe)
        caps["throughput"] = {"tflops": measure_throughput(self.device, self._throughput_dtype()),
                              "device": str(self.device)}
        return caps

    def _throughput_dtype(self) -> torch.dtype:
        """What its throughput is measured in: bf16 on a GPU that trains (Turing, 7.5, and newer),
        what it encodes in on one that serves inference only (fp32 on a GeForce GTX 10xx, whose bf16
        and fp16 are slow or missing: ``brain.machines``), fp32 on the CPU."""
        from ..machines import host_dtype, runs

        if self.device.type != "cuda":
            return torch.float32
        return torch.bfloat16 if runs("gpu", torch.cuda.get_device_capability(self.device)) \
            else host_dtype(self.device)

    def _held(self) -> Optional[dict]:
        if self.runner is None:
            return None
        return {"region": self.runner.region, "steps": self.runner.steps}

    # ---------------------------------------------------------------- running
    def start(self) -> "RegionHost":
        """Run ``run`` on a daemon thread; returns itself."""
        self._thread = threading.Thread(target=self.run, name="region-host", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop for good: no reconnecting, and the connection closed."""
        self._stop.set()
        if self.connection is not None:
            self.connection.close()

    def drop_connection(self) -> None:
        """Close the connection and reconnect, keeping the sense (a network blip)."""
        if self.connection is not None:
            self.connection.close()

    def run(self) -> None:
        """Connect and serve until stopped; after a lost connection, reconnect with
        backoff and jitter. The sense it holds is kept across reconnects, so the
        coordinator can carry on with no state sent (``keep``)."""
        failures = 0
        while not self._stop.is_set():
            try:
                connection = connect(self.coordinator, self.join.device_id, self.join.secret,
                                     timeout=10.0, max_body=self.max_body)
            except OSError as error:
                failures += 1
                self.log(f"region host: cannot reach {self.coordinator[0]}:"
                         f"{self.coordinator[1]} ({error})")
                self._backoff(failures)
                continue
            failures = 0
            try:
                self._session(connection)
            except Exception as error:      # the session ends; the sense is kept
                self.log(f"region host: connection ended ({type(error).__name__}: {error})")
            finally:
                connection.close()
                self.connected.clear()
                self.connection = None
            if not self._stop.is_set():
                self._backoff(1)

    def _backoff(self, failures: int) -> None:
        low, high = self.backoff
        self._stop.wait(min(high, low * 2 ** max(0, failures - 1)) * random.uniform(0.5, 1.5))

    def _session(self, connection) -> None:
        """One connection: say ``region_hello`` (capabilities, the sense held and at
        which step, the corpora here), start a reader and a heartbeat thread, then
        handle the coordinator's messages one by one until it says ``bye`` or the
        connection ends. Between messages it encodes queued feature shards and computes
        pending targets. It times how long a step waited for messages and how long it
        worked, for the coordinator's report. A ``RegionError`` is sent back as an
        ``error`` frame and the step is dropped; any other error ends the session."""
        self.connection = connection
        self._encodes.clear()          # shards of a lost session are re-sharded there
        connection.send("region_hello", "", device=self.join.device_id, version=PROTOCOL,
                        capabilities=self.capabilities, held=self._held(),
                        corpora=describe_corpus(self.media, self.speech))
        self.connected.set()
        inbox: "queue.Queue" = queue.Queue()

        def read():
            try:
                while not connection.closed:
                    inbox.put(connection.recv(timeout=None))
            except Exception as error:
                inbox.put(error)

        def beat():
            while not connection.closed and not self._stop.is_set():
                try:
                    connection.send("hb")
                except Exception:
                    return
                self._stop.wait(self.heartbeat)

        threading.Thread(target=read, daemon=True, name="region-host-read").start()
        threading.Thread(target=beat, daemon=True, name="region-host-beat").start()
        state = _Step()
        blob = wire.BlobAssembler()
        pending_assign: Optional[dict] = None
        while not self._stop.is_set():
            runner = self.runner
            idle_work = runner is not None and state.active and runner.pending_targets
            started = time.perf_counter()
            try:
                # With work waiting (a feature shard, a window's target) only poll, and
                # do that work whenever no message is there; otherwise wait half a
                # second at a time.
                item = inbox.get(timeout=0 if (idle_work or self._encodes) else 0.5)
            except queue.Empty:
                if self._encodes:
                    self._encode_next(connection)
                elif idle_work:
                    self._send_target(connection, runner, runner.pending_targets[0], state)
                elif state.active:
                    state.waited += time.perf_counter() - started
                continue
            if state.active:
                state.waited += time.perf_counter() - started
            if isinstance(item, Exception):
                raise item
            header, body = item
            kind = header.get("type")
            began = time.perf_counter()
            try:
                if kind == "blob":
                    data = blob.add(header, body)
                    if data is not None:
                        blob = wire.BlobAssembler()
                        if pending_assign is None:
                            raise RegionError("a state arrived without an assignment")
                        self._assign(pending_assign, wire.from_bytes(data))
                        pending_assign = None
                        connection.send("ready", "", steps=self.runner.steps,
                                        region=self.runner.region)
                elif kind == "assign":
                    pending_assign = header
                elif kind == "keep":
                    if self.runner is None or self.runner.region != header.get("region") \
                            or self.runner.steps != int(header.get("steps", -1)):
                        raise RegionError("asked to keep a state this host does not hold")
                    self.runner.abort()
                    connection.send("ready", "", steps=self.runner.steps,
                                    region=self.runner.region)
                elif kind == "prefetch":
                    self._prefetch(header)
                elif kind == "serve":
                    self._serve(connection, header)
                elif kind == "encode":
                    self._queue_encode(connection, header)
                elif kind == "encode_raw":
                    self._encode_raw(connection, header, body)
                elif kind == "begin":
                    state = _Step(active=True)
                    self._begin(header)
                elif kind == "ctx":
                    self._forward(connection, header, body)
                elif kind == "grad":
                    window, micro = header["key"]
                    grads = wire.unpack(header.get("tensors") or [], body)
                    self.runner.backward(int(window), int(micro), grads)
                elif kind == "bwd_done":
                    squared = self.runner.finish()
                    state.busy += time.perf_counter() - began
                    connection.send("norm", "", squared_norm=squared,
                                    waited=round(state.waited, 4), busy=round(state.busy, 4))
                    began = None
                elif kind == "step":
                    self._require().apply(float(header.get("coefficient", 1.0)))
                    state = _Step()
                elif kind == "speech":
                    state = _Step(active=False)
                    self._speech(connection, header)
                elif kind == "abort":
                    if self.runner is not None:
                        self.runner.abort()
                    state = _Step()
                elif kind == "save":
                    self._save(connection, int(header.get("steps", -1)))
                elif kind == "bye":
                    self.log(f"region host: the coordinator said goodbye "
                             f"({header.get('reason') or 'no reason'})")
                    connection.close()
                    return
            except RegionError as error:
                self.log(f"region host: {error}")
                connection.send("error", "", message=str(error)[:2000])
                if self.runner is not None:
                    self.runner.abort()
                state = _Step()
            if began is not None and state.active:
                state.busy += time.perf_counter() - began

    # ----------------------------------------------------------- what it does
    def _require(self) -> RegionRunner:
        if self.runner is None:
            raise RegionError("no sense is assigned to this host yet")
        return self.runner

    def _assign(self, header: dict, state: dict) -> None:
        """Build the runner for the assigned sense from the coordinator's config and the
        state it sent, and the corpus readers it needs."""
        cfg = _config(header.get("cfg") or {})
        region = senses.canonical(str(header.get("region")))
        if self.device.type == "cuda":         # a card older than Turing serves inference only
            from ..machines import refusal

            why = refusal("train", torch.cuda.get_device_capability(self.device))
            if why:
                raise RegionError(f"this host does not train {region}: {why}")
        if region == senses.HEARING and self.speech is None:
            self.log("region host: hearing assigned without --speech; speech steps will "
                     "be refused")
        self.cfg = cfg
        self.runner = RegionRunner(region, cfg, self.device,
                                   int(header.get("total_steps", 1)), state=state,
                                   recompute=bool(header.get("recompute", False)))
        self._media_reader = MediaReader(self.media, cfg) if self.media else None
        self._speech_reader = (SpeechReader(self.speech, cfg)
                               if self.speech and region == senses.HEARING else None)
        self.log(f"region host: training {region} on {self.device} from step "
                 f"{self.runner.steps} ({self.runner.optimizer_name})")

    def _read(self, samples, length: int):
        modality = "video" if self._require().region == senses.VISION else "audio"
        return self._reading.submit(self._media_reader.load, samples, length, modality)

    @staticmethod
    def _key(samples, length) -> str:
        return json.dumps([samples, int(length)], sort_keys=True)

    def _prefetch(self, header: dict) -> None:
        if self.runner is None or self._media_reader is None:
            return
        key = self._key(header.get("samples"), header.get("length", 0))
        if key not in self._read_ahead:
            self._read_ahead[key] = self._read(header["samples"], int(header["length"]))
        while len(self._read_ahead) > 4:
            self._read_ahead.popitem(last=False)

    def _begin(self, header: dict) -> None:
        runner = self._require()
        if self._media_reader is None:
            raise RegionError("this host has no media corpus (--media)")
        length = int(header["length"])
        ahead = self._read_ahead.pop(self._key(header["samples"], length), None)
        reading = ahead or self._read(header["samples"], length)
        inputs = reading.result()
        runner.begin(inputs, header["partition"], length)

    def _forward(self, connection, header: dict, body: bytes) -> None:
        runner = self._require()
        window, micro = (int(x) for x in header["key"])
        context = wire.unpack(header.get("tensors") or [], body).get("context")
        tokens, values = runner.forward(window, micro, context)
        out = dict(tokens)
        for key, value in (values or {}).items():
            out["objective." + key] = value
        meta, data = wire.pack(out)
        connection.send("tok", "", body=data, key=[window, micro], tensors=meta)

    def _send_target(self, connection, runner: RegionRunner, window: int, state) -> None:
        began = time.perf_counter()
        meta, data = wire.pack(runner.target(window))
        connection.send("tgt", "", body=data, key=window, tensors=meta)
        state.busy += time.perf_counter() - began

    def _speech(self, connection, header: dict) -> None:
        runner = self._require()
        if self._speech_reader is None:
            raise RegionError("this host has no speech corpus (--speech)")
        batch = self._speech_reader.load(header["samples"])
        text = batch.get("ctc_text", batch["text"])
        lengths = batch.get("ctc_length", batch["text_length"])
        result = runner.speech(batch["audio"], batch["audio_length"], text, lengths)
        squared = result.pop("squared_norm")
        meta, data = wire.pack(result)
        connection.send("speech_done", "", body=data, tensors=meta, squared_norm=squared)

    # ------------------------------------------------------ feature serving
    def _serve(self, connection, header: dict) -> None:
        """Build (or keep) the frozen encoders the coordinator asks for; say each one's
        weights' fingerprint, or why it could not be built."""
        from .encoders import build_encoder, key

        cfg = _config(header.get("cfg") or {})
        if self.media is not None:
            self._feature_reader = MediaReader(self.media, cfg)
        served, failed, geometry = {}, {}, {}
        self.encoders = {}
        for name, spec in (header.get("encoders") or {}).items():
            try:
                encoder = self._built.get(key(spec))
                if encoder is None:
                    encoder = build_encoder(spec, self.device)
                    self._built[key(spec)] = encoder
                    if hasattr(encoder, "describe"):       # vision: the size it reads at
                        self.log(f"region host: {name} reads {encoder.describe()}")
                self.encoders[name] = encoder
                served[name] = encoder.digest()
                if hasattr(encoder, "image_size"):
                    # What it really reads a frame at and hands on: the coordinator checks
                    # it against what it asked for.
                    geometry[name] = {"image_size": encoder.image_size, "pool": encoder.pool,
                                      "side": encoder.side}
            except Exception as error:      # a missing model, no memory: say so
                failed[name] = f"{type(error).__name__}: {error}"[:300]
        # An encoder no longer asked for (a grown scene grid's coarser one) is let go: two
        # copies of DINOv2 would hold the card twice.
        wanted = {key(spec) for spec in (header.get("encoders") or {}).values()}
        stale = [k for k in self._built if k not in wanted]
        for old in stale:
            del self._built[old]
        if stale and self.device.type == "cuda":
            # Let go of the card too (the senses resting at night: its teacher by night takes it).
            torch.cuda.empty_cache()
        if not wanted and stale:
            self.log("region host: its encoders let go (its senses rest); the card is free until they are asked for")
        if self._feature_reader is None and not header.get("raw_only"):
            # >>> speaker: an encoder of raw input only (the speaker model) reads no
            # corpus, so a host without one still serves it. A coordinator that sends raw
            # input alone (a life: its world's frames and sound, ``raw_only``) is served
            # every encoder: it never asks for a corpus window.
            needless = {n for n, e in self.encoders.items() if getattr(e, "raw_only", False)}
            failed = {**failed, **{n: "no media corpus (--media)" for n in served
                                   if n not in needless}}
            served = {n: d for n, d in served.items() if n in needless}
            self.encoders = {n: e for n, e in self.encoders.items() if n in needless}
            # <<< speaker
        # It takes a live camera's frames as 8-bit pixels (the vision encoder's ``raw``), which the
        # coordinator sends only where they are exact, a quarter of the bytes of float32.
        connection.send("serving", "", encoders=served, failed=failed,
                        geometry={n: g for n, g in geometry.items() if n in served},
                        takes=["uint8-frames"])
        self.log(f"region host: serving {', '.join(sorted(served)) or 'nothing'} on "
                 f"{self.device}" + (f" (failed: {failed})" if failed else ""))

    def _queue_encode(self, connection, header: dict) -> None:
        """Queue a feature shard: its windows are read from this host's media copy on
        the reading thread now, and encoded when the loop is idle (``_encode_next``). A
        shard for an encoder not served here, or on a host without a media corpus, is
        answered with ``shard_error`` at once."""
        name = str(header.get("encoder"))
        encoder = self.encoders.get(name)
        if encoder is None:
            connection.send("shard_error", "", key=header.get("key"),
                            message=f"this host does not serve {name}")
            return
        if self._feature_reader is None:
            connection.send("shard_error", "", key=header.get("key"),
                            message="this host has no media corpus (--media)")
            return
        reading = self._reading.submit(
            self._feature_reader.read, str(header["path"]), int(header["bytes"]),
            int(header["start"]), int(header["count"]), encoder.modality)
        self._encodes.append((header, encoder, reading))

    def _encode_raw(self, connection, header: dict, body: bytes) -> None:
        """Input the coordinator sent itself — a live camera's frames, a microphone's
        sound, an utterance of the speech corpus — encoded at once: the coordinator
        never runs a frozen encoder, so its senses' raw input comes here."""
        name = str(header.get("encoder"))
        encoder = self.encoders.get(name)
        if encoder is None:
            connection.send("shard_error", "", key=header.get("key"),
                            message=f"this host does not serve {name}")
            return
        try:
            given = wire.unpack(header.get("tensors") or [], body)
            features = encoder.raw(given["input"])
        except Exception as error:
            connection.send("shard_error", "", key=header.get("key"),
                            message=f"{type(error).__name__}: {error}"[:500])
            return
        meta, data = wire.pack(features)
        connection.send("features", "", body=data, key=header.get("key"), tensors=meta)
        self.encoded += 1

    def _encode_next(self, connection) -> None:
        """Encode the oldest queued shard and send its ``features``, or ``shard_error``
        with why it could not be read or encoded."""
        header, encoder, reading = self._encodes.popleft()
        try:
            features = encoder(reading.result())
        except RegionError as error:
            connection.send("shard_error", "", key=header.get("key"), message=str(error))
            return
        except Exception as error:
            connection.send("shard_error", "", key=header.get("key"),
                            message=f"{type(error).__name__}: {error}"[:500])
            return
        meta, data = wire.pack(features)
        connection.send("features", "", body=data, key=header.get("key"), tensors=meta)
        self.encoded += 1

    def _save(self, connection, steps: int) -> None:
        runner = self._require()
        if runner.steps != steps:
            raise RegionError(f"asked to save at step {steps}, holding step {runner.steps}")
        state = runner.state()
        data = wire.to_bytes(state)
        path = self.workdir / f"region-{runner.region}.pt"
        temporary = path.with_suffix(".pt.tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)
        wire.send_blob(connection, "state", data, region=runner.region, steps=steps)


class _Step:
    """One training step's timing on the host: whether a step is in progress, and the
    seconds it waited for messages and spent working."""

    def __init__(self, active: bool = False):
        self.active = active
        self.waited = 0.0
        self.busy = 0.0


def main(argv=None) -> None:
    """``python -m brain.regionparallel host``: run a region host in the foreground
    until Ctrl-C."""
    parser = argparse.ArgumentParser(
        prog="python -m brain.regionparallel host",
        description="Train one of the brain's senses on this device, for the owner's "
                    "training coordinator (train.py --split).")
    parser.add_argument("--join", required=True, help="the code `pair` printed (or file:PATH, env:NAME, -)")
    parser.add_argument("--media", type=Path, help="this device's copy of the video corpus")
    parser.add_argument("--speech", type=Path, help="this device's copy of the speech corpus")
    parser.add_argument("--coordinator", help="HOST[:PORT] of the coordinator's region "
                        f"port (default: the join code's host, port {DEFAULT_REGION_PORT})")
    parser.add_argument("--device", help="cuda, cuda:1, cpu ... (default: cuda if present)")
    parser.add_argument("--workdir", type=Path, help="where this host keeps its sense's "
                        "checkpoint (default ~/.brain/regions)")
    args = parser.parse_args(argv)
    from ..distributed.devices import read_join

    host = RegionHost(read_join(args.join), media=args.media, speech=args.speech,
                      coordinator=args.coordinator, device=args.device,
                      workdir=args.workdir, log=lambda m: print(m, flush=True))
    print(f"Region host for {host.coordinator[0]}:{host.coordinator[1]} on {host.device} "
          f"· {host.capabilities['throughput']['tflops']} TFLOPS measured", flush=True)
    try:
        host.run()
    except KeyboardInterrupt:
        host.stop()
