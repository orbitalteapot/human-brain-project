"""The core's handle on a sense trained elsewhere: in this process, or on a region host.

Both handles have one interface, and everything either passes through ``wire.pack`` —
the in-process one too — so the harness that proves a split step equal to the
single-machine step proves it for exactly what the network carries.

``LocalRegion``   a ``RegionRunner`` in this process, called at the moment the core
                  needs each answer (so even the random draws happen in the same order
                  as on one machine).
``RemoteRegion``  a region host over the encrypted transport: a reader thread files
                  every frame in a mailbox the training thread waits on; a sender
                  thread ships gradients while the core's backward is still running;
                  silence or a dropped connection becomes ``RegionLost``, which the
                  trainer turns into a pause (or a move back to this machine) — never
                  into a step without the sense.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch

from . import wire
from .runner import RegionError, RegionRunner

PROTOCOL = 1
OBJECTIVE = "objective."


class RegionLost(RuntimeError):
    def __init__(self, region: str, device: str, reason: str):
        self.region, self.device, self.reason = region, device, reason
        super().__init__(f"{region} on {device}: {reason}")


class _Ledger:
    """Per-step accounting the trainer reports: time waited and bytes each way."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.waited = 0.0             # the core, blocked on this region
        self.sent = 0                 # bytes core -> region (bodies)
        self.received = 0             # bytes region -> core (bodies)
        self.host_waited = 0.0        # the region, idle inside the step
        self.host_busy = 0.0


def _split_values(unpacked: Dict[str, Optional[torch.Tensor]]):
    tokens = {k: v for k, v in unpacked.items() if not k.startswith(OBJECTIVE)}
    values = {k[len(OBJECTIVE):]: v for k, v in unpacked.items() if k.startswith(OBJECTIVE)}
    return tokens, (values or None)


def _with_values(tokens, values):
    out = dict(tokens)
    for key, value in (values or {}).items():
        out[OBJECTIVE + key] = value
    return out


# ------------------------------------------------------------------- in process
class LocalRegion:
    """A sense split off inside this process, behind the same interface as a host."""

    remote = False

    def __init__(self, runner: RegionRunner, source: Callable[[dict], torch.Tensor],
                 speech_source: Optional[Callable[[dict], dict]] = None):
        self.runner = runner
        self.region = runner.region
        self.device_name = "this process"
        self.source = source
        self.speech_source = speech_source
        self.ledger = _Ledger()
        self._contexts: Dict[Tuple[int, int], Tuple[list, bytes]] = {}
        self._grads: List[Tuple[int, int, list, bytes]] = []
        self._lock = threading.Lock()

    def _through(self, tensors, outgoing: bool):
        meta, body = wire.pack(tensors)
        if outgoing:
            self.ledger.sent += len(body)
        else:
            self.ledger.received += len(body)
        return wire.unpack(meta, body)

    @property
    def steps(self) -> int:
        return self.runner.steps

    def assign(self, cfg, total_steps: int, state: dict) -> None:
        self.runner.load_state(state)

    def begin(self, batch: dict, samples, partition, length: int) -> None:
        self.ledger.reset()
        self._contexts.clear()
        self._grads.clear()
        self.runner.begin(self.source(batch), partition, length)

    def send_context(self, window: int, micro: int, context: Optional[torch.Tensor]) -> None:
        meta, body = wire.pack({"context": context})
        self.ledger.sent += len(body)
        self._contexts[(window, micro)] = (meta, body)

    def tokens(self, window: int, micro: int):
        meta, body = self._contexts.pop((window, micro))
        context = wire.unpack(meta, body)["context"]
        tokens, values = self.runner.forward(window, micro, context)
        return _split_values(self._through(_with_values(tokens, values), outgoing=False))

    def target(self, window: int):
        return self._through(self.runner.target(window), outgoing=False)

    def send_grads(self, window: int, micro: int, grads: Dict[str, torch.Tensor]) -> None:
        meta, body = wire.pack(grads)
        with self._lock:
            self.ledger.sent += len(body)
            self._grads.append((window, micro, meta, body))

    def finish(self) -> dict:
        with self._lock:
            pending, self._grads = self._grads, []
        for window, micro, meta, body in pending:
            self.runner.backward(window, micro, wire.unpack(meta, body))
        return {"squared_norm": self.runner.finish(), "waited": 0.0, "busy": 0.0}

    def step(self, coefficient: float, steps: int) -> None:
        self.runner.apply(coefficient)

    def speech(self, batch: dict, samples) -> dict:
        source = self.speech_source or (lambda b: b)
        data = source(batch)
        text = data.get("ctc_text", data["text"])
        lengths = data.get("ctc_length", data["text_length"])
        result = self.runner.speech(data["audio"], data["audio_length"], text, lengths)
        return {k: (v if not torch.is_tensor(v) else v.cpu()) for k, v in result.items()}

    def abort(self) -> None:
        self._contexts.clear()
        self._grads.clear()
        self.runner.abort()

    def state(self, steps: int) -> dict:
        return self.runner.state()

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------- network
class HostSession:
    """One region host's authenticated connection, from its hello onwards."""

    def __init__(self, connection, device, hello: dict, *, silence: float = 30.0,
                 log: Callable[[str], None] = print):
        self.connection = connection
        self.device = device                    # the registry's Device
        self.name = device.name
        self.hello = hello
        self.silence = silence
        self.log = log
        self.connected_at = time.time()
        self.last_seen = time.monotonic()
        self._mail: Dict[Tuple[str, object], List[Tuple[dict, bytes]]] = {}
        self._blobs: Dict[str, wire.BlobAssembler] = {}
        self._cond = threading.Condition()
        self.lost: Optional[str] = None
        #: Who uses this host: a ``RegionSet`` (a trainable sense) or a feature pool.
        self.claimed: Optional[str] = None
        #: Frames of these types go to ``listener(header, body)`` instead of the
        #: mailbox; ``listener(None, reason)`` when the session is lost.
        self.listener: Optional[Callable] = None
        self.listening: tuple = ()
        self.reader = threading.Thread(target=self._read, name=f"region-{self.name}",
                                       daemon=True)
        self.reader.start()

    @property
    def capabilities(self) -> dict:
        caps = self.hello.get("capabilities")
        return caps if isinstance(caps, dict) else {}

    def _read(self) -> None:
        reason = "connection closed"
        try:
            while not self.connection.closed:
                header, body = self.connection.recv(timeout=self.silence)
                self.last_seen = time.monotonic()
                kind = header.get("type")
                if kind == "hb":
                    continue
                if kind == "blob":
                    name = str(header.get("id"))
                    assembler = self._blobs.setdefault(name, wire.BlobAssembler())
                    data = assembler.add(header, body)
                    if data is None:
                        continue
                    del self._blobs[name]
                    header = {**assembler.fields, "type": "blob", "id": name, "key": name}
                    body = data
                listener = self.listener
                if listener is not None and kind in self.listening:
                    listener(header, body)
                    continue
                key = header.get("key")
                if isinstance(key, list):
                    key = tuple(key)
                with self._cond:
                    self._mail.setdefault((kind, key), []).append((header, body))
                    self._cond.notify_all()
        except (TimeoutError, OSError) as error:
            reason = (f"silent for {self.silence:.0f} s" if isinstance(error, TimeoutError)
                      else f"connection lost ({error})")
        except Exception as error:            # a malformed frame ends the session
            reason = f"{type(error).__name__}: {error}"
        finally:
            self.connection.close()
            with self._cond:
                self.lost = self.lost or reason
                self._cond.notify_all()
            if self.listener is not None:
                try:
                    self.listener(None, self.lost)
                except Exception:
                    pass

    def wait(self, kind: str, key=None, timeout: Optional[float] = None
             ) -> Tuple[dict, bytes]:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                errors = self._mail.get(("error", None))
                if errors:
                    header, _ = errors.pop(0)
                    raise RegionError(f"{self.name}: {header.get('message')}")
                box = self._mail.get((kind, key))
                if box:
                    return box.pop(0)
                if self.lost is not None:
                    raise ConnectionError(self.lost)
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(f"no {kind} from {self.name} in {timeout:.0f} s")
                self._cond.wait(0.5 if remaining is None else min(remaining, 0.5))

    def send(self, kind: str, body: bytes = b"", **fields) -> None:
        self.connection.send(kind, "", body=body, **fields)

    def close(self, reason: str = "") -> None:
        try:
            self.send("bye", reason=reason)
        except Exception:
            pass
        self.connection.close()


class RemoteRegion:
    """A sense on a region host, as the core drives it."""

    remote = True

    def __init__(self, session: HostSession, region: str, device: torch.device,
                 *, answer_timeout: Optional[float] = None, recompute: bool = False):
        self.session = session
        self.recompute = recompute
        self.region = region
        self.device_name = session.name
        self.device = device
        self.answer_timeout = answer_timeout
        self.ledger = _Ledger()
        self.steps = 0
        self._outbox: "queue.Queue" = queue.Queue()
        self._sender_error: Optional[BaseException] = None
        self._sender = threading.Thread(target=self._send_loop, daemon=True,
                                        name=f"region-send-{session.name}")
        self._sender.start()

    # ---------------------------------------------------------------- plumbing
    def _lost(self, error: BaseException) -> RegionLost:
        return RegionLost(self.region, self.device_name,
                          self.session.lost or f"{type(error).__name__}: {error}")

    def _send(self, kind: str, body: bytes = b"", **fields) -> None:
        try:
            self.session.send(kind, body, **fields)
        except (OSError, ValueError) as error:
            raise self._lost(error) from None
        self.ledger.sent += len(body)

    def _wait(self, kind: str, key=None, timeout: Optional[float] = None):
        started = time.perf_counter()
        try:
            header, body = self.session.wait(kind, key, timeout or self.answer_timeout)
        except (ConnectionError, TimeoutError) as error:
            raise self._lost(error) from None
        finally:
            self.ledger.waited += time.perf_counter() - started
        self.ledger.received += len(body)
        return header, body

    def _send_loop(self) -> None:
        while True:
            item = self._outbox.get()
            if item is None:
                return
            window, micro, grads, done = item
            try:
                if grads is not None and self._sender_error is None:
                    meta, body = wire.pack(grads)
                    self._send("grad", body, key=[window, micro], tensors=meta)
            except BaseException as error:         # reported at finish()
                self._sender_error = error
            finally:
                if done is not None:
                    done.set()

    # ---------------------------------------------------------------- the step
    def assign(self, cfg, total_steps: int, state: dict) -> None:
        from dataclasses import asdict

        self._send("assign", region=self.region, cfg=asdict(cfg), total_steps=total_steps,
                   recompute=self.recompute)
        data = wire.to_bytes(state)
        try:
            wire.send_blob(self.session.connection, "state", data, region=self.region)
        except (OSError, ValueError) as error:
            raise self._lost(error) from None
        self.ledger.sent += len(data)
        header, _ = self._wait("ready", None, timeout=600.0)
        self.steps = int(header.get("steps", 0))

    def keep(self, steps: int) -> None:
        """The host still holds this region at ``steps``: carry on from it."""
        self._send("keep", region=self.region, steps=steps)
        header, _ = self._wait("ready", None, timeout=60.0)
        self.steps = int(header.get("steps", 0))

    def prefetch(self, samples, length: int) -> None:
        try:
            self.session.send("prefetch", samples=samples, length=length)
        except (OSError, ValueError):
            pass

    def begin(self, batch: dict, samples, partition, length: int) -> None:
        self.ledger.reset()
        self._sender_error = None
        self._send("begin", step=self.steps, samples=samples,
                   partition=[list(p) for p in partition], length=length)

    def send_context(self, window: int, micro: int, context: Optional[torch.Tensor]) -> None:
        meta, body = wire.pack({"context": context})
        self._send("ctx", body, key=[window, micro], tensors=meta)

    def tokens(self, window: int, micro: int):
        header, body = self._wait("tok", (window, micro))
        return _split_values(wire.unpack(header.get("tensors") or [], body))

    def target(self, window: int):
        header, body = self._wait("tgt", window)
        return wire.unpack(header.get("tensors") or [], body)

    def send_grads(self, window: int, micro: int, grads: Dict[str, torch.Tensor]) -> None:
        # Called from the autograd engine while the core's backward runs: hand the
        # tensors to the sender thread and return at once.
        self._outbox.put((window, micro, {k: v.detach() for k, v in grads.items()}, None))

    def finish(self) -> dict:
        done = threading.Event()
        # Wait until the sender has shipped everything queued before this point.
        self._outbox.put((-1, -1, None, done))
        while not done.wait(0.25):
            if self.session.lost is not None:
                raise self._lost(ConnectionError("lost"))
        if self._sender_error is not None:
            raise self._lost(self._sender_error)
        self._send("bwd_done")
        header, _ = self._wait("norm")
        self.ledger.host_waited = float(header.get("waited", 0.0))
        self.ledger.host_busy = float(header.get("busy", 0.0))
        return {"squared_norm": float(header["squared_norm"]),
                "waited": self.ledger.host_waited, "busy": self.ledger.host_busy}

    def step(self, coefficient: float, steps: int) -> None:
        self._send("step", coefficient=coefficient, steps=steps)
        self.steps = steps

    def speech(self, batch: dict, samples) -> dict:
        self.ledger.reset()
        self._send("speech", step=self.steps, samples=samples)
        header, body = self._wait("speech_done")
        values = wire.unpack(header.get("tensors") or [], body)
        return {**values, "squared_norm": float(header["squared_norm"])}

    def abort(self) -> None:
        try:
            self.session.send("abort")
        except Exception:
            pass

    def state(self, steps: int) -> dict:
        self._send("save", steps=steps)
        header, body = self._wait("blob", "state", timeout=600.0)
        return wire.from_bytes(body)

    def close(self) -> None:
        self._outbox.put(None)
