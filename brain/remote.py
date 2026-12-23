"""Models on the owner's other machines, as this one sees them: a teacher and instruments.

``remote:<device|auto>:<model>`` names a language model that one of the owner's enrolled
devices hosts — ``python -m brain.distributed worker --models <model>`` on that device,
by its owner. ``<device>`` is the name it was paired under, or ``auto`` for any device
that hosts the model. Two things are built on it:

``RemoteTeacherCore``  the core of a ``LanguageTeacher`` whose forward pass runs there.
                       ``request`` sends one text batch's ids and returns a future of
                       its top-k targets; ``wait`` collects them, or gives up.
``RemoteModel``        an instrument for ``Instruments`` (``--voice`` / ``--consult``):
                       ``tokenizer``, ``device`` and ``generate_text``, backed by the
                       ``generate`` task.

**Identity.** The model's tokenizer is loaded here (no weights): the brain's ids are
checked against it exactly as against a local teacher's, and every request carries its
vocabulary fingerprint, which the worker compares with the tokenizer it actually loaded
and refuses on a mismatch. A refusal for that reason turns distillation off for the run
and says so — retrying would not make the vocabularies agree.

**Failure costs steps, not the run.** No capable device connected, a device that
vanishes mid-request, or an answer slower than ``timeout``: the caller gets None, the
step trains on the corpus alone, and that is said once per outage. When a capable
device is back the next request goes through and "resumes" is said once.

**Who can reach this.** The owner's entry points, by a spec the owner typed: the
trainer when ``cfg.teacher`` is remote, and ``brain.agency.build.load_instrument`` for a
``remote:`` voice or consultant — imported lazily there, so nothing under
``brain/agency`` names the distributed layer, and what the self holds afterwards can
only generate text with the model and device the owner chose. It cannot submit other
work, choose a device, or enroll anything.

The coordinator is this process's: the one set with ``use`` (tests, or an owner who
started one), else one started on first need from ``~/.brain/devices.json`` on
``BRAIN_COORDINATOR_PORT`` (default 47475). Run no separate ``python -m
brain.distributed coordinator`` on the same port while training with a remote teacher.
"""

from __future__ import annotations

import concurrent.futures
import os
import threading
import time
from typing import Callable, List, Optional

import torch

from .teacher import model_tokenizer, split_remote, vocabulary_fingerprint

_LOCK = threading.Lock()
_COORDINATOR = None


def use(coordinator):
    """Make ``coordinator`` the one remote models submit to; returns the previous one."""
    global _COORDINATOR
    with _LOCK:
        previous, _COORDINATOR = _COORDINATOR, coordinator
    return previous


def shared_coordinator():
    """This process's coordinator, started on first need from the owner's registry."""
    global _COORDINATOR
    with _LOCK:
        if _COORDINATOR is None:
            from .distributed import DEFAULT_PORT
            from .distributed.coordinator import Coordinator
            from .distributed.devices import Registry

            port = int(os.environ.get("BRAIN_COORDINATOR_PORT", DEFAULT_PORT))
            registry = Registry()
            _COORDINATOR = Coordinator(registry, port=port).start()
            host, bound = _COORDINATOR.address
            print(f"Coordinator for remote models on {host}:{bound} · "
                  f"{len(registry.devices())} device(s) enrolled in {registry.path}")
        return _COORDINATOR


def _chain(inner: concurrent.futures.Future, decode: Callable) -> concurrent.futures.Future:
    """A future of ``decode(inner.result())`` that remembers ``inner`` (to cancel it)."""
    outer: concurrent.futures.Future = concurrent.futures.Future()
    outer.inner = inner  # type: ignore[attr-defined]

    def done(finished):
        try:
            if finished.cancelled():
                outer.cancel()
            elif finished.exception() is not None:
                outer.set_exception(finished.exception())
            else:
                outer.set_result(decode(finished.result()))
        except concurrent.futures.InvalidStateError:
            pass                              # cancelled by the waiter meanwhile
        except Exception as error:            # a malformed answer
            try:
                outer.set_exception(error)
            except concurrent.futures.InvalidStateError:
                pass

    inner.add_done_callback(done)
    return outer


def _finished(value) -> concurrent.futures.Future:
    future: concurrent.futures.Future = concurrent.futures.Future()
    future.set_result(value)
    return future


class RemoteModel:
    """A model hosted on an enrolled device, with the ``Instruments`` duck type.

    ``placement`` is where on the worker: ``auto`` (its GPU if its owner allowed one),
    ``gpu`` (only such a worker) or ``cpu``.
    """

    remote = True
    role = "instrument"

    def __init__(self, device: str, model: str, *, quantize: str = "none",
                 placement: str = "auto", coordinator=None, timeout: float = 120.0,
                 grace: float = 2.0, tokenizer=None,
                 log: Callable[[str], None] = print):
        if placement not in ("auto", "cpu", "gpu"):
            raise ValueError(f"placement {placement!r}: auto, cpu or gpu")
        self.device_name = device
        self.model = model
        self.quantize = quantize
        self.placement = placement
        self.timeout = float(timeout)
        self.grace = float(grace)
        self.log = log
        self.tokenizer = tokenizer if tokenizer is not None else model_tokenizer(model)
        self.fingerprint = vocabulary_fingerprint(self.tokenizer)
        if self.fingerprint is None:
            raise ValueError(f"the vocabulary of {model!r} cannot be read here, so a "
                             f"device's copy could not be shown to be the same")
        self._coordinator = coordinator if coordinator is not None else shared_coordinator()
        self.device = torch.device("cpu")          # where answers land
        self.reported: dict = {}
        self.served_by: Optional[str] = None
        self.outage: Optional[str] = None
        self.mismatch: Optional[str] = None
        self.served = 0
        self.missed = 0
        self._said = threading.Lock()

    # ----------------------------------------------------------------- naming
    @property
    def name(self) -> str:
        return f"remote:{self.device_name}:{self.model}"

    @property
    def quantization(self) -> str:
        return str(self.reported.get("quantization") or f"{self.quantize} (asked)")

    def describe(self) -> str:
        where = self.served_by or (
            "any device hosting it" if self.device_name == "auto" else self.device_name)
        what = self.reported.get("describe") or "not loaded there yet"
        return f"remote on {where}: {what}"

    def parameters(self):
        return iter(())                            # nothing of it lives here

    def _needs(self) -> dict:
        return {} if self.device_name == "auto" else {"device": self.device_name}

    def capable(self, kind: str) -> List[str]:
        params = {"model": self.model, "device": self.placement}
        return self._coordinator.capable(kind, params, self._needs())

    # ------------------------------------------------------------- reporting
    def _lost(self, reason: str) -> None:
        self.missed += 1
        with self._said:
            if self.outage is not None:
                return
            self.outage = reason
        self.log(f"!! Remote {self.role} {self.name}: {reason}. "
                 + self._without())

    def _without(self) -> str:
        return "Going on without it until a device hosting it is back."

    def _back(self, device: str) -> None:
        self.served += 1
        self.served_by = device
        with self._said:
            was, self.outage = self.outage, None
        if was is not None:
            self.log(f"Remote {self.role} {self.name} is back on {device}: "
                     + self._resumed())

    def _resumed(self) -> str:
        return "using it again."

    def _refused(self, error: Exception) -> None:
        from .distributed.models import MISMATCH

        if MISMATCH in str(error):
            first = self.mismatch is None
            self.mismatch = str(error)
            if first:
                self.log(f"!! Remote {self.role} {self.name} refused: {error}. The "
                         f"device's model does not speak this vocabulary; it is not "
                         f"used again this run.")
            self.missed += 1
            return
        self._lost(f"the request failed ({str(error)[:200]})")

    # -------------------------------------------------------------- requests
    def _submit(self, kind: str, params: dict, body: bytes, decode: Callable
                ) -> concurrent.futures.Future:
        if self.mismatch is not None:
            return _finished(None)
        if not self.capable(kind):
            self._lost("no device hosting it is connected and available"
                       if self.device_name == "auto" else
                       f"{self.device_name} is not connected, is paused by its owner's "
                       f"limits, or does not host it")
            return _finished(None)
        try:
            inner = self._coordinator.submit(kind, params, body, needs=self._needs())
        except Exception as error:
            self._lost(f"could not submit ({type(error).__name__}: {error})")
            return _finished(None)
        future = _chain(inner, lambda result: self._accept(result, decode))
        future.kind = kind  # type: ignore[attr-defined]
        return future

    def _accept(self, result, decode: Callable):
        meta = dict(result.meta or {})
        if meta.get("fingerprint") != self.fingerprint:
            # The worker checks this before computing; checked again on arrival.
            from .distributed.models import MISMATCH

            raise RuntimeError(f"{MISMATCH}: {result.device} answered in vocabulary "
                               f"{str(meta.get('fingerprint'))[:12]}")
        value = decode(meta, result.body)
        self.reported = {k: meta.get(k) for k in ("quantization", "describe", "placement",
                                                  "vocab_size")}
        self.reported["seconds"] = result.seconds
        self._back(result.device)
        return value

    def wait(self, future: Optional[concurrent.futures.Future]):
        """The value of a request, or None — never later than ``timeout``, and within
        about ``grace`` seconds of the last device that could answer disappearing."""
        if future is None:
            return None
        kind = getattr(future, "kind", None)
        deadline = time.monotonic() + self.timeout
        gone_since: Optional[float] = None
        while True:
            try:
                return future.result(timeout=0.05)
            except concurrent.futures.TimeoutError:
                pass
            except concurrent.futures.CancelledError:
                self._lost("the request was cancelled")
                return None
            except Exception as error:
                self._refused(error)
                return None
            now = time.monotonic()
            if now >= deadline:
                self.cancel(future)
                self._lost(f"no answer within {self.timeout:g} s")
                return None
            if kind is None or self.capable(kind):
                gone_since = None
            else:
                gone_since = gone_since if gone_since is not None else now
                if now - gone_since >= self.grace:
                    self.cancel(future)
                    self._lost("the device hosting it disconnected")
                    return None

    def cancel(self, future) -> None:
        """Withdraw a request whose answer is no longer wanted."""
        inner = getattr(future, "inner", None)
        task = getattr(inner, "task_id", None)
        if task is not None:
            try:
                self._coordinator.cancel(task)
            except Exception:
                pass
        future.cancel()

    # ------------------------------------------------------------ generation
    def request_text(self, input_ids: torch.Tensor, max_new_tokens: int = 128,
                     greedy: bool = False, temperature: float = 0.7, top_p: float = 0.9
                     ) -> concurrent.futures.Future:
        from .distributed.models import pack_generate_request, unpack_texts

        params, body = pack_generate_request(
            input_ids, model=self.model, fingerprint=self.fingerprint,
            max_new_tokens=max_new_tokens, greedy=greedy, temperature=temperature,
            top_p=top_p, quantize=self.quantize, placement=self.placement)
        return self._submit("generate", params, body, lambda meta, raw: unpack_texts(raw))

    def generate_text(self, input_ids: Optional[torch.Tensor] = None,
                      max_new_tokens: int = 128, greedy: bool = False,
                      temperature: float = 0.7, top_p: float = 0.9, **_ignored
                      ) -> List[str]:
        """What ``Instruments`` calls. ``[]`` when no device could answer, which the
        self treats as a consultant with nothing to say."""
        if input_ids is None:
            return []
        texts = self.wait(self.request_text(input_ids, max_new_tokens, greedy,
                                            temperature, top_p))
        return list(texts or [])


class RemoteTeacherCore(RemoteModel):
    """A ``LanguageTeacher``'s core on another machine: targets, not logits."""

    role = "teacher"

    @classmethod
    def from_spec(cls, spec, **options) -> "RemoteTeacherCore":
        device, model = split_remote(spec.name)
        requested = str(getattr(spec, "device", "auto") or "auto")
        placement = ("gpu" if requested.startswith(("cuda", "gpu"))
                     else "cpu" if requested == "cpu" else "auto")
        quantize = getattr(spec, "quantize", "none") or "none"
        return cls(device, model, quantize=quantize, placement=placement, **options)

    def _without(self) -> str:
        return "Training continues on the corpus alone until a device hosting it is back."

    def _resumed(self) -> str:
        return "distillation resumes."

    def forward(self, **_):
        raise RuntimeError("a remote teacher sends top-k targets, not logits")

    def request(self, tokens: torch.Tensor, k: int, temperature: float, subvocab=None
                ) -> concurrent.futures.Future:
        """Ask for ``tokens``' targets now; the future resolves to the dict
        ``LanguageTeacher.targets`` returns (on the CPU), or to None."""
        from .distributed.models import (
            pack_targets_request, subvocab_payload, unpack_targets,
        )

        shipped = None
        if subvocab is not None:
            cached = getattr(self, "_shipped", None)
            if cached is None or cached[0] is not subvocab:
                cached = (subvocab, subvocab_payload(subvocab))
                self._shipped = cached
            shipped = cached[1]
        rows, length = int(tokens.shape[0]), int(tokens.shape[1])
        params, body = pack_targets_request(
            tokens, model=self.model, fingerprint=self.fingerprint, k=k,
            temperature=temperature, quantize=self.quantize, placement=self.placement,
            subvocab=shipped)

        def decode(meta, raw):
            if int(meta.get("rows", -1)) != rows or int(meta.get("length", -1)) != length:
                raise ValueError(f"targets for {meta.get('rows')} x {meta.get('length')} "
                                 f"tokens; asked for {rows} x {length}")
            if not 1 <= int(meta.get("k", 0)) <= k:
                raise ValueError(f"k = {meta.get('k')}; asked for at most {k}")
            return unpack_targets(meta, raw)

        return self._submit("teacher_targets", params, body, decode)


def remote_instrument(spec: str, **options) -> Optional[RemoteModel]:
    """``remote:<device|auto>:<model>`` as an instrument, or None (said why) if its
    tokenizer cannot be loaded here or no coordinator can be started. A device that is
    not connected yet is not a failure: the instrument answers once it is."""
    try:
        device, model = split_remote(spec)
        instrument = RemoteModel(device, model, **options)
    except Exception as error:
        print(f"  could not use {spec}: {type(error).__name__}: {error}")
        return None
    hosts = instrument.capable("generate")
    print(f"  {spec}: " + (f"hosted on {', '.join(hosts)}" if hosts else
                           "no device hosting it is connected yet"))
    return instrument
