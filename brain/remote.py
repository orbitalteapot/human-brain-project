"""Models on the owner's other machines, as this one sees them: a teacher and instruments.

``remote:<device|auto>:<model>`` names a language model that one of the owner's enrolled
devices hosts — ``python -m brain.distributed worker --models <model>`` on that device,
by its owner. ``<device>`` is the name it was paired under, or ``auto`` for any device
that hosts the model. ``remote:<device>:aux:<NAME>`` names an aux brain instead (below).
Three things are built on these:

``RemoteTeacherCore``  the core of a ``LanguageTeacher`` whose forward pass runs there.
                       ``request`` sends one text batch's ids and returns a future of
                       its top-k targets; ``wait`` collects them, or gives up.
``RemoteModel``        an instrument for ``Instruments`` (``--voice`` / ``--consult``):
                       ``tokenizer``, ``device`` and ``generate_text``, backed by the
                       ``generate`` task.
``RemoteAuxBrain``     an aux brain: a small model a phone or CPU-only PC serves with
                       llama.cpp or Ollama (``worker --aux NAME=...`` there, by its
                       owner). ``complete(prompt)`` — text in, text out, no tokenizer —
                       backed by the ``complete`` task. Named ``remote:<device>:aux:<NAME>``
                       on the command line, and ``<device>/<NAME>`` as a consultant, so
                       the self's ``Advisors`` keeps a standing per brain.
                       ``aux_consultants`` lists every aux brain on a connected device
                       (``talk.py --aux``, ``chat.py --aux``, ``live.py --aux``).
``Nerves``             the one-way feed from the coordinator to the self's body schema
                       (``brain/selfhood/body.py``): reads ``status()`` and updates the
                       ``Body``; the self holds only ``Body.view()``. ``embody`` builds
                       one for a conversation — starting the coordinator when devices
                       are enrolled, so a device the owner adds joins the body with no
                       flag.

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
only generate text with the model and device the owner chose (an aux brain: complete a
text prompt on the one device and aux brain the owner named). It cannot submit other
work, choose a device, or enroll anything.

The coordinator is this process's: the one set with ``use`` (tests, or an owner who
started one), else one started on first need from ``~/.brain/devices.json`` on
``BRAIN_COORDINATOR_PORT`` (default 47475). Run no separate ``python -m
brain.distributed coordinator`` on the same port while training with a remote teacher.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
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


class _Remote:
    """What every remote object shares: requests through the owner's coordinator, and
    failing quietly — no device, a vanished device, or a slow answer give None, said
    once per outage, and "back" is said once when a device answers again.

    Subclasses set ``device_name``, ``timeout``, ``grace``, ``log``, ``_coordinator``
    and the bookkeeping attributes in their own ``__init__``, and say what they ask for
    (``_capability_params``), what a missing device means (``_absent``), and what to
    check on an answer (``_check``)."""

    remote = True
    role = "instrument"

    def _capability_params(self) -> dict:
        raise NotImplementedError

    def _needs(self) -> dict:
        return {} if self.device_name == "auto" else {"device": self.device_name}

    def _capable(self, kind: str) -> List[str]:
        return self._coordinator.capable(kind, self._capability_params(), self._needs())

    def _absent(self) -> str:
        return ("no device hosting it is connected and available"
                if self.device_name == "auto" else
                f"{self.device_name} is not connected, is paused by its owner's "
                f"limits, or does not host it")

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
        """A request ended in an error. A vocabulary mismatch is said once and stops every later
        request this run (retrying could not make the vocabularies agree); anything else counts as an
        outage."""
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
        """Send a task of ``kind`` to the coordinator; returns a future of its decoded answer. The future
        holds None at once when the vocabularies were found not to match, when no capable device is
        connected, or when the task could not be submitted."""
        if self.mismatch is not None:
            return _finished(None)
        if not self._capable(kind):
            self._lost(self._absent())
            return _finished(None)
        try:
            inner = self._coordinator.submit(kind, params, body, needs=self._needs())
        except Exception as error:
            self._lost(f"could not submit ({type(error).__name__}: {error})")
            return _finished(None)
        future = _chain(inner, lambda result: self._accept(result, decode))
        future.kind = kind  # type: ignore[attr-defined]
        return future

    def _check(self, result) -> None:
        """Raise if ``result`` is not an answer to what this object asked."""

    def _remember(self, meta: dict, result) -> None:
        self.reported = dict(meta)
        self.reported["seconds"] = result.seconds

    def _accept(self, result, decode: Callable):
        meta = dict(result.meta or {})
        self._check(result)
        value = decode(meta, result.body)
        self._remember(meta, result)
        self._back(result.device)
        return value

    def _wait(self, future: Optional[concurrent.futures.Future]):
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
                self._cancel(future)
                self._lost(f"no answer within {self.timeout:g} s")
                return None
            if kind is None or self._capable(kind):
                gone_since = None
            else:
                gone_since = gone_since if gone_since is not None else now
                if now - gone_since >= self.grace:
                    self._cancel(future)
                    self._lost("the device hosting it disconnected")
                    return None

    def _cancel(self, future) -> None:
        inner = getattr(future, "inner", None)
        task = getattr(inner, "task_id", None)
        if task is not None:
            try:
                self._coordinator.cancel(task)
            except Exception:
                pass
        future.cancel()


class RemoteModel(_Remote):
    """A model hosted on an enrolled device, with the ``Instruments`` duck type.

    ``placement`` is where on the worker: ``auto`` (its GPU if its owner allowed one),
    ``gpu`` (only such a worker) or ``cpu``.
    """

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
        """``remote:<device>:<model>``, as the owner names it."""
        return f"remote:{self.device_name}:{self.model}"

    @property
    def quantization(self) -> str:
        """The quantization the device reports it loaded, or the one asked for until it says."""
        return str(self.reported.get("quantization") or f"{self.quantize} (asked)")

    def describe(self) -> str:
        """Where the model runs and what the device says it loaded, in one line."""
        where = self.served_by or (
            "any device hosting it" if self.device_name == "auto" else self.device_name)
        what = self.reported.get("describe") or "not loaded there yet"
        return f"remote on {where}: {what}"

    def parameters(self):
        """No parameters: nothing of the model lives in this process."""
        return iter(())                            # nothing of it lives here

    def _capability_params(self) -> dict:
        return {"model": self.model, "device": self.placement}

    def capable(self, kind: str) -> List[str]:
        """The connected devices that can take a task of ``kind`` for this model now."""
        return self._capable(kind)

    def wait(self, future: Optional[concurrent.futures.Future]):
        """The value of a request, or None — never later than ``timeout``, and within
        about ``grace`` seconds of the last device that could answer disappearing."""
        return self._wait(future)

    def cancel(self, future) -> None:
        """Withdraw a request whose answer is no longer wanted."""
        self._cancel(future)

    # ------------------------------------------------------------- answers
    def _check(self, result) -> None:
        meta = result.meta or {}
        if meta.get("fingerprint") != self.fingerprint:
            # The worker checks this before computing; checked again on arrival.
            from .distributed.models import MISMATCH

            raise RuntimeError(f"{MISMATCH}: {result.device} answered in vocabulary "
                               f"{str(meta.get('fingerprint'))[:12]}")

    def _remember(self, meta: dict, result) -> None:
        self.reported = {k: meta.get(k) for k in ("quantization", "describe", "placement",
                                                  "vocab_size")}
        self.reported["seconds"] = result.seconds

    # ------------------------------------------------------------ generation
    def request_text(self, input_ids: torch.Tensor, max_new_tokens: int = 128,
                     greedy: bool = False, temperature: float = 0.7, top_p: float = 0.9
                     ) -> concurrent.futures.Future:
        """Ask a device to continue ``input_ids``; returns a future of the generated texts (or of None,
        as ``_submit`` says)."""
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
        """The remote teacher a ``TeacherSpec`` names (``remote:<device|auto>:<model>``), placed on the
        device's GPU or CPU as the spec's ``device`` asks."""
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
        """Never valid: a remote teacher sends top-k targets (``request``), not logits."""
        raise RuntimeError("a remote teacher sends top-k targets, not logits")

    def release(self, wait: float = 60.0) -> List[str]:
        """Ask the device that hosts it (the one named, else the one that last answered) to let it
        go and free its card (``release_models``: the morning, before the senses take that card
        back, ``brain/night_teacher.py``). The names it let go; [] when none was asked or none
        answered in ``wait`` seconds (the device then lets it go itself, idle: ``--release-after``)."""
        device = self.device_name if self.device_name != "auto" else getattr(self, "served_by", None)
        if not device:
            return []
        try:
            answer = self._coordinator.submit("release_models", {}, b"", needs={"device": device})
            result = answer.result(timeout=wait)
        except Exception as error:  # noqa: BLE001 — the device lets it go itself when idle
            self.log(f"Remote {self.role} {self.name}: {device} was not asked to let it go ({error})")
            return []
        return [str(n) for n in ((result.meta or {}).get("released") or [])]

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


# ------------------------------------------------------------------ aux brains
#: ``remote:<device>:aux:<NAME>`` — the spelling of one aux brain on the command line.
AUX_PREFIX = "aux:"
_DEVICE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_AUX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")


def aux_spec(device: str, aux: str) -> str:
    """How an aux brain is named on the command line: ``remote:<device>:aux:<NAME>``."""
    return f"remote:{device}:{AUX_PREFIX}{aux}"


class RemoteAuxBrain(_Remote):
    """An aux brain: a small model one enrolled device serves with llama.cpp or Ollama.

    Text in, text out: ``complete(prompt, max_new_tokens=, temperature=, top_p=)`` is
    what ``Instruments`` calls on a text-native model. It reaches exactly one aux brain
    on exactly one device, both named by the owner — never another device, never
    another kind of work. While its device is away (not connected, paused by its
    owner's limits, unplugged where it works only while charging) it answers ``""`` at
    once, which the self hears as a consultant that did not help; when the device is
    back it answers again.
    """

    role = "aux brain"

    def __init__(self, device: str, aux: str, *, coordinator=None, timeout: float = 120.0,
                 grace: float = 2.0, stop: Optional[List[str]] = None,
                 log: Callable[[str], None] = print):
        if device == "auto":
            raise ValueError("an aux brain is named by its device: "
                             "remote:<device>:aux:<NAME>, not auto")
        if not _DEVICE.fullmatch(device or ""):
            raise ValueError(f"device {device!r}: the name it was paired under")
        if not _AUX.fullmatch(aux or ""):
            raise ValueError(f"aux brain {aux!r}: letters, digits, '.', '_' or '-'")
        self.device_name = device
        self.aux = aux
        self.timeout = float(timeout)
        self.grace = float(grace)
        # Where an answer ends: the consultation prompt asks one question and wants one
        # answer, and a small model left alone writes the next question itself.
        self.stop = list(stop) if stop is not None else ["\nQuestion:"]
        self.log = log
        self._coordinator = coordinator if coordinator is not None else shared_coordinator()
        self.reported: dict = {}
        self.served_by: Optional[str] = None
        self.outage: Optional[str] = None
        self.mismatch: Optional[str] = None
        self.served = 0
        self.missed = 0
        self._said = threading.Lock()

    @property
    def name(self) -> str:
        """``<device>/<NAME>``: what the self calls it, and keeps a standing for."""
        return f"{self.device_name}/{self.aux}"

    @property
    def advisor_name(self) -> str:
        """The name the self's advisors keep its standing under: its ``name``."""
        return self.name

    @property
    def spec(self) -> str:
        """Its command-line spec, ``remote:<device>:aux:<NAME>``."""
        return aux_spec(self.device_name, self.aux)

    def describe(self) -> str:
        """Which aux brain on which device, and the model it reports, in one line."""
        model = self.reported.get("model") or "model not reported yet"
        return f"aux brain {self.aux} on {self.device_name}: {model}"

    @property
    def available(self) -> bool:
        """Whether its device is connected and taking work right now."""
        return bool(self._capable("complete"))

    def _capability_params(self) -> dict:
        return {"aux": self.aux}

    def _absent(self) -> str:
        return (f"{self.device_name} is not connected, is paused by its owner's limits, "
                f"or has no aux brain named {self.aux!r}")

    def _without(self) -> str:
        return "The self hears nothing from it until its device is back."

    def _resumed(self) -> str:
        return "it answers again."

    def _check(self, result) -> None:
        if (result.meta or {}).get("aux") != self.aux:
            raise RuntimeError(f"{result.device} answered for aux brain "
                               f"{(result.meta or {}).get('aux')!r}, not {self.aux!r}")

    def _remember(self, meta: dict, result) -> None:
        self.reported = {k: meta.get(k) for k in ("backend", "model", "tokens", "cut")}
        self.reported["seconds"] = result.seconds

    def complete(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.4,
                 top_p: float = 0.9, **_ignored) -> str:
        """Its continuation of ``prompt``, or ``""`` if it could not answer in time."""
        if not isinstance(prompt, str) or not prompt:
            return ""
        params = {"aux": self.aux, "max_new_tokens": max(1, min(int(max_new_tokens), 4096)),
                  "temperature": float(min(max(temperature, 0.0), 2.0)),
                  "top_p": float(min(max(top_p, 0.0), 1.0))}
        if self.stop:
            params["stop"] = list(self.stop)
        future = self._submit("complete", params, prompt.encode("utf-8"),
                              lambda meta, raw: raw.decode("utf-8", errors="replace"))
        return str(self._wait(future) or "")


def aux_consultants(wait: float = 10.0, coordinator=None,
                    log: Callable[[str], None] = print) -> List[str]:
    """``remote:<device>:aux:<NAME>`` for every aux brain on the owner's connected
    devices — waiting up to ``wait`` seconds for the enrolled devices to find this
    process's coordinator first (each is offered once it has said hello). What
    ``--aux`` adds to the consultants."""
    coordinator = coordinator if coordinator is not None else shared_coordinator()
    enrolled = {d.id for d in coordinator.registry.devices() if not d.revoked}
    deadline = time.monotonic() + max(0.0, float(wait))
    while enrolled and time.monotonic() < deadline:
        try:
            if enrolled <= set(coordinator.sessions):
                break
        except RuntimeError:          # a device connected while this looked
            pass
        time.sleep(0.1)
    found = coordinator.aux_brains()
    specs = []
    for entry in found:
        device, name = str(entry.get("device")), str(entry.get("name"))
        if not (_DEVICE.fullmatch(device) and _AUX.fullmatch(name)):
            continue
        state = ("answering" if entry.get("healthy") else
                 "not checked" if entry.get("healthy") is None else "not answering")
        what = " ".join(str(x) for x in (entry.get("backend"), entry.get("model")) if x)
        log(f"  aux brain {device}/{name}: {what} ({state})")
        specs.append(aux_spec(device, name))
    if not specs:
        log(f"  no aux brain on a connected device ({len(coordinator.sessions)} of "
            f"{len(enrolled)} enrolled device(s) connected)")
    return specs


def with_aux(consult: List[str], aux: bool, wait: float = 10.0) -> List[str]:
    """The consultants an entry point was given, plus every connected aux brain if
    ``aux`` (``--aux``) — each once."""
    consult = list(consult or [])
    if aux:
        print("Aux brains on the owner's devices:")
        consult += [spec for spec in aux_consultants(wait) if spec not in consult]
    return consult


def remote_instrument(spec: str, **options) -> Optional[_Remote]:
    """``remote:<device|auto>:<model>`` as an instrument, or ``remote:<device>:aux:<NAME>``
    as an aux brain; None (said why) if a model's tokenizer cannot be loaded here, the
    name is malformed, or no coordinator can be started. A device that is not connected
    yet is not a failure: the instrument answers once it is."""
    try:
        device, model = split_remote(spec)
        if model.startswith(AUX_PREFIX):
            brain = RemoteAuxBrain(device, model[len(AUX_PREFIX):], **options)
            print(f"  {spec}: as {brain.name}, "
                  + ("its device is connected" if brain.available else
                     "its device is not connected yet"))
            return brain
        instrument = RemoteModel(device, model, **options)
    except Exception as error:
        print(f"  could not use {spec}: {type(error).__name__}: {error}")
        return None
    hosts = instrument.capable("generate")
    print(f"  {spec}: " + (f"hosted on {', '.join(hosts)}" if hosts else
                           "no device hosting it is connected yet"))
    return instrument


# ------------------------------------------------------------------- the body
def local_capabilities() -> Optional[dict]:
    """This machine measured the way an enrolled device measures itself (the device
    layer's own probe), or None where that cannot run — the body then measures this
    machine itself (``brain.selfhood.body.probe_here``)."""
    try:
        from .distributed.capabilities import probe

        return probe()
    except Exception:
        return None


class Nerves:
    """What this process's coordinator sees of the owner's devices, carried one way into
    the self's body schema.

    The owner's code, not the self's: it holds the coordinator and the ``Body``, reads
    ``status()`` every ``interval`` seconds on a daemon thread, and calls
    ``Body.update``. The self is given ``body.view()`` — read-only, and with no way back
    to the coordinator — so knowing its body gives it no power over any part of it.
    ``refresh()`` does one update now (and returns its events).
    """

    def __init__(self, body=None, coordinator=None, *, interval: float = 0.5,
                 log: Optional[Callable[[str], None]] = None):
        from .selfhood.body import Body

        self.body = body if body is not None else Body(local=local_capabilities())
        self._coordinator = coordinator
        self.interval = float(interval)
        self.log = log
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def fed(self) -> bool:
        """Whether a coordinator feeds this body (else it is this machine alone)."""
        return self._coordinator is not None

    def refresh(self) -> list:
        """Update the body from the coordinator's status now, log what changed, and return those events.
        Nothing happens without a coordinator, or when its status cannot be read (the body stays as it
        was)."""
        if self._coordinator is None:
            return []
        try:
            rows = self._coordinator.status()
        except Exception:                   # a coordinator stopping: keep the last body
            return []
        events = self.body.update(rows)
        if self.log is not None:
            for event in events:
                self.log(f"  [body] {event.text}")
        return events

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.refresh()

    def start(self) -> "Nerves":
        """Start refreshing the body every ``interval`` seconds on a daemon thread (once; only with a
        coordinator)."""
        if self._coordinator is not None and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="body-nerves",
                                            daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the refreshing thread, waiting up to two seconds for it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


def embody(coordinator=None, *, interval: float = 0.5,
           log: Callable[[str], None] = print) -> Nerves:
    """The self's body schema for a conversation, kept current: this machine, and the
    owner's enrolled devices as this process's coordinator sees them.

    The coordinator is the one already in use — set with ``use``, or started for
    ``--aux`` or a ``remote:`` instrument — and if there is none while devices are
    enrolled in ``~/.brain/devices.json``, one is started here: that is what makes a
    device the owner adds part of the body, and its aux brain a consultant, with no flag
    and no restart. With nothing enrolled, or the port held by another process (a
    training run with a remote teacher), the body is this machine alone, and that is
    said."""
    if coordinator is None:
        with _LOCK:
            coordinator = _COORDINATOR
    if coordinator is None:
        try:
            from .distributed.devices import Registry

            enrolled = [d for d in Registry().devices() if not d.revoked]
        except Exception:
            enrolled = []
        if enrolled:
            try:
                coordinator = shared_coordinator()
            except Exception as error:
                log(f"Body: this machine alone — the coordinator for {len(enrolled)} "
                    f"enrolled device(s) could not start ({type(error).__name__}: "
                    f"{error}).")
    nerves = Nerves(coordinator=coordinator, interval=interval)
    if nerves.fed:
        nerves.refresh()
        nerves.start()
    return nerves
