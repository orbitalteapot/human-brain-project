"""Many independent items, done by this machine's threads and the owner's devices at once.

The corpus scripts' side of the layer (``scripts/transcode_life.py --distributed``,
``scripts/build_vocabulary.py --distributed``)::

    coordinator = owner_coordinator()
    fan = Fanout(coordinator, "transcode", local=transcode_here, local_workers=8,
                 remote=as_task)
    for outcome in fan.run(files):
        ...                         # outcome.value, outcome.device, outcome.error

``local(item)`` does an item here and returns its value. ``remote(item)`` returns the
``(params, body, needs)`` of a task that does it on a device, or None for an item that
must be done here (too large to ship, say).

**Nothing waits at the coordinator while this machine is idle.** An item goes to a
device only while devices have a slot for the kind (``Coordinator.capacity``, which
leaves out a device kept for model tasks), so the rest stay here for the local
threads. When the local threads run out of items they take back any task no device
has started yet (``Coordinator.withdraw``) and do it themselves.

**Failures are not dropped.** A device that fails or vanishes is retried elsewhere by
the coordinator, ``max_attempts`` times over; after that the outcome carries the
``RemoteTaskError`` — or, with ``fallback=True``, the item is done here instead (with
``outcome.remote_errors`` saying what happened on the devices). A ``local`` that raises
gives an outcome with that error.

Standard library only, like the rest of the layer.
"""

from __future__ import annotations

import collections
import errno
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

LOCAL = "local"


@dataclass
class Outcome:
    """What became of one item: the value ``local`` returned or the device's
    ``TaskResult``, who did it, the error if it failed, how long it took, and the
    ``(device, error)`` pairs of earlier attempts on devices when it was done here
    after them."""

    item: Any
    value: Any = None                  # what ``local`` returned, or the ``TaskResult``
    device: str = LOCAL                # LOCAL, or the name of the device that did it
    error: Optional[BaseException] = None
    seconds: float = 0.0
    remote_errors: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def remote(self) -> bool:
        """Whether a device did it (rather than this machine)."""
        return self.device != LOCAL


@dataclass
class _Sent:
    """An item handed to the coordinator: its future, its bytes in flight, and when it
    was sent."""

    item: Any
    future: Any
    size: int
    started: float


class Fanout:
    """Runs ``items`` through local threads and the owner's devices at once (the module
    docstring has the rules). ``local(item)`` does one here, on ``local_workers`` threads;
    ``remote(item)`` describes its task, or returns None to keep it here. ``probe`` is the
    ``(params, needs)`` the coordinator is asked about when counting the slots devices
    offer. ``size(item)`` and ``max_inflight_bytes`` bound the bytes waiting at devices
    (one item is always let through); ``lookahead`` bounds the items read ahead of the
    threads. ``fallback=True`` does an item here after the devices failed it. When nothing
    can move (no local threads and no device slot), ``on_wait`` is told so at most every
    ``wait_every`` seconds. Without a coordinator everything runs here."""

    def __init__(
        self,
        coordinator,
        kind: str,
        *,
        local: Optional[Callable[[Any], Any]] = None,
        local_workers: int = 1,
        remote: Optional[Callable[[Any], Optional[Tuple[dict, bytes, Optional[dict]]]]] = None,
        probe: Optional[Tuple[dict, Optional[dict]]] = None,
        size: Optional[Callable[[Any], int]] = None,
        max_inflight_bytes: Optional[int] = None,
        fallback: bool = False,
        lookahead: int = 64,
        poll: float = 0.05,
        on_wait: Optional[Callable[[str], None]] = None,
        wait_every: float = 30.0,
    ):
        if local is None and local_workers:
            raise ValueError("local_workers without a local function")
        self.coordinator = coordinator
        self.kind = kind
        self.local = local
        self.local_workers = int(local_workers) if local is not None else 0
        self.remote = remote if coordinator is not None else None
        self.probe_params, self.probe_needs = probe or ({}, None)
        self.size = size
        self.max_inflight_bytes = max_inflight_bytes
        self.fallback = fallback
        self.lookahead = max(1, int(lookahead))
        self.poll = poll
        self.on_wait = on_wait
        self.wait_every = wait_every

        self._cond = threading.Condition(threading.RLock())
        self._ready: "collections.deque" = collections.deque()
        self._here: "collections.deque" = collections.deque()   # (item, remote errors)
        self._sent: Dict[str, _Sent] = {}
        self._sending = 0                  # taken by the dispatcher, not yet in _sent
        self._inflight_bytes = 0
        self._fed = 0
        self._fed_all = False
        self._feed_error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._results: "queue.Queue[Outcome]" = queue.Queue()

    # ----------------------------------------------------------------- public
    def run(self, items: Iterable) -> Iterator[Outcome]:
        """Yield one ``Outcome`` per item, in the order they finish."""
        threads = [threading.Thread(target=self._feed, args=(iter(items),),
                                    name="fanout-feed", daemon=True)]
        if self.remote is not None:
            threads.append(threading.Thread(target=self._dispatch, name="fanout-dispatch",
                                            daemon=True))
        threads += [threading.Thread(target=self._work, name=f"fanout-local-{i}",
                                     daemon=True) for i in range(self.local_workers)]
        for thread in threads:
            thread.start()
        emitted = 0
        try:
            while True:
                with self._cond:
                    if self._feed_error is not None:
                        raise self._feed_error
                    finished = self._fed_all and emitted >= self._fed
                if finished:
                    break
                try:
                    outcome = self._results.get(timeout=self.poll * 4)
                except queue.Empty:
                    continue
                emitted += 1
                yield outcome
        finally:
            self._stop.set()
            with self._cond:
                sent = list(self._sent.items())
                self._sent.clear()
                self._cond.notify_all()
            for task_id, _ in sent:
                try:
                    self.coordinator.cancel(task_id)
                except Exception:
                    pass
            for thread in threads:
                thread.join(timeout=5)

    def in_flight(self) -> Dict[str, int]:
        """Items handed out and not finished: ``{"devices": n, "ready": n}``."""
        with self._cond:
            return {"devices": len(self._sent), "ready": len(self._ready) + len(self._here)}

    # ----------------------------------------------------------------- feeding
    def _feed(self, items: Iterator) -> None:
        """The feeder thread: read ``items`` into ``_ready``, at most ``lookahead`` ahead
        of the threads that take them. An error reading them is kept for ``run`` to raise,
        and the end (either way) is marked with ``_fed_all``."""
        try:
            for item in items:
                with self._cond:
                    while len(self._ready) >= self.lookahead and not self._stop.is_set():
                        self._cond.wait(self.poll * 4)
                    if self._stop.is_set():
                        return
                    self._ready.append(item)
                    self._fed += 1
                    self._cond.notify_all()
        except BaseException as error:          # reading the corpus failed: say so
            with self._cond:
                self._feed_error = error
        finally:
            with self._cond:
                self._fed_all = True
                self._cond.notify_all()

    def _emit(self, outcome: Outcome) -> None:
        self._results.put(outcome)

    # ------------------------------------------------------------------- local
    def _take_here(self) -> Optional[Tuple[Any, List[Tuple[str, str]]]]:
        """The next item for a local thread, or None when there will be no more."""
        while not self._stop.is_set():
            with self._cond:
                if self._here:
                    return self._here.popleft()
                if self._ready:
                    return self._ready.popleft(), []
                if self._fed_all and not self._sent and not self._sending:
                    return None
                candidates = sorted(self._sent.items(), key=lambda pair: pair[1].started)
            # Out of work here: take back a task no device has started.
            for task_id, sent in candidates:
                if self.coordinator.withdraw(task_id):
                    with self._cond:
                        if self._sent.pop(task_id, None) is not None:
                            self._inflight_bytes -= sent.size
                            self._cond.notify_all()
                            return sent.item, []
            with self._cond:
                self._cond.wait(self.poll)
        return None

    def _work(self) -> None:
        """A local thread: do items here until ``_take_here`` says there are none left,
        emitting each one's outcome (an exception ``local`` raised becomes the
        outcome's error)."""
        while True:
            taken = self._take_here()
            if taken is None:
                return
            item, errors = taken
            started = time.monotonic()
            try:
                value = self.local(item)
                outcome = Outcome(item, value=value, device=LOCAL, remote_errors=errors)
            except Exception as error:
                outcome = Outcome(item, device=LOCAL, error=error, remote_errors=errors)
            outcome.seconds = time.monotonic() - started
            self._emit(outcome)

    # ------------------------------------------------------------------ remote
    def _dispatch(self) -> None:
        """The dispatcher thread: hand ready items to the coordinator while devices offer
        free slots for the kind (and the bytes in flight stay under
        ``max_inflight_bytes``), asking again every ``poll`` seconds. Items it does not
        send stay in ``_ready`` for the local threads."""
        said = float("-inf")
        while not self._stop.is_set():
            try:
                slots = self.coordinator.capacity(self.kind, self.probe_params,
                                                  self.probe_needs)
            except Exception:
                slots = 0
            sent_any = False
            while not self._stop.is_set():
                with self._cond:
                    if not self._ready or len(self._sent) >= slots:
                        break
                    item = self._ready[0]
                    cost = self.size(item) if self.size is not None else 0
                    if (self.max_inflight_bytes is not None and self._sent
                            and self._inflight_bytes + cost > self.max_inflight_bytes):
                        break
                    self._ready.popleft()
                    self._sending += 1
                    self._cond.notify_all()
                try:
                    self._send(item, cost)
                finally:
                    with self._cond:
                        self._sending -= 1
                        self._cond.notify_all()
                sent_any = True
            with self._cond:
                idle = (not self.local_workers and not self._sent and self._ready
                        and slots == 0)
            now = time.monotonic()
            if idle and self.on_wait is not None and now - said >= self.wait_every:
                said = now
                self.on_wait(f"waiting for a device that can run {self.kind}")
            if not sent_any:
                with self._cond:
                    self._cond.wait(self.poll)

    def _send(self, item, cost: int) -> None:
        """Submit one item as a task and track its future. An item ``remote`` cannot
        describe fails with that error; one that must be done here, or that the
        coordinator refuses, goes to the local threads (or fails when there are none)."""
        try:
            task = self.remote(item)
        except Exception as error:
            self._emit(Outcome(item, error=error))
            return
        if task is None:
            self._here_or_fail(item, [], RuntimeError(
                "it can only be done on this machine, and there are no local workers"))
            return
        params, body, needs = task
        size = len(body) if body is not None else cost
        try:
            future = self.coordinator.submit(self.kind, params, body, needs)
        except Exception as error:
            self._here_or_fail(item, [], error)
            return
        task_id = future.task_id
        with self._cond:
            self._sent[task_id] = _Sent(item, future, size, time.monotonic())
            self._inflight_bytes += size
        future.add_done_callback(lambda done, task_id=task_id: self._landed(task_id, done))

    def _landed(self, task_id: str, future) -> None:
        """The done-callback of a sent task's future (run by the coordinator after it
        releases its lock). Emits the result, or the error; with ``fallback``, a failed
        item goes back to the local threads instead. A cancelled future (withdrawn, or the
        run stopped) emits nothing: whoever cancelled it has already taken the item."""
        if future.cancelled():
            return                                   # withdrawn, or the run was stopped
        error = future.exception()
        with self._cond:
            # Popped and, for a fallback, queued here in one step, so a local thread
            # never sees nothing left while this item is between the two.
            sent = self._sent.pop(task_id, None)
            if sent is None:
                return
            self._inflight_bytes -= sent.size
            errors = (list(getattr(error, "errors", []) or [("?", str(error))])
                      if error is not None else [])
            if error is not None and self.fallback and self.local_workers:
                self._here.append((sent.item, errors))
                self._cond.notify_all()
                return
            self._cond.notify_all()
        seconds = time.monotonic() - sent.started
        if error is None:
            result = future.result()
            self._emit(Outcome(sent.item, value=result, device=result.device,
                               seconds=seconds))
        else:
            self._emit(Outcome(sent.item, error=error, remote_errors=errors,
                               seconds=seconds))

    def _here_or_fail(self, item, errors, error: BaseException) -> None:
        if self.local_workers:
            with self._cond:
                self._here.append((item, list(errors)))
                self._cond.notify_all()
        else:
            self._emit(Outcome(item, error=error, remote_errors=list(errors)))


# ---------------------------------------------------------------- coordinator
def owner_coordinator(devices: Optional[Path] = None, port: Optional[int] = None,
                      log: Callable[[str], None] = print):
    """A coordinator for a corpus script, from the owner's registry
    (``~/.brain/devices.json``) on ``BRAIN_COORDINATOR_PORT`` (default 47475)."""
    from . import DEFAULT_PORT
    from .coordinator import Coordinator
    from .devices import Registry

    registry = Registry(devices) if devices else Registry()
    if port is None:
        port = int(os.environ.get("BRAIN_COORDINATOR_PORT", DEFAULT_PORT))
    try:
        coordinator = Coordinator(registry, port=port).start()
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"Port {port} is taken — most likely by a training run with a remote "
                f"teacher, whose process is the coordinator. Run this before or after "
                f"training, or stop that coordinator first.") from None
        raise
    host, bound = coordinator.address
    enrolled = [d for d in registry.devices() if not d.revoked]
    log(f"Coordinator on {host}:{bound} · {len(enrolled)} device(s) enrolled in "
        f"{registry.path}")
    if not enrolled:
        log("  none enrolled: everything runs on this machine. Enroll one with "
            "`python -m brain.distributed pair --name NAME`.")
    return coordinator


def wait_for_devices(coordinator, kind: str, seconds: float, params: Optional[dict] = None,
                     log: Callable[[str], None] = print) -> List[str]:
    """Up to ``seconds`` for the enrolled workers to find the coordinator (its beacon
    goes out every 5 s, and a worker that lost an earlier one backs off up to 30 s);
    returns the devices that can run ``kind`` by then."""
    needs = {"shared_folder": True} if (params or {}).get("path") is not None else None
    enrolled = sum(1 for d in coordinator.registry.devices() if not d.revoked)
    if enrolled and seconds > 0:
        log(f"  waiting up to {seconds:g} s for {enrolled} enrolled device(s) to connect")
        deadline = time.monotonic() + seconds
        while len(coordinator.sessions) < enrolled and time.monotonic() < deadline:
            time.sleep(0.25)
    found = coordinator.capable(kind, params, needs)
    log(f"  devices that can run {kind}: " + (", ".join(found) if found else "none yet")
        + " (more may join while it runs)")
    return found
