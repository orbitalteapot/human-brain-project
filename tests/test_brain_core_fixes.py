"""Bugs found while explaining the brain's core (``brain/*.py``, ``brain/interface``, ...):
each test fails on the code as it was before its fix."""

import asyncio
import threading
import time


def _loop_in_a_thread():
    """An event loop running on its own thread, as the dashboard's server runs beside the
    trainer (``brain/cli.py``: ``start_dashboard``)."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return loop, thread


def _stop(loop, thread) -> None:
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def test_a_frame_published_from_the_trainers_thread_wakes_a_waiting_browser_at_once():
    """The trainer publishes on its own thread; a browser waits on the server's event loop.
    Setting the loop's future from the trainer's thread did not wake the loop, so the browser
    got the frame only when its wait timed out (20 s on the page): the dashboard lagged."""
    from brain.interface import Broadcast

    broadcast = Broadcast()
    loop, thread = _loop_in_a_thread()
    try:
        pending = asyncio.run_coroutine_threadsafe(
            broadcast.wait(broadcast.version, timeout=10.0), loop)
        deadline = time.monotonic() + 5.0
        while not broadcast._waiters and time.monotonic() < deadline:
            time.sleep(0.01)
        assert broadcast._waiters, "the browser never started waiting"
        started = time.monotonic()
        broadcast.publish({"step": 1})
        version, frame = pending.result(timeout=15.0)
        assert (version, frame) == (1, {"step": 1})
        assert time.monotonic() - started < 2.0
    finally:
        _stop(loop, thread)


def test_a_wait_that_times_out_leaves_no_waiter_behind():
    """A conversation's page never publishes a training frame, so each browser's wait ends
    by timing out; every one of those left its future in the list for good."""
    from brain.interface import Broadcast

    broadcast = Broadcast()
    for _ in range(3):
        assert asyncio.run(broadcast.wait(broadcast.version, timeout=0.01)) == (0, {})
    assert broadcast._waiters == []
