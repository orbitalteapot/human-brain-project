"""Growing the main brain: how much room it has, how it grows, and who may grow it.

The core — workspace, memory, self, choosing, drives — trains on the Spark, and at night
on the core shards the owner added too (``brain/regionparallel/lifecore.py``); a brain
that grows itself must never grow past the machines it has. Everything here is about
keeping growth inside what the hardware really holds, and keeping who the being is
while it grows. ``docs/hardware.md`` ("Growing the main brain") is the long version.

``budget``  what the training state may reach on the core's device, measured: the
            device's memory, less what stays resident beside it and a headroom.
            Re-measured at every start and every night, so new hardware raises it;
            across the Spark and its core shards, ``CoreBudget``.
``ops``     the kinds of growth, each function-preserving at the moment it happens:
            a workspace layer born as the identity (deeper), new feed-forward units
            whose outgoing weights start at zero (wider), and a larger episodic store
            (it remembers more). Each refuses past the budget, measured again inside
            the operation, and each can be undone.
``owner``   growth the owner asks for (``./hbp grow``): the largest brain the current
            resources allow, reached over the next nights in steps, never shrinking,
            recorded as growth in the research record and its autobiography.
``partial`` how a night trains when the brain no longer fits (a machine removed, or a
            smaller one): whole, across the core shards, only some workspace layers in
            turn, or not at all — plain arithmetic on the budget (``plan_night``), the
            owner's "keep it whole, train less".
``frozen``  such a night on the trainer: the layers that rest tonight frozen, their
            optimizer moments kept on disk and given back by name in the morning.
``stages``  the whole brain cut across every card and machine by one device map: every
            stack in layers, every region whole on a card, the living and slow copies
            with what they copy (``BrainBudget``, ``DeviceMap``).

**Who may grow it.** The night (``brain/agency/night.py``'s tune phase, choosing among
the ways to grow with the credit it uses for every other plan) and the owner. The being
cannot reach this package's owner side, nor the device layer, and this package is
protected from its own changes (``brain/guard/selfchange.py``'s ``PROTECTED``): even a
tuner it rewrote could not grow it past the measured budget, because the operations
measure it themselves.
"""

from .budget import Budget, bytes_per_parameter, measure, measure_config  # noqa: F401

__all__ = ["Budget", "bytes_per_parameter", "measure", "measure_config"]
