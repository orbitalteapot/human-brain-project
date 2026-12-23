"""Distributed compute: the owner's own devices, enrolled by hand, doing bounded work.

The design is ``docs/distributed.md``. In one paragraph: the owner runs ``pair`` on the
coordinator, which adds a device with its own random secret to ``~/.brain/devices.json``
and prints a join code; the owner starts a worker on that device with the code. The
worker finds the coordinator by its authenticated UDP beacon (or ``--coordinator
host:port``), connects *out* over TLS with a pre-shared key, says what it has and what
its owner allows, and then runs registered task kinds only — ``transcode``,
``vocab_count``, where its owner named a model to host, ``teacher_targets`` and
``generate``, and where its owner declared an aux brain (a small model served on the
device by llama.cpp or Ollama), ``complete`` — with validated parameters, no shell,
and no path outside its shared folder. Nothing scans the network or installs itself anywhere, and nothing under
``brain/agency/`` imports this package (a test enforces it).

Modules:

``devices``       the registry of enrolled devices, their secrets, revocation, join codes
``transport``     TLS-PSK contexts and length-prefixed, checksummed frames
``discovery``     the HMAC-authenticated beacon the coordinator broadcasts
``capabilities``  what a device has: cores, RAM, GPU, ffmpeg, disk, battery
``limits``        what a device's owner allows: CPU share, GPU, hours, charging, disk,
                  which models it may host
``tasks``         the registry of task kinds and their handlers
``models``        hosting a language model: the cache, the arithmetic, the wire format
``aux``           aux brains: relaying text to llama.cpp or Ollama on the device's
                  loopback address, bounded
``worker``        the process that runs on each device
``coordinator``   leases, retries, stragglers, cross-checks, status, and keeping a
                  model's host for its model
``fanout``        many items over this machine's threads and the devices at once (the
                  corpus scripts' ``--distributed``)

Everything in this package imports only the standard library and its own modules
at import time (``torch`` and ``tokenizers`` are optional and imported lazily, and a
worker that hosts a model reaches the brain's model code from inside ``models.py`` when
it first loads one), so the folder can be
copied to a phone and run as a top-level package: ``python -m distributed worker --join
CODE``. ``python -m brain.distributed`` works too wherever the whole project is
installed, but importing ``brain`` imports torch.
"""

PROTOCOL_VERSION = 1
DEFAULT_PORT = 47475          # the coordinator's TLS port
DEFAULT_BEACON_PORT = 47474   # the UDP beacon

__all__ = ["PROTOCOL_VERSION", "DEFAULT_PORT", "DEFAULT_BEACON_PORT"]
