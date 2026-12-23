"""Region-parallel training: the senses trained on other machines, the core here.

The design and what was measured are in ``docs/region-parallel.md``. In one paragraph:
the coordinator (``train.py --split``) keeps the core — workspace, memory, self,
choosing, prediction, drives, thalamus, brainstem, association, curiosity, reading,
speaking — and each sense placed elsewhere (vision, hearing) runs in a region host on
an enrolled device (``python -m brain.regionparallel host --join CODE``). The host
reads its own modality from its own copy of the corpus; per window it is sent the
top-down context (detached) and returns its tokens; after the core's backward it is
sent the gradient of the loss with respect to those tokens, adds its own objectives,
and steps its own optimizer under the same global clip. Traffic is the device layer's
TLS-PSK transport (``brain/distributed/transport.py``) and nothing else.

Modules:

``wire``        named tensors to bytes and back; blobs for whole states
``runner``      ``RegionRunner``: a sense trained where it runs
``handles``     the core's handle on a sense: in-process (``LocalRegion``) or on a
                host (``RemoteRegion``), and ``RegionLost``
``regionset``   ``RegionSet``: what the trainer drives; pause / fall back on loss
``corpus``      window ids, and reading them from a host's own corpus copy
``server``      ``RegionServer``: the coordinator's authenticated port for hosts
``host``        ``RegionHost``: the process on the device
``placement``   ``plan_placement(body, cfg)``: which sense goes where, and why
``assemble``    one ``brain.pt`` from the parts, and back
``launch``      ``train.py --split`` / ``scripts/preflight.py --split``

Owner's tooling only. The being cannot place, start or command a region: nothing under
``brain/agency`` imports this package (a test enforces it).
"""
