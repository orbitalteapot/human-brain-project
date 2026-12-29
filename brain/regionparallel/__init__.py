"""Senses on other machines, the core here — frozen encoders served by many hosts, or
trainable senses trained apart.

The design and what was measured are in ``docs/region-parallel.md``.

**Frozen encoders (the primary path).** The senses are frozen pretrained encoders
(DINOv2, Whisper's encoder: ``encoders``). Any number of region hosts serve them as
forward-only feature servers; ``features.FeaturePool`` shards each batch's windows over
them in proportion to measured throughput, prefetches ahead, re-shards when a host
leaves and takes one that joins. No gradient crosses the network.

**Trainable senses.** In one paragraph:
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
``encoders``    frozen DINOv2 / Whisper encoders from a spec (pretrained or stand-in)
``features``    ``FeaturePool``: shards, prefetch, re-sharding, ``encode(window_ids)``
``launch``      ``train.py --split`` / ``scripts/preflight.py --split``
``pipeline``    the workspace's layers in stages over core shards (``CorePipeline``, ``serve``)
``devicemap``   the whole brain across a machine's cards in one process, by one device map
``remote``      parts of the brain (regions, stack layers) on core shards, over the core link

Owner's tooling only. The being cannot place, start or command a region: nothing under
``brain/agency`` imports this package (a test enforces it).
"""
