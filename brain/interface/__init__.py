"""The web interface: a live conversation, and a window onto training.

Replaces ``brain/viz/``, which rendered a 3D body that no longer exists. The
brain-activity readout survives — it was always the useful part, and it never depended
on there being limbs.
"""

from .server import Broadcast, create_app, serve
from .session import InteractionSession

__all__ = ["Broadcast", "InteractionSession", "create_app", "serve"]
