"""``python -m brain.growth room | grow | status | fit`` — the owner's view of growing the core.

    python -m brain.growth room --checkpoint checkpoints/life.pt     # room to grow, here, now
    python -m brain.growth grow --checkpoint checkpoints/life.pt --plan   # what it would grow to
    python -m brain.growth grow --checkpoint checkpoints/life.pt          # ask for it: nights do it
    python -m brain.growth fit --request machines.json               # what ./hbp fit counts

``./hbp check`` prints ``room``; ``./hbp grow`` runs ``grow`` in the life's container, and
``./hbp fit`` runs ``fit`` there (brain/growth/fit.py).
"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
