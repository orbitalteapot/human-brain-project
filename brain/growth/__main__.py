"""``python -m brain.growth room | plan | grow`` — the owner's view of growing the core.

    python -m brain.growth room --checkpoint checkpoints/life.pt     # room to grow, here, now
    python -m brain.growth grow --checkpoint checkpoints/life.pt --plan   # what it would grow to
    python -m brain.growth grow --checkpoint checkpoints/life.pt          # ask for it: nights do it

``./hbp check`` prints ``room``; ``./hbp grow`` runs ``grow`` in the life's container.
"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
