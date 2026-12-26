"""Which regions may learn while the being is awake, and where the rest learns.

Continuous gradient updates on live input overwrite corpus training within hours, so
little learns by day. The policy learns from each turn (``brain/agency/mind.py``: the
basal ganglia alone); everything else waits for the night, which learns from the day with
replay of what it already knew, measures each change on held-out text and undoes it if it
forgot (``brain/agency/sleep.py``, ``brain/agency/night.py``; ``night.py``, and a life's
night inside ``run_life.py``).

A consolidator here used to promise the same for an autonomous conversation (replay
ratio, an anchor penalty, a regression alarm), but nothing ever ran it; the night is
where it happens (docs/wiring.md).
"""

from __future__ import annotations

# Modules that may keep learning while the being is awake; everything else is frozen until
# sleep. The self-system belongs here: metacognition and affect are exactly the things
# that should track the situation as it changes. "amygdala" was in this list and no longer
# exists — a name matched by nothing, which is silent rather than loud because the check is
# a membership test (tests/test_regions.py keeps every name real).
AWAKE_PLASTIC = (
    "hippocampus", "association", "basal_ganglia", "hypothalamus",
    # The self-system's parts, now regions of their own (docs/brain-anatomy.md): the felt
    # state, affect, metacognition and agency. Not its cortex: that is a big change.
    "insula", "amygdala", "anterior_cingulate", "parietal", "inquiry",
)
