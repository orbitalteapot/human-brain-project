"""Acting: tools, instruments, and the self that decides between them.

The arrangement here is the opposite of the usual one. An LLM agent normally puts a
large model at the centre of a loop and hands it tools. In this system the *self* is at
the centre — the interoceptive state, the affect appraised from it, the metacognitive
estimate of its own reliability, and the policy trained on whether understanding
improved — and a borrowed language model is one of seven things that policy can decide
to do.

That is a mechanical claim, not a framing. ``brain/agency/mind.py`` runs the loop, and
nothing calls a model unless ``BasalGanglia.policy`` selects ``consult``. Whether the
selection was worth making is scored like every other action, by the learning progress
that followed, so an instrument that never helps stops being chosen.
"""

from .tools import Tool, ToolBox, ToolResult

__all__ = ["Tool", "ToolBox", "ToolResult"]
