"""Acting: tools, instruments, and the self that decides between them.

The arrangement here is the opposite of the usual one. An LLM agent normally puts a
large model at the centre of a loop and hands it tools. In this system the *self* is at
the centre — the interoceptive state, the affect appraised from it, the metacognitive
estimate of its own reliability, and the policy trained on whether understanding
improved — and a borrowed language model is one of seven things that policy can decide
to do.

That is a mechanical claim, not a framing. ``brain/agency/mind.py`` runs the loop, and
nothing asks a model for knowledge unless ``BasalGanglia.policy`` selects ``consult`` or
``use_tool``. The voice, when there is one, words every reply — but it is handed only
what the self decided to say, not the conversation, and told to add nothing. Every
call is logged with its purpose and checked from records (``who_decides`` in
``brain/eval/selfhood.py``). Whether a choice was worth making is scored like every
other action, by what it did to the self, so an instrument that never helps stops being
chosen.
"""

from .tools import Tool, ToolBox, ToolResult

__all__ = ["Tool", "ToolBox", "ToolResult"]
