"""The self-system: curiosity and affect made real, and a self that persists.

Four modules, each answering an objection to the previous design.

``interoception``   The brain's own state becomes workspace tokens. Before this the
                    interoceptive channel carried literal zeros, so self-directed
                    attention was not merely untrained but mechanically impossible.
``affect``          Core affect derived from appraisal, grounded in measurable prosody,
                    and wired to three causal outlets so a feeling changes something.
``metacognition``   A confidence signal trained against its own measured correctness.
                    The one component here that carries a falsifiable claim.
``self_model``      Autobiography, capability, and source memory, persisting across
                    sessions and architecture changes. This is what "over time" means.
``agency``          The difference the being's own attention makes, from a forward model
                    that was already in the repository and had never once been called.
``introspection``   A learned sense that something is off in its own processing, read
                    from the core's state and felt as the ``disturbance`` channel.
``body``            The body schema: the parts it has (this machine and the owner's
                    enrolled devices) and what each can do, from measured capabilities.

What this is not: a claim about consciousness or experience. Every assertion the system
makes about itself is scored against a measured quantity by ``brain/eval/selfhood.py``,
with a chance baseline stated. A self-report that does not track the measurement is
confabulation, and the suite is built to catch exactly that.
"""

from .affect import (
    APPRAISALS,
    Affect,
    AffectCore,
    appraisal_forecast_loss,
    prosody_loss,
    prosody_targets,
)
from .agency import AgencyModel, agency_loss, counterfactual_separation
from .body import Body, BodyView
from .interoception import (
    CHANNEL_INDEX,
    CHANNELS,
    InteroceptiveEncoder,
    InteroceptiveMonitor,
    InteroceptiveState,
    widen,
)
from .introspection import Introspection, introspection_loss
from .metacognition import (
    CorrectnessLog,
    Metacognition,
    adaptive_calibration_error,
    brier_score,
    confidence_auroc,
    confidence_loss,
    error_forecast_loss,
    expected_calibration_error,
    meta_ratio,
    prediction_evidence,
)
from .self_model import (
    SOURCES,
    Competence,
    SelfEpisode,
    SelfModel,
    SelfNarrator,
)

__all__ = [
    "APPRAISALS",
    "Affect",
    "AffectCore",
    "AgencyModel",
    "Body",
    "BodyView",
    "CHANNELS",
    "CHANNEL_INDEX",
    "Competence",
    "CorrectnessLog",
    "InteroceptiveEncoder",
    "InteroceptiveMonitor",
    "InteroceptiveState",
    "Introspection",
    "Metacognition",
    "SOURCES",
    "SelfEpisode",
    "SelfModel",
    "SelfNarrator",
    "adaptive_calibration_error",
    "agency_loss",
    "appraisal_forecast_loss",
    "brier_score",
    "confidence_auroc",
    "confidence_loss",
    "counterfactual_separation",
    "error_forecast_loss",
    "expected_calibration_error",
    "introspection_loss",
    "meta_ratio",
    "prediction_evidence",
    "prosody_loss",
    "prosody_targets",
    "widen",
]
