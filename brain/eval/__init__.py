"""Evaluation: the difference between training and knowing whether it worked.

Losses going down is not evidence. Collapse, degenerate slot assignment, and
contrastive objectives satisfied by noise all produce clean-looking curves. Everything
here measures held-out behaviour instead, against a stated baseline.
"""

from .benchmark import GUARDED, Benchmark, RegressionAlarm
from .collapse import CollapseMonitor
from .filmqa import (
    Question,
    evaluate,
    grounding_rate,
    load_questions,
    ordering_accuracy,
    report,
    retrieval_recall,
)
from .metrics import (
    edit_distance,
    error_rate,
    mel_cepstral_distortion,
    prediction_vs_baseline,
    reading_metrics,
    retrieval_at_k,
    slot_metrics,
    transcription_metrics,
)

__all__ = [
    "Benchmark",
    "CollapseMonitor",
    "GUARDED",
    "Question",
    "RegressionAlarm",
    "edit_distance",
    "error_rate",
    "evaluate",
    "grounding_rate",
    "load_questions",
    "mel_cepstral_distortion",
    "ordering_accuracy",
    "prediction_vs_baseline",
    "reading_metrics",
    "report",
    "retrieval_at_k",
    "retrieval_recall",
    "slot_metrics",
    "transcription_metrics",
]
