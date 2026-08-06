"""One module per section of the brain.

``MotorCortex`` is gone: with no body there are no limbs to drive. Its role passes to
``VocalCortex``, which is the anatomically honest inheritance — the motor cortex is what
drives the larynx — and keeps speaking symmetric with hearing.
"""

from .amygdala import Amygdala
from .association_cortex import AssociationCortex
from .auditory_cortex import AuditoryCortex
from .basal_ganglia import ACTIONS, BasalGanglia
from .brainstem import Brainstem
from .cerebellum import Cerebellum
from .hippocampus import Hippocampus
from .hypothalamus import DRIVES, Hypothalamus
from .inquiry import KINDS, InquiryCortex
from .language_cortex import LanguageCortex
from .language_production import LanguageProductionCortex
from .prefrontal_cortex import PerceiverPool, PrefrontalCortex
from .thalamus import Thalamus
from .visual_cortex import SlotAttention, VisualCortex, sincos_2d_position
from .vocal_cortex import VocalCortex

__all__ = [
    "ACTIONS",
    "Amygdala",
    "AssociationCortex",
    "AuditoryCortex",
    "BasalGanglia",
    "Brainstem",
    "Cerebellum",
    "DRIVES",
    "Hippocampus",
    "Hypothalamus",
    "InquiryCortex",
    "KINDS",
    "LanguageCortex",
    "LanguageProductionCortex",
    "PerceiverPool",
    "PrefrontalCortex",
    "SlotAttention",
    "Thalamus",
    "VisualCortex",
    "VocalCortex",
    "sincos_2d_position",
]
