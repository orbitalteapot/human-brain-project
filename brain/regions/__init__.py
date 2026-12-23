"""One module per section of the brain.

**There is no motor region here, and nothing inherits the motor cortex's role.** With no
body there are no limbs to drive, and a vocal cortex would be no different in kind — the
motor cortex is precisely what drives the larynx, so speaking is motor output wearing a
sensory-sounding name. Both are absent by design.

What remains is a being that sees and hears, and answers in text. ``AuditoryCortex`` is
the ear and stays; ``LanguageProductionCortex`` is Broca's area and writes bytes, which
is expression without a muscle anywhere in the path.

(embodiment) A brain *given a body in a world* — the ``scene`` modality — has a motor
cortex (``motor_cortex.py``), built for it alone by ``brain/embodiment/wiring.py`` and not
exported here: every other brain is exactly as described above.
"""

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

__all__ = [
    "ACTIONS",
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
    "sincos_2d_position",
]
