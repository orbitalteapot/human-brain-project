"""Frozen pretrained sense encoders — defined in ``brain/regions/frozen.py``.

They moved beside the senses that read them (the brain's borrowed senses need their
specs and geometry, and the agency must not import this package even indirectly). The
feature hosts and the ``FeaturePool`` import them from here as before.
"""

from ..regions.frozen import (  # noqa: F401
    HEARING,
    IMAGENET_MEAN,
    IMAGENET_STD,
    KINDS,
    PRETRAINED,
    SPEAKER,
    SPEAKER_MODEL,
    VISION,
    HearingEncoder,
    SpeakerEncoder,
    VisionEncoder,
    build_encoder,
    constructed,
    feature_bytes,
    feature_width,
    frames_per_window,
    grid_side,
    key,
    pretrained_specs,
    raw_only,
    spec_parameters,
    speaker_spec,
    speaker_stand_in_spec,
    specs_for,
    stand_in_specs,
    to_device,
    voice_specs,
)
