"""Reusable Hierarchical Preference Priors for Cross-Embodiment Skill Discovery.

Implements M1-M6 and Gates 1-4 on top of the existing DoDont and METRA
replications in Python 3.8+ / PyTorch 2.0.1+ / MuJoCo 2.2.2+.
"""

from hierarchical_dodont.canonical import (
    CANONICAL_DIM,
    CANONICAL_SCHEMA_VERSION,
    CanonicalFKExtractor,
    CanonicalNormalizer,
    IncompatibleEmbodimentError,
    validate_morphology,
)
from hierarchical_dodont.embodiments import (
    EMBODIMENT_REGISTRY,
    ONLINE_TARGET_EMBODIMENTS,
    SOURCE_FIT_EMBODIMENTS,
    SOURCE_VAL_EMBODIMENTS,
    EmbodimentSpec,
    get_embodiment,
)

__all__ = [
    "CANONICAL_DIM",
    "CANONICAL_SCHEMA_VERSION",
    "CanonicalFKExtractor",
    "CanonicalNormalizer",
    "IncompatibleEmbodimentError",
    "validate_morphology",
    "EMBODIMENT_REGISTRY",
    "ONLINE_TARGET_EMBODIMENTS",
    "SOURCE_FIT_EMBODIMENTS",
    "SOURCE_VAL_EMBODIMENTS",
    "EmbodimentSpec",
    "get_embodiment",
]
