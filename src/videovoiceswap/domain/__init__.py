"""Domain data models for VideoVoiceSwap (pure Python, framework-independent)."""

from videovoiceswap.domain.markers import (
    RirMarker,
    RirMode,
    SegmentEffects,
    SimulatedRirParams,
    VoiceMarker,
)
from videovoiceswap.domain.params import (
    DemucsParams,
    EnvironmentPreset,
    SceneDetectParams,
    VCParams,
)
from videovoiceswap.domain.project import ProjectState

__all__ = [
    "DemucsParams",
    "EnvironmentPreset",
    "ProjectState",
    "RirMarker",
    "RirMode",
    "SceneDetectParams",
    "SegmentEffects",
    "SimulatedRirParams",
    "VCParams",
    "VoiceMarker",
]
