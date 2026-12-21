"""Domain data models for VideoVoiceSwap (pure Python, framework-independent)."""

from videovoiceswap.domain.markers import (
    RirMarker,
    RirMode,
    SegmentEffects,
    SimulatedRirParams,
    VoiceMarker,
)
from videovoiceswap.domain.params import (
    AcousticsMode,
    AcousticTrackingParams,
    AutomationConfig,
    DemucsParams,
    DereverbMethod,
    EnvironmentPreset,
    InferenceBackend,
    PerformanceConfig,
    QualityPreset,
    SceneDetectParams,
    SeparatorEngine,
    VCEngine,
    VCParams,
)
from videovoiceswap.domain.project import ProjectState

__all__ = [
    "AcousticTrackingParams",
    "AcousticsMode",
    "AutomationConfig",
    "DemucsParams",
    "DereverbMethod",
    "EnvironmentPreset",
    "InferenceBackend",
    "PerformanceConfig",
    "ProjectState",
    "QualityPreset",
    "RirMarker",
    "RirMode",
    "SceneDetectParams",
    "SegmentEffects",
    "SeparatorEngine",
    "SimulatedRirParams",
    "VCEngine",
    "VCParams",
    "VoiceMarker",
]
