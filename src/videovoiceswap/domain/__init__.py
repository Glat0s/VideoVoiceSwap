"""Domain data models for VideoVoiceSwap (pure Python, framework-independent)."""

from videovoiceswap.domain.markers import (
    RirMarker,
    RirMode,
    SegmentEffects,
    SimulatedRirParams,
    VoiceMarker,
)
from videovoiceswap.domain.params import (
    AutomationConfig,
    DemucsParams,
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
    "AutomationConfig",
    "DemucsParams",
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
