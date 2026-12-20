"""Serializable project state (.vvs.json) for saving/loading sessions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from videovoiceswap.domain.markers import RirMarker, VoiceMarker
from videovoiceswap.domain.params import (
    AcousticTrackingParams,
    DemucsParams,
    EnvironmentPreset,
    PerformanceConfig,
    SceneDetectParams,
    VCParams,
)


@dataclass
class ProjectState:
    """Full state of a VideoVoiceSwap editing session."""

    input_video_path: str | None = None
    target_voice_path: str | None = None
    output_dir_path: str | None = None
    environment: EnvironmentPreset = EnvironmentPreset.LIVING_ROOM
    default_room_dim: list[float] = field(default_factory=lambda: [6.0, 4.0, 2.8])
    estimated_source_rt60: float | None = None
    use_global_speech2rir: bool = False
    global_s2r_wet_mix_pct: int = 22
    auto_rir_segment_duration_s: float = 20.0
    use_scene_cuts_for_auto_rir: bool = False
    scene_cuts_s: list[float] = field(default_factory=list)
    vc_params: VCParams = field(default_factory=VCParams)
    scene_detect_params: SceneDetectParams = field(default_factory=SceneDetectParams)
    acoustic_tracking: AcousticTrackingParams = field(default_factory=AcousticTrackingParams)
    demucs_params: DemucsParams = field(default_factory=DemucsParams)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    voice_markers: list[VoiceMarker] = field(default_factory=list)
    rir_markers: list[RirMarker] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "input_video_path": self.input_video_path,
            "target_voice_path": self.target_voice_path,
            "output_dir_path": self.output_dir_path,
            "environment": self.environment.value,
            "default_room_dim": list(self.default_room_dim),
            "estimated_source_rt60": self.estimated_source_rt60,
            "use_global_speech2rir": self.use_global_speech2rir,
            "global_s2r_wet_mix_pct": self.global_s2r_wet_mix_pct,
            "auto_rir_segment_duration_s": self.auto_rir_segment_duration_s,
            "use_scene_cuts_for_auto_rir": self.use_scene_cuts_for_auto_rir,
            "scene_cuts_s": list(self.scene_cuts_s),
            "vc_params": self.vc_params.to_dict(),
            "scene_detect_params": self.scene_detect_params.to_dict(),
            "acoustic_tracking": self.acoustic_tracking.to_dict(),
            "demucs_params": self.demucs_params.to_dict(),
            "performance": self.performance.to_dict(),
            "voice_markers": [m.to_dict() for m in self.voice_markers],
            "rir_markers": [m.to_dict() for m in self.rir_markers],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectState:
        env_raw = data.get("environment", EnvironmentPreset.LIVING_ROOM.value)
        try:
            env = EnvironmentPreset(env_raw)
        except ValueError:
            env = EnvironmentPreset.LIVING_ROOM
        return cls(
            input_video_path=data.get("input_video_path"),
            target_voice_path=data.get("target_voice_path"),
            output_dir_path=data.get("output_dir_path"),
            environment=env,
            default_room_dim=[float(d) for d in data.get("default_room_dim", [6.0, 4.0, 2.8])],
            estimated_source_rt60=(
                float(data["estimated_source_rt60"])
                if data.get("estimated_source_rt60") is not None
                else None
            ),
            use_global_speech2rir=bool(data.get("use_global_speech2rir", False)),
            global_s2r_wet_mix_pct=int(data.get("global_s2r_wet_mix_pct", 30)),
            auto_rir_segment_duration_s=float(data.get("auto_rir_segment_duration_s", 20.0)),
            use_scene_cuts_for_auto_rir=bool(data.get("use_scene_cuts_for_auto_rir", False)),
            scene_cuts_s=[float(t) for t in data.get("scene_cuts_s", [])],
            vc_params=VCParams.from_dict(data.get("vc_params", {})),
            scene_detect_params=SceneDetectParams.from_dict(data.get("scene_detect_params", {})),
            acoustic_tracking=AcousticTrackingParams.from_dict(data.get("acoustic_tracking", {})),
            demucs_params=DemucsParams.from_dict(data.get("demucs_params", {})),
            performance=PerformanceConfig.from_dict(data.get("performance", {})),
            voice_markers=[VoiceMarker.from_dict(m) for m in data.get("voice_markers", [])],
            rir_markers=[RirMarker.from_dict(m) for m in data.get("rir_markers", [])],
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ProjectState:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)
