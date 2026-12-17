"""Processing parameter dataclasses."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class EnvironmentPreset(StrEnum):
    LIVING_ROOM = "Living Room"
    STUDIO = "Studio"
    LARGE_HALL = "Large Hall"
    OUTSIDE = "Outside"

    @property
    def default_room_dim(self) -> list[float]:
        mapping: dict[EnvironmentPreset, list[float]] = {
            EnvironmentPreset.LIVING_ROOM: [6.0, 4.0, 2.8],
            EnvironmentPreset.STUDIO: [4.0, 3.5, 2.6],
            EnvironmentPreset.LARGE_HALL: [18.0, 12.0, 6.0],
            EnvironmentPreset.OUTSIDE: [100.0, 100.0, 20.0],
        }
        return list(mapping[self])


@dataclass(slots=True)
class VCParams:
    """Parameters for Seed-VC zero-shot voice conversion."""

    diffusion_steps: int = 25
    length_adjust: float = 1.0
    inference_cfg_rate: float = 0.7
    f0_condition: bool = False
    auto_f0_adjust: bool = True
    pitch_shift: int = 0
    reduce_source_echo: bool = False
    source_echo_rt60_threshold: float = 0.7

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VCParams:
        return cls(
            diffusion_steps=int(data.get("diffusion_steps", 25)),
            length_adjust=float(data.get("length_adjust", 1.0)),
            inference_cfg_rate=float(data.get("inference_cfg_rate", 0.7)),
            f0_condition=bool(data.get("f0_condition", False)),
            auto_f0_adjust=bool(data.get("auto_f0_adjust", True)),
            pitch_shift=int(data.get("pitch_shift", 0)),
            reduce_source_echo=bool(data.get("reduce_source_echo", False)),
            source_echo_rt60_threshold=float(data.get("source_echo_rt60_threshold", 0.7)),
        )


@dataclass(slots=True)
class SceneDetectParams:
    """Parameters for PySceneDetect video scene cut detection."""

    detector_name: str = "ContentDetector"
    content_threshold: float = 27.0
    use_auto_downscale: bool = True
    manual_downscale_factor: int = 1
    frame_skip: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneDetectParams:
        return cls(
            detector_name=str(data.get("detector_name", "ContentDetector")),
            content_threshold=float(data.get("content_threshold", 27.0)),
            use_auto_downscale=bool(data.get("use_auto_downscale", True)),
            manual_downscale_factor=max(1, int(data.get("manual_downscale_factor", 1))),
            frame_skip=max(0, int(data.get("frame_skip", 0))),
        )


@dataclass(slots=True)
class DemucsParams:
    """Parameters for Demucs original background preservation."""

    enabled: bool = False
    background_volume_ratio: float = 0.6  # 0.0..1.0 weight for original background
    model_name: str = "htdemucs"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DemucsParams:
        return cls(
            enabled=bool(data.get("enabled", False)),
            background_volume_ratio=float(data.get("background_volume_ratio", 0.6)),
            model_name=str(data.get("model_name", "htdemucs")),
        )
