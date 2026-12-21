"""Marker and segment effect domain models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class RirMode(StrEnum):
    """Acoustic impulse response application mode for a segment."""

    SPEECH2RIR = "speech2rir"
    SIMULATED = "simulated"
    DRY = "dry"


@dataclass(slots=True)
class VoiceMarker:
    """A time range in the source audio marked for voice conversion."""

    start_s: float
    end_s: float
    label: str = "Manual"

    def __post_init__(self) -> None:
        if self.end_s < self.start_s:
            self.start_s, self.end_s = self.end_s, self.start_s

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VoiceMarker:
        return cls(
            start_s=float(data["start_s"]),
            end_s=float(data["end_s"]),
            label=str(data.get("label", "Manual")),
        )


@dataclass(slots=True)
class SimulatedRirParams:
    """Room simulation parameters for pyroomacoustics ShoeBox."""

    rt60: float = 0.5
    room_dim: list[float] = field(default_factory=lambda: [6.0, 4.0, 2.8])

    def validate(self) -> None:
        if self.rt60 <= 0.0:
            raise ValueError("RT60 must be positive.")
        if len(self.room_dim) != 3 or not all(d > 0 for d in self.room_dim):
            raise ValueError("Room dimensions must be three positive numbers (X, Y, Z).")

    def to_dict(self) -> dict[str, Any]:
        return {"rt60": float(self.rt60), "room_dim": [float(d) for d in self.room_dim]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulatedRirParams:
        return cls(
            rt60=float(data.get("rt60", 0.5)),
            room_dim=[float(d) for d in data.get("room_dim", [6.0, 4.0, 2.8])],
        )


@dataclass(slots=True)
class SegmentEffects:
    """Per-segment audio processing effects for Final Mix."""

    volume_db: float = 0.0
    gain_enabled: bool = False
    gain_db: float = 0.0
    highpass_enabled: bool = False
    highpass_hz: float = 75.0
    compressor_enabled: bool = False
    compressor_threshold_db: float = -18.0
    compressor_ratio: float = 3.0
    low_shelf_db: float = 0.0
    high_shelf_db: float = 0.0
    rir_wet_mix: float = 0.22  # 0.0 (dry) .. 1.0 (wet aux send); 22% matches a natural room
    stereo_width: float = 0.70  # 0.0 (mono reverb) .. 1.0 (wide decorrelated stereo room)
    stereo_pan: float = 0.0  # -1.0 (left) .. 0.0 (center) .. +1.0 (right)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SegmentEffects:
        return cls(
            volume_db=float(data.get("volume_db", 0.0)),
            gain_enabled=bool(data.get("gain_enabled", False)),
            gain_db=float(data.get("gain_db", 0.0)),
            highpass_enabled=bool(data.get("highpass_enabled", False)),
            highpass_hz=float(data.get("highpass_hz", 75.0)),
            compressor_enabled=bool(data.get("compressor_enabled", False)),
            compressor_threshold_db=float(data.get("compressor_threshold_db", -18.0)),
            compressor_ratio=float(data.get("compressor_ratio", 3.0)),
            low_shelf_db=float(data.get("low_shelf_db", 0.0)),
            high_shelf_db=float(data.get("high_shelf_db", 0.0)),
            rir_wet_mix=float(data.get("rir_wet_mix", 0.22)),
            stereo_width=float(data.get("stereo_width", 0.70)),
            stereo_pan=float(data.get("stereo_pan", 0.0)),
        )


@dataclass(slots=True)
class RirMarker:
    """A time segment with an explicit RIR mode, parameters, and effects."""

    start_s: float
    end_s: float
    mode: RirMode = RirMode.SIMULATED
    s2r_rir_path: str | None = None
    estimated_rt60: float | None = None
    estimated_drr_db: float | None = None
    simulated_rir: SimulatedRirParams = field(default_factory=SimulatedRirParams)
    effects: SegmentEffects = field(default_factory=SegmentEffects)

    def __post_init__(self) -> None:
        if self.end_s < self.start_s:
            self.start_s, self.end_s = self.end_s, self.start_s

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_s": self.start_s,
            "end_s": self.end_s,
            "mode": self.mode.value,
            "s2r_rir_path": self.s2r_rir_path,
            "estimated_rt60": self.estimated_rt60,
            "estimated_drr_db": self.estimated_drr_db,
            "simulated_rir": self.simulated_rir.to_dict(),
            "effects": self.effects.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RirMarker:
        return cls(
            start_s=float(data["start_s"]),
            end_s=float(data["end_s"]),
            mode=RirMode(data.get("mode", RirMode.SIMULATED.value)),
            s2r_rir_path=data.get("s2r_rir_path"),
            estimated_rt60=(
                float(data["estimated_rt60"]) if data.get("estimated_rt60") is not None else None
            ),
            estimated_drr_db=(
                float(data["estimated_drr_db"])
                if data.get("estimated_drr_db") is not None
                else None
            ),
            simulated_rir=SimulatedRirParams.from_dict(data.get("simulated_rir", {})),
            effects=SegmentEffects.from_dict(data.get("effects", {})),
        )
