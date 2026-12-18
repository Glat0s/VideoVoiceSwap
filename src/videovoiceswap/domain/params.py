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


class QualityPreset(StrEnum):
    """One-click voice conversion quality presets."""

    HIGH_QUALITY = "High Quality (Recommended)"
    STUDIO_SINGING = "Studio / Singing (44.1 kHz F0)"
    FAST_PREVIEW = "Fast Preview"

    def to_vc_params(self) -> VCParams:
        if self == QualityPreset.STUDIO_SINGING:
            return VCParams(
                diffusion_steps=45,
                length_adjust=1.0,
                inference_cfg_rate=0.70,
                f0_condition=True,
                auto_f0_adjust=True,
                pitch_shift=0,
                reduce_source_echo=True,
                source_echo_rt60_threshold=0.65,
                match_source_loudness=True,
            )
        if self == QualityPreset.FAST_PREVIEW:
            return VCParams(
                diffusion_steps=18,
                length_adjust=1.0,
                inference_cfg_rate=0.65,
                f0_condition=False,
                auto_f0_adjust=True,
                pitch_shift=0,
                reduce_source_echo=False,
                source_echo_rt60_threshold=0.70,
                match_source_loudness=True,
            )
        return VCParams(
            diffusion_steps=35,
            length_adjust=1.0,
            inference_cfg_rate=0.70,
            f0_condition=False,
            auto_f0_adjust=True,
            pitch_shift=0,
            reduce_source_echo=True,
            source_echo_rt60_threshold=0.65,
            match_source_loudness=True,
        )


@dataclass(slots=True)
class VCParams:
    """Parameters for Seed-VC zero-shot voice conversion."""

    diffusion_steps: int = 35
    length_adjust: float = 1.0
    inference_cfg_rate: float = 0.70
    f0_condition: bool = False
    auto_f0_adjust: bool = True
    pitch_shift: int = 0
    reduce_source_echo: bool = True
    source_echo_rt60_threshold: float = 0.65
    match_source_loudness: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VCParams:
        return cls(
            diffusion_steps=int(data.get("diffusion_steps", 35)),
            length_adjust=float(data.get("length_adjust", 1.0)),
            inference_cfg_rate=float(data.get("inference_cfg_rate", 0.70)),
            f0_condition=bool(data.get("f0_condition", False)),
            auto_f0_adjust=bool(data.get("auto_f0_adjust", True)),
            pitch_shift=int(data.get("pitch_shift", 0)),
            reduce_source_echo=bool(data.get("reduce_source_echo", True)),
            source_echo_rt60_threshold=float(data.get("source_echo_rt60_threshold", 0.65)),
            match_source_loudness=bool(data.get("match_source_loudness", True)),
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

    enabled: bool = True
    background_volume_ratio: float = 0.45  # 45% original ambience + 55% swapped vocals
    model_name: str = "htdemucs"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DemucsParams:
        return cls(
            enabled=bool(data.get("enabled", True)),
            background_volume_ratio=float(data.get("background_volume_ratio", 0.45)),
            model_name=str(data.get("model_name", "htdemucs")),
        )


class InferenceBackend(StrEnum):
    """Selectable inference acceleration backend."""

    PYTORCH_FAST = "pytorch_fast"
    TORCH_COMPILE = "torch_compile"
    ONNX_CUDA = "onnx_cuda"
    ONNX_TENSORRT = "onnx_tensorrt"

    @property
    def display_name(self) -> str:
        labels = {
            InferenceBackend.PYTORCH_FAST: "PyTorch Fast (BF16 / TF32 / FlashAttention)",
            InferenceBackend.TORCH_COMPILE: "PyTorch + torch.compile (Inductor)",
            InferenceBackend.ONNX_CUDA: "ONNX Runtime (CUDA EP)",
            InferenceBackend.ONNX_TENSORRT: "ONNX Runtime (TensorRT + CUDA EP)",
        }
        return labels[self]


@dataclass(slots=True)
class PerformanceConfig:
    """User-configurable hardware & inference acceleration settings."""

    backend: InferenceBackend = InferenceBackend.PYTORCH_FAST
    enable_tf32: bool = True
    enable_cudnn_benchmark: bool = True
    enable_bf16: bool = True
    enable_batched_cfg: bool = True
    enable_bigvgan_cuda_kernel: bool = False
    cpu_threads: int = 4

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend.value,
            "enable_tf32": self.enable_tf32,
            "enable_cudnn_benchmark": self.enable_cudnn_benchmark,
            "enable_bf16": self.enable_bf16,
            "enable_batched_cfg": self.enable_batched_cfg,
            "enable_bigvgan_cuda_kernel": self.enable_bigvgan_cuda_kernel,
            "cpu_threads": self.cpu_threads,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerformanceConfig:
        raw_backend = data.get("backend", InferenceBackend.PYTORCH_FAST.value)
        try:
            backend = InferenceBackend(raw_backend)
        except ValueError:
            backend = InferenceBackend.PYTORCH_FAST
        return cls(
            backend=backend,
            enable_tf32=bool(data.get("enable_tf32", True)),
            enable_cudnn_benchmark=bool(data.get("enable_cudnn_benchmark", True)),
            enable_bf16=bool(data.get("enable_bf16", True)),
            enable_batched_cfg=bool(data.get("enable_batched_cfg", True)),
            enable_bigvgan_cuda_kernel=bool(data.get("enable_bigvgan_cuda_kernel", False)),
            cpu_threads=max(1, int(data.get("cpu_threads", 4))),
        )


@dataclass(slots=True)
class AutomationConfig:
    """User-configurable toggles for automatic background analysis and workflow behaviors."""

    auto_estimate_rt60_on_load: bool = True
    auto_mark_full_audio_on_load: bool = True
    auto_clean_target_voice: bool = True
    auto_detect_scenes_in_auto_pipeline: bool = True
    auto_match_acoustics_in_auto_pipeline: bool = True
    auto_reduce_source_echo: bool = True
    auto_match_loudness: bool = True
    auto_advance_tabs: bool = True
    auto_unload_models: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AutomationConfig:
        return cls(
            auto_estimate_rt60_on_load=bool(data.get("auto_estimate_rt60_on_load", True)),
            auto_mark_full_audio_on_load=bool(data.get("auto_mark_full_audio_on_load", True)),
            auto_clean_target_voice=bool(data.get("auto_clean_target_voice", True)),
            auto_detect_scenes_in_auto_pipeline=bool(
                data.get("auto_detect_scenes_in_auto_pipeline", True)
            ),
            auto_match_acoustics_in_auto_pipeline=bool(
                data.get("auto_match_acoustics_in_auto_pipeline", True)
            ),
            auto_reduce_source_echo=bool(data.get("auto_reduce_source_echo", True)),
            auto_match_loudness=bool(data.get("auto_match_loudness", True)),
            auto_advance_tabs=bool(data.get("auto_advance_tabs", True)),
            auto_unload_models=bool(data.get("auto_unload_models", False)),
        )
