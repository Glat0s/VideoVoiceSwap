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


class VCEngine(StrEnum):
    """Selectable zero-shot voice / singing voice conversion engine."""

    SEED_VC_V1_SPEECH = "seed_vc_v1_speech"
    SEED_VC_V1_SINGING = "seed_vc_v1_singing"
    YINGMUSIC_SVC = "yingmusic_svc"
    SEED_VC_V2 = "seed_vc_v2"
    VEVO2_FM = "vevo2_fm"

    @property
    def display_name(self) -> str:
        labels = {
            VCEngine.SEED_VC_V1_SPEECH: "Seed-VC v1 (22 kHz Speech — Fast)",
            VCEngine.SEED_VC_V1_SINGING: "Seed-VC v1 F0 (44.1 kHz Singing / Expressive)",
            VCEngine.YINGMUSIC_SVC: "YingMusic-SVC (44.1 kHz Pro Singing / Vocals)",
            VCEngine.SEED_VC_V2: "Seed-VC v2.0 (22 kHz Ultra-Clean Speech / Style)",
            VCEngine.VEVO2_FM: "Vevo2 FM (24 kHz Unified Speech & Singing)",
        }
        return labels[self]

    @property
    def supports_singing_f0(self) -> bool:
        return self in (
            VCEngine.SEED_VC_V1_SINGING,
            VCEngine.YINGMUSIC_SVC,
            VCEngine.VEVO2_FM,
        )


class SeparatorEngine(StrEnum):
    """Vocal / background stem separation backend."""

    BS_ROFORMER = "bs_roformer"
    DEMUCS = "demucs"

    @property
    def display_name(self) -> str:
        labels = {
            SeparatorEngine.BS_ROFORMER: "BS-RoFormer 3-Stem (Recommended — Cleanest Separation)",
            SeparatorEngine.DEMUCS: "Demucs (htdemucs)",
        }
        return labels[self]


class QualityPreset(StrEnum):
    """One-click voice conversion quality & speed presets."""

    STUDIO_SINGING = "Recommended: Seed-VC v1 Singing (44.1 kHz F0)"
    NATURAL_DIALOGUE = "Natural Dialogue Speech (Seed-VC v1 22 kHz — Classic)"
    PRO_SINGING = "Pro Singing / Loud Music (YingMusic-SVC 44.1 kHz)"
    HIGH_QUALITY = "Clean Dialogue Speech (Seed-VC v2.0 22 kHz)"
    UNIFIED_VEVO2 = "Unified Speech & Singing (Vevo2 FM 24 kHz)"
    FAST_PREVIEW = "Fast Draft Preview (Seed-VC v1 22 kHz)"

    def to_vc_params(self) -> VCParams:
        if self == QualityPreset.STUDIO_SINGING:
            return VCParams(
                engine=VCEngine.SEED_VC_V1_SINGING,
                diffusion_steps=35,
                length_adjust=1.0,
                inference_cfg_rate=0.70,
                f0_condition=True,
                auto_f0_adjust=True,
                pitch_shift=0,
                reduce_source_echo=True,
                source_echo_rt60_threshold=0.85,
                match_source_loudness=True,
                isolate_vocals_before_vc=False,
            )
        if self == QualityPreset.NATURAL_DIALOGUE:
            return VCParams(
                engine=VCEngine.SEED_VC_V1_SPEECH,
                diffusion_steps=35,
                length_adjust=1.0,
                inference_cfg_rate=0.70,
                f0_condition=False,
                auto_f0_adjust=False,
                pitch_shift=0,
                reduce_source_echo=True,
                source_echo_rt60_threshold=0.85,
                match_source_loudness=True,
                isolate_vocals_before_vc=False,
            )
        if self == QualityPreset.PRO_SINGING:
            return VCParams(
                engine=VCEngine.YINGMUSIC_SVC,
                diffusion_steps=35,
                length_adjust=1.0,
                inference_cfg_rate=0.70,
                f0_condition=True,
                auto_f0_adjust=True,
                pitch_shift=0,
                reduce_source_echo=False,
                source_echo_rt60_threshold=0.85,
                match_source_loudness=True,
                isolate_vocals_before_vc=True,
            )
        if self == QualityPreset.UNIFIED_VEVO2:
            return VCParams(
                engine=VCEngine.VEVO2_FM,
                diffusion_steps=32,
                length_adjust=1.0,
                inference_cfg_rate=0.70,
                f0_condition=True,
                auto_f0_adjust=True,
                pitch_shift=0,
                reduce_source_echo=False,
                source_echo_rt60_threshold=0.85,
                match_source_loudness=True,
            )
        if self == QualityPreset.FAST_PREVIEW:
            return VCParams(
                engine=VCEngine.SEED_VC_V1_SPEECH,
                diffusion_steps=18,
                length_adjust=1.0,
                inference_cfg_rate=0.65,
                f0_condition=False,
                auto_f0_adjust=True,
                pitch_shift=0,
                reduce_source_echo=False,
                source_echo_rt60_threshold=0.85,
                match_source_loudness=True,
            )
        return VCParams(
            engine=VCEngine.SEED_VC_V2,
            diffusion_steps=35,
            length_adjust=1.0,
            inference_cfg_rate=0.70,
            intelligibility_cfg_rate=0.70,
            convert_style=False,
            f0_condition=False,
            auto_f0_adjust=True,
            pitch_shift=0,
            reduce_source_echo=True,
            source_echo_rt60_threshold=0.85,
            match_source_loudness=True,
        )


class DereverbMethod(StrEnum):
    """Pre-conversion source echo / dereverberation strategy."""

    AUTO = "auto"
    WPE = "wpe"
    CLEARVOICE = "clearvoice"
    OFF = "off"

    @property
    def display_name(self) -> str:
        labels = {
            DereverbMethod.AUTO: "Auto (WPE for Singing / ClearVoice for Speech)",
            DereverbMethod.WPE: "WPE Linear Prediction (Singing-Safe, Zero Hallucination)",
            DereverbMethod.CLEARVOICE: "ClearVoice SE (Deep Denoise + Dereverb)",
            DereverbMethod.OFF: "Off",
        }
        return labels[self]


class AcousticsMode(StrEnum):
    """Plain-English room acoustics mode selector for Step 2."""

    AUTO_ADAPTIVE = "auto_adaptive"
    AUTO_STATIC = "auto_static"
    DRY = "dry"
    MANUAL = "manual"

    @property
    def display_name(self) -> str:
        labels = {
            AcousticsMode.AUTO_ADAPTIVE: "Auto: Track Speaker Movement & Rooms (Recommended)",
            AcousticsMode.AUTO_STATIC: "Auto: Single Static Room (Fast Global Match)",
            AcousticsMode.DRY: "Outdoor / Dry Voice (No Reverb)",
            AcousticsMode.MANUAL: "Manual / Custom Room Zones",
        }
        return labels[self]


@dataclass(slots=True)
class VCParams:
    """Parameters for zero-shot voice / singing voice conversion."""

    diffusion_steps: int = 35
    length_adjust: float = 1.0
    inference_cfg_rate: float = 0.70
    f0_condition: bool = True
    auto_f0_adjust: bool = True
    pitch_shift: int = 0
    reduce_source_echo: bool = True
    dereverb_method: DereverbMethod = DereverbMethod.AUTO
    source_echo_rt60_threshold: float = 0.85
    match_source_loudness: bool = True
    engine: VCEngine = VCEngine.SEED_VC_V1_SINGING
    convert_style: bool = False
    intelligibility_cfg_rate: float = 0.70
    isolate_vocals_before_vc: bool = False

    def resolved_engine(self) -> VCEngine:
        """Keep legacy `f0_condition` flag synchronized with Seed-VC v1 engine variants."""
        if self.engine == VCEngine.SEED_VC_V1_SPEECH and self.f0_condition:
            return VCEngine.SEED_VC_V1_SINGING
        if self.engine == VCEngine.SEED_VC_V1_SINGING and not self.f0_condition:
            return VCEngine.SEED_VC_V1_SPEECH
        return self.engine

    def resolved_dereverb_method(self) -> DereverbMethod:
        """Resolve AUTO to WPE for singing/F0 engines and ClearVoice SE for speech engines."""
        if not self.reduce_source_echo or self.dereverb_method == DereverbMethod.OFF:
            return DereverbMethod.OFF
        if self.dereverb_method == DereverbMethod.AUTO:
            return (
                DereverbMethod.WPE
                if self.resolved_engine().supports_singing_f0
                else DereverbMethod.CLEARVOICE
            )
        return self.dereverb_method

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["engine"] = self.engine.value
        d["dereverb_method"] = self.dereverb_method.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VCParams:
        f0 = bool(data.get("f0_condition", True))
        raw_engine = data.get("engine")
        if raw_engine is not None:
            try:
                engine = VCEngine(raw_engine)
            except ValueError:
                engine = VCEngine.SEED_VC_V1_SINGING if f0 else VCEngine.SEED_VC_V1_SPEECH
        else:
            engine = VCEngine.SEED_VC_V1_SINGING if f0 else VCEngine.SEED_VC_V1_SPEECH
        raw_dereverb = data.get("dereverb_method", DereverbMethod.AUTO.value)
        try:
            dereverb_method = DereverbMethod(raw_dereverb)
        except ValueError:
            dereverb_method = DereverbMethod.AUTO
        return cls(
            diffusion_steps=int(data.get("diffusion_steps", 35)),
            length_adjust=float(data.get("length_adjust", 1.0)),
            inference_cfg_rate=float(data.get("inference_cfg_rate", 0.70)),
            f0_condition=f0,
            auto_f0_adjust=bool(data.get("auto_f0_adjust", True)),
            pitch_shift=int(data.get("pitch_shift", 0)),
            reduce_source_echo=bool(data.get("reduce_source_echo", True)),
            dereverb_method=dereverb_method,
            source_echo_rt60_threshold=float(data.get("source_echo_rt60_threshold", 0.85)),
            match_source_loudness=bool(data.get("match_source_loudness", True)),
            engine=engine,
            convert_style=bool(data.get("convert_style", False)),
            intelligibility_cfg_rate=float(data.get("intelligibility_cfg_rate", 0.70)),
            isolate_vocals_before_vc=bool(data.get("isolate_vocals_before_vc", False)),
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
    """Parameters for original background separation & preservation (BS-RoFormer / Demucs)."""

    enabled: bool = True
    background_volume_ratio: float = (
        1.0  # Unity additive background gain (1.0 = exact original level)
    )
    model_name: str = "htdemucs"
    separator: SeparatorEngine = SeparatorEngine.BS_ROFORMER

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["separator"] = self.separator.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DemucsParams:
        raw_sep = data.get("separator", SeparatorEngine.BS_ROFORMER.value)
        try:
            sep = SeparatorEngine(raw_sep)
        except ValueError:
            sep = SeparatorEngine.BS_ROFORMER
        return cls(
            enabled=bool(data.get("enabled", True)),
            background_volume_ratio=float(data.get("background_volume_ratio", 1.0)),
            model_name=str(data.get("model_name", "htdemucs")),
            separator=sep,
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
            InferenceBackend.PYTORCH_FAST: "PyTorch Fast (FP16 / TF32 / FlashAttention)",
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
    enable_bf16: bool = False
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
            enable_bf16=bool(data.get("enable_bf16", False)),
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
    auto_match_acoustics_after_swap: bool = True
    auto_reduce_source_echo: bool = True
    auto_match_loudness: bool = True
    auto_advance_tabs: bool = True
    auto_unload_models: bool = False
    remember_last_files: bool = True
    privacy_mask_paths: bool = False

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
            auto_match_acoustics_after_swap=bool(data.get("auto_match_acoustics_after_swap", True)),
            auto_reduce_source_echo=bool(data.get("auto_reduce_source_echo", True)),
            auto_match_loudness=bool(data.get("auto_match_loudness", True)),
            auto_advance_tabs=bool(data.get("auto_advance_tabs", True)),
            auto_unload_models=bool(data.get("auto_unload_models", False)),
            remember_last_files=bool(data.get("remember_last_files", True)),
            privacy_mask_paths=bool(data.get("privacy_mask_paths", False)),
        )


@dataclass(slots=True)
class AcousticTrackingParams:
    """Parameters for automatic source acoustic shift tracking (RT60 + DRR) & morphing."""

    enabled: bool = True
    window_hop_s: float = 1.5
    rt60_change_threshold_s: float = 0.16
    drr_change_threshold_db: float = 2.4
    min_segment_s: float = 3.0
    auto_adapt_wet_mix: bool = True
    smooth_morphing: bool = True
    morph_crossfade_ms: float = 400.0
    sensitivity: int = 5  # 1 (fewest splits) .. 10 (most sensitive to speaker movement)
    wet_intensity_scale: float = 1.0  # 0.0 (dry) .. 1.5 (extra reverb); 1.0 = natural auto match
    auto_include_scene_cuts: bool = True

    @classmethod
    def from_sensitivity(
        cls,
        level: int,
        *,
        enabled: bool = True,
        auto_adapt_wet_mix: bool = True,
        smooth_morphing: bool = True,
        morph_crossfade_ms: float = 400.0,
        wet_intensity_scale: float = 1.0,
        auto_include_scene_cuts: bool = True,
    ) -> AcousticTrackingParams:
        """Build balanced acoustic-shift thresholds from a 1..10 sensitivity slider."""
        lvl = max(1, min(10, int(level)))
        if lvl <= 5:
            u = (lvl - 1) / 4.0
            rt60_thr = 0.30 - 0.14 * u
            drr_thr = 4.4 - 2.0 * u
            min_seg = 5.0 - 2.0 * u
            hop = 2.0 - 0.5 * u
        else:
            u = (lvl - 5) / 5.0
            rt60_thr = 0.16 - 0.08 * u
            drr_thr = 2.4 - 1.1 * u
            min_seg = 3.0 - 1.2 * u
            hop = 1.5 - 0.5 * u
        return cls(
            enabled=enabled,
            window_hop_s=round(hop, 2),
            rt60_change_threshold_s=round(rt60_thr, 3),
            drr_change_threshold_db=round(drr_thr, 2),
            min_segment_s=round(min_seg, 2),
            auto_adapt_wet_mix=auto_adapt_wet_mix,
            smooth_morphing=smooth_morphing,
            morph_crossfade_ms=morph_crossfade_ms,
            sensitivity=lvl,
            wet_intensity_scale=max(0.0, min(1.5, float(wet_intensity_scale))),
            auto_include_scene_cuts=auto_include_scene_cuts,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AcousticTrackingParams:
        return cls(
            enabled=bool(data.get("enabled", True)),
            window_hop_s=max(0.5, float(data.get("window_hop_s", 1.5))),
            rt60_change_threshold_s=max(0.03, float(data.get("rt60_change_threshold_s", 0.16))),
            drr_change_threshold_db=max(0.5, float(data.get("drr_change_threshold_db", 2.4))),
            min_segment_s=max(1.0, float(data.get("min_segment_s", 3.0))),
            auto_adapt_wet_mix=bool(data.get("auto_adapt_wet_mix", True)),
            smooth_morphing=bool(data.get("smooth_morphing", True)),
            morph_crossfade_ms=max(20.0, float(data.get("morph_crossfade_ms", 400.0))),
            sensitivity=max(1, min(10, int(data.get("sensitivity", 5)))),
            wet_intensity_scale=max(0.0, min(1.5, float(data.get("wet_intensity_scale", 1.0)))),
            auto_include_scene_cuts=bool(data.get("auto_include_scene_cuts", True)),
        )
