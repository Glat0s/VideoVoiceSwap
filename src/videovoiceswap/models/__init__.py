"""ML model wrappers, inference acceleration, and VRAM lifecycle manager."""

from videovoiceswap.models.acceleration import (
    HardwareCapabilities,
    InferenceBackend,
    OnnxSessionWrapper,
    PerformanceConfig,
    configure_torch_acceleration,
    detect_hardware_capabilities,
    get_autocast_dtype,
    get_vram_usage_gb,
    maybe_compile_module,
)
from videovoiceswap.models.acoustic_tracker import (
    AcousticProfile,
    AcousticSegmentPlan,
    analyze_acoustic_trajectory,
    detect_acoustic_change_points,
)
from videovoiceswap.models.clearvoice import ClearVoiceRunner
from videovoiceswap.models.demucs import separate_background_track
from videovoiceswap.models.diarization import (
    PYANNOTE_AVAILABLE,
    PYANNOTE_GATED_MODELS,
    DiarizationResult,
    consolidate_speaker_clusters,
    format_gated_access_error,
    merge_multiple_speaker_turns,
    merge_speaker_turns,
    run_enhanced_speaker_diarization,
    run_speaker_diarization,
    select_best_speaker_preview_turn,
)
from videovoiceswap.models.manager import ModelManager, clear_vram, get_best_device
from videovoiceswap.models.rt60 import (
    BLIND_RT60_AVAILABLE,
    StereoAcousticCue,
    SubbandRT60Result,
    drr_to_wet_mix,
    estimate_rt60_batch,
    estimate_rt60_blind_array,
    estimate_rt60_blind_file,
    estimate_rt60_subband_array,
    estimate_speech_drr_proxy,
    estimate_stereo_cdr_and_spatial,
    fast_blind_rt60_frames,
    fast_blind_rt60_subband_frames,
    fuse_drr_and_stereo_cdr,
    measure_drr_db_from_rir,
    measure_rt60_from_rir,
    select_active_speech_window,
)
from videovoiceswap.models.scenedetect import SCENEDETECT_AVAILABLE, detect_scene_cuts
from videovoiceswap.models.seed_vc import SeedVCRunner
from videovoiceswap.models.seed_vc_v2 import SeedVCV2Runner
from videovoiceswap.models.separator import BSRoformerSeparator, separate_vocals_and_background
from videovoiceswap.models.speech2rir import (
    EstimatedRirResult,
    Speech2RIRInference,
    Speech2RIRRunner,
    calibrate_rir_to_target_rt60,
    postprocess_rir,
)
from videovoiceswap.models.vevo2 import Vevo2FMRunner
from videovoiceswap.models.wpe import wpe_dereverberate
from videovoiceswap.models.yingmusic_svc import YingMusicSVCRunner

__all__ = [
    "BLIND_RT60_AVAILABLE",
    "BSRoformerSeparator",
    "PYANNOTE_AVAILABLE",
    "PYANNOTE_GATED_MODELS",
    "SCENEDETECT_AVAILABLE",
    "AcousticProfile",
    "AcousticSegmentPlan",
    "ClearVoiceRunner",
    "DiarizationResult",
    "EstimatedRirResult",
    "HardwareCapabilities",
    "InferenceBackend",
    "ModelManager",
    "OnnxSessionWrapper",
    "PerformanceConfig",
    "SeedVCRunner",
    "SeedVCV2Runner",
    "Speech2RIRInference",
    "Speech2RIRRunner",
    "StereoAcousticCue",
    "SubbandRT60Result",
    "Vevo2FMRunner",
    "YingMusicSVCRunner",
    "analyze_acoustic_trajectory",
    "calibrate_rir_to_target_rt60",
    "clear_vram",
    "configure_torch_acceleration",
    "consolidate_speaker_clusters",
    "detect_acoustic_change_points",
    "detect_hardware_capabilities",
    "detect_scene_cuts",
    "drr_to_wet_mix",
    "estimate_rt60_batch",
    "estimate_rt60_blind_array",
    "estimate_rt60_blind_file",
    "estimate_rt60_subband_array",
    "estimate_speech_drr_proxy",
    "estimate_stereo_cdr_and_spatial",
    "fast_blind_rt60_frames",
    "fast_blind_rt60_subband_frames",
    "format_gated_access_error",
    "fuse_drr_and_stereo_cdr",
    "get_autocast_dtype",
    "get_best_device",
    "get_vram_usage_gb",
    "maybe_compile_module",
    "measure_drr_db_from_rir",
    "measure_rt60_from_rir",
    "merge_multiple_speaker_turns",
    "merge_speaker_turns",
    "postprocess_rir",
    "run_enhanced_speaker_diarization",
    "run_speaker_diarization",
    "select_active_speech_window",
    "select_best_speaker_preview_turn",
    "separate_background_track",
    "separate_vocals_and_background",
    "wpe_dereverberate",
]
