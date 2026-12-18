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
from videovoiceswap.models.clearvoice import ClearVoiceRunner
from videovoiceswap.models.demucs import separate_background_track
from videovoiceswap.models.diarization import PYANNOTE_AVAILABLE, run_speaker_diarization
from videovoiceswap.models.manager import ModelManager, clear_vram, get_best_device
from videovoiceswap.models.rt60 import (
    BLIND_RT60_AVAILABLE,
    estimate_rt60_batch,
    estimate_rt60_blind_array,
    estimate_rt60_blind_file,
    measure_rt60_from_rir,
    select_active_speech_window,
)
from videovoiceswap.models.scenedetect import SCENEDETECT_AVAILABLE, detect_scene_cuts
from videovoiceswap.models.seed_vc import SeedVCRunner
from videovoiceswap.models.speech2rir import (
    EstimatedRirResult,
    Speech2RIRInference,
    Speech2RIRRunner,
    postprocess_rir,
)

__all__ = [
    "BLIND_RT60_AVAILABLE",
    "PYANNOTE_AVAILABLE",
    "SCENEDETECT_AVAILABLE",
    "ClearVoiceRunner",
    "EstimatedRirResult",
    "HardwareCapabilities",
    "InferenceBackend",
    "ModelManager",
    "OnnxSessionWrapper",
    "PerformanceConfig",
    "SeedVCRunner",
    "Speech2RIRInference",
    "Speech2RIRRunner",
    "clear_vram",
    "configure_torch_acceleration",
    "detect_hardware_capabilities",
    "detect_scene_cuts",
    "estimate_rt60_batch",
    "estimate_rt60_blind_array",
    "estimate_rt60_blind_file",
    "get_autocast_dtype",
    "get_best_device",
    "get_vram_usage_gb",
    "maybe_compile_module",
    "measure_rt60_from_rir",
    "postprocess_rir",
    "run_speaker_diarization",
    "select_active_speech_window",
    "separate_background_track",
]
