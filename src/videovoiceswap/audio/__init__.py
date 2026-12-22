"""Pure audio/video I/O, stitching, DSP effects, and waveform envelope utilities."""

from videovoiceswap.audio.effects import (
    apply_master_limiter,
    apply_segment_effects,
    convolve_with_rir,
    match_rms_loudness,
    simulate_shoebox_rir,
)
from videovoiceswap.audio.io import (
    VideoInfo,
    convert_audio_to_wav,
    extract_audio_from_video,
    load_audio,
    mix_audio_arrays,
    mix_audio_files,
    mix_stem_files_additive,
    mix_stems_additive,
    mux_audio_into_video,
    probe_video_info,
    resample_audio,
    save_audio,
)
from videovoiceswap.audio.stitching import (
    crossfade_arrays,
    match_length,
    stitch_segments_into_base,
)
from videovoiceswap.audio.waveform import WaveformEnvelope, compute_waveform_envelope

__all__ = [
    "VideoInfo",
    "WaveformEnvelope",
    "apply_master_limiter",
    "apply_segment_effects",
    "compute_waveform_envelope",
    "convolve_with_rir",
    "convert_audio_to_wav",
    "crossfade_arrays",
    "extract_audio_from_video",
    "load_audio",
    "match_length",
    "match_rms_loudness",
    "mix_audio_arrays",
    "mix_audio_files",
    "mix_stem_files_additive",
    "mix_stems_additive",
    "mux_audio_into_video",
    "probe_video_info",
    "resample_audio",
    "save_audio",
    "simulate_shoebox_rir",
    "stitch_segments_into_base",
]
