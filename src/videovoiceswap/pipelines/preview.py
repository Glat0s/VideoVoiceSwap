"""Full-track and per-segment RIR/FX preview rendering pipelines (multi-core Pedalboard)."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from videovoiceswap.audio.effects import (
    apply_master_limiter,
    apply_segment_effects,
    convolve_with_rir,
    promote_mono_to_stereo,
    render_adaptive_rir_track,
)
from videovoiceswap.audio.io import load_audio, resample_audio, save_audio
from videovoiceswap.audio.stitching import is_partial_coverage, mask_audio_to_ranges
from videovoiceswap.audio.waveform import WaveformEnvelope, compute_waveform_envelope
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, RirMode, SegmentEffects
from videovoiceswap.domain.params import AcousticTrackingParams, SceneDetectParams
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback
from videovoiceswap.pipelines.auto_rir import (
    AutoRirResult,
    run_adaptive_auto_rir_pipeline,
    run_global_s2r_pipeline,
)


@dataclass(frozen=True, slots=True)
class PreviewResult:
    """Structured result for the Tab 3 final mix preview (replaces brittle worker.args reads)."""

    preview_audio_path: Path
    sample_rate: int
    duration_s: float
    envelope: WaveformEnvelope
    active_markers: list[RirMarker]


def run_full_preview_pipeline(
    *,
    config: AppConfig,
    swapped_audio_path: Path,
    rir_markers: Sequence[RirMarker],
    use_global_s2r: bool,
    global_s2r_rir_path: Path | None,
    global_s2r_wet_mix_pct: int,
    smooth_morphing: bool = True,
    morph_crossfade_ms: float = 400.0,
    converted_voice_ranges: Sequence[tuple[float, float]] | None = None,
    source_audio_path: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> PreviewResult:
    """Render full-track preview with either Global Speech2RIR or parallel per-segment RIR/FX."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    _progress(5, "Loading swapped audio for preview...")
    base_audio, sr = load_audio(swapped_audio_path, mono=False)
    duration_s = float(base_audio.shape[0]) / float(sr) if sr > 0 else 0.0

    # Promote mono voice-swap track to stereo when RIR reverb or stereo panning is active so
    # decorrelated stereo diffuse tails bloom naturally instead of collapsing to mono center.
    need_stereo = use_global_s2r or any(
        m.mode != RirMode.DRY
        and (m.effects.stereo_width > 0.01 or abs(m.effects.stereo_pan) > 0.02)
        for m in rir_markers
    )
    if need_stereo and base_audio.ndim == 1:
        base_audio = promote_mono_to_stereo(base_audio)

    active_markers: list[RirMarker] = []
    if use_global_s2r:
        if not global_s2r_rir_path or not global_s2r_rir_path.exists():
            raise FileNotFoundError(
                "Global Speech2RIR mode is active, but no estimated RIR file exists."
            )
        _progress(25, "Applying global Speech2RIR convolution...")
        rir_wf, rir_sr = load_audio(global_s2r_rir_path, mono=True)
        wet = float(np.clip(global_s2r_wet_mix_pct / 100.0, 0.0, 1.0))
        rendered = convolve_with_rir(base_audio, sr, rir_wf, rir_sr, wet_mix=wet)
        active_markers = [
            RirMarker(
                start_s=0.0,
                end_s=duration_s,
                mode=RirMode.SPEECH2RIR,
                s2r_rir_path=str(global_s2r_rir_path),
                effects=SegmentEffects(rir_wet_mix=wet),
            )
        ]
    elif rir_markers:
        rendered = render_adaptive_rir_track(
            base_audio,
            sr,
            rir_markers,
            smooth_morphing=smooth_morphing,
            morph_crossfade_ms=morph_crossfade_ms,
            sim_max_order=8,
            max_workers=config.performance.cpu_threads,
            progress_callback=lambda v, d: _progress(15 + int(v * 0.72), d),
            cancel_event=cancel_event,
        )
        active_markers = list(rir_markers)
    else:
        rendered = base_audio

    # When only specific speaker markers were swapped on the full mix, restrict added room
    # acoustics strictly to the converted ranges and keep original stereo audio outside them.
    if converted_voice_ranges and is_partial_coverage(converted_voice_ranges, duration_s):
        orig_ref = base_audio
        if source_audio_path is not None and source_audio_path.exists():
            orig_loaded, orig_sr = load_audio(source_audio_path, mono=False)
            if orig_sr != sr:
                orig_loaded = resample_audio(orig_loaded, orig_sr, sr)
            orig_ref = orig_loaded
        rendered = mask_audio_to_ranges(
            rendered, orig_ref, sr, converted_voice_ranges, crossfade_ms=25.0
        )

    rendered = apply_master_limiter(rendered, sr, ceiling_db=-1.0)
    out_path = config.tmp_dir / f"final_mix_preview_{uuid.uuid4().hex[:8]}.wav"
    save_audio(out_path, rendered, sr)
    _progress(92, "Computing preview waveform...")
    envelope = compute_waveform_envelope(rendered, sr)
    _progress(100, "Preview ready.")

    return PreviewResult(
        preview_audio_path=out_path,
        sample_rate=sr,
        duration_s=duration_s,
        envelope=envelope,
        active_markers=active_markers,
    )


def render_segment_preview(
    *,
    config: AppConfig,
    swapped_audio_path: Path,
    marker: RirMarker,
    segment_index: int,
) -> Path:
    """Render a single segment with its current RIR + Pedalboard FX for fast auditioning."""
    seg_audio, sr = load_audio(
        swapped_audio_path,
        mono=False,
        offset_s=marker.start_s,
        duration_s=marker.duration_s,
    )
    if (
        seg_audio.ndim == 1
        and marker.mode != RirMode.DRY
        and (marker.effects.stereo_width > 0.01 or abs(marker.effects.stereo_pan) > 0.02)
    ):
        seg_audio = promote_mono_to_stereo(seg_audio)
    processed = apply_master_limiter(apply_segment_effects(seg_audio, sr, marker), sr)
    out_path = config.tmp_dir / f"preview_segment_{segment_index}_{uuid.uuid4().hex[:8]}.wav"
    return save_audio(out_path, processed, sr)


@dataclass(frozen=True, slots=True)
class Step2PreviewBundle:
    """Combined result when Step 2 auto-matches acoustics and renders preview in one click."""

    preview: PreviewResult
    auto_rir: AutoRirResult | None = None
    global_rir_path: Path | None = None
    global_rt60: float | None = None


def run_acoustics_and_preview_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    source_audio_path: Path,
    swapped_audio_path: Path,
    default_room_dim: list[float],
    rir_markers: Sequence[RirMarker],
    use_global_s2r: bool,
    global_s2r_rir_path: Path | None,
    global_s2r_wet_mix_pct: int,
    auto_match_if_empty: bool = True,
    dry_only: bool = False,
    segment_duration_s: float = 20.0,
    scene_cuts_s: Sequence[float] | None = None,
    use_scene_cuts: bool = False,
    input_video_path: Path | None = None,
    scene_detect_params: SceneDetectParams | None = None,
    acoustic_tracking: AcousticTrackingParams | None = None,
    preseparated_vocals_path: Path | None = None,
    converted_voice_ranges: Sequence[tuple[float, float]] | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Step2PreviewBundle:
    """Seamlessly match acoustics (if needed) and render the Step 3 Final Mix Preview."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    tracking = acoustic_tracking or AcousticTrackingParams()

    if dry_only:
        preview = run_full_preview_pipeline(
            config=config,
            swapped_audio_path=swapped_audio_path,
            rir_markers=[],
            use_global_s2r=False,
            global_s2r_rir_path=None,
            global_s2r_wet_mix_pct=0,
            smooth_morphing=False,
            converted_voice_ranges=converted_voice_ranges,
            source_audio_path=source_audio_path,
            progress_callback=_progress,
            cancel_event=cancel_event,
        )
        return Step2PreviewBundle(preview=preview)

    auto_rir_res: AutoRirResult | None = None
    effective_markers = list(rir_markers)
    eff_global_path = global_s2r_rir_path
    eff_global_rt60: float | None = None

    if use_global_s2r:
        if eff_global_path is None or not eff_global_path.exists():
            eff_global_path, eff_global_rt60 = run_global_s2r_pipeline(
                config=config,
                model_manager=model_manager,
                source_audio_path=source_audio_path,
                swapped_audio_path=swapped_audio_path,
                progress_callback=lambda v, d: _progress(int(v * 0.55), d),
                log_callback=log_callback,
            )
        preview = run_full_preview_pipeline(
            config=config,
            swapped_audio_path=swapped_audio_path,
            rir_markers=[],
            use_global_s2r=True,
            global_s2r_rir_path=eff_global_path,
            global_s2r_wet_mix_pct=global_s2r_wet_mix_pct,
            converted_voice_ranges=converted_voice_ranges,
            source_audio_path=source_audio_path,
            progress_callback=lambda v, d: _progress(55 + int(v * 0.45), d),
            cancel_event=cancel_event,
        )
        return Step2PreviewBundle(
            preview=preview,
            global_rir_path=eff_global_path,
            global_rt60=eff_global_rt60,
        )

    if auto_match_if_empty and not effective_markers:
        auto_rir_res = run_adaptive_auto_rir_pipeline(
            config=config,
            model_manager=model_manager,
            source_audio_path=source_audio_path,
            default_room_dim=default_room_dim,
            segment_duration_s=segment_duration_s,
            scene_cuts_s=scene_cuts_s,
            use_scene_cuts=use_scene_cuts,
            input_video_path=input_video_path,
            scene_detect_params=scene_detect_params,
            acoustic_tracking=tracking,
            preseparated_vocals_path=preseparated_vocals_path,
            swapped_audio_path=swapped_audio_path,
            progress_callback=lambda v, d: _progress(int(v * 0.60), d),
            log_callback=log_callback,
            cancel_event=cancel_event,
        )
        effective_markers = list(auto_rir_res.markers)

    base_p = 60 if auto_rir_res is not None else 0
    span_p = 100 - base_p
    preview = run_full_preview_pipeline(
        config=config,
        swapped_audio_path=swapped_audio_path,
        rir_markers=effective_markers,
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=global_s2r_wet_mix_pct,
        smooth_morphing=tracking.smooth_morphing,
        morph_crossfade_ms=tracking.morph_crossfade_ms,
        converted_voice_ranges=converted_voice_ranges,
        source_audio_path=source_audio_path,
        progress_callback=lambda v, d: _progress(base_p + int(v * span_p / 100.0), d),
        cancel_event=cancel_event,
    )
    return Step2PreviewBundle(preview=preview, auto_rir=auto_rir_res)
