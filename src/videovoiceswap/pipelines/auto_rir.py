"""Speech2RIR global and auto-segmented RIR estimation pipelines (batched GPU)."""

from __future__ import annotations

import inspect
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from videovoiceswap.audio.io import load_audio, resample_audio, save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, RirMode, SegmentEffects, SimulatedRirParams
from videovoiceswap.domain.params import AcousticTrackingParams, SceneDetectParams
from videovoiceswap.models.acoustic_tracker import AcousticProfile, analyze_acoustic_trajectory
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback, clear_vram
from videovoiceswap.models.rt60 import (
    drr_to_wet_mix,
    estimate_rt60_blind_array,
    estimate_rt60_subband_array,
    estimate_speech_drr_proxy,
    is_dry_room,
    select_active_speech_window,
)
from videovoiceswap.models.scenedetect import SCENEDETECT_AVAILABLE, detect_scene_cuts
from videovoiceswap.models.speech2rir import Speech2RIRRunner, calibrate_rir_to_target_rt60


@dataclass(frozen=True, slots=True)
class AutoRirResult:
    """Result of adaptive Auto-RIR analysis containing markers, profile, and scene cuts."""

    markers: list[RirMarker]
    profile: AcousticProfile | None = None
    scene_cuts_s: list[float] = field(default_factory=list)


def build_segment_bounds(
    duration_s: float,
    *,
    segment_duration_s: float = 20.0,
    scene_cuts_s: Sequence[float] | None = None,
    use_scene_cuts: bool = False,
) -> list[tuple[float, float]]:
    """Build contiguous `(start_s, end_s)` intervals from scene cuts or fixed duration."""
    if duration_s <= 0.0:
        return []

    if use_scene_cuts and scene_cuts_s:
        bounds: list[tuple[float, float]] = []
        cursor = 0.0
        for cut in sorted(scene_cuts_s):
            if cursor < cut < duration_s:
                bounds.append((cursor, cut))
                cursor = cut
        if cursor < duration_s:
            bounds.append((cursor, duration_s))
        return bounds

    step = max(1.0, float(segment_duration_s))
    bounds = []
    start = 0.0
    while start < duration_s - 1e-4:
        end = min(start + step, duration_s)
        bounds.append((start, end))
        start = end
    return bounds


def _measure_swapped_baseline(swapped_path: Path) -> tuple[float | None, float | None]:
    """Quickly measure swapped voice's own baseline (RT60, DRR) for double-reverb prevention."""
    try:
        swp, swp_sr = load_audio(swapped_path, mono=True)
        active = select_active_speech_window(swp, swp_sr, target_duration_s=15.0)
        rt60 = estimate_rt60_blind_array(active, swp_sr)
        swp_8k = resample_audio(active, swp_sr, 8000) if swp_sr != 8000 else active
        drr = estimate_speech_drr_proxy(swp_8k, fs=8000)
        return rt60, drr
    except Exception:
        return None, None


def run_global_s2r_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    source_audio_path: Path,
    swapped_audio_path: Path | None = None,
    s2r_runner: Speech2RIRRunner | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> tuple[Path, float | None]:
    """Estimate a single calibrated global Speech2RIR impulse response + RT60 from source audio."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    _progress(5, "Loading source audio for Speech2RIR...")
    audio, sr = load_audio(source_audio_path, mono=True)

    swapped_rt60: float | None = None
    swapped_drr: float | None = None
    if swapped_audio_path is not None and swapped_audio_path.exists():
        swapped_rt60, swapped_drr = _measure_swapped_baseline(swapped_audio_path)

    runner = s2r_runner
    managed = False
    if runner is None:
        model_manager.ensure_vram_headroom(min_free_gb=4.0)
        runner = Speech2RIRRunner(config)
        model_manager.set("speech2rir", runner)
        managed = True

    try:
        runner.load(
            progress_callback=lambda v, d: _progress(10 + int(v * 0.35), d),
            log_callback=log_callback,
        )
        _progress(55, "Estimating global RIR with Speech2RIR...")
        results = runner.estimate_rir_batch([audio], sr)
        res = results[0]

        # Calibrate global Speech2RIR tail to EUSIPCO 2018 subband RT60 (compensating residual reverb)
        sb_res = estimate_rt60_subband_array(audio, sr)
        fast_rt60 = sb_res.fullband_rt60
        eff_rt60 = fast_rt60 if fast_rt60 is not None else res.estimated_rt60
        cal_target = eff_rt60
        swp_is_reverberant = (
            swapped_rt60 is not None
            and np.isfinite(swapped_rt60)
            and (
                (
                    swapped_drr is not None
                    and np.isfinite(swapped_drr)
                    and swapped_drr < 8.0
                    and swapped_rt60 > 0.20
                )
                or (swapped_drr is None and swapped_rt60 > 0.35)
                or swapped_rt60 > 0.45
            )
        )
        if cal_target is not None and swp_is_reverberant:
            assert swapped_rt60 is not None
            if cal_target <= swapped_rt60 + 0.06:
                cal_target = max(0.12, cal_target * 0.60)
            else:
                swp_excess = max(0.0, swapped_rt60 - 0.18)
                cal_target = float(
                    np.sqrt(max(0.01, cal_target * cal_target - swp_excess * swp_excess))
                )

        sb_scale = (
            float(cal_target / max(eff_rt60, 0.05))
            if (cal_target is not None and eff_rt60 is not None and eff_rt60 > 0.05)
            else 1.0
        )
        raw_sb = sb_res.as_triplet()
        eff_sb = (
            raw_sb[0] * sb_scale if raw_sb[0] is not None else None,
            raw_sb[1] * sb_scale if raw_sb[1] is not None else None,
            raw_sb[2] * sb_scale if raw_sb[2] is not None else None,
        )

        rir_wf = (
            calibrate_rir_to_target_rt60(
                res.rir_waveform,
                res.sample_rate,
                cal_target,
                subband_rt60=eff_sb,
            )
            if cal_target is not None
            else res.rir_waveform
        )

        out_path = config.tmp_dir / f"estimated_global_s2r_rir_{uuid.uuid4().hex[:8]}.wav"
        save_audio(out_path, rir_wf, res.sample_rate)
        _progress(100, "Global Speech2RIR estimation complete.")
        return out_path, eff_rt60
    finally:
        if managed:
            model_manager.unload("speech2rir")
        clear_vram()


def run_auto_rir_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    source_audio_path: Path,
    default_room_dim: list[float],
    segment_duration_s: float = 20.0,
    scene_cuts_s: Sequence[float] | None = None,
    use_scene_cuts: bool = False,
    s2r_runner: Speech2RIRRunner | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> list[RirMarker]:
    """Segment source audio and run batched GPU Speech2RIR + instant Schroeder RT60."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    _progress(5, "Loading source audio for Auto-RIR...")
    audio, sr = load_audio(source_audio_path, mono=True)
    duration_s = float(audio.shape[0]) / float(sr) if sr > 0 else 0.0

    bounds = build_segment_bounds(
        duration_s,
        segment_duration_s=segment_duration_s,
        scene_cuts_s=scene_cuts_s,
        use_scene_cuts=use_scene_cuts,
    )
    if not bounds:
        _progress(100, "No segments generated.")
        return []

    slices: list[np.ndarray] = []
    for start_s, end_s in bounds:
        s_idx = max(0, int(round(start_s * sr)))
        e_idx = min(audio.shape[0], int(round(end_s * sr)))
        slices.append(audio[s_idx:e_idx])

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Auto-RIR cancelled by user.")

    runner = s2r_runner
    managed = False
    if runner is None:
        model_manager.ensure_vram_headroom(min_free_gb=4.0)
        runner = Speech2RIRRunner(config)
        model_manager.set("speech2rir", runner)
        managed = True

    try:
        runner.load(
            progress_callback=lambda v, d: _progress(10 + int(v * 0.2), d),
            log_callback=log_callback,
        )
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Auto-RIR cancelled by user.")

        rir_results = runner.estimate_rir_batch(
            slices,
            sr,
            progress_callback=lambda v, d: _progress(30 + int(v * 0.6), d),
        )

        markers: list[RirMarker] = []
        for idx, ((start_s, end_s), res) in enumerate(zip(bounds, rir_results, strict=True)):
            rir_path = config.tmp_dir / f"auto_s2r_rir_segment_{idx}.wav"
            save_audio(rir_path, res.rir_waveform, res.sample_rate)
            markers.append(
                RirMarker(
                    start_s=start_s,
                    end_s=end_s,
                    mode=RirMode.SPEECH2RIR,
                    s2r_rir_path=str(rir_path),
                    estimated_rt60=res.estimated_rt60,
                    estimated_drr_db=res.estimated_drr_db,
                    simulated_rir=SimulatedRirParams(
                        rt60=res.estimated_rt60 if res.estimated_rt60 is not None else 0.5,
                        room_dim=list(default_room_dim),
                    ),
                )
            )

        _progress(100, f"Generated {len(markers)} Auto-RIR marker(s).")
        return markers
    finally:
        if managed:
            model_manager.unload("speech2rir")
        clear_vram()


def run_adaptive_auto_rir_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    source_audio_path: Path,
    default_room_dim: list[float],
    segment_duration_s: float = 20.0,
    scene_cuts_s: Sequence[float] | None = None,
    use_scene_cuts: bool = False,
    input_video_path: Path | None = None,
    scene_detect_params: SceneDetectParams | None = None,
    acoustic_tracking: AcousticTrackingParams | None = None,
    preseparated_vocals_path: Path | None = None,
    swapped_audio_path: Path | None = None,
    base_wet_mix: float = 0.22,
    s2r_runner: Speech2RIRRunner | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> AutoRirResult:
    """Estimate room acoustics with automatic RT60+DRR shift tracking and adaptive wet mix.

    When ``acoustic_tracking.enabled`` is True (default), scans active speech windows with
    vectorized GPU MLE RT60 + 40 ms offset-drop DRR to detect speaker position/room changes
    (auto-running PySceneDetect if enabled and no cuts were passed yet), calibrates
    Speech2RIR per homogeneous segment, and adapts ``rir_wet_mix`` from measured distance.
    """
    tracking = acoustic_tracking or AcousticTrackingParams()

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    def _log(msg: str, is_error: bool = False) -> None:
        if log_callback:
            log_callback(msg, is_error)

    effective_audio_path = source_audio_path
    if preseparated_vocals_path is not None and preseparated_vocals_path.exists():
        effective_audio_path = preseparated_vocals_path
        _log("Using pre-separated BS-RoFormer lead vocals for clean acoustic analysis.")

    _progress(4, "Loading audio for adaptive acoustic analysis...")
    # Keep stereo channels when available so Schwarz/Kellermann CDR, width & pan are measured
    audio, sr = load_audio(effective_audio_path, mono=False)
    duration_s = float(audio.shape[0]) / float(sr) if sr > 0 else 0.0
    if duration_s <= 0.0:
        _progress(100, "No audio to analyze.")
        return AutoRirResult(markers=[], profile=None, scene_cuts_s=[])

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Auto-RIR cancelled by user.")

    # Auto-detect visual scene cuts seamlessly if requested and not yet computed
    effective_cuts = list(scene_cuts_s or [])
    want_scenes = use_scene_cuts or (tracking.enabled and tracking.auto_include_scene_cuts)
    if (
        want_scenes
        and not effective_cuts
        and input_video_path is not None
        and input_video_path.exists()
        and SCENEDETECT_AVAILABLE
        and duration_s > 15.0
    ):
        try:
            _progress(8, "Checking video camera/scene cuts...")
            effective_cuts = detect_scene_cuts(
                input_video_path, scene_detect_params or SceneDetectParams()
            )
            if effective_cuts:
                _log(f"Auto-detected {len(effective_cuts)} visual scene cut(s).")
        except Exception as exc:
            _log(f"Visual scene detection skipped ({exc}); using acoustic tracking.", False)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Auto-RIR cancelled by user.")

    # Measure swapped voice's own baseline (RT60, DRR) (~5 ms GPU) so we never double-reverb
    swapped_baseline_rt60: float | None = None
    swapped_baseline_drr: float | None = None
    if swapped_audio_path is not None and swapped_audio_path.exists():
        swapped_baseline_rt60, swapped_baseline_drr = _measure_swapped_baseline(swapped_audio_path)
        if (
            swapped_baseline_rt60 is not None
            and swapped_baseline_drr is not None
            and swapped_baseline_drr < 8.0
            and swapped_baseline_rt60 > 0.20
        ):
            _log(
                f"Swapped voice already has room ambience (RT60≈{swapped_baseline_rt60:.2f}s, "
                f"DRR≈{swapped_baseline_drr:+.1f}dB) — compensating reverb to avoid double-echo."
            )

    runner = s2r_runner
    managed = False
    if runner is None:
        model_manager.ensure_vram_headroom(min_free_gb=4.0)
        runner = Speech2RIRRunner(config)
        model_manager.set("speech2rir", runner)
        managed = True

    run_tag = uuid.uuid4().hex[:8]
    wet_scale = max(0.0, min(1.5, float(tracking.wet_intensity_scale)))
    try:
        load_kwargs: dict[str, object] = {
            "progress_callback": lambda v, d: _progress(12 + int(v * 0.14), d),
            "log_callback": log_callback,
        }
        if "cancel_event" in inspect.signature(runner.load).parameters:
            load_kwargs["cancel_event"] = cancel_event
        runner.load(**load_kwargs)  # type: ignore[arg-type]
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Auto-RIR cancelled by user.")

        if tracking.enabled:
            profile, plans = analyze_acoustic_trajectory(
                audio,
                sr,
                runner,
                tracking,
                hard_cuts_s=effective_cuts if want_scenes and effective_cuts else None,
                base_wet_mix=base_wet_mix,
                swapped_baseline_rt60=swapped_baseline_rt60,
                swapped_baseline_drr_db=swapped_baseline_drr,
                progress_callback=lambda v, d: _progress(26 + int(v * 0.68), d),
                cancel_event=cancel_event,
            )

            markers: list[RirMarker] = []
            for idx, plan in enumerate(plans):
                rir_path = config.tmp_dir / f"auto_s2r_rir_{run_tag}_seg{idx}.wav"
                save_audio(rir_path, plan.rir_waveform, plan.sample_rate)
                wet_mix = float(np.clip(round(plan.recommended_wet_mix * wet_scale, 3), 0.0, 1.0))
                dry_bypass = wet_mix <= 0.0 or (
                    is_dry_room(plan.median_drr_db, plan.median_rt60) and wet_scale <= 1.0
                )
                if dry_bypass:
                    wet_mix = 0.0
                markers.append(
                    RirMarker(
                        start_s=plan.start_s,
                        end_s=plan.end_s,
                        mode=RirMode.DRY if dry_bypass else RirMode.SPEECH2RIR,
                        s2r_rir_path=str(rir_path),
                        estimated_rt60=plan.median_rt60,
                        estimated_drr_db=plan.median_drr_db,
                        simulated_rir=SimulatedRirParams(
                            rt60=plan.median_rt60 if plan.median_rt60 is not None else 0.5,
                            room_dim=list(default_room_dim),
                        ),
                        effects=SegmentEffects(
                            rir_wet_mix=wet_mix,
                            stereo_width=plan.stereo_width,
                            stereo_pan=plan.stereo_pan,
                        ),
                    )
                )

            _progress(
                100,
                f"Adaptive Acoustics: {len(markers)} zone(s) "
                f"({len(profile.change_points_s)} shift(s)).",
            )
            return AutoRirResult(markers=markers, profile=profile, scene_cuts_s=effective_cuts)

        # Fallback: fixed-interval or scene-cut segmentation without acoustic shift detection
        bounds = build_segment_bounds(
            duration_s,
            segment_duration_s=segment_duration_s,
            scene_cuts_s=effective_cuts,
            use_scene_cuts=want_scenes and len(effective_cuts) > 0,
        )
        if not bounds:
            _progress(100, "No segments generated.")
            return AutoRirResult(markers=[], profile=None, scene_cuts_s=effective_cuts)

        slices = [
            audio[max(0, int(round(s * sr))) : min(audio.shape[0], int(round(e * sr)))]
            for s, e in bounds
        ]
        rir_results = runner.estimate_rir_batch(
            slices,
            sr,
            progress_callback=lambda v, d: _progress(28 + int(v * 0.65), d),
            cancel_event=cancel_event,
        )

        markers = []
        for idx, ((start_s, end_s), res) in enumerate(zip(bounds, rir_results, strict=True)):
            rir_path = config.tmp_dir / f"auto_s2r_rir_{run_tag}_seg{idx}.wav"
            save_audio(rir_path, res.rir_waveform, res.sample_rate)
            raw_wet = (
                drr_to_wet_mix(res.estimated_drr_db, res.estimated_rt60, base_wet=base_wet_mix)
                if tracking.auto_adapt_wet_mix
                else base_wet_mix
            )
            wet = float(np.clip(round(raw_wet * wet_scale, 3), 0.0, 1.0))
            markers.append(
                RirMarker(
                    start_s=start_s,
                    end_s=end_s,
                    mode=RirMode.SPEECH2RIR,
                    s2r_rir_path=str(rir_path),
                    estimated_rt60=res.estimated_rt60,
                    estimated_drr_db=res.estimated_drr_db,
                    simulated_rir=SimulatedRirParams(
                        rt60=res.estimated_rt60 if res.estimated_rt60 is not None else 0.5,
                        room_dim=list(default_room_dim),
                    ),
                    effects=SegmentEffects(rir_wet_mix=wet),
                )
            )

        _progress(100, f"Generated {len(markers)} Auto-RIR zone(s).")
        return AutoRirResult(markers=markers, profile=None, scene_cuts_s=effective_cuts)
    finally:
        if managed:
            model_manager.unload("speech2rir")
        clear_vram()
