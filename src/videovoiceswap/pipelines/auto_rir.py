"""Speech2RIR global and auto-segmented RIR estimation pipelines (batched GPU)."""

from __future__ import annotations

import inspect
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from videovoiceswap.audio.io import load_audio, save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, RirMode, SegmentEffects, SimulatedRirParams
from videovoiceswap.domain.params import AcousticTrackingParams
from videovoiceswap.models.acoustic_tracker import AcousticProfile, analyze_acoustic_trajectory
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback
from videovoiceswap.models.rt60 import drr_to_wet_mix
from videovoiceswap.models.speech2rir import Speech2RIRRunner


@dataclass(frozen=True, slots=True)
class AutoRirResult:
    """Result of adaptive Auto-RIR analysis containing markers and optional trajectory profile."""

    markers: list[RirMarker]
    profile: AcousticProfile | None = None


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


def run_global_s2r_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    source_audio_path: Path,
    s2r_runner: Speech2RIRRunner | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> tuple[Path, float | None]:
    """Estimate a single global Speech2RIR impulse response + Schroeder RT60 from source audio."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    _progress(5, "Loading source audio for Speech2RIR...")
    audio, sr = load_audio(source_audio_path, mono=True)

    runner = s2r_runner
    managed = False
    if runner is None:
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

        out_path = config.tmp_dir / "estimated_global_s2r_rir.wav"
        save_audio(out_path, res.rir_waveform, res.sample_rate)
        _progress(100, "Global Speech2RIR estimation complete.")
        return out_path, res.estimated_rt60
    finally:
        if managed:
            model_manager.unload("speech2rir")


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


def run_adaptive_auto_rir_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    source_audio_path: Path,
    default_room_dim: list[float],
    segment_duration_s: float = 20.0,
    scene_cuts_s: Sequence[float] | None = None,
    use_scene_cuts: bool = False,
    acoustic_tracking: AcousticTrackingParams | None = None,
    preseparated_vocals_path: Path | None = None,
    base_wet_mix: float = 0.35,
    s2r_runner: Speech2RIRRunner | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> AutoRirResult:
    """Estimate room acoustics with automatic RT60+DRR shift tracking and adaptive wet mix.

    When ``acoustic_tracking.enabled`` is True (default), scans active speech windows with
    batched GPU Speech2RIR to detect speaker position/room changes (merging optional visual
    scene cuts), picks a medoid RIR per homogeneous segment, and adapts ``rir_wet_mix``
    from measured DRR (distance) + RT60.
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
    audio, sr = load_audio(effective_audio_path, mono=True)
    duration_s = float(audio.shape[0]) / float(sr) if sr > 0 else 0.0
    if duration_s <= 0.0:
        _progress(100, "No audio to analyze.")
        return AutoRirResult(markers=[], profile=None)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Auto-RIR cancelled by user.")

    runner = s2r_runner
    managed = False
    if runner is None:
        runner = Speech2RIRRunner(config)
        model_manager.set("speech2rir", runner)
        managed = True

    run_tag = uuid.uuid4().hex[:8]
    try:
        load_kwargs: dict[str, object] = {
            "progress_callback": lambda v, d: _progress(6 + int(v * 0.16), d),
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
                hard_cuts_s=scene_cuts_s if use_scene_cuts else None,
                base_wet_mix=base_wet_mix,
                progress_callback=lambda v, d: _progress(22 + int(v * 0.72), d),
                cancel_event=cancel_event,
            )

            markers: list[RirMarker] = []
            for idx, plan in enumerate(plans):
                rir_path = config.tmp_dir / f"auto_s2r_rir_{run_tag}_seg{idx}.wav"
                save_audio(rir_path, plan.rir_waveform, plan.sample_rate)
                markers.append(
                    RirMarker(
                        start_s=plan.start_s,
                        end_s=plan.end_s,
                        mode=RirMode.SPEECH2RIR,
                        s2r_rir_path=str(rir_path),
                        estimated_rt60=plan.median_rt60,
                        estimated_drr_db=plan.median_drr_db,
                        simulated_rir=SimulatedRirParams(
                            rt60=plan.median_rt60 if plan.median_rt60 is not None else 0.5,
                            room_dim=list(default_room_dim),
                        ),
                        effects=SegmentEffects(rir_wet_mix=plan.recommended_wet_mix),
                    )
                )

            _progress(
                100,
                f"Adaptive Acoustics: {len(markers)} segment(s) "
                f"({len(profile.change_points_s)} shift(s)).",
            )
            return AutoRirResult(markers=markers, profile=profile)

        # Fallback: fixed-interval or scene-cut segmentation without acoustic shift detection
        bounds = build_segment_bounds(
            duration_s,
            segment_duration_s=segment_duration_s,
            scene_cuts_s=scene_cuts_s,
            use_scene_cuts=use_scene_cuts,
        )
        if not bounds:
            _progress(100, "No segments generated.")
            return AutoRirResult(markers=[], profile=None)

        slices = [
            audio[max(0, int(round(s * sr))) : min(audio.shape[0], int(round(e * sr)))]
            for s, e in bounds
        ]
        rir_results = runner.estimate_rir_batch(
            slices,
            sr,
            progress_callback=lambda v, d: _progress(25 + int(v * 0.68), d),
            cancel_event=cancel_event,
        )

        markers = []
        for idx, ((start_s, end_s), res) in enumerate(zip(bounds, rir_results, strict=True)):
            rir_path = config.tmp_dir / f"auto_s2r_rir_{run_tag}_seg{idx}.wav"
            save_audio(rir_path, res.rir_waveform, res.sample_rate)
            wet = (
                drr_to_wet_mix(res.estimated_drr_db, res.estimated_rt60, base_wet=base_wet_mix)
                if tracking.auto_adapt_wet_mix
                else base_wet_mix
            )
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

        _progress(100, f"Generated {len(markers)} Auto-RIR marker(s).")
        return AutoRirResult(markers=markers, profile=None)
    finally:
        if managed:
            model_manager.unload("speech2rir")
