"""Speech2RIR global and auto-segmented RIR estimation pipelines (batched GPU)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from videovoiceswap.audio.io import load_audio, save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, RirMode, SimulatedRirParams
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback
from videovoiceswap.models.speech2rir import Speech2RIRRunner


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
