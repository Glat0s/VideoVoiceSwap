"""Final mixdown pipeline: RIR/FX rendering + optional Demucs background mix + FFmpeg mux."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from videovoiceswap.audio.effects import apply_segment_effects, convolve_with_rir
from videovoiceswap.audio.io import load_audio, mix_audio_files, mux_audio_into_video, save_audio
from videovoiceswap.audio.stitching import stitch_segments_into_base
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker
from videovoiceswap.domain.params import DemucsParams
from videovoiceswap.models.demucs import separate_background_track
from videovoiceswap.models.manager import LogCallback, ProgressCallback


def run_final_export_pipeline(
    *,
    config: AppConfig,
    input_video_path: Path,
    source_audio_path: Path,
    swapped_audio_path: Path,
    output_dir: Path,
    rir_markers: Sequence[RirMarker],
    use_global_s2r: bool,
    global_s2r_rir_path: Path | None,
    global_s2r_wet_mix_pct: int,
    demucs_params: DemucsParams,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Apply final RIR/FX, optionally blend Demucs original background, and mux into MP4."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    def _log(msg: str, is_error: bool = False) -> None:
        if log_callback:
            log_callback(msg, is_error)

    _progress(5, "Loading swapped audio for final mixdown...")
    base_audio, sr = load_audio(swapped_audio_path, mono=True)

    audio_for_mux = swapped_audio_path

    if use_global_s2r:
        if not global_s2r_rir_path or not global_s2r_rir_path.exists():
            raise FileNotFoundError(
                "Global Speech2RIR mode is enabled, but no estimated RIR file exists."
            )
        _progress(15, "Applying global Speech2RIR to swapped audio...")
        rir_wf, rir_sr = load_audio(global_s2r_rir_path, mono=True)
        wet = float(np.clip(global_s2r_wet_mix_pct / 100.0, 0.0, 1.0))
        rendered = convolve_with_rir(base_audio, sr, rir_wf, rir_sr, wet_mix=wet)
        audio_for_mux = save_audio(config.tmp_dir / "final_global_s2r.wav", rendered, sr)
    elif rir_markers:
        total = len(rir_markers)
        replacements: list[tuple[float, float, np.ndarray]] = []
        for idx, marker in enumerate(rir_markers):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Final export cancelled.")
            _progress(10 + int(30 * idx / total), f"Rendering segment {idx + 1}/{total}...")
            s_idx = max(0, int(round(marker.start_s * sr)))
            e_idx = min(base_audio.shape[0], int(round(marker.end_s * sr)))
            seg = base_audio[s_idx:e_idx]
            if seg.size == 0:
                continue
            processed = apply_segment_effects(seg, sr, marker, sim_max_order=12)
            replacements.append((marker.start_s, marker.end_s, processed))
        rendered = stitch_segments_into_base(base_audio, sr, replacements, crossfade_ms=15.0)
        audio_for_mux = save_audio(config.tmp_dir / "final_segmented_fx.wav", rendered, sr)

    _progress(45, "Acoustic processing complete.")

    if demucs_params.enabled:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Final export cancelled.")
        bg_path = config.tmp_dir / f"{input_video_path.stem}_demucs_bg.wav"
        try:
            # Reuse already-extracted source_audio_path instead of re-extracting MP4!
            separate_background_track(
                source_audio_path,
                bg_path,
                model_name=demucs_params.model_name,
                progress_callback=lambda v, d: _progress(45 + int(v * 0.30), d),
            )
            mixed_path = config.tmp_dir / f"{input_video_path.stem}_demucs_mixed.wav"
            _progress(78, "Mixing original background with converted vocals...")
            mix_audio_files(
                bg_path,
                audio_for_mux,
                mixed_path,
                volume_ratio_audio1=demucs_params.background_volume_ratio,
            )
            audio_for_mux = mixed_path
        except Exception as exc:
            _log(f"Demucs background mix failed ({exc}); continuing with vocals only.", True)
        finally:
            bg_path.unlink(missing_ok=True)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Final export cancelled.")

    _progress(85, "Muxing final audio into video via FFmpeg...")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    final_video_path = output_dir / f"output_video_final_{input_video_path.stem}_{timestamp}.mp4"
    mux_audio_into_video(input_video_path, audio_for_mux, final_video_path)
    _progress(100, f"Export complete: {final_video_path.name}")
    return final_video_path
