"""Final mixdown pipeline: parallel RIR/FX + Demucs background + master limiter + FFmpeg mux."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from videovoiceswap.audio.effects import (
    apply_master_limiter,
    apply_segment_effects,
    convolve_with_rir,
)
from videovoiceswap.audio.io import load_audio, mix_audio_files, mux_audio_into_video, save_audio
from videovoiceswap.audio.stitching import stitch_segments_into_base
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker
from videovoiceswap.domain.params import DemucsParams, SeparatorEngine
from videovoiceswap.models.manager import LogCallback, ProgressCallback
from videovoiceswap.models.separator import separate_vocals_and_background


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
    preseparated_background_path: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Apply final RIR/FX, optionally blend BS-RoFormer/Demucs background, limit, and mux into MP4."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    def _log(msg: str, is_error: bool = False) -> None:
        if log_callback:
            log_callback(msg, is_error)

    _progress(5, "Loading swapped audio for final mixdown...")
    base_audio, sr = load_audio(swapped_audio_path, mono=True)
    rendered = base_audio

    if use_global_s2r:
        if not global_s2r_rir_path or not global_s2r_rir_path.exists():
            raise FileNotFoundError(
                "Global Speech2RIR mode is enabled, but no estimated RIR file exists."
            )
        _progress(15, "Applying global Speech2RIR to swapped audio...")
        rir_wf, rir_sr = load_audio(global_s2r_rir_path, mono=True)
        wet = float(np.clip(global_s2r_wet_mix_pct / 100.0, 0.0, 1.0))
        rendered = convolve_with_rir(base_audio, sr, rir_wf, rir_sr, wet_mix=wet)
    elif rir_markers:
        total = len(rir_markers)
        tasks: list[tuple[RirMarker, np.ndarray]] = []
        for marker in rir_markers:
            s_idx = max(0, int(round(marker.start_s * sr)))
            e_idx = min(base_audio.shape[0], int(round(marker.end_s * sr)))
            seg = base_audio[s_idx:e_idx]
            if seg.size > 0:
                tasks.append((marker, seg))

        def _render_one(item: tuple[RirMarker, np.ndarray]) -> tuple[float, float, np.ndarray]:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Final export cancelled.")
            m, seg = item
            return (m.start_s, m.end_s, apply_segment_effects(seg, sr, m, sim_max_order=12))

        workers = max(1, min(config.performance.cpu_threads, len(tasks)))
        replacements: list[tuple[float, float, np.ndarray]] = []
        if workers > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, res in enumerate(pool.map(_render_one, tasks)):
                    replacements.append(res)
                    _progress(
                        10 + int(30 * (idx + 1) / max(1, total)),
                        f"Rendering segment {idx + 1}/{total}...",
                    )
        else:
            for idx, task in enumerate(tasks):
                replacements.append(_render_one(task))
                _progress(
                    10 + int(30 * (idx + 1) / max(1, total)),
                    f"Rendering segment {idx + 1}/{total}...",
                )
        rendered = stitch_segments_into_base(base_audio, sr, replacements, crossfade_ms=15.0)

    rendered = apply_master_limiter(rendered, sr, ceiling_db=-1.0)
    audio_for_mux = save_audio(config.tmp_dir / "final_processed_vocals.wav", rendered, sr)
    _progress(45, "Acoustic processing complete.")

    if demucs_params.enabled:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Final export cancelled.")

        reused_bg = (
            preseparated_background_path is not None
            and preseparated_background_path.exists()
            and demucs_params.separator == SeparatorEngine.BS_ROFORMER
        )
        bg_path = (
            preseparated_background_path
            if reused_bg and preseparated_background_path is not None
            else config.tmp_dir / f"{input_video_path.stem}_sep_bg.wav"
        )
        try:
            if reused_bg:
                _log("Reusing pre-separated BS-RoFormer background stem (backing vocals + music).")
                _progress(75, "Reusing cached BS-RoFormer background stem...")
            else:
                separate_vocals_and_background(
                    source_audio_path,
                    output_vocals_path=None,
                    output_background_path=bg_path,
                    separator=demucs_params.separator,
                    demucs_model=demucs_params.model_name,
                    config=config,
                    progress_callback=lambda v, d: _progress(45 + int(v * 0.30), d),
                    cancel_event=cancel_event,
                )
            mixed_path = config.tmp_dir / f"{input_video_path.stem}_sep_mixed.wav"
            _progress(78, "Mixing original background with converted vocals...")
            mix_audio_files(
                bg_path,
                audio_for_mux,
                mixed_path,
                volume_ratio_audio1=demucs_params.background_volume_ratio,
            )
            # Final broadcast limiter on combined stereo mix
            mix_arr, mix_sr = load_audio(mixed_path, mono=False)
            mix_arr = apply_master_limiter(mix_arr, mix_sr, ceiling_db=-1.0)
            audio_for_mux = save_audio(mixed_path, mix_arr, mix_sr)
        except Exception as exc:
            _log(
                f"{demucs_params.separator.display_name} background mix failed ({exc}); "
                "continuing with vocals only.",
                True,
            )
        finally:
            if not reused_bg:
                bg_path.unlink(missing_ok=True)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Final export cancelled.")

    _progress(85, "Muxing high-quality 256k AAC audio into video via FFmpeg...")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    final_video_path = output_dir / f"output_video_final_{input_video_path.stem}_{timestamp}.mp4"
    mux_audio_into_video(input_video_path, audio_for_mux, final_video_path, audio_bitrate="256k")
    _progress(100, f"Export complete: {final_video_path.name}")
    return final_video_path
