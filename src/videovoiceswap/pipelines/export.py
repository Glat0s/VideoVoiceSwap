"""Final mixdown pipeline: parallel RIR/FX + Demucs background + master limiter + FFmpeg mux."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from videovoiceswap.audio.effects import (
    apply_master_limiter,
    convolve_with_rir,
    promote_mono_to_stereo,
    render_adaptive_rir_track,
)
from videovoiceswap.audio.io import (
    load_audio,
    mix_stem_files_additive,
    mux_audio_into_video,
    resample_audio,
    save_audio,
)
from videovoiceswap.audio.stitching import is_partial_coverage, mask_audio_to_ranges
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, RirMode
from videovoiceswap.domain.params import DemucsParams, SeparatorEngine
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback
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
    smooth_morphing: bool = True,
    morph_crossfade_ms: float = 400.0,
    converted_voice_ranges: Sequence[tuple[float, float]] | None = None,
    model_manager: ModelManager | None = None,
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
    base_audio, sr = load_audio(swapped_audio_path, mono=False)
    duration_s = float(base_audio.shape[0]) / float(sr) if sr > 0 else 0.0
    partial_mask = bool(
        converted_voice_ranges and is_partial_coverage(converted_voice_ranges, duration_s)
    )

    need_stereo = use_global_s2r or any(
        m.mode != RirMode.DRY
        and (m.effects.stereo_width > 0.01 or abs(m.effects.stereo_pan) > 0.02)
        for m in rir_markers
    )
    if need_stereo and base_audio.ndim == 1:
        base_audio = promote_mono_to_stereo(base_audio)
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
        rendered = render_adaptive_rir_track(
            base_audio,
            sr,
            rir_markers,
            smooth_morphing=smooth_morphing,
            morph_crossfade_ms=morph_crossfade_ms,
            sim_max_order=12,
            max_workers=config.performance.cpu_threads,
            progress_callback=lambda v, d: _progress(10 + int(v * 0.32), d),
            cancel_event=cancel_event,
        )

    if partial_mask and converted_voice_ranges:
        # Preserve original stereo audio outside converted ranges even when BG mixing is disabled!
        orig_src_for_mask = base_audio
        if source_audio_path.exists():
            orig_loaded, orig_sr = load_audio(source_audio_path, mono=False)
            if orig_sr != sr:
                orig_loaded = resample_audio(orig_loaded, orig_sr, sr)
            orig_src_for_mask = orig_loaded
        rendered = mask_audio_to_ranges(
            rendered, orig_src_for_mask, sr, converted_voice_ranges, crossfade_ms=25.0
        )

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
                if model_manager is not None:
                    model_manager.ensure_vram_headroom(min_free_gb=6.0)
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
            _progress(78, "Mixing original background with converted vocals (unity gain)...")
            _, bg_applied = mix_stem_files_additive(
                audio_for_mux,
                bg_path,
                mixed_path,
                background_gain=demucs_params.background_volume_ratio,
                skip_if_bg_below_db=-30.0,
            )
            if not bg_applied:
                _log(
                    "Clean dialogue detected (negligible background stem < -30 dB); "
                    "keeping pristine unity-volume vocals."
                )
            mix_arr, mix_sr = load_audio(mixed_path, mono=False)
            # When only partial markers were swapped on the full mix, preserve untouched original
            # stereo audio outside converted markers so unswapped speakers never get double background!
            if partial_mask and converted_voice_ranges:
                orig_src, orig_sr = load_audio(source_audio_path, mono=False)
                if orig_sr != mix_sr:
                    orig_src = resample_audio(orig_src, orig_sr, mix_sr)
                mix_arr = mask_audio_to_ranges(
                    mix_arr, orig_src, mix_sr, converted_voice_ranges, crossfade_ms=25.0
                )
            # Final broadcast limiter on combined stereo mix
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
    safe_stem = input_video_path.stem[:120].strip() or "video"
    final_video_path = output_dir / f"output_video_final_{safe_stem}_{timestamp}.mp4"
    mux_audio_into_video(input_video_path, audio_for_mux, final_video_path, audio_bitrate="256k")
    _progress(100, f"Export complete: {final_video_path.name}")
    return final_video_path
