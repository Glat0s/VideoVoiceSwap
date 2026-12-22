"""One-click fully automated best-quality pipeline (Clean -> Swap -> Acoustics -> Mix -> Export)."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from videovoiceswap.audio.io import load_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, VoiceMarker
from videovoiceswap.domain.params import (
    AcousticTrackingParams,
    DemucsParams,
    EnvironmentPreset,
    SceneDetectParams,
    SeparatorEngine,
    VCParams,
)
from videovoiceswap.models.acoustic_tracker import AcousticProfile
from videovoiceswap.models.clearvoice import ClearVoiceRunner
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback
from videovoiceswap.models.rt60 import estimate_rt60_blind_array
from videovoiceswap.models.scenedetect import SCENEDETECT_AVAILABLE, detect_scene_cuts
from videovoiceswap.models.speech2rir import Speech2RIRRunner
from videovoiceswap.pipelines.auto_rir import run_adaptive_auto_rir_pipeline
from videovoiceswap.pipelines.export import run_final_export_pipeline
from videovoiceswap.pipelines.preview import PreviewResult, run_full_preview_pipeline
from videovoiceswap.pipelines.voice_swap import VoiceSwapResult, run_voice_swap_pipeline


def _needs_target_cleanup(target_voice_path: Path) -> tuple[bool, str]:
    """Check whether the target clip actually has noise/echo before running ClearVoice SE.

    Avoids dulling upper harmonics/air on already clean studio target clips.
    """
    try:
        audio, sr = load_audio(target_voice_path, mono=True)
        if audio.size < max(1600, int(0.2 * sr)):
            return False, "target clip too short"

        frame = max(1, int(0.025 * sr))
        n_frames = audio.size // frame
        if n_frames >= 8:
            frames = audio[: n_frames * frame].reshape(n_frames, frame)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            speech_lvl = float(np.percentile(rms, 90))
            noise_lvl = float(np.percentile(rms, 15))
            snr_db = 20.0 * math.log10(max(speech_lvl, 1e-6) / max(noise_lvl, 1e-6))
        else:
            snr_db = 30.0

        est_rt60 = estimate_rt60_blind_array(audio, sr)
        has_echo = est_rt60 is not None and est_rt60 >= 0.40
        has_noise = snr_db < 22.0
        if has_echo or has_noise:
            rt_txt = f"{est_rt60:.2f}s" if est_rt60 is not None else "n/a"
            return True, f"SNR≈{snr_db:.1f}dB, RT60≈{rt_txt}"
        rt_txt = f"{est_rt60:.2f}s" if est_rt60 is not None else "dry"
        return False, f"already studio-clean (SNR≈{snr_db:.1f}dB, RT60≈{rt_txt})"
    except Exception:
        return True, "quality check unavailable"


@dataclass(frozen=True, slots=True)
class AutoPipelineResult:
    """Complete artifacts produced by One-Click Auto Process so all UI tabs stay populated."""

    cleaned_target_path: Path
    swap_result: VoiceSwapResult
    scene_cuts_s: list[float]
    rir_markers: list[RirMarker]
    preview_result: PreviewResult
    final_video_path: Path
    acoustic_profile: AcousticProfile | None = None


def run_one_click_auto_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    input_video_path: Path,
    source_audio_path: Path,
    source_duration_s: float,
    target_voice_path: Path,
    output_dir: Path,
    voice_markers: Sequence[VoiceMarker],
    vc_params: VCParams,
    environment: EnvironmentPreset,
    default_room_dim: list[float],
    scene_detect_params: SceneDetectParams,
    demucs_params: DemucsParams,
    acoustic_tracking: AcousticTrackingParams | None = None,
    auto_clean_target: bool = True,
    auto_detect_scenes: bool = True,
    auto_match_acoustics: bool = True,
    preseparated_vocals_path: Path | None = None,
    preseparated_background_path: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> AutoPipelineResult:
    """Execute the full high-quality workflow automatically in a single click."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    def _log(msg: str, is_error: bool = False) -> None:
        if log_callback:
            log_callback(msg, is_error)

    def _check_cancel() -> None:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Auto pipeline cancelled by user.")

    # 1. Optional target voice cleanup (0% -> 8%) — smartly skipped on studio-clean clips
    effective_target = target_voice_path
    if auto_clean_target and ClearVoiceRunner.is_available(config):
        _check_cancel()
        need_clean, reason = _needs_target_cleanup(target_voice_path)
        if not need_clean:
            _log(f"Target voice {reason} — skipping ClearVoice SE to preserve full vocal air.")
        else:
            _progress(2, "Auto 1/5: Enhancing target reference voice (ClearVoice)...")
            cv = ClearVoiceRunner(config)
            try:
                cleaned_out = config.tmp_dir / f"{target_voice_path.stem}_auto_cleaned.wav"
                effective_target = cv.enhance_file(target_voice_path, cleaned_out)
                _log(f"Auto-cleaned target voice ({reason}): {effective_target.name}")
            except Exception as exc:
                _log(f"Target auto-cleanup skipped ({exc}); using original target.", False)
            finally:
                cv.unload()

    # 2. Voice Conversion (8% -> 55%)
    # When Step 5 will run BS-RoFormer background preservation anyway, run BS-RoFormer once upfront
    # before VC so Seed-VC, RMVPE, and Step 2 Acoustics all receive clean lead vocals AND Step 5
    # reuses the cached background stem with zero extra runtime and zero double-background.
    _check_cancel()
    effective_vc_params = vc_params
    if (
        demucs_params.enabled
        and demucs_params.separator == SeparatorEngine.BS_ROFORMER
        and not vc_params.isolate_vocals_before_vc
    ):
        effective_vc_params = replace(vc_params, isolate_vocals_before_vc=True)
        _log(
            "One-Click Auto: running BS-RoFormer upfront before VC (reused in Step 5 export for "
            "clean RMVPE pitch, accurate acoustics, and zero double-background)."
        )

    effective_markers = (
        list(voice_markers)
        if voice_markers
        else [VoiceMarker(start_s=0.0, end_s=source_duration_s, label="Full Audio (Auto)")]
    )
    swap_res = run_voice_swap_pipeline(
        config=config,
        model_manager=model_manager,
        source_audio_path=source_audio_path,
        target_voice_path=effective_target,
        markers=effective_markers,
        params=effective_vc_params,
        preseparated_vocals_path=preseparated_vocals_path,
        preseparated_background_path=preseparated_background_path,
        progress_callback=lambda v, d: _progress(8 + int(v * 0.47), f"Auto 2/5 VC: {d}"),
        log_callback=log_callback,
        cancel_event=cancel_event,
    )
    partial_ranges = None if swap_res.used_isolated_vocals else (swap_res.converted_ranges or None)

    # 3. Automatic Scene Detection + Adaptive Speech2RIR Acoustic Tracking (55% -> 72%)
    _check_cancel()
    tracking = acoustic_tracking or AcousticTrackingParams()
    scene_cuts: list[float] = []
    rir_markers: list[RirMarker] = []
    acoustic_profile: AcousticProfile | None = None
    if (
        auto_match_acoustics
        and environment != EnvironmentPreset.OUTSIDE
        and Speech2RIRRunner.is_available(config)
    ):
        if auto_detect_scenes and SCENEDETECT_AVAILABLE and source_duration_s > 15.0:
            try:
                _progress(56, "Auto 3/5: Detecting video scene cuts for per-scene acoustics...")
                scene_cuts = detect_scene_cuts(input_video_path, scene_detect_params)
                _log(f"Auto detected {len(scene_cuts)} scene cut(s).")
            except Exception as exc:
                _log(f"Scene detection skipped ({exc}); using acoustic tracking alone.", False)

        _check_cancel()
        try:
            auto_rir_res = run_adaptive_auto_rir_pipeline(
                config=config,
                model_manager=model_manager,
                source_audio_path=source_audio_path,
                default_room_dim=default_room_dim,
                segment_duration_s=20.0,
                scene_cuts_s=scene_cuts,
                use_scene_cuts=len(scene_cuts) > 0,
                acoustic_tracking=tracking,
                preseparated_vocals_path=(
                    swap_res.separated_vocals_path or preseparated_vocals_path
                ),
                swapped_audio_path=swap_res.swapped_audio_path,
                progress_callback=lambda v, d: _progress(
                    60 + int(v * 0.12), f"Auto 3/5 Acoustics: {d}"
                ),
                log_callback=log_callback,
                cancel_event=cancel_event,
            )
            rir_markers = auto_rir_res.markers
            acoustic_profile = auto_rir_res.profile
            shifts = len(acoustic_profile.change_points_s) if acoustic_profile else 0
            _log(
                f"Auto matched room acoustics across {len(rir_markers)} segment(s) "
                f"({shifts} detected shift(s))."
            )
        except Exception as exc:
            _log(f"Speech2RIR skipped ({exc}); exporting clean dry vocals.", True)

    # 4. Full Mix Preview Render (72% -> 80%)
    _check_cancel()
    preview_res = run_full_preview_pipeline(
        config=config,
        swapped_audio_path=swap_res.swapped_audio_path,
        rir_markers=rir_markers,
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=22,
        smooth_morphing=tracking.smooth_morphing,
        morph_crossfade_ms=tracking.morph_crossfade_ms,
        converted_voice_ranges=partial_ranges,
        source_audio_path=source_audio_path,
        progress_callback=lambda v, d: _progress(72 + int(v * 0.08), f"Auto 4/5 Mix: {d}"),
        cancel_event=cancel_event,
    )

    # 5. Demucs Background Preservation + Master Limiter + 256k AAC Mux (80% -> 100%)
    _check_cancel()
    final_video = run_final_export_pipeline(
        config=config,
        input_video_path=input_video_path,
        source_audio_path=source_audio_path,
        swapped_audio_path=swap_res.swapped_audio_path,
        output_dir=output_dir,
        rir_markers=rir_markers,
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=22,
        demucs_params=demucs_params,
        preseparated_background_path=swap_res.separated_background_path
        or preseparated_background_path,
        smooth_morphing=tracking.smooth_morphing,
        morph_crossfade_ms=tracking.morph_crossfade_ms,
        converted_voice_ranges=partial_ranges,
        model_manager=model_manager,
        progress_callback=lambda v, d: _progress(80 + int(v * 0.20), f"Auto 5/5 Export: {d}"),
        log_callback=log_callback,
        cancel_event=cancel_event,
    )

    _progress(100, f"One-Click Auto Export complete: {final_video.name}")
    return AutoPipelineResult(
        cleaned_target_path=effective_target,
        swap_result=swap_res,
        scene_cuts_s=scene_cuts,
        rir_markers=rir_markers,
        preview_result=preview_res,
        final_video_path=final_video,
        acoustic_profile=acoustic_profile,
    )
