"""One-click fully automated best-quality pipeline (Clean -> Swap -> Acoustics -> Mix -> Export)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, VoiceMarker
from videovoiceswap.domain.params import (
    DemucsParams,
    EnvironmentPreset,
    SceneDetectParams,
    VCParams,
)
from videovoiceswap.models.clearvoice import ClearVoiceRunner
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback
from videovoiceswap.models.scenedetect import SCENEDETECT_AVAILABLE, detect_scene_cuts
from videovoiceswap.models.speech2rir import Speech2RIRRunner
from videovoiceswap.pipelines.auto_rir import run_auto_rir_pipeline
from videovoiceswap.pipelines.export import run_final_export_pipeline
from videovoiceswap.pipelines.preview import PreviewResult, run_full_preview_pipeline
from videovoiceswap.pipelines.voice_swap import VoiceSwapResult, run_voice_swap_pipeline


@dataclass(frozen=True, slots=True)
class AutoPipelineResult:
    """Complete artifacts produced by One-Click Auto Process so all UI tabs stay populated."""

    cleaned_target_path: Path
    swap_result: VoiceSwapResult
    scene_cuts_s: list[float]
    rir_markers: list[RirMarker]
    preview_result: PreviewResult
    final_video_path: Path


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
    auto_clean_target: bool = True,
    auto_detect_scenes: bool = True,
    auto_match_acoustics: bool = True,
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

    # 1. Optional target voice cleanup (0% -> 8%)
    effective_target = target_voice_path
    if auto_clean_target and ClearVoiceRunner.is_available(config):
        _check_cancel()
        _progress(2, "Auto 1/5: Enhancing target reference voice (ClearVoice)...")
        cv = ClearVoiceRunner(config)
        try:
            cleaned_out = config.tmp_dir / f"{target_voice_path.stem}_auto_cleaned.wav"
            effective_target = cv.enhance_file(target_voice_path, cleaned_out)
            _log(f"Auto-cleaned target voice: {effective_target.name}")
        except Exception as exc:
            _log(f"Target auto-cleanup skipped ({exc}); using original target.", False)
        finally:
            cv.unload()

    # 2. Voice Conversion (8% -> 55%)
    _check_cancel()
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
        params=vc_params,
        progress_callback=lambda v, d: _progress(8 + int(v * 0.47), f"Auto 2/5 VC: {d}"),
        log_callback=log_callback,
        cancel_event=cancel_event,
    )

    # 3. Automatic Scene Detection + Speech2RIR Acoustic Matching (55% -> 72%)
    _check_cancel()
    scene_cuts: list[float] = []
    rir_markers: list[RirMarker] = []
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
                _log(f"Scene detection skipped ({exc}); using fixed segments.", False)

        _check_cancel()
        try:
            rir_markers = run_auto_rir_pipeline(
                config=config,
                model_manager=model_manager,
                source_audio_path=source_audio_path,
                default_room_dim=default_room_dim,
                segment_duration_s=20.0,
                scene_cuts_s=scene_cuts,
                use_scene_cuts=len(scene_cuts) > 0,
                progress_callback=lambda v, d: _progress(
                    60 + int(v * 0.12), f"Auto 3/5 Acoustics: {d}"
                ),
                log_callback=log_callback,
                cancel_event=cancel_event,
            )
            _log(f"Auto matched room acoustics across {len(rir_markers)} segment(s).")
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
        global_s2r_wet_mix_pct=35,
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
        global_s2r_wet_mix_pct=35,
        demucs_params=demucs_params,
        preseparated_background_path=swap_res.separated_background_path,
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
    )
