"""Voice swap pipeline: optional BS-RoFormer vocal isolation + multi-engine VC + stitching."""

from __future__ import annotations

import inspect
import logging
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from videovoiceswap.audio.effects import match_rms_loudness
from videovoiceswap.audio.io import load_audio, resample_audio, save_audio
from videovoiceswap.audio.stitching import (
    match_length,
    merge_time_ranges,
    stitch_segments_into_base,
)
from videovoiceswap.audio.waveform import WaveformEnvelope, compute_waveform_envelope
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import VoiceMarker
from videovoiceswap.domain.params import DereverbMethod, SeparatorEngine, VCEngine, VCParams
from videovoiceswap.models.clearvoice import ClearVoiceRunner
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback
from videovoiceswap.models.rt60 import estimate_rt60_blind_array, estimate_speech_drr_proxy
from videovoiceswap.models.seed_vc import SeedVCRunner
from videovoiceswap.models.seed_vc_v2 import SeedVCV2Runner
from videovoiceswap.models.separator import separate_vocals_and_background
from videovoiceswap.models.vevo2 import Vevo2FMRunner
from videovoiceswap.models.wpe import wpe_dereverberate
from videovoiceswap.models.yingmusic_svc import YingMusicSVCRunner

logger = logging.getLogger(__name__)

_VC_MODEL_KEYS = ("seed_vc", "yingmusic_svc", "seed_vc_v2", "vevo2_fm")


@dataclass(frozen=True, slots=True)
class VoiceSwapResult:
    """Output of the voice conversion pipeline including precomputed waveform envelope."""

    swapped_audio_path: Path
    sample_rate: int
    duration_s: float
    envelope: WaveformEnvelope
    separated_background_path: Path | None = None
    separated_vocals_path: Path | None = None
    used_isolated_vocals: bool = False
    converted_ranges: tuple[tuple[float, float], ...] = ()


def _engine_model_key(engine: VCEngine) -> str:
    if engine == VCEngine.YINGMUSIC_SVC:
        return "yingmusic_svc"
    if engine == VCEngine.SEED_VC_V2:
        return "seed_vc_v2"
    if engine == VCEngine.VEVO2_FM:
        return "vevo2_fm"
    return "seed_vc"


def _create_vc_runner(engine: VCEngine, config: AppConfig) -> Any:
    if engine == VCEngine.YINGMUSIC_SVC:
        return YingMusicSVCRunner(config)
    if engine == VCEngine.SEED_VC_V2:
        return SeedVCV2Runner(config)
    if engine == VCEngine.VEVO2_FM:
        return Vevo2FMRunner(config)
    return SeedVCRunner(config)


def _load_vc_runner(
    runner: Any,
    engine: VCEngine,
    params: VCParams,
    progress_callback: ProgressCallback,
) -> None:
    if isinstance(runner, SeedVCV2Runner):
        runner.load(
            load_ar=params.convert_style,
            progress_callback=progress_callback,
        )
    elif isinstance(runner, (YingMusicSVCRunner, Vevo2FMRunner)):
        runner.load(progress_callback=progress_callback)
    else:
        f0_flag = engine == VCEngine.SEED_VC_V1_SINGING or params.f0_condition
        runner.load(f0_flag, progress_callback=progress_callback)


def run_voice_swap_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    source_audio_path: Path,
    target_voice_path: Path,
    markers: Sequence[VoiceMarker],
    params: VCParams,
    vc_runner: Any | None = None,
    clearvoice_runner: ClearVoiceRunner | None = None,
    preseparated_vocals_path: Path | None = None,
    preseparated_background_path: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> VoiceSwapResult:
    """Run voice conversion on marked segments and stitch back into the full source track."""

    def _log(msg: str, is_error: bool = False) -> None:
        if log_callback:
            log_callback(msg, is_error)
        elif is_error:
            logger.error(msg)
        else:
            logger.info(msg)

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    if not markers:
        raise ValueError("At least one voice marker is required for voice conversion.")

    # Coalesce overlapping markers so overlapping manual/speaker spans are never converted twice
    merged_ranges = merge_time_ranges([(m.start_s, m.end_s) for m in markers])
    if len(merged_ranges) < len(markers):
        _log(
            f"Coalesced {len(markers)} overlapping/adjacent markers into "
            f"{len(merged_ranges)} clean conversion span(s)."
        )
    effective_markers = [
        VoiceMarker(start_s=s, end_s=e, label=f"Span {i + 1}")
        for i, (s, e) in enumerate(merged_ranges)
    ]

    engine = params.resolved_engine()
    active_key = _engine_model_key(engine)
    separated_bg_path: Path | None = preseparated_background_path
    separated_voc_path: Path | None = preseparated_vocals_path
    effective_source_path = source_audio_path
    used_isolated_vocals = False

    # Optional pre-VC lead vocal isolation using BS-RoFormer 3-stem separation.
    # Reuses cached stems from Auto Speakers if already available, avoiding redundant GPU passes.
    if params.isolate_vocals_before_vc:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Voice swap cancelled by user.")
        if preseparated_vocals_path is not None and preseparated_vocals_path.exists():
            effective_source_path = preseparated_vocals_path
            used_isolated_vocals = True
            _log("Reusing pre-separated BS-RoFormer lead vocals from speaker detection.")
        else:
            # Free idle GPU models before BS-RoFormer so VRAM stays clean
            model_manager.ensure_vram_headroom(min_free_gb=6.0)
            _progress(1, "BS-RoFormer: Isolating lead vocals & caching background...")
            _log("BS-RoFormer: Separating lead vocals from backing harmonies & music before VC...")
            run_tag = uuid.uuid4().hex[:8]
            vocals_out = (
                config.tmp_dir / f"{source_audio_path.stem}_bsroformer_vocals_{run_tag}.wav"
            )
            bg_out = config.tmp_dir / f"{source_audio_path.stem}_bsroformer_bg_{run_tag}.wav"
            voc_path, bg_path = separate_vocals_and_background(
                source_audio_path,
                output_vocals_path=vocals_out,
                output_background_path=bg_out,
                separator=SeparatorEngine.BS_ROFORMER,
                config=config,
                progress_callback=lambda v, d: _progress(1 + int(v * 0.14), d),
                cancel_event=cancel_event,
            )
            if voc_path is not None and voc_path.exists():
                effective_source_path = voc_path
                separated_voc_path = voc_path
                separated_bg_path = bg_path
                used_isolated_vocals = True
                _log("BS-RoFormer isolation complete (clean lead vocals ready; background cached).")

    _progress(16 if params.isolate_vocals_before_vc else 2, "Loading source audio...")
    base_audio, source_sr = load_audio(effective_source_path, mono=True)

    # Acquire or create the requested VC engine runner through ModelManager.
    # Unload any other previously-cached VC engine so VRAM stays clean when switching engines.
    runner = vc_runner
    managed_vc = False
    if runner is None:
        for key in _VC_MODEL_KEYS:
            if key != active_key:
                model_manager.unload(key)

        cached = model_manager.get(active_key)
        expected_cls: type[Any] = {
            "seed_vc": SeedVCRunner,
            "yingmusic_svc": YingMusicSVCRunner,
            "seed_vc_v2": SeedVCV2Runner,
            "vevo2_fm": Vevo2FMRunner,
        }[active_key]
        if isinstance(cached, expected_cls):
            runner = cached
        else:
            runner = _create_vc_runner(engine, config)
            model_manager.set(active_key, runner)
        managed_vc = True

    cv_runner = clearvoice_runner
    managed_cv = False
    load_start = 16.0 if params.isolate_vocals_before_vc else 2.0
    load_span = 10.0
    base_pct = load_start + load_span
    span_pct = 88.0 - base_pct

    try:
        _load_vc_runner(
            runner,
            engine,
            params,
            progress_callback=lambda v, d: _progress(
                int(load_start + (v / 100.0) * load_span), f"Model Load: {d}"
            ),
        )

        if params.reduce_source_echo and cv_runner is None:
            cached_cv = model_manager.get("clearvoice")
            if isinstance(cached_cv, ClearVoiceRunner):
                cv_runner = cached_cv

        total_markers = len(effective_markers)
        replacements: list[tuple[float, float, np.ndarray]] = []
        converted_ranges: list[tuple[float, float]] = []

        # Compute ONE global median voiced F0 across all marked spans for multi-marker F0 workflows
        # (e.g., diarized speaker turns) so every turn receives the exact same pitch shift.
        global_src_f0_median: float | None = None
        convert_sig = inspect.signature(runner.convert_segment)
        supports_f0_override = "source_f0_median_override" in convert_sig.parameters
        if (
            total_markers > 1
            and params.auto_f0_adjust
            and engine.supports_singing_f0
            and supports_f0_override
            and hasattr(runner, "estimate_source_f0_median")
        ):
            max_samples_budget = int(45.0 * source_sr)
            collected: list[np.ndarray] = []
            collected_len = 0
            for m in effective_markers:
                if m.duration_s < 0.12:
                    continue
                s_i = max(0, int(round(m.start_s * source_sr)))
                e_i = min(base_audio.shape[0], int(round(m.end_s * source_sr)))
                if e_i <= s_i:
                    continue
                take = min(e_i - s_i, max_samples_budget - collected_len)
                if take <= 0:
                    break
                collected.append(base_audio[s_i : s_i + take])
                collected_len += take
            if collected:
                try:
                    global_src_f0_median = runner.estimate_source_f0_median(
                        np.concatenate(collected), source_sr
                    )
                    if global_src_f0_median is not None:
                        _log(
                            f"Global speaker F0 reference: {global_src_f0_median:.1f} Hz across "
                            f"{total_markers} markers (eliminates per-marker pitch jumps)."
                        )
                except Exception as exc:
                    logger.debug("Global source F0 median estimation skipped: %s", exc)

        for idx, marker in enumerate(effective_markers):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Voice swap cancelled by user.")

            if marker.duration_s < 0.12:
                _log(
                    f"Skipping ultra-short marker {idx + 1} ({marker.duration_s:.3f}s < 0.12s); "
                    "keeping original audio."
                )
                continue

            seg_base = base_pct + (idx / total_markers) * span_pct
            seg_span = span_pct / total_markers
            _progress(
                int(seg_base),
                f"Segment {idx + 1}/{total_markers} ({marker.start_s:.2f}s - {marker.end_s:.2f}s)",
            )

            start_sample = max(0, int(round(marker.start_s * source_sr)))
            end_sample = min(base_audio.shape[0], int(round(marker.end_s * source_sr)))
            seg_audio = base_audio[start_sample:end_sample]
            if seg_audio.size == 0:
                continue

            # Pad brief markers (< 0.65s) with surrounding audio context so STFT/F0/mel models
            # never suffer reflection-padding failures or clipped pitch contours, then slice back.
            ctx_left = 0
            ctx_right = 0
            if marker.duration_s < 0.65:
                pad_samples = int(round(0.25 * source_sr))
                ctx_start = max(0, start_sample - pad_samples)
                ctx_end = min(base_audio.shape[0], end_sample + pad_samples)
                ctx_left = start_sample - ctx_start
                ctx_right = ctx_end - end_sample
                work_audio = base_audio[ctx_start:ctx_end]
            else:
                work_audio = seg_audio
            work_sr = source_sr

            # Optional echo reduction gated by fast EUSIPCO 2018 subband RT60:
            # Auto picks singing-safe WPE linear prediction for F0/singing engines
            # (zero neural hallucination) and ClearVoice SE for speech-only engines.
            se_used = False
            dereverb_mode = params.resolved_dereverb_method()
            if dereverb_mode != DereverbMethod.OFF:
                est_rt60 = estimate_rt60_blind_array(seg_audio, source_sr)
                if est_rt60 is not None and params.source_echo_rt60_threshold < est_rt60 <= 3.5:
                    # Confirm low DRR (< +8 dB) so close-miked audio with mild ambient noise
                    # doesn't falsely trigger destructive echo cleanup.
                    seg_8k = (
                        resample_audio(seg_audio, source_sr, 8000)
                        if source_sr != 8000
                        else seg_audio
                    )
                    est_drr = estimate_speech_drr_proxy(seg_8k, fs=8000)
                    if est_drr is not None and est_drr >= 8.0:
                        _log(
                            f"Seg {idx + 1}: close-miked voice detected (DRR={est_drr:+.1f}dB) -> "
                            "skipping echo cleanup to preserve natural vocal clarity."
                        )
                        est_rt60 = None
                if est_rt60 is not None and params.source_echo_rt60_threshold < est_rt60 <= 3.5:
                    se_span = seg_span * 0.15

                    def _se_run_prog(
                        val: int,
                        desc: str,
                        *,
                        _sb: float = seg_base,
                        _sp: float = se_span,
                        _i: int = idx,
                    ) -> None:
                        _progress(
                            int(_sb + (val / 100.0) * _sp),
                            f"Seg {_i + 1}/{total_markers}: {desc}",
                        )

                    if dereverb_mode == DereverbMethod.WPE:
                        _log(
                            f"Seg {idx + 1}: RT60={est_rt60:.2f}s > "
                            f"{params.source_echo_rt60_threshold:.2f}s -> applying WPE linear dereverb "
                            "(singing-safe, preserves vocal harmonics)."
                        )
                        try:
                            work_audio = wpe_dereverberate(
                                work_audio,
                                source_sr,
                                progress_callback=_se_run_prog,
                                cancel_event=cancel_event,
                            )
                            work_sr = source_sr
                            se_used = True
                        except InterruptedError:
                            raise
                        except Exception as exc:
                            _log(f"WPE dereverb failed on seg {idx + 1}: {exc}", True)
                    else:
                        if cv_runner is None and ClearVoiceRunner.is_available(config):
                            cv_runner = ClearVoiceRunner(config)
                            seg_base_int = int(seg_base)

                            def _se_load_prog(_v: int, d: str, _sb: int = seg_base_int) -> None:
                                _progress(_sb, f"SE Load: {d}")

                            cv_runner.load(progress_callback=_se_load_prog)
                            model_manager.set("clearvoice", cv_runner)
                            managed_cv = True
                        if cv_runner is not None:
                            _log(
                                f"Seg {idx + 1}: RT60={est_rt60:.2f}s > "
                                f"{params.source_echo_rt60_threshold:.2f}s -> applying ClearVoice SE (GPU)."
                            )
                            try:
                                work_audio, work_sr = cv_runner.enhance_array(
                                    work_audio,
                                    source_sr,
                                    progress_callback=_se_run_prog,
                                    cancel_event=cancel_event,
                                )
                                se_used = True
                            except InterruptedError:
                                raise
                            except Exception as exc:
                                _log(f"ClearVoice SE failed on seg {idx + 1}: {exc}", True)
                elif est_rt60 is not None and est_rt60 > 3.5:
                    _log(
                        f"Seg {idx + 1}: RT60={est_rt60:.2f}s (>3.5s likely music/ambience) -> "
                        "skipping echo cleanup to preserve natural vocal tone."
                    )

            vc_base = seg_base + (seg_span * 0.15 if se_used else 0.0)
            vc_span = seg_span * (0.85 if se_used else 1.0)

            def _seg_prog(
                val: int,
                desc: str,
                *,
                _sb: float = vc_base,
                _ss: float = vc_span,
                _i: int = idx,
            ) -> None:
                _progress(
                    int(_sb + (val / 100.0) * _ss),
                    f"Seg {_i + 1}/{total_markers}: {desc}",
                )

            vc_kwargs: dict[str, Any] = {
                "progress_callback": _seg_prog,
                "cancel_event": cancel_event,
            }
            if supports_f0_override and global_src_f0_median is not None:
                vc_kwargs["source_f0_median_override"] = global_src_f0_median
            vc_sr, full_seg = runner.convert_segment(
                work_audio,
                work_sr,
                str(target_voice_path),
                params,
                **vc_kwargs,
            )
            if vc_sr != source_sr:
                full_seg = resample_audio(full_seg, vc_sr, source_sr)

            if ctx_left > 0 or ctx_right > 0:
                full_seg = match_length(full_seg, ctx_left + seg_audio.shape[0] + ctx_right)
                full_seg = full_seg[ctx_left : ctx_left + seg_audio.shape[0]]
            full_seg = match_length(full_seg, seg_audio.shape[0])
            if params.match_source_loudness:
                full_seg = match_rms_loudness(full_seg, seg_audio)
            replacements.append((marker.start_s, marker.end_s, full_seg))
            converted_ranges.append((marker.start_s, marker.end_s))

            # Periodically release fragmented CUDA cache blocks across large diarized marker sets
            if (idx + 1) % 15 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        _progress(90, "Stitching converted segments with crossfades...")
        stitched = stitch_segments_into_base(base_audio, source_sr, replacements, crossfade_ms=20.0)

        out_path = config.tmp_dir / f"{source_audio_path.stem}_swapped_{uuid.uuid4().hex[:8]}.wav"
        save_audio(out_path, stitched, source_sr)

        _progress(96, "Computing waveform envelope...")
        envelope = compute_waveform_envelope(stitched, source_sr)
        _progress(100, "Voice swap complete.")

        return VoiceSwapResult(
            swapped_audio_path=out_path,
            sample_rate=source_sr,
            duration_s=float(stitched.shape[0]) / float(source_sr),
            envelope=envelope,
            separated_background_path=separated_bg_path,
            separated_vocals_path=separated_voc_path,
            used_isolated_vocals=used_isolated_vocals,
            converted_ranges=tuple(converted_ranges),
        )
    finally:
        # Keep models warm in VRAM across runs unless user enabled auto_unload_models
        if config.automation.auto_unload_models:
            if managed_vc:
                model_manager.unload(active_key)
            if managed_cv:
                model_manager.unload("clearvoice")
