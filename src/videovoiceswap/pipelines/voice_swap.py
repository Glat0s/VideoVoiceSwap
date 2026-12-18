"""Voice swap pipeline: optional echo reduction + Seed-VC + in-memory crossfade stitching."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from videovoiceswap.audio.effects import match_rms_loudness
from videovoiceswap.audio.io import load_audio, resample_audio, save_audio
from videovoiceswap.audio.stitching import match_length, stitch_segments_into_base
from videovoiceswap.audio.waveform import WaveformEnvelope, compute_waveform_envelope
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import VoiceMarker
from videovoiceswap.domain.params import VCParams
from videovoiceswap.models.clearvoice import ClearVoiceRunner
from videovoiceswap.models.manager import LogCallback, ModelManager, ProgressCallback
from videovoiceswap.models.rt60 import estimate_rt60_blind_array
from videovoiceswap.models.seed_vc import SeedVCRunner

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VoiceSwapResult:
    """Output of the voice conversion pipeline including precomputed waveform envelope."""

    swapped_audio_path: Path
    sample_rate: int
    duration_s: float
    envelope: WaveformEnvelope


def run_voice_swap_pipeline(
    *,
    config: AppConfig,
    model_manager: ModelManager,
    source_audio_path: Path,
    target_voice_path: Path,
    markers: Sequence[VoiceMarker],
    params: VCParams,
    vc_runner: SeedVCRunner | None = None,
    clearvoice_runner: ClearVoiceRunner | None = None,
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

    _progress(0, "Loading source audio...")
    base_audio, source_sr = load_audio(source_audio_path, mono=True)

    # Acquire or create Seed-VC runner through ModelManager
    runner = vc_runner
    managed_vc = False
    if runner is None:
        cached = model_manager.get("seed_vc")
        if isinstance(cached, SeedVCRunner):
            runner = cached
        else:
            runner = SeedVCRunner(config)
            model_manager.set("seed_vc", runner)
        managed_vc = True

    cv_runner = clearvoice_runner
    managed_cv = False
    try:
        runner.load(
            params.f0_condition,
            progress_callback=lambda v, d: _progress(int(v * 0.12), f"Model Load: {d}"),
        )

        if params.reduce_source_echo and cv_runner is None:
            cached_cv = model_manager.get("clearvoice")
            if isinstance(cached_cv, ClearVoiceRunner):
                cv_runner = cached_cv

        total_markers = len(markers)
        replacements: list[tuple[float, float, np.ndarray]] = []
        base_pct = 15.0
        span_pct = 73.0

        for idx, marker in enumerate(markers):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Voice swap cancelled by user.")

            if marker.duration_s <= 0.01:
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

            work_audio = seg_audio
            work_sr = source_sr

            # Optional echo reduction gated by fast BlindRT60 (lazy ClearVoice load, in-memory GPU SE).
            # Guard upper bound <= 3.5s so background music false-positives (e.g. RT60=5s+) don't
            # trigger unnecessary ClearVoice passes that slow down conversion and hollow out speech.
            if params.reduce_source_echo:
                est_rt60 = estimate_rt60_blind_array(seg_audio, source_sr)
                if est_rt60 is not None and params.source_echo_rt60_threshold < est_rt60 <= 3.5:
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
                            work_audio, work_sr = cv_runner.enhance_array(seg_audio, source_sr)
                        except Exception as exc:
                            _log(f"ClearVoice SE failed on seg {idx + 1}: {exc}", True)
                elif est_rt60 is not None and est_rt60 > 3.5:
                    _log(
                        f"Seg {idx + 1}: RT60={est_rt60:.2f}s (>3.5s likely music/ambience) -> "
                        "skipping ClearVoice SE to preserve natural vocal tone."
                    )

            def _seg_prog(
                val: int,
                desc: str,
                *,
                _sb: float = seg_base,
                _ss: float = seg_span,
                _i: int = idx,
            ) -> None:
                _progress(
                    int(_sb + (val / 100.0) * _ss),
                    f"Seg {_i + 1}/{total_markers}: {desc}",
                )

            # Pass the full marker segment directly to SeedVCRunner so Whisper overlap,
            # global median F0 alignment, and 370ms Hann crossfades stay seamless across the segment.
            vc_sr, full_seg = runner.convert_segment(
                work_audio,
                work_sr,
                str(target_voice_path),
                params,
                progress_callback=_seg_prog,
                cancel_event=cancel_event,
            )
            if vc_sr != source_sr:
                full_seg = resample_audio(full_seg, vc_sr, source_sr)

            full_seg = match_length(full_seg, seg_audio.shape[0])
            if params.match_source_loudness:
                full_seg = match_rms_loudness(full_seg, seg_audio)
            replacements.append((marker.start_s, marker.end_s, full_seg))

        _progress(90, "Stitching converted segments with crossfades...")
        stitched = stitch_segments_into_base(base_audio, source_sr, replacements, crossfade_ms=20.0)

        out_path = config.tmp_dir / f"{source_audio_path.stem}_swapped.wav"
        save_audio(out_path, stitched, source_sr)

        _progress(96, "Computing waveform envelope...")
        envelope = compute_waveform_envelope(stitched, source_sr)
        _progress(100, "Voice swap complete.")

        return VoiceSwapResult(
            swapped_audio_path=out_path,
            sample_rate=source_sr,
            duration_s=float(stitched.shape[0]) / float(source_sr),
            envelope=envelope,
        )
    finally:
        # Keep models warm in VRAM across runs unless user enabled auto_unload_models
        if config.automation.auto_unload_models:
            if managed_vc:
                model_manager.unload("seed_vc")
            if managed_cv:
                model_manager.unload("clearvoice")
