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
            if ClearVoiceRunner.is_available(config):
                cv_runner = ClearVoiceRunner(config)
                cv_runner.load(
                    progress_callback=lambda v, d: _progress(12 + int(v * 0.03), f"SE Load: {d}")
                )
                model_manager.set("clearvoice", cv_runner)
                managed_cv = True
            else:
                _log("ClearVoice unavailable; skipping source echo reduction.", True)

        total_markers = len(markers)
        replacements: list[tuple[float, float, np.ndarray]] = []
        base_pct = 15.0
        span_pct = 72.0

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

            # Split very long segments into 25s sub-chunks for bounded VRAM
            max_chunk_samples = int(25.0 * source_sr)
            num_chunks = max(1, (seg_audio.shape[0] + max_chunk_samples - 1) // max_chunk_samples)
            converted_chunks: list[np.ndarray] = []

            for c_idx in range(num_chunks):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Voice swap cancelled by user.")

                c_start = c_idx * max_chunk_samples
                c_end = min(seg_audio.shape[0], (c_idx + 1) * max_chunk_samples)
                chunk_np = seg_audio[c_start:c_end]
                chunk_sr = source_sr

                # Optional echo reduction gated by fast BlindRT60 (null-safe!)
                if params.reduce_source_echo and cv_runner is not None:
                    est_rt60 = estimate_rt60_blind_array(chunk_np, chunk_sr)
                    if est_rt60 is not None and est_rt60 > params.source_echo_rt60_threshold:
                        _log(
                            f"Seg {idx + 1} chunk {c_idx + 1}: RT60={est_rt60:.2f}s > "
                            f"{params.source_echo_rt60_threshold:.2f}s -> applying ClearVoice SE."
                        )
                        raw_tmp = config.tmp_dir / f"se_in_{idx}_{c_idx}.wav"
                        clean_tmp = config.tmp_dir / f"se_out_{idx}_{c_idx}.wav"
                        try:
                            save_audio(raw_tmp, chunk_np, chunk_sr)
                            cv_runner.enhance_file(raw_tmp, clean_tmp)
                            chunk_np, chunk_sr = load_audio(clean_tmp, mono=True)
                        except Exception as exc:
                            _log(f"ClearVoice SE failed on seg {idx + 1}: {exc}", True)
                        finally:
                            raw_tmp.unlink(missing_ok=True)
                            clean_tmp.unlink(missing_ok=True)

                c_base = seg_base + (c_idx / num_chunks) * seg_span
                c_span = seg_span / num_chunks

                def _chunk_prog(
                    val: int,
                    desc: str,
                    *,
                    _cb: float = c_base,
                    _cs: float = c_span,
                    _i: int = idx,
                    _c: int = c_idx,
                    _nc: int = num_chunks,
                ) -> None:
                    _progress(
                        int(_cb + (val / 100.0) * _cs),
                        f"Seg {_i + 1}/{total_markers} Chunk {_c + 1}/{_nc}: {desc}",
                    )

                vc_sr, vc_chunk = runner.convert_segment(
                    chunk_np,
                    chunk_sr,
                    str(target_voice_path),
                    params,
                    progress_callback=_chunk_prog,
                    cancel_event=cancel_event,
                )
                if vc_sr != source_sr:
                    vc_chunk = resample_audio(vc_chunk, vc_sr, source_sr)
                converted_chunks.append(vc_chunk)

            full_seg = (
                np.concatenate(converted_chunks)
                if converted_chunks
                else np.zeros(seg_audio.shape[0], dtype=np.float32)
            )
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
        if managed_vc:
            model_manager.unload("seed_vc")
        if managed_cv:
            model_manager.unload("clearvoice")
