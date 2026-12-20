"""Full-track and per-segment RIR/FX preview rendering pipelines (multi-core Pedalboard)."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from videovoiceswap.audio.effects import (
    apply_master_limiter,
    apply_segment_effects,
    convolve_with_rir,
)
from videovoiceswap.audio.io import load_audio, save_audio
from videovoiceswap.audio.stitching import stitch_segments_into_base
from videovoiceswap.audio.waveform import WaveformEnvelope, compute_waveform_envelope
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, RirMode, SegmentEffects
from videovoiceswap.models.manager import ProgressCallback


@dataclass(frozen=True, slots=True)
class PreviewResult:
    """Structured result for the Tab 3 final mix preview (replaces brittle worker.args reads)."""

    preview_audio_path: Path
    sample_rate: int
    duration_s: float
    envelope: WaveformEnvelope
    active_markers: list[RirMarker]


def run_full_preview_pipeline(
    *,
    config: AppConfig,
    swapped_audio_path: Path,
    rir_markers: Sequence[RirMarker],
    use_global_s2r: bool,
    global_s2r_rir_path: Path | None,
    global_s2r_wet_mix_pct: int,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> PreviewResult:
    """Render full-track preview with either Global Speech2RIR or parallel per-segment RIR/FX."""

    def _progress(val: int, desc: str) -> None:
        if progress_callback:
            progress_callback(max(0, min(100, int(val))), desc)

    _progress(5, "Loading swapped audio for preview...")
    base_audio, sr = load_audio(swapped_audio_path, mono=True)
    duration_s = float(base_audio.shape[0]) / float(sr) if sr > 0 else 0.0

    active_markers: list[RirMarker] = []
    if use_global_s2r:
        if not global_s2r_rir_path or not global_s2r_rir_path.exists():
            raise FileNotFoundError(
                "Global Speech2RIR mode is active, but no estimated RIR file exists."
            )
        _progress(25, "Applying global Speech2RIR convolution...")
        rir_wf, rir_sr = load_audio(global_s2r_rir_path, mono=True)
        wet = float(np.clip(global_s2r_wet_mix_pct / 100.0, 0.0, 1.0))
        rendered = convolve_with_rir(base_audio, sr, rir_wf, rir_sr, wet_mix=wet)
        active_markers = [
            RirMarker(
                start_s=0.0,
                end_s=duration_s,
                mode=RirMode.SPEECH2RIR,
                s2r_rir_path=str(global_s2r_rir_path),
                effects=SegmentEffects(rir_wet_mix=wet),
            )
        ]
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
                raise InterruptedError("Preview generation cancelled.")
            m, seg = item
            return (m.start_s, m.end_s, apply_segment_effects(seg, sr, m))

        workers = max(1, min(config.performance.cpu_threads, len(tasks)))
        replacements: list[tuple[float, float, np.ndarray]] = []
        if workers > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, res in enumerate(pool.map(_render_one, tasks)):
                    replacements.append(res)
                    _progress(
                        15 + int(70 * (idx + 1) / max(1, total)),
                        f"Previewing RIR segment {idx + 1}/{total}...",
                    )
        else:
            for idx, task in enumerate(tasks):
                replacements.append(_render_one(task))
                _progress(
                    15 + int(70 * (idx + 1) / max(1, total)),
                    f"Previewing RIR segment {idx + 1}/{total}...",
                )

        rendered = stitch_segments_into_base(base_audio, sr, replacements, crossfade_ms=15.0)
        active_markers = list(rir_markers)
    else:
        rendered = base_audio

    rendered = apply_master_limiter(rendered, sr, ceiling_db=-1.0)
    out_path = config.tmp_dir / f"final_mix_preview_{uuid.uuid4().hex[:8]}.wav"
    save_audio(out_path, rendered, sr)
    _progress(92, "Computing preview waveform...")
    envelope = compute_waveform_envelope(rendered, sr)
    _progress(100, "Preview ready.")

    return PreviewResult(
        preview_audio_path=out_path,
        sample_rate=sr,
        duration_s=duration_s,
        envelope=envelope,
        active_markers=active_markers,
    )


def render_segment_preview(
    *,
    config: AppConfig,
    swapped_audio_path: Path,
    marker: RirMarker,
    segment_index: int,
) -> Path:
    """Render a single segment with its current RIR + Pedalboard FX for fast auditioning."""
    seg_audio, sr = load_audio(
        swapped_audio_path,
        mono=True,
        offset_s=marker.start_s,
        duration_s=marker.duration_s,
    )
    processed = apply_master_limiter(apply_segment_effects(seg_audio, sr, marker), sr)
    out_path = config.tmp_dir / f"preview_segment_{segment_index}_{uuid.uuid4().hex[:8]}.wav"
    return save_audio(out_path, processed, sr)
