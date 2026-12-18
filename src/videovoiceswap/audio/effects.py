"""Room impulse response simulation, convolution, and Pedalboard effects chain."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
from pedalboard import (
    Compressor,
    Convolution,
    Gain,
    HighpassFilter,
    HighShelfFilter,
    Limiter,
    LowShelfFilter,
    Pedalboard,
    Plugin,
)

from videovoiceswap.audio.io import load_audio, resample_audio
from videovoiceswap.domain.markers import RirMarker, RirMode

logger = logging.getLogger(__name__)


def simulate_shoebox_rir(
    room_dim: list[float],
    rt60_target: float,
    sr: int,
    max_order: int = 12,
) -> np.ndarray:
    """Compute a simulated mono RIR via pyroomacoustics ShoeBox using Sabine's formula."""
    if len(room_dim) != 3 or not all(d > 0 for d in room_dim):
        raise ValueError(f"Invalid room dimensions: {room_dim}")

    rt60 = max(0.01, float(rt60_target))
    sx, sy, sz = (float(room_dim[0]), float(room_dim[1]), float(room_dim[2]))
    volume = sx * sy * sz
    surface_area = 2.0 * (sx * sy + sx * sz + sy * sz)
    alpha = float(np.clip(0.161 * volume / (rt60 * surface_area), 0.01, 0.99))

    room = pra.ShoeBox([sx, sy, sz], fs=sr, materials=pra.Material(alpha), max_order=max_order)
    source_pos = [sx / 2.0, sy / 2.0, sz / 2.0]
    mic_pos = [
        min(max(source_pos[0] + 1.0, 0.1), sx - 0.1),
        min(max(source_pos[1], 0.1), sy - 0.1),
        min(max(source_pos[2], 0.1), sz - 0.1),
    ]
    room.add_source(source_pos)
    room.add_microphone_array(pra.MicrophoneArray(np.array([mic_pos]).T, fs=sr))
    room.compute_rir()

    if not room.rir or not room.rir[0] or room.rir[0][0] is None or len(room.rir[0][0]) == 0:
        raise ValueError("pyroomacoustics produced an empty RIR.")

    rir = np.asarray(room.rir[0][0], dtype=np.float32)
    peak = float(np.max(np.abs(rir)))
    if peak > 1e-7:
        rir = rir / peak
    return rir


def _to_pedalboard_layout(audio: np.ndarray) -> tuple[np.ndarray, bool]:
    """Convert `(samples,)` or `(samples, channels)` to Pedalboard's `(channels, samples)`."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr, False
    return np.ascontiguousarray(arr.T), True


def _from_pedalboard_layout(audio: np.ndarray, was_2d: bool) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if was_2d and arr.ndim == 2:
        return np.ascontiguousarray(arr.T)
    return arr


def convolve_with_rir(
    audio: np.ndarray,
    sr: int,
    rir_waveform: np.ndarray,
    rir_sr: int,
    wet_mix: float = 1.0,
) -> np.ndarray:
    """Convolve audio with an RIR waveform in memory and blend dry/wet."""
    if audio.size == 0:
        return audio.astype(np.float32, copy=False)

    wet = float(np.clip(wet_mix, 0.0, 1.0))
    if wet <= 0.0:
        return audio.astype(np.float32, copy=True)

    rir = np.asarray(rir_waveform, dtype=np.float32)
    if rir.ndim > 1:
        rir = np.mean(rir, axis=1, dtype=np.float32)
    if rir_sr != sr:
        rir = resample_audio(rir, rir_sr, sr)

    pb_in, was_2d = _to_pedalboard_layout(audio)
    board = Pedalboard([Convolution(rir, sample_rate=sr)])
    convolved = _from_pedalboard_layout(board(pb_in, sample_rate=sr), was_2d)

    min_len = min(audio.shape[0], convolved.shape[0])
    dry = audio[:min_len].astype(np.float32, copy=False)
    wet_sig = convolved[:min_len]
    mixed = (1.0 - wet) * dry + wet * wet_sig
    return mixed.astype(np.float32, copy=False)


def match_rms_loudness(
    processed: np.ndarray,
    reference: np.ndarray,
    *,
    max_gain_db: float = 12.0,
) -> np.ndarray:
    """Match RMS loudness of `processed` to `reference` for seamless dialogue transitions."""
    proc = np.asarray(processed, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    if proc.size == 0 or ref.size == 0:
        return proc

    # Measure active RMS (ignore pure silence frames below -50 dBFS)
    ref_active = ref[np.abs(ref) > 3e-3]
    proc_active = proc[np.abs(proc) > 3e-3]
    if ref_active.size < 64 or proc_active.size < 64:
        return proc

    ref_rms = float(np.sqrt(np.mean(ref_active**2)))
    proc_rms = float(np.sqrt(np.mean(proc_active**2)))
    if proc_rms < 1e-6 or ref_rms < 1e-6:
        return proc

    max_ratio = float(10.0 ** (max_gain_db / 20.0))
    ratio = float(np.clip(ref_rms / proc_rms, 1.0 / max_ratio, max_ratio))
    scaled = proc * ratio
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.98:
        scaled = scaled * (0.98 / peak)
    return scaled.astype(np.float32, copy=False)


def apply_master_limiter(
    audio: np.ndarray,
    sr: int,
    *,
    ceiling_db: float = -1.0,
) -> np.ndarray:
    """Apply a transparent broadcast true-peak limiter to prevent clipping on export."""
    if audio.size == 0:
        return audio.astype(np.float32, copy=False)
    pb_in, was_2d = _to_pedalboard_layout(audio)
    board = Pedalboard([Limiter(threshold_db=float(ceiling_db), release_ms=60.0)])
    limited = _from_pedalboard_layout(board(pb_in, sample_rate=sr), was_2d)
    return limited.astype(np.float32, copy=False)


def apply_segment_effects(
    audio: np.ndarray,
    sr: int,
    marker: RirMarker,
    *,
    sim_max_order: int = 8,
) -> np.ndarray:
    """Apply all configured effects (pre-EQ/comp, RIR per explicit mode, volume/gain)."""
    if audio.size == 0:
        return audio.astype(np.float32, copy=False)

    fx = marker.effects
    processed = np.asarray(audio, dtype=np.float32)

    # 1. Pre-RIR tone & dynamics chain
    pre_chain: list[Plugin] = []
    if fx.highpass_enabled and fx.highpass_hz > 0:
        pre_chain.append(HighpassFilter(cutoff_frequency_hz=float(fx.highpass_hz)))
    if abs(fx.low_shelf_db) > 1e-3:
        pre_chain.append(LowShelfFilter(cutoff_frequency_hz=200.0, gain_db=float(fx.low_shelf_db)))
    if abs(fx.high_shelf_db) > 1e-3:
        pre_chain.append(
            HighShelfFilter(cutoff_frequency_hz=4000.0, gain_db=float(fx.high_shelf_db))
        )
    if fx.compressor_enabled:
        pre_chain.append(
            Compressor(
                threshold_db=float(fx.compressor_threshold_db),
                ratio=max(1.0, float(fx.compressor_ratio)),
            )
        )

    if pre_chain:
        pb_in, was_2d = _to_pedalboard_layout(processed)
        processed = _from_pedalboard_layout(Pedalboard(pre_chain)(pb_in, sample_rate=sr), was_2d)

    # 2. Acoustic RIR strictly following explicit marker.mode
    if marker.mode == RirMode.SPEECH2RIR and marker.s2r_rir_path:
        rir_path = Path(marker.s2r_rir_path)
        if rir_path.exists():
            try:
                rir_wf, rir_sr = load_audio(rir_path, mono=True)
                processed = convolve_with_rir(processed, sr, rir_wf, rir_sr, wet_mix=fx.rir_wet_mix)
            except Exception as exc:
                logger.warning("Failed to apply Speech2RIR %s: %s", rir_path, exc)
        else:
            logger.warning("Speech2RIR file not found: %s", rir_path)
    elif marker.mode == RirMode.SIMULATED:
        try:
            rir_wf = simulate_shoebox_rir(
                marker.simulated_rir.room_dim,
                marker.simulated_rir.rt60,
                sr,
                max_order=sim_max_order,
            )
            processed = convolve_with_rir(processed, sr, rir_wf, sr, wet_mix=fx.rir_wet_mix)
        except Exception as exc:
            logger.warning("Simulated RIR generation failed: %s", exc)
    # RirMode.DRY applies no convolution

    # 3. Post-RIR Volume & Gain stage
    total_gain_db = float(fx.volume_db) + (float(fx.gain_db) if fx.gain_enabled else 0.0)
    if abs(total_gain_db) > 1e-3:
        pb_in, was_2d = _to_pedalboard_layout(processed)
        processed = _from_pedalboard_layout(
            Pedalboard([Gain(gain_db=total_gain_db)])(pb_in, sample_rate=sr),
            was_2d,
        )

    return processed.astype(np.float32, copy=False)
