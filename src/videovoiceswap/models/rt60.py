"""Fast RT60 estimation: Schroeder backward integration from RIR & optimized BlindRT60."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from videovoiceswap.audio.io import load_audio, resample_audio
from videovoiceswap.models.manager import ProgressCallback

logger = logging.getLogger(__name__)

try:
    from blind_rt60 import BlindRT60

    BLIND_RT60_AVAILABLE = True
except ImportError:
    BlindRT60 = None
    BLIND_RT60_AVAILABLE = False


def measure_rt60_from_rir(rir: np.ndarray, sr: int, decay_db: float = 30.0) -> float | None:
    """Compute RT60 directly from an impulse response via Schroeder backward integration (<1 ms).

    Uses linear regression on the Schroeder energy decay curve between -5 dB and -(5 + decay_db) dB.
    """
    arr = np.asarray(rir, dtype=np.float64)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if arr.size < max(16, int(0.02 * sr)) or sr <= 0:
        return None

    # Trim before direct-sound peak
    peak_idx = int(np.argmax(np.abs(arr)))
    tail = arr[peak_idx:]
    energy = tail**2
    total_energy = float(np.sum(energy))
    if total_energy <= 1e-12:
        return None

    # Schroeder backward cumulative energy integration
    edc = np.cumsum(energy[::-1])[::-1]
    edc_db = 10.0 * np.log10(np.maximum(edc / total_energy, 1e-12))

    # Fit linear slope over [-5 dB, -(5 + decay_db)] (falling back to T20 if tail is short)
    for span in (decay_db, 20.0, 15.0):
        low_db = -5.0 - span
        idx = np.where((edc_db <= -5.0) & (edc_db >= low_db))[0]
        if idx.size >= 5:
            t = idx / float(sr)
            slope, _ = np.polyfit(t, edc_db[idx], 1)
            if slope < -1e-3:
                rt60 = float(-60.0 / slope)
                if 0.01 < rt60 <= 10.0:
                    return rt60
    return None


def select_active_speech_window(
    audio: np.ndarray,
    sr: int,
    target_duration_s: float = 8.0,
) -> np.ndarray:
    """Select the highest-energy contiguous window of length `target_duration_s`.

    Avoids wasting BlindRT60 compute on silence or overly long 30-60s clips.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    target_samples = int(round(target_duration_s * sr))
    if arr.shape[0] <= target_samples or target_samples <= 0:
        return arr

    # Compute block RMS energy in 250 ms steps for O(N) best-window selection
    step = max(1, sr // 4)
    win_steps = max(1, target_samples // step)
    num_blocks = arr.shape[0] // step
    if num_blocks <= win_steps:
        return arr[:target_samples]

    blocks = arr[: num_blocks * step].reshape(num_blocks, step)
    block_energy = np.mean(blocks**2, axis=1)
    cumsum = np.concatenate(([0.0], np.cumsum(block_energy)))
    window_energies = cumsum[win_steps:] - cumsum[:-win_steps]
    best_block = int(np.argmax(window_energies))
    start = best_block * step
    end = min(arr.shape[0], start + target_samples)
    return arr[start:end]


def estimate_rt60_blind_array(
    audio: np.ndarray,
    sr: int,
    *,
    target_sr: int = 16000,
    max_duration_s: float = 10.0,
    min_duration_s: float = 1.0,
    progress_callback: ProgressCallback | None = None,
) -> float | None:
    """Optimized BlindRT60 estimation on an in-memory mono array.

    Key speedups over legacy implementation:
    1. Downsamples to 16 kHz (3x-9x faster than native 44.1/48 kHz with equivalent accuracy).
    2. Selects up to 10s of active high-energy speech instead of 30-60s of arbitrary audio.
    """
    if not BLIND_RT60_AVAILABLE or BlindRT60 is None:
        logger.warning("blind_rt60 is not installed.")
        return None

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    duration_s = arr.shape[0] / float(sr) if sr > 0 else 0.0
    if duration_s < min_duration_s:
        logger.info("Audio too short for BlindRT60 (%.2fs < %.2fs).", duration_s, min_duration_s)
        return None

    if progress_callback:
        progress_callback(15, "RT60: Selecting active speech window...")
    window = select_active_speech_window(arr, sr, target_duration_s=max_duration_s)

    if sr != target_sr:
        if progress_callback:
            progress_callback(30, f"RT60: Downsampling {sr}Hz -> {target_sr}Hz...")
        window = resample_audio(window, sr, target_sr)
        work_sr = target_sr
    else:
        work_sr = sr

    if progress_callback:
        progress_callback(50, "RT60: Running BlindRT60 estimation...")
    try:
        estimator = BlindRT60(fs=work_sr)
        rt60_val = float(estimator.estimate(window, work_sr))
    except Exception as exc:
        logger.warning("BlindRT60 failed: %s", exc)
        return None

    if progress_callback:
        progress_callback(100, f"RT60: {rt60_val:.3f}s")

    if not np.isfinite(rt60_val) or rt60_val <= 0.01 or rt60_val > 10.0:
        logger.warning("Estimated RT60 (%.3fs) outside valid bounds (0.01..10.0).", rt60_val)
        return None
    return rt60_val


def estimate_rt60_blind_file(
    audio_path: str,
    *,
    target_sr: int = 16000,
    max_duration_s: float = 10.0,
    progress_callback: ProgressCallback | None = None,
) -> float | None:
    """Load an audio file and run optimized BlindRT60 estimation."""
    if progress_callback:
        progress_callback(5, "RT60: Loading audio...")
    audio, sr = load_audio(audio_path, mono=True)
    return estimate_rt60_blind_array(
        audio,
        sr,
        target_sr=target_sr,
        max_duration_s=max_duration_s,
        progress_callback=progress_callback,
    )


def estimate_rt60_batch(
    segments: list[np.ndarray],
    sr: int,
    *,
    max_workers: int = 4,
) -> list[float | None]:
    """Estimate RT60 for multiple segments concurrently across CPU threads."""
    if not segments:
        return []
    workers = max(1, min(max_workers, len(segments)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(estimate_rt60_blind_array, seg, sr) for seg in segments]
        return [f.result() for f in futures]
