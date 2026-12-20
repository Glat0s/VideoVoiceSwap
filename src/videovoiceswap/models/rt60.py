"""Fast RT60 estimation: Schroeder backward integration from RIR & optimized BlindRT60."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.signal as scipy_signal
import torch

from videovoiceswap.audio.io import load_audio, resample_audio
from videovoiceswap.models.manager import ProgressCallback, get_best_device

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


def measure_drr_db_from_rir(rir: np.ndarray, sr: int, direct_ms: float = 4.0) -> float | None:
    """Compute Direct-to-Reverberant Ratio (DRR) in dB from an impulse response (<1 ms).

    Higher DRR (e.g. +10..+20 dB) indicates a close-miked / dry speaker position;
    lower DRR (e.g. -6..+2 dB) indicates a distant or off-axis reverberant position.
    """
    arr = np.asarray(rir, dtype=np.float64)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if arr.size < max(16, int(0.02 * sr)) or sr <= 0:
        return None

    peak_idx = int(np.argmax(np.abs(arr)))
    pre = max(0, peak_idx - int(round(0.002 * sr)))
    post = min(arr.size, peak_idx + max(1, int(round(direct_ms * 1e-3 * sr))))

    direct_energy = float(np.sum(arr[pre:post] ** 2))
    reverb_energy = float(np.sum(arr[post:] ** 2))
    if direct_energy <= 1e-12:
        return None
    if reverb_energy <= 1e-12:
        return 30.0

    drr_db = float(10.0 * np.log10(direct_energy / reverb_energy))
    if not np.isfinite(drr_db):
        return None
    return float(np.clip(drr_db, -15.0, 30.0))


def _bandpass_speech(audio: np.ndarray, fs: int) -> np.ndarray:
    """Zero-phase 300-3400 Hz speech-band filter to reject hum, rumble, and music bleed."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size < 48 or fs < 1200:
        return arr.astype(np.float32, copy=False)
    nyq = 0.5 * float(fs)
    lo = 300.0 / nyq
    hi = min(3400.0, 0.45 * float(fs)) / nyq
    if not (0.0 < lo < hi < 1.0):
        return arr.astype(np.float32, copy=False)
    sos = scipy_signal.butter(4, [lo, hi], btype="bandpass", output="sos")
    return scipy_signal.sosfiltfilt(sos, arr).astype(np.float32, copy=False)


def drr_to_wet_mix(
    drr_db: float | None,
    rt60_s: float | None = None,
    *,
    base_wet: float = 0.22,
) -> float:
    """Map acoustic DRR (dB) and optional RT60 (s) to natural studio aux-send reverb [0.06, 0.48].

    Calibrated for unity-RMS parallel aux-send convolution:
    - Close-miked / dry studio (DRR >= +14 dB, RT60 < 0.20s) -> subtle ~6-10% reverb.
    - Normal indoor room (DRR ≈ +6 dB, RT60 ≈ 0.35-0.45s) -> natural `base_wet` (~20-24%).
    - Live room / mid-far speaker (DRR ≈ 0..+2 dB) -> ~28-34% reverb.
    - Distant / reverberant hall (DRR <= -4 dB, RT60 >= 1.0s) -> rich ~40-48% reverb.
    """
    has_drr = drr_db is not None and np.isfinite(drr_db)
    has_rt60 = rt60_s is not None and np.isfinite(rt60_s)

    if has_drr:
        assert drr_db is not None
        wet = base_wet + (6.0 - float(drr_db)) * 0.016
        if has_rt60:
            assert rt60_s is not None
            wet += float(np.clip((float(rt60_s) - 0.40) * 0.08, -0.04, 0.08))
    elif has_rt60:
        assert rt60_s is not None
        wet = base_wet + float(np.clip((float(rt60_s) - 0.40) * 0.16, -0.10, 0.22))
    else:
        wet = base_wet

    # Automatic dry-room gate: don't force audible echo onto truly dry close-mic recordings
    if has_rt60 and rt60_s is not None and rt60_s < 0.18 and (not has_drr or (drr_db or 0.0) >= 10.0):
        wet = min(wet, 0.10)

    return float(np.clip(round(wet, 3), 0.06, 0.48))


@torch.inference_mode()
def fast_blind_rt60_frames(
    audio_8k: np.ndarray,
    *,
    fs: int = 8000,
    frame_s: float = 0.20,
    hop_s: float = 0.05,
    bisect_steps: int = 16,
    bandpass: bool = True,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized PyTorch (GPU/CPU) noise-robust Löllmann MLE blind RT60 per overlapping frame.

    Conditions the track with a 300-3400 Hz speech bandpass filter and subtracts the
    estimated stationary background noise floor in power domain so room tone and music
    beds do not artificially inflate RT60.

    Returns ``(frame_center_times_s, frame_rt60_s, frame_rms)``.
    """
    arr = np.asarray(audio_8k, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    frame_len = max(64, int(round(frame_s * fs)))
    hop_len = max(16, int(round(hop_s * fs)))
    if arr.size < frame_len or fs <= 0:
        empty = np.array([], dtype=np.float32)
        return empty, empty, empty

    if bandpass:
        arr = _bandpass_speech(arr, fs)

    dev = device or get_best_device()
    x = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)
    frames = x.unfold(0, frame_len, hop_len)  # (F, L)
    frame_power = torch.mean(frames * frames, dim=1)
    rms = torch.sqrt(frame_power)

    # Estimate stationary noise floor (5th percentile of frame power, gently capped so
    # real reverberant tails in live rooms are never mistaken for background noise)
    n_frames = frames.shape[0]
    noise_power = 0.0
    if n_frames >= 10:
        p05 = float(torch.quantile(frame_power, 0.05).item())
        p90 = float(torch.quantile(frame_power, 0.90).item())
        noise_power = min(p05, p90 * 0.10)

    c60 = float(6.0 * np.log(10.0))  # 13.815510558
    u_min = c60 / (float(fs) * 4.0)
    u_max = c60 / (float(fs) * 0.05)

    n_idx = torch.arange(frame_len, device=dev, dtype=torch.float32)
    target_mean_n = 0.5 * float(frame_len - 1)
    rt60_out = torch.full((n_frames,), float("nan"), device=dev, dtype=torch.float32)

    chunk_sz = 2048
    noise_sub = 0.50 * noise_power
    for s in range(0, n_frames, chunk_sz):
        e = min(n_frames, s + chunk_sz)
        x2 = torch.clamp(frames[s:e] * frames[s:e] - noise_sub, min=1e-12)
        log_x2 = torch.log(x2)
        bsz = e - s

        lo = torch.full((bsz, 1), u_min, device=dev, dtype=torch.float32)
        hi = torch.full((bsz, 1), u_max, device=dev, dtype=torch.float32)

        w_lo = torch.softmax(log_x2 + lo * n_idx, dim=1)
        valid_decay = (w_lo * n_idx).sum(dim=1) < target_mean_n

        for _ in range(bisect_steps):
            mid = 0.5 * (lo + hi)
            w = torch.softmax(log_x2 + mid * n_idx, dim=1)
            mean_n = (w * n_idx).sum(dim=1, keepdim=True)
            need_higher = mean_n < target_mean_n
            lo = torch.where(need_higher, mid, lo)
            hi = torch.where(need_higher, hi, mid)

        u_est = 0.5 * (lo + hi).squeeze(1)
        rt60_chunk = c60 / (float(fs) * u_est)
        valid = valid_decay & (rt60_chunk < 3.8)
        rt60_out[s:e] = torch.where(valid, rt60_chunk, torch.full_like(rt60_chunk, float("nan")))

    times = (np.arange(n_frames, dtype=np.float32) * hop_len + 0.5 * frame_len) / float(fs)
    return times, rt60_out.cpu().numpy(), rms.cpu().numpy()


def estimate_speech_drr_proxy(
    audio_8k: np.ndarray, *, fs: int = 8000, bandpass: bool = True
) -> float | None:
    """Estimate noise-robust Direct-to-Reverberant Ratio (dB) from 40ms speech offset drops.

    Operates on the 300-3400 Hz speech band after stationary noise-floor subtraction,
    measuring the steepest downward syllable-offset energy drops (p85) so continuous
    speech and room tone do not falsely bias normal rooms toward negative DRR.
    """
    arr = np.asarray(audio_8k, dtype=np.float64)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    n = arr.size
    hop = max(1, int(round(0.010 * fs)))  # 10 ms hop
    win = max(hop, int(round(0.015 * fs)))  # 15 ms RMS window
    step = 4  # 40 ms offset drop
    if n < win + (step + 4) * hop or fs <= 0:
        return None

    if bandpass:
        arr = _bandpass_speech(arr, fs).astype(np.float64)

    x2 = arr * arr
    cs = np.concatenate(([0.0], np.cumsum(x2)))
    starts = np.arange(0, n - win + 1, hop)
    env_p = (cs[starts + win] - cs[starts]) / float(win)
    peak_p = float(np.max(env_p))
    if peak_p <= 1e-10:
        return None

    # Subtract stationary background noise floor before computing log envelope
    bg_p = min(float(np.percentile(env_p, 8)), peak_p * 0.20)
    env_clean = np.maximum(env_p - 0.85 * bg_p, 1e-12)
    peak_clean = float(np.max(env_clean))
    if peak_clean <= 1e-10:
        return None

    env_db = 10.0 * np.log10(np.maximum(env_clean / peak_clean, 1e-6))
    if env_db.size <= step + 2:
        return None

    active_starts = (env_db[:-step] > -16.0) & (env_db[1 : -step + 1] < env_db[:-step])
    drops = env_db[:-step] - env_db[step:]
    falling = drops[active_starts & (drops > 0.5)]
    if falling.size < 3:
        return None

    drop_40ms = float(np.percentile(falling, 85))
    return float(np.clip((drop_40ms - 7.0) * 1.10, -10.0, 24.0))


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
    target_sr: int = 8000,
    max_duration_s: float = 10.0,
    min_duration_s: float = 1.0,
    progress_callback: ProgressCallback | None = None,
) -> float | None:
    """Fast vectorized PyTorch MLE blind RT60 estimation on an in-memory mono array.

    Uses the Löllmann MLE envelope-decay bisection at 8 kHz (~5 ms on GPU, ~35 ms on CPU —
    over 100x faster than legacy iterative CPU BlindRT60 with higher accuracy).
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    duration_s = arr.shape[0] / float(sr) if sr > 0 else 0.0
    if duration_s < min_duration_s:
        logger.info("Audio too short for RT60 estimation (%.2fs < %.2fs).", duration_s, min_duration_s)
        return None

    if float(np.max(np.abs(arr))) < 1e-5:
        return None

    if progress_callback:
        progress_callback(15, "RT60: Selecting active speech window...")
    window = select_active_speech_window(arr, sr, target_duration_s=max_duration_s)

    if sr != target_sr:
        if progress_callback:
            progress_callback(30, f"RT60: Resampling {sr}Hz -> {target_sr}Hz...")
        window = resample_audio(window, sr, target_sr)
        work_sr = target_sr
    else:
        work_sr = sr

    if progress_callback:
        progress_callback(55, "RT60: Estimating reverberation decay...")
    try:
        _, rt60_frames, rms_frames = fast_blind_rt60_frames(window, fs=work_sr)
        peak_rms = float(np.max(rms_frames)) if rms_frames.size else 0.0
        if peak_rms < 1e-5:
            return None
        floor = max(1e-4, peak_rms * float(10.0 ** (-35.0 / 20.0)))
        valid = rt60_frames[np.isfinite(rt60_frames) & (rms_frames >= floor * 0.5)]
        if valid.size >= 3:
            rt60_val = float(np.percentile(valid, 25))
        elif BLIND_RT60_AVAILABLE and BlindRT60 is not None:
            estimator = BlindRT60(fs=work_sr)
            rt60_val = float(estimator.estimate(window, work_sr))
        else:
            return None
    except Exception as exc:
        logger.warning("Blind RT60 estimation failed: %s", exc)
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
