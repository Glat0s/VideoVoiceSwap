"""Fast RT60, subband DRR, and stereo CDR estimation.

Implements:
- Schroeder backward energy integration from an RIR (<1 ms).
- Closed-form Minimum-Variance Unbiased (MVU) subband blind RT60 estimator based on
  Löllmann, Brendel & Kellermann, "Efficient ML-Estimator for Blind Reverberation Time
  Estimation", EUSIPCO 2018, with 1/3-octave subband decomposition (Low / Mid / High
  frequency-dependent RT60) and lightweight STFT MMSE noise-PSD pre-conditioning.
- Subband speech-decay Direct-to-Reverberant Ratio (DRR) estimation (Prego et al.).
- Stereo Coherent-to-Diffuse Power Ratio (CDR) & spatial cues (Schwarz & Kellermann;
  Zheng, Schwarz, Kellermann & Li, EUSIPCO).
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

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

# ISO 1/3-octave speech-band centers (Hz) matching Löllmann et al. (EUSIPCO 2018) Sec. IV
_THIRD_OCTAVE_CENTERS_HZ: tuple[float, ...] = (
    400.0,
    500.0,
    630.0,
    800.0,
    1000.0,
    1250.0,
    1600.0,
    2000.0,
    2500.0,
    3150.0,
    4000.0,
)
_LN10_3 = float(3.0 / np.log10(np.e))  # 6.907755278982137


@dataclass(frozen=True, slots=True)
class SubbandRT60Result:
    """Fullband + 3-band frequency-dependent blind RT60 estimate (seconds)."""

    fullband_rt60: float | None
    low_rt60: float | None = None  # 400–800 Hz
    mid_rt60: float | None = None  # 1000–2000 Hz
    high_rt60: float | None = None  # 2500–4000 Hz

    def as_triplet(self) -> tuple[float | None, float | None, float | None]:
        """Return ``(low, mid, high)`` RT60 tuple for 3-band RIR calibration."""
        return (self.low_rt60, self.mid_rt60, self.high_rt60)


@dataclass(frozen=True, slots=True)
class StereoAcousticCue:
    """Spatial cues measured from 2-channel stereo source audio before mono downmix."""

    is_true_stereo: bool
    cdr_db: float | None = None  # Coherent-to-Diffuse Power Ratio (dB)
    stereo_width: float = 0.0  # [0.0..1.0] diffuse tail decorrelation width
    pan_balance: float = 0.0  # [-0.65..+0.65] direct-speech L/R ILD pan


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


def _mmse_denoise_stft(audio: np.ndarray, fs: int, *, gain_floor: float = 0.12) -> np.ndarray:
    """Lightweight STFT MMSE noise-PSD suppression front-end (Löllmann et al., EUSIPCO 2018 Sec. IV).

    Estimates stationary / slowly varying background noise PSD per frequency bin with a
    conservative cap (<= 12% of p90) so genuine diffuse room tails are preserved while
    steady room hum, hiss, and tonal music beds are attenuated before decay fitting.
    """
    arr = np.asarray(audio, dtype=np.float32)
    nperseg = 512 if fs >= 12000 else 256
    if arr.size < nperseg * 3 or fs <= 0:
        return arr

    noverlap = nperseg // 2
    _, _, zxx = scipy_signal.stft(arr, fs=fs, nperseg=nperseg, noverlap=noverlap)
    mag2 = zxx.real * zxx.real + zxx.imag * zxx.imag
    if mag2.shape[1] < 6:
        return arr

    # Per-bin noise PSD via lower percentile capped relative to peak speech energy
    p08 = np.percentile(mag2, 8, axis=1, keepdims=True)
    p90 = np.percentile(mag2, 90, axis=1, keepdims=True)
    noise_psd = np.minimum(p08, 0.12 * p90)

    # Ephraim-Malah / Wiener MMSE gain with smooth floor so late room tails remain intact
    gamma = mag2 / np.maximum(noise_psd, 1e-12)
    xi = np.maximum(gamma - 1.0, 0.0)
    gain = np.clip(xi / (1.0 + xi), gain_floor, 1.0).astype(np.float32, copy=False)

    _, denoised = scipy_signal.istft(zxx * gain, fs=fs, nperseg=nperseg, noverlap=noverlap)
    if denoised.size >= arr.size:
        return denoised[: arr.size].astype(np.float32, copy=False)
    out = np.zeros(arr.size, dtype=np.float32)
    out[: denoised.size] = denoised.astype(np.float32, copy=False)
    return out


def _decompose_third_octave(
    audio: np.ndarray,
    fs: int,
    *,
    centers_hz: tuple[float, ...] = _THIRD_OCTAVE_CENTERS_HZ,
) -> tuple[list[float], np.ndarray]:
    """Filter mono audio into ISO 1/3-octave speech subbands (zero-phase Butterworth)."""
    arr = np.asarray(audio, dtype=np.float64)
    nyq = 0.5 * float(fs)
    valid_centers: list[float] = []
    bands: list[np.ndarray] = []

    if arr.size < 48 or fs < 1600:
        return [], np.zeros((0, arr.size), dtype=np.float32)

    half_sixth = 2.0 ** (1.0 / 6.0)
    for fc in centers_hz:
        f_lo = fc / half_sixth
        f_hi = fc * half_sixth
        if f_lo <= 20.0 or f_hi >= 0.92 * nyq:
            continue
        sos = scipy_signal.butter(3, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
        y_sub = scipy_signal.sosfiltfilt(sos, arr)
        valid_centers.append(fc)
        bands.append(y_sub.astype(np.float32, copy=False))

    if not bands:
        return [], np.zeros((0, arr.size), dtype=np.float32)
    return valid_centers, np.stack(bands, axis=0)


def _histogram_mode_estimate(values: np.ndarray) -> float | None:
    """Return refined histogram-mode RT60 (Löllmann et al., EUSIPCO 2018 Sec. IV)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr >= 0.04) & (arr <= 3.5)]
    if arr.size < 3:
        return float(np.median(arr)) if arr.size > 0 else None

    bins = np.arange(0.04, 3.04, 0.05)
    hist, edges = np.histogram(arr, bins=bins)
    if int(np.max(hist)) == 0:
        return float(np.median(arr))
    peak_bin = int(np.argmax(hist))
    mode_center = 0.5 * (float(edges[peak_bin]) + float(edges[peak_bin + 1]))
    near = arr[np.abs(arr - mode_center) <= 0.14]
    return float(np.median(near)) if near.size >= 2 else mode_center


def is_dry_room(
    drr_db: float | None,
    rt60_s: float | None,
) -> bool:
    """Return True when both RT60 and DRR confirm genuinely dry / close-mic studio speech."""
    return (
        rt60_s is not None
        and np.isfinite(rt60_s)
        and float(rt60_s) < 0.22
        and drr_db is not None
        and np.isfinite(drr_db)
        and float(drr_db) >= 14.0
    )


def drr_to_wet_mix(
    drr_db: float | None,
    rt60_s: float | None = None,
    *,
    base_wet: float = 0.22,
) -> float:
    """Map acoustic DRR (dB) and optional RT60 (s) to natural studio aux-send reverb.

    Calibrated for unity-RMS parallel aux-send convolution:
    - Anechoic / truly dry close-mic studio (DRR >= +14 dB, RT60 < 0.22s) -> 0% (Dry bypass).
    - Close-miked / mildly live studio (DRR >= +14 dB, RT60 >= 0.22s) -> subtle ~6-10% reverb.
    - Normal indoor room (DRR ≈ +6 dB, RT60 ≈ 0.35-0.45s) -> natural `base_wet` (~20-24%).
    - Live room / mid-far speaker (DRR ≈ 0..+2 dB) -> ~28-34% reverb.
    - Distant / reverberant hall (DRR <= -4 dB, RT60 >= 1.0s) -> rich ~40-48% reverb.
    """
    if is_dry_room(drr_db, rt60_s):
        return 0.0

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

    # Automatic dry-room gate: don't force audible echo onto dry close-mic recordings
    if has_rt60 and rt60_s is not None and rt60_s < 0.18 and (not has_drr or (drr_db or 0.0) >= 10.0):
        wet = min(wet, 0.10)

    return float(np.clip(round(wet, 3), 0.06, 0.48))


def fuse_drr_and_stereo_cdr(
    subband_drr_db: float | None,
    stereo_cue: StereoAcousticCue | None,
) -> float | None:
    """Safely fuse monaural subband speech-decay DRR with stereo CDR when true stereo is present."""
    has_drr = subband_drr_db is not None and np.isfinite(subband_drr_db)
    has_cdr = (
        stereo_cue is not None
        and stereo_cue.is_true_stereo
        and stereo_cue.cdr_db is not None
        and np.isfinite(stereo_cue.cdr_db)
    )
    if has_drr and has_cdr:
        assert subband_drr_db is not None and stereo_cue is not None and stereo_cue.cdr_db is not None
        return float(np.clip(0.65 * subband_drr_db + 0.35 * stereo_cue.cdr_db, -10.0, 24.0))
    if has_drr:
        return float(subband_drr_db)  # type: ignore[arg-type]
    if has_cdr:
        assert stereo_cue is not None and stereo_cue.cdr_db is not None
        return float(np.clip(stereo_cue.cdr_db, -10.0, 24.0))
    return None


@torch.inference_mode()
def _extract_subband_block_stats(
    subbands_np: np.ndarray,
    *,
    eff_l_max: int,
    p_len: int,
    hop_len: int,
    device: torch.device,
    chunk_frames: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute bounded-VRAM subframe statistics for one subband block ``(B, N_blk)``.

    Precomputes ``y^2`` and ``log(|y| + 1e-6)`` once in 1D before unfolding in small
    ``chunk_frames`` slices so peak GPU VRAM stays under ~150 MB even for multi-hour audio.

    Returns CPU tensors ``(sf_e, cond_geom, s0_cum, s1_cum)`` with shapes
    ``(B, F_blk, L_f)`` (and ``(B, F_blk, L_f - 1)`` bool for ``cond_geom``).
    """
    m_len = eff_l_max * p_len
    y_sub = torch.from_numpy(np.ascontiguousarray(subbands_np, dtype=np.float32)).to(device)
    num_bands = y_sub.shape[0]

    frames = y_sub.unfold(1, m_len, hop_len)
    num_frames = frames.shape[1]
    if num_frames == 0:
        empty_f = torch.empty((num_bands, 0, eff_l_max), dtype=torch.float32)
        empty_c = torch.empty((num_bands, 0, max(0, eff_l_max - 1)), dtype=torch.bool)
        return empty_f, empty_c, empty_f, empty_f

    # Compute elementwise transforms once in 1D (9.5x fewer ops & memory than 4D unfold!)
    y_sq = y_sub * y_sub
    y_log = torch.log(torch.abs(y_sub) + 1e-6)
    sq_frames = y_sq.unfold(1, m_len, hop_len)
    log_frames = y_log.unfold(1, m_len, hop_len)

    p_idx = torch.arange(p_len, device=device, dtype=torch.float32).reshape(1, 1, 1, p_len)
    l_offset = (
        torch.arange(eff_l_max, device=device, dtype=torch.float32) * float(p_len)
    ).reshape(1, 1, eff_l_max)

    sf_e_parts: list[torch.Tensor] = []
    cond_parts: list[torch.Tensor] = []
    s0_parts: list[torch.Tensor] = []
    s1_parts: list[torch.Tensor] = []

    step = max(1, int(chunk_frames))
    for f0 in range(0, num_frames, step):
        f1 = min(num_frames, f0 + step)
        nf = f1 - f0

        subf = frames[:, f0:f1, :].reshape(num_bands, nf, eff_l_max, p_len)
        sq_subf = sq_frames[:, f0:f1, :].reshape(num_bands, nf, eff_l_max, p_len)
        log_subf = log_frames[:, f0:f1, :].reshape(num_bands, nf, eff_l_max, p_len)

        sf_e = torch.sum(sq_subf, dim=3)  # (B, nf, L_f)
        sf_max = torch.max(subf, dim=3).values
        sf_min = torch.min(subf, dim=3).values

        cond_geom = (
            (sf_e[:, :, :-1] > sf_e[:, :, 1:])
            & (1.02 * sf_max[:, :, :-1] > sf_max[:, :, 1:])
            & (1.02 * sf_min[:, :, :-1] < sf_min[:, :, 1:])
        )

        # Exact algebraic split of k = l * P + p -> sum(log * k) = l*P*sum(log) + sum(log*p)
        s0_sf = torch.sum(log_subf, dim=3)
        sp_sf = torch.sum(log_subf * p_idx, dim=3)
        s1_sf = l_offset * s0_sf + sp_sf

        s0_cum = torch.cumsum(s0_sf, dim=2)
        s1_cum = torch.cumsum(s1_sf, dim=2)

        sf_e_parts.append(sf_e.cpu())
        cond_parts.append(cond_geom.cpu())
        s0_parts.append(s0_cum.cpu())
        s1_parts.append(s1_cum.cpu())

    del y_sub, y_sq, y_log, frames, sq_frames, log_frames
    if len(sf_e_parts) == 1:
        return sf_e_parts[0], cond_parts[0], s0_parts[0], s1_parts[0]
    return (
        torch.cat(sf_e_parts, dim=1),
        torch.cat(cond_parts, dim=1),
        torch.cat(s0_parts, dim=1),
        torch.cat(s1_parts, dim=1),
    )


@torch.inference_mode()
def fast_blind_rt60_subband_frames(
    audio: np.ndarray,
    *,
    fs: int = 16000,
    hop_s: float = 0.05,
    subframe_ms: float = 34.2,
    l_min: int = 3,
    l_max: int = 14,
    denoise: bool = True,
    device: torch.device | None = None,
    chunk_frames: int = 256,
    time_block_s: float = 60.0,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], np.ndarray, np.ndarray]:
    """Vectorized PyTorch (GPU/CPU) Löllmann, Brendel & Kellermann (EUSIPCO 2018) estimator.

    Uses bounded-memory time-block + GPU frame-chunk processing (< 180 MB VRAM and < 250 MB RAM
    even on multi-hour movies):
    1. Lightweight STFT MMSE noise-PSD conditioning (Sec. IV).
    2. ISO 1/3-octave speech subband decomposition (`400–4000 Hz`).
    3. Eq. (22a–c) 3-criterion monotonic sound-decay detection (`l_min=3 .. l_max=14` sub-frames,
       up to ~480 ms offline observation window to eliminate short-window long-hall bias).
    4. Exact one-shot closed-form MVU ML slope Eq. (14)–(15) via O(1) cumsum-of-subframes.

    Returns ``(times_s, fullband_rt60, frame_rms, centers_hz, subband_rt60_BF, subband_energy_BF)``.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    p_len = max(32, int(round(subframe_ms * 1e-3 * fs)))
    hop_len = max(16, int(round(hop_s * fs)))
    if arr.size < l_min * p_len or fs < 1600:
        empty = np.array([], dtype=np.float32)
        empty2 = np.zeros((0, 0), dtype=np.float32)
        return empty, empty, empty, [], empty2, empty2

    eff_l_max = min(int(l_max), arr.size // p_len)
    if eff_l_max < l_min:
        empty = np.array([], dtype=np.float32)
        empty2 = np.zeros((0, 0), dtype=np.float32)
        return empty, empty, empty, [], empty2, empty2

    m_len = eff_l_max * p_len
    total_frames = (arr.size - m_len) // hop_len + 1
    if total_frames <= 0:
        empty = np.array([], dtype=np.float32)
        empty2 = np.zeros((0, 0), dtype=np.float32)
        return empty, empty, empty, [], empty2, empty2

    dev = device or get_best_device()
    centers_hz: list[float] = []
    sf_e_blocks: list[torch.Tensor] = []
    cond_blocks: list[torch.Tensor] = []
    s0_blocks: list[torch.Tensor] = []
    s1_blocks: list[torch.Tensor] = []

    single_block_limit = max(m_len, int(round(max(time_block_s * 2.0, 120.0) * fs)))
    try:
        if arr.size <= single_block_limit:
            work = _mmse_denoise_stft(arr, fs) if denoise else arr
            centers_hz, subbands_np = _decompose_third_octave(work, fs)
            if not centers_hz:
                empty = np.array([], dtype=np.float32)
                empty2 = np.zeros((0, 0), dtype=np.float32)
                return empty, empty, empty, [], empty2, empty2
            sf_e_b, cond_b, s0_b, s1_b = _extract_subband_block_stats(
                subbands_np,
                eff_l_max=eff_l_max,
                p_len=p_len,
                hop_len=hop_len,
                device=dev,
                chunk_frames=chunk_frames,
            )
            sf_e_blocks.append(sf_e_b)
            cond_blocks.append(cond_b)
            s0_blocks.append(s0_b)
            s1_blocks.append(s1_b)
        else:
            # Process multi-minute / multi-hour tracks in bounded time blocks with 1s filter
            # warm-up padding so CPU RAM and GPU VRAM stay strictly constant regardless of length.
            block_frames = max(64, int(round(max(10.0, time_block_s) * fs / float(hop_len))))
            pad_samples = int(round(1.0 * fs))
            block_starts = list(range(0, total_frames, block_frames))
            n_blocks = max(1, len(block_starts))
            for b_idx, f0 in enumerate(block_starts):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("RT60 acoustic scan cancelled by user.")
                if progress_callback is not None:
                    progress_callback(
                        int((b_idx / n_blocks) * 100),
                        f"Scanning room acoustics ({b_idx + 1}/{n_blocks})...",
                    )
                f1 = min(total_frames, f0 + block_frames)
                req_start = f0 * hop_len
                req_end = (f1 - 1) * hop_len + m_len
                pad_lo = max(0, req_start - pad_samples)
                pad_hi = min(arr.size, req_end + pad_samples)

                seg = arr[pad_lo:pad_hi]
                work = _mmse_denoise_stft(seg, fs) if denoise else seg
                blk_centers, blk_subbands = _decompose_third_octave(work, fs)
                if not blk_centers:
                    empty = np.array([], dtype=np.float32)
                    empty2 = np.zeros((0, 0), dtype=np.float32)
                    return empty, empty, empty, [], empty2, empty2
                if not centers_hz:
                    centers_hz = blk_centers

                trim_lo = req_start - pad_lo
                trim_hi = req_end - pad_lo
                blk_trimmed = blk_subbands[:, trim_lo:trim_hi]
                sf_e_b, cond_b, s0_b, s1_b = _extract_subband_block_stats(
                    blk_trimmed,
                    eff_l_max=eff_l_max,
                    p_len=p_len,
                    hop_len=hop_len,
                    device=dev,
                    chunk_frames=chunk_frames,
                )
                sf_e_blocks.append(sf_e_b)
                cond_blocks.append(cond_b)
                s0_blocks.append(s0_b)
                s1_blocks.append(s1_b)
    finally:
        if dev.type == "cuda" and total_frames > chunk_frames:
            torch.cuda.empty_cache()

    if not sf_e_blocks or not centers_hz:
        empty = np.array([], dtype=np.float32)
        empty2 = np.zeros((0, 0), dtype=np.float32)
        return empty, empty, empty, [], empty2, empty2

    sf_e_all = sf_e_blocks[0] if len(sf_e_blocks) == 1 else torch.cat(sf_e_blocks, dim=1)
    cond_geom_all = cond_blocks[0] if len(cond_blocks) == 1 else torch.cat(cond_blocks, dim=1)
    s0_cum_all = s0_blocks[0] if len(s0_blocks) == 1 else torch.cat(s0_blocks, dim=1)
    s1_cum_all = s1_blocks[0] if len(s1_blocks) == 1 else torch.cat(s1_blocks, dim=1)

    num_bands = sf_e_all.shape[0]
    num_frames = sf_e_all.shape[1]
    if num_frames == 0:
        empty = np.array([], dtype=np.float32)
        empty2 = np.zeros((num_bands, 0), dtype=np.float32)
        return empty, empty, empty, centers_hz, empty2, empty2

    # Frame-level broadband RMS from first 4 subframes (~137 ms) for voice-activity gating
    frame_rms_t = torch.sqrt(
        torch.mean(sf_e_all[:, :, : min(4, eff_l_max)], dim=(0, 2)) / float(p_len)
    )
    subband_energy_bf = torch.sum(sf_e_all[:, :, : min(4, eff_l_max)], dim=2)  # (B, F)

    # Band noise-floor energy gate so pure silence doesn't generate spurious decays
    if num_frames >= 6:
        # Subsample quantile evenly if very long (> 100k frames) to avoid torch.quantile size limits
        sf_e0 = sf_e_all[:, :, 0]
        if num_frames > 100_000:
            stride = max(1, num_frames // 50_000)
            sf_e0 = sf_e0[:, ::stride]
        e_floor = torch.quantile(sf_e0, 0.20, dim=1, keepdim=True).unsqueeze(2) + 1e-10
    else:
        e_floor = torch.full((num_bands, 1, 1), 1e-10, dtype=torch.float32)

    cond = cond_geom_all & (sf_e_all[:, :, :-1] > e_floor)  # (B, F, L_f - 1)
    all_true = torch.all(cond, dim=2)
    first_false = (~cond).to(torch.int32).argmax(dim=2)
    n_trans = torch.where(all_true, torch.full_like(first_false, eff_l_max - 1), first_false)
    l_tilde = n_trans + 1  # number of monotonically decaying subframes in [1 .. L_f]

    gather_idx = (l_tilde - 1).clamp(min=0, max=eff_l_max - 1).unsqueeze(2).to(torch.int64)
    s0 = torch.gather(s0_cum_all, 2, gather_idx).squeeze(2)  # (B, F)
    s1 = torch.gather(s1_cum_all, 2, gather_idx).squeeze(2)  # (B, F)

    # Verify meaningful >= 2.5 dB energy drop from start subframe to end subframe of decay
    e_start = sf_e_all[:, :, 0]
    e_end = torch.gather(sf_e_all, 2, gather_idx).squeeze(2)
    has_real_drop = e_start > (1.8 * torch.clamp(e_end, min=1e-12))

    n_val = (l_tilde * p_len).to(torch.float32)  # (B, F)
    # Eq. (14): beta_hat = -6 / (N(N+1)) * S0 + 12 / (N(N-1)(N+1)) * S1
    beta_hat = (-6.0 / (n_val * (n_val + 1.0))) * s0 + (
        12.0 / (n_val * (n_val - 1.0) * (n_val + 1.0))
    ) * s1

    # Eq. (15): T60 = -3 * Ts / (beta_hat * log10(e)) = -6.907755 / (fs * beta_hat)
    valid_mask = (l_tilde >= l_min) & has_real_drop & (beta_hat < -1e-6)
    safe_beta = torch.where(valid_mask, beta_hat, torch.full_like(beta_hat, -1.0))
    rt60_raw = -_LN10_3 / (float(fs) * safe_beta)
    valid_mask = valid_mask & (rt60_raw >= 0.04) & (rt60_raw <= 3.5)

    nan_fill = torch.full_like(rt60_raw, float("nan"))
    subband_rt60_t = torch.where(valid_mask, rt60_raw, nan_fill)  # (B, F)

    # Eq. (25)-(26): Energy-weighted average across valid subbands per frame
    w_valid = torch.where(valid_mask, subband_energy_bf, torch.zeros_like(subband_energy_bf))
    w_sum = torch.sum(w_valid, dim=0)  # (F,)
    rt_weighted = torch.sum(torch.where(valid_mask, subband_rt60_t * w_valid, 0.0), dim=0)
    fullband_t = torch.where(
        w_sum > 1e-12,
        rt_weighted / torch.clamp(w_sum, min=1e-12),
        torch.full_like(w_sum, float("nan")),
    )

    # Center time near the onset of the decay window (start + 0.5 * min_decay)
    times = (np.arange(num_frames, dtype=np.float32) * hop_len + 0.5 * (l_min * p_len)) / float(fs)
    return (
        times,
        fullband_t.numpy(),
        frame_rms_t.numpy(),
        centers_hz,
        subband_rt60_t.numpy(),
        subband_energy_bf.numpy(),
    )


@torch.inference_mode()
def fast_blind_rt60_frames(
    audio_8k: np.ndarray,
    *,
    fs: int = 8000,
    frame_s: float = 0.20,
    hop_s: float = 0.05,
    bisect_steps: int = 16,  # kept for backwards signature compatibility (unused by closed-form MVU)
    bandpass: bool = True,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized PyTorch (GPU/CPU) EUSIPCO 2018 closed-form subband MVU blind RT60 per frame.

    Replaces legacy iterative 2010 bisection with Löllmann, Brendel & Kellermann (EUSIPCO 2018)
    exact closed-form Eq. (14)–(15) over ISO 1/3-octave speech subbands.

    Returns ``(frame_center_times_s, frame_rt60_s, frame_rms)``.
    """
    del frame_s, bisect_steps  # closed-form variable-length decay detection supersedes fixed frames
    times, full_rt, rms, _, _, _ = fast_blind_rt60_subband_frames(
        audio_8k,
        fs=fs,
        hop_s=hop_s,
        denoise=bandpass,
        device=device,
    )
    return times, full_rt, rms


def estimate_rt60_subband_array(
    audio: np.ndarray,
    sr: int,
    *,
    target_sr: int = 16000,
    max_duration_s: float = 12.0,
    min_duration_s: float = 1.0,
    progress_callback: ProgressCallback | None = None,
) -> SubbandRT60Result:
    """Estimate fullband + 3-band (Low / Mid / High) blind RT60 using EUSIPCO 2018 MVU."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    duration_s = arr.shape[0] / float(sr) if sr > 0 else 0.0
    if duration_s < min_duration_s or float(np.max(np.abs(arr))) < 1e-5:
        return SubbandRT60Result(fullband_rt60=None)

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
        progress_callback(55, "RT60: Estimating subband MVU reverberation decay...")

    try:
        _, _, _, centers_hz, sb_rt60, sb_energy = fast_blind_rt60_subband_frames(
            window, fs=work_sr, hop_s=0.025, denoise=True
        )
        if not centers_hz or sb_rt60.shape[1] == 0:
            return SubbandRT60Result(fullband_rt60=None)

        band_ests: dict[float, float] = {}
        band_weights: dict[float, float] = {}
        for idx, fc in enumerate(centers_hz):
            vals = sb_rt60[idx]
            vals_valid = vals[np.isfinite(vals)]
            if vals_valid.size >= 3:
                est = _histogram_mode_estimate(vals_valid)
                if est is not None:
                    band_ests[fc] = est
                    band_weights[fc] = float(np.sum(sb_energy[idx]))

        if not band_ests:
            if BLIND_RT60_AVAILABLE and BlindRT60 is not None:
                fallback = float(BlindRT60(fs=work_sr).estimate(window, work_sr))
                if np.isfinite(fallback) and 0.01 < fallback <= 10.0:
                    return SubbandRT60Result(fullband_rt60=fallback)
            return SubbandRT60Result(fullband_rt60=None)

        # Eq. (25)-(26): Energy-weighted average across all valid subbands
        w_vals = np.array([band_weights[fc] for fc in band_ests], dtype=np.float64)
        r_vals = np.array([band_ests[fc] for fc in band_ests], dtype=np.float64)
        w_total = float(np.sum(w_vals))
        fullband = (
            float(np.sum(w_vals * r_vals) / w_total) if w_total > 1e-12 else float(np.median(r_vals))
        )

        def _group(lo_hz: float, hi_hz: float) -> float | None:
            g = [val for fc, val in band_ests.items() if lo_hz <= fc <= hi_hz]
            return float(np.median(g)) if g else None

        low_rt = _group(350.0, 850.0)
        mid_rt = _group(950.0, 2100.0)
        high_rt = _group(2400.0, 4200.0)

        if progress_callback:
            progress_callback(100, f"RT60: {fullband:.3f}s")

        if not np.isfinite(fullband) or fullband <= 0.01 or fullband > 10.0:
            return SubbandRT60Result(fullband_rt60=None)
        return SubbandRT60Result(
            fullband_rt60=fullband,
            low_rt60=low_rt,
            mid_rt60=mid_rt,
            high_rt60=high_rt,
        )
    except Exception as exc:
        logger.warning("Subband blind RT60 estimation failed: %s", exc)
        return SubbandRT60Result(fullband_rt60=None)


def _single_band_offset_drop_drr(arr: np.ndarray, fs: int) -> float | None:
    """Compute 40 ms syllable-offset drop DRR proxy (dB) on a single conditioned band."""
    n = arr.size
    hop = max(1, int(round(0.010 * fs)))  # 10 ms hop
    win = max(hop, int(round(0.015 * fs)))  # 15 ms RMS window
    step = 4  # 40 ms offset drop
    if n < win + (step + 4) * hop or fs <= 0:
        return None

    x2 = arr * arr
    cs = np.concatenate(([0.0], np.cumsum(x2)))
    starts = np.arange(0, n - win + 1, hop)
    env_p = (cs[starts + win] - cs[starts]) / float(win)
    peak_p = float(np.max(env_p))
    if peak_p <= 1e-10:
        return None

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


def estimate_speech_drr_proxy(
    audio_8k: np.ndarray, *, fs: int = 8000, bandpass: bool = True
) -> float | None:
    """Estimate noise-robust Direct-to-Reverberant Ratio (dB) via 1/3-octave subband decay drops.

    Computes 40 ms syllable-offset drops independently inside ISO 1/3-octave speech subbands
    (Prego et al. / EUSIPCO subband DRR) and takes the energy-weighted median across active
    bands so narrowband hum or background music instruments cannot bias the room distance
    estimate. Falls back cleanly to single-band 300–3400 Hz analysis for tonal test inputs.
    """
    arr = np.asarray(audio_8k, dtype=np.float64)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if arr.size < max(64, int(round(0.12 * fs))) or fs <= 0:
        return None

    if bandpass and fs >= 3200:
        centers, subbands = _decompose_third_octave(arr, fs)
        if centers:
            band_drrs: list[float] = []
            band_weights: list[float] = []
            for idx in range(len(centers)):
                sb = subbands[idx].astype(np.float64, copy=False)
                e_band = float(np.sum(sb * sb))
                if e_band <= 1e-10:
                    continue
                d_val = _single_band_offset_drop_drr(sb, fs)
                if d_val is not None:
                    band_drrs.append(d_val)
                    band_weights.append(e_band)

            if len(band_drrs) >= 2:
                order = np.argsort(band_drrs)
                d_sorted = np.asarray(band_drrs, dtype=np.float64)[order]
                w_sorted = np.asarray(band_weights, dtype=np.float64)[order]
                cdf = np.cumsum(w_sorted) / max(float(np.sum(w_sorted)), 1e-12)
                med_idx = int(np.searchsorted(cdf, 0.5))
                return float(d_sorted[min(med_idx, d_sorted.size - 1)])
            if len(band_drrs) == 1:
                return float(band_drrs[0])

    conditioned = _bandpass_speech(arr, fs).astype(np.float64) if bandpass else arr
    return _single_band_offset_drop_drr(conditioned, fs)


def estimate_stereo_cdr_and_spatial(
    stereo_audio: np.ndarray,
    sr: int,
    *,
    mic_spacing_m: float = 0.15,
) -> StereoAcousticCue:
    """Estimate Coherent-to-Diffuse Ratio (CDR), diffuse stereo width, and speaker pan from stereo.

    Based on Schwarz & Kellermann (IEEE/ACM TASLP) and Zheng, Schwarz, Kellermann & Li (EUSIPCO).
    Detects dual-mono tracks (where L ≈ R) automatically and returns ``is_true_stereo=False`` so
    identical channels never produce an artificial infinite CDR.
    """
    arr = np.asarray(stereo_audio, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] < max(512, int(0.15 * sr)) or sr <= 0:
        return StereoAcousticCue(is_true_stereo=False)

    left = arr[:, 0]
    right = arr[:, 1]
    e_l = float(np.sum(left * left))
    e_r = float(np.sum(right * right))
    if e_l <= 1e-10 or e_r <= 1e-10:
        return StereoAcousticCue(is_true_stereo=False)

    # Dual-mono check: normalize each channel to unit L2 norm and check true L/R difference
    # (||u_L - u_R||_2 = sqrt(2 * (1 - rho)) -> 0.0 for identical dual-mono, >= 0.04 for stereo)
    norm_l = left / np.sqrt(e_l)
    norm_r = right / np.sqrt(e_r)
    diff_ratio = float(np.linalg.norm(norm_l - norm_r))
    if diff_ratio < 0.03:
        return StereoAcousticCue(is_true_stereo=False)

    # STFT cross-spectral coherence analysis (speech band 300–3400 Hz)
    nperseg = 512 if sr <= 24000 else 1024
    if arr.shape[0] < nperseg * 3:
        nperseg = max(128, 2 ** int(np.floor(np.log2(arr.shape[0] // 2))))
    noverlap = nperseg // 2

    freqs, _, z_l = scipy_signal.stft(left, fs=sr, nperseg=nperseg, noverlap=noverlap)
    _, _, z_r = scipy_signal.stft(right, fs=sr, nperseg=nperseg, noverlap=noverlap)

    band_mask = (freqs >= 300.0) & (freqs <= min(3400.0, 0.45 * float(sr)))
    if not np.any(band_mask) or z_l.shape[1] < 4:
        return StereoAcousticCue(is_true_stereo=True, cdr_db=None, stereo_width=0.65, pan_balance=0.0)

    zl_b = z_l[band_mask]
    zr_b = z_r[band_mask]
    f_b = freqs[band_mask]

    p_ll = (zl_b.real * zl_b.real + zl_b.imag * zl_b.imag)
    p_rr = (zr_b.real * zr_b.real + zr_b.imag * zr_b.imag)
    p_lr = zl_b * np.conj(zr_b)

    # Smooth across ~5 neighboring STFT frames (~60-100 ms) to estimate local coherence
    k_smooth = min(5, p_ll.shape[1])
    kern = np.ones((1, k_smooth), dtype=np.float64) / float(k_smooth)
    s_ll = scipy_signal.convolve2d(p_ll, kern, mode="same")
    s_rr = scipy_signal.convolve2d(p_rr, kern, mode="same")
    s_lr_re = scipy_signal.convolve2d(p_lr.real, kern, mode="same")
    s_lr_im = scipy_signal.convolve2d(p_lr.imag, kern, mode="same")

    coh_mag = np.sqrt(s_lr_re * s_lr_re + s_lr_im * s_lr_im) / np.sqrt(
        np.maximum(s_ll * s_rr, 1e-18)
    )
    coh_mag = np.clip(coh_mag, 0.0, 0.999)

    # Frame broadband speech-band energy for direct-onset vs diffuse-tail gating
    frame_e = np.mean(p_ll + p_rr, axis=0)
    peak_e = float(np.max(frame_e))
    if peak_e <= 1e-12:
        return StereoAcousticCue(is_true_stereo=False)

    active_frames = frame_e >= peak_e * (10.0 ** (-22.0 / 10.0))
    if not np.any(active_frames):
        active_frames = np.ones_like(frame_e, dtype=bool)

    # Diffuse isotropic coherence model Gamma_diff(f) = sinc(2 * f * d / c) (Schwarz & Kellermann)
    # Use frequencies >= 700 Hz where diffuse field is strongly decorrelated for stereo mic pairs.
    hf_mask = f_b >= 700.0
    if not np.any(hf_mask):
        hf_mask = np.ones_like(f_b, dtype=bool)

    gamma_diff = np.abs(np.sinc(2.0 * f_b[hf_mask] * mic_spacing_m / 343.0))[:, np.newaxis]
    coh_act = coh_mag[hf_mask][:, active_frames]

    # Unbiased DOA-independent CDR estimate: (|Gamma| - |Gamma_diff|) / (1 - |Gamma|)
    num = np.maximum(coh_act - gamma_diff, 1e-4)
    den = np.maximum(1.0 - coh_act, 1e-3)
    cdr_lin = num / den
    cdr_db = float(np.clip(10.0 * np.log10(float(np.median(cdr_lin))), -10.0, 24.0))

    # Measure diffuse stereo width from lower-energy tail frames (-28 dB .. -12 dB)
    tail_frames = (frame_e >= peak_e * (10.0 ** (-28.0 / 10.0))) & (
        frame_e <= peak_e * (10.0 ** (-10.0 / 10.0))
    )
    if np.sum(tail_frames) >= 3:
        tail_coh = float(np.median(coh_mag[hf_mask][:, tail_frames]))
    else:
        tail_coh = float(np.percentile(coh_act, 25))
    stereo_width = float(np.clip(1.0 - tail_coh, 0.25, 0.95))

    # Speaker ILD pan balance from the loudest direct-speech frames (top 25% active)
    loud_thresh = float(np.percentile(frame_e[active_frames], 75))
    loud_frames = frame_e >= loud_thresh
    e_l_loud = float(np.sum(p_ll[:, loud_frames]))
    e_r_loud = float(np.sum(p_rr[:, loud_frames]))
    raw_pan = (e_r_loud - e_l_loud) / max(e_r_loud + e_l_loud, 1e-12)
    # Gently cap pan so off-mic ambience never hard-pans dialogue into one ear
    pan_balance = float(np.clip(raw_pan, -0.65, 0.65))
    if abs(pan_balance) < 0.04:
        pan_balance = 0.0

    return StereoAcousticCue(
        is_true_stereo=True,
        cdr_db=cdr_db,
        stereo_width=stereo_width,
        pan_balance=pan_balance,
    )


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
    max_duration_s: float = 12.0,
    min_duration_s: float = 1.0,
    progress_callback: ProgressCallback | None = None,
) -> float | None:
    """Fast vectorized PyTorch EUSIPCO 2018 subband MVU blind RT60 estimation on an in-memory array."""
    res = estimate_rt60_subband_array(
        audio,
        sr,
        target_sr=target_sr,
        max_duration_s=max_duration_s,
        min_duration_s=min_duration_s,
        progress_callback=progress_callback,
    )
    return res.fullband_rt60


def estimate_rt60_blind_file(
    audio_path: str,
    *,
    target_sr: int = 16000,
    max_duration_s: float = 12.0,
    progress_callback: ProgressCallback | None = None,
) -> float | None:
    """Load an audio file and run EUSIPCO 2018 subband MVU blind RT60 estimation."""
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
