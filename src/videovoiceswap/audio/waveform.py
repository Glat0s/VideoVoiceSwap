"""Fast vectorized min/max waveform envelope calculation for 60 FPS GUI rendering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class WaveformEnvelope:
    """Precomputed min/max peak bins normalized to [-1, 1]."""

    mins: np.ndarray  # shape (num_bins,), float32
    maxs: np.ndarray  # shape (num_bins,), float32
    sr: int
    duration_s: float

    @property
    def num_bins(self) -> int:
        return int(self.mins.shape[0])


def compute_waveform_envelope(
    audio: np.ndarray,
    sr: int,
    num_bins: int = 4000,
) -> WaveformEnvelope:
    """Compute a normalized min/max envelope using vectorized NumPy operations.

    Eliminates per-pixel Python loops inside `WaveformWidget.paintEvent`.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)

    n = arr.shape[0]
    if n == 0 or sr <= 0:
        return WaveformEnvelope(
            mins=np.zeros(0, dtype=np.float32),
            maxs=np.zeros(0, dtype=np.float32),
            sr=max(1, sr),
            duration_s=0.0,
        )

    duration_s = float(n) / float(sr)
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-9:
        arr = arr / peak

    bins = max(1, min(int(num_bins), n))
    # Pad cleanly to an exact multiple of `bins` for vectorized reshape
    bin_size = (n + bins - 1) // bins
    padded_len = bin_size * bins
    if padded_len > n:
        arr = np.pad(arr, (0, padded_len - n), mode="edge")

    reshaped = arr.reshape(bins, bin_size)
    mins = reshaped.min(axis=1).astype(np.float32, copy=False)
    maxs = reshaped.max(axis=1).astype(np.float32, copy=False)
    return WaveformEnvelope(mins=mins, maxs=maxs, sr=sr, duration_s=duration_s)
