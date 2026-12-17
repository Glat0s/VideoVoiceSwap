"""Unit tests for Schroeder RT60, active-speech windowing, and Speech2RIR post-processing."""

from __future__ import annotations

import numpy as np
import pytest

from videovoiceswap.models.rt60 import (
    estimate_rt60_blind_array,
    measure_rt60_from_rir,
    select_active_speech_window,
)
from videovoiceswap.models.speech2rir import postprocess_rir


def test_measure_rt60_from_synthetic_rir(synthetic_rir_05s: tuple[np.ndarray, int]) -> None:
    rir, sr = synthetic_rir_05s
    est = measure_rt60_from_rir(rir, sr)
    assert est is not None
    # Analytical RT60 is 0.50s; stochastic noise tail should be within ~15%
    assert 0.40 <= est <= 0.60


def test_select_active_speech_window_picks_loudest_region() -> None:
    sr = 16000
    audio = np.zeros(sr * 10, dtype=np.float32)
    # Place high-energy speech burst at 6s..8s
    audio[sr * 6 : sr * 8] = 0.9
    win = select_active_speech_window(audio, sr, target_duration_s=2.0)
    assert win.shape[0] == sr * 2
    assert float(np.mean(win**2)) > 0.7


def test_blind_rt60_short_clip_returns_none() -> None:
    sr = 16000
    short = np.zeros(int(0.3 * sr), dtype=np.float32)
    assert estimate_rt60_blind_array(short, sr) is None


def test_postprocess_rir_handles_nan_silent_and_alignment() -> None:
    sr = 16000
    # NaN falls back to unit impulse
    nan_rir = np.array([0.0, np.nan, 0.5], dtype=np.float32)
    out_nan = postprocess_rir(nan_rir, sr)
    assert np.allclose(out_nan, [1.0])

    # Leading silence before peak is trimmed and peak is normalized to 1.0
    delayed = np.zeros(sr * 3, dtype=np.float32)
    delayed[500] = 0.25
    delayed[501:800] = 0.05
    out = postprocess_rir(delayed, sr, max_rir_len_s=1.0)
    assert out[0] == pytest.approx(1.0, abs=1e-5)
    assert out.shape[0] <= sr
