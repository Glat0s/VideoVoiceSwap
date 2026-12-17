"""Shared pytest fixtures for synthetic audio & isolated AppConfig."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from videovoiceswap.config import AppConfig

# Ensure headless Qt rendering during automated test runs
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def app_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.tmp_dir = tmp_path / "tmp_session"
    cfg.tmp_dir.mkdir(parents=True, exist_ok=True)
    return cfg


@pytest.fixture()
def sine_audio_16k() -> tuple[np.ndarray, int]:
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    wave = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    return wave, sr


@pytest.fixture()
def synthetic_rir_05s() -> tuple[np.ndarray, int]:
    """Synthetic exponential-decay RIR with exact analytical RT60 = 0.50s."""
    sr = 16000
    rt60_true = 0.5
    n = int(1.5 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Power decays by 60 dB at t = rt60 -> amplitude decays as exp(-3 * ln(10) * t / rt60)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n)
    env = np.exp(-3.0 * np.log(10.0) * t / rt60_true)
    rir = (noise * env).astype(np.float32)
    rir[0] = 1.0
    return rir, sr
