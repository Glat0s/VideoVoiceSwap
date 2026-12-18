"""Unit tests for audio I/O, stitching, Pedalboard effects, and waveform envelope."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from videovoiceswap.audio import (
    apply_master_limiter,
    apply_segment_effects,
    compute_waveform_envelope,
    convolve_with_rir,
    crossfade_arrays,
    load_audio,
    match_rms_loudness,
    mix_audio_arrays,
    resample_audio,
    save_audio,
    simulate_shoebox_rir,
    stitch_segments_into_base,
)
from videovoiceswap.domain import RirMarker, RirMode, SegmentEffects, SimulatedRirParams


def test_save_and_load_audio_roundtrip(
    tmp_path: Path, sine_audio_16k: tuple[np.ndarray, int]
) -> None:
    wave, sr = sine_audio_16k
    out = tmp_path / "sine.wav"
    save_audio(out, wave, sr)

    loaded, loaded_sr = load_audio(out, mono=True)
    assert loaded_sr == sr
    assert loaded.shape == wave.shape
    assert np.allclose(loaded, wave, atol=1e-4)

    sliced, _ = load_audio(out, mono=True, offset_s=0.5, duration_s=0.5)
    assert sliced.shape[0] == sr // 2


def test_resample_and_mix_audio() -> None:
    sr = 16000
    a = np.ones(sr, dtype=np.float32) * 0.8
    b = np.ones((sr, 2), dtype=np.float32) * 0.4
    mixed = mix_audio_arrays(a, b, ratio1=0.5)
    assert mixed.shape == (sr, 2)
    assert np.allclose(mixed, 0.6, atol=1e-5)

    up = resample_audio(a, 16000, 32000)
    assert up.shape[0] == 32000


def test_crossfade_and_stitch_preserves_length() -> None:
    sr = 16000
    base = np.zeros(sr * 2, dtype=np.float32)
    seg = np.ones(sr, dtype=np.float32) * 0.5
    stitched = stitch_segments_into_base(base, sr, [(0.5, 1.5, seg)], crossfade_ms=20.0)
    assert stitched.shape == base.shape
    # Middle of replaced region should be 0.5, untouched regions 0.0
    assert stitched[sr] == pytest.approx(0.5, abs=1e-4)
    assert stitched[0] == pytest.approx(0.0, abs=1e-6)
    assert stitched[-1] == pytest.approx(0.0, abs=1e-6)

    c1 = np.ones(100, dtype=np.float32)
    c2 = np.zeros(100, dtype=np.float32)
    blended = crossfade_arrays(c1, c2, overlap=40)
    assert blended[0] == pytest.approx(1.0, abs=1e-5)
    assert blended[39] == pytest.approx(0.0, abs=1e-5)


def test_simulate_rir_and_segment_effects_mode_precedence(
    tmp_path: Path,
    sine_audio_16k: tuple[np.ndarray, int],
    synthetic_rir_05s: tuple[np.ndarray, int],
) -> None:
    wave, sr = sine_audio_16k
    rir, rir_sr = synthetic_rir_05s

    sim_rir = simulate_shoebox_rir([6.0, 4.0, 2.8], rt60_target=0.4, sr=sr, max_order=4)
    assert sim_rir.ndim == 1 and sim_rir.size > 0
    assert np.max(np.abs(sim_rir)) == pytest.approx(1.0, abs=1e-5)

    # Dry mode must not convolve even if s2r_rir_path is set (fixes legacy Tab 3 override bug!)
    rir_path = tmp_path / "dummy_rir.wav"
    save_audio(rir_path, rir, rir_sr)
    dry_marker = RirMarker(
        start_s=0.0,
        end_s=2.0,
        mode=RirMode.DRY,
        s2r_rir_path=str(rir_path),
        effects=SegmentEffects(volume_db=0.0),
    )
    out_dry = apply_segment_effects(wave, sr, dry_marker)
    assert np.allclose(out_dry, wave, atol=1e-5)

    # Simulated mode must apply simulated RIR + FX even if s2r_rir_path is still populated
    sim_marker = RirMarker(
        start_s=0.0,
        end_s=2.0,
        mode=RirMode.SIMULATED,
        s2r_rir_path=str(rir_path),
        simulated_rir=SimulatedRirParams(rt60=0.5, room_dim=[6.0, 4.0, 2.8]),
        effects=SegmentEffects(
            highpass_enabled=True, highpass_hz=100.0, gain_enabled=True, gain_db=3.0
        ),
    )
    out_sim = apply_segment_effects(wave, sr, sim_marker, sim_max_order=4)
    assert out_sim.shape == wave.shape
    assert not np.allclose(out_sim, wave)

    # Wet mix = 0 returns exact dry signal
    wet0 = convolve_with_rir(wave, sr, rir, rir_sr, wet_mix=0.0)
    assert np.allclose(wet0, wave, atol=1e-6)


def test_waveform_envelope_bounds(sine_audio_16k: tuple[np.ndarray, int]) -> None:
    wave, sr = sine_audio_16k
    env = compute_waveform_envelope(wave, sr, num_bins=500)
    assert env.num_bins == 500
    assert env.duration_s == pytest.approx(2.0)
    assert float(env.maxs.max()) == pytest.approx(1.0, abs=1e-4)
    assert float(env.mins.min()) == pytest.approx(-1.0, abs=1e-4)


def test_rms_loudness_matching_and_master_limiter(sine_audio_16k: tuple[np.ndarray, int]) -> None:
    ref, sr = sine_audio_16k
    quiet = ref * 0.25
    matched = match_rms_loudness(quiet, ref)
    ref_rms = float(np.sqrt(np.mean(ref**2)))
    matched_rms = float(np.sqrt(np.mean(matched**2)))
    assert matched_rms == pytest.approx(ref_rms, rel=0.05)

    # Hot signal > 1.0 gets tamed cleanly below ~0 dBFS by the master limiter
    hot = ref * 4.0
    limited = apply_master_limiter(hot, sr, ceiling_db=-1.0)
    assert float(np.max(np.abs(limited))) < 1.05
