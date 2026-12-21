"""Unit & headless UI tests for adaptive acoustic tracking (RT60 + DRR) and reverb morphing."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from videovoiceswap.audio.effects import render_adaptive_rir_track
from videovoiceswap.audio.io import save_audio
from videovoiceswap.audio.waveform import compute_waveform_envelope
from videovoiceswap.config import AppConfig
from videovoiceswap.domain import (
    AcousticsMode,
    AcousticTrackingParams,
    ProjectState,
    RirMarker,
    RirMode,
    SegmentEffects,
    SimulatedRirParams,
    VCEngine,
)
from videovoiceswap.models.acoustic_tracker import (
    AcousticProfile,
    detect_acoustic_change_points,
    median_smooth_curve,
)
from videovoiceswap.models.manager import ModelManager
from videovoiceswap.models.rt60 import (
    drr_to_wet_mix,
    estimate_speech_drr_proxy,
    fast_blind_rt60_frames,
    measure_drr_db_from_rir,
    measure_rt60_from_rir,
)
from videovoiceswap.models.speech2rir import (
    EstimatedRirResult,
    calibrate_rir_to_target_rt60,
    postprocess_rir,
)
from videovoiceswap.pipelines.auto_rir import run_adaptive_auto_rir_pipeline


def _make_synthetic_rir(
    sr: int,
    rt60_s: float,
    *,
    duration_s: float = 2.0,
    direct_gain: float = 1.0,
    tail_gain: float = 0.08,
    pre_delay_samples: int = 0,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    decay = np.exp(-6.907755278982137 * t / max(0.05, rt60_s))
    tail = rng.standard_normal(n) * decay * tail_gain
    tail[0] = direct_gain
    if pre_delay_samples > 0:
        tail = np.concatenate([np.zeros(pre_delay_samples, dtype=np.float64), tail])
    return tail.astype(np.float32)


def test_measure_drr_db_and_wet_mix_mapping() -> None:
    sr = 16000
    # Pure Dirac impulse -> completely dry (+30 dB)
    delta = np.zeros(sr, dtype=np.float32)
    delta[0] = 1.0
    assert measure_drr_db_from_rir(delta, sr) == pytest.approx(30.0)

    # Close-miked dry RIR vs distant diffuse RIR
    close_rir = _make_synthetic_rir(sr, 0.25, direct_gain=1.0, tail_gain=0.012, seed=1)
    far_rir = _make_synthetic_rir(sr, 1.0, direct_gain=0.35, tail_gain=0.08, seed=2)
    drr_close = measure_drr_db_from_rir(close_rir, sr)
    drr_far = measure_drr_db_from_rir(far_rir, sr)
    assert drr_close is not None and drr_far is not None
    assert drr_close > 10.0
    assert drr_far < 2.0
    assert drr_close > drr_far + 10.0

    # Wet mix decreases monotonically with DRR and stays bounded [0.06, 0.48] (studio aux-send)
    w_close = drr_to_wet_mix(drr_close, 0.25)
    w_mid = drr_to_wet_mix(6.0, 0.40)
    w_far = drr_to_wet_mix(drr_far, 1.0)
    assert 0.06 <= w_close < w_mid < w_far <= 0.48
    assert w_mid == pytest.approx(0.22, abs=0.01)

    # Dry-room gate caps reverb <= 10% on truly dry close-mic recordings
    assert drr_to_wet_mix(14.0, 0.14) <= 0.10

    # Fallback when DRR is None
    assert 0.06 <= drr_to_wet_mix(None, 1.2) <= 0.48
    assert drr_to_wet_mix(None, None) == pytest.approx(0.22)


def test_postprocess_rir_adaptive_tail_preserves_long_rt60() -> None:
    sr = 16000
    raw_long = _make_synthetic_rir(
        sr,
        rt60_s=1.10,
        duration_s=2.0,
        direct_gain=1.0,
        tail_gain=0.06,
        pre_delay_samples=1200,  # 75ms pre-delay before direct peak
        seed=42,
    )

    # Adaptive mode aligns peak and preserves true ~1.10s RT60
    clean_adaptive = postprocess_rir(raw_long, sr, max_rir_len_s=2.0, adaptive_tail=True)
    assert clean_adaptive[0] == pytest.approx(1.0, abs=1e-5)
    est_adaptive = measure_rt60_from_rir(clean_adaptive, sr)
    assert est_adaptive is not None
    assert 0.90 <= est_adaptive <= 1.30

    # Legacy fixed 80ms crush severely truncates the same 1.1s room tail
    clean_legacy = postprocess_rir(raw_long, sr, max_rir_len_s=1.5, adaptive_tail=False)
    est_legacy = measure_rt60_from_rir(clean_legacy, sr)
    assert est_legacy is not None
    assert est_legacy < 0.65


def test_calibrate_rir_to_target_rt60_strips_noise_floor_and_extends_tail() -> None:
    sr = 16000
    # Simulate Speech2RIR's short 0.4s output with a flat -23 dB neural noise floor
    rng = np.random.default_rng(99)
    noisy_s2r = rng.standard_normal(6400).astype(np.float32) * 0.06
    noisy_s2r[120] = 1.0  # pre-delayed direct peak

    cal_dry = calibrate_rir_to_target_rt60(noisy_s2r, sr, target_rt60=0.22)
    cal_hall = calibrate_rir_to_target_rt60(noisy_s2r, sr, target_rt60=1.05)

    assert cal_dry[0] == pytest.approx(1.0, abs=1e-5)
    assert cal_hall[0] == pytest.approx(1.0, abs=1e-5)
    # Hall RIR must be extended beyond raw 0.4s to carry the full 1.05s tail
    assert cal_hall.size > 16000

    rt_dry = measure_rt60_from_rir(cal_dry, sr)
    rt_hall = measure_rt60_from_rir(cal_hall, sr)
    assert rt_dry is not None and 0.16 <= rt_dry <= 0.30
    assert rt_hall is not None and 0.85 <= rt_hall <= 1.25


def test_fast_mle_rt60_and_drr_proxy_distinguish_dry_vs_reverberant() -> None:
    import torch

    sr = 8000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Syllabic speech-like bursts separated by 220ms pauses
    carrier = np.sin(2.0 * np.pi * 180.0 * t) + 0.5 * np.sin(2.0 * np.pi * 540.0 * t)
    env = np.zeros(n, dtype=np.float64)
    for start_ms in range(100, 3600, 480):
        s = int(start_ms * sr / 1000)
        e = min(n, s + int(0.22 * sr))
        env[s:e] = np.hanning(e - s)
    dry_sig = (carrier * env * 0.7).astype(np.float32)

    # Convolve with 0.9s reverberant decay tail
    rir_wet = _make_synthetic_rir(sr, rt60_s=0.90, duration_s=1.5, tail_gain=0.10, seed=5)
    wet_sig = np.convolve(dry_sig, rir_wet)[:n].astype(np.float32)
    wet_sig *= 0.7 / max(1e-6, float(np.max(np.abs(wet_sig))))

    _, rt_dry_f, _ = fast_blind_rt60_frames(dry_sig, fs=sr, device=torch.device("cpu"))
    _, rt_wet_f, _ = fast_blind_rt60_frames(wet_sig, fs=sr, device=torch.device("cpu"))
    rt_dry = float(np.nanpercentile(rt_dry_f[np.isfinite(rt_dry_f)], 35))
    rt_wet = float(np.nanpercentile(rt_wet_f[np.isfinite(rt_wet_f)], 35))
    assert rt_wet > rt_dry + 0.30

    drr_dry = estimate_speech_drr_proxy(dry_sig, fs=sr)
    drr_wet = estimate_speech_drr_proxy(wet_sig, fs=sr)
    assert drr_dry is not None and drr_wet is not None
    assert drr_dry > drr_wet + 6.0


def test_detect_acoustic_change_points_rt60_drr_and_outlier_rejection() -> None:
    # 30s timeline sampled every 1.5s (20 windows)
    times = np.arange(1.0, 30.0, 1.5, dtype=np.float32)
    active = np.ones(times.size, dtype=bool)

    # Case 1: RT60 shifts 0.25s -> 1.05s at ~10s, back to 0.25s at ~20s
    rt60 = np.where((times >= 10.0) & (times < 20.0), 1.05, 0.25).astype(np.float32)
    drr = np.full_like(rt60, 6.0)
    cuts = detect_acoustic_change_points(
        times,
        median_smooth_curve(rt60, active),
        drr,
        active,
        duration_s=30.0,
        rt60_threshold_s=0.15,
        drr_threshold_db=3.0,
        min_segment_s=3.0,
    )
    assert len(cuts) == 2
    assert 8.0 <= cuts[0] <= 12.0
    assert 18.0 <= cuts[1] <= 22.0

    # Case 2: Same room (constant RT60=0.50s), speaker moves far away at t=14s (DRR +11 -> +2 dB)
    rt60_const = np.full_like(times, 0.50)
    drr_walk = np.where(times < 14.0, 11.0, 2.0).astype(np.float32)
    cuts_drr = detect_acoustic_change_points(
        times,
        rt60_const,
        median_smooth_curve(drr_walk, active),
        active,
        duration_s=30.0,
    )
    assert len(cuts_drr) == 1
    assert 12.0 <= cuts_drr[0] <= 16.0

    # Case 3: Static room with one isolated noisy outlier window -> ZERO false splits
    rt60_noisy = np.full_like(times, 0.45)
    rt60_noisy[8] = 1.60  # single-window spike
    cuts_static = detect_acoustic_change_points(
        times,
        rt60_noisy,  # even unsmoothed single outlier must be rejected by 2-window confirmation
        np.full_like(times, 6.0),
        active,
        duration_s=30.0,
    )
    assert cuts_static == []

    # Case 4: Visual hard scene cut at 15.0s is always preserved
    cuts_hard = detect_acoustic_change_points(
        times,
        np.full_like(times, 0.45),
        np.full_like(times, 6.0),
        active,
        duration_s=30.0,
        hard_cuts_s=[15.0],
    )
    assert cuts_hard == [15.0]


def test_render_adaptive_rir_track_morphing_smoothness_and_shapes(tmp_path: Path) -> None:
    sr = 16000
    duration_s = 6.0
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    # Continuous smooth harmonic voice-like signal
    base = (0.35 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(
        np.float32
    )

    dry_rir = _make_synthetic_rir(sr, 0.18, duration_s=0.5, tail_gain=0.01, seed=10)
    wet_rir = _make_synthetic_rir(sr, 0.90, duration_s=1.2, tail_gain=0.07, seed=11)
    dry_path = save_audio(tmp_path / "dry.wav", dry_rir, sr)
    wet_path = save_audio(tmp_path / "wet.wav", wet_rir, sr)

    markers = [
        RirMarker(
            start_s=0.0,
            end_s=2.0,
            mode=RirMode.SPEECH2RIR,
            s2r_rir_path=str(dry_path),
            effects=SegmentEffects(rir_wet_mix=0.18),
        ),
        RirMarker(
            start_s=2.0,
            end_s=4.0,
            mode=RirMode.SPEECH2RIR,
            s2r_rir_path=str(wet_path),
            effects=SegmentEffects(rir_wet_mix=0.65),
        ),
        RirMarker(
            start_s=4.0,
            end_s=6.0,
            mode=RirMode.SPEECH2RIR,
            s2r_rir_path=str(dry_path),
            effects=SegmentEffects(rir_wet_mix=0.18),
        ),
    ]

    morphed = render_adaptive_rir_track(
        base,
        sr,
        markers,
        smooth_morphing=True,
        morph_crossfade_ms=400.0,
        max_workers=2,
    )
    assert morphed.shape == base.shape
    assert np.all(np.isfinite(morphed))

    # No sudden click/discontinuity right at the 2.0s and 4.0s transition boundaries
    for b_sec in (2.0, 4.0):
        idx = int(b_sec * sr)
        local_diff = np.abs(np.diff(morphed[idx - 100 : idx + 100]))
        assert float(np.max(local_diff)) < 0.25

    # Stereo input preserves 2D shape cleanly
    stereo = np.stack([base, base * 0.8], axis=1)
    morphed_st = render_adaptive_rir_track(stereo, sr, markers, smooth_morphing=True, max_workers=2)
    assert morphed_st.shape == stereo.shape
    assert np.all(np.isfinite(morphed_st))

    # Uncovered gaps preserve dry base_audio outside marked range
    partial = render_adaptive_rir_track(
        base,
        sr,
        [markers[1]],  # only [2.0s, 4.0s]
        smooth_morphing=True,
        morph_crossfade_ms=200.0,
    )
    assert np.allclose(partial[:sr], base[:sr], atol=1e-5)
    assert np.allclose(partial[5 * sr :], base[5 * sr :], atol=1e-5)

    # Cooperative cancellation raises InterruptedError
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        render_adaptive_rir_track(base, sr, markers, smooth_morphing=True, cancel_event=cancel)


class _ShiftMockS2RRunner:
    """Mock Speech2RIR runner returning close/dry RIR for quiet half and far/wet RIR for loud half."""

    window_s = 2.0

    def __init__(self, sr: int = 16000) -> None:
        self.sr = sr
        self.dry_rir = _make_synthetic_rir(sr, 0.22, duration_s=1.0, tail_gain=0.01, seed=3)
        self.wet_rir = _make_synthetic_rir(
            sr, 1.05, duration_s=1.5, direct_gain=0.4, tail_gain=0.08, seed=4
        )

    def load(self, progress_callback: Any = None, log_callback: Any = None) -> None:
        if progress_callback:
            progress_callback(100, "Mock S2R loaded")

    def estimate_rir_batch(
        self,
        segments: list[np.ndarray],
        input_sr: int,
        *,
        progress_callback: Any = None,
        cancel_event: threading.Event | None = None,
        use_active_window: bool = True,
    ) -> list[EstimatedRirResult]:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Cancelled")
        out: list[EstimatedRirResult] = []
        for seg in segments:
            # Distinguish near vs far half via deterministic frequency/amplitude tag
            rms = float(np.sqrt(np.mean(seg**2)))
            if rms < 0.25:
                out.append(
                    EstimatedRirResult(
                        rir_waveform=self.dry_rir,
                        sample_rate=self.sr,
                        estimated_rt60=0.22,
                        estimated_drr_db=13.5,
                    )
                )
            else:
                out.append(
                    EstimatedRirResult(
                        rir_waveform=self.wet_rir,
                        sample_rate=self.sr,
                        estimated_rt60=1.05,
                        estimated_drr_db=1.0,
                    )
                )
        if progress_callback:
            progress_callback(100, "Mock batch done")
        return out


def test_adaptive_auto_rir_pipeline_detects_shift_and_adapts_wet_mix(app_config: AppConfig) -> None:
    sr = 16000
    t1 = np.arange(sr * 10, dtype=np.float32) / float(sr)
    seg_dry = (0.15 * np.sin(2.0 * np.pi * 300.0 * t1)).astype(np.float32)
    seg_wet = (0.50 * np.sin(2.0 * np.pi * 300.0 * t1)).astype(np.float32)
    full = np.concatenate([seg_dry, seg_wet])
    src_path = save_audio(app_config.tmp_dir / "source_shift.wav", full, sr)
    voc_path = save_audio(app_config.tmp_dir / "lead_vocals.wav", full, sr)

    mm = ModelManager(app_config)
    res = run_adaptive_auto_rir_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_path,
        default_room_dim=[6.0, 4.0, 2.8],
        acoustic_tracking=AcousticTrackingParams(enabled=True, auto_adapt_wet_mix=True),
        preseparated_vocals_path=voc_path,
        s2r_runner=_ShiftMockS2RRunner(sr),  # type: ignore[arg-type]
    )

    assert res.profile is not None
    assert len(res.profile.change_points_s) == 1
    assert 8.0 <= res.profile.change_points_s[0] <= 12.0
    assert len(res.markers) == 2

    m_dry, m_wet = res.markers
    assert m_dry.estimated_rt60 == pytest.approx(0.22)
    assert m_wet.estimated_rt60 == pytest.approx(1.05)
    assert m_dry.estimated_drr_db == pytest.approx(13.5)
    assert m_wet.estimated_drr_db == pytest.approx(1.0)
    assert m_dry.effects.rir_wet_mix < 0.15
    assert m_wet.effects.rir_wet_mix > 0.30
    assert m_wet.effects.rir_wet_mix <= 0.48
    assert m_dry.s2r_rir_path and Path(m_dry.s2r_rir_path).exists()
    assert m_wet.s2r_rir_path and Path(m_wet.s2r_rir_path).exists()


def test_parallel_aux_send_convolution_preserves_unity_loudness() -> None:
    from videovoiceswap.audio.effects import convolve_with_rir

    sr = 44100
    rng = np.random.default_rng(12)
    dry = (rng.standard_normal(sr * 2) * 0.2).astype(np.float32)
    rir = _make_synthetic_rir(16000, rt60_s=0.45, duration_s=0.8, tail_gain=0.06, seed=19)
    dry_rms = float(np.sqrt(np.mean(dry * dry)))

    # Across all wet levels (0..1.0), parallel aux-send must maintain unity loudness (~0 dB)
    for wet in (0.0, 0.22, 0.45, 1.0):
        out = convolve_with_rir(dry, sr, rir, 16000, wet_mix=wet)
        assert out.shape == dry.shape
        ratio = float(np.sqrt(np.mean(out * out))) / dry_rms
        assert 0.85 <= ratio <= 1.15, f"Unexpected loudness shift at wet={wet}: ratio={ratio}"


def test_residual_reverb_compensation_prevents_double_echo(app_config: AppConfig) -> None:
    """When swapped voice already matches source room ambience, added reverb is throttled."""
    sr = 16000
    n = sr * 6
    t = np.arange(n, dtype=np.float64) / float(sr)
    carrier = np.sin(2.0 * np.pi * 420.0 * t) + 0.5 * np.sin(2.0 * np.pi * 920.0 * t)
    env = np.zeros(n, dtype=np.float64)
    for start_ms in range(100, 5600, 480):
        s = int(start_ms * sr / 1000)
        e = min(n, s + int(0.22 * sr))
        env[s:e] = np.hanning(e - s)
    dry_sig = (carrier * env * 0.7).astype(np.float32)

    room_rir = _make_synthetic_rir(sr, rt60_s=0.50, duration_s=1.0, tail_gain=0.09, seed=8)
    room_sig = np.convolve(dry_sig, room_rir)[:n].astype(np.float32)
    room_sig *= 0.7 / max(1e-6, float(np.max(np.abs(room_sig))))

    src_p = save_audio(app_config.tmp_dir / "src_room.wav", room_sig, sr)
    swp_dry_p = save_audio(app_config.tmp_dir / "swp_clean_dry.wav", dry_sig, sr)
    swp_wet_p = save_audio(app_config.tmp_dir / "swp_already_wet.wav", room_sig, sr)

    mm = ModelManager(app_config)
    res_from_dry = run_adaptive_auto_rir_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_p,
        swapped_audio_path=swp_dry_p,
        default_room_dim=[6.0, 4.0, 2.8],
        acoustic_tracking=AcousticTrackingParams(enabled=True, auto_adapt_wet_mix=True),
        s2r_runner=_ShiftMockS2RRunner(sr),  # type: ignore[arg-type]
    )
    res_from_wet = run_adaptive_auto_rir_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_p,
        swapped_audio_path=swp_wet_p,
        default_room_dim=[6.0, 4.0, 2.8],
        acoustic_tracking=AcousticTrackingParams(enabled=True, auto_adapt_wet_mix=True),
        s2r_runner=_ShiftMockS2RRunner(sr),  # type: ignore[arg-type]
    )
    assert res_from_dry.markers and res_from_wet.markers
    # Already-reverberant swapped voice must receive dramatically less added wet reverb
    assert (
        res_from_wet.markers[0].effects.rir_wet_mix
        < res_from_dry.markers[0].effects.rir_wet_mix * 0.5
    )


def test_step2_acoustics_and_preview_bundle_dry_and_auto(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from videovoiceswap.pipelines.preview import run_acoustics_and_preview_pipeline

    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / float(sr)
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    src_p = save_audio(app_config.tmp_dir / "src_s2.wav", sig, sr)
    swp_p = save_audio(app_config.tmp_dir / "swp_s2.wav", sig, sr)
    mm = ModelManager(app_config)

    # Dry mode skips Speech2RIR completely and returns clean preview
    dry_bundle = run_acoustics_and_preview_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_p,
        swapped_audio_path=swp_p,
        default_room_dim=[6.0, 4.0, 2.8],
        rir_markers=[],
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=35,
        dry_only=True,
    )
    assert dry_bundle.auto_rir is None
    assert dry_bundle.preview.preview_audio_path.exists()
    assert dry_bundle.preview.active_markers == []

    # Auto-match-if-empty chains adaptive RIR + preview seamlessly in one call
    monkeypatch.setattr(
        "videovoiceswap.pipelines.auto_rir.Speech2RIRRunner",
        lambda _cfg: _ShiftMockS2RRunner(sr),
    )
    auto_bundle = run_acoustics_and_preview_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_p,
        swapped_audio_path=swp_p,
        default_room_dim=[6.0, 4.0, 2.8],
        rir_markers=[],
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=35,
        auto_match_if_empty=True,
        dry_only=False,
    )
    assert auto_bundle.auto_rir is not None
    assert len(auto_bundle.auto_rir.markers) >= 1
    assert auto_bundle.preview.preview_audio_path.exists()
    assert len(auto_bundle.preview.active_markers) == len(auto_bundle.auto_rir.markers)


def test_project_state_persists_acoustic_tracking_and_drr(tmp_path: Path) -> None:
    tracking = AcousticTrackingParams.from_sensitivity(
        8, enabled=True, auto_adapt_wet_mix=True, smooth_morphing=False
    )
    marker = RirMarker(
        start_s=0.0,
        end_s=10.0,
        mode=RirMode.SPEECH2RIR,
        s2r_rir_path="seg0.wav",
        estimated_rt60=0.72,
        estimated_drr_db=2.4,
        simulated_rir=SimulatedRirParams(rt60=0.72),
    )
    state = ProjectState(acoustic_tracking=tracking, rir_markers=[marker])
    out_file = tmp_path / "session.vvs.json"
    state.save(out_file)

    loaded = ProjectState.load(out_file)
    assert loaded.acoustic_tracking.sensitivity == 8
    assert loaded.acoustic_tracking.smooth_morphing is False
    assert loaded.rir_markers[0].estimated_drr_db == pytest.approx(2.4)

    # Backward compatibility with older JSON lacking acoustic_tracking / estimated_drr_db
    legacy = ProjectState.from_dict(
        {"rir_markers": [{"start_s": 0.0, "end_s": 5.0, "mode": "dry"}]}
    )
    assert legacy.acoustic_tracking.enabled is True
    assert legacy.rir_markers[0].estimated_drr_db is None


def test_rir_tab_and_waveform_acoustic_overlay_ui(qtbot: Any) -> None:
    from videovoiceswap.ui.main_window import MainWindow
    from videovoiceswap.ui.tabs.rir_tab import RirTab

    tab = RirTab(s2r_available=True, scenedetect_available=True)
    qtbot.addWidget(tab)
    tab.resize(900, 500)

    sr = 16000
    env = compute_waveform_envelope(np.sin(np.linspace(0, 100, sr * 10)).astype(np.float32), sr)
    tab.waveform.load_envelope(env)

    profile = AcousticProfile(
        times_s=np.array([1.0, 3.0, 5.0, 7.0, 9.0], dtype=np.float32),
        rt60_s=np.array([0.25, 0.28, 0.85, 0.90, 0.30], dtype=np.float32),
        drr_db=np.array([11.0, 10.5, 2.0, 1.8, 10.0], dtype=np.float32),
        wet_mix=np.array([0.20, 0.22, 0.52, 0.54, 0.23], dtype=np.float32),
        active_mask=np.ones(5, dtype=bool),
        change_points_s=[4.0, 8.0],
        duration_s=10.0,
    )
    tab.set_acoustic_profile(profile)
    tab.waveform.set_playback_cursor(6.0)
    tab._update_timecode()
    assert "RT60≈" in tab.timecode_label.text()
    assert "DRR≈" in tab.timecode_label.text()

    # Verify waveform renders the overlay cleanly offscreen without Qt painter errors
    pix = tab.waveform.grab()
    assert not pix.isNull()

    # Verify tracking controls & sensitivity slider sync
    tab.shift_sensitivity_slider.setValue(9)
    params = tab.get_acoustic_tracking_params()
    assert params.sensitivity == 9
    assert params.rt60_change_threshold_s < 0.12
    tab.auto_acoustic_shifts_cb.setChecked(False)
    assert tab.auto_seg_dur_edit.isEnabled() is True

    # Verify markers display DRR cleanly
    tab.refresh_markers(
        [
            RirMarker(
                start_s=0.0,
                end_s=4.0,
                mode=RirMode.SPEECH2RIR,
                s2r_rir_path="seg0.wav",
                estimated_rt60=0.26,
                estimated_drr_db=10.8,
                effects=SegmentEffects(rir_wet_mix=0.21),
            )
        ]
    )
    assert "DRR +10.8dB" in tab.rir_list.item(0).text()

    # Verify plain-English room summary & live Reverb Strength rescaling
    tab.set_source_rt60_summary(0.42)
    assert "Normal Room" in tab.room_summary_label.text()
    tab.set_acoustics_mode(AcousticsMode.DRY)
    assert tab.current_acoustics_mode() == AcousticsMode.DRY
    assert "Dry" in tab.apply_preview_btn.text()
    tab.set_acoustics_mode(AcousticsMode.AUTO_ADAPTIVE)

    # MainWindow must still satisfy 1080p/HiDPI vertical size constraint and live wet scaling
    win = MainWindow(config=AppConfig())
    qtbot.addWidget(win)
    assert win.minimumSizeHint().height() <= 680
    assert win.swap_tab.get_vc_params().engine == VCEngine.SEED_VC_V1_SINGING
    assert win.swap_tab.get_vc_params().f0_condition is True

    m_auto = RirMarker(
        start_s=0.0,
        end_s=5.0,
        mode=RirMode.SPEECH2RIR,
        s2r_rir_path="seg0.wav",
        estimated_rt60=0.45,
        effects=SegmentEffects(rir_wet_mix=0.40),
    )
    win.rir_markers = [m_auto]
    win._capture_auto_rir_base_wets(win.rir_markers)
    win.rir_tab.wet_intensity_slider.setValue(50)
    assert m_auto.effects.rir_wet_mix == pytest.approx(0.20, abs=0.01)
    win.rir_tab.wet_intensity_slider.setValue(150)
    assert m_auto.effects.rir_wet_mix == pytest.approx(0.60, abs=0.01)
    win.close()


def test_eusipco2018_subband_rt60_and_3band_rir_damping() -> None:
    import scipy.signal as sig

    from videovoiceswap.models.rt60 import estimate_rt60_subband_array

    sr = 16000
    rng = np.random.default_rng(77)
    n = sr * 10
    dry = np.zeros(n, dtype=np.float64)
    cursor = int(0.2 * sr)
    while cursor < n - int(0.8 * sr):
        syl_len = int(0.20 * sr)
        ts = np.arange(syl_len) / sr
        f0 = 160.0
        s_seg = sum(
            (1.0 / (h**0.8)) * np.sin(2.0 * np.pi * f0 * h * ts)
            for h in range(1, 22)
            if f0 * h < 0.45 * sr
        )
        s_seg = s_seg + 0.15 * rng.standard_normal(syl_len)
        s_seg *= np.hanning(syl_len)
        dry[cursor : cursor + syl_len] += s_seg
        cursor += int(0.65 * sr)
    dry /= max(1e-6, float(np.max(np.abs(dry))))

    # Build a warm damped room (Lo=0.55s, Mid=0.35s, Hi=0.16s)
    t_rir = np.arange(sr, dtype=np.float64) / sr
    w_noise = rng.standard_normal(sr)
    nyq = 0.5 * sr
    b_lo = sig.sosfiltfilt(sig.butter(3, 800 / nyq, "low", output="sos"), w_noise) * np.exp(
        -6.9078 * t_rir / 0.55
    )
    b_mi = sig.sosfiltfilt(
        sig.butter(3, [800 / nyq, 2200 / nyq], "band", output="sos"), w_noise
    ) * np.exp(-6.9078 * t_rir / 0.35)
    b_hi = sig.sosfiltfilt(sig.butter(3, 2200 / nyq, "high", output="sos"), w_noise) * np.exp(
        -6.9078 * t_rir / 0.16
    )
    rir_warm = (b_lo + b_mi + b_hi) * 0.08
    rir_warm[:40] = 0.0
    rir_warm[0] = 1.0

    wet_warm = sig.oaconvolve(dry, rir_warm, mode="full")[:n].astype(np.float32)
    sb_res = estimate_rt60_subband_array(wet_warm, sr)
    assert sb_res.fullband_rt60 is not None
    assert 0.22 <= sb_res.fullband_rt60 <= 0.65
    assert sb_res.high_rt60 is not None and sb_res.mid_rt60 is not None
    # High-frequency subband decays noticeably faster than mid/low on warm damped room
    assert sb_res.high_rt60 < sb_res.mid_rt60 + 0.05

    # Verify 3-band RIR calibration produces measurably brighter tail for bright vs warm targets
    raw_s2r = rng.standard_normal(6400).astype(np.float32) * 0.05
    raw_s2r[0] = 1.0
    cal_warm = calibrate_rir_to_target_rt60(
        raw_s2r, sr, target_rt60=0.45, subband_rt60=(0.55, 0.40, 0.16)
    )
    cal_bright = calibrate_rir_to_target_rt60(
        raw_s2r, sr, target_rt60=0.45, subband_rt60=(0.45, 0.45, 0.50)
    )
    # Compare high-frequency energy (>2400 Hz) in the late tail (t > 120 ms)
    sos_hf = sig.butter(3, 2400.0 / nyq, btype="highpass", output="sos")
    hf_warm = float(np.sum(sig.sosfiltfilt(sos_hf, cal_warm[int(0.12 * sr) :]) ** 2))
    hf_bright = float(np.sum(sig.sosfiltfilt(sos_hf, cal_bright[int(0.12 * sr) :]) ** 2))
    assert hf_bright > hf_warm * 2.0


def test_stereo_cdr_spatial_and_decorrelated_reverb() -> None:
    from videovoiceswap.audio.effects import convolve_with_rir
    from videovoiceswap.models.rt60 import (
        estimate_stereo_cdr_and_spatial,
        fuse_drr_and_stereo_cdr,
    )

    sr = 16000
    rng = np.random.default_rng(101)
    n = sr * 4
    mono = (rng.standard_normal(n) * 0.2).astype(np.float32)

    # 1. Dual-mono must be rejected (is_true_stereo=False)
    dual_mono = np.stack([mono, mono], axis=1)
    cue_dm = estimate_stereo_cdr_and_spatial(dual_mono, sr)
    assert cue_dm.is_true_stereo is False
    assert fuse_drr_and_stereo_cdr(8.0, cue_dm) == pytest.approx(8.0)

    # 2. Close coherent stereo panned right vs diffuse uncorrelated stereo room
    diff_l = (rng.standard_normal(n) * 0.03).astype(np.float32)
    diff_r = (rng.standard_normal(n) * 0.03).astype(np.float32)
    close_st = np.stack([mono * 0.7 + diff_l, mono * 1.1 + diff_r], axis=1)
    far_st = np.stack([mono * 0.25 + diff_l * 4.5, mono * 0.25 + diff_r * 4.5], axis=1)

    cue_close = estimate_stereo_cdr_and_spatial(close_st, sr)
    cue_far = estimate_stereo_cdr_and_spatial(far_st, sr)
    assert cue_close.is_true_stereo and cue_far.is_true_stereo
    assert cue_close.cdr_db is not None and cue_far.cdr_db is not None
    assert cue_close.cdr_db > cue_far.cdr_db + 5.0
    assert cue_close.pan_balance > 0.10  # speaker right of center

    # 3. Decorrelated stereo convolution produces genuine L/R stereo width while preserving unity RMS
    rir = _make_synthetic_rir(sr, 0.55, duration_s=0.8, tail_gain=0.06, seed=33)
    out_st = convolve_with_rir(
        mono, sr, rir, sr, wet_mix=0.35, stereo_width=0.85, stereo_pan=0.0, force_stereo=True
    )
    assert out_st.shape == (n, 2)
    assert np.all(np.isfinite(out_st))
    # L and R must genuinely differ (decorrelated late stereo reverb, not mono-identical)
    diff_rms = float(np.sqrt(np.mean((out_st[:, 0] - out_st[:, 1]) ** 2)))
    sig_rms = float(np.sqrt(np.mean(out_st**2)))
    assert diff_rms > 0.05 * sig_rms
    # Unity loudness preserved within +-1.0 dB
    in_rms = float(np.sqrt(np.mean(mono**2)))
    assert abs(20.0 * np.log10(sig_rms / in_rms)) < 1.0


def test_wpe_dereverberation_and_dereverb_method_resolution(qtbot: Any) -> None:
    import scipy.signal as sig
    import torch

    from videovoiceswap.domain.params import DereverbMethod, VCParams
    from videovoiceswap.models.wpe import wpe_dereverberate
    from videovoiceswap.ui.tabs.swap_tab import SwapTab

    # 1. Verify DereverbMethod.AUTO chooses WPE for singing engines and ClearVoice for speech
    p_sing = VCParams(engine=VCEngine.SEED_VC_V1_SINGING, dereverb_method=DereverbMethod.AUTO)
    p_speech = VCParams(
        engine=VCEngine.SEED_VC_V2, f0_condition=False, dereverb_method=DereverbMethod.AUTO
    )
    p_off = VCParams(reduce_source_echo=False, dereverb_method=DereverbMethod.WPE)
    assert p_sing.resolved_dereverb_method() == DereverbMethod.WPE
    assert p_speech.resolved_dereverb_method() == DereverbMethod.CLEARVOICE
    assert p_off.resolved_dereverb_method() == DereverbMethod.OFF

    # Round-trip JSON persistence
    restored = VCParams.from_dict(VCParams(dereverb_method=DereverbMethod.WPE).to_dict())
    assert restored.dereverb_method == DereverbMethod.WPE

    # 2. Verify WPE reduces reverberant late tail cleanly on realistic speech/vocal bursts
    sr = 16000
    rng = np.random.default_rng(55)
    n = sr * 6
    dry = np.zeros(n, dtype=np.float64)
    for idx_b, start_s in enumerate((0.2, 1.3, 2.4, 3.5, 4.6)):
        s_i = int(start_s * sr)
        e_i = s_i + int(0.22 * sr)
        ts = np.arange(e_i - s_i) / float(sr)
        # Pitch-gliding vocal burst + broadband articulation (not a static pure sinusoid)
        f0 = 150.0 + 30.0 * idx_b + 25.0 * np.sin(2.0 * np.pi * 5.5 * ts)
        phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
        burst = (
            0.6 * np.sin(phase) + 0.35 * np.sin(2.0 * phase) + 0.25 * rng.standard_normal(e_i - s_i)
        ) * np.hanning(e_i - s_i)
        dry[s_i:e_i] = burst
    rir = _make_synthetic_rir(sr, 0.70, duration_s=1.0, tail_gain=0.14, seed=19)
    wet = sig.oaconvolve(dry, rir, mode="full")[:n].astype(np.float32)
    wet *= 0.7 / max(1e-6, float(np.max(np.abs(wet))))

    derev = wpe_dereverberate(wet, sr, device=torch.device("cpu"))
    assert derev.shape == wet.shape
    assert np.all(np.isfinite(derev))

    # Measure late tail energy (0.48s..0.95s, right after burst offset) vs direct burst energy
    burst_e_wet = float(np.mean(wet[int(0.22 * sr) : int(0.42 * sr)] ** 2))
    tail_e_wet = float(np.mean(wet[int(0.48 * sr) : int(0.95 * sr)] ** 2))
    burst_e_der = float(np.mean(derev[int(0.22 * sr) : int(0.42 * sr)] ** 2))
    tail_e_der = float(np.mean(derev[int(0.48 * sr) : int(0.95 * sr)] ** 2))
    # Direct vocal burst energy stays strong (>75%) while late reverberant tail drops clearly
    assert burst_e_der > 0.75 * burst_e_wet
    assert (tail_e_der / max(burst_e_der, 1e-9)) < (tail_e_wet / max(burst_e_wet, 1e-9)) * 0.65

    # Cancellation raises InterruptedError
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        wpe_dereverberate(wet, sr, device=torch.device("cpu"), cancel_event=cancel)

    # 3. UI round-trip in SwapTab
    tab = SwapTab(pyannote_available=False)
    qtbot.addWidget(tab)
    tab.set_vc_params(VCParams(dereverb_method=DereverbMethod.WPE))
    assert tab.get_vc_params().dereverb_method == DereverbMethod.WPE
    tab.close()
