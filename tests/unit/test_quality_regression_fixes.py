"""Regression tests covering all v0.5 -> v0.6 output audio quality fixes."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PySide6.QtCore import QSettings

from videovoiceswap.audio.io import load_audio, mix_stems_additive, save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain import (
    AcousticTrackingParams,
    DemucsParams,
    PerformanceConfig,
    QualityPreset,
    RirMode,
    VCEngine,
    VCParams,
    VoiceMarker,
)
from videovoiceswap.models.acceleration import OnnxSessionWrapper, get_autocast_dtype
from videovoiceswap.models.acoustic_tracker import detect_acoustic_change_points
from videovoiceswap.models.manager import ModelManager
from videovoiceswap.models.rt60 import drr_to_wet_mix, is_dry_room
from videovoiceswap.models.seed_vc import select_vc_reference_prompt
from videovoiceswap.models.speech2rir import EstimatedRirResult
from videovoiceswap.pipelines.auto_pipeline import _needs_target_cleanup
from videovoiceswap.pipelines.auto_rir import run_adaptive_auto_rir_pipeline
from videovoiceswap.pipelines.export import run_final_export_pipeline
from videovoiceswap.pipelines.preview import run_full_preview_pipeline
from videovoiceswap.pipelines.voice_swap import run_voice_swap_pipeline


def test_fp16_default_precision_and_qsettings_migration(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from videovoiceswap.ui.main_window import MainWindow

    # Default PerformanceConfig uses FP16 (enable_bf16=False) for 8x finer Whisper/DiT mantissa
    default_perf = PerformanceConfig()
    assert default_perf.enable_bf16 is False
    assert PerformanceConfig.from_dict({}).enable_bf16 is False

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert get_autocast_dtype(torch.device("cuda"), default_perf) == torch.float16
    assert (
        get_autocast_dtype(torch.device("cuda"), PerformanceConfig(enable_bf16=True))
        == torch.bfloat16
    )

    # One-time QSettings migration flips legacy v0.5 enable_bf16=True back to FP16
    ini_path = tmp_path / "legacy_prefs.ini"
    qs = QSettings(str(ini_path), QSettings.Format.IniFormat)
    qs.setValue("performance_config", PerformanceConfig(enable_bf16=True).to_dict())
    qs.sync()

    win1 = MainWindow(config=AppConfig(), settings=qs)
    qtbot.addWidget(win1)
    assert win1.config.performance.enable_bf16 is False
    win1.close()

    # Subsequent explicit user opt-in back to BF16 must be preserved across restarts
    qs.setValue("performance_config", PerformanceConfig(enable_bf16=True).to_dict())
    qs.sync()
    win2 = MainWindow(config=AppConfig(), settings=qs)
    qtbot.addWidget(win2)
    assert win2.config.performance.enable_bf16 is True
    win2.close()


def test_onnx_wrapper_supports_fp32_flag_and_natural_dialogue_preset() -> None:
    sig = inspect.signature(OnnxSessionWrapper.from_torch_model)
    assert "enable_fp16" in sig.parameters
    assert sig.parameters["enable_fp16"].default is True

    nat = QualityPreset.NATURAL_DIALOGUE.to_vc_params()
    assert nat.engine == VCEngine.SEED_VC_V1_SPEECH
    assert nat.f0_condition is False
    assert nat.diffusion_steps == 35
    assert nat.source_echo_rt60_threshold == pytest.approx(0.85)


def test_additive_stem_mixing_unity_loudness_and_clean_dialogue_skip_gate(qtbot: Any) -> None:
    from videovoiceswap.ui.tabs.final_mix_tab import FinalMixTab

    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    vocals = (0.35 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    music = (0.12 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)

    # 1. Clean dialogue (negligible background < -30 dB below vocals) -> auto-skipped, 0.00 dB delta!
    tiny_bg = np.full_like(vocals, 1e-4)
    out_clean, applied_clean = mix_stems_additive(vocals, tiny_bg, background_gain=1.0)
    assert applied_clean is False
    assert np.allclose(out_clean, vocals, atol=1e-6)

    # 2. Speech + music -> exact unity reconstruction (vocals + 1.0 * bg, 0.00 dB loudness loss!)
    out_music, applied_music = mix_stems_additive(vocals, music, background_gain=1.0)
    assert applied_music is True
    assert np.allclose(out_music, vocals + music, atol=1e-5)

    # 3. Default DemucsParams and FinalMixTab default to unity 100% additive background level
    assert DemucsParams().background_volume_ratio == pytest.approx(1.0)
    tab = FinalMixTab()
    qtbot.addWidget(tab)
    assert tab.demucs_slider.maximum() == 150
    assert tab.demucs_slider.value() == 100
    assert tab.get_demucs_params().background_volume_ratio == pytest.approx(1.0)


def test_partial_marker_preview_and_export_preserve_original_stereo(
    app_config: AppConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 16000
    n = sr * 2
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Distinct L and R channels in original stereo source
    src_l = (0.40 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    src_r = (0.20 * np.cos(2.0 * np.pi * 350.0 * t)).astype(np.float32)
    orig_stereo = np.stack([src_l, src_r], axis=1)
    src_path = save_audio(tmp_path / "orig_stereo.wav", orig_stereo, sr)

    # Mono swapped track (matches voice_swap.py mono output) with marker only at [0.5s, 1.0s]
    mono_swapped = np.full(n, 0.15, dtype=np.float32)
    swapped_path = save_audio(tmp_path / "swapped_mono.wav", mono_swapped, sr)

    # Preview must preserve stereo L != R outside [0.5s, 1.0s]
    prev = run_full_preview_pipeline(
        config=app_config,
        swapped_audio_path=swapped_path,
        rir_markers=[],
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=0,
        converted_voice_ranges=[(0.5, 1.0)],
        source_audio_path=src_path,
    )
    prev_arr, _ = load_audio(prev.preview_audio_path, mono=False)
    assert prev_arr.ndim == 2 and prev_arr.shape[1] == 2
    # Untouched region [1.2s..1.8s] keeps original distinct L/R stereo channels!
    assert np.allclose(
        prev_arr[int(1.2 * sr) : int(1.8 * sr)],
        orig_stereo[int(1.2 * sr) : int(1.8 * sr)],
        atol=1e-2,
    )

    # Export with Demucs DISABLED must ALSO preserve original stereo outside [0.5s, 1.0s]
    captured_wav: list[Path] = []

    def _fake_mux(_vid: Any, audio_p: Any, out_p: Any, audio_bitrate: str = "256k") -> Path:
        captured_wav.append(Path(audio_p))
        Path(out_p).write_bytes(b"fake_mp4")
        return Path(out_p)

    monkeypatch.setattr("videovoiceswap.pipelines.export.mux_audio_into_video", _fake_mux)
    fake_vid = tmp_path / "clip.mp4"
    fake_vid.write_bytes(b"fake_vid")

    run_final_export_pipeline(
        config=app_config,
        input_video_path=fake_vid,
        source_audio_path=src_path,
        swapped_audio_path=swapped_path,
        output_dir=tmp_path / "out",
        rir_markers=[],
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=0,
        demucs_params=DemucsParams(enabled=False),
        converted_voice_ranges=[(0.5, 1.0)],
    )
    assert len(captured_wav) == 1
    muxed_arr, _ = load_audio(captured_wav[0], mono=False)
    assert muxed_arr.ndim == 2 and muxed_arr.shape[1] == 2
    assert np.allclose(
        muxed_arr[int(1.2 * sr) : int(1.8 * sr)],
        orig_stereo[int(1.2 * sr) : int(1.8 * sr)],
        atol=1e-2,
    )


def test_global_f0_median_prevents_per_marker_pitch_drift(app_config: AppConfig) -> None:
    sr = 16000
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    src = (0.3 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
    src_path = save_audio(app_config.tmp_dir / "src_f0.wav", src, sr)
    tgt_path = save_audio(app_config.tmp_dir / "tgt_f0.wav", src[:sr], sr)

    class _TrackingF0Runner:
        def __init__(self) -> None:
            self.global_calls = 0
            self.received_overrides: list[float | None] = []

        def load(self, f0_condition: bool, progress_callback: Any = None) -> None:
            del f0_condition, progress_callback

        def estimate_source_f0_median(self, audio_np: np.ndarray, source_sr: int) -> float | None:
            del audio_np, source_sr
            self.global_calls += 1
            return 165.0

        def convert_segment(
            self,
            source_audio_np: np.ndarray,
            source_sr: int,
            target_path: str,
            params: VCParams,
            *,
            source_f0_median_override: float | None = None,
            progress_callback: Any = None,
            cancel_event: Any = None,
        ) -> tuple[int, np.ndarray]:
            del target_path, params, progress_callback, cancel_event
            self.received_overrides.append(source_f0_median_override)
            return source_sr, source_audio_np.copy()

    runner = _TrackingF0Runner()
    mm = ModelManager(app_config)
    run_voice_swap_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_path,
        target_voice_path=tgt_path,
        markers=[
            VoiceMarker(0.2, 1.0, "Turn 1"),
            VoiceMarker(1.5, 2.5, "Turn 2"),
            VoiceMarker(3.0, 3.8, "Turn 3"),
        ],
        params=VCParams(
            engine=VCEngine.SEED_VC_V1_SINGING,
            f0_condition=True,
            auto_f0_adjust=True,
            reduce_source_echo=False,
        ),
        vc_runner=runner,
    )
    assert runner.global_calls == 1
    assert runner.received_overrides == [165.0, 165.0, 165.0]


def test_select_vc_reference_prompt_18s_pause_aligned_and_faded() -> None:
    sr = 16000
    n = sr * 24
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Natural 0.25-amplitude speech throughout, with a clear pause at 17.5s..17.7s and a shout at 21s
    wav = (0.25 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    wav[int(17.5 * sr) : int(17.7 * sr)] = 0.0
    wav[int(21.0 * sr) : int(23.0 * sr)] = (
        0.95 * np.sin(2.0 * np.pi * 200.0 * t[: sr * 2])
    ).astype(np.float32)

    prompt = select_vc_reference_prompt(wav, sr, target_duration_s=18.0, fade_ms=15.0)
    dur_s = prompt.size / float(sr)
    # Must snap to the pause valley near 17.5..17.7s (NOT jump to the loud shout at 21s!)
    assert 17.4 <= dur_s <= 17.8
    assert float(np.max(np.abs(prompt))) < 0.35
    # Smooth micro-fades eliminate boundary clicks
    assert abs(float(prompt[0])) < 1e-4
    assert abs(float(prompt[-1])) < 1e-4


def test_dry_room_true_bypass_and_no_spurious_splits(app_config: AppConfig) -> None:
    assert is_dry_room(18.0, 0.17) is True
    assert drr_to_wet_mix(18.0, 0.17) == 0.0
    assert is_dry_room(6.0, 0.40) is False

    # Dry studio speech with DRR jitter between +16 and +22 dB must produce ZERO spurious splits
    times = np.arange(1.0, 20.0, 1.5, dtype=np.float32)
    active = np.ones(times.size, dtype=bool)
    rt60_dry = np.full_like(times, 0.18)
    drr_jitter = np.where(times < 10.0, 16.0, 22.0).astype(np.float32)
    assert detect_acoustic_change_points(times, rt60_dry, drr_jitter, active, duration_s=20.0) == []

    # Adaptive auto-RIR pipeline emits RirMode.DRY (0% wet) on truly dry studio audio
    sr = 16000
    sig = (0.25 * np.sin(2.0 * np.pi * 250.0 * np.arange(sr * 6) / sr)).astype(np.float32)
    src_p = save_audio(app_config.tmp_dir / "dry_studio.wav", sig, sr)

    class _DryMockS2R:
        window_s = 2.0

        def load(self, **_kw: Any) -> None:
            pass

        def estimate_rir_batch(
            self, segments: list[np.ndarray], _sr: int, **_kw: Any
        ) -> list[EstimatedRirResult]:
            rir = np.zeros(sr, dtype=np.float32)
            rir[0] = 1.0
            return [
                EstimatedRirResult(
                    rir_waveform=rir, sample_rate=sr, estimated_rt60=0.16, estimated_drr_db=19.0
                )
                for _ in segments
            ]

    mm = ModelManager(app_config)
    res = run_adaptive_auto_rir_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_p,
        default_room_dim=[4.0, 3.5, 2.6],
        acoustic_tracking=AcousticTrackingParams(enabled=True, auto_adapt_wet_mix=True),
        s2r_runner=_DryMockS2R(),  # type: ignore[arg-type]
    )
    assert len(res.markers) == 1
    assert res.markers[0].mode == RirMode.DRY
    assert res.markers[0].effects.rir_wet_mix == 0.0


def test_smart_target_cleanup_gate_skips_studio_clean_clips(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / float(sr)
    # Clean studio speech bursts with quiet pauses (> 40 dB SNR)
    clean = np.zeros_like(t)
    clean[int(0.5 * sr) : int(1.5 * sr)] = 0.4 * np.sin(2.0 * np.pi * 220.0 * t[:sr])
    clean[int(2.0 * sr) : int(2.8 * sr)] = 0.4 * np.sin(2.0 * np.pi * 260.0 * t[: int(0.8 * sr)])
    clean_p = save_audio(tmp_path / "clean_studio_target.wav", clean, sr)

    need_clean, _ = _needs_target_cleanup(clean_p)
    assert need_clean is False

    # Noisy clip (~10 dB SNR) must trigger cleanup
    rng = np.random.default_rng(42)
    noisy = clean + (rng.standard_normal(clean.size) * 0.08).astype(np.float32)
    noisy_p = save_audio(tmp_path / "noisy_target.wav", noisy, sr)
    need_noisy, _ = _needs_target_cleanup(noisy_p)
    assert need_noisy is True


def test_master_limiter_bit_exact_below_ceiling_and_stereo_linked_above() -> None:
    from videovoiceswap.audio.effects import apply_master_limiter

    sr = 16000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    # 1. Signal below -1 dBFS ceiling (0.891) must pass through bit-for-bit untouched
    quiet_st = np.stack(
        [0.40 * np.sin(2.0 * np.pi * 200.0 * t), 0.20 * np.cos(2.0 * np.pi * 350.0 * t)], axis=1
    ).astype(np.float32)
    out_quiet = apply_master_limiter(quiet_st, sr, ceiling_db=-1.0)
    assert np.array_equal(out_quiet, quiet_st)

    # 2. Hot stereo signal (> ceiling) must stay <= ceiling AND preserve exact L/R balance ratio
    hot_st = np.stack(
        [2.0 * np.sin(2.0 * np.pi * 200.0 * t), 1.0 * np.sin(2.0 * np.pi * 200.0 * t)], axis=1
    ).astype(np.float32)
    out_hot = apply_master_limiter(hot_st, sr, ceiling_db=-1.0)
    ceiling = float(10.0 ** (-1.0 / 20.0))
    assert float(np.max(np.abs(out_hot))) <= ceiling + 1e-4
    # Linked L/R gain reduction keeps L == 2 * R identically across all samples
    assert np.allclose(out_hot[:, 0], out_hot[:, 1] * 2.0, atol=1e-5)
