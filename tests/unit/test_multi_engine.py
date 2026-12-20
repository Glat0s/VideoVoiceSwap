"""Unit and headless UI tests for multi-engine VC dispatch, presets, and BS-RoFormer separation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from videovoiceswap.audio.io import save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain import (
    DemucsParams,
    QualityPreset,
    SeparatorEngine,
    VCEngine,
    VCParams,
    VoiceMarker,
)
from videovoiceswap.models.manager import ModelManager
from videovoiceswap.pipelines.voice_swap import run_voice_swap_pipeline


def test_all_quality_presets_and_vc_engine_roundtrip() -> None:
    pro = QualityPreset.PRO_SINGING.to_vc_params()
    assert pro.engine == VCEngine.YINGMUSIC_SVC
    assert pro.isolate_vocals_before_vc is True
    assert pro.f0_condition is True

    hq = QualityPreset.HIGH_QUALITY.to_vc_params()
    assert hq.engine == VCEngine.SEED_VC_V2
    assert hq.diffusion_steps == 35

    vevo = QualityPreset.UNIFIED_VEVO2.to_vc_params()
    assert vevo.engine == VCEngine.VEVO2_FM
    assert vevo.f0_condition is True

    # Roundtrip serialization
    custom = VCParams(
        engine=VCEngine.SEED_VC_V2,
        convert_style=True,
        intelligibility_cfg_rate=0.55,
        isolate_vocals_before_vc=True,
        diffusion_steps=40,
    )
    restored = VCParams.from_dict(custom.to_dict())
    assert restored == custom

    # Legacy project without `engine` key falls back to Seed-VC v1 speech/singing based on f0_condition
    legacy_f0 = VCParams.from_dict({"diffusion_steps": 30, "f0_condition": True})
    assert legacy_f0.resolved_engine() == VCEngine.SEED_VC_V1_SINGING

    legacy_speech = VCParams.from_dict({"diffusion_steps": 25, "f0_condition": False})
    assert legacy_speech.resolved_engine() == VCEngine.SEED_VC_V1_SPEECH

    # DemucsParams separator roundtrip + legacy default
    dp = DemucsParams(enabled=True, background_volume_ratio=0.5, separator=SeparatorEngine.DEMUCS)
    assert DemucsParams.from_dict(dp.to_dict()) == dp
    assert DemucsParams.from_dict({"enabled": True}).separator == SeparatorEngine.BS_ROFORMER


def test_voice_swap_pipeline_dispatches_all_engines_and_caches_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 24000
    src_wav = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 1.0, sr))).astype(np.float32)
    src_path = save_audio(tmp_path / "src.wav", src_wav, sr)
    ref_path = save_audio(tmp_path / "ref.wav", src_wav, sr)

    cfg = AppConfig()
    cfg.ensure_dirs()
    mm = ModelManager(cfg)

    created: list[str] = []

    class _FakeRunner:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.loaded_with: list[Any] = []
            self.unloaded = False

        def load(self, *args: Any, **kwargs: Any) -> None:
            self.loaded_with.append((args, kwargs))

        def convert_segment(
            self,
            source_wav: np.ndarray,
            source_sr: int,
            target_audio_path: str,
            params: VCParams,
            **kwargs: Any,
        ) -> tuple[int, np.ndarray]:
            return source_sr, (source_wav * 0.9).astype(np.float32)

        def unload(self) -> None:
            self.unloaded = True

    def _fake_create(engine: VCEngine, _cfg: AppConfig) -> _FakeRunner:
        created.append(engine.value)
        return _FakeRunner(engine.value)

    sep_calls: list[SeparatorEngine] = []

    def _fake_sep(
        source_audio_path: Path | str,
        *,
        output_vocals_path: Path | str | None = None,
        output_background_path: Path | str | None = None,
        separator: SeparatorEngine = SeparatorEngine.BS_ROFORMER,
        **kwargs: Any,
    ) -> tuple[Path | None, Path | None]:
        sep_calls.append(separator)
        v_p = save_audio(output_vocals_path, src_wav, sr) if output_vocals_path else None
        b_p = (
            save_audio(output_background_path, src_wav * 0.1, sr)
            if output_background_path
            else None
        )
        return v_p, b_p

    monkeypatch.setattr("videovoiceswap.pipelines.voice_swap._create_vc_runner", _fake_create)
    monkeypatch.setattr(
        "videovoiceswap.pipelines.voice_swap.separate_vocals_and_background", _fake_sep
    )

    marker = [VoiceMarker(0.0, 1.0, "Full")]

    # 1. YingMusic-SVC + pre-VC BS-RoFormer vocal isolation
    res_ym = run_voice_swap_pipeline(
        config=cfg,
        model_manager=mm,
        source_audio_path=src_path,
        target_voice_path=ref_path,
        markers=marker,
        params=VCParams(
            engine=VCEngine.YINGMUSIC_SVC,
            isolate_vocals_before_vc=True,
            reduce_source_echo=False,
        ),
    )
    assert created[-1] == VCEngine.YINGMUSIC_SVC.value
    assert sep_calls == [SeparatorEngine.BS_ROFORMER]
    assert res_ym.separated_background_path is not None
    assert res_ym.separated_background_path.exists()
    assert mm.get("yingmusic_svc") is not None

    # 2. Switch to Vevo2 FM -> should unload yingmusic_svc cleanly!
    res_vv = run_voice_swap_pipeline(
        config=cfg,
        model_manager=mm,
        source_audio_path=src_path,
        target_voice_path=ref_path,
        markers=marker,
        params=VCParams(engine=VCEngine.VEVO2_FM, reduce_source_echo=False),
    )
    assert created[-1] == VCEngine.VEVO2_FM.value
    assert mm.get("yingmusic_svc") is None
    assert mm.get("vevo2_fm") is not None
    assert res_vv.separated_background_path is None


def test_swap_tab_and_final_mix_tab_engine_controls(qtbot: Any) -> None:
    from videovoiceswap.ui.tabs.final_mix_tab import FinalMixTab
    from videovoiceswap.ui.tabs.swap_tab import SwapTab

    swap = SwapTab(pyannote_available=False)
    qtbot.addWidget(swap)
    swap.sub_tabs.setCurrentIndex(2)
    swap.show()

    # Default is Seed-VC v1 Singing (44.1 kHz F0) -> pitch shift & auto F0 enabled, v2 AR hidden
    assert swap.get_vc_params().engine == VCEngine.SEED_VC_V1_SINGING
    assert swap.get_vc_params().f0_condition is True
    assert swap.pitch_slider.isEnabled() is True
    assert swap.convert_style_cb.isVisible() is False

    # Switch to Seed-VC v2.0 -> AR style & intelligibility visible, pitch shift disabled
    swap.set_vc_params(QualityPreset.HIGH_QUALITY.to_vc_params())
    assert swap.get_vc_params().engine == VCEngine.SEED_VC_V2
    assert swap.convert_style_cb.isVisible() is True
    assert swap.intelligibility_slider.isVisible() is True
    assert swap.pitch_slider.isEnabled() is False

    # Switch to YingMusic-SVC -> AR controls hidden, pitch shift & auto F0 enabled
    swap.set_vc_params(QualityPreset.PRO_SINGING.to_vc_params())
    params = swap.get_vc_params()
    assert params.engine == VCEngine.YINGMUSIC_SVC
    assert params.isolate_vocals_before_vc is True
    assert swap.convert_style_cb.isVisible() is False
    assert swap.pitch_slider.isEnabled() is True

    # Switch to Vevo2 -> F0 pitch enabled
    swap.set_vc_params(QualityPreset.UNIFIED_VEVO2.to_vc_params())
    assert swap.get_vc_params().engine == VCEngine.VEVO2_FM
    assert swap.pitch_slider.isEnabled() is True

    # FinalMixTab separator selection
    mix = FinalMixTab()
    qtbot.addWidget(mix)
    assert mix.get_demucs_params().separator == SeparatorEngine.BS_ROFORMER
    mix.set_demucs_params(
        DemucsParams(enabled=True, background_volume_ratio=0.35, separator=SeparatorEngine.DEMUCS)
    )
    dp = mix.get_demucs_params()
    assert dp.separator == SeparatorEngine.DEMUCS
    assert dp.background_volume_ratio == pytest.approx(0.35)
    mix.demucs_cb.setChecked(False)
    assert mix.separator_combo.isEnabled() is False


def test_vevo2_multi_chunk_overlap_add_preserves_full_duration(tmp_path: Path) -> None:
    """Regression test: Vevo2 FM must stitch all chunks (not discard prior chunks)."""
    import torch

    from videovoiceswap.models.vevo2 import Vevo2FMRunner, _Vevo2TargetCache

    sr = 24000
    dur_s = 65.0
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    src = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    ref_p = save_audio(tmp_path / "ref.wav", src[: sr * 4], sr)

    class _DummyFMT:
        do_resampling = False

        def cond_emb(self, codes: torch.Tensor) -> torch.Tensor:
            return torch.ones((1, codes.shape[1], 16), dtype=torch.float32)

        def reverse_diffusion(
            self, cond: torch.Tensor, prompt: torch.Tensor, **kwargs: Any
        ) -> torch.Tensor:
            target_len = cond.shape[1] - prompt.shape[1]
            return torch.ones((1, target_len, 16), dtype=torch.float32)

    class _DummyVocoder:
        def __call__(self, mel: torch.Tensor) -> torch.Tensor:
            # 1 mel frame = 480 samples at 24 kHz; emit constant non-zero waveform
            n_samples = mel.shape[2] * 480
            return torch.full((1, 1, n_samples), 0.35, dtype=torch.float32)

    runner = Vevo2FMRunner(AppConfig(), device=torch.device("cpu"))
    runner.bundle = {
        "fmt_model": _DummyFMT(),
        "vocoder_model": _DummyVocoder(),
        "autocast_dtype": torch.float32,
        "backend_state": runner.config.performance.backend,
    }
    runner._prepare_target = lambda _p: _Vevo2TargetCache(  # type: ignore[method-assign]
        target_key=("ref", 0, 0),
        timbre_ref_codecs=torch.zeros((1, 50), dtype=torch.long),
        timbre_ref_mels=torch.zeros((1, 50, 16), dtype=torch.float32),
        ref_f0_median=None,
    )
    runner._extract_coco_codec = (  # type: ignore[method-assign]
        lambda wav24k, _wav16k, **_kw: torch.zeros(
            (1, max(4, len(wav24k) // 480)), dtype=torch.long
        )
    )

    out_sr, out_wav = runner.convert_segment(
        src,
        sr,
        str(ref_p),
        VCParams(engine=VCEngine.VEVO2_FM, auto_f0_adjust=False, diffusion_steps=4),
    )
    assert out_sr == sr
    assert out_wav.shape == src.shape
    # Verify non-zero audio throughout beginning, middle, and end (all 3 chunks present!)
    for sec in (2, 20, 35, 55, 62):
        chunk_rms = float(np.sqrt(np.mean(out_wav[sec * sr : (sec + 2) * sr] ** 2)))
        assert chunk_rms > 0.25, f"Vevo2 output silent at {sec}s (rms={chunk_rms})"


def test_main_window_step1_rerun_resets_player_and_downstream_state(
    qtbot: Any, tmp_path: Path
) -> None:
    """Regression test: going back to Step 1 and re-running resets player & Step 2/3 cleanly."""
    from videovoiceswap.audio.waveform import compute_waveform_envelope
    from videovoiceswap.domain import RirMarker
    from videovoiceswap.pipelines.voice_swap import VoiceSwapResult
    from videovoiceswap.ui.main_window import MainWindow

    sr = 16000
    wav1 = np.full(sr, 0.2, dtype=np.float32)
    wav2 = np.full(sr, 0.4, dtype=np.float32)
    p1 = save_audio(tmp_path / "run1_swapped.wav", wav1, sr)
    p2 = save_audio(tmp_path / "run2_swapped.wav", wav2, sr)
    prev1 = save_audio(tmp_path / "prev1.wav", wav1, sr)

    win = MainWindow(config=AppConfig())
    qtbot.addWidget(win)

    env1 = compute_waveform_envelope(wav1, sr)
    win._on_voice_swap_done(VoiceSwapResult(p1, sr, 1.0, env1, None))
    win.player._active_track = "swapped"
    win.final_preview_audio_path = prev1
    win.final_mix_markers = [RirMarker(0.0, 1.0)]
    win.last_exported_video_path = tmp_path / "old_out.mp4"

    # Now simulate going back to Step 1, picking another model, and finishing a 2nd swap
    env2 = compute_waveform_envelope(wav2, sr)
    win._on_voice_swap_done(VoiceSwapResult(p2, sr, 1.0, env2, None))

    assert win.swapped_audio_path == p2
    assert win.player.get_track_path("swapped") == p2
    assert win.player._active_track is None
    assert win.final_preview_audio_path is None
    assert win.final_mix_markers == []
    assert win.last_exported_video_path is None
    assert not p1.exists()
    assert not prev1.exists()
    win.close()
