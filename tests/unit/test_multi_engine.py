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

    # Default is Seed-VC v2.0 -> AR style & intelligibility visible, pitch shift disabled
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
