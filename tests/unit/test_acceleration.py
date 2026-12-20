"""Unit tests for hardware capability detection, quality presets, and acceleration config."""

from __future__ import annotations

import torch

from videovoiceswap.domain import InferenceBackend, PerformanceConfig, QualityPreset
from videovoiceswap.models.acceleration import (
    configure_torch_acceleration,
    detect_hardware_capabilities,
    get_autocast_dtype,
)


def test_quality_presets_provide_expected_defaults() -> None:
    hq = QualityPreset.HIGH_QUALITY.to_vc_params()
    assert hq.diffusion_steps == 35
    assert hq.match_source_loudness is True
    assert hq.reduce_source_echo is True

    studio = QualityPreset.STUDIO_SINGING.to_vc_params()
    assert list(QualityPreset)[0] == QualityPreset.STUDIO_SINGING
    assert studio.f0_condition is True
    assert studio.diffusion_steps == 35
    assert studio.auto_f0_adjust is True

    fast = QualityPreset.FAST_PREVIEW.to_vc_params()
    assert fast.diffusion_steps < hq.diffusion_steps


def test_performance_config_roundtrip() -> None:
    cfg = PerformanceConfig(
        backend=InferenceBackend.ONNX_TENSORRT,
        enable_tf32=True,
        enable_bf16=False,
        enable_batched_cfg=True,
        enable_bigvgan_cuda_kernel=True,
        cpu_threads=8,
    )
    restored = PerformanceConfig.from_dict(cfg.to_dict())
    assert restored == cfg


def test_hardware_detection_and_autocast_dtype() -> None:
    caps = detect_hardware_capabilities()
    assert isinstance(caps.gpu_name, str)
    assert caps.vram_total_gb >= 0.0

    perf = PerformanceConfig(enable_bf16=True)
    configure_torch_acceleration(perf)
    assert get_autocast_dtype(torch.device("cpu"), perf) == torch.float32


def test_trim_silence_strips_leading_and_trailing_dead_air() -> None:
    import numpy as np

    from videovoiceswap.models.seed_vc import _trim_silence

    sr = 16000
    tone = (0.3 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 1.0, sr))).astype(np.float32)
    padded = np.concatenate([np.zeros(sr, dtype=np.float32), tone, np.zeros(sr, dtype=np.float32)])
    trimmed = _trim_silence(padded, sr, top_db=38.0, pad_s=0.05)
    assert trimmed.size < padded.size
    assert abs(trimmed.size - sr) < int(0.2 * sr)
