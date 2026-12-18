"""Integration tests for pipelines using mocked ML runners (CPU, zero downloads)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from videovoiceswap.audio.io import load_audio, save_audio
from videovoiceswap.config import AppConfig
from videovoiceswap.domain import RirMarker, RirMode, SimulatedRirParams, VCParams, VoiceMarker
from videovoiceswap.models.manager import ModelManager
from videovoiceswap.models.speech2rir import EstimatedRirResult
from videovoiceswap.pipelines import (
    build_segment_bounds,
    render_segment_preview,
    run_auto_rir_pipeline,
    run_full_preview_pipeline,
    run_voice_swap_pipeline,
)


class _FakeSeedVCRunner:
    def load(self, f0_condition: bool, progress_callback: Any = None) -> None:
        if progress_callback:
            progress_callback(100, "Fake VC loaded")

    def convert_segment(
        self,
        source_audio_np: np.ndarray,
        source_sr: int,
        target_path: str,
        params: VCParams,
        progress_callback: Any = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[int, np.ndarray]:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Cancelled")
        if progress_callback:
            progress_callback(100, "Converted")
        # Return inverted waveform so we can verify replacement occurred
        return source_sr, (-source_audio_np).astype(np.float32)


class _FakeS2RRunner:
    def load(self, progress_callback: Any = None, log_callback: Any = None) -> None:
        if progress_callback:
            progress_callback(100, "Fake S2R loaded")

    def estimate_rir_batch(
        self,
        segments: list[np.ndarray],
        input_sr: int,
        progress_callback: Any = None,
    ) -> list[EstimatedRirResult]:
        rir = np.zeros(800, dtype=np.float32)
        rir[0] = 1.0
        rir[100] = 0.25
        return [
            EstimatedRirResult(rir_waveform=rir, sample_rate=16000, estimated_rt60=0.45)
            for _ in segments
        ]


def test_build_segment_bounds_fixed_and_scene_cuts() -> None:
    fixed = build_segment_bounds(45.0, segment_duration_s=20.0)
    assert fixed == [(0.0, 20.0), (20.0, 40.0), (40.0, 45.0)]

    scenes = build_segment_bounds(30.0, scene_cuts_s=[5.0, 18.5], use_scene_cuts=True)
    assert scenes == [(0.0, 5.0), (5.0, 18.5), (18.5, 30.0)]


def test_voice_swap_pipeline_end_to_end_and_cancel(
    app_config: AppConfig,
    sine_audio_16k: tuple[np.ndarray, int],
) -> None:
    wave, sr = sine_audio_16k
    src_path = save_audio(app_config.tmp_dir / "src.wav", wave, sr)
    tgt_path = save_audio(app_config.tmp_dir / "tgt.wav", wave[:sr], sr)
    mm = ModelManager(app_config)

    res = run_voice_swap_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_path,
        target_voice_path=tgt_path,
        markers=[VoiceMarker(0.5, 1.5, "Manual")],
        params=VCParams(reduce_source_echo=False),
        vc_runner=_FakeSeedVCRunner(),  # type: ignore[arg-type]
    )
    assert res.swapped_audio_path.exists()
    out_wave, out_sr = load_audio(res.swapped_audio_path, mono=True)
    assert out_sr == sr
    assert out_wave.shape == wave.shape
    # Center of swapped segment should be inverted
    assert out_wave[sr] == pytest.approx(-wave[sr], abs=1e-4)

    # Verify cooperative cancellation raises InterruptedError
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        run_voice_swap_pipeline(
            config=app_config,
            model_manager=mm,
            source_audio_path=src_path,
            target_voice_path=tgt_path,
            markers=[VoiceMarker(0.5, 1.5, "Manual")],
            params=VCParams(reduce_source_echo=False),
            vc_runner=_FakeSeedVCRunner(),  # type: ignore[arg-type]
            cancel_event=cancel,
        )


def test_auto_rir_and_full_preview_pipeline(
    app_config: AppConfig,
    sine_audio_16k: tuple[np.ndarray, int],
) -> None:
    wave, sr = sine_audio_16k
    src_path = save_audio(app_config.tmp_dir / "src.wav", wave, sr)
    mm = ModelManager(app_config)

    markers = run_auto_rir_pipeline(
        config=app_config,
        model_manager=mm,
        source_audio_path=src_path,
        default_room_dim=[6.0, 4.0, 2.8],
        scene_cuts_s=[1.0],
        use_scene_cuts=True,
        s2r_runner=_FakeS2RRunner(),  # type: ignore[arg-type]
    )
    assert len(markers) == 2
    assert all(m.mode == RirMode.SPEECH2RIR for m in markers)
    assert all(m.estimated_rt60 == pytest.approx(0.45) for m in markers)
    assert all(m.s2r_rir_path and Path(m.s2r_rir_path).exists() for m in markers)

    # Preview must actually apply Auto-S2R markers (fixing legacy placeholder bug)
    preview = run_full_preview_pipeline(
        config=app_config,
        swapped_audio_path=src_path,
        rir_markers=markers,
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=30,
    )
    assert preview.preview_audio_path.exists()
    assert len(preview.active_markers) == 2

    seg_clip = render_segment_preview(
        config=app_config,
        swapped_audio_path=src_path,
        marker=RirMarker(0.0, 1.0, mode=RirMode.SIMULATED, simulated_rir=SimulatedRirParams(0.4)),
        segment_index=0,
    )
    assert seg_clip.exists()
