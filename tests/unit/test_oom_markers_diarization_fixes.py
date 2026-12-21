"""Regression tests for bounded-VRAM RT60, fast marker application, partial masking & diarization."""

from __future__ import annotations

import importlib.util
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent

from videovoiceswap.audio.effects import apply_master_limiter
from videovoiceswap.audio.io import load_audio, save_audio
from videovoiceswap.audio.stitching import (
    is_partial_coverage,
    mask_audio_to_ranges,
    merge_time_ranges,
)
from videovoiceswap.audio.waveform import compute_waveform_envelope
from videovoiceswap.config import AppConfig
from videovoiceswap.domain import (
    AcousticsMode,
    RirMarker,
    RirMode,
    SimulatedRirParams,
    VCParams,
    VoiceMarker,
)
from videovoiceswap.models.diarization import consolidate_speaker_clusters
from videovoiceswap.models.manager import ModelManager
from videovoiceswap.models.rt60 import fast_blind_rt60_subband_frames
from videovoiceswap.pipelines.preview import run_full_preview_pipeline
from videovoiceswap.pipelines.voice_swap import run_voice_swap_pipeline
from videovoiceswap.ui.main_window import MainWindow
from videovoiceswap.ui.tabs.rir_tab import RirTab


def _make_reverberant_speech_like(
    duration_s: float, sr: int = 16000, rt60_s: float = 0.7
) -> np.ndarray:
    """Create broadband speech-like bursts convolved with an exponential room decay."""
    rng = np.random.default_rng(42)
    n = int(round(duration_s * sr))
    dry = np.zeros(n, dtype=np.float32)
    cursor = int(0.3 * sr)
    while cursor < n - int(0.8 * sr):
        burst_len = int(0.18 * sr)
        dry[cursor : cursor + burst_len] = rng.standard_normal(burst_len).astype(np.float32) * 0.4
        cursor += int(0.75 * sr)
    rir_len = int(round(rt60_s * 1.4 * sr))
    t_rir = np.arange(rir_len, dtype=np.float32) / float(sr)
    rir = rng.standard_normal(rir_len).astype(np.float32) * np.exp(-6.907755 * t_rir / rt60_s)
    rir[0] = 1.0
    wet = np.convolve(dry, rir, mode="full")[:n]
    peak = float(np.max(np.abs(wet)))
    return (wet / max(peak, 1e-6) * 0.7).astype(np.float32)


def test_rt60_subband_chunking_matches_single_block_and_bounds_memory() -> None:
    sr = 16000
    sig = _make_reverberant_speech_like(12.0, sr=sr, rt60_s=0.75)

    # 1. GPU/CPU frame chunking must match unchunked exactly
    t1, rt1, rms1, c1, sb1, e1 = fast_blind_rt60_subband_frames(
        sig, fs=sr, hop_s=0.05, chunk_frames=32, time_block_s=60.0
    )
    t2, rt2, rms2, c2, sb2, e2 = fast_blind_rt60_subband_frames(
        sig, fs=sr, hop_s=0.05, chunk_frames=4096, time_block_s=60.0
    )
    assert c1 == c2
    assert np.allclose(t1, t2)
    assert np.allclose(rms1, rms2, atol=1e-5)
    assert np.allclose(e1, e2, rtol=1e-4, atol=1e-5)
    valid = np.isfinite(rt1) & np.isfinite(rt2)
    assert np.any(valid)
    assert np.allclose(rt1[valid], rt2[valid], rtol=1e-4, atol=1e-4)
    assert np.allclose(
        np.nan_to_num(sb1, nan=-1.0), np.nan_to_num(sb2, nan=-1.0), rtol=1e-4, atol=1e-4
    )

    # 2. Multi-time-block mode (used for >120s videos) preserves frame count and median RT60
    t_blk, rt_blk, rms_blk, _, _, _ = fast_blind_rt60_subband_frames(
        sig, fs=sr, hop_s=0.05, chunk_frames=64, time_block_s=4.0
    )
    assert t_blk.shape == t1.shape
    assert rms_blk.shape == rms1.shape
    med_single = float(np.nanmedian(rt1))
    med_multi = float(np.nanmedian(rt_blk))
    assert abs(med_single - med_multi) < 0.12


def test_diarization_preserves_real_supporting_speaker_on_long_video() -> None:
    """On a 90-min video, a supporting speaker with 25s (<2% share) must NOT be pruned."""
    rng = np.random.default_rng(7)
    emb_main = np.zeros(64, dtype=np.float64)
    emb_main[:32] = 1.0
    emb_support = np.zeros(64, dtype=np.float64)
    emb_support[32:] = 1.0
    emb_noise = rng.standard_normal(64)

    # Main speaker: 3,200s total; supporting speaker: 25s (< 0.8% share!); noise blip: 1.0s
    raw_segments = {
        "SPEAKER_00": [(float(i * 40), float(i * 40 + 32)) for i in range(100)],
        "SPEAKER_01": [(4100.0, 4112.0), (4200.0, 4213.0)],
        "SPEAKER_02": [(4300.0, 4301.0)],
    }
    embeddings = {
        "SPEAKER_00": emb_main,
        "SPEAKER_01": emb_support,
        "SPEAKER_02": emb_noise,
    }
    consolidated = consolidate_speaker_clusters(raw_segments, embeddings)
    assert list(consolidated.keys()) == ["SPEAKER_00", "SPEAKER_01"]
    sup_dur = sum(e - s for s, e in consolidated["SPEAKER_01"])
    assert sup_dur == pytest.approx(25.0, abs=0.1)


def test_partial_marker_masking_leaves_unswapped_audio_pristine(
    app_config: AppConfig, tmp_path: Path
) -> None:
    sr = 16000
    t = np.arange(sr * 5, dtype=np.float32) / float(sr)
    orig = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    proc = (0.25 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)

    assert is_partial_coverage([(1.5, 3.0)], 5.0) is True
    assert is_partial_coverage([(0.0, 4.9)], 5.0) is False
    assert merge_time_ranges([(1.0, 2.5), (2.2, 3.5), (4.0, 4.5)]) == [(1.0, 3.5), (4.0, 4.5)]

    masked = mask_audio_to_ranges(proc, orig, sr, [(1.5, 3.0)], crossfade_ms=25.0)
    # Untouched sections [0..1.4s] and [3.1..5.0s] remain bit-for-bit identical to original
    assert np.allclose(masked[: int(1.4 * sr)], orig[: int(1.4 * sr)], atol=1e-6)
    assert np.allclose(masked[int(3.1 * sr) :], orig[int(3.1 * sr) :], atol=1e-6)
    # Interior of swapped marker [1.6..2.9s] matches processed audio
    assert np.allclose(
        masked[int(1.6 * sr) : int(2.9 * sr)], proc[int(1.6 * sr) : int(2.9 * sr)], atol=1e-6
    )

    # Preview pipeline respects converted_voice_ranges so untouched speakers get zero added reverb
    swp_path = save_audio(tmp_path / "swp.wav", orig, sr)
    rir_marker = RirMarker(
        start_s=0.0,
        end_s=5.0,
        mode=RirMode.SIMULATED,
        simulated_rir=SimulatedRirParams(rt60=0.8, room_dim=[8.0, 6.0, 3.2]),
    )
    prev = run_full_preview_pipeline(
        config=app_config,
        swapped_audio_path=swp_path,
        rir_markers=[rir_marker],
        use_global_s2r=False,
        global_s2r_rir_path=None,
        global_s2r_wet_mix_pct=30,
        converted_voice_ranges=[(1.5, 3.0)],
    )
    out_wav, _ = load_audio(prev.preview_audio_path, mono=True)
    dry_ref = apply_master_limiter(orig, sr, ceiling_db=-1.0)
    # Untouched lead section [0.0..1.3s] matches dry reference identically (zero double reverb!),
    # while the converted interior [1.7..2.8s] carries the simulated room reverb tail.
    assert np.allclose(out_wav[: int(1.3 * sr)], dry_ref[: int(1.3 * sr)], atol=1e-3)
    assert not np.allclose(
        out_wav[int(1.7 * sr) : int(2.8 * sr)], dry_ref[int(1.7 * sr) : int(2.8 * sr)], atol=5e-3
    )


class _CountingVCRunner:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def load(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def convert_segment(
        self,
        seg_audio: np.ndarray,
        sr: int,
        _target: str,
        _params: VCParams,
        **_kwargs: Any,
    ) -> tuple[int, np.ndarray]:
        self.calls.append(int(seg_audio.shape[0]))
        return sr, seg_audio.copy()


def test_voice_swap_coalesces_overlapping_markers_and_records_ranges(
    app_config: AppConfig, tmp_path: Path
) -> None:
    sr = 16000
    wav = np.zeros(sr * 6, dtype=np.float32)
    src_path = save_audio(tmp_path / "src.wav", wav, sr)
    tgt_path = save_audio(tmp_path / "tgt.wav", wav[: sr * 2], sr)

    runner = _CountingVCRunner()
    res = run_voice_swap_pipeline(
        config=app_config,
        model_manager=ModelManager(app_config),
        source_audio_path=src_path,
        target_voice_path=tgt_path,
        markers=[
            VoiceMarker(start_s=1.0, end_s=2.5, label="Manual"),
            VoiceMarker(start_s=2.0, end_s=3.5, label="Speaker: SPEAKER_00"),
        ],
        params=VCParams(reduce_source_echo=False, match_source_loudness=False),
        vc_runner=runner,
    )
    assert len(runner.calls) == 1
    assert res.used_isolated_vocals is False
    assert res.converted_ranges == ((1.0, 3.5),)


def test_apply_1000_speaker_markers_is_fast_and_replaces_full_audio(qtbot: Any) -> None:
    win = MainWindow(config=AppConfig())
    qtbot.addWidget(win)
    win.source_audio_duration_s = 6000.0
    win.swap_tab.waveform.duration_sec = 6000.0
    win.voice_markers = [
        VoiceMarker(start_s=0.0, end_s=6000.0, label="Full Audio"),
        VoiceMarker(start_s=5.0, end_s=8.0, label="Speaker: SPEAKER_00"),
        VoiceMarker(start_s=10.0, end_s=12.0, label="Manual"),
    ]
    # 1,000 speaker turns (representative of a 90-min dialogue video)
    turns_1000 = [(float(i * 5 + 1), float(i * 5 + 3)) for i in range(1000)]
    win.diarization_results = {"SPEAKER_01": turns_1000}

    t0 = time.perf_counter()
    win.apply_multiple_speaker_markers(["SPEAKER_01"])
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.0  # Must complete rapidly without GUI freeze!
    # "Full Audio" and previous "Speaker: SPEAKER_00" were cleanly replaced; "Manual" preserved
    labels = {m.label for m in win.voice_markers}
    assert "Full Audio" not in labels
    assert "Speaker: SPEAKER_00" not in labels
    assert "Manual" in labels
    assert "Speaker: SPEAKER_01" in labels
    assert len(win.voice_markers) == 1001
    win.close()


def test_waveform_marker_click_preserves_selection_and_rir_tab_drag_respects_mode(
    qtbot: Any,
) -> None:
    win = MainWindow(config=AppConfig())
    qtbot.addWidget(win)
    sr = 8000
    env = compute_waveform_envelope(np.zeros(sr * 20, dtype=np.float32), sr)
    win.swap_tab.waveform.load_envelope(env)
    win.swap_tab.waveform.resize(400, 100)
    win.voice_markers = [VoiceMarker(start_s=4.0, end_s=10.0, label="Speaker: SPEAKER_00")]
    win.swap_tab.refresh_markers(win.voice_markers)

    # Simulate clicking inside the [4s..10s] marker on the 400px waveform (x=140px -> t=7.0s)
    pt = QPointF(140.0, 50.0)
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        pt,
        pt,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        pt,
        pt,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    win.swap_tab.waveform.mousePressEvent(press)
    win.swap_tab.waveform.mouseReleaseEvent(release)
    s, e = win.swap_tab.waveform.get_current_selection()
    assert s == pytest.approx(4.0, abs=0.05)
    assert e == pytest.approx(10.0, abs=0.05)

    # RirTab drag selection must NOT add manual RIR markers when in Easy Auto mode
    rir_tab = RirTab(s2r_available=True, scenedetect_available=True)
    qtbot.addWidget(rir_tab)
    manual_emits: list[bool] = []
    rir_tab.addManualRirMarkerRequested.connect(lambda: manual_emits.append(True))

    rir_tab.set_acoustics_mode(AcousticsMode.AUTO_ADAPTIVE)
    rir_tab.waveform.selectionFinalized.emit(1.0, 3.0)
    assert manual_emits == []

    rir_tab.set_acoustics_mode(AcousticsMode.MANUAL)
    rir_tab.waveform.selectionFinalized.emit(1.0, 3.0)
    assert manual_emits == [True]
    win.close()


def test_vevo2_melspec_handles_tiny_inputs_without_reflect_pad_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(AppConfig().app_root))
    if importlib.util.find_spec("librosa") is None:
        fake_librosa = types.ModuleType("librosa")
        fake_filters = types.ModuleType("librosa.filters")

        def _fake_mel(*, sr: int, n_fft: int, n_mels: int, **_kw: Any) -> np.ndarray:
            del sr
            return np.ones((n_mels, n_fft // 2 + 1), dtype=np.float32) / float(n_fft // 2 + 1)

        fake_filters.mel = _fake_mel  # type: ignore[attr-defined]
        fake_librosa.filters = fake_filters  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "librosa", fake_librosa)
        monkeypatch.setitem(sys.modules, "librosa.filters", fake_filters)

    from modules.vevo2.melspec import MelSpectrogram

    mel_mod = MelSpectrogram(
        n_fft=1920,
        num_mels=128,
        sampling_rate=24000,
        hop_size=480,
        win_size=1920,
        fmin=0,
        fmax=12000,
    )
    out = mel_mod(torch.zeros((1, 256), dtype=torch.float32))
    assert out.ndim == 3
    assert out.shape[1] == 128
    assert torch.all(torch.isfinite(out))


def test_waveform_edge_snap_to_zero_and_end_and_ruler_scrub(qtbot: Any) -> None:
    from PySide6.QtGui import QColor

    from videovoiceswap.ui.widgets.waveform import VisualMarker, WaveformWidget

    wf = WaveformWidget()
    qtbot.addWidget(wf)
    sr = 8000
    wf.load_envelope(compute_waveform_envelope(np.zeros(sr * 20, dtype=np.float32), sr))
    wf.resize(400, 100)
    # Park playback cursor right at 0.0s AND have a full-audio marker present (worst-case for 0.0s drag)
    wf.set_playback_cursor(0.0)
    wf.set_visual_markers(
        [
            VisualMarker(
                start_s=0.0, end_s=20.0, color=QColor(59, 130, 246, 60), label="Full Audio (Auto)"
            )
        ]
    )

    finalized: list[tuple[float, float]] = []
    wf.selectionFinalized.connect(lambda a, b: finalized.append((a, b)))

    def _mouse(evt_type: QMouseEvent.Type, x: float, y: float, held: bool) -> QMouseEvent:
        pt = QPointF(x, y)
        return QMouseEvent(
            evt_type,
            pt,
            pt,
            Qt.MouseButton.LeftButton
            if evt_type != QMouseEvent.Type.MouseMove
            else Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton if held else Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )

    # 1. Hover near left edge snaps visual hover indicator straight to 0.0s
    wf.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, 6.0, 55.0, held=False))
    assert wf.hover_time_s == 0.0

    # 2. Drag starting at x=8px (within 14px left-edge magnetic snap) -> x=120px (6.0s)
    #    Must start at exact 0.0s and NOT get hijacked by the playback cursor parked at 0.0s!
    wf.mousePressEvent(_mouse(QMouseEvent.Type.MouseButtonPress, 8.0, 55.0, held=True))
    wf.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, 40.0, 55.0, held=True))
    wf.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, 120.0, 55.0, held=True))
    wf.mouseReleaseEvent(_mouse(QMouseEvent.Type.MouseButtonRelease, 120.0, 55.0, held=False))
    s, e = wf.get_current_selection()
    assert s == 0.0
    assert e == pytest.approx(6.0, abs=0.05)
    assert finalized[-1][0] == 0.0

    # 3. Drag ending near right edge (x=394px on 400px widget) snaps cleanly to duration_sec (20.0s)
    wf.mousePressEvent(_mouse(QMouseEvent.Type.MouseButtonPress, 200.0, 55.0, held=True))
    wf.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, 394.0, 55.0, held=True))
    wf.mouseReleaseEvent(_mouse(QMouseEvent.Type.MouseButtonRelease, 394.0, 55.0, held=False))
    s2, e2 = wf.get_current_selection()
    assert s2 == pytest.approx(10.0, abs=0.05)
    assert e2 == 20.0

    # 4. Dragging inside the top timecode ruler (y <= 24) scrubs the playback cursor without selecting
    wf.clear_selection()
    wf.mousePressEvent(_mouse(QMouseEvent.Type.MouseButtonPress, 20.0, 10.0, held=True))
    wf.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, 100.0, 10.0, held=True))
    wf.mouseReleaseEvent(_mouse(QMouseEvent.Type.MouseButtonRelease, 100.0, 10.0, held=False))
    assert wf.playback_cursor_pos_sec == pytest.approx(5.0, abs=0.05)
    assert wf.get_current_selection() == (None, None)


def test_portable_installers_and_platform_requirements_integrity() -> None:
    import videovoiceswap

    root = AppConfig().app_root
    assert videovoiceswap.__version__ == "0.5.0"

    expected_files = [
        root / ".gitattributes",
        root / "scripts" / "Start_Portable.bat",
        root / "scripts" / "start_portable_linux.sh",
        root / "scripts" / "start_portable_mac.sh",
        root / "Start.bat",
        root / "start_linux.sh",
        root / "start_mac.sh",
        root / "requirements-cu132.txt",
        root / "requirements-cu128.txt",
        root / "requirements-cpu.txt",
        root / "requirements-mac.txt",
    ]
    for path in expected_files:
        assert path.is_file(), f"Missing expected portable/launcher file: {path}"

    for sh_path in [
        root / "scripts" / "start_portable_linux.sh",
        root / "scripts" / "start_portable_mac.sh",
        root / "start_linux.sh",
        root / "start_mac.sh",
    ]:
        raw = sh_path.read_bytes()
        assert b"\r" not in raw, f"Shell script {sh_path.name} must use LF line endings (no CR)"
        assert raw.startswith(b"#!/usr/bin/env bash\n")

    win_bat = (root / "scripts" / "Start_Portable.bat").read_text(encoding="utf-8")
    linux_sh = (root / "scripts" / "start_portable_linux.sh").read_text(encoding="utf-8")
    mac_sh = (root / "scripts" / "start_portable_mac.sh").read_text(encoding="utf-8")
    for text in (win_bat, linux_sh, mac_sh):
        assert "https://github.com/Glat0s/VideoVoiceSwap" in text
        assert "UV_HTTP_TIMEOUT" in text
        assert "UV_PYTHON_INSTALL_BIN" in text
    assert "ffmpeg-9.1-essentials_build.zip" in win_bat
    assert "MinGit-2.51.0-64-bit.zip" in win_bat
    assert "--index-strategy unsafe-best-match" in win_bat
    assert "--index-strategy unsafe-best-match" in linux_sh
    assert "BtbN/FFmpeg-Builds" in linux_sh
    assert "PYTORCH_ENABLE_MPS_FALLBACK=1" in mac_sh
    assert "xcode-select -p" in mac_sh
