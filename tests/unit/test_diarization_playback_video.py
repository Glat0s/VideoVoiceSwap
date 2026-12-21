"""Unit & headless UI tests for diarization consolidation, short-segment guards, play_range & video sync."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PySide6.QtCore import Qt

from videovoiceswap.audio.io import save_audio
from videovoiceswap.audio.waveform import compute_waveform_envelope
from videovoiceswap.config import AppConfig
from videovoiceswap.domain import VCParams, VoiceMarker
from videovoiceswap.models.diarization import (
    PYANNOTE_GATED_MODELS,
    consolidate_speaker_clusters,
    format_gated_access_error,
    merge_multiple_speaker_turns,
    merge_speaker_turns,
    select_best_speaker_preview_turn,
)
from videovoiceswap.models.manager import ModelManager
from videovoiceswap.pipelines.voice_swap import run_voice_swap_pipeline
from videovoiceswap.ui.audio_player import AudioPlayerController
from videovoiceswap.ui.main_window import MainWindow
from videovoiceswap.ui.tabs.swap_tab import SwapTab
from videovoiceswap.ui.widgets.video_preview import VideoPreviewPanel
from videovoiceswap.ui.widgets.waveform import WaveformWidget


def test_mel_spectrogram_handles_tiny_inputs_without_reflect_pad_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for `padding (768, 768) at dimension 2 of input [1, 1, 744]`."""
    import importlib.util
    import sys
    import types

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

    from modules.audio import mel_spectrogram

    for n_samples in (744, 256, 64):
        y = torch.zeros((1, n_samples), dtype=torch.float32)
        mel = mel_spectrogram(
            y,
            n_fft=2048,
            num_mels=128,
            sampling_rate=44100,
            hop_size=512,
            win_size=2048,
            fmin=0,
            fmax=22050,
            center=False,
        )
        assert mel.ndim == 3
        assert mel.shape[1] == 128
        assert torch.all(torch.isfinite(mel))


class _EchoVCRunner:
    """Mock VC runner verifying received segment lengths and echoing audio cleanly."""

    def __init__(self) -> None:
        self.received_lengths: list[int] = []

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
        self.received_lengths.append(int(seg_audio.shape[0]))
        return sr, (seg_audio * 0.9).astype(np.float32)


def test_voice_swap_skips_tiny_slivers_and_context_pads_brief_markers(
    app_config: AppConfig, tmp_path: Path
) -> None:
    sr = 16000
    t = np.arange(sr * 5, dtype=np.float32) / float(sr)
    src = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    src_path = save_audio(tmp_path / "src.wav", src, sr)
    tgt_path = save_audio(tmp_path / "tgt.wav", src[: sr * 2], sr)

    markers = [
        VoiceMarker(start_s=0.50, end_s=0.517, label="Tiny Sliver"),  # 17 ms -> skipped cleanly
        VoiceMarker(start_s=1.00, end_s=1.25, label="Short Word"),  # 250 ms -> context-padded!
        VoiceMarker(start_s=2.00, end_s=3.50, label="Normal Turn"),  # 1.5 s -> direct
    ]
    runner = _EchoVCRunner()
    logs: list[str] = []
    res = run_voice_swap_pipeline(
        config=app_config,
        model_manager=ModelManager(app_config),
        source_audio_path=src_path,
        target_voice_path=tgt_path,
        markers=markers,
        params=VCParams(reduce_source_echo=False, match_source_loudness=False),
        vc_runner=runner,
        log_callback=lambda msg, _err=False: logs.append(msg),
    )

    assert res.swapped_audio_path.exists()
    # Only the 2 valid markers ran; the 17 ms sliver was skipped
    assert len(runner.received_lengths) == 2
    # The 250 ms short word (4000 samples) received +-250 ms surrounding context -> ~12000 samples
    assert runner.received_lengths[0] >= int(0.65 * sr)
    assert runner.received_lengths[1] == int(1.50 * sr)
    assert any("ultra-short marker" in m for m in logs)


def test_diarization_consolidation_merges_over_split_clusters_and_brief_gaps() -> None:
    # Simulate 2 real speakers split across 6 clusters + 3 tiny noise clusters (9 raw clusters!)
    rng = np.random.default_rng(12)
    base_a = np.zeros(64, dtype=np.float64)
    base_a[:32] = 1.0
    base_b = np.zeros(64, dtype=np.float64)
    base_b[32:] = 1.0
    noise_vec = rng.standard_normal(64)

    raw_segments = {
        # Speaker A main turns (with brief 0.3s breathing pause + 0.02s micro-sliver)
        "SPEAKER_00": [(0.0, 5.0), (5.3, 10.0), (12.0, 12.02)],
        # Speaker A split in scene 2 (very similar ResNet34 embedding)
        "SPEAKER_03": [(25.0, 32.0), (32.4, 38.0)],
        # Speaker A tiny micro-cluster (<1.5s, similar embedding -> absorbed into A)
        "SPEAKER_05": [(45.0, 45.9)],
        # Speaker B main turns
        "SPEAKER_01": [(13.0, 21.0), (21.25, 24.5)],
        # Speaker B split in scene 2
        "SPEAKER_04": [(40.0, 44.0)],
        # Phantom SFX/music micro-clusters with unrelated embeddings -> pruned
        "SPEAKER_06": [(47.0, 47.4)],
        "SPEAKER_07": [(48.0, 48.2)],  # <0.30s -> dropped at turn cleanup
        "SPEAKER_08": [(49.0, 49.5)],
    }
    embeddings = {
        "SPEAKER_00": base_a + 0.05 * rng.standard_normal(64),
        "SPEAKER_03": base_a + 0.08 * rng.standard_normal(64),
        "SPEAKER_05": base_a + 0.12 * rng.standard_normal(64),
        "SPEAKER_01": base_b + 0.05 * rng.standard_normal(64),
        "SPEAKER_04": base_b + 0.08 * rng.standard_normal(64),
        "SPEAKER_06": noise_vec,
        "SPEAKER_08": -noise_vec,
    }

    consolidated = consolidate_speaker_clusters(
        raw_segments,
        embeddings,
        merge_cosine_threshold=0.62,
        max_gap_s=0.50,
        min_turn_duration_s=0.30,
    )

    # 8 raw clusters collapsed cleanly to exactly 2 speakers, main speaker first!
    assert list(consolidated.keys()) == ["SPEAKER_00", "SPEAKER_01"]
    dur_0 = sum(e - s for s, e in consolidated["SPEAKER_00"])
    dur_1 = sum(e - s for s, e in consolidated["SPEAKER_01"])
    assert dur_0 > dur_1 > 10.0

    # Brief 0.3s pause inside Speaker A (0..5 + 5.3..10 -> 0..10) was merged into one smooth marker
    assert any(abs(s - 0.0) < 0.05 and abs(e - 10.0) < 0.05 for s, e in consolidated["SPEAKER_00"])
    # No tiny < 0.30s slivers survive anywhere
    for turns in consolidated.values():
        assert all((e - s) >= 0.30 for s, e in turns)

    # Preview turn picks a clean <= 4.5s sample
    preview = select_best_speaker_preview_turn(consolidated["SPEAKER_00"], target_duration_s=4.5)
    assert preview is not None
    assert 0.5 <= (preview[1] - preview[0]) <= 4.55

    # Multi-speaker merge combines both checked speakers cleanly without overlap
    combined = merge_multiple_speaker_turns(
        [consolidated["SPEAKER_00"], consolidated["SPEAKER_01"]]
    )
    assert len(combined) >= 2
    assert all(combined[i][1] <= combined[i + 1][0] for i in range(len(combined) - 1))

    # Turn merger helper standalone check
    assert merge_speaker_turns(
        [(0.0, 1.0), (1.3, 2.5), (5.0, 5.1)], max_gap_s=0.5, min_turn_duration_s=0.3
    ) == [(0.0, 2.5)]


def test_hf_gated_model_checklist_and_error_message() -> None:
    repos = PYANNOTE_GATED_MODELS["pyannote/speaker-diarization-3.1"]
    assert len(repos) == 3
    err = format_gated_access_error("pyannote/speaker-diarization-3.1", "403 Forbidden")
    assert "pyannote/speaker-diarization-3.1" in err
    assert "pyannote/segmentation-3.0" in err
    assert "pyannote/wespeaker-voxceleb-resnet34-LM" in err
    assert "huggingface.co/settings/tokens" in err


def test_audio_player_play_range_exact_stop_and_video_sync(qtbot: Any, tmp_path: Path) -> None:
    sr = 16000
    audio = np.zeros(sr * 20, dtype=np.float32)
    wav_path = save_audio(tmp_path / "track.wav", audio, sr)

    wf = WaveformWidget()
    qtbot.addWidget(wf)
    wf.load_envelope(compute_waveform_envelope(audio, sr))

    ctrl = AudioPlayerController()
    ctrl.register_track("source", wf)
    ctrl.set_track_path("source", wav_path)

    video_seeks: list[float] = []
    video_pauses: list[float] = []
    ctrl.videoSeekRequested.connect(video_seeks.append)
    ctrl.videoPauseRequested.connect(video_pauses.append)

    # 1. Play 5-second marker [2.0, 7.0]
    ctrl.play_range("source", 2.0, 7.0)
    assert ctrl._segment_end_s == pytest.approx(7.0)
    assert video_seeks[-1] == pytest.approx(2.0)

    # Simulate position advancing mid-marker (4.5s) -> still bounded
    ctrl._on_position_changed(4500)
    assert ctrl._segment_end_s == pytest.approx(7.0)
    assert wf.playback_cursor_pos_sec == pytest.approx(4.5, abs=0.05)

    # Simulate position hitting marker end (7.0s) -> stops cleanly and pauses video!
    ctrl._on_position_changed(7000)
    assert ctrl._segment_end_s is None
    assert video_pauses[-1] == pytest.approx(7.0)
    assert wf.playback_cursor_pos_sec == pytest.approx(7.0, abs=0.05)

    # 2. Immediately double-click a second 5-second marker [12.0, 17.0] (must NOT lose end bound!)
    ctrl.play_range("source", 12.0, 17.0)
    assert ctrl._segment_end_s == pytest.approx(17.0)
    assert video_seeks[-1] == pytest.approx(12.0)

    # 3. Temp segment audition forwards video_offset_s cleanly
    ctrl.play_temp_file(wav_path, video_offset_s=9.25, label="Seg 2 FX Audition")
    assert ctrl._video_offset_s == pytest.approx(9.25)
    assert video_seeks[-1] == pytest.approx(9.25)
    ctrl.stop()


def test_swap_tab_speakers_video_preview_and_main_window_ui(qtbot: Any) -> None:
    tab = SwapTab(pyannote_available=True)
    qtbot.addWidget(tab)

    # All 3 gated Hugging Face repos are linked inside Auto Speakers
    terms_html = tab.hf_terms_label.text()
    assert "speaker-diarization-3.1" in terms_html
    assert "segmentation-3.0" in terms_html
    assert "wespeaker-voxceleb-resnet34-LM" in terms_html
    assert "huggingface.co/settings/tokens" in terms_html

    # Speaker count mode toggles exact vs range spinboxes cleanly
    tab.speaker_count_mode_combo.setCurrentIndex(tab.speaker_count_mode_combo.findData("exact"))
    tab.exact_speakers_spin.setValue(2)
    opts = tab.get_diarization_options()
    assert opts.num_speakers == 2
    assert opts.isolate_vocals is True

    # Checkable speaker list sorts by total speaking time & supports multi-speaker selection
    tab.set_speakers(
        {
            "SPEAKER_B": [(0.0, 2.0)],
            "SPEAKER_A": [(5.0, 15.0), (20.0, 25.0)],
        }
    )
    assert tab.speaker_list.count() == 2
    assert "SPEAKER_A" in tab.speaker_list.item(0).text()
    assert tab.get_checked_speaker_ids() == ["SPEAKER_A"]
    tab.speaker_list.item(1).setCheckState(Qt.CheckState.Checked)
    assert tab.get_checked_speaker_ids() == ["SPEAKER_A", "SPEAKER_B"]

    # Marker scope badge clearly tells users when only marked sections will be swapped
    tab.waveform.duration_sec = 60.0
    tab.refresh_markers([VoiceMarker(start_s=2.0, end_s=7.0, label="Manual")])
    assert "ONLY 1 marker(s)" in tab.marker_scope_label.text()

    # VideoPreviewPanel initializes safely under offscreen Qt & supports sync calls
    vp = VideoPreviewPanel()
    qtbot.addWidget(vp)
    vp.set_active_audio_label("Swapped Voice (Dry)")
    vp.sync_seek(3.5)
    vp.stop()

    # MainWindow maintains 1080p height budget & properly escaped && tab labels
    win = MainWindow(config=AppConfig())
    qtbot.addWidget(win)
    assert win.minimumSizeHint().height() <= 680
    assert "&&" in win.step_tabs.tabText(0)
    assert "&&" in win.step_tabs.tabText(2)
    win.toggle_video_btn.setChecked(True)
    assert win.toggle_video_btn.text() == "Hide Video"
    win.toggle_video_btn.setChecked(False)
    assert win.toggle_video_btn.text() == "Video Preview"
    win.close()
