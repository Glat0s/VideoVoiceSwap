"""Headless PySide6 / pytest-qt tests for WaveformWidget, TaskWorker, and FinalMixTab."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest

from videovoiceswap.audio.waveform import compute_waveform_envelope
from videovoiceswap.domain import RirMarker, RirMode
from videovoiceswap.ui.tabs.final_mix_tab import FinalMixTab
from videovoiceswap.ui.widgets.waveform import WaveformWidget
from videovoiceswap.ui.worker import TaskWorker


def test_waveform_widget_load_and_selection(qtbot: Any) -> None:
    w = WaveformWidget()
    qtbot.addWidget(w)
    w.resize(400, 100)

    sr = 16000
    env = compute_waveform_envelope(np.sin(np.linspace(0, 50, sr * 2)).astype(np.float32), sr)
    w.load_envelope(env)
    assert w.duration_sec == pytest.approx(2.0)

    w.set_selection(0.25, 1.25)
    assert w.get_current_selection() == pytest.approx((0.25, 1.25))

    w.set_playback_cursor(0.75)
    assert w.show_playback_cursor is True
    assert w.playback_cursor_pos_sec == pytest.approx(0.75)

    w.clear_selection()
    assert w.get_current_selection() == (None, None)


def test_task_worker_injects_callbacks_and_handles_cancel(qtbot: Any) -> None:
    def _sample_task(x: int, progress_callback: Any, cancel_event: threading.Event) -> int:
        progress_callback(50, "halfway")
        if cancel_event.is_set():
            raise InterruptedError("cancelled")
        return x * 2

    worker = TaskWorker(_sample_task, 21)
    results: list[int] = []
    worker.succeeded.connect(results.append)
    with qtbot.waitSignal(worker.succeeded, timeout=3000):
        worker.start()
    worker.wait()
    assert results == [42]


def test_final_mix_tab_updates_marker_rir_mode(qtbot: Any) -> None:
    tab = FinalMixTab()
    qtbot.addWidget(tab)

    marker = RirMarker(start_s=0.0, end_s=5.0, mode=RirMode.SPEECH2RIR, s2r_rir_path="foo.wav")
    tab.set_markers([marker])
    assert tab.segment_list.currentRow() == 0

    # Switch explicitly to Simulated mode via combo box
    sim_idx = tab.rir_mode_combo.findData(RirMode.SIMULATED)
    tab.rir_mode_combo.setCurrentIndex(sim_idx)
    assert marker.mode == RirMode.SIMULATED


def test_task_worker_failure_retires_cleanly(qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test for `QThread: Destroyed while thread is still running` on worker error."""
    from PySide6.QtWidgets import QMessageBox

    from videovoiceswap.config import AppConfig
    from videovoiceswap.ui.main_window import MainWindow

    monkeypatch.setattr(QMessageBox, "critical", lambda *args, **kwargs: None)
    cfg = AppConfig()
    win = MainWindow(config=cfg)
    qtbot.addWidget(win)

    def _boom() -> None:
        raise RuntimeError("boom")

    assert win._start_worker(_boom, on_success=lambda _r: None) is True
    assert win._worker is not None
    worker = win._worker
    with qtbot.waitSignal(worker.finished, timeout=3000):
        pass
    assert win._worker is None
    win.close()


def test_final_mix_apply_fx_to_all_and_reset(qtbot: Any) -> None:
    tab = FinalMixTab()
    qtbot.addWidget(tab)

    m1 = RirMarker(start_s=0.0, end_s=2.0, mode=RirMode.SPEECH2RIR, s2r_rir_path="a.wav")
    m2 = RirMarker(start_s=2.0, end_s=4.0, mode=RirMode.SPEECH2RIR, s2r_rir_path="b.wav")
    tab.set_markers([m1, m2])

    tab.wet_slider.setValue(60)
    tab.hp_cb.setChecked(True)
    tab._apply_fx_to_all()

    assert m1.effects.rir_wet_mix == pytest.approx(0.60)
    assert m2.effects.rir_wet_mix == pytest.approx(0.60)
    assert m2.effects.highpass_enabled is True

    tab._reset_selected_fx()
    assert m1.effects.rir_wet_mix == pytest.approx(0.22)
    assert m1.effects.highpass_enabled is False


def test_performance_dialog_and_quality_preset_wiring(qtbot: Any) -> None:
    from videovoiceswap.config import AppConfig
    from videovoiceswap.domain import PerformanceConfig, QualityPreset
    from videovoiceswap.ui.dialogs.performance_dialog import PerformanceDialog
    from videovoiceswap.ui.main_window import MainWindow

    dlg = PerformanceDialog(PerformanceConfig())
    qtbot.addWidget(dlg)
    assert dlg.get_config().enable_batched_cfg is True

    win = MainWindow(config=AppConfig())
    qtbot.addWidget(win)
    # Must fit comfortably on 1920x1080 even at 150% DPI scaling (~720 logical px)
    assert win.minimumSizeHint().height() <= 680
    # Default preset must be Seed-VC v1 Singing (44.1 kHz F0, 35 steps) for best quality + speed
    assert win.setup_panel.current_quality_preset() == QualityPreset.STUDIO_SINGING
    assert win.swap_tab.get_vc_params().f0_condition is True
    assert win.swap_tab.get_vc_params().diffusion_steps == 35
    studio_idx = win.setup_panel.quality_combo.findData(QualityPreset.STUDIO_SINGING.value)
    win.setup_panel.quality_combo.setCurrentIndex(studio_idx)
    assert win.swap_tab.get_vc_params().f0_condition is True
    assert win.swap_tab.get_vc_params().diffusion_steps == 35
    win.close()


def test_automation_preferences_and_rt60_disable(qtbot: Any, tmp_path: Any) -> None:
    from videovoiceswap.config import AppConfig
    from videovoiceswap.domain import AutomationConfig, PerformanceConfig
    from videovoiceswap.ui.dialogs.performance_dialog import PerformanceDialog
    from videovoiceswap.ui.main_window import MainWindow

    auto = AutomationConfig(auto_estimate_rt60_on_load=False, auto_mark_full_audio_on_load=False)
    trt_dir = tmp_path / "tensorrt_engines"
    trt_dir.mkdir()
    (trt_dir / "bigvgan_22k.engine").write_bytes(b"0" * 1024)
    dlg = PerformanceDialog(PerformanceConfig(), auto, initial_tab=1, trt_cache_dir=trt_dir)
    qtbot.addWidget(dlg)
    assert dlg.tabs.currentIndex() == 1
    assert "1 engine(s)" in dlg.trt_cache_label.text()
    assert dlg.get_automation_config().auto_estimate_rt60_on_load is False
    assert dlg.get_automation_config().auto_mark_full_audio_on_load is False

    dlg._apply_auto_preset(False)
    disabled = dlg.get_automation_config()
    assert disabled.auto_clean_target_voice is False
    assert disabled.auto_detect_scenes_in_auto_pipeline is False
    assert disabled.auto_match_acoustics_in_auto_pipeline is False
    assert disabled.auto_advance_tabs is False

    cfg = AppConfig()
    win = MainWindow(config=cfg)
    qtbot.addWidget(win)
    # Override after QSettings restoration so local user preferences don't affect test isolation
    win.config.automation.auto_estimate_rt60_on_load = False
    win.config.automation.auto_mark_full_audio_on_load = False
    win.input_video_path = tmp_path / "clip.mp4"
    env = compute_waveform_envelope(np.zeros(16000, dtype=np.float32), 16000)
    win._on_source_audio_loaded(
        {
            "audio_path": tmp_path / "clip.wav",
            "sr": 16000,
            "duration_s": 1.0,
            "fps": 30.0,
            "envelope": env,
            "estimated_rt60": None,
            "rt60_skipped": True,
        }
    )
    assert win.voice_markers == []
    assert win.rir_tab.rt60_display_edit.text() == "Skipped"
    win.close()
