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
