"""Step 3 tab: Final Mix Preview, per-segment RIR mode & Pedalboard FX, Demucs, Export."""

from __future__ import annotations

import contextlib
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.markers import RirMarker, RirMode
from videovoiceswap.domain.params import DemucsParams
from videovoiceswap.ui.widgets.waveform import VisualMarker, WaveformWidget


class FinalMixTab(QWidget):
    """Step 3: Audition per-segment RIR/EQ/Compressor/Gain, configure Demucs, and export MP4."""

    playRequested = Signal()
    pauseRequested = Signal()
    stopRequested = Signal()
    abSourceRequested = Signal()
    abSwappedRequested = Signal()
    seekRequested = Signal(float)
    segmentSelected = Signal(int)
    previewSegmentRequested = Signal(int)
    finalExportRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._markers: list[RirMarker] = []
        self._loading_ui = False
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)

        # Left: Final Mix Preview Waveform
        left = QVBoxLayout()
        wf_group = QGroupBox("Final Mix Preview (Click a segment marker to edit)")
        wf_layout = QVBoxLayout(wf_group)
        self.waveform = WaveformWidget(self)
        wf_layout.addWidget(self.waveform, 1)

        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("Play Preview")
        self.pause_btn = QPushButton("Pause")
        self.stop_btn = QPushButton("Stop")
        self.ab_source_btn = QPushButton("A/B: Source")
        self.ab_swapped_btn = QPushButton("A/B: Swapped")
        self.reset_zoom_btn = QPushButton("Reset Zoom")
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.pause_btn)
        ctrl.addWidget(self.stop_btn)
        ctrl.addWidget(self.ab_source_btn)
        ctrl.addWidget(self.ab_swapped_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self.reset_zoom_btn)
        wf_layout.addLayout(ctrl)

        left.addWidget(wf_group, 1)
        root.addLayout(left, 2)

        # Right: Segment FX & Export
        right_group = QGroupBox("Per-Segment Acoustics, Effects & Export")
        right_layout = QVBoxLayout(right_group)

        right_layout.addWidget(QLabel("Segments:"))
        self.segment_list = QListWidget()
        right_layout.addWidget(self.segment_list, 1)

        self.fx_tabs = QTabWidget()

        # FX Tab 0: RIR Mode & Volume
        rir_tab = QWidget()
        rir_grid = QGridLayout(rir_tab)
        rir_grid.addWidget(QLabel("RIR Mode:"), 0, 0)
        self.rir_mode_combo = QComboBox()
        self.rir_mode_combo.addItem("Speech2RIR", RirMode.SPEECH2RIR)
        self.rir_mode_combo.addItem("Simulated Room", RirMode.SIMULATED)
        self.rir_mode_combo.addItem("Dry (No RIR)", RirMode.DRY)
        rir_grid.addWidget(self.rir_mode_combo, 0, 1, 1, 2)

        rir_grid.addWidget(QLabel("RIR Wet Mix (%):"), 1, 0)
        self.wet_slider = QSlider(Qt.Orientation.Horizontal)
        self.wet_slider.setRange(0, 100)
        self.wet_slider.setValue(100)
        self.wet_label = QLabel("100%")
        rir_grid.addWidget(self.wet_slider, 1, 1)
        rir_grid.addWidget(self.wet_label, 1, 2)

        rir_grid.addWidget(QLabel("Sim. RT60 (s):"), 2, 0)
        self.sim_rt60_edit = QLineEdit("0.5")
        rir_grid.addWidget(self.sim_rt60_edit, 2, 1, 1, 2)

        rir_grid.addWidget(QLabel("Sim. Room (X,Y,Z):"), 3, 0)
        self.sim_room_edit = QLineEdit("6.0,4.0,2.8")
        rir_grid.addWidget(self.sim_room_edit, 3, 1, 1, 2)

        rir_grid.addWidget(QLabel("Volume (dB):"), 4, 0)
        self.volume_edit = QLineEdit("0.0")
        rir_grid.addWidget(self.volume_edit, 4, 1, 1, 2)
        self.fx_tabs.addTab(rir_tab, "RIR & Volume")

        # FX Tab 1: EQ & Filter
        eq_tab = QWidget()
        eq_grid = QGridLayout(eq_tab)
        self.hp_cb = QCheckBox("High-Pass Filter (Hz):")
        self.hp_edit = QLineEdit("80")
        eq_grid.addWidget(self.hp_cb, 0, 0)
        eq_grid.addWidget(self.hp_edit, 0, 1, 1, 2)

        eq_grid.addWidget(QLabel("Low Shelf (200Hz dB):"), 1, 0)
        self.low_shelf_slider = QSlider(Qt.Orientation.Horizontal)
        self.low_shelf_slider.setRange(-12, 12)
        self.low_shelf_label = QLabel("0 dB")
        eq_grid.addWidget(self.low_shelf_slider, 1, 1)
        eq_grid.addWidget(self.low_shelf_label, 1, 2)

        eq_grid.addWidget(QLabel("High Shelf (4kHz dB):"), 2, 0)
        self.high_shelf_slider = QSlider(Qt.Orientation.Horizontal)
        self.high_shelf_slider.setRange(-12, 12)
        self.high_shelf_label = QLabel("0 dB")
        eq_grid.addWidget(self.high_shelf_slider, 2, 1)
        eq_grid.addWidget(self.high_shelf_label, 2, 2)
        self.fx_tabs.addTab(eq_tab, "EQ")

        # FX Tab 2: Dynamics & Gain
        dyn_tab = QWidget()
        dyn_grid = QGridLayout(dyn_tab)
        self.comp_cb = QCheckBox("Enable Compressor")
        dyn_grid.addWidget(self.comp_cb, 0, 0, 1, 3)

        dyn_grid.addWidget(QLabel("Threshold (dB):"), 1, 0)
        self.comp_thr_slider = QSlider(Qt.Orientation.Horizontal)
        self.comp_thr_slider.setRange(-40, 0)
        self.comp_thr_slider.setValue(-18)
        self.comp_thr_label = QLabel("-18 dB")
        dyn_grid.addWidget(self.comp_thr_slider, 1, 1)
        dyn_grid.addWidget(self.comp_thr_label, 1, 2)

        self.gain_cb = QCheckBox("Enable Extra Gain")
        dyn_grid.addWidget(self.gain_cb, 2, 0, 1, 3)

        dyn_grid.addWidget(QLabel("Gain (dB):"), 3, 0)
        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        self.gain_slider.setRange(-24, 24)
        self.gain_slider.setValue(0)
        self.gain_label = QLabel("0 dB")
        dyn_grid.addWidget(self.gain_slider, 3, 1)
        dyn_grid.addWidget(self.gain_label, 3, 2)
        self.fx_tabs.addTab(dyn_tab, "Dynamics & Gain")

        right_layout.addWidget(self.fx_tabs)

        self.preview_seg_btn = QPushButton("Apply & Audition Selected Segment")
        right_layout.addWidget(self.preview_seg_btn)

        # Demucs background mix (single clean checkbox — no double-gate!)
        demucs_group = QGroupBox("Original Background Preservation (Demucs)")
        demucs_grid = QGridLayout(demucs_group)
        self.demucs_cb = QCheckBox("Mix with Original Video Background")
        demucs_grid.addWidget(self.demucs_cb, 0, 0, 1, 3)
        demucs_grid.addWidget(QLabel("Background Ratio:"), 1, 0)
        self.demucs_slider = QSlider(Qt.Orientation.Horizontal)
        self.demucs_slider.setRange(0, 100)
        self.demucs_slider.setValue(60)
        self.demucs_slider.setEnabled(False)
        self.demucs_label = QLabel("0.60")
        demucs_grid.addWidget(self.demucs_slider, 1, 1)
        demucs_grid.addWidget(self.demucs_label, 1, 2)
        right_layout.addWidget(demucs_group)

        self.export_btn = QPushButton("Final Process & Export Video")
        self.export_btn.setStyleSheet(
            "QPushButton { background-color: #388E3C; color: white; padding: 9px; "
            "border-radius: 4px; font-weight: bold; }"
        )
        right_layout.addWidget(self.export_btn)
        root.addWidget(right_group, 1)

    def _connect_signals(self) -> None:
        self.play_btn.clicked.connect(self.playRequested)
        self.pause_btn.clicked.connect(self.pauseRequested)
        self.stop_btn.clicked.connect(self.stopRequested)
        self.ab_source_btn.clicked.connect(self.abSourceRequested)
        self.ab_swapped_btn.clicked.connect(self.abSwappedRequested)
        self.reset_zoom_btn.clicked.connect(self.waveform.reset_zoom)
        self.waveform.clickedPosition.connect(self.seekRequested)
        self.waveform.markerClicked.connect(self._on_waveform_marker_clicked)

        self.segment_list.currentRowChanged.connect(self._on_row_changed)
        self.preview_seg_btn.clicked.connect(self._on_preview_segment_clicked)
        self.export_btn.clicked.connect(self.finalExportRequested)

        self.wet_slider.valueChanged.connect(lambda v: self.wet_label.setText(f"{v}%"))
        self.low_shelf_slider.valueChanged.connect(
            lambda v: self.low_shelf_label.setText(f"{v} dB")
        )
        self.high_shelf_slider.valueChanged.connect(
            lambda v: self.high_shelf_label.setText(f"{v} dB")
        )
        self.comp_thr_slider.valueChanged.connect(lambda v: self.comp_thr_label.setText(f"{v} dB"))
        self.gain_slider.valueChanged.connect(lambda v: self.gain_label.setText(f"{v} dB"))

        self.demucs_cb.toggled.connect(self.demucs_slider.setEnabled)
        self.demucs_slider.valueChanged.connect(
            lambda v: self.demucs_label.setText(f"{v / 100.0:.2f}")
        )

        # Persist edits to the currently selected marker whenever controls change
        for sig in (
            self.rir_mode_combo.currentIndexChanged,
            self.wet_slider.valueChanged,
            self.hp_cb.toggled,
            self.low_shelf_slider.valueChanged,
            self.high_shelf_slider.valueChanged,
            self.comp_cb.toggled,
            self.comp_thr_slider.valueChanged,
            self.gain_cb.toggled,
            self.gain_slider.valueChanged,
        ):
            sig.connect(self._sync_ui_to_selected_marker)

    def set_markers(self, markers: list[RirMarker]) -> None:
        self._markers = markers
        self.segment_list.clear()
        visuals: list[VisualMarker] = []
        for idx, m in enumerate(markers):
            self.segment_list.addItem(QListWidgetItem(self._format_marker(idx, m)))
            color = (
                QColor(0, 200, 200, 90)
                if m.mode == RirMode.SPEECH2RIR
                else (
                    QColor(100, 120, 255, 90)
                    if m.mode == RirMode.SIMULATED
                    else QColor(160, 160, 160, 60)
                )
            )
            visuals.append(VisualMarker(m.start_s, m.end_s, color))
        self.waveform.set_visual_markers(visuals)
        if markers:
            self.segment_list.setCurrentRow(0)

    def _format_marker(self, idx: int, m: RirMarker) -> str:
        if m.mode == RirMode.SPEECH2RIR and m.s2r_rir_path:
            rt = f", RT60≈{m.estimated_rt60:.2f}s" if m.estimated_rt60 is not None else ""
            tag = f"S2R: {Path(m.s2r_rir_path).name}{rt}"
        elif m.mode == RirMode.SIMULATED:
            tag = f"Sim: RT60={m.simulated_rir.rt60:.2f}s"
        else:
            tag = "Dry"
        return f"Seg {idx + 1}: {m.start_s:.2f}s - {m.end_s:.2f}s [{tag}] ({m.effects.volume_db:+.1f} dB)"

    def _on_waveform_marker_clicked(self, start_s: float, end_s: float) -> None:
        for idx, m in enumerate(self._markers):
            if abs(m.start_s - start_s) < 0.02 and abs(m.end_s - end_s) < 0.02:
                self.segment_list.setCurrentRow(idx)
                return

    def _on_row_changed(self, row: int) -> None:
        if not (0 <= row < len(self._markers)):
            self.waveform.clear_selection()
            return
        m = self._markers[row]
        self.waveform.set_selection(m.start_s, m.end_s)
        self._load_marker_to_ui(m)
        self.segmentSelected.emit(row)

    def _load_marker_to_ui(self, m: RirMarker) -> None:
        self._loading_ui = True
        try:
            mode_idx = self.rir_mode_combo.findData(m.mode)
            if mode_idx >= 0:
                self.rir_mode_combo.setCurrentIndex(mode_idx)
            self.wet_slider.setValue(int(round(m.effects.rir_wet_mix * 100)))
            self.sim_rt60_edit.setText(f"{m.simulated_rir.rt60:.2f}")
            self.sim_room_edit.setText(",".join(f"{d:g}" for d in m.simulated_rir.room_dim))
            self.volume_edit.setText(f"{m.effects.volume_db:.1f}")
            self.hp_cb.setChecked(m.effects.highpass_enabled)
            self.hp_edit.setText(f"{m.effects.highpass_hz:g}")
            self.low_shelf_slider.setValue(int(round(m.effects.low_shelf_db)))
            self.high_shelf_slider.setValue(int(round(m.effects.high_shelf_db)))
            self.comp_cb.setChecked(m.effects.compressor_enabled)
            self.comp_thr_slider.setValue(int(round(m.effects.compressor_threshold_db)))
            self.gain_cb.setChecked(m.effects.gain_enabled)
            self.gain_slider.setValue(int(round(m.effects.gain_db)))
        finally:
            self._loading_ui = False

    def _sync_ui_to_selected_marker(self) -> None:
        if self._loading_ui:
            return
        row = self.segment_list.currentRow()
        if not (0 <= row < len(self._markers)):
            return
        m = self._markers[row]
        mode = self.rir_mode_combo.currentData()
        if mode is not None:
            with contextlib.suppress(ValueError):
                m.mode = RirMode(mode)
        m.effects.rir_wet_mix = self.wet_slider.value() / 100.0
        with contextlib.suppress(ValueError):
            m.simulated_rir.rt60 = max(0.01, float(self.sim_rt60_edit.text()))
        with contextlib.suppress(ValueError):
            dims = [float(x.strip()) for x in self.sim_room_edit.text().split(",")]
            if len(dims) == 3 and all(d > 0 for d in dims):
                m.simulated_rir.room_dim = dims
        with contextlib.suppress(ValueError):
            m.effects.volume_db = float(self.volume_edit.text())
        m.effects.highpass_enabled = self.hp_cb.isChecked()
        with contextlib.suppress(ValueError):
            m.effects.highpass_hz = max(10.0, float(self.hp_edit.text()))
        m.effects.low_shelf_db = float(self.low_shelf_slider.value())
        m.effects.high_shelf_db = float(self.high_shelf_slider.value())
        m.effects.compressor_enabled = self.comp_cb.isChecked()
        m.effects.compressor_threshold_db = float(self.comp_thr_slider.value())
        m.effects.gain_enabled = self.gain_cb.isChecked()
        m.effects.gain_db = float(self.gain_slider.value())

        item = self.segment_list.item(row)
        if item is not None:
            item.setText(self._format_marker(row, m))

    def _on_preview_segment_clicked(self) -> None:
        self._sync_ui_to_selected_marker()
        row = self.segment_list.currentRow()
        if 0 <= row < len(self._markers):
            self.previewSegmentRequested.emit(row)

    def get_demucs_params(self) -> DemucsParams:
        return DemucsParams(
            enabled=self.demucs_cb.isChecked(),
            background_volume_ratio=self.demucs_slider.value() / 100.0,
        )

    def set_demucs_params(self, params: DemucsParams) -> None:
        self.demucs_cb.setChecked(params.enabled)
        self.demucs_slider.setValue(int(round(params.background_volume_ratio * 100)))
