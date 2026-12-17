"""Step 2 tab: Swapped audio waveform, Speech2RIR / Scene Cuts / Manual RIR configuration."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QDoubleValidator
from PySide6.QtWidgets import (
    QCheckBox,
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
from videovoiceswap.ui.widgets.waveform import VisualMarker, WaveformWidget


class RirTab(QWidget):
    """Step 2: Configure room acoustics (Global Speech2RIR, Auto-Segmented, or Manual)."""

    playRequested = Signal()
    pauseRequested = Signal()
    stopRequested = Signal()
    abSourceRequested = Signal()
    seekRequested = Signal(float)
    globalS2rToggled = Signal(bool)
    detectSceneCutsRequested = Signal()
    autoGenerateRirRequested = Signal()
    addManualRirMarkerRequested = Signal()
    removeRirMarkersRequested = Signal(list)
    clearRirMarkersRequested = Signal()
    generatePreviewRequested = Signal()

    def __init__(
        self,
        s2r_available: bool,
        scenedetect_available: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._s2r_available = s2r_available
        self._scenedetect_available = scenedetect_available
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)

        # Left: Swapped Waveform & Playback + A/B toggle
        left = QVBoxLayout()
        wf_group = QGroupBox("Swapped Audio (Drag to add RIR marker, Scroll to zoom)")
        wf_layout = QVBoxLayout(wf_group)
        self.waveform = WaveformWidget(self)
        wf_layout.addWidget(self.waveform, 1)

        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("Play Swapped")
        self.pause_btn = QPushButton("Pause")
        self.stop_btn = QPushButton("Stop")
        self.ab_source_btn = QPushButton("A/B: Listen Source")
        self.ab_source_btn.setToolTip("Jump to the same timestamp on the original source track.")
        self.reset_zoom_btn = QPushButton("Reset Zoom")
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.pause_btn)
        ctrl.addWidget(self.stop_btn)
        ctrl.addWidget(self.ab_source_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self.reset_zoom_btn)
        wf_layout.addLayout(ctrl)
        left.addWidget(wf_group, 1)
        root.addLayout(left, 2)

        # Right: RIR Config
        right_group = QGroupBox("Acoustic / RIR Configuration")
        right_layout = QVBoxLayout(right_group)

        self.use_global_s2r_cb = QCheckBox(
            "Global Speech2RIR from Source (static room acoustics)"
            if self._s2r_available
            else "Global Speech2RIR - Unavailable"
        )
        self.use_global_s2r_cb.setEnabled(self._s2r_available)
        right_layout.addWidget(self.use_global_s2r_cb)

        self.mode_tabs = QTabWidget()

        # Tab 0: Segmented / Manual RIR
        seg_tab = QWidget()
        seg_layout = QVBoxLayout(seg_tab)

        auto_group = QGroupBox("Auto-Segmented Speech2RIR (Batched GPU)")
        auto_layout = QVBoxLayout(auto_group)

        dur_row = QHBoxLayout()
        dur_row.addWidget(QLabel("Segment Duration (s):"))
        self.auto_seg_dur_edit = QLineEdit("20.0")
        val = QDoubleValidator(1.0, 300.0, 1)
        val.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.auto_seg_dur_edit.setValidator(val)
        dur_row.addWidget(self.auto_seg_dur_edit)
        auto_layout.addLayout(dur_row)

        scene_row = QHBoxLayout()
        self.detect_scenes_btn = QPushButton("Detect Scene Cuts")
        self.detect_scenes_btn.setEnabled(self._scenedetect_available)
        self.use_scene_cuts_cb = QCheckBox("Use Scene Cuts")
        self.use_scene_cuts_cb.setEnabled(False)
        scene_row.addWidget(self.detect_scenes_btn)
        scene_row.addWidget(self.use_scene_cuts_cb)
        auto_layout.addLayout(scene_row)

        self.auto_rir_btn = QPushButton("Auto Generate RIR Markers (Speech2RIR)")
        self.auto_rir_btn.setEnabled(False)
        auto_layout.addWidget(self.auto_rir_btn)
        seg_layout.addWidget(auto_group)

        manual_group = QGroupBox("Manual Simulated RIR Marker")
        manual_layout = QVBoxLayout(manual_group)
        rt_row = QHBoxLayout()
        rt_row.addWidget(QLabel("Target RT60 (s):"))
        self.manual_rt60_edit = QLineEdit("0.5")
        rt_row.addWidget(self.manual_rt60_edit)
        self.use_est_rt60_cb = QCheckBox("Use Source RT60")
        rt_row.addWidget(self.use_est_rt60_cb)
        manual_layout.addLayout(rt_row)

        self.add_rir_marker_btn = QPushButton("Add RIR Marker for Selection")
        manual_layout.addWidget(self.add_rir_marker_btn)
        seg_layout.addWidget(manual_group)

        seg_layout.addWidget(QLabel("Current RIR Markers:"))
        self.rir_list = QListWidget()
        self.rir_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        seg_layout.addWidget(self.rir_list, 1)

        rm_row = QHBoxLayout()
        self.remove_btn = QPushButton("Remove Selected")
        self.clear_btn = QPushButton("Clear All")
        rm_row.addWidget(self.remove_btn)
        rm_row.addWidget(self.clear_btn)
        seg_layout.addLayout(rm_row)
        self.mode_tabs.addTab(seg_tab, "Segmented & Manual RIR")

        # Tab 1: Global Speech2RIR
        glob_tab = QWidget()
        glob_layout = QVBoxLayout(glob_tab)
        mix_row = QHBoxLayout()
        mix_row.addWidget(QLabel("Dry/Wet Mix (Wet %):"))
        self.s2r_wet_slider = QSlider(Qt.Orientation.Horizontal)
        self.s2r_wet_slider.setRange(0, 100)
        self.s2r_wet_slider.setValue(30)
        self.s2r_wet_label = QLabel("30%")
        mix_row.addWidget(self.s2r_wet_slider, 1)
        mix_row.addWidget(self.s2r_wet_label)
        glob_layout.addLayout(mix_row)
        glob_layout.addWidget(
            QLabel("Global Speech2RIR estimates one RIR from the source video and blends it here.")
        )
        glob_layout.addStretch(1)
        self.mode_tabs.addTab(glob_tab, "Global Speech2RIR")
        self.mode_tabs.setTabEnabled(1, False)

        right_layout.addWidget(self.mode_tabs, 1)

        self.apply_preview_btn = QPushButton("Apply RIRs & Open Final Mix Preview")
        self.apply_preview_btn.setStyleSheet(
            "QPushButton { background-color: #00897B; color: white; padding: 8px; "
            "border-radius: 4px; font-weight: bold; }"
        )
        right_layout.addWidget(self.apply_preview_btn)
        root.addWidget(right_group, 1)

    def _connect_signals(self) -> None:
        self.play_btn.clicked.connect(self.playRequested)
        self.pause_btn.clicked.connect(self.pauseRequested)
        self.stop_btn.clicked.connect(self.stopRequested)
        self.ab_source_btn.clicked.connect(self.abSourceRequested)
        self.reset_zoom_btn.clicked.connect(self.waveform.reset_zoom)
        self.waveform.clickedPosition.connect(self.seekRequested)
        self.waveform.selectionFinalized.connect(
            lambda _s, _e: self.addManualRirMarkerRequested.emit()
        )

        self.use_global_s2r_cb.toggled.connect(self.globalS2rToggled)
        self.s2r_wet_slider.valueChanged.connect(lambda v: self.s2r_wet_label.setText(f"{v}%"))
        self.use_est_rt60_cb.toggled.connect(
            lambda checked: self.manual_rt60_edit.setEnabled(not checked)
        )
        self.detect_scenes_btn.clicked.connect(self.detectSceneCutsRequested)
        self.auto_rir_btn.clicked.connect(self.autoGenerateRirRequested)
        self.add_rir_marker_btn.clicked.connect(self.addManualRirMarkerRequested)
        self.remove_btn.clicked.connect(self._emit_remove_selected)
        self.clear_btn.clicked.connect(self.clearRirMarkersRequested)
        self.apply_preview_btn.clicked.connect(self.generatePreviewRequested)

    def _emit_remove_selected(self) -> None:
        rows = sorted([self.rir_list.row(i) for i in self.rir_list.selectedItems()], reverse=True)
        if rows:
            self.removeRirMarkersRequested.emit(rows)

    def get_auto_segment_duration(self) -> float:
        try:
            return max(1.0, min(300.0, float(self.auto_seg_dur_edit.text())))
        except ValueError:
            return 20.0

    def refresh_markers(self, markers: list[RirMarker]) -> None:
        self.rir_list.clear()
        visuals: list[VisualMarker] = []
        for m in markers:
            if m.mode == RirMode.SPEECH2RIR and m.s2r_rir_path:
                rt = f", RT60≈{m.estimated_rt60:.2f}s" if m.estimated_rt60 is not None else ""
                text = f"{m.start_s:.2f}s - {m.end_s:.2f}s [S2R: {Path(m.s2r_rir_path).name}{rt}]"
                color = QColor(0, 200, 200, 90)
            elif m.mode == RirMode.SIMULATED:
                text = f"{m.start_s:.2f}s - {m.end_s:.2f}s [Sim: RT60={m.simulated_rir.rt60:.2f}s]"
                color = QColor(100, 120, 255, 90)
            else:
                text = f"{m.start_s:.2f}s - {m.end_s:.2f}s [Dry]"
                color = QColor(160, 160, 160, 70)
            self.rir_list.addItem(QListWidgetItem(text))
            visuals.append(VisualMarker(m.start_s, m.end_s, color))
        self.waveform.set_visual_markers(visuals)
