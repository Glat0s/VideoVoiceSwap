"""Step 2 tab: Swapped audio waveform, environment/RT60, scene detection, and Speech2RIR."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QDoubleValidator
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
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.markers import RirMarker, RirMode
from videovoiceswap.domain.params import EnvironmentPreset, SceneDetectParams
from videovoiceswap.ui.theme import format_timecode
from videovoiceswap.ui.widgets.waveform import VisualMarker, WaveformWidget


class RirTab(QWidget):
    """Step 2: Match room acoustics automatically via Speech2RIR or simulated room markers."""

    playRequested = Signal()
    pauseRequested = Signal()
    stopRequested = Signal()
    abSourceRequested = Signal()
    seekRequested = Signal(float)
    environmentChanged = Signal(EnvironmentPreset)
    calculateRt60Requested = Signal()
    globalS2rToggled = Signal(bool)
    detectSceneCutsRequested = Signal()
    autoGenerateRirRequested = Signal()
    addManualRirMarkerRequested = Signal()
    removeRirMarkersRequested = Signal(list)
    clearRirMarkersRequested = Signal()
    markerDoubleClicked = Signal(int)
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
        self._video_fps: float | None = None
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # --- Left: Swapped Audio Waveform + A/B Source Comparison ---
        wf_group = QGroupBox("Swapped Audio Timeline (Pre-Acoustics)")
        wf_layout = QVBoxLayout(wf_group)

        tip = QLabel(
            "Tip: Use 'Auto Match Room Acoustics' to analyze each video scene with Speech2RIR so the "
            "new voice sits naturally inside the room. Click 'A/B: Listen Source' to compare instantly."
        )
        tip.setProperty("role", "hint")
        tip.setWordWrap(True)
        wf_layout.addWidget(tip)

        self.waveform = WaveformWidget(self)
        wf_layout.addWidget(self.waveform, 1)

        self.timecode_label = QLabel("Cursor: 00:00.0 / 00:00.0  |  Selection: None")
        self.timecode_label.setProperty("role", "timecode")
        wf_layout.addWidget(self.timecode_label)

        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("Play Swapped")
        self.play_btn.setToolTip("Play/pause the voice-swapped audio track.")
        self.pause_btn = QPushButton("Pause")
        self.stop_btn = QPushButton("Stop")
        self.ab_source_btn = QPushButton("A/B: Listen Source")
        self.ab_source_btn.setToolTip(
            "Instantly switch playback to the original video audio at the exact same timestamp for comparison."
        )
        self.zoom_out_btn = QPushButton("Zoom -")
        self.zoom_in_btn = QPushButton("Zoom +")
        self.reset_zoom_btn = QPushButton("Fit")
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.pause_btn)
        ctrl.addWidget(self.stop_btn)
        ctrl.addWidget(self.ab_source_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self.zoom_out_btn)
        ctrl.addWidget(self.zoom_in_btn)
        ctrl.addWidget(self.reset_zoom_btn)
        wf_layout.addLayout(ctrl)

        splitter.addWidget(wf_group)

        # --- Right: Environment + Speech2RIR / Scene / Manual Controls ---
        right_group = QGroupBox("Step 2: Room Acoustics & RIR")
        right_layout = QVBoxLayout(right_group)

        # Room / Environment bar (contextual — right where acoustics are configured!)
        env_grid = QGridLayout()
        env_grid.addWidget(QLabel("Environment:"), 0, 0)
        self.environment_combo = QComboBox()
        for preset in EnvironmentPreset:
            self.environment_combo.addItem(preset.value, preset.value)
        self.environment_combo.setToolTip(
            "Sets default simulated room size. Choose 'Outside' for open-air videos without indoor reverb."
        )
        env_grid.addWidget(self.environment_combo, 0, 1)

        env_grid.addWidget(QLabel("Room (X,Y,Z m):"), 0, 2)
        self.room_dim_edit = QLineEdit("6,4,2.8")
        self.room_dim_edit.setToolTip(
            "Default room dimensions in meters (Length, Width, Height) for simulated ShoeBox RIRs."
        )
        env_grid.addWidget(self.room_dim_edit, 0, 3)

        self.calc_rt60_btn = QPushButton("Estimate Source RT60")
        self.calc_rt60_btn.setToolTip(
            "Measures reverberation decay time (RT60) of the original video audio using fast 16 kHz BlindRT60."
        )
        env_grid.addWidget(self.calc_rt60_btn, 1, 0, 1, 2)
        env_grid.addWidget(QLabel("Source RT60 (s):"), 1, 2)
        self.rt60_display_edit = QLineEdit()
        self.rt60_display_edit.setReadOnly(True)
        self.rt60_display_edit.setPlaceholderText("Auto / N/A")
        self.rt60_display_edit.setToolTip(
            "Estimated reverberation time (RT60 in seconds) of the original video."
        )
        env_grid.addWidget(self.rt60_display_edit, 1, 3)
        right_layout.addLayout(env_grid)

        self.use_global_s2r_cb = QCheckBox(
            "Single Static Room (Global Speech2RIR)"
            if self._s2r_available
            else "Speech2RIR Unavailable"
        )
        self.use_global_s2r_cb.setEnabled(self._s2r_available)
        self.use_global_s2r_cb.setToolTip(
            "Check this if the entire video is recorded in ONE unchanging room.\n"
            "Leave unchecked for multi-scene videos to use per-scene Speech2RIR or manual markers."
        )
        right_layout.addWidget(self.use_global_s2r_cb)

        self.mode_tabs = QTabWidget()

        # Mode Tab 0: Auto-Segmented & Manual
        seg_tab = QWidget()
        seg_layout = QVBoxLayout(seg_tab)

        auto_row1 = QHBoxLayout()
        auto_row1.addWidget(QLabel("Fixed Segment (s):"))
        self.auto_seg_dur_edit = QLineEdit("20.0")
        dur_val = QDoubleValidator(1.0, 300.0, 1)
        dur_val.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.auto_seg_dur_edit.setValidator(dur_val)
        self.auto_seg_dur_edit.setToolTip(
            "Chunk duration in seconds when scene cuts are not used for Auto Speech2RIR."
        )
        auto_row1.addWidget(self.auto_seg_dur_edit)
        self.use_scene_cuts_cb = QCheckBox("Use Scene Cuts")
        self.use_scene_cuts_cb.setEnabled(False)
        self.use_scene_cuts_cb.setToolTip(
            "Align RIR segments to detected video scene cuts (enabled after running Detect Scene Cuts)."
        )
        auto_row1.addWidget(self.use_scene_cuts_cb)
        seg_layout.addLayout(auto_row1)

        auto_btns = QHBoxLayout()
        self.detect_scenes_btn = QPushButton("Detect Scene Cuts")
        self.detect_scenes_btn.setEnabled(self._scenedetect_available)
        self.detect_scenes_btn.setToolTip(
            "Scans the video with PySceneDetect to locate camera/room cuts for accurate per-scene acoustics."
        )
        self.auto_rir_btn = QPushButton("Auto Match Room Acoustics (GPU)")
        self.auto_rir_btn.setEnabled(False)
        self.auto_rir_btn.setProperty("variant", "primary")
        self.auto_rir_btn.setToolTip(
            "Runs batched GPU Speech2RIR on each scene/segment and computes instant Schroeder RT60.\n"
            "Creates ready-to-mix acoustic markers with natural 35% wet blend."
        )
        auto_btns.addWidget(self.detect_scenes_btn)
        auto_btns.addWidget(self.auto_rir_btn, 1)
        seg_layout.addLayout(auto_btns)

        # Manual Simulated RIR inline row
        man_row = QHBoxLayout()
        man_row.addWidget(QLabel("Manual RT60 (s):"))
        self.manual_rt60_edit = QLineEdit("0.5")
        self.manual_rt60_edit.setToolTip(
            "Target simulated reverberation time (seconds) for manual markers."
        )
        self.use_est_rt60_cb = QCheckBox("Use Source")
        self.use_est_rt60_cb.setToolTip(
            "Use the estimated Source RT60 value for new manual markers."
        )
        self.add_rir_marker_btn = QPushButton("+ Add Selection")
        self.add_rir_marker_btn.setToolTip(
            "Add a simulated room marker for the region currently dragged on the swapped waveform."
        )
        man_row.addWidget(self.manual_rt60_edit)
        man_row.addWidget(self.use_est_rt60_cb)
        man_row.addWidget(self.add_rir_marker_btn)
        seg_layout.addLayout(man_row)

        seg_layout.addWidget(QLabel("RIR Markers (double-click to jump):"))
        self.rir_list = QListWidget()
        self.rir_list.setMinimumHeight(80)
        self.rir_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.rir_list.setToolTip("Acoustic markers applied to each section. Double-click to seek.")
        seg_layout.addWidget(self.rir_list, 1)

        rm_row = QHBoxLayout()
        self.remove_btn = QPushButton("Remove Selected")
        self.remove_btn.setToolTip("Delete highlighted RIR markers.")
        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.setToolTip("Remove all RIR markers.")
        rm_row.addWidget(self.remove_btn)
        rm_row.addWidget(self.clear_btn)
        seg_layout.addLayout(rm_row)
        self.mode_tabs.addTab(seg_tab, "Per-Scene & Manual")

        # Mode Tab 1: Global Speech2RIR
        glob_tab = QWidget()
        glob_layout = QVBoxLayout(glob_tab)
        mix_row = QHBoxLayout()
        mix_row.addWidget(QLabel("Room Blend (Wet %):"))
        self.s2r_wet_slider = QSlider(Qt.Orientation.Horizontal)
        self.s2r_wet_slider.setRange(0, 100)
        self.s2r_wet_slider.setValue(35)
        self.s2r_wet_slider.setToolTip(
            "Controls how strongly the estimated room acoustics are blended with the dry voice.\n"
            "25%-45% sounds most natural for dialogue."
        )
        self.s2r_wet_label = QLabel("35%")
        mix_row.addWidget(self.s2r_wet_slider, 1)
        mix_row.addWidget(self.s2r_wet_label)
        glob_layout.addLayout(mix_row)
        glob_note = QLabel(
            "Estimates one room impulse response from the source video and applies it globally."
        )
        glob_note.setProperty("role", "hint")
        glob_note.setWordWrap(True)
        glob_layout.addWidget(glob_note)
        glob_layout.addStretch(1)
        self.mode_tabs.addTab(glob_tab, "Global Room")
        self.mode_tabs.setTabEnabled(1, False)

        # Mode Tab 2: Scene Detection Tuning (contextual!)
        sd_tab = QWidget()
        sd_grid = QGridLayout(sd_tab)
        sd_grid.addWidget(QLabel("Detector Algorithm:"), 0, 0)
        self.sd_detector_combo = QComboBox()
        self.sd_detector_combo.addItems(
            [
                "ContentDetector (Default)",
                "HashDetector (Faster)",
                "AdaptiveDetector",
                "HistogramDetector (Faster)",
            ]
        )
        self.sd_detector_combo.setToolTip(
            "PySceneDetect algorithm. ContentDetector is most accurate."
        )
        sd_grid.addWidget(self.sd_detector_combo, 0, 1, 1, 2)

        self.sd_auto_downscale_cb = QCheckBox("Auto Downscale Video (Recommended)")
        self.sd_auto_downscale_cb.setChecked(True)
        self.sd_auto_downscale_cb.setToolTip(
            "Automatically downscales HD/4K frames during scene detection for major speedups."
        )
        sd_grid.addWidget(self.sd_auto_downscale_cb, 1, 0, 1, 2)
        self.sd_manual_downscale_edit = QLineEdit("1")
        self.sd_manual_downscale_edit.setToolTip(
            "Manual downscale factor (>= 1) if Auto Downscale is off."
        )
        sd_grid.addWidget(self.sd_manual_downscale_edit, 1, 2)

        sd_grid.addWidget(QLabel("Sample 1 frame every (s):"), 2, 0)
        self.sd_interval_edit = QLineEdit("0.5")
        ival = QDoubleValidator(0.01, 3600.0, 2)
        ival.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.sd_interval_edit.setValidator(ival)
        self.sd_interval_edit.setToolTip(
            "Interval in seconds between analyzed frames (0.5s is fast & accurate)."
        )
        sd_grid.addWidget(self.sd_interval_edit, 2, 1)
        self.sd_frame_skip_label = QLabel("Skip: 0")
        sd_grid.addWidget(self.sd_frame_skip_label, 2, 2)

        sd_grid.addWidget(QLabel("Cut Threshold:"), 3, 0)
        self.sd_threshold_edit = QLineEdit("27.0")
        self.sd_threshold_edit.setToolTip(
            "Sensitivity threshold for ContentDetector (lower = more cuts)."
        )
        sd_grid.addWidget(self.sd_threshold_edit, 3, 1, 1, 2)
        sd_grid.setRowStretch(4, 1)
        self.mode_tabs.addTab(sd_tab, "Scene Options")

        right_layout.addWidget(self.mode_tabs, 1)

        self.apply_preview_btn = QPushButton("Step 2: Render Final Mix Preview →")
        self.apply_preview_btn.setProperty("variant", "express")
        self.apply_preview_btn.setToolTip(
            "Renders all RIR acoustics in parallel across CPU cores and opens Step 3 (Final Mix & Export)."
        )
        right_layout.addWidget(self.apply_preview_btn)
        right_scroll = QScrollArea()
        right_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        right_scroll.setWidgetResizable(True)
        right_scroll.setWidget(right_group)
        splitter.addWidget(right_scroll)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

    def _connect_signals(self) -> None:
        self.play_btn.clicked.connect(self.playRequested)
        self.pause_btn.clicked.connect(self.pauseRequested)
        self.stop_btn.clicked.connect(self.stopRequested)
        self.ab_source_btn.clicked.connect(self.abSourceRequested)
        self.zoom_out_btn.clicked.connect(self.waveform.zoom_out)
        self.zoom_in_btn.clicked.connect(self.waveform.zoom_in)
        self.reset_zoom_btn.clicked.connect(self.waveform.reset_zoom)
        self.waveform.clickedPosition.connect(self.seekRequested)
        self.waveform.selectionFinalized.connect(
            lambda _s, _e: self.addManualRirMarkerRequested.emit()
        )
        self.waveform.selectionChanged.connect(self._update_timecode)
        self.waveform.hoverPositionChanged.connect(lambda _t: self._update_timecode())

        self.environment_combo.currentIndexChanged.connect(self._on_env_changed)
        self.calc_rt60_btn.clicked.connect(self.calculateRt60Requested)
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
        self.rir_list.itemDoubleClicked.connect(
            lambda item: self.markerDoubleClicked.emit(self.rir_list.row(item))
        )
        self.sd_interval_edit.textChanged.connect(self._recalc_frame_skip)
        self.apply_preview_btn.clicked.connect(self.generatePreviewRequested)

    def _update_timecode(self, *_args: object) -> None:
        cur = format_timecode(self.waveform.playback_cursor_pos_sec)
        dur = format_timecode(self.waveform.duration_sec)
        s, e = self.waveform.get_current_selection()
        sel_txt = (
            f"{format_timecode(s)} → {format_timecode(e)} ({e - s:.1f}s)"
            if s is not None and e is not None
            else "None"
        )
        self.timecode_label.setText(f"Cursor: {cur} / {dur}  |  Selection: {sel_txt}")

    def _on_env_changed(self) -> None:
        preset = self.current_environment()
        self.room_dim_edit.setText(",".join(f"{d:g}" for d in preset.default_room_dim))
        self.environmentChanged.emit(preset)

    def current_environment(self) -> EnvironmentPreset:
        raw = self.environment_combo.currentData()
        try:
            return EnvironmentPreset(raw)
        except ValueError:
            return EnvironmentPreset.LIVING_ROOM

    def parse_room_dim(self) -> list[float]:
        dims = [float(x.strip()) for x in self.room_dim_edit.text().split(",")]
        if len(dims) != 3 or not all(d > 0 for d in dims):
            raise ValueError("Room dimensions must be three positive comma-separated numbers.")
        return dims

    def set_video_fps(self, fps: float | None) -> None:
        self._video_fps = fps
        self._recalc_frame_skip()

    def calculated_frame_skip(self) -> int:
        if self._video_fps is None or self._video_fps <= 0:
            return 0
        try:
            sec = float(self.sd_interval_edit.text().strip())
            return max(0, round(self._video_fps * sec) - 1) if sec > 0 else 0
        except ValueError:
            return 0

    def _recalc_frame_skip(self) -> None:
        if self._video_fps is None or self._video_fps <= 0:
            self.sd_frame_skip_label.setText("Skip: N/A")
        else:
            self.sd_frame_skip_label.setText(f"Skip: {self.calculated_frame_skip()}f")

    def get_scene_detect_params(self) -> SceneDetectParams:
        detector = self.sd_detector_combo.currentText().split(" ")[0]
        try:
            manual_ds = max(1, int(self.sd_manual_downscale_edit.text()))
        except ValueError:
            manual_ds = 1
        try:
            threshold = float(self.sd_threshold_edit.text())
        except ValueError:
            threshold = 27.0
        return SceneDetectParams(
            detector_name=detector,
            content_threshold=threshold,
            use_auto_downscale=self.sd_auto_downscale_cb.isChecked(),
            manual_downscale_factor=manual_ds,
            frame_skip=self.calculated_frame_skip(),
        )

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
            t_span = f"{format_timecode(m.start_s)} – {format_timecode(m.end_s)}"
            if m.mode == RirMode.SPEECH2RIR and m.s2r_rir_path:
                rt = f", RT60≈{m.estimated_rt60:.2f}s" if m.estimated_rt60 is not None else ""
                text = f"{t_span}  [S2R {int(m.effects.rir_wet_mix * 100)}%{rt}]"
                color = QColor(20, 184, 166, 90)
                lbl = Path(m.s2r_rir_path).stem
            elif m.mode == RirMode.SIMULATED:
                text = f"{t_span}  [Sim: RT60={m.simulated_rir.rt60:.2f}s]"
                color = QColor(99, 102, 241, 90)
                lbl = f"RT60 {m.simulated_rir.rt60:.2f}s"
            else:
                text = f"{t_span}  [Dry]"
                color = QColor(148, 163, 184, 70)
                lbl = "Dry"
            self.rir_list.addItem(QListWidgetItem(text))
            visuals.append(VisualMarker(m.start_s, m.end_s, color, lbl))
        self.waveform.set_visual_markers(visuals)
