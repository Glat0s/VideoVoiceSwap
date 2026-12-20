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
from videovoiceswap.domain.params import (
    AcousticTrackingParams,
    EnvironmentPreset,
    SceneDetectParams,
)
from videovoiceswap.models.acoustic_tracker import AcousticProfile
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
        self._acoustic_profile: AcousticProfile | None = None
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
            "Tip: Click 'Auto Match Room Acoustics' to track speaker movement, room RT60 & distance "
            "(DRR) on GPU and overlay the amber RT60(t) curve. Hover over the waveform to inspect live "
            "RT60/DRR, or click 'A/B: Listen Source' to compare."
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

        self.auto_acoustic_shifts_cb = QCheckBox("Auto-Track Room & Distance Shifts (RT60 + DRR)")
        self.auto_acoustic_shifts_cb.setChecked(True)
        self.auto_acoustic_shifts_cb.setToolTip(
            "Automatically scans active speech windows on GPU with Speech2RIR to detect when the\n"
            "speaker moves closer/farther from the mic or changes acoustic positions, even within\n"
            "the same room. Merges cleanly with video scene cuts when 'Use Scene Cuts' is enabled."
        )
        seg_layout.addWidget(self.auto_acoustic_shifts_cb)

        track_opts = QHBoxLayout()
        self.auto_wet_mix_cb = QCheckBox("Auto Wet Mix (DRR)")
        self.auto_wet_mix_cb.setChecked(True)
        self.auto_wet_mix_cb.setToolTip(
            "Adapts each segment's reverb wet mix from its measured Direct-to-Reverberant Ratio:\n"
            "close-miked positions get subtler reverb (~15-25%), distant positions get richer room\n"
            "reverb (~50-75%)."
        )
        self.smooth_morph_cb = QCheckBox("Smooth Morph (400ms)")
        self.smooth_morph_cb.setChecked(True)
        self.smooth_morph_cb.setToolTip(
            "Convolves each segment with warm-up audio context and blends adjacent acoustic zones\n"
            "via equal-power 400 ms crossfades so reverb tails ring smoothly as a speaker walks."
        )
        track_opts.addWidget(self.auto_wet_mix_cb)
        track_opts.addWidget(self.smooth_morph_cb)
        seg_layout.addLayout(track_opts)

        sens_row = QHBoxLayout()
        sens_row.addWidget(QLabel("Shift Sensitivity:"))
        self.shift_sensitivity_slider = QSlider(Qt.Orientation.Horizontal)
        self.shift_sensitivity_slider.setRange(1, 10)
        self.shift_sensitivity_slider.setValue(5)
        self.shift_sensitivity_slider.setToolTip(
            "Controls how readily acoustic shifts trigger a new segment:\n"
            "• 1-3 (Conservative): Only major room changes\n"
            "• 4-6 (Balanced): Room changes + clear near/far speaker movement\n"
            "• 7-10 (Responsive): Tracks subtle walking/off-axis turns"
        )
        self.shift_sensitivity_label = QLabel("5 (Balanced)")
        sens_row.addWidget(self.shift_sensitivity_slider, 1)
        sens_row.addWidget(self.shift_sensitivity_label)
        seg_layout.addLayout(sens_row)

        auto_row1 = QHBoxLayout()
        auto_row1.addWidget(QLabel("Fixed Segment (s):"))
        self.auto_seg_dur_edit = QLineEdit("20.0")
        dur_val = QDoubleValidator(1.0, 300.0, 1)
        dur_val.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.auto_seg_dur_edit.setValidator(dur_val)
        self.auto_seg_dur_edit.setEnabled(False)
        self.auto_seg_dur_edit.setToolTip(
            "Fallback chunk duration in seconds when Auto-Track Acoustic Shifts & Scene Cuts are off."
        )
        auto_row1.addWidget(self.auto_seg_dur_edit)
        self.use_scene_cuts_cb = QCheckBox("Use Scene Cuts")
        self.use_scene_cuts_cb.setEnabled(False)
        self.use_scene_cuts_cb.setToolTip(
            "Include detected video scene cuts as hard acoustic boundaries (enabled after Detect Scene Cuts)."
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
            "Scans active speech windows in a single batched GPU Speech2RIR pass, detects RT60 &\n"
            "DRR distance shifts, plots RT60(t) on the waveform, and creates adaptive RIR segments."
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
        self.auto_acoustic_shifts_cb.toggled.connect(self._on_acoustic_tracking_toggled)
        self.shift_sensitivity_slider.valueChanged.connect(self._on_sensitivity_changed)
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

    def _on_acoustic_tracking_toggled(self, checked: bool) -> None:
        self.shift_sensitivity_slider.setEnabled(checked)
        self.auto_seg_dur_edit.setEnabled(not checked)

    def _on_sensitivity_changed(self, value: int) -> None:
        tag = "Conservative" if value <= 3 else ("Balanced" if value <= 6 else "Responsive")
        self.shift_sensitivity_label.setText(f"{value} ({tag})")

    def get_acoustic_tracking_params(self) -> AcousticTrackingParams:
        return AcousticTrackingParams.from_sensitivity(
            self.shift_sensitivity_slider.value(),
            enabled=self.auto_acoustic_shifts_cb.isChecked(),
            auto_adapt_wet_mix=self.auto_wet_mix_cb.isChecked(),
            smooth_morphing=self.smooth_morph_cb.isChecked(),
        )

    def set_acoustic_tracking_params(self, params: AcousticTrackingParams) -> None:
        self.auto_acoustic_shifts_cb.setChecked(params.enabled)
        self.auto_wet_mix_cb.setChecked(params.auto_adapt_wet_mix)
        self.smooth_morph_cb.setChecked(params.smooth_morphing)
        self.shift_sensitivity_slider.setValue(max(1, min(10, int(params.sensitivity))))
        self._on_acoustic_tracking_toggled(params.enabled)
        self._on_sensitivity_changed(self.shift_sensitivity_slider.value())

    def set_acoustic_profile(self, profile: AcousticProfile | None) -> None:
        self._acoustic_profile = profile
        if profile is None:
            self.waveform.set_acoustic_curve(None, None)
        else:
            self.waveform.set_acoustic_curve(
                profile.times_s,
                profile.rt60_s,
                profile.drr_db,
                profile.change_points_s,
            )
        self._update_timecode()

    def _update_timecode(self, *_args: object) -> None:
        cur = format_timecode(self.waveform.playback_cursor_pos_sec)
        dur = format_timecode(self.waveform.duration_sec)
        s, e = self.waveform.get_current_selection()
        sel_txt = (
            f"{format_timecode(s)} → {format_timecode(e)} ({e - s:.1f}s)"
            if s is not None and e is not None
            else "None"
        )
        ac_txt = ""
        if self._acoustic_profile is not None:
            t_q = (
                self.waveform.hover_time_s
                if self.waveform.hover_time_s is not None
                else self.waveform.playback_cursor_pos_sec
            )
            rt60_v, drr_v = self._acoustic_profile.sample_at(t_q)
            parts: list[str] = []
            if rt60_v is not None:
                parts.append(f"RT60≈{rt60_v:.2f}s")
            if drr_v is not None:
                parts.append(f"DRR≈{drr_v:+.1f}dB")
            if parts:
                ac_txt = "  |  " + " · ".join(parts)
        self.timecode_label.setText(f"Cursor: {cur} / {dur}  |  Selection: {sel_txt}{ac_txt}")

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
                drr = f", DRR {m.estimated_drr_db:+.1f}dB" if m.estimated_drr_db is not None else ""
                wet_pct = int(round(m.effects.rir_wet_mix * 100))
                text = f"{t_span}  [S2R {wet_pct}%{rt}{drr}]"
                color = QColor(20, 184, 166, 90)
                lbl = (
                    f"{wet_pct}% · {m.estimated_rt60:.2f}s"
                    if m.estimated_rt60 is not None
                    else Path(m.s2r_rir_path).stem
                )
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
