"""Step 2 tab: Intuitive automatic room acoustics matching, RT60(t) overlay, and manual overrides."""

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
    AcousticsMode,
    AcousticTrackingParams,
    EnvironmentPreset,
    SceneDetectParams,
)
from videovoiceswap.models.acoustic_tracker import AcousticProfile
from videovoiceswap.ui.theme import describe_distance, describe_rt60, format_timecode
from videovoiceswap.ui.widgets.waveform import VisualMarker, WaveformWidget


class RirTab(QWidget):
    """Step 2: Match room acoustics automatically with plain-English controls & expert overrides."""

    playRequested = Signal()
    pauseRequested = Signal()
    stopRequested = Signal()
    abSourceRequested = Signal()
    seekRequested = Signal(float)
    environmentChanged = Signal(EnvironmentPreset)
    acousticsModeChanged = Signal(AcousticsMode)
    wetIntensityChanged = Signal(float)
    calculateRt60Requested = Signal()
    globalS2rToggled = Signal(bool)
    detectSceneCutsRequested = Signal()
    autoGenerateRirRequested = Signal()
    addManualRirMarkerRequested = Signal()
    removeRirMarkersRequested = Signal(list)
    clearRirMarkersRequested = Signal()
    markerSelected = Signal(int)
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
        self._source_rt60: float | None = None
        self._syncing_mode = False
        self._build_ui()
        self._connect_signals()
        self._apply_mode_visibility()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # --- Left: Swapped Audio Waveform + Acoustic Curve + A/B Comparison ---
        wf_group = QGroupBox("Swapped Audio Timeline && Live Room Echo Curve")
        wf_layout = QVBoxLayout(wf_group)

        tip = QLabel(
            "Room Acoustics automatically matches your new voice to the video's real room echo and "
            "speaker distance. Hover the amber curve to inspect echo levels, or click 'A/B: Listen Source'."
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
        self.play_btn.setToolTip("Play/pause the voice-swapped audio track (Space).")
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

        # --- Right: Streamlined Step 2 Room Acoustics Controls ---
        right_group = QGroupBox("Step 2: Room Acoustics (Automatic & Easy)")
        right_layout = QVBoxLayout(right_group)
        right_layout.setSpacing(6)

        # 1. Plain-English Acoustic Status Card + Re-measure button
        summary_row = QHBoxLayout()
        self.room_summary_label = QLabel("Load a video & run Step 1 to auto-match room acoustics.")
        self.room_summary_label.setProperty("role", "acoustic_card")
        self.room_summary_label.setWordWrap(True)
        self.room_summary_label.setToolTip(
            "Plain-English summary of the detected room echo (RT60) and speaker movement zones."
        )
        self.calc_rt60_btn = QPushButton("Re-scan")
        self.calc_rt60_btn.setToolTip(
            "Quickly re-measure the original video's room reverberation (RT60) on GPU/CPU."
        )
        summary_row.addWidget(self.room_summary_label, 1)
        summary_row.addWidget(self.calc_rt60_btn)
        right_layout.addLayout(summary_row)

        # 2. Single Plain-English Acoustics Mode Selector
        mode_row = QHBoxLayout()
        mode_lbl = QLabel("Acoustics Mode:")
        mode_lbl.setToolTip("Choose how room reverb should match your video.")
        self.acoustics_mode_combo = QComboBox()
        for mode in AcousticsMode:
            self.acoustics_mode_combo.addItem(mode.display_name, mode.value)
        if not self._s2r_available:
            self.acoustics_mode_combo.setCurrentIndex(
                self.acoustics_mode_combo.findData(AcousticsMode.MANUAL.value)
            )
        self.acoustics_mode_combo.setToolTip(
            "• Auto: Track Speaker Movement & Rooms (Recommended): Automatically detects when the\n"
            "  speaker moves closer/farther or changes rooms, adapts reverb strength, and morphs smoothly.\n"
            "• Auto: Single Static Room: Fast single-room acoustic match for fixed-camera talking heads.\n"
            "• Outdoor / Dry Voice: Applies no room reverb (best for outdoor clips or clean studio voiceover).\n"
            "• Manual / Custom Room Zones: Draw your own custom room segments on the waveform."
        )
        mode_row.addWidget(mode_lbl)
        mode_row.addWidget(self.acoustics_mode_combo, 1)
        right_layout.addLayout(mode_row)

        # Backward-compatible hidden-synced global checkbox (also shown in Advanced tab)
        self.use_global_s2r_cb = QCheckBox(
            "Single Static Room (Global Speech2RIR)"
            if self._s2r_available
            else "Speech2RIR Unavailable"
        )
        self.use_global_s2r_cb.setEnabled(self._s2r_available)
        self.use_global_s2r_cb.setVisible(False)

        # 3. Two Focused Tabs: "Easy Auto Setup" (default) vs "Manual & Advanced"
        self.mode_tabs = QTabWidget()

        # --- Tab 0: Easy Auto Setup ---
        easy_tab = QWidget()
        easy_layout = QVBoxLayout(easy_tab)
        easy_layout.setSpacing(6)

        self.auto_rir_btn = QPushButton("Auto-Match Room Acoustics Now (Fast GPU)")
        self.auto_rir_btn.setEnabled(False)
        self.auto_rir_btn.setProperty("variant", "primary")
        self.auto_rir_btn.setToolTip(
            "Automatically analyzes room echo & speaker distance across the video in seconds,\n"
            "splits on speaker movement and camera cuts, plots the amber RT60(t) curve, and\n"
            "builds calibrated Speech2RIR zones with smooth 400 ms reverb morphing."
        )
        easy_layout.addWidget(self.auto_rir_btn)

        # Adaptive Reverb Strength multiplier slider (visible in Auto Adaptive mode)
        self._adaptive_wet_widget = QWidget()
        aw_row = QHBoxLayout(self._adaptive_wet_widget)
        aw_row.setContentsMargins(0, 0, 0, 0)
        aw_lbl = QLabel("Reverb Strength:")
        aw_lbl.setToolTip(
            "Master scale over the auto-detected room reverb strength across all zones.\n"
            "100% = Natural automatic match · 0% = Dry · 150% = Extra room ambience."
        )
        self.wet_intensity_slider = QSlider(Qt.Orientation.Horizontal)
        self.wet_intensity_slider.setRange(0, 150)
        self.wet_intensity_slider.setValue(100)
        self.wet_intensity_slider.setToolTip(aw_lbl.toolTip())
        self.wet_intensity_label = QLabel("100% (Auto)")
        aw_row.addWidget(aw_lbl)
        aw_row.addWidget(self.wet_intensity_slider, 1)
        aw_row.addWidget(self.wet_intensity_label)
        easy_layout.addWidget(self._adaptive_wet_widget)

        # Static Room Blend slider (visible in Single Static Room mode)
        self._global_wet_widget = QWidget()
        gw_row = QHBoxLayout(self._global_wet_widget)
        gw_row.setContentsMargins(0, 0, 0, 0)
        gw_lbl = QLabel("Room Reverb Blend:")
        gw_lbl.setToolTip(
            "Controls how strongly the estimated static room echo is blended with the voice.\n"
            "15%-30% sounds most natural for spoken dialogue in parallel aux-send mode."
        )
        self.s2r_wet_slider = QSlider(Qt.Orientation.Horizontal)
        self.s2r_wet_slider.setRange(0, 100)
        self.s2r_wet_slider.setValue(22)
        self.s2r_wet_slider.setToolTip(gw_lbl.toolTip())
        self.s2r_wet_label = QLabel("22%")
        gw_row.addWidget(gw_lbl)
        gw_row.addWidget(self.s2r_wet_slider, 1)
        gw_row.addWidget(self.s2r_wet_label)
        easy_layout.addWidget(self._global_wet_widget)

        # Two simple checkboxes for Easy Auto mode
        self._easy_toggles_widget = QWidget()
        et_layout = QVBoxLayout(self._easy_toggles_widget)
        et_layout.setContentsMargins(0, 0, 0, 0)
        et_layout.setSpacing(4)
        self.smooth_morph_cb = QCheckBox("Smoothly morph reverb when speaker moves (400 ms)")
        self.smooth_morph_cb.setChecked(True)
        self.smooth_morph_cb.setToolTip(
            "Convolves each zone with warm-up audio context and crossfades smoothly across\n"
            "boundaries so reverb tails never cut off abruptly when a speaker walks."
        )
        self.auto_scene_cuts_cb = QCheckBox("Also split on video camera/scene cuts (PySceneDetect)")
        self.auto_scene_cuts_cb.setChecked(self._scenedetect_available)
        self.auto_scene_cuts_cb.setEnabled(self._scenedetect_available)
        self.auto_scene_cuts_cb.setToolTip(
            "Automatically runs PySceneDetect during Auto-Match so camera switches between\n"
            "different rooms get instant clean acoustic boundaries (no extra clicks needed)."
        )
        et_layout.addWidget(self.smooth_morph_cb)
        et_layout.addWidget(self.auto_scene_cuts_cb)
        easy_layout.addWidget(self._easy_toggles_widget)

        # Dry mode friendly note (visible only in Outdoor / Dry mode)
        self._dry_note_label = QLabel(
            "Outdoor / Dry mode active: your converted voice will stay completely clean without "
            "added room reverb. Click the button below to proceed straight to Final Mix & Export."
        )
        self._dry_note_label.setProperty("role", "hint")
        self._dry_note_label.setWordWrap(True)
        easy_layout.addWidget(self._dry_note_label)

        # Detected / Active Acoustic Zones List
        self._zones_header_lbl = QLabel(
            "Detected Acoustic Zones (double-click plays only that zone):"
        )
        easy_layout.addWidget(self._zones_header_lbl)
        self.rir_list = QListWidget()
        self.rir_list.setMinimumHeight(80)
        self.rir_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.rir_list.setToolTip(
            "Room acoustic zones applied across your video. Double-click any zone to jump & listen."
        )
        easy_layout.addWidget(self.rir_list, 1)

        self._zone_btns_widget = QWidget()
        rm_row = QHBoxLayout(self._zone_btns_widget)
        rm_row.setContentsMargins(0, 0, 0, 0)
        self.play_zone_btn = QPushButton("Play Zone")
        self.play_zone_btn.setToolTip(
            "Play strictly the selected acoustic zone's start–end range in sync with Video Preview."
        )
        self.remove_btn = QPushButton("Remove Selected")
        self.remove_btn.setToolTip("Delete highlighted acoustic zone(s).")
        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.setToolTip("Remove all acoustic zones.")
        rm_row.addWidget(self.play_zone_btn)
        rm_row.addWidget(self.remove_btn)
        rm_row.addWidget(self.clear_btn)
        easy_layout.addWidget(self._zone_btns_widget)

        self.mode_tabs.addTab(easy_tab, "Easy Auto Setup")

        # --- Tab 1: Manual & Advanced ---
        adv_tab = QWidget()
        adv_layout = QVBoxLayout(adv_tab)
        adv_layout.setSpacing(6)

        # Tracking fine-tuning
        track_grp = QGroupBox("Adaptive Tracking Tuning")
        track_lay = QVBoxLayout(track_grp)
        track_lay.setSpacing(4)
        self.auto_acoustic_shifts_cb = QCheckBox("Auto-Track Room && Distance Shifts (RT60 + DRR)")
        self.auto_acoustic_shifts_cb.setChecked(True)
        self.auto_acoustic_shifts_cb.setToolTip(
            "Detects sustained RT60 & speaker-distance (DRR) changes automatically.\n"
            "Uncheck to fall back to fixed-interval chunking below."
        )
        self.auto_wet_mix_cb = QCheckBox("Auto-adapt Reverb Mix from Mic Distance (DRR)")
        self.auto_wet_mix_cb.setChecked(True)
        self.auto_wet_mix_cb.setToolTip(
            "Close-miked positions automatically receive subtler reverb (~15-30%);\n"
            "distant/reverberant positions receive richer room reverb (~50-75%)."
        )
        sens_row = QHBoxLayout()
        sens_row.addWidget(QLabel("Movement Sensitivity:"))
        self.shift_sensitivity_slider = QSlider(Qt.Orientation.Horizontal)
        self.shift_sensitivity_slider.setRange(1, 10)
        self.shift_sensitivity_slider.setValue(5)
        self.shift_sensitivity_slider.setToolTip(
            "1-3: Only major room changes · 4-6: Balanced (default) · 7-10: Tracks subtle movement."
        )
        self.shift_sensitivity_label = QLabel("5 (Balanced)")
        sens_row.addWidget(self.shift_sensitivity_slider, 1)
        sens_row.addWidget(self.shift_sensitivity_label)

        fb_row = QHBoxLayout()
        fb_row.addWidget(QLabel("Fixed Fallback Chunk (s):"))
        self.auto_seg_dur_edit = QLineEdit("20.0")
        dur_val = QDoubleValidator(1.0, 300.0, 1)
        dur_val.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.auto_seg_dur_edit.setValidator(dur_val)
        self.auto_seg_dur_edit.setEnabled(False)
        self.auto_seg_dur_edit.setToolTip(
            "Chunk duration in seconds used only if Auto-Track Acoustic Shifts is unchecked."
        )
        fb_row.addWidget(self.auto_seg_dur_edit)
        track_lay.addWidget(self.auto_acoustic_shifts_cb)
        track_lay.addWidget(self.auto_wet_mix_cb)
        track_lay.addLayout(sens_row)
        track_lay.addLayout(fb_row)
        adv_layout.addWidget(track_grp)

        # Manual Simulated Room Controls
        man_grp = QGroupBox("Manual Simulated Room Zones (Drag Waveform to Mark)")
        man_grid = QGridLayout(man_grp)
        man_grid.setVerticalSpacing(4)
        man_grid.addWidget(QLabel("Room Preset:"), 0, 0)
        self.environment_combo = QComboBox()
        for preset in EnvironmentPreset:
            self.environment_combo.addItem(preset.value, preset.value)
        self.environment_combo.setToolTip(
            "Default room size preset for manually added simulated ShoeBox zones."
        )
        man_grid.addWidget(self.environment_combo, 0, 1)

        man_grid.addWidget(QLabel("Size (X,Y,Z m):"), 0, 2)
        self.room_dim_edit = QLineEdit("6,4,2.8")
        self.room_dim_edit.setToolTip(
            "Simulated room dimensions in meters (Length, Width, Height)."
        )
        man_grid.addWidget(self.room_dim_edit, 0, 3)

        man_grid.addWidget(QLabel("Source RT60 (s):"), 1, 0)
        self.rt60_display_edit = QLineEdit()
        self.rt60_display_edit.setReadOnly(True)
        self.rt60_display_edit.setPlaceholderText("Auto / N/A")
        self.rt60_display_edit.setToolTip(
            "Measured reverberation decay time (RT60 in seconds) of the original video."
        )
        man_grid.addWidget(self.rt60_display_edit, 1, 1)

        man_grid.addWidget(QLabel("Manual RT60 (s):"), 1, 2)
        self.manual_rt60_edit = QLineEdit("0.5")
        self.manual_rt60_edit.setToolTip("Target RT60 (seconds) for manually added zones.")
        man_grid.addWidget(self.manual_rt60_edit, 1, 3)

        self.use_est_rt60_cb = QCheckBox("Use Source RT60")
        self.use_est_rt60_cb.setToolTip("Automatically use the measured Source RT60 value.")
        self.add_rir_marker_btn = QPushButton("+ Add Dragged Selection")
        self.add_rir_marker_btn.setToolTip(
            "Add a manual simulated room zone covering your current waveform selection."
        )
        man_grid.addWidget(self.use_est_rt60_cb, 2, 0, 1, 2)
        man_grid.addWidget(self.add_rir_marker_btn, 2, 2, 1, 2)
        adv_layout.addWidget(man_grp)

        # Scene Cut Detection Tuning
        sd_grp = QGroupBox("Video Scene Cut Detection (PySceneDetect)")
        sd_grid = QGridLayout(sd_grp)
        sd_grid.setVerticalSpacing(4)
        self.detect_scenes_btn = QPushButton("Detect Scene Cuts Now")
        self.detect_scenes_btn.setEnabled(self._scenedetect_available)
        self.detect_scenes_btn.setToolTip(
            "Pre-scan the video for visual camera cuts (normally runs automatically in Easy Auto)."
        )
        self.use_scene_cuts_cb = QCheckBox("Use Detected Cuts")
        self.use_scene_cuts_cb.setEnabled(False)
        self.use_scene_cuts_cb.setToolTip("Include already-detected scene cuts as hard boundaries.")
        sd_grid.addWidget(self.detect_scenes_btn, 0, 0, 1, 2)
        sd_grid.addWidget(self.use_scene_cuts_cb, 0, 2)

        sd_grid.addWidget(QLabel("Detector:"), 1, 0)
        self.sd_detector_combo = QComboBox()
        self.sd_detector_combo.addItems(
            [
                "ContentDetector (Default)",
                "HashDetector (Faster)",
                "AdaptiveDetector",
                "HistogramDetector (Faster)",
            ]
        )
        sd_grid.addWidget(self.sd_detector_combo, 1, 1, 1, 2)

        self.sd_auto_downscale_cb = QCheckBox("Auto Downscale (Faster)")
        self.sd_auto_downscale_cb.setChecked(True)
        self.sd_manual_downscale_edit = QLineEdit("1")
        sd_grid.addWidget(self.sd_auto_downscale_cb, 2, 0, 1, 2)
        sd_grid.addWidget(self.sd_manual_downscale_edit, 2, 2)

        sd_grid.addWidget(QLabel("Sample Every (s):"), 3, 0)
        self.sd_interval_edit = QLineEdit("0.5")
        ival = QDoubleValidator(0.01, 3600.0, 2)
        ival.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.sd_interval_edit.setValidator(ival)
        self.sd_frame_skip_label = QLabel("Skip: 0")
        sd_grid.addWidget(self.sd_interval_edit, 3, 1)
        sd_grid.addWidget(self.sd_frame_skip_label, 3, 2)

        sd_grid.addWidget(QLabel("Cut Threshold:"), 4, 0)
        self.sd_threshold_edit = QLineEdit("27.0")
        sd_grid.addWidget(self.sd_threshold_edit, 4, 1, 1, 2)
        adv_layout.addWidget(sd_grp)
        adv_layout.addStretch(1)

        self.mode_tabs.addTab(adv_tab, "Manual && Advanced")
        right_layout.addWidget(self.mode_tabs, 1)

        # 4. Express Step 2 -> Step 3 Button
        self.apply_preview_btn = QPushButton("Step 2: Apply Acoustics && Open Final Mix →")
        self.apply_preview_btn.setProperty("variant", "express")
        self.apply_preview_btn.setToolTip(
            "Applies your matched room acoustics with smooth 400 ms reverb morphing\n"
            "(auto-matching first if needed) and opens Step 3 (Final Mix & Export)."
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
        self.waveform.selectionFinalized.connect(self._on_waveform_selection_finalized)
        self.waveform.selectionChanged.connect(self._update_timecode)
        self.waveform.hoverPositionChanged.connect(lambda _t: self._update_timecode())

        self.acoustics_mode_combo.currentIndexChanged.connect(self._on_acoustics_mode_changed)
        self.environment_combo.currentIndexChanged.connect(self._on_env_changed)
        self.calc_rt60_btn.clicked.connect(self.calculateRt60Requested)
        self.use_global_s2r_cb.toggled.connect(self._on_legacy_global_toggled)
        self.auto_acoustic_shifts_cb.toggled.connect(self._on_acoustic_tracking_toggled)
        self.shift_sensitivity_slider.valueChanged.connect(self._on_sensitivity_changed)
        self.wet_intensity_slider.valueChanged.connect(self._on_wet_intensity_changed)
        self.s2r_wet_slider.valueChanged.connect(lambda v: self.s2r_wet_label.setText(f"{v}%"))
        self.use_est_rt60_cb.toggled.connect(
            lambda checked: self.manual_rt60_edit.setEnabled(not checked)
        )
        self.detect_scenes_btn.clicked.connect(self.detectSceneCutsRequested)
        self.auto_rir_btn.clicked.connect(self.autoGenerateRirRequested)
        self.add_rir_marker_btn.clicked.connect(self.addManualRirMarkerRequested)
        self.play_zone_btn.clicked.connect(
            lambda: (
                self.markerDoubleClicked.emit(self.rir_list.currentRow())
                if self.rir_list.currentRow() >= 0
                else None
            )
        )
        self.remove_btn.clicked.connect(self._emit_remove_selected)
        self.clear_btn.clicked.connect(self.clearRirMarkersRequested)
        self.rir_list.currentRowChanged.connect(
            lambda row: self.markerSelected.emit(row) if row >= 0 else None
        )
        self.rir_list.itemDoubleClicked.connect(
            lambda item: self.markerDoubleClicked.emit(self.rir_list.row(item))
        )
        self.sd_interval_edit.textChanged.connect(self._recalc_frame_skip)
        self.apply_preview_btn.clicked.connect(self.generatePreviewRequested)

    def _on_waveform_selection_finalized(self, _start_s: float, _end_s: float) -> None:
        if self.current_acoustics_mode() == AcousticsMode.MANUAL:
            self.addManualRirMarkerRequested.emit()

    # --- Mode & Plain-English Summary Management ---

    def current_acoustics_mode(self) -> AcousticsMode:
        raw = self.acoustics_mode_combo.currentData()
        try:
            return AcousticsMode(raw)
        except ValueError:
            return AcousticsMode.AUTO_ADAPTIVE

    def set_acoustics_mode(self, mode: AcousticsMode) -> None:
        idx = self.acoustics_mode_combo.findData(mode.value)
        if idx >= 0 and idx != self.acoustics_mode_combo.currentIndex():
            self.acoustics_mode_combo.setCurrentIndex(idx)
        else:
            self._apply_mode_visibility()

    def _on_acoustics_mode_changed(self) -> None:
        if self._syncing_mode:
            return
        mode = self.current_acoustics_mode()
        self._syncing_mode = True
        try:
            self.use_global_s2r_cb.blockSignals(True)
            self.use_global_s2r_cb.setChecked(mode == AcousticsMode.AUTO_STATIC)
            self.use_global_s2r_cb.blockSignals(False)
            if mode == AcousticsMode.MANUAL:
                self.mode_tabs.setCurrentIndex(1)
            else:
                self.mode_tabs.setCurrentIndex(0)
        finally:
            self._syncing_mode = False
        self._apply_mode_visibility()
        self.acousticsModeChanged.emit(mode)
        self.globalS2rToggled.emit(mode == AcousticsMode.AUTO_STATIC)

    def _on_legacy_global_toggled(self, checked: bool) -> None:
        if self._syncing_mode:
            return
        self._syncing_mode = True
        try:
            target = AcousticsMode.AUTO_STATIC if checked else AcousticsMode.AUTO_ADAPTIVE
            idx = self.acoustics_mode_combo.findData(target.value)
            if idx >= 0:
                self.acoustics_mode_combo.setCurrentIndex(idx)
        finally:
            self._syncing_mode = False
        self._apply_mode_visibility()
        self.globalS2rToggled.emit(checked)

    def _apply_mode_visibility(self) -> None:
        mode = self.current_acoustics_mode()
        is_adaptive = mode == AcousticsMode.AUTO_ADAPTIVE
        is_static = mode == AcousticsMode.AUTO_STATIC
        is_dry = mode == AcousticsMode.DRY

        self.auto_rir_btn.setVisible(is_adaptive)
        self._adaptive_wet_widget.setVisible(is_adaptive)
        self._easy_toggles_widget.setVisible(is_adaptive)
        self._global_wet_widget.setVisible(is_static)
        self._dry_note_label.setVisible(is_dry)
        show_zones = not is_static and not is_dry
        self._zones_header_lbl.setVisible(show_zones)
        self.rir_list.setVisible(show_zones)
        self._zone_btns_widget.setVisible(show_zones)

        if is_dry:
            self.apply_preview_btn.setText("Step 2: Continue Dry to Final Mix →")
        elif is_static:
            self.apply_preview_btn.setText("Step 2: Apply Static Room && Open Final Mix →")
        else:
            self.apply_preview_btn.setText("Step 2: Apply Acoustics && Open Final Mix →")

    def _on_wet_intensity_changed(self, value: int) -> None:
        if value == 0:
            txt = "0% (Dry)"
        elif value == 100:
            txt = "100% (Auto)"
        elif value < 100:
            txt = f"{value}% (Subtle)"
        else:
            txt = f"{value}% (Strong)"
        self.wet_intensity_label.setText(txt)
        self.wetIntensityChanged.emit(value / 100.0)

    def _on_acoustic_tracking_toggled(self, checked: bool) -> None:
        self.shift_sensitivity_slider.setEnabled(checked)
        self.auto_seg_dur_edit.setEnabled(not checked)

    def _on_sensitivity_changed(self, value: int) -> None:
        tag = "Conservative" if value <= 3 else ("Balanced" if value <= 6 else "Responsive")
        self.shift_sensitivity_label.setText(f"{value} ({tag})")

    def set_source_rt60_summary(self, rt60: float | None, *, skipped: bool = False) -> None:
        self._source_rt60 = rt60
        if rt60 is not None:
            self.rt60_display_edit.setText(f"{rt60:.3f}")
            desc = describe_rt60(rt60)
            self.room_summary_label.setText(
                f"Source Room: {desc} (RT60 ≈ {rt60:.2f}s) — Ready to auto-match"
            )
        elif skipped:
            self.rt60_display_edit.setText("Skipped")
            self.room_summary_label.setText(
                "Source RT60 skipped on load — click Auto-Match or Re-scan anytime."
            )
        else:
            self.rt60_display_edit.setText("N/A")
            self.room_summary_label.setText(
                "Ready — Auto-Match will analyze room echo & speaker distance automatically."
            )

    def get_acoustic_tracking_params(self) -> AcousticTrackingParams:
        return AcousticTrackingParams.from_sensitivity(
            self.shift_sensitivity_slider.value(),
            enabled=self.auto_acoustic_shifts_cb.isChecked(),
            auto_adapt_wet_mix=self.auto_wet_mix_cb.isChecked(),
            smooth_morphing=self.smooth_morph_cb.isChecked(),
            wet_intensity_scale=self.wet_intensity_slider.value() / 100.0,
            auto_include_scene_cuts=self.auto_scene_cuts_cb.isChecked(),
        )

    def set_acoustic_tracking_params(self, params: AcousticTrackingParams) -> None:
        self.auto_acoustic_shifts_cb.setChecked(params.enabled)
        self.auto_wet_mix_cb.setChecked(params.auto_adapt_wet_mix)
        self.smooth_morph_cb.setChecked(params.smooth_morphing)
        self.auto_scene_cuts_cb.setChecked(
            params.auto_include_scene_cuts and self._scenedetect_available
        )
        self.wet_intensity_slider.blockSignals(True)
        self.wet_intensity_slider.setValue(int(round(params.wet_intensity_scale * 100)))
        self.wet_intensity_slider.blockSignals(False)
        self._on_wet_intensity_changed(self.wet_intensity_slider.value())
        self.shift_sensitivity_slider.setValue(max(1, min(10, int(params.sensitivity))))
        self._on_acoustic_tracking_toggled(params.enabled)
        self._on_sensitivity_changed(self.shift_sensitivity_slider.value())

    def set_acoustic_profile(self, profile: AcousticProfile | None) -> None:
        self._acoustic_profile = profile
        if profile is None:
            self.waveform.set_acoustic_curve(None, None)
            if self._source_rt60 is not None:
                self.set_source_rt60_summary(self._source_rt60)
        else:
            self.waveform.set_acoustic_curve(
                profile.times_s,
                profile.rt60_s,
                profile.drr_db,
                profile.change_points_s,
            )
            min_r, max_r, _, _ = profile.summary_ranges()
            n_shifts = len(profile.change_points_s)
            n_zones = n_shifts + 1
            if min_r is not None and max_r is not None:
                if abs(max_r - min_r) < 0.12:
                    range_txt = f"{describe_rt60(min_r)} ({min_r:.2f}s)"
                else:
                    range_txt = (
                        f"{describe_rt60(min_r)} ({min_r:.2f}s) → "
                        f"{describe_rt60(max_r)} ({max_r:.2f}s)"
                    )
                shift_txt = f"{n_shifts} acoustic shift(s)" if n_shifts > 0 else "steady room"
                self.room_summary_label.setText(
                    f"Matched {n_zones} zone(s) ({shift_txt}) · {range_txt}"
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
                parts.append(f"{describe_rt60(rt60_v)} (RT60≈{rt60_v:.2f}s)")
            if drr_v is not None:
                dist = describe_distance(drr_v)
                parts.append(f"{dist} · DRR≈{drr_v:+.1f}dB" if dist else f"DRR≈{drr_v:+.1f}dB")
            if parts:
                ac_txt = "  |  " + " · ".join(parts)
        self.timecode_label.setText(f"Cursor: {cur} / {dur}  |  Selection: {sel_txt}{ac_txt}")

    def _on_env_changed(self) -> None:
        preset = self.current_environment()
        self.room_dim_edit.setText(",".join(f"{d:g}" for d in preset.default_room_dim))
        if preset == EnvironmentPreset.OUTSIDE:
            self.set_acoustics_mode(AcousticsMode.DRY)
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
                room_desc = describe_rt60(m.estimated_rt60)
                wet_pct = int(round(m.effects.rir_wet_mix * 100))
                details: list[str] = []
                if m.estimated_rt60 is not None:
                    details.append(f"{m.estimated_rt60:.2f}s")
                if m.estimated_drr_db is not None:
                    details.append(f"DRR {m.estimated_drr_db:+.1f}dB")
                det_str = f" ({', '.join(details)})" if details else ""
                text = f"{t_span}  ·  {room_desc} · Reverb {wet_pct}%{det_str}"
                color = QColor(20, 184, 166, 90)
                lbl = (
                    f"{wet_pct}% · {m.estimated_rt60:.2f}s"
                    if m.estimated_rt60 is not None
                    else Path(m.s2r_rir_path).stem
                )
            elif m.mode == RirMode.SIMULATED:
                room_desc = describe_rt60(m.simulated_rir.rt60)
                text = f"{t_span}  ·  Custom {room_desc} (RT60={m.simulated_rir.rt60:.2f}s)"
                color = QColor(99, 102, 241, 90)
                lbl = f"RT60 {m.simulated_rir.rt60:.2f}s"
            else:
                text = f"{t_span}  ·  Dry Voice (No Reverb)"
                color = QColor(148, 163, 184, 70)
                lbl = "Dry"
            self.rir_list.addItem(QListWidgetItem(text))
            visuals.append(VisualMarker(m.start_s, m.end_s, color, lbl))
        self.waveform.set_visual_markers(visuals)
