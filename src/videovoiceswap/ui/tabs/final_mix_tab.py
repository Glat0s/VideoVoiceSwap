"""Step 3 tab: Final Mix Preview, per-segment RIR/EQ/Compressor/Gain, Demucs, and Export."""

from __future__ import annotations

import contextlib
from copy import deepcopy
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
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.markers import RirMarker, RirMode, SegmentEffects
from videovoiceswap.domain.params import DemucsParams, SeparatorEngine
from videovoiceswap.ui.theme import describe_rt60, format_timecode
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
        root.setContentsMargins(6, 6, 6, 6)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # --- Left: Final Mix Preview Waveform ---
        wf_group = QGroupBox("Final Mix Preview Timeline")
        wf_layout = QVBoxLayout(wf_group)

        tip = QLabel(
            "Tip: Click any highlighted segment to fine-tune its reverb blend, EQ, or volume. "
            "Use 'A/B: Source' and 'A/B: Swapped' to compare against the original track in real time."
        )
        tip.setProperty("role", "hint")
        tip.setWordWrap(True)
        wf_layout.addWidget(tip)

        self.waveform = WaveformWidget(self)
        wf_layout.addWidget(self.waveform, 1)

        self.timecode_label = QLabel("Cursor: 00:00.0 / 00:00.0  |  Selected Segment: None")
        self.timecode_label.setProperty("role", "timecode")
        wf_layout.addWidget(self.timecode_label)

        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("Play Preview")
        self.play_btn.setToolTip("Play/pause the rendered Final Mix preview.")
        self.pause_btn = QPushButton("Pause")
        self.stop_btn = QPushButton("Stop")
        self.ab_source_btn = QPushButton("A/B: Source")
        self.ab_source_btn.setToolTip(
            "Compare with the original video audio at the exact same timestamp."
        )
        self.ab_swapped_btn = QPushButton("A/B: Dry Swapped")
        self.ab_swapped_btn.setToolTip(
            "Compare with the dry (pre-RIR) converted voice at the same timestamp."
        )
        self.zoom_out_btn = QPushButton("Zoom -")
        self.zoom_in_btn = QPushButton("Zoom +")
        self.reset_zoom_btn = QPushButton("Fit")
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.pause_btn)
        ctrl.addWidget(self.stop_btn)
        ctrl.addWidget(self.ab_source_btn)
        ctrl.addWidget(self.ab_swapped_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self.zoom_out_btn)
        ctrl.addWidget(self.zoom_in_btn)
        ctrl.addWidget(self.reset_zoom_btn)
        wf_layout.addLayout(ctrl)

        splitter.addWidget(wf_group)

        # --- Right: Per-Segment FX Rack, Demucs & Export ---
        right_group = QGroupBox("Step 3: Segment Polish, Background Mix && Export")
        right_layout = QVBoxLayout(right_group)

        seg_hdr = QHBoxLayout()
        seg_hdr.addWidget(QLabel("Segments (double-click to audition):"))
        self.apply_all_btn = QPushButton("Apply FX to All")
        self.apply_all_btn.setToolTip(
            "Copies the current segment's wet mix, EQ, dynamics, and volume settings to all segments."
        )
        self.reset_fx_btn = QPushButton("Reset FX")
        self.reset_fx_btn.setToolTip(
            "Resets the selected segment's EQ/Dynamics/Volume back to clean defaults."
        )
        seg_hdr.addStretch(1)
        seg_hdr.addWidget(self.apply_all_btn)
        seg_hdr.addWidget(self.reset_fx_btn)
        right_layout.addLayout(seg_hdr)

        self.segment_list = QListWidget()
        self.segment_list.setMinimumHeight(80)
        self.segment_list.setToolTip(
            "Select a segment to edit its acoustics/effects, or double-click to audition."
        )
        right_layout.addWidget(self.segment_list, 1)

        self.fx_tabs = QTabWidget()

        # FX Tab 0: RIR Mode & Volume
        rir_tab = QWidget()
        rir_grid = QGridLayout(rir_tab)
        rir_grid.addWidget(QLabel("RIR Mode:"), 0, 0)
        self.rir_mode_combo = QComboBox()
        self.rir_mode_combo.addItem("Speech2RIR (Matched from Source)", RirMode.SPEECH2RIR.value)
        self.rir_mode_combo.addItem("Simulated Room (ShoeBox)", RirMode.SIMULATED.value)
        self.rir_mode_combo.addItem("Dry (No Reverb)", RirMode.DRY.value)
        self.rir_mode_combo.setToolTip(
            "Explicitly choose which acoustic impulse response to apply for this segment."
        )
        rir_grid.addWidget(self.rir_mode_combo, 0, 1, 1, 2)

        rir_grid.addWidget(QLabel("RIR Wet Mix (%):"), 1, 0)
        self.wet_slider = QSlider(Qt.Orientation.Horizontal)
        self.wet_slider.setRange(0, 100)
        self.wet_slider.setValue(22)
        self.wet_slider.setToolTip(
            "Parallel aux-send reverb level (0% = dry voice, 18-28% = natural indoor room, 45%+ = large hall)."
        )
        self.wet_label = QLabel("22%")
        rir_grid.addWidget(self.wet_slider, 1, 1)
        rir_grid.addWidget(self.wet_label, 1, 2)

        rir_grid.addWidget(QLabel("Sim. RT60 (s):"), 2, 0)
        self.sim_rt60_edit = QLineEdit("0.50")
        self.sim_rt60_edit.setToolTip(
            "Reverberation decay time (seconds) when RIR Mode is 'Simulated Room'."
        )
        rir_grid.addWidget(self.sim_rt60_edit, 2, 1, 1, 2)

        rir_grid.addWidget(QLabel("Sim. Room (X,Y,Z):"), 3, 0)
        self.sim_room_edit = QLineEdit("6,4,2.8")
        self.sim_room_edit.setToolTip(
            "Simulated room dimensions in meters (Length, Width, Height)."
        )
        rir_grid.addWidget(self.sim_room_edit, 3, 1, 1, 2)

        rir_grid.addWidget(QLabel("Volume (dB):"), 4, 0)
        self.volume_edit = QLineEdit("0.0")
        self.volume_edit.setToolTip("Fine level trim in decibels (e.g. +2.0 or -1.5 dB).")
        rir_grid.addWidget(self.volume_edit, 4, 1, 1, 2)
        self.fx_tabs.addTab(rir_tab, "RIR && Volume")

        # FX Tab 1: EQ & Filter
        eq_tab = QWidget()
        eq_grid = QGridLayout(eq_tab)
        self.hp_cb = QCheckBox("High-Pass Rumble Filter (Hz):")
        self.hp_cb.setToolTip(
            "Removes sub-bass rumble/mic pops below the cutoff frequency (75 Hz recommended)."
        )
        self.hp_edit = QLineEdit("75")
        self.hp_edit.setToolTip("High-pass cutoff frequency in Hz.")
        eq_grid.addWidget(self.hp_cb, 0, 0)
        eq_grid.addWidget(self.hp_edit, 0, 1, 1, 2)

        eq_grid.addWidget(QLabel("Low Shelf (200Hz Warmth):"), 1, 0)
        self.low_shelf_slider = QSlider(Qt.Orientation.Horizontal)
        self.low_shelf_slider.setRange(-12, 12)
        self.low_shelf_slider.setToolTip(
            "Boost (+) for deeper vocal warmth or cut (-) to reduce muddiness."
        )
        self.low_shelf_label = QLabel("0 dB")
        eq_grid.addWidget(self.low_shelf_slider, 1, 1)
        eq_grid.addWidget(self.low_shelf_label, 1, 2)

        eq_grid.addWidget(QLabel("High Shelf (4kHz Presence):"), 2, 0)
        self.high_shelf_slider = QSlider(Qt.Orientation.Horizontal)
        self.high_shelf_slider.setRange(-12, 12)
        self.high_shelf_slider.setToolTip(
            "Boost (+) for vocal crispness/clarity or cut (-) to tame sibilance."
        )
        self.high_shelf_label = QLabel("0 dB")
        eq_grid.addWidget(self.high_shelf_slider, 2, 1)
        eq_grid.addWidget(self.high_shelf_label, 2, 2)
        self.fx_tabs.addTab(eq_tab, "EQ")

        # FX Tab 2: Dynamics & Gain
        dyn_tab = QWidget()
        dyn_grid = QGridLayout(dyn_tab)
        self.comp_cb = QCheckBox("Enable Broadcast Vocal Compressor (3:1)")
        self.comp_cb.setToolTip("Evens out quiet and loud words for consistent dialogue volume.")
        dyn_grid.addWidget(self.comp_cb, 0, 0, 1, 3)

        dyn_grid.addWidget(QLabel("Threshold (dB):"), 1, 0)
        self.comp_thr_slider = QSlider(Qt.Orientation.Horizontal)
        self.comp_thr_slider.setRange(-40, 0)
        self.comp_thr_slider.setValue(-18)
        self.comp_thr_slider.setToolTip(
            "Level above which compression engages (-18 dB is a natural vocal default)."
        )
        self.comp_thr_label = QLabel("-18 dB")
        dyn_grid.addWidget(self.comp_thr_slider, 1, 1)
        dyn_grid.addWidget(self.comp_thr_label, 1, 2)

        self.gain_cb = QCheckBox("Enable Extra Post-Gain")
        self.gain_cb.setToolTip("Additional gain boost/attenuation stage after RIR and EQ.")
        dyn_grid.addWidget(self.gain_cb, 2, 0, 1, 3)

        dyn_grid.addWidget(QLabel("Gain (dB):"), 3, 0)
        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        self.gain_slider.setRange(-24, 24)
        self.gain_slider.setValue(0)
        self.gain_label = QLabel("0 dB")
        dyn_grid.addWidget(self.gain_slider, 3, 1)
        dyn_grid.addWidget(self.gain_label, 3, 2)
        self.fx_tabs.addTab(dyn_tab, "Dynamics && Gain")

        right_layout.addWidget(self.fx_tabs)

        self.preview_seg_btn = QPushButton("Audition Selected Segment with FX")
        self.preview_seg_btn.setToolTip(
            "Renders and immediately plays only the currently selected segment with all RIR/EQ/Gain changes."
        )
        right_layout.addWidget(self.preview_seg_btn)

        # Studio background preservation (BS-RoFormer 3-stem default + Demucs option)
        demucs_group = QGroupBox("Original Background Preservation (BS-RoFormer / Demucs)")
        demucs_grid = QGridLayout(demucs_group)
        self.demucs_cb = QCheckBox("Keep Original Video Music, Harmonies && Ambience (Recommended)")
        self.demucs_cb.setChecked(True)
        self.demucs_cb.setToolTip(
            "Separates background music, backing harmonies, sound effects, and room tone from the "
            "original video and blends them smoothly beneath the converted lead voice."
        )
        demucs_grid.addWidget(self.demucs_cb, 0, 0, 1, 3)

        demucs_grid.addWidget(QLabel("Separator:"), 1, 0)
        self.separator_combo = QComboBox()
        for sep in SeparatorEngine:
            self.separator_combo.addItem(sep.display_name, sep.value)
        self.separator_combo.setToolTip(
            "• BS-RoFormer 3-Stem (Recommended): Studio-grade 44.1 kHz separation of lead vocals, "
            "backing harmonies, and instrumental with far less vocal bleed than Demucs.\n"
            "• Demucs (htdemucs): Classic 4-stem Meta Demucs separator."
        )
        demucs_grid.addWidget(self.separator_combo, 1, 1, 1, 2)

        demucs_grid.addWidget(QLabel("Background Level:"), 2, 0)
        self.demucs_slider = QSlider(Qt.Orientation.Horizontal)
        self.demucs_slider.setRange(0, 150)
        self.demucs_slider.setValue(100)
        self.demucs_slider.setToolTip(
            "Additive level for the original background music/ambience blended underneath full-volume\n"
            "converted vocals (100% = exact original loudness; auto-skipped on clean dialogue videos)."
        )
        self.demucs_label = QLabel("100%")
        demucs_grid.addWidget(self.demucs_slider, 2, 1)
        demucs_grid.addWidget(self.demucs_label, 2, 2)
        right_layout.addWidget(demucs_group)

        self.export_btn = QPushButton("Step 3: Export Final Video (256k AAC MP4)")
        self.export_btn.setProperty("variant", "success")
        self.export_btn.setToolTip(
            "Applies all segment acoustics/FX, blends Demucs background (if enabled), applies broadcast "
            "peak limiting (-1 dB), and muxes losslessly with the original video stream via FFmpeg."
        )
        right_layout.addWidget(self.export_btn)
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
        self.ab_swapped_btn.clicked.connect(self.abSwappedRequested)
        self.zoom_out_btn.clicked.connect(self.waveform.zoom_out)
        self.zoom_in_btn.clicked.connect(self.waveform.zoom_in)
        self.reset_zoom_btn.clicked.connect(self.waveform.reset_zoom)
        self.waveform.clickedPosition.connect(self.seekRequested)
        self.waveform.markerClicked.connect(self._on_waveform_marker_clicked)
        self.waveform.hoverPositionChanged.connect(lambda _t: self._update_timecode())

        self.segment_list.currentRowChanged.connect(self._on_row_changed)
        self.segment_list.itemDoubleClicked.connect(
            lambda _item: self._on_preview_segment_clicked()
        )
        self.apply_all_btn.clicked.connect(self._apply_fx_to_all)
        self.reset_fx_btn.clicked.connect(self._reset_selected_fx)
        self.preview_seg_btn.clicked.connect(self._on_preview_segment_clicked)
        self.export_btn.clicked.connect(self.finalExportRequested)

        self.wet_slider.valueChanged.connect(lambda v: self.wet_label.setText(f"{v}%"))
        self.low_shelf_slider.valueChanged.connect(
            lambda v: self.low_shelf_label.setText(f"{v:+d} dB")
        )
        self.high_shelf_slider.valueChanged.connect(
            lambda v: self.high_shelf_label.setText(f"{v:+d} dB")
        )
        self.comp_thr_slider.valueChanged.connect(lambda v: self.comp_thr_label.setText(f"{v} dB"))
        self.gain_slider.valueChanged.connect(lambda v: self.gain_label.setText(f"{v:+d} dB"))

        self.demucs_cb.toggled.connect(self.demucs_slider.setEnabled)
        self.demucs_cb.toggled.connect(self.separator_combo.setEnabled)
        self.demucs_slider.valueChanged.connect(lambda v: self.demucs_label.setText(f"{v}%"))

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

    def _update_timecode(self) -> None:
        cur = format_timecode(self.waveform.playback_cursor_pos_sec)
        dur = format_timecode(self.waveform.duration_sec)
        row = self.segment_list.currentRow()
        seg_txt = f"Seg {row + 1}" if 0 <= row < len(self._markers) else "None"
        self.timecode_label.setText(f"Cursor: {cur} / {dur}  |  Selected Segment: {seg_txt}")

    def set_markers(self, markers: list[RirMarker]) -> None:
        self._markers = markers
        self.segment_list.clear()
        visuals: list[VisualMarker] = []
        for idx, m in enumerate(markers):
            self.segment_list.addItem(QListWidgetItem(self._format_marker(idx, m)))
            color = (
                QColor(20, 184, 166, 90)
                if m.mode == RirMode.SPEECH2RIR
                else (
                    QColor(99, 102, 241, 90)
                    if m.mode == RirMode.SIMULATED
                    else QColor(148, 163, 184, 65)
                )
            )
            visuals.append(VisualMarker(m.start_s, m.end_s, color, f"Seg {idx + 1}"))
        self.waveform.set_visual_markers(visuals)
        if markers:
            self.segment_list.setCurrentRow(0)
        self._update_timecode()

    def _format_marker(self, idx: int, m: RirMarker) -> str:
        span = f"{format_timecode(m.start_s)}–{format_timecode(m.end_s)}"
        if m.mode == RirMode.SPEECH2RIR and m.s2r_rir_path:
            room_desc = describe_rt60(m.estimated_rt60)
            wet_pct = int(round(m.effects.rir_wet_mix * 100))
            details: list[str] = []
            if m.estimated_rt60 is not None:
                details.append(f"{m.estimated_rt60:.2f}s")
            if m.estimated_drr_db is not None:
                details.append(f"DRR {m.estimated_drr_db:+.1f}dB")
            det = f" ({', '.join(details)})" if details else f" ({Path(m.s2r_rir_path).stem})"
            tag = f"{room_desc} · Reverb {wet_pct}%{det}"
        elif m.mode == RirMode.SIMULATED:
            room_desc = describe_rt60(m.simulated_rir.rt60)
            tag = (
                f"Custom {room_desc} RT60={m.simulated_rir.rt60:.2f}s "
                f"({int(round(m.effects.rir_wet_mix * 100))}%)"
            )
        else:
            tag = "Dry (No Reverb)"
        return f"Seg {idx + 1} [{span}] · {tag} · {m.effects.volume_db:+.1f} dB"

    def _on_waveform_marker_clicked(self, start_s: float, end_s: float) -> None:
        for idx, m in enumerate(self._markers):
            if abs(m.start_s - start_s) < 0.02 and abs(m.end_s - end_s) < 0.02:
                self.segment_list.setCurrentRow(idx)
                return

    def _on_row_changed(self, row: int) -> None:
        if not (0 <= row < len(self._markers)):
            self.waveform.clear_selection()
            self._update_timecode()
            return
        m = self._markers[row]
        self.waveform.set_selection(m.start_s, m.end_s)
        self._load_marker_to_ui(m)
        self._update_timecode()
        self.segmentSelected.emit(row)

    def _load_marker_to_ui(self, m: RirMarker) -> None:
        self._loading_ui = True
        try:
            mode_idx = self.rir_mode_combo.findData(m.mode.value)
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

    def _apply_fx_to_all(self) -> None:
        self._sync_ui_to_selected_marker()
        row = self.segment_list.currentRow()
        if not (0 <= row < len(self._markers)):
            return
        src_fx = self._markers[row].effects
        for idx, m in enumerate(self._markers):
            m.effects = deepcopy(src_fx)
            item = self.segment_list.item(idx)
            if item is not None:
                item.setText(self._format_marker(idx, m))

    def _reset_selected_fx(self) -> None:
        row = self.segment_list.currentRow()
        if not (0 <= row < len(self._markers)):
            return
        self._markers[row].effects = SegmentEffects()
        self._load_marker_to_ui(self._markers[row])
        item = self.segment_list.item(row)
        if item is not None:
            item.setText(self._format_marker(row, self._markers[row]))

    def _on_preview_segment_clicked(self) -> None:
        self._sync_ui_to_selected_marker()
        row = self.segment_list.currentRow()
        if 0 <= row < len(self._markers):
            self.previewSegmentRequested.emit(row)

    def get_demucs_params(self) -> DemucsParams:
        raw_sep = self.separator_combo.currentData()
        try:
            separator = SeparatorEngine(raw_sep)
        except ValueError:
            separator = SeparatorEngine.BS_ROFORMER
        return DemucsParams(
            enabled=self.demucs_cb.isChecked(),
            background_volume_ratio=self.demucs_slider.value() / 100.0,
            separator=separator,
        )

    def set_demucs_params(self, params: DemucsParams) -> None:
        self.demucs_cb.setChecked(params.enabled)
        self.demucs_slider.setValue(int(round(params.background_volume_ratio * 100)))
        sep_idx = self.separator_combo.findData(params.separator.value)
        if sep_idx >= 0:
            self.separator_combo.setCurrentIndex(sep_idx)
