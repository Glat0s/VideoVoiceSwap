"""Step 1 tab: Source waveform, manual markers, speaker diarization, and Swap Voice."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.markers import VoiceMarker
from videovoiceswap.ui.widgets.waveform import VisualMarker, WaveformWidget


class SwapTab(QWidget):
    """Step 1: Mark sections of source audio and trigger zero-shot voice conversion."""

    playRequested = Signal()
    pauseRequested = Signal()
    stopRequested = Signal()
    seekRequested = Signal(float)
    addSelectionMarkerRequested = Signal()
    markFullAudioRequested = Signal()
    removeMarkersRequested = Signal(list)  # list[int] row indices
    clearMarkersRequested = Signal()
    detectSpeakersRequested = Signal()
    applySpeakerRequested = Signal(str)
    swapVoiceRequested = Signal()

    def __init__(self, pyannote_available: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui(pyannote_available)
        self._connect_signals()

    def _build_ui(self, pyannote_available: bool) -> None:
        root = QHBoxLayout(self)

        # Left: Source Waveform & Playback
        left = QVBoxLayout()
        wf_group = QGroupBox("Source Audio (Drag to select, Scroll to zoom, Shift+Drag to pan)")
        wf_layout = QVBoxLayout(wf_group)
        self.waveform = WaveformWidget(self)
        wf_layout.addWidget(self.waveform, 1)

        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.pause_btn = QPushButton("Pause")
        self.stop_btn = QPushButton("Stop")
        self.reset_zoom_btn = QPushButton("Reset Zoom")
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.pause_btn)
        ctrl.addWidget(self.stop_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self.reset_zoom_btn)
        wf_layout.addLayout(ctrl)

        left.addWidget(wf_group, 1)
        root.addLayout(left, 2)

        # Right: Markers & Diarization
        right_group = QGroupBox("Time Markers & Speaker Diarization")
        right_layout = QVBoxLayout(right_group)

        self.sub_tabs = QTabWidget()

        manual_tab = QWidget()
        manual_layout = QVBoxLayout(manual_tab)
        top_btns = QHBoxLayout()
        self.add_sel_btn = QPushButton("Add Selection (M)")
        self.mark_full_btn = QPushButton("Mark Full Audio")
        top_btns.addWidget(self.add_sel_btn)
        top_btns.addWidget(self.mark_full_btn)
        manual_layout.addLayout(top_btns)

        manual_layout.addWidget(QLabel("Voice Conversion Markers:"))
        self.marker_list = QListWidget()
        self.marker_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        manual_layout.addWidget(self.marker_list, 1)

        rm_btns = QHBoxLayout()
        self.remove_btn = QPushButton("Remove Selected")
        self.clear_btn = QPushButton("Clear All")
        rm_btns.addWidget(self.remove_btn)
        rm_btns.addWidget(self.clear_btn)
        manual_layout.addLayout(rm_btns)
        self.sub_tabs.addTab(manual_tab, "Manual Marking")

        diar_tab = QWidget()
        diar_layout = QVBoxLayout(diar_tab)
        self.detect_speakers_btn = QPushButton("Detect Speakers (pyannote)")
        self.detect_speakers_btn.setEnabled(pyannote_available)
        if not pyannote_available:
            self.detect_speakers_btn.setToolTip("pyannote.audio is not installed.")
        diar_layout.addWidget(self.detect_speakers_btn)

        self.speaker_combo = QComboBox()
        self.speaker_combo.setPlaceholderText("Detected Speakers")
        diar_layout.addWidget(self.speaker_combo)

        self.apply_speaker_btn = QPushButton("Apply Selected Speaker's Markers")
        diar_layout.addWidget(self.apply_speaker_btn)
        diar_layout.addStretch(1)
        self.sub_tabs.addTab(diar_tab, "Speaker Diarization")

        right_layout.addWidget(self.sub_tabs, 1)

        self.swap_btn = QPushButton("Swap Voice (Process Marked Segments)")
        self.swap_btn.setStyleSheet(
            "QPushButton { background-color: #1976D2; color: white; padding: 8px; "
            "border-radius: 4px; font-weight: bold; }"
        )
        right_layout.addWidget(self.swap_btn)
        root.addWidget(right_group, 1)

    def _connect_signals(self) -> None:
        self.play_btn.clicked.connect(self.playRequested)
        self.pause_btn.clicked.connect(self.pauseRequested)
        self.stop_btn.clicked.connect(self.stopRequested)
        self.reset_zoom_btn.clicked.connect(self.waveform.reset_zoom)
        self.waveform.clickedPosition.connect(self.seekRequested)
        self.waveform.selectionFinalized.connect(
            lambda _s, _e: self.addSelectionMarkerRequested.emit()
        )

        self.add_sel_btn.clicked.connect(self.addSelectionMarkerRequested)
        self.mark_full_btn.clicked.connect(self.markFullAudioRequested)
        self.remove_btn.clicked.connect(self._emit_remove_selected)
        self.clear_btn.clicked.connect(self.clearMarkersRequested)
        self.detect_speakers_btn.clicked.connect(self.detectSpeakersRequested)
        self.apply_speaker_btn.clicked.connect(self._emit_apply_speaker)
        self.swap_btn.clicked.connect(self.swapVoiceRequested)

    def _emit_remove_selected(self) -> None:
        rows = sorted(
            [self.marker_list.row(i) for i in self.marker_list.selectedItems()], reverse=True
        )
        if rows:
            self.removeMarkersRequested.emit(rows)

    def _emit_apply_speaker(self) -> None:
        speaker_id = self.speaker_combo.currentData()
        if speaker_id:
            self.applySpeakerRequested.emit(str(speaker_id))

    def refresh_markers(self, markers: list[VoiceMarker]) -> None:
        self.marker_list.clear()
        visuals: list[VisualMarker] = []
        for m in markers:
            self.marker_list.addItem(
                QListWidgetItem(f"{m.label}: {m.start_s:.2f}s - {m.end_s:.2f}s")
            )
            color = QColor(46, 204, 113, 95) if "Speaker" in m.label else QColor(255, 165, 0, 95)
            visuals.append(VisualMarker(m.start_s, m.end_s, color, m.label))
        self.waveform.set_visual_markers(visuals)

    def set_speakers(self, speaker_segments: dict[str, list[tuple[float, float]]]) -> None:
        self.speaker_combo.clear()
        for spk_id in sorted(speaker_segments.keys()):
            self.speaker_combo.addItem(
                f"{spk_id} ({len(speaker_segments[spk_id])} segments)", spk_id
            )
