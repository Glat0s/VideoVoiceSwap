"""Step 1 tab: Source waveform, markers, enhanced speaker diarization, and VC tuning."""

from __future__ import annotations

from dataclasses import dataclass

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
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.markers import VoiceMarker
from videovoiceswap.domain.params import DereverbMethod, VCEngine, VCParams
from videovoiceswap.models.diarization import PYANNOTE_GATED_MODELS
from videovoiceswap.ui.theme import format_timecode
from videovoiceswap.ui.widgets.waveform import VisualMarker, WaveformWidget


@dataclass(frozen=True, slots=True)
class DiarizationUIOptions:
    """User-selected speaker diarization parameters from Step 1 -> Auto Speakers."""

    model_id: str = "pyannote/speaker-diarization-3.1"
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    clustering_threshold: float = 0.78
    isolate_vocals: bool = True


class SwapTab(QWidget):
    """Step 1: Mark sections of source audio, tune VC parameters, and swap voice."""

    playRequested = Signal()
    pauseRequested = Signal()
    stopRequested = Signal()
    seekRequested = Signal(float)
    addSelectionMarkerRequested = Signal()
    markFullAudioRequested = Signal()
    removeMarkersRequested = Signal(list)
    clearMarkersRequested = Signal()
    markerSelected = Signal(int)
    markerDoubleClicked = Signal(int)
    detectSpeakersRequested = Signal()
    previewSpeakerRequested = Signal(str)
    applySpeakerRequested = Signal(str)
    applySpeakersRequested = Signal(list)
    swapVoiceRequested = Signal()
    hfTokenSaved = Signal(str, bool)  # (token, remember_across_restarts)
    hfTokenCleared = Signal()
    rememberHfTokenToggled = Signal(bool)

    def __init__(
        self,
        pyannote_available: bool,
        initial_hf_token: str = "",
        hf_token_source: str = "",
        remember_hf_token: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._markers: list[VoiceMarker] = []
        self._stored_hf_token: str = ""
        self._hf_token_source: str = ""
        self._build_ui(pyannote_available, remember_hf_token=remember_hf_token)
        self._connect_signals()
        if initial_hf_token.strip():
            self.set_stored_hf_token(initial_hf_token.strip(), source=hf_token_source or "env")
        else:
            self._update_hf_token_placeholder()

    def _build_ui(self, pyannote_available: bool, *, remember_hf_token: bool = True) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # --- Left: Source Waveform & Transport ---
        wf_group = QGroupBox("Source Audio Timeline")
        wf_layout = QVBoxLayout(wf_group)

        tip = QLabel(
            "Tip: Full audio is auto-marked when you load a video. Drag on the waveform to select a range "
            "(Space to audition, M or 'Add Selection' to mark it), or use Auto Speakers to isolate one voice."
        )
        tip.setProperty("role", "hint")
        tip.setWordWrap(True)
        wf_layout.addWidget(tip)

        self.waveform = WaveformWidget(self)
        wf_layout.addWidget(self.waveform, 1)

        info_row = QHBoxLayout()
        self.timecode_label = QLabel("Cursor: 00:00.0 / 00:00.0  |  Selection: None")
        self.timecode_label.setProperty("role", "timecode")
        info_row.addWidget(self.timecode_label, 1)
        wf_layout.addLayout(info_row)

        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("Play (Space)")
        self.play_btn.setToolTip(
            "Play/pause from the playback cursor — or play strictly the selected range (Shortcut: Space)."
        )
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setToolTip("Pause source audio playback.")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip("Stop playback and return cursor to start.")
        self.zoom_out_btn = QPushButton("Zoom -")
        self.zoom_out_btn.setToolTip("Zoom out horizontally on the waveform.")
        self.zoom_in_btn = QPushButton("Zoom +")
        self.zoom_in_btn.setToolTip("Zoom in horizontally on the waveform.")
        self.reset_zoom_btn = QPushButton("Fit")
        self.reset_zoom_btn.setToolTip("Reset waveform zoom to show the full track.")
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.pause_btn)
        ctrl.addWidget(self.stop_btn)
        ctrl.addStretch(1)
        ctrl.addWidget(self.zoom_out_btn)
        ctrl.addWidget(self.zoom_in_btn)
        ctrl.addWidget(self.reset_zoom_btn)
        wf_layout.addLayout(ctrl)

        splitter.addWidget(wf_group)

        # --- Right: Markers, Diarization, and Contextual VC Tuning ---
        right_group = QGroupBox("Step 1 Controls")
        right_layout = QVBoxLayout(right_group)

        self.sub_tabs = QTabWidget()

        # Sub-tab 0: Markers
        manual_tab = QWidget()
        manual_layout = QVBoxLayout(manual_tab)
        top_btns = QHBoxLayout()
        self.add_sel_btn = QPushButton("Add Selection (M)")
        self.add_sel_btn.setToolTip(
            "Add the currently dragged waveform selection as a voice conversion segment (Shortcut: M)."
        )
        self.mark_full_btn = QPushButton("Mark Full Audio")
        self.mark_full_btn.setToolTip(
            "Replace all markers with a single segment covering the entire video audio."
        )
        top_btns.addWidget(self.add_sel_btn)
        top_btns.addWidget(self.mark_full_btn)
        manual_layout.addLayout(top_btns)

        self.marker_scope_label = QLabel("No conversion markers yet.")
        self.marker_scope_label.setProperty("role", "hint")
        self.marker_scope_label.setWordWrap(True)
        manual_layout.addWidget(self.marker_scope_label)

        manual_layout.addWidget(
            QLabel("Segments to Convert (double-click plays only that marker):")
        )
        self.marker_list = QListWidget()
        self.marker_list.setMinimumHeight(80)
        self.marker_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.marker_list.setToolTip(
            "Only these time ranges will be voice-converted; everything outside remains original audio.\n"
            "• Single-click: highlight on waveform & scrub video preview\n"
            "• Double-click: play ONLY that marker's start–end range\n"
            "• Delete key: remove selected markers"
        )
        manual_layout.addWidget(self.marker_list, 1)

        rm_btns = QHBoxLayout()
        self.play_marker_btn = QPushButton("Play Marker")
        self.play_marker_btn.setToolTip(
            "Play strictly the highlighted marker's start–end range in sync with the video preview."
        )
        self.remove_btn = QPushButton("Remove Selected (Del)")
        self.remove_btn.setToolTip("Remove highlighted marker(s) from the list.")
        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.setToolTip("Remove all voice conversion markers.")
        rm_btns.addWidget(self.play_marker_btn)
        rm_btns.addWidget(self.remove_btn)
        rm_btns.addWidget(self.clear_btn)
        manual_layout.addLayout(rm_btns)
        self.sub_tabs.addTab(manual_tab, "Markers")

        # Sub-tab 1: Enhanced Speaker Diarization (with clickable 3-repo HF checklist!)
        diar_tab = QWidget()
        diar_layout = QVBoxLayout(diar_tab)
        diar_layout.setSpacing(6)

        self.hf_terms_label = QLabel()
        self.hf_terms_label.setProperty("role", "hint")
        self.hf_terms_label.setWordWrap(True)
        self.hf_terms_label.setOpenExternalLinks(True)
        self.hf_terms_label.setTextFormat(Qt.TextFormat.RichText)
        diar_layout.addWidget(self.hf_terms_label)

        diar_grid = QGridLayout()
        diar_grid.setVerticalSpacing(4)
        diar_grid.setHorizontalSpacing(6)

        diar_grid.addWidget(QLabel("HF Token:"), 0, 0)
        token_row = QHBoxLayout()
        token_row.setSpacing(4)
        self.hf_token_edit = QLineEdit()
        self.hf_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf_token_edit.setPlaceholderText("Paste hf_... token (kept hidden once saved)")
        self.hf_token_edit.setToolTip(
            "Paste your Hugging Face Access Token (hf_...). Once saved (or after clicking Detect Speakers), "
            "this box clears automatically so the token stays completely hidden on screen while remaining active."
        )
        self.save_hf_token_btn = QPushButton("Save")
        self.save_hf_token_btn.setToolTip(
            "Store the pasted HF token and immediately clear the input box so it is never shown on screen."
        )
        self.clear_hf_token_btn = QPushButton("Clear")
        self.clear_hf_token_btn.setEnabled(False)
        self.clear_hf_token_btn.setToolTip("Remove the saved Hugging Face token.")
        token_row.addWidget(self.hf_token_edit, 1)
        token_row.addWidget(self.save_hf_token_btn)
        token_row.addWidget(self.clear_hf_token_btn)
        diar_grid.addLayout(token_row, 0, 1, 1, 3)

        self.remember_hf_token_cb = QCheckBox("Remember HF token across restarts (kept hidden)")
        self.remember_hf_token_cb.setChecked(remember_hf_token)
        self.remember_hf_token_cb.setToolTip(
            "Saves your Hugging Face token in local user settings (encoded) so you don't have to paste it "
            "again on next launch. The token is never displayed in the UI or written to project files."
        )
        diar_grid.addWidget(self.remember_hf_token_cb, 1, 1, 1, 3)

        diar_grid.addWidget(QLabel("Pipeline:"), 2, 0)
        self.diar_model_combo = QComboBox()
        self.diar_model_combo.addItem(
            "pyannote 3.1 (ResNet34-LM — Recommended)", "pyannote/speaker-diarization-3.1"
        )
        self.diar_model_combo.addItem(
            "pyannote community-1 (Pyannote 4.x)", "pyannote/speaker-diarization-community-1"
        )
        self.diar_model_combo.setToolTip(
            "Choose the pyannote speaker diarization pipeline.\n"
            "• 3.1 uses WeSpeaker ResNet34-LM embeddings and works with installed pyannote.audio 3.4.\n"
            "• community-1 requires pyannote.audio >= 4.0."
        )
        diar_grid.addWidget(self.diar_model_combo, 2, 1, 1, 3)

        diar_grid.addWidget(QLabel("Speakers:"), 3, 0)
        self.speaker_count_mode_combo = QComboBox()
        self.speaker_count_mode_combo.addItem("Auto", "auto")
        self.speaker_count_mode_combo.addItem("Exact count", "exact")
        self.speaker_count_mode_combo.addItem("Range (Min–Max)", "range")
        self.speaker_count_mode_combo.setToolTip(
            "Constrain how many speakers exist in the video to prevent over-splitting.\n"
            "• Auto: Automatic count + ResNet34-LM micro-cluster absorption.\n"
            "• Exact count: Best when you know how many people speak (e.g., 2 in an interview).\n"
            "• Range (Min–Max): Caps the maximum speaker count (e.g., 1–4)."
        )
        diar_grid.addWidget(self.speaker_count_mode_combo, 3, 1)

        self.exact_speakers_spin = QSpinBox()
        self.exact_speakers_spin.setRange(1, 20)
        self.exact_speakers_spin.setValue(2)
        self.exact_speakers_spin.setPrefix("N=")
        self.exact_speakers_spin.setToolTip("Exact number of speakers in the video.")
        diar_grid.addWidget(self.exact_speakers_spin, 3, 2)

        self.min_speakers_spin = QSpinBox()
        self.min_speakers_spin.setRange(1, 20)
        self.min_speakers_spin.setValue(1)
        self.min_speakers_spin.setPrefix("Min ")
        self.min_speakers_spin.setToolTip("Minimum expected number of speakers.")
        diar_grid.addWidget(self.min_speakers_spin, 3, 2)

        self.max_speakers_spin = QSpinBox()
        self.max_speakers_spin.setRange(1, 20)
        self.max_speakers_spin.setValue(4)
        self.max_speakers_spin.setPrefix("Max ")
        self.max_speakers_spin.setToolTip("Maximum allowed speakers (prevents phantom extra IDs).")
        diar_grid.addWidget(self.max_speakers_spin, 3, 3)

        diar_grid.addWidget(QLabel("Merge Sensitivity:"), 4, 0)
        self.cluster_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.cluster_threshold_slider.setRange(65, 90)
        self.cluster_threshold_slider.setValue(78)
        self.cluster_threshold_slider.setToolTip(
            "Controls how aggressively similar voices are merged into the same speaker ID.\n"
            "Higher values (0.78–0.86) keep one person unified across shouting, whispers, or scene cuts.\n"
            "Lower values (0.68–0.72) separate very similar voices."
        )
        self.cluster_threshold_label = QLabel("0.78")
        diar_grid.addWidget(self.cluster_threshold_slider, 4, 1, 1, 2)
        diar_grid.addWidget(self.cluster_threshold_label, 4, 3)
        diar_layout.addLayout(diar_grid)

        self.diar_isolate_vocals_cb = QCheckBox(
            "Isolate clean vocals before detection (BS-RoFormer — recommended)"
        )
        self.diar_isolate_vocals_cb.setChecked(True)
        self.diar_isolate_vocals_cb.setToolTip(
            "Removes background music and sound effects before extracting speaker embeddings so "
            "music/SFX don't create phantom speakers. Cached background is reused in Step 3 export."
        )
        diar_layout.addWidget(self.diar_isolate_vocals_cb)

        self.detect_speakers_btn = QPushButton("Detect Speakers in Source Audio")
        self.detect_speakers_btn.setEnabled(pyannote_available)
        self.detect_speakers_btn.setToolTip(
            "Runs pyannote speaker diarization on GPU with ResNet34-LM cluster consolidation."
            if pyannote_available
            else "pyannote.audio is not installed."
        )
        diar_layout.addWidget(self.detect_speakers_btn)

        diar_layout.addWidget(
            QLabel("Detected Speakers (check one or more to merge; double-click to hear):")
        )
        self.speaker_list = QListWidget()
        self.speaker_list.setMinimumHeight(76)
        self.speaker_list.setToolTip(
            "Speakers are sorted by total speaking time (main speaker first).\n"
            "• Double-click or click 'Preview Speaker' to hear & see who that ID is.\n"
            "• Check multiple rows if one person was split across two IDs."
        )
        diar_layout.addWidget(self.speaker_list, 1)

        spk_btns = QHBoxLayout()
        self.preview_speaker_btn = QPushButton("Preview Speaker")
        self.preview_speaker_btn.setEnabled(False)
        self.preview_speaker_btn.setToolTip(
            "Plays the selected speaker's clearest ~4s clip in sync with the Video Preview."
        )
        self.apply_speaker_btn = QPushButton("Apply Checked Speaker(s) as Markers")
        self.apply_speaker_btn.setEnabled(False)
        self.apply_speaker_btn.setToolTip(
            "Combines all checked speaker turns (merging brief pauses) into your conversion marker list."
        )
        spk_btns.addWidget(self.preview_speaker_btn)
        spk_btns.addWidget(self.apply_speaker_btn, 1)
        diar_layout.addLayout(spk_btns)
        self.sub_tabs.addTab(diar_tab, "Auto Speakers")

        # Sub-tab 2: Voice Conversion Tuning (multi-engine & contextual!)
        vc_tab = QWidget()
        vc_layout = QVBoxLayout(vc_tab)
        vc_grid = QGridLayout()

        vc_grid.addWidget(QLabel("VC Engine:"), 0, 0)
        self.engine_combo = QComboBox()
        for eng in VCEngine:
            self.engine_combo.addItem(eng.display_name, eng.value)
        self.engine_combo.setToolTip(
            "Choose the zero-shot voice conversion model:\n"
            "• Seed-VC v2.0 (22kHz): Ultra-clean spoken dialogue + optional accent/style transfer.\n"
            "• YingMusic-SVC (44.1kHz): Best for singing & expressive vocals (Flow-GRPO + F0 adaptor).\n"
            "• Seed-VC v1 F0 (44.1kHz): Classic pitch-conditioned singing model (v2 EMA weights).\n"
            "• Vevo2 FM (24kHz): Independent unified speech & singing flow-matching model.\n"
            "• Seed-VC v1 (22kHz): Fast speech conversion for quick drafts."
        )
        vc_grid.addWidget(self.engine_combo, 0, 1, 1, 2)

        vc_grid.addWidget(QLabel("Diffusion Steps:"), 1, 0)
        self.diffusion_slider = QSlider(Qt.Orientation.Horizontal)
        self.diffusion_slider.setRange(10, 100)
        self.diffusion_slider.setValue(35)
        self.diffusion_slider.setToolTip(
            "Number of flow-matching diffusion steps (default: 35).\n"
            "Higher = cleaner timbre & fewer artifacts; 30-45 is the sweet spot."
        )
        self.diffusion_label = QLabel("35")
        vc_grid.addWidget(self.diffusion_slider, 1, 1)
        vc_grid.addWidget(self.diffusion_label, 1, 2)

        vc_grid.addWidget(QLabel("CFG Rate:"), 2, 0)
        self.cfg_slider = QSlider(Qt.Orientation.Horizontal)
        self.cfg_slider.setRange(10, 200)
        self.cfg_slider.setValue(70)
        self.cfg_slider.setToolTip(
            "Classifier-Free Guidance strength (default: 0.70).\n"
            "Higher follows target speaker timbre more strongly; too high (>1.2) can sound harsh."
        )
        self.cfg_label = QLabel("0.70")
        vc_grid.addWidget(self.cfg_slider, 2, 1)
        vc_grid.addWidget(self.cfg_label, 2, 2)

        self.intelligibility_title_lbl = QLabel("Intelligibility CFG:")
        vc_grid.addWidget(self.intelligibility_title_lbl, 3, 0)
        self.intelligibility_slider = QSlider(Qt.Orientation.Horizontal)
        self.intelligibility_slider.setRange(0, 100)
        self.intelligibility_slider.setValue(70)
        self.intelligibility_slider.setToolTip(
            "Seed-VC v2.0 content intelligibility CFG (default: 0.70).\n"
            "Higher preserves crisp pronunciation; lower emphasizes target voice coloration."
        )
        self.intelligibility_label = QLabel("0.70")
        vc_grid.addWidget(self.intelligibility_slider, 3, 1)
        vc_grid.addWidget(self.intelligibility_label, 3, 2)

        vc_grid.addWidget(QLabel("Pitch Shift (st):"), 4, 0)
        self.pitch_slider = QSlider(Qt.Orientation.Horizontal)
        self.pitch_slider.setRange(-12, 12)
        self.pitch_slider.setValue(0)
        self.pitch_slider.setToolTip(
            "Manual semitone pitch shift (active on F0 / Singing engines: YingMusic-SVC, Seed-VC F0, Vevo2)."
        )
        self.pitch_label = QLabel("0")
        vc_grid.addWidget(self.pitch_slider, 4, 1)
        vc_grid.addWidget(self.pitch_label, 4, 2)

        vc_grid.addWidget(QLabel("Length Adjust:"), 5, 0)
        self.length_slider = QSlider(Qt.Orientation.Horizontal)
        self.length_slider.setRange(50, 150)
        self.length_slider.setValue(100)
        self.length_slider.setToolTip(
            "Speech speed multiplier (keep at 1.00 for accurate video lip-sync!)."
        )
        self.length_label = QLabel("1.00")
        vc_grid.addWidget(self.length_slider, 5, 1)
        vc_grid.addWidget(self.length_label, 5, 2)
        vc_layout.addLayout(vc_grid)

        self.convert_style_cb = QCheckBox("Convert Accent && Speaking Style (Seed-VC v2.0 AR)")
        self.convert_style_cb.setToolTip(
            "Enables Seed-VC v2.0's autoregressive style converter to also transfer accent, "
            "cadence, and emotional delivery from the reference voice (slightly slower)."
        )
        self.isolate_vocals_cb = QCheckBox("Isolate Lead Vocals Before VC (BS-RoFormer 3-Stem)")
        self.isolate_vocals_cb.setToolTip(
            "Separates clean lead vocals from backing harmonies & background music before conversion.\n"
            "Strongly recommended for singing or noisy videos; the cached background is automatically "
            "reused in Final Export without running separation twice."
        )
        self.f0_checkbox = QCheckBox("Use F0 Conditioned Model (44.1 kHz / Singing)")
        self.f0_checkbox.setToolTip(
            "Toggles the 44.1 kHz RMVPE pitch-conditioned Seed-VC v1 singing model."
        )
        self.auto_f0_checkbox = QCheckBox("Auto-Match Target Pitch Range (F0)")
        self.auto_f0_checkbox.setChecked(True)
        self.auto_f0_checkbox.setToolTip(
            "Automatically aligns median source pitch to match the target voice's natural pitch."
        )
        self.match_loudness_cb = QCheckBox("Auto-Match Original Segment Loudness (Recommended)")
        self.match_loudness_cb.setChecked(True)
        self.match_loudness_cb.setToolTip(
            "Matches converted voice RMS loudness to the original dialogue segment so swapped sections "
            "blend naturally without sudden volume jumps."
        )
        self.reduce_echo_cb = QCheckBox("Auto-Reduce Heavy Source Echo Before VC")
        self.reduce_echo_cb.setChecked(True)
        self.reduce_echo_cb.setToolTip(
            "When a source segment has heavy reverberation (RT60 above threshold), automatically "
            "dereverberates it before voice conversion so room echo doesn't degrade vocal clarity."
        )
        dereverb_row = QHBoxLayout()
        dereverb_row.addWidget(QLabel("Echo Cleanup Method:"))
        self.dereverb_combo = QComboBox()
        for dm in DereverbMethod:
            if dm != DereverbMethod.OFF:
                self.dereverb_combo.addItem(dm.display_name, dm.value)
        self.dereverb_combo.setToolTip(
            "Choose how heavy source room echo is cleaned before conversion:\n"
            "• Auto (Recommended): Uses singing-safe WPE for F0/singing engines (preserves vibrato & "
            "harmonics with zero neural hallucination) and ClearVoice SE for speech-only engines.\n"
            "• WPE Linear Prediction: Pure statistical late-reverb removal; zero voice distortion.\n"
            "• ClearVoice SE: Deep neural speech denoising + dereverberation for noisy rooms."
        )
        dereverb_row.addWidget(self.dereverb_combo, 1)

        thr_row = QHBoxLayout()
        thr_row.addWidget(QLabel("Echo Cleanup RT60 Threshold (s):"))
        self.echo_rt60_edit = QLineEdit("0.85")
        self.echo_rt60_edit.setToolTip(
            "Segments with genuine reverberation above this RT60 (default: 0.85s and DRR < +8 dB) get pre-cleaned."
        )
        thr_row.addWidget(self.echo_rt60_edit)

        vc_layout.addWidget(self.convert_style_cb)
        vc_layout.addWidget(self.isolate_vocals_cb)
        vc_layout.addWidget(self.f0_checkbox)
        vc_layout.addWidget(self.auto_f0_checkbox)
        vc_layout.addWidget(self.match_loudness_cb)
        vc_layout.addWidget(self.reduce_echo_cb)
        vc_layout.addLayout(dereverb_row)
        vc_layout.addLayout(thr_row)
        vc_layout.addStretch(1)
        self.sub_tabs.addTab(vc_tab, "VC Tuning")

        right_layout.addWidget(self.sub_tabs, 1)

        self.active_vc_summary_label = QLabel()
        self.active_vc_summary_label.setProperty("role", "summary_pill")
        self.active_vc_summary_label.setWordWrap(True)
        self.active_vc_summary_label.setToolTip(
            "Currently active voice conversion engine & key settings. Change presets above or "
            "open the 'VC Tuning' tab to customize."
        )
        right_layout.addWidget(self.active_vc_summary_label)

        self.swap_btn = QPushButton("Step 1: Swap Voice on Marked Segments")
        self.swap_btn.setProperty("variant", "primary")
        self.swap_btn.setToolTip(
            "Converts ONLY the marked segments using the active VC engine (unmarked audio stays original) "
            "and advances to Step 2 (Room Acoustics)."
        )
        right_layout.addWidget(self.swap_btn)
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
        self.zoom_out_btn.clicked.connect(self.waveform.zoom_out)
        self.zoom_in_btn.clicked.connect(self.waveform.zoom_in)
        self.reset_zoom_btn.clicked.connect(self.waveform.reset_zoom)
        self.waveform.clickedPosition.connect(self.seekRequested)
        self.waveform.markerClicked.connect(self._on_waveform_marker_clicked)
        self.waveform.selectionChanged.connect(self._update_timecode)
        self.waveform.hoverPositionChanged.connect(lambda _t: self._update_timecode())

        self.add_sel_btn.clicked.connect(self.addSelectionMarkerRequested)
        self.mark_full_btn.clicked.connect(self.markFullAudioRequested)
        self.play_marker_btn.clicked.connect(self._emit_play_selected_marker)
        self.remove_btn.clicked.connect(self._emit_remove_selected)
        self.clear_btn.clicked.connect(self.clearMarkersRequested)
        self.marker_list.currentRowChanged.connect(self._on_marker_row_selected)
        self.marker_list.itemDoubleClicked.connect(
            lambda item: self.markerDoubleClicked.emit(self.marker_list.row(item))
        )

        self.hf_token_edit.returnPressed.connect(self.commit_typed_hf_token)
        self.hf_token_edit.textChanged.connect(lambda _t: self._update_hf_token_placeholder())
        self.save_hf_token_btn.clicked.connect(self.commit_typed_hf_token)
        self.clear_hf_token_btn.clicked.connect(self._on_clear_hf_token_clicked)
        self.remember_hf_token_cb.toggled.connect(self.rememberHfTokenToggled)
        self.diar_model_combo.currentIndexChanged.connect(self._refresh_hf_terms_links)
        self.speaker_count_mode_combo.currentIndexChanged.connect(self._update_speaker_count_ui)
        self.cluster_threshold_slider.valueChanged.connect(
            lambda v: self.cluster_threshold_label.setText(f"{v / 100.0:.2f}")
        )
        self.detect_speakers_btn.clicked.connect(self.detectSpeakersRequested)
        self.preview_speaker_btn.clicked.connect(self._emit_preview_speaker)
        self.speaker_list.itemDoubleClicked.connect(self._on_speaker_double_clicked)
        self.apply_speaker_btn.clicked.connect(self._emit_apply_speakers)
        self.swap_btn.clicked.connect(self.swapVoiceRequested)

        self.diffusion_slider.valueChanged.connect(self._on_vc_summary_changed)
        self.cfg_slider.valueChanged.connect(lambda v: self.cfg_label.setText(f"{v / 100.0:.2f}"))
        self.intelligibility_slider.valueChanged.connect(
            lambda v: self.intelligibility_label.setText(f"{v / 100.0:.2f}")
        )
        self.pitch_slider.valueChanged.connect(lambda v: self.pitch_label.setText(str(v)))
        self.length_slider.valueChanged.connect(
            lambda v: self.length_label.setText(f"{v / 100.0:.2f}")
        )
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        self.f0_checkbox.toggled.connect(self._on_f0_checkbox_toggled)
        self.auto_f0_checkbox.toggled.connect(self._update_vc_summary)
        self.isolate_vocals_cb.toggled.connect(self._update_vc_summary)
        self.convert_style_cb.toggled.connect(self._update_vc_summary)
        self.reduce_echo_cb.toggled.connect(self._on_reduce_echo_toggled)

        self._refresh_hf_terms_links()
        self._update_speaker_count_ui()
        # Initialize default engine (Seed-VC v1 44.1 kHz Singing) and contextual controls
        self.set_vc_params(VCParams())

    def _update_hf_token_placeholder(self) -> None:
        if self._stored_hf_token:
            if self._hf_token_source == "saved":
                self.hf_token_edit.setPlaceholderText(
                    "Saved HF token active (hidden) — paste new token to replace"
                )
            elif self._hf_token_source == "env":
                self.hf_token_edit.setPlaceholderText(
                    "HF_TOKEN active from .env (hidden) — paste token to override"
                )
            else:
                self.hf_token_edit.setPlaceholderText(
                    "Session HF token active (hidden) — paste new token to replace"
                )
        else:
            self.hf_token_edit.setPlaceholderText("Paste hf_... token (kept hidden once saved)")
        self.clear_hf_token_btn.setEnabled(bool(self._stored_hf_token or self.hf_token_edit.text()))

    def set_stored_hf_token(self, token: str, source: str = "saved") -> None:
        """Store HF token internally while keeping the input field completely empty/hidden."""
        cleaned = token.strip()
        self._stored_hf_token = cleaned
        self._hf_token_source = source if cleaned else ""
        self.hf_token_edit.clear()
        self._update_hf_token_placeholder()

    def get_hf_token(self) -> str:
        """Return typed token if present, otherwise the hidden stored token."""
        typed = self.hf_token_edit.text().strip()
        return typed if typed else self._stored_hf_token

    def commit_typed_hf_token(self) -> str:
        """Move any typed token into hidden storage, clear the field, and emit hfTokenSaved."""
        typed = self.hf_token_edit.text().strip()
        if typed:
            remember = self.remember_hf_token_cb.isChecked()
            self.set_stored_hf_token(typed, source="saved" if remember else "session")
            self.hfTokenSaved.emit(typed, remember)
            return typed
        return self._stored_hf_token

    def _on_clear_hf_token_clicked(self) -> None:
        self._stored_hf_token = ""
        self._hf_token_source = ""
        self.hf_token_edit.clear()
        self._update_hf_token_placeholder()
        self.hfTokenCleared.emit()

    def _refresh_hf_terms_links(self) -> None:
        model_id = str(self.diar_model_combo.currentData() or "pyannote/speaker-diarization-3.1")
        repos = PYANNOTE_GATED_MODELS.get(
            model_id, ((model_id, f"https://huggingface.co/{model_id}"),)
        )
        links = " · ".join(
            f'<a href="{url}" style="color:#60a5fa;">{i}. {name.split("/", 1)[-1]}</a>'
            for i, (name, url) in enumerate(repos, start=1)
        )
        n_repos = len(repos)
        plural = f"all {n_repos} gated models" if n_repos > 1 else "the gated model"
        self.hf_terms_label.setText(
            f"Accept terms on {plural} on Hugging Face before detecting speakers:<br>"
            f"{links} · "
            '<a href="https://huggingface.co/settings/tokens" style="color:#34d399;">Get Free Token</a>'
        )

    def _update_speaker_count_ui(self) -> None:
        mode = str(self.speaker_count_mode_combo.currentData() or "auto")
        self.exact_speakers_spin.setVisible(mode == "exact")
        self.min_speakers_spin.setVisible(mode == "range")
        self.max_speakers_spin.setVisible(mode == "range")

    def get_diarization_options(self) -> DiarizationUIOptions:
        model_id = str(self.diar_model_combo.currentData() or "pyannote/speaker-diarization-3.1")
        mode = str(self.speaker_count_mode_combo.currentData() or "auto")
        num_spk: int | None = None
        min_spk: int | None = None
        max_spk: int | None = None
        if mode == "exact":
            num_spk = self.exact_speakers_spin.value()
        elif mode == "range":
            min_spk = self.min_speakers_spin.value()
            max_spk = max(min_spk, self.max_speakers_spin.value())
        return DiarizationUIOptions(
            model_id=model_id,
            num_speakers=num_spk,
            min_speakers=min_spk,
            max_speakers=max_spk,
            clustering_threshold=self.cluster_threshold_slider.value() / 100.0,
            isolate_vocals=self.diar_isolate_vocals_cb.isChecked(),
        )

    def _on_waveform_marker_clicked(self, start_s: float, end_s: float) -> None:
        for idx, m in enumerate(self._markers):
            if abs(m.start_s - start_s) < 0.02 and abs(m.end_s - end_s) < 0.02:
                self.marker_list.setCurrentRow(idx)
                return

    def _on_marker_row_selected(self, row: int) -> None:
        if 0 <= row < len(self._markers):
            self.markerSelected.emit(row)

    def _emit_play_selected_marker(self) -> None:
        row = self.marker_list.currentRow()
        if 0 <= row < len(self._markers):
            self.markerDoubleClicked.emit(row)

    def _on_vc_summary_changed(self, v: int) -> None:
        self.diffusion_label.setText(str(v))
        self._update_vc_summary()

    def _update_vc_summary(self, *_args: object) -> None:
        eng = self.current_engine()
        steps = self.diffusion_slider.value()
        tags: list[str] = [f"{steps} steps"]
        if eng.supports_singing_f0:
            tags.append(
                "Singing/F0 Auto-Pitch" if self.auto_f0_checkbox.isChecked() else "Singing/F0"
            )
        if self.isolate_vocals_cb.isChecked():
            tags.append("Vocal Isolation")
        if eng == VCEngine.SEED_VC_V2 and self.convert_style_cb.isChecked():
            tags.append("AR Style")
        self.active_vc_summary_label.setText(f"Active: {eng.display_name} · {' · '.join(tags)}")

    def current_engine(self) -> VCEngine:
        raw = self.engine_combo.currentData()
        try:
            return VCEngine(raw)
        except ValueError:
            return VCEngine.SEED_VC_V1_SINGING

    def _on_engine_changed(self) -> None:
        eng = self.current_engine()
        is_v2 = eng == VCEngine.SEED_VC_V2
        supports_f0 = eng.supports_singing_f0

        self.f0_checkbox.blockSignals(True)
        self.f0_checkbox.setChecked(supports_f0)
        self.f0_checkbox.setVisible(
            eng in (VCEngine.SEED_VC_V1_SPEECH, VCEngine.SEED_VC_V1_SINGING)
        )
        self.f0_checkbox.blockSignals(False)

        self.convert_style_cb.setVisible(is_v2)
        self.intelligibility_title_lbl.setVisible(is_v2)
        self.intelligibility_slider.setVisible(is_v2)
        self.intelligibility_label.setVisible(is_v2)

        self.auto_f0_checkbox.setEnabled(supports_f0)
        self.pitch_slider.setEnabled(supports_f0)
        self._update_vc_summary()

    def _on_f0_checkbox_toggled(self, checked: bool) -> None:
        eng = self.current_engine()
        if eng in (VCEngine.SEED_VC_V1_SPEECH, VCEngine.SEED_VC_V1_SINGING):
            target = VCEngine.SEED_VC_V1_SINGING if checked else VCEngine.SEED_VC_V1_SPEECH
            idx = self.engine_combo.findData(target.value)
            if idx >= 0 and idx != self.engine_combo.currentIndex():
                self.engine_combo.setCurrentIndex(idx)

    def _update_timecode(self, *_args: object) -> None:
        cur = format_timecode(self.waveform.playback_cursor_pos_sec)
        dur = format_timecode(self.waveform.duration_sec)
        s, e = self.waveform.get_current_selection()
        if s is not None and e is not None:
            sel_txt = f"{format_timecode(s)} → {format_timecode(e)} ({e - s:.1f}s)"
        else:
            sel_txt = "None"
        self.timecode_label.setText(f"Cursor: {cur} / {dur}  |  Selection: {sel_txt}")

    def _emit_remove_selected(self) -> None:
        rows = sorted(
            [self.marker_list.row(i) for i in self.marker_list.selectedItems()], reverse=True
        )
        if rows:
            self.removeMarkersRequested.emit(rows)

    def _selected_speaker_id(self) -> str | None:
        item = self.speaker_list.currentItem()
        if item is not None:
            spk = item.data(Qt.ItemDataRole.UserRole)
            if spk:
                return str(spk)
        if self.speaker_list.count() > 0:
            first = self.speaker_list.item(0)
            if first is not None and first.data(Qt.ItemDataRole.UserRole):
                return str(first.data(Qt.ItemDataRole.UserRole))
        return None

    def get_checked_speaker_ids(self) -> list[str]:
        checked: list[str] = []
        for idx in range(self.speaker_list.count()):
            item = self.speaker_list.item(idx)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                spk = item.data(Qt.ItemDataRole.UserRole)
                if spk:
                    checked.append(str(spk))
        return checked

    def _emit_preview_speaker(self) -> None:
        spk = self._selected_speaker_id()
        if spk:
            self.previewSpeakerRequested.emit(spk)

    def _on_speaker_double_clicked(self, item: QListWidgetItem) -> None:
        spk = item.data(Qt.ItemDataRole.UserRole)
        if spk:
            self.previewSpeakerRequested.emit(str(spk))

    def _emit_apply_speakers(self) -> None:
        ids = self.get_checked_speaker_ids()
        if not ids:
            cur = self._selected_speaker_id()
            if cur:
                ids = [cur]
        if ids:
            self.applySpeakersRequested.emit(ids)
            if len(ids) == 1:
                self.applySpeakerRequested.emit(ids[0])

    def _on_reduce_echo_toggled(self, checked: bool) -> None:
        self.dereverb_combo.setEnabled(checked)
        self.echo_rt60_edit.setEnabled(checked)

    def get_vc_params(self) -> VCParams:
        try:
            thr = float(self.echo_rt60_edit.text())
        except ValueError:
            thr = 0.65
        engine = self.current_engine()
        raw_dm = self.dereverb_combo.currentData()
        try:
            dereverb_method = DereverbMethod(raw_dm)
        except ValueError:
            dereverb_method = DereverbMethod.AUTO
        return VCParams(
            engine=engine,
            diffusion_steps=self.diffusion_slider.value(),
            length_adjust=self.length_slider.value() / 100.0,
            inference_cfg_rate=self.cfg_slider.value() / 100.0,
            intelligibility_cfg_rate=self.intelligibility_slider.value() / 100.0,
            convert_style=self.convert_style_cb.isChecked(),
            isolate_vocals_before_vc=self.isolate_vocals_cb.isChecked(),
            f0_condition=engine.supports_singing_f0,
            auto_f0_adjust=self.auto_f0_checkbox.isChecked(),
            pitch_shift=self.pitch_slider.value(),
            reduce_source_echo=self.reduce_echo_cb.isChecked(),
            dereverb_method=dereverb_method,
            source_echo_rt60_threshold=thr,
            match_source_loudness=self.match_loudness_cb.isChecked(),
        )

    def set_vc_params(self, params: VCParams) -> None:
        resolved = params.resolved_engine()
        eng_idx = self.engine_combo.findData(resolved.value)
        if eng_idx >= 0:
            self.engine_combo.blockSignals(True)
            self.engine_combo.setCurrentIndex(eng_idx)
            self.engine_combo.blockSignals(False)
        self._on_engine_changed()

        self.diffusion_slider.setValue(params.diffusion_steps)
        self.length_slider.setValue(int(round(params.length_adjust * 100)))
        self.cfg_slider.setValue(int(round(params.inference_cfg_rate * 100)))
        self.intelligibility_slider.setValue(int(round(params.intelligibility_cfg_rate * 100)))
        self.convert_style_cb.setChecked(params.convert_style)
        self.isolate_vocals_cb.setChecked(params.isolate_vocals_before_vc)
        self.pitch_slider.setValue(params.pitch_shift)
        self.auto_f0_checkbox.setChecked(params.auto_f0_adjust)
        self.match_loudness_cb.setChecked(params.match_source_loudness)
        self.reduce_echo_cb.setChecked(params.reduce_source_echo)
        dm_idx = self.dereverb_combo.findData(params.dereverb_method.value)
        if dm_idx >= 0:
            self.dereverb_combo.setCurrentIndex(dm_idx)
        self._on_reduce_echo_toggled(params.reduce_source_echo)
        self.echo_rt60_edit.setText(f"{params.source_echo_rt60_threshold:g}")
        self._update_vc_summary()

    def refresh_markers(self, markers: list[VoiceMarker]) -> None:
        self._markers = list(markers)
        self.marker_list.setUpdatesEnabled(False)
        self.marker_list.blockSignals(True)
        try:
            self.marker_list.clear()
            visuals: list[VisualMarker] = []
            total_marked_s = 0.0
            for m in markers:
                total_marked_s += m.duration_s
                self.marker_list.addItem(
                    QListWidgetItem(
                        f"{m.label}: {format_timecode(m.start_s)} – {format_timecode(m.end_s)} ({m.duration_s:.1f}s)"
                    )
                )
                color = (
                    QColor(34, 197, 94, 90) if "Speaker" in m.label else QColor(245, 158, 11, 90)
                )
                visuals.append(VisualMarker(m.start_s, m.end_s, color, m.label))
        finally:
            self.marker_list.blockSignals(False)
            self.marker_list.setUpdatesEnabled(True)
        self.waveform.set_visual_markers(visuals)

        dur = self.waveform.duration_sec
        if not markers:
            self.marker_scope_label.setText(
                "No conversion markers yet (Step 1 will auto-mark full audio if empty)."
            )
        elif dur > 0 and total_marked_s >= dur - 0.25:
            self.marker_scope_label.setText(
                f"Will convert full audio ({format_timecode(total_marked_s)})."
            )
        else:
            dur_str = f" of {format_timecode(dur)}" if dur > 0 else ""
            self.marker_scope_label.setText(
                f"Will convert ONLY {len(markers)} marker(s) · {format_timecode(total_marked_s)}"
                f"{dur_str} (unmarked audio stays original)."
            )

    def clear_speakers(self) -> None:
        self.speaker_list.clear()
        self.preview_speaker_btn.setEnabled(False)
        self.apply_speaker_btn.setEnabled(False)

    def set_speakers(self, speaker_segments: dict[str, list[tuple[float, float]]]) -> None:
        self.speaker_list.clear()
        ranked = sorted(
            speaker_segments.items(),
            key=lambda kv: sum(max(0.0, e - s) for s, e in kv[1]),
            reverse=True,
        )
        for idx, (spk_id, turns) in enumerate(ranked):
            total_s = sum(max(0.0, e - s) for s, e in turns)
            item = QListWidgetItem(
                f"{spk_id} — {format_timecode(total_s)} ({len(turns)} turn{'s' if len(turns) != 1 else ''})"
            )
            item.setData(Qt.ItemDataRole.UserRole, spk_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            # Pre-check the primary (longest-speaking) speaker for 1-click convenience
            item.setCheckState(Qt.CheckState.Checked if idx == 0 else Qt.CheckState.Unchecked)
            self.speaker_list.addItem(item)
        has_any = len(ranked) > 0
        if has_any:
            self.speaker_list.setCurrentRow(0)
        self.preview_speaker_btn.setEnabled(has_any)
        self.apply_speaker_btn.setEnabled(has_any)
