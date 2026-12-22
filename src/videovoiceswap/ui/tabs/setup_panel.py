"""Top project bar, quality presets, one-click auto export, and live workflow stepper."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.domain.params import QualityPreset


class SetupPanel(QWidget):
    """Clean top workspace header: Project Files + Quality Preset + One-Click Auto Pipeline."""

    selectVideoRequested = Signal()
    selectTargetAudioRequested = Signal()
    playTargetAudioRequested = Signal()
    cleanTargetAudioRequested = Signal()
    selectOutputDirRequested = Signal()
    openOutputDirRequested = Signal()
    qualityPresetChanged = Signal(QualityPreset)
    autoProcessRequested = Signal()
    openPerformanceDialogRequested = Signal()
    openAutomationDialogRequested = Signal()
    privacyModeToggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        # --- Left Card: Project Files ---
        files_group = QGroupBox("Project Files")
        files_grid = QGridLayout(files_group)
        files_grid.setContentsMargins(6, 4, 6, 4)
        files_grid.setVerticalSpacing(4)
        files_grid.setHorizontalSpacing(6)

        lbl_vid = QLabel("Source Video:")
        lbl_vid.setToolTip("The input video (.mp4, .mkv, .mov, .avi) whose voice you want to swap.")
        self.video_edit = QLineEdit()
        self.video_edit.setReadOnly(True)
        self.video_edit.setPlaceholderText("Select an input video to begin...")
        self.video_edit.setToolTip("Currently loaded source video.")
        self.video_btn = QPushButton("Browse Video...")
        self.video_btn.setToolTip(
            "Select the source video file. Audio will be extracted via FFmpeg and full audio auto-marked."
        )
        self.privacy_btn = QPushButton("Hide Names")
        self.privacy_btn.setCheckable(True)
        self.privacy_btn.setToolTip(
            "Privacy Mode: hide source video, target voice, and output file names/paths on screen "
            "while keeping them loaded (great for screenshots or screen sharing)."
        )
        files_grid.addWidget(lbl_vid, 0, 0)
        files_grid.addWidget(self.video_edit, 0, 1)
        files_grid.addWidget(self.privacy_btn, 0, 2)
        files_grid.addWidget(self.video_btn, 0, 3)

        lbl_tgt = QLabel("Target Voice:")
        lbl_tgt.setToolTip(
            "A clean 5-25 second reference voice clip (.wav, .mp3, .flac, .m4a) of the target speaker."
        )
        self.target_edit = QLineEdit()
        self.target_edit.setReadOnly(True)
        self.target_edit.setPlaceholderText("Select a 5-25s clean reference voice clip...")
        self.target_edit.setToolTip(
            "Reference voice used for zero-shot conversion. Cleaner clips give better timbre similarity."
        )
        self.target_btn = QPushButton("Browse Voice...")
        self.target_btn.setToolTip(
            "Choose the target voice audio file. Non-WAV files (MP3/M4A/FLAC) are converted automatically."
        )
        self.play_target_btn = QPushButton("Listen")
        self.play_target_btn.setEnabled(False)
        self.play_target_btn.setToolTip("Preview the currently selected target reference voice.")
        self.clean_target_btn = QPushButton("Clean Noise")
        self.clean_target_btn.setEnabled(False)
        self.clean_target_btn.setToolTip(
            "Run ClearVoice (MossFormer2 48kHz) speech enhancement to strip background noise/reverb "
            "from the target reference voice for cleaner conversion."
        )
        files_grid.addWidget(lbl_tgt, 1, 0)
        files_grid.addWidget(self.target_edit, 1, 1)
        files_grid.addWidget(self.play_target_btn, 1, 2)
        tgt_btns = QHBoxLayout()
        tgt_btns.setSpacing(4)
        tgt_btns.addWidget(self.target_btn)
        tgt_btns.addWidget(self.clean_target_btn)
        files_grid.addLayout(tgt_btns, 1, 3)

        lbl_out = QLabel("Output Folder:")
        lbl_out.setToolTip("Folder where the exported MP4 video will be saved.")
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setReadOnly(True)
        self.output_dir_edit.setPlaceholderText("Select an output folder for exported videos...")
        self.output_dir_btn = QPushButton("Choose Folder...")
        self.output_dir_btn.setToolTip("Select the destination folder for exported MP4 videos.")
        self.open_output_btn = QPushButton("Open")
        self.open_output_btn.setEnabled(False)
        self.open_output_btn.setToolTip("Open the output folder in your system file explorer.")
        files_grid.addWidget(lbl_out, 2, 0)
        files_grid.addWidget(self.output_dir_edit, 2, 1, 1, 2)
        out_btns = QHBoxLayout()
        out_btns.setSpacing(4)
        out_btns.addWidget(self.output_dir_btn)
        out_btns.addWidget(self.open_output_btn)
        files_grid.addLayout(out_btns, 2, 3)
        files_grid.setColumnStretch(1, 1)

        top_row.addWidget(files_group, 3)

        # --- Right Card: Quality Preset & One-Click Auto Pipeline ---
        express_group = QGroupBox("Smart Quality && Express Export")
        express_layout = QVBoxLayout(express_group)
        express_layout.setContentsMargins(6, 4, 6, 4)
        express_layout.setSpacing(5)

        preset_row = QHBoxLayout()
        preset_lbl = QLabel("Quality Preset:")
        preset_lbl.setToolTip("Applies curated best-quality defaults for Seed-VC voice conversion.")
        self.quality_combo = QComboBox()
        for preset in QualityPreset:
            self.quality_combo.addItem(preset.value, preset.value)
        self.quality_combo.setToolTip(
            "• Recommended: Seed-VC v1 Singing (44.1 kHz F0): Best all-round quality, expressive pitch/singing, "
            "and fast RTX speed (35 steps, RMVPE F0 + global speaker pitch alignment).\n"
            "• Natural Dialogue Speech (Seed-VC v1 22 kHz — Classic): Original WaveNet speech model without F0 "
            "pitch warping — ideal for clean spoken dialogue & multi-speaker videos.\n"
            "• Pro Singing / Loud Music (YingMusic-SVC 44.1 kHz): Flow-GRPO singing VC + automatic BS-RoFormer "
            "lead-vocal isolation for songs with heavy accompaniment.\n"
            "• Clean Dialogue Speech (Seed-VC v2.0 22 kHz): Ultra-clean spoken dialogue & low accent bleed.\n"
            "• Unified Speech & Singing (Vevo2 FM 24 kHz): Independent Amphion flow-matching model.\n"
            "• Fast Draft Preview (Seed-VC v1 22 kHz): 18 steps for rapid previews."
        )
        self.perf_btn = QPushButton("GPU / Engine...")
        self.perf_btn.setToolTip(
            "Configure hardware acceleration: PyTorch FP16/TF32/FlashAttention, torch.compile, "
            "ONNX Runtime (CUDA/TensorRT EP), BigVGAN CUDA kernel, and VRAM management."
        )
        self.auto_prefs_btn = QPushButton("Auto Options...")
        self.auto_prefs_btn.setToolTip(
            "Enable or disable automatic behaviors (Auto RT60 on video load, auto full-audio marking, "
            "auto echo/target cleanup, auto scene detection, auto tab switching, and VRAM auto-unload)."
        )
        preset_row.addWidget(preset_lbl)
        preset_row.addWidget(self.quality_combo, 1)
        preset_row.addWidget(self.perf_btn)
        preset_row.addWidget(self.auto_prefs_btn)
        express_layout.addLayout(preset_row)

        self.auto_clean_target_cb = QCheckBox("Auto-clean target voice noise before swapping")
        self.auto_clean_target_cb.setChecked(True)
        self.auto_clean_target_cb.setToolTip(
            "Automatically runs ClearVoice speech enhancement on noisy or echoing target reference clips "
            "during One-Click Auto Process (automatically skipped on already studio-clean target clips to "
            "preserve full upper harmonics)."
        )
        express_layout.addWidget(self.auto_clean_target_cb)

        self.auto_process_btn = QPushButton("One-Click Auto Swap, Match Acoustics && Export")
        self.auto_process_btn.setProperty("variant", "express")
        self.auto_process_btn.setToolTip(
            "Automatically executes the full best-quality pipeline in one click:\n"
            "1. Cleans target voice (if checked)\n"
            "2. Converts marked sections with your chosen VC engine (default: Seed-VC v1 44.1 kHz Singing)\n"
            "3. Tracks speaker movement, room RT60 & distance shifts + camera cuts (Adaptive Speech2RIR)\n"
            "4. Smoothly morphs room reverb (400 ms) & preserves original background music (BS-RoFormer)\n"
            "5. Exports a broadcast-limited 256k AAC MP4 (and populates all tabs for fine-tuning)"
        )
        express_layout.addWidget(self.auto_process_btn)

        top_row.addWidget(express_group, 2)
        outer.addLayout(top_row)

        # --- Workflow Progress Stepper + Contextual Next-Step Hint ---
        stepper_row = QHBoxLayout()
        stepper_row.setSpacing(6)
        self.step1_pill = QLabel("1. Load Files")
        self.step2_pill = QLabel("2. Voice Swap")
        self.step3_pill = QLabel("3. Match Acoustics")
        self.step4_pill = QLabel("4. Export Video")
        for pill in (self.step1_pill, self.step2_pill, self.step3_pill, self.step4_pill):
            pill.setProperty("role", "step_pending")

        self.next_hint_label = QLabel(
            "Start by selecting a Source Video, a clean Target Voice clip, and an Output Folder."
        )
        self.next_hint_label.setProperty("role", "hint")

        stepper_row.addWidget(self.step1_pill)
        stepper_row.addWidget(QLabel("→"))
        stepper_row.addWidget(self.step2_pill)
        stepper_row.addWidget(QLabel("→"))
        stepper_row.addWidget(self.step3_pill)
        stepper_row.addWidget(QLabel("→"))
        stepper_row.addWidget(self.step4_pill)
        stepper_row.addSpacing(10)
        stepper_row.addWidget(self.next_hint_label, 1)
        outer.addLayout(stepper_row)

    def _connect_signals(self) -> None:
        self.video_btn.clicked.connect(self.selectVideoRequested)
        self.target_btn.clicked.connect(self.selectTargetAudioRequested)
        self.play_target_btn.clicked.connect(self.playTargetAudioRequested)
        self.clean_target_btn.clicked.connect(self.cleanTargetAudioRequested)
        self.output_dir_btn.clicked.connect(self.selectOutputDirRequested)
        self.open_output_btn.clicked.connect(self.openOutputDirRequested)
        self.auto_process_btn.clicked.connect(self.autoProcessRequested)
        self.perf_btn.clicked.connect(self.openPerformanceDialogRequested)
        self.auto_prefs_btn.clicked.connect(self.openAutomationDialogRequested)
        self.privacy_btn.toggled.connect(self._on_privacy_toggled)
        self.quality_combo.currentIndexChanged.connect(self._emit_quality_preset)

    def _on_privacy_toggled(self, checked: bool) -> None:
        self.privacy_btn.setText("Names Hidden" if checked else "Hide Names")
        self.privacyModeToggled.emit(checked)

    def set_privacy_mode(self, enabled: bool) -> None:
        self.privacy_btn.blockSignals(True)
        self.privacy_btn.setChecked(enabled)
        self.privacy_btn.setText("Names Hidden" if enabled else "Hide Names")
        self.privacy_btn.blockSignals(False)

    def _emit_quality_preset(self) -> None:
        raw = self.quality_combo.currentData()
        try:
            preset = QualityPreset(raw)
        except ValueError:
            preset = QualityPreset.STUDIO_SINGING
        self.qualityPresetChanged.emit(preset)

    def current_quality_preset(self) -> QualityPreset:
        raw = self.quality_combo.currentData()
        try:
            return QualityPreset(raw)
        except ValueError:
            return QualityPreset.STUDIO_SINGING

    def update_workflow_state(
        self,
        *,
        has_files: bool,
        has_swapped: bool,
        has_preview: bool,
        has_exported: bool,
    ) -> None:
        """Update stepper pills and contextual next-step hint."""
        states = [
            (self.step1_pill, "1. Load Files", has_files, not has_files),
            (self.step2_pill, "2. Voice Swap", has_swapped, has_files and not has_swapped),
            (self.step3_pill, "3. Match Acoustics", has_preview, has_swapped and not has_preview),
            (self.step4_pill, "4. Export Video", has_exported, has_preview and not has_exported),
        ]
        for pill, base_text, done, active in states:
            if done:
                pill.setText(f"✓ {base_text}")
                pill.setProperty("role", "step_done")
            elif active:
                pill.setText(f"● {base_text}")
                pill.setProperty("role", "step_active")
            else:
                pill.setText(base_text)
                pill.setProperty("role", "step_pending")
            pill.style().unpolish(pill)
            pill.style().polish(pill)

        if not has_files:
            self.next_hint_label.setText(
                "Next: Select a Source Video, a clean Target Voice (5-25s), and an Output Folder."
            )
        elif not has_swapped:
            self.next_hint_label.setText(
                "Ready! Click 'One-Click Auto Swap, Match Acoustics & Export' above, or refine markers in Step 1."
            )
        elif not has_preview:
            self.next_hint_label.setText(
                "Voice swapped! In Step 2, review the matched room acoustics (or tweak Reverb Strength) "
                "and click 'Apply Acoustics & Open Final Mix →'."
            )
        elif not has_exported:
            self.next_hint_label.setText(
                "Preview ready! Audition A/B in Step 3, tweak per-segment EQ/RIR if needed, and click Export."
            )
        else:
            self.next_hint_label.setText(
                "Video exported! Click 'Open' next to Output Folder to watch, or tweak segments & re-export."
            )
