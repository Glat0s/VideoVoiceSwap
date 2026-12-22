"""Main application window coordinating studio UI tabs, one-click auto pipeline, and hardware."""

from __future__ import annotations

import base64
import contextlib
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDesktopServices,
    QGuiApplication,
    QKeySequence,
    QShortcut,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.audio.io import (
    convert_audio_to_wav,
    extract_audio_from_video,
    load_audio,
    probe_video_info,
)
from videovoiceswap.audio.waveform import WaveformEnvelope, compute_waveform_envelope
from videovoiceswap.config import AppConfig
from videovoiceswap.domain.markers import RirMarker, RirMode, SimulatedRirParams, VoiceMarker
from videovoiceswap.domain.params import (
    AcousticsMode,
    AutomationConfig,
    EnvironmentPreset,
    PerformanceConfig,
    QualityPreset,
)
from videovoiceswap.domain.project import ProjectState
from videovoiceswap.models.acceleration import (
    configure_torch_acceleration,
    detect_hardware_capabilities,
    get_vram_usage_gb,
)
from videovoiceswap.models.acoustic_tracker import AcousticProfile
from videovoiceswap.models.clearvoice import ClearVoiceRunner
from videovoiceswap.models.diarization import (
    PYANNOTE_AVAILABLE,
    DiarizationResult,
    merge_multiple_speaker_turns,
    run_enhanced_speaker_diarization,
    select_best_speaker_preview_turn,
)
from videovoiceswap.models.manager import ModelManager
from videovoiceswap.models.rt60 import estimate_rt60_blind_file
from videovoiceswap.models.scenedetect import SCENEDETECT_AVAILABLE, detect_scene_cuts
from videovoiceswap.models.speech2rir import Speech2RIRRunner
from videovoiceswap.pipelines.auto_pipeline import (
    AutoPipelineResult,
    run_one_click_auto_pipeline,
)
from videovoiceswap.pipelines.auto_rir import (
    AutoRirResult,
    run_adaptive_auto_rir_pipeline,
    run_global_s2r_pipeline,
)
from videovoiceswap.pipelines.export import run_final_export_pipeline
from videovoiceswap.pipelines.preview import (
    PreviewResult,
    Step2PreviewBundle,
    render_segment_preview,
    run_acoustics_and_preview_pipeline,
)
from videovoiceswap.pipelines.voice_swap import VoiceSwapResult, run_voice_swap_pipeline
from videovoiceswap.ui.audio_player import AudioPlayerController
from videovoiceswap.ui.dialogs.performance_dialog import PerformanceDialog
from videovoiceswap.ui.tabs import FinalMixTab, RirTab, SetupPanel, SwapTab
from videovoiceswap.ui.theme import DARK_STUDIO_QSS, describe_rt60, format_timecode
from videovoiceswap.ui.widgets.video_preview import VideoPreviewPanel
from videovoiceswap.ui.worker import TaskWorker

logger = logging.getLogger(__name__)

_SECRET_PREFIX = "v1:"


def _encode_stored_secret(secret: str) -> str:
    """Base64-obfuscate a secret before storing in local per-user QSettings."""
    if not secret:
        return ""
    encoded = base64.b64encode(secret.encode("utf-8")).decode("ascii")
    return f"{_SECRET_PREFIX}{encoded}"


def _decode_stored_secret(raw: object) -> str:
    """Decode an obfuscated secret from QSettings safely (returns '' on invalid data)."""
    if not isinstance(raw, str) or not raw:
        return ""
    payload = raw[len(_SECRET_PREFIX) :] if raw.startswith(_SECRET_PREFIX) else raw
    try:
        return base64.b64decode(payload.encode("ascii")).decode("utf-8").strip()
    except Exception:
        return ""


def _extract_source_audio_task(
    video_path: Path,
    tmp_dir: Path,
    *,
    estimate_rt60: bool = True,
    progress_callback: Any = None,
) -> dict[str, Any]:
    if progress_callback:
        progress_callback(10, "Probing video metadata via ffprobe...")
    info = probe_video_info(video_path)
    if not info.has_audio:
        raise RuntimeError("Selected video file does not contain an audio stream.")

    if progress_callback:
        progress_callback(35, "Extracting audio track via FFmpeg...")
    out_wav = tmp_dir / f"{video_path.stem}_extracted_audio.wav"
    extract_audio_from_video(video_path, out_wav)

    if progress_callback:
        progress_callback(70, "Computing waveform envelope...")
    audio, sr = load_audio(out_wav, mono=True)
    envelope = compute_waveform_envelope(audio, sr)

    est_rt60: float | None = None
    if estimate_rt60:
        if progress_callback:
            progress_callback(85, "Estimating source room RT60...")
        est_rt60 = estimate_rt60_blind_file(str(out_wav))

    if progress_callback:
        progress_callback(100, "Source audio ready.")
    return {
        "audio_path": out_wav,
        "sr": sr,
        "duration_s": envelope.duration_s,
        "fps": info.fps,
        "envelope": envelope,
        "estimated_rt60": est_rt60,
        "rt60_skipped": not estimate_rt60,
    }


def _clean_target_audio_task(
    config: AppConfig,
    target_path: Path,
    progress_callback: Any = None,
) -> Path:
    runner = ClearVoiceRunner(config)
    try:
        out_path = config.tmp_dir / f"{target_path.stem}_cleaned_se.wav"
        return runner.enhance_file(target_path, out_path, progress_callback=progress_callback)
    finally:
        runner.unload()


class MainWindow(QMainWindow):
    """Production PySide6 studio window coordinating modular tabs, automation, and GPU."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.config.ensure_dirs()
        self.model_manager = ModelManager(self.config)
        self.settings = (
            settings if settings is not None else QSettings("VideoVoiceSwap", "VideoVoiceSwap")
        )

        self.setWindowTitle("VideoVoiceSwap Studio v0.5")
        self.setMinimumSize(900, 560)
        self._apply_initial_geometry()
        self.setStyleSheet(DARK_STUDIO_QSS)

        # Session state
        self.input_video_path: Path | None = None
        self.target_voice_path: Path | None = None
        self._target_voice_source_path: Path | None = None
        self._target_voice_is_cleaned: bool = False
        self.output_dir_path: Path | None = None
        self.source_audio_path: Path | None = None
        self.source_audio_sr: int = 0
        self.source_audio_duration_s: float = 0.0
        self._last_video_fps: float | None = None
        self._last_output_display_path: Path | None = None
        self._pending_restore_video_path: Path | None = None
        self._restoring_video_active: bool = False
        self._has_shown_once: bool = False
        self._restored_hf_token: str = ""
        self._restored_hf_token_source: str = ""
        self._remember_hf_token: bool = True
        self.swapped_audio_path: Path | None = None
        self.separated_background_path: Path | None = None
        self.separated_vocals_path: Path | None = None
        self._converted_voice_ranges: tuple[tuple[float, float], ...] = ()
        self._swap_used_isolated_vocals: bool = False
        self._auto_rir_after_swap_active: bool = False
        self.acoustic_profile: AcousticProfile | None = None
        self.final_preview_audio_path: Path | None = None
        self.last_exported_video_path: Path | None = None
        self.estimated_global_rir_path: Path | None = None
        self.estimated_source_rt60: float | None = None
        self.diarization_results: dict[str, list[tuple[float, float]]] = {}
        self.scene_cuts_s: list[float] = []
        self.voice_markers: list[VoiceMarker] = []
        self.rir_markers: list[RirMarker] = []
        self._auto_rir_base_wets: list[float] = []
        self.final_mix_markers: list[RirMarker] = []

        self._s2r_available = Speech2RIRRunner.is_available(self.config)
        self._clearvoice_available = ClearVoiceRunner.is_available(self.config)
        self._worker: TaskWorker | None = None
        self._retired_workers: list[TaskWorker] = []
        self._task_start_ts: float = 0.0
        self._last_progress_desc: str = ""

        self._restore_preferences_early()
        configure_torch_acceleration(self.config.performance)

        self._build_menu()
        self._build_ui()
        self._setup_playback()
        self._connect_signals()
        self._setup_shortcuts()
        self._setup_timers()
        self._restore_preferences_ui()
        self._refresh_workflow_badges()

    def _apply_initial_geometry(self) -> None:
        """Fit initial window size cleanly within the active display (1080p & HiDPI safe)."""
        target_w, target_h = 1360, 780
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(target_w, max(900, avail.width() - 48))
            target_h = min(target_h, max(560, avail.height() - 48))
            self.resize(target_w, target_h)
            x = avail.x() + max(0, (avail.width() - target_w) // 2)
            y = avail.y() + max(0, (avail.height() - target_h) // 2)
            self.move(x, y)
        else:
            self.resize(target_w, target_h)

    def _restore_preferences_early(self) -> None:
        raw_perf = self.settings.value("performance_config", None)
        if isinstance(raw_perf, dict):
            self.config.performance = PerformanceConfig.from_dict(raw_perf)
            # One-time migration for upgrades from v0.3-v0.5 where BF16 was saved as default:
            # restore higher-precision FP16 unless the user explicitly re-enables BF16 later.
            migrated = self.settings.value("perf_fp16_default_migrated", False)
            if isinstance(migrated, str):
                migrated = migrated.lower() in ("true", "1", "yes")
            if not migrated and self.config.performance.enable_bf16:
                self.config.performance.enable_bf16 = False
                self.settings.setValue("performance_config", self.config.performance.to_dict())
            if not migrated:
                self.settings.setValue("perf_fp16_default_migrated", True)
        raw_auto = self.settings.value("automation_config", None)
        if isinstance(raw_auto, dict):
            self.config.automation = AutomationConfig.from_dict(raw_auto)

        raw_rem = self.settings.value("remember_hf_token", True)
        if isinstance(raw_rem, str):
            self._remember_hf_token = raw_rem.lower() not in ("false", "0", "no")
        else:
            self._remember_hf_token = bool(raw_rem)

        saved_token = _decode_stored_secret(self.settings.value("hf_token_b64", ""))
        if saved_token:
            self._restored_hf_token = saved_token
            self._restored_hf_token_source = "saved"
            self.config.hf_token = saved_token
            if not os.environ.get("HF_TOKEN"):
                os.environ["HF_TOKEN"] = saved_token
        elif self.config.hf_token:
            self._restored_hf_token = self.config.hf_token
            self._restored_hf_token_source = "env"

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        save_act = QAction("Save Project (.vvs.json)...", self)
        save_act.setShortcut(QKeySequence.StandardKey.Save)
        save_act.triggered.connect(self.save_project)
        file_menu.addAction(save_act)

        load_act = QAction("Load Project (.vvs.json)...", self)
        load_act.setShortcut(QKeySequence.StandardKey.Open)
        load_act.triggered.connect(self.load_project)
        file_menu.addAction(load_act)

        self._save_swapped_act = QAction("Save Swapped Audio (.wav)...", self)
        self._save_swapped_act.setEnabled(False)
        self._save_swapped_act.triggered.connect(self.save_swapped_audio_copy)
        file_menu.addAction(self._save_swapped_act)

        file_menu.addSeparator()
        self._reload_last_video_act = QAction("Reload Last Source Video", self)
        self._reload_last_video_act.setEnabled(False)
        self._reload_last_video_act.triggered.connect(self.reload_last_video)
        file_menu.addAction(self._reload_last_video_act)

        clear_saved_act = QAction("Clear Remembered Files && HF Token", self)
        clear_saved_act.triggered.connect(self.clear_remembered_session)
        file_menu.addAction(clear_saved_act)

        file_menu.addSeparator()
        quit_act = QAction("Exit", self)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        settings_menu = self.menuBar().addMenu("&Settings")
        perf_act = QAction("Performance & Hardware Acceleration...", self)
        perf_act.triggered.connect(lambda: self.open_performance_dialog(initial_tab=0))
        settings_menu.addAction(perf_act)

        auto_act = QAction("Automation & Workflow Preferences...", self)
        auto_act.triggered.connect(lambda: self.open_performance_dialog(initial_tab=1))
        settings_menu.addAction(auto_act)

        self._privacy_act = QAction("Privacy Mode (Hide File Names && Paths)", self)
        self._privacy_act.setCheckable(True)
        self._privacy_act.setChecked(self.config.automation.privacy_mask_paths)
        self._privacy_act.toggled.connect(self._on_privacy_mode_toggled)
        settings_menu.addAction(self._privacy_act)

        settings_menu.addSeparator()
        vram_act = QAction("Free GPU VRAM", self)
        vram_act.triggered.connect(self.free_gpu_vram)
        settings_menu.addAction(vram_act)

        help_menu = self.menuBar().addMenu("&Help")
        shortcuts_act = QAction("Keyboard Shortcuts & Tips", self)
        shortcuts_act.triggered.connect(self._show_shortcuts_dialog)
        help_menu.addAction(shortcuts_act)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 6)
        layout.setSpacing(8)

        self.setup_panel = SetupPanel(parent=self)
        layout.addWidget(self.setup_panel)

        self.step_tabs = QTabWidget()
        self.swap_tab = SwapTab(
            pyannote_available=PYANNOTE_AVAILABLE,
            initial_hf_token=self._restored_hf_token,
            hf_token_source=self._restored_hf_token_source,
            remember_hf_token=self._remember_hf_token,
            parent=self,
        )
        self.rir_tab = RirTab(
            s2r_available=self._s2r_available,
            scenedetect_available=SCENEDETECT_AVAILABLE,
            parent=self,
        )
        self.final_mix_tab = FinalMixTab(parent=self)

        self.step_tabs.addTab(self.swap_tab, "1. Source && Voice Swap")
        self.step_tabs.addTab(self.rir_tab, "2. Room Acoustics / RIR")
        self.step_tabs.addTab(self.final_mix_tab, "3. Final Mix && Export")

        # Main workspace splitter: 3-step studio tabs + collapsible/pop-out synced Video Preview
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.addWidget(self.step_tabs)

        self._video_dock_container = QWidget(self)
        self._video_dock_layout = QVBoxLayout(self._video_dock_container)
        self._video_dock_layout.setContentsMargins(0, 0, 0, 0)
        self.video_preview = VideoPreviewPanel(self._video_dock_container)
        self.video_preview.set_dock_host(self._video_dock_layout)
        self._video_dock_layout.addWidget(self.video_preview)
        self._video_dock_container.setVisible(False)
        self.main_splitter.addWidget(self._video_dock_container)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(6)
        self.main_splitter.setStretchFactor(0, 4)
        self.main_splitter.setStretchFactor(1, 2)
        layout.addWidget(self.main_splitter, 1)

        # Compact Bottom Activity Bar + Collapsible Log Drawer
        bottom_bar = QHBoxLayout()
        bottom_bar.setSpacing(8)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFormat("Idle")
        self.progress_bar.setValue(0)
        bottom_bar.addWidget(self.progress_bar, 2)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setProperty("variant", "danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setToolTip("Stop the currently running background task safely.")
        bottom_bar.addWidget(self.cancel_btn)

        self.output_path_edit = QLineEdit()
        self.output_path_edit.setReadOnly(True)
        self.output_path_edit.setPlaceholderText("Latest output path will appear here...")
        self.output_path_edit.setToolTip("Path to the most recently generated audio or MP4 file.")
        bottom_bar.addWidget(self.output_path_edit, 2)

        self.toggle_video_btn = QPushButton("Video Preview")
        self.toggle_video_btn.setCheckable(True)
        self.toggle_video_btn.setChecked(False)
        self.toggle_video_btn.setToolTip(
            "Show or hide the synchronized Video Preview panel (can also be popped out to a second window)."
        )
        bottom_bar.addWidget(self.toggle_video_btn)

        self.toggle_log_btn = QPushButton("Show Log")
        self.toggle_log_btn.setCheckable(True)
        self.toggle_log_btn.setToolTip("Expand or collapse the detailed processing activity log.")
        bottom_bar.addWidget(self.toggle_log_btn)
        layout.addLayout(bottom_bar)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(96)
        self.log_box.setVisible(False)
        layout.addWidget(self.log_box)

        # Permanent GPU & VRAM Badge in Status Bar
        caps = detect_hardware_capabilities()
        self._gpu_label_prefix = (
            f"{caps.gpu_name} · CUDA {caps.cuda_version}" if caps.cuda_available else "CPU Mode"
        )
        self.hw_badge = QLabel(self._gpu_label_prefix)
        self.hw_badge.setProperty("role", "badge")
        self.hw_badge.setToolTip("Active compute device and live GPU VRAM consumption.")
        self.statusBar().addPermanentWidget(self.hw_badge)

    def _setup_playback(self) -> None:
        self.player = AudioPlayerController(self)
        self.player.register_track("source", self.swap_tab.waveform)
        self.player.register_track("swapped", self.rir_tab.waveform)
        self.player.register_track("final_mix", self.final_mix_tab.waveform)
        self.player.statusMessage.connect(self.log_status)
        self.player.videoPlayRequested.connect(self.video_preview.sync_play)
        self.player.videoPauseRequested.connect(self.video_preview.sync_pause)
        self.player.videoSeekRequested.connect(self.video_preview.sync_seek)
        self.player.videoPositionTick.connect(self.video_preview.sync_position_tick)
        self.player.activeSourceLabelChanged.connect(self.video_preview.set_active_audio_label)
        self.video_preview.playPauseRequested.connect(self._shortcut_toggle_play)
        self.video_preview.watch_export_btn.toggled.connect(
            lambda checked: self.player.pause() if checked else None
        )
        self.video_preview.popOutToggled.connect(self._on_video_popout_toggled)

    def _setup_timers(self) -> None:
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

        self._vram_timer = QTimer(self)
        self._vram_timer.setInterval(4000)
        self._vram_timer.timeout.connect(self._refresh_vram_badge)
        self._vram_timer.start()
        self._refresh_vram_badge()

    def _refresh_vram_badge(self) -> None:
        vram = get_vram_usage_gb()
        backend = self.config.performance.backend.value.replace("_", " ").upper()
        if vram is not None:
            used, total = vram
            self.hw_badge.setText(
                f"{self._gpu_label_prefix} · {backend} · VRAM {used:.1f}/{total:.0f} GB"
            )
        else:
            self.hw_badge.setText(f"CPU Mode · {backend}")

    def _tick_elapsed(self) -> None:
        if self._worker is None or not self._worker.isRunning():
            return
        elapsed = time.monotonic() - self._task_start_ts
        val = self.progress_bar.value()
        pct = f"{val}% · " if self.progress_bar.maximum() > 0 else ""
        self.progress_bar.setFormat(f"{self._last_progress_desc} ({pct}{format_timecode(elapsed)})")

    def _connect_signals(self) -> None:
        # Setup panel
        self.setup_panel.selectVideoRequested.connect(self.select_video_file)
        self.setup_panel.selectTargetAudioRequested.connect(self.select_target_audio_file)
        self.setup_panel.playTargetAudioRequested.connect(self.play_target_audio)
        self.setup_panel.cleanTargetAudioRequested.connect(self.run_clean_target_audio)
        self.setup_panel.selectOutputDirRequested.connect(self.select_output_dir)
        self.setup_panel.openOutputDirRequested.connect(self.open_output_dir)
        self.setup_panel.qualityPresetChanged.connect(self._on_quality_preset_changed)
        self.setup_panel.autoProcessRequested.connect(self.run_one_click_auto)
        self.setup_panel.openPerformanceDialogRequested.connect(
            lambda: self.open_performance_dialog(initial_tab=0)
        )
        self.setup_panel.openAutomationDialogRequested.connect(
            lambda: self.open_performance_dialog(initial_tab=1)
        )
        self.setup_panel.privacyModeToggled.connect(self._on_privacy_mode_toggled)
        self.setup_panel.auto_clean_target_cb.toggled.connect(self._on_auto_clean_toggled)

        # Step 1: Swap Tab
        self.swap_tab.hfTokenSaved.connect(self._on_hf_token_saved)
        self.swap_tab.hfTokenCleared.connect(self._on_hf_token_cleared)
        self.swap_tab.rememberHfTokenToggled.connect(self._on_remember_hf_token_toggled)
        self.swap_tab.playRequested.connect(lambda: self.player.play_track("source"))
        self.swap_tab.pauseRequested.connect(self.player.pause)
        self.swap_tab.stopRequested.connect(self.player.stop)
        self.swap_tab.seekRequested.connect(lambda t: self.player.seek("source", t))
        self.swap_tab.addSelectionMarkerRequested.connect(self.add_source_marker_from_selection)
        self.swap_tab.markFullAudioRequested.connect(self.mark_full_source_audio)
        self.swap_tab.removeMarkersRequested.connect(self.remove_source_markers)
        self.swap_tab.clearMarkersRequested.connect(self.clear_source_markers)
        self.swap_tab.markerSelected.connect(self._select_voice_marker)
        self.swap_tab.markerDoubleClicked.connect(self._jump_to_voice_marker)
        self.swap_tab.detectSpeakersRequested.connect(self.run_speaker_diarization)
        self.swap_tab.previewSpeakerRequested.connect(self._preview_detected_speaker)
        self.swap_tab.applySpeakersRequested.connect(self.apply_multiple_speaker_markers)
        self.swap_tab.swapVoiceRequested.connect(self.run_voice_swap)

        # Step 2: RIR Tab
        self.rir_tab.playRequested.connect(lambda: self.player.play_track("swapped"))
        self.rir_tab.pauseRequested.connect(self.player.pause)
        self.rir_tab.stopRequested.connect(self.player.stop)
        self.rir_tab.abSourceRequested.connect(lambda: self.player.switch_ab("source"))
        self.rir_tab.seekRequested.connect(lambda t: self.player.seek("swapped", t))
        self.rir_tab.environmentChanged.connect(self._on_environment_changed)
        self.rir_tab.acousticsModeChanged.connect(self._on_acoustics_mode_changed)
        self.rir_tab.wetIntensityChanged.connect(self._on_rir_wet_intensity_changed)
        self.rir_tab.calculateRt60Requested.connect(self.run_rt60_estimation)
        self.rir_tab.globalS2rToggled.connect(self._on_global_s2r_toggled)
        self.rir_tab.detectSceneCutsRequested.connect(self.run_scene_detection)
        self.rir_tab.autoGenerateRirRequested.connect(self.run_auto_rir)
        self.rir_tab.addManualRirMarkerRequested.connect(self.add_manual_rir_marker)
        self.rir_tab.removeRirMarkersRequested.connect(self.remove_rir_markers)
        self.rir_tab.clearRirMarkersRequested.connect(self.clear_rir_markers)
        self.rir_tab.markerSelected.connect(self._select_rir_marker)
        self.rir_tab.markerDoubleClicked.connect(self._jump_to_rir_marker)
        self.rir_tab.generatePreviewRequested.connect(self.run_full_preview)

        # Step 3: Final Mix Tab
        self.final_mix_tab.playRequested.connect(lambda: self.player.play_track("final_mix"))
        self.final_mix_tab.pauseRequested.connect(self.player.pause)
        self.final_mix_tab.stopRequested.connect(self.player.stop)
        self.final_mix_tab.abSourceRequested.connect(lambda: self.player.switch_ab("source"))
        self.final_mix_tab.abSwappedRequested.connect(lambda: self.player.switch_ab("swapped"))
        self.final_mix_tab.seekRequested.connect(lambda t: self.player.seek("final_mix", t))
        self.final_mix_tab.segmentSelected.connect(self._select_final_mix_segment)
        self.final_mix_tab.previewSegmentRequested.connect(self.preview_single_segment)
        self.final_mix_tab.finalExportRequested.connect(self.run_final_export)

        self.cancel_btn.clicked.connect(self.cancel_active_task)
        self.toggle_video_btn.toggled.connect(self._toggle_video_preview)
        self.toggle_log_btn.toggled.connect(self._toggle_log_drawer)

    def _toggle_video_preview(self, checked: bool) -> None:
        self._video_dock_container.setVisible(checked)
        self.toggle_video_btn.setText("Hide Video" if checked else "Video Preview")

    def _on_video_popout_toggled(self, popped_out: bool) -> None:
        if popped_out:
            self._video_dock_container.setVisible(False)
        else:
            self._video_dock_container.setVisible(self.toggle_video_btn.isChecked())

    def _toggle_log_drawer(self, checked: bool) -> None:
        self.log_box.setVisible(checked)
        self.toggle_log_btn.setText("Hide Log" if checked else "Show Log")

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Space"), self).activated.connect(self._shortcut_toggle_play)
        QShortcut(QKeySequence("M"), self).activated.connect(self._shortcut_add_marker)
        QShortcut(QKeySequence("Delete"), self).activated.connect(self._shortcut_delete_markers)

    def _shortcut_toggle_play(self) -> None:
        tab_tracks = {0: "source", 1: "swapped", 2: "final_mix"}
        self.player.toggle_play_pause(tab_tracks.get(self.step_tabs.currentIndex(), "source"))

    def _shortcut_add_marker(self) -> None:
        if self.step_tabs.currentIndex() == 0:
            self.add_source_marker_from_selection()
        elif self.step_tabs.currentIndex() == 1:
            self.add_manual_rir_marker()

    def _shortcut_delete_markers(self) -> None:
        if self.step_tabs.currentIndex() == 0:
            self.swap_tab._emit_remove_selected()
        elif self.step_tabs.currentIndex() == 1:
            self.rir_tab._emit_remove_selected()

    def _restore_preferences_ui(self) -> None:
        self._apply_automation_preferences_to_ui()

        if self.config.automation.remember_last_files:
            saved_out = self.settings.value("output_dir", "")
            if isinstance(saved_out, str) and saved_out:
                p = Path(saved_out)
                if p.exists():
                    self.output_dir_path = p
                    self.setup_panel.open_output_btn.setEnabled(True)

            saved_voice = self.settings.value("last_target_voice_path", "")
            if isinstance(saved_voice, str) and saved_voice:
                vp = Path(saved_voice)
                if vp.is_file():
                    self._load_target_audio_path(vp, is_restore=True)

            saved_video = self.settings.value("last_video_path", "")
            if isinstance(saved_video, str) and saved_video:
                vid = Path(saved_video)
                if vid.is_file():
                    self._pending_restore_video_path = vid
                    self.input_video_path = vid
                    self._reload_last_video_act.setEnabled(True)

        self._refresh_file_display_labels()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self._has_shown_once:
            self._has_shown_once = True
            pending = self._pending_restore_video_path
            if (
                pending is not None
                and self.config.automation.remember_last_files
                and self.source_audio_path is None
                and (self._worker is None or not self._worker.isRunning())
                and pending.is_file()
            ):
                self._pending_restore_video_path = None
                QTimer.singleShot(50, lambda p=pending: self._load_video_path(p, is_restore=True))

    def _apply_automation_preferences_to_ui(self) -> None:
        auto = self.config.automation
        self.setup_panel.auto_clean_target_cb.blockSignals(True)
        self.setup_panel.auto_clean_target_cb.setChecked(auto.auto_clean_target_voice)
        self.setup_panel.auto_clean_target_cb.blockSignals(False)
        self.setup_panel.set_privacy_mode(auto.privacy_mask_paths)
        self._privacy_act.blockSignals(True)
        self._privacy_act.setChecked(auto.privacy_mask_paths)
        self._privacy_act.blockSignals(False)
        self.swap_tab.reduce_echo_cb.setChecked(auto.auto_reduce_source_echo)
        self.swap_tab.match_loudness_cb.setChecked(auto.auto_match_loudness)
        self._refresh_file_display_labels()

    def _on_auto_clean_toggled(self, checked: bool) -> None:
        self.config.automation.auto_clean_target_voice = checked
        self.settings.setValue("automation_config", self.config.automation.to_dict())

    def _on_privacy_mode_toggled(self, checked: bool) -> None:
        self.config.automation.privacy_mask_paths = checked
        self.settings.setValue("automation_config", self.config.automation.to_dict())
        self.setup_panel.set_privacy_mode(checked)
        self._privacy_act.blockSignals(True)
        self._privacy_act.setChecked(checked)
        self._privacy_act.blockSignals(False)
        self._refresh_file_display_labels()
        self.log_status(
            "Privacy Mode enabled (file names and paths hidden in UI)."
            if checked
            else "Privacy Mode disabled (file names visible)."
        )

    def _safe_label(self, visible_text: str, masked_text: str) -> str:
        return masked_text if self.config.automation.privacy_mask_paths else visible_text

    def _refresh_file_display_labels(self) -> None:
        privacy = self.config.automation.privacy_mask_paths
        if self.input_video_path is not None:
            if self.source_audio_path is not None and self.source_audio_duration_s > 0:
                fps_txt = f"{self._last_video_fps:.2f} fps" if self._last_video_fps else "FPS N/A"
                meta = f"({format_timecode(self.source_audio_duration_s)} · {fps_txt})"
                label = (
                    f"Source video (hidden)  {meta}"
                    if privacy
                    else f"{self.input_video_path.name}  {meta}"
                )
            else:
                label = "Source video (hidden)" if privacy else self.input_video_path.name
            self.setup_panel.video_edit.setText(label)
            self.setup_panel.video_edit.setToolTip(
                "Source video path hidden while Privacy Mode is active."
                if privacy
                else str(self.input_video_path)
            )
        else:
            self.setup_panel.video_edit.clear()
            self.setup_panel.video_edit.setToolTip("Currently loaded source video.")

        tgt_display_path = self._target_voice_source_path or self.target_voice_path
        if tgt_display_path is not None:
            suffix = " (Cleaned)" if self._target_voice_is_cleaned else ""
            t_label = (
                f"Target voice (hidden){suffix}" if privacy else f"{tgt_display_path.name}{suffix}"
            )
            self.setup_panel.target_edit.setText(t_label)
            self.setup_panel.target_edit.setToolTip(
                "Target voice path hidden while Privacy Mode is active."
                if privacy
                else str(tgt_display_path)
            )
        else:
            self.setup_panel.target_edit.clear()
            self.setup_panel.target_edit.setToolTip(
                "Reference voice used for zero-shot conversion. Cleaner clips give better timbre similarity."
            )

        if self.output_dir_path is not None:
            self.setup_panel.output_dir_edit.setText(
                "Output folder (hidden)" if privacy else str(self.output_dir_path)
            )
            self.setup_panel.output_dir_edit.setToolTip(
                "Output folder path hidden while Privacy Mode is active."
                if privacy
                else str(self.output_dir_path)
            )
        else:
            self.setup_panel.output_dir_edit.clear()

        if self._last_output_display_path is not None:
            self.output_path_edit.setText(
                "Latest output saved (hidden)" if privacy else str(self._last_output_display_path)
            )

    def _on_hf_token_saved(self, token: str, remember: bool) -> None:
        self.config.hf_token = token
        os.environ["HF_TOKEN"] = token
        self.settings.setValue("remember_hf_token", remember)
        if remember:
            self.settings.setValue("hf_token_b64", _encode_stored_secret(token))
            self.log_status("Hugging Face token saved (kept hidden across restarts).")
        else:
            self.settings.remove("hf_token_b64")
            self.log_status("Hugging Face token stored for this session only (kept hidden).")

    def _on_hf_token_cleared(self) -> None:
        self.settings.remove("hf_token_b64")
        if self.config.hf_token and os.environ.get("HF_TOKEN") == self.config.hf_token:
            os.environ.pop("HF_TOKEN", None)
        self.config.hf_token = ""
        self.log_status("Saved Hugging Face token cleared.")

    def _on_remember_hf_token_toggled(self, remember: bool) -> None:
        self._remember_hf_token = remember
        self.settings.setValue("remember_hf_token", remember)
        active = self.swap_tab.get_hf_token()
        if remember and active:
            self.settings.setValue("hf_token_b64", _encode_stored_secret(active))
            self.swap_tab.set_stored_hf_token(active, source="saved")
            self.log_status("Hugging Face token will be remembered across restarts (hidden).")
        elif not remember:
            self.settings.remove("hf_token_b64")
            if active:
                self.swap_tab.set_stored_hf_token(active, source="session")
            self.log_status("Hugging Face token will not be persisted after closing.")

    def reload_last_video(self) -> None:
        saved_video = self.settings.value("last_video_path", "")
        if not isinstance(saved_video, str) or not saved_video:
            QMessageBox.information(self, "No Previous Video", "No previous source video is saved.")
            return
        p = Path(saved_video)
        if not p.is_file():
            QMessageBox.warning(
                self, "Video Not Found", "The previously used source video file no longer exists."
            )
            self._reload_last_video_act.setEnabled(False)
            return
        self._load_video_path(p, is_restore=False)

    def clear_remembered_session(self) -> None:
        for key in (
            "hf_token_b64",
            "last_video_path",
            "last_video_dir",
            "last_target_voice_path",
            "last_target_voice_dir",
            "output_dir",
        ):
            self.settings.remove(key)
        self._pending_restore_video_path = None
        self._reload_last_video_act.setEnabled(False)
        self.swap_tab.set_stored_hf_token("", source="")
        if self.config.hf_token and os.environ.get("HF_TOKEN") == self.config.hf_token:
            os.environ.pop("HF_TOKEN", None)
        self.config.hf_token = ""
        self.log_status("Cleared saved Hugging Face token and remembered file paths.")

    def _refresh_workflow_badges(self) -> None:
        has_files = (
            self.source_audio_path is not None
            and self.target_voice_path is not None
            and self.output_dir_path is not None
        )
        self._save_swapped_act.setEnabled(
            self.swapped_audio_path is not None and self.swapped_audio_path.exists()
        )
        self.setup_panel.auto_process_btn.setEnabled(
            has_files and (self._worker is None or not self._worker.isRunning())
        )
        self.setup_panel.update_workflow_state(
            has_files=has_files,
            has_swapped=self.swapped_audio_path is not None,
            has_preview=self.final_preview_audio_path is not None,
            has_exported=self.last_exported_video_path is not None,
        )

    def _on_quality_preset_changed(self, preset: QualityPreset) -> None:
        self.swap_tab.set_vc_params(preset.to_vc_params())
        self.log_status(f"Applied quality preset: {preset.value}")

    def _show_shortcuts_dialog(self) -> None:
        QMessageBox.information(
            self,
            "Keyboard Shortcuts & Workflow Tips",
            "<b>Keyboard Shortcuts:</b><br>"
            "• <b>Space</b>: Play / Pause active waveform<br>"
            "• <b>M</b>: Add marker from current selection<br>"
            "• <b>Delete</b>: Remove selected marker(s)<br>"
            "• <b>Ctrl+S / Ctrl+O</b>: Save / Load Project (.vvs.json)<br><br>"
            "<b>Waveform Mouse Controls:</b><br>"
            "• <b>Click</b>: Seek cursor · <b>Drag</b>: Select region · <b>Right-click</b>: Clear selection<br>"
            "• <b>Mouse Wheel</b>: Zoom · <b>Shift+Drag</b>: Pan horizontally<br>"
            "• <b>Double-click</b> any marker in a list to jump & play it!",
        )

    def open_performance_dialog(self, initial_tab: int = 0) -> None:
        dlg = PerformanceDialog(
            self.config.performance,
            self.config.automation,
            initial_tab=initial_tab,
            trt_cache_dir=self.config.tensorrt_cache_dir,
            parent=self,
        )
        dlg.clearVramRequested.connect(self.free_gpu_vram)
        if dlg.exec():
            self.config.performance = dlg.get_config()
            self.config.automation = dlg.get_automation_config()
            configure_torch_acceleration(self.config.performance)
            self.settings.setValue("performance_config", self.config.performance.to_dict())
            self.settings.setValue("automation_config", self.config.automation.to_dict())
            self._apply_automation_preferences_to_ui()
            self._refresh_vram_badge()
            self.log_status(
                f"Settings saved: {self.config.performance.backend.display_name} "
                f"(Auto RT60={self.config.automation.auto_estimate_rt60_on_load}, "
                f"Auto Mark={self.config.automation.auto_mark_full_audio_on_load})"
            )

    def free_gpu_vram(self) -> None:
        self.model_manager.unload_all()
        self._refresh_vram_badge()
        self.log_status("Unloaded cached models and freed GPU VRAM.")

    # --- Logging & Safe QThread Lifecycle ---

    def log_status(self, message: str, is_error: bool = False) -> None:
        ts = time.strftime("%H:%M:%S")
        prefix = "ERROR" if is_error else "INFO"
        self.log_box.append(f"[{ts}] {prefix}: {message}")
        self.statusBar().showMessage(message, 8000)

    def _set_busy(self, busy: bool) -> None:
        self.cancel_btn.setEnabled(busy)
        self.setup_panel.setEnabled(not busy)
        self.swap_tab.swap_btn.setEnabled(not busy)
        self.swap_tab.detect_speakers_btn.setEnabled((not busy) and PYANNOTE_AVAILABLE)
        self.rir_tab.apply_preview_btn.setEnabled(not busy)
        self.rir_tab.detect_scenes_btn.setEnabled((not busy) and SCENEDETECT_AVAILABLE)
        self.final_mix_tab.export_btn.setEnabled(not busy)
        if not busy:
            self._elapsed_timer.stop()
            self._update_rir_controls_enabled()
            self._refresh_workflow_badges()
            self._refresh_vram_badge()

    def _start_worker(
        self,
        func: Any,
        *args: Any,
        on_success: Any,
        indeterminate: bool = False,
        **kwargs: Any,
    ) -> bool:
        if self._worker is not None and self._worker.isRunning():
            self.log_status("Another background task is already running.", True)
            return False

        self._task_start_ts = time.monotonic()
        self._last_progress_desc = "Starting..."
        self._set_busy(True)
        self.progress_bar.setRange(0, 0 if indeterminate else 100)
        if not indeterminate:
            self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Starting...")
        self._elapsed_timer.start()

        worker = TaskWorker(func, *args, **kwargs)
        worker.progress.connect(self._on_worker_progress)
        worker.log_message.connect(self.log_status)
        worker.succeeded.connect(lambda res, w=worker: self._finish_worker(w, on_success, res))
        worker.failed.connect(lambda err, w=worker: self._on_worker_failed(w, err))
        worker.cancelled.connect(lambda w=worker: self._on_worker_cancelled(w))
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._worker = worker
        worker.start()
        return True

    def _retire_worker(self, worker: TaskWorker) -> None:
        if self._worker is worker:
            self._worker = None
        if worker not in self._retired_workers:
            self._retired_workers.append(worker)
        worker.wait(5000)

    def _cleanup_worker(self, worker: TaskWorker) -> None:
        if self._worker is worker:
            self._worker = None
        if worker in self._retired_workers:
            self._retired_workers.remove(worker)
        worker.deleteLater()

    def _on_worker_progress(self, value: int, desc: str) -> None:
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(value)
        self._last_progress_desc = desc
        elapsed = time.monotonic() - self._task_start_ts
        self.progress_bar.setFormat(f"{desc} ({value}% · {format_timecode(elapsed)})")
        self.statusBar().showMessage(f"{desc} ({value}%)")

    def _finish_worker(self, worker: TaskWorker, callback: Any, result: Any) -> None:
        self._retire_worker(worker)
        elapsed = time.monotonic() - self._task_start_ts
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(f"Done ({format_timecode(elapsed)})")
        if self.config.automation.auto_unload_models:
            self.model_manager.unload_all()
        self._set_busy(False)
        callback(result)

    def _on_worker_failed(self, worker: TaskWorker, err: str) -> None:
        self._retire_worker(worker)
        was_auto_rir = self._auto_rir_after_swap_active
        was_restore_video = self._restoring_video_active
        self._auto_rir_after_swap_active = False
        self._restoring_video_active = False
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Failed" if not was_restore_video else "Idle")
        self._set_busy(False)
        if was_restore_video:
            self.input_video_path = None
            self._refresh_file_display_labels()
            self.log_status(f"Could not auto-restore previous video: {err}", True)
            return
        self.log_status(f"Task failed: {err}", True)
        if not self.log_box.isVisible():
            self.toggle_log_btn.setChecked(True)
        display_err = err
        if (
            was_auto_rir
            and self.swapped_audio_path is not None
            and self.swapped_audio_path.exists()
        ):
            display_err = (
                f"{err}\n\n"
                "Note: Your Step 1 voice swap succeeded and is still loaded — you can retry "
                "Step 2 Room Acoustics, proceed directly to Step 3 Export, or save the swapped "
                "WAV via File → Save Swapped Audio (.wav)..."
            )
        QMessageBox.critical(self, "Processing Error", display_err)

    def _on_worker_cancelled(self, worker: TaskWorker) -> None:
        self._retire_worker(worker)
        self._auto_rir_after_swap_active = False
        self._restoring_video_active = False
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Cancelled")
        self._set_busy(False)
        self.log_status("Operation cancelled.", False)

    def cancel_active_task(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.log_status("Cancellation requested — stopping after current step...")

    # --- File Selection & Quick Actions ---

    def select_video_file(self) -> None:
        start_dir = ""
        saved_dir = self.settings.value("last_video_dir", "")
        if isinstance(saved_dir, str) and saved_dir and Path(saved_dir).is_dir():
            start_dir = saved_dir
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Select Input Video", start_dir, "Video Files (*.mp4 *.mkv *.mov *.avi)"
        )
        if not path_str:
            return
        self._load_video_path(Path(path_str), is_restore=False)

    def _load_video_path(self, video_path: Path, *, is_restore: bool = False) -> None:
        self._pending_restore_video_path = None
        self._restoring_video_active = is_restore
        self.input_video_path = video_path
        self._last_video_fps = None
        if self.config.automation.remember_last_files:
            self.settings.setValue("last_video_path", str(video_path))
            self.settings.setValue("last_video_dir", str(video_path.parent))
            self._reload_last_video_act.setEnabled(True)
        self._refresh_file_display_labels()
        verb = "Restoring last video" if is_restore else "Loading video"
        self.log_status(f"{verb}: {self._safe_label(video_path.name, '(hidden)')}")
        self._start_worker(
            _extract_source_audio_task,
            self.input_video_path,
            self.config.tmp_dir,
            estimate_rt60=self.config.automation.auto_estimate_rt60_on_load,
            on_success=self._on_source_audio_loaded,
        )

    def _on_source_audio_loaded(self, data: dict[str, Any]) -> None:
        self._restoring_video_active = False
        self.source_audio_path = data["audio_path"]
        self.source_audio_sr = int(data["sr"])
        self.source_audio_duration_s = float(data["duration_s"])
        env: WaveformEnvelope = data["envelope"]
        fps = data.get("fps")
        self._last_video_fps = float(fps) if fps else None
        est_rt60 = data.get("estimated_rt60")
        rt60_skipped = bool(data.get("rt60_skipped", False))

        self.rir_tab.set_video_fps(fps)
        self.swap_tab.waveform.load_envelope(env)
        self.player.set_track_path("source", self.source_audio_path)
        self.video_preview.set_source_video(self.input_video_path, self.source_audio_duration_s)
        self.video_preview.set_exported_video(None)
        if not self.toggle_video_btn.isChecked():
            self.toggle_video_btn.setChecked(True)

        assert self.input_video_path is not None
        self._refresh_file_display_labels()

        # Auto-mark full audio only when enabled in Automation preferences
        if self.config.automation.auto_mark_full_audio_on_load:
            self.voice_markers = [
                VoiceMarker(
                    start_s=0.0, end_s=self.source_audio_duration_s, label="Full Audio (Auto)"
                )
            ]
        else:
            self.voice_markers = []
        self.swap_tab.refresh_markers(self.voice_markers)

        self.estimated_source_rt60 = est_rt60
        self.rir_tab.set_source_rt60_summary(est_rt60, skipped=rt60_skipped)

        # Reset downstream state cleanly
        self.diarization_results.clear()
        self.swap_tab.clear_speakers()
        self.scene_cuts_s.clear()
        self.rir_tab.use_scene_cuts_cb.setEnabled(False)
        self.swapped_audio_path = None
        self.separated_background_path = None
        self.separated_vocals_path = None
        self._converted_voice_ranges = ()
        self._swap_used_isolated_vocals = False
        self._auto_rir_after_swap_active = False
        self.acoustic_profile = None
        self.final_preview_audio_path = None
        self.last_exported_video_path = None
        self.rir_tab.waveform.load_envelope(None)
        self.rir_tab.set_acoustic_profile(None)
        self.final_mix_tab.waveform.load_envelope(None)
        self.rir_markers.clear()
        self._auto_rir_base_wets.clear()
        self.final_mix_markers.clear()
        self.rir_tab.refresh_markers(self.rir_markers)
        self.final_mix_tab.set_markers(self.final_mix_markers)
        self.estimated_global_rir_path = None
        self._update_rir_controls_enabled()
        self._refresh_workflow_badges()

        rt_str = f", RT60≈{est_rt60:.2f}s" if est_rt60 is not None else ""
        mark_str = (
            "Full audio auto-marked."
            if self.config.automation.auto_mark_full_audio_on_load
            else "Select regions or click 'Mark Full Audio'."
        )
        self.log_status(
            f"Source ready ({format_timecode(self.source_audio_duration_s)} @ {self.source_audio_sr}Hz{rt_str}). "
            f"{mark_str}"
        )

    def select_target_audio_file(self) -> None:
        start_dir = ""
        saved_dir = self.settings.value("last_target_voice_dir", "")
        if isinstance(saved_dir, str) and saved_dir and Path(saved_dir).is_dir():
            start_dir = saved_dir
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select Target Voice Audio",
            start_dir,
            "Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg)",
        )
        if not path_str:
            return
        self._load_target_audio_path(Path(path_str), is_restore=False)

    def _load_target_audio_path(self, picked: Path, *, is_restore: bool = False) -> bool:
        if picked.suffix.lower() != ".wav":
            try:
                wav_out = self.config.tmp_dir / f"{picked.stem}_converted.wav"
                convert_audio_to_wav(picked, wav_out)
                self.target_voice_path = wav_out
            except Exception as exc:
                self.target_voice_path = None
                self._target_voice_source_path = None
                self._target_voice_is_cleaned = False
                self.log_status(f"Audio conversion failed: {exc}", True)
                if not is_restore:
                    QMessageBox.critical(self, "Conversion Error", str(exc))
                return False
        else:
            self.target_voice_path = picked

        self._target_voice_source_path = picked
        self._target_voice_is_cleaned = False
        if self.config.automation.remember_last_files:
            self.settings.setValue("last_target_voice_path", str(picked))
            self.settings.setValue("last_target_voice_dir", str(picked.parent))
        self._refresh_file_display_labels()
        self.setup_panel.play_target_btn.setEnabled(True)
        self.setup_panel.clean_target_btn.setEnabled(self._clearvoice_available)
        self._refresh_workflow_badges()
        verb = "Restored last target voice" if is_restore else "Target voice selected"
        self.log_status(f"{verb}: {self._safe_label(picked.name, '(hidden)')}")
        return True

    def play_target_audio(self) -> None:
        if self.target_voice_path and self.target_voice_path.exists():
            self.player.play_temp_file(self.target_voice_path)
            name = (self._target_voice_source_path or self.target_voice_path).name
            self.log_status(f"Previewing target voice: {self._safe_label(name, '(hidden)')}")

    def select_output_dir(self) -> None:
        start = str(self.output_dir_path) if self.output_dir_path else str(Path.cwd())
        chosen = QFileDialog.getExistingDirectory(self, "Select Output Directory", start)
        if not chosen:
            return
        self.output_dir_path = Path(chosen)
        self.output_dir_path.mkdir(parents=True, exist_ok=True)
        self.setup_panel.open_output_btn.setEnabled(True)
        if self.config.automation.remember_last_files:
            self.settings.setValue("output_dir", str(self.output_dir_path))
        self._refresh_file_display_labels()
        self._refresh_workflow_badges()
        self.log_status(
            f"Output directory set: {self._safe_label(str(self.output_dir_path), '(hidden)')}"
        )

    def open_output_dir(self) -> None:
        if self.output_dir_path and self.output_dir_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_dir_path)))

    def run_clean_target_audio(self) -> None:
        if not self.target_voice_path or not self.target_voice_path.exists():
            return
        self._start_worker(
            _clean_target_audio_task,
            self.config,
            self.target_voice_path,
            on_success=self._on_target_cleaned,
        )

    def _on_target_cleaned(self, cleaned_path: Path) -> None:
        self.target_voice_path = cleaned_path
        self._target_voice_is_cleaned = True
        self._refresh_file_display_labels()
        self.log_status(f"Target voice enhanced: {self._safe_label(cleaned_path.name, '(hidden)')}")

    # --- One-Click Automated Best-Quality Pipeline ---

    def run_one_click_auto(self) -> None:
        if not self.input_video_path or not self.source_audio_path:
            QMessageBox.warning(self, "Missing Video", "Select a source video first.")
            return
        if not self.target_voice_path or not self.target_voice_path.exists():
            QMessageBox.warning(self, "Missing Target Voice", "Select a target voice file first.")
            return
        if not self.output_dir_path:
            QMessageBox.warning(self, "Missing Output Folder", "Choose an output folder first.")
            return
        try:
            room_dim = self.rir_tab.parse_room_dim()
        except ValueError:
            room_dim = self.rir_tab.current_environment().default_room_dim

        self.player.stop()
        self.player.release_track("swapped")
        self.player.release_track("final_mix")

        vc_eng = self.swap_tab.get_vc_params().resolved_engine().display_name
        sep_eng = self.final_mix_tab.get_demucs_params().separator.display_name
        self.log_status(f"Starting One-Click Auto Pipeline ({vc_eng} · {sep_eng})...")
        auto_acoustics = (
            self.config.automation.auto_match_acoustics_in_auto_pipeline
            and self.rir_tab.current_acoustics_mode() != AcousticsMode.DRY
        )
        self._start_worker(
            run_one_click_auto_pipeline,
            config=self.config,
            model_manager=self.model_manager,
            input_video_path=self.input_video_path,
            source_audio_path=self.source_audio_path,
            source_duration_s=self.source_audio_duration_s,
            target_voice_path=self.target_voice_path,
            output_dir=self.output_dir_path,
            voice_markers=list(self.voice_markers),
            vc_params=self.swap_tab.get_vc_params(),
            environment=self.rir_tab.current_environment(),
            default_room_dim=room_dim,
            scene_detect_params=self.rir_tab.get_scene_detect_params(),
            demucs_params=self.final_mix_tab.get_demucs_params(),
            acoustic_tracking=self.rir_tab.get_acoustic_tracking_params(),
            auto_clean_target=self.setup_panel.auto_clean_target_cb.isChecked(),
            auto_detect_scenes=self.config.automation.auto_detect_scenes_in_auto_pipeline,
            auto_match_acoustics=auto_acoustics,
            preseparated_vocals_path=self.separated_vocals_path,
            preseparated_background_path=self.separated_background_path,
            on_success=self._on_auto_pipeline_done,
        )

    def _on_auto_pipeline_done(self, res: AutoPipelineResult) -> None:
        self.target_voice_path = res.cleaned_target_path
        self.swapped_audio_path = res.swap_result.swapped_audio_path
        if res.swap_result.separated_background_path is not None:
            self.separated_background_path = res.swap_result.separated_background_path
        if res.swap_result.separated_vocals_path is not None:
            self.separated_vocals_path = res.swap_result.separated_vocals_path
        self._converted_voice_ranges = res.swap_result.converted_ranges
        self._swap_used_isolated_vocals = res.swap_result.used_isolated_vocals
        self.acoustic_profile = res.acoustic_profile
        self.rir_tab.waveform.load_envelope(res.swap_result.envelope)
        self.rir_tab.set_acoustic_profile(self.acoustic_profile)
        self.player.set_track_path("swapped", self.swapped_audio_path)

        self.scene_cuts_s = res.scene_cuts_s
        self.rir_markers = list(res.rir_markers)
        self._capture_auto_rir_base_wets(self.rir_markers)
        self.rir_tab.refresh_markers(self.rir_markers)

        self.final_preview_audio_path = res.preview_result.preview_audio_path
        self.final_mix_tab.waveform.load_envelope(res.preview_result.envelope)
        self.player.set_track_path("final_mix", self.final_preview_audio_path)
        self.final_mix_markers = list(res.preview_result.active_markers)
        self.final_mix_tab.set_markers(self.final_mix_markers)

        self.last_exported_video_path = res.final_video_path
        self._last_output_display_path = res.final_video_path
        self.video_preview.set_exported_video(res.final_video_path)
        self._refresh_file_display_labels()
        if self.config.automation.auto_advance_tabs:
            self.step_tabs.setCurrentIndex(2)
        self._update_rir_controls_enabled()
        self._refresh_workflow_badges()
        self.log_status(
            f"One-Click Auto Export complete: {self._safe_label(str(res.final_video_path), '(hidden)')}"
        )

    # --- Step 1: Source Markers, Diarization & Voice Swap ---

    def _select_voice_marker(self, row: int) -> None:
        if 0 <= row < len(self.voice_markers):
            m = self.voice_markers[row]
            self.swap_tab.waveform.set_selection(m.start_s, m.end_s)
            self.swap_tab.waveform.set_playback_cursor(m.start_s)
            self.video_preview.sync_seek(m.start_s)

    def _jump_to_voice_marker(self, row: int) -> None:
        if 0 <= row < len(self.voice_markers):
            m = self.voice_markers[row]
            self.swap_tab.waveform.set_selection(m.start_s, m.end_s)
            self.player.play_range("source", m.start_s, m.end_s, label=f"Marker: {m.label}")

    def add_source_marker_from_selection(self) -> None:
        if not self.source_audio_path:
            return
        start_s, end_s = self.swap_tab.waveform.get_current_selection()
        if start_s is None or end_s is None:
            return
        # If only the auto full-audio marker exists, replace it when user draws their first manual marker
        if len(self.voice_markers) == 1 and self.voice_markers[0].label == "Full Audio (Auto)":
            self.voice_markers.clear()
        self._add_voice_marker(VoiceMarker(start_s=start_s, end_s=end_s, label="Manual"))
        self.swap_tab.waveform.clear_selection()

    def mark_full_source_audio(self) -> None:
        if not self.source_audio_path or self.source_audio_duration_s <= 0:
            return
        self.voice_markers = [
            VoiceMarker(start_s=0.0, end_s=self.source_audio_duration_s, label="Full Audio")
        ]
        self.swap_tab.refresh_markers(self.voice_markers)
        self.swap_tab.waveform.clear_selection()
        self.log_status("Marked full audio for voice swap.")

    def _add_voice_marker(self, marker: VoiceMarker) -> None:
        for existing in self.voice_markers:
            if (
                abs(existing.start_s - marker.start_s) < 0.01
                and abs(existing.end_s - marker.end_s) < 0.01
            ):
                return
        self.voice_markers.append(marker)
        self.voice_markers.sort(key=lambda m: m.start_s)
        self.swap_tab.refresh_markers(self.voice_markers)

    def remove_source_markers(self, rows: list[int]) -> None:
        for row in rows:
            if 0 <= row < len(self.voice_markers):
                self.voice_markers.pop(row)
        self.swap_tab.refresh_markers(self.voice_markers)

    def clear_source_markers(self) -> None:
        self.voice_markers.clear()
        self.swap_tab.refresh_markers(self.voice_markers)

    def run_speaker_diarization(self) -> None:
        if not self.source_audio_path:
            QMessageBox.warning(self, "No Audio", "Select a source video first.")
            return
        token = self.swap_tab.commit_typed_hf_token()
        if not token:
            QMessageBox.warning(
                self,
                "Hugging Face Token",
                "Enter your Hugging Face token in Auto Speakers (it is saved and kept hidden automatically) or in `.env`.",
            )
            return
        opts = self.swap_tab.get_diarization_options()
        self._start_worker(
            run_enhanced_speaker_diarization,
            config=self.config,
            audio_path=self.source_audio_path,
            hf_token=token,
            model_id=opts.model_id,
            num_speakers=opts.num_speakers,
            min_speakers=opts.min_speakers,
            max_speakers=opts.max_speakers,
            clustering_threshold=opts.clustering_threshold,
            isolate_vocals=opts.isolate_vocals,
            preseparated_vocals_path=self.separated_vocals_path,
            preseparated_background_path=self.separated_background_path,
            rttm_output_path=self.config.tmp_dir / "diarization.rttm",
            model_manager=self.model_manager,
            on_success=self._on_diarization_done,
        )

    def _on_diarization_done(
        self, result: DiarizationResult | dict[str, list[tuple[float, float]]]
    ) -> None:
        if isinstance(result, DiarizationResult):
            segments = result.segments
            if result.separated_vocals_path is not None:
                self.separated_vocals_path = result.separated_vocals_path
            if result.separated_background_path is not None:
                self.separated_background_path = result.separated_background_path
            extra = (
                f" (consolidated from {result.raw_speaker_count})"
                if result.raw_speaker_count > result.merged_speaker_count
                else ""
            )
        else:
            segments = result
            extra = ""

        self.diarization_results = segments
        self.swap_tab.set_speakers(segments)
        self.log_status(
            f"Speaker diarization complete: found {len(segments)} speaker(s){extra}. "
            "Double-click any speaker to preview before applying."
        )

    def _preview_detected_speaker(self, speaker_id: str) -> None:
        turns = self.diarization_results.get(speaker_id, [])
        sample = select_best_speaker_preview_turn(turns)
        if sample is None:
            self.log_status(f"No playable clip found for {speaker_id}.", True)
            return
        start_s, end_s = sample
        self.swap_tab.waveform.set_selection(start_s, end_s)
        self.player.play_range("source", start_s, end_s, label=f"Speaker Preview: {speaker_id}")

    def apply_speaker_markers(self, speaker_id: str) -> None:
        self.apply_multiple_speaker_markers([speaker_id])

    def apply_multiple_speaker_markers(self, speaker_ids: list[str]) -> None:
        valid_ids = [sid for sid in speaker_ids if sid in self.diarization_results]
        if not valid_ids:
            return
        # Clear any automatic/full-audio marker and replace previously applied speaker markers
        # cleanly (while preserving user-drawn manual markers).
        kept = [
            m
            for m in self.voice_markers
            if m.label not in ("Full Audio (Auto)", "Full Audio")
            and not m.label.startswith("Speaker:")
            and not m.label.startswith("Speakers:")
        ]
        merged_turns = merge_multiple_speaker_turns(
            [self.diarization_results[sid] for sid in valid_ids]
        )
        label = (
            f"Speaker: {valid_ids[0]}"
            if len(valid_ids) == 1
            else f"Speakers: {'+'.join(valid_ids)}"
        )
        existing_keys = {(round(m.start_s, 2), round(m.end_s, 2)) for m in kept}
        for start_s, end_s in merged_turns:
            key = (round(start_s, 2), round(end_s, 2))
            if key not in existing_keys:
                kept.append(VoiceMarker(start_s=start_s, end_s=end_s, label=label))
                existing_keys.add(key)

        # Sort & refresh UI ONCE (O(N log N) instead of O(N^2) per-turn widget rebuilds!)
        kept.sort(key=lambda m: m.start_s)
        self.voice_markers = kept
        self.swap_tab.refresh_markers(self.voice_markers)
        self.swap_tab.sub_tabs.setCurrentIndex(0)
        self.log_status(f"Applied {len(merged_turns)} marker(s) for {', '.join(valid_ids)}.")

    def _partial_mask_ranges(self) -> tuple[tuple[float, float], ...] | None:
        """Return converted voice ranges for partial-mix masking (None when full vocal stem)."""
        if self._swap_used_isolated_vocals or not self._converted_voice_ranges:
            return None
        return self._converted_voice_ranges

    def save_swapped_audio_copy(self) -> None:
        if not self.swapped_audio_path or not self.swapped_audio_path.exists():
            QMessageBox.information(self, "No Swapped Audio", "Run Step 1 Voice Swap first.")
            return
        default_dir = str(self.output_dir_path) if self.output_dir_path else str(Path.cwd())
        stem = self.input_video_path.stem if self.input_video_path else "swapped_voice"
        dest_str, _ = QFileDialog.getSaveFileName(
            self,
            "Save Swapped Audio",
            str(Path(default_dir) / f"{stem}_swapped.wav"),
            "WAV Audio (*.wav)",
        )
        if not dest_str:
            return
        dest = Path(dest_str)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.swapped_audio_path, dest)
        self._last_output_display_path = dest
        self._refresh_file_display_labels()
        self.log_status(f"Saved swapped audio WAV: {self._safe_label(str(dest), '(hidden)')}")

    def run_voice_swap(self) -> None:
        if not self.source_audio_path:
            QMessageBox.warning(self, "Missing Source", "Please select an input video first.")
            return
        if not self.target_voice_path or not self.target_voice_path.exists():
            QMessageBox.warning(self, "Missing Target", "Please select a target voice file first.")
            return
        if not self.voice_markers:
            self.mark_full_source_audio()

        self.player.stop()
        self.player.release_track("swapped")
        self.player.release_track("final_mix")

        vc_params = self.swap_tab.get_vc_params()
        engine = vc_params.resolved_engine()
        self.log_status(
            f"Starting {engine.display_name} ({vc_params.diffusion_steps} steps"
            f"{', BS-RoFormer lead-vocal isolation' if vc_params.isolate_vocals_before_vc else ''})..."
        )
        self._start_worker(
            run_voice_swap_pipeline,
            config=self.config,
            model_manager=self.model_manager,
            source_audio_path=self.source_audio_path,
            target_voice_path=self.target_voice_path,
            markers=list(self.voice_markers),
            params=vc_params,
            preseparated_vocals_path=self.separated_vocals_path,
            preseparated_background_path=self.separated_background_path,
            on_success=self._on_voice_swap_done,
        )

    def _on_voice_swap_done(self, result: VoiceSwapResult) -> None:
        old_swapped = self.swapped_audio_path
        old_preview = self.final_preview_audio_path
        old_bg = self.separated_background_path
        old_voc = self.separated_vocals_path

        self.swapped_audio_path = result.swapped_audio_path
        if result.separated_background_path is not None:
            self.separated_background_path = result.separated_background_path
        if result.separated_vocals_path is not None:
            self.separated_vocals_path = result.separated_vocals_path
        self._converted_voice_ranges = result.converted_ranges
        self._swap_used_isolated_vocals = result.used_isolated_vocals
        self.acoustic_profile = None
        self.final_preview_audio_path = None
        self.last_exported_video_path = None
        self.video_preview.set_exported_video(None)

        self.rir_tab.waveform.load_envelope(result.envelope)
        self.rir_tab.set_acoustic_profile(None)
        self.player.set_track_path("swapped", self.swapped_audio_path)
        self.player.set_track_path("final_mix", None)
        self.final_mix_tab.waveform.load_envelope(None)
        self.output_path_edit.setText(str(self.swapped_audio_path))
        self.rir_markers.clear()
        self._auto_rir_base_wets.clear()
        self.final_mix_markers.clear()
        self.rir_tab.refresh_markers(self.rir_markers)
        self.final_mix_tab.set_markers(self.final_mix_markers)
        self._update_rir_controls_enabled()
        self._refresh_workflow_badges()

        # Best-effort cleanup of superseded temp files from previous Step 1 runs
        for stale in (old_swapped, old_preview, old_bg, old_voc):
            if stale is not None and stale not in (
                self.swapped_audio_path,
                self.separated_background_path,
                self.separated_vocals_path,
            ):
                with contextlib.suppress(OSError):
                    stale.unlink(missing_ok=True)

        if self.config.automation.auto_advance_tabs:
            self.step_tabs.setCurrentIndex(1)
        self.log_status(f"Voice swap finished: {self.swapped_audio_path.name}")

        # Seamlessly auto-match room acoustics in Step 2 so beginners arrive to ready-to-play zones
        if (
            self.config.automation.auto_match_acoustics_after_swap
            and self._s2r_available
            and self.source_audio_path is not None
            and self.source_audio_path.exists()
            and self.rir_tab.current_acoustics_mode() == AcousticsMode.AUTO_ADAPTIVE
        ):
            self.log_status("Auto-matching room acoustics in Step 2 (Fast Adaptive RT60 + DRR)...")
            self._auto_rir_after_swap_active = True
            self.run_auto_rir()

    # --- Step 2: RT60, Scene Detection, Speech2RIR & Manual RIR ---

    def _select_rir_marker(self, row: int) -> None:
        if 0 <= row < len(self.rir_markers):
            m = self.rir_markers[row]
            self.rir_tab.waveform.set_selection(m.start_s, m.end_s)
            self.rir_tab.waveform.set_playback_cursor(m.start_s)
            self.video_preview.sync_seek(m.start_s)

    def _jump_to_rir_marker(self, row: int) -> None:
        if 0 <= row < len(self.rir_markers):
            m = self.rir_markers[row]
            self.rir_tab.waveform.set_selection(m.start_s, m.end_s)
            self.player.play_range("swapped", m.start_s, m.end_s, label=f"Room Zone {row + 1}")

    def run_rt60_estimation(self) -> None:
        if not self.source_audio_path:
            QMessageBox.warning(self, "No Audio", "Load an input video first.")
            return
        self._start_worker(
            estimate_rt60_blind_file,
            str(self.source_audio_path),
            on_success=self._on_rt60_done,
        )

    def _on_rt60_done(self, rt60: float | None) -> None:
        self.estimated_source_rt60 = rt60
        self.rir_tab.set_source_rt60_summary(rt60)
        if rt60 is not None:
            self.log_status(f"Estimated source RT60: {rt60:.3f}s ({describe_rt60(rt60)})")
        else:
            self.log_status("Could not reliably estimate source RT60.", True)

    def _on_environment_changed(self, preset: EnvironmentPreset) -> None:
        if preset == EnvironmentPreset.OUTSIDE and self.rir_tab.use_global_s2r_cb.isChecked():
            self.rir_tab.use_global_s2r_cb.setChecked(False)
        self._update_rir_controls_enabled()

    def _on_acoustics_mode_changed(self, mode: AcousticsMode) -> None:
        if mode == AcousticsMode.DRY:
            self.rir_markers.clear()
            self._auto_rir_base_wets.clear()
            self.acoustic_profile = None
            self.rir_tab.set_acoustic_profile(None)
            self.rir_tab.refresh_markers(self.rir_markers)
        self._update_rir_controls_enabled()

    def _capture_auto_rir_base_wets(self, markers: list[RirMarker]) -> None:
        scale = max(0.05, self.rir_tab.wet_intensity_slider.value() / 100.0)
        self._auto_rir_base_wets = [min(1.0, m.effects.rir_wet_mix / scale) for m in markers]

    def _on_rir_wet_intensity_changed(self, scale: float) -> None:
        if not self.rir_markers or len(self._auto_rir_base_wets) != len(self.rir_markers):
            return
        changed = False
        for m, base_w in zip(self.rir_markers, self._auto_rir_base_wets, strict=True):
            if m.mode == RirMode.SPEECH2RIR:
                m.effects.rir_wet_mix = round(max(0.0, min(1.0, base_w * scale)), 3)
                changed = True
        if changed:
            self.rir_tab.refresh_markers(self.rir_markers)
            if self.final_mix_markers:
                self.final_mix_tab.set_markers(self.final_mix_markers)

    def _update_rir_controls_enabled(self) -> None:
        mode = self.rir_tab.current_acoustics_mode()
        is_outside = (
            mode == AcousticsMode.DRY
            or self.rir_tab.current_environment() == EnvironmentPreset.OUTSIDE
        )
        s2r_ok = self._s2r_available and not is_outside
        global_s2r = mode == AcousticsMode.AUTO_STATIC and s2r_ok

        self.rir_tab.use_global_s2r_cb.setEnabled(s2r_ok)
        self.rir_tab.auto_rir_btn.setEnabled(
            mode == AcousticsMode.AUTO_ADAPTIVE and s2r_ok and self.swapped_audio_path is not None
        )
        self.rir_tab.use_scene_cuts_cb.setEnabled(
            (not global_s2r) and s2r_ok and len(self.scene_cuts_s) > 0
        )

    def _on_global_s2r_toggled(self, checked: bool) -> None:
        self._update_rir_controls_enabled()
        if checked:
            self.rir_markers.clear()
            self._auto_rir_base_wets.clear()
            self.rir_tab.refresh_markers(self.rir_markers)
            if self.source_audio_path and (
                self.estimated_global_rir_path is None
                or not self.estimated_global_rir_path.exists()
            ):
                self._start_worker(
                    run_global_s2r_pipeline,
                    config=self.config,
                    model_manager=self.model_manager,
                    source_audio_path=self.source_audio_path,
                    swapped_audio_path=self.swapped_audio_path,
                    on_success=self._on_global_s2r_done,
                )

    def _on_global_s2r_done(self, result: tuple[Path, float | None]) -> None:
        rir_path, est_rt60 = result
        self.estimated_global_rir_path = rir_path
        if est_rt60 is not None:
            self.estimated_source_rt60 = est_rt60
            self.rir_tab.rt60_display_edit.setText(f"{est_rt60:.3f}")
            self.rir_tab.room_summary_label.setText(
                f"Static Room Matched: {describe_rt60(est_rt60)} (RT60 ≈ {est_rt60:.2f}s)"
            )
        self.log_status(f"Global Speech2RIR ready: {rir_path.name}")

    def run_scene_detection(self) -> None:
        if not self.input_video_path:
            QMessageBox.warning(self, "No Video", "Load a video first.")
            return
        params = self.rir_tab.get_scene_detect_params()
        self._start_worker(
            detect_scene_cuts,
            self.input_video_path,
            params,
            on_success=self._on_scene_cuts_done,
            indeterminate=True,
        )

    def _on_scene_cuts_done(self, cuts: list[float]) -> None:
        self.scene_cuts_s = cuts
        self._update_rir_controls_enabled()
        if cuts:
            self.rir_tab.use_scene_cuts_cb.setChecked(True)
        self.log_status(f"Detected {len(cuts)} scene cut(s).")

    def run_auto_rir(self) -> None:
        if not self.source_audio_path or not self.swapped_audio_path:
            return
        try:
            room_dim = self.rir_tab.parse_room_dim()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Room Dimensions", str(exc))
            return

        self._start_worker(
            run_adaptive_auto_rir_pipeline,
            config=self.config,
            model_manager=self.model_manager,
            source_audio_path=self.source_audio_path,
            default_room_dim=room_dim,
            segment_duration_s=self.rir_tab.get_auto_segment_duration(),
            scene_cuts_s=list(self.scene_cuts_s),
            use_scene_cuts=(
                self.rir_tab.use_scene_cuts_cb.isChecked()
                or self.rir_tab.auto_scene_cuts_cb.isChecked()
            ),
            input_video_path=self.input_video_path,
            scene_detect_params=self.rir_tab.get_scene_detect_params(),
            acoustic_tracking=self.rir_tab.get_acoustic_tracking_params(),
            preseparated_vocals_path=self.separated_vocals_path,
            swapped_audio_path=self.swapped_audio_path,
            on_success=self._on_auto_rir_done,
        )

    def _on_auto_rir_done(self, result: AutoRirResult) -> None:
        self._auto_rir_after_swap_active = False
        if result.scene_cuts_s:
            self.scene_cuts_s = list(result.scene_cuts_s)
            self._update_rir_controls_enabled()
        self.acoustic_profile = result.profile
        self.rir_tab.set_acoustic_profile(self.acoustic_profile)
        self.rir_markers = result.markers
        self._capture_auto_rir_base_wets(self.rir_markers)
        self.rir_tab.refresh_markers(self.rir_markers)
        self.final_mix_markers = list(result.markers)
        self.final_mix_tab.set_markers(self.final_mix_markers)
        if result.profile is not None:
            min_r, max_r, min_d, max_d = result.profile.summary_ranges()
            rt_info = (
                f", RT60 {min_r:.2f}–{max_r:.2f}s"
                if min_r is not None and max_r is not None
                else ""
            )
            drr_info = (
                f", DRR {min_d:+.1f}..{max_d:+.1f}dB"
                if min_d is not None and max_d is not None
                else ""
            )
            self.log_status(
                f"Adaptive Acoustics: {len(result.markers)} zone(s) "
                f"({len(result.profile.change_points_s)} shift(s){rt_info}{drr_info})."
            )
        else:
            self.log_status(f"Auto-RIR generated {len(result.markers)} acoustic zone(s).")

    def add_manual_rir_marker(self) -> None:
        if not self.swapped_audio_path:
            return
        start_s, end_s = self.rir_tab.waveform.get_current_selection()
        if start_s is None or end_s is None:
            return
        try:
            room_dim = self.rir_tab.parse_room_dim()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Room Dimensions", str(exc))
            return

        if self.rir_tab.use_est_rt60_cb.isChecked():
            if self.estimated_source_rt60 is None:
                QMessageBox.warning(self, "RT60 Unavailable", "Estimate Source RT60 first.")
                return
            rt60 = self.estimated_source_rt60
        else:
            try:
                rt60 = max(0.01, float(self.rir_tab.manual_rt60_edit.text()))
            except ValueError:
                QMessageBox.warning(self, "Invalid RT60", "Enter a valid positive RT60.")
                return

        self.rir_markers.append(
            RirMarker(
                start_s=start_s,
                end_s=end_s,
                mode=RirMode.SIMULATED,
                simulated_rir=SimulatedRirParams(rt60=rt60, room_dim=room_dim),
            )
        )
        self.rir_markers.sort(key=lambda m: m.start_s)
        self.rir_tab.refresh_markers(self.rir_markers)
        self.rir_tab.waveform.clear_selection()

    def remove_rir_markers(self, rows: list[int]) -> None:
        for row in rows:
            if 0 <= row < len(self.rir_markers):
                self.rir_markers.pop(row)
            if 0 <= row < len(self._auto_rir_base_wets):
                self._auto_rir_base_wets.pop(row)
        self.rir_tab.refresh_markers(self.rir_markers)

    def clear_rir_markers(self) -> None:
        self.rir_markers.clear()
        self._auto_rir_base_wets.clear()
        self.rir_tab.refresh_markers(self.rir_markers)

    # --- Step 3: Full Preview, Segment Audition & Final Export ---

    def run_full_preview(self) -> None:
        if not self.swapped_audio_path or not self.source_audio_path:
            QMessageBox.warning(self, "No Swapped Audio", "Perform Voice Swap first.")
            return
        try:
            room_dim = self.rir_tab.parse_room_dim()
        except ValueError:
            room_dim = self.rir_tab.current_environment().default_room_dim

        self.player.release_track("final_mix")
        mode = self.rir_tab.current_acoustics_mode()
        tracking = self.rir_tab.get_acoustic_tracking_params()
        self._start_worker(
            run_acoustics_and_preview_pipeline,
            config=self.config,
            model_manager=self.model_manager,
            source_audio_path=self.source_audio_path,
            swapped_audio_path=self.swapped_audio_path,
            default_room_dim=room_dim,
            rir_markers=list(self.rir_markers),
            use_global_s2r=(mode == AcousticsMode.AUTO_STATIC),
            global_s2r_rir_path=self.estimated_global_rir_path,
            global_s2r_wet_mix_pct=self.rir_tab.s2r_wet_slider.value(),
            auto_match_if_empty=(mode == AcousticsMode.AUTO_ADAPTIVE and self._s2r_available),
            dry_only=(mode == AcousticsMode.DRY),
            segment_duration_s=self.rir_tab.get_auto_segment_duration(),
            scene_cuts_s=list(self.scene_cuts_s),
            use_scene_cuts=(
                self.rir_tab.use_scene_cuts_cb.isChecked()
                or self.rir_tab.auto_scene_cuts_cb.isChecked()
            ),
            input_video_path=self.input_video_path,
            scene_detect_params=self.rir_tab.get_scene_detect_params(),
            acoustic_tracking=tracking,
            preseparated_vocals_path=self.separated_vocals_path,
            converted_voice_ranges=self._partial_mask_ranges(),
            on_success=self._on_step2_preview_bundle_done,
        )

    def _on_step2_preview_bundle_done(self, bundle: Step2PreviewBundle) -> None:
        if bundle.auto_rir is not None:
            self._on_auto_rir_done(bundle.auto_rir)
        if bundle.global_rir_path is not None:
            self._on_global_s2r_done((bundle.global_rir_path, bundle.global_rt60))
        self._on_full_preview_done(bundle.preview)

    def _on_full_preview_done(self, result: PreviewResult) -> None:
        old_preview = self.final_preview_audio_path
        self.final_preview_audio_path = result.preview_audio_path
        self.final_mix_tab.waveform.load_envelope(result.envelope)
        self.player.set_track_path("final_mix", result.preview_audio_path)
        self.final_mix_markers = result.active_markers
        self.final_mix_tab.set_markers(self.final_mix_markers)
        if old_preview is not None and old_preview != self.final_preview_audio_path:
            with contextlib.suppress(OSError):
                old_preview.unlink(missing_ok=True)
        if self.config.automation.auto_advance_tabs:
            self.step_tabs.setCurrentIndex(2)
        self._refresh_workflow_badges()
        self.log_status("Final mix preview ready.")

    def _select_final_mix_segment(self, row: int) -> None:
        if 0 <= row < len(self.final_mix_markers):
            m = self.final_mix_markers[row]
            self.final_mix_tab.waveform.set_playback_cursor(m.start_s)
            self.video_preview.sync_seek(m.start_s)

    def preview_single_segment(self, row: int) -> None:
        if not self.swapped_audio_path or not (0 <= row < len(self.final_mix_markers)):
            return
        marker = self.final_mix_markers[row]
        try:
            clip_path = render_segment_preview(
                config=self.config,
                swapped_audio_path=self.swapped_audio_path,
                marker=marker,
                segment_index=row,
            )
            self.player.play_temp_file(
                clip_path,
                video_offset_s=marker.start_s,
                label=f"Seg {row + 1} FX Audition",
            )
            self.log_status(
                f"Auditioning segment {row + 1} [{marker.start_s:.2f}s–{marker.end_s:.2f}s] ({marker.mode.value})."
            )
        except Exception as exc:
            self.log_status(f"Segment preview failed: {exc}", True)

    def run_final_export(self) -> None:
        if not self.input_video_path or not self.source_audio_path or not self.swapped_audio_path:
            QMessageBox.warning(self, "Missing Inputs", "Complete Voice Swap before exporting.")
            return
        if not self.output_dir_path:
            QMessageBox.warning(self, "Missing Output Folder", "Select an output folder first.")
            return

        mode = self.rir_tab.current_acoustics_mode()
        if mode == AcousticsMode.DRY and not self.final_mix_markers:
            markers_to_use: list[RirMarker] = []
            use_global_s2r = False
        else:
            markers_to_use = list(
                self.final_mix_markers if self.final_mix_markers else self.rir_markers
            )
            use_global_s2r = mode == AcousticsMode.AUTO_STATIC and not self.final_mix_markers
        demucs_params = self.final_mix_tab.get_demucs_params()
        tracking = self.rir_tab.get_acoustic_tracking_params()

        self._start_worker(
            run_final_export_pipeline,
            config=self.config,
            input_video_path=self.input_video_path,
            source_audio_path=self.source_audio_path,
            swapped_audio_path=self.swapped_audio_path,
            output_dir=self.output_dir_path,
            rir_markers=list(markers_to_use),
            use_global_s2r=use_global_s2r,
            global_s2r_rir_path=self.estimated_global_rir_path,
            global_s2r_wet_mix_pct=self.rir_tab.s2r_wet_slider.value(),
            demucs_params=demucs_params,
            preseparated_background_path=self.separated_background_path,
            smooth_morphing=tracking.smooth_morphing,
            morph_crossfade_ms=tracking.morph_crossfade_ms,
            converted_voice_ranges=self._partial_mask_ranges(),
            model_manager=self.model_manager,
            on_success=self._on_final_export_done,
        )

    def _on_final_export_done(self, final_video_path: Path) -> None:
        self.last_exported_video_path = final_video_path
        self._last_output_display_path = final_video_path
        self.video_preview.set_exported_video(final_video_path)
        self._refresh_file_display_labels()
        self._refresh_workflow_badges()
        self.log_status(
            f"Final video exported: {self._safe_label(str(final_video_path), '(hidden)')} "
            "(click 'Watch Exported MP4' in Video Preview to review)."
        )

    # --- Project Save / Load ---

    def save_project(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save Project", "", "VideoVoiceSwap Project (*.vvs.json)"
        )
        if not path_str:
            return
        try:
            room_dim = self.rir_tab.parse_room_dim()
        except ValueError:
            room_dim = [6.0, 4.0, 2.8]
        state = ProjectState(
            input_video_path=str(self.input_video_path) if self.input_video_path else None,
            target_voice_path=str(self.target_voice_path) if self.target_voice_path else None,
            output_dir_path=str(self.output_dir_path) if self.output_dir_path else None,
            environment=self.rir_tab.current_environment(),
            default_room_dim=room_dim,
            estimated_source_rt60=self.estimated_source_rt60,
            use_global_speech2rir=self.rir_tab.use_global_s2r_cb.isChecked(),
            global_s2r_wet_mix_pct=self.rir_tab.s2r_wet_slider.value(),
            auto_rir_segment_duration_s=self.rir_tab.get_auto_segment_duration(),
            use_scene_cuts_for_auto_rir=self.rir_tab.use_scene_cuts_cb.isChecked(),
            scene_cuts_s=list(self.scene_cuts_s),
            vc_params=self.swap_tab.get_vc_params(),
            scene_detect_params=self.rir_tab.get_scene_detect_params(),
            acoustic_tracking=self.rir_tab.get_acoustic_tracking_params(),
            demucs_params=self.final_mix_tab.get_demucs_params(),
            performance=self.config.performance,
            voice_markers=list(self.voice_markers),
            rir_markers=list(self.final_mix_markers or self.rir_markers),
        )
        state.save(Path(path_str))
        self.log_status(f"Project saved: {Path(path_str).name}")

    def load_project(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Load Project", "", "VideoVoiceSwap Project (*.vvs.json)"
        )
        if not path_str:
            return
        state = ProjectState.load(Path(path_str))
        self.swap_tab.set_vc_params(state.vc_params)
        self.rir_tab.set_acoustic_tracking_params(state.acoustic_tracking)
        self.final_mix_tab.set_demucs_params(state.demucs_params)
        self.config.performance = state.performance
        configure_torch_acceleration(self.config.performance)
        self.voice_markers = state.voice_markers
        self.rir_markers = state.rir_markers
        self._capture_auto_rir_base_wets(self.rir_markers)
        self.final_mix_markers = list(state.rir_markers)
        self.scene_cuts_s = state.scene_cuts_s
        self.estimated_source_rt60 = state.estimated_source_rt60
        self.rir_tab.set_source_rt60_summary(self.estimated_source_rt60)
        if state.use_global_speech2rir:
            self.rir_tab.set_acoustics_mode(AcousticsMode.AUTO_STATIC)
        elif state.environment == EnvironmentPreset.OUTSIDE:
            self.rir_tab.set_acoustics_mode(AcousticsMode.DRY)
        else:
            self.rir_tab.set_acoustics_mode(AcousticsMode.AUTO_ADAPTIVE)
        if state.output_dir_path:
            self.output_dir_path = Path(state.output_dir_path)
            self.setup_panel.open_output_btn.setEnabled(self.output_dir_path.exists())
        self._refresh_file_display_labels()
        self.swap_tab.refresh_markers(self.voice_markers)
        self.rir_tab.refresh_markers(self.rir_markers)
        self.final_mix_tab.set_markers(self.final_mix_markers)
        self._refresh_workflow_badges()
        self.log_status(f"Project loaded: {Path(path_str).name}")

    def closeEvent(self, event: QCloseEvent) -> None:
        self._elapsed_timer.stop()
        self._vram_timer.stop()
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        for w in list(self._retired_workers):
            w.wait(2000)
        self.player.stop()
        self.video_preview.stop()
        self.model_manager.unload_all()
        self.config.cleanup_tmp()
        super().closeEvent(event)
