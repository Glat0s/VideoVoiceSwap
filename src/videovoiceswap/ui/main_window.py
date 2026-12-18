"""Main application window coordinating modular tabs, pipelines, playback, and state."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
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
from videovoiceswap.domain.params import EnvironmentPreset
from videovoiceswap.domain.project import ProjectState
from videovoiceswap.models.clearvoice import ClearVoiceRunner
from videovoiceswap.models.diarization import PYANNOTE_AVAILABLE, run_speaker_diarization
from videovoiceswap.models.manager import ModelManager
from videovoiceswap.models.rt60 import estimate_rt60_blind_file
from videovoiceswap.models.scenedetect import SCENEDETECT_AVAILABLE, detect_scene_cuts
from videovoiceswap.models.speech2rir import Speech2RIRRunner
from videovoiceswap.pipelines.auto_rir import run_auto_rir_pipeline, run_global_s2r_pipeline
from videovoiceswap.pipelines.export import run_final_export_pipeline
from videovoiceswap.pipelines.preview import (
    PreviewResult,
    render_segment_preview,
    run_full_preview_pipeline,
)
from videovoiceswap.pipelines.voice_swap import VoiceSwapResult, run_voice_swap_pipeline
from videovoiceswap.ui.audio_player import AudioPlayerController
from videovoiceswap.ui.tabs import FinalMixTab, RirTab, SetupPanel, SwapTab
from videovoiceswap.ui.worker import TaskWorker

logger = logging.getLogger(__name__)


def _extract_source_audio_task(
    video_path: Path,
    tmp_dir: Path,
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
    if progress_callback:
        progress_callback(100, "Source audio ready.")
    return {
        "audio_path": out_wav,
        "sr": sr,
        "duration_s": envelope.duration_s,
        "fps": info.fps,
        "envelope": envelope,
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
    """Thin PySide6 main window orchestrating modular tabs and background pipelines."""

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.config.ensure_dirs()
        self.model_manager = ModelManager(self.config)
        self.settings = QSettings("VideoVoiceSwap", "VideoVoiceSwap")

        self.setWindowTitle("VideoVoiceSwap v0.2")
        self.resize(1520, 920)

        # Session state
        self.input_video_path: Path | None = None
        self.target_voice_path: Path | None = None
        self.output_dir_path: Path | None = None
        self.source_audio_path: Path | None = None
        self.source_audio_sr: int = 0
        self.source_audio_duration_s: float = 0.0
        self.swapped_audio_path: Path | None = None
        self.estimated_global_rir_path: Path | None = None
        self.estimated_source_rt60: float | None = None
        self.diarization_results: dict[str, list[tuple[float, float]]] = {}
        self.scene_cuts_s: list[float] = []
        self.voice_markers: list[VoiceMarker] = []
        self.rir_markers: list[RirMarker] = []
        self.final_mix_markers: list[RirMarker] = []

        self._s2r_available = Speech2RIRRunner.is_available(self.config)
        self._clearvoice_available = ClearVoiceRunner.is_available(self.config)
        self._worker: TaskWorker | None = None
        self._retired_workers: list[TaskWorker] = []

        self._build_menu()
        self._build_ui()
        self._setup_playback()
        self._connect_signals()
        self._setup_shortcuts()
        self._restore_preferences()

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

        file_menu.addSeparator()
        quit_act = QAction("Exit", self)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.setup_panel = SetupPanel(initial_hf_token=self.config.hf_token, parent=self)
        layout.addWidget(self.setup_panel)

        self.step_tabs = QTabWidget()
        self.swap_tab = SwapTab(pyannote_available=PYANNOTE_AVAILABLE, parent=self)
        self.rir_tab = RirTab(
            s2r_available=self._s2r_available,
            scenedetect_available=SCENEDETECT_AVAILABLE,
            parent=self,
        )
        self.final_mix_tab = FinalMixTab(parent=self)

        self.step_tabs.addTab(self.swap_tab, "1. Source & Voice Swap")
        self.step_tabs.addTab(self.rir_tab, "2. Acoustics / RIR")
        self.step_tabs.addTab(self.final_mix_tab, "3. Final Mix & Export")
        layout.addWidget(self.step_tabs, 1)

        # Bottom status, progress, cancel & output path
        status_group = QGroupBox("Status & Progress")
        status_layout = QVBoxLayout(status_group)

        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setStyleSheet(
            "QPushButton:enabled { background-color: #C62828; color: white; }"
        )
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.cancel_btn)
        status_layout.addLayout(prog_row)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setFixedHeight(88)
        status_layout.addWidget(self.log_box)

        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Latest Output:"))
        self.output_path_edit = QLineEdit()
        self.output_path_edit.setReadOnly(True)
        self.output_path_edit.setPlaceholderText("Processed outputs will appear here.")
        out_row.addWidget(self.output_path_edit, 1)
        status_layout.addLayout(out_row)

        layout.addWidget(status_group)

    def _setup_playback(self) -> None:
        self.player = AudioPlayerController(self)
        self.player.register_track("source", self.swap_tab.waveform)
        self.player.register_track("swapped", self.rir_tab.waveform)
        self.player.register_track("final_mix", self.final_mix_tab.waveform)
        self.player.statusMessage.connect(self.log_status)

    def _connect_signals(self) -> None:
        # Setup panel
        self.setup_panel.selectVideoRequested.connect(self.select_video_file)
        self.setup_panel.selectTargetAudioRequested.connect(self.select_target_audio_file)
        self.setup_panel.cleanTargetAudioRequested.connect(self.run_clean_target_audio)
        self.setup_panel.selectOutputDirRequested.connect(self.select_output_dir)
        self.setup_panel.calculateRt60Requested.connect(self.run_rt60_estimation)
        self.setup_panel.environmentChanged.connect(self._on_environment_changed)

        # Step 1: Swap Tab
        self.swap_tab.playRequested.connect(lambda: self.player.play_track("source"))
        self.swap_tab.pauseRequested.connect(self.player.pause)
        self.swap_tab.stopRequested.connect(self.player.stop)
        self.swap_tab.seekRequested.connect(lambda t: self.player.seek("source", t))
        self.swap_tab.addSelectionMarkerRequested.connect(self.add_source_marker_from_selection)
        self.swap_tab.markFullAudioRequested.connect(self.mark_full_source_audio)
        self.swap_tab.removeMarkersRequested.connect(self.remove_source_markers)
        self.swap_tab.clearMarkersRequested.connect(self.clear_source_markers)
        self.swap_tab.detectSpeakersRequested.connect(self.run_speaker_diarization)
        self.swap_tab.applySpeakerRequested.connect(self.apply_speaker_markers)
        self.swap_tab.swapVoiceRequested.connect(self.run_voice_swap)

        # Step 2: RIR Tab
        self.rir_tab.playRequested.connect(lambda: self.player.play_track("swapped"))
        self.rir_tab.pauseRequested.connect(self.player.pause)
        self.rir_tab.stopRequested.connect(self.player.stop)
        self.rir_tab.abSourceRequested.connect(lambda: self.player.switch_ab("source"))
        self.rir_tab.seekRequested.connect(lambda t: self.player.seek("swapped", t))
        self.rir_tab.globalS2rToggled.connect(self._on_global_s2r_toggled)
        self.rir_tab.detectSceneCutsRequested.connect(self.run_scene_detection)
        self.rir_tab.autoGenerateRirRequested.connect(self.run_auto_rir)
        self.rir_tab.addManualRirMarkerRequested.connect(self.add_manual_rir_marker)
        self.rir_tab.removeRirMarkersRequested.connect(self.remove_rir_markers)
        self.rir_tab.clearRirMarkersRequested.connect(self.clear_rir_markers)
        self.rir_tab.generatePreviewRequested.connect(self.run_full_preview)

        # Step 3: Final Mix Tab
        self.final_mix_tab.playRequested.connect(lambda: self.player.play_track("final_mix"))
        self.final_mix_tab.pauseRequested.connect(self.player.pause)
        self.final_mix_tab.stopRequested.connect(self.player.stop)
        self.final_mix_tab.abSourceRequested.connect(lambda: self.player.switch_ab("source"))
        self.final_mix_tab.abSwappedRequested.connect(lambda: self.player.switch_ab("swapped"))
        self.final_mix_tab.seekRequested.connect(lambda t: self.player.seek("final_mix", t))
        self.final_mix_tab.previewSegmentRequested.connect(self.preview_single_segment)
        self.final_mix_tab.finalExportRequested.connect(self.run_final_export)

        self.cancel_btn.clicked.connect(self.cancel_active_task)

    def _setup_shortcuts(self) -> None:
        play_sc = QShortcut(QKeySequence("Space"), self)
        play_sc.activated.connect(self._shortcut_toggle_play)

        add_m_sc = QShortcut(QKeySequence("M"), self)
        add_m_sc.activated.connect(self._shortcut_add_marker)

    def _shortcut_toggle_play(self) -> None:
        tab_tracks = {0: "source", 1: "swapped", 2: "final_mix"}
        self.player.toggle_play_pause(tab_tracks.get(self.step_tabs.currentIndex(), "source"))

    def _shortcut_add_marker(self) -> None:
        if self.step_tabs.currentIndex() == 0:
            self.add_source_marker_from_selection()
        elif self.step_tabs.currentIndex() == 1:
            self.add_manual_rir_marker()

    def _restore_preferences(self) -> None:
        saved_out = self.settings.value("output_dir", "")
        if isinstance(saved_out, str) and saved_out:
            p = Path(saved_out)
            if p.exists():
                self.output_dir_path = p
                self.setup_panel.output_dir_edit.setText(str(p))

    # --- Logging & Worker Lifecycle ---

    def log_status(self, message: str, is_error: bool = False) -> None:
        ts = time.strftime("%H:%M:%S")
        prefix = "ERROR" if is_error else "INFO"
        self.log_box.append(f"[{ts}] {prefix}: {message}")
        self.statusBar().showMessage(message, 6000)

    def _set_busy(self, busy: bool) -> None:
        self.cancel_btn.setEnabled(busy)
        self.setup_panel.setEnabled(not busy)
        self.swap_tab.swap_btn.setEnabled(not busy)
        self.swap_tab.detect_speakers_btn.setEnabled((not busy) and PYANNOTE_AVAILABLE)
        self.rir_tab.apply_preview_btn.setEnabled(not busy)
        self.rir_tab.detect_scenes_btn.setEnabled((not busy) and SCENEDETECT_AVAILABLE)
        self.final_mix_tab.export_btn.setEnabled(not busy)
        if not busy:
            self._update_rir_controls_enabled()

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

        self._set_busy(True)
        self.progress_bar.setRange(0, 0 if indeterminate else 100)
        if not indeterminate:
            self.progress_bar.setValue(0)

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
        """Detach active worker while preserving a strong reference until QThread.finished."""
        if self._worker is worker:
            self._worker = None
        if worker not in self._retired_workers:
            self._retired_workers.append(worker)
        worker.wait(5000)

    def _cleanup_worker(self, worker: TaskWorker) -> None:
        """Safely release QThread after Qt confirms the OS thread has exited."""
        if self._worker is worker:
            self._worker = None
        if worker in self._retired_workers:
            self._retired_workers.remove(worker)
        worker.deleteLater()

    def _on_worker_progress(self, value: int, desc: str) -> None:
        if self.progress_bar.maximum() == 0:
            self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(value)
        self.statusBar().showMessage(f"{desc} ({value}%)")

    def _finish_worker(self, worker: TaskWorker, callback: Any, result: Any) -> None:
        self._retire_worker(worker)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self._set_busy(False)
        callback(result)

    def _on_worker_failed(self, worker: TaskWorker, err: str) -> None:
        self._retire_worker(worker)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._set_busy(False)
        self.log_status(f"Task failed: {err}", True)
        QMessageBox.critical(self, "Processing Error", err)

    def _on_worker_cancelled(self, worker: TaskWorker) -> None:
        self._retire_worker(worker)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._set_busy(False)
        self.log_status("Operation cancelled.", False)

    def cancel_active_task(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.log_status("Cancellation requested — stopping after current step...")

    # --- File Selection ---

    def select_video_file(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Select Input Video", "", "Video Files (*.mp4 *.mkv *.mov *.avi)"
        )
        if not path_str:
            return
        self.input_video_path = Path(path_str)
        self.setup_panel.video_edit.setText(self.input_video_path.name)
        self.log_status(f"Loading video: {self.input_video_path.name}")
        self._start_worker(
            _extract_source_audio_task,
            self.input_video_path,
            self.config.tmp_dir,
            on_success=self._on_source_audio_loaded,
        )

    def _on_source_audio_loaded(self, data: dict[str, Any]) -> None:
        self.source_audio_path = data["audio_path"]
        self.source_audio_sr = int(data["sr"])
        self.source_audio_duration_s = float(data["duration_s"])
        env: WaveformEnvelope = data["envelope"]

        self.setup_panel.set_video_fps(data.get("fps"))
        self.swap_tab.waveform.load_envelope(env)
        self.player.set_track_path("source", self.source_audio_path)

        # Reset downstream state cleanly
        self.voice_markers.clear()
        self.swap_tab.refresh_markers(self.voice_markers)
        self.diarization_results.clear()
        self.swap_tab.speaker_combo.clear()
        self.scene_cuts_s.clear()
        self.rir_tab.use_scene_cuts_cb.setEnabled(False)
        self.swapped_audio_path = None
        self.rir_tab.waveform.load_envelope(None)
        self.final_mix_tab.waveform.load_envelope(None)
        self.rir_markers.clear()
        self.final_mix_markers.clear()
        self.rir_tab.refresh_markers(self.rir_markers)
        self.final_mix_tab.set_markers(self.final_mix_markers)
        self.estimated_global_rir_path = None
        self._update_rir_controls_enabled()

        self.log_status(
            f"Source audio ready ({self.source_audio_duration_s:.2f}s @ {self.source_audio_sr}Hz)."
        )

    def select_target_audio_file(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Select Target Voice Audio", "", "Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg)"
        )
        if not path_str:
            return
        picked = Path(path_str)
        if picked.suffix.lower() != ".wav":
            try:
                wav_out = self.config.tmp_dir / f"{picked.stem}_converted.wav"
                convert_audio_to_wav(picked, wav_out)
                self.target_voice_path = wav_out
            except Exception as exc:
                self.target_voice_path = None
                self.log_status(f"Audio conversion failed: {exc}", True)
                QMessageBox.critical(self, "Conversion Error", str(exc))
                return
        else:
            self.target_voice_path = picked

        self.setup_panel.target_edit.setText(self.target_voice_path.name)
        self.setup_panel.clean_target_btn.setEnabled(self._clearvoice_available)
        self.log_status(f"Target voice selected: {self.target_voice_path.name}")

    def select_output_dir(self) -> None:
        start = str(self.output_dir_path) if self.output_dir_path else str(Path.cwd())
        chosen = QFileDialog.getExistingDirectory(self, "Select Output Directory", start)
        if not chosen:
            return
        self.output_dir_path = Path(chosen)
        self.output_dir_path.mkdir(parents=True, exist_ok=True)
        self.setup_panel.output_dir_edit.setText(str(self.output_dir_path))
        self.settings.setValue("output_dir", str(self.output_dir_path))
        self.log_status(f"Output directory set: {self.output_dir_path}")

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
        self.setup_panel.target_edit.setText(f"{cleaned_path.name} (Cleaned)")
        self.log_status(f"Target voice enhanced: {cleaned_path.name}")

    # --- Step 1: Source Markers, Diarization & Voice Swap ---

    def add_source_marker_from_selection(self) -> None:
        if not self.source_audio_path:
            return
        start_s, end_s = self.swap_tab.waveform.get_current_selection()
        if start_s is None or end_s is None:
            return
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
        token = self.setup_panel.hf_token_edit.text().strip()
        if not token:
            QMessageBox.warning(
                self,
                "Hugging Face Token",
                "Enter your Hugging Face token in Global Config or .env.",
            )
            return
        self._start_worker(
            run_speaker_diarization,
            self.source_audio_path,
            token,
            rttm_output_path=self.config.tmp_dir / "diarization.rttm",
            on_success=self._on_diarization_done,
            indeterminate=True,
        )

    def _on_diarization_done(self, segments: dict[str, list[tuple[float, float]]]) -> None:
        self.diarization_results = segments
        self.swap_tab.set_speakers(segments)
        self.log_status(f"Speaker diarization complete: found {len(segments)} speaker(s).")

    def apply_speaker_markers(self, speaker_id: str) -> None:
        for start_s, end_s in self.diarization_results.get(speaker_id, []):
            self._add_voice_marker(
                VoiceMarker(start_s=start_s, end_s=end_s, label=f"Speaker: {speaker_id}")
            )
        self.log_status(f"Applied markers for {speaker_id}.")

    def run_voice_swap(self) -> None:
        if not self.source_audio_path:
            QMessageBox.warning(self, "Missing Source", "Please select an input video first.")
            return
        if not self.target_voice_path or not self.target_voice_path.exists():
            QMessageBox.warning(self, "Missing Target", "Please select a target voice file first.")
            return
        if not self.voice_markers:
            QMessageBox.warning(
                self, "No Markers", "Add at least one marker (or click Mark Full Audio)."
            )
            return

        vc_params = self.setup_panel.get_vc_params()
        self.log_status("Starting Seed-VC voice conversion...")
        self._start_worker(
            run_voice_swap_pipeline,
            config=self.config,
            model_manager=self.model_manager,
            source_audio_path=self.source_audio_path,
            target_voice_path=self.target_voice_path,
            markers=list(self.voice_markers),
            params=vc_params,
            on_success=self._on_voice_swap_done,
        )

    def _on_voice_swap_done(self, result: VoiceSwapResult) -> None:
        self.swapped_audio_path = result.swapped_audio_path
        self.rir_tab.waveform.load_envelope(result.envelope)
        self.player.set_track_path("swapped", self.swapped_audio_path)
        self.output_path_edit.setText(str(self.swapped_audio_path))
        self.rir_markers.clear()
        self.rir_tab.refresh_markers(self.rir_markers)
        self._update_rir_controls_enabled()
        self.step_tabs.setCurrentIndex(1)
        self.log_status(f"Voice swap finished: {self.swapped_audio_path.name}")

    # --- Step 2: RT60, Scene Detection, Speech2RIR & Manual RIR ---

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
        if rt60 is not None:
            self.setup_panel.rt60_display_edit.setText(f"{rt60:.3f}")
            self.log_status(f"Estimated source RT60: {rt60:.3f}s")
        else:
            self.setup_panel.rt60_display_edit.setText("N/A")
            self.log_status("Could not reliably estimate source RT60.", True)

    def _on_environment_changed(self, preset: EnvironmentPreset) -> None:
        if preset == EnvironmentPreset.OUTSIDE and self.rir_tab.use_global_s2r_cb.isChecked():
            self.rir_tab.use_global_s2r_cb.setChecked(False)
        self._update_rir_controls_enabled()

    def _update_rir_controls_enabled(self) -> None:
        is_outside = self.setup_panel.current_environment() == EnvironmentPreset.OUTSIDE
        s2r_ok = self._s2r_available and not is_outside
        global_s2r = self.rir_tab.use_global_s2r_cb.isChecked() and s2r_ok

        self.rir_tab.use_global_s2r_cb.setEnabled(s2r_ok)
        self.rir_tab.mode_tabs.setTabEnabled(0, not global_s2r)
        self.rir_tab.mode_tabs.setTabEnabled(1, global_s2r)
        self.rir_tab.auto_rir_btn.setEnabled(
            (not global_s2r) and s2r_ok and self.swapped_audio_path is not None
        )
        self.rir_tab.use_scene_cuts_cb.setEnabled(
            (not global_s2r) and s2r_ok and len(self.scene_cuts_s) > 0
        )

    def _on_global_s2r_toggled(self, checked: bool) -> None:
        self._update_rir_controls_enabled()
        if checked:
            self.rir_tab.mode_tabs.setCurrentIndex(1)
            self.rir_markers.clear()
            self.rir_tab.refresh_markers(self.rir_markers)
            if self.source_audio_path:
                self._start_worker(
                    run_global_s2r_pipeline,
                    config=self.config,
                    model_manager=self.model_manager,
                    source_audio_path=self.source_audio_path,
                    on_success=self._on_global_s2r_done,
                )
        else:
            self.rir_tab.mode_tabs.setCurrentIndex(0)

    def _on_global_s2r_done(self, result: tuple[Path, float | None]) -> None:
        rir_path, est_rt60 = result
        self.estimated_global_rir_path = rir_path
        if est_rt60 is not None:
            self.estimated_source_rt60 = est_rt60
            self.setup_panel.rt60_display_edit.setText(f"{est_rt60:.3f}")
        self.log_status(f"Global Speech2RIR ready: {rir_path.name}")

    def run_scene_detection(self) -> None:
        if not self.input_video_path:
            QMessageBox.warning(self, "No Video", "Load a video first.")
            return
        params = self.setup_panel.get_scene_detect_params()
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
            room_dim = self.setup_panel.parse_room_dim()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Room Dimensions", str(exc))
            return

        self._start_worker(
            run_auto_rir_pipeline,
            config=self.config,
            model_manager=self.model_manager,
            source_audio_path=self.source_audio_path,
            default_room_dim=room_dim,
            segment_duration_s=self.rir_tab.get_auto_segment_duration(),
            scene_cuts_s=list(self.scene_cuts_s),
            use_scene_cuts=self.rir_tab.use_scene_cuts_cb.isChecked(),
            on_success=self._on_auto_rir_done,
        )

    def _on_auto_rir_done(self, markers: list[RirMarker]) -> None:
        self.rir_markers = markers
        self.rir_tab.refresh_markers(self.rir_markers)
        self.final_mix_markers = list(markers)
        self.final_mix_tab.set_markers(self.final_mix_markers)
        self.log_status(f"Auto-RIR generated {len(markers)} segment marker(s).")

    def add_manual_rir_marker(self) -> None:
        if not self.swapped_audio_path:
            return
        start_s, end_s = self.rir_tab.waveform.get_current_selection()
        if start_s is None or end_s is None:
            return
        try:
            room_dim = self.setup_panel.parse_room_dim()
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
        self.rir_tab.refresh_markers(self.rir_markers)

    def clear_rir_markers(self) -> None:
        self.rir_markers.clear()
        self.rir_tab.refresh_markers(self.rir_markers)

    # --- Step 3: Full Preview, Segment Audition & Final Export ---

    def run_full_preview(self) -> None:
        if not self.swapped_audio_path:
            QMessageBox.warning(self, "No Swapped Audio", "Perform Voice Swap first.")
            return
        self._start_worker(
            run_full_preview_pipeline,
            config=self.config,
            swapped_audio_path=self.swapped_audio_path,
            rir_markers=list(self.rir_markers),
            use_global_s2r=self.rir_tab.use_global_s2r_cb.isChecked(),
            global_s2r_rir_path=self.estimated_global_rir_path,
            global_s2r_wet_mix_pct=self.rir_tab.s2r_wet_slider.value(),
            on_success=self._on_full_preview_done,
        )

    def _on_full_preview_done(self, result: PreviewResult) -> None:
        self.final_mix_tab.waveform.load_envelope(result.envelope)
        self.player.set_track_path("final_mix", result.preview_audio_path)
        self.final_mix_markers = result.active_markers
        self.final_mix_tab.set_markers(self.final_mix_markers)
        self.step_tabs.setCurrentIndex(2)
        self.log_status("Final mix preview ready.")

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
            self.player.play_temp_file(clip_path)
            self.log_status(f"Auditioning segment {row + 1} ({marker.mode.value}).")
        except Exception as exc:
            self.log_status(f"Segment preview failed: {exc}", True)

    def run_final_export(self) -> None:
        if not self.input_video_path or not self.source_audio_path or not self.swapped_audio_path:
            QMessageBox.warning(self, "Missing Inputs", "Complete Voice Swap before exporting.")
            return
        if not self.output_dir_path:
            QMessageBox.warning(self, "Missing Output Dir", "Select an output directory first.")
            return

        markers_to_use = self.final_mix_markers if self.final_mix_markers else self.rir_markers
        use_global_s2r = self.rir_tab.use_global_s2r_cb.isChecked() and not self.final_mix_markers
        demucs_params = self.final_mix_tab.get_demucs_params()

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
            on_success=self._on_final_export_done,
        )

    def _on_final_export_done(self, final_video_path: Path) -> None:
        self.output_path_edit.setText(str(final_video_path))
        self.log_status(f"Final video exported: {final_video_path}")

    # --- Project Save / Load ---

    def save_project(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save Project", "", "VideoVoiceSwap Project (*.vvs.json)"
        )
        if not path_str:
            return
        try:
            room_dim = self.setup_panel.parse_room_dim()
        except ValueError:
            room_dim = [6.0, 4.0, 2.8]
        state = ProjectState(
            input_video_path=str(self.input_video_path) if self.input_video_path else None,
            target_voice_path=str(self.target_voice_path) if self.target_voice_path else None,
            output_dir_path=str(self.output_dir_path) if self.output_dir_path else None,
            environment=self.setup_panel.current_environment(),
            default_room_dim=room_dim,
            estimated_source_rt60=self.estimated_source_rt60,
            use_global_speech2rir=self.rir_tab.use_global_s2r_cb.isChecked(),
            global_s2r_wet_mix_pct=self.rir_tab.s2r_wet_slider.value(),
            auto_rir_segment_duration_s=self.rir_tab.get_auto_segment_duration(),
            use_scene_cuts_for_auto_rir=self.rir_tab.use_scene_cuts_cb.isChecked(),
            scene_cuts_s=list(self.scene_cuts_s),
            vc_params=self.setup_panel.get_vc_params(),
            scene_detect_params=self.setup_panel.get_scene_detect_params(),
            demucs_params=self.final_mix_tab.get_demucs_params(),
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
        self.setup_panel.set_vc_params(state.vc_params)
        self.final_mix_tab.set_demucs_params(state.demucs_params)
        self.voice_markers = state.voice_markers
        self.rir_markers = state.rir_markers
        self.final_mix_markers = list(state.rir_markers)
        self.scene_cuts_s = state.scene_cuts_s
        self.estimated_source_rt60 = state.estimated_source_rt60
        if state.output_dir_path:
            self.output_dir_path = Path(state.output_dir_path)
            self.setup_panel.output_dir_edit.setText(state.output_dir_path)
        self.swap_tab.refresh_markers(self.voice_markers)
        self.rir_tab.refresh_markers(self.rir_markers)
        self.final_mix_tab.set_markers(self.final_mix_markers)
        self.log_status(f"Project loaded: {Path(path_str).name}")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(3000)
        self.player.stop()
        self.model_manager.unload_all()
        self.config.cleanup_tmp()
        super().closeEvent(event)
