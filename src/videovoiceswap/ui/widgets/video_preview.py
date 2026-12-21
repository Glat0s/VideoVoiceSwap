"""Synced collapsible & pop-out video preview player powered by QtMultimedia QVideoWidget."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from videovoiceswap.ui.theme import format_timecode


class _PopOutVideoDialog(QDialog):
    """Resizable floating window hosting VideoPreviewPanel when popped out."""

    reDockRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VideoVoiceSwap — Video Preview")
        self.resize(860, 540)
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(6, 6, 6, 6)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.reDockRequested.emit()
        event.accept()


class VideoPreviewPanel(QWidget):
    """Synchronized video preview pane tracking the master audio timeline across all 3 steps.

    - In normal timeline mode, runs muted (``setAudioOutput(None)``) and follows
      ``AudioPlayerController`` play/pause/seek/A-B/marker-range/segment-audition events.
    - After final export, can also play the exported MP4 directly with its final mixed audio.
    - Supports 1-click docking/hiding and popping out onto a second monitor.
    """

    playPauseRequested = Signal()
    popOutToggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._offscreen = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
        self._source_video_path: Path | None = None
        self._exported_video_path: Path | None = None
        self._watching_exported: bool = False
        self._duration_s: float = 0.0
        self._popout_dialog: _PopOutVideoDialog | None = None
        self._dock_host: QVBoxLayout | None = None

        self._video_player = QMediaPlayer(self)
        self._export_audio_output = QAudioOutput(self)
        # Keep muted during timeline sync; AudioPlayerController drives the active audio track
        self._export_audio_output.setMuted(True)
        self._video_player.setAudioOutput(self._export_audio_output)

        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._group = QGroupBox("Video Preview")
        layout = QVBoxLayout(self._group)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        hdr = QHBoxLayout()
        self.source_badge = QLabel("No video loaded")
        self.source_badge.setProperty("role", "badge")
        self.source_badge.setToolTip(
            "Shows which audio track is currently synchronized with the video picture."
        )
        self.time_label = QLabel("00:00.0")
        self.time_label.setProperty("role", "timecode")
        self.popout_btn = QPushButton("Pop Out")
        self.popout_btn.setToolTip("Detach Video Preview into a resizable floating window.")
        hdr.addWidget(self.source_badge, 1)
        hdr.addWidget(self.time_label)
        hdr.addWidget(self.popout_btn)
        layout.addLayout(hdr)

        if not self._offscreen:
            self.video_widget: QWidget = QVideoWidget(self)
            self.video_widget.setMinimumSize(220, 130)
            self.video_widget.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self._video_player.setVideoOutput(self.video_widget)
        else:
            # Lightweight placeholder under headless CI offscreen Qt platform
            placeholder = QLabel("Video Preview (headless)")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setMinimumSize(220, 130)
            self.video_widget = placeholder
        layout.addWidget(self.video_widget, 1)

        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("Play / Pause")
        self.play_btn.setToolTip(
            "Play or pause the active timeline track in sync with the video (Shortcut: Space)."
        )
        self.watch_export_btn = QPushButton("Watch Exported MP4")
        self.watch_export_btn.setCheckable(True)
        self.watch_export_btn.setEnabled(False)
        self.watch_export_btn.setToolTip(
            "Play the exported final MP4 video (with its muxed audio) directly inside this player."
        )
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.watch_export_btn, 1)
        layout.addLayout(ctrl)

        outer.addWidget(self._group)

    def _connect_signals(self) -> None:
        self.play_btn.clicked.connect(self._on_play_clicked)
        self.watch_export_btn.toggled.connect(self._on_watch_export_toggled)
        self.popout_btn.clicked.connect(self.toggle_popout)
        self._video_player.positionChanged.connect(self._on_video_pos_changed)

    def set_dock_host(self, host_layout: QVBoxLayout) -> None:
        """Remember the parent layout so closing a popped-out window cleanly re-docks the panel."""
        self._dock_host = host_layout

    def set_source_video(self, video_path: Path | None, duration_s: float = 0.0) -> None:
        """Load the input video for silent frame-accurate sync across Steps 1–3."""
        self._source_video_path = video_path
        self._duration_s = max(0.0, float(duration_s))
        self._watching_exported = False
        self.watch_export_btn.blockSignals(True)
        self.watch_export_btn.setChecked(False)
        self.watch_export_btn.blockSignals(False)

        self._video_player.stop()
        self._export_audio_output.setMuted(True)
        if video_path is not None and video_path.exists():
            self._video_player.setSource(QUrl.fromLocalFile(str(video_path)))
            self._video_player.setPosition(0)
            self._video_player.pause()
            self.source_badge.setText("Video · Original Video Audio")
            self.time_label.setText(f"00:00.0 / {format_timecode(self._duration_s)}")
        else:
            self._video_player.setSource(QUrl())
            self.source_badge.setText("No video loaded")
            self.time_label.setText("00:00.0")

    def set_exported_video(self, mp4_path: Path | None) -> None:
        """Enable the 'Watch Exported MP4' toggle once export finishes."""
        self._exported_video_path = mp4_path
        has_mp4 = mp4_path is not None and mp4_path.exists()
        self.watch_export_btn.setEnabled(has_mp4)
        if not has_mp4 and self._watching_exported:
            self.watch_export_btn.setChecked(False)

    def set_active_audio_label(self, label: str) -> None:
        if not self._watching_exported and self._source_video_path is not None:
            self.source_badge.setText(f"Video · {label}")

    def sync_seek(self, time_s: float) -> None:
        """Scrub paused or playing video frame to ``time_s``."""
        if self._watching_exported or self._source_video_path is None:
            return
        t = max(0.0, float(time_s))
        self._video_player.setPosition(int(round(t * 1000.0)))
        self._update_time_label(t)

    def sync_play(self, time_s: float) -> None:
        """Seek and play muted video locked to master audio starting at ``time_s``."""
        if self._source_video_path is None:
            return
        if self._watching_exported:
            self.watch_export_btn.setChecked(False)
        t = max(0.0, float(time_s))
        self._video_player.setPosition(int(round(t * 1000.0)))
        self._video_player.play()
        self._update_time_label(t)

    def sync_pause(self, time_s: float) -> None:
        """Pause muted video (optionally snapping frame to ``time_s`` when >= 0)."""
        if self._watching_exported or self._source_video_path is None:
            return
        if self._video_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._video_player.pause()
        if time_s >= 0.0:
            self._video_player.setPosition(int(round(time_s * 1000.0)))
            self._update_time_label(time_s)

    def sync_position_tick(self, audio_time_s: float) -> None:
        """Keep video lip-sync tight without stutter (nudges only if drift > 180 ms)."""
        if self._watching_exported or self._source_video_path is None:
            return
        if self._video_player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            return
        vid_s = self._video_player.position() / 1000.0
        if abs(vid_s - audio_time_s) > 0.18:
            self._video_player.setPosition(int(round(audio_time_s * 1000.0)))
        self._update_time_label(audio_time_s)

    def _on_play_clicked(self) -> None:
        if self._watching_exported:
            if self._video_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self._video_player.pause()
            else:
                self._video_player.play()
        else:
            self.playPauseRequested.emit()

    def _on_watch_export_toggled(self, checked: bool) -> None:
        if checked and self._exported_video_path and self._exported_video_path.exists():
            self._watching_exported = True
            self._video_player.stop()
            self._export_audio_output.setMuted(False)
            self._video_player.setSource(QUrl.fromLocalFile(str(self._exported_video_path)))
            self._video_player.setPosition(0)
            self._video_player.play()
            self.source_badge.setText(f"Exported MP4 · {self._exported_video_path.name}")
        else:
            self._watching_exported = False
            self._video_player.stop()
            self._export_audio_output.setMuted(True)
            if self._source_video_path and self._source_video_path.exists():
                self._video_player.setSource(QUrl.fromLocalFile(str(self._source_video_path)))
                self._video_player.pause()
                self.source_badge.setText("Video · Original Video Audio")
            else:
                self._video_player.setSource(QUrl())
                self.source_badge.setText("No video loaded")

    def _on_video_pos_changed(self, pos_ms: int) -> None:
        if self._watching_exported:
            self._update_time_label(pos_ms / 1000.0)

    def _update_time_label(self, cur_s: float) -> None:
        if self._duration_s > 0:
            self.time_label.setText(
                f"{format_timecode(cur_s)} / {format_timecode(self._duration_s)}"
            )
        else:
            self.time_label.setText(format_timecode(cur_s))

    def toggle_popout(self) -> None:
        if self._popout_dialog is not None:
            self._redock()
            return
        dlg = _PopOutVideoDialog(self.window())
        dlg.reDockRequested.connect(self._redock)
        self._popout_dialog = dlg
        self.setParent(dlg)
        dlg.main_layout.addWidget(self)
        self.show()
        self.popout_btn.setText("Dock")
        dlg.show()
        self.popOutToggled.emit(True)

    def _redock(self) -> None:
        dlg = self._popout_dialog
        self._popout_dialog = None
        if self._dock_host is not None:
            self._dock_host.addWidget(self)
        self.popout_btn.setText("Pop Out")
        if dlg is not None:
            dlg.close()
            dlg.deleteLater()
        self.popOutToggled.emit(False)

    def stop(self) -> None:
        self._video_player.stop()
        if self._popout_dialog is not None:
            self._redock()
