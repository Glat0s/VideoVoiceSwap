"""Dedicated QtMultimedia audio playback controller with A/B track switching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

from videovoiceswap.ui.widgets.waveform import WaveformWidget


@dataclass
class _TrackBinding:
    path: Path | None = None
    waveform: WaveformWidget | None = None


class AudioPlayerController(QObject):
    """Manages audio playback, seeking, cursor sync, and instant A/B switching across tracks."""

    statusMessage = Signal(str, bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)

        self._tracks: dict[str, _TrackBinding] = {}
        self._active_track: str | None = None
        self._segment_end_s: float | None = None

        self._segment_timer = QTimer(self)
        self._segment_timer.setSingleShot(True)
        self._segment_timer.timeout.connect(self.pause)

        self.player.positionChanged.connect(self._on_position_changed)
        self.player.playbackStateChanged.connect(self._on_state_changed)

    def register_track(self, track_id: str, waveform: WaveformWidget) -> None:
        self._tracks[track_id] = _TrackBinding(path=None, waveform=waveform)

    def set_track_path(self, track_id: str, path: Path | None) -> None:
        if track_id not in self._tracks:
            self._tracks[track_id] = _TrackBinding()
        if self._active_track == track_id:
            self._segment_timer.stop()
            self._segment_end_s = None
            self.player.stop()
            self.player.setSource(QUrl())
            self._active_track = None
        self._tracks[track_id].path = path
        wf = self._tracks[track_id].waveform
        if wf is not None:
            wf.set_playback_cursor(0.0)

    def release_track(self, track_id: str) -> None:
        """Stop playback and close any OS file handle held on `track_id`."""
        if self._active_track == track_id:
            self._segment_timer.stop()
            self._segment_end_s = None
            self.player.stop()
            self.player.setSource(QUrl())
            self._active_track = None

    def get_track_path(self, track_id: str) -> Path | None:
        binding = self._tracks.get(track_id)
        return binding.path if binding else None

    def current_position_s(self) -> float:
        return self.player.position() / 1000.0

    def is_playing(self) -> bool:
        return self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def play_track(self, track_id: str) -> None:
        binding = self._tracks.get(track_id)
        if not binding or not binding.path or not binding.path.exists():
            self.statusMessage.emit(f"Audio track '{track_id}' is not loaded.", True)
            return

        waveform = binding.waveform
        # Toggle pause/resume on same track
        if self._active_track == track_id:
            if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self.pause()
                return
            if self.player.playbackState() == QMediaPlayer.PlaybackState.PausedState:
                self.player.play()
                cur_s = self.current_position_s()
                if self._segment_end_s is not None and self._segment_end_s > cur_s:
                    rem_ms = int((self._segment_end_s - cur_s) * 1000)
                    if rem_ms > 0:
                        self._segment_timer.start(rem_ms)
                self.statusMessage.emit(f"Resumed '{track_id}'.", False)
                return

        if self.player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self.player.stop()

        start_s = 0.0
        end_s = waveform.duration_sec if waveform else 0.0
        if waveform is not None:
            sel_start, sel_end = waveform.get_current_selection()
            if sel_start is not None and sel_end is not None:
                start_s, end_s = sel_start, sel_end
            else:
                start_s = waveform.playback_cursor_pos_sec
                if start_s >= max(0.0, waveform.duration_sec - 0.05):
                    start_s = 0.0

        self._active_track = track_id
        self.player.setSource(QUrl.fromLocalFile(str(binding.path)))
        self.player.setPosition(int(start_s * 1000))
        self._segment_timer.stop()

        dur_ms = int((end_s - start_s) * 1000)
        self._segment_end_s = end_s if end_s > start_s else None
        if dur_ms > 50 or end_s <= 0:
            if dur_ms > 50:
                self._segment_timer.start(dur_ms)
            QTimer.singleShot(25, self.player.play)
            self.statusMessage.emit(f"Playing '{track_id}' from {start_s:.2f}s.", False)
        else:
            self.statusMessage.emit("Selected segment is too short to play.", False)

    def play_temp_file(self, audio_path: Path) -> None:
        """Play a one-off preview clip (e.g. single segment audition)."""
        self._segment_timer.stop()
        self._segment_end_s = None
        self._active_track = None
        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(str(audio_path)))
        QTimer.singleShot(25, self.player.play)

    def switch_ab(self, target_track_id: str) -> None:
        """Switch playback to `target_track_id` at the exact current timestamp."""
        binding = self._tracks.get(target_track_id)
        if not binding or not binding.path or not binding.path.exists():
            self.statusMessage.emit(f"Track '{target_track_id}' is not ready for A/B.", True)
            return

        pos_s = self.current_position_s()
        was_playing = self.is_playing()
        self._segment_timer.stop()
        self._segment_end_s = None
        self.player.stop()

        self._active_track = target_track_id
        self.player.setSource(QUrl.fromLocalFile(str(binding.path)))
        self.player.setPosition(int(pos_s * 1000))
        if binding.waveform:
            binding.waveform.set_playback_cursor(pos_s)
        if was_playing:
            QTimer.singleShot(25, self.player.play)
        self.statusMessage.emit(f"A/B switched to '{target_track_id}' at {pos_s:.2f}s.", False)

    def toggle_play_pause(self, fallback_track_id: str) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play_track(self._active_track or fallback_track_id)

    def pause(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
            self._segment_timer.stop()

    def stop(self) -> None:
        self._segment_timer.stop()
        self._segment_end_s = None
        if self.player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self.player.stop()

        if self._active_track and self._active_track in self._tracks:
            wf = self._tracks[self._active_track].waveform
            if wf is not None:
                sel_start, _ = wf.get_current_selection()
                if sel_start is None or wf.playback_cursor_pos_sec >= max(
                    0.0, wf.duration_sec - 0.05
                ):
                    wf.set_playback_cursor(0.0)

    def seek(self, track_id: str, time_s: float) -> None:
        binding = self._tracks.get(track_id)
        if not binding or not binding.path or not binding.path.exists():
            return
        was_playing = self.is_playing()
        switching = self._active_track != track_id
        if switching:
            self._segment_timer.stop()
            self._segment_end_s = None
            self.player.stop()
            self._active_track = track_id
            self.player.setSource(QUrl.fromLocalFile(str(binding.path)))

        self.player.setPosition(int(max(0.0, time_s) * 1000))
        if binding.waveform is not None:
            binding.waveform.set_playback_cursor(time_s)
        if was_playing and switching:
            QTimer.singleShot(25, self.player.play)

    def _on_position_changed(self, position_ms: int) -> None:
        if not self._active_track:
            return
        binding = self._tracks.get(self._active_track)
        if binding and binding.waveform and binding.waveform.duration_sec > 0:
            binding.waveform.set_playback_cursor(position_ms / 1000.0)

    def _on_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state != QMediaPlayer.PlaybackState.StoppedState or not self._active_track:
            return
        binding = self._tracks.get(self._active_track)
        if (
            binding
            and binding.waveform
            and self.player.duration() > 0
            and self.player.position() >= self.player.duration() - 150
        ):
            binding.waveform.set_playback_cursor(0.0)
