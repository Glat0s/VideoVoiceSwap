"""Dedicated QtMultimedia audio playback controller with exact range playback, A/B, & video sync."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

from videovoiceswap.ui.widgets.waveform import WaveformWidget

_TRACK_LABELS: dict[str, str] = {
    "source": "Original Video Audio",
    "swapped": "Swapped Voice (Dry)",
    "final_mix": "Final Mix Preview",
}


@dataclass
class _TrackBinding:
    path: Path | None = None
    waveform: WaveformWidget | None = None


class AudioPlayerController(QObject):
    """Manages audio playback, exact marker range playback, A/B switching, and video sync."""

    statusMessage = Signal(str, bool)
    # Emitted to keep an attached muted VideoPreviewPanel locked to the master audio clock
    videoPlayRequested = Signal(float)  # video_time_s
    videoPauseRequested = Signal(float)  # video_time_s
    videoSeekRequested = Signal(float)  # video_time_s
    videoPositionTick = Signal(float)  # video_time_s during active playback
    activeSourceLabelChanged = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)

        self._tracks: dict[str, _TrackBinding] = {}
        self._active_track: str | None = None
        self._loaded_path: Path | None = None
        self._segment_start_s: float | None = None
        self._segment_end_s: float | None = None
        self._video_offset_s: float = 0.0
        self._sync_video_active: bool = True
        self._pending_play_gen: int = 0
        self._pending_seek_ms: int | None = None

        # Safety fallback timer in case QtMultimedia stops emitting position ticks at end of short clips
        self._segment_timer = QTimer(self)
        self._segment_timer.setSingleShot(True)
        self._segment_timer.timeout.connect(self._on_segment_timer_expired)

        self.player.positionChanged.connect(self._on_position_changed)
        self.player.playbackStateChanged.connect(self._on_state_changed)
        self.player.mediaStatusChanged.connect(self._on_media_status_changed)

    def register_track(self, track_id: str, waveform: WaveformWidget) -> None:
        self._tracks[track_id] = _TrackBinding(path=None, waveform=waveform)

    def set_track_path(self, track_id: str, path: Path | None) -> None:
        if track_id not in self._tracks:
            self._tracks[track_id] = _TrackBinding()
        if self._active_track == track_id:
            self._clear_segment_bounds()
            self._pending_play_gen += 1
            self.player.stop()
            self.player.setSource(QUrl())
            self._loaded_path = None
            self._active_track = None
        self._tracks[track_id].path = path
        wf = self._tracks[track_id].waveform
        if wf is not None:
            wf.set_playback_cursor(0.0)

    def release_track(self, track_id: str) -> None:
        """Stop playback and close any OS file handle held on `track_id`."""
        if self._active_track == track_id:
            self._clear_segment_bounds()
            self._pending_play_gen += 1
            self.player.stop()
            self.player.setSource(QUrl())
            self._loaded_path = None
            self._active_track = None

    def get_track_path(self, track_id: str) -> Path | None:
        binding = self._tracks.get(track_id)
        return binding.path if binding else None

    def current_position_s(self) -> float:
        return self.player.position() / 1000.0

    def is_playing(self) -> bool:
        return self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def _clear_segment_bounds(self) -> None:
        self._segment_timer.stop()
        self._segment_start_s = None
        self._segment_end_s = None
        self._pending_seek_ms = None

    def _on_media_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        if (
            self._pending_seek_ms is not None
            and status
            in (
                QMediaPlayer.MediaStatus.LoadedMedia,
                QMediaPlayer.MediaStatus.BufferedMedia,
            )
        ):
            target_ms = self._pending_seek_ms
            self._pending_seek_ms = None
            if abs(self.player.position() - target_ms) > 80:
                self.player.setPosition(target_ms)

    def _schedule_play(
        self,
        *,
        video_time_s: float | None = None,
        seek_ms: int | None = None,
        delay_ms: int = 25,
    ) -> None:
        self._pending_play_gen += 1
        gen = self._pending_play_gen

        def _do_play() -> None:
            if gen != self._pending_play_gen:
                return
            if seek_ms is not None and abs(self.player.position() - seek_ms) > 80:
                self.player.setPosition(seek_ms)
            self.player.play()
            if self._sync_video_active and video_time_s is not None:
                self.videoPlayRequested.emit(max(0.0, video_time_s))

        if delay_ms <= 0:
            _do_play()
        else:
            QTimer.singleShot(delay_ms, _do_play)

    def play_range(
        self,
        track_id: str,
        start_s: float,
        end_s: float,
        *,
        label: str | None = None,
    ) -> None:
        """Always play strictly ``[start_s, end_s]`` on ``track_id`` and stop cleanly at ``end_s``.

        Safe to call repeatedly while already playing, paused, or stopped — never toggles to
        pause and never inherits stale end bounds from previous markers.
        """
        binding = self._tracks.get(track_id)
        if not binding or not binding.path or not binding.path.exists():
            self.statusMessage.emit(f"Audio track '{track_id}' is not loaded.", True)
            return

        s = max(0.0, float(start_s))
        e = float(end_s)
        if binding.waveform is not None and binding.waveform.duration_sec > 0:
            s = min(s, binding.waveform.duration_sec)
            e = min(e, binding.waveform.duration_sec)
        if e <= s + 0.03:
            self.statusMessage.emit("Selected segment is too short to play.", False)
            return

        self._clear_segment_bounds()
        self._video_offset_s = 0.0
        self._sync_video_active = True
        self._segment_start_s = s
        self._segment_end_s = e

        same_source = self._active_track == track_id and self._loaded_path == binding.path
        self._active_track = track_id
        self.activeSourceLabelChanged.emit(label or _TRACK_LABELS.get(track_id, track_id))

        if not same_source:
            self.player.stop()
            self.player.setSource(QUrl.fromLocalFile(str(binding.path)))
            self._loaded_path = binding.path
        elif self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()

        seek_ms = int(round(s * 1000.0))
        self._pending_seek_ms = seek_ms if not same_source and seek_ms > 0 else None
        self.player.setPosition(seek_ms)
        if binding.waveform is not None:
            binding.waveform.set_playback_cursor(s)
        self.videoSeekRequested.emit(s)

        # Fallback timer slightly padded (+180 ms) so positionChanged performs the exact stop first
        dur_ms = int(round((e - s) * 1000.0))
        self._segment_timer.start(dur_ms + 180)
        self._schedule_play(
            video_time_s=s,
            seek_ms=seek_ms,
            delay_ms=0 if same_source else 35,
        )
        self.statusMessage.emit(
            f"Playing '{track_id}' [{s:.2f}s – {e:.2f}s] ({e - s:.2f}s).", False
        )

    def play_track(self, track_id: str) -> None:
        binding = self._tracks.get(track_id)
        if not binding or not binding.path or not binding.path.exists():
            self.statusMessage.emit(f"Audio track '{track_id}' is not loaded.", True)
            return

        waveform = binding.waveform
        sel_start: float | None = None
        sel_end: float | None = None
        if waveform is not None:
            sel_start, sel_end = waveform.get_current_selection()

        # Toggle pause/resume on same track ONLY when no new selection range supersedes it
        if self._active_track == track_id and self._loaded_path == binding.path:
            if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self.pause()
                return
            if self.player.playbackState() == QMediaPlayer.PlaybackState.PausedState:
                cur_s = self.current_position_s()
                # If user selected a different range while paused, play that exact range
                if (
                    sel_start is not None
                    and sel_end is not None
                    and (
                        self._segment_end_s is None
                        or abs(self._segment_end_s - sel_end) > 0.05
                        or cur_s < sel_start - 0.05
                        or cur_s >= sel_end - 0.05
                    )
                ):
                    self.play_range(track_id, sel_start, sel_end)
                    return
                self._sync_video_active = True
                self.player.play()
                self.videoPlayRequested.emit(max(0.0, cur_s + self._video_offset_s))
                if self._segment_end_s is not None and self._segment_end_s > cur_s:
                    rem_ms = int((self._segment_end_s - cur_s) * 1000) + 180
                    if rem_ms > 50:
                        self._segment_timer.start(rem_ms)
                self.statusMessage.emit(f"Resumed '{track_id}'.", False)
                return

        if sel_start is not None and sel_end is not None:
            self.play_range(track_id, sel_start, sel_end)
            return

        if self.player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self.player.stop()

        start_s = 0.0
        if waveform is not None:
            start_s = waveform.playback_cursor_pos_sec
            if start_s >= max(0.0, waveform.duration_sec - 0.05):
                start_s = 0.0

        self._clear_segment_bounds()
        self._video_offset_s = 0.0
        self._sync_video_active = True
        self._active_track = track_id
        self._loaded_path = binding.path
        self.activeSourceLabelChanged.emit(_TRACK_LABELS.get(track_id, track_id))

        seek_ms = int(round(start_s * 1000.0))
        self._pending_seek_ms = seek_ms if seek_ms > 0 else None
        self.player.setSource(QUrl.fromLocalFile(str(binding.path)))
        self.player.setPosition(seek_ms)
        self.videoSeekRequested.emit(start_s)
        self._schedule_play(video_time_s=start_s, seek_ms=seek_ms, delay_ms=35)
        self.statusMessage.emit(f"Playing '{track_id}' from {start_s:.2f}s.", False)

    def play_temp_file(
        self,
        audio_path: Path,
        *,
        video_offset_s: float | None = None,
        label: str = "Clip Preview",
    ) -> None:
        """Play a one-off preview clip (e.g. target voice or Step 3 segment audition).

        When ``video_offset_s`` is provided, the synced video preview jumps to that exact
        timestamp and plays along with the auditioned audio clip.
        """
        self._clear_segment_bounds()
        self._active_track = None
        self._loaded_path = audio_path
        self._sync_video_active = video_offset_s is not None
        self._video_offset_s = float(video_offset_s) if video_offset_s is not None else 0.0
        self.activeSourceLabelChanged.emit(label)

        self.player.stop()
        self.player.setSource(QUrl.fromLocalFile(str(audio_path)))
        if self._sync_video_active:
            self.videoSeekRequested.emit(self._video_offset_s)
            self._schedule_play(video_time_s=self._video_offset_s, delay_ms=25)
        else:
            self.videoPauseRequested.emit(-1.0)
            self._schedule_play(video_time_s=None, delay_ms=25)

    def switch_ab(self, target_track_id: str) -> None:
        """Switch playback to `target_track_id` at the exact current timestamp (keeping video synced)."""
        binding = self._tracks.get(target_track_id)
        if not binding or not binding.path or not binding.path.exists():
            self.statusMessage.emit(f"Track '{target_track_id}' is not ready for A/B.", True)
            return

        pos_s = self.current_position_s()
        was_playing = self.is_playing()
        self._clear_segment_bounds()
        self._video_offset_s = 0.0
        self._sync_video_active = True
        self.player.stop()

        self._active_track = target_track_id
        self._loaded_path = binding.path
        self.activeSourceLabelChanged.emit(_TRACK_LABELS.get(target_track_id, target_track_id))
        seek_ms = int(round(pos_s * 1000.0))
        self._pending_seek_ms = seek_ms if seek_ms > 0 else None
        self.player.setSource(QUrl.fromLocalFile(str(binding.path)))
        self.player.setPosition(seek_ms)
        if binding.waveform:
            binding.waveform.set_playback_cursor(pos_s)
        self.videoSeekRequested.emit(pos_s)
        if was_playing:
            self._schedule_play(video_time_s=pos_s, seek_ms=seek_ms, delay_ms=35)
        self.statusMessage.emit(f"A/B switched to '{target_track_id}' at {pos_s:.2f}s.", False)

    def toggle_play_pause(self, fallback_track_id: str) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play_track(self._active_track or fallback_track_id)

    def pause(self) -> None:
        self._pending_play_gen += 1
        self._segment_timer.stop()
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        if self._sync_video_active:
            self.videoPauseRequested.emit(
                max(0.0, self.current_position_s() + self._video_offset_s)
            )

    def stop(self) -> None:
        self._pending_play_gen += 1
        self._clear_segment_bounds()
        if self.player.playbackState() != QMediaPlayer.PlaybackState.StoppedState:
            self.player.stop()
        self.videoPauseRequested.emit(0.0)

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
        t = max(0.0, float(time_s))
        was_playing = self.is_playing()
        switching = self._active_track != track_id or self._loaded_path != binding.path
        self._clear_segment_bounds()
        self._video_offset_s = 0.0
        self._sync_video_active = True
        if switching:
            self.player.stop()
            self._active_track = track_id
            self._loaded_path = binding.path
            self.activeSourceLabelChanged.emit(_TRACK_LABELS.get(track_id, track_id))
            self.player.setSource(QUrl.fromLocalFile(str(binding.path)))

        self.player.setPosition(int(round(t * 1000.0)))
        if binding.waveform is not None:
            binding.waveform.set_playback_cursor(t)
        self.videoSeekRequested.emit(t)
        if was_playing and switching:
            self._schedule_play(video_time_s=t, delay_ms=25)

    def _finish_bounded_segment(self) -> None:
        end_s = self._segment_end_s
        self._clear_segment_bounds()
        self._pending_play_gen += 1
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        if end_s is not None:
            if self._active_track and self._active_track in self._tracks:
                wf = self._tracks[self._active_track].waveform
                if wf is not None:
                    wf.set_playback_cursor(end_s)
            if self._sync_video_active:
                self.videoPauseRequested.emit(max(0.0, end_s + self._video_offset_s))
            self.statusMessage.emit(f"Stopped at marker end ({end_s:.2f}s).", False)

    def _on_segment_timer_expired(self) -> None:
        if self._segment_end_s is not None:
            self._finish_bounded_segment()

    def _on_position_changed(self, position_ms: int) -> None:
        # Ignore transient 0ms ticks while Qt6 FFmpeg is still completing an async post-load seek
        if self._pending_seek_ms is not None and self._pending_seek_ms > 200 and position_ms < 80:
            return
        pos_s = position_ms / 1000.0

        # Exact position-driven range stop (eliminates timer drift on marker playback)
        if self._segment_end_s is not None and pos_s >= (self._segment_end_s - 0.015):
            self._finish_bounded_segment()
            return

        if self._active_track:
            binding = self._tracks.get(self._active_track)
            if binding and binding.waveform and binding.waveform.duration_sec > 0:
                binding.waveform.set_playback_cursor(pos_s)

        if self._sync_video_active and self.is_playing():
            self.videoPositionTick.emit(max(0.0, pos_s + self._video_offset_s))

    def _on_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state != QMediaPlayer.PlaybackState.StoppedState:
            return
        if self._sync_video_active:
            self.videoPauseRequested.emit(-1.0)
        if not self._active_track:
            return
        binding = self._tracks.get(self._active_track)
        if (
            binding
            and binding.waveform
            and self.player.duration() > 0
            and self.player.position() >= self.player.duration() - 150
        ):
            binding.waveform.set_playback_cursor(0.0)
