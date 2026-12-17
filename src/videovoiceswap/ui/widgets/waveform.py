"""High-performance QPixmap-cached, zoomable WaveformWidget."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from videovoiceswap.audio.waveform import WaveformEnvelope


@dataclass(slots=True)
class VisualMarker:
    start_s: float
    end_s: float
    color: QColor
    label: str = ""


class WaveformWidget(QWidget):
    """Interactive audio waveform with cached QPixmap rendering, zoom/pan, and markers."""

    clickedPosition = Signal(float)
    selectionFinalized = Signal(float, float)
    markerClicked = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(96)
        self.setMouseTracking(True)

        self._envelope: WaveformEnvelope | None = None
        self.duration_sec: float = 0.0

        # Viewport in seconds for zoom & pan
        self._view_start_s: float = 0.0
        self._view_end_s: float = 0.0

        self.playback_cursor_pos_sec: float = 0.0
        self.show_playback_cursor: bool = False

        self.selection_start_sec: float | None = None
        self.selection_end_sec: float | None = None
        self._is_selecting: bool = False
        self._is_dragging_cursor: bool = False
        self._is_panning: bool = False
        self._pan_anchor_x: float = 0.0
        self._pan_anchor_view_start: float = 0.0
        self._cursor_handle_px: float = 10.0

        self._markers: list[VisualMarker] = []
        self._waveform_pixmap: QPixmap | None = None
        self._pixmap_dirty: bool = True

        self._bg_color = QColor(24, 26, 32)
        self._ruler_color = QColor(150, 158, 175)
        self._wave_pen = QPen(QColor(66, 165, 245, 220), 1.0)
        self._cursor_pen = QPen(QColor(239, 83, 80), 2.0)
        self._selection_brush = QBrush(QColor(66, 165, 245, 65))

    def load_envelope(self, envelope: WaveformEnvelope | None) -> None:
        self._envelope = envelope
        self.duration_sec = envelope.duration_s if envelope is not None else 0.0
        self._view_start_s = 0.0
        self._view_end_s = self.duration_sec
        self.playback_cursor_pos_sec = 0.0
        self.show_playback_cursor = False
        self.selection_start_sec = None
        self.selection_end_sec = None
        self._is_selecting = False
        self._is_dragging_cursor = False
        self._markers.clear()
        self._invalidate_cache()
        self.update()

    def reset_zoom(self) -> None:
        self._view_start_s = 0.0
        self._view_end_s = self.duration_sec
        self._invalidate_cache()
        self.update()

    def set_playback_cursor(self, time_sec: float) -> None:
        if self.duration_sec > 0:
            self.playback_cursor_pos_sec = max(0.0, min(time_sec, self.duration_sec))
            self.show_playback_cursor = True
            self.update()

    def hide_playback_cursor(self) -> None:
        self.show_playback_cursor = False
        self.update()

    def set_selection(self, start_s: float, end_s: float) -> None:
        self.selection_start_sec = max(0.0, min(start_s, self.duration_sec))
        self.selection_end_sec = max(0.0, min(end_s, self.duration_sec))
        self.update()

    def clear_selection(self) -> None:
        self.selection_start_sec = None
        self.selection_end_sec = None
        self._is_selecting = False
        self.update()

    def get_current_selection(self) -> tuple[float | None, float | None]:
        if self.selection_start_sec is not None and self.selection_end_sec is not None:
            start = min(self.selection_start_sec, self.selection_end_sec)
            end = max(self.selection_start_sec, self.selection_end_sec)
            if end > start + 0.01:
                return start, end
        return None, None

    def set_visual_markers(self, markers: list[VisualMarker]) -> None:
        self._markers = sorted(markers, key=lambda m: m.start_s)
        self.update()

    def add_visual_marker(
        self,
        start_s: float,
        end_s: float,
        color: QColor | None = None,
        label: str = "",
    ) -> None:
        if self.duration_sec <= 0 or end_s <= start_s:
            return
        self._markers.append(
            VisualMarker(
                start_s=max(0.0, start_s),
                end_s=min(self.duration_sec, end_s),
                color=color or QColor(255, 165, 0, 90),
                label=label,
            )
        )
        self._markers.sort(key=lambda m: m.start_s)
        self.update()

    def clear_all_visual_markers(self) -> None:
        self._markers.clear()
        self.clear_selection()

    def _time_to_x(self, time_sec: float) -> float:
        span = self._view_end_s - self._view_start_s
        if span <= 0 or self.width() <= 0:
            return 0.0
        return ((time_sec - self._view_start_s) / span) * self.width()

    def _x_to_time(self, x_pos: float) -> float:
        span = self._view_end_s - self._view_start_s
        if self.width() <= 0 or span <= 0:
            return 0.0
        t = self._view_start_s + (x_pos / self.width()) * span
        return max(0.0, min(t, self.duration_sec))

    def _invalidate_cache(self) -> None:
        self._pixmap_dirty = True

    def _rebuild_waveform_pixmap(self) -> None:
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return

        pix = QPixmap(w, h)
        pix.fill(self._bg_color)
        painter = QPainter(pix)

        ruler_h = 16
        wave_top = ruler_h
        wave_h = max(1, h - ruler_h)
        mid_y = wave_top + wave_h / 2.0
        amp_scale = wave_h / 2.2

        # Center baseline
        painter.setPen(QPen(QColor(55, 60, 72), 1))
        painter.drawLine(0, int(mid_y), w, int(mid_y))

        if self._envelope is not None and self._envelope.num_bins > 0 and self.duration_sec > 0:
            span = self._view_end_s - self._view_start_s
            # Time ruler ticks
            painter.setPen(QPen(self._ruler_color, 1))
            num_ticks = max(2, min(10, w // 90))
            for i in range(num_ticks + 1):
                t = self._view_start_s + (i / num_ticks) * span
                x = int((i / num_ticks) * w)
                painter.drawLine(x, 0, x, 5)
                if i < num_ticks:
                    painter.drawText(x + 3, 12, f"{t:.1f}s")

            # Draw waveform from precomputed min/max bins
            env = self._envelope
            n_bins = env.num_bins
            start_bin = max(0, int((self._view_start_s / self.duration_sec) * n_bins))
            end_bin = min(
                n_bins, max(start_bin + 1, int((self._view_end_s / self.duration_sec) * n_bins))
            )
            visible_bins = end_bin - start_bin

            painter.setPen(self._wave_pen)
            mins = env.mins[start_bin:end_bin]
            maxs = env.maxs[start_bin:end_bin]

            for px in range(w):
                b0 = int((px / w) * visible_bins)
                b1 = max(b0 + 1, int(((px + 1) / w) * visible_bins))
                b1 = min(b1, visible_bins)
                if b0 >= visible_bins:
                    break
                lo = float(mins[b0:b1].min())
                hi = float(maxs[b0:b1].max())
                y_lo = mid_y - lo * amp_scale
                y_hi = mid_y - hi * amp_scale
                painter.drawLine(QPointF(px, y_lo), QPointF(px, y_hi))
        else:
            painter.setPen(self._ruler_color)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No audio loaded")

        painter.end()
        self._waveform_pixmap = pix
        self._pixmap_dirty = False

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._invalidate_cache()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self._pixmap_dirty or self._waveform_pixmap is None:
            self._rebuild_waveform_pixmap()

        painter = QPainter(self)
        if self._waveform_pixmap is not None:
            painter.drawPixmap(0, 0, self._waveform_pixmap)

        if self.duration_sec <= 0:
            painter.end()
            return

        h = self.height()
        # 1. Visual markers
        for m in self._markers:
            x0 = self._time_to_x(m.start_s)
            x1 = self._time_to_x(m.end_s)
            if x1 < 0 or x0 > self.width():
                continue
            painter.fillRect(QRectF(x0, 16, max(1.0, x1 - x0), h - 16), QBrush(m.color))

        # 2. Active drag selection
        sel_start, sel_end = self.get_current_selection()
        if sel_start is not None and sel_end is not None:
            sx0 = self._time_to_x(sel_start)
            sx1 = self._time_to_x(sel_end)
            painter.fillRect(QRectF(sx0, 16, max(1.0, sx1 - sx0), h - 16), self._selection_brush)

        # 3. Playback cursor
        if self.show_playback_cursor:
            cx = self._time_to_x(self.playback_cursor_pos_sec)
            if 0 <= cx <= self.width():
                painter.setPen(self._cursor_pen)
                painter.drawLine(QPointF(cx, 0), QPointF(cx, h))

        painter.end()

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom horizontally around the mouse cursor."""
        if self.duration_sec <= 0:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.8 if delta > 0 else 1.25
        cursor_t = self._x_to_time(event.position().x())
        old_span = self._view_end_s - self._view_start_s
        new_span = max(min(self.duration_sec, old_span * factor), min(self.duration_sec, 0.5))

        ratio = (cursor_t - self._view_start_s) / old_span if old_span > 0 else 0.5
        new_start = max(0.0, cursor_t - ratio * new_span)
        new_end = min(self.duration_sec, new_start + new_span)
        new_start = max(0.0, new_end - new_span)

        self._view_start_s = new_start
        self._view_end_s = new_end
        self._invalidate_cache()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.duration_sec <= 0:
            return

        x = event.position().x()
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton
            and event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self._is_panning = True
            self._pan_anchor_x = x
            self._pan_anchor_view_start = self._view_start_s
            return

        if event.button() == Qt.MouseButton.LeftButton:
            t = self._x_to_time(x)
            if self.show_playback_cursor:
                cx = self._time_to_x(self.playback_cursor_pos_sec)
                if abs(x - cx) <= self._cursor_handle_px / 2.0:
                    self._is_dragging_cursor = True
                    self.set_playback_cursor(t)
                    self.clickedPosition.emit(t)
                    return

            for m in self._markers:
                if self._time_to_x(m.start_s) <= x <= self._time_to_x(m.end_s):
                    self.markerClicked.emit(m.start_s, m.end_s)
                    break

            self.clickedPosition.emit(t)
            self._is_selecting = True
            self.selection_start_sec = t
            self.selection_end_sec = t
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.duration_sec <= 0:
            return
        x = event.position().x()
        if self._is_panning and self.width() > 0:
            span = self._view_end_s - self._view_start_s
            dt = -((x - self._pan_anchor_x) / self.width()) * span
            new_start = max(0.0, min(self._pan_anchor_view_start + dt, self.duration_sec - span))
            self._view_start_s = new_start
            self._view_end_s = new_start + span
            self._invalidate_cache()
            self.update()
        elif self._is_dragging_cursor:
            t = self._x_to_time(x)
            self.set_playback_cursor(t)
            self.clickedPosition.emit(t)
        elif self._is_selecting:
            self.selection_end_sec = self._x_to_time(x)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._is_panning:
            self._is_panning = False
            return
        if event.button() == Qt.MouseButton.LeftButton and self.duration_sec > 0:
            t = self._x_to_time(event.position().x())
            if self._is_dragging_cursor:
                self._is_dragging_cursor = False
                self.clickedPosition.emit(t)
                self.update()
                return
            if self._is_selecting:
                self._is_selecting = False
                self.selection_end_sec = t
                start, end = self.get_current_selection()
                if start is not None and end is not None:
                    self.selectionFinalized.emit(start, end)
                self.update()
