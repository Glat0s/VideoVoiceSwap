"""High-performance QPixmap-cached, zoomable WaveformWidget with hover timecode & markers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from videovoiceswap.audio.waveform import WaveformEnvelope
from videovoiceswap.ui.theme import format_timecode


@dataclass(slots=True)
class VisualMarker:
    start_s: float
    end_s: float
    color: QColor
    label: str = ""


class WaveformWidget(QWidget):
    """Interactive audio waveform with cached QPixmap rendering, zoom/pan, hover line, and markers."""

    clickedPosition = Signal(float)
    selectionFinalized = Signal(float, float)
    selectionChanged = Signal(object, object)  # (start_s | None, end_s | None)
    markerClicked = Signal(float, float)
    hoverPositionChanged = Signal(float)  # -1.0 when mouse leaves

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(80)
        self.setMouseTracking(True)
        self.setToolTip(
            "Waveform Controls:\n"
            "• Click: Seek playback cursor\n"
            "• Click & Drag: Select a time range (snaps magnetically to 00:00.0 / End near edges)\n"
            "• Drag Top Ruler: Scrub playback cursor\n"
            "• Right-click: Clear selection\n"
            "• Mouse Wheel: Zoom in / out around cursor\n"
            "• Shift + Drag (or Middle-Drag): Pan horizontally"
        )

        self._envelope: WaveformEnvelope | None = None
        self.duration_sec: float = 0.0

        self._view_start_s: float = 0.0
        self._view_end_s: float = 0.0

        self.playback_cursor_pos_sec: float = 0.0
        self.show_playback_cursor: bool = False

        self.selection_start_sec: float | None = None
        self.selection_end_sec: float | None = None
        self._is_selecting: bool = False
        self._clicked_marker: bool = False
        self._press_x: float = 0.0
        self._is_dragging_cursor: bool = False
        self._is_panning: bool = False
        self._pan_anchor_x: float = 0.0
        self._pan_anchor_view_start: float = 0.0
        self._cursor_handle_px: float = 10.0
        self._edge_snap_px: float = 14.0
        self._hover_time_s: float | None = None

        self._markers: list[VisualMarker] = []
        self._acoustic_times_s: np.ndarray | None = None
        self._acoustic_rt60_s: np.ndarray | None = None
        self._acoustic_drr_db: np.ndarray | None = None
        self._acoustic_shifts_s: list[float] = []
        self._waveform_pixmap: QPixmap | None = None
        self._pixmap_dirty: bool = True

        self._bg_color = QColor(17, 20, 28)
        self._ruler_bg = QColor(24, 29, 40)
        self._ruler_color = QColor(156, 168, 192)
        self._wave_pen = QPen(QColor(79, 172, 254, 230), 1.0)
        self._cursor_pen = QPen(QColor(248, 113, 113), 2.0)
        self._hover_pen = QPen(QColor(255, 255, 255, 70), 1.0, Qt.PenStyle.DashLine)
        self._selection_brush = QBrush(QColor(59, 130, 246, 70))
        self._rt60_curve_pen = QPen(QColor(251, 191, 36, 225), 2.0)
        self._shift_line_pen = QPen(QColor(56, 189, 248, 210), 1.5, Qt.PenStyle.DashLine)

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
        self._hover_time_s = None
        self._markers.clear()
        self._acoustic_times_s = None
        self._acoustic_rt60_s = None
        self._acoustic_drr_db = None
        self._acoustic_shifts_s.clear()
        self._invalidate_cache()
        self.selectionChanged.emit(None, None)
        self.update()

    @property
    def hover_time_s(self) -> float | None:
        return self._hover_time_s

    def set_acoustic_curve(
        self,
        times_s: np.ndarray | None,
        rt60_s: np.ndarray | None,
        drr_db: np.ndarray | None = None,
        change_points_s: list[float] | None = None,
    ) -> None:
        """Overlay a time-varying RT60(t) trajectory curve and acoustic shift markers."""
        if times_s is None or rt60_s is None or times_s.size == 0 or rt60_s.size == 0:
            self._acoustic_times_s = None
            self._acoustic_rt60_s = None
            self._acoustic_drr_db = None
            self._acoustic_shifts_s = []
        else:
            self._acoustic_times_s = np.asarray(times_s, dtype=np.float32)
            self._acoustic_rt60_s = np.asarray(rt60_s, dtype=np.float32)
            self._acoustic_drr_db = (
                np.asarray(drr_db, dtype=np.float32) if drr_db is not None else None
            )
            self._acoustic_shifts_s = list(change_points_s or [])
        self.update()

    def sample_acoustic_at(self, time_s: float) -> tuple[float | None, float | None]:
        """Return interpolated ``(rt60_s, drr_db)`` at ``time_s`` if an acoustic curve is loaded."""
        if self._acoustic_times_s is None or self._acoustic_times_s.size == 0:
            return None, None
        t = float(
            np.clip(time_s, float(self._acoustic_times_s[0]), float(self._acoustic_times_s[-1]))
        )
        rt60_val: float | None = None
        if self._acoustic_rt60_s is not None:
            valid_r = np.isfinite(self._acoustic_rt60_s)
            if np.any(valid_r):
                rt60_val = float(
                    np.interp(t, self._acoustic_times_s[valid_r], self._acoustic_rt60_s[valid_r])
                )
        drr_val: float | None = None
        if self._acoustic_drr_db is not None:
            valid_d = np.isfinite(self._acoustic_drr_db)
            if np.any(valid_d):
                drr_val = float(
                    np.interp(t, self._acoustic_times_s[valid_d], self._acoustic_drr_db[valid_d])
                )
        return rt60_val, drr_val

    def zoom_by(self, factor: float, anchor_time_s: float | None = None) -> None:
        if self.duration_sec <= 0:
            return
        old_span = self._view_end_s - self._view_start_s
        if old_span <= 0:
            return
        center = (
            anchor_time_s if anchor_time_s is not None else (self._view_start_s + old_span / 2.0)
        )
        new_span = max(min(self.duration_sec, old_span * factor), min(self.duration_sec, 0.5))
        ratio = (center - self._view_start_s) / old_span
        new_start = max(0.0, center - ratio * new_span)
        new_end = min(self.duration_sec, new_start + new_span)
        new_start = max(0.0, new_end - new_span)
        self._view_start_s = new_start
        self._view_end_s = new_end
        self._invalidate_cache()
        self.update()

    def zoom_in(self) -> None:
        self.zoom_by(0.65)

    def zoom_out(self) -> None:
        self.zoom_by(1.5)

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
        s, e = self.get_current_selection()
        self.selectionChanged.emit(s, e)
        self.update()

    def clear_selection(self) -> None:
        self.selection_start_sec = None
        self.selection_end_sec = None
        self._is_selecting = False
        self.selectionChanged.emit(None, None)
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
        self._invalidate_cache()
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
        self._invalidate_cache()
        self.update()

    def clear_all_visual_markers(self) -> None:
        self._markers.clear()
        self._invalidate_cache()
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

    def _x_to_time_snapped(self, x_pos: float) -> float:
        """Convert pixel X to time, magnetically snapping near left/right edges to 0.0s / End."""
        w = float(self.width())
        if w <= 0 or self.duration_sec <= 0:
            return 0.0
        left_snap = self._edge_snap_px if self._view_start_s <= 1e-6 else 4.0
        right_snap = (
            self._edge_snap_px if abs(self._view_end_s - self.duration_sec) <= 1e-6 else 4.0
        )
        if x_pos <= left_snap:
            return max(0.0, self._view_start_s)
        if (w - x_pos) <= right_snap:
            return min(self.duration_sec, self._view_end_s)
        return self._x_to_time(x_pos)

    def _invalidate_cache(self) -> None:
        self._pixmap_dirty = True

    def _rebuild_waveform_pixmap(self) -> None:
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return

        pix = QPixmap(w, h)
        pix.fill(self._bg_color)
        painter = QPainter(pix)

        ruler_h = 20
        painter.fillRect(0, 0, w, ruler_h, self._ruler_bg)
        painter.setPen(QPen(QColor(44, 52, 70), 1))
        painter.drawLine(0, ruler_h, w, ruler_h)

        wave_top = ruler_h
        wave_h = max(1, h - ruler_h)
        mid_y = wave_top + wave_h / 2.0
        amp_scale = wave_h / 2.2

        painter.setPen(QPen(QColor(45, 53, 68), 1))
        painter.drawLine(0, int(mid_y), w, int(mid_y))

        if self._envelope is not None and self._envelope.num_bins > 0 and self.duration_sec > 0:
            span = self._view_end_s - self._view_start_s
            painter.setPen(QPen(self._ruler_color, 1))
            num_ticks = max(2, min(12, w // 95))
            for i in range(num_ticks + 1):
                t = self._view_start_s + (i / num_ticks) * span
                x = int((i / num_ticks) * w)
                painter.drawLine(x, 0, x, 6)
                if i < num_ticks:
                    painter.drawText(x + 4, 14, format_timecode(t))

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
                b1 = min(visible_bins, max(b0 + 1, int(((px + 1) / w) * visible_bins)))
                if b0 >= visible_bins:
                    break
                lo = float(mins[b0:b1].min())
                hi = float(maxs[b0:b1].max())
                painter.drawLine(
                    QPointF(px, mid_y - lo * amp_scale),
                    QPointF(px, mid_y - hi * amp_scale),
                )

            # Bake visual markers into cached pixmap so 1,000+ diarized turns render at 60 FPS
            for m in self._markers:
                x0 = self._time_to_x(m.start_s)
                x1 = self._time_to_x(m.end_s)
                if x1 < 0 or x0 > w:
                    continue
                rect = QRectF(x0, ruler_h, max(2.0, x1 - x0), h - ruler_h)
                painter.fillRect(rect, QBrush(m.color))
                if m.label and (x1 - x0) > 48:
                    painter.setPen(QColor(240, 245, 255, 200))
                    painter.drawText(int(x0) + 4, ruler_h + 14, m.label[:24])
        else:
            painter.setPen(self._ruler_color)
            painter.drawText(
                QRectF(0, ruler_h, w, wave_h),
                Qt.AlignmentFlag.AlignCenter,
                "Load an input video above to inspect the audio waveform",
            )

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
        ruler_h = 20

        # 1. Time-varying RT60(t) acoustic curve & detected shift boundaries
        if (
            self._acoustic_times_s is not None
            and self._acoustic_rt60_s is not None
            and self._acoustic_times_s.size >= 1
        ):
            valid_mask = np.isfinite(self._acoustic_rt60_s)
            if np.any(valid_mask):
                peak_rt60 = float(np.max(self._acoustic_rt60_s[valid_mask]))
                scale_max = max(1.2, min(3.5, peak_rt60 * 1.15))
                curve_top = float(ruler_h + 6)
                curve_bottom = float(h - 6)
                curve_h = max(10.0, curve_bottom - curve_top)

                # Vertical dashed markers at detected acoustic shifts
                painter.setPen(self._shift_line_pen)
                for t_shift in self._acoustic_shifts_s:
                    sx = self._time_to_x(t_shift)
                    if 0.0 <= sx <= self.width():
                        painter.drawLine(QPointF(sx, ruler_h), QPointF(sx, h))

                # Smooth amber RT60(t) polyline
                path = QPainterPath()
                started = False
                for t_val, r_val in zip(self._acoustic_times_s, self._acoustic_rt60_s, strict=True):
                    if not np.isfinite(r_val):
                        started = False
                        continue
                    px = self._time_to_x(float(t_val))
                    norm = max(0.0, min(1.0, float(r_val) / scale_max))
                    py = curve_bottom - norm * curve_h
                    if not started:
                        path.moveTo(px, py)
                        started = True
                    else:
                        path.lineTo(px, py)

                painter.save()
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(self._rt60_curve_pen)
                painter.drawPath(path)
                painter.restore()

                # Compact top-right legend pill
                legend = f"RT60(t) ≤{scale_max:.1f}s · {len(self._acoustic_shifts_s)} shift(s)"
                pill_w = min(self.width() - 12, max(130, len(legend) * 6 + 16))
                pill_rect = QRectF(self.width() - pill_w - 6, ruler_h + 4, pill_w, 18)
                painter.fillRect(pill_rect, QBrush(QColor(15, 23, 42, 185)))
                painter.setPen(QColor(251, 191, 36, 235))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, legend)

        # 2. Active drag selection
        sel_start, sel_end = self.get_current_selection()
        if sel_start is not None and sel_end is not None:
            sx0 = self._time_to_x(sel_start)
            sx1 = self._time_to_x(sel_end)
            painter.fillRect(
                QRectF(sx0, ruler_h, max(1.0, sx1 - sx0), h - ruler_h), self._selection_brush
            )

        # 3. Hover guide line + floating time pill
        if self._hover_time_s is not None:
            hx = self._time_to_x(self._hover_time_s)
            if 0 <= hx <= self.width():
                painter.setPen(self._hover_pen)
                painter.drawLine(QPointF(hx, ruler_h), QPointF(hx, h))

        # 4. Playback cursor
        if self.show_playback_cursor:
            cx = self._time_to_x(self.playback_cursor_pos_sec)
            if 0 <= cx <= self.width():
                painter.setPen(self._cursor_pen)
                painter.drawLine(QPointF(cx, 0), QPointF(cx, h))

        painter.end()

    def leaveEvent(self, event: QEvent) -> None:
        self._hover_time_s = None
        self.hoverPositionChanged.emit(-1.0)
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.duration_sec <= 0:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.8 if delta > 0 else 1.25
        self.zoom_by(factor, anchor_time_s=self._x_to_time(event.position().x()))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.duration_sec <= 0:
            return

        if event.button() == Qt.MouseButton.RightButton:
            self.clear_selection()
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
            y = event.position().y()
            t = self._x_to_time_snapped(x)
            # Only grab the red playback cursor handle when clicking in the top timecode ruler
            # (or holding Alt) so a cursor parked at 0.0s never hijacks left-edge marker drags!
            in_ruler = y <= 24.0
            alt_held = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            if in_ruler or (
                alt_held
                and self.show_playback_cursor
                and abs(x - self._time_to_x(self.playback_cursor_pos_sec))
                <= self._cursor_handle_px / 2.0
            ):
                self._is_dragging_cursor = True
                self._clicked_marker = False
                self._is_selecting = False
                self.set_playback_cursor(t)
                self.clickedPosition.emit(t)
                return

            hit_marker = False
            for m in self._markers:
                if self._time_to_x(m.start_s) <= x <= self._time_to_x(m.end_s):
                    self.markerClicked.emit(m.start_s, m.end_s)
                    hit_marker = True
                    break

            self._press_x = x
            if hit_marker:
                # Preserve the marker selection set by markerClicked; only start a custom drag
                # selection if the user moves >= 4 px in mouseMoveEvent.
                self._clicked_marker = True
                self._is_selecting = False
                self.update()
                return

            self._clicked_marker = False
            self.clickedPosition.emit(t)
            self._is_selecting = True
            self.selection_start_sec = t
            self.selection_end_sec = t
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.duration_sec <= 0:
            return
        x = event.position().x()
        t_snap = self._x_to_time_snapped(x)
        self._hover_time_s = t_snap
        self.hoverPositionChanged.emit(t_snap)

        if self._is_panning and self.width() > 0:
            span = self._view_end_s - self._view_start_s
            dt = -((x - self._pan_anchor_x) / self.width()) * span
            new_start = max(0.0, min(self._pan_anchor_view_start + dt, self.duration_sec - span))
            self._view_start_s = new_start
            self._view_end_s = new_start + span
            self._invalidate_cache()
        elif self._is_dragging_cursor:
            self.set_playback_cursor(t_snap)
            self.clickedPosition.emit(t_snap)
        elif self._clicked_marker and abs(x - self._press_x) >= 4.0:
            self._clicked_marker = False
            self._is_selecting = True
            self.selection_start_sec = self._x_to_time_snapped(self._press_x)
            self.selection_end_sec = t_snap
            s, e = self.get_current_selection()
            self.selectionChanged.emit(s, e)
        elif self._is_selecting:
            self.selection_end_sec = t_snap
            s, e = self.get_current_selection()
            self.selectionChanged.emit(s, e)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._is_panning:
            self._is_panning = False
            return
        if event.button() == Qt.MouseButton.LeftButton and self.duration_sec > 0:
            t = self._x_to_time_snapped(event.position().x())
            if self._clicked_marker:
                self._clicked_marker = False
                return
            if self._is_dragging_cursor:
                self._is_dragging_cursor = False
                self.clickedPosition.emit(t)
                self.update()
                return
            if self._is_selecting:
                self._is_selecting = False
                self.selection_end_sec = t
                start, end = self.get_current_selection()
                self.selectionChanged.emit(start, end)
                if start is not None and end is not None:
                    self.selectionFinalized.emit(start, end)
                self.update()
