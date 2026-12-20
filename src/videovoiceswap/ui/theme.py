"""Modern Dark Studio QSS theme and UI formatting helpers."""

from __future__ import annotations


def format_timecode(seconds: float) -> str:
    """Format seconds into `MM:SS.d` (or `H:MM:SS.d` for videos >= 1 hour)."""
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    mins = int((sec % 3600) // 60)
    rem = sec % 60.0
    if hours > 0:
        return f"{hours}:{mins:02d}:{rem:04.1f}"
    return f"{mins:02d}:{rem:04.1f}"


def describe_rt60(rt60_s: float | None) -> str:
    """Convert raw RT60 decay seconds into a plain-English acoustic room description."""
    if rt60_s is None:
        return "Unknown"
    if rt60_s < 0.25:
        return "Dry / Close Studio"
    if rt60_s < 0.50:
        return "Normal Room"
    if rt60_s < 0.85:
        return "Live / Echoey Room"
    return "Large Hall / Heavy Reverb"


def describe_distance(drr_db: float | None) -> str:
    """Convert raw DRR (dB) into a plain-English mic-distance descriptor."""
    if drr_db is None:
        return ""
    if drr_db >= 7.0:
        return "Close Mic"
    if drr_db >= 1.5:
        return "Mid Distance"
    if drr_db >= -2.5:
        return "Room Distance"
    return "Far / Reverberant"


DARK_STUDIO_QSS = """
QMainWindow, QDialog {
    background-color: #14171F;
    color: #E6EAF2;
    font-family: "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 13px;
}

QWidget {
    color: #E6EAF2;
}

QMenuBar {
    background-color: #1A1E29;
    border-bottom: 1px solid #2A3040;
    padding: 2px 6px;
}
QMenuBar::item:selected {
    background-color: #2A3244;
    border-radius: 4px;
}
QMenu {
    background-color: #1E2330;
    border: 1px solid #323A4E;
    padding: 4px;
}
QMenu::item {
    padding: 6px 20px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #2B5EA7;
}

QGroupBox {
    background-color: #1B1F2A;
    border: 1px solid #2B3142;
    border-radius: 7px;
    margin-top: 8px;
    padding: 8px 8px 6px 8px;
    font-weight: 600;
    color: #C8D3E6;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #9FB4D6;
}

QLabel {
    background: transparent;
    color: #D7DFEE;
}
QLabel[role="hint"] {
    background-color: #1B2538;
    border: 1px solid #2A3D5E;
    border-radius: 6px;
    color: #A8C5F0;
    padding: 6px 10px;
    font-size: 12px;
}
QLabel[role="acoustic_card"] {
    background-color: #162629;
    border: 1px solid #235359;
    border-radius: 6px;
    color: #99F6E4;
    padding: 7px 10px;
    font-size: 12px;
    font-weight: 600;
}
QLabel[role="summary_pill"] {
    background-color: #182032;
    border: 1px solid #2C3A56;
    border-radius: 5px;
    color: #B6CCF5;
    padding: 4px 8px;
    font-size: 12px;
}
QLabel[role="timecode"] {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 12px;
    color: #8FB8F8;
    background-color: #13161E;
    border: 1px solid #262C3B;
    border-radius: 4px;
    padding: 3px 8px;
}
QLabel[role="badge"] {
    background-color: #1F293B;
    border: 1px solid #324461;
    border-radius: 10px;
    color: #9EC5FE;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: 600;
}
QLabel[role="step_done"] {
    background-color: #173628;
    border: 1px solid #2E7D54;
    border-radius: 11px;
    color: #7BE3A8;
    padding: 4px 12px;
    font-weight: 600;
    font-size: 12px;
}
QLabel[role="step_active"] {
    background-color: #1B3358;
    border: 1px solid #3B82F6;
    border-radius: 11px;
    color: #93C5FD;
    padding: 4px 12px;
    font-weight: 600;
    font-size: 12px;
}
QLabel[role="step_pending"] {
    background-color: #1B1F2A;
    border: 1px solid #2E3446;
    border-radius: 11px;
    color: #7A8499;
    padding: 4px 12px;
    font-size: 12px;
}

QLineEdit, QComboBox, QSpinBox {
    background-color: #12151D;
    border: 1px solid #30374A;
    border-radius: 5px;
    padding: 5px 8px;
    color: #EEF2FA;
    selection-background-color: #2563EB;
}
QLineEdit:focus, QComboBox:focus {
    border: 1px solid #4F8CFF;
}
QLineEdit:read-only {
    background-color: #161A24;
    color: #A7B3C9;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #1B202C;
    border: 1px solid #353E54;
    selection-background-color: #2563EB;
    color: #EEF2FA;
}

QPushButton {
    background-color: #262C3C;
    border: 1px solid #374057;
    border-radius: 5px;
    padding: 4px 10px;
    color: #E8EDF7;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #31394F;
    border-color: #4D5A7A;
}
QPushButton:pressed {
    background-color: #1E2433;
}
QPushButton:disabled {
    background-color: #1B1E28;
    border-color: #252A38;
    color: #5E667A;
}

QPushButton[variant="primary"] {
    background-color: #2563EB;
    border: 1px solid #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 12px;
}
QPushButton[variant="primary"]:hover {
    background-color: #1D4ED8;
}
QPushButton[variant="primary"]:disabled {
    background-color: #1E2942;
    border-color: #243352;
    color: #6B7EA3;
}

QPushButton[variant="express"] {
    background-color: #0D9488;
    border: 1px solid #14B8A6;
    color: #FFFFFF;
    font-weight: 700;
    padding: 6px 14px;
    font-size: 13px;
}
QPushButton[variant="express"]:hover {
    background-color: #0F766E;
}
QPushButton[variant="express"]:disabled {
    background-color: #193132;
    border-color: #214042;
    color: #5C8385;
}

QPushButton[variant="success"] {
    background-color: #16A34A;
    border: 1px solid #22C55E;
    color: #FFFFFF;
    font-weight: 700;
    padding: 6px 12px;
}
QPushButton[variant="success"]:hover {
    background-color: #15803D;
}
QPushButton[variant="success"]:disabled {
    background-color: #1A2E22;
    border-color: #223B2C;
    color: #5E7D6A;
}

QPushButton[variant="danger"] {
    background-color: #B91C1C;
    border: 1px solid #DC2626;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton[variant="danger"]:hover {
    background-color: #991B1B;
}
QPushButton[variant="danger"]:disabled {
    background-color: #241A1C;
    border-color: #342226;
    color: #6E5054;
}

QTabWidget::pane {
    border: 1px solid #2B3142;
    border-radius: 6px;
    background-color: #171B24;
    top: -1px;
}
QTabBar::tab {
    background-color: #1D2230;
    border: 1px solid #2B3142;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 14px;
    margin-right: 3px;
    color: #9BA7BE;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #243047;
    border-color: #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
}
QTabBar::tab:hover:!selected {
    background-color: #23293A;
    color: #D7E0F0;
}
QTabBar::tab:disabled {
    color: #555D70;
}

QListWidget, QTextEdit {
    background-color: #11141C;
    border: 1px solid #2B3142;
    border-radius: 6px;
    padding: 4px;
    color: #DCE3F2;
}
QListWidget::item {
    padding: 5px 6px;
    border-radius: 4px;
}
QListWidget::item:selected {
    background-color: #254B87;
    color: #FFFFFF;
}
QListWidget::item:hover:!selected {
    background-color: #1D2434;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #283044;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #E8F0FE;
    border: 2px solid #3B82F6;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}

QProgressBar {
    background-color: #12151D;
    border: 1px solid #2C3346;
    border-radius: 6px;
    text-align: center;
    height: 20px;
    color: #EEF2FA;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563EB, stop:1 #14B8A6);
    border-radius: 5px;
}

QCheckBox {
    spacing: 7px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #44506B;
    background-color: #12151D;
}
QCheckBox::indicator:checked {
    background-color: #2563EB;
    border-color: #3B82F6;
}

QToolTip {
    background-color: #202736;
    color: #F1F5FC;
    border: 1px solid #3B82F6;
    border-radius: 5px;
    padding: 6px 8px;
    font-size: 12px;
}

QScrollArea {
    border: none;
    background: transparent;
}
QScrollArea > QWidget > QWidget {
    background: transparent;
}
QSplitter::handle {
    background-color: #252B3B;
    border-radius: 2px;
    margin: 4px 1px;
}
QSplitter::handle:hover {
    background-color: #3B82F6;
}

QStatusBar {
    background-color: #11141C;
    border-top: 1px solid #272D3D;
    color: #AEB9CE;
}
"""
