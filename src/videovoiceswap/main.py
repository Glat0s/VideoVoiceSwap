"""Application entry point for VideoVoiceSwap Studio."""

from __future__ import annotations

import sys

from videovoiceswap.logging_config import configure_clean_logging


def main() -> int:
    configure_clean_logging()

    from PySide6.QtWidgets import QApplication

    from videovoiceswap.config import AppConfig
    from videovoiceswap.ui.main_window import MainWindow
    from videovoiceswap.ui.theme import DARK_STUDIO_QSS

    config = AppConfig()
    config.ensure_dirs()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STUDIO_QSS)
    window = MainWindow(config=config)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
