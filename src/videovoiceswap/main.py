"""Application entry point for VideoVoiceSwap."""

from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication

from videovoiceswap.config import AppConfig
from videovoiceswap.ui.main_window import MainWindow


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = AppConfig()
    config.ensure_dirs()

    app = QApplication(sys.argv)
    window = MainWindow(config=config)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
