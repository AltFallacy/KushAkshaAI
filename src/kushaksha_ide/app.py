# SPDX-License-Identifier: Apache-2.0

"""Application entry point for KushakshaAI."""

from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication

from kushaksha_ide.ui.main_window import MainWindow


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def create_app(argv: list[str] | None = None) -> QApplication:
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("KushakshaAI")
    app.setOrganizationName("KushakshaAI")
    return app


def main() -> int:
    configure_logging()
    app = create_app(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
