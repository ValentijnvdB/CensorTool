"""Starts the GUI: python main.py ui (or gui)."""
from __future__ import annotations

import sys
from typing import Optional


def run(profile: Optional[str] = None) -> int:
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print("The GUI needs PySide6: pip install -r requirements-ui.txt", file=sys.stderr)
        return 1

    from gui import theme
    from gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName('CensorTool')
    app.setStyle('Fusion')
    app.setStyleSheet(theme.STYLE_SHEET)
    window = MainWindow(profile)
    window.show()
    return app.exec()
