"""The CensorTool app icon (window and tray): an outlined face with a censor bar over the eyes, on a red tile."""
from __future__ import annotations

from loguru import logger

import constants

SMALL_SIZES = (16, 22, 24, 32, 48, 64)  # drawn from constants.app_icon_small, with bolder strokes
LARGE_SIZES = (128, 256, 512)  # drawn from constants.app_icon


def app_icon():
    """
    The app icon as a QIcon, rendered at each size from the small or the large SVG, so Qt picks the right one. Needs a
    QGuiApplication. Empty (and a warning) when the SVGs are missing.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon, QPainter, QPixmap
    from PySide6.QtSvg import QSvgRenderer

    icon = QIcon()
    for path, sizes in ((constants.app_icon_small, SMALL_SIZES), (constants.app_icon, LARGE_SIZES)):
        renderer = QSvgRenderer(str(path))
        if not renderer.isValid():
            logger.warning(f"App icon not found or not a valid SVG: {path}")
            continue
        for size in sizes:
            pixmap = QPixmap(size, size)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            renderer.render(painter)
            painter.end()
            icon.addPixmap(pixmap)
    return icon
