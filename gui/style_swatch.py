"""
Small pictures of the censor styles, shown on the feature tiles next to the style's name: blocks for pixelate, a soft
gradient for blur, the bar's own color, and so on. A custom style shows the icon in its folder (icon.svg or icon.png,
see custom_icon), or else its first letter.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QImageReader, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap

SIZE = (30, 18)  # logical pixels
ICON_NAMES = ('icon.svg', 'icon.png')  # in a custom style's folder, the first one found
_icons: dict[tuple, Optional[QImage]] = {}  # (path, modified, width, height) -> the icon, None if it can't be read
# a muted 'image' the blur and pixelate pictures are made of
_IMAGE_COLORS = ('#c9a48a', '#a88874', '#8d7b9c', '#d8b9a4', '#6f7f99', '#b39380')


def _rgb(color: Any) -> QColor:
    try:
        r, g, b = (list(color) + [0, 0, 0])[:3]
        return QColor(int(r), int(g), int(b))
    except (TypeError, ValueError):
        return QColor(0, 0, 0)


def custom_icon(styles_dir: Path, name: str) -> Optional[Path]:
    """A custom style's icon file (icon.svg or icon.png in its folder), or None."""
    folder = Path(styles_dir) / name
    for file_name in ICON_NAMES:
        path = folder / file_name
        if path.is_file():
            return path
    return None


def _load_icon(path: Path, width: int, height: int) -> Optional[QImage]:
    """The icon scaled to cover width x height (cropped in the middle); None if it can't be read."""
    try:
        key = (str(path), path.stat().st_mtime_ns, width, height)
    except OSError:
        return None
    if key not in _icons:
        reader = QImageReader(str(path))
        size = reader.size()
        if size.isValid() and size.width() > 0 and size.height() > 0:
            factor = max(width / size.width(), height / size.height())
            reader.setScaledSize(QSize(max(1, round(size.width() * factor)), max(1, round(size.height() * factor))))
        image = reader.read()
        if image.isNull():
            from loguru import logger
            logger.warning(f"Can't read the style icon {path}: {reader.errorString()}")
            _icons[key] = None
        else:
            image = image.scaled(width, height, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            x, y = (image.width() - width) // 2, (image.height() - height) // 2
            _icons[key] = image.copy(x, y, width, height)
    return _icons[key]


def swatch(style: str, settings: Optional[dict[str, Any]] = None, *, dimmed: bool = False,
           scale: float = 2.0, icon: Optional[Path] = None) -> QPixmap:
    """
    A style's picture. settings: the style's settings (the bar's color). dimmed: for a switched-off feature. icon: a
    custom style's icon file (custom_icon).
    """
    from gui.model.censor import custom_style_name
    width, height = SIZE
    pixmap = QPixmap(int(width * scale), int(height * scale))
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    if dimmed:
        painter.setOpacity(0.45)
    outline = QPainterPath()
    outline.addRoundedRect(QRectF(0.5, 0.5, width - 1, height - 1), 4, 4)
    painter.setClipPath(outline)

    image = _load_icon(icon, round(width * scale), round(height * scale)) if icon is not None else None
    if image is not None:
        painter.drawImage(QRectF(0, 0, width, height), image)
    elif style == 'blur':
        gradient = QLinearGradient(0, 0, width, height)
        for at, color in ((0, '#c9a48a'), (0.45, '#8d7b9c'), (0.75, '#d8b9a4'), (1, '#6f7f99')):
            gradient.setColorAt(at, QColor(color))
        painter.fillRect(0, 0, width, height, gradient)
    elif style == 'pixel':
        pick = random.Random(3)  # the same blocks every time
        for x in range(0, width, 6):
            for y in range(0, height, 6):
                painter.fillRect(x, y, 6, 6, QColor(pick.choice(_IMAGE_COLORS)))
    elif style == 'bar':
        painter.fillRect(0, 0, width, height, _rgb((settings or {}).get('color', [0, 0, 0])))
    else:
        painter.fillRect(0, 0, width, height, QColor('#3a4152'))
        if style == 'debug':
            painter.setPen(QPen(QColor('#7ddc8a'), 1.4))
            painter.drawRect(QRectF(6, 4, width - 12, height - 8))
        else:  # a custom style without an icon: a mark (its first letter)
            name = custom_style_name(style)
            mark = '✦' if name is None else (name[:1].upper() or '?')
            painter.setPen(QColor('#c9d2e6'))
            font = painter.font()
            font.setPointSizeF(8.5)
            font.setBold(name is not None)
            painter.setFont(font)
            painter.drawText(QRectF(0, 0, width, height), Qt.AlignCenter, mark)

    painter.setClipping(False)
    painter.setPen(QPen(QColor(255, 255, 255, 60), 1))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(0.5, 0.5, width - 1, height - 1), 4, 4)
    painter.end()
    return pixmap
