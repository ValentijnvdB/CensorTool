"""
Background images on the feature tiles: painting them (behind the title, style and switch, with a dark fade for
readability) and the editor to place one: move (drag), zoom (wheel or slider), rotate, opacity and darken. Where the
image goes is worked out in gui.model.backgrounds.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QImageReader, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QSlider, QVBoxLayout, QWidget)

from gui import theme
from gui.model import backgrounds

MAX_SIDE = 1600  # images are kept in memory at most this large
TILE_RADIUS = 12  # as QPushButton#tile in the theme
_images: dict[tuple, Optional[QImage]] = {}


def load_image(path: Optional[Path]) -> Optional[QImage]:
    """The image (made smaller if it is large), cached until the file changes; None if it can't be read."""
    if path is None:
        return None
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in _images:
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)  # photos: the camera's orientation
        size = reader.size()
        if size.isValid() and max(size.width(), size.height()) > MAX_SIDE:
            reader.setScaledSize(size.scaled(MAX_SIDE, MAX_SIDE, Qt.KeepAspectRatio))
        image = reader.read()
        _images[key] = None if image.isNull() else image
        if image.isNull():
            from loguru import logger
            logger.warning(f"Can't read the background image {path}: {reader.errorString()}")
    return _images[key]


def _draw_image(painter: QPainter, rect: QRectF, image: QImage, background: dict[str, Any]) -> None:
    scale, cx, cy, rotation = backgrounds.placement(rect.width(), rect.height(), image.width(), image.height(),
                                                    background)
    painter.save()
    painter.translate(rect.left() + cx, rect.top() + cy)
    painter.rotate(rotation)
    painter.scale(scale, scale)
    painter.drawImage(QPointF(-image.width() / 2, -image.height() / 2), image)
    painter.restore()


def paint(painter: QPainter, rect: QRectF, image: QImage, background: dict[str, Any], dimmed: bool = False,
          radius: float = TILE_RADIUS) -> None:
    """Paint a background in a tile's rect (rounded), with its fade; dimmed for a switched-off feature."""
    painter.save()
    painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
    clip = QPainterPath()
    clip.addRoundedRect(rect, radius, radius)
    painter.setClipPath(clip)
    painter.setOpacity(background['opacity'] * (0.4 if dimmed else 1.0))
    _draw_image(painter, rect, image, background)
    painter.setOpacity(1.0)
    darken = background['darken']
    if darken > 0:  # darkest behind the title (top) and the style and switch (bottom)
        fade = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        for at, part in ((0.0, 1.0), (0.45, 0.55), (0.6, 0.55), (1.0, 0.9)):
            fade.setColorAt(at, QColor(0, 0, 0, int(255 * darken * part)))
        painter.fillRect(rect, fade)
    painter.restore()


def paint_outside(painter: QPainter, tile_rect: QRectF, image: QImage, background: dict[str, Any]) -> None:
    """The whole image, faded, where it is around a tile (the editor), with a dashed line around it."""
    scale, cx, cy, rotation = backgrounds.placement(tile_rect.width(), tile_rect.height(), image.width(),
                                                    image.height(), background)
    painter.save()
    painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
    painter.setOpacity(0.35)
    _draw_image(painter, tile_rect, image, background)
    painter.setOpacity(1.0)
    painter.translate(tile_rect.left() + cx, tile_rect.top() + cy)
    painter.rotate(rotation)
    painter.setPen(QPen(QColor(255, 255, 255, 140), 1, Qt.DashLine))
    painter.drawRect(QRectF(-image.width() * scale / 2, -image.height() * scale / 2,
                            image.width() * scale, image.height() * scale))
    painter.restore()


# ---------------------------------------------------------------- the editor

class _Canvas(QWidget):
    """The preview tile in the middle with the rest of the image around it; drag to move, wheel to zoom."""
    moved = Signal(float, float)  # by, in pixels of the preview tile
    zoomed = Signal(float)  # by this factor

    def __init__(self, tile: QWidget, tile_size: QSize):
        super().__init__()
        self.tile = tile
        self.tile_size = tile_size
        self.image: Optional[QImage] = None
        self.background: Optional[dict[str, Any]] = None
        self.setMinimumSize(tile_size.width() * 2, tile_size.height() * 3)
        tile.setParent(self)
        tile.setFixedSize(tile_size)
        tile.setAttribute(Qt.WA_TransparentForMouseEvents)  # (with its switch) shows the result; drags go here
        self.setCursor(Qt.OpenHandCursor)
        self._last: Optional[QPointF] = None

    def tile_rect(self) -> QRectF:
        return QRectF((self.width() - self.tile_size.width()) / 2, (self.height() - self.tile_size.height()) / 2,
                      self.tile_size.width(), self.tile_size.height())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.tile.move(self.tile_rect().topLeft().toPoint())

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.BG))
        if self.image is not None and self.background is not None:
            paint_outside(painter, self.tile_rect(), self.image, self.background)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._last = event.position()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._last is not None:
            delta = event.position() - self._last
            self._last = event.position()
            self.moved.emit(delta.x(), delta.y())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._last = None
        self.setCursor(Qt.OpenHandCursor)

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120
        if steps:
            self.zoomed.emit(1.1 ** steps)


def _slider(low: int, high: int, value: int) -> QSlider:
    slider = QSlider(Qt.Horizontal)
    slider.setRange(low, high)
    slider.setValue(value)
    return slider


class BackgroundDialog(QDialog):
    """
    Place an image on a tile. make_tile(): a tile like it (title, style, switch) for the preview. image_file: the
    image; background: where it was (None: a new one). enabled: whether the tile is switched on (None: it has no
    switch).
    """
    PREVIEW_SCALE = 1.5

    def __init__(self, make_tile: Callable[[], QWidget], tile_size: QSize, image_file: Path,
                 background: Optional[dict[str, Any]], enabled: Optional[bool] = True,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle('Tile background')
        self.image_file = Path(image_file)
        self.image = load_image(self.image_file)
        self.background = backgrounds.clean(background) if background else backgrounds.new(self.image_file.name)
        self.tile = make_tile()
        size = QSize(round(tile_size.width() * self.PREVIEW_SCALE), round(tile_size.height() * self.PREVIEW_SCALE))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        hint = QLabel('Drag the picture to move it, scroll to zoom. The faded part is outside the tile.')
        hint.setObjectName('muted')
        layout.addWidget(hint)
        self.canvas = _Canvas(self.tile, size)
        self.canvas.moved.connect(self._move)
        self.canvas.zoomed.connect(lambda factor: self.zoom.setValue(round(self.zoom.value() * factor)))
        layout.addWidget(self.canvas, 1)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        b = self.background
        self.zoom = _slider(100, int(backgrounds.MAX_ZOOM * 100), round(b['zoom'] * 100))
        self.rotation = _slider(-180, 180, round(b['rotation']))
        self.opacity = _slider(0, 100, round(b['opacity'] * 100))
        self.darken = _slider(0, int(backgrounds.MAX_DARKEN * 100), round(b['darken'] * 100))
        self.values: dict[str, QLabel] = {}
        rows = (('Zoom', self.zoom, lambda v: f"{v}%"), ('Rotation', self.rotation, lambda v: f"{v}°"),
                ('Opacity', self.opacity, lambda v: f"{v}%"), ('Darken', self.darken, lambda v: f"{v}%"))
        for row, (name, slider, text) in enumerate(rows):
            grid.addWidget(QLabel(name), row, 0)
            grid.addWidget(slider, row, 1)
            value = QLabel(text(slider.value()))
            value.setMinimumWidth(44)
            grid.addWidget(value, row, 2)
            slider.valueChanged.connect(lambda v, label=value, text=text: label.setText(text(v)))
            slider.valueChanged.connect(self._sliders_changed)
        turns = QHBoxLayout()
        for text, by in (('⟲ 90°', -90), ('⟳ 90°', 90)):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, by=by: self._turn(by))
            turns.addWidget(button)
        grid.addLayout(turns, 1, 3)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)

        self.off_check = QCheckBox('Show as switched off')
        self.off_check.setChecked(enabled is False)
        self.off_check.toggled.connect(self._show_off)
        self.off_check.setVisible(enabled is not None)
        layout.addWidget(self.off_check)

        buttons = QHBoxLayout()
        change = QPushButton('Change picture…')
        change.clicked.connect(self._change_image)
        buttons.addWidget(change)
        reset = QPushButton('Reset')
        reset.setToolTip(f"Back to the start: in the middle, not zoomed or turned, "
                         f"{backgrounds.DEFAULTS['opacity']:.0%} opacity, {backgrounds.DEFAULTS['darken']:.0%} darken.")
        reset.clicked.connect(self._reset)
        buttons.addWidget(reset)
        buttons.addStretch(1)
        cancel = QPushButton('Cancel')
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        save = QPushButton('Save')
        save.setObjectName('primary')
        save.setDefault(True)
        save.clicked.connect(self.accept)
        buttons.addWidget(save)
        layout.addLayout(buttons)

        self.resize(max(640, size.width() * 2 + 40), 620)
        if enabled is not None:
            self._show_off(not enabled)
        self._update()

    # what the user changes
    def _move(self, dx: float, dy: float) -> None:
        """Drag the picture by (dx, dy) pixels of the preview tile."""
        if self.image is None:
            return
        size = self.canvas.tile_size
        self.background = backgrounds.moved(size.width(), size.height(), self.image.width(), self.image.height(),
                                            self.background, dx, dy)
        self._update()

    def _turn(self, by: int) -> None:
        value = (self.rotation.value() + by + 180) % 360 - 180
        self.rotation.setValue(value)

    def _sliders_changed(self) -> None:
        self.background.update(zoom=self.zoom.value() / 100, rotation=float(self.rotation.value()),
                               opacity=self.opacity.value() / 100, darken=self.darken.value() / 100)
        self._update()

    def _reset(self) -> None:
        for slider in (self.zoom, self.rotation, self.opacity, self.darken):
            slider.blockSignals(True)
        self.zoom.setValue(100)
        self.rotation.setValue(0)
        self.opacity.setValue(round(backgrounds.DEFAULTS['opacity'] * 100))
        self.darken.setValue(round(backgrounds.DEFAULTS['darken'] * 100))
        for slider in (self.zoom, self.rotation, self.opacity, self.darken):
            slider.blockSignals(False)
        self.background.update(focus_x=0.0, focus_y=0.0)
        self._sliders_changed()

    def _show_off(self, off: bool) -> None:
        if hasattr(self.tile, 'set_on'):
            self.tile.set_on(not off)
        self._update()

    def _change_image(self) -> None:
        path = choose_image(self, self.image_file.parent)
        if path is None:
            return
        image = load_image(path)
        if image is None:
            QMessageBox.warning(self, 'Tile background', f"Can't read {path.name} as a picture.")
            return
        self.image_file, self.image = path, image
        self._update()

    def _update(self) -> None:
        if self.image is None:
            return
        size = self.canvas.tile_size
        self.background = backgrounds.clamp(size.width(), size.height(), self.image.width(), self.image.height(),
                                            self.background)
        self.canvas.image, self.canvas.background = self.image, self.background
        if hasattr(self.tile, 'set_background'):
            self.tile.set_background(self.image, self.background)
        self.canvas.update()

    def result_background(self) -> dict[str, Any]:
        """Where the image goes (its 'file' is the original name: store() gives the stored one)."""
        return {**self.background, 'file': self.image_file.name}


def choose_image(parent: QWidget, start: Optional[Path] = None) -> Optional[Path]:
    """Ask for a picture; None if cancelled or not usable (the user is told why)."""
    patterns = ' '.join(f"*{suffix}" for suffix in backgrounds.IMAGE_SUFFIXES)
    name, _ = QFileDialog.getOpenFileName(parent, 'Choose a picture', str(start or Path.home()),
                                          f"Pictures ({patterns})")
    if not name:
        return None
    problem = backgrounds.check_image(Path(name))
    if problem:
        QMessageBox.warning(parent, 'Tile background', problem)
        return None
    return Path(name)
