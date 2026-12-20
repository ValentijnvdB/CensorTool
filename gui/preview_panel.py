"""
The preview in the censor config window: the user's own pictures, censored with the settings as they are edited.

The pictures are censored by a preview process (gui/preview_client.py, app/preview.py) shortly after every change,
unless Pause is on. They are shown all at once (a grid) or one at a time. Bbox mode shows the original pictures
with the detected areas (label and score) instead: the enabled features only, or with All labels every label the
models find. Clicking an area selects its feature. A picture is never shown uncensored outside Bbox mode.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImageIOHandler, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QScrollArea,
                               QStackedWidget, QVBoxLayout, QWidget)

from constants import IMAGE_EXT
from gui import theme
from gui.model.preview import Picture, PreviewPictures, is_picture_file
from gui.preview_client import PreviewClient, Rendered
from gui.widgets import ToggleSwitch

RENDER_DELAY_MS = 150  # a render starts this long after the last change
GRID_GAP = 8
GRID_MIN_WIDTH = 140    # narrower cells than this: the grid scrolls instead
CAPTION_HEIGHT = 24     # below each picture in the grid
BOX_COLORS = ('#ff5a5f', '#ffb020', '#3ccf8e', '#5b8cff', '#c77dff', '#25c2d9', '#ff7ab6', '#a3d930')


def _color(label: str) -> QColor:
    return QColor(BOX_COLORS[sum(map(ord, label)) % len(BOX_COLORS)])


class PictureView(QWidget):
    """One picture: censored, or in bbox mode the original with its areas. Clicking an area emits its label."""
    areaClicked = Signal(str)
    opened = Signal()           # double-clicked
    removeRequested = Signal()

    def __init__(self, picture: Picture, panel: 'PreviewPanel', caption: bool):
        super().__init__()
        self.picture = picture
        self.panel = panel
        self.caption = caption
        self.rendered: Optional[Rendered] = None
        self.error = ''
        self._censored: Optional[QPixmap] = None
        self._original: Optional[QPixmap] = None
        self._image_rect = QRectF()
        self.setMinimumSize(80, 60)
        self.setMouseTracking(True)
        self.setToolTip(picture.name)

    def set_rendered(self, rendered: Rendered) -> None:
        self.rendered, self.error = rendered, ''
        self._censored = QPixmap.fromImage(rendered.image) if rendered.image is not None else None
        self.update()

    def set_error(self, text: str) -> None:
        self.error = text
        self.update()

    def aspect(self) -> float:
        """The picture's width / height."""
        if self.rendered is not None and self.rendered.height:
            return self.rendered.width / self.rendered.height
        reader = QImageReader(str(self.picture.path))
        size = reader.size()
        if not size.isValid() or not size.height():
            return 4 / 3
        if reader.transformation() & QImageIOHandler.TransformationRotate90:  # EXIF: shown turned a quarter
            size.transpose()
        return size.width() / size.height()

    def original(self) -> QPixmap:
        if self._original is None:
            # turned as its EXIF orientation says, as the preview process (OpenCV) reads it: else the boxes are off
            reader = QImageReader(str(self.picture.path))
            reader.setAutoTransform(True)
            self._original = QPixmap.fromImage(reader.read())
        return self._original

    # ---------------------------------------------------------------- what is shown

    def _areas(self) -> list[dict]:
        """The detections shown (bbox mode) or censored (otherwise), largest first so small ones are on top."""
        if self.rendered is None:
            return []
        shown = self.panel.shown_labels()
        areas = [d for d in self.rendered.detections
                 if shown is None or d.get('label') in shown]
        return sorted(areas, key=lambda d: -(d['box'][2] * d['box'][3]))

    def _area(self) -> QRectF:
        """Where pictures go in the view (the rest is the caption)."""
        return QRectF(self.rect()).adjusted(4, 4, -4, -CAPTION_HEIGHT if self.caption else -4)

    def _fit(self, size: QSize) -> QRectF:
        """The rectangle a picture of this size is drawn in: as large as fits, in the middle."""
        area = self._area()
        if size.isEmpty() or area.isEmpty():
            return QRectF()
        scaled = size.scaled(area.size().toSize(), Qt.KeepAspectRatio)
        return QRectF(area.x() + (area.width() - scaled.width()) / 2,
                      area.y() + (area.height() - scaled.height()) / 2, scaled.width(), scaled.height())

    def _to_view(self, box) -> QRectF:
        """A box in the picture's pixels, in the view."""
        if self.rendered is None or not self.rendered.width:
            return QRectF()
        image_rect = self._fit(QSize(self.rendered.width, self.rendered.height))
        scale = image_rect.width() / self.rendered.width
        x, y, w, h = box
        return QRectF(image_rect.x() + x * scale, image_rect.y() + y * scale, w * scale, h * scale)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(theme.SURFACE))
        area = self._area()
        bbox = self.panel.bbox_mode()
        pixmap = self.original() if bbox else self._censored
        if pixmap is not None and not pixmap.isNull():
            self._image_rect = self._fit(pixmap.size())
            painter.drawPixmap(self._image_rect.toRect(), pixmap)
        else:
            self._image_rect = QRectF()
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(area, Qt.AlignCenter | Qt.TextWordWrap, self._placeholder())
        if bbox and not self._image_rect.isEmpty():
            self._paint_boxes(painter)
        if self.error:
            painter.setPen(QColor(theme.DANGER))
            painter.drawText(area.adjusted(6, 6, -6, -6), Qt.AlignBottom | Qt.TextWordWrap, self.error)
        if self.caption:
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(QRectF(8, self.height() - 22, self.width() - 16, 18), Qt.AlignLeft | Qt.AlignVCenter,
                             painter.fontMetrics().elidedText(self.picture.name, Qt.ElideMiddle, self.width() - 16))
        painter.end()

    def _placeholder(self) -> str:
        if self.error:
            return ''
        if self.rendered is not None and self.rendered.image is None:
            return 'Not censored: the censor config can\'t be used (see above).'
        if self.panel.paused():
            return 'Paused'
        return 'Censoring…'

    def _paint_boxes(self, painter: QPainter) -> None:
        font = QFont(painter.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() * 0.85))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        for d in reversed(self._areas()):  # the small ones last, on top
            color = _color(d['label'])
            rect = self._to_view(d['box'])
            painter.setPen(QPen(color, 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rect)
            text = f"{d['label']} {d['score']:.2f}"
            width = metrics.horizontalAdvance(text) + 8
            tag = QRectF(rect.x() - 1, max(self._image_rect.y(), rect.y() - metrics.height() - 2), width,
                         metrics.height() + 2)
            painter.fillRect(tag, color)
            painter.setPen(QColor('#101010'))
            painter.drawText(tag, Qt.AlignCenter, text)

    # ---------------------------------------------------------------- clicks

    def area_at(self, point: QPointF) -> Optional[str]:
        """The label of the smallest clickable area under a point."""
        clickable = self.panel.clickable_labels()
        hits = [d for d in self._areas() if d['label'] in clickable and self._to_view(d['box']).contains(point)]
        return hits[-1]['label'] if hits else None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            label = self.area_at(event.position())
            if label is not None:
                self.areaClicked.emit(label)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self.setCursor(Qt.PointingHandCursor if self.area_at(event.position()) else Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton and self.area_at(event.position()) is None:
            self.opened.emit()

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        menu = QMenu(self)
        menu.addAction('Remove from the preview', self.removeRequested.emit)
        menu.exec(event.globalPos())


def grid_layout(count: int, aspect: float, width: float, height: float) -> tuple[int, float, float]:
    """
    Columns, cell width and cell height of a grid of count equal cells for pictures of this aspect (width/height)
    in width x height: the column count that shows the pictures largest. The cells fill the width and are as tall
    as the pictures need, or share the height when that is less. When the cells would be narrower than
    GRID_MIN_WIDTH, they are that wide, as many as fit on a row, and the grid is taller than height (it scrolls).
    """
    best = None
    for columns in range(1, count + 1):
        rows = -(-count // columns)
        cell_width = (width - (columns - 1) * GRID_GAP) / columns
        if cell_width < GRID_MIN_WIDTH and columns > 1:
            break
        cell_height = min(cell_width / aspect + CAPTION_HEIGHT, (height - (rows - 1) * GRID_GAP) / rows)
        shown = min(cell_width, (cell_height - CAPTION_HEIGHT) * aspect)  # the pictures' width
        if best is None or shown > best[0] + 0.5:
            best = (shown, columns, cell_width, cell_height)
    _shown, columns, cell_width, cell_height = best
    if (cell_height - CAPTION_HEIGHT) * aspect < GRID_MIN_WIDTH:  # too small even so: scroll
        columns = max(1, min(count, int((width + GRID_GAP) // (GRID_MIN_WIDTH + GRID_GAP))))
        cell_width = (width - (columns - 1) * GRID_GAP) / columns
        cell_height = cell_width / aspect + CAPTION_HEIGHT
    return columns, cell_width, max(cell_height, CAPTION_HEIGHT + 20)


class PictureGrid(QWidget):
    """The pictures in equal cells, as large as the space allows (see grid_layout)."""

    def __init__(self, scroll: QScrollArea):
        super().__init__()
        self.scroll = scroll
        self.views: list[PictureView] = []

    def set_views(self, views: list['PictureView']) -> None:
        self.views = views
        for view in views:
            view.setParent(self)
            view.show()
        self.arrange()

    def arrange(self) -> None:
        if not self.views:
            self.setMinimumHeight(0)
            return
        aspects = sorted(view.aspect() for view in self.views)
        aspect = aspects[len(aspects) // 2]
        width, height = self.width(), self.scroll.viewport().height()
        columns, cell_width, cell_height = grid_layout(len(self.views), aspect, width, height)
        rows = -(-len(self.views) // columns)
        needed = round(rows * cell_height + (rows - 1) * GRID_GAP)
        self.setMinimumHeight(needed if needed > height else 0)
        for i, view in enumerate(self.views):
            row, column = divmod(i, columns)
            x = round(column * (cell_width + GRID_GAP))
            y = round(row * (cell_height + GRID_GAP))
            view.setGeometry(x, y, round((column + 1) * (cell_width + GRID_GAP) - GRID_GAP) - x,
                             round(cell_height))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.arrange()


class PreviewPanel(QFrame):
    """
    The preview. The window calls set_profile() for its profile, activate() when it is shown (starts censoring)
    and deactivate() when it is hidden (stops the preview process), and config_changed() after every edit.
    """
    featureClicked = Signal(str)
    popRequested = Signal()    # dock it, or put it in its own window
    closeRequested = Signal()

    def __init__(self, enabled_labels: Callable[[], set], feature_labels: Callable[[], set],
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName('preview')
        self.setAcceptDrops(True)
        self.enabled_labels = enabled_labels
        self.feature_labels = feature_labels
        self.pictures: Optional[PreviewPictures] = None
        self.client: Optional[PreviewClient] = None
        self.active = False
        self.single_key: Optional[str] = None
        self.views: dict[str, PictureView] = {}
        self.rendered: dict[str, Rendered] = {}
        self.errors: dict[str, str] = {}
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(RENDER_DELAY_MS)
        self._render_timer.timeout.connect(self._render)
        self._build()

    # ---------------------------------------------------------------- building

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 12, 12)
        layout.setSpacing(8)

        top = QHBoxLayout()
        title = QLabel('Preview')
        title.setObjectName('h2')
        top.addWidget(title)
        self.busy_label = QLabel('')
        self.busy_label.setObjectName('muted')
        top.addWidget(self.busy_label)
        top.addStretch(1)
        self.pop_button = QPushButton('⧉')
        self.pop_button.setObjectName('flat')
        self.pop_button.setFixedWidth(34)
        self.pop_button.clicked.connect(self.popRequested)
        top.addWidget(self.pop_button)
        close = QPushButton('✕')
        close.setObjectName('flat')
        close.setFixedWidth(34)
        close.setToolTip('Close the preview')
        close.clicked.connect(self.closeRequested)
        top.addWidget(close)
        layout.addLayout(top)

        buttons = QHBoxLayout()
        add = QPushButton('Add pictures…')
        add.setToolTip('Add your own pictures to the preview (or drop them here). They are copied into the '
                       'profile\'s GUI folder.')
        add.clicked.connect(self._add_clicked)
        buttons.addWidget(add)
        buttons.addStretch(1)
        self.all_button = QPushButton('All')
        self.all_button.setCheckable(True)
        self.all_button.setChecked(True)
        self.all_button.clicked.connect(lambda: self.show_all())
        buttons.addWidget(self.all_button)
        self.prev_button = QPushButton('‹')
        self.prev_button.setFixedWidth(34)
        self.prev_button.setToolTip('Previous picture (←)')
        self.prev_button.clicked.connect(lambda: self.step(-1))
        buttons.addWidget(self.prev_button)
        self.next_button = QPushButton('›')
        self.next_button.setFixedWidth(34)
        self.next_button.setToolTip('Next picture (→)')
        self.next_button.clicked.connect(lambda: self.step(1))
        buttons.addWidget(self.next_button)
        layout.addLayout(buttons)

        switches = QHBoxLayout()
        switches.setSpacing(6)
        self.bbox_switch = self._switch(switches, 'Bbox', 'Show the original pictures with the detected areas '
                                        '(label and score) instead of the censoring.')
        self.all_labels_switch = self._switch(switches, 'All labels', 'Bbox mode: show every label the models '
                                              'find, not only the enabled features.')
        self.pause_switch = self._switch(switches, 'Pause', 'Stop updating the preview, e.g. for a slow style. '
                                         'Switching it off shows the latest settings.')
        switches.addStretch(1)
        self.bbox_switch.toggled.connect(self._bbox_toggled)
        self.all_labels_switch.toggled.connect(lambda _on: self._repaint())
        self.all_labels_switch.setEnabled(False)
        self.pause_switch.toggled.connect(self._pause_toggled)
        layout.addLayout(switches)

        self.message = QLabel('')
        self.message.setObjectName('error')
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.message.hide()
        layout.addWidget(self.message)

        self.stack = QStackedWidget()
        self.empty = QLabel('Add pictures to see how they are censored with these settings: Add pictures…, or '
                            'drop them here.')
        self.empty.setObjectName('muted')
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.stack.addWidget(self.empty)
        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setFrameShape(QFrame.NoFrame)
        self.grid_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.grid = PictureGrid(self.grid_scroll)
        self.grid_scroll.setWidget(self.grid)
        self.stack.addWidget(self.grid_scroll)
        self.single_holder = QVBoxLayout()
        single_page = QWidget()
        single_page.setLayout(self.single_holder)
        self.single_holder.setContentsMargins(0, 0, 0, 0)
        self.single_name = QLabel('')
        self.single_name.setObjectName('muted')
        self.single_holder.addWidget(self.single_name)
        self.single_view: Optional[PictureView] = None
        self.stack.addWidget(single_page)
        layout.addWidget(self.stack, 1)
        self._update_buttons()

    @staticmethod
    def _switch(row: QHBoxLayout, text: str, tip: str) -> ToggleSwitch:
        switch = ToggleSwitch()
        switch.setToolTip(tip)
        label = QLabel(text)
        label.setToolTip(tip)
        row.addWidget(switch)
        row.addWidget(label)
        row.addSpacing(8)
        return switch

    # ---------------------------------------------------------------- state for the views

    def bbox_mode(self) -> bool:
        return self.bbox_switch.isChecked()

    def paused(self) -> bool:
        return self.pause_switch.isChecked()

    def shown_labels(self) -> Optional[set]:
        """The labels whose areas are shown (bbox mode) or censored; None: every label."""
        if self.bbox_mode() and self.all_labels_switch.isChecked():
            return None
        return set(self.enabled_labels())

    def clickable_labels(self) -> set:
        return set(self.feature_labels())

    # ---------------------------------------------------------------- the profile and the process

    def set_profile(self, profile: str, censor_config: Path, restart: bool = False) -> None:
        """Use this profile; restart: also when it is the same one (its models may have changed)."""
        if self.client is not None and self.client.profile == profile and not restart:
            return
        self.deactivate()
        if self.client is not None:
            self.client.deleteLater()
        self.client = PreviewClient(profile, censor_config, self)
        self.client.rendered.connect(self._rendered)
        self.client.renderFailed.connect(self._render_failed)
        self.client.configProblem.connect(self._config_problem)
        self.client.busyChanged.connect(lambda _busy: self._update_busy())
        self.client.stopped.connect(self._stopped)
        self.pictures = PreviewPictures(profile)
        self.rendered.clear()
        self.errors.clear()
        self.single_key = None
        self._rebuild_views()

    def activate(self) -> None:
        """The preview is shown: censor the pictures."""
        self.active = True
        self.config_changed()

    def deactivate(self) -> None:
        """The preview is hidden: stop the process (its models take memory)."""
        self.active = False
        self._render_timer.stop()
        if self.client is not None:
            self.client.stop()
        self._update_busy()

    def config_changed(self) -> None:
        """The censor config changed (or the pictures did): render again shortly."""
        self._repaint()  # the enabled features may have changed (bbox mode, clicks)
        if self.active and not self.paused() and self.pictures is not None and self.pictures.pictures:
            self._render_timer.start()

    def _render(self) -> None:
        if not self.active or self.paused() or self.client is None or not self.pictures.pictures:
            return
        self.message.hide()
        pictures = self.pictures.pictures
        if self.single_key is not None:  # the one shown first
            pictures = sorted(pictures, key=lambda p: p.key != self.single_key)
        self.client.render([(p.key, p.path) for p in pictures])
        self._update_busy()

    def _rendered(self, key: str, rendered: Rendered) -> None:
        self.rendered[key] = rendered
        self.errors.pop(key, None)
        for view in self._views_of(key):
            view.set_rendered(rendered)
        if key in self.views:
            self.grid.arrange()

    def _render_failed(self, key: str, text: str) -> None:
        self.errors[key] = text
        for view in self._views_of(key):
            view.set_error(text)

    def _config_problem(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def _stopped(self, why: str) -> None:
        self._update_busy()
        if why:
            self.message.setText(why)
            self.message.show()

    def _update_busy(self) -> None:
        if self.client is not None and self.client.busy:
            self.busy_label.setText('loading the models…' if not self.client.is_ready else 'updating…')
        else:
            self.busy_label.setText('paused' if self.paused() and self.active else '')

    def _pause_toggled(self, on: bool) -> None:
        self._update_busy()
        if not on:
            self.config_changed()
        self._repaint()

    def _bbox_toggled(self, on: bool) -> None:
        self.all_labels_switch.setEnabled(on)
        self._repaint()

    # ---------------------------------------------------------------- pictures

    def _add_clicked(self) -> None:
        patterns = ' '.join(f'*{ext}' for ext in IMAGE_EXT)
        files, _ = QFileDialog.getOpenFileNames(self, 'Add pictures to the preview', '',
                                                f"Pictures ({patterns} {patterns.upper()})")
        if files:
            self.add_pictures([Path(f) for f in files])

    def add_pictures(self, files: list[Path]) -> None:
        if self.pictures is None:
            return
        added, problems = self.pictures.add(files)
        self.message.setText('\n'.join(problems))
        self.message.setVisible(bool(problems))
        if added:
            self._rebuild_views()
            self.config_changed()

    def remove_picture(self, key: str) -> None:
        self.pictures.remove(key)
        self.rendered.pop(key, None)
        self.errors.pop(key, None)
        if self.single_key == key:
            self.single_key = None
        self._rebuild_views()

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if any(url.isLocalFile() and is_picture_file(Path(url.toLocalFile())) for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        files = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if files:
            self.add_pictures(files)
            event.acceptProposedAction()

    # ---------------------------------------------------------------- views

    def _views_of(self, key: str) -> list[PictureView]:
        views = [self.views[key]] if key in self.views else []
        if self.single_view is not None and self.single_view.picture.key == key:
            views.append(self.single_view)
        return views

    def _make_view(self, picture: Picture, caption: bool) -> PictureView:
        view = PictureView(picture, self, caption)
        view.areaClicked.connect(self.featureClicked)
        view.removeRequested.connect(lambda key=picture.key: self.remove_picture(key))
        if picture.key in self.rendered:
            view.set_rendered(self.rendered[picture.key])
        if picture.key in self.errors:
            view.set_error(self.errors[picture.key])
        return view

    def _rebuild_views(self) -> None:
        for view in self.views.values():
            view.hide()
            view.deleteLater()
        self.views.clear()
        for picture in self.pictures.pictures if self.pictures is not None else []:
            view = self._make_view(picture, caption=True)
            view.opened.connect(lambda key=picture.key: self.show_single(key))
            self.views[picture.key] = view
        self.grid.set_views(list(self.views.values()))
        if self.single_key is not None and self.single_key in self.views:
            self.show_single(self.single_key)
        else:
            self.show_all()

    def show_all(self) -> None:
        self.single_key = None
        self.stack.setCurrentWidget(self.grid_scroll if self.views else self.empty)
        self._update_buttons()

    def show_single(self, key: str) -> None:
        if self.pictures is None or key not in self.pictures.keys():
            return
        self.single_key = key
        if self.single_view is not None:
            self.single_holder.removeWidget(self.single_view)
            self.single_view.hide()
            self.single_view.deleteLater()
        picture = self.pictures.get(key)
        self.single_view = self._make_view(picture, caption=False)
        self.single_holder.addWidget(self.single_view, 1)
        keys = self.pictures.keys()
        self.single_name.setText(f"{picture.name}  ({keys.index(key) + 1} of {len(keys)})")
        self.stack.setCurrentIndex(2)
        self._update_buttons()

    def step(self, delta: int) -> None:
        keys = self.pictures.keys() if self.pictures is not None else []
        if not keys:
            return
        if self.single_key is None:
            self.show_single(keys[0] if delta > 0 else keys[-1])
            return
        self.show_single(keys[(keys.index(self.single_key) + delta) % len(keys)])

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.step(-1 if event.key() == Qt.Key_Left else 1)
            return
        if event.key() == Qt.Key_Escape and self.single_key is not None:
            self.show_all()
            return
        super().keyPressEvent(event)

    def _update_buttons(self) -> None:
        count = len(self.views)
        self.all_button.setChecked(self.single_key is None)
        self.all_button.setEnabled(count > 0)
        self.prev_button.setEnabled(count > 1 or (count == 1 and self.single_key is None))
        self.next_button.setEnabled(count > 1 or (count == 1 and self.single_key is None))

    def _repaint(self) -> None:
        for view in self.views.values():
            view.update()
        if self.single_view is not None:
            self.single_view.update()

    def set_docked(self, docked: bool) -> None:
        self.pop_button.setToolTip('Put the preview in its own window' if docked else
                                   'Put the preview back in the censor config window')
