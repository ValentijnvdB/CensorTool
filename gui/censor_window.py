"""
The censor config window: feature tiles (on/off, select), the selected feature's censor style, border, overlay and
inverse, and a sidebar with their settings. Every change is saved shortly after, so a running realtime mode
picks it up.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QEvent, QMimeData, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QDrag, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout, QInputDialog, QLabel,
                               QMenu, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget,
                               QWidgetAction)

from gui import theme
from gui.flow_layout import FlowLayout
from gui.global_settings import open_global_settings
from gui.model.censor import COPY_PARTS, FeatureSettings
from gui.model.options import OVERLAY_TYPES, OptionSpec, advanced_options, border_options, overlay_options
from gui.model.state import GuiState
from gui.session import ProfileSession
from gui.style_swatch import swatch as style_swatch
from gui.styles import StyleCatalog, style_title
from gui.preview_panel import PreviewPanel
from gui.widgets import LineSplitter, OptionForm, Tile, ToggleSwitch

FEATURE_TILE = QSize(200, 72)
STYLE_TILE = QSize(132, 58)
EXTRA_TILE = QSize(200, STYLE_TILE.height())  # as tall as the style tiles (both rows scale alike)
EXTRA_MAX_HEIGHT = 96  # the border, overlay and inverse tiles: the style tiles get the rest of the height
FILL_MAX_TALL = 4.0  # tiles get taller to fill their part's height, up to this times their height
FEATURE_MAX_TALL = 1.65  # the feature tiles' shape: this much taller than their smallest (about 5:3)
SIDEBAR_WIDTH = (280, 700)  # what the sidebar can be dragged to (it keeps its width when the window resizes)
TILE_SPLIT = (0.15, 0.85)  # the share of the height the feature tiles can get (the rest: the style tiles)
COPY_PART_TITLES = {'style': 'Censor style', 'border': 'Border', 'overlay': 'Overlay', 'inverse': 'Inverse',
                    'advanced': 'Shape and advanced settings'}
SHAPE_KEYS = ('shape', 'clip_to')  # shown in their own section, above the Advanced settings
OVERLAY_TITLES = {'sticker': 'Sticker', 'text': 'Text'}


def _rgb(color) -> str:
    r, g, b = (list(color) + [0, 0, 0])[:3]
    return f"rgb({int(r)},{int(g)},{int(b)})"


def _label(text: str, name: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    return label


class ShrinkingButton(QPushButton):
    """A button that shows a symbol instead of its text when there is no room for it."""

    def __init__(self, text: str, symbol: str):
        super().__init__(text)
        self._text, self._symbol = text, symbol
        self._full = self.sizeHint()
        self.setMinimumWidth(40)

    def sizeHint(self) -> QSize:  # noqa: N802
        if self.text() == self._text:
            self._full = super().sizeHint()
        return self._full  # also while the symbol is shown, so the text comes back when there is room

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        text = self._text if self.width() >= self.sizeHint().width() else self._symbol
        if text != self.text():
            self.setText(text)


class SwitchTile(Tile):
    """A tile with an on/off switch in its corner."""
    switched = Signal(bool)

    def __init__(self, title: str, size: QSize, checkable: bool = True):
        super().__init__(title, size=size)
        self.setCheckable(checkable)
        self.switch = ToggleSwitch()
        self.switch.toggled.connect(lambda on: self.set_off(not on))
        self.switch.toggled.connect(self.switched)
        self.add_corner_widget(self.switch)
        self.set_off(True)

    def set_on(self, on: bool) -> None:
        self.switch.blockSignals(True)
        self.switch.setChecked(on)
        self.switch.blockSignals(False)
        self.set_off(not on)


FEATURE_MIME = 'application/x-censortool-feature'  # a feature tile being dragged: its label


class FeatureTile(SwitchTile):
    """A feature: its name, its censor style (picture and name), an on/off switch. Drag it to move it."""
    renameRequested = Signal()
    resetNameRequested = Signal()
    moveRequested = Signal(str)  # 'start' or 'end'

    def __init__(self, label: str):
        super().__init__(label, FEATURE_TILE)
        self.label = label
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.style_picture = QLabel()
        self.style_picture.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.style_name = _label('', 'muted')
        self.style_name.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.bottom.insertWidget(0, self.style_picture)
        self.bottom.insertWidget(1, self.style_name)
        self.style_name.setContentsMargins(6, 0, 0, 0)  # the gap after the picture (none without it)
        self._press: Optional[QPoint] = None

    def set_background(self, image, background: Optional[dict]) -> None:
        super().set_background(image, background)
        # the muted grey is hard to read on a picture
        self.style_name.setStyleSheet('color: rgba(255, 255, 255, 0.85);' if self.has_background() else '')

    def show_style(self, picture: bool, name: bool) -> None:
        """Whether the tile shows its censor style's picture and name (the General settings)."""
        self.style_picture.setVisible(picture)
        self.style_name.setVisible(name)
        self.style_name.setContentsMargins(6 if picture else 0, 0, 0, 0)

    def update_from(self, feature: FeatureSettings, shown_name: str, icon=None) -> None:
        """icon: the style's icon file, for a custom style (StyleCatalog.icon)."""
        self.set_title(shown_name)
        self.background_saved = feature.background is not None
        self.setToolTip(shown_name if shown_name == self.label else f"{shown_name} ({self.label})")
        self.set_on(feature.enabled)
        self.style_picture.setPixmap(style_swatch(feature.style, feature.style_settings.get(feature.style),
                                                  dimmed=not feature.enabled, scale=self.devicePixelRatioF() or 1.0,
                                                  icon=icon))
        title = style_title(feature.style)
        self.style_name.setText(self.style_name.fontMetrics().elidedText(title, Qt.ElideRight, 110))
        self.style_name.setToolTip(title)

    def _menu(self, pos) -> None:
        menu = QMenu(self)
        menu.addAction('Rename…', self.renameRequested.emit)
        if self.title() != self.label:
            menu.addAction('Show the label again', self.resetNameRequested.emit)
        menu.addSeparator()
        self.add_background_actions(menu)
        menu.addSeparator()
        menu.addAction('Move to start', lambda: self.moveRequested.emit('start'))
        menu.addAction('Move to end', lambda: self.moveRequested.emit('end'))
        menu.exec(self.mapToGlobal(pos))

    # dragging: the feature box (FeatureBox) takes the drop
    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._press = event.position().toPoint() if event.button() == Qt.LeftButton else None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if (self._press is None or not (event.buttons() & Qt.LeftButton)
                or (event.position().toPoint() - self._press).manhattanLength()
                < QApplication.startDragDistance()):
            super().mouseMoveEvent(event)
            return
        self._press = None
        self.setDown(False)  # a drag is not a click
        drag = QDrag(self)
        data = QMimeData()
        data.setData(FEATURE_MIME, self.label.encode())
        drag.setMimeData(data)
        picture = self.grab()
        drag.setPixmap(picture)
        drag.setHotSpot(event.position().toPoint())
        drag.exec(Qt.MoveAction)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._press = None
        super().mouseReleaseEvent(event)


class FeatureBox(QWidget):
    """The feature tiles; a tile dropped on it moves there (a line shows where)."""
    dropped = Signal(str, object)  # label, the label to put it before (None: at the end)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.tiles: list[FeatureTile] = []  # in the order shown
        self.marker = QFrame(self)
        self.marker.setStyleSheet(f"background: {theme.ACCENT}; border-radius: 2px;")
        self.marker.hide()

    def target(self, pos: QPoint) -> tuple[Optional[str], Optional[FeatureTile], bool]:
        """Where a drop at pos goes: (the label to put it before, the tile next to the line, line on its right)."""
        shown = [tile for tile in self.tiles if tile.isVisible()]
        if not shown:
            return None, None, False
        nearest = min(shown, key=lambda tile: (tile.geometry().center() - pos).manhattanLength())
        after = pos.x() > nearest.geometry().center().x()
        if not after:
            return nearest.label, nearest, False
        index = shown.index(nearest)
        before = shown[index + 1].label if index + 1 < len(shown) else None
        return before, nearest, True

    def _show_marker(self, pos: QPoint) -> None:
        _, tile, right = self.target(pos)
        if tile is None:
            self.marker.hide()
            return
        geometry = tile.geometry()
        x = geometry.right() + 4 if right else geometry.left() - 6
        self.marker.setGeometry(x, geometry.top(), 3, geometry.height())
        self.marker.raise_()
        self.marker.show()

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasFormat(FEATURE_MIME):
            event.acceptProposedAction()
            self._show_marker(event.position().toPoint())

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasFormat(FEATURE_MIME):
            event.acceptProposedAction()
            self._show_marker(event.position().toPoint())

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self.marker.hide()

    def dropEvent(self, event) -> None:  # noqa: N802
        self.marker.hide()
        if not event.mimeData().hasFormat(FEATURE_MIME):
            return
        label = bytes(event.mimeData().data(FEATURE_MIME)).decode()
        before, _, _ = self.target(event.position().toPoint())
        event.acceptProposedAction()
        if before != label:
            self.dropped.emit(label, before)


class Section(QWidget):
    """A titled part of the sidebar; collapsible ones show ▸/▾ in their header."""

    def __init__(self, title: str, collapsible: bool = False, collapsed: bool = False):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 6)
        layout.setSpacing(8)
        self.title = title
        self.collapsible = collapsible
        if collapsible:
            self.header = QPushButton()
            self.header.setObjectName('flat')
            self.header.setCursor(Qt.PointingHandCursor)
            self.header.setStyleSheet('font-size: 11.5pt; font-weight: 600; text-align: left; padding-left: 0;')
            self.header.clicked.connect(self.toggle)
        else:
            self.header = _label(title, 'h2')
        layout.addWidget(self.header)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(8)
        layout.addWidget(self.body)
        self.set_collapsed(collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self.body.setVisible(not collapsed)
        if self.collapsible:
            self.header.setText(('▸ ' if collapsed else '▾ ') + self.title)

    def toggle(self) -> None:
        self.set_collapsed(not self.body.isHidden())

    def add(self, widget: QWidget) -> None:
        self.body_layout.addWidget(widget)


class PreviewWindow(QWidget):
    """The preview in a window of its own. Closing it (not release()) calls on_close: the preview goes back."""

    def __init__(self, panel: QWidget, on_close: Callable[[], None]):
        super().__init__(None, Qt.Window)
        self.setObjectName('page')
        self.setAttribute(Qt.WA_StyledBackground)
        self.panel = panel
        self.on_close: Optional[Callable[[], None]] = on_close
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel)
        self.resize(max(panel.width(), 640), max(panel.height(), 560))

    def release(self) -> None:
        """Give the panel back (it is about to be docked): closing no longer calls on_close."""
        self.on_close = None
        self.layout().removeWidget(self.panel)
        self.panel.setParent(None)

    def closeEvent(self, event) -> None:  # noqa: N802
        on_close, self.on_close = self.on_close, None
        super().closeEvent(event)
        if on_close is not None:
            on_close()


class CensorConfigWindow(QWidget):
    def __init__(self, session: ProfileSession, state: GuiState, save_state: Callable[[], None],
                 parent: Optional[QWidget] = None):
        super().__init__(parent, Qt.Window)
        self.setObjectName('page')
        self.setAttribute(Qt.WA_StyledBackground)
        self.resize(1080, 780)
        self.state = state
        self.save_state = save_state
        self.session: Optional[ProfileSession] = None
        self.catalog: Optional[StyleCatalog] = None
        self.selected: Optional[str] = None
        self.copy_source: Optional[str] = None
        self.order: list[str] = []
        self.feature_tiles: dict[str, FeatureTile] = {}
        self.style_tiles: dict[str, Tile] = {}
        self.advanced_collapsed = True
        self._global_dialog = None
        self.preview: Optional[PreviewPanel] = None       # created when first opened
        self.preview_window: Optional[QWidget] = None     # while the preview is popped out

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        # the tiles and the sidebar, with a handle between them; only the tiles grow with the window
        self.splitter = LineSplitter(Qt.Horizontal)
        self.splitter.addWidget(self._build_main())
        self.splitter.addWidget(self._build_sidebar())
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([10000, self.state.sidebar_width])
        self.splitter.splitterMoved.connect(self._main_splitter_moved)
        outer.addWidget(self.splitter, 1)
        self.expand_button = QPushButton('⇤')
        self.expand_button.setObjectName('flat')
        self.expand_button.setToolTip('Show the settings')
        self.expand_button.setFixedWidth(34)
        self.expand_button.clicked.connect(lambda: self._set_sidebar_collapsed(False))
        outer.addWidget(self.expand_button, 0, Qt.AlignTop)
        self._set_sidebar_collapsed(state.sidebar_collapsed, save=False)

        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._cancel_copy)
        self.set_session(session)

    # ------------------------------------------------------------ building

    @staticmethod
    def _section(margins: tuple[int, int, int, int]) -> tuple[QScrollArea, QVBoxLayout]:
        """A part of the page that scrolls on its own when its tiles do not fit."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        page = QWidget()
        page.setObjectName('page')
        layout = QVBoxLayout(page)
        layout.setContentsMargins(*margins)
        layout.setSpacing(12)
        scroll.setWidget(page)
        return scroll, layout

    def _build_main(self) -> QWidget:
        """The header (fixed), then the feature tiles and the style tiles, with a handle between them."""
        main = QWidget()
        main.setObjectName('page')
        main.setAttribute(Qt.WA_StyledBackground)
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        top = QWidget()
        root = QVBoxLayout(top)
        root.setContentsMargins(28, 22, 22, 8)
        root.setSpacing(12)
        main_layout.addWidget(top)

        header = QHBoxLayout()
        header.addWidget(_label('Features', 'h1'))
        header.addStretch(1)
        self.copy_button = QPushButton('Copy')
        self.copy_button.setCheckable(True)
        self.copy_button.setToolTip('Copy the selected feature\'s settings to another feature.\n'
                                    'Right-click to choose what is copied.')
        self.copy_button.setContextMenuPolicy(Qt.CustomContextMenu)
        self.copy_button.customContextMenuRequested.connect(self._copy_menu)
        self.copy_button.clicked.connect(self._copy_clicked)
        header.addWidget(self.copy_button)
        self.transfer_button = ShrinkingButton('Copy from profile…', '⇊')
        self.transfer_button.setToolTip('Copy from profile: copy censor settings and background pictures from another profile,\n'
                                        'for the features both profiles have.')
        self.transfer_button.clicked.connect(self._copy_from_profile)
        header.addWidget(self.transfer_button)
        sort = QPushButton('Sort')
        sort.setToolTip('Drag the features to arrange them, or sort them once.')
        sort_menu = QMenu(sort)
        sort_menu.addAction('Enabled first, then by name', lambda: self._sort('enabled'))
        sort_menu.addAction('By name', lambda: self._sort('name'))
        sort.setMenu(sort_menu)
        header.addWidget(sort)
        self.hide_button = QPushButton('Hide disabled')
        self.hide_button.setCheckable(True)
        self.hide_button.setChecked(self.state.hide_disabled)
        self.hide_button.toggled.connect(self._hide_toggled)
        header.addWidget(self.hide_button)
        self.preview_button = QPushButton('Preview')
        self.preview_button.setCheckable(True)
        self.preview_button.setToolTip('Show your own pictures censored with these settings, as you change them.')
        self.preview_button.toggled.connect(self._preview_toggled)
        header.addWidget(self.preview_button)
        gear = QPushButton('⚙')
        gear.setToolTip('Settings: censoring (inverse, overlapping areas, watermark, folders) and what the tiles show.')
        gear.setFixedWidth(40)
        gear.clicked.connect(self._open_global_settings)
        header.addWidget(gear)
        root.addLayout(header)

        self.banner = QFrame()
        self.banner.setObjectName('banner')
        banner_layout = QHBoxLayout(self.banner)
        banner_layout.setContentsMargins(14, 8, 8, 8)
        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        self.banner_text.setStyleSheet('background: transparent;')
        banner_layout.addWidget(self.banner_text, 1)
        cancel = QPushButton('Cancel')
        cancel.clicked.connect(self._cancel_copy)
        banner_layout.addWidget(cancel)
        self.banner.hide()
        root.addWidget(self.banner)

        self.labels_note = _label('', 'muted')
        self.labels_note.setWordWrap(True)
        self.labels_note.hide()
        root.addWidget(self.labels_note)

        self.feature_scroll, feature_layout = self._section((28, 4, 22, 10))
        self.feature_box = FeatureBox()
        self.feature_box.dropped.connect(self._move_feature)
        self.feature_flow = FlowLayout(self.feature_box, item_size=FEATURE_TILE)
        feature_layout.addWidget(self.feature_box)
        feature_layout.addStretch(1)

        self.style_scroll, root = self._section((28, 10, 22, 22))
        self.style_header = _label('Censor style', 'h2')
        root.addWidget(self.style_header)
        self.style_box = QWidget()
        self.style_flow = FlowLayout(self.style_box, item_size=STYLE_TILE)
        root.addWidget(self.style_box)

        root.addSpacing(8)
        extras_box = QWidget()
        extras = FlowLayout(extras_box, item_size=EXTRA_TILE)
        self.extras_flow = extras
        extras.max_item_height = EXTRA_MAX_HEIGHT
        self.border_tile = SwitchTile('Border', EXTRA_TILE, checkable=False)
        self.border_tile.switched.connect(lambda on: self._set_extra('border_enabled', on))
        self.border_tile.clicked.connect(lambda: self.border_tile.switch.toggle())
        self.overlay_tile = SwitchTile('Overlay', EXTRA_TILE, checkable=False)
        self.overlay_tile.switched.connect(lambda on: self._set_extra('overlay_enabled', on))
        self.overlay_tile.clicked.connect(lambda: self.overlay_tile.switch.toggle())
        self.inverse_tile = SwitchTile('Inverse', EXTRA_TILE, checkable=False)
        self.inverse_tile.setToolTip('Keep this feature visible and censor everything else\n'
                                     '(with the inverse style from the global settings).')
        self.inverse_tile.switched.connect(lambda on: self._set_extra('inverse', on))
        for key, tile in self._extra_tiles().items():
            tile.enable_background_menu()
            tile.backgroundRequested.connect(lambda what, key=key: self._edit_background('extra', key, what))
        self.inverse_tile.clicked.connect(lambda: self.inverse_tile.switch.toggle())
        for tile in (self.border_tile, self.overlay_tile, self.inverse_tile):
            extras.addWidget(tile)
        root.addWidget(extras_box)
        root.addStretch(1)

        self.tile_splitter = LineSplitter(Qt.Vertical)
        self.tile_splitter.addWidget(self.feature_scroll)
        self.tile_splitter.addWidget(self.style_scroll)
        self.tile_splitter.splitterMoved.connect(self._tiles_moved)
        # (after the splitter's own resize: an event filter would see the old sizes)
        self.tile_splitter.resized.connect(self._apply_tile_split)
        main_layout.addWidget(self.tile_splitter, 1)
        for scroll in (self.feature_scroll, self.style_scroll):
            scroll.viewport().installEventFilter(self)
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_tiles)
        return main

    # ------------------------------------------------------------ tile size

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Resize:
            if obj in (self.feature_scroll.viewport(), self.style_scroll.viewport()):
                self._schedule_fit()
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------ the handles (sidebar width, tile split)

    def _main_splitter_moved(self, _pos: int = 0, _index: int = 0) -> None:
        """The sidebar's or the docked preview's handle was dragged: remember their widths."""
        sizes = self.splitter.sizes()
        width = sizes[self.splitter.indexOf(self.sidebar)]
        if width > 0:
            self.state.sidebar_width = width
        if self.preview is not None and self.splitter.indexOf(self.preview) == 0 and sizes[0] > 0:
            self.state.preview_width = sizes[0]
        self.save_state()


    # ------------------------------------------------------------ preview

    def _preview_toggled(self, on: bool) -> None:
        if on:
            self._open_preview()
        else:
            self._close_preview()

    def _open_preview(self) -> None:
        if self.preview is None:
            self.preview = PreviewPanel(
                lambda: {label for label, f in self.config.features.items() if f.enabled},
                lambda: set(self.feature_tiles))
            self.preview.featureClicked.connect(self._preview_feature_clicked)
            self.preview.popRequested.connect(lambda: self._place_preview(not self._preview_docked()))
            self.preview.closeRequested.connect(lambda: self.preview_button.setChecked(False))
        self.preview.set_profile(self.session.profile, self.session.censor_config_path)
        self.session.flush()
        self._place_preview(self.state.preview_docked, save=False)
        self.preview.activate()

    def _close_preview(self) -> None:
        if self.preview is None:
            return
        self.preview.deactivate()
        self.preview.hide()
        if self.preview_window is not None:
            window, self.preview_window = self.preview_window, None
            window.release()  # (closing it would dock the preview again)
            window.close()
            window.deleteLater()

    def _preview_docked(self) -> bool:
        return self.preview is not None and self.preview_window is None

    def _place_preview(self, docked: bool, save: bool = True) -> None:
        """Put the preview in this window (left of the tiles) or in its own window."""
        panel = self.preview
        if docked:
            if self.preview_window is not None:
                window, self.preview_window = self.preview_window, None
                window.release()
                window.close()
                window.deleteLater()
            if self.splitter.indexOf(panel) != 0:
                widths = self.splitter.sizes()
                self.splitter.insertWidget(0, panel)
                self.splitter.setStretchFactor(0, 0)
                self.splitter.setStretchFactor(1, 1)
                self.splitter.setStretchFactor(2, 0)
                main = max(sum(widths) - self.state.preview_width, 200)
                self.splitter.setSizes([self.state.preview_width, main, widths[-1]])
        elif self.preview_window is None:
            if self.splitter.indexOf(panel) >= 0:
                self.state.preview_width = self.splitter.sizes()[0]
            self.preview_window = PreviewWindow(panel, self._preview_window_closed)
            self.preview_window.setWindowTitle(f"Preview: {self.session.profile}")
            self.preview_window.show()
        panel.show()
        panel.set_docked(docked)
        if save:
            self.state.preview_docked = docked
            self.save_state()

    def _preview_window_closed(self) -> None:
        """The preview's own window was closed: put the preview back in this window."""
        if self.preview_window is not None and self.preview_button.isChecked():
            self._place_preview(True)

    def _preview_feature_clicked(self, label: str) -> None:
        if label in self.feature_tiles:
            self._feature_clicked(label)
            self.feature_tiles[label].setFocus()

    def _apply_tile_split(self) -> None:
        """
        Divide the height between the feature and the style tiles as the user set it; until then the style tiles
        get what they need at their smallest and the feature tiles the rest.
        """
        total = sum(self.tile_splitter.sizes())
        if total <= 0:
            return
        share = self.state.tile_split
        if share is None:
            needed = self._needed_height(self.style_scroll, (self.style_flow, self.extras_flow))
            share = 1 - needed / total if needed else 0.6
        share = min(max(share, TILE_SPLIT[0]), TILE_SPLIT[1])
        top = round(total * share)
        if abs(self.tile_splitter.sizes()[0] - top) > 1:
            self.tile_splitter.setSizes([top, total - top])

    def _tiles_moved(self, _pos: int = 0, _index: int = 0) -> None:
        sizes = self.tile_splitter.sizes()
        if sum(sizes) > 0:
            self.state.tile_split = min(max(sizes[0] / sum(sizes), TILE_SPLIT[0]), TILE_SPLIT[1])
            self.save_state()

    # ------------------------------------------------------------ tile size

    def _schedule_fit(self) -> None:
        self._fit_timer.start(0)

    def _fit_tiles(self) -> None:
        """
        Fill each part: with the number of columns that gives the largest tiles of a good shape (the feature tiles
        FEATURE_MAX_TALL times taller than their smallest, roomier for a background picture), as tall as fills the
        part's height. A part whose tiles do not fit at their smallest size scrolls.
        """
        self._fit_section(self.feature_scroll, (self.feature_flow,), tall=True)
        self._fit_section(self.style_scroll, (self.style_flow, self.extras_flow), tall=False)

    @staticmethod
    def _measure(scroll: QScrollArea, flows: tuple, width: Optional[int] = None) -> tuple[int, int]:
        """
        (the width inside a part, the height of everything in it but the tiles: header, margins), for the width of
        its page (default: its viewport's).
        """
        width = scroll.viewport().width() if width is None else width
        layout = scroll.widget().layout()
        margins = layout.contentsMargins()
        inner = width - margins.left() - margins.right()
        # the page's height less its grids' boxes, both as the page's layout has them (it keeps their heights
        # until they change size: asking the grids themselves could mix old and new)
        boxes = {flow.parentWidget() for flow in flows}
        items = (layout.itemAt(i) for i in range(layout.count()))
        grids = sum(item.heightForWidth(inner) for item in items if item.widget() in boxes)
        return inner, layout.heightForWidth(width) - grids

    def _needed_height(self, scroll: QScrollArea, flows: tuple) -> int:
        """
        The height a part needs for its tiles at their smallest (0 if not known yet). From the splitter's width: a
        part being shown for the first time has not laid out its viewport yet.
        """
        frame = 2 * scroll.frameWidth()
        inner, fixed = self._measure(scroll, flows, self.tile_splitter.width() - frame)
        if inner <= 0:
            return 0
        return fixed + sum(flow.grid_height(inner, 1.0, 1.0) for flow in flows) + frame

    def _fit_section(self, scroll: QScrollArea, flows: tuple, tall: bool) -> None:
        viewport = scroll.viewport()
        layout = scroll.widget().layout()
        inner, fixed = self._measure(scroll, flows)
        if inner <= 0:
            return

        # the other grids (the border, overlay and inverse tiles) keep their columns: they get only as wide as that
        # allows, and as tall as the first grid's tiles
        def widest(flow) -> float:
            columns = flow.grid_item_size(inner, 1.0, 1.0)[1]
            return max(1.0, (inner - (columns - 1) * flow._spacing) / columns / flow.item_size.width() - 0.001)
        keep = [None] + [widest(flow) for flow in flows[1:]]

        def sizes(scale: float, factor: float) -> list:
            """(scale, height factor) for each grid."""
            out = []
            for flow, most in zip(flows, keep):
                own = scale if most is None else min(scale, most)
                high = factor * scale * flows[0].item_size.height() / flow.item_size.height()
                out.append((own, high / own))
            return out

        def fits(scale: float, factor: float) -> bool:
            heights = (flow.grid_height(inner, *size) for flow, size in zip(flows, sizes(scale, factor)))
            return fixed + sum(heights) <= viewport.height()

        def largest(low: float, high: float, ok) -> float:
            """The largest value in low..high for which ok(value) (ok(low) is true)."""
            if ok(high):
                return high
            for _ in range(20):
                middle = (low + high) / 2
                low, high = (middle, high) if ok(middle) else (low, middle)
            return low

        # For each number of columns (of the first grid): the widest tiles for it, as tall as fills the part. Keep
        # the one whose tiles are largest without getting taller than their shape (more columns when alike).
        ideal = FEATURE_MAX_TALL if tall else 1.0  # the shape: this times as tall as item_size's
        main = flows[0]
        base, spacing = main.item_size, main._spacing
        scale, factor, best = 1.0, 1.0, 0.0
        if fits(1.0, 1.0):
            for columns in range(main.grid_item_size(inner, 1.0, 1.0)[1], 0, -1):
                width = (inner - (columns - 1) * spacing) / columns
                tried = max(1.0, width / base.width() - 0.001)
                if main.grid_item_size(inner, tried, 1.0)[1] != columns:
                    continue
                lowest = 1.0 / tried  # never lower than item_size's height
                if not fits(tried, lowest):
                    continue
                tall_by = largest(lowest, FILL_MAX_TALL, lambda t: fits(tried, t))
                size = tried * min(1.0, tall_by / ideal)
                if size > best * 1.01:
                    scale, factor, best = tried, tall_by, size
        chosen = sizes(scale, factor)
        if all(flow.scale is not None and abs(flow.scale - own) < 0.005 and abs(flow.height_factor - high) < 0.005
               for flow, (own, high) in zip(flows, chosen)):
            return
        for flow, (own, high) in zip(flows, chosen):
            flow.scale = own
            flow.height_factor = high
            flow.invalidate()
        layout.invalidate()
        scroll.widget().updateGeometry()

    def _build_sidebar(self) -> QWidget:
        self.sidebar = QFrame()
        self.sidebar.setMinimumWidth(SIDEBAR_WIDTH[0])
        self.sidebar.setMaximumWidth(SIDEBAR_WIDTH[1])
        # (the line on its left is the splitter's handle)
        self.sidebar.setStyleSheet(f"QFrame#sidebar {{ background: {theme.SURFACE}; }}")
        self.sidebar.setObjectName('sidebar')
        layout = QVBoxLayout(self.sidebar)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(12, 0, 12, 0)
        collapse = QPushButton('⇥')
        collapse.setObjectName('flat')
        collapse.setToolTip('Hide the settings')
        collapse.clicked.connect(lambda: self._set_sidebar_collapsed(True))
        top.addWidget(collapse)
        top.addStretch(1)
        layout.addLayout(top)
        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setFrameShape(QFrame.NoFrame)
        layout.addWidget(self.sidebar_scroll, 1)
        return self.sidebar

    def _set_sidebar_collapsed(self, collapsed: bool, save: bool = True) -> None:
        self.sidebar.setVisible(not collapsed)
        self.expand_button.setVisible(collapsed)
        if save:
            self.state.sidebar_collapsed = collapsed
            self.save_state()

    # ------------------------------------------------------------ session

    def set_session(self, session: ProfileSession) -> None:
        """Show another profile's settings (also used when the labels have been loaded)."""
        if self.session is not session:
            if self.session is not None:
                self.session.changed.disconnect(self._session_changed)
                self.session.labelsFailed.disconnect(self._labels_failed)
                self.session.saved.disconnect(self._session_saved)
            self.session = session
            session.changed.connect(self._session_changed)
            session.labelsFailed.connect(self._labels_failed)
            self.selected = None
            self._cancel_copy()
            if self._global_dialog is not None:
                self._global_dialog.close()  # it edits the previous profile's config
                self._global_dialog = None
            session.saved.connect(self._session_saved)
            if self.preview is not None and self.preview_button.isChecked():
                self.preview.set_profile(session.profile, session.censor_config_path, restart=True)
                self.preview.activate()
                if self.preview_window is not None:
                    self.preview_window.setWindowTitle(f"Preview: {session.profile}")
        self.setWindowTitle(f"Censor config: {session.profile}")
        self._load_catalog()
        session.load_labels()
        self._session_changed()

    def _session_saved(self) -> None:
        """The generated censor config was written: the preview shows the change."""
        if self.preview is not None and self.preview_button.isChecked():
            self.preview.config_changed()

    def _load_catalog(self) -> None:
        try:
            styles = self.session.censor_styles()
        except (OSError, ValueError) as e:
            styles = ['blur', 'pixel', 'bar']
            self.labels_note.setText(f"Could not list the custom styles: {e}")
            self.labels_note.show()
        self.catalog = StyleCatalog(styles, self.session.config.globals.styles_dir())

    def _session_changed(self) -> None:
        session = self.session
        if session.labels is None:
            self.labels_note.setText('Reading the labels from the models… The features of the profile are shown '
                                     'until then.' if session.labels_loading() else '')
            self.labels_note.setVisible(session.labels_loading())
        else:
            self.labels_note.hide()
        self._refresh_order()
        self._rebuild_style_tiles()
        if self.selected not in self.session.config.features:
            self.selected = self.order[0] if self.order else None
        self._update_selection()

    def _labels_failed(self, message: str) -> None:
        self.labels_note.setText(f"Could not read the labels from the models:\n{message}")
        self.labels_note.show()
        self._schedule_fit()

    @property
    def config(self):
        return self.session.config

    def _changed(self) -> None:
        self.session.schedule_save()

    # ------------------------------------------------------------ features

    def _visible_labels(self) -> list[str]:
        labels = [label for label in self.config.features
                  if self.session.labels is None or label in self.session.labels
                  or self.config.features[label].enabled]
        return labels

    def _refresh_order(self) -> None:
        """Lay the tiles out in the user's order, with Hide disabled."""
        if not self.config.order:
            self.config.fix_order()  # from now on the tiles keep their place (saved with the next change)
        self.order = self.config.sorted_labels(self._visible_labels(), hide_disabled=self.state.hide_disabled)
        self._layout_feature_tiles()

    def _sort(self, by: str) -> None:
        self.config.sort_order(by)
        self._changed()
        self._refresh_order()

    def _move_feature(self, label: str, before: Optional[str]) -> None:
        self.config.move_label(label, before)
        self._changed()
        self._refresh_order()

    def _move_to(self, label: str, where: str) -> None:
        order = self.config.sorted_labels()
        self._move_feature(label, order[0] if where == 'start' and order else None)

    def _layout_feature_tiles(self) -> None:
        self.feature_flow.clear()
        for label in list(self.feature_tiles):
            if label not in self.config.features:
                self.feature_tiles.pop(label).deleteLater()
        for label in self.order:
            tile = self.feature_tiles.get(label)
            if tile is None:
                tile = FeatureTile(label)
                tile.clicked.connect(lambda _=False, label=label: self._feature_clicked(label))
                tile.switched.connect(lambda on, label=label: self._feature_switched(label, on))
                tile.renameRequested.connect(lambda label=label: self._rename(label))
                tile.resetNameRequested.connect(lambda label=label: self._set_name(label, None))
                tile.moveRequested.connect(lambda where, label=label: self._move_to(label, where))
                tile.backgroundRequested.connect(
                    lambda what, label=label: self._edit_background('feature', label, what))
                self.feature_tiles[label] = tile
            self._refresh_tile(label)
            self.feature_flow.addWidget(tile)
            tile.show()
        self.feature_box.tiles = [self.feature_tiles[label] for label in self.order]
        self.feature_box.updateGeometry()
        self._update_selection()
        self._schedule_fit()

    def _hide_toggled(self, hide: bool) -> None:
        self.state.hide_disabled = hide
        self.save_state()
        self._refresh_order()

    def _refresh_tile(self, label: Optional[str]) -> None:
        """Show a feature's name, style and switch on its tile again."""
        tile = self.feature_tiles.get(label) if label else None
        if tile is not None:
            feature = self.config.features[label]
            icon = self.catalog.icon(feature.style) if self.catalog is not None else None
            tile.update_from(feature, self.config.display_name(label), icon)
            tile.show_style(self.state.show_style_pictures, self.state.show_style_names)
            self._show_background(tile, feature.background, self.state.show_backgrounds)

    # ------------------------------------------------------------ background pictures

    def _show_background(self, tile: Tile, background: Optional[dict], shown: bool) -> None:
        """Show a tile's picture, if shown (the General settings: feature and style pictures apart)."""
        tile.background_saved = background is not None
        if background is not None and shown:
            from gui.model import backgrounds
            from gui.tile_background import load_image
            image = load_image(backgrounds.image_path(self.session.profile, background))
            tile.set_background(image, background)
        else:
            tile.set_background(None, None)

    def _extra_tiles(self) -> dict[str, SwitchTile]:
        return {'border': self.border_tile, 'overlay': self.overlay_tile, 'inverse': self.inverse_tile}

    def _show_other_backgrounds(self) -> None:
        """The pictures of the style tiles and the border, overlay and inverse tiles."""
        for style, tile in self.style_tiles.items():
            self._show_background(tile, self.config.style_backgrounds.get(style), self.state.show_style_backgrounds)
        for key, tile in self._extra_tiles().items():
            self._show_background(tile, self.config.extra_backgrounds.get(key), self.state.show_style_backgrounds)

    def _saved_background(self, kind: str, key: str) -> Optional[dict]:
        if kind == 'feature':
            return self.config.features[key].background
        return (self.config.style_backgrounds if kind == 'style' else self.config.extra_backgrounds).get(key)

    def _set_saved_background(self, kind: str, key: str, background: Optional[dict]) -> None:
        if kind == 'feature':
            self.config.features[key].background = background
            return
        pictures = self.config.style_backgrounds if kind == 'style' else self.config.extra_backgrounds
        if background is None:
            pictures.pop(key, None)
        else:
            pictures[key] = background

    def _preview_tile(self, kind: str, key: str) -> tuple[Tile, Optional[bool]]:
        """A tile like this one for the background editor, and whether it is on (None: it has no switch)."""
        if kind == 'feature':
            feature = self.config.features[key]
            tile = FeatureTile(key)
            icon = self.catalog.icon(feature.style) if self.catalog is not None else None
            tile.update_from(feature, self.config.display_name(key), icon)
            tile.show_style(self.state.show_style_pictures, self.state.show_style_names)
            return tile, feature.enabled
        if kind == 'style':
            tile = self._make_style_tile(key)
            feature = self.config.features.get(self.selected) if self.selected else None
            self._style_bar_tile(key, tile, feature)
            return tile, None
        shown = self._extra_tiles()[key]
        tile = SwitchTile(shown.title(), EXTRA_TILE, checkable=False)
        tile.set_on(shown.switch.isChecked())
        tile.setStyleSheet(shown.styleSheet())  # the border tile's color
        tile.frame_width = shown.frame_width
        return tile, shown.switch.isChecked()

    def _edit_background(self, kind: str, key: str, what: str) -> None:
        """Upload, edit or remove a tile's background picture. kind: 'feature', 'style' or 'extra'."""
        from gui.model import backgrounds
        from gui.model.censor import custom_style_name
        from gui.tile_background import BackgroundDialog, choose_image
        profile = self.session.profile
        if what == 'remove':
            self._set_saved_background(kind, key, None)
        else:
            saved = self._saved_background(kind, key)
            current = backgrounds.image_path(profile, saved)
            image_file = current or choose_image(self)
            if image_file is None:
                return
            shown = {'feature': self.feature_tiles, 'style': self.style_tiles}.get(kind, self._extra_tiles())[key]
            tile, on = self._preview_tile(kind, key)
            dialog = BackgroundDialog(lambda: tile, shown.size(), image_file, saved if current else None, on, self)
            if dialog.exec() != QDialog.Accepted:
                return
            name = key if kind != 'style' else f"style-{custom_style_name(key) or key}"
            try:
                stored = backgrounds.store(profile, name, dialog.image_file) \
                    if dialog.image_file != current else current.name
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, 'Tile background', f"Could not keep the picture: {e}")
                return
            self._set_saved_background(kind, key, {**dialog.result_background(), 'file': stored})
        self._changed()
        self.session.save_now()  # before the pictures no tile uses are deleted
        backgrounds.remove_unused(profile, self.config.all_backgrounds())
        if kind == 'feature':
            self._refresh_tile(key)
        else:
            self._show_other_backgrounds()

    def _feature_switched(self, label: str, on: bool) -> None:
        self.config.features[label].enabled = on
        self._changed()
        self._refresh_tile(label)
        if label == self.selected:
            self._update_selection()

    def _feature_clicked(self, label: str) -> None:
        if self.copy_source is not None:
            if label != self.copy_source:
                self.config.copy_settings(self.copy_source, label, self.state.copy_parts)
                self._changed()
                self.selected = label
            self._cancel_copy()
        else:
            self.selected = label
        self._update_selection()

    def _rename(self, label: str) -> None:
        name, ok = QInputDialog.getText(self, 'Rename feature', f"Name for {label} (empty: show the label):",
                                        text=self.config.display_name(label))
        if ok:
            self._set_name(label, name)

    def _set_name(self, label: str, name: Optional[str]) -> None:
        self.config.set_display_name(label, name)
        self._changed()
        self._refresh_tile(label)
        if label == self.selected:
            self._rebuild_sidebar()

    # ------------------------------------------------------------ styles and extras

    def _rebuild_style_tiles(self) -> None:
        self.style_flow.clear()
        for tile in self.style_tiles.values():
            tile.deleteLater()
        self.style_tiles = {}
        styles = list(self.catalog.styles)
        feature = self.config.features.get(self.selected) if self.selected else None
        if feature is not None and feature.style not in styles:
            styles.append(feature.style)  # e.g. a custom style that is no longer installed
        for style in styles:
            tile = self._make_style_tile(style)
            tile.clicked.connect(lambda _=False, style=style: self._style_clicked(style))
            tile.enable_background_menu()
            tile.backgroundRequested.connect(lambda what, style=style: self._edit_background('style', style, what))
            self.style_tiles[style] = tile
            self.style_flow.addWidget(tile)
            tile.show()
        self._show_other_backgrounds()
        self._schedule_fit()

    def _make_style_tile(self, style: str) -> Tile:
        tile = Tile(style_title(style), size=STYLE_TILE)
        if not self.catalog.is_available(style):
            tile.setToolTip(f"{style} is not installed (or not for this profile's backend).")
            tile.description_label.setText('not installed')
            tile.description_label.show()
        if self.catalog.is_custom(style):  # its icon, or its first letter
            picture = QLabel()
            picture.setObjectName('styleIcon')
            picture.setAttribute(Qt.WA_TransparentForMouseEvents)
            picture.setPixmap(style_swatch(style, scale=tile.devicePixelRatioF() or 1.0,
                                           icon=self.catalog.icon(style)))
            tile.add_corner_widget(picture)
        return tile

    def _style_clicked(self, style: str) -> None:
        if self.selected is None:
            return
        self.config.select_style(self.selected, style, self.catalog.defaults)
        self._changed()
        self._update_selection()

    def _set_extra(self, attribute: str, on: bool) -> None:
        if self.selected is None:
            return
        setattr(self.config.features[self.selected], attribute, on)
        self._changed()
        self._update_selection()

    def _update_selection(self) -> None:
        """Show the selected feature: highlighted tile, its style, the extra tiles and the sidebar."""
        feature = self.config.features.get(self.selected) if self.selected else None
        for label, tile in self.feature_tiles.items():
            tile.setChecked(label == self.selected)
        self._refresh_tile(self.selected)  # e.g. its style changed
        if feature is not None and feature.style not in self.style_tiles:
            self._rebuild_style_tiles()
        for style, tile in self.style_tiles.items():
            tile.setEnabled(feature is not None)
            tile.setChecked(feature is not None and style == feature.style)
            self._style_bar_tile(style, tile, feature)
        for tile, attribute in ((self.border_tile, 'border_enabled'), (self.overlay_tile, 'overlay_enabled'),
                                (self.inverse_tile, 'inverse')):
            tile.setEnabled(feature is not None)
            tile.set_on(bool(feature is not None and getattr(feature, attribute)))
        self._style_border_tile(feature)
        self.overlay_tile.set_title(f"Overlay: {OVERLAY_TITLES[feature.overlay_type].lower()}"
                                    if feature is not None and feature.overlay_enabled else 'Overlay')
        self.copy_button.setEnabled(feature is not None)
        title = self.config.display_name(self.selected) if feature is not None else ''
        self.style_header.setText(f"Censor style for {title}" if title else 'Censor style')
        self._rebuild_sidebar()

    def _style_bar_tile(self, style: str, tile: Tile, feature: Optional[FeatureSettings]) -> None:
        """The bar tile shows the selected feature's bar color as a swatch."""
        if style != 'bar':
            return
        color = (feature.style_settings.get('bar') or {}).get('color', [0, 0, 0]) if feature else [0, 0, 0]
        swatch = tile.findChild(QFrame, 'swatch')
        if swatch is None:
            swatch = QFrame()
            swatch.setObjectName('swatch')
            swatch.setFixedSize(26, 12)
            swatch.setAttribute(Qt.WA_TransparentForMouseEvents)
            tile.add_corner_widget(swatch)
        swatch.setStyleSheet(f"background: {_rgb(color)}; border: 1px solid {theme.BORDER_HOVER};"
                             f" border-radius: 3px;")

    def _style_border_tile(self, feature: Optional[FeatureSettings]) -> None:
        """The border tile's own border shows the border color while the border is on."""
        if feature is not None and feature.border_enabled:
            width = max(2, min(int(feature.border.get('thickness', 2)), 6))
            self.border_tile.setStyleSheet(f"QPushButton#tile {{ border: {width}px solid "
                                           f"{_rgb(feature.border.get('color', [0, 0, 0]))}; }}")
            self.border_tile.frame_width = width
        else:
            self.border_tile.setStyleSheet('')
            self.border_tile.frame_width = 1
        self.border_tile.update()

    # ------------------------------------------------------------ sidebar

    def _rebuild_sidebar(self) -> None:
        old = self.sidebar_scroll.takeWidget()
        if old is not None:
            old.hide()
            old.deleteLater()
        content = QWidget()
        content.setStyleSheet('background: transparent;')
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 4, 20, 20)
        layout.setSpacing(10)
        self.sidebar_scroll.setWidget(content)
        if self.selected is None or self.selected not in self.config.features:
            layout.addWidget(_label('Select a feature to see its settings.', 'muted'))
            layout.addStretch(1)
            return
        label = self.selected
        feature = self.config.features[label]
        name = self.config.display_name(label)
        layout.addWidget(_label(name, 'h1'))
        if name != label:
            layout.addWidget(_label(label, 'muted'))
        if not feature.enabled:
            note = _label('This feature is off: these settings are used once you switch it on.', 'muted')
            note.setWordWrap(True)
            layout.addWidget(note)

        style = Section(style_title(feature.style))
        if not self.catalog.is_available(feature.style):
            warn = _label(f"{feature.style} is not installed (or not for this profile's backend): the censor "
                          f"config is invalid until you pick another style.", 'error')
            warn.setWordWrap(True)
            style.add(warn)
        style.add(self.catalog.settings_editor(feature.style, feature.current_style_settings(),
                                               lambda values: self._set_style_settings(label, values)))
        layout.addWidget(style)

        specs, texts, hints = self._advanced_specs(label)
        shape = Section('Shape')
        shape_form = OptionForm([s for s in specs if s.key in SHAPE_KEYS], feature.advanced, choice_texts=texts,
                                empty_hints=hints)
        shape_form.valuesChanged.connect(lambda _k, f=shape_form: self._set_advanced(label, f.values()))
        shape.add(shape_form)
        layout.addWidget(shape)

        if feature.border_enabled:
            border = Section('Border')
            border_form = OptionForm(border_options(), feature.border)
            border_form.valuesChanged.connect(lambda _k, f=border_form: self._set_border(label, f.values()))
            border.add(border_form)
            layout.addWidget(border)

        if feature.overlay_enabled:
            overlay = Section('Overlay')
            kind = QComboBox()
            kind.addItems([OVERLAY_TITLES[t] for t in OVERLAY_TYPES])
            kind.setCurrentIndex(OVERLAY_TYPES.index(feature.overlay_type))
            kind.currentIndexChanged.connect(lambda i: self._set_overlay_type(label, OVERLAY_TYPES[i]))
            overlay.add(kind)
            overlay_form = OptionForm(overlay_options(feature.overlay_type), feature.current_overlay_settings())
            overlay_form.valuesChanged.connect(
                lambda _k, f=overlay_form: self._set_overlay_settings(label, f.values()))
            overlay.add(overlay_form)
            layout.addWidget(overlay)

        if feature.inverse:
            inverse = Section('Inverse')
            note = _label('Everything except this feature is censored, with the inverse style from the global '
                          'settings (⚙).', 'muted')
            note.setWordWrap(True)
            inverse.add(note)
            layout.addWidget(inverse)

        advanced = Section('Advanced', collapsible=True, collapsed=self.advanced_collapsed)
        advanced.header.clicked.connect(lambda: setattr(self, 'advanced_collapsed', advanced.body.isHidden()))
        advanced_form = OptionForm([s for s in specs if s.key not in SHAPE_KEYS], feature.advanced)
        advanced_form.valuesChanged.connect(lambda _k, f=advanced_form: self._set_advanced(label, f.values()))
        advanced.add(advanced_form)
        layout.addWidget(advanced)
        layout.addStretch(1)

    def _advanced_specs(self, label: str) -> tuple[list[OptionSpec], dict, dict]:
        """
        The advanced settings of a feature (shown in the Shape and Advanced sections). clip_to lists the labels of segmentation models (the only ones that
        have outlines to clip to), shown by their names; shape mask only for a segmentation label itself.
        """
        segmentation = self.session.segmentation_labels
        specs = []
        for spec in advanced_options():
            if spec.key == 'clip_to':
                choices = sorted(segmentation or [], key=lambda l: self.config.display_name(l).casefold())
                spec = OptionSpec('clip_to', 'multichoice', [], label='Clip to', choices=tuple(choices),
                                  description='Clip the censored area to the outline of:')
            elif spec.key == 'shape' and segmentation is not None and label not in segmentation:
                spec = OptionSpec(**{**spec.__dict__, 'choices': tuple(c for c in spec.choices if c != 'mask')})
            specs.append(spec)
        texts = {'clip_to': {l: self.config.display_name(l) for l in self.config.features}}
        if segmentation is None:
            hint = 'The labels are still being read from the models.'
        else:
            hint = ("This profile has no segmentation model (e.g. BODY, see the profile's pipeline.yml), so there "
                    "is no outline to clip to.")
        return specs, texts, {'clip_to': hint}

    def _set_style_settings(self, label: str, values: dict) -> None:
        feature = self.config.features[label]
        feature.style_settings[feature.style] = values
        self._changed()
        if feature.style == 'bar' and label == self.selected:
            self._style_bar_tile('bar', self.style_tiles['bar'], feature)
        if feature.style == 'bar':
            self._refresh_tile(label)  # the bar's color

    def _set_border(self, label: str, values: dict) -> None:
        self.config.features[label].border = values
        self._changed()
        if label == self.selected:
            self._style_border_tile(self.config.features[label])

    def _set_overlay_type(self, label: str, overlay_type: str) -> None:
        self.config.select_overlay_type(label, overlay_type)
        self._changed()
        self._update_selection()

    def _set_overlay_settings(self, label: str, values: dict) -> None:
        feature = self.config.features[label]
        feature.overlay_settings[feature.overlay_type] = values
        self._changed()

    def _set_advanced(self, label: str, values: dict) -> None:
        """values: those of the Shape or the Advanced section (both are the feature's advanced settings)."""
        feature = self.config.features[label]
        feature.advanced = {**feature.advanced, **values}
        self._changed()

    # ------------------------------------------------------------ copy

    def _copy_clicked(self) -> None:
        if self.copy_source is not None or self.selected is None:
            self._cancel_copy()
            return
        self._start_copy()

    def _start_copy(self) -> None:
        if self.selected is None:
            return
        if not self.state.copy_parts:
            self.banner_text.setText('Nothing to copy: right-click Copy and choose what to copy.')
            self.banner.show()
            self.copy_button.setChecked(False)
            return
        self.copy_source = self.selected
        parts = ', '.join(COPY_PART_TITLES[p].lower() for p in self.state.copy_parts)
        self.banner_text.setText(f"Click the feature to copy the {parts} of "
                                 f"{self.config.display_name(self.copy_source)} to. Esc cancels.")
        self.banner.show()
        self.copy_button.setChecked(True)
        self._schedule_fit()

    def _cancel_copy(self) -> None:
        self.copy_source = None
        self.banner.hide()
        self.copy_button.setChecked(False)
        if hasattr(self, '_fit_timer'):
            self._schedule_fit()

    def _copy_menu(self, pos) -> None:
        """Right-click on Copy: choose what is copied (remembered), then start copying."""
        menu = QMenu(self)
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        layout.addWidget(_label('What to copy', 'muted'))
        boxes = {}
        for part in COPY_PARTS:
            box = QCheckBox(COPY_PART_TITLES[part])
            box.setChecked(part in self.state.copy_parts)
            layout.addWidget(box)
            boxes[part] = box
        copy = QPushButton('Copy')
        copy.setObjectName('primary')
        copy.setEnabled(self.selected is not None)
        layout.addWidget(copy)
        action = QWidgetAction(menu)
        action.setDefaultWidget(holder)
        menu.addAction(action)

        def save_parts():
            self.state.copy_parts = [p for p in COPY_PARTS if boxes[p].isChecked()]
            self.save_state()

        for box in boxes.values():
            box.toggled.connect(save_parts)
        copy.clicked.connect(lambda: (menu.close(), self._cancel_copy(), self._start_copy()))
        menu.exec(self.copy_button.mapToGlobal(pos))

    def _copy_from_profile(self) -> None:
        from gui.transfer_dialog import TransferDialog
        self._cancel_copy()
        if self._global_dialog is not None:
            self._global_dialog.close()  # undoing a copy replaces the config it edits
            self._global_dialog = None
        dialog = TransferDialog(self.session, self.state, self.save_state, self.catalog.styles, self)
        if dialog.exec() == QDialog.Accepted:
            self._load_catalog()  # undoing a copy can bring back another custom styles folder
            self._session_changed()
        dialog.deleteLater()

    # ------------------------------------------------------------ global settings

    def _open_global_settings(self) -> None:
        if self._global_dialog is not None:
            self._global_dialog.raise_()
            return
        self._global_dialog = open_global_settings(self.config, self.catalog, self, self._global_changed,
                                                   self.state, self._display_changed)
        self._global_dialog.destroyed.connect(lambda: setattr(self, '_global_dialog', None))

    def _display_changed(self) -> None:
        """The General settings changed: what the feature tiles show."""
        self.save_state()
        for label in self.feature_tiles:
            self._refresh_tile(label)
        self._show_other_backgrounds()

    def _global_changed(self) -> None:
        self._changed()
        if self.catalog.styles_dir != self.config.globals.styles_dir():
            self.session.flush()  # the style list reads custom_styles_dir from the generated file
            self._load_catalog()
            self._rebuild_style_tiles()
            self._update_selection()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._cancel_copy()
        if self.preview is not None:
            self.preview.deactivate()
            if self.preview_window is not None:
                window, self.preview_window = self.preview_window, None
                window.release()
                window.close()
        if self.session is not None:
            self.session.flush()
        super().closeEvent(event)
