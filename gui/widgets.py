"""Reusable widgets: tiles, a toggle switch, color and path pickers, and a form built from OptionSpecs."""
from __future__ import annotations

import copy
from typing import Any, Optional

import yaml

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt, Signal, Property
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QSplitter, QSplitterHandle, QAbstractButton, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QSizePolicy, QSpinBox,
                               QToolButton, QVBoxLayout, QWidget, QWidgetAction)

from gui import theme
from gui.model.options import OptionSpec, auto_text

INT_LIMIT = 2_147_483_647
MAX_DECIMALS = 10


def fit_decimals(spin_box: QDoubleSpinBox, value: float) -> None:
    """Show at least as many decimals as value has (3 or more), so setting it does not round it."""
    from decimal import Decimal, InvalidOperation
    try:
        exponent = Decimal(repr(float(value))).as_tuple().exponent
    except (InvalidOperation, ValueError, TypeError):
        return
    if isinstance(exponent, int) and -exponent > spin_box.decimals():
        spin_box.setDecimals(min(MAX_DECIMALS, -exponent))
AUTO = object()  # the value of an auto option that is not set (OptionForm leaves it out of values())


class _AutoNumber:
    """
    A spin box for an auto option: one step below its range means 'auto' (shown as text). Stepping up out of auto
    starts at `start`, not at the bottom of the range.
    """

    def _setup_auto(self, sentinel, start, text: str) -> None:
        self.sentinel, self.start = sentinel, start
        self.setMinimum(sentinel)
        self.setSpecialValueText(text)

    def is_auto(self) -> bool:
        return abs(self.value() - self.sentinel) < 1e-9

    def stepBy(self, steps: int) -> None:  # noqa: N802
        if self.is_auto() and steps > 0 and self.start is not None:
            self.setValue(self.start)
            return
        super().stepBy(steps)


class AutoSpinBox(_AutoNumber, QSpinBox):
    pass


class AutoDoubleSpinBox(_AutoNumber, QDoubleSpinBox):
    pass
TILE_TITLE_PT = 11.5  # QLabel#tileTitle in the theme


class ToggleSwitch(QAbstractButton):
    """An on/off switch (a checkable button) with a sliding knob."""

    def __init__(self, parent: Optional[QWidget] = None, checked: bool = False):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self._pos = 1.0 if checked else 0.0
        self._animation = QPropertyAnimation(self, b'knob', self)
        self._animation.setDuration(120)
        self._animation.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._animate)

    def sizeHint(self) -> QSize:
        return QSize(40, 22)

    def _get_knob(self) -> float:
        return self._pos

    def _set_knob(self, value: float) -> None:
        self._pos = value
        self.update()

    knob = Property(float, _get_knob, _set_knob)

    def _animate(self, checked: bool) -> None:
        self._animation.stop()
        self._animation.setEndValue(1.0 if checked else 0.0)
        self._animation.start()

    def setChecked(self, checked: bool) -> None:  # noqa: N802 (Qt name)
        super().setChecked(checked)
        if not self.signalsBlocked():
            return
        self._pos = 1.0 if checked else 0.0  # no toggled signal, so no animation: jump
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = 40, 22
        x0, y0 = (self.width() - w) / 2, (self.height() - h) / 2
        off, on = QColor(theme.TOGGLE_OFF), QColor(theme.ACCENT)
        t = self._pos
        track = QColor(int(off.red() + (on.red() - off.red()) * t), int(off.green() + (on.green() - off.green()) * t),
                       int(off.blue() + (on.blue() - off.blue()) * t))
        if not self.isEnabled():
            track.setAlpha(110)
        p.setPen(Qt.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(x0, y0, w, h), h / 2, h / 2)
        p.setBrush(QColor('white'))
        d = h - 6
        p.drawEllipse(QRectF(x0 + 3 + (w - d - 6) * t, y0 + 3, d, d))


class LineHandle(QSplitterHandle):
    """
    A splitter handle drawn as a thin line; blue and wider on hover or drag. With a handle width of 1, Qt grabs a few
    pixels on each side of the line too (its contents margins, over the neighbours) and masks the painting to the
    line: the mask is lifted while the handle is active.
    """

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self.setAttribute(Qt.WA_Hover)
        self._active = False
        self._dragging = False

    def _set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            self._apply_mask()
            self.update()

    def _apply_mask(self) -> None:
        from PySide6.QtGui import QRegion
        self.setMask(QRegion(self.rect() if self._active else self.contentsRect()))

    def enterEvent(self, event) -> None:  # noqa: N802
        self._set_active(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_active(self._dragging)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._dragging = True
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._dragging = False
        self._set_active(self.underMouse())
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)  # (sets the margins and the mask)
        self._apply_mask()
        self.raise_()  # the grab area lies over the neighbours

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        line = self.contentsRect()  # the line itself, between the grab margins
        if self._active:
            painter.fillRect(self.rect(), QColor(theme.ACCENT))
        else:
            painter.fillRect(line, QColor(theme.BORDER))
        painter.end()


class LineSplitter(QSplitter):
    """A QSplitter whose handles are thin lines (LineHandle)."""
    resized = Signal()  # after the splitter has divided its new size between its widgets

    def __init__(self, orientation, parent: Optional[QWidget] = None):
        super().__init__(orientation, parent)
        self.setHandleWidth(1)
        self.setChildrenCollapsible(False)

    def createHandle(self) -> QSplitterHandle:  # noqa: N802
        return LineHandle(self.orientation(), self)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.resized.emit()


class Tile(QPushButton):
    backgroundRequested = Signal(str)  # 'edit' (or choose a picture) or 'remove'

    """
    A large checkable button with a title and an optional description; used for modes, features and styles.
    Extra widgets (e.g. a ToggleSwitch) can be added to its bottom row with add_corner_widget. It can show a
    background picture (set_background; gui.tile_background), with a right-click menu for it
    (enable_background_menu: backgroundRequested 'edit' or 'remove').
    """

    def __init__(self, title: str, description: str = '', parent: Optional[QWidget] = None,
                 size: QSize = QSize(150, 84)):
        super().__init__(parent)
        self.setObjectName('tile')
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.base_size = QSize(size)
        self.setMinimumSize(size)  # a grid FlowLayout makes it larger in a large window
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)  # (a button's height is fixed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 12, 10)
        layout.setSpacing(2)
        self._full_title = title
        self.title_label = QLabel(title)
        self.title_label.setObjectName('tileTitle')
        self.title_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        layout.addWidget(self.title_label)
        self.description_label = QLabel(description)
        self.description_label.setObjectName('tileDescription')
        self.description_label.setWordWrap(True)
        self.description_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.description_label.setVisible(bool(description))
        layout.addWidget(self.description_label)
        layout.addStretch(1)
        self.bottom = QHBoxLayout()
        self.bottom.addStretch(1)
        layout.addLayout(self.bottom)
        self._background_image = None
        self._background: Optional[dict] = None
        self.background_saved = False  # it has a picture (shown or not, see the General settings)
        self.frame_width = 1  # the border's width (a picture goes inside it)

    def set_title(self, title: str) -> None:
        self._full_title = title
        self._elide_title()

    def _elide_title(self) -> None:
        width = self.width() - 26
        metrics = self.title_label.fontMetrics()
        self.title_label.setText(metrics.elidedText(self._full_title, Qt.ElideRight, max(width, 20)))

    def title(self) -> str:
        return self._full_title

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.base_size)

    def showEvent(self, event) -> None:  # noqa: N802 (the font is known once the style sheet applies)
        super().showEvent(event)
        self._elide_title()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # the title grows a little with the tile
        scale = min(self.width() / self.base_size.width(), self.height() / self.base_size.height())
        points = TILE_TITLE_PT * min(1 + (scale - 1) * 0.6, 1.3)
        if abs(points - getattr(self, '_title_points', TILE_TITLE_PT)) > 0.05:
            self._title_points = points
            self.title_label.setStyleSheet(f"font-size: {points:.1f}pt;")
        self._elide_title()

    def add_corner_widget(self, widget: QWidget) -> None:
        self.bottom.addWidget(widget)

    # ------------------------------------------------------------ background picture

    def set_background(self, image, background: Optional[dict]) -> None:
        """A picture behind the tile's text and switch (a QImage and its placement); None: none."""
        self._background_image = image if background else None
        self._background = background if image is not None else None
        self.update()

    def has_background(self) -> bool:
        """Whether a picture is shown (background_saved: whether there is one)."""
        return self._background is not None

    def enable_background_menu(self) -> None:
        """A right-click menu to upload, edit or remove the background picture."""
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._background_menu)

    def add_background_actions(self, menu: QMenu) -> None:
        if self.background_saved:
            menu.addAction('Edit background…', lambda: self.backgroundRequested.emit('edit'))
            menu.addAction('Remove background', lambda: self.backgroundRequested.emit('remove'))
        else:
            menu.addAction('Upload background…', lambda: self.backgroundRequested.emit('edit'))

    def _background_menu(self, pos) -> None:
        menu = QMenu(self)
        self.add_background_actions(menu)
        menu.exec(self.mapToGlobal(pos))

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)  # the tile itself; its labels and switch are painted after this
        if self._background is None:
            return
        from gui.tile_background import TILE_RADIUS, paint
        # inside the border, so the selection (or the border tile's own color) stays visible
        inset = max(self.frame_width, 2 if self.isChecked() else 1)
        rect = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        painter = QPainter(self)
        paint(painter, rect, self._background_image, self._background,
              dimmed=self.property('off') is True or not self.isEnabled(), radius=max(TILE_RADIUS - inset, 2))
        painter.end()

    def set_off(self, off: bool) -> None:
        """Show the tile as switched off (grey), see the theme."""
        if self.property('off') == off:
            return
        self.setProperty('off', off)
        for widget in (self, self.title_label):
            widget.style().unpolish(widget)
            widget.style().polish(widget)
        self.update()


class ColorButton(QPushButton):
    """Shows an RGB color ([R, G, B]) and picks a new one."""
    colorChanged = Signal(list)

    def __init__(self, color: list[int], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedSize(54, 28)
        self.setCursor(Qt.PointingHandCursor)
        self._color = list(color)
        self._update_style()
        self.clicked.connect(self._pick)

    def color(self) -> list[int]:
        return list(self._color)

    def set_color(self, color: list[int]) -> None:
        self._color = list(color)
        self._update_style()

    def _update_style(self) -> None:
        r, g, b = self._color
        self.setStyleSheet(f"QPushButton {{ background: rgb({r},{g},{b}); border: 1px solid {theme.BORDER_HOVER};"
                           f" border-radius: 7px; }}")
        self.setToolTip(f"RGB {r}, {g}, {b}")

    def _pick(self) -> None:
        color = QColorDialog.getColor(QColor(*self._color), self.window(), 'Pick a color')
        if color.isValid():
            self.set_color([color.red(), color.green(), color.blue()])
            self.colorChanged.emit(self.color())


class PathEdit(QWidget):
    """A line edit with a browse button, for a file or folder (kind 'path'), a folder ('dir') or a file ('file')."""
    textChanged = Signal(str)

    def __init__(self, kind: str, text: str = '', parent: Optional[QWidget] = None, file_filter: str = '',
                 start_dir: str = ''):
        super().__init__(parent)
        self.kind = kind
        self.file_filter = file_filter
        self.start_dir = start_dir
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.edit = QLineEdit(text)
        self.edit.textChanged.connect(self.textChanged)
        layout.addWidget(self.edit, 1)
        browse = QPushButton('Folder…' if kind == 'dir' else 'File…')
        browse.clicked.connect(lambda: self._browse(folder=kind == 'dir'))
        layout.addWidget(browse)
        if kind == 'path':
            folder = QPushButton('Folder…')
            folder.clicked.connect(lambda: self._browse(folder=True))
            layout.addWidget(folder)

    def text(self) -> str:
        return self.edit.text()

    def set_text(self, text: str) -> None:
        self.edit.setText(text)

    def _browse(self, folder: bool) -> None:
        if folder:
            path = QFileDialog.getExistingDirectory(self.window(), 'Choose a folder', self.edit.text())
        else:
            start = self.edit.text() or self.start_dir
            path, _ = QFileDialog.getOpenFileName(self.window(), 'Choose a file', start, self.file_filter)
        if path:
            self.edit.setText(path)


class MultiChoiceButton(QPushButton):
    """
    Shows the chosen values (by their text) and opens a popup with a checkbox per choice. Values that are chosen
    but not available (any more) are listed too, so they can be unchecked.
    """
    valueChanged = Signal(list)

    def __init__(self, choices: list[str], texts: Optional[dict[str, str]] = None, title: str = '',
                 empty_hint: str = '', parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.choices = list(choices)
        self.texts = dict(texts or {})
        self.title = title
        self.empty_hint = empty_hint
        self._value: list[str] = []
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet('text-align: left;')
        self.clicked.connect(self._popup)
        self._update()

    def text_of(self, value: str) -> str:
        return self.texts.get(value) or value

    def value(self) -> list[str]:
        return list(self._value)

    def set_value(self, value: list[str]) -> None:
        self._value = [str(v) for v in (value or [])]
        self._update()

    def _update(self) -> None:
        shown = [self.text_of(v) + ('' if v in self.choices else ' (not available)') for v in self._value]
        self.setText(', '.join(shown) if shown else 'None')
        if not self.choices and not self._value:
            self.setEnabled(False)
            self.setToolTip(self.empty_hint)
        else:
            self.setEnabled(True)

    def _popup(self) -> None:
        menu = QMenu(self)
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        if self.title:
            title = QLabel(self.title)
            title.setObjectName('muted')
            title.setWordWrap(True)
            layout.addWidget(title)
        options = self.choices + [v for v in self._value if v not in self.choices]
        for option in options:
            box = QCheckBox(self.text_of(option) + ('' if option in self.choices else ' (not available)'))
            box.setChecked(option in self._value)
            box.toggled.connect(lambda on, option=option: self._toggle(option, on))
            layout.addWidget(box)
        action = QWidgetAction(menu)
        action.setDefaultWidget(holder)
        menu.addAction(action)
        menu.exec(self.mapToGlobal(self.rect().bottomLeft()))

    def _toggle(self, option: str, on: bool) -> None:
        if on and option not in self._value:
            self._value.append(option)
        elif not on and option in self._value:
            self._value.remove(option)
        self._value.sort(key=lambda v: (v not in self.choices, self.text_of(v).casefold()))
        self._update()
        self.valueChanged.emit(self.value())


class InvalidValue(str):
    """What a form field gives when its text cannot be read (e.g. invalid YAML); the text is the reason."""


def parse_mapping(text: str) -> Any:
    """'a: b, c: d' -> {'a': 'b', 'c': 'd'}; InvalidValue when a part has no ':'."""
    out = {}
    for part in text.split(','):
        if not part.strip():
            continue
        key, sep, value = part.partition(':')
        if not sep or not key.strip() or not value.strip():
            return InvalidValue(f"'{part.strip()}' is not 'name: new name'")
        out[key.strip()] = value.strip()
    return out


def parse_yaml(text: str) -> Any:
    try:
        return yaml.safe_load(text) if text.strip() else []
    except yaml.YAMLError as e:
        return InvalidValue(f"not valid YAML ({str(e).splitlines()[0]})")


class OptionForm(QWidget):
    """
    A form for a list of OptionSpecs. values() gives the current values; valuesChanged is emitted on every edit
    (with the key that changed).
    """
    valuesChanged = Signal(str)

    def __init__(self, specs: list[OptionSpec], values: Optional[dict[str, Any]] = None,
                 parent: Optional[QWidget] = None, choice_texts: Optional[dict[str, dict[str, str]]] = None,
                 empty_hints: Optional[dict[str, str]] = None, file_filters: Optional[dict[str, str]] = None,
                 start_dirs: Optional[dict[str, str]] = None):
        """
        choice_texts: per key, the text shown for a choice (kinds choice and multichoice); empty_hints: per
        multichoice key, the tooltip when there is nothing to choose.
        """
        super().__init__(parent)
        self.specs = list(specs)
        self.choice_texts = choice_texts or {}
        self.empty_hints = empty_hints or {}
        self.file_filters = file_filters or {}  # per file key, e.g. 'ONNX models (*.onnx)'
        self.start_dirs = start_dirs or {}
        self._getters: dict[str, Any] = {}
        self._setters: dict[str, Any] = {}
        self.widgets: dict[str, QWidget] = {}
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(9)
        layout.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        for spec in self.specs:
            widget = self._make(spec)
            if not widget.toolTip():
                widget.setToolTip(spec.description)
            label = QLabel(spec.label)
            label.setToolTip(spec.description)
            layout.addRow(label, widget)
            self.widgets[spec.key] = widget
        self.set_values(values or {})

    def _changed(self, key: str):
        return lambda *_: self.valuesChanged.emit(key)

    def _make(self, spec: OptionSpec) -> QWidget:
        key, kind = spec.key, spec.kind
        if spec.auto:
            return self._make_auto(spec)
        if kind == 'bool':
            w = ToggleSwitch()
            w.toggled.connect(self._changed(key))
            self._getters[key], self._setters[key] = w.isChecked, lambda v, w=w: w.setChecked(bool(v))
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(w)
            row.addStretch(1)
            return holder
        if kind == 'int':
            w = QSpinBox()
            w.setRange(int(spec.minimum) if spec.minimum is not None else -INT_LIMIT,
                       int(spec.maximum) if spec.maximum is not None else INT_LIMIT)
            w.valueChanged.connect(self._changed(key))
            self._getters[key], self._setters[key] = w.value, lambda v, w=w: w.setValue(int(v))
            return w
        if kind == 'float':
            w = QDoubleSpinBox()
            w.setDecimals(3)
            w.setSingleStep(0.05)
            w.setRange(float(spec.minimum) if spec.minimum is not None else -1e9,
                       float(spec.maximum) if spec.maximum is not None else 1e9)
            w.valueChanged.connect(self._changed(key))
            self._getters[key] = w.value
            self._setters[key] = lambda v, w=w: (fit_decimals(w, float(v)), w.setValue(float(v)))
            return w
        if kind == 'multichoice':
            w = MultiChoiceButton(list(spec.choices), self.choice_texts.get(key), title=spec.description,
                                  empty_hint=self.empty_hints.get(key, ''))
            w.valueChanged.connect(self._changed(key))
            self._getters[key], self._setters[key] = w.value, w.set_value
            return w
        if kind == 'choice':
            w = QComboBox()
            texts = self.choice_texts.get(key, {})
            w.addItems([texts.get(c, str(c)) for c in spec.choices])
            w.currentIndexChanged.connect(self._changed(key))
            self._getters[key] = lambda w=w, spec=spec: spec.choices[w.currentIndex()]
            self._setters[key] = lambda v, w=w, spec=spec: w.setCurrentIndex(
                spec.choices.index(v) if v in spec.choices else 0)
            return w
        if kind == 'color':
            w = ColorButton(spec.default)
            w.colorChanged.connect(self._changed(key))
            self._getters[key], self._setters[key] = w.color, w.set_color
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(w)
            row.addStretch(1)
            return holder
        if kind == 'list':
            w = QLineEdit()
            w.setPlaceholderText('comma separated')
            w.textChanged.connect(self._changed(key))
            self._getters[key] = lambda w=w: [p.strip() for p in w.text().split(',') if p.strip()]
            self._setters[key] = lambda v, w=w: w.setText(', '.join(str(x) for x in (v or [])))
            return w
        if kind == 'device':
            w = QComboBox()
            w.setEditable(True)
            w.addItems(['cpu', 'cuda', 'cuda:1'])
            w.currentTextChanged.connect(self._changed(key))
            self._getters[key], self._setters[key] = w.currentText, lambda v, w=w: w.setCurrentText(str(v))
            return w
        if kind == 'mapping':
            w = QLineEdit()
            w.setPlaceholderText('name: new name, …')
            w.textChanged.connect(self._changed(key))
            self._getters[key] = lambda w=w: parse_mapping(w.text())
            self._setters[key] = lambda v, w=w: w.setText(', '.join(f'{k}: {x}' for k, x in (v or {}).items()))
            return w
        if kind == 'yaml':
            w = QLineEdit()
            w.textChanged.connect(self._changed(key))
            self._getters[key] = lambda w=w: parse_yaml(w.text())
            self._setters[key] = lambda v, w=w: w.setText(
                yaml.safe_dump(v, default_flow_style=True, width=100000).strip())
            return w
        if kind in ('path', 'dir', 'file'):
            w = PathEdit(kind, file_filter=self.file_filters.get(key, ''), start_dir=self.start_dirs.get(key, ''))
            w.textChanged.connect(self._changed(key))
            self._getters[key], self._setters[key] = w.text, lambda v, w=w: w.set_text(str(v))
            return w
        w = QLineEdit()  # str
        w.textChanged.connect(self._changed(key))
        self._getters[key], self._setters[key] = w.text, lambda v, w=w: w.setText(str(v))
        return w

    def _make_auto(self, spec: OptionSpec) -> QWidget:
        """A field for an auto option (spec.auto): its getter gives AUTO while it is not set."""
        key, kind, text = spec.key, spec.kind, auto_text(spec)
        if kind in ('choice', 'bool'):
            choices = list(spec.choices) if kind == 'choice' else [True, False]
            texts = self.choice_texts.get(key, {}) if kind == 'choice' else {True: 'On', False: 'Off'}
            w = QComboBox()
            w.addItems([text] + [texts.get(c, str(c)) for c in choices])
            w.currentIndexChanged.connect(self._changed(key))
            self._getters[key] = lambda w=w: AUTO if w.currentIndex() == 0 else choices[w.currentIndex() - 1]
            self._setters[key] = lambda v, w=w: w.setCurrentIndex(choices.index(v) + 1 if v in choices else 0)
            return w
        if kind == 'str':
            w = QLineEdit()
            w.setPlaceholderText(text)
            w.textChanged.connect(self._changed(key))
            self._getters[key] = lambda w=w: w.text() if w.text() else AUTO
            self._setters[key] = lambda v, w=w: w.setText('' if v is AUTO else str(v))
            return w
        # int or float
        if kind == 'int':
            w = AutoSpinBox()
            low = int(spec.minimum) if spec.minimum is not None else -INT_LIMIT + 1
            w.setMaximum(int(spec.maximum) if spec.maximum is not None else INT_LIMIT)
            w._setup_auto(low - 1, int(spec.default) if spec.default is not None else None, text)
            number = int
        else:
            w = AutoDoubleSpinBox()
            w.setDecimals(3)
            w.setSingleStep(0.05)
            low = float(spec.minimum) if spec.minimum is not None else -1e9
            w.setMaximum(float(spec.maximum) if spec.maximum is not None else 1e9)
            w._setup_auto(round(low - 0.05, 3), float(spec.default) if spec.default is not None else None, text)
            number = float
        reset = QToolButton()
        reset.setText('↺')
        reset.setAutoRaise(True)
        reset.setToolTip(f"Back to {text}")
        reset.clicked.connect(lambda: w.setValue(w.sentinel))

        def changed(*_):
            reset.setVisible(not w.is_auto())
            self.valuesChanged.emit(key)
        w.valueChanged.connect(changed)
        self._getters[key] = lambda: AUTO if w.is_auto() else number(w.value())

        def set_value(v):
            if v is not AUTO and number is float:
                fit_decimals(w, float(v))
            w.setValue(w.sentinel if v is AUTO else number(v))
            reset.setVisible(not w.is_auto())
        self._setters[key] = set_value
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(w, 1)
        row.addWidget(reset)
        holder.setToolTip(spec.description)
        return holder

    def values(self) -> dict[str, Any]:
        """The values; auto options that are not set are left out."""
        values = {key: getter() for key, getter in self._getters.items()}
        return {key: value for key, value in values.items() if value is not AUTO}

    def set_values(self, values: dict[str, Any]) -> None:
        """Set the shown values (missing keys get their default) without emitting valuesChanged."""
        self.blockSignals(True)
        try:
            for spec in self.specs:
                value = values.get(spec.key, AUTO if spec.auto else copy.deepcopy(spec.default))
                widget = self.widgets[spec.key]
                for child in [widget, *widget.findChildren(QWidget)]:
                    child.blockSignals(True)
                try:
                    try:
                        self._setters[spec.key](value)
                    except (TypeError, ValueError, AttributeError):  # a saved value of the wrong type: the default
                        try:
                            self._setters[spec.key](AUTO if spec.auto else copy.deepcopy(spec.default))
                        except (TypeError, ValueError, AttributeError):
                            pass  # no usable default either: the widget keeps its own
                finally:
                    for child in [widget, *widget.findChildren(QWidget)]:
                        child.blockSignals(False)
        finally:
            self.blockSignals(False)
