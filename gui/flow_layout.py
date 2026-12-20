"""
A layout that places widgets in rows and wraps to the next row when a row is full (like text).

With item_size it is a grid of equal tiles. With a scale (set by the window, see CensorConfigWindow._fit_tiles),
the tiles are item_size times scale: as many columns as fit (no more than there are tiles), stretched a little to
fill the row; height_factor makes them taller still (only taller, e.g. when the window has height to spare).
Without one, the tiles share the row (no more columns than tiles), up to max_scale times as wide,
their height growing along up to max_height_scale.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QLayout, QLayoutItem, QWidget


class FlowLayout(QLayout):
    def __init__(self, parent: Optional[QWidget] = None, spacing: int = 10, item_size: Optional[QSize] = None,
                 max_scale: float = 1.6, max_height_scale: float = 1.3):
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing
        self.item_size = item_size
        self.max_scale = max_scale
        self.max_height_scale = max_height_scale
        self.scale: Optional[float] = None
        self.height_factor = 1.0  # with a scale: the tiles' height is item_size's times scale times this
        self.max_item_height: Optional[int] = None  # with a scale: the tiles are never taller than this
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 (Qt names)
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def clear(self) -> None:
        """Remove every widget from the layout (the widgets are hidden, not deleted)."""
        while self._items:
            item = self._items.pop()
            if item.widget() is not None:
                item.widget().hide()

    def expandingDirections(self) -> Qt.Orientations:  # noqa: N802
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize(self.item_size) if self.item_size is not None else QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(), margins.top() + margins.bottom())

    FILL_STRETCH = 1.15  # with a scale: how much wider than item_size * scale a tile may get to fill its row

    def visible_count(self) -> int:
        return sum(1 for item in self._items if item.widget() is None or not item.widget().isHidden())

    def grid_item_size(self, width: int, scale: Optional[float] = None,
                       height_factor: Optional[float] = None) -> tuple[QSize, int]:
        """The size of each tile in grid mode and the number of columns, for a width of the layout."""
        base, spacing = self.item_size, self._spacing
        scale = self.scale if scale is None else scale
        height_factor = self.height_factor if height_factor is None else height_factor
        smallest = int(base.width() * (scale or 1.0))
        columns = max(1, min((width + spacing) // (smallest + spacing), max(self.visible_count(), 1)))
        item_width = (width - (columns - 1) * spacing) // columns
        if scale:
            item_width = max(smallest, min(item_width, int(smallest * self.FILL_STRETCH)))
            height = int(base.height() * scale * height_factor)
            if self.max_item_height is not None:
                height = min(height, self.max_item_height)
            return QSize(item_width, height), columns
        item_width = max(base.width(), min(item_width, int(base.width() * self.max_scale)))
        grow = item_width / base.width()
        return QSize(item_width, int(base.height() * min(grow, self.max_height_scale))), columns

    def grid_height(self, width: int, scale: float, height_factor: Optional[float] = None) -> int:
        """The height the grid needs for a width at a scale (to find the scale at which everything fits)."""
        count = self.visible_count()
        if count == 0:
            return 0
        size, columns = self.grid_item_size(width, scale, height_factor)
        rows = -(-count // columns)
        return rows * size.height() + (rows - 1) * self._spacing

    def _do_layout(self, rect: QRect, apply: bool) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        grid = self.grid_item_size(area.width())[0] if self.item_size is not None else None
        x, y, row_height = area.x(), area.y(), 0
        for item in self._items:
            if item.widget() is not None and item.widget().isHidden():
                continue
            hint = grid if grid is not None else item.sizeHint()
            if x + hint.width() > area.right() + 1 and row_height > 0:
                x = area.x()
                y += row_height + self._spacing
                row_height = 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            row_height = max(row_height, hint.height())
        return y + row_height - rect.y() + margins.bottom()
