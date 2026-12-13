"""
A layout that places widgets in rows and wraps to the next row when a row is full (like text).

With item_size it is a grid of equal tiles that grows with the space. The smallest tile size grows with the
width (from item_size at about four columns' width, up to max_scale times item_size); as many columns as fit
(no more than there are tiles) share the row; their height grows along, up to max_height_scale.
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

    GROWTH = 0.5  # how fast tiles grow with the width beyond the reference width

    def grid_item_size(self, width: int) -> QSize:
        """The size of each tile in grid mode, for the given width of the layout."""
        base, spacing = self.item_size, self._spacing
        reference = 4 * (base.width() + spacing)
        grow = min(max(1.0, 1 + (width - reference) / reference * self.GROWTH), self.max_scale)
        smallest = int(base.width() * grow)
        visible = sum(1 for item in self._items if item.widget() is None or not item.widget().isHidden())
        columns = max(1, min((width + spacing) // (smallest + spacing), max(visible, 1)))
        item_width = (width - (columns - 1) * spacing) // columns
        item_width = max(base.width(), min(item_width, int(base.width() * self.max_scale)))
        scale = item_width / base.width()
        return QSize(item_width, int(base.height() * min(scale, self.max_height_scale)))

    def _do_layout(self, rect: QRect, apply: bool) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        grid = self.grid_item_size(area.width()) if self.item_size is not None else None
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
