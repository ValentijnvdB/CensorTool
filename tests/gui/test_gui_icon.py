"""The app icon (gui.icon), offscreen. Skipped without PySide6."""
import os

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PySide6')

from PySide6.QtCore import QSize  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import constants  # noqa: E402
from gui import icon as gui_icon  # noqa: E402

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" fill="{}"/></svg>'


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def svgs(tmp_path, monkeypatch):
    small, large = tmp_path / 'small.svg', tmp_path / 'large.svg'
    small.write_text(SVG.format('#ff0000'))
    large.write_text(SVG.format('#0000ff'))
    monkeypatch.setattr(constants, 'app_icon_small', small)
    monkeypatch.setattr(constants, 'app_icon', large)
    return small, large


def center_color(icon, size):
    image = icon.pixmap(QSize(size, size)).toImage()
    return QColor(image.pixel(image.width() // 2, image.height() // 2)).name()


def test_small_sizes_use_the_small_svg_and_large_sizes_the_large_one(app, svgs):
    icon = gui_icon.app_icon()
    sizes = {s.width() for s in icon.availableSizes()}
    assert sizes == set(gui_icon.SMALL_SIZES) | set(gui_icon.LARGE_SIZES)
    assert center_color(icon, 16) == '#ff0000'
    assert center_color(icon, 64) == '#ff0000'
    assert center_color(icon, 128) == '#0000ff'
    assert center_color(icon, 256) == '#0000ff'


def test_missing_svgs_give_an_empty_icon(app, tmp_path, monkeypatch):
    monkeypatch.setattr(constants, 'app_icon_small', tmp_path / 'missing_small.svg')
    monkeypatch.setattr(constants, 'app_icon', tmp_path / 'missing.svg')
    assert gui_icon.app_icon().isNull()


def test_shipped_svgs_are_valid(app):
    from PySide6.QtSvg import QSvgRenderer
    for path in (constants.app_icon_small, constants.app_icon):
        assert QSvgRenderer(str(path)).isValid(), path
