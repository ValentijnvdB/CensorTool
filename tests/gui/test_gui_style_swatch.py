"""The style pictures on the feature and style tiles (gui/style_swatch.py), with custom style icons."""
import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.style_swatch import SIZE, custom_icon, swatch  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[2] / 'docs' / 'examples' / 'custom_censor_style'


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def middle(pixmap) -> QColor:
    image = pixmap.toImage()
    return image.pixelColor(image.width() // 2, image.height() // 2)


def test_every_style_has_a_picture(app):
    for style in ('blur', 'pixel', 'bar', 'ai_remove', 'debug', 'custom, anything'):
        pixmap = swatch(style, scale=1)
        assert (pixmap.width(), pixmap.height()) == SIZE and not pixmap.isNull()


def test_the_bar_shows_its_color(app):
    assert middle(swatch('bar', {'color': [200, 10, 10]}, scale=1)).name() == '#c80a0a'


def test_the_example_style_has_an_icon(app):
    icon = custom_icon(EXAMPLE, 'frosted_glass')
    assert icon is not None and icon.name == 'icon.svg'
    assert middle(swatch('custom, frosted_glass', icon=icon)) != middle(swatch('custom, frosted_glass'))


def test_a_png_icon_and_a_broken_one(app, tmp_path):
    (tmp_path / 'red').mkdir()
    image = QImage(100, 20, QImage.Format_RGB32)  # another shape: cropped to the swatch's
    image.fill(QColor('#ff0000'))
    painter = QPainter(image)
    painter.fillRect(0, 0, 20, 20, QColor('#0000ff'))  # cut off at the sides
    painter.end()
    image.save(str(tmp_path / 'red' / 'icon.png'))
    icon = custom_icon(tmp_path, 'red')
    assert middle(swatch('custom, red', icon=icon)).name() == '#ff0000'
    assert custom_icon(tmp_path, 'missing') is None

    (tmp_path / 'broken').mkdir()
    (tmp_path / 'broken' / 'icon.png').write_text('not an image')
    broken = swatch('custom, broken', icon=custom_icon(tmp_path, 'broken'))
    assert middle(broken) == middle(swatch('custom, broken'))  # its letter instead
