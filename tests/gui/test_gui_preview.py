"""The preview: its pictures (gui/model/preview.py) and its panel in the censor config window."""
import os

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from gui.model import paths  # noqa: E402
from gui.model.preview import PreviewPictures  # noqa: E402
from gui.model.state import GuiState  # noqa: E402


def _picture(path, content=b'x'):
    path.write_bytes(content)
    return path


def test_pictures_are_copied_once_and_remembered(tmp_path):
    a = _picture(tmp_path / 'a.JPG', b'one')
    same = _picture(tmp_path / 'same.png', b'one')
    text = _picture(tmp_path / 'notes.txt', b'two')
    pictures = PreviewPictures('test')
    added, problems = pictures.add([a, same, text, tmp_path / 'missing.jpg'])
    assert len(added) == 1 and len(problems) == 3
    copy = pictures.pictures[0]
    assert copy.path.parent == paths.preview_dir('test') and copy.path.suffix == '.jpg' and copy.name == 'a.JPG'
    assert copy.path.read_bytes() == b'one'
    assert [p.name for p in PreviewPictures('test').pictures] == ['a.JPG']  # remembered
    copy.path.unlink()
    assert PreviewPictures('test').pictures == []  # a copy that is gone is dropped
    b = PreviewPictures('test')
    key = b.add([_picture(tmp_path / 'b.png', b'three')])[0][0]
    b.remove(key)
    assert not any(paths.preview_dir('test').glob('*.png')) and PreviewPictures('test').pictures == []


def test_preview_state_is_read_safely():
    state = GuiState.from_dict({'preview_docked': False, 'preview_width': 99999})
    assert state.preview_docked is False and state.preview_width == 1400
    state = GuiState.from_dict({'preview_docked': 'yes', 'preview_width': True})
    assert state.preview_docked is True and state.preview_width == 440


def test_the_grid_shows_the_pictures_as_large_as_possible():
    from gui.preview_panel import CAPTION_HEIGHT, GRID_GAP, GRID_MIN_WIDTH, grid_layout
    assert grid_layout(1, 4 / 3, 400, 900)[0] == 1
    columns, width, height = grid_layout(4, 4 / 3, 400, 900)  # tall and narrow: one column
    assert columns == 1 and width == 400 and height < 900 / 4 + 1
    columns, width, height = grid_layout(4, 4 / 3, 1200, 600)  # wide: 2 x 2 fills it best
    assert columns == 2 and width == (1200 - GRID_GAP) / 2 and height == (600 - GRID_GAP) / 2
    columns, width, height = grid_layout(4, 4 / 3, 1600, 300)  # very wide: one row
    assert columns == 4
    columns, width, height = grid_layout(30, 4 / 3, 600, 400)  # too many: smallest cells, and it scrolls
    assert width >= GRID_MIN_WIDTH and columns == 4
    rows = -(-30 // columns)
    assert rows * height > 400 and height == width / (4 / 3) + CAPTION_HEIGHT


# ---------------------------------------------------------------- Qt

pytest.importorskip('PySide6')


@pytest.fixture(scope='module')
def app_qt():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def profile(configs_dir):
    folder = configs_dir / 'test'
    folder.mkdir()
    (folder / 'pipeline.yml').write_text('backend: python\nmodels: []\n')
    (folder / 'config.yml').write_text('{}\n')
    (folder / 'censor_config.yml').write_text('features_to_censor: [face]\n')
    return 'test'


@pytest.fixture
def fake_client(monkeypatch):
    """The preview client never starts a process: render() records what was asked."""
    from gui import preview_client
    asked = []

    def render(self, pictures):
        asked.append([key for key, _path in pictures])
        self._set_busy(True)

    monkeypatch.setattr(preview_client.PreviewClient, 'render', render)
    monkeypatch.setattr(preview_client.PreviewClient, 'start', lambda self: None)
    return asked


def _settle():
    from PySide6.QtCore import QEventLoop, QTimer
    for _ in range(4):
        loop = QEventLoop()
        QTimer.singleShot(20, loop.quit)
        loop.exec()


def _wait(condition, timeout=5.0):
    import time
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        _settle()


@pytest.fixture
def window(app_qt, profile, configs_dir, tmp_path):
    from gui.censor_window import CensorConfigWindow
    from gui.model import cache
    from gui.session import open_session
    cache.store_labels(profile, configs_dir / profile / 'pipeline.yml',
                       cache.LabelInfo(['BODY', 'eyes', 'face', 'nipple_exposed'], ['BODY']))
    session, _ = open_session(profile)
    saved = []
    w = CensorConfigWindow(session, GuiState(), lambda: saved.append(True))
    w.resize(1400, 800)
    w.show()
    yield w
    w.close()


def _rendered(image=True, detections=()):
    from PySide6.QtGui import QImage
    from gui.preview_client import Rendered
    picture = QImage(40, 30, QImage.Format_RGB32) if image else None
    return Rendered(picture, 40, 30, list(detections))


def test_preview_docks_pops_out_and_comes_back(window, fake_client, tmp_path):
    w = window
    w.preview_button.setChecked(True)
    _settle()
    p = w.preview
    assert w.splitter.indexOf(p) == 0 and w.preview_window is None
    p.add_pictures([_picture(tmp_path / 'a.jpg', b'a'), _picture(tmp_path / 'b.jpg', b'b')])
    _wait(lambda: fake_client)
    assert len(fake_client[-1]) == 2
    p.popRequested.emit()
    assert w.preview_window is not None and w.splitter.indexOf(p) < 0 and w.state.preview_docked is False
    w.preview_window.close()  # closing its window docks it again
    _settle()
    assert w.preview_window is None and w.splitter.indexOf(p) == 0 and w.state.preview_docked is True
    p.popRequested.emit()
    w.preview_button.setChecked(False)  # closing the preview while it is popped out: gone, not docked
    _settle()
    assert w.preview_window is None and not p.isVisible() and not p.active


def test_edits_render_again_unless_paused(window, fake_client, tmp_path):
    w = window
    w.preview_button.setChecked(True)
    p = w.preview
    p.add_pictures([_picture(tmp_path / 'a.jpg')])
    _wait(lambda: fake_client)
    p.client._set_busy(False)
    count = len(fake_client)
    w.config.features['face'].enabled = not w.config.features['face'].enabled
    w._changed()
    _wait(lambda: len(fake_client) > count)
    p.client._set_busy(False)
    p.pause_switch.setChecked(True)
    count = len(fake_client)
    w._changed()
    _settle()
    _settle()
    assert len(fake_client) == count
    p.pause_switch.setChecked(False)  # the latest settings
    _wait(lambda: len(fake_client) > count)


def test_never_uncensored_and_clicking_an_area_selects_its_feature(window, fake_client, tmp_path):
    from PySide6.QtCore import QPointF
    w = window
    w.config.features['face'].enabled = True
    w.config.features['eyes'].enabled = False
    w.preview_button.setChecked(True)
    p = w.preview
    p.add_pictures([_picture(tmp_path / 'a.jpg')])
    key = p.pictures.keys()[0]
    view = p.views[key]
    assert view._placeholder() == 'Censoring…' and view._censored is None
    detections = [{'label': 'face', 'score': 0.9, 'box': [0, 0, 40, 30]},
                  {'label': 'eyes', 'score': 0.8, 'box': [10, 10, 10, 5]},
                  {'label': 'car', 'score': 0.7, 'box': [0, 0, 5, 5]}]
    p._rendered(key, _rendered(image=False, detections=detections))
    assert 'can\'t be used' in view._placeholder()  # no usable config: a note, not the picture
    p._rendered(key, _rendered(detections=detections))
    view.resize(400, 300)
    middle = view._to_view([15, 12, 1, 1]).center()
    assert view.area_at(middle) == 'face'  # eyes is not enabled: not shown, not clicked
    p.bbox_switch.setChecked(True)
    p.all_labels_switch.setChecked(True)
    assert view.area_at(middle) == 'eyes'  # the smallest area under the point
    assert view.area_at(view._to_view([1, 1, 1, 1]).center()) == 'face'  # car is no feature
    p.featureClicked.emit('eyes')
    assert w.selected == 'eyes'
    assert view.area_at(QPointF(-5, -5)) is None


def test_the_docked_width_is_remembered(window, fake_client):
    w = window
    w.resize(1450, 800)  # room for the header's buttons next to it
    w.state.preview_width = 500
    w.preview_button.setChecked(True)
    _settle()
    assert abs(w.splitter.sizes()[0] - 500) <= 2
    total = sum(w.splitter.sizes())
    w.splitter.setSizes([480, total - 480 - w.state.sidebar_width, w.state.sidebar_width])
    w._main_splitter_moved()
    assert w.state.preview_width == w.splitter.sizes()[0] and abs(w.state.preview_width - 480) <= 10
    assert w.state.sidebar_width == w.splitter.sizes()[2]


@pytest.mark.parametrize('script', [
    'import sys; sys.stdin.read()',  # ends when its input closes
    'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)',  # has to be killed
])
def test_stopping_the_preview_waits_for_its_process(app_qt, monkeypatch, tmp_path, script):
    import sys
    from gui import preview_client
    monkeypatch.setattr(preview_client, 'preview_command', lambda profile, config: [sys.executable, '-c', script])
    monkeypatch.setattr(preview_client, 'STOP_WAIT_MS', 500)
    client = preview_client.PreviewClient('test', tmp_path / 'censor_config.yml')
    client.start()
    process = client._runner.process
    assert process.waitForStarted(5000)
    client.stop()
    assert process.state() == process.ProcessState.NotRunning  # nothing left for Qt to warn about when it is destroyed
    assert not client.is_running()
