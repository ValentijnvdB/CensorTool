"""Qt parts of the GUI, offscreen. Skipped without PySide6."""
import json
import os
import sys
import time

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PySide6')

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.progress import PREFIX  # noqa: E402
from gui.model import paths  # noqa: E402
from gui.model.options import OptionSpec  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError('timed out')
        loop = QEventLoop()
        QTimer.singleShot(20, loop.quit)
        loop.exec()


@pytest.fixture
def profile(configs_dir):
    folder = configs_dir / 'test'
    folder.mkdir()
    (folder / 'pipeline.yml').write_text('backend: python\nmodels: []\n')
    (folder / 'config.yml').write_text('{}\n')
    (folder / 'censor_config.yml').write_text('features_to_censor: [face]\n')
    return 'test'


def test_runner_splits_progress_and_output(app):
    from gui.runner import CommandRunner
    runner = CommandRunner()
    lines, events, finished = [], [], []
    runner.output.connect(lines.append)
    runner.progress.connect(events.append)
    runner.finished.connect(lambda code, stopped: finished.append((code, stopped)))
    script = (f"import sys; print({PREFIX!r} + {json.dumps(json.dumps({'event': 'start', 'images': 1}))}); "
              "print('hello'); print('to stderr', file=sys.stderr); sys.stdout.write('no newline')")
    runner.start([sys.executable, '-c', script])
    wait_until(lambda: finished)
    assert finished == [(0, False)]
    assert events == [{'event': 'start', 'images': 1}]
    assert sorted(lines) == ['hello', 'no newline', 'to stderr']


@pytest.mark.skipif(sys.platform == 'win32', reason='stops with SIGINT')
def test_runner_stop_interrupts_the_process(app):
    from gui.runner import CommandRunner
    runner = CommandRunner()
    lines, finished = [], []
    runner.output.connect(lines.append)
    runner.finished.connect(lambda code, stopped: finished.append(stopped))
    script = ("import time\nprint('ready', flush=True)\ntry:\n    time.sleep(30)\n"
              "except KeyboardInterrupt:\n    print('interrupted')")
    runner.start([sys.executable, '-c', script])
    wait_until(lambda: 'ready' in lines)
    runner.stop()
    wait_until(lambda: finished)
    assert finished == [True] and 'interrupted' in lines


def test_option_form_round_trip(app):
    from gui.widgets import OptionForm
    specs = [OptionSpec('n', 'int', 3, minimum=0), OptionSpec('f', 'float', 0.5), OptionSpec('b', 'bool', False),
             OptionSpec('c', 'color', [1, 2, 3]), OptionSpec('ch', 'choice', 'b', choices=('a', 'b')),
             OptionSpec('l', 'list', ['x']), OptionSpec('s', 'str', 'hi'), OptionSpec('p', 'dir', '/tmp')]
    form = OptionForm(specs)
    assert form.values() == {'n': 3, 'f': 0.5, 'b': False, 'c': [1, 2, 3], 'ch': 'b', 'l': ['x'], 's': 'hi',
                             'p': '/tmp'}
    changed = []
    form.valuesChanged.connect(changed.append)
    form.set_values({'n': 7, 'b': True, 'l': ['a', 'b']})
    assert changed == []  # set_values is silent
    assert form.values()['n'] == 7 and form.values()['b'] is True and form.values()['l'] == ['a', 'b']
    form.widgets['s'].setText('edited')
    assert changed == ['s']


def test_session_creates_the_gui_config_from_the_profile(app, profile):
    from gui.session import open_session
    session, error = open_session(profile)
    assert error == ''
    assert session.censor_config_path == paths.censor_config_file(profile)
    assert session.censor_config_path.is_file()
    assert session.config.features['face'].enabled
    session.config.features['face'].inverse = True
    session.schedule_save()
    session.flush()
    from gui.model import censor
    assert censor.load(profile).features['face'].inverse
    assert 'blur' in session.censor_styles()


def test_session_for_a_broken_profile(app, configs_dir):
    (configs_dir / 'broken').mkdir()
    from gui.session import open_session
    session, error = open_session('broken')
    assert session is None and 'has no' in error


def test_main_window_checks_settings_before_starting(app, profile, tmp_path):
    from gui.main_window import MainWindow
    window = MainWindow(profile)
    assert window.session.profile == profile
    window._select_mode('file')
    window._forms['file'].set_values({'input': str(tmp_path / 'missing')})
    window._start_or_stop()
    assert not window.runner.is_running()
    assert 'does not exist' in window.problems.text()
    window._select_mode('http')
    window.close()
    from gui.model import state
    assert state.load().mode == 'http' and state.load().profile == profile
