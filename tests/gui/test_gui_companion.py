"""--ui: a live mode or the HTTP server with the GUI's censor config and its censor config window (gui.companion)."""
import importlib.util
import os
import subprocess
import sys
import time

import pytest
import yaml

import main
from gui import companion
from gui.model import paths


@pytest.fixture
def profile(configs_dir):
    folder = configs_dir / 'test'
    folder.mkdir()
    (folder / 'pipeline.yml').write_text('backend: python\nmodels: []\n')
    (folder / 'config.yml').write_text('{}\n')
    (folder / 'censor_config.yml').write_text('features_to_censor: [face]\n')
    return 'test'


def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, 'argv', ['main.py', *argv])
    main.main()


def test_profile_name(profile, configs_dir, tmp_path):
    assert companion.profile_name('test') == 'test'
    assert companion.profile_name(str(configs_dir / 'test')) == 'test'
    assert companion.profile_name(None) == 'test'
    with pytest.raises(ValueError, match="no profile 'other'"):
        companion.profile_name('other')
    with pytest.raises(ValueError, match='only works with the profiles in'):
        companion.profile_name(str(tmp_path))


def test_a_new_gui_censor_config_is_made_from_the_profile(profile):
    path = companion.prepare_censor_config('test')
    assert path == paths.censor_config_file('test')
    assert yaml.safe_load(path.read_text())['features_to_censor'] == ['face']
    assert paths.gui_censor_file('test').is_file()


def test_missing_pyside6(monkeypatch):
    real = companion.importlib.util.find_spec
    monkeypatch.setattr(companion.importlib.util, 'find_spec',
                        lambda name, *a: None if name == 'PySide6' else real(name, *a))
    message = companion.missing_requirements()
    assert 'requirements-ui.txt' in message and 'without --ui' in message


@pytest.mark.parametrize('argv, error', [
    (['file', '--ui'], 'can only be used with live, webcam, overlay and http'),
    (['live', '--ui', '--censor-config', 'x.yml'], 'cannot be combined with --censor-config'),
    (['live', '--censor-window', '1'], 'only used by the GUI'),
])
def test_wrong_use_of_ui(monkeypatch, capsys, argv, error):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, *argv, '-p', 'test')
    assert error in capsys.readouterr().err


def test_ui_without_pyside6_stops_before_the_mode(monkeypatch, capsys, profile):
    monkeypatch.setattr(companion, 'missing_requirements', lambda: 'needs PySide6, install or remove --ui')
    monkeypatch.setattr(main, 'run_mode', lambda *a: pytest.fail('the mode must not start'))
    with pytest.raises(SystemExit):
        run_main(monkeypatch, 'live', '--ui', '-p', 'test')
    assert 'needs PySide6' in capsys.readouterr().err


def test_the_mode_gets_the_gui_censor_config_and_the_window_closes_with_it(monkeypatch, profile, tmp_path):
    calls = []
    monkeypatch.setattr(main, 'init_app', lambda **kw: calls.append(('init', kw['default_censor_config'])))
    monkeypatch.setattr(main, 'setup_logging', lambda debug: None)
    monkeypatch.setattr(main.init, 'init_dirs', lambda *a: None)
    monkeypatch.setattr(companion, 'start_window', lambda p, tray=True: calls.append(('window', p, tray)) or 'process')
    monkeypatch.setattr(companion, 'stop_window', lambda process: calls.append(('stop', process)))

    def mode(args, *rest):
        calls.append(('mode', args.censor_config))
        raise RuntimeError('the mode failed')
    monkeypatch.setattr(main, 'run_mode', mode)

    with pytest.raises(RuntimeError):
        run_main(monkeypatch, 'http', '--ui', '-p', 'test', '-i', str(tmp_path), '-o', str(tmp_path))
    generated = str(paths.censor_config_file('test'))
    assert calls == [('init', generated), ('window', 'test', True), ('mode', generated), ('stop', 'process')]


def test_process_alive():
    assert companion.process_alive(os.getpid())
    assert not companion.process_alive(2 ** 22 + 12345)  # above the default pid_max


def test_stop_window_ends_the_process():

    process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    companion.stop_window(process)
    assert process.poll() is not None
    companion.stop_window(process)  # already stopped: nothing happens
    companion.stop_window(None)


# ---------------------------------------------------------------- opening the window again

@pytest.fixture
def fake_window(monkeypatch, tmp_path):
    """_launch starts a process that writes the lines it reads to a file, instead of the window."""
    launched = []
    out = tmp_path / 'lines.txt'

    def launch(profile, tray):
        launched.append((profile, tray))
        script = (f"import sys\nwith open({str(out)!r}, 'a') as f:\n    for line in sys.stdin:\n"
                  "        f.write(line); f.flush()")
        return subprocess.Popen([sys.executable, '-c', script], stdin=subprocess.PIPE, text=True)
    monkeypatch.setattr(companion, '_launch', launch)
    yield launched, out
    companion.stop_window()


def wait_for(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(0.02)


def test_show_window_asks_the_running_window(fake_window):
    launched, out = fake_window
    process = companion.start_window('test', tray=False)
    assert companion.is_active()
    companion.show_window()
    wait_for(lambda: out.is_file() and out.read_text() == 'show\n')
    assert launched == [('test', False)] and companion._window is process


def test_show_window_starts_a_closed_window_again(fake_window):
    launched, _out = fake_window
    first = companion.start_window('test')
    first.stdin.close()
    first.wait(5)  # the window process ended (closed without a tray icon)
    companion.show_window()
    assert launched == [('test', True), ('test', True)]
    assert companion._window is not first and companion._window.poll() is None


def test_after_the_mode_stops_nothing_is_started(fake_window):
    launched, _out = fake_window
    process = companion.start_window('test')
    companion.stop_window(process)
    assert process.poll() is not None and not companion.is_active()
    companion.show_window()
    assert launched == [('test', True)]


def test_the_c_key(monkeypatch):
    from app.live import quick
    shown = []
    monkeypatch.setattr(companion, 'show_window', lambda: shown.append(1))
    monkeypatch.setattr(companion, '_profile', None)
    quick.show_censor_config_window()  # not started with --ui: only a hint
    assert shown == []
    monkeypatch.setattr(companion, '_profile', 'test')
    quick.show_censor_config_window()
    assert shown == [1]


@pytest.mark.skipif(importlib.util.find_spec('PySide6') is None, reason='needs PySide6')
def test_the_window_process_ends_when_the_mode_is_gone(tmp_path):
    """The real window process (offscreen): it shows the window, and ends when its stdin closes."""
    folder = tmp_path / 'configs' / 'test'
    folder.mkdir(parents=True)
    (folder / 'pipeline.yml').write_text('backend: python\nmodels: []\n')
    (folder / 'config.yml').write_text('{}\n')
    (folder / 'censor_config.yml').write_text('features_to_censor: [face]\n')
    env = {**os.environ, 'CENSORTOOL_HOME': str(tmp_path), 'QT_QPA_PLATFORM': 'offscreen'}
    process = subprocess.Popen([sys.executable, str(main.constants.install_dir / 'main.py'), 'ui', '-p', 'test',
                                '--censor-window', str(os.getpid())],
                               stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               text=True, env=env)
    try:
        time.sleep(3)
        assert process.poll() is None, process.stderr.read()
        process.stdin.write('show\n')
        process.stdin.flush()
        time.sleep(0.5)
        assert process.poll() is None
        process.stdin.close()
        assert process.wait(timeout=10) == 0
    finally:
        if process.poll() is None:
            process.kill()
