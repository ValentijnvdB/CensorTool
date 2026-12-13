"""Overlay mode controlled by the GUI (app/live/overlay_control.py), with a fake overlay and display: no X11."""
import io
import json
import os
import threading

import pytest

from app.live import overlay_control
from app.live.overlay_control import OverlayControl, read_commands
from app.live.windowing.base import WindowInfo
from app.progress import PREFIX


class FakeDisplay:
    def __init__(self, windows):
        self.windows = windows  # id -> (title, app_ids, normal, pid)

    def application_window(self, win):
        if win not in self.windows:
            raise ValueError('no such window')
        return win

    def title(self, win):
        return self.windows[win][0]

    def window_info(self, win):
        title, app_ids, normal, pid = self.windows[win]
        return WindowInfo(window=win, pid=pid, app_ids=app_ids, normal=normal)

    def window_list(self, stacking=False):
        return list(self.windows)


class FakeOverlay:
    def __init__(self):
        self.targets = []

    def overlay_window_ids(self):
        return {999}


class FakeApp:
    def __init__(self):
        self.overlay = FakeOverlay()
        self.hidden = set()
        self.auto_enabled = False
        self._picking = threading.Lock()
        self.calls = []

        class Bridge:
            picked = 'picked-signal'
        self._bridge = Bridge()

    def add_window(self, win, picked=False):
        self.calls.append(('add', win, picked))
        self.overlay.targets.append(win)

    def remove_window(self, win):
        self.calls.append(('remove', win))
        self.overlay.targets.remove(win)

    def show_uncensored(self, win):
        self.calls.append(('uncensored', win))

    def censor_hidden(self, win):
        self.calls.append(('censor', win))

    def always_censor_program_of(self, win):
        self.calls.append(('always', win))

    def set_auto(self, on):
        self.calls.append(('auto', on))
        self.auto_enabled = on

    def _start_pick(self, signal):
        self.calls.append(('pick', signal))


@pytest.fixture
def control():
    app = FakeApp()
    ctl = OverlayControl.__new__(OverlayControl)  # without the Qt timer and the stdin thread
    ctl.app = app
    from app.live.auto import program_name_of
    ctl._program_name_of = program_name_of
    ctl.display = FakeDisplay({
        1: ('clip.mp4', ('celluloid', 'Celluloid'), True, 100),
        2: ('Inbox', ('Mail', 'org.gnome.Evolution'), True, 101),
        3: ('Save as', ('celluloid', 'Celluloid'), False, 100),         # a dialog
        4: ('CensorTool', ('censortool', 'CensorTool'), True, os.getppid()),  # the GUI itself
        999: ('overlay', ('python', 'Python'), True, os.getpid()),      # our own overlay
    })
    ctl._last_state = None
    return ctl


def events(capsys):
    return [json.loads(line[len(PREFIX):]) for line in capsys.readouterr().out.splitlines()
            if line.startswith(PREFIX)]


def test_read_commands_skips_invalid_lines():
    commands = []
    lines = ['{"cmd": "add", "window": 5}\n', 'not json\n', '{"cmd": "explode"}\n', '{"cmd": "add"}\n',
             '{"cmd": "add", "window": true}\n', '\n', '{"cmd": "auto", "on": true}\n', '[1, 2]\n']
    read_commands(io.StringIO(''.join(lines)), commands.append)
    assert commands == [{'cmd': 'add', 'window': 5}, {'cmd': 'auto', 'on': True}]


def test_add_remove_and_the_state(control, capsys):
    control.handle({'cmd': 'add', 'window': 1})
    control.handle({'cmd': 'add', 'window': 2})
    control.handle({'cmd': 'remove', 'window': 1})
    assert control.app.calls == [('add', 1, True), ('add', 2, True), ('remove', 1)]
    reported = events(capsys)
    assert reported[-1]['event'] == 'overlay'
    assert reported[-1]['windows'] == [{'id': 2, 'title': 'Inbox', 'program': 'evolution', 'state': 'censored'}]
    assert len(reported) == 3  # one report per change


def test_state_is_only_reported_when_it_changed(control, capsys):
    control.report_state()
    control.report_state()
    control.app.hidden.add(5)
    control.report_state()
    assert len(events(capsys)) == 1


def test_waiting_windows(control, capsys):
    control.app.overlay.targets = [1, 2]
    control.app.hidden = {2}
    assert [w['state'] for w in control.state()['windows']] == ['censored', 'waiting']
    control.handle({'cmd': 'remove', 'window': 2})  # a waiting window is shown uncensored
    control.handle({'cmd': 'censor', 'window': 2})
    assert control.app.calls == [('uncensored', 2), ('censor', 2)]


def test_a_closed_window_is_not_added(control, capsys):
    control.handle({'cmd': 'add', 'window': 77})
    assert control.app.calls == []
    assert events(capsys)[-1]['event'] == 'overlay'  # the GUI gets the state again


def test_pick_auto_and_always(control):
    control.handle({'cmd': 'pick'})
    control.handle({'cmd': 'auto', 'on': True})
    control.handle({'cmd': 'always', 'window': 1})
    assert control.app.calls == [('pick', 'picked-signal'), ('auto', True), ('always', 1)]
    assert control.state()['auto'] is True


def test_open_windows_leave_out_overlays_dialogs_and_the_gui(control, capsys):
    control.app.overlay.targets = [1]
    control.handle({'cmd': 'list'})
    listed = next(e for e in events(capsys) if e['event'] == 'open_windows')['windows']
    assert listed == [{'id': 1, 'title': 'clip.mp4', 'program': 'celluloid', 'censored': True},
                      {'id': 2, 'title': 'Inbox', 'program': 'evolution', 'censored': False}]


def test_all_commands_are_known():
    assert set(overlay_control.COMMANDS) == {'add', 'remove', 'censor', 'always', 'pick', 'auto', 'list'}


def test_overlay_control_only_for_overlay_mode(monkeypatch, capsys):
    import sys
    import main
    monkeypatch.setattr(sys, 'argv', ['main.py', 'live', '--overlay-control', '-p', 'x'])
    with pytest.raises(SystemExit):
        main.main()
    assert '--overlay-control can only be used with overlay mode' in capsys.readouterr().err


def test_a_window_over_the_limit_is_explained(control, capsys, monkeypatch):
    """Adding a window at the window limit tells the user why it is not censored (not only in the log)."""
    from contextlib import contextmanager
    from app.live import overlay
    app = overlay.OverlayApp.__new__(overlay.OverlayApp)
    app.control, app.tray = control, None

    @contextmanager
    def display():
        yield control.display
    monkeypatch.setattr(overlay, '_display', display)
    app._tell_full(1, 2)
    message = next(e for e in events(capsys) if e['event'] == 'overlay_message')
    assert message['level'] == 'warning'
    assert message['text'] == ("Window limit reached: 'clip.mp4' is not censored. At most 2 windows can be "
                               "censored at the same time. Stop censoring another window, or raise the limit: Max "
                               "windows in Profile settings › Advanced (live_max_windows in config.yml).")
