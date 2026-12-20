"""
Overlay mode controlled by another program, such as the GUI (python main.py overlay --overlay-control).

Commands come in on stdin, one JSON object per line:

    {"cmd": "add", "window": 58720263}      censor a window
    {"cmd": "remove", "window": ...}        stop censoring it (a waiting window: show it uncensored)
    {"cmd": "censor", "window": ...}        censor a waiting window (one over the live_max_windows limit)
    {"cmd": "always", "window": ...}        always censor the window's program (adds it to overlay_auto_programs)
    {"cmd": "pick"}                         let the user click a window to censor
    {"cmd": "auto", "on": true}             switch auto mode on or off
    {"cmd": "list"}                         report the open windows (an open_windows event)

The state is reported on stdout as events (app.progress): an 'overlay' event whenever the censored windows, their
titles or auto mode change, an 'open_windows' event after 'list', and an 'overlay_message' event for something
the user should know, such as why a window was not censored.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, Callable

from loguru import logger

from app.progress import emit_event

from . import windowing

WINDOW_COMMANDS = ('add', 'remove', 'censor', 'always')
COMMANDS = WINDOW_COMMANDS + ('pick', 'auto', 'list')
STATE_INTERVAL_MS = 400  # how often the state is checked for changes


def describe_window(display, window: int) -> dict[str, Any]:
    """A window's id, title and program, for the GUI ('' when it was closed meanwhile)."""
    from .auto import program_name_of
    try:
        title = display.title(window)
        program = program_name_of(display.window_info(window).app_ids) or ''
    except Exception:
        title, program = '', ''
    return {'id': window, 'title': title, 'program': program}


def app_windows(display, skip_windows: set[int] = frozenset(), skip_pids: set[int] = frozenset()
                ) -> list[dict[str, Any]]:
    """
    The application windows a user can choose to censor (described as describe_window does): not dialogs or
    panels, and not the given windows or the windows of the given processes (overlays, the GUI).
    """
    out = []
    for window in display.window_list():
        if window in skip_windows:
            continue
        try:
            info = display.window_info(window)
        except Exception:
            continue
        if not info.normal or info.panel or info.pid in skip_pids:
            continue
        out.append(describe_window(display, window))
    return out


def _emit(event: dict) -> None:
    """emit_event, ignoring a closed stdout (the GUI is gone; reading stdin notices that and quits)."""
    try:
        emit_event(event)
    except (BrokenPipeError, ValueError):  # ValueError: stdout already closed
        pass


def read_commands(lines, on_command: Callable[[dict], None]) -> None:
    """Pass every valid command in lines (e.g. sys.stdin) to on_command; invalid lines are logged."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
        except ValueError:
            logger.warning(f"Overlay control: not JSON: {line[:80]!r}")
            continue
        if not isinstance(command, dict) or command.get('cmd') not in COMMANDS:
            logger.warning(f"Overlay control: unknown command: {line[:80]!r}")
            continue
        if command['cmd'] in WINDOW_COMMANDS and (not isinstance(command.get('window'), int)
                                                   or isinstance(command.get('window'), bool)):
            logger.warning(f"Overlay control: {command['cmd']} needs a window id: {line[:80]!r}")
            continue
        on_command(command)


class OverlayControl:
    """Connects an OverlayApp to stdin and stdout. Create and use it in the Qt thread."""

    def __init__(self, app):
        from PySide6.QtCore import QTimer

        self.app = app
        self.display = windowing.get().open_display()  # for the Qt thread only
        self._last_state: Any = None
        self._timer = QTimer()
        self._timer.timeout.connect(self.report_state)
        self._timer.start(STATE_INTERVAL_MS)
        threading.Thread(target=self._read_stdin, daemon=True, name='overlay-control').start()
        self.report_state()

    def _read_stdin(self) -> None:
        """Pass the commands on to the Qt thread; stdin closed means the GUI is gone, so overlay quits."""
        try:
            read_commands(sys.stdin, self.app._bridge.control.emit)
        finally:
            logger.info("Overlay control: the GUI closed the connection, stopping.")
            self.app._bridge.quit_requested.emit()

    def close(self) -> None:
        self._timer.stop()
        self.display.close()

    # ------------------------------------------------------------ commands

    def handle(self, command: dict) -> None:
        app, name = self.app, command['cmd']
        window = command.get('window')
        if name in WINDOW_COMMANDS and name != 'remove':
            try:
                window = self.display.application_window(window)
            except ValueError:
                logger.warning(f"Window {window:#x} does not exist (anymore).")
                self.report_state(force=True)
                return
        if name == 'add':
            app.add_window(window, picked=True)
        elif name == 'remove':
            if window in app.hidden:
                app.show_uncensored(window)
            elif window in app.overlay.targets:
                app.remove_window(window)
        elif name == 'censor':
            app.censor_hidden(window)
        elif name == 'always':
            app.always_censor_program_of(window)
        elif name == 'pick':
            app._start_pick(app._bridge.picked)
        elif name == 'auto':
            app.set_auto(bool(command.get('on')))
        elif name == 'list':
            self.report_open_windows()
        self.report_state()

    # ------------------------------------------------------------ reports

    def state(self) -> dict[str, Any]:
        from ..config import CONFIG
        app = self.app
        windows = [{**describe_window(self.display, w), 'state': 'waiting' if w in app.hidden else 'censored'}
                   for w in list(app.overlay.targets)]
        return {'event': 'overlay', 'windows': windows, 'auto': app.auto_enabled,
                'limit': CONFIG.live.max_windows, 'picking': app._picking.locked()}

    def report_state(self, force: bool = False) -> None:
        state = self.state()
        if force or state != self._last_state:
            self._last_state = state
            _emit(state)

    def open_windows(self) -> list[dict[str, Any]]:
        """The application windows a user can censor: not the overlays, panels or the program controlling us."""
        windows = app_windows(self.display, set(self.app.overlay.overlay_window_ids()), {os.getpid(), os.getppid()})
        return [{**w, 'censored': w['id'] in self.app.overlay.targets} for w in windows]

    def message(self, text: str, level: str = 'warning') -> None:
        """Something the user should see (e.g. why a window was not censored)."""
        _emit({'event': 'overlay_message', 'level': level, 'text': text})

    def report_open_windows(self) -> None:
        _emit({'event': 'open_windows', 'windows': self.open_windows()})
