"""Starts the GUI: python main.py ui (or gui)."""
from __future__ import annotations

import sys
from typing import Optional


def _application():
    from PySide6.QtWidgets import QApplication
    from gui import theme
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName('CensorTool')
    app.setStyle('Fusion')
    app.setStyleSheet(theme.STYLE_SHEET)
    return app


def run(profile: Optional[str] = None, censor_window_for: Optional[int] = None, tray: bool = True) -> int:
    """
    The GUI. With censor_window_for (the process id of a mode started with --ui), only the censor config window
    of the profile, which closes when that process ends (see gui.companion).
    """
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print("The GUI needs PySide6: pip install -r requirements-ui.txt", file=sys.stderr)
        return 1
    app = _application()
    if censor_window_for is not None:
        return _run_censor_window(app, profile, censor_window_for, tray)

    from gui.main_window import MainWindow
    window = MainWindow(profile)
    window.show()
    return app.exec()


def tray_icon_pixmap():
    """The censor config window's tray icon: a censor bar on the GUI's accent color."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPainter, QPixmap
    from gui import theme
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QColor(theme.ACCENT))
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(4, 4, 56, 56, 14, 14)
    painter.setBrush(QColor(20, 20, 20))
    painter.drawRect(14, 26, 36, 12)
    painter.end()
    return pixmap


def _run_censor_window(app, profile: Optional[str], mode_pid: int, tray: bool) -> int:
    """
    The censor config window of a mode started with --ui. Closing it leaves a tray icon to open it again (without
    tray, or with tray=False, it ends the process: the mode starts a new one when asked). A 'show' line on stdin
    shows it; the end of stdin, or the mode's process ending, ends it.
    """
    import threading

    from PySide6.QtCore import QEvent, QObject, QTimer, Signal
    from PySide6.QtGui import QAction, QIcon
    from PySide6.QtWidgets import QMenu, QMessageBox, QSystemTrayIcon

    from gui.censor_window import CensorConfigWindow
    from gui.companion import SHOW, process_alive
    from gui.model import state as gui_state
    from gui.session import open_session

    session, error = open_session(profile or '')
    if session is None:
        QMessageBox.critical(None, 'Censor config', error)
        return 1
    state = gui_state.load()

    def save_state() -> None:
        # only this window's settings: the main window may be open too and owns the rest
        latest = gui_state.load()
        latest.copy_parts, latest.hide_disabled = state.copy_parts, state.hide_disabled
        latest.sidebar_collapsed = state.sidebar_collapsed
        latest.sidebar_width, latest.tile_split = state.sidebar_width, state.tile_split
        latest.preview_docked, latest.preview_width = state.preview_docked, state.preview_width
        for key in gui_state.DISPLAY_KEYS:
            setattr(latest, key, getattr(state, key))
        gui_state.save(latest)

    window = CensorConfigWindow(session, state, save_state)
    window.setWindowTitle(f"{window.windowTitle()} (running mode)")
    app.setQuitOnLastWindowClosed(False)

    def show() -> None:
        window.showNormal() if window.isMinimized() else window.show()
        window.raise_()
        window.activateWindow()

    icon = None
    if tray and QSystemTrayIcon.isSystemTrayAvailable():
        icon = QSystemTrayIcon(QIcon(tray_icon_pixmap()))
        icon.setToolTip(f"Censor config: {session.profile}")
        menu = QMenu()
        open_action = QAction('Open censor config', menu)
        open_action.triggered.connect(show)
        menu.addAction(open_action)
        icon.setContextMenu(menu)
        icon.activated.connect(lambda reason: show() if reason == QSystemTrayIcon.Trigger else None)
        icon.show()

    class Watcher(QObject):
        """Ends the process when the window is closed without a tray icon to open it again."""
        line = Signal(str)

        def eventFilter(self, obj, event) -> bool:  # noqa: N802
            if obj is window and event.type() == QEvent.Close and icon is None:
                QTimer.singleShot(0, app.quit)
            return False

    watcher = Watcher()
    window.installEventFilter(watcher)
    watcher.line.connect(lambda text: show() if text == SHOW else app.quit() if text == '' else None)

    def read_stdin() -> None:
        try:
            for text in sys.stdin:
                watcher.line.emit(text.strip())
        except (OSError, ValueError):
            pass
        watcher.line.emit('')  # stdin closed: the mode is gone

    if sys.stdin is not None and not sys.stdin.isatty():
        threading.Thread(target=read_stdin, daemon=True, name='censor-window-stdin').start()

    def check_mode() -> None:
        if not process_alive(mode_pid):
            app.quit()
    watch = QTimer()
    watch.timeout.connect(check_mode)
    watch.start(1000)

    show()
    code = app.exec()
    if icon is not None:
        icon.hide()
    window.close()
    session.stop()
    save_state()
    return code
