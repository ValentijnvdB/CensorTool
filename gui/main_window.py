"""The main window: pick a mode and a profile, set the mode's settings, start and stop it."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout,
                               QWidget)

import constants
from app.config import list_profiles
from gui.model import modes, profile_settings, state as gui_state
from gui.model.modes import MODES
from gui.runner import CommandRunner
from gui.session import ProfileSession, open_session
from gui.flow_layout import FlowLayout
from gui.widgets import OptionForm, Tile

LOG_LINES = 3000
MODE_TILE = QSize(150, 64)
FORM_MAX_WIDTH = 860  # the smallest size; larger in a wider window


def _separator() -> QFrame:
    line = QFrame()
    line.setObjectName('separator')
    line.setFrameShape(QFrame.NoFrame)
    line.setFixedHeight(1)
    return line


def closed_windows_message(closed: list[dict]) -> str:
    """Why chosen windows are not censored at the start: they were closed before it ('' if none were)."""
    from gui.overlay_panel import window_title
    if not closed:
        return ''
    names = ', '.join(f"'{window_title(w)}'" for w in closed)
    if len(closed) == 1:
        return f"{names} was closed before the start, so it is not censored."
    return f"{names} were closed before the start, so they are not censored."


class MainWindow(QMainWindow):
    def __init__(self, profile: Optional[str] = None):
        super().__init__()
        self.setWindowTitle('CensorTool')
        self.resize(900, 720)
        self.state = gui_state.load()
        self.session: Optional[ProfileSession] = None
        self.runner = CommandRunner(self)
        self.runner.output.connect(self._log)
        self.runner.progress.connect(self._progress_event)
        self.runner.finished.connect(self._mode_finished)
        self.running_mode: Optional[str] = None
        self._close_after_stop = False
        self._forms: dict[str, OptionForm] = {}
        self.censor_window = None
        self.overlay_panel = None  # the censored windows, while overlay mode runs (gui.overlay_panel)
        # overlay mode's windows to censor from the start ({'id', 'title', 'program'}); not saved: the ids are only
        # valid while the windows are open
        self.overlay_windows: list[dict] = []

        self._save_state_timer = QTimer(self)
        self._save_state_timer.setSingleShot(True)
        self._save_state_timer.timeout.connect(self._save_state)

        page = QWidget()
        page.setObjectName('page')
        self.setCentralWidget(page)
        root = QVBoxLayout(page)
        root.setContentsMargins(28, 22, 28, 18)
        root.setSpacing(14)

        root.addWidget(self._label('Modes', 'h1'))
        root.addWidget(self._build_mode_tiles())
        root.addLayout(self._build_profile_row())
        self.profile_error = self._label('', 'error')
        self.profile_error.setWordWrap(True)
        self.profile_error.hide()
        root.addWidget(self.profile_error)
        root.addWidget(_separator())

        self.mode_title = self._label('', 'h2')
        root.addWidget(self.mode_title)
        self.mode_description = self._label('', 'muted')
        root.addWidget(self.mode_description)
        self.form_area = QScrollArea()
        self.form_area.setWidgetResizable(True)
        self.form_area.setFrameShape(QFrame.NoFrame)
        self.form_area.setMinimumHeight(170)
        root.addWidget(self.form_area, 1)
        self.problems = self._label('', 'error')
        self.problems.setWordWrap(True)
        self.problems.hide()
        root.addWidget(self.problems)

        root.addLayout(self._build_run_row())
        root.addWidget(self._build_log())

        self._select_mode(self.state.mode)
        self._fill_profiles(profile or self.state.profile)
        QShortcut(QKeySequence('Ctrl+Q'), self, activated=self.close)

    @staticmethod
    def _label(text: str, name: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName(name)
        return label

    # ------------------------------------------------------------ building

    def _build_mode_tiles(self) -> QWidget:
        box = QWidget()
        row = FlowLayout(box, spacing=12, item_size=MODE_TILE, max_scale=1.8, max_height_scale=1.35)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_tiles: dict[str, Tile] = {}
        for name, spec in MODES.items():
            tile = Tile(spec.title, size=MODE_TILE)
            tile.setToolTip(spec.description)
            tile.clicked.connect(lambda _=False, name=name: self._select_mode(name))
            self.mode_group.addButton(tile)
            self.mode_tiles[name] = tile
            row.addWidget(tile)
        return box

    def _build_profile_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(QLabel('Profile'))
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(200)
        self.profile_combo.currentTextChanged.connect(self._open_profile)
        row.addWidget(self.profile_combo)
        self.profile_settings_button = QPushButton('Profile settings')
        self.profile_settings_button.clicked.connect(self._open_profile_settings)
        row.addWidget(self.profile_settings_button)
        self.duplicate_button = QPushButton('Duplicate')
        self.duplicate_button.clicked.connect(self._duplicate_profile)
        row.addWidget(self.duplicate_button)
        self.copy_profiles_button = QPushButton('Copy the included profiles')
        self.copy_profiles_button.setObjectName('primary')
        self.copy_profiles_button.setToolTip("Copy the profiles that come with CensorTool (nudity, privacy) into "
                                             "this instance's configs folder.")
        self.copy_profiles_button.clicked.connect(self._copy_included_profiles)
        self.copy_profiles_button.hide()
        row.addWidget(self.copy_profiles_button)
        row.addStretch(1)
        self.censor_config_button = QPushButton('Censor config')
        self.censor_config_button.setToolTip('What is censored and how. Changes apply right away to a running '
                                             'realtime mode.')
        self.censor_config_button.clicked.connect(self._open_censor_config)
        row.addWidget(self.censor_config_button)
        return row

    def _build_run_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(12)
        self.status = self._label('', 'muted')
        row.addWidget(self.status)
        self.progress_bar = QProgressBar()
        self.progress_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.progress_bar.hide()
        row.addWidget(self.progress_bar, 1)
        row.addStretch(0)
        self.start_button = QPushButton('Start')
        self.start_button.setObjectName('primary')
        self.start_button.setCursor(Qt.PointingHandCursor)
        self.start_button.clicked.connect(self._start_or_stop)
        row.addWidget(self.start_button)
        return row

    def _build_log(self) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.log_toggle = QPushButton('▸ Output')
        self.log_toggle.setObjectName('flat')
        self.log_toggle.setCursor(Qt.PointingHandCursor)
        self.log_toggle.clicked.connect(self._toggle_log)
        header = QHBoxLayout()
        header.addWidget(self.log_toggle)
        header.addStretch(1)
        layout.addLayout(header)
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName('log')
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(LOG_LINES)
        self.log_view.setMinimumHeight(160)
        self.log_view.hide()
        layout.addWidget(self.log_view)
        return box

    def _toggle_log(self) -> None:
        visible = not self.log_view.isVisible()
        self.log_view.setVisible(visible)
        self.log_toggle.setText(('▾' if visible else '▸') + ' Output')

    # ------------------------------------------------------------ mode

    def _select_mode(self, name: str) -> None:
        if name not in MODES:
            name = 'file'
        self._store_form_values()
        self.state.mode = name
        self.mode_tiles[name].setChecked(True)
        spec = MODES[name]
        self.mode_title.setText(f"{spec.title} settings")
        self.mode_description.setText(spec.description)
        if name not in self._forms:
            form = OptionForm(list(spec.options), self.state.values_for(name))
            form.valuesChanged.connect(self._form_changed)
            self._forms[name] = form
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 4, 12, 0)
        self._forms[name].setMaximumWidth(FORM_MAX_WIDTH)
        layout.addWidget(self._forms[name])
        if name == 'overlay':
            layout.addWidget(self._build_overlay_windows_row())
        layout.addStretch(1)
        old = self.form_area.takeWidget()
        if old is not None:
            for form in self._forms.values():  # keep the forms: they are reused
                if form.parent() is old:
                    form.setParent(None)
            old.deleteLater()
        self.form_area.setWidget(holder)
        self.problems.hide()
        self._schedule_state_save()

    def _build_overlay_windows_row(self) -> QWidget:
        """Overlay's 'Windows to censor': windows chosen before the start (--window)."""
        row_widget = QWidget()
        row_widget.setMaximumWidth(FORM_MAX_WIDTH)
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(0, 6, 0, 0)
        row.setSpacing(10)
        row.addWidget(QLabel('Windows to censor'))
        self.overlay_windows_label = QLabel()
        self.overlay_windows_label.setObjectName('muted')
        self.overlay_windows_label.setWordWrap(True)
        row.addWidget(self.overlay_windows_label, 1)
        choose = QPushButton('Choose…')
        choose.setToolTip('Choose open windows to censor as soon as overlay starts.')
        choose.clicked.connect(self._choose_overlay_windows)
        row.addWidget(choose)
        self.overlay_windows_clear = QPushButton('Clear')
        self.overlay_windows_clear.clicked.connect(lambda: self._set_overlay_windows([]))
        row.addWidget(self.overlay_windows_clear)
        self._set_overlay_windows(self.overlay_windows)
        return row_widget

    def _set_overlay_windows(self, windows: list[dict]) -> None:
        from gui.overlay_panel import window_title
        self.overlay_windows = list(windows)
        if windows:
            text = ', '.join(window_title(w) for w in windows)
        else:
            text = 'None: add windows once overlay runs.'
        self.overlay_windows_label.setText(text)
        self.overlay_windows_clear.setVisible(bool(windows))
        self.problems.hide()

    def _choose_overlay_windows(self) -> None:
        from PySide6.QtWidgets import QDialog
        from gui.model.windows import open_windows
        from gui.overlay_panel import OpenWindowsDialog
        windows, problem = open_windows()
        if problem:
            QMessageBox.warning(self, 'Choose windows', problem)
            return
        dialog = OpenWindowsDialog(self, ok_word='Choose', allow_none=True)
        dialog.set_windows(windows, {w['id'] for w in self.overlay_windows})
        dialog.refresh.connect(lambda: dialog.set_windows(open_windows()[0]))
        if dialog.exec() == QDialog.Accepted:
            self._set_overlay_windows(dialog.chosen_windows())

    def _form_changed(self, _key: str) -> None:
        self.problems.hide()
        self._store_form_values()
        self._schedule_state_save()

    def _store_form_values(self) -> None:
        mode = self.state.mode
        if mode in self._forms:
            self.state.mode_values[mode] = self._forms[mode].values()

    # ------------------------------------------------------------ profile

    def _fill_profiles(self, preferred: Optional[str]) -> None:
        profiles = list_profiles()
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItems(profiles)
        self.profile_combo.blockSignals(False)
        can_copy = not profiles and profile_settings.can_copy_included_profiles()
        self.copy_profiles_button.setVisible(can_copy)
        if not profiles:
            hint = "Copy the included profiles to start." if can_copy else "Create one first (see docs/profiles.md)."
            self._show_profile_error(f"No profiles found in {constants.profiles_path}. {hint}")
            if self.session is not None:
                self.session.stop()
                self.session.deleteLater()
                self.session = None
            self._update_controls()
            return
        index = profiles.index(preferred) if preferred in profiles else 0
        self.profile_combo.setCurrentIndex(index)
        self._open_profile(profiles[index])

    def _open_profile(self, profile: str) -> None:
        if not profile or (self.session is not None and self.session.profile == profile):
            return
        if self.session is not None:
            self.session.stop()
            self.session.deleteLater()
        self.session, error = open_session(profile, self)
        if self.session is None:
            self._show_profile_error(error)
        else:
            self.profile_error.hide()
            self.state.profile = profile
            self._schedule_state_save()
            if self.censor_window is not None:
                self.censor_window.set_session(self.session)
        if self.session is None and self.censor_window is not None:
            self.censor_window.close()
        self._update_controls()

    def _open_censor_config(self) -> None:
        if self.session is None:
            return
        if self.censor_window is None:
            from gui.censor_window import CensorConfigWindow
            self.censor_window = CensorConfigWindow(self.session, self.state, self._schedule_state_save)
            self.censor_window.setAttribute(Qt.WA_DeleteOnClose)
            self.censor_window.destroyed.connect(lambda: setattr(self, 'censor_window', None))
        self.censor_window.show()
        self.censor_window.raise_()
        self.censor_window.activateWindow()

    def _open_profile_settings(self) -> None:
        if self.session is None or self.runner.is_running():
            return
        from gui.profile_window import open_profile_settings
        self.session.flush()
        if open_profile_settings(self.session.profile, self.session.labels, self):
            self._reload_profile()

    def _reload_profile(self) -> None:
        """Open the current profile again (its files changed: other models give other labels)."""
        profile = self.session.profile
        self.session.stop()
        self.session.deleteLater()
        self.session = None
        self._open_profile(profile)

    def _duplicate_profile(self) -> None:
        if self.session is None:
            return
        source = self.session.profile
        name, problem = f"{source} copy", ''
        while True:
            label = (problem + '\n\n' if problem else '') + f"Name of the copy of '{source}':"
            name, ok = QInputDialog.getText(self, 'Duplicate profile', label, QLineEdit.Normal, name)
            if not ok:
                return
            problem = profile_settings.check_new_profile_name(name)
            if not problem:
                break
        self.session.flush()
        try:
            new = profile_settings.duplicate_profile(source, name)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, 'Duplicate profile', f"Could not copy the profile: {e}")
            return
        self._fill_profiles(new)

    def _copy_included_profiles(self) -> None:
        try:
            copied = profile_settings.copy_included_profiles()
        except OSError as e:
            QMessageBox.critical(self, 'Copy profiles', f"Could not copy the profiles: {e}")
            return
        self._fill_profiles(copied[0] if copied else None)

    def _show_profile_error(self, message: str) -> None:
        self.profile_error.setText(message)
        self.profile_error.show()

    # ------------------------------------------------------------ running

    def _start_or_stop(self) -> None:
        if self.runner.is_running():
            self.runner.stop()
            self.status.setText('Stopping…')
            self.start_button.setEnabled(False)
            return
        if self.session is None:
            return
        self._store_form_values()
        mode = self.state.mode
        values = self.state.values_for(mode)
        windows, closed_message = [], ''
        if mode == 'overlay' and self.overlay_windows:
            from gui.model.windows import still_open
            open_now, closed = still_open(self.overlay_windows)
            windows = [w['id'] for w in open_now]
            closed_message = closed_windows_message(closed)
            if closed_message:
                self.log_view.appendPlainText(closed_message)
        problems = modes.check_values(mode, values, windows)
        if problems:
            self.problems.setText('\n'.join(problems))
            self.problems.show()
            return
        self.session.flush()
        self._save_state()
        command = modes.build_command(mode, self.session.profile, self.session.censor_config_path, values,
                                      windows=windows)
        self.running_mode = mode
        self.log_view.appendPlainText(f"$ {' '.join(command)}")
        self.progress_bar.setVisible(MODES[mode].progress)
        self.progress_bar.setRange(0, 0)  # busy until the first event
        self.status.setText(f"{MODES[mode].title} is starting…")
        self.runner.start(command)
        if mode == 'overlay':
            self.overlay_windows = []  # used: once overlay runs, its panel adds and removes windows
            self._show_overlay_panel()
            if closed_message:
                self.overlay_panel.show_message({'level': 'warning', 'text': closed_message})
        self._update_controls()

    def _show_overlay_panel(self) -> None:
        """While overlay mode runs, its page shows the censored windows; the settings are folded below them."""
        from gui.overlay_panel import OverlayPanel
        form = self._forms['overlay']
        form.setParent(None)  # out of the settings holder, which is replaced
        panel = OverlayPanel(form)
        panel.command.connect(self.runner.send)
        old = self.form_area.takeWidget()
        if old is not None:
            old.deleteLater()
        self.form_area.setWidget(panel)
        self.overlay_panel = panel
        self.mode_title.setText('Overlay: censored windows')
        self.mode_description.setText('Add windows to censor, or stop censoring them. The overlay keeps running '
                                      'without windows until you stop it.')

    def _hide_overlay_panel(self) -> None:
        if self.overlay_panel is None:
            return
        panel, self.overlay_panel = self.overlay_panel, None
        panel.close_dialogs()
        panel.release_settings_form(self._forms['overlay'])
        self._select_mode(self.state.mode)  # the settings again

    def _progress_event(self, event: dict) -> None:
        kind = event.get('event')
        if kind == 'start':
            total = int(event.get('images', 0)) + int(event.get('videos', 0))
            self.progress_bar.setRange(0, max(total, 1))
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(f"%v / {total}")
            self.status.setText('Censoring…' if total else 'No images or videos found.')
        elif kind == 'file':
            self.progress_bar.setValue(self.progress_bar.value() + 1)
            if event.get('status') == 'error':
                self._log(f"Failed: {event.get('path')}: {event.get('error')}")
        elif kind == 'overlay' and self.overlay_panel is not None:
            self.overlay_panel.update_state(event)
            count = sum(1 for w in event.get('windows') or [] if w.get('state') == 'censored')
            self.status.setText(f"Overlay is censoring {count} window{'s' if count != 1 else ''}.")
        elif kind == 'open_windows' and self.overlay_panel is not None:
            self.overlay_panel.show_open_windows(event)
        elif kind == 'overlay_message' and self.overlay_panel is not None:
            self.overlay_panel.show_message(event)
        elif kind == 'done':
            self._file_summary = (f"{event.get('ok', 0)} censored, {event.get('errors', 0)} failed, "
                                  f"{event.get('skipped', 0)} skipped.")

    def _mode_finished(self, code: int, stopped: bool) -> None:
        title = MODES[self.running_mode].title if self.running_mode else 'The mode'
        summary = getattr(self, '_file_summary', '')
        self._file_summary = ''
        if stopped:
            self.status.setText(f"{title} stopped.")
        elif code == 0:
            self.status.setText(summary or f"{title} finished.")
        else:
            self.status.setText(f"{title} stopped with an error (exit code {code}). See the output.")
            if not self.log_view.isVisible():
                self._toggle_log()
        self.progress_bar.hide()
        self.running_mode = None
        self._hide_overlay_panel()
        self._update_controls()
        if self._close_after_stop:
            self.close()

    def _update_controls(self) -> None:
        running = self.runner.is_running()
        for tile in self.mode_tiles.values():
            tile.setEnabled(not running)
        self.profile_combo.setEnabled(not running)
        lock_tip = 'Stop the mode to change this.' if running else ''
        self.profile_combo.setToolTip(lock_tip)
        for form in self._forms.values():
            form.setEnabled(not running)
        self.start_button.setEnabled(running or self.session is not None)
        self.censor_config_button.setEnabled(self.session is not None)
        for button, tip in ((self.profile_settings_button, "The profile's models, backend, and video and live "
                                                           "settings (pipeline.yml and config.yml)."),
                            (self.duplicate_button, 'Make a copy of this profile (to try other settings or models).')):
            button.setEnabled(self.session is not None and not running)
            button.setToolTip(lock_tip or tip)
        if running:
            stop_text = 'Cancel' if MODES[self.running_mode].progress else 'Stop'
            self.start_button.setText(stop_text)
            self.start_button.setObjectName('danger')
            self.status.setText(self.status.text() if self.status.text() else 'Running…')
        else:
            self.start_button.setText('Start')
            self.start_button.setObjectName('primary')
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)

    def _log(self, line: str) -> None:
        self.log_view.appendPlainText(line)
        if self.running_mode and self.status.text().endswith('is starting…'):
            self.status.setText(f"{MODES[self.running_mode].title} is running.")

    # ------------------------------------------------------------ state

    def _schedule_state_save(self) -> None:
        self._save_state_timer.start(500)

    def _save_state(self) -> None:
        self._save_state_timer.stop()
        self._store_form_values()
        gui_state.save(self.state)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.runner.is_running():
            if not self._close_after_stop:
                answer = QMessageBox.question(self, 'Quit CensorTool',
                                              f"{MODES[self.running_mode].title} is still running. Stop it and quit?")
                if answer != QMessageBox.Yes:
                    event.ignore()
                    return
                self._close_after_stop = True
                self.runner.stop()
                self.status.setText('Stopping…')
            event.ignore()  # closes when the mode has stopped
            return
        if self.censor_window is not None:
            self.censor_window.close()
        if self.session is not None:
            self.session.stop()
        self._save_state()
        event.accept()
