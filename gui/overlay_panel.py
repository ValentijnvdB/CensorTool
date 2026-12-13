"""
The main window's Overlay page while overlay mode runs: the censored windows, with buttons to add and remove them.
It talks to the running overlay mode through gui.runner.CommandRunner (overlay mode's --overlay-control, see
app/live/overlay_control.py): commands go out with the command signal, its reports come in with update_state and
show_open_windows.
"""
from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QMenu,
                               QPushButton, QScrollArea, QVBoxLayout, QWidget)

from gui.censor_window import Section
from gui.widgets import ToggleSwitch


def _label(text: str, name: str = '') -> QLabel:
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    label.setWordWrap(True)
    return label


def window_title(window: dict[str, Any]) -> str:
    return window.get('title') or f"Untitled window ({int(window.get('id', 0)):#x})"


class OverlayPanel(QWidget):
    """The censored windows of a running overlay mode; settings_form (locked) is shown folded below them."""
    command = Signal(dict)

    def __init__(self, settings_form: QWidget, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.windows: list[dict[str, Any]] = []
        self.limit = 0
        self._list_dialog: Optional[OpenWindowsDialog] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 12, 0)
        layout.setSpacing(10)

        buttons = QHBoxLayout()
        self.list_button = QPushButton('Choose from list…')
        self.list_button.setToolTip('Choose windows to censor from the open windows.')
        self.list_button.clicked.connect(self._choose_from_list)
        buttons.addWidget(self.list_button)
        self.pick_button = QPushButton('Add window…')
        self.pick_button.setToolTip('Then click the window to censor (right click or Escape cancels).')
        self.pick_button.clicked.connect(lambda: self.command.emit({'cmd': 'pick'}))
        buttons.addWidget(self.pick_button)
        buttons.addStretch(1)
        buttons.addWidget(QLabel('Auto mode'))
        self.auto_switch = ToggleSwitch()
        self.auto_switch.setToolTip('Censor every window of the programs in overlay_auto_programs (config.yml) '
                                    'and the auto programs of the settings.')
        self.auto_switch.toggled.connect(lambda on: self.command.emit({'cmd': 'auto', 'on': on}))
        buttons.addWidget(self.auto_switch)
        layout.addLayout(buttons)

        self.message = QFrame()  # why something did not work (e.g. the window limit), until closed
        self.message.setObjectName('warningBanner')
        row = QHBoxLayout(self.message)
        row.setContentsMargins(12, 8, 6, 8)
        self.message_text = _label('')
        self.message_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.message_text, 1)
        close = QPushButton('✕')
        close.setObjectName('flat')
        close.setToolTip('Close')
        close.clicked.connect(self.message.hide)
        row.addWidget(close, 0, Qt.AlignTop)
        self.message.hide()
        layout.addWidget(self.message)
        self._message_timer = QTimer(self)
        self._message_timer.setSingleShot(True)
        self._message_timer.timeout.connect(self.message.hide)

        self.note = _label('', 'muted')
        layout.addWidget(self.note)
        self.rows = QVBoxLayout()
        self.rows.setSpacing(8)
        layout.addLayout(self.rows)

        self.settings = Section('Settings (used at the next start)', collapsible=True, collapsed=True)
        self.settings.add(settings_form)
        layout.addWidget(self.settings)
        layout.addStretch(1)
        self._fill_rows()

    def release_settings_form(self, form: QWidget) -> None:
        """Take the settings form out (before this panel is deleted; the main window reuses it)."""
        form.setParent(None)

    # ------------------------------------------------------------ reports from overlay mode

    def update_state(self, event: dict[str, Any]) -> None:
        self.windows = [w for w in event.get('windows') or [] if isinstance(w, dict) and 'id' in w]
        self.limit = int(event.get('limit') or 0)
        self.auto_switch.blockSignals(True)
        self.auto_switch.setChecked(bool(event.get('auto')))
        self.auto_switch.blockSignals(False)
        picking = bool(event.get('picking'))
        self.pick_button.setEnabled(not picking)
        self.pick_button.setText('Click a window…' if picking else 'Add window…')
        self._fill_rows()
        if self._list_dialog is not None:
            self._list_dialog.set_censored({w['id'] for w in self.windows})

    MESSAGE_MS = 20000  # a message hides itself after this long

    def show_message(self, event: dict[str, Any]) -> None:
        self.message_text.setText(str(event.get('text') or ''))
        self.message.show()
        self._message_timer.start(self.MESSAGE_MS)

    def show_open_windows(self, event: dict[str, Any]) -> None:
        windows = [w for w in event.get('windows') or [] if isinstance(w, dict) and 'id' in w]
        if self._list_dialog is not None:
            self._list_dialog.set_windows(windows)

    # ------------------------------------------------------------ the list

    def _fill_rows(self) -> None:
        while self.rows.count():
            item = self.rows.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        waiting = [w for w in self.windows if w.get('state') == 'waiting']
        if not self.windows:
            text = 'No windows are censored. Add one with Add window… (then click it) or Choose from list….'
            if self.auto_switch.isChecked():
                text += ' Auto mode censors the windows of the auto programs when they open.'
            self.note.setText(text)
        elif waiting:
            which = f"'{window_title(waiting[0])}' is" if len(waiting) == 1 else f"{len(waiting)} windows are"
            self.note.setText(f"Window limit reached: {which} covered but not censored. Stop censoring another "
                              f"window, or raise the limit: Max windows in Profile settings › Advanced "
                              f"(live_max_windows in config.yml).")
        else:
            self.note.setText('')
        self.note.setVisible(bool(self.note.text()))
        for window in self.windows:
            self.rows.addWidget(self._row(window))

    def _row(self, window: dict[str, Any]) -> QFrame:
        card = QFrame()
        card.setObjectName('card')
        waiting = window.get('state') == 'waiting'
        card.setProperty('off', 'true' if waiting else 'false')
        layout = QHBoxLayout(card)
        layout.setContentsMargins(14, 8, 10, 8)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        title = QLabel(window_title(window))
        title.setStyleSheet('font-weight: 600;')
        title.setToolTip(f"Window {int(window['id']):#x}")
        texts.addWidget(title)
        detail = window.get('program') or 'unknown program'
        if waiting:
            detail += ' · waiting (limit reached)'
        texts.addWidget(_label(detail, 'muted'))
        layout.addLayout(texts, 1)
        wid = window['id']
        if waiting:
            censor = QPushButton('Censor')
            censor.clicked.connect(lambda: self.command.emit({'cmd': 'censor', 'window': wid}))
            layout.addWidget(censor)
            uncensored = QPushButton('Show uncensored')
            uncensored.clicked.connect(lambda: self.command.emit({'cmd': 'remove', 'window': wid}))
            layout.addWidget(uncensored)
        else:
            stop = QPushButton('Stop')
            stop.setToolTip('Stop censoring this window.')
            stop.clicked.connect(lambda: self.command.emit({'cmd': 'remove', 'window': wid}))
            layout.addWidget(stop)
        more = QPushButton('⋯')
        more.setObjectName('flat')
        more.setToolTip('More')
        menu = QMenu(more)
        program = window.get('program')
        always = menu.addAction(f"Always censor {program}" if program else 'Always censor this program')
        always.setEnabled(bool(program))
        always.triggered.connect(lambda: self.command.emit({'cmd': 'always', 'window': wid}))
        more.clicked.connect(lambda: menu.popup(more.mapToGlobal(more.rect().bottomLeft())))
        layout.addWidget(more)
        return card

    # ------------------------------------------------------------ choose from list

    def _choose_from_list(self) -> None:
        if self._list_dialog is None:
            dialog = OpenWindowsDialog(self.window())
            dialog.refresh.connect(lambda: self.command.emit({'cmd': 'list'}))
            dialog.accepted.connect(lambda: [self.command.emit({'cmd': 'add', 'window': w})
                                             for w in dialog.chosen()])
            dialog.finished.connect(lambda _code: setattr(self, '_list_dialog', None))
            self._list_dialog = dialog
        self.command.emit({'cmd': 'list'})
        self._list_dialog.open()

    def close_dialogs(self) -> None:
        if self._list_dialog is not None:
            self._list_dialog.reject()


class OpenWindowsDialog(QDialog):
    """
    The open windows, with a checkbox each; censored ones are checked and cannot be unchecked here. ok_word: the
    OK button's text ('Censor' while overlay runs, 'Choose' before it starts); allow_none: OK works with nothing
    checked (it clears a choice).
    """
    refresh = Signal()

    def __init__(self, parent: Optional[QWidget] = None, ok_word: str = 'Censor', allow_none: bool = False):
        super().__init__(parent)
        self.setWindowTitle('Choose windows to censor')
        self.resize(560, 480)
        self.ok_word = ok_word
        self.allow_none = allow_none
        self.checks: dict[int, QCheckBox] = {}
        self.windows: dict[int, dict[str, Any]] = {}
        self._censored: set[int] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(_label('The open windows. Check the ones to censor.', 'muted'), 1)
        refresh = QPushButton('Refresh')
        refresh.clicked.connect(self.refresh)
        top.addWidget(refresh)
        layout.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self.list_widget = QWidget()
        self.list_layout = QVBoxLayout(self.list_widget)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(6)
        scroll.setWidget(self.list_widget)
        layout.addWidget(scroll, 1)
        self.loading = _label('Reading the open windows…', 'muted')
        self.list_layout.addWidget(self.loading)
        self.list_layout.addStretch(1)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Ok)
        self.ok_button = self.buttons.button(QDialogButtonBox.Ok)
        self.ok_button.setObjectName('primary')
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._update_ok()

    def set_windows(self, windows: list[dict[str, Any]], chosen: Optional[set[int]] = None) -> None:
        """Show these windows; chosen: the ones to check (default: the ones checked now)."""
        chosen = set(self.chosen()) if chosen is None else set(chosen)
        self.windows = {w['id']: w for w in windows}
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        self.checks = {}
        if not windows:
            self.list_layout.addWidget(_label('No windows found.', 'muted'))
        for window in sorted(windows, key=lambda w: ((w.get('program') or '').lower(), window_title(w).lower())):
            wid = window['id']
            program = window.get('program')
            check = QCheckBox(f"{window_title(window)}" + (f"  ({program})" if program else ''))
            check.setProperty('base_text', check.text())
            check.setToolTip(f"Window {int(wid):#x}")
            check.setChecked(wid in chosen)
            check.toggled.connect(self._update_ok)
            self.checks[wid] = check
            self.list_layout.addWidget(check)
        self.list_layout.addStretch(1)
        self.set_censored(self._censored | {w['id'] for w in windows if w.get('censored')})

    def set_censored(self, censored: set[int]) -> None:
        no_longer = self._censored - set(censored)  # stopped meanwhile: not checked, so OK doesn't add it again
        self._censored = set(censored)
        for wid, check in self.checks.items():
            is_censored = wid in self._censored
            check.blockSignals(True)
            if is_censored:
                check.setChecked(True)
            elif wid in no_longer:
                check.setChecked(False)
            check.setEnabled(not is_censored)
            check.setText(check.property('base_text') + ('  · censored' if is_censored else ''))
            check.setToolTip('Censored already: stop it in the list of censored windows.' if is_censored
                             else f"Window {int(wid):#x}")
            check.blockSignals(False)
        self._update_ok()

    def chosen(self) -> list[int]:
        return [wid for wid, check in self.checks.items() if check.isChecked() and wid not in self._censored]

    def chosen_windows(self) -> list[dict[str, Any]]:
        return [self.windows[wid] for wid in self.chosen()]

    def _update_ok(self) -> None:
        count = len(self.chosen())
        self.ok_button.setText(f"{self.ok_word} {count}" if count else self.ok_word)
        self.ok_button.setEnabled(bool(count) or self.allow_none)
