"""The dialog that copies censor settings from another profile (gui.model.transfer): choose, check, apply."""
from __future__ import annotations

from typing import Callable, Iterable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget, QFrame)

from gui.model import backgrounds, transfer
from gui.model.state import GuiState
from gui.session import ProfileSession
from gui.styles import style_title

TITLE = 'Copy from profile'
PART_TITLES = {'enabled': 'Which features are censored (on or off)',
               'how': 'How they are censored (style, border, overlay, inverse, shape, advanced)',
               'names': 'Names you gave the features',
               'feature_pictures': 'Background pictures of the features',
               'tile_pictures': 'Background pictures of the style, Border, Overlay and Inverse tiles'}


class TransferDialog(QDialog):
    """Copies into the session's profile. Accepted when its settings were changed (copied or undone)."""

    def __init__(self, session: ProfileSession, state: GuiState, save_state: Callable[[], None],
                 styles: Iterable[str], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.session, self.state, self.save_state = session, state, save_state
        self.styles = list(styles)
        self.source: Optional[transfer.Source] = None
        self.plan = transfer.Plan()
        self.setWindowTitle(f"{TITLE} to {session.profile}")
        self.resize(560, 560)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(10)
        row = QHBoxLayout()
        row.addWidget(QLabel('Copy from'))
        self.profiles = QComboBox()
        self.profiles.addItems(transfer.source_profiles(session.profile))
        row.addWidget(self.profiles, 1)
        root.addLayout(row)
        self.boxes: dict[str, QCheckBox] = {}
        for part in transfer.TRANSFER_PARTS:
            box = QCheckBox(PART_TITLES[part])
            box.setChecked(part in state.transfer_parts)
            box.toggled.connect(self._parts_changed)
            root.addWidget(box)
            self.boxes[part] = box

        title = QLabel('What changes')
        title.setObjectName('h2')
        root.addWidget(title)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self.summary)
        root.addWidget(scroll, 1)

        buttons = QHBoxLayout()
        self.undo_button = QPushButton('Undo last copy')
        self.undo_button.setToolTip('Put back the censor settings from before the last copy to this profile.')
        self.undo_button.setVisible(transfer.can_undo(session.profile))
        self.undo_button.clicked.connect(self._undo)
        buttons.addWidget(self.undo_button)
        buttons.addStretch(1)
        cancel = QPushButton('Cancel')
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.apply_button = QPushButton('Apply')
        self.apply_button.setObjectName('primary')
        self.apply_button.clicked.connect(self._apply)
        buttons.addWidget(self.apply_button)
        root.addLayout(buttons)

        self.profiles.currentTextChanged.connect(self._source_changed)
        session.labelsLoaded.connect(self._refresh)
        session.labelsFailed.connect(self._refresh)
        self._source_changed(self.profiles.currentText())

    def parts(self) -> list[str]:
        return [part for part, box in self.boxes.items() if box.isChecked()]

    def _parts_changed(self) -> None:
        self.state.transfer_parts = self.parts()
        self.save_state()
        self._refresh()

    def _source_changed(self, profile: str) -> None:
        self.source = transfer.load_source(profile) if profile else None
        self._refresh()

    def _refresh(self, *_args) -> None:
        self.plan = transfer.Plan()
        session = self.session
        if self.source is None:
            text = ('No other profile has censor settings in the GUI yet. Open one in the GUI first.'
                    if not self.profiles.count() else 'The settings of this profile cannot be read.')
        elif session.labels is None and session.labels_loading():
            text = 'Reading the labels from the models…'
        else:
            labels = session.labels if session.labels is not None else session.config.features
            self.plan = transfer.make_plan(self.source, session.profile, session.config, labels, self.parts(),
                                           self.styles)
            text = self._describe()
        self.summary.setText(text)
        self.apply_button.setEnabled(self.plan.changes())

    def _describe(self) -> str:
        plan = self.plan

        def names(labels: Iterable[str]) -> str:
            return ', '.join(self.session.config.display_name(label) for label in labels)

        lines = []
        if not self.parts():
            lines.append('Nothing is selected to copy.')
        elif not plan.shared:
            lines.append('The profiles have no features with the same label.')
        if plan.switch_on:
            lines.append(f"Switched on: {names(plan.switch_on)}")
        if plan.switch_off:
            lines.append(f"Switched off (no longer censored): {names(plan.switch_off)}")
        if plan.how:
            lines.append(f"Settings copied (how they are censored): {names(plan.how)}")
        if plan.missing_styles:
            missing = ', '.join(f"{self.session.config.display_name(label)} ({style_title(style)})"
                                for label, style in plan.missing_styles.items())
            lines.append(f"Censor style not copied, because this profile can't use it: {missing}")
        if plan.names:
            renamed = ', '.join(f"{self.session.config.display_name(label)} → {name}"
                                for label, name in plan.names.items())
            lines.append(f"Renamed: {renamed}")
        if plan.feature_pictures:
            lines.append(f"New feature pictures: {names(plan.feature_pictures)}")
        if plan.tile_pictures:
            tiles = ', '.join(style_title(key) if kind == 'style' else key.title()
                              for kind, key in plan.tile_pictures)
            lines.append(f"New pictures on the tiles: {tiles}")
        if self.parts() and plan.shared and not plan.changes():
            lines.append('Nothing: these settings are already the same.')
        if plan.skipped:
            lines.append(f"Skipped, not in this profile: {', '.join(plan.skipped)}")
        return '\n\n'.join(lines)

    def _saved(self) -> None:
        """Save the new settings, then delete the pictures no tile uses any more."""
        self.session.save_now()
        backgrounds.remove_unused(self.session.profile, self.session.config.all_backgrounds())

    def _apply(self) -> None:
        try:
            transfer.apply_plan(self.plan, self.source, self.session.profile, self.session.config)
            self._saved()
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, TITLE, f"Could not copy the settings: {e}")
            return
        self.accept()

    def _undo(self) -> None:
        answer = QMessageBox.question(self, 'Undo last copy',
                                      f"Put back the censor settings of {self.session.profile} from before the last "
                                      'copy? Changes made to them since then are lost too.')
        if answer != QMessageBox.Yes:
            return
        try:
            self.session.config = transfer.undo(self.session.profile)
            if self.session.labels is not None:
                self.session.config.sync_labels(self.session.labels)
            self._saved()
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, 'Undo last copy', f"Could not put the settings back: {e}")
            return
        transfer.forget_undo(self.session.profile)
        self.accept()
