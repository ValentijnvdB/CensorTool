"""
The profile settings window: the profile's pipeline.yml (backend, device, models, eye bars) and config.yml (video,
live, server and ComfyUI settings), in a Simple and an Advanced tab. Changes are written when Save is pressed.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

import constants
from app.config import ProfileError
from gui.model.profile_settings import (CONFIG_SETTINGS, LANDMARK_SETTINGS, MODEL_SETTINGS, PIPELINE_SETTINGS,
                                        ProfileSettings, Setting, groups, settings_for)
from gui.widgets import InvalidValue, OptionForm, PathEdit, ToggleSwitch

ONNX_FILTER = 'ONNX models (*.onnx);;All files (*)'
FORM_MAX_WIDTH = 760


def _label(text: str, name: str = '') -> QLabel:
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    label.setWordWrap(True)
    return label


def _set_off(frame: QFrame, off: bool) -> None:
    frame.setProperty('off', 'true' if off else 'false')
    frame.style().unpolish(frame)
    frame.style().polish(frame)


class ProfileSettingsDialog(QDialog):
    """
    Edits a ProfileSettings. face_labels: the face labels the profile's models produce (for new eye bars), when
    known.
    """

    def __init__(self, settings: ProfileSettings, face_labels: Optional[list[str]] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.settings = settings
        self.face_labels = face_labels or []
        self.field_errors: dict[tuple[int, str], str] = {}  # (id of the mapping, key) -> why it was not written
        self.setWindowTitle(f"Profile settings: {settings.profile}")
        self.resize(940, 760)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(10)
        title = _label(f"Profile: {settings.profile}", 'h1')
        root.addWidget(title)
        root.addWidget(_label(f"{settings.pipeline_file.parent}", 'muted'))

        self.tabs = QTabWidget()
        self.simple_scroll, self.advanced_scroll = self._scroll(), self._scroll()
        self.tabs.addTab(self.simple_scroll, 'Simple')
        self.tabs.addTab(self.advanced_scroll, 'Advanced')
        self.tabs.currentChanged.connect(lambda _i: self._rebuild())
        root.addWidget(self.tabs, 1)

        self.errors = _label('', 'error')
        self.warnings = _label('', 'warning')
        root.addWidget(self.errors)
        root.addWidget(self.warnings)

        buttons = QHBoxLayout()
        buttons.addWidget(_label("Model and backend changes are used the next time a mode starts.", 'muted'), 1)
        cancel = QPushButton('Cancel')
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.save_button = QPushButton('Save')
        self.save_button.setObjectName('primary')
        self.save_button.clicked.connect(self._save)
        buttons.addWidget(self.save_button)
        root.addLayout(buttons)

        self._rebuild()

    @staticmethod
    def _scroll() -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        return scroll

    # ------------------------------------------------------------ building

    def _rebuild(self) -> None:
        """Build the current tab again from the settings (after switching tabs or adding/removing a model)."""
        scroll = self.advanced_scroll if self.tabs.currentIndex() == 1 else self.simple_scroll
        value = scroll.verticalScrollBar().value()
        page = QWidget()
        page.setObjectName('page')
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 14, 14, 14)
        layout.setSpacing(10)
        if scroll is self.simple_scroll:
            self._build_simple(layout)
        else:
            self._build_advanced(layout)
        layout.addStretch(1)
        old = scroll.takeWidget()
        if old is not None:
            old.hide()
            old.deleteLater()
        scroll.setWidget(page)
        scroll.verticalScrollBar().setValue(value)
        self._update_problems()

    def _form(self, mapping_of: Callable[[], Any], items: list[Setting], **kwargs) -> OptionForm:
        """A form for some settings of a mapping (mapping_of gives it, also when it does not exist yet)."""
        specs = [s.spec for s in items]
        by_key = {s.key: s for s in items}
        form = OptionForm(specs, ProfileSettings.values(mapping_of(), items), **kwargs)
        form.setMaximumWidth(FORM_MAX_WIDTH)
        for setting in items:
            widget = form.widgets[setting.key]
            if setting.unset == '' and isinstance(widget, QLineEdit):
                widget.setPlaceholderText("The profile's setting")
            elif setting.key in ('imgsz', 'live_input_size') and isinstance(widget, QSpinBox):
                widget.setSpecialValueText('From the model' if setting.key == 'imgsz' else 'From the pipeline')
                widget.setSingleStep(32)
        form.valuesChanged.connect(lambda key, form=form: self._form_changed(form, mapping_of, by_key[key]))
        return form

    def _form_changed(self, form: OptionForm, mapping_of: Callable[[], Any], setting: Setting) -> None:
        value = form.values()[setting.key]
        mapping = mapping_of()
        where = (id(mapping), setting.key)
        if isinstance(value, InvalidValue):
            self.field_errors[where] = f"{setting.spec.label}: {value}"
        else:
            self.field_errors.pop(where, None)
            self.settings.set_value(mapping, setting, value)
        self._update_problems()

    def _heading(self, layout: QVBoxLayout, text: str, top: int = 8) -> None:
        if top:
            layout.addSpacing(top)
        layout.addWidget(_label(text, 'h2'))

    def _build_simple(self, layout: QVBoxLayout) -> None:
        s = self.settings
        self._heading(layout, 'Pipeline', top=0)
        layout.addWidget(self._form(lambda: s.pipeline, settings_for(PIPELINE_SETTINGS, False)))

        header = QHBoxLayout()
        header.addWidget(_label('Models', 'h2'))
        header.addStretch(1)
        add = QPushButton('Add model…')
        add.clicked.connect(self._add_model)
        header.addWidget(add)
        layout.addSpacing(8)
        layout.addLayout(header)
        layout.addWidget(_label("A model that is switched off stays in pipeline.yml (enabled: false). Its labels "
                                "are not available while it is off.", 'muted'))
        for index in range(len(s.models)):
            layout.addWidget(self._model_card(index))

        layout.addSpacing(8)
        layout.addWidget(_label('Eye bars', 'h2'))
        layout.addWidget(self._landmarks_card())

        for group in groups(CONFIG_SETTINGS, False):
            self._heading(layout, group)
            layout.addWidget(self._form(lambda: s.config, settings_for(CONFIG_SETTINGS, False, group),
                                        file_filters={}, start_dirs={}))

    def _card(self, entry) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName('card')
        _set_off(card, entry is not None and not self.settings.is_enabled(entry))
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        return card, layout

    def _enabled_switch(self, entry, card: QFrame) -> ToggleSwitch:
        switch = ToggleSwitch(checked=self.settings.is_enabled(entry))
        switch.setToolTip('Switch this model on or off.')

        def toggled(on: bool) -> None:
            self.settings.set_enabled(entry, on)
            _set_off(card, not on)
            self._update_problems()
        switch.toggled.connect(toggled)
        return switch

    def _model_card(self, index: int) -> QFrame:
        s = self.settings
        model = s.models[index]
        card, layout = self._card(model)

        top = QHBoxLayout()
        top.addWidget(self._enabled_switch(model, card))
        name = QLineEdit(str(model.get('name') or ''))
        name.setPlaceholderText(s.model_title(index))
        name.setToolTip(MODEL_SETTINGS[0].spec.description)
        name.setMaximumWidth(260)
        name_setting = MODEL_SETTINGS[0]
        name.textChanged.connect(lambda text: (s.set_value(model, name_setting, text), self._update_problems()))
        top.addWidget(name)
        preset = _label('', 'muted')
        top.addWidget(preset, 1)
        remove = QPushButton('Remove')
        remove.setObjectName('flat')
        remove.clicked.connect(lambda: self._remove_model(index))
        top.addWidget(remove)
        layout.addLayout(top)

        path = PathEdit('file', str(model.get('path') or ''), file_filter=ONNX_FILTER,
                        start_dir=str(constants.model_root))
        path.setToolTip(MODEL_SETTINGS[1].spec.description)

        def show_preset() -> None:
            title = s.preset_title(model)
            preset.setText(f"Recommended settings: {title}" if title else '')
        show_preset()

        def path_changed(text: str) -> None:
            s.set_model_path(index, text.strip())
            show_preset()
            self._update_problems()
        path.textChanged.connect(path_changed)
        layout.addWidget(path)
        return card

    def _landmarks_card(self) -> QWidget:
        s = self.settings
        entry = s.landmarks
        if entry is None:
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(_label("Black bars over the eyes (the 'eyes' label), found on every detected face. "
                                 "Needs a PFLD landmark model (docs/models.md).", 'muted'), 1)
            add = QPushButton('Add eye bars…')
            add.clicked.connect(self._add_landmarks)
            row.addWidget(add)
            return holder
        card, layout = self._card(entry)
        top = QHBoxLayout()
        top.addWidget(self._enabled_switch(entry, card))
        runs = ', '.join(f'{k} → {v}' for k, v in dict(entry.get('run_on') or {}).items())
        top.addWidget(_label(f"Eye bars ({runs})" if runs else 'Eye bars'), 1)
        remove = QPushButton('Remove')
        remove.setObjectName('flat')
        remove.clicked.connect(self._remove_landmarks)
        top.addWidget(remove)
        layout.addLayout(top)
        path = PathEdit('file', str(entry.get('path') or ''), file_filter=ONNX_FILTER,
                        start_dir=str(constants.model_root))
        path_setting = LANDMARK_SETTINGS[0]
        path.textChanged.connect(lambda text: (s.set_value(entry, path_setting, text), self._update_problems()))
        layout.addWidget(path)
        return card

    def _build_advanced(self, layout: QVBoxLayout) -> None:
        s = self.settings
        self._heading(layout, 'Pipeline', top=0)
        layout.addWidget(self._form(lambda: s.pipeline, settings_for(PIPELINE_SETTINGS, True)))
        for index in range(len(s.models)):
            model = s.models[index]
            title = f"Model: {s.model_title(index)}"
            if not s.is_enabled(model):
                title += ' (off)'
            self._heading(layout, title)
            preset = s.preset_title(model)
            if preset:
                layout.addWidget(_label(f"Recommended settings: {preset} (gui/model_presets.yml).", 'muted'))
            layout.addWidget(self._form(lambda model=model: model, settings_for(MODEL_SETTINGS, True)))
        if s.landmarks is not None:
            self._heading(layout, 'Eye bars' + ('' if s.is_enabled(s.landmarks) else ' (off)'))
            layout.addWidget(self._form(lambda: s.landmarks, settings_for(LANDMARK_SETTINGS, True)))
        for group in groups(CONFIG_SETTINGS, True):
            self._heading(layout, group)
            layout.addWidget(self._form(lambda: s.config, settings_for(CONFIG_SETTINGS, True, group)))

    # ------------------------------------------------------------ actions

    def _choose_model_file(self, title: str) -> str:
        path, _ = QFileDialog.getOpenFileName(self, title, str(constants.model_root), ONNX_FILTER)
        return path

    def _add_model(self) -> None:
        path = self._choose_model_file('Add a model')
        if path:
            self.settings.add_model(path)
            self._rebuild()

    def _remove_model(self, index: int) -> None:
        title = self.settings.model_title(index)
        answer = QMessageBox.question(self, 'Remove model', f"Remove {title} from this profile? (To keep its "
                                      "settings, switch it off instead.)")
        if answer == QMessageBox.Yes:
            self.settings.remove_model(index)
            self._rebuild()

    def _add_landmarks(self) -> None:
        path = self._choose_model_file('Choose the eye landmark model')
        if path:
            faces = [label for label in self.face_labels if 'face' in label.lower()]
            self.settings.add_landmarks(path, faces)
            self._rebuild()

    def _remove_landmarks(self) -> None:
        if QMessageBox.question(self, 'Remove eye bars', 'Remove the eye bars from this profile?') \
                == QMessageBox.Yes:
            self.settings.remove_landmarks()
            self._rebuild()

    # ------------------------------------------------------------ problems and saving

    def _update_problems(self) -> None:
        errors, warnings = self.settings.problems()
        errors = list(self.field_errors.values()) + errors
        self.errors.setText('\n'.join(errors))
        self.errors.setVisible(bool(errors))
        self.warnings.setText('\n'.join(warnings))
        self.warnings.setVisible(bool(warnings))
        changed = self.settings.changed()
        self.save_button.setEnabled(changed and not errors)
        self.save_button.setToolTip('Fix the problems first.' if errors else '' if changed else 'Nothing changed.')

    def _save(self) -> None:
        try:
            self.settings.save()
        except OSError as e:
            QMessageBox.critical(self, 'Profile settings', f"Could not save: {e}")
            return
        self.accept()

    def reject(self) -> None:
        if self.settings.changed():
            answer = QMessageBox.question(self, 'Profile settings', 'Discard the changes?')
            if answer != QMessageBox.Yes:
                return
        super().reject()


def open_profile_settings(profile: str, face_labels: Optional[list[str]], parent: QWidget) -> bool:
    """Show the profile settings window; True when changes were saved."""
    try:
        settings = ProfileSettings(profile)
    except ImportError:
        QMessageBox.critical(parent, 'Profile settings', "Profile settings needs ruamel.yaml:\n"
                             "pip install -r requirements-ui.txt")
        return False
    except (OSError, ValueError, ProfileError) as e:
        QMessageBox.critical(parent, 'Profile settings', f"Could not read the profile's settings:\n{e}")
        return False
    dialog = ProfileSettingsDialog(settings, face_labels, parent)
    return dialog.exec() == QDialog.Accepted
