"""The censor styles a profile can use, their defaults, and the editor for their settings."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from PySide6.QtWidgets import QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from gui.model.censor import builtin_defaults, custom_style_name
from gui.model.style_settings import SETTINGS_FILE
from gui.model.options import (BUILTIN_STYLES, CustomStyleOptions, OptionSpec, builtin_style_options,
                               custom_style_options, defaults)
from gui.widgets import OptionForm

TITLES = {'blur': 'Blur', 'pixel': 'Pixelate', 'bar': 'Bar', 'debug': 'Debug'}
CUSTOM_TITLES = {'ai_remove': 'AI remove'}  # custom styles whose folder name reads badly as a title
# the order of the style tiles; custom styles follow, alphabetically
ORDER = ('blur', 'pixel', 'bar', 'debug')
DESCRIPTIONS = {
    'debug': 'Draws the outline, label and score instead of censoring. For tuning.',
}


def style_title(style: str) -> str:
    name = custom_style_name(style)
    if name is not None:
        return CUSTOM_TITLES.get(name) or name.replace('_', ' ').capitalize()
    return TITLES.get(style, style)


class StyleCatalog:
    """The styles of a profile (built-in ones and the custom ones its backend can run)."""

    def __init__(self, styles: list[str], styles_dir: Path):
        builtin = [s for s in ORDER if s in styles]
        custom = sorted(s for s in styles if custom_style_name(s) is not None)
        self.styles = builtin + custom
        self.styles_dir = Path(styles_dir)
        self._custom: dict[str, CustomStyleOptions] = {}

    @staticmethod
    def is_custom(style: str) -> bool:
        return custom_style_name(style) is not None

    def is_available(self, style: str) -> bool:
        return style in self.styles

    def icon(self, style: str) -> Optional[Path]:
        """A custom style's icon file (icon.svg or icon.png in its folder), or None."""
        name = custom_style_name(style)
        if name is None:
            return None
        from gui.style_swatch import custom_icon
        return custom_icon(self.styles_dir, name)

    def custom_options(self, style: str) -> CustomStyleOptions:
        if style not in self._custom:
            self._custom[style] = custom_style_options(self.styles_dir, custom_style_name(style))
        return self._custom[style]

    def specs(self, style: str) -> Optional[list[OptionSpec]]:
        """The option descriptions of a style; None for a custom style without options.yml."""
        if style in BUILTIN_STYLES:
            return builtin_style_options(style)
        return self.custom_options(style).specs

    def defaults(self, style: str) -> dict[str, Any]:
        """What a feature gets the first time it selects this style."""
        if style in BUILTIN_STYLES:
            return builtin_defaults(style)
        specs = self.specs(style)
        return defaults(specs) if specs else {}

    def settings_editor(self, style: str, settings: dict[str, Any],
                        on_change: Callable[[dict[str, Any]], None]) -> QWidget:
        """
        A widget that edits a style's settings: a form, a YAML editor for a custom style without options.yml, or
        a note when the style has no settings. on_change gets the new settings after every valid edit.
        """
        specs = self.specs(style)
        if specs is None:
            return YamlOptionsEditor(settings, on_change)
        if not specs:
            text = DESCRIPTIONS.get(style, 'This style has no options.')
            name = custom_style_name(style)
            if name is not None and (self.styles_dir / name / SETTINGS_FILE).is_file():
                text += ' Its own settings (settings.yml, for every profile) are under the gear › Custom styles.'
            note = QLabel(text)
            note.setObjectName('muted')
            note.setWordWrap(True)
            return note
        form = OptionForm(specs, settings)
        shown = {spec.key for spec in specs}
        edited: set[str] = set()

        def changed(key: str) -> None:
            # (an auto option set back to auto is left out: so are the form's keys that values() does not give)
            edited.add(key)
            new = {k: v for k, v in settings.items() if k not in shown}
            new.update(form.values())
            # options not edited keep their saved value exactly, not as the form shows it (rounded, clamped)
            new.update({k: settings[k] for k in shown - edited if k in settings})
            on_change(new)
        form.valuesChanged.connect(changed)
        return form


class YamlOptionsEditor(QWidget):
    """The options of a custom style without options.yml, as a YAML mapping."""

    def __init__(self, settings: dict[str, Any], on_change: Callable[[dict[str, Any]], None],
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.on_change = on_change
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("This style has no options.yml. Its options, as YAML (e.g. radius: 12):")
        hint.setObjectName('muted')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.edit = QPlainTextEdit()
        self.edit.setPlainText(yaml.safe_dump(settings, sort_keys=False) if settings else '')
        self.edit.setFixedHeight(120)
        self.edit.textChanged.connect(self._changed)
        layout.addWidget(self.edit)
        self.error = QLabel('')
        self.error.setObjectName('error')
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)

    def _changed(self) -> None:
        text = self.edit.toPlainText()
        try:
            value = yaml.safe_load(text) if text.strip() else {}
            if not isinstance(value, dict):
                raise ValueError('it must be a mapping, one "option: value" per line')
            if {'type', 'name'} & set(value):
                raise ValueError("'type' and 'name' cannot be options")
        except (yaml.YAMLError, ValueError) as e:
            self.error.setText(f"Not saved: {e}")
            self.error.show()
            return
        self.error.hide()
        self.on_change(value)
