"""
The settings popup (the gear): Censoring (the profile's global censor settings: inverse censoring, merging, watermark
and folders) and General (what the feature tiles show, for every profile).
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton, QTabWidget,
                               QVBoxLayout, QWidget)

from gui.model.censor import GuiCensorConfig
from gui.model.options import OptionSpec
from gui.model.state import GuiState
from gui.styles import StyleCatalog, style_title
from gui.widgets import OptionForm, ToggleSwitch

DEFAULT_DIR_HINT = '(default)'

INVERSE_STYLES = ('blur', 'pixel', 'bar')  # plus custom styles: censor_config_schema.INVERSE_CENSOR_STYLES


def _switch_row(switch: ToggleSwitch) -> QWidget:
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(switch)
    row.addStretch(1)
    return holder


class GlobalSettingsDialog(QDialog):
    """
    Edits config.globals in place (changed is emitted after every edit) and, with a state, the General settings in
    it (displayChanged).
    """
    changed = Signal()
    displayChanged = Signal()

    def __init__(self, config: GuiCensorConfig, catalog: StyleCatalog, parent: Optional[QWidget] = None,
                 state: Optional[GuiState] = None):
        super().__init__(parent)
        self.setWindowTitle('Settings')
        self.setMinimumWidth(480)
        self.config = config
        self.catalog = catalog
        self.state = state
        g = config.globals

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(12)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)
        censor_page = QWidget()
        root = QVBoxLayout(censor_page)
        root.setContentsMargins(6, 14, 6, 6)
        root.setSpacing(12)
        self.tabs.addTab(censor_page, 'Censoring')
        if state is not None:
            self.tabs.addTab(self._build_general_page(state), 'General')

        title = QLabel('Inverse censoring')
        title.setObjectName('h2')
        root.addWidget(title)
        hint = QLabel('Features with Inverse stay visible; everything else is censored with this style.')
        hint.setObjectName('muted')
        hint.setWordWrap(True)
        root.addWidget(hint)

        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        self.inverse_combo = QComboBox()
        self.inverse_styles = [s for s in catalog.styles if s in INVERSE_STYLES or catalog.is_custom(s)]
        if g.inverse_style not in self.inverse_styles:
            self.inverse_styles.append(g.inverse_style)  # e.g. a custom style that is no longer installed
        for style in self.inverse_styles:
            self.inverse_combo.addItem(style_title(style))
        self.inverse_combo.setCurrentIndex(self.inverse_styles.index(g.inverse_style))
        self.inverse_combo.currentIndexChanged.connect(self._inverse_style_changed)
        form.addRow('Style', self.inverse_combo)
        self.force_inverse = self._switch(g.force_inverse_censor, 'force_inverse_censor')
        form.addRow('Always', _switch_row(self.force_inverse))
        self.force_inverse.setToolTip('Apply the inverse censor even when no inverse feature is found.')
        root.addLayout(form)
        self.inverse_form_holder = QVBoxLayout()
        root.addLayout(self.inverse_form_holder)
        self.inverse_form: Optional[QWidget] = None
        self._build_inverse_form()

        title = QLabel('Overlapping areas')
        title.setObjectName('h2')
        root.addWidget(title)
        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        self.merge_borders = self._switch(g.merge_overlapping_borders, 'merge_overlapping_borders')
        form.addRow('One border around overlaps', _switch_row(self.merge_borders))
        self.merge_switches: dict[str, ToggleSwitch] = {}
        for style in catalog.styles:
            switch = ToggleSwitch(checked=g.merge_overlapping_areas.get(style, True))
            switch.toggled.connect(lambda on, style=style: self._merge_area_changed(style, on))
            self.merge_switches[style] = switch
            form.addRow(f"Merge {style_title(style)} areas", _switch_row(switch))
        root.addLayout(form)

        title = QLabel('Other')
        title.setObjectName('h2')
        root.addWidget(title)
        self.other_form = OptionForm([
            OptionSpec('enable_watermark', 'bool', False, label='Watermark',
                       description='Add a small "Censored using CensorTool" watermark.'),
            OptionSpec('stickers_dir', 'dir', '', label='Stickers folder',
                       description='data/stickers or one of its subfolders. Empty: data/stickers.'),
            OptionSpec('custom_styles_dir', 'dir', '', label='Custom styles folder',
                       description='The folder with custom censor styles. Empty: data/custom_censor_style.'),
        ], {'enable_watermark': g.enable_watermark, 'stickers_dir': g.stickers_dir or '',
            'custom_styles_dir': g.custom_styles_dir or ''})
        self.other_form.valuesChanged.connect(self._other_changed)
        root.addWidget(self.other_form)
        root.addStretch(1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        close = QPushButton('Close')
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        outer.addLayout(buttons)

    def _build_general_page(self, state: GuiState) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 14, 6, 6)
        layout.setSpacing(12)
        title = QLabel('Tiles')
        title.setObjectName('h2')
        layout.addWidget(title)
        hint = QLabel('What the tiles show, for every profile. Hidden background pictures are kept. Style '
                      'pictures: the style, Border, Overlay and Inverse tiles.')
        hint.setObjectName('muted')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        self.display_switches: dict[str, ToggleSwitch] = {}
        for key, text in (('show_backgrounds', 'Feature background pictures'),
                          ('show_style_backgrounds', 'Style background pictures'),
                          ('show_style_pictures', 'Censor style picture'),
                          ('show_style_names', 'Censor style name')):
            switch = ToggleSwitch(checked=getattr(state, key))
            switch.toggled.connect(lambda on, key=key: self._set_display(key, on))
            self.display_switches[key] = switch
            form.addRow(text, _switch_row(switch))
        layout.addLayout(form)
        layout.addStretch(1)
        return page

    def _set_display(self, key: str, on: bool) -> None:
        setattr(self.state, key, on)
        self.displayChanged.emit()

    def _switch(self, checked: bool, attribute: str) -> ToggleSwitch:
        switch = ToggleSwitch(checked=checked)
        switch.toggled.connect(lambda on: self._set(attribute, on))
        return switch

    def _set(self, attribute: str, value) -> None:
        setattr(self.config.globals, attribute, value)
        self.changed.emit()

    def _merge_area_changed(self, style: str, on: bool) -> None:
        areas = self.config.globals.merge_overlapping_areas
        if on:
            areas.pop(style, None)  # true is the default
        else:
            areas[style] = False
        self.changed.emit()

    def _inverse_style_changed(self, index: int) -> None:
        self.config.select_inverse_style(self.inverse_styles[index], self.catalog.defaults)
        self._build_inverse_form()
        self.changed.emit()

    def _build_inverse_form(self) -> None:
        if self.inverse_form is not None:
            self.inverse_form_holder.removeWidget(self.inverse_form)
            self.inverse_form.hide()
            self.inverse_form.deleteLater()
        g = self.config.globals
        settings = g.inverse_style_settings[g.inverse_style]
        self.inverse_form = self.catalog.settings_editor(g.inverse_style, settings, self._inverse_settings_changed)
        self.inverse_form_holder.addWidget(self.inverse_form)

    def _inverse_settings_changed(self, values: dict) -> None:
        g = self.config.globals
        g.inverse_style_settings[g.inverse_style] = values
        self.changed.emit()

    def _other_changed(self, key: str) -> None:
        value = self.other_form.values()[key]
        if key == 'enable_watermark':
            self.config.globals.enable_watermark = value
        else:
            setattr(self.config.globals, key, value.strip() or None)
        self.changed.emit()


def open_global_settings(config: GuiCensorConfig, catalog: StyleCatalog, parent: QWidget,
                         on_change: Callable[[], None], state: Optional[GuiState] = None,
                         on_display_change: Optional[Callable[[], None]] = None) -> GlobalSettingsDialog:
    dialog = GlobalSettingsDialog(config, catalog, parent, state)
    dialog.changed.connect(on_change)
    if on_display_change is not None:
        dialog.displayChanged.connect(on_display_change)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.show()
    return dialog
