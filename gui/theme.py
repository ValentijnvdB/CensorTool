"""The GUI's dark theme: colors and the Qt style sheet."""
from __future__ import annotations

from pathlib import Path

ASSETS = Path(__file__).parent / "assets"

BG = '#14161b'
SURFACE = '#1c1f26'
SURFACE_2 = '#242833'
BORDER = '#2f3441'
BORDER_HOVER = '#465066'
TEXT = '#e7e9ee'
MUTED = '#9198a6'
ACCENT = '#5b8cff'
ACCENT_SOFT = '#1f2c4d'
DANGER = '#ff5c6c'
DANGER_SOFT = '#4a1f26'
WARNING = '#f0b44c'
TOGGLE_OFF = '#3a3f4c'
OFF_BORDER = '#23272f'

STYLE_SHEET = f"""
* {{
    color: {TEXT};
    font-size: 10pt;
}}
QMainWindow, QDialog, QWidget#page {{
    background: {BG};
}}
QLabel#h1 {{
    font-size: 17pt;
    font-weight: 600;
}}
QLabel#h2 {{
    font-size: 12.5pt;
    font-weight: 600;
}}
QLabel#muted, QLabel#tileDescription {{
    color: {MUTED};
}}
QLabel#error {{
    color: {DANGER};
}}

/* tiles: modes, features, styles */
QPushButton#tile {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    text-align: left;
    padding: 0px;
}}
QPushButton#tile:hover {{
    border-color: {BORDER_HOVER};
}}
/* a switched-off feature (or border/overlay/inverse): flatter and grey, so the ones that are on stand out */
QPushButton#tile[off="true"] {{
    background: {BG};
    border: 1px solid {OFF_BORDER};
}}
QPushButton#tile[off="true"]:hover {{
    border-color: {BORDER};
}}
QPushButton#tile[off="true"] QLabel#tileTitle {{
    color: {MUTED};
    font-weight: 500;
}}
QPushButton#tile:checked {{
    background: {ACCENT_SOFT};
    border: 2px solid {ACCENT};
}}
QPushButton#tile:disabled {{
    background: {BG};
    border-color: {SURFACE_2};
}}
QLabel#tileTitle {{
    font-size: 11.5pt;
    font-weight: 600;
    background: transparent;
}}

/* buttons */
QPushButton {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 6px 14px;
}}
QPushButton:hover {{
    border-color: {BORDER_HOVER};
}}
QPushButton:pressed {{
    background: {SURFACE};
}}
QPushButton:disabled {{
    color: {MUTED};
    background: {SURFACE};
}}
QPushButton#primary {{
    background: {ACCENT};
    border: none;
    color: white;
    font-weight: 600;
    padding: 9px 28px;
}}
QPushButton#primary:hover {{
    background: #6f9aff;
}}
QPushButton#danger {{
    background: {DANGER};
    border: none;
    color: white;
    font-weight: 600;
    padding: 9px 28px;
}}
QPushButton#flat {{
    background: transparent;
    border: none;
    color: {MUTED};
    padding: 4px 6px;
}}
QPushButton#flat:hover {{
    color: {TEXT};
}}

/* inputs */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 5px 8px;
    selection-background-color: {ACCENT};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {MUTED};
    background: {BG};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox::down-arrow {{
    image: url({(ASSETS / 'chevron-down.svg').as_posix()});
    width: 12px;
    height: 12px;
}}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT_SOFT};
    outline: none;
}}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 0px;
    border: none;
}}
QPlainTextEdit#log {{
    font-family: monospace;
    font-size: 9pt;
    color: {MUTED};
}}
QProgressBar {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 7px;
    text-align: center;
    min-height: 16px;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 6px;
}}
QToolTip {{
    background: {SURFACE_2};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 4px;
}}
QScrollArea, QScrollArea > QWidget > QWidget {{
    background: transparent;
    border: none;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0px;
}}
QFrame#banner {{
    background: {ACCENT_SOFT};
    border: 1px solid {ACCENT};
    border-radius: 8px;
}}
QFrame#card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame#card[off="true"] {{
    background: {BG};
    border-color: {OFF_BORDER};
}}
QFrame#warningBanner {{
    background: #3a3020;
    border: 1px solid {WARNING};
    border-radius: 8px;
}}
QLabel#warning {{
    color: {WARNING};
}}
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {BORDER};
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 8px 18px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    color: {TEXT};
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover:!selected {{
    color: {TEXT};
}}
QFrame#separator {{
    background: {BORDER};
    border: none;
    min-height: 1px;
    max-height: 1px;
}}
"""
