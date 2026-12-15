"""
Where the GUI keeps its files: configs/_gui/ ('_' folders are not profiles, see app.config.list_profiles).

    configs/_gui/gui.yml                        GUI-wide state (last mode and profile, mode settings, ...)
    configs/_gui/<profile>/gui_censor.yml       the GUI's censor settings for the profile (gui.model.censor)
    configs/_gui/<profile>/censor_config.yml    generated from gui_censor.yml; the modes read it (--censor-config)
    configs/_gui/<profile>/cache.yml            the profile's labels and censor styles (gui.model.cache)
    configs/_gui/<profile>/preview/             copies of the pictures in the preview (gui.model.preview)
"""
from __future__ import annotations

from pathlib import Path

import constants

GUI_DIR_NAME = '_gui'


def gui_root() -> Path:
    return constants.profiles_path / GUI_DIR_NAME


def state_file() -> Path:
    return gui_root() / 'gui.yml'


def profile_dir(profile: str) -> Path:
    if not profile or profile.startswith('_') or Path(profile).name != profile or profile in ('.', '..'):
        raise ValueError(f"not a profile name: {profile!r}")
    return gui_root() / profile


def gui_censor_file(profile: str) -> Path:
    return profile_dir(profile) / 'gui_censor.yml'


def censor_config_file(profile: str) -> Path:
    return profile_dir(profile) / 'censor_config.yml'


def preview_dir(profile: str) -> Path:
    return profile_dir(profile) / 'preview'


def cache_file(profile: str) -> Path:
    return profile_dir(profile) / 'cache.yml'
