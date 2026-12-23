"""
Copying censor settings from another profile (once, the profiles stay independent): which features are censored, how
they are censored, their custom names, and the tiles' background pictures. Only features with the same
label (not the custom name) in both profiles change.

The settings from before the last copy are kept in configs/_gui/<profile>/backup/before_copy/, so it can be undone.
"""
from __future__ import annotations

import copy
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import constants
from app.config import list_profiles

from . import backgrounds, cache, censor, paths
from .censor import GuiCensorConfig, custom_style_name

# What can be copied, in the order the GUI shows it.
TRANSFER_PARTS = ('enabled', 'how', 'names', 'feature_pictures', 'tile_pictures')
DEFAULT_PARTS = ('enabled', 'names', 'feature_pictures', 'tile_pictures')


@dataclass(frozen=True)
class Source:
    """The profile that is copied from: its saved settings and its labels."""
    profile: str
    config: GuiCensorConfig
    labels: list[str]


@dataclass
class Plan:
    """What a copy will change."""
    shared: list[str] = field(default_factory=list)           # labels both profiles have
    skipped: list[str] = field(default_factory=list)          # the source's labels this profile does not have
    switch_on: list[str] = field(default_factory=list)
    switch_off: list[str] = field(default_factory=list)
    how: list[str] = field(default_factory=list)              # labels whose style or other settings change
    missing_styles: dict[str, str] = field(default_factory=dict)  # label -> style this profile can't use: style kept
    names: dict[str, str] = field(default_factory=dict)       # label -> its new custom name
    feature_pictures: list[str] = field(default_factory=list)
    tile_pictures: list[tuple[str, str]] = field(default_factory=list)  # ('style' or 'extra', key)

    def changes(self) -> bool:
        return bool(self.switch_on or self.switch_off or self.how or self.names or self.feature_pictures
                    or self.tile_pictures)


def source_profiles(target: str) -> list[str]:
    """The other profiles that have GUI censor settings."""
    return [p for p in list_profiles() if p != target and paths.gui_censor_file(p).is_file()]


def load_source(profile: str) -> Optional[Source]:
    """A profile to copy from; None if it has no GUI censor settings."""
    config = censor.load(profile)
    if config is None:
        return None
    # The saved settings also hold labels of earlier models: leave those out when the current ones are known
    pipeline_file = constants.profiles_path / profile / 'pipeline.yml'
    info = cache.cached_labels(profile, pipeline_file) if pipeline_file.is_file() else None
    labels = [label for label in config.features if info is None or label in info.labels]
    return Source(profile, config, labels)


def _how(feature: censor.FeatureSettings, with_style: bool) -> dict[str, Any]:
    keys = ['border_enabled', 'border', 'overlay_enabled', 'overlay_type', 'overlay_settings', 'inverse', 'advanced']
    return {key: getattr(feature, key) for key in keys + (['style', 'style_settings'] if with_style else [])}


def _new_picture(source: Source, target: str, theirs: Optional[dict], ours: Optional[dict]) -> bool:
    """Whether the source has a picture for a tile that the target does not already show the same way."""
    if backgrounds.image_path(source.profile, theirs) is None:
        return False
    return theirs != ours or backgrounds.image_path(target, ours) is None


def make_plan(source: Source, target: str, config: GuiCensorConfig, labels: Iterable[str], parts: Iterable[str],
              styles: Iterable[str]) -> Plan:
    """
    What copying parts (of TRANSFER_PARTS) from source to the target profile changes. config, labels and styles are
    the target's settings, labels and usable censor styles.
    """
    parts, styles = set(parts), set(styles)
    ours = {label for label in labels if label in config.features}
    plan = Plan(shared=sorted(label for label in source.labels if label in ours),
                skipped=sorted(label for label in source.labels if label not in ours))
    for label in plan.shared:
        src, dst = source.config.features[label], config.features[label]
        if 'enabled' in parts and src.enabled != dst.enabled:
            (plan.switch_on if src.enabled else plan.switch_off).append(label)
        if 'how' in parts:
            usable = src.style in styles
            if not usable:
                plan.missing_styles[label] = src.style
            if _how(src, usable) != _how(dst, usable):
                plan.how.append(label)
        if 'names' in parts and src.display_name and src.display_name != dst.display_name:
            plan.names[label] = src.display_name
        if 'feature_pictures' in parts and _new_picture(source, target, src.background, dst.background):
            plan.feature_pictures.append(label)
    if 'tile_pictures' in parts:
        for style, picture in source.config.style_backgrounds.items():
            if style in styles and _new_picture(source, target, picture, config.style_backgrounds.get(style)):
                plan.tile_pictures.append(('style', style))
        for tile, picture in source.config.extra_backgrounds.items():
            if _new_picture(source, target, picture, config.extra_backgrounds.get(tile)):
                plan.tile_pictures.append(('extra', tile))
    return plan


def apply_plan(plan: Plan, source: Source, target: str, config: GuiCensorConfig) -> None:
    """
    Copy what the plan says into config (the caller saves it), after keeping a backup for undo. When the backup or a
    picture cannot be written, config is not changed.

    :raises OSError, ValueError: if a file cannot be copied.
    """
    _write_backup(target, config)

    def stored(name: str, picture: dict[str, Any]) -> dict[str, Any]:
        image = backgrounds.folder(source.profile) / picture['file']
        return {**copy.deepcopy(picture), 'file': backgrounds.store(target, name, image)}

    theirs = source.config
    feature_pictures = {label: stored(label, theirs.features[label].background) for label in plan.feature_pictures}
    tile_pictures = {(kind, key): (stored(f"style-{custom_style_name(key) or key}", theirs.style_backgrounds[key])
                                   if kind == 'style' else stored(key, theirs.extra_backgrounds[key]))
                     for kind, key in plan.tile_pictures}

    for label in plan.switch_on:
        config.features[label].enabled = True
    for label in plan.switch_off:
        config.features[label].enabled = False
    for label in plan.how:
        for key, value in _how(theirs.features[label], label not in plan.missing_styles).items():
            setattr(config.features[label], key, copy.deepcopy(value))
    for label, name in plan.names.items():
        config.set_display_name(label, name)
    for label, picture in feature_pictures.items():
        config.features[label].background = picture
    for (kind, key), picture in tile_pictures.items():
        (config.style_backgrounds if kind == 'style' else config.extra_backgrounds)[key] = picture


# ---------------------------------------------------------------- undo

def _backup_dir(profile: str) -> Path:
    return paths.profile_dir(profile) / 'backup' / 'before_copy'


def _write_backup(profile: str, config: GuiCensorConfig) -> None:
    folder = _backup_dir(profile)
    if folder.is_dir():
        shutil.rmtree(folder)
    pictures = folder / backgrounds.DIR_NAME
    pictures.mkdir(parents=True)
    for picture in config.all_backgrounds():
        image = backgrounds.image_path(profile, picture)
        if image is not None:
            shutil.copyfile(image, pictures / image.name)
    censor.write_yaml(folder / 'gui_censor.yml', config.to_dict())  # last: a backup without it is not complete


def can_undo(profile: str) -> bool:
    return (_backup_dir(profile) / 'gui_censor.yml').is_file()


def undo(profile: str) -> GuiCensorConfig:
    """
    The settings from before the last copy, with their pictures put back. The caller saves them, then calls
    forget_undo.

    :raises OSError: if a picture cannot be put back.
    """
    folder = _backup_dir(profile)
    data = censor.read_yaml_dict(folder / 'gui_censor.yml')
    if not data:
        raise OSError('the backup cannot be read')
    config = GuiCensorConfig.from_dict(data)
    target = backgrounds.folder(profile)
    for image in (folder / backgrounds.DIR_NAME).iterdir():
        if not (target / image.name).is_file():
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image, target / image.name)
    return config


def forget_undo(profile: str) -> None:
    shutil.rmtree(_backup_dir(profile), ignore_errors=True)
