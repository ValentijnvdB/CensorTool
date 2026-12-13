"""The open profile: its files, its GUI censor config and its labels."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QTimer, Signal

import constants
from app.config import ProfileError, list_censor_styles, resolve_profile_files
from gui.model import cache, censor, paths
from gui.model.censor import GuiCensorConfig
from gui.runner import CommandRunner

SAVE_DELAY_MS = 200  # edits within this time are written together


class ProfileSession(QObject):
    """
    Loads (or creates) the GUI censor config of a profile and writes it, plus the censor config generated from
    it, shortly after each change. The labels come from the cache, or from `main.py get label_models` in the
    background (labelsLoaded / labelsFailed).
    """
    labelsLoaded = Signal()
    labelsFailed = Signal(str)
    saved = Signal()
    changed = Signal()  # the config was changed (by any window); views refresh

    def __init__(self, profile: str, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.profile = profile
        self.config_file, self.profile_censor_config, self.pipeline_file = resolve_profile_files(profile)
        info = cache.cached_labels(profile, self.pipeline_file)
        self.labels: Optional[list[str]] = info.labels if info else None
        self.segmentation_labels: Optional[list[str]] = info.segmentation if info else None  # clip_to targets

        config = censor.load(profile)
        if config is None:
            # a new GUI config: the profile's enabled features, with the defaults
            enabled = censor.profile_enabled_features(self.profile_censor_config)
            config = censor.new_config(self.labels if self.labels is not None else enabled, enabled)
        elif self.labels is not None:
            config.sync_labels(self.labels)
        self.config: GuiCensorConfig = config
        self.save_now()

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self.save_now)
        self._labels_runner: Optional[CommandRunner] = None
        self._labels_output: list[str] = []  # stdout
        self._labels_log: list[str] = []     # everything, for errors

    # ------------------------------------------------------------ files

    @property
    def censor_config_path(self) -> Path:
        return paths.censor_config_file(self.profile)

    def schedule_save(self) -> None:
        """Save shortly; call after every edit."""
        self._save_timer.start(SAVE_DELAY_MS)

    def save_now(self) -> None:
        if hasattr(self, '_save_timer'):
            self._save_timer.stop()
        censor.save(self.profile, self.config, self.labels, self.segmentation_labels)
        self.saved.emit()

    def flush(self) -> None:
        """Write a pending save now (before starting a mode or closing)."""
        if self._save_timer.isActive():
            self.save_now()

    def censor_styles(self) -> list[str]:
        """The censor styles the profile's backend can use (with the GUI's custom_styles_dir)."""
        self.flush()
        styles, _ = list_censor_styles(self.pipeline_file, self.censor_config_path)
        return styles

    # ------------------------------------------------------------ labels

    def labels_loading(self) -> bool:
        return self._labels_runner is not None and self._labels_runner.is_running()

    def load_labels(self) -> None:
        """Get the labels from the models in the background, unless they are known or already being loaded."""
        if self.labels is not None or self.labels_loading():
            return
        self._labels_output, self._labels_log = [], []
        self._labels_runner = CommandRunner(self)
        self._labels_runner.stdout_line.connect(self._labels_output.append)
        self._labels_runner.output.connect(self._labels_log.append)
        self._labels_runner.finished.connect(self._labels_done)
        self._labels_runner.start(cache.labels_command(self.profile, constants.install_dir / 'main.py'))

    def _labels_done(self, code: int, _stopped: bool) -> None:
        text = '\n'.join(self._labels_output)
        try:
            if code != 0:
                raise ValueError(f"get label_models failed (exit code {code})")
            info = cache.parse_labels_output(text)
        except ValueError as e:
            tail = '\n'.join(self._labels_log[-8:])
            self.labelsFailed.emit(f"{e}\n{tail}".strip())
            return
        self.labels, self.segmentation_labels = info.labels, info.segmentation
        cache.store_labels(self.profile, self.pipeline_file, info)
        self.config.sync_labels(info.labels)
        self.save_now()
        self.labelsLoaded.emit()
        self.changed.emit()

    def stop(self) -> None:
        """Stop loading labels and write a pending save (the profile is being closed)."""
        if self._labels_runner is not None and self._labels_runner.is_running():
            self._labels_runner.finished.disconnect(self._labels_done)
            self._labels_runner.stop()
        self.flush()


def open_session(profile: str, parent: Optional[QObject] = None) -> tuple[Optional[ProfileSession], str]:
    """A session for the profile, or None and the reason it cannot be opened."""
    try:
        return ProfileSession(profile, parent), ''
    except ProfileError as e:
        return None, str(e)
