"""GUI-wide state, kept between runs in configs/_gui/gui.yml."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from . import paths
from .censor import COPY_PARTS
from .files import read_yaml_dict, write_yaml
from .modes import MODES, complete_values
from .transfer import DEFAULT_PARTS, TRANSFER_PARTS


PREVIEW_WIDTH = (260, 1400)  # what the docked preview can be dragged to
DISPLAY_KEYS = ('show_backgrounds', 'show_style_backgrounds', 'show_style_pictures', 'show_style_names')


@dataclass
class GuiState:
    mode: str = 'file'
    profile: Optional[str] = None
    mode_values: dict[str, dict[str, Any]] = field(default_factory=dict)  # mode -> its settings
    copy_parts: list[str] = field(default_factory=lambda: list(COPY_PARTS))
    transfer_parts: list[str] = field(default_factory=lambda: list(DEFAULT_PARTS))  # 'Copy from profile'
    hide_disabled: bool = False
    sidebar_collapsed: bool = False
    sidebar_width: int = 340  # the censor config window's sidebar, as dragged
    # the share of the height for the feature tiles (the rest: the style tiles); None: not set, the style tiles
    # get what they need
    tile_split: Optional[float] = None
    preview_docked: bool = True  # the preview: in the censor config window (True) or in its own window
    preview_width: int = 440     # its width when docked, as dragged
    # what the feature tiles show (General settings, for every profile)
    show_backgrounds: bool = True        # on the feature tiles
    show_style_backgrounds: bool = True  # on the style, border, overlay and inverse tiles
    show_style_pictures: bool = True
    show_style_names: bool = True

    def values_for(self, mode: str) -> dict[str, Any]:
        return complete_values(mode, self.mode_values.get(mode))

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> 'GuiState':
        state = cls()
        if d.get('mode') in MODES:
            state.mode = d['mode']
        if isinstance(d.get('profile'), str):
            state.profile = d['profile']
        if isinstance(d.get('mode_values'), dict):
            state.mode_values = {m: dict(v) for m, v in d['mode_values'].items()
                                 if m in MODES and isinstance(v, dict)}
        if isinstance(d.get('copy_parts'), list):
            state.copy_parts = [p for p in COPY_PARTS if p in d['copy_parts']]
        if isinstance(d.get('transfer_parts'), list):
            state.transfer_parts = [p for p in TRANSFER_PARTS if p in d['transfer_parts']]
        for key in ('hide_disabled', 'sidebar_collapsed', 'preview_docked') + DISPLAY_KEYS:
            if isinstance(d.get(key), bool):
                setattr(state, key, d[key])
        width = d.get('sidebar_width')
        if isinstance(width, int) and not isinstance(width, bool):
            state.sidebar_width = min(max(width, 280), 700)
        width = d.get('preview_width')
        if isinstance(width, int) and not isinstance(width, bool):
            state.preview_width = min(max(width, PREVIEW_WIDTH[0]), PREVIEW_WIDTH[1])
        split = d.get('tile_split')
        if isinstance(split, (int, float)) and not isinstance(split, bool) and split == split:
            state.tile_split = min(max(float(split), 0.15), 0.85)
        return state


def load() -> GuiState:
    return GuiState.from_dict(read_yaml_dict(paths.state_file()))


def save(state: GuiState) -> None:
    write_yaml(paths.state_file(), state.to_dict())
