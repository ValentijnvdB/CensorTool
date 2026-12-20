"""
Background images of the feature tiles: where an image sits on its tile, and the copies of the images in the
profile's GUI folder (configs/_gui/<profile>/backgrounds/). No Qt here; gui/tile_background.py paints them.

A feature's background is a mapping (FeatureSettings.background):
    file:     the image's name in the backgrounds folder
    focus_x, focus_y: the point of the image at the tile's middle, from the image's middle, as a part of its
              width and height (-0.5..0.5); it stays at the middle at any tile size, and zoom and rotation turn
              around it
    zoom:     1 = just large enough to cover the tile (at this rotation), up to MAX_ZOOM
    rotation: degrees, clockwise
    opacity:  of the image, 0..1
    darken:   how dark the fade behind the text is, 0..MAX_DARKEN
The image always covers the whole tile: positions that would show an edge are moved back (clamp). Tiles grow and
change shape with the window: the focus point stays in the middle, and is moved back again when painting if needed.
"""
from __future__ import annotations

import hashlib
import math
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Optional

from . import paths

DIR_NAME = 'backgrounds'
IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif')
MAX_BYTES = 50 * 1024 * 1024
MAX_ZOOM = 4.0
MAX_DARKEN = 0.9
DEFAULTS: dict[str, Any] = {'focus_x': 0.0, 'focus_y': 0.0, 'zoom': 1.0, 'rotation': 0.0, 'opacity': 0.65,
                            'darken': 0.5}


# ---------------------------------------------------------------- settings

def _number(value: Any, default: float, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return min(max(float(value), low), high)


def clean(d: Any) -> Optional[dict[str, Any]]:
    """A background mapping with valid values (out of range ones limited), or None if it has no usable file."""
    if not isinstance(d, dict):
        return None
    file = d.get('file')
    if not isinstance(file, str) or not file or Path(file).name != file or file in ('.', '..'):
        return None  # only a name in the backgrounds folder, never a path
    rotation = _number(d.get('rotation'), 0.0, -1e6, 1e6)
    rotation = (rotation + 180.0) % 360.0 - 180.0
    return {'file': file,
            'focus_x': _number(d.get('focus_x'), 0.0, -0.5, 0.5),
            'focus_y': _number(d.get('focus_y'), 0.0, -0.5, 0.5),
            'zoom': _number(d.get('zoom'), 1.0, 1.0, MAX_ZOOM),
            'rotation': rotation,
            'opacity': _number(d.get('opacity'), DEFAULTS['opacity'], 0.0, 1.0),
            'darken': _number(d.get('darken'), DEFAULTS['darken'], 0.0, MAX_DARKEN)}


def new(file: str) -> dict[str, Any]:
    return {'file': file, **DEFAULTS}


# ---------------------------------------------------------------- where the image goes

def placement(tile_w: float, tile_h: float, image_w: float, image_h: float, background: dict[str, Any]
              ) -> tuple[float, float, float, float]:
    """
    Where to draw the image on a tile: (scale, centre x, centre y, rotation in degrees). The image, scaled and
    rotated around its middle, goes with its middle at (centre x, centre y), and covers the whole tile.
    """
    scale, u, v = _fit(tile_w, tile_h, image_w, image_h, background)
    ox, oy = _to_tile(u, v, background['rotation'])
    return scale, tile_w / 2 + ox, tile_h / 2 + oy, background['rotation']


def clamp(tile_w: float, tile_h: float, image_w: float, image_h: float, background: dict[str, Any]
          ) -> dict[str, Any]:
    """The background with its focus point moved back so that the image covers the tile."""
    scale, u, v = _fit(tile_w, tile_h, image_w, image_h, background)
    return {**background, **_focus(u, v, image_w, image_h, scale)}


def moved(tile_w: float, tile_h: float, image_w: float, image_h: float, background: dict[str, Any],
          dx: float, dy: float) -> dict[str, Any]:
    """The background with the image dragged by (dx, dy) tile pixels (and moved back if it would show an edge)."""
    scale, u, v = _fit(tile_w, tile_h, image_w, image_h, background)
    angle = math.radians(background['rotation'])
    u += dx * math.cos(angle) + dy * math.sin(angle)  # the drag along the image's own axes
    v += -dx * math.sin(angle) + dy * math.cos(angle)
    return clamp(tile_w, tile_h, image_w, image_h,
                 {**background, **_focus(u, v, image_w, image_h, scale)})


def _focus(u: float, v: float, image_w: float, image_h: float, scale: float) -> dict[str, float]:
    """The focus point when the image's middle is at (u, v) from the tile's middle, along the image's axes."""
    if image_w <= 0 or image_h <= 0 or scale <= 0:
        return {'focus_x': 0.0, 'focus_y': 0.0}
    return {'focus_x': -u / (image_w * scale) + 0.0, 'focus_y': -v / (image_h * scale) + 0.0}


def _to_tile(u: float, v: float, rotation: float) -> tuple[float, float]:
    """A vector along the image's (rotated) axes, in tile pixels."""
    angle = math.radians(rotation)
    return u * math.cos(angle) - v * math.sin(angle), u * math.sin(angle) + v * math.cos(angle)


def _fit(tile_w: float, tile_h: float, image_w: float, image_h: float, background: dict[str, Any]
         ) -> tuple[float, float, float]:
    """
    (scale, u, v): the image's scale, and where its middle is from the tile's middle along the image's own axes,
    in tile pixels: with the focus point at the tile's middle, limited so that the image covers the tile.
    """
    if min(tile_w, tile_h, image_w, image_h) <= 0:
        return 1.0, 0.0, 0.0
    angle = math.radians(background['rotation'])
    cos, sin = abs(math.cos(angle)), abs(math.sin(angle))
    # the tile's bounding box, seen along the image's (rotated) axes
    box_w = tile_w * cos + tile_h * sin
    box_h = tile_w * sin + tile_h * cos
    scale = max(box_w / image_w, box_h / image_h) * background['zoom']
    u = -background['focus_x'] * image_w * scale
    v = -background['focus_y'] * image_h * scale
    room_u, room_v = max(0.0, (image_w * scale - box_w) / 2), max(0.0, (image_h * scale - box_h) / 2)
    return scale, min(max(u, -room_u), room_u), min(max(v, -room_v), room_v)


# ---------------------------------------------------------------- the image files

def folder(profile: str) -> Path:
    return paths.profile_dir(profile) / DIR_NAME


def image_path(profile: str, background: Optional[dict[str, Any]]) -> Optional[Path]:
    """The background's image file, if it exists."""
    if not background:
        return None
    path = folder(profile) / background['file']
    return path if path.is_file() else None


def check_image(source: Path) -> Optional[str]:
    """Why this file can't be a background (a message for the user), or None."""
    source = Path(source)
    if source.suffix.lower() not in IMAGE_SUFFIXES:
        return f"Choose a picture ({', '.join(s[1:] for s in IMAGE_SUFFIXES)})."
    try:
        size = source.stat().st_size
    except OSError as e:
        return f"Can't read {source.name}: {e.strerror or e}"
    if size > MAX_BYTES:
        return f"{source.name} is too large ({size // (1024 * 1024)} MB, at most {MAX_BYTES // (1024 * 1024)} MB)."
    return None


def store(profile: str, label: str, source: Path) -> str:
    """
    Copy an image into the profile's backgrounds folder; returns its name there: the label and a hash of the
    content, so choosing the same picture again for the feature does not copy it again.
    """
    source = Path(source)
    problem = check_image(source)
    if problem:
        raise ValueError(problem)
    digest = hashlib.sha1(source.read_bytes()).hexdigest()[:12]
    stem = re.sub(r'[^A-Za-z0-9_-]+', '_', label).strip('_')[:40] or 'feature'
    name = f"{stem}-{digest}{source.suffix.lower()}"
    target = folder(profile) / name
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return name


def remove_unused(profile: str, backgrounds: Iterable[Optional[dict[str, Any]]]) -> list[str]:
    """Delete the images no feature uses any more; returns their names."""
    used = {b['file'] for b in backgrounds if b}
    removed = []
    directory = folder(profile)
    if not directory.is_dir():
        return removed
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path.name not in used:
            path.unlink()
            removed.append(path.name)
    return removed
