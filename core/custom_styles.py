"""
Custom censor styles: user-supplied Python code in <custom_styles_dir>/<name>/style.py.

A style.py defines:

    censor(region, mask, options, context) -> ndarray | (ndarray, mask) | None      required
        region   a copy of the image inside the area's bounding rectangle, grown by margin() (H x W x 3, uint8, BGR)
        mask     H x W uint8, 255 inside the area's outline, 0 outside
        options  dict: the censor_style keys other than type and name (and plugin_path, used by the cpp backend)
        context  a StyleContext (the whole image, read-only, the region's rectangle, polygon, label and score)
        Return the censored region (same shape), or None after changing region in place. Only the pixels inside
        the mask are copied back into the image. Return (region, mask) to copy back other pixels too: those where
        the returned H x W mask is non-zero, always together with the area's outline (a style can only censor
        more, never less).

    margin(options, rect) -> int | (left, top, right, bottom)        optional
        Extra pixels around the area's bounding rectangle rect (x, y, w, h) that censor() gets in its region, so
        it can draw past the outline (with a returned mask). The grown region is clipped to the image.

    validate(options) -> None                                      optional
        Called when a censor config is loaded. Raise (e.g. ValueError) to reject the options.

    inverse(image, options) -> ndarray | None                      optional
        Censors a whole image (a copy), for use as inverse_censor_style. Return it or change it in place.

    PRIORITY = 15                                                  optional
        Draw order among the boxes of one image, lower first (ai_remove 0, blur 5, pixel 10, bar 20, debug 100).

Styles are loaded when first used and reloaded when style.py changes. Several images may be censored at the same
time, so censor() must be thread-safe.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Optional

import numpy as np

STYLE_FILE = 'style.py'
DEFAULT_PRIORITY = 15
_NAME_RE = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_.-]*$')
_RECHECK_SECONDS = 1.0  # how often a loaded style looks for a changed style.py


class CustomStyleError(RuntimeError):
    """A custom style can't be found, loaded or used."""


@dataclass(frozen=True)
class StyleContext:
    image: np.ndarray                    # the whole image, read-only
    rect: tuple[int, int, int, int]      # x, y, w, h of region in image
    polygon: np.ndarray                  # the area's outline, in image coordinates (N x 2, int32)
    label: str
    score: float


@dataclass(frozen=True)
class LoadedStyle:
    name: str
    path: Path
    module_name: str
    censor: Callable[..., Any]
    validate: Optional[Callable[[dict], Any]]
    inverse: Optional[Callable[..., Any]]
    priority: int
    margin: Optional[Callable[..., Any]] = None


def check_name(name: Any) -> str:
    """A style name is a plain folder name: no path separators, no '..'."""
    name = str(name)
    if not _NAME_RE.match(name) or '..' in name:
        raise CustomStyleError(f"invalid custom style name '{name}': use a plain folder name "
                               f"(letters, digits, '_', '-', '.').")
    return name


CUSTOM_TYPE = 'custom'
_SHORTHAND_RE = re.compile(r'^\s*custom\s*,\s*(.*?)\s*$')
_CUSTOM_TYPE_RE = re.compile(r'^\s*custom\s*(,|$)')


def is_custom_type(kind: Any) -> bool:
    """Whether a censor_style type is (meant as) a custom style: 'custom' or the shorthand 'custom, <name>'."""
    return _CUSTOM_TYPE_RE.match(str(kind)) is not None


def custom_style_name(style: dict) -> Optional[str]:
    """
    The style name of a custom censor_style dict, written as {type: custom, name: <name>} or as the shorthand
    {type: 'custom, <name>'}. None if the style is not a custom one (or has no name).

    :raises CustomStyleError: if the shorthand and name disagree.
    """
    kind = str(style.get('type', '')).strip()
    if not is_custom_type(kind):
        return None
    match = _SHORTHAND_RE.match(kind)
    shorthand = match[1] if match else None
    name = style.get('name')
    if shorthand is not None and name is not None and str(name) != shorthand:
        raise CustomStyleError(f"type '{kind}' and name '{name}' name different custom styles.")
    if shorthand is not None:
        return shorthand or None
    return None if name is None else str(name)


def style_path(styles_dir: Path, name: str) -> Path:
    return Path(styles_dir) / check_name(name) / STYLE_FILE


def available_styles(styles_dir: Path) -> list[str]:
    """The names of the folders in styles_dir that have a style.py."""
    styles_dir = Path(styles_dir)
    if not styles_dir.is_dir():
        return []
    return sorted(p.name for p in styles_dir.iterdir()
                  if p.is_dir() and _NAME_RE.match(p.name) and (p / STYLE_FILE).is_file())


_lock = threading.Lock()
_loaded: dict[Path, tuple[int, float, LoadedStyle]] = {}   # path -> (mtime_ns, last check, style)
_load_count = 0


def _import(path: Path, name: str) -> LoadedStyle:
    global _load_count
    _load_count += 1
    module_name = f"censortool_custom_style_{re.sub(r'[^A-Za-z0-9_]', '_', name)}_{_load_count}"
    module = ModuleType(module_name)
    module.__file__ = str(path)
    # Compiled from source, not imported: no stale __pycache__ when style.py changes within a second, and nothing
    # written into the user's folder. Registered in sys.modules for code (e.g. dataclasses) that looks itself up.
    sys.modules[module_name] = module
    sys.path.insert(0, str(path.parent))  # so style.py can import helper modules from its own folder
    try:
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    except Exception as e:
        sys.modules.pop(module_name, None)
        raise CustomStyleError(f"custom style '{name}': {path} failed to load: {type(e).__name__}: {e}") from e
    finally:
        try:
            sys.path.remove(str(path.parent))
        except ValueError:
            pass

    censor = getattr(module, 'censor', None)
    if not callable(censor):
        raise CustomStyleError(f"custom style '{name}': {path} has no censor(region, mask, options, context) "
                               f"function.")
    validate = getattr(module, 'validate', None)
    inverse = getattr(module, 'inverse', None)
    margin = getattr(module, 'margin', None)
    priority = getattr(module, 'PRIORITY', DEFAULT_PRIORITY)
    if not isinstance(priority, int) or isinstance(priority, bool):
        raise CustomStyleError(f"custom style '{name}': PRIORITY must be an integer.")
    return LoadedStyle(name, path, module_name, censor, validate if callable(validate) else None,
                       inverse if callable(inverse) else None, priority, margin if callable(margin) else None)


def load_style(styles_dir: Path, name: str) -> LoadedStyle:
    """Loads (or returns the cached) style; reloads it when its style.py changed."""
    path = style_path(styles_dir, name)
    now = time.monotonic()
    with _lock:
        cached = _loaded.get(path)
        if cached is not None and now - cached[1] < _RECHECK_SECONDS:
            return cached[2]
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        available = available_styles(styles_dir)
        hint = f" Available: {', '.join(available)}." if available else ""
        if (path.parent / 'style.cpp').is_file():
            hint = " It only has a style.cpp, which the cpp backend runs; the python backend needs a style.py." + hint
        raise CustomStyleError(f"custom style '{name}' not found: no {path}.{hint}") from None

    with _lock:
        cached = _loaded.get(path)
        if cached is not None and cached[0] == mtime:
            _loaded[path] = (mtime, now, cached[2])
            return cached[2]
        style = _import(path, name)
        if cached is not None:
            sys.modules.pop(cached[2].module_name, None)
        _loaded[path] = (mtime, now, style)
        return style


def clear_cache() -> None:
    with _lock:
        _loaded.clear()


def _as_result(result: Any, original: np.ndarray, name: str, what: str) -> np.ndarray:
    if result is None:
        return original
    if not isinstance(result, np.ndarray) or result.shape != original.shape:
        got = getattr(result, 'shape', type(result).__name__)
        raise CustomStyleError(f"custom style '{name}': {what}() returned {got}, expected an array of shape "
                               f"{original.shape} or None.")
    if result.dtype != np.uint8:
        result = np.clip(result, 0, 255).astype(np.uint8)
    return result


def call_censor(style: LoadedStyle, region: np.ndarray, mask: np.ndarray, options: dict,
                context: StyleContext) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """The censored region, and the mask the style returned (None if it returned none)."""
    try:
        result = style.censor(region, mask, dict(options), context)
    except Exception as e:
        raise CustomStyleError(f"custom style '{style.name}' failed: {type(e).__name__}: {e}") from e
    if not isinstance(result, tuple):
        return _as_result(result, region, style.name, 'censor'), None
    if len(result) != 2:
        raise CustomStyleError(f"custom style '{style.name}': censor() returned a tuple of {len(result)}, expected "
                               f"(region, mask).")
    out, out_mask = result
    if not isinstance(out_mask, np.ndarray) or out_mask.shape != mask.shape:
        got = getattr(out_mask, 'shape', type(out_mask).__name__)
        raise CustomStyleError(f"custom style '{style.name}': censor() returned a mask of {got}, expected an array "
                               f"of shape {mask.shape}.")
    return _as_result(out, region, style.name, 'censor'), out_mask


def call_margin(style: LoadedStyle, options: dict, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """The style's margin as (left, top, right, bottom); zeros when it has no margin()."""
    if style.margin is None:
        return 0, 0, 0, 0
    try:
        result = style.margin(dict(options), rect)
    except Exception as e:
        raise CustomStyleError(f"custom style '{style.name}' margin failed: {type(e).__name__}: {e}") from e
    values = [result] * 4 if isinstance(result, (int, np.integer)) else result
    try:
        ok = len(values) == 4 and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 0
                                      for v in values)
    except TypeError:
        ok = False
    if not ok:
        raise CustomStyleError(f"custom style '{style.name}': margin() returned {result!r}, expected a whole number "
                               f"of 0 or more, or (left, top, right, bottom).")
    return tuple(int(v) for v in values)


def call_inverse(style: LoadedStyle, image: np.ndarray, options: dict) -> np.ndarray:
    if style.inverse is None:
        raise CustomStyleError(f"custom style '{style.name}' has no inverse(image, options) function.")
    try:
        result = style.inverse(image, dict(options))
    except Exception as e:
        raise CustomStyleError(f"custom style '{style.name}' inverse failed: {type(e).__name__}: {e}") from e
    return _as_result(result, image, style.name, 'inverse')


def call_validate(style: LoadedStyle, options: dict) -> None:
    if style.validate is None:
        return
    try:
        style.validate(dict(options))
    except Exception as e:
        raise CustomStyleError(f"custom style '{style.name}': invalid options: {e}") from e
