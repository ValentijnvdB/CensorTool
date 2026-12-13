"""The censor config: what to censor and how. Same format and validation as the C++ backend."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Union

from . import custom_styles
from .config_utils import did_you_mean, log_warning, read_config_file, warn_unknown_keys


class Shape(Enum):
    DEFAULT = 'DEFAULT'      # the detection's own shape: its outline if it has one, otherwise its box
    ELLIPSE = 'ELLIPSE'
    CIRCLE = 'CIRCLE'
    RECTANGLE = 'RECTANGLE'
    MASK = 'MASK'            # the detection's segmentation outline (segmentation models only)


Color = tuple[int, int, int]  # BGR


# Defaults for settings a censor config leaves out (documented in docs/censor_config.md).
DEFAULT_BLUR_STRENGTH = 31   # also the fallback style for a missing or unknown type, and the inverse censor style
DEFAULT_PIXEL_FACTOR = 20
DEFAULT_AREA_SAFETY = 0.1    # width_area_safety and height_area_safety
DEFAULT_CUSTOM_STYLES_DIR = './data/custom_censor_style'

BUILTIN_CENSOR_STYLES = ('ai_remove', 'bar', 'blur', 'debug', 'pixel')  # the same in both backends
DEFAULT_MERGE_OVERLAPPING_AREAS = True


# -------------------------------- Censor styles --------------------------------
@dataclass(frozen=True)
class CsBlur:
    strength: int


@dataclass(frozen=True)
class CsPixel:
    factor: int


@dataclass(frozen=True)
class CsBar:
    color: Color


@dataclass(frozen=True)
class CsDebug:
    color: Color


@dataclass(frozen=True)
class CsAIRemove:
    comfy_host: str
    comfy_port: int
    comfy_workflow: str


@dataclass(frozen=True)
class CsCustom:
    """A user-supplied style: <styles_dir>/<name>/style.py (see core/custom_styles.py)."""
    name: str
    styles_dir: Path
    options: dict = field(default_factory=dict, hash=False)  # the censor_style keys other than type and name
    priority: int = custom_styles.DEFAULT_PRIORITY


CensorStyle = Union[CsBlur, CsPixel, CsBar, CsAIRemove, CsDebug, CsCustom]
InverseCensorStyle = Union[CsBlur, CsPixel, CsBar, CsCustom]


# -------------------------------- Overlays --------------------------------
@dataclass(frozen=True)
class OvText:
    values: tuple[str, ...]
    probability: float
    color: Color
    thickness: int
    font_scale: float
    font: int


@dataclass(frozen=True)
class OvSticker:
    probability: float
    # Folders (all images in them, subfolders included) and/or single images, relative to stickers_dir.
    # Empty: all stickers.
    stickers: tuple[str, ...]


Overlay = Union[OvText, OvSticker]


@dataclass(frozen=True)
class Border:
    color: Color
    thickness: int


@dataclass
class CensorBox:
    style: CensorStyle
    overlay: Optional[Overlay]
    shape: Shape
    border: Optional[Border]
    width_area_safety: float
    height_area_safety: float
    time_safety: float
    min_probability: float
    inverse: bool
    clip_to: list[str] = field(default_factory=list)  # clip the shape to these (segmentation) labels


@dataclass
class CensorConfig:
    features_to_censor: dict[str, CensorBox]
    merge_overlapping_borders: bool
    enable_overlays: bool
    force_inverse_censor: bool
    inverse_censor_style: InverseCensorStyle
    enable_watermark: bool
    stickers_dir: Path
    custom_styles_dir: Path
    clip_min_probability: dict[str, float]  # clip_to target -> score threshold
    # style name (see censor_style_name) -> whether overlapping areas of that style are censored as one;
    # styles not in it do (DEFAULT_MERGE_OVERLAPPING_AREAS)
    merge_overlapping_areas: dict[str, bool] = field(default_factory=dict)

    def merges_overlapping(self, style: CensorStyle) -> bool:
        return self.merge_overlapping_areas.get(censor_style_name(style), DEFAULT_MERGE_OVERLAPPING_AREAS)


# -------------------------------------- Known keys --------------------------------------
ROOT_KEYS = [
    "features_to_censor", "default_censor_config", "feature_overrides",
    "merge_overlapping_borders", "enable_overlays",
    "force_inverse_censor", "inverse_censor_style", "enable_watermark", "stickers_dir", "custom_styles_dir",
    "merge_overlapping_areas",
]
REMOVED_ROOT_KEYS = {
    "body_conf_threshold": "set min_probability on the segmentation label (e.g. feature_overrides.BODY).",
    "body_seg_override": "models now run when the censor config needs their labels.",
    "merge_overlapping_censor_boxes": "it merged duplicate detections from multi-pass detection, "
                                      "which censor_core never had.",
}
CENSOR_BOX_KEYS = [
    "censor_style", "overlay", "shape", "border", "width_area_safety", "height_area_safety",
    "time_safety", "min_probability", "inverse", "clip_to",
]
REMOVED_BOX_KEYS = {
    "intersect_human": "use clip_to: [<segmentation label>], e.g. clip_to: [BODY].",
}


# -------------------------------------- Helpers --------------------------------------
def _parse_color(value: Any) -> Color:
    """RGB in the config, BGR in the image."""
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        log_warning("Invalid or missing color, defaulting to black.")
        return 0, 0, 0
    r, g, b = (float(v) for v in value[:3])
    return b, g, r


def _parse_shape(value: Any) -> Shape:
    shape = str(value).upper()
    try:
        return Shape(shape)
    except ValueError:
        log_warning(f"Unknown shape '{shape}', defaulting to DEFAULT{did_you_mean(shape, [s.value for s in Shape])}.")
        return Shape.DEFAULT


# False while parsing a config for another backend: custom styles are checked by name only, style.py is not run.
_load_custom_styles: ContextVar[bool] = ContextVar('_load_custom_styles', default=True)


def _parse_custom_style(d: dict, where: str, styles_dir: Path, inverse: bool = False) -> CsCustom:
    try:
        name = custom_styles.custom_style_name(d)
    except custom_styles.CustomStyleError as e:
        raise RuntimeError(f"{where}: {e}") from None
    if name is None:
        raise RuntimeError(f"{where}: a custom censor_style needs a name: type: custom with name: <folder>, or "
                           f"type: 'custom, <folder>' (a folder in {styles_dir}).")
    options = {k: v for k, v in d.items() if k not in ('type', 'name', 'plugin_path')}
    if not _load_custom_styles.get():
        try:
            return CsCustom(custom_styles.check_name(name), Path(styles_dir), options)
        except custom_styles.CustomStyleError as e:
            raise RuntimeError(f"{where}: {e}") from None
    try:
        style = custom_styles.load_style(styles_dir, name)
        if inverse and style.inverse is None:
            raise custom_styles.CustomStyleError(
                f"custom style '{style.name}' can't be used as inverse_censor_style: it has no "
                f"inverse(image, options) function.")
        custom_styles.call_validate(style, options)
    except custom_styles.CustomStyleError as e:
        raise RuntimeError(f"{where}: {e}") from None
    return CsCustom(style.name, Path(styles_dir), options, style.priority)


def _parse_censor_style(d: Any, where: str, styles_dir: Path = Path(DEFAULT_CUSTOM_STYLES_DIR),
                        inverse: bool = False) -> CensorStyle:
    if not isinstance(d, dict) or 'type' not in d:
        log_warning(f"Missing censor_style type, defaulting to blur({DEFAULT_BLUR_STRENGTH}).")
        return CsBlur(DEFAULT_BLUR_STRENGTH)

    kind = str(d['type'])
    here = f"{where} (type '{kind}')"
    known = {
        'blur': ['type', 'strength'],
        'pixel': ['type', 'factor'],
        'bar': ['type', 'color'],
        'debug': ['type', 'color'],
        'ai_remove': ['type', 'comfy_host', 'comfy_port', 'comfy_workflow'],
    }  # custom: any keys, they are the style's options
    if kind in known:
        warn_unknown_keys(d, known[kind], here)

    if kind == 'blur':
        return CsBlur(int(d.get('strength', DEFAULT_BLUR_STRENGTH)))
    if kind == 'pixel':
        return CsPixel(int(d.get('factor', DEFAULT_PIXEL_FACTOR)))
    if kind == 'bar':
        return CsBar(_parse_color(d.get('color', [])))
    if kind == 'ai_remove':
        if not all(k in d for k in ('comfy_host', 'comfy_port', 'comfy_workflow')):
            raise RuntimeError("censor_style 'ai_remove' requires 'comfy_host', 'comfy_port' and 'comfy_workflow'.")
        return CsAIRemove(str(d['comfy_host']), int(d.get('comfy_port', 8188)), str(d['comfy_workflow']))
    if kind == 'debug':
        return CsDebug(_parse_color(d.get('color', [])))
    if custom_styles.is_custom_type(kind):
        return _parse_custom_style(d, here, styles_dir, inverse)

    log_warning(f"Unknown censor_style type '{kind}', defaulting to blur({DEFAULT_BLUR_STRENGTH}).")
    return CsBlur(DEFAULT_BLUR_STRENGTH)


def censor_style_name(style: CensorStyle) -> str:
    """The name of a style as merge_overlapping_areas and get censor_styles write it: 'blur', 'custom, <name>'."""
    if isinstance(style, CsCustom):
        return f"custom, {style.name}"
    return {CsBlur: 'blur', CsPixel: 'pixel', CsBar: 'bar', CsAIRemove: 'ai_remove', CsDebug: 'debug'}[type(style)]


def _parse_merge_overlapping_areas(d: Any, styles_dir: Path) -> dict[str, bool]:
    """
    {style name: bool}. Names are built-in types or 'custom, <name>' (also written as {type: custom, name: ...}'s
    shorthand with other spacing). A name that is not a built-in type or an installed custom style (a folder in
    styles_dir), or a value that is not true/false, is reported as a warning and left out.
    """
    where = "merge_overlapping_areas"
    if d is None:
        return {}
    if not isinstance(d, dict):
        log_warning(f"{where} must be a mapping of censor style names to true/false; ignored.")
        return {}
    result: dict[str, bool] = {}
    for key, value in d.items():
        key = str(key)
        if custom_styles.is_custom_type(key):
            name = custom_styles.custom_style_name({'type': key})
            if name is None or not (Path(styles_dir) / name).is_dir():
                log_warning(f"{where}: '{key}' is not an installed custom style (no folder {Path(styles_dir) / str(name)}); "
                            f"ignored.")
                continue
            key = f"custom, {name}"
        elif key not in BUILTIN_CENSOR_STYLES:
            log_warning(f"{where}: unknown censor style '{key}'{did_you_mean(key, list(BUILTIN_CENSOR_STYLES))}; ignored. "
                        f"Custom styles are written 'custom, <name>'.")
            continue
        if not isinstance(value, bool):
            log_warning(f"{where}.{key} must be true or false, got {value!r}; using "
                        f"{str(DEFAULT_MERGE_OVERLAPPING_AREAS).lower()}.")
            continue
        result[key] = value
    return result


def _parse_overlay(d: Any, where: str) -> Optional[Overlay]:
    if not isinstance(d, dict) or 'type' not in d:
        return None

    kind = str(d['type'])
    if kind == 'text':
        warn_unknown_keys(d, ['type', 'values', 'probability', 'color', 'thickness', 'font_scale', 'font'], where)
        values = d.get('values')
        return OvText(
            values=tuple(str(v) for v in values) if isinstance(values, list) else (),
            probability=float(d.get('probability', 1.0)),
            color=_parse_color(d.get('color', [])),
            thickness=int(d.get('thickness', 1)),
            font_scale=float(d.get('font_scale', 1.0)),
            font=int(d.get('font', 0)),
        )
    if kind == 'sticker':
        warn_unknown_keys(d, ['type', 'probability', 'categories', 'stickers'], where)
        stickers = d.get('stickers')
        stickers = [str(s) for s in stickers] if isinstance(stickers, list) else []
        categories = d.get('categories')
        if categories is not None:
            log_warning(f"{where}: overlay 'categories' is deprecated, put the folders in 'stickers' instead.")
            if isinstance(categories, list):
                stickers += [str(c) for c in categories]
        return OvSticker(
            probability=float(d.get('probability', 1.0)),
            stickers=tuple(dict.fromkeys(stickers)),
        )

    log_warning(f"Unknown overlay type '{kind}', skipping overlay.")
    return None


def _parse_border(d: Any, where: str) -> Optional[Border]:
    if d is None:
        return None
    if not isinstance(d, dict):
        d = {}
    warn_unknown_keys(d, ['color', 'thickness'], where)
    return Border(color=_parse_color(d.get('color', [])), thickness=int(d.get('thickness', 1)))


def _parse_label_list(d: dict, key: str, where: str) -> list[str]:
    value = d.get(key)
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    raise RuntimeError(f"{where}.{key} must be a label or a list of labels.")


def _parse_censor_box(d: Any, where: str, styles_dir: Path) -> CensorBox:
    if not isinstance(d, dict) or 'censor_style' not in d:
        raise RuntimeError(f"{where} is missing required key 'censor_style'.")
    warn_unknown_keys(d, CENSOR_BOX_KEYS, where, REMOVED_BOX_KEYS)

    return CensorBox(
        style=_parse_censor_style(d['censor_style'], f"{where}.censor_style", styles_dir),
        overlay=_parse_overlay(d['overlay'], f"{where}.overlay") if 'overlay' in d else None,
        shape=_parse_shape(d.get('shape', 'DEFAULT')),
        border=_parse_border(d['border'], f"{where}.border") if 'border' in d else None,
        width_area_safety=float(d.get('width_area_safety', DEFAULT_AREA_SAFETY)),
        height_area_safety=float(d.get('height_area_safety', DEFAULT_AREA_SAFETY)),
        time_safety=float(d.get('time_safety', 0.0)),
        min_probability=float(d.get('min_probability', 0.5)),
        inverse=bool(d.get('inverse', False)),
        clip_to=_parse_label_list(d, 'clip_to', where),
    )


def _merge_censor_box(base: CensorBox, d: Any, where: str, styles_dir: Path) -> CensorBox:
    if not isinstance(d, dict):
        return replace(base, clip_to=list(base.clip_to))
    warn_unknown_keys(d, CENSOR_BOX_KEYS, where, REMOVED_BOX_KEYS)

    out = replace(base, clip_to=list(base.clip_to))
    if 'censor_style' in d:
        out.style = _parse_censor_style(d['censor_style'], f"{where}.censor_style", styles_dir)
    if 'overlay' in d:
        out.overlay = _parse_overlay(d['overlay'], f"{where}.overlay")
    if 'border' in d:
        out.border = _parse_border(d['border'], f"{where}.border")
    if 'shape' in d:
        out.shape = _parse_shape(d['shape'])
    for key in ('width_area_safety', 'height_area_safety', 'time_safety', 'min_probability'):
        if key in d:
            setattr(out, key, float(d[key]))
    if 'inverse' in d:
        out.inverse = bool(d['inverse'])
    if 'clip_to' in d:
        out.clip_to = _parse_label_list(d, 'clip_to', where)
    return out


# -------------------------------------- Public API --------------------------------------
def censor_config_from_dict(root: Any, load_custom_styles: bool = True) -> CensorConfig:
    """
    Parses and validates a censor config dict. Unknown keys are reported as warnings on stderr.

    :param load_custom_styles: load (and validate) the custom styles' style.py. False to only check the structure
                               of a config meant for the cpp backend, whose custom styles are compiled plugins.
    """
    token = _load_custom_styles.set(load_custom_styles)
    try:
        return _censor_config_from_dict(root)
    finally:
        _load_custom_styles.reset(token)


def _censor_config_from_dict(root: Any) -> CensorConfig:
    if not isinstance(root, dict):
        raise RuntimeError("the censor config must be a mapping")
    if 'default_censor_config' not in root:
        raise RuntimeError("Missing required key: default_censor_config")
    if 'features_to_censor' not in root:
        raise RuntimeError("Missing required key: features_to_censor")

    warn_unknown_keys(root, ROOT_KEYS, "the censor config", REMOVED_ROOT_KEYS)
    styles_dir = Path(str(root.get('custom_styles_dir') or DEFAULT_CUSTOM_STYLES_DIR))
    default_box = _parse_censor_box(root['default_censor_config'], "default_censor_config", styles_dir)

    overrides = root.get('feature_overrides') or {}
    if not isinstance(overrides, dict):
        overrides = {}

    features: dict[str, CensorBox] = {}
    for feature in root['features_to_censor'] or []:
        name = str(feature)
        if name in overrides:
            features[name] = _merge_censor_box(default_box, overrides[name], f"feature_overrides.{name}",
                                               styles_dir)
        else:
            features[name] = replace(default_box, clip_to=list(default_box.clip_to))

    inverse_style: InverseCensorStyle = CsBlur(DEFAULT_BLUR_STRENGTH)
    if 'inverse_censor_style' in root:
        parsed = _parse_censor_style(root['inverse_censor_style'], "inverse_censor_style", styles_dir, inverse=True)
        if isinstance(parsed, (CsBlur, CsPixel, CsBar, CsCustom)):
            inverse_style = parsed
        else:
            log_warning(f"inverse_censor_style must be blur, pixel, bar or custom. "
                        f"Defaulting to blur({DEFAULT_BLUR_STRENGTH}).")
    else:
        log_warning(f"Missing key 'inverse_censor_style', defaulting to blur({DEFAULT_BLUR_STRENGTH}).")

    # Score threshold for each clip_to target: its own min_probability when it is
    # censored or overridden, otherwise the default.
    clip_min_probability: dict[str, float] = {}
    for box in features.values():
        for target in box.clip_to:
            min_prob = default_box.min_probability
            if target in features:
                min_prob = features[target].min_probability
            elif isinstance(overrides.get(target), dict) and 'min_probability' in overrides[target]:
                min_prob = float(overrides[target]['min_probability'])
            clip_min_probability[target] = min_prob

    return CensorConfig(
        features_to_censor=features,
        merge_overlapping_borders=bool(root.get('merge_overlapping_borders', False)),
        enable_overlays=bool(root.get('enable_overlays', True)),
        force_inverse_censor=bool(root.get('force_inverse_censor', False)),
        inverse_censor_style=inverse_style,
        enable_watermark=bool(root.get('enable_watermark', False)),
        stickers_dir=Path(str(root.get('stickers_dir', './data/stickers'))),
        custom_styles_dir=styles_dir,
        merge_overlapping_areas=_parse_merge_overlapping_areas(root.get('merge_overlapping_areas'), styles_dir),
        clip_min_probability=clip_min_probability,
    )


def optional_censor_config(config: Any) -> Optional[CensorConfig]:
    if config is None:
        return None
    if isinstance(config, CensorConfig):
        return config
    return censor_config_from_dict(config)


def load_censor_config(path: str | Path) -> dict[str, Any]:
    """
    Read and validate a censor configuration from path (YAML or JSON).

    Returns the configuration as a plain dict that can be inspected, modified and passed as Job(config=...).
    Raises RuntimeError on an invalid file; unknown keys are reported as warnings on stderr.
    """
    raw = read_config_file(path)
    censor_config_from_dict(raw)  # validate now so errors/warnings point at the file
    return raw


def censor_style_priority(style: CensorStyle) -> int:
    """Lower = drawn first."""
    if isinstance(style, CsAIRemove):
        return 0
    if isinstance(style, CsBlur):
        return 5
    if isinstance(style, CsPixel):
        return 10
    if isinstance(style, CsBar):
        return 20
    if isinstance(style, CsCustom):
        return style.priority
    return 100
