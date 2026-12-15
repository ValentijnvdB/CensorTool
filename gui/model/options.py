"""
Descriptions of settings, from which the GUI builds its forms: the options of each censor style, the border, the
overlays and the advanced censor box settings.

The built-in ones come from the censor config schema (server/censor_config_schema.py). A custom style describes
its options in an optional options.yml next to its style.py / style.cpp; without one the GUI shows a plain
key/value editor. options.yml maps each option to its description:

    radius:
      type: int          # int, float, bool, str, color ([R, G, B]), choice or list (of strings)
      default: 12
      min: 1             # optional, int and float
      max: 50            # optional, int and float
      choices: [a, b]    # choice only
      label: Radius      # optional, default: the key with '_' as spaces, capitalized
      description: How far pixels are scattered.   # optional, shown as a tooltip
      auto: from strength   # optional: the option is left out of the config until it is set (the style then
                            # picks a value itself, e.g. from another option); the form shows 'auto (from
                            # strength)'. default is then the value the field starts at. Not for color and list.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from server.censor_config_schema import SCHEMA

from .files import read_yaml_dict

KINDS = ('int', 'float', 'bool', 'str', 'color', 'choice', 'list')
AUTO_KINDS = ('int', 'float', 'bool', 'str', 'choice')  # the kinds that can be 'auto' (left out until set)
OPTIONS_FILE = 'options.yml'

BUILTIN_STYLES = ('blur', 'pixel', 'bar', 'debug')
OVERLAY_TYPES = ('sticker', 'text')


@dataclass(frozen=True)
class OptionSpec:
    key: str
    kind: str                       # one of KINDS
    default: Any
    label: str = ''
    description: str = ''
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: tuple = ()
    auto: str = ''                  # not empty: left out until set, shown as 'auto (<auto>)' (AUTO_KINDS)

    def __post_init__(self):
        if not self.label:
            object.__setattr__(self, 'label', default_label(self.key))


def auto_text(spec: OptionSpec) -> str:
    """What a form shows for an auto option that is not set."""
    return 'auto' if spec.auto == 'auto' else f"auto ({spec.auto})"


def default_label(key: str) -> str:
    text = key.replace('_', ' ').strip()
    return text[:1].upper() + text[1:]


def defaults(specs: list[OptionSpec]) -> dict[str, Any]:
    """The values a form starts with: auto options are left out."""
    return {spec.key: copy.deepcopy(spec.default) for spec in specs if not spec.auto}


# ---------------------------------------------------------------- from the schema

def _from_schema(key: str, prop: dict) -> Optional[OptionSpec]:
    """An OptionSpec for one schema property, None for the ones a form does not show."""
    if prop.get('deprecated') or 'const' in prop:
        return None
    kind_of = prop.get('type')
    common = dict(key=key, description=prop.get('description', ''))
    if kind_of == 'integer' or kind_of == 'number':
        minimum = prop.get('minimum', prop.get('exclusiveMinimum'))
        return OptionSpec(kind='int' if kind_of == 'integer' else 'float', default=prop.get('default', 0),
                          minimum=minimum, maximum=prop.get('maximum'), **common)
    if kind_of == 'boolean':
        return OptionSpec(kind='bool', default=prop.get('default', False), **common)
    if kind_of == 'string':
        if 'enum' in prop:
            return OptionSpec(kind='choice', default=prop.get('default', prop['enum'][0]),
                              choices=tuple(prop['enum']), **common)
        return OptionSpec(kind='str', default=prop.get('default', ''), **common)
    if kind_of == 'array':
        items = prop.get('items', {})
        if items.get('type') == 'integer' and prop.get('minItems') == 3 and prop.get('maxItems') == 3:
            return OptionSpec(kind='color', default=list(prop.get('default', [0, 0, 0])), **common)
        if items.get('type') == 'string':
            return OptionSpec(kind='list', default=list(prop.get('default', [])), **common)
    return None


def _specs_from_properties(properties: dict, skip: tuple = ()) -> list[OptionSpec]:
    specs = []
    for key, prop in properties.items():
        if key in skip:
            continue
        spec = _from_schema(key, prop)
        if spec is not None:
            specs.append(spec)
    return specs


def builtin_style_options(style: str) -> list[OptionSpec]:
    """The options of a built-in censor style (blur: strength, ...)."""
    if style not in BUILTIN_STYLES:
        raise KeyError(f"not a built-in censor style: {style!r}")
    return _specs_from_properties(SCHEMA['$defs'][f'style_{style}']['properties'], skip=('type',))


def border_options() -> list[OptionSpec]:
    specs = _specs_from_properties(SCHEMA['$defs']['border']['properties'])
    # a 1 pixel border is hard to see; the GUI starts at 2
    return [OptionSpec(**{**s.__dict__, 'default': 2}) if s.key == 'thickness' else s for s in specs]


def overlay_options(overlay_type: str) -> list[OptionSpec]:
    if overlay_type not in OVERLAY_TYPES:
        raise KeyError(f"not an overlay type: {overlay_type!r}")
    return _specs_from_properties(SCHEMA['$defs'][f'overlay_{overlay_type}']['properties'], skip=('type',))


# The censor box settings in the sidebar's Advanced section, with the GUI's defaults (they differ from the
# backend's built-in fallbacks: the GUI writes every value, so these are what a new feature gets).
ADVANCED_DEFAULTS = {
    'min_probability': 0.25,
    'width_area_safety': 0.1,
    'height_area_safety': 0.1,
    'time_safety': 0.1,
    'shape': 'default',
    'clip_to': [],
}


def advanced_options() -> list[OptionSpec]:
    props = SCHEMA['$defs']['censor_box']['properties']
    specs = []
    for key, default in ADVANCED_DEFAULTS.items():
        spec = _from_schema(key, props[key])
        specs.append(OptionSpec(**{**spec.__dict__, 'default': copy.deepcopy(default)}))
    return specs


# ---------------------------------------------------------------- custom styles

@dataclass
class CustomStyleOptions:
    specs: Optional[list[OptionSpec]]       # None: the style has no (usable) options.yml, use a key/value editor
    warnings: list[str] = field(default_factory=list)


def _number(value: Any, kind: str) -> Any:
    if isinstance(value, bool):
        raise ValueError
    return int(value) if kind == 'int' else float(value)


def _parse_custom_option(key: str, d: Any) -> OptionSpec:
    if not isinstance(d, dict):
        raise ValueError("must be a mapping with at least 'type'")
    kind = d.get('type')
    if kind not in KINDS:
        raise ValueError(f"type must be one of {', '.join(KINDS)}, not {kind!r}")
    minimum = maximum = None
    choices: tuple = ()
    if kind in ('int', 'float'):
        minimum = _number(d['min'], kind) if d.get('min') is not None else None
        maximum = _number(d['max'], kind) if d.get('max') is not None else None
        default = _number(d.get('default', minimum if minimum is not None else 0), kind)
    elif kind == 'bool':
        default = d.get('default', False)
        if not isinstance(default, bool):
            raise ValueError("default must be true or false")
    elif kind == 'str':
        default = str(d.get('default', ''))
    elif kind == 'color':
        default = d.get('default', [0, 0, 0])
        if not (isinstance(default, list) and len(default) == 3
                and all(isinstance(c, int) and 0 <= c <= 255 for c in default)):
            raise ValueError("default must be [R, G, B] with values 0-255")
    elif kind == 'choice':
        choices = tuple(d.get('choices') or ())
        if not choices:
            raise ValueError("a choice needs choices")
        default = d.get('default', choices[0])
        if default not in choices:
            raise ValueError(f"default {default!r} is not one of the choices")
    else:  # list
        default = d.get('default', [])
        if not isinstance(default, list):
            raise ValueError("default must be a list")
        default = [str(v) for v in default]
    auto = d.get('auto')
    auto = '' if auto in (None, False) else ('auto' if auto is True else (str(auto).strip() or 'auto'))
    if auto and kind not in AUTO_KINDS:
        raise ValueError(f"auto is not available for type {kind}")
    return OptionSpec(key=str(key), kind=kind, default=default, label=str(d.get('label') or ''),
                      description=str(d.get('description') or ''), minimum=minimum, maximum=maximum,
                      choices=choices, auto=auto)


def custom_style_options(styles_dir: Path, name: str) -> CustomStyleOptions:
    """The options a custom style describes in its options.yml. Bad entries are skipped with a warning."""
    path = Path(styles_dir) / name / OPTIONS_FILE
    if not path.is_file():
        return CustomStyleOptions(specs=None)
    data = read_yaml_dict(path)
    result = CustomStyleOptions(specs=[])
    for key, d in data.items():
        if key in ('type', 'name'):
            result.warnings.append(f"{path}: '{key}' cannot be an option name, skipped.")
            continue
        try:
            result.specs.append(_parse_custom_option(key, d))
        except (ValueError, TypeError, KeyError) as e:
            result.warnings.append(f"{path}: option '{key}' skipped: {e}")
    for warning in result.warnings:
        logger.warning(warning)
    return result
