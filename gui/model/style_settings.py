"""
The settings files of custom styles: a style may keep settings in a settings.yml in its folder (e.g. ai_remove's
ComfyUI host and port). They are the style's own, for every profile, and not censor config options, so an HTTP
client can't change them.

The GUI shows each value in a form: its type comes from the value in the file, its description from the comment
after it, and the comment at the top of the file describes the whole file. The file is changed in place with
ruamel.yaml, so its comments and layout stay.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .files import write_text_atomic
from .options import OptionSpec

SETTINGS_FILE = 'settings.yml'
STYLE_FILES = ('style.py', 'style.cpp')  # a folder with one of these is a custom style


@dataclass
class StyleSettingsFile:
    name: str                       # the style's folder name
    path: Path
    description: str = ''           # the comment at the top of the file
    specs: list[OptionSpec] = field(default_factory=list)
    values: dict[str, Any] = field(default_factory=dict)
    error: str = ''                 # the file can't be read or edited: the form is not shown

    @property
    def folder(self) -> Path:
        return self.path.parent


def _comment_text(token: Any) -> str:
    """The text of a ruamel comment token (or a list of them), without the '#' marks."""
    if token is None:
        return ''
    if isinstance(token, list):
        return ' '.join(filter(None, (_comment_text(t) for t in token)))
    lines = [line.strip().lstrip('#').strip() for line in str(token.value).splitlines()]
    return ' '.join(line for line in lines if line)


def _key_comment(mapping: Any, key: str) -> str:
    """The comment on a key's own line (the lines below it describe the next key)."""
    entry = mapping.ca.items.get(key)
    if not entry or len(entry) < 3 or entry[2] is None:
        return ''
    return _comment_text_first_line(entry[2].value)


def _comment_text_first_line(text: str) -> str:
    first = text.split('\n', 1)[0].strip().lstrip('#').strip()
    return first[:1].upper() + first[1:]


def _header(mapping: Any) -> str:
    """The comment at the top of the file."""
    comment = getattr(mapping.ca, 'comment', None)
    if not comment or len(comment) < 2:
        return ''
    return _comment_text(comment[1])


def _looks_like_file(value: str, folder: Path) -> bool:
    """A value naming a file that exists (relative to the style's folder, or absolute)."""
    if not value or '\n' in value:
        return False
    try:
        return (folder / value).expanduser().is_file()
    except (OSError, ValueError):
        return False


def _spec(key: str, value: Any, description: str, folder: Path) -> OptionSpec:
    if isinstance(value, bool):
        kind = 'bool'
    elif isinstance(value, int):
        kind = 'int'
    elif isinstance(value, float):
        kind = 'float'
    elif isinstance(value, str):
        kind = 'file' if _looks_like_file(value, folder) else 'str'
    else:
        kind = 'yaml'  # a list, a mapping or nothing: one line of YAML
    return OptionSpec(key=key, kind=kind, default=value, description=description)


def read_style_settings(path: Path) -> StyleSettingsFile:
    from .profile_settings import _yaml, plain
    name = path.parent.name
    result = StyleSettingsFile(name=name, path=path)
    try:
        data = _yaml().load(path.read_text(encoding='utf-8'))
    except ImportError:
        result.error = "Editing these needs ruamel.yaml: pip install -r requirements-ui.txt"
        return result
    except Exception as e:  # noqa: BLE001 - OSError or any YAML error
        result.error = f"Can't read {path}: {e}"
        return result
    if data is None:
        return result
    if not isinstance(data, dict):
        result.error = f"{path} does not hold a mapping."
        return result
    result.description = _header(data)
    for key in data:
        value = plain(data[key])
        result.values[str(key)] = value
        result.specs.append(_spec(str(key), value, _key_comment(data, key), path.parent))
    return result


def find_style_settings(styles_dir: Optional[Path]) -> list[StyleSettingsFile]:
    """The settings files of the custom styles in a folder, by style name."""
    if styles_dir is None or not Path(styles_dir).is_dir():
        return []
    found = []
    for folder in sorted(Path(styles_dir).iterdir(), key=lambda p: p.name):
        path = folder / SETTINGS_FILE
        if folder.is_dir() and not folder.name.startswith(('.', '_')) and path.is_file() \
                and any((folder / f).is_file() for f in STYLE_FILES):
            found.append(read_style_settings(path))
    return found


def _stored(value: Any, spec: OptionSpec, folder: Path) -> Any:
    """A form value as it goes into the file: a file inside the style's folder relative to it."""
    if spec.kind == 'file' and isinstance(value, str) and value:
        try:
            return str(Path(value).expanduser().resolve().relative_to(folder.resolve()))
        except ValueError:
            return value
    return value


def save_style_settings(settings: StyleSettingsFile, values: dict[str, Any]) -> list[str]:
    """
    Write changed values into the file, keeping its comments. Returns the keys that changed. The file is read
    again first, so edits made to it meanwhile (other keys, comments) are kept.
    """
    from .profile_settings import _yaml, plain, set_key
    y = _yaml()
    data = y.load(settings.path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f"{settings.path} does not hold a mapping.")
    specs = {spec.key: spec for spec in settings.specs}
    changed = []
    for key, value in values.items():
        if key not in specs:
            continue
        value = _stored(value, specs[key], settings.folder)
        if key in data and plain(data[key]) == value:
            continue
        set_key(data, key, value)
        changed.append(key)
    if changed:
        import io
        out = io.StringIO()
        y.dump(data, out)
        write_text_atomic(settings.path, out.getvalue())
        settings.values.update({k: plain(data[k]) for k in changed})
    return changed
