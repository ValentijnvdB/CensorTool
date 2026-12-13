"""
A profile's config.yml and pipeline.yml, as the profile settings window edits them.

The files are edited in place with ruamel.yaml, so their comments and layout stay as they are: only the settings
that are changed are written. Each setting is either simple or advanced (the two tabs of the window). A model can
be switched off with 'enabled: false' (see app.config.load_pipeline_spec); it stays in the file.

Recommended settings per model come from gui/model_presets.yml.

Also here: duplicating a profile, and copying the included profiles into an instance that has none.
"""
from __future__ import annotations

import copy
import fnmatch
import io
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

import constants
from app.config import (config_from_dict, list_profiles, pipeline_runtime_from_dict, pipeline_spec_from_dict,
                        resolve_profile_files, PIPELINE_RUNTIME_KEYS)
from core import backend

from . import paths
from .files import write_text_atomic
from .options import OptionSpec

PRESETS_FILE = constants.install_dir / 'gui' / 'model_presets.yml'
INCLUDED_PROFILES = ('nudity', 'privacy')  # the profiles that ship with CensorTool (in the install's configs/)
NOT_SET = object()  # Setting.unset when the key is never left out


@dataclass(frozen=True)
class Setting:
    """
    One setting of config.yml or pipeline.yml. A value equal to unset (e.g. '' for a model's own device) is
    written by leaving the key out.
    """
    spec: OptionSpec
    advanced: bool = False
    group: str = ''
    unset: Any = NOT_SET

    @property
    def key(self) -> str:
        return self.spec.key


def _s(key: str, kind: str, default: Any, description: str, advanced: bool = True, group: str = '',
       unset: Any = NOT_SET, label: str = '', **kwargs) -> Setting:
    return Setting(OptionSpec(key, kind, default, label=label, description=description, **kwargs),
                   advanced, group, unset)


DEVICE_HELP = "Where the models run: cpu, cuda (the first Nvidia GPU) or cuda:N (e.g. cuda:1 for the second)."

PIPELINE_SETTINGS = [
    _s('backend', 'choice', 'python', "python: works out of the box. cpp: the C++ censor_core module, noticeably "
       "faster for live and video censoring; it has to be installed separately (docs/backends.md).",
       advanced=False, choices=backend.BACKENDS),
    _s('device', 'device', 'cpu', DEVICE_HELP + " A model can use its own device (Advanced).", advanced=False),
    _s('threads', 'str', 'auto', "ONNX Runtime CPU threads per model: a number, or auto (the CPU models split the "
       "cores). Set a number to leave cores free for other programs.", unset='auto'),
    _s('n_workers', 'int', 4, "Worker threads that process images.", minimum=1, maximum=256, label='Workers'),
    _s('max_concurrent_jobs', 'int', 128, "The most video frames in flight. Lower it to use less RAM; keep it at "
       "least the number of workers. 0 = no limit.", minimum=0, maximum=100000),
]

MODEL_SETTINGS = [
    _s('name', 'str', '', "Name of the model, used in logs and the cache. Must be unique.", advanced=False),
    _s('path', 'file', '', "The .onnx file. A relative path is relative to the instance folder.", advanced=False),
    _s('device', 'str', '', "This model's device (cpu, cuda or cuda:N). Empty: the profile's device.", unset=''),
    _s('threads', 'str', '', "CPU threads for this model. Empty: the profile's setting.", unset=''),
    _s('resize', 'choice', 'letterbox', "How images are fitted to the model input. letterbox: keep the aspect ratio "
       "and pad. stretch: ignore the aspect ratio. rect: pad only to a multiple of 32 (models with a dynamic input "
       "size only).", choices=('letterbox', 'stretch', 'rect')),
    _s('imgsz', 'int', 0, "Input size of a model with a dynamic input size (a multiple of 32): larger finds smaller "
       "body parts but is slower. 0: the model's own size.", unset=0, minimum=0, maximum=8192, label='Input size'),
    _s('min_confidence', 'float', 0.25, "Score floor: detections below it are dropped before anything else. Keep it "
       "at or below the lowest min probability in your censor configs.", minimum=0, maximum=1),
    _s('nms_iou', 'float', 0.7, "Overlap above which boxes are merged (YOLOv8/v11 exports).", minimum=0, maximum=1,
       label='NMS IoU'),
    _s('agnostic_nms', 'bool', False, "Merge overlapping boxes across classes (one box per region).",
       label='Class-agnostic NMS'),
    _s('max_det', 'int', 300, "The most detections per image. 0 = no limit.", minimum=0, maximum=100000,
       label='Max detections'),
    _s('mask_threshold', 'float', 0.5, "Segmentation models: mask probability that counts as inside the outline.",
       minimum=0, maximum=1),
    _s('classes', 'list', [], "Keep only these classes (names or ids). Empty: all.", unset=[]),
    _s('labels', 'mapping', {}, "Rename classes, e.g. person: BODY. Labels must be unique across the models.",
       unset={}, label='Rename labels'),
    _s('label_prefix', 'str', '', "Prefix for every class that is not renamed.", unset=''),
    _s('names', 'list', [], "Class names, for models without names in their metadata.", unset=[]),
    _s('layout', 'choice', 'auto', "Output format; only needed when detecting it from the file fails.",
       unset='auto', choices=('auto', 'v8', 'end2end')),
    _s('run_on', 'list', [], "Cascade: run this model on crops of these labels' detections instead of on the "
       "whole image.", unset=[], label='Run on'),
    _s('crop_padding', 'float', 0.1, "Cascade only: grow each crop by this fraction of its size.", minimum=0,
       maximum=5),
]

LANDMARK_SETTINGS = [
    _s('path', 'file', '', "The PFLD .onnx file (68 points, 112x112 input).", advanced=False),
    _s('run_on', 'mapping', {}, "Which face label gives which eye label, e.g. face: eyes. NudeNet has two: "
       "FACE_FEMALE: EYES_FEMALE, FACE_MALE: EYES_MALE.", label='Face → eye label'),
    _s('min_face_score', 'float', 0.05, "Faces below this score get no eye bars.", minimum=0, maximum=1),
    _s('device', 'str', '', "Device for this model. Empty: the profile's device.", unset=''),
    _s('threads', 'str', '', "CPU threads for this model. Empty: the profile's setting.", unset=''),
]

VIDEO, CAPTURE, LIVE, SERVER, COMFY = 'Video', 'Live capture area', 'Live, webcam and overlay', 'HTTP server', \
    'AI remove (ComfyUI)'
CONFIG_SETTINGS = [
    _s('video_censor_fps', 'int', 15, "How many frames per second of a video go through the models; the rest is "
       "filled in. More is more accurate but slower. 0 = every frame.", advanced=False, group=VIDEO, minimum=0,
       maximum=240, label='Frames per second'),
    _s('live_cap_left', 'int', 0, "Left edge of the screen area live mode captures, in pixels.", advanced=False,
       group=CAPTURE, minimum=-100000, maximum=100000, label='Left'),
    _s('live_cap_top', 'int', 0, "Top edge of the screen area live mode captures, in pixels.", advanced=False,
       group=CAPTURE, minimum=-100000, maximum=100000, label='Top'),
    _s('live_cap_width', 'int', 1920, "Width of the captured area, in pixels.", advanced=False, group=CAPTURE,
       minimum=0, maximum=100000, label='Width'),
    _s('live_cap_height', 'int', 1080, "Height of the captured area, in pixels.", advanced=False, group=CAPTURE,
       minimum=0, maximum=100000, label='Height'),
    _s('live_show_fps', 'bool', False, "Show a frames per second counter.", advanced=False, group=LIVE,
       label='Show FPS'),
    _s('live_cursor_color', 'color', [168, 93, 253], "Color of the replacement cursor in live mode.", group=LIVE,
       label='Cursor color'),
    _s('live_input_size', 'int', 0, "Model input size for live frames (a multiple of 32). Smaller (e.g. 480) is "
       "faster but finds small body parts less reliably. 0: the size in the pipeline. Only for models with "
       "resize rect.", group=LIVE, minimum=0, maximum=8192, label='Input size'),
    _s('live_frames_in_flight', 'int', 2, "Frames censored at the same time. 2 is faster, 1 has the lowest "
       "latency.", group=LIVE, minimum=1, maximum=16, label='Frames in flight'),
    _s('live_max_windows', 'int', 4, "Overlay mode: windows censored at the same time. 0 = no limit.", group=LIVE,
       minimum=0, maximum=256, label='Max windows'),
    _s('overlay_auto_programs', 'yaml', [], "Overlay auto mode: censor every window of these programs. A program "
       "name, or {program: firefox, title: 'Private Browsing'} (YAML).", group=LIVE, label='Auto programs'),
    _s('server_file_retention_hours', 'float', 24, "Kept images and videos are removed when unused this many "
       "hours. 0 keeps them.", group=SERVER, minimum=0, maximum=100000, label='File retention (hours)'),
    _s('server_video_job_grace_seconds', 'float', 30, "Video work goes on this long after its last job is "
       "deleted, so a reloaded page can take it over.", group=SERVER, minimum=0, maximum=100000,
       label='Video job grace (s)'),
    _s('server_max_video_download_mb', 'float', 500, "The largest video the server downloads, in MB.",
       group=SERVER, minimum=0, maximum=1000000, label='Max video download (MB)'),
    _s('comfy_host', 'str', 'localhost', "Host of the ComfyUI server.", group=COMFY, label='Host'),
    _s('comfy_port', 'int', 8188, "Port of the ComfyUI server.", group=COMFY, minimum=1, maximum=65535,
       label='Port'),
    _s('comfy_workflow', 'file', './data/workflow.json', "The ComfyUI workflow (JSON).", group=COMFY,
       label='Workflow'),
]


def settings_for(items: list[Setting], advanced: bool, group: Optional[str] = None) -> list[Setting]:
    return [s for s in items if s.advanced == advanced and (group is None or s.group == group)]


def groups(items: list[Setting], advanced: bool) -> list[str]:
    return list(dict.fromkeys(s.group for s in items if s.advanced == advanced))


# ---------------------------------------------------------------- YAML with comments

def _yaml():
    from ruamel.yaml import YAML  # GUI-only dependency (requirements-ui.txt)
    y = YAML()
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    y.width = 4096
    return y


def plain(value: Any) -> Any:
    """A ruamel value as plain Python (dicts, lists, str, int, float, bool, None)."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return str(value)


def _flow(value: Any) -> Any:
    """A list or mapping as a one-line ([a, b] / {a: b}) ruamel value."""
    from ruamel.yaml.comments import CommentedBase, CommentedMap, CommentedSeq
    if isinstance(value, CommentedBase):  # already a ruamel value: keep its style
        return value
    if isinstance(value, dict):
        out = CommentedMap((k, _flow(v)) for k, v in value.items())
        out.fa.set_flow_style()
        return out
    if isinstance(value, (list, tuple)):
        out = CommentedSeq(_flow(v) for v in value)
        out.fa.set_flow_style()
        return out
    return value


def _split_trailing(mapping, key) -> tuple[Optional[str], Optional[str]]:
    """
    The comment after a key's value: (the part on its own line, the lines below it). The lines below belong to
    whatever comes next (ruamel attaches them to the key before).
    """
    entry = mapping.ca.items.get(key)
    if not entry or len(entry) < 3 or entry[2] is None:
        return None, None
    text = entry[2].value
    end = text.find('\n')
    if end < 0:
        return text, None
    return text[:end + 1], (text[end + 1:] or None)


def _set_trailing(mapping, key, same_line: Optional[str], below: Optional[str]) -> None:
    from ruamel.yaml.tokens import CommentToken
    from ruamel.yaml.error import CommentMark
    text = (same_line or '\n') + (below or '')
    entry = mapping.ca.items.setdefault(key, [None, None, None, None])
    while len(entry) < 4:
        entry.append(None)
    entry[2] = None if text == '\n' else CommentToken(text, CommentMark(0), None)


def _last_key(mapping):
    keys = list(mapping)
    return keys[-1] if keys else None


def set_key(mapping, key: str, value: Any) -> None:
    """Set a key, keeping the comments around it; a new key goes at the end, above the next item's comments."""
    value = _flow(value)
    if key in mapping:
        mapping[key] = value
        return
    last = _last_key(mapping)
    mapping[key] = value
    if last is not None:
        same, below = _split_trailing(mapping, last)
        if below:
            _set_trailing(mapping, last, same, None)
            _set_trailing(mapping, key, None, below)


def remove_key(mapping, key: str) -> None:
    """Remove a key; the comments below it (belonging to what comes next) stay."""
    if key not in mapping:
        return
    keys = list(mapping)
    _same, below = _split_trailing(mapping, key)
    del mapping[key]
    mapping.ca.items.pop(key, None)
    if below:
        before = keys[keys.index(key) - 1] if keys.index(key) > 0 else None
        if before is not None:
            same_before, below_before = _split_trailing(mapping, before)
            _set_trailing(mapping, before, same_before, (below_before or '') + below)


# ---------------------------------------------------------------- presets

@dataclass
class Presets:
    presets: list[dict] = field(default_factory=list)
    default: dict = field(default_factory=dict)
    landmarks: dict = field(default_factory=dict)

    def find(self, model_path: str) -> tuple[str, dict]:
        """(title, settings) of the first preset that matches a model file; ('', default) when none does."""
        path = str(model_path).replace('\\', '/').lower()
        name = path.rsplit('/', 1)[-1]
        for preset in self.presets:
            for pattern in preset.get('match') or []:
                pattern = str(pattern).lower()
                if fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(path, pattern) \
                        or fnmatch.fnmatchcase('/' + path, pattern):
                    return str(preset.get('title', '')), copy.deepcopy(dict(preset.get('settings') or {}))
        return '', copy.deepcopy(self.default)


def load_presets(path: Path = PRESETS_FILE) -> Presets:
    try:
        data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    except (OSError, yaml.YAMLError):
        data = {}
    return Presets(list(data.get('presets') or []), dict(data.get('default') or {}),
                   dict(data.get('landmarks') or {}))


# ---------------------------------------------------------------- the profile's files

def _relative_to_instance(path: str) -> str:
    """A path inside the instance folder as a relative path (as the included profiles write them)."""
    if not path:
        return path
    p = Path(path).expanduser()
    if p.is_absolute():
        try:
            return p.resolve().relative_to(constants.instance_dir).as_posix()
        except ValueError:
            return str(p)
    return path


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else constants.instance_dir / p


def _number(text: str) -> Any:
    """'4' -> 4 (for threads and class ids); other text stays text."""
    text = str(text).strip()
    return int(text) if text.lstrip('-').isdigit() else text


class ProfileSettings:
    """
    The config.yml and pipeline.yml of a profile, loaded with their comments. Change them with set_value,
    add_model and friends; problems() lists what would stop them from working; save() writes the changed files.
    """

    def __init__(self, profile: str, presets: Optional[Presets] = None):
        self.profile = profile
        self.config_file, _censor, self.pipeline_file = resolve_profile_files(profile)
        self.presets = presets or load_presets()
        self._yaml = _yaml()
        self._config_text = self.config_file.read_text(encoding='utf-8')
        self._pipeline_text = self.pipeline_file.read_text(encoding='utf-8')
        self.config = self._load(self._config_text, self.config_file)
        self.pipeline = self._load(self._pipeline_text, self.pipeline_file)
        if self.pipeline.get('models') is None:
            set_key(self.pipeline, 'models', [])
            self.pipeline['models'].fa.set_block_style()

    def _load(self, text: str, path: Path):
        from ruamel.yaml.comments import CommentedMap
        from ruamel.yaml.error import YAMLError
        try:
            data = self._yaml.load(text)
        except YAMLError as e:
            raise ValueError(f"{path} is not valid YAML: {e}") from e
        if data is None:
            return CommentedMap()
        if not isinstance(data, CommentedMap):
            raise ValueError(f"{path} does not hold a mapping.")
        return data

    # ------------------------------------------------------------ reading

    @property
    def models(self) -> list:
        return self.pipeline['models']

    @property
    def landmarks(self):
        return self.pipeline.get('landmarks')

    @staticmethod
    def values(mapping, settings: list[Setting]) -> dict[str, Any]:
        """The value of each setting: from the file, else its default."""
        out = {}
        for s in settings:
            value = plain(mapping.get(s.key)) if mapping is not None and s.key in mapping else None
            if value is None:
                value = copy.deepcopy(s.spec.default)
            elif s.spec.kind in ('str', 'path', 'file', 'device'):
                value = str(value)
            out[s.key] = value
        return out

    @staticmethod
    def is_enabled(entry) -> bool:
        return entry is not None and entry.get('enabled', True) is not False

    def model_title(self, index: int) -> str:
        model = self.models[index]
        name = model.get('name') or Path(str(model.get('path', ''))).stem
        return str(name or f'Model {index + 1}')

    def preset_title(self, model) -> str:
        return self.presets.find(str(model.get('path', '')))[0]

    # ------------------------------------------------------------ editing

    def set_value(self, mapping, setting: Setting, value: Any) -> None:
        if setting.spec.kind in ('str', 'path', 'file', 'device') and isinstance(value, str):
            value = value.strip()
        if setting.unset is not NOT_SET and value == setting.unset:
            remove_key(mapping, setting.key)
            return
        if setting.key == 'path':
            value = _relative_to_instance(value)
        elif setting.key == 'threads':
            value = _number(value)
        elif setting.key in ('classes', 'run_on') and isinstance(value, list):
            value = [_number(v) for v in value] if setting.key == 'classes' else value
        set_key(mapping, setting.key, value)

    def set_model_path(self, index: int, path: str) -> None:
        """Choose another file for a model: the matching preset fills in the settings the model does not have."""
        model = self.models[index]
        set_key(model, 'path', _relative_to_instance(path))
        _title, preset = self.presets.find(path)
        for key, value in preset.items():
            if key not in model:
                set_key(model, key, value)

    def add_model(self, path: str) -> int:
        """Add a model with the preset for its file; returns its index."""
        from ruamel.yaml.comments import CommentedMap
        model = CommentedMap()
        model['name'] = self._unique_name(Path(path).stem.replace('-', '_') or 'model')
        model['path'] = _relative_to_instance(path)
        for key, value in self.presets.find(path)[1].items():
            set_key(model, key, value)
        models = self.models
        if len(models):
            previous = models[-1]
            last = _last_key(previous)
            same, below = _split_trailing(previous, last)
            models.append(model)
            _set_trailing(previous, last, same, '\n')  # an empty line between the models
            if below:  # the comments below the last model stay below the models
                _set_trailing(model, _last_key(model), None, below)
        else:
            models.append(model)
        return len(models) - 1

    def _unique_name(self, base: str) -> str:
        names = {str(m.get('name') or Path(str(m.get('path', ''))).stem) for m in self.models}
        name, n = base, 2
        while name in names or name == 'landmarks':
            name, n = f'{base}_{n}', n + 1
        return name

    def remove_model(self, index: int) -> None:
        models = self.models
        model = models[index]
        last = _last_key(model)
        _same, below = _split_trailing(model, last) if last is not None else (None, None)
        if index > 0:  # the comments above the removed model go; the ones below it stay
            previous = models[index - 1]
            prev_last = _last_key(previous)
            same_prev, _old = _split_trailing(previous, prev_last)
            _set_trailing(previous, prev_last, same_prev, below)
        else:  # the comments above the first model describe it
            models.ca.comment = None
            entry = self.pipeline.ca.items.get('models')
            if entry and len(entry) > 3:
                entry[3] = None
        del models[index]

    def set_enabled(self, entry, on: bool) -> None:
        if on:
            remove_key(entry, 'enabled')
        elif 'enabled' not in entry:
            # right after the name (or first), so it is easy to see in the file
            keys = list(entry)
            position = keys.index('name') + 1 if 'name' in keys else 0
            entry.insert(position, 'enabled', False)
        else:
            entry['enabled'] = False

    def add_landmarks(self, path: str, face_labels: list[str]) -> None:
        """Add eye bars, for the face labels the models produce (face -> eyes, FACE_FEMALE -> EYES_FEMALE)."""
        from ruamel.yaml.comments import CommentedMap
        entry = CommentedMap()
        entry['path'] = _relative_to_instance(path)
        run_on = {}
        for label in face_labels:
            eye = label.replace('FACE', 'EYES').replace('Face', 'Eyes').replace('face', 'eyes')
            run_on[label] = eye if eye != label else f'{label}_eyes'
        set_key(entry, 'run_on', run_on or {'face': 'eyes'})
        for key, value in self.presets.landmarks.items():
            set_key(entry, key, value)
        set_key(self.pipeline, 'landmarks', entry)

    def remove_landmarks(self) -> None:
        remove_key(self.pipeline, 'landmarks')

    # ------------------------------------------------------------ checking and saving

    def config_text(self) -> str:
        return self._dump(self.config)

    def pipeline_text(self) -> str:
        return self._dump(self.pipeline)

    def _dump(self, data) -> str:
        out = io.StringIO()
        self._yaml.dump(data, out)
        return out.getvalue()

    def changed(self) -> bool:
        return self.config_text() != self._config_text or self.pipeline_text() != self._pipeline_text

    def problems(self) -> tuple[list[str], list[str]]:
        """(errors, warnings): errors stop the profile from working and block saving."""
        from core.pipeline_config import pipeline_config_from_dict
        errors, warnings = [], []
        try:
            config_from_dict(plain(self.config), 'config.yml')
        except (ValueError, TypeError) as e:
            errors.append(str(e))

        spec = plain(self.pipeline)
        try:
            _workers, _jobs, backend_name = pipeline_runtime_from_dict(spec, 'pipeline.yml')
            if not backend.is_available(backend_name):
                warnings.append(f"The {backend_name} backend is not installed (see docs/backends.md).")
        except ValueError as e:
            errors.append(str(e))
        resolved = pipeline_spec_from_dict(spec)
        for key in PIPELINE_RUNTIME_KEYS:
            resolved.pop(key, None)
        if not resolved.get('models'):
            errors.append("Switch on at least one model." if spec.get('models') else "Add at least one model.")
        else:
            try:
                pipeline_config_from_dict(resolved, constants.instance_dir)
            except (RuntimeError, ValueError, TypeError, KeyError) as e:
                errors.append(f"pipeline.yml: {e}")
        entries = [(self.model_title(i), m) for i, m in enumerate(self.models)]
        if self.landmarks is not None:
            entries.append(('Eye bars', self.landmarks))
        for title, entry in entries:
            if not self.is_enabled(entry):
                continue
            if not entry.get('path'):
                errors.append(f"{title}: choose a model file.")
            elif not _resolve(str(entry['path'])).is_file():
                warnings.append(f"{title}: {entry['path']} does not exist.")
        return errors, warnings

    def save(self) -> list[Path]:
        """Write the changed files (the previous version is kept in configs/_gui/<profile>/backup/)."""
        written = []
        for path, original, text in ((self.config_file, self._config_text, self.config_text()),
                                     (self.pipeline_file, self._pipeline_text, self.pipeline_text())):
            if text == original:
                continue
            backup = paths.profile_dir(self.profile) / 'backup' / path.name
            write_text_atomic(backup, original)
            write_text_atomic(path, text)
            written.append(path)
        self._config_text, self._pipeline_text = self.config_text(), self.pipeline_text()
        return written


# ---------------------------------------------------------------- profiles

def check_new_profile_name(name: str) -> str:
    """The reason a name cannot be used for a new profile, or ''."""
    name = name.strip()
    if not name:
        return "Enter a name."
    if name.startswith(('_', '.')) or '/' in name or '\\' in name or Path(name).name != name:
        return "A profile name cannot start with '_' or '.' or contain slashes."
    if any(existing.lower() == name.lower() for existing in list_profiles()) \
            or (constants.profiles_path / name).exists():
        return f"There is already a profile named '{name}'."
    return ''


def duplicate_profile(source: str, name: str) -> str:
    """
    Copy a profile (its folder, and the GUI's censor settings for it) to a new profile; returns the new name.

    :raises ValueError: if the name cannot be used.
    """
    name = name.strip()
    problem = check_new_profile_name(name)
    if problem:
        raise ValueError(problem)
    shutil.copytree(constants.profiles_path / source, constants.profiles_path / name)
    gui_censor = paths.gui_censor_file(source)
    if gui_censor.is_file():
        target = paths.gui_censor_file(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gui_censor, target)
        from . import backgrounds  # the tiles' background images
        if backgrounds.folder(source).is_dir():
            shutil.copytree(backgrounds.folder(source), backgrounds.folder(name))
    return name


def included_profiles_source() -> Path:
    return constants.install_dir / 'configs'


def can_copy_included_profiles() -> bool:
    source = included_profiles_source()
    return any((source / p).is_dir() and not (constants.profiles_path / p).exists() for p in INCLUDED_PROFILES)


def copy_included_profiles() -> list[str]:
    """Copy the included profiles that the instance does not have yet; returns their names."""
    copied = []
    for profile in INCLUDED_PROFILES:
        source, target = included_profiles_source() / profile, constants.profiles_path / profile
        if source.is_dir() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target)
            copied.append(profile)
    return copied
