"""
The modes the GUI can start, their settings, and the command line that runs one (python main.py <mode> ...).

The settings mirror main.py's arguments. Each mode runs in its own process with the profile and the GUI's censor
config (--censor-config), so a mode that rereads its censor config (live, webcam, overlay, http) follows the
changes made in the GUI.
"""
from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import constants

from .options import OptionSpec, defaults

# Mode settings also use these kinds (on top of options.KINDS): a file or folder, and a folder.
PATH_KINDS = ('path', 'dir')


@dataclass(frozen=True)
class ModeSpec:
    name: str                   # as main.py takes it
    title: str
    description: str
    options: tuple[OptionSpec, ...]
    realtime: bool              # runs until stopped and follows censor config changes
    progress: bool = False      # reports progress (file mode: --progress json)


def _vcam_options() -> tuple[OptionSpec, ...]:
    return (
        OptionSpec('vcam', 'bool', False, label='Virtual camera',
                   description='Also send the censored video to a virtual camera.'),
        OptionSpec('vcam_w', 'int', 1920, label='Camera width', minimum=1),
        OptionSpec('vcam_h', 'int', 1080, label='Camera height', minimum=1),
        OptionSpec('vcam_fps', 'int', 10, label='Camera fps', minimum=1),
    )


MODES: dict[str, ModeSpec] = {m.name: m for m in (
    ModeSpec('file', 'Files', 'Censor images and videos from a file or folder.', (
        OptionSpec('input', 'path', str(constants.uncensored_path), label='Input',
                   description='A file, or a folder with images and videos.'),
        OptionSpec('output', 'dir', str(constants.censored_path), label='Output folder'),
        OptionSpec('recursive', 'bool', False, label='Include subfolders'),
        OptionSpec('skip_existing', 'bool', False, label='Skip existing',
                   description='Skip files that already exist in the output folder.'),
        OptionSpec('only_analyze', 'bool', False, label='Only analyze',
                   description="Only detect (fills the cache), don't censor."),
        OptionSpec('override_cache', 'bool', False, label='Ignore cache', description='Detect again.'),
    ), realtime=False, progress=True),
    ModeSpec('overlay', 'Overlay', 'Censor windows in place. Choose the windows to censor below, or add them once it runs.', (
        OptionSpec('auto', 'bool', False, label='Auto mode',
                   description='Censor every window of the programs in overlay_auto_programs (config.yml) and '
                               'the programs below.'),
        OptionSpec('auto_programs', 'list', [], label='Auto programs', description='E.g. celluloid, mpv.'),
        OptionSpec('command', 'str', '', label='Start program',
                   description='A program to start and censor, e.g. celluloid --new-window video.mp4. '
                               'Empty: add windows once it runs.'),
        OptionSpec('curtain', 'bool', False, label='Curtain',
                   description='Cover the screens while the program starts (only with Start program).'),
    ), realtime=True),
    ModeSpec('http', 'HTTP', 'Start the server for the browser extension.', (
        OptionSpec('host', 'str', 'localhost', label='Host'),
        OptionSpec('port', 'int', 8443, label='Port', minimum=1, maximum=65535),
        OptionSpec('ssl', 'bool', False, label='HTTPS'),
        OptionSpec('ssl_cert', 'path', str(constants.certs_path / 'cert.pem'), label='Certificate'),
        OptionSpec('ssl_key', 'path', str(constants.certs_path / 'key.pem'), label='Key'),
    ), realtime=True),
    ModeSpec('live', 'Live', 'Censor the screen in real time, shown in a window.', _vcam_options(),
             realtime=True),
    ModeSpec('webcam', 'Webcam', 'Censor a webcam in real time.', (
        OptionSpec('device', 'int', 0, label='Camera', minimum=0, description='The camera number (0 is the first).'),
        *_vcam_options(),
    ), realtime=True),
)}


def default_values(mode: str) -> dict[str, Any]:
    return defaults(list(MODES[mode].options))


def complete_values(mode: str, values: dict[str, Any] | None) -> dict[str, Any]:
    """The mode's values with defaults for missing ones; unknown keys are dropped."""
    result = default_values(mode)
    for key, value in (values or {}).items():
        if key in result and value is not None:
            result[key] = value
    return result


def check_values(mode: str, values: dict[str, Any], windows: Sequence[int] = ()) -> list[str]:
    """
    Problems that keep the mode from starting, as messages for the user. windows: overlay mode's windows to censor
    from the start (chosen in the GUI, not saved: their ids are only valid while they are open).
    """
    values = complete_values(mode, values)
    problems = []
    if mode == 'file':
        if not str(values['input']).strip():
            problems.append('Choose an input file or folder.')
        elif not Path(values['input']).exists():
            problems.append(f"The input {values['input']} does not exist.")
        if not str(values['output']).strip():
            problems.append('Choose an output folder.')
    elif mode == 'overlay':
        try:
            shlex.split(values['command'])
        except ValueError as e:
            problems.append(f"Start program: {e}.")
        if values['curtain'] and not values['command'].strip():
            problems.append('Curtain only works with Start program.')
        if windows and values['command'].strip():
            problems.append('Choose windows to censor or a program to start, not both.')
    elif mode == 'http' and values['ssl']:
        for key, what in (('ssl_cert', 'certificate'), ('ssl_key', 'key')):
            if not Path(values[key]).is_file():
                problems.append(f"The {what} {values[key]} does not exist.")
    return problems


def build_command(mode: str, profile: str, censor_config: Path, values: dict[str, Any] | None,
                  main_py: Path | None = None, windows: Sequence[int] = ()) -> list[str]:
    """The command line that runs a mode. Call check_values first. windows: see check_values."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    v = complete_values(mode, values)
    main_py = main_py or constants.install_dir / 'main.py'
    cmd = [sys.executable, str(main_py), mode, '--profile', profile, '--censor-config', str(censor_config)]

    if mode == 'file':
        cmd += ['-i', str(v['input']), '-o', str(v['output']), '--progress', 'json']
        for key in ('recursive', 'skip_existing', 'only_analyze', 'override_cache'):
            if v[key]:
                cmd.append('--' + key.replace('_', '-'))
    elif mode in ('live', 'webcam'):
        if mode == 'webcam':
            cmd += ['--device', str(int(v['device']))]
        if v['vcam']:
            cmd += ['--vcam', '--vcam-w', str(int(v['vcam_w'])), '--vcam-h', str(int(v['vcam_h'])),
                    '--vcam-fps', str(int(v['vcam_fps']))]
    elif mode == 'overlay':
        cmd.append('--overlay-control')  # the GUI adds and removes windows (OverlayPanel)
        programs = [str(p).strip() for p in v['auto_programs'] if str(p).strip()]
        if v['auto'] or programs:
            cmd += ['--auto', *programs]
        for window in windows:
            cmd += ['--window', str(int(window))]
        command = shlex.split(v['command'])
        if command:
            if v['curtain']:
                cmd.append('--curtain')
            cmd += ['--', *command]
    elif mode == 'http':
        cmd += ['--host', str(v['host']), '--port', str(int(v['port']))]
        if v['ssl']:
            cmd += ['--ssl', '--ssl-cert', str(v['ssl_cert']), '--ssl-key', str(v['ssl_key'])]
    return cmd
