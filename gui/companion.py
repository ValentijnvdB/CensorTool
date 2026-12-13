"""
--ui for the live modes and the HTTP server: the mode uses the GUI's censor config of its profile, and the censor
config window runs next to it in its own process (python main.py ui --censor-window <pid>). The mode rereads the
censor config when it changes, so edits in the window apply right away.

The window closes when the mode stops; closing the window leaves the mode running. It can be opened again:
- from its own tray icon (the window process stays, as a tray icon, when the window is closed);
- with show_window(), which the mode calls for the 'c' key in the live window and the overlay's tray menu. It sends
  'show' to the window process over its stdin, or starts it again when it has ended (no tray, or in overlay mode,
  where the overlay's tray icon is used instead of a second one).
The window process also ends when its stdin closes (the mode is gone).

Nothing here imports Qt: the mode itself does not need it.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

import constants
from app.config import list_profiles, resolve_profile_files

UI_MODES = ('live', 'webcam', 'overlay', 'http', 'https')
REMOVE_HINT = "Install the GUI with 'pip install -r requirements-ui.txt', or start without --ui."


def missing_requirements() -> str:
    """Why the window cannot be shown ('' when it can)."""
    if importlib.util.find_spec('PySide6') is None:
        return f"--ui needs PySide6, which is not installed. {REMOVE_HINT}"
    return ''


def profile_name(profile: Optional[str]) -> str:
    """
    The name of the profile (a folder in configs/) the window edits: the given name, or a path to a profile
    folder in configs/; without a profile, the one the mode would use.

    :raises ValueError: if it is not a profile in configs/.
    """
    profiles = list_profiles()
    if profile is None:
        if not profiles:
            raise ValueError(f"No profiles found in '{constants.profiles_path}'.")
        return profiles[0]
    if profile in profiles:
        return profile
    folder = Path(profile).expanduser()
    if folder.is_dir() and folder.resolve().parent == constants.profiles_path.resolve() \
            and folder.name in profiles:
        return folder.name
    if folder.is_dir():
        raise ValueError(f"--ui only works with the profiles in '{constants.profiles_path}', not '{profile}'.")
    raise ValueError(f"There is no profile '{profile}' in '{constants.profiles_path}'.")


def prepare_censor_config(profile: str) -> Path:
    """
    Write the profile's GUI censor config (made from the defaults when the GUI has none yet), and return the
    censor config generated from it, for the mode's --censor-config.
    """
    from gui.model import cache, censor
    _config_file, profile_censor_config, pipeline_file = resolve_profile_files(profile)
    info = cache.cached_labels(profile, pipeline_file)
    config = censor.load_or_create(profile, profile_censor_config, info.labels if info else None)
    return censor.save(profile, config, info.labels if info else None, info.segmentation if info else None)


SHOW = 'show'  # the line that asks the window process to show the window

_lock = threading.Lock()
_window: Optional[subprocess.Popen] = None
_profile: Optional[str] = None
_tray = True


def _launch(profile: str, tray: bool) -> subprocess.Popen:
    command = [sys.executable, str(constants.install_dir / 'main.py'), 'ui', '--profile', profile,
               '--censor-window', str(os.getpid())]
    if not tray:
        command.append('--censor-window-no-tray')
    # its own session / process group: Ctrl+C in the terminal stops the mode, which then closes the window
    kwargs = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == 'win32' \
        else {'start_new_session': True}
    return subprocess.Popen(command, stdin=subprocess.PIPE, text=True, **kwargs)


def start_window(profile: str, tray: bool = True) -> subprocess.Popen:
    """
    Start the censor config window for a profile; it closes itself when this process ends. tray: whether it
    stays as a tray icon when the window is closed (overlay mode has its own tray icon, with 'Open censor config').
    """
    global _window, _profile, _tray
    with _lock:
        _profile, _tray = profile, tray
        _window = _launch(profile, tray)
        return _window


def is_active() -> bool:
    """Whether this process was started with --ui (show_window can be used)."""
    return _profile is not None


def show_window() -> None:
    """Show the censor config window (again): ask the window process, or start it again when it has ended."""
    global _window
    with _lock:
        if _profile is None:
            return
        if _window is not None and _window.poll() is None:
            try:
                _window.stdin.write(SHOW + '\n')
                _window.stdin.flush()
                return
            except (BrokenPipeError, OSError, ValueError):
                pass  # it is ending: start a new one
        _window = _launch(_profile, _tray)


def stop_window(process: Optional[subprocess.Popen] = None) -> None:
    """Close the window process when the mode stops (also one that show_window started again)."""
    global _profile
    with _lock:
        _profile = None  # show_window starts no new one from now on
        processes = [p for p in (process, _window) if p is not None]
    for proc in dict.fromkeys(processes):
        _stop(proc)


def _stop(process: subprocess.Popen) -> None:
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()


def process_alive(pid: int) -> bool:
    """Whether a process exists (the mode the window belongs to)."""
    if sys.platform == 'win32':
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
