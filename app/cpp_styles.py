"""
Building custom censor styles for the cpp backend: <custom_styles_dir>/<name>/style.cpp is compiled into a shared
library (a plugin, see censor_core's censor_style_plugin.h), which censor_core loads from the style's plugin_path.

Builds are cached in cache/custom_styles/<name>-<hash>.so. The hash covers the style's source files, its
build.yml, its folder, the plugin header and the compiler, so a style is only rebuilt when one of them changes.

CS_STYLE_DIR is defined as the style's folder (a string literal), so a plugin can read files next to style.cpp
(the built plugin itself lives in the cache).

An optional build.yml next to style.cpp adds compiler flags:

    cxxflags: [-O3, -march=native]     # before the source file
    ldflags: [-lm]                     # after it (libraries)
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import yaml

import constants
from core.custom_styles import check_name

CPP_STYLE_FILE = 'style.cpp'
BUILD_FILE = 'build.yml'
SOURCE_SUFFIXES = {'.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hxx', '.inl'}
BASE_FLAGS = ['-std=c++17', '-O2', '-shared', '-fPIC']
COMPILE_TIMEOUT_SECONDS = 300
_MAX_ERROR_LINES = 40


class CppStyleError(RuntimeError):
    """A style.cpp can't be built."""


_lock = threading.Lock()
_builds: dict[tuple, Path] = {}             # (files signature, compiler, header) -> built plugin
_compiler_versions: dict[str, str] = {}


def find_compiler() -> str:
    """The C++ compiler: $CXX, else c++, g++ or clang++ on PATH."""
    candidates = [os.environ['CXX']] if os.environ.get('CXX') else ['c++', 'g++', 'clang++']
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
    raise CppStyleError("no C++ compiler found to build custom styles for the cpp backend: install one "
                        "(e.g. g++) or set CXX.")


def plugin_include_dir() -> Path:
    """The folder with censor_style_plugin.h of the installed censor_core (2.3 or newer)."""
    try:
        import censor_core
    except ImportError as e:
        raise CppStyleError("custom styles for the cpp backend need censor_core, which is not installed.") from e
    if not hasattr(censor_core, 'plugin_include_dir'):
        raise CppStyleError(f"custom styles for the cpp backend need censor_core 2.3 or newer, but "
                            f"{getattr(censor_core, '__version__', 'an older one')} is installed.")
    return Path(censor_core.plugin_include_dir())


def _compiler_version(compiler: str) -> str:
    with _lock:
        if compiler in _compiler_versions:
            return _compiler_versions[compiler]
    try:
        out = subprocess.run([compiler, '--version'], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        out = ''
    with _lock:
        return _compiler_versions.setdefault(compiler, out)


def _source_files(folder: Path) -> list[Path]:
    files = [p for p in folder.rglob('*') if p.is_file() and (p.suffix.lower() in SOURCE_SUFFIXES or p.name == BUILD_FILE)]
    return sorted(files, key=lambda p: p.relative_to(folder).as_posix())


def _style_dir_define(folder: Path) -> str:
    """-DCS_STYLE_DIR="<folder>", escaped as a C string literal (the compiler is run without a shell)."""
    escaped = str(folder.resolve()).replace('\\', '\\\\').replace('"', '\\"')
    return f'-DCS_STYLE_DIR="{escaped}"'


def _build_flags(folder: Path, name: str) -> tuple[list[str], list[str]]:
    path = folder / BUILD_FILE
    if not path.is_file():
        return [], []
    try:
        spec = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise CppStyleError(f"custom style '{name}': {path} is not valid YAML: {e}") from None

    def flags(key: str) -> list[str]:
        value: Any = spec.get(key, []) if isinstance(spec, dict) else None
        if value is None:
            return []
        if not isinstance(value, list) or not all(isinstance(v, (str, int, float)) for v in value):
            raise CppStyleError(f"custom style '{name}': {key} in {path} must be a list of flags.")
        return [str(v) for v in value]

    if not isinstance(spec, dict):
        raise CppStyleError(f"custom style '{name}': {path} must be a mapping with cxxflags and/or ldflags.")
    unknown = set(spec) - {'cxxflags', 'ldflags'}
    if unknown:
        raise CppStyleError(f"custom style '{name}': unknown key(s) in {path}: {', '.join(sorted(unknown))} "
                            f"(expected cxxflags, ldflags).")
    return flags('cxxflags'), flags('ldflags')


def build_style(styles_dir: Path | str, name: str) -> Path:
    """
    The compiled plugin of <styles_dir>/<name>/style.cpp, built if it isn't yet (or its sources changed).

    :raises CppStyleError: if there is no style.cpp, no compiler, or it fails to compile.
    """
    name = check_name(name)
    folder = Path(styles_dir) / name
    source = folder / CPP_STYLE_FILE
    if not source.is_file():
        hint = " (it has a style.py, which only the python backend runs)" if (folder / 'style.py').is_file() else ""
        raise CppStyleError(f"custom style '{name}' has no {source}{hint}; the cpp backend needs a style.cpp.")

    compiler = find_compiler()
    include_dir = plugin_include_dir()
    header = include_dir / 'censor_style_plugin.h'
    files = _source_files(folder)
    signature = (str(folder), compiler, tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files),
                 header.stat().st_mtime_ns)
    with _lock:
        cached = _builds.get(signature)
    if cached is not None and cached.is_file():
        return cached

    cxxflags, ldflags = _build_flags(folder, name)
    digest = hashlib.sha256()
    for part in (header.read_bytes(), compiler.encode(), _compiler_version(compiler).encode(),
                 repr((BASE_FLAGS, _style_dir_define(folder), cxxflags, ldflags)).encode()):
        digest.update(part)
        digest.update(b'\0')
    for path in files:
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    out_dir = constants.custom_styles_build_path
    output = out_dir / f"{name}-{digest.hexdigest()[:16]}.so"

    with _lock:
        if not output.is_file():
            _compile(compiler, include_dir, folder, source, output, cxxflags, ldflags, name)
            for old in out_dir.glob(f"{name}-*.so"):
                if old != output:
                    old.unlink(missing_ok=True)  # a loaded plugin stays usable after its file is removed
        _builds[signature] = output
    return output


def _compile(compiler: str, include_dir: Path, folder: Path, source: Path, output: Path, cxxflags: list[str],
             ldflags: list[str], name: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    command = [compiler, *BASE_FLAGS, _style_dir_define(folder), *cxxflags, f'-I{include_dir}', f'-I{folder}', str(source), '-o', str(tmp),
               *ldflags]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=COMPILE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        tmp.unlink(missing_ok=True)
        raise CppStyleError(f"custom style '{name}': compiling {source} took longer than "
                            f"{COMPILE_TIMEOUT_SECONDS} s.") from None
    except OSError as e:
        raise CppStyleError(f"custom style '{name}': can't run {compiler}: {e}") from None
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        lines = (result.stderr or result.stdout).strip().splitlines()
        if len(lines) > _MAX_ERROR_LINES:
            lines = lines[:_MAX_ERROR_LINES] + [f"... ({len(lines) - _MAX_ERROR_LINES} more lines)"]
        details = '\n'.join(lines)
        raise CppStyleError(f"custom style '{name}': {source} failed to compile:\n{details}")
    os.replace(tmp, output)


def available_cpp_styles(styles_dir: Path | str) -> list[str]:
    """The names of the folders in styles_dir that have a style.cpp."""
    from core.custom_styles import _NAME_RE
    styles_dir = Path(styles_dir)
    if not styles_dir.is_dir():
        return []
    return sorted(p.name for p in styles_dir.iterdir()
                  if p.is_dir() and _NAME_RE.match(p.name) and (p / CPP_STYLE_FILE).is_file())


def clear_cache() -> None:
    with _lock:
        _builds.clear()
