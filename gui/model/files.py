"""Reading and writing the GUI's YAML files."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


def write_text_atomic(path: Path, text: str) -> None:
    """
    Write a file so readers see either the old or the new contents, never a half-written file (a running mode
    rereads the censor config while the GUI writes it).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_yaml(path: Path, data: Any, header: str = '') -> None:
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None, width=120)
    write_text_atomic(path, header + text)


def read_yaml_dict(path: Path) -> dict:
    """The mapping in a YAML file; {} when the file is missing, invalid or not a mapping (logged)."""
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as e:
        logger.warning(f"Could not read {path}, using defaults: {e}")
        return {}
    if data is None:
        return {}
    if not isinstance(data, dict):
        logger.warning(f"{path} does not hold a mapping, using defaults.")
        return {}
    return data
