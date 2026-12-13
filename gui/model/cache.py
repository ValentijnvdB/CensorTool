"""
The labels of a profile's models, cached in configs/_gui/<profile>/cache.yml.

Getting them loads the models (`main.py get labels`, run by the GUI in a child process), so they are kept until
the profile's pipeline.yml changes.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Optional

from . import paths
from .files import read_yaml_dict, write_yaml

LABELS_HEADER = 'ALL VALID LABELS:'


def pipeline_hash(pipeline_file: Path) -> str:
    return hashlib.sha256(Path(pipeline_file).read_bytes()).hexdigest()[:16]


def cached_labels(profile: str, pipeline_file: Path) -> Optional[list[str]]:
    """The cached labels, None if there are none for the current pipeline.yml."""
    data = read_yaml_dict(paths.cache_file(profile))
    labels = data.get('labels')
    if data.get('pipeline_hash') != pipeline_hash(pipeline_file) or not isinstance(labels, list):
        return None
    return [str(label) for label in labels]


def store_labels(profile: str, pipeline_file: Path, labels: list[str]) -> None:
    write_yaml(paths.cache_file(profile), {'pipeline_hash': pipeline_hash(pipeline_file), 'labels': list(labels)})


def labels_command(profile: str, main_py: Path) -> list[str]:
    return [sys.executable, str(main_py), 'get', 'labels', '--profile', profile]


def parse_labels_output(stdout: str) -> list[str]:
    """The labels from the output of `main.py get labels`: the lines after its header line."""
    lines = stdout.splitlines()
    try:
        start = lines.index(LABELS_HEADER) + 1
    except ValueError:
        raise ValueError(f"no '{LABELS_HEADER}' line in the output of get labels") from None
    return [line.strip() for line in lines[start:] if line.strip()]
