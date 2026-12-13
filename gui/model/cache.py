"""
The labels of a profile's models, cached in configs/_gui/<profile>/cache.yml.

Getting them loads the models (`main.py get label_models`, run by the GUI in a child process), so they are kept
until the profile's pipeline.yml changes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import paths
from .files import read_yaml_dict, write_yaml


@dataclass(frozen=True)
class LabelInfo:
    labels: list[str]            # every label, sorted
    segmentation: list[str]      # the labels with outlines: clip_to targets, shape mask


def pipeline_hash(pipeline_file: Path) -> str:
    return hashlib.sha256(Path(pipeline_file).read_bytes()).hexdigest()[:16]


def cached_labels(profile: str, pipeline_file: Path) -> Optional[LabelInfo]:
    """The cached labels, None if there are none for the current pipeline.yml."""
    data = read_yaml_dict(paths.cache_file(profile))
    labels, segmentation = data.get('labels'), data.get('segmentation')
    if (data.get('pipeline_hash') != pipeline_hash(pipeline_file) or not isinstance(labels, list)
            or not isinstance(segmentation, list)):
        return None
    return LabelInfo([str(label) for label in labels], [str(label) for label in segmentation])


def store_labels(profile: str, pipeline_file: Path, info: LabelInfo) -> None:
    write_yaml(paths.cache_file(profile), {'pipeline_hash': pipeline_hash(pipeline_file),
                                           'labels': list(info.labels), 'segmentation': list(info.segmentation)})


def labels_command(profile: str, main_py: Path) -> list[str]:
    return [sys.executable, str(main_py), 'get', 'label_models', '--profile', profile]


def parse_labels_output(stdout: str) -> LabelInfo:
    """The labels from the output of `main.py get label_models` (one JSON object on a line of its own)."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith('{'):
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if isinstance(data, dict):
                return LabelInfo(sorted(data),
                                 sorted(label for label, info in data.items()
                                        if isinstance(info, dict) and info.get('segmentation')))
    raise ValueError("no label list in the output of get label_models")
