"""
The pictures in the censor config window's preview: copies kept per profile in configs/_gui/<profile>/preview/,
named after their contents (the same picture is only added once), with their order and original names in
pictures.yml there.
"""
from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from loguru import logger

from constants import IMAGE_EXT

from . import paths
from .files import read_yaml_dict, write_yaml

LIST_FILE = 'pictures.yml'


@dataclass(frozen=True)
class Picture:
    key: str    # from the contents
    path: Path  # the copy
    name: str   # the original file name, shown to the user


def is_picture_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXT


def _key(path: Path) -> str:
    h = hashlib.blake2b(digest_size=8)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class PreviewPictures:
    def __init__(self, profile: str):
        self.folder = paths.preview_dir(profile)
        self.pictures: list[Picture] = []
        self._load()

    def _load(self) -> None:
        listed = read_yaml_dict(self.folder / LIST_FILE).get('pictures') or []
        changed = False
        for entry in listed if isinstance(listed, list) else []:
            if not isinstance(entry, dict) or not isinstance(entry.get('file'), str):
                changed = True
                continue
            path = self.folder / Path(entry['file']).name  # only files in the folder
            if not path.is_file():
                logger.warning(f"Preview picture {path} is gone, removed from the list.")
                changed = True
                continue
            self.pictures.append(Picture(path.stem, path, str(entry.get('name') or path.name)))
        if changed:
            self._save()

    def _save(self) -> None:
        write_yaml(self.folder / LIST_FILE, {'pictures': [{'file': p.path.name, 'name': p.name}
                                                          for p in self.pictures]})

    def keys(self) -> list[str]:
        return [p.key for p in self.pictures]

    def get(self, key: str) -> Picture:
        return next(p for p in self.pictures if p.key == key)

    def add(self, files: Iterable[Path]) -> tuple[list[str], list[str]]:
        """Copy pictures in. Returns (the keys added, a message per file that was not)."""
        added, problems = [], []
        known = set(self.keys())
        for source in map(Path, files):
            if not source.is_file():
                problems.append(f"{source.name}: not a file.")
                continue
            if not is_picture_file(source):
                problems.append(f"{source.name}: not a picture ({', '.join(IMAGE_EXT)}).")
                continue
            try:
                key = _key(source)
                if key in known:
                    problems.append(f"{source.name}: already in the preview.")
                    continue
                self.folder.mkdir(parents=True, exist_ok=True)
                target = self.folder / f"{key}{source.suffix.lower()}"
                shutil.copyfile(source, target)
            except OSError as e:
                problems.append(f"{source.name}: {e}")
                continue
            self.pictures.append(Picture(key, target, source.name))
            known.add(key)
            added.append(key)
        if added:
            self._save()
        return added, problems

    def remove(self, key: str) -> None:
        picture = self.get(key)
        self.pictures.remove(picture)
        try:
            picture.path.unlink()
        except OSError as e:
            logger.warning(f"Could not delete {picture.path}: {e}")
        self._save()
