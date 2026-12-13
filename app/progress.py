"""
Machine-readable progress for file mode (--progress json), for programs that run CensorTool, such as the GUI.

Each event is one line on stdout: PREFIX followed by a JSON object. Other output (logging, backend messages) can
be mixed in, so a reader only looks at lines that start with PREFIX. Events:

    {"event": "start", "images": 12, "videos": 2}
    {"event": "file", "kind": "image", "path": "...", "status": "ok" | "error" | "skipped", "error": "..."}
    {"event": "done", "ok": 13, "errors": 1, "skipped": 0}

"error" is only present for status "error".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

PREFIX = '@censortool-progress '
FORMATS = ('bar', 'json')  # bar: the normal tqdm progress bar


def parse_line(line: str) -> Optional[dict[str, Any]]:
    """The event of a progress line, or None if the line is not one."""
    if not line.startswith(PREFIX):
        return None
    try:
        event = json.loads(line[len(PREFIX):])
    except ValueError:
        return None
    return event if isinstance(event, dict) and 'event' in event else None


class Progress:
    """Reports file mode progress as JSON lines. A disabled Progress does nothing (the tqdm bar is used then)."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.ok = 0
        self.errors = 0
        self.skipped = 0

    def _emit(self, event: dict[str, Any]) -> None:
        if not self.enabled:
            return
        sys.stdout.write(PREFIX + json.dumps(event) + '\n')
        sys.stdout.flush()

    def start(self, images: int, videos: int) -> None:
        self._emit({'event': 'start', 'images': images, 'videos': videos})

    def file(self, kind: str, path: Path | str, status: str, error: str | None = None) -> None:
        if status == 'ok':
            self.ok += 1
        elif status == 'error':
            self.errors += 1
        else:
            self.skipped += 1
        event = {'event': 'file', 'kind': kind, 'path': str(path), 'status': status}
        if status == 'error':
            event['error'] = str(error)
        self._emit(event)

    def done(self) -> None:
        self._emit({'event': 'done', 'ok': self.ok, 'errors': self.errors, 'skipped': self.skipped})
