"""
The GUI's preview (python main.py preview --profile <p> --censor-config <file>, started by the GUI; internal).

It loads the profile's models once and censors the pictures the GUI asks for with the censor config file, which it
reads again for every request, so the GUI's latest edits are used. Every model runs once per picture (all of them,
so the GUI can show every label); after that the detections come from the image cache and a request only redraws.

Commands come in on stdin, one JSON object per line:

    {"cmd": "render", "id": 3, "out_dir": "/tmp/x", "images": [{"key": "ab12", "path": "/.../ab12.jpg"}, ...]}

A newer render replaces one that is still running: what is not done yet is dropped. stdin closing ends the process.

Events go to stdout (app.progress):

    {"event": "preview_ready"}                                  the models are loaded
    {"event": "preview_config", "ok": true}                     the censor config was read and is used
    {"event": "preview_config", "ok": false, "text": "..."}     it can't be used: the previous one is kept
    {"event": "preview_image", "id": 3, "key": "ab12", "output": "/tmp/x/ab12-3.jpg", "width": 800,
     "height": 600, "detections": [{"label": "face", "score": 0.9, "box": [x, y, w, h]}, ...]}
    {"event": "preview_error", "id": 3, "key": "ab12", "text": "..."}
    {"event": "preview_done", "id": 3, "complete": true}       complete: false when a newer render replaced it

"output" is a new file for every render, which the GUI deletes once it has read it. Without a usable censor config
"output" is null (the GUI then shows the picture uncensored).
"""
from __future__ import annotations

import json
import queue
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
from loguru import logger

import constants
from app.progress import emit_event

from .config import (CensorConfigError, cc, censor_config_pipeline_errors, make_image_pipeline,
                     read_censor_config_from_file)

JPEG_QUALITY = 92
_END = object()  # stdin closed


def _read_commands(lines, requests: 'queue.Queue') -> None:
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
        except ValueError:
            logger.warning(f"Preview: not JSON: {line[:80]!r}")
            continue
        if not isinstance(command, dict) or command.get('cmd') != 'render' \
                or not isinstance(command.get('images'), list):
            logger.warning(f"Preview: unknown command: {line[:80]!r}")
            continue
        requests.put(command)
    requests.put(_END)


def _latest(requests: 'queue.Queue', block: bool) -> Any:
    """
    The newest request waiting (older ones are dropped); None if there is none and block is False. When stdin has
    closed, _END comes after the newest request.
    """
    try:
        item = requests.get(block=block)
    except queue.Empty:
        return None
    ended = item is _END
    latest = None if ended else item
    while True:
        try:
            newer = requests.get_nowait()
        except queue.Empty:
            break
        if newer is _END:
            ended = True
        else:
            latest = newer
    if latest is None:
        return _END
    if ended:
        requests.put(_END)
    return latest


def _newer(requests: 'queue.Queue') -> Any:
    """A newer render request waiting, or None (stdin closing does not interrupt a render)."""
    item = _latest(requests, block=False)
    if item is _END:
        requests.put(_END)
        return None
    return item


def _detections(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [{'label': d['label'], 'score': round(float(d['score']), 4), 'box': [float(v) for v in d['box']]}
            for d in result.get('detections') or []]


class _Preview:
    def __init__(self, pipeline, censor_config_path: Optional[str]):
        self.pipeline = pipeline
        self.censor_config_path = censor_config_path
        self.censor_config: Optional[dict[str, Any]] = None
        self.detections: dict[str, tuple[list[dict], int, int]] = {}  # key -> (detections, width, height)
        self.cache_dir = str(constants.image_cache_path)

    def read_config(self) -> None:
        try:
            config = read_censor_config_from_file(self.censor_config_path)
        except (CensorConfigError, OSError, ValueError) as e:
            emit_event({'event': 'preview_config', 'ok': False, 'text': f"Could not read the censor config: {e}"})
            return
        except Exception as e:  # noqa: BLE001 - e.g. a custom style that fails to build
            emit_event({'event': 'preview_config', 'ok': False, 'text': str(e)})
            return
        errors = censor_config_pipeline_errors(config, self.pipeline)
        if errors:
            emit_event({'event': 'preview_config', 'ok': False,
                        'text': "The censor config can't be used with this profile's models: " + '; '.join(errors)})
            return
        self.censor_config = config
        emit_event({'event': 'preview_config', 'ok': True})

    def render(self, request: dict, requests: 'queue.Queue') -> Any:
        """Render a request. Returns a newer request that arrived meanwhile (or _END), else None."""
        render_id = request.get('id')
        out_dir = Path(str(request.get('out_dir') or '.'))
        images = [i for i in request['images'] if isinstance(i, dict) and i.get('key') and i.get('path')]
        self.read_config()

        # every model once per picture (no config: all of them), for the labels; then from the cache
        pending = {}
        for image in images:
            if image['key'] not in self.detections:
                job = cc.Job(image=str(image['path']), cache_base_dir=self.cache_dir)
                pending[image['key']] = self.pipeline.submit(job)
        newer = self._collect_detections(pending, render_id, requests)
        if newer is not None:
            return newer

        handles = {}
        for image in images:
            key = image['key']
            if key not in self.detections:
                continue  # failed above
            if self.censor_config is None:
                detections, width, height = self.detections[key]
                emit_event({'event': 'preview_image', 'id': render_id, 'key': key, 'output': None,
                            'width': width, 'height': height, 'detections': detections})
                continue
            job = cc.Job(image=str(image['path']), cache_base_dir=self.cache_dir, config=self.censor_config)
            handles[key] = self.pipeline.submit(job)
        while handles:
            done = cc.wait_any(list(handles.values()))
            key = next(k for k, h in handles.items() if h is done)
            del handles[key]
            job = done.job
            if not job.success:
                emit_event({'event': 'preview_error', 'id': render_id, 'key': key, 'text': job.error or 'failed'})
            else:
                output = out_dir / f"{key}-{render_id}.jpg"
                detections, width, height = self.detections[key]
                if cv2.imwrite(str(output), job.result['image'], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                    emit_event({'event': 'preview_image', 'id': render_id, 'key': key, 'output': str(output),
                                'width': width, 'height': height, 'detections': detections})
                else:
                    emit_event({'event': 'preview_error', 'id': render_id, 'key': key,
                                'text': f"could not write {output}"})
            newer = _newer(requests)
            if newer is not None:
                for handle in handles.values():
                    handle.job.cancel()
                emit_event({'event': 'preview_done', 'id': render_id, 'complete': False})
                return newer
        emit_event({'event': 'preview_done', 'id': render_id, 'complete': True})
        return None

    def _collect_detections(self, pending: dict, render_id: Any, requests: 'queue.Queue') -> Any:
        while pending:
            done = cc.wait_any(list(pending.values()))
            key = next(k for k, h in pending.items() if h is done)
            del pending[key]
            job = done.job
            if job.success:
                result = job.result
                height, width = result['image'].shape[:2]
                self.detections[key] = (_detections(result), width, height)
            else:
                emit_event({'event': 'preview_error', 'id': render_id, 'key': key, 'text': job.error or 'failed'})
            newer = _newer(requests)
            if newer is not None:
                for handle in pending.values():
                    handle.job.cancel()
                emit_event({'event': 'preview_done', 'id': render_id, 'complete': False})
                return newer
        return None


def run_preview(censor_config_path: Optional[str], lines=None) -> None:
    """Serve render requests from lines (stdin) until it closes."""
    requests: queue.Queue = queue.Queue()
    reader = threading.Thread(target=_read_commands, args=(sys.stdin if lines is None else lines, requests),
                              daemon=True, name='preview-commands')
    with make_image_pipeline(mode='p') as pipeline:
        preview = _Preview(pipeline, censor_config_path)
        reader.start()
        emit_event({'event': 'preview_ready'})
        request = None
        while True:
            if request is None:
                request = _latest(requests, block=True)
            if request is _END:
                break
            request = preview.render(request, requests)
