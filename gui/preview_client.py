"""The GUI's side of the preview process (app/preview.py): it starts it, asks for renders and reads the results."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import QCoreApplication, QObject, QTemporaryDir, Signal
from PySide6.QtGui import QImage

import constants
from gui.runner import CommandRunner

LOG_LINES = 12  # the last lines of output shown when the process fails
STOP_WAIT_MS = 3000  # how long stop() waits for the process to end before it kills it


@dataclass
class Rendered:
    """A picture as the preview process rendered it."""
    image: Optional[QImage]               # censored; None without a usable censor config
    width: int
    height: int
    detections: list[dict[str, Any]] = field(default_factory=list)  # label, score, box [x, y, w, h]


def preview_command(profile: str, censor_config: Path, main_py: Optional[Path] = None) -> list[str]:
    main_py = main_py or constants.install_dir / 'main.py'
    return [sys.executable, str(main_py), 'preview', '--profile', profile, '--censor-config', str(censor_config)]


class PreviewClient(QObject):
    """
    One preview process. render() asks for the given pictures with the censor config as it is in its file now; a
    newer render replaces one that is still running.
    """
    ready = Signal()
    rendered = Signal(str, object)      # key, Rendered
    renderFailed = Signal(str, str)     # key, message
    configProblem = Signal(str)         # '' when the config is fine again
    busyChanged = Signal(bool)
    stopped = Signal(str)               # why, '' when it was asked to stop

    def __init__(self, profile: str, censor_config: Path, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.profile = profile
        self.censor_config = censor_config
        self.is_ready = False
        self.busy = False
        self._runner: Optional[CommandRunner] = None
        self._log: list[str] = []
        self._next_id = 0
        self._out = QTemporaryDir()
        app = QCoreApplication.instance()
        if app is not None:  # the GUI quits with the preview open: don't leave the process behind
            app.aboutToQuit.connect(self.stop)

    def is_running(self) -> bool:
        return self._runner is not None and self._runner.is_running()

    def start(self) -> None:
        if self.is_running():
            return
        self.is_ready = False
        self._log = []
        self._runner = CommandRunner(self)
        self._runner.progress.connect(self._event)
        self._runner.output.connect(self._output)
        self._runner.finished.connect(self._finished)
        self._runner.start(preview_command(self.profile, self.censor_config))

    def stop(self) -> None:
        """
        Stop the process and wait for it to end (killed after STOP_WAIT_MS), so it is never left running when its
        QProcess goes away, e.g. when the window closes.
        """
        runner, self._runner = self._runner, None
        if runner is not None and runner.is_running():
            runner.finished.disconnect(self._finished)
            process = runner.process
            process.closeWriteChannel()  # it ends when its input closes...
            runner.stop()                # ...and Ctrl+C stops a render that is running
            if not process.waitForFinished(STOP_WAIT_MS):
                process.kill()
                process.waitForFinished(1000)
        if runner is not None:
            runner.deleteLater()
        self._set_busy(False)
        self.is_ready = False

    def render(self, pictures: list[tuple[str, Path]]) -> None:
        """Render (key, path) pictures. Starts the process if it is not running."""
        self.start()
        self._next_id += 1
        self._runner.send({'cmd': 'render', 'id': self._next_id, 'out_dir': self._out.path(),
                           'images': [{'key': key, 'path': str(path)} for key, path in pictures]})
        self._set_busy(True)

    def _set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            self.busyChanged.emit(busy)

    def _output(self, line: str) -> None:
        self._log = (self._log + [line])[-LOG_LINES:]

    def _event(self, event: dict) -> None:
        kind = event.get('event')
        if kind == 'preview_ready':
            self.is_ready = True
            self.ready.emit()
        elif kind == 'preview_config':
            self.configProblem.emit('' if event.get('ok') else str(event.get('text') or 'unusable'))
        elif kind == 'preview_image':
            if event.get('id') != self._next_id:
                self._delete(event.get('output'))
                return  # an older render
            image = None
            if event.get('output'):
                image = QImage(str(event['output']))
                self._delete(event['output'])
                if image.isNull():
                    self.renderFailed.emit(str(event.get('key')), 'could not read the rendered picture')
                    return
            self.rendered.emit(str(event.get('key')), Rendered(
                image, int(event.get('width') or 0), int(event.get('height') or 0),
                [d for d in event.get('detections') or [] if isinstance(d, dict)]))
        elif kind == 'preview_error':
            if event.get('id') == self._next_id:
                self.renderFailed.emit(str(event.get('key')), str(event.get('text') or 'failed'))
        elif kind == 'preview_done':
            if event.get('id') == self._next_id:
                self._set_busy(False)

    @staticmethod
    def _delete(path: Any) -> None:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _finished(self, code: int, stopped: bool) -> None:
        self._runner = None
        self.is_ready = False
        self._set_busy(False)
        if stopped:
            self.stopped.emit('')
            return
        tail = '\n'.join(self._log[-LOG_LINES:])
        self.stopped.emit(f"The preview stopped (exit code {code}).\n{tail}".strip())
