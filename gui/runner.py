"""Running CensorTool commands (a mode, or `get label_models`) as child processes."""
from __future__ import annotations

import json
import os
import signal
import sys
from typing import Optional

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

import constants
from app.progress import GUI_PID_ENV, parse_line

STOP_TIMEOUT_MS = 8000  # after asking a mode to stop, kill it if it is still running after this


def _environment() -> QProcessEnvironment:
    env = QProcessEnvironment.systemEnvironment()
    env.insert('PYTHONUNBUFFERED', '1')  # output (and progress) arrives while it runs, not at exit
    env.insert('PYTHONIOENCODING', 'utf-8')
    env.insert(GUI_PID_ENV, str(os.getpid()))  # the process stops when the GUI does (app.progress.stop_with_gui)
    return env


class CommandRunner(QObject):
    """
    Runs one command at a time. Output arrives line by line: progress events (file mode --progress json) as
    progress(dict), everything else as output(str).
    """
    started = Signal()
    output = Signal(str)
    stdout_line = Signal(str)  # also emitted as output; only the lines on stdout
    progress = Signal(dict)
    finished = Signal(int, bool)  # exit code, whether it was stopped by the user

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.process: Optional[QProcess] = None
        self._stopping = False
        self._buffers = {QProcess.StandardOutput: b'', QProcess.StandardError: b''}
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._kill)

    def is_running(self) -> bool:
        return self.process is not None and self.process.state() != QProcess.NotRunning

    def start(self, command: list[str]) -> None:
        if self.is_running():
            raise RuntimeError('a command is already running')
        self._stopping = False
        self._buffers = {QProcess.StandardOutput: b'', QProcess.StandardError: b''}
        process = QProcess(self)
        process.setProcessEnvironment(_environment())
        process.setWorkingDirectory(str(constants.instance_dir))  # user data is relative to it
        process.readyReadStandardOutput.connect(lambda: self._read(QProcess.StandardOutput))
        process.readyReadStandardError.connect(lambda: self._read(QProcess.StandardError))
        process.started.connect(self.started)
        process.errorOccurred.connect(self._error)
        process.finished.connect(self._finished)
        self.process = process
        process.start(command[0], command[1:])

    def send(self, command: dict) -> None:
        """Write a command to the process as a JSON line on its stdin (overlay mode's --overlay-control)."""
        if self.is_running():
            self.process.write((json.dumps(command) + '\n').encode())

    def stop(self) -> None:
        """Ask the process to stop (Ctrl+C), and kill it if it has not stopped after STOP_TIMEOUT_MS."""
        if not self.is_running():
            return
        self._stopping = True
        pid = self.process.processId()
        if sys.platform != 'win32' and pid:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        else:
            self.process.terminate()  # untested on Windows: a console program may ignore it, then it is killed
        self._kill_timer.start(STOP_TIMEOUT_MS)

    def _kill(self) -> None:
        if self.is_running():
            self.output.emit('Did not stop in time, killed it.')
            self.process.kill()

    def _read(self, channel) -> None:
        self.process.setReadChannel(channel)
        data = self._buffers[channel] + bytes(self.process.readAll())
        *lines, self._buffers[channel] = data.split(b'\n')
        for raw in lines:
            self._line(raw, channel)

    def _line(self, raw: bytes, channel) -> None:
        line = raw.decode('utf-8', errors='replace').rstrip('\r')
        # tqdm and similar redraw a line with \r: show only its last state
        line = line.rsplit('\r', 1)[-1]
        event = parse_line(line)
        if event is not None:
            self.progress.emit(event)
        elif line.strip():
            self.output.emit(line)
            if channel == QProcess.StandardOutput:
                self.stdout_line.emit(line)

    def _error(self, error) -> None:
        if error == QProcess.FailedToStart:
            self.output.emit(f"Could not start: {self.process.errorString()}")
            self._finished(-1, QProcess.CrashExit)

    def _finished(self, code: int, _status) -> None:
        if self.process is None:
            return
        self._kill_timer.stop()
        for channel in list(self._buffers):  # a last line without a newline
            if self._buffers[channel]:
                self._line(self._buffers[channel], channel)
                self._buffers[channel] = b''
        process, self.process = self.process, None
        process.deleteLater()
        self.finished.emit(code, self._stopping)
