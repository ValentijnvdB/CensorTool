import json
import sys
from pathlib import Path

import pytest

from app.progress import PREFIX, Progress, parse_line


def lines(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if line]


def test_disabled_progress_prints_nothing(capsys):
    progress = Progress()
    progress.start(1, 0)
    progress.file('image', 'a.jpg', 'ok')
    progress.done()
    assert lines(capsys) == []


def test_events_are_prefixed_json_lines(capsys):
    progress = Progress(enabled=True)
    progress.start(images=2, videos=1)
    progress.file('image', 'a.jpg', 'ok')
    progress.file('image', 'b.jpg', 'error', 'cannot read')
    progress.file('video', 'c.mp4', 'skipped')
    progress.done()

    out = lines(capsys)
    assert all(line.startswith(PREFIX) for line in out)
    events = [json.loads(line[len(PREFIX):]) for line in out]
    assert events == [
        {'event': 'start', 'images': 2, 'videos': 1},
        {'event': 'file', 'kind': 'image', 'path': 'a.jpg', 'status': 'ok'},
        {'event': 'file', 'kind': 'image', 'path': 'b.jpg', 'status': 'error', 'error': 'cannot read'},
        {'event': 'file', 'kind': 'video', 'path': 'c.mp4', 'status': 'skipped'},
        {'event': 'done', 'ok': 1, 'errors': 1, 'skipped': 1},
    ]


def test_parse_line_reads_events_and_ignores_other_output():
    assert parse_line(PREFIX + '{"event": "done", "ok": 3}') == {'event': 'done', 'ok': 3}
    assert parse_line('INFO some log line') is None
    assert parse_line(PREFIX + 'not json') is None
    assert parse_line(PREFIX + '[1, 2]') is None
    assert parse_line(PREFIX + '{"no_event": 1}') is None


def _stop_with_gui(gui_pid: str):
    import os
    import subprocess
    import sys
    from app.progress import GUI_PID_ENV
    code = ("import os; from app.progress import GUI_PID_ENV, stop_with_gui; stop_with_gui(); "
            "print(GUI_PID_ENV in os.environ)")
    return subprocess.run([sys.executable, '-c', code], env={**os.environ, GUI_PID_ENV: gui_pid},
                          capture_output=True, text=True, cwd=Path(__file__).parents[1])


def test_stop_with_gui_runs_on_while_the_gui_does():
    import os
    result = _stop_with_gui(str(os.getpid()))  # this test is the 'GUI': it runs
    assert result.returncode == 0 and result.stdout.strip() == 'False'  # not passed on to its own children


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux only')
def test_stop_with_gui_stops_when_the_gui_is_gone():
    result = _stop_with_gui('1')  # not its parent: the GUI ended already
    assert result.returncode == 1 and 'has closed' in result.stderr
