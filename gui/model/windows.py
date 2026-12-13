"""
The open windows, for choosing which ones overlay mode censors from the start (its --window). Read in the GUI's own
process, with the same window code and filter as overlay mode (app.live.overlay_control.app_windows).
"""
from __future__ import annotations

import os
from typing import Any


def open_windows() -> tuple[list[dict[str, Any]], str]:
    """(the windows the user can choose, as {'id', 'title', 'program'}; why they can't be read, or '')."""
    from app.live import windowing
    from app.live.overlay_control import app_windows

    problem = windowing.session_problem()
    if problem:
        return [], problem
    try:
        display = windowing.get().open_display()
    except Exception as e:
        return [], f"Could not read the open windows: {e}"
    try:
        return app_windows(display, skip_pids={os.getpid()}), ''  # not the GUI's own windows
    except Exception as e:
        return [], f"Could not read the open windows: {e}"
    finally:
        display.close()


def still_open(chosen: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The chosen windows that are still open, and the ones that were closed meanwhile."""
    windows, problem = open_windows()
    if problem:
        return list(chosen), []  # can't tell: let overlay mode report it
    ids = {w['id'] for w in windows}
    return [w for w in chosen if w['id'] in ids], [w for w in chosen if w['id'] not in ids]
