"""Qt parts of the GUI, offscreen. Skipped without PySide6."""
import json
import os
import sys
import time

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('PySide6')

from PySide6.QtCore import QEventLoop, QPoint, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.progress import PREFIX  # noqa: E402
from gui.model import paths  # noqa: E402
from gui.model.options import OptionSpec  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError('timed out')
        loop = QEventLoop()
        QTimer.singleShot(20, loop.quit)
        loop.exec()


@pytest.fixture
def profile(configs_dir):
    folder = configs_dir / 'test'
    folder.mkdir()
    (folder / 'pipeline.yml').write_text('backend: python\nmodels: []\n')
    (folder / 'config.yml').write_text('{}\n')
    (folder / 'censor_config.yml').write_text('features_to_censor: [face]\n')
    return 'test'


def test_runner_splits_progress_and_output(app):
    from gui.runner import CommandRunner
    runner = CommandRunner()
    lines, events, finished = [], [], []
    runner.output.connect(lines.append)
    runner.progress.connect(events.append)
    runner.finished.connect(lambda code, stopped: finished.append((code, stopped)))
    script = (f"import sys; print({PREFIX!r} + {json.dumps(json.dumps({'event': 'start', 'images': 1}))}); "
              "print('hello'); print('to stderr', file=sys.stderr); sys.stdout.write('no newline')")
    runner.start([sys.executable, '-c', script])
    wait_until(lambda: finished)
    assert finished == [(0, False)]
    assert events == [{'event': 'start', 'images': 1}]
    assert sorted(lines) == ['hello', 'no newline', 'to stderr']


@pytest.mark.skipif(sys.platform == 'win32', reason='stops with SIGINT')
def test_runner_stop_interrupts_the_process(app):
    from gui.runner import CommandRunner
    runner = CommandRunner()
    lines, finished = [], []
    runner.output.connect(lines.append)
    runner.finished.connect(lambda code, stopped: finished.append(stopped))
    script = ("import time\nprint('ready', flush=True)\ntry:\n    time.sleep(30)\n"
              "except KeyboardInterrupt:\n    print('interrupted')")
    runner.start([sys.executable, '-c', script])
    wait_until(lambda: 'ready' in lines)
    runner.stop()
    wait_until(lambda: finished)
    assert finished == [True] and 'interrupted' in lines


def test_option_form_round_trip(app):
    from gui.widgets import OptionForm
    specs = [OptionSpec('n', 'int', 3, minimum=0), OptionSpec('f', 'float', 0.5), OptionSpec('b', 'bool', False),
             OptionSpec('c', 'color', [1, 2, 3]), OptionSpec('ch', 'choice', 'b', choices=('a', 'b')),
             OptionSpec('l', 'list', ['x']), OptionSpec('s', 'str', 'hi'), OptionSpec('p', 'dir', '/tmp')]
    form = OptionForm(specs)
    assert form.values() == {'n': 3, 'f': 0.5, 'b': False, 'c': [1, 2, 3], 'ch': 'b', 'l': ['x'], 's': 'hi',
                             'p': '/tmp'}
    changed = []
    form.valuesChanged.connect(changed.append)
    form.set_values({'n': 7, 'b': True, 'l': ['a', 'b']})
    assert changed == []  # set_values is silent
    assert form.values()['n'] == 7 and form.values()['b'] is True and form.values()['l'] == ['a', 'b']
    form.widgets['s'].setText('edited')
    assert changed == ['s']


def test_option_form_keeps_precise_floats_and_survives_wrong_types(app):
    from gui.widgets import OptionForm
    specs = [OptionSpec('n', 'int', 3), OptionSpec('f', 'float', 0.5), OptionSpec('a', 'float', 0.0, auto='strength')]
    form = OptionForm(specs, {'n': None, 'f': 0.0005, 'a': 0.12345})
    assert form.values() == {'n': 3, 'f': 0.0005, 'a': 0.12345}  # not rounded to 3 decimals; None -> the default
    form.set_values({'n': 'many', 'f': [1], 'a': 'x'})
    assert form.values() == {'n': 3, 'f': 0.5}  # wrong types -> the defaults (auto for 'a')


def test_session_creates_the_gui_config_from_the_profile(app, profile):
    from gui.session import open_session
    session, error = open_session(profile)
    assert error == ''
    assert session.censor_config_path == paths.censor_config_file(profile)
    assert session.censor_config_path.is_file()
    assert session.config.features['face'].enabled
    session.config.features['face'].inverse = True
    session.schedule_save()
    session.flush()
    from gui.model import censor
    assert censor.load(profile).features['face'].inverse
    assert 'blur' in session.censor_styles()


def test_session_for_a_broken_profile(app, configs_dir):
    (configs_dir / 'broken').mkdir()
    from gui.session import open_session
    session, error = open_session('broken')
    assert session is None and 'has no' in error


def test_main_window_checks_settings_before_starting(app, profile, tmp_path):
    from gui.main_window import MainWindow
    window = MainWindow(profile)
    assert window.session.profile == profile
    window._select_mode('file')
    window._forms['file'].set_values({'input': str(tmp_path / 'missing')})
    window._start_or_stop()
    assert not window.runner.is_running()
    assert 'does not exist' in window.problems.text()
    window._select_mode('http')
    window.close()
    from gui.model import state
    assert state.load().mode == 'http' and state.load().profile == profile


@pytest.fixture
def censor_window(app, profile, configs_dir):
    from gui.censor_window import CensorConfigWindow
    from gui.model import cache, state
    from gui.session import open_session
    cache.store_labels(profile, configs_dir / profile / 'pipeline.yml',
                       cache.LabelInfo(['BODY', 'eyes', 'face', 'nipple_exposed'], ['BODY']))
    session, _ = open_session(profile)
    gui_state = state.GuiState()
    window = CensorConfigWindow(session, gui_state, lambda: None)
    yield window
    window.close()


def test_censor_window_shows_enabled_features_first(censor_window):
    w = censor_window
    assert w.order == ['face', 'BODY', 'eyes', 'nipple_exposed']
    assert w.selected == 'face'
    assert w.style_tiles['blur'].isChecked()


def test_censor_window_edits_are_saved(censor_window):
    from gui.model import censor
    w = censor_window
    w._feature_clicked('eyes')
    w.feature_tiles['eyes'].switch.toggle()
    w._style_clicked('bar')
    w.border_tile.switch.toggle()
    w.session.flush()
    saved = censor.load(w.session.profile)
    assert saved.features['eyes'].enabled and saved.features['eyes'].style == 'bar'
    assert saved.features['eyes'].border_enabled
    generated = censor.load(w.session.profile).to_censor_config()
    assert 'eyes' in generated['features_to_censor']


def test_censor_window_tiles_keep_their_place(censor_window):
    from gui.model import censor
    w = censor_window
    w.feature_tiles['nipple_exposed'].switch.toggle()
    w._refresh_order()
    assert w.order[-1] == 'nipple_exposed'  # switching on does not move it
    w._sort('enabled')
    assert w.order[:2] == ['face', 'nipple_exposed']
    w.session.save_now()
    assert censor.load(w.session.profile).order[:2] == ['face', 'nipple_exposed']


def test_censor_window_moves_tiles(censor_window):
    w = censor_window
    first, last = w.order[0], w.order[-1]
    w.feature_tiles[last].moveRequested.emit('start')
    assert w.order[:2] == [last, first]
    w.feature_tiles[last].moveRequested.emit('end')
    assert w.order[-1] == last
    w.feature_box.dropped.emit(last, first)  # dragged onto the first tile
    assert w.order[0] == last
    assert [t.label for t in w.feature_box.tiles] == w.order


def test_censor_window_drop_target(censor_window):
    w = censor_window
    w.show()
    wait_until(lambda: w.feature_box.tiles[0].isVisible())
    tiles = w.feature_box.tiles
    left = tiles[1].geometry().center() - QPoint(20, 0)
    right = tiles[1].geometry().center() + QPoint(20, 0)
    assert w.feature_box.target(left)[0] == tiles[1].label
    assert w.feature_box.target(right)[0] == tiles[2].label
    assert w.feature_box.target(tiles[-1].geometry().center() + QPoint(20, 0))[0] is None


def test_feature_tile_shows_its_style(censor_window):
    w = censor_window
    w._feature_clicked('face')
    w._style_clicked('pixel')
    tile = w.feature_tiles['face']
    assert tile.style_name.text() == 'Pixelate' and not tile.style_picture.pixmap().isNull()


def test_censor_window_hide_disabled(censor_window):
    w = censor_window
    w.hide_button.setChecked(True)
    assert w.order == ['face'] and w.state.hide_disabled


def test_censor_window_copy_flow(censor_window):
    w = censor_window
    w._style_clicked('pixel')                 # face: pixel
    w.state.copy_parts = ['style']
    w.copy_button.click()                     # start copying from face
    assert w.copy_source == 'face' and w.banner.isVisibleTo(w)
    w._feature_clicked('BODY')
    assert w.copy_source is None and not w.banner.isVisibleTo(w)
    assert w.config.features['BODY'].style == 'pixel' and w.selected == 'BODY'
    w.copy_button.click()                     # start, then cancel with a second click
    w.copy_button.click()
    assert w.copy_source is None
    w.copy_button.click()
    w._cancel_copy()                          # Esc
    w._feature_clicked('eyes')
    assert w.config.features['eyes'].style == 'blur'


def test_censor_window_rename(censor_window):
    w = censor_window
    w._set_name('face', 'Face')
    assert w.feature_tiles['face'].title() == 'Face'
    w._set_name('face', None)
    assert w.feature_tiles['face'].title() == 'face'


def _sidebar_forms(window):
    from gui.widgets import OptionForm
    return {tuple(form.widgets): form for form in window.sidebar_scroll.widget().findChildren(OptionForm)}


def test_sidebar_border_overlay_and_advanced_edits_go_to_the_right_settings(censor_window):
    w = censor_window
    w.border_tile.switch.toggle()
    w.overlay_tile.switch.toggle()
    forms = _sidebar_forms(w)
    forms[('color', 'thickness')].widgets['thickness'].setValue(5)
    forms[('probability', 'stickers')].widgets['stickers'].setText('plants, cats')
    forms[('min_probability', 'width_area_safety', 'height_area_safety', 'time_safety')
          ].widgets['min_probability'].setValue(0.6)
    shape = forms[('shape', 'clip_to')].widgets['shape']  # its own Shape section, above Advanced
    shape.setCurrentIndex(shape.findText('circle'))

    face = w.config.features['face']
    assert face.border == {'color': [0, 0, 0], 'thickness': 5}
    assert face.overlay_settings['sticker'] == {'probability': 1.0, 'stickers': ['plants', 'cats']}
    assert face.advanced['min_probability'] == 0.6 and face.advanced['shape'] == 'circle'  # both sections kept
    box = w.config.to_censor_config()['feature_overrides']['face']
    assert box['shape'] == 'circle' and box['min_probability'] == 0.6
    assert box['border'] == {'color': [0, 0, 0], 'thickness': 5}
    assert box['overlay']['stickers'] == ['plants', 'cats']


def test_global_inverse_style_settings_are_edited(censor_window):
    from gui.widgets import OptionForm
    w = censor_window
    w._open_global_settings()
    dialog = w._global_dialog
    assert isinstance(dialog.inverse_form, OptionForm)
    dialog.inverse_form.widgets['strength'].setValue(77)
    assert w.config.to_censor_config()['inverse_censor_style'] == {'type': 'blur', 'strength': 77}
    dialog.close()


def test_loading_drops_settings_that_do_not_belong(configs_dir):
    import yaml
    from gui.model import censor, paths
    path = paths.gui_censor_file('test')
    path.parent.mkdir(parents=True)
    advanced = {'min_probability': 0.3, 'shape': 'default'}
    path.write_text(yaml.safe_dump({'features': {'face': {
        'border': {'color': [1, 2, 3], 'thickness': 3, **advanced},
        'overlay_settings': {'sticker': {'probability': 0.5, **advanced}},
        'style_settings': {'blur': {'strength': 40, **advanced}, 'custom, glass': {'radius': 3}},
    }}}))
    face = censor.load('test').features['face']
    assert face.border == {'color': [1, 2, 3], 'thickness': 3}
    assert face.overlay_settings['sticker'] == {'probability': 0.5, 'stickers': []}
    assert face.style_settings == {'blur': {'strength': 40}, 'custom, glass': {'radius': 3}}


def test_clip_to_offers_the_segmentation_labels_by_name(censor_window):
    from gui.widgets import MultiChoiceButton
    w = censor_window
    w._set_name('BODY', 'Body')
    w.advanced_collapsed = False
    w._rebuild_sidebar()
    button = w.sidebar_scroll.widget().findChild(MultiChoiceButton)
    assert button.choices == ['BODY'] and button.isEnabled() and button.text() == 'None'
    button._toggle('BODY', True)
    assert button.text() == 'Body'
    assert w.config.features['face'].advanced['clip_to'] == ['BODY']
    assert w.config.to_censor_config(segmentation=['BODY'])['feature_overrides']['face']['clip_to'] == ['BODY']


def test_shape_mask_is_only_offered_for_segmentation_labels(censor_window):
    from gui.widgets import OptionForm
    w = censor_window
    w.advanced_collapsed = False
    w._rebuild_sidebar()

    def shape_choices():
        forms = [f for f in w.sidebar_scroll.widget().findChildren(OptionForm) if 'shape' in f.widgets]
        return [s.choices for s in forms[0].specs if s.key == 'shape'][0]

    assert 'mask' not in shape_choices()       # face
    w._feature_clicked('BODY')
    assert 'mask' in shape_choices()


def test_no_segmentation_model_disables_clip_to(app, profile, configs_dir):
    from gui.censor_window import CensorConfigWindow
    from gui.model import cache, state
    from gui.session import open_session
    from gui.widgets import MultiChoiceButton
    cache.store_labels(profile, configs_dir / profile / 'pipeline.yml', cache.LabelInfo(['face'], []))
    session, _ = open_session(profile)
    window = CensorConfigWindow(session, state.GuiState(), lambda: None)
    window.advanced_collapsed = False
    window._rebuild_sidebar()
    button = window.sidebar_scroll.widget().findChild(MultiChoiceButton)
    assert not button.isEnabled() and 'no segmentation model' in button.toolTip()
    window.close()


def _settle():
    for _ in range(4):
        loop = QEventLoop()
        QTimer.singleShot(20, loop.quit)
        loop.exec()


def test_tiles_grow_to_fill_the_window_and_never_shrink(censor_window):
    w = censor_window
    w.show()
    scales = []
    for size in ((700, 500), (1000, 700), (1400, 900), (2000, 1300)):
        w.resize(*size)
        _settle()
        scales.append((w.feature_flow.scale * w.feature_flow.height_factor, w.style_flow.scale))
        style = next(iter(w.style_tiles.values()))
        assert w.border_tile.height() <= style.height()  # never taller than the style tiles
    assert scales[0][0] == 1.0               # too small: the smallest feature tiles, and they scroll
    features = [s[0] for s in scales]        # a larger window never gives smaller feature tiles
    assert features == sorted(features) and features[-1] > 1.0
    # until the handle is dragged, the style part gets the height it needs (at least 15%): its tiles fit
    assert all(s[1] >= 1.0 for s in scales), scales
    for scroll in (w.feature_scroll, w.style_scroll):  # everything fits when there is room
        assert not scroll.verticalScrollBar().isVisible()


# ---------------------------------------------------------------- profile settings

def test_profile_settings_dialog_saves_on_save_only(app, profile, configs_dir):
    pytest.importorskip('ruamel.yaml')
    from gui.model.profile_settings import ProfileSettings
    from gui.profile_window import ProfileSettingsDialog
    (configs_dir / 'test' / 'pipeline.yml').write_text(
        'backend: python  # comment\nmodels:\n  - name: m\n    path: m.onnx\n')
    (configs_dir / 'test' / 'config.yml').write_text(
        'video_censor_fps: 15\nlive_cap_top: 0\nlive_cap_left: 0\nlive_cap_height: 1080\nlive_cap_width: 1920\n'
        'live_show_fps: false\nlive_cursor_color: [1, 2, 3]\n')
    dialog = ProfileSettingsDialog(ProfileSettings('test'))
    assert not dialog.save_button.isEnabled()          # nothing changed
    assert 'does not exist' in dialog.warnings.text()  # m.onnx

    from gui.widgets import OptionForm
    forms = dialog.simple_scroll.widget().findChildren(OptionForm)
    video = next(f for f in forms if 'video_censor_fps' in f.widgets)
    video.widgets['video_censor_fps'].setValue(10)
    assert dialog.save_button.isEnabled()
    assert 'video_censor_fps: 15' in (configs_dir / 'test' / 'config.yml').read_text()  # not saved yet

    dialog.tabs.setCurrentIndex(1)  # the Advanced tab shows the same, unsaved settings
    forms = dialog.advanced_scroll.widget().findChildren(OptionForm)
    model = next(f for f in forms if 'labels' in f.widgets)
    model.widgets['labels'].setText('person BODY')    # no ':'
    assert 'Rename labels' in dialog.errors.text() and not dialog.save_button.isEnabled()
    model.widgets['labels'].setText('person: BODY')
    assert dialog.errors.text() == '' and dialog.save_button.isEnabled()

    dialog._save()
    assert 'video_censor_fps: 10' in (configs_dir / 'test' / 'config.yml').read_text()
    pipeline = (configs_dir / 'test' / 'pipeline.yml').read_text()
    assert 'backend: python  # comment' in pipeline and 'labels: {person: BODY}' in pipeline


def test_main_window_offers_the_included_profiles_when_there_are_none(app, configs_dir, monkeypatch):
    from gui import main_window as mw
    from gui.model import profile_settings
    copied = []
    monkeypatch.setattr(profile_settings, 'copy_included_profiles', lambda: copied.append(1) or [])
    window = mw.MainWindow()
    assert window.copy_profiles_button.isVisibleTo(window)
    assert not window.profile_settings_button.isEnabled() and not window.duplicate_button.isEnabled()
    window.copy_profiles_button.click()
    assert copied
    window.close()


def test_main_window_duplicates_the_profile(app, profile, monkeypatch):
    from gui import main_window as mw
    monkeypatch.setattr(mw.QInputDialog, 'getText', staticmethod(lambda *a, **k: ('copy of test', True)))
    window = mw.MainWindow('test')
    assert not window.copy_profiles_button.isVisibleTo(window)
    window.duplicate_button.click()
    assert window.profile_combo.currentText() == 'copy of test'
    assert window.session.profile == 'copy of test'
    window.close()


# ---------------------------------------------------------------- overlay: the censored windows

OVERLAY_STATE = {'event': 'overlay', 'limit': 2, 'auto': False, 'picking': False, 'windows': [
    {'id': 1, 'title': 'clip.mp4', 'program': 'celluloid', 'state': 'censored'},
    {'id': 2, 'title': '', 'program': '', 'state': 'waiting'}]}


def _buttons(widget, text):
    from PySide6.QtWidgets import QPushButton
    return [b for b in widget.findChildren(QPushButton) if b.text() == text and b.isVisibleTo(widget)]


def test_overlay_panel_sends_commands(app):
    from PySide6.QtWidgets import QLabel
    from gui.overlay_panel import OverlayPanel
    sent = []
    panel = OverlayPanel(QLabel('settings'))
    panel.command.connect(sent.append)
    panel.update_state(OVERLAY_STATE)
    assert not panel.auto_switch.isChecked()
    assert 'Untitled window (0x2)' in [label.text() for label in panel.findChildren(QLabel)]
    assert 'covered but not censored' in panel.note.text()

    _buttons(panel, 'Stop')[0].click()
    _buttons(panel, 'Censor')[0].click()
    _buttons(panel, 'Show uncensored')[0].click()
    panel.pick_button.click()
    panel.auto_switch.toggle()
    assert sent == [{'cmd': 'remove', 'window': 1}, {'cmd': 'censor', 'window': 2}, {'cmd': 'remove', 'window': 2},
                    {'cmd': 'pick'}, {'cmd': 'auto', 'on': True}]

    sent.clear()
    panel.update_state({**OVERLAY_STATE, 'auto': True, 'picking': True})  # no command back from a report
    assert sent == [] and panel.auto_switch.isChecked() and not panel.pick_button.isEnabled()


def test_overlay_panel_choose_from_list(app):
    from PySide6.QtWidgets import QLabel
    from gui.overlay_panel import OverlayPanel
    sent = []
    panel = OverlayPanel(QLabel('settings'))
    panel.command.connect(sent.append)
    panel.list_button.click()
    assert sent == [{'cmd': 'list'}]
    dialog = panel._list_dialog
    assert not dialog.ok_button.isEnabled()
    panel.show_open_windows({'event': 'open_windows', 'windows': [
        {'id': 1, 'title': 'clip.mp4', 'program': 'celluloid', 'censored': True},
        {'id': 5, 'title': 'Terminal', 'program': 'xterm', 'censored': False},
        {'id': 6, 'title': 'Mail', 'program': 'evolution', 'censored': False}]})
    assert not dialog.checks[1].isEnabled() and dialog.checks[1].isChecked()  # censored already
    dialog.checks[5].setChecked(True)
    dialog.checks[6].setChecked(True)
    assert dialog.ok_button.text() == 'Censor 2'
    panel.update_state({**OVERLAY_STATE, 'windows': [{'id': 6, 'title': 'Mail', 'state': 'censored'}]})
    assert dialog.chosen() == [5]  # 6 was censored meanwhile
    dialog.accept()
    assert sent[-1] == {'cmd': 'add', 'window': 5}
    wait_until(lambda: panel._list_dialog is None)


def test_main_window_shows_the_panel_while_overlay_runs(app, profile):
    from gui import main_window as mw
    window = mw.MainWindow('test')
    window._select_mode('overlay')
    form = window._forms['overlay']
    window.running_mode = 'overlay'
    window._show_overlay_panel()
    assert window.form_area.widget() is window.overlay_panel
    assert window.mode_title.text() == 'Overlay: censored windows'
    assert form.parent() is not None and window.overlay_panel.isAncestorOf(form)  # folded below the windows
    window._progress_event(OVERLAY_STATE)
    assert window.status.text() == 'Overlay is censoring 1 window.'
    window._mode_finished(0, True)
    assert window.overlay_panel is None
    assert window.mode_title.text() == 'Overlay settings'
    assert window.form_area.widget().isAncestorOf(form)
    window.close()


def test_overlay_panel_shows_why_a_window_was_not_added(app, profile):
    from gui import main_window as mw
    window = mw.MainWindow('test')
    window._select_mode('overlay')
    window.running_mode = 'overlay'
    window._show_overlay_panel()
    panel = window.overlay_panel
    assert panel.message.isHidden()
    window._progress_event({'event': 'overlay_message', 'level': 'warning', 'text': "Not censoring 'Notes': ..."})
    assert not panel.message.isHidden() and panel.message_text.text() == "Not censoring 'Notes': ..."
    window._mode_finished(0, True)
    window.close()


def test_closed_windows_message():
    from gui.main_window import closed_windows_message
    assert closed_windows_message([]) == ''
    assert closed_windows_message([{'id': 1, 'title': 'A'}, {'id': 2, 'title': 'B'}]) == \
        "'A', 'B' were closed before the start, so they are not censored."


def test_overlay_windows_chosen_before_the_start(app, profile, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from gui import main_window as mw
    from gui import overlay_panel
    from gui.model import windows as gw
    open_now = [{'id': 1, 'title': 'clip.mp4', 'program': 'celluloid'},
                {'id': 2, 'title': 'Mail', 'program': 'evolution'}]
    monkeypatch.setattr(gw, 'open_windows', lambda: (list(open_now), ''))

    def choose_first(dialog):
        assert dialog.ok_button.text() == 'Choose' and dialog.ok_button.isEnabled()  # none checked: clears
        dialog.checks[1].setChecked(True)
        return QDialog.Accepted
    monkeypatch.setattr(overlay_panel.OpenWindowsDialog, 'exec', choose_first)

    window = mw.MainWindow('test')
    window._select_mode('overlay')
    window._choose_overlay_windows()
    assert [w['id'] for w in window.overlay_windows] == [1]
    assert window.overlay_windows_label.text() == 'clip.mp4'

    started = []
    monkeypatch.setattr(window.runner, 'start', started.append)
    open_now.pop(0)  # clip.mp4 was closed meanwhile: overlay starts anyway, and says so
    window._start_or_stop()
    assert '--window' not in started[0]
    message = "'clip.mp4' was closed before the start, so it is not censored."
    assert not window.overlay_panel.message.isHidden()
    assert window.overlay_panel.message_text.text() == message
    assert message in window.log_view.toPlainText()
    assert window.overlay_windows == []
    window._mode_finished(0, True)

    window._set_overlay_windows([{'id': 1, 'title': 'clip.mp4', 'program': 'celluloid'}, open_now[0]])
    window._start_or_stop()
    assert started[1][-2:] == ['--window', '2']
    assert window.overlay_panel.message_text.text() == message  # the same message with one of two closed
    window._mode_finished(0, True)
    window.running_mode = None
    window.close()


# ---------------------------------------------------------------- tile backgrounds

def _picture(path, color='#3060c0', size=(400, 200)):
    from PySide6.QtGui import QColor, QImage
    image = QImage(*size, QImage.Format_RGB32)
    image.fill(QColor(color))
    image.save(str(path))
    return path


def test_background_editor(app, tmp_path):
    from PySide6.QtCore import QSize
    from gui.censor_window import FeatureTile
    from gui.model.censor import FeatureSettings
    from gui.tile_background import BackgroundDialog
    tile_size = QSize(200, 72)

    def make_tile():
        tile = FeatureTile('face')
        tile.update_from(FeatureSettings(enabled=True), 'Face')
        return tile
    dialog = BackgroundDialog(make_tile, tile_size, _picture(tmp_path / 'blue.png'), None)
    assert dialog.tile.has_background() and dialog.tile.property('off') is False
    assert (dialog.opacity.value(), dialog.darken.value()) == (65, 50)  # the defaults for a new picture
    dialog.zoom.setValue(200)
    dialog.rotation.setValue(30)
    dialog.opacity.setValue(60)
    dialog.darken.setValue(20)
    dialog.canvas.zoomed.emit(1.1)
    dialog.canvas.moved.emit(20, -5)  # dragged right and up: the picture moves with the mouse
    result = dialog.result_background()
    assert result['file'] == 'blue.png'
    assert result['zoom'] == pytest.approx(2.2) and result['rotation'] == 30
    assert result['opacity'] == pytest.approx(0.6) and result['darken'] == pytest.approx(0.2)
    assert result['focus_x'] != 0 and result['focus_y'] != 0
    dialog._move(5000, 0)  # far out: moved back so the picture still covers the tile
    assert -0.5 < dialog.result_background()['focus_x'] < 0
    dialog._turn(-90)
    assert dialog.rotation.value() == -60
    dialog.off_check.setChecked(True)
    assert dialog.tile.property('off') is True
    dialog._reset()
    assert {k: dialog.result_background()[k] for k in ('focus_x', 'focus_y', 'zoom', 'rotation')} == \
        {'focus_x': 0.0, 'focus_y': 0.0, 'zoom': 1.0, 'rotation': 0.0}
    dialog.close()


def test_feature_tile_background_upload_edit_remove(censor_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from gui import tile_background
    from gui.model import backgrounds, censor
    w = censor_window
    picture = _picture(tmp_path / 'sky.png')
    monkeypatch.setattr(tile_background, 'choose_image', lambda parent, start=None: picture)

    def accept(dialog):
        dialog.darken.setValue(30)
        return QDialog.Accepted
    monkeypatch.setattr(tile_background.BackgroundDialog, 'exec', accept)

    w.feature_tiles['face'].backgroundRequested.emit('edit')
    background = w.config.features['face'].background
    assert background['file'].startswith('face-') and background['darken'] == pytest.approx(0.3)
    assert w.feature_tiles['face'].has_background()
    assert censor.load(w.session.profile).features['face'].background == background  # saved
    stored = backgrounds.image_path(w.session.profile, background)
    assert stored.is_file() and stored.read_bytes() == picture.read_bytes()

    monkeypatch.setattr(tile_background, 'choose_image', lambda parent, start=None: pytest.fail('asked again'))
    w.feature_tiles['face'].backgroundRequested.emit('edit')  # editing keeps the picture
    assert w.config.features['face'].background['file'] == background['file']

    monkeypatch.setattr(tile_background.BackgroundDialog, 'exec', lambda dialog: QDialog.Rejected)
    w.feature_tiles['eyes'].backgroundRequested.emit('edit')  # cancelled: nothing changes
    assert w.config.features['eyes'].background is None

    w.feature_tiles['face'].backgroundRequested.emit('remove')
    assert w.config.features['face'].background is None and not w.feature_tiles['face'].has_background()
    assert not stored.exists()  # no feature uses it any more


def test_tiles_use_more_rows_rather_than_grow_tall(censor_window):
    from gui.censor_window import FEATURE_MAX_TALL, FEATURE_TILE
    w = censor_window
    w.show()
    w.resize(1600, 900)
    _settle()
    w.tile_splitter.setSizes([520, 300])  # 4 features in a wide part with height to spare
    w._tiles_moved()
    _settle()
    tiles = [w.feature_tiles[name] for name in w.feature_tiles if w.feature_tiles[name].isVisible()]
    assert len({tile.y() for tile in tiles}) > 1  # not all on one row
    tile = tiles[0]
    assert tile.width() > FEATURE_TILE.width() * 1.5  # wider
    assert tile.height() / tile.width() <= FEATURE_TILE.height() / FEATURE_TILE.width() * FEATURE_MAX_TALL * 1.05
    # the border, overlay and inverse tiles stay on one row
    assert w.border_tile.y() == w.overlay_tile.y() == w.inverse_tile.y()


def test_general_settings_choose_what_the_tiles_show(censor_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from gui import tile_background
    w = censor_window
    saved = []
    w.save_state = lambda: saved.append(True)
    monkeypatch.setattr(tile_background, 'choose_image', lambda parent, start=None: _picture(tmp_path / 'a.png'))
    monkeypatch.setattr(tile_background.BackgroundDialog, 'exec', lambda dialog: QDialog.Accepted)
    w.feature_tiles['face'].backgroundRequested.emit('edit')
    tile = w.feature_tiles['face']
    assert tile.has_background() and not tile.style_picture.isHidden() and not tile.style_name.isHidden()

    w._open_global_settings()
    dialog = w._global_dialog
    assert [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())] == ['Censoring', 'General', 'Custom styles']
    switches = dialog.display_switches
    switches['show_backgrounds'].toggle()
    assert not tile.has_background() and tile.background_saved  # hidden, not removed
    assert w.config.features['face'].background is not None
    switches['show_style_pictures'].toggle()
    assert tile.style_picture.isHidden() and not tile.style_name.isHidden()
    switches['show_style_names'].toggle()
    assert tile.style_name.isHidden()
    assert (w.state.show_backgrounds, w.state.show_style_pictures, w.state.show_style_names) == (False, False, False)
    assert len(saved) == 3
    switches['show_backgrounds'].toggle()
    assert tile.has_background()
    dialog.close()


def test_general_settings_are_read_from_the_state_file():
    from gui.model.state import GuiState
    state = GuiState.from_dict({'show_backgrounds': False, 'show_style_names': 'no'})
    assert state.show_backgrounds is False and state.show_style_names is True and state.show_style_pictures
    assert GuiState.from_dict(state.to_dict()) == state


def test_style_and_extra_tiles_get_pictures(censor_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog
    from gui import tile_background
    from gui.model import backgrounds, censor
    w = censor_window
    w._feature_clicked('face')
    offered = []

    def accept(dialog):
        offered.append(dialog.off_check.isVisibleTo(dialog))
        return QDialog.Accepted
    monkeypatch.setattr(tile_background, 'choose_image', lambda parent, start=None: _picture(tmp_path / 'a.png'))
    monkeypatch.setattr(tile_background.BackgroundDialog, 'exec', accept)
    w.style_tiles['pixel'].backgroundRequested.emit('edit')
    w.border_tile.backgroundRequested.emit('edit')
    assert offered == [False, True]  # a style tile has no switch to preview switched off
    assert w.style_tiles['pixel'].has_background() and w.border_tile.has_background()
    assert not w.style_tiles['blur'].has_background()
    saved = censor.load(w.session.profile)
    assert saved.style_backgrounds['pixel']['file'].startswith('style-pixel-')
    assert saved.extra_backgrounds['border']['file'].startswith('border-')

    w._rebuild_style_tiles()  # e.g. another feature selected: the pictures stay
    assert w.style_tiles['pixel'].has_background()

    w.feature_tiles['face'].backgroundRequested.emit('edit')
    w._open_global_settings()
    switches = w._global_dialog.display_switches
    switches['show_backgrounds'].toggle()  # the feature tiles' pictures only
    assert not w.feature_tiles['face'].has_background()
    assert w.style_tiles['pixel'].has_background() and w.border_tile.has_background()
    switches['show_backgrounds'].toggle()
    switches['show_style_backgrounds'].toggle()  # the style, border, overlay and inverse tiles' pictures
    assert not w.style_tiles['pixel'].has_background() and not w.border_tile.has_background()
    assert w.style_tiles['pixel'].background_saved and w.feature_tiles['face'].has_background()
    assert not w.state.show_style_backgrounds and w.state.show_backgrounds
    switches['show_style_backgrounds'].toggle()
    w._global_dialog.close()

    pixel_file = backgrounds.image_path(w.session.profile, w.config.style_backgrounds['pixel'])
    w.style_tiles['pixel'].backgroundRequested.emit('remove')
    assert 'pixel' not in w.config.style_backgrounds and not pixel_file.exists()
    assert backgrounds.image_path(w.session.profile, w.config.extra_backgrounds['border']).is_file()  # still used



def test_the_handles_are_remembered(censor_window):
    w = censor_window
    saved = []
    w.save_state = lambda: saved.append(True)
    w.show()
    w.resize(1200, 800)
    _settle()
    assert w.splitter.sizes()[1] == w.state.sidebar_width == 340
    w.splitter.setSizes([700, 480])
    w._main_splitter_moved()
    w.resize(1600, 900)  # a larger window: only the tiles grow
    _settle()
    assert w.splitter.sizes()[1] == w.state.sidebar_width == 480
    w.tile_splitter.setSizes([200, 400])
    w._tiles_moved()
    share = w.state.tile_split
    assert share == pytest.approx(1 / 3, abs=0.01)
    w.resize(1600, 1200)
    _settle()
    sizes = w.tile_splitter.sizes()
    assert sizes[0] / sum(sizes) == pytest.approx(share, abs=0.01)  # the same share of a taller window
    assert len(saved) == 2


def test_handle_state_is_read_safely():
    from gui.model.state import GuiState
    assert GuiState.from_dict({'sidebar_width': 5000, 'tile_split': 2}).sidebar_width == 700
    assert GuiState.from_dict({'tile_split': 2}).tile_split == 0.85
    assert GuiState.from_dict({'tile_split': 'half', 'sidebar_width': True}) == GuiState()



def test_line_handles_are_thin_until_hovered(app):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel
    from gui.widgets import LineSplitter
    for orientation in (Qt.Vertical, Qt.Horizontal):
        splitter = LineSplitter(orientation)
        for text in 'ab':
            splitter.addWidget(QLabel(text))
        splitter.resize(300, 200)
        splitter.show()
        _settle()
        handle = splitter.handle(1)
        long_side = max(handle.geometry().width(), handle.geometry().height())
        assert min(handle.geometry().width(), handle.geometry().height()) >= 5  # grabbed over a few pixels
        assert handle.testAttribute(Qt.WA_MouseNoMask)
        assert sorted(handle.mask().boundingRect().size().toTuple()) == [1, long_side]  # a line
        handle._set_active(True)
        assert sorted(handle.mask().boundingRect().size().toTuple())[0] >= 5  # a wider bar
        handle._set_active(False)
        assert sorted(handle.mask().boundingRect().size().toTuple())[0] == 1
        splitter.close()


def test_tiles_fill_their_part(censor_window):
    w = censor_window
    w.show()
    w.resize(900, 900)  # two rows in each part: filling stays within FILL_MAX_TALL
    _settle()
    w.tile_splitter.setSizes([360, 470])
    w._tiles_moved()
    _settle()
    for scroll in (w.feature_scroll, w.style_scroll):
        needed = scroll.widget().layout().heightForWidth(scroll.viewport().width())
        assert scroll.viewport().height() - 12 <= needed <= scroll.viewport().height()  # full, no scrolling
    from gui.censor_window import EXTRA_MAX_HEIGHT
    style = next(iter(w.style_tiles.values()))
    assert w.border_tile.height() <= min(EXTRA_MAX_HEIGHT, style.height())  # never taller than the styles
    w.resize(1400, 1000)
    _settle()
    w.tile_splitter.setSizes([300, 600])
    w._tiles_moved()
    _settle()
    assert w.border_tile.height() == EXTRA_MAX_HEIGHT < style.height()  # the style tiles get the rest


def test_the_split_is_right_when_the_window_opens(censor_window):
    w = censor_window
    w.save_state = lambda: None

    def share() -> float:
        top, bottom = w.tile_splitter.sizes()
        return top / (top + bottom)

    w.resize(1200, 800)
    w.show()  # the first sizes: the split is set from the new height, not the old one
    _settle()
    automatic = share()
    style = w.style_scroll
    assert style.widget().layout().heightForWidth(style.viewport().width()) <= style.viewport().height()
    w.resize(1200, 801)  # the automatic split does not move on a resize
    _settle()
    assert abs(share() - automatic) < 0.01

    w.state.tile_split = 0.65
    w.resize(1300, 900)
    _settle()
    assert abs(share() - 0.65) < 0.01


def test_auto_options_in_a_form(app):
    from gui.widgets import AutoSpinBox, OptionForm
    specs = [OptionSpec('strength', 'choice', 'low', choices=('low', 'high')),
             OptionSpec('blocks', 'int', 14, minimum=1, auto='from strength'),
             OptionSpec('shift', 'float', 0.12, minimum=0, maximum=1, auto='from strength'),
             OptionSpec('base', 'choice', 'pixel', choices=('pixel', 'blur'), auto='from strength')]
    form = OptionForm(specs, {'strength': 'high'})
    assert form.values() == {'strength': 'high'}  # the auto ones are left out
    blocks = form.widgets['blocks'].findChild(AutoSpinBox)
    assert blocks.text() == 'auto (from strength)'
    blocks.stepBy(1)  # out of auto: starts at the default, not at the minimum
    assert form.values()['blocks'] == 14
    form.widgets['base'].setCurrentIndex(2)
    assert form.values() == {'strength': 'high', 'blocks': 14, 'base': 'blur'}
    form.set_values({'shift': 0.3})
    assert form.values() == {'strength': 'low', 'shift': 0.3}  # set_values: missing auto keys are auto


def test_an_auto_option_set_back_to_auto_leaves_the_settings(app, tmp_path):
    from PySide6.QtWidgets import QToolButton
    from gui.styles import StyleCatalog
    (tmp_path / 'glitch').mkdir()
    (tmp_path / 'glitch' / 'options.yml').write_text(
        "strength: {type: choice, choices: [low, high]}\nblocks: {type: int, min: 1, default: 14, auto: yes}\n")
    catalog = StyleCatalog(['custom, glitch'], tmp_path)
    seen = []
    editor = catalog.settings_editor('custom, glitch', {'strength': 'high', 'blocks': 20}, seen.append)
    reset = editor.widgets['blocks'].findChild(QToolButton)
    assert reset.isVisibleTo(editor)
    reset.click()
    assert seen[-1] == {'strength': 'high'}


def test_custom_style_settings_tab_saves_settings_yml(app, tmp_path):
    pytest.importorskip('ruamel.yaml')
    from gui.global_settings import GlobalSettingsDialog
    from gui.model.censor import GuiCensorConfig
    from gui.styles import StyleCatalog
    folder = tmp_path / 'styles' / 'remote'
    folder.mkdir(parents=True)
    (folder / 'style.py').write_text('')
    (folder / 'settings.yml').write_text('# Remote settings.\nport: 8188  # the port\n')
    config = GuiCensorConfig()
    config.globals.custom_styles_dir = str(tmp_path / 'styles')
    dialog = GlobalSettingsDialog(config, StyleCatalog([], tmp_path / 'styles'))
    assert dialog.tabs.tabText(dialog.tabs.count() - 1) == 'Custom styles'
    _settings, form, _error = dialog._style_settings['remote']
    form.widgets['port'].setValue(9000)
    assert 'port: 8188' in (folder / 'settings.yml').read_text()  # written after a pause, or on close
    dialog.accept()
    assert (folder / 'settings.yml').read_text() == '# Remote settings.\nport: 9000  # the port\n'
