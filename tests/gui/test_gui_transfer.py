"""Copying censor settings from another profile (gui/model/transfer.py) and its dialog."""
import os

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from gui.model import backgrounds, cache, censor, transfer  # noqa: E402
from gui.model.censor import new_config  # noqa: E402
from gui.model.state import GuiState  # noqa: E402

STYLES = ['blur', 'pixel', 'bar']


@pytest.fixture
def profiles(configs_dir, tmp_path):
    """'a' (face, breast, eyes) and 'b' (face, breast, nipple), with pictures."""
    for name in ('a', 'b', 'never opened'):
        (configs_dir / name).mkdir()
        (configs_dir / name / 'pipeline.yml').write_text('backend: python\nmodels: []\n')
        (configs_dir / name / 'config.yml').write_text('{}\n')
        (configs_dir / name / 'censor_config.yml').write_text('features_to_censor: []\n')

    def picture(profile, label, content):
        file = tmp_path / 'picture.png'
        file.write_bytes(content)
        return {**backgrounds.new(backgrounds.store(profile, label, file)), 'zoom': 2.0}

    a = new_config(['face', 'breast', 'eyes'], ['face', 'eyes'])
    a.select_style('face', 'pixel')
    a.features['face'].background = picture('a', 'face', b'a face')
    a.features['eyes'].background = picture('a', 'eyes', b'a eyes')
    a.style_backgrounds['blur'] = picture('a', 'style-blur', b'a blur')
    a.extra_backgrounds['border'] = picture('a', 'border', b'a border')
    b = new_config(['face', 'breast', 'nipple'], ['breast', 'nipple'])
    b.features['face'].background = picture('b', 'face', b'b face')
    b.features['breast'].background = picture('b', 'breast', b'b breast')
    censor.save('a', a)
    censor.save('b', b)
    cache.store_labels('b', configs_dir / 'b' / 'pipeline.yml', cache.LabelInfo(['breast', 'face', 'nipple'], []))
    return a, b


def plan_for(b, parts=transfer.TRANSFER_PARTS, styles=STYLES):
    source = transfer.load_source('a')
    return source, transfer.make_plan(source, 'b', b, ['face', 'breast', 'nipple'], parts, styles)


def test_only_profiles_with_gui_settings_are_offered(profiles):
    assert transfer.source_profiles('b') == ['a']


def test_only_shared_labels_change(profiles):
    a, b = profiles
    nipple = b.to_dict()['features']['nipple']
    source, plan = plan_for(b)
    assert (plan.shared, plan.skipped) == (['breast', 'face'], ['eyes'])
    assert (plan.switch_on, plan.switch_off, plan.how) == (['face'], ['breast'], ['face'])
    transfer.apply_plan(plan, source, 'b', b)
    assert b.features['face'].enabled and not b.features['breast'].enabled
    assert b.features['face'].style == 'pixel'
    assert b.to_dict()['features']['nipple'] == nipple and 'eyes' not in b.features
    # the picture is a copy in this profile, placed the same way; without one in the source, the own one stays
    assert backgrounds.image_path('b', b.features['face'].background).read_bytes() == b'a face'
    assert b.features['face'].background['zoom'] == 2.0
    assert backgrounds.image_path('b', b.features['breast'].background).read_bytes() == b'b breast'
    assert set(b.style_backgrounds) == {'blur'} and set(b.extra_backgrounds) == {'border'}
    assert not plan_for(b)[1].changes()  # copying again changes nothing
    b.features['face'].style_settings['pixel']['factor'] = 99  # independent of the source
    assert source.config.features['face'].style_settings['pixel']['factor'] != 99


def test_only_the_chosen_parts_are_copied(profiles):
    b = profiles[1]
    source, plan = plan_for(b, ['enabled'])
    transfer.apply_plan(plan, source, 'b', b)
    assert b.features['face'].enabled and b.features['face'].style == 'blur'
    assert backgrounds.image_path('b', b.features['face'].background).read_bytes() == b'b face'
    assert not b.style_backgrounds and not b.extra_backgrounds


def test_a_style_the_profile_cannot_use_is_not_copied(profiles):
    b = profiles[1]
    source = transfer.load_source('a')
    source.config.features['face'].inverse = True
    plan = transfer.make_plan(source, 'b', b, ['face'], ['how'], ['blur'])
    assert plan.missing_styles == {'face': 'pixel'}
    transfer.apply_plan(plan, source, 'b', b)
    assert b.features['face'].style == 'blur' and b.features['face'].inverse


def test_names_are_copied_by_label(profiles):
    a, b = profiles
    a.set_display_name('face', 'Gezicht')
    a.set_display_name('eyes', 'nipple')  # the name of another label here: not a match
    b.set_display_name('breast', 'Own name')
    censor.save('a', a)
    assert plan_for(b, ['enabled'])[1].names == {}
    source, plan = plan_for(b, ['names'])
    assert plan.names == {'face': 'Gezicht'} and plan.changes()
    transfer.apply_plan(plan, source, 'b', b)
    assert [b.display_name(label) for label in ('face', 'breast', 'nipple')] == ['Gezicht', 'Own name', 'nipple']
    assert not plan_for(b, ['names'])[1].changes()


def test_labels_of_earlier_models_are_not_copied(profiles, configs_dir):
    cache.store_labels('a', configs_dir / 'a' / 'pipeline.yml', cache.LabelInfo(['face'], []))
    assert transfer.load_source('a').labels == ['face']


def test_a_picture_that_cannot_be_copied_changes_nothing(profiles, monkeypatch):
    b = profiles[1]
    before = b.to_dict()
    source, plan = plan_for(b)

    def fail(*_args):
        raise OSError('disk full')
    monkeypatch.setattr(backgrounds, 'store', fail)
    with pytest.raises(OSError):
        transfer.apply_plan(plan, source, 'b', b)
    assert b.to_dict() == before


def test_the_choice_is_remembered():
    assert 'how' not in GuiState().transfer_parts
    state = GuiState(transfer_parts=['how'])
    assert GuiState.from_dict(state.to_dict()).transfer_parts == ['how']
    assert GuiState.from_dict({'transfer_parts': ['nonsense', 'enabled']}).transfer_parts == ['enabled']


def test_dialog_applies_and_undoes(profiles, monkeypatch):
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication, QMessageBox
    from gui.censor_window import CensorConfigWindow
    from gui.session import ProfileSession
    from gui.transfer_dialog import TransferDialog
    app = QApplication.instance() or QApplication([])  # noqa: F841
    session = ProfileSession('b')
    window = CensorConfigWindow(session, GuiState(), lambda: None)
    before = session.config.to_dict()

    def run(button):
        def fake_exec(dialog):
            assert dialog.undo_button.isHidden() == (button == 'apply_button')
            getattr(dialog, button).click()
            return dialog.result()
        monkeypatch.setattr(TransferDialog, 'exec', fake_exec)
        window.transfer_button.click()

    run('apply_button')
    assert window.feature_tiles['face'].switch.isChecked()
    saved = censor.load('b')
    assert saved.features['face'].enabled and not saved.features['breast'].enabled
    assert saved.features['face'].style == 'blur'  # 'how' is off by default
    names = {p.name for p in backgrounds.folder('b').iterdir()}
    assert names == {p['file'] for p in saved.all_backgrounds()}  # the replaced picture is gone

    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: QMessageBox.Yes)
    run('undo_button')
    assert session.config.to_dict() == before == censor.load('b').to_dict()
    assert not window.feature_tiles['face'].switch.isChecked()
    assert backgrounds.image_path('b', session.config.features['face'].background).read_bytes() == b'b face'
    assert not transfer.can_undo('b')
    window.close()


def test_the_button_shrinks_to_a_symbol():
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication
    from gui.censor_window import ShrinkingButton
    app = QApplication.instance() or QApplication([])
    button = ShrinkingButton('Copy from profile…', '⇊')
    button.show()
    full = button.sizeHint().width()
    for width, text in ((full, 'Copy from profile…'), (50, '⇊'), (full, 'Copy from profile…')):
        button.resize(width, 30)
        app.processEvents()
        assert button.text() == text and button.sizeHint().width() == full
