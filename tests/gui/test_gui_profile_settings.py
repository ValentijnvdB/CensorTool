"""The profile settings: editing config.yml / pipeline.yml with their comments, presets, duplicating profiles."""
import shutil
from pathlib import Path

import pytest
import yaml

pytest.importorskip('ruamel.yaml')

import constants  # noqa: E402
from gui.model import paths, profile_settings as ps  # noqa: E402
from gui.model.profile_settings import (CONFIG_SETTINGS, MODEL_SETTINGS, PIPELINE_SETTINGS,  # noqa: E402
                                        ProfileSettings)

REPO_CONFIGS = Path(constants.install_dir) / 'configs'


def setting(items, key):
    return next(s for s in items if s.key == key)


@pytest.fixture
def instance(tmp_path, configs_dir, monkeypatch):
    """An instance with a copy of the included nudity profile, and an empty model file for it."""
    monkeypatch.setattr(constants, 'instance_dir', tmp_path)
    shutil.copytree(REPO_CONFIGS / 'nudity', configs_dir / 'nudity')
    model = tmp_path / 'models/nevermore/det_v11_big/det_v11_big_640.onnx'
    model.parent.mkdir(parents=True)
    model.write_bytes(b'')
    return tmp_path


def pipeline_file(instance) -> Path:
    return instance / 'configs/nudity/pipeline.yml'


def test_nothing_changes_when_nothing_is_edited(instance):
    settings = ProfileSettings('nudity')
    assert not settings.changed()
    assert settings.problems() == ([], [])
    assert settings.save() == []


def test_an_edit_keeps_the_comments_and_the_other_settings(instance):
    before = pipeline_file(instance).read_text()
    settings = ProfileSettings('nudity')
    settings.set_value(settings.models[0], setting(MODEL_SETTINGS, 'min_confidence'), 0.2)
    settings.set_value(settings.pipeline, setting(PIPELINE_SETTINGS, 'device'), 'cuda')
    assert settings.save() == [pipeline_file(instance)]
    after = pipeline_file(instance).read_text()
    assert after.replace('min_confidence: 0.2\n', 'min_confidence: 0.15\n').replace(
        'device: cuda\n', 'device: cpu\n') == before
    # the previous version is kept
    assert (paths.profile_dir('nudity') / 'backup' / 'pipeline.yml').read_text() == before


def test_a_new_key_goes_above_the_next_models_comments(instance):
    settings = ProfileSettings('nudity')
    settings.set_value(settings.models[0], setting(MODEL_SETTINGS, 'imgsz'), 1280)
    text = settings.pipeline_text()
    assert text.index('imgsz: 1280') < text.index('#### Body segmentation')
    assert yaml.safe_load(text)['models'][0]['imgsz'] == 1280


def test_the_unset_value_removes_the_key(instance):
    settings = ProfileSettings('nudity')
    imgsz = setting(MODEL_SETTINGS, 'imgsz')
    settings.set_value(settings.models[0], imgsz, 1280)
    settings.set_value(settings.models[0], imgsz, 0)  # 0 = the model's own size
    assert not settings.changed()


def test_switching_a_model_off_keeps_it_in_the_file(instance):
    settings = ProfileSettings('nudity')
    settings.set_enabled(settings.models[0], False)
    data = yaml.safe_load(settings.pipeline_text())
    assert data['models'][0]['enabled'] is False
    errors, _ = settings.problems()
    assert errors == ['Switch on at least one model.']
    settings.set_enabled(settings.models[0], True)
    assert not settings.changed()


def test_a_new_model_gets_its_preset(instance):
    settings = ProfileSettings('nudity')
    index = settings.add_model(str(instance / 'models/yolo/yolo26n-seg.onnx'))
    data = yaml.safe_load(settings.pipeline_text())
    model = data['models'][index]
    assert model == {'name': 'yolo26n_seg', 'path': 'models/yolo/yolo26n-seg.onnx', 'resize': 'stretch',
                     'classes': ['person'], 'labels': {'person': 'BODY'}, 'min_confidence': 0.25}
    text = settings.pipeline_text()
    # added below the first model, above the commented-out examples at the end
    assert text.index('name: yolo26n_seg') < text.index('#### Body segmentation')
    _errors, warnings = settings.problems()
    assert any('does not exist' in w for w in warnings)


def test_another_model_file_keeps_the_models_own_settings(instance):
    settings = ProfileSettings('nudity')
    settings.set_model_path(0, 'models/nudenet/640m.onnx')
    model = yaml.safe_load(settings.pipeline_text())['models'][0]
    assert model['min_confidence'] == 0.15  # already set: kept
    assert model['imgsz'] == 640            # from the NudeNet preset


def test_removing_the_first_model_removes_its_comments(instance):
    settings = ProfileSettings('nudity')
    settings.add_model('models/faces/yolov11n-face.onnx')
    settings.remove_model(0)
    text = settings.pipeline_text()
    assert 'Main nudity detection model' not in text
    assert '#### Body segmentation' in text
    assert [m['name'] for m in yaml.safe_load(text)['models']] == ['yolov11n_face']


def test_eye_bars_for_the_face_labels(instance):
    settings = ProfileSettings('nudity')
    settings.add_landmarks('models/eye_detection/pfld.onnx', ['FACE_FEMALE', 'FACE_MALE'])
    landmarks = yaml.safe_load(settings.pipeline_text())['landmarks']
    assert landmarks['run_on'] == {'FACE_FEMALE': 'EYES_FEMALE', 'FACE_MALE': 'EYES_MALE'}
    assert landmarks['min_face_score'] == 0.15
    settings.remove_landmarks()
    assert 'landmarks' not in yaml.safe_load(settings.pipeline_text())


def test_invalid_values_are_errors(instance):
    settings = ProfileSettings('nudity')
    settings.set_value(settings.config, setting(CONFIG_SETTINGS, 'live_input_size'), 100)
    settings.set_value(settings.models[0], setting(MODEL_SETTINGS, 'name'), 'landmarks')
    errors, _ = settings.problems()
    assert any('live_input_size' in e for e in errors)
    assert any('reserved' in e for e in errors)


def test_paths_inside_the_instance_are_written_relative(instance):
    settings = ProfileSettings('nudity')
    settings.set_value(settings.models[0], setting(MODEL_SETTINGS, 'path'),
                       str(instance / 'models/nevermore/det_v11_big/det_v11_big_640.onnx'))
    assert not settings.changed()


def test_presets():
    presets = ps.load_presets()
    assert presets.find('models/nevermore/det_v11_huge/det_v11_huge_1024_fp16.onnx')[0] == 'Nevermore'
    assert presets.find('/abs/models/nudenet/640m.onnx')[1]['resize'] == 'rect'
    assert presets.find('C:\\models\\yolo\\YOLO26X-SEG.onnx')[0].startswith('YOLO segmentation')
    assert presets.find('something.onnx') == ('', {'resize': 'letterbox', 'min_confidence': 0.25})


def test_duplicate_profile(instance):
    paths.gui_censor_file('nudity').parent.mkdir(parents=True)
    paths.gui_censor_file('nudity').write_text('features: {}\n')
    (paths.profile_dir('nudity') / 'backgrounds').mkdir()
    (paths.profile_dir('nudity') / 'backgrounds' / 'face-1.png').write_bytes(b'png')
    assert ps.check_new_profile_name('Nudity')  # exists (case-insensitive)
    assert ps.check_new_profile_name('_x') and ps.check_new_profile_name('a/b') and ps.check_new_profile_name(' ')
    assert ps.duplicate_profile('nudity', ' mine ') == 'mine'
    assert (constants.profiles_path / 'mine' / 'pipeline.yml').is_file()
    assert paths.gui_censor_file('mine').read_text() == 'features: {}\n'
    assert (paths.profile_dir('mine') / 'backgrounds' / 'face-1.png').read_bytes() == b'png'  # tile pictures
    with pytest.raises(ValueError):
        ps.duplicate_profile('nudity', 'mine')


def test_copy_included_profiles(tmp_path, configs_dir, monkeypatch):
    shutil.rmtree(configs_dir)
    assert ps.can_copy_included_profiles()
    assert ps.copy_included_profiles() == ['nudity', 'privacy']
    assert (configs_dir / 'privacy' / 'pipeline.yml').is_file()
    assert not ps.can_copy_included_profiles()
    assert ps.copy_included_profiles() == []
