import yaml

from core.censor_config import CsBlur, CsPixel, censor_config_from_dict
from gui.model import censor, paths
from gui.model.censor import COPY_PARTS, GuiCensorConfig, custom_style_key, new_config

LABELS = ['face', 'nipple_exposed', 'buttocks_exposed', 'BODY']


def test_new_config_enables_the_profile_features_with_blur_31():
    config = new_config(LABELS, enabled=['face', 'not_a_label'])
    assert set(config.features) == set(LABELS)
    face = config.features['face']
    assert face.enabled and face.style == 'blur' and face.current_style_settings() == {'strength': 31}
    assert not face.border_enabled and not face.overlay_enabled and not face.inverse
    assert not config.features['BODY'].enabled


def test_generated_config_is_valid_for_the_backend():
    config = new_config(LABELS, enabled=['face', 'nipple_exposed'])
    config.select_style('face', 'pixel')
    config.features['face'].border_enabled = True
    config.features['nipple_exposed'].overlay_enabled = True

    parsed = censor_config_from_dict(config.to_censor_config(LABELS))
    assert set(parsed.features_to_censor) == {'face', 'nipple_exposed'}
    assert parsed.features_to_censor['face'].style == CsPixel(20)
    assert parsed.features_to_censor['face'].border is not None
    assert parsed.features_to_censor['nipple_exposed'].style == CsBlur(31)
    assert parsed.features_to_censor['nipple_exposed'].overlay is not None
    assert parsed.features_to_censor['face'].min_probability == 0.25


def test_enabled_features_the_models_do_not_have_are_left_out():
    config = new_config(LABELS + ['old_label'], enabled=['face', 'old_label'])
    assert config.to_censor_config(LABELS)['features_to_censor'] == ['face']
    assert config.to_censor_config()['features_to_censor'] == ['face', 'old_label']


def test_style_settings_are_remembered_per_style():
    config = new_config(LABELS)
    config.features['face'].current_style_settings()['strength'] = 77
    config.select_style('face', 'bar')
    config.features['face'].current_style_settings()['color'] = [255, 0, 0]
    config.select_style('face', 'blur')
    assert config.features['face'].current_style_settings() == {'strength': 77}
    config.select_style('face', 'bar')
    assert config.features['face'].current_style_settings() == {'color': [255, 0, 0]}


def test_custom_styles_get_the_given_defaults_and_are_written_with_their_name():
    config = new_config(LABELS, enabled=['face'])
    config.select_style('face', custom_style_key('frosted_glass'), lambda style: {'radius': 12})
    box = config.to_censor_config()['feature_overrides']['face']
    assert box['censor_style'] == {'type': 'custom', 'name': 'frosted_glass', 'radius': 12}


def test_disabled_border_and_overlay_keep_their_settings_but_are_not_written():
    config = new_config(LABELS, enabled=['face'])
    face = config.features['face']
    face.border['color'] = [0, 255, 0]
    face.current_overlay_settings()['probability'] = 0.5
    box = config.to_censor_config()['feature_overrides']['face']
    assert box['border'] is None and box['overlay'] is None
    face.border_enabled = face.overlay_enabled = True
    box = config.to_censor_config()['feature_overrides']['face']
    assert box['border']['color'] == [0, 255, 0]
    assert box['overlay'] == {'type': 'sticker', 'probability': 0.5, 'stickers': []}


def test_copy_all_parts_but_not_enabled_or_name():
    config = new_config(LABELS, enabled=['face'])
    face = config.features['face']
    config.select_style('face', 'bar')
    face.border_enabled = True
    face.inverse = True
    face.advanced['min_probability'] = 0.6
    config.set_display_name('face', 'Face')

    config.copy_settings('face', 'BODY')
    body = config.features['BODY']
    assert body.style == 'bar' and body.border_enabled and body.inverse
    assert body.advanced['min_probability'] == 0.6
    assert not body.enabled and body.display_name is None
    body.style_settings['bar']['color'] = [1, 2, 3]  # a copy, not shared
    assert face.style_settings['bar']['color'] == [0, 0, 0]


def test_copy_only_selected_parts():
    config = new_config(LABELS)
    config.select_style('face', 'pixel')
    config.features['face'].border_enabled = True
    config.copy_settings('face', 'BODY', parts=['border'])
    assert config.features['BODY'].style == 'blur'
    assert config.features['BODY'].border_enabled


def test_sorting_is_enabled_first_then_by_shown_name():
    config = new_config(['b', 'a', 'D', 'c'], enabled=['c', 'b'])
    config.set_display_name('a', 'zzz')
    assert config.sorted_labels() == ['b', 'c', 'D', 'a']
    assert config.sorted_labels(hide_disabled=True) == ['b', 'c']


def test_the_users_order():
    config = new_config(['b', 'a', 'D', 'c'], enabled=['c', 'b'])
    config.fix_order()
    config.features['a'].enabled = True
    assert config.sorted_labels() == ['b', 'c', 'a', 'D']  # switching on does not move it
    config.move_label('a', before='b')
    assert config.sorted_labels() == ['a', 'b', 'c', 'D']
    config.move_label('b')
    assert config.sorted_labels() == ['a', 'c', 'D', 'b']
    assert config.sorted_labels(hide_disabled=True) == ['a', 'c', 'b']
    config.sync_labels(['e', 'f'])
    config.features['f'].enabled = True
    assert config.sorted_labels()[-2:] == ['f', 'e']  # new ones at the end, sorted
    config.sort_order('name')
    assert config.sorted_labels() == ['a', 'b', 'c', 'D', 'e', 'f']


def test_the_order_is_saved():
    from gui.model.censor import GuiCensorConfig
    config = new_config(['a', 'b'])
    assert 'order' not in config.to_dict()
    config.move_label('b', before='a')
    data = config.to_dict()
    assert data['order'] == ['b', 'a']
    data['order'] += ['gone', 'b']
    assert GuiCensorConfig.from_dict(data).order == ['b', 'a']  # unknown labels and repeats dropped
    assert GuiCensorConfig.from_dict({**data, 'order': 'b'}).order == []


def test_display_name_reset():
    config = new_config(['face'])
    config.set_display_name('face', '  Face  ')
    assert config.display_name('face') == 'Face'
    config.set_display_name('face', '')
    assert config.display_name('face') == 'face'
    config.set_display_name('face', 'face')
    assert config.features['face'].display_name is None


def test_save_and_load_round_trip(configs_dir):
    config = new_config(LABELS, enabled=['face'])
    config.select_style('face', 'pixel')
    config.select_style('face', 'blur')  # pixel's settings are remembered
    config.set_display_name('BODY', 'Body')
    config.globals.merge_overlapping_areas = {'blur': False}

    path = censor.save('nudity', config, LABELS)
    assert path == configs_dir / '_gui' / 'nudity' / 'censor_config.yml'
    assert path.read_text().startswith('# Generated by the CensorTool GUI')
    assert yaml.safe_load(path.read_text())['merge_overlapping_areas'] == {'blur': False}

    loaded = censor.load('nudity')
    assert loaded.to_dict() == config.to_dict()


def test_load_without_a_saved_config():
    assert censor.load('nudity') is None


def test_invalid_values_fall_back_to_defaults(configs_dir):
    path = paths.gui_censor_file('nudity')
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({'features': {
        'face': {'enabled': 'yes', 'style': 'nonsense', 'border': {'thickness': 5}, 'overlay_type': 'bubble'},
        'BODY': 'oops'}, 'globals': {'merge_overlapping_borders': 3}}))
    config = censor.load('nudity')
    face = config.features['face']
    assert face.enabled is False and face.style == 'blur' and face.overlay_type == 'sticker'
    assert face.border == {'color': [0, 0, 0], 'thickness': 5}
    assert config.features['BODY'].style == 'blur'
    assert config.globals.merge_overlapping_borders is True
    censor_config_from_dict(config.to_censor_config())  # still valid


def test_sync_labels_keeps_unknown_features():
    config = new_config(['face'], enabled=['face'])
    assert config.sync_labels(['face', 'eyes']) == ['eyes']
    assert set(config.features) == {'face', 'eyes'}


def test_profile_enabled_features(tmp_path):
    path = tmp_path / 'censor_config.yml'
    path.write_text('features_to_censor: [face, "nipple_exposed"]\n')
    assert censor.profile_enabled_features(path) == ['face', 'nipple_exposed']
    assert censor.profile_enabled_features(tmp_path / 'missing.yml') == []


def test_copy_parts_are_complete():
    assert COPY_PARTS == ('style', 'border', 'overlay', 'inverse', 'advanced')


def test_inverse_style_is_written_and_remembered():
    config = GuiCensorConfig()
    assert config.to_censor_config()['inverse_censor_style'] == {'type': 'blur', 'strength': 51}
    config.select_inverse_style('pixel')
    assert config.to_censor_config()['inverse_censor_style'] == {'type': 'pixel', 'factor': 20}
    config.select_inverse_style('blur')
    assert config.globals.inverse_style_settings['blur'] == {'strength': 51}


def test_clip_to_and_mask_that_cannot_work_are_left_out():
    config = new_config(['face', 'BODY'], enabled=['face', 'BODY'])
    config.features['face'].advanced.update(clip_to=['BODY', 'typo', 'face'], shape='mask')
    config.features['BODY'].advanced.update(shape='mask')
    overrides = config.to_censor_config(['face', 'BODY'], segmentation=['BODY'])['feature_overrides']
    assert overrides['face']['clip_to'] == ['BODY']
    assert overrides['face']['shape'] == 'default'
    assert overrides['BODY']['shape'] == 'mask'
    # without knowing the segmentation labels, nothing is changed
    assert config.to_censor_config()['feature_overrides']['face']['clip_to'] == ['BODY', 'typo', 'face']


def test_the_old_builtin_ai_remove_becomes_the_custom_style():
    key = custom_style_key('ai_remove')
    config = GuiCensorConfig.from_dict({
        'features': {'face': {'enabled': True, 'style': 'ai_remove', 'style_settings': {'ai_remove': {}}}},
        'globals': {'inverse_style': 'ai_remove'},
        'style_backgrounds': {'ai_remove': {'file': 'x.png'}},
    })
    assert config.features['face'].style == key and key in config.features['face'].style_settings
    assert 'ai_remove' not in config.features['face'].style_settings
    assert config.globals.inverse_style == key
