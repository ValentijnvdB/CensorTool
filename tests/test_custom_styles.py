"""Custom censor styles: <custom_styles_dir>/<name>/style.py (python backend)."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import app.config
from app.config import CensorConfigError, check_client_censor_config, read_censor_config_from_file
from core import custom_styles
from core.boxes import create_box
from core.censor_config import CsCustom, Shape, censor_config_from_dict, censor_style_priority
from core.draw import apply_censor_boxes
from core.geometry import as_polygon

EXAMPLES = Path(__file__).resolve().parents[1] / 'docs' / 'examples' / 'custom_censor_style'

INVERT = '''
PRIORITY = 3

def validate(options):
    if options.get('bad'):
        raise ValueError('bad is not allowed')

def censor(region, mask, options, context):
    region[:] = 255 - region
    seen.append((dict(options), context.label, context.rect, context.image.flags.writeable))

def inverse(image, options):
    return np.full_like(image, options.get('value', 7))

import numpy as np
seen = []
'''


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(custom_styles, '_RECHECK_SECONDS', 0.0)
    custom_styles.clear_cache()
    yield
    custom_styles.clear_cache()


@pytest.fixture
def styles_dir(tmp_path):
    root = tmp_path / 'custom_censor_style'
    write_style(root, 'invert', INVERT)
    return root


def write_style(root: Path, name: str, source: str) -> Path:
    path = root / name / 'style.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return path


def config(styles_dir, style=None, inverse=None):
    c = {'features_to_censor': ['face'],
         'default_censor_config': {'censor_style': style or {'type': 'custom', 'name': 'invert'}},
         'custom_styles_dir': str(styles_dir)}
    if inverse is not None:
        c['inverse_censor_style'] = inverse
    return c


def square_box(style, label='face', inverse=False):
    points = as_polygon([[2, 2], [6, 2], [6, 6], [2, 6]])
    return create_box(0.0, 1.0, style, label, '', None, None, inverse, points, Shape.DEFAULT, 0.9)


# -------------------------------- parsing --------------------------------
def test_parses_name_options_and_priority(styles_dir):
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'invert', 'strength': 3}))
    style = parsed.features_to_censor['face'].style
    assert style == CsCustom('invert', styles_dir, {'strength': 3}, 3)
    assert censor_style_priority(style) == 3
    assert parsed.custom_styles_dir == styles_dir


@pytest.mark.parametrize('style', [
    {'type': 'custom, invert', 'strength': 3},
    {'type': ' custom ,invert ', 'strength': 3},
    {'type': 'custom, invert', 'name': 'invert', 'strength': 3},
])
def test_shorthand_type(styles_dir, style):
    parsed = censor_config_from_dict(config(styles_dir, style, inverse=style))
    expected = CsCustom('invert', styles_dir, {'strength': 3}, 3)
    assert parsed.features_to_censor['face'].style == expected
    assert parsed.inverse_censor_style == expected


def test_unknown_option_keys_do_not_warn(styles_dir, capfd):
    censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'invert', 'anything': [1, 2]}))
    assert 'Unknown key' not in capfd.readouterr().err


@pytest.mark.parametrize('style, message', [
    ({'type': 'custom'}, "needs a name"),
    ({'type': 'custom,'}, "needs a name"),
    ({'type': 'custom, invert', 'name': 'other'}, 'name different custom styles'),
    ({'type': 'custom, missing'}, "not found.*Available: invert"),
    ({'type': 'custom, ../invert'}, 'invalid custom style name'),
    ({'type': 'custom', 'name': 'missing'}, "not found.*Available: invert"),
    ({'type': 'custom', 'name': '../invert'}, 'invalid custom style name'),
    ({'type': 'custom', 'name': '/etc'}, 'invalid custom style name'),
    ({'type': 'custom', 'name': 'invert', 'bad': True}, 'invalid options: bad is not allowed'),
])
def test_bad_custom_styles_are_errors_not_blur(styles_dir, style, message):
    with pytest.raises(RuntimeError, match=message):
        censor_config_from_dict(config(styles_dir, style))


def test_style_without_censor_function_is_an_error(styles_dir):
    write_style(styles_dir, 'empty', 'X = 1\n')
    with pytest.raises(RuntimeError, match=r'has no censor\('):
        censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'empty'}))


def test_style_that_fails_to_import_is_an_error(styles_dir):
    write_style(styles_dir, 'broken', 'raise ImportError("nope")\n')
    with pytest.raises(RuntimeError, match='failed to load: ImportError: nope'):
        censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'broken'}))


def test_style_can_import_modules_from_its_folder(styles_dir):
    write_style(styles_dir, 'helper', 'from my_helper_mod import VALUE\ndef censor(r, m, o, c):\n    r[:] = VALUE\n')
    (styles_dir / 'helper' / 'my_helper_mod.py').write_text('VALUE = 42\n')
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'helper'}))
    image = np.zeros((8, 8, 3), np.uint8)
    apply_censor_boxes(image, [square_box(parsed.features_to_censor['face'].style)], parsed)
    assert image[4, 4, 0] == 42


def test_inverse_needs_an_inverse_function(styles_dir):
    write_style(styles_dir, 'no_inverse', 'def censor(r, m, o, c):\n    pass\n')
    with pytest.raises(RuntimeError, match='no inverse'):
        censor_config_from_dict(config(styles_dir, inverse={'type': 'custom', 'name': 'no_inverse'}))


# -------------------------------- drawing --------------------------------
def test_censor_changes_only_pixels_inside_the_polygon(styles_dir):
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'invert', 'k': 1}))
    image = np.zeros((10, 10, 3), np.uint8)
    apply_censor_boxes(image, [square_box(parsed.features_to_censor['face'].style)], parsed)
    assert (image[3:6, 3:6] == 255).all()
    assert (image[0] == 0).all() and (image[:, 9] == 0).all()
    module_seen = custom_styles.load_style(styles_dir, 'invert').censor.__globals__['seen']
    assert module_seen == [({'k': 1}, 'face', (2, 2, 5, 5), False)]


def test_returned_region_is_used(styles_dir):
    write_style(styles_dir, 'fill', 'import numpy as np\ndef censor(r, m, o, c):\n    return np.full_like(r, 9)\n')
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'fill'}))
    image = np.zeros((10, 10, 3), np.uint8)
    apply_censor_boxes(image, [square_box(parsed.features_to_censor['face'].style)], parsed)
    assert (image[3:6, 3:6] == 9).all() and image[0, 0, 0] == 0


@pytest.mark.parametrize('body, message', [
    ('return 5', 'returned int'),
    ('return r[:1]', 'returned'),
    ('raise ValueError("boom")', "failed: ValueError: boom"),
])
def test_misbehaving_censor_fails_the_job(styles_dir, body, message):
    write_style(styles_dir, 'bad', f'def censor(r, m, o, c):\n    {body}\n')
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'bad'}))
    with pytest.raises(custom_styles.CustomStyleError, match=message):
        apply_censor_boxes(np.zeros((10, 10, 3), np.uint8), [square_box(parsed.features_to_censor['face'].style)],
                           parsed)


SPILL = '''
import numpy as np
seen = []

def margin(options, rect):
    seen.append(rect)
    return options.get('margin', 2)

def censor(region, mask, options, context):
    seen.append((region.shape[:2], context.rect, int(mask.sum() // 255)))
    region[:] = 9
    kind = options.get('mask')
    if kind == 'all':
        return region, np.ones(mask.shape, np.uint8)
    if kind == 'none':
        return region, np.zeros(mask.shape, bool)
    return region
'''


def spill_image(styles_dir, **options):
    write_style(styles_dir, 'spill', SPILL)
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'spill', **options}))
    image = np.zeros((10, 10, 3), np.uint8)
    apply_censor_boxes(image, [square_box(parsed.features_to_censor['face'].style)], parsed)
    return image, custom_styles.load_style(styles_dir, 'spill').censor.__globals__['seen']


def test_margin_grows_the_region_but_not_the_censored_pixels(styles_dir):
    image, seen = spill_image(styles_dir)
    assert seen == [(2, 2, 5, 5), ((9, 9), (0, 0, 9, 9), 25)]
    assert (image[2:7, 2:7] == 9).all()
    assert image[1, 1, 0] == 0 and image[7, 7, 0] == 0


def test_returned_mask_adds_pixels_outside_the_outline(styles_dir):
    image, _ = spill_image(styles_dir, mask='all')
    assert (image[0:9, 0:9] == 9).all()
    assert image[9, 9, 0] == 0 and image[9, 0, 0] == 0


def test_returned_mask_never_leaves_the_outline_uncensored(styles_dir):
    image, _ = spill_image(styles_dir, mask='none')
    assert (image[2:7, 2:7] == 9).all()
    assert image[1, 1, 0] == 0


def test_margin_per_side_is_clipped_to_the_image(styles_dir):
    image, seen = spill_image(styles_dir, margin=[0, 1, 30, 0], mask='all')
    assert seen[1][1] == (2, 1, 8, 6)
    assert (image[1:7, 2:10] == 9).all()
    assert image[1, 1, 0] == 0 and image[7, 4, 0] == 0


@pytest.mark.parametrize('margin', [-1, 1.5, [1, 2, 3], 'x', True])
def test_bad_margin_fails_the_job(styles_dir, margin):
    with pytest.raises(custom_styles.CustomStyleError, match='margin'):
        spill_image(styles_dir, margin=margin)


@pytest.mark.parametrize('body, message', [
    ('return r, m[:1]', 'returned a mask of'),
    ('return r, m, m', 'tuple of 3'),
])
def test_bad_returned_mask_fails_the_job(styles_dir, body, message):
    write_style(styles_dir, 'bad', f'def censor(r, m, o, c):\n    {body}\n')
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'bad'}))
    with pytest.raises(custom_styles.CustomStyleError, match=message):
        apply_censor_boxes(np.zeros((10, 10, 3), np.uint8), [square_box(parsed.features_to_censor['face'].style)],
                           parsed)


def test_custom_inverse_style(styles_dir):
    parsed = censor_config_from_dict(config(styles_dir, inverse={'type': 'custom', 'name': 'invert', 'value': 7}))
    image = np.full((10, 10, 3), 100, np.uint8)
    apply_censor_boxes(image, [square_box(parsed.features_to_censor['face'].style, inverse=True)], parsed)
    assert image[0, 0, 0] == 7
    assert image[4, 4, 0] == 100  # the inverse feature itself stays visible


def test_changed_style_is_reloaded(styles_dir):
    path = write_style(styles_dir, 'value', 'def censor(r, m, o, c):\n    r[:] = 1\n')
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'value'}))
    box = square_box(parsed.features_to_censor['face'].style)
    image = np.zeros((10, 10, 3), np.uint8)
    apply_censor_boxes(image, [box], parsed)
    assert image[4, 4, 0] == 1

    path.write_text('def censor(r, m, o, c):\n    r[:] = 2\n')
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
    apply_censor_boxes(image, [box], parsed)
    assert image[4, 4, 0] == 2


# -------------------------------- example --------------------------------
def test_example_frosted_glass(tmp_path):
    root = tmp_path / 'styles'
    shutil.copytree(EXAMPLES / 'frosted_glass', root / 'frosted_glass')
    style = {'type': 'custom', 'name': 'frosted_glass', 'radius': 3, 'blur': 3}
    parsed = censor_config_from_dict(config(root, style, inverse=style))
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (10, 10, 3), dtype=np.uint8)
    original = image.copy()
    apply_censor_boxes(image, [square_box(parsed.features_to_censor['face'].style)], parsed)
    assert not np.array_equal(image[3:6, 3:6], original[3:6, 3:6])
    assert np.array_equal(image[0], original[0])
    with pytest.raises(RuntimeError, match='unknown options: strength'):
        censor_config_from_dict(config(root, {'type': 'custom', 'name': 'frosted_glass', 'strength': 1}))


# -------------------------------- app / server --------------------------------
@pytest.fixture
def instance(tmp_path, monkeypatch):
    root = tmp_path / 'instance'
    (root / 'data' / 'stickers').mkdir(parents=True)
    monkeypatch.setattr(app.config.constants, 'instance_dir', root)
    monkeypatch.setattr(app.config.constants, 'stickers_root_path', root / 'data' / 'stickers')
    monkeypatch.setattr(app.config.constants, 'custom_styles_root_path', root / 'data' / 'custom_censor_style')
    monkeypatch.setattr(app.config, '_profile_custom_styles_dir', None)
    monkeypatch.setattr(app.config, '_default_censor_config_path', None)
    return root


def test_file_custom_styles_dir_is_made_absolute(instance, tmp_path):
    path = tmp_path / 'censor_config.yml'
    path.write_text("features_to_censor: [face]\ndefault_censor_config: {censor_style: {type: bar}}\n")
    assert read_censor_config_from_file(path)['custom_styles_dir'] == str(instance / 'data' / 'custom_censor_style')
    path.write_text(path.read_text() + "custom_styles_dir: my_styles\n")
    assert read_censor_config_from_file(path)['custom_styles_dir'] == str(instance / 'my_styles')


def test_client_gets_the_profiles_custom_styles_dir(instance, tmp_path, monkeypatch):
    path = tmp_path / 'censor_config.yml'
    path.write_text("features_to_censor: [face]\ndefault_censor_config: {censor_style: {type: bar}}\n"
                    "custom_styles_dir: profile_styles\n")
    monkeypatch.setattr(app.config, '_default_censor_config_path', path)
    read_censor_config_from_file()
    client = {'features_to_censor': ['face'], 'default_censor_config': {'censor_style': {'type': 'bar'}},
              'custom_styles_dir': str(tmp_path / 'evil')}
    assert check_client_censor_config(client)['custom_styles_dir'] == str(instance / 'profile_styles')


def test_python_only_style_is_rejected_on_the_cpp_backend(instance, monkeypatch):
    monkeypatch.setattr(app.config.backend, 'selected_name', lambda: 'cpp')
    write_style(instance / 'data' / 'custom_censor_style', 'invert', INVERT)
    client = {'features_to_censor': ['face'],
              'default_censor_config': {'censor_style': {'type': 'bar'}},
              'inverse_censor_style': {'type': 'custom', 'name': 'invert'}}
    with pytest.raises(app.config.CustomStyleBuildError, match=r"'invert' has no .*style.cpp \(it has a style.py"):
        check_client_censor_config(client)
    client['inverse_censor_style'] = {'type': 'blur'}
    check_client_censor_config(client)  # no custom style: fine


def test_plugin_path_never_comes_from_the_config(instance):
    client = {'features_to_censor': ['face'],
              'default_censor_config': {'censor_style': {'type': 'custom, invert', 'plugin_path': '/tmp/evil.so'}}}
    style = check_client_censor_config(client)['default_censor_config']['censor_style']
    assert 'plugin_path' not in style  # python backend: no plugin


def test_python_parser_can_skip_loading_style_py(styles_dir):
    write_style(styles_dir, 'explodes', 'raise SystemExit("must not run")\n')
    parsed = censor_config_from_dict(config(styles_dir, {'type': 'custom, explodes', 'radius': 2}),
                                     load_custom_styles=False)
    assert parsed.features_to_censor['face'].style == CsCustom('explodes', styles_dir, {'radius': 2})
    with pytest.raises(RuntimeError, match='invalid custom style name'):
        censor_config_from_dict(config(styles_dir, {'type': 'custom, ../x'}), load_custom_styles=False)


def test_python_backend_hint_for_cpp_only_style(styles_dir):
    (styles_dir / 'cpp_only').mkdir()
    (styles_dir / 'cpp_only' / 'style.cpp').write_text('// nothing\n')
    with pytest.raises(RuntimeError, match='only has a style.cpp'):
        censor_config_from_dict(config(styles_dir, {'type': 'custom', 'name': 'cpp_only'}))


@pytest.mark.parametrize('backend_name', ['python', 'cpp'])
def test_list_censor_styles(instance, tmp_path, backend_name):
    from app.config import list_censor_styles
    styles = instance / 'data' / 'custom_censor_style'
    write_style(styles, 'zebra', INVERT)
    write_style(styles, 'apple', INVERT)
    (styles / 'apple' / 'style.cpp').write_text('// both\n')
    (styles / 'cpp_only').mkdir()
    (styles / 'cpp_only' / 'style.cpp').write_text('// cpp\n')
    (styles / 'no_style_file').mkdir()
    pipeline = tmp_path / 'pipeline.yml'
    pipeline.write_text(f"backend: {backend_name}\nmodels: []\n")
    censor_config = tmp_path / 'censor_config.yml'
    censor_config.write_text("features_to_censor: [face]\ndefault_censor_config: {censor_style: {type: bar}}\n")

    usable, unusable = list_censor_styles(pipeline, censor_config)
    builtin = ['bar', 'blur', 'debug', 'pixel']
    if backend_name == 'python':
        assert (usable, unusable) == (builtin + ['custom, apple', 'custom, zebra'], ['custom, cpp_only'])
    else:
        assert (usable, unusable) == (builtin + ['custom, apple', 'custom, cpp_only'], ['custom, zebra'])


def test_list_censor_styles_uses_the_configs_custom_styles_dir(instance, tmp_path):
    from app.config import list_censor_styles
    write_style(instance / 'other_styles', 'mine', INVERT)
    pipeline = tmp_path / 'pipeline.yml'
    pipeline.write_text("models: []\n")
    censor_config = tmp_path / 'censor_config.yml'
    censor_config.write_text("custom_styles_dir: other_styles\n")
    assert list_censor_styles(pipeline, censor_config)[0][-1] == 'custom, mine'


def test_schema_accepts_both_custom_forms():
    jsonschema = pytest.importorskip('jsonschema')
    from server.censor_config_schema import SCHEMA
    base = {'features_to_censor': ['face']}
    for style in ({'type': 'custom', 'name': 'frosted_glass', 'radius': 3}, {'type': 'custom, frosted_glass'}):
        jsonschema.validate({**base, 'default_censor_config': {'censor_style': style}}, SCHEMA)
    for style in ({'type': 'custom'}, {'type': 'custom, ../x'}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**base, 'default_censor_config': {'censor_style': style}}, SCHEMA)
