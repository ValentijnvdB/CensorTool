"""Custom censor styles for the cpp backend: style.cpp is built into a plugin that censor_core loads."""
import ctypes
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import app.config
from app import cpp_styles
from app.config import CustomStyleBuildError, check_client_censor_config, prepare_custom_styles, refresh_custom_styles

censor_core = pytest.importorskip('censor_core')
if not hasattr(censor_core, 'plugin_include_dir'):
    pytest.skip('needs censor_core 2.3 or newer', allow_module_level=True)
if not (shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')):
    pytest.skip('needs a C++ compiler', allow_module_level=True)

EXAMPLE = Path(__file__).resolve().parents[1] / 'docs' / 'examples' / 'custom_censor_style' / 'frosted_glass'

VALUE = r'''
#include "censor_style_plugin.h"
#ifndef VALUE
#define VALUE 1
#endif
extern "C" int cs_censor(cs_image* region, const cs_mask*, const cs_options*, const cs_context*, char*, int) {
    for (int y = 0; y < region->height; ++y)
        for (int x = 0; x < region->width * region->channels; ++x)
            region->data[y * region->stride + x] = VALUE;
    return 0;
}
'''


@pytest.fixture
def instance(tmp_path, monkeypatch):
    root = tmp_path / 'instance'
    styles = root / 'data' / 'custom_censor_style'
    styles.mkdir(parents=True)
    (root / 'data' / 'stickers').mkdir()
    shutil.copytree(EXAMPLE, styles / 'frosted_glass')
    monkeypatch.setattr(app.config.constants, 'instance_dir', root)
    monkeypatch.setattr(app.config.constants, 'stickers_root_path', root / 'data' / 'stickers')
    monkeypatch.setattr(app.config.constants, 'custom_styles_root_path', styles)
    monkeypatch.setattr(app.config.constants, 'custom_styles_build_path', root / 'cache' / 'custom_styles')
    monkeypatch.setattr(app.config, '_profile_custom_styles_dir', None)
    monkeypatch.setattr(app.config.backend, 'selected_name', lambda: 'cpp')
    cpp_styles.clear_cache()
    yield root
    cpp_styles.clear_cache()


@pytest.fixture
def compiles(monkeypatch):
    """Counts the compiler runs."""
    calls = []
    original = cpp_styles._compile

    def counting(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(cpp_styles, '_compile', counting)
    return calls


def styles_dir(instance) -> Path:
    return instance / 'data' / 'custom_censor_style'


def write_cpp(instance, name, source) -> Path:
    path = styles_dir(instance) / name / 'style.cpp'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return path


def touch_later(path: Path) -> None:
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))


def client_config(style):
    return {'features_to_censor': ['FACE_MALE'], 'default_censor_config': {'censor_style': style}}


# -------------------------------- building --------------------------------
def test_build_is_cached(instance, compiles):
    first = cpp_styles.build_style(styles_dir(instance), 'frosted_glass')
    assert first.is_file() and first.parent == instance / 'cache' / 'custom_styles'
    assert first.name.startswith('frosted_glass-') and first.suffix == '.so'
    assert cpp_styles.build_style(styles_dir(instance), 'frosted_glass') == first
    cpp_styles.clear_cache()  # a new process: finds the build by its hash
    assert cpp_styles.build_style(styles_dir(instance), 'frosted_glass') == first
    assert len(compiles) == 1


def test_changed_source_is_rebuilt_and_old_build_removed(instance, compiles):
    source = write_cpp(instance, 'value', VALUE)
    first = cpp_styles.build_style(styles_dir(instance), 'value')
    source.write_text(VALUE.replace('#define VALUE 1', '#define VALUE 2'))
    touch_later(source)
    second = cpp_styles.build_style(styles_dir(instance), 'value')
    assert second != first and second.is_file() and not first.exists()
    assert len(compiles) == 2


def test_header_in_the_style_folder_counts_as_source(instance, compiles):
    write_cpp(instance, 'value', '#include "helper.h"\n' + VALUE)
    helper = styles_dir(instance) / 'value' / 'helper.h'
    helper.write_text('#define VALUE 3\n')
    first = cpp_styles.build_style(styles_dir(instance), 'value')
    helper.write_text('#define VALUE 4\n')
    touch_later(helper)
    assert cpp_styles.build_style(styles_dir(instance), 'value') != first


def test_compile_errors_are_reported(instance):
    write_cpp(instance, 'broken', 'this is not C++;\n')
    with pytest.raises(cpp_styles.CppStyleError, match=r"(?s)'broken': .*style.cpp failed to compile:\n.*error"):
        cpp_styles.build_style(styles_dir(instance), 'broken')
    assert not list((instance / 'cache' / 'custom_styles').glob('*.tmp'))


def test_build_yml_flags(instance):
    write_cpp(instance, 'value', VALUE)
    (styles_dir(instance) / 'value' / 'build.yml').write_text('cxxflags: [-DVALUE=42]\n')
    plugin = cpp_styles.build_style(styles_dir(instance), 'value')
    image = run_plugin(plugin)
    assert image[4, 4, 0] == 42


@pytest.mark.parametrize('content, message', [
    ('flags: [-O3]\n', 'unknown key'),
    ('cxxflags: -O3\n', 'must be a list'),
    ('[1, 2]\n', 'must be a mapping'),
])
def test_bad_build_yml(instance, content, message):
    write_cpp(instance, 'value', VALUE)
    (styles_dir(instance) / 'value' / 'build.yml').write_text(content)
    with pytest.raises(cpp_styles.CppStyleError, match=message):
        cpp_styles.build_style(styles_dir(instance), 'value')


def test_missing_compiler(instance, monkeypatch):
    monkeypatch.setenv('CXX', 'no-such-compiler-xyz')
    with pytest.raises(cpp_styles.CppStyleError, match='no C\\+\\+ compiler found'):
        cpp_styles.build_style(styles_dir(instance), 'frosted_glass')


# -------------------------------- configs --------------------------------
def test_prepare_sets_plugin_path_and_ignores_the_clients(instance):
    config = check_client_censor_config(client_config({'type': 'custom, frosted_glass', 'radius': 3,
                                                       'plugin_path': '/tmp/evil.so'}))
    style = config['default_censor_config']['censor_style']
    assert style['plugin_path'] == str(cpp_styles.build_style(styles_dir(instance), 'frosted_glass'))


def test_compile_error_is_a_build_error(instance):
    write_cpp(instance, 'broken', 'nope\n')
    with pytest.raises(CustomStyleBuildError, match='failed to compile'):
        check_client_censor_config(client_config({'type': 'custom', 'name': 'broken'}))


def test_refresh_rebuilds_changed_styles(instance):
    source = write_cpp(instance, 'value', VALUE)
    config = prepare_custom_styles(app.config.set_custom_styles_dir(
        client_config({'type': 'custom', 'name': 'value'}), client=False))
    assert refresh_custom_styles(config) is config  # unchanged: the same dict

    source.write_text(VALUE.replace('#define VALUE 1', '#define VALUE 5'))
    touch_later(source)
    refreshed = refresh_custom_styles(config)
    assert refreshed is not config
    old = config['default_censor_config']['censor_style']['plugin_path']
    new = refreshed['default_censor_config']['censor_style']['plugin_path']
    assert new != old

    source.write_text('broken\n')
    touch_later(source)
    assert refresh_custom_styles(refreshed) is refreshed  # a failing build keeps the last working one


# -------------------------------- censor_core --------------------------------
def run_plugin(plugin: Path) -> np.ndarray:
    """Calls the plugin's cs_censor on an 8x8 black image (with ctypes, as censor_core would) and returns it."""

    class CsImage(ctypes.Structure):
        _fields_ = [('data', ctypes.POINTER(ctypes.c_ubyte)), ('width', ctypes.c_int), ('height', ctypes.c_int),
                    ('stride', ctypes.c_int), ('channels', ctypes.c_int)]

    image = np.zeros((8, 8, 3), np.uint8)
    region = CsImage(image.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), 8, 8, 24, 3)
    assert ctypes.CDLL(str(plugin)).cs_censor(ctypes.byref(region), None, None, None, None, 0) == 0
    return image


def test_example_loads_in_censor_core_and_validates_options(instance):
    plugin = cpp_styles.build_style(styles_dir(instance), 'frosted_glass')
    style = {'type': 'custom', 'name': 'frosted_glass', 'plugin_path': str(plugin), 'radius': 3, 'blur': 3}
    censor_core.Job(config={**client_config(style), 'inverse_censor_style': style})
    with pytest.raises(RuntimeError, match='invalid options: unknown options: factor'):
        censor_core.Job(config=client_config({**style, 'factor': 10}))
    with pytest.raises(RuntimeError, match='radius must be at least 1'):
        censor_core.Job(config=client_config({**style, 'radius': 0}))


def test_server_config_check_runs_the_plugins_validation(instance, monkeypatch):
    from server import helpers
    from server.errors import INVALID_CONFIG
    monkeypatch.setattr(helpers, 'cc', censor_core)
    monkeypatch.setattr(helpers.backend, 'selected_name', lambda: 'cpp')
    ok = helpers.inspect_censor_config(client_config({'type': 'custom, frosted_glass', 'radius': 4}))
    assert ok.valid, ok.errors
    bad = helpers.inspect_censor_config(client_config({'type': 'custom, frosted_glass', 'factor': 10}))
    assert not bad.valid and bad.code == INVALID_CONFIG
    assert 'unknown options: factor' in bad.errors[0]
    broken = write_cpp(instance, 'broken', 'nope\n')
    result = helpers.inspect_censor_config(client_config({'type': 'custom', 'name': broken.parent.name}))
    assert not result.valid and result.code == INVALID_CONFIG and 'failed to compile' in result.errors[0]


def test_prepared_config_gives_censor_core_no_unknown_keys(instance, capfd):
    config = check_client_censor_config({**client_config({'type': 'custom, frosted_glass', 'radius': 4}),
                                         'inverse_censor_style': {'type': 'blur'}})
    assert config['custom_styles_dir']  # CensorTool always sets it
    censor_core.Job(config=config)
    assert 'Unknown key' not in capfd.readouterr().err
