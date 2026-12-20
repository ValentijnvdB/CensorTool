import pytest

from gui.model.options import (advanced_options, border_options, builtin_style_options, custom_style_options,
                               defaults, overlay_options)


def test_builtin_style_options_come_from_the_schema():
    assert defaults(builtin_style_options('blur')) == {'strength': 31}
    assert defaults(builtin_style_options('pixel')) == {'factor': 20}
    [color] = builtin_style_options('bar')
    assert color.kind == 'color' and color.default == [0, 0, 0]
    with pytest.raises(KeyError):
        builtin_style_options('custom')


def test_border_overlay_and_advanced_defaults():
    assert defaults(border_options()) == {'color': [0, 0, 0], 'thickness': 2}
    assert 'categories' not in defaults(overlay_options('sticker'))  # deprecated
    assert defaults(overlay_options('text'))['values'] == []
    advanced = {s.key: s for s in advanced_options()}
    assert advanced['min_probability'].default == 0.25
    assert advanced['shape'].kind == 'choice' and 'ellipse' in advanced['shape'].choices
    assert advanced['clip_to'].kind == 'list'


def test_custom_style_without_options_file(tmp_path):
    (tmp_path / 'glass').mkdir()
    assert custom_style_options(tmp_path, 'glass').specs is None


def test_custom_style_options_file(tmp_path):
    (tmp_path / 'glass').mkdir()
    (tmp_path / 'glass' / 'options.yml').write_text("""
radius: {type: int, default: 12, min: 1, max: 50, description: How far pixels are scattered.}
soft: {type: bool, default: true}
mode: {type: choice, choices: [fine, coarse]}
tint: {type: color, default: [10, 20, 30], label: Tint color}
broken: {type: vector}
name: {type: str}
""")
    result = custom_style_options(tmp_path, 'glass')
    specs = {s.key: s for s in result.specs}
    assert list(specs) == ['radius', 'soft', 'mode', 'tint']
    assert specs['radius'].default == 12 and specs['radius'].maximum == 50
    assert specs['mode'].default == 'fine'
    assert specs['tint'].label == 'Tint color'
    assert len(result.warnings) == 2


def test_auto_options_are_left_out_until_set(tmp_path):
    from gui.model.options import auto_text, defaults
    (tmp_path / 'glitch').mkdir()
    (tmp_path / 'glitch' / 'options.yml').write_text("""
strength: {type: choice, choices: [low, high]}
blocks: {type: int, min: 1, default: 14, auto: from strength}
seed: {type: int, min: 0, auto: true}
tint: {type: color, auto: from strength}
""")
    result = custom_style_options(tmp_path, 'glitch')
    specs = {s.key: s for s in result.specs}
    assert list(specs) == ['strength', 'blocks', 'seed']  # color can't be auto
    assert len(result.warnings) == 1
    assert specs['blocks'].auto == 'from strength' and specs['blocks'].default == 14
    assert auto_text(specs['blocks']) == 'auto (from strength)' and auto_text(specs['seed']) == 'auto'
    assert defaults(result.specs) == {'strength': 'low'}
