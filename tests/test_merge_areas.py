"""merge_overlapping_areas: overlapping boxes with the same style are censored as one area (python backend)."""
import numpy as np
import pytest

from core import custom_styles
from core.boxes import create_box
from core.censor_config import CsBlur, CsPixel, Shape, censor_config_from_dict, censor_style_name
from core.draw import apply_censor_boxes, blur_area, merge_overlapping_areas
from core.geometry import as_polygon, union_polygons

COUNTING = '''
calls = []

def censor(region, mask, options, context):
    calls.append((context.label, context.score, context.rect))
    region[:] = 255 - region
'''


def square(x, y, size):
    return as_polygon([[x, y], [x + size, y], [x + size, y + size], [x, y + size]])


def box(style, polygon, label='face', score=0.9, start=0.0, end=1.0):
    return create_box(start, end, style, label, '', None, None, False, polygon, Shape.DEFAULT, score)


def config(styles_dir=None, merge=None, **top):
    c = {'features_to_censor': ['face'], 'default_censor_config': {'censor_style': {'type': 'blur'}},
         'inverse_censor_style': {'type': 'blur'}, **top}
    if styles_dir is not None:
        c['custom_styles_dir'] = str(styles_dir)
    if merge is not None:
        c['merge_overlapping_areas'] = merge
    return censor_config_from_dict(c)


def noise(size=60, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)


@pytest.fixture
def styles_dir(tmp_path):
    root = tmp_path / 'styles'
    (root / 'count').mkdir(parents=True)
    (root / 'count' / 'style.py').write_text(COUNTING)
    custom_styles.clear_cache()
    yield root
    custom_styles.clear_cache()


# -------------------------------- drawing --------------------------------
def test_overlap_is_censored_once(capfd):
    a, b = square(5, 5, 30), square(20, 20, 30)
    image = noise()
    apply_censor_boxes(image, [box(CsBlur(9), a), box(CsBlur(9), b)], config())

    expected = noise()
    blur_area(expected, union_polygons(a, b), 9)  # one blur over the combined area
    assert np.array_equal(image, expected)


def test_merging_can_be_switched_off_per_style():
    a, b = square(5, 5, 30), square(20, 20, 30)
    image = noise()
    apply_censor_boxes(image, [box(CsBlur(9), a), box(CsBlur(9), b)], config(merge={'blur': False}))

    expected = noise()
    blur_area(expected, a, 9)
    blur_area(expected, b, 9)  # the overlap is blurred twice, as before
    assert np.array_equal(image, expected)


@pytest.mark.parametrize('styles', [(CsBlur(9), CsBlur(15)), (CsBlur(9), CsPixel(5))])
def test_only_the_same_style_and_options_merge(styles):
    boxes = [box(styles[0], square(5, 5, 30)), box(styles[1], square(20, 20, 30))]
    assert merge_overlapping_areas(boxes, config()) == boxes


def test_separate_areas_stay_separate():
    boxes = [box(CsBlur(9), square(0, 0, 10)), box(CsBlur(9), square(30, 30, 10))]
    assert merge_overlapping_areas(boxes, config()) == boxes


def test_merged_box_keeps_the_draw_order_and_best_fields():
    blur_a = box(CsBlur(9), square(0, 0, 20), label='low', score=0.4, start=1.0, end=2.0)
    pixel = box(CsPixel(5), square(50, 50, 10))
    blur_b = box(CsBlur(9), square(10, 10, 20), label='high', score=0.8, start=0.5, end=1.5)
    blur_c = box(CsBlur(9), square(25, 25, 10), label='chain', score=0.6, start=0.7)  # only touches blur_b
    merged = merge_overlapping_areas([blur_a, pixel, blur_b, blur_c], config())

    assert len(merged) == 2
    assert merged[1] is pixel                      # the merged blur takes blur_a's place, before the pixel box
    m = merged[0]
    assert (m.label, m.score, m.start, m.end) == ('high', 0.8, 0.5, 2.0)
    xs, ys = m.polygon[:, 0], m.polygon[:, 1]
    assert (xs.min(), ys.min(), xs.max(), ys.max()) == (0, 0, 35, 35)


def test_custom_style_runs_once_on_the_combined_area(styles_dir):
    parsed = config(styles_dir, default_censor_config={'censor_style': {'type': 'custom, count'}})
    style = parsed.features_to_censor['face'].style
    boxes = [box(style, square(5, 5, 20), label='a', score=0.5), box(style, square(15, 15, 20), label='b', score=0.7)]
    apply_censor_boxes(noise(), boxes, parsed)
    calls = custom_styles.load_style(styles_dir, 'count').censor.__globals__['calls']
    assert calls == [('b', 0.7, (5, 5, 31, 31))]


# -------------------------------- config --------------------------------
def test_default_is_on():
    assert config().merges_overlapping(CsBlur(9))
    assert config(merge={'pixel': False}).merges_overlapping(CsBlur(9))
    assert not config(merge={'blur': False}).merges_overlapping(CsBlur(9))


def test_custom_style_names(styles_dir):
    parsed = config(styles_dir, merge={' custom ,count': False},
                    default_censor_config={'censor_style': {'type': 'custom', 'name': 'count'}})
    style = parsed.features_to_censor['face'].style
    assert censor_style_name(style) == 'custom, count'
    assert parsed.merge_overlapping_areas == {'custom, count': False}
    assert not parsed.merges_overlapping(style)


@pytest.mark.parametrize('merge, warning', [
    ({'blurr': False}, "unknown censor style 'blurr'.*did you mean 'blur'"),
    ({'custom, removed': False}, "'custom, removed' is not an installed custom style"),
    ({'blur': 'no'}, "merge_overlapping_areas.blur must be true or false"),
    (['blur'], 'must be a mapping'),
])
def test_bad_entries_warn_and_are_ignored(styles_dir, capfd, merge, warning):
    parsed = config(styles_dir, merge=merge)
    assert parsed.merge_overlapping_areas == {}
    import re
    assert re.search(warning, capfd.readouterr().err)


def test_good_entries_do_not_warn(styles_dir, capfd):
    config(styles_dir, merge={'blur': False, 'pixel': True, 'custom, count': False, 'debug': False})
    assert 'WARNING' not in capfd.readouterr().err
