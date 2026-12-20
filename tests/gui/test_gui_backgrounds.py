"""Background pictures of the feature tiles: placement, files, saving (gui/model/backgrounds.py) and the editor."""
import math
import os
import random

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402

from gui.model import backgrounds  # noqa: E402
from gui.model.censor import GuiCensorConfig, new_config  # noqa: E402


def corners_inside(tile_w, tile_h, image_w, image_h, background):
    """Whether every corner of the tile is on the (scaled, rotated, moved) image."""
    scale, cx, cy, rotation = backgrounds.placement(tile_w, tile_h, image_w, image_h, background)
    angle = math.radians(rotation)
    for x, y in ((0, 0), (tile_w, 0), (0, tile_h), (tile_w, tile_h)):
        dx, dy = x - cx, y - cy  # to the image's own axes
        u, v = dx * math.cos(angle) + dy * math.sin(angle), -dx * math.sin(angle) + dy * math.cos(angle)
        if abs(u) > image_w * scale / 2 + 1e-6 or abs(v) > image_h * scale / 2 + 1e-6:
            return False
    return True


def test_the_picture_always_covers_the_tile():
    pick = random.Random(7)
    for _ in range(500):
        tile = (pick.uniform(150, 400), pick.uniform(50, 150))
        image = (pick.uniform(20, 3000), pick.uniform(20, 3000))
        background = backgrounds.clean({'file': 'a.png', 'focus_x': pick.uniform(-.5, .5),
                                        'focus_y': pick.uniform(-.5, .5), 'zoom': pick.uniform(1, 4),
                                        'rotation': pick.uniform(-180, 180)})
        assert corners_inside(*tile, *image, background)
        clamped = backgrounds.clamp(*tile, *image, background)
        assert corners_inside(*tile, *image, clamped)
        assert backgrounds.clamp(*tile, *image, clamped) == pytest.approx(clamped)  # clamping again changes nothing


def point_in_the_middle(tile_w, tile_h, image_w, image_h, background):
    """The point of the image at the tile's middle, as focus_x/focus_y."""
    scale, cx, cy, rotation = backgrounds.placement(tile_w, tile_h, image_w, image_h, background)
    angle = math.radians(rotation)
    dx, dy = tile_w / 2 - cx, tile_h / 2 - cy
    u, v = dx * math.cos(angle) + dy * math.sin(angle), -dx * math.sin(angle) + dy * math.cos(angle)
    return u / (image_w * scale), v / (image_h * scale)


def test_the_focus_point_stays_in_the_middle_of_any_tile():
    background = {**backgrounds.new('a.png'), 'focus_x': 0.1, 'focus_y': -0.08, 'zoom': 2.0, 'rotation': 25.0}
    for tile in ((200, 72), (242, 125), (340, 100), (256, 152)):  # the tile grows and changes shape
        assert point_in_the_middle(*tile, 1200, 800, background) == pytest.approx((0.1, -0.08))
        assert corners_inside(*tile, 1200, 800, background)


def test_a_tile_of_another_shape_is_still_covered():
    background = backgrounds.clamp(200, 72, 400, 300, {**backgrounds.new('a.png'), 'focus_x': 0.4, 'zoom': 1.2})
    assert corners_inside(340, 100, 400, 300, background)
    assert corners_inside(200, 160, 400, 300, background)  # much taller: the focus is moved back when painting


def test_dragging_moves_the_picture_with_the_mouse():
    background = {**backgrounds.new('a.png'), 'zoom': 2.0}
    right = backgrounds.moved(200, 72, 400, 300, background, 30, 0)
    assert right['focus_x'] < 0 and right['focus_y'] == 0  # the picture moved right: a point left of its middle
    turned = backgrounds.moved(200, 72, 400, 300, {**background, 'rotation': 90.0}, 30, 0)
    assert turned['focus_y'] > 0 and turned['focus_x'] == pytest.approx(0)  # along the turned picture's axes
    far = backgrounds.moved(200, 72, 400, 300, background, 5000, 0)
    assert corners_inside(200, 72, 400, 300, far) and far == backgrounds.clamp(200, 72, 400, 300, far)


def test_clean_limits_values_and_refuses_paths():
    assert backgrounds.clean({'file': '../x.png'}) is None
    assert backgrounds.clean({'file': 'a/b.png'}) is None
    assert backgrounds.clean('a.png') is None
    cleaned = backgrounds.clean({'file': 'a.png', 'zoom': 9, 'opacity': -1, 'darken': 'dark', 'rotation': 270,
                                 'focus_x': float('nan'), 'focus_y': 3})
    assert cleaned == {'file': 'a.png', 'focus_x': 0.0, 'focus_y': 0.5, 'zoom': backgrounds.MAX_ZOOM,
                       'rotation': -90.0,
                       'opacity': 0.0, 'darken': backgrounds.DEFAULTS['darken']}


def test_the_background_is_saved_with_the_feature():
    config = new_config(['face', 'BODY'])
    assert 'background' not in config.to_dict()['features']['face']
    config.features['face'].background = backgrounds.new('face-1.png')
    data = config.to_dict()
    assert GuiCensorConfig.from_dict(data).features['face'].background == backgrounds.new('face-1.png')
    data['features']['face']['background'] = {'file': '/etc/passwd'}
    assert GuiCensorConfig.from_dict(data).features['face'].background is None
    assert 'background' not in str(config.to_censor_config())  # GUI only
    config.copy_settings('face', 'BODY')
    assert config.features['BODY'].background is None  # not copied


@pytest.fixture
def home(tmp_path, monkeypatch):
    import constants
    monkeypatch.setattr(constants, 'profiles_path', tmp_path / 'configs')
    return tmp_path


def test_pictures_are_copied_and_cleaned_up(home):
    source = home / 'Holiday photo.PNG'
    source.write_bytes(b'not really a png, store() does not read it as an image')
    name = backgrounds.store('p', 'female breast', source)
    assert name.startswith('female_breast-') and name.endswith('.png')
    assert backgrounds.store('p', 'female breast', source) == name  # the same picture: no second copy
    assert backgrounds.image_path('p', backgrounds.new(name)) == backgrounds.folder('p') / name
    other = backgrounds.store('p', 'face', source)
    assert backgrounds.remove_unused('p', [backgrounds.new(name), None]) == [other]
    assert sorted(p.name for p in backgrounds.folder('p').iterdir()) == [name]


def test_what_is_not_a_picture(home):
    (home / 'notes.txt').write_text('x')
    assert 'Choose a picture' in backgrounds.check_image(home / 'notes.txt')
    assert "Can't read" in backgrounds.check_image(home / 'missing.png')
    with pytest.raises(ValueError):
        backgrounds.store('p', 'face', home / 'notes.txt')


def test_the_other_tiles_pictures_are_saved_per_profile():
    config = new_config(['face'])
    assert 'style_backgrounds' not in config.to_dict() and 'extra_backgrounds' not in config.to_dict()
    config.style_backgrounds['custom, glass'] = backgrounds.new('style-glass-1.png')
    config.extra_backgrounds['border'] = backgrounds.new('border-1.png')
    config.features['face'].background = backgrounds.new('face-1.png')
    data = config.to_dict()
    loaded = GuiCensorConfig.from_dict(data)
    assert loaded.style_backgrounds == config.style_backgrounds
    assert loaded.extra_backgrounds == config.extra_backgrounds
    assert sorted(b['file'] for b in loaded.all_backgrounds()) == ['border-1.png', 'face-1.png', 'style-glass-1.png']
    data['style_backgrounds']['not a style'] = backgrounds.new('x.png')
    data['extra_backgrounds']['sidebar'] = backgrounds.new('x.png')
    data['extra_backgrounds']['inverse'] = {'file': '../x.png'}
    loaded = GuiCensorConfig.from_dict(data)
    assert list(loaded.style_backgrounds) == ['custom, glass'] and list(loaded.extra_backgrounds) == ['border']
    assert 'background' not in str(config.to_censor_config())  # GUI only
