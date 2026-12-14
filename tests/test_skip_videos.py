"""File mode: --skip-videos censors only the images."""
import pytest
from loguru import logger

import main


@pytest.fixture
def calls(monkeypatch):
    """Records what would be censored instead of censoring."""
    import app.image
    import app.video
    seen = {'imgs': [], 'videos': []}
    monkeypatch.setattr(app.image, 'censor_images', lambda files, *a, **k: seen['imgs'].extend(files))
    monkeypatch.setattr(app.video, 'censor_videos', lambda files, *a, **k: seen['videos'].extend(files))
    return seen


@pytest.fixture
def messages():
    found = []
    handler = logger.add(lambda m: found.append(m.record['message']), level='INFO')
    yield found
    logger.remove(handler)


@pytest.fixture
def folder(tmp_path):
    for name in ('a.jpg', 'b.png', 'c.mp4', 'd.gif'):
        (tmp_path / name).write_bytes(b'')
    return tmp_path


def names(paths):
    return sorted(p.name for p in paths)


def test_without_the_flag_videos_and_gifs_are_censored(folder, calls):
    main.censor_files(folder, folder / 'out', recursive=False)
    assert names(calls['imgs']) == ['a.jpg', 'b.png'] and names(calls['videos']) == ['c.mp4', 'd.gif']


def test_skip_videos_censors_only_the_images(folder, calls, messages):
    main.censor_files(folder, folder / 'out', recursive=False, skip_videos=True)
    assert names(calls['imgs']) == ['a.jpg', 'b.png'] and calls['videos'] == []
    assert any('Skipping 2 videos and GIFs' in m for m in messages)


@pytest.mark.parametrize('name', ['c.mp4', 'd.gif'])
def test_a_single_video_input_gives_a_message(folder, calls, messages, name):
    main.censor_files(folder / name, folder / 'out', recursive=False, skip_videos=True)
    assert calls == {'imgs': [], 'videos': []}
    assert any('--skip-videos skips' in m and name in m for m in messages)


def test_a_folder_with_only_videos_censors_nothing(tmp_path, calls, messages):
    (tmp_path / 'c.mp4').write_bytes(b'')
    main.censor_files(tmp_path, tmp_path / 'out', recursive=False, skip_videos=True)
    assert calls == {'imgs': [], 'videos': []}
    assert any('No images' in m for m in messages)
