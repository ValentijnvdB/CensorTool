"""The GUI's preview process (app/preview.py), with a fake pipeline."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import preview
from app.progress import PREFIX


class FakeJob:
    def __init__(self, image=None, cache_base_dir=None, config=None):
        self.image, self.config = image, config
        self.success, self.error, self.result = False, None, None
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


class FakeHandle:
    def __init__(self, job):
        self.job = job

    def done(self):
        return True


class FakePipeline:
    def __init__(self, fail=()):
        self.jobs = []
        self.fail = set(fail)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, job):
        self.jobs.append(job)
        if job.image in self.fail:
            job.error = 'cv2.imread failed'
        else:
            job.success = True
            image = np.full((20, 30, 3), 255 if job.config else 0, np.uint8)
            job.result = {'image': image, 'detections': [
                {'label': 'face', 'score': 0.912345, 'box': (1, 2, 3, 4), 'polygons': []}]}
        return FakeHandle(job)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    pipeline = FakePipeline(fail={str(tmp_path / 'broken.jpg')})
    monkeypatch.setattr(preview, 'make_image_pipeline', lambda mode: pipeline)
    monkeypatch.setattr(preview, 'cc', SimpleNamespace(Job=FakeJob, wait_any=lambda handles: handles[0]))
    monkeypatch.setattr(preview, 'censor_config_pipeline_errors', lambda config, pipeline: [])
    monkeypatch.setattr(preview, 'read_censor_config_from_file', lambda path: {'features_to_censor': {}})
    return pipeline


def _events(capsys):
    return [json.loads(line[len(PREFIX):]) for line in capsys.readouterr().out.splitlines()
            if line.startswith(PREFIX)]


def test_renders_with_the_config_and_reports_detections(fake, tmp_path, capsys):
    request = {'cmd': 'render', 'id': 1, 'out_dir': str(tmp_path),
               'images': [{'key': 'a', 'path': 'a.jpg'}, {'key': 'b', 'path': str(tmp_path / 'broken.jpg')}]}
    preview.run_preview('censor_config.yml', lines=[json.dumps(request), json.dumps({**request, 'id': 2})])
    events = _events(capsys)
    kinds = [e['event'] for e in events]
    assert kinds[0] == 'preview_ready'
    images = [e for e in events if e['event'] == 'preview_image']
    assert {e['id'] for e in images} <= {1, 2} and all(e['key'] == 'a' for e in images)
    assert images[0]['detections'] == [{'label': 'face', 'score': 0.9123, 'box': [1.0, 2.0, 3.0, 4.0]}]
    assert images[0]['width'] == 30 and images[0]['height'] == 20
    assert (tmp_path / f"a-{images[0]['id']}.jpg").is_file()
    assert any(e['event'] == 'preview_error' and e['key'] == 'b' for e in events)
    # every model once per picture (no config), then only censoring (request 1 may be replaced by 2 unseen)
    detect = [j for j in fake.jobs if j.config is None]
    assert [j.image for j in detect].count('a.jpg') == 1
    assert [e for e in events if e['event'] == 'preview_done'][-1] == {'event': 'preview_done', 'id': 2,
                                                                       'complete': True}


def test_an_unusable_config_is_reported_and_nothing_is_shown_censored(fake, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(preview, 'censor_config_pipeline_errors', lambda config, pipeline: ['clip_to: no model'])
    request = {'cmd': 'render', 'id': 1, 'out_dir': str(tmp_path), 'images': [{'key': 'a', 'path': 'a.jpg'}]}
    preview.run_preview('censor_config.yml', lines=[json.dumps(request)])
    events = _events(capsys)
    problem = next(e for e in events if e['event'] == 'preview_config')
    assert problem['ok'] is False and 'clip_to: no model' in problem['text']
    image = next(e for e in events if e['event'] == 'preview_image')
    assert image['output'] is None  # the GUI shows a note, not the uncensored picture


def test_only_the_newest_waiting_request_is_rendered():
    import queue
    requests = queue.Queue()
    preview._read_commands(['not json', '{"cmd": "nope"}', '{"cmd": "render", "id": 1, "images": []}',
                            '{"cmd": "render", "id": 2, "images": []}'], requests)
    assert preview._latest(requests, block=False)['id'] == 2  # the newest; stdin closed after it
    assert preview._latest(requests, block=False) is preview._END
    assert preview._latest(requests, block=False) is None


def test_models_run_once_per_picture_then_only_the_censoring(fake, tmp_path, capsys):
    import queue
    renderer = preview._Preview(fake, 'censor_config.yml')
    for render_id in (1, 2, 3):
        renderer.render({'id': render_id, 'out_dir': str(tmp_path), 'images': [{'key': 'a', 'path': 'a.jpg'}]},
                        queue.Queue())
    assert [j.config is None for j in fake.jobs] == [True, False, False, False]
    assert sorted(p.name for p in tmp_path.glob('a-*.jpg')) == ['a-1.jpg', 'a-2.jpg', 'a-3.jpg']
