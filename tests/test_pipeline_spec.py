"""pipeline.yml: models and landmarks with 'enabled: false' are left out (app.config.load_pipeline_spec)."""
from app.config import load_pipeline_spec


def test_disabled_models_and_landmarks_are_left_out(tmp_path):
    path = tmp_path / 'pipeline.yml'
    path.write_text('models:\n'
                    '  - {name: a, path: a.onnx}\n'
                    '  - {name: b, path: b.onnx, enabled: false}\n'
                    '  - {name: c, path: c.onnx, enabled: true}\n'
                    'landmarks: {path: p.onnx, run_on: {face: eyes}, enabled: false}\n')
    spec = load_pipeline_spec(path)
    assert [m['name'] for m in spec['models']] == ['a', 'c']
    assert all('enabled' not in m for m in spec['models'])
    assert 'landmarks' not in spec


def test_enabled_landmarks_are_kept_without_the_key(tmp_path):
    path = tmp_path / 'pipeline.yml'
    path.write_text('models: [{name: a, path: a.onnx}]\nlandmarks: {path: p.onnx, run_on: {face: eyes}}\n')
    assert load_pipeline_spec(path)['landmarks']['run_on'] == {'face': 'eyes'}
