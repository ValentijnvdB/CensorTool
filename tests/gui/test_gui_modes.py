import sys
from pathlib import Path

from gui.model import cache, state
from gui.model.modes import MODES, build_command, check_values, default_values

CC = Path('/x/_gui/nudity/censor_config.yml')
MAIN = Path('/app/main.py')


def cmd(mode, values=None):
    full = build_command(mode, 'nudity', CC, values, main_py=MAIN)
    assert full[:7] == [sys.executable, str(MAIN), mode, '--profile', 'nudity', '--censor-config', str(CC)]
    return full[7:]


def test_every_mode_has_defaults():
    assert set(MODES) == {'file', 'overlay', 'http', 'live', 'webcam'}
    for mode in MODES:
        default_values(mode)


def test_file_mode_command(tmp_path):
    values = {'input': str(tmp_path), 'output': '/out', 'recursive': True, 'skip_existing': True}
    assert check_values('file', values) == []
    assert cmd('file', values) == ['-i', str(tmp_path), '-o', '/out', '--progress', 'json', '--recursive',
                                   '--skip-existing']


def test_file_mode_needs_an_existing_input(tmp_path):
    assert check_values('file', {'input': str(tmp_path / 'missing')})
    assert check_values('file', {'input': ''})


def test_overlay_command():
    assert cmd('overlay') == []
    assert cmd('overlay', {'auto': True}) == ['--auto']
    assert cmd('overlay', {'auto_programs': ['mpv', ' ']}) == ['--auto', 'mpv']
    assert cmd('overlay', {'command': "celluloid 'my video.mp4'", 'curtain': True}) == \
        ['--curtain', '--', 'celluloid', 'my video.mp4']
    assert check_values('overlay', {'curtain': True})
    assert check_values('overlay', {'command': '"unclosed'})


def test_live_webcam_and_http_commands():
    assert cmd('live') == []
    assert cmd('webcam', {'device': 2, 'vcam': True}) == ['--device', '2', '--vcam', '--vcam-w', '1920', '--vcam-h',
                                                          '1080', '--vcam-fps', '10']
    assert cmd('http', {'port': 9000}) == ['--host', 'localhost', '--port', '9000']
    assert check_values('http', {'ssl': True, 'ssl_cert': '/missing.pem', 'ssl_key': '/missing.pem'})


def test_state_round_trip_and_cleanup():
    s = state.load()
    assert s.mode == 'file' and s.copy_parts == ['style', 'border', 'overlay', 'inverse', 'advanced']
    s.mode, s.profile, s.copy_parts = 'http', 'nudity', ['inverse', 'style']
    s.mode_values = {'http': {'port': 9000}}
    state.save(s)
    loaded = state.load()
    assert loaded.copy_parts == ['style', 'inverse']  # kept in the GUI's order
    assert loaded.values_for('http')['port'] == 9000
    assert state.GuiState.from_dict({'mode': 'nope', 'mode_values': {'nope': {}}}).mode == 'file'


def test_labels_cache_follows_the_pipeline(configs_dir, tmp_path):
    pipeline = tmp_path / 'pipeline.yml'
    pipeline.write_text('models: []\n')
    assert cache.cached_labels('nudity', pipeline) is None
    cache.store_labels('nudity', pipeline, ['face', 'BODY'])
    assert cache.cached_labels('nudity', pipeline) == ['face', 'BODY']
    pipeline.write_text('models: [x]\n')
    assert cache.cached_labels('nudity', pipeline) is None


def test_parse_labels_output():
    assert cache.parse_labels_output('noise\nALL VALID LABELS:\nBODY\nface\n') == ['BODY', 'face']
