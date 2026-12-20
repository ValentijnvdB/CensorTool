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
    c = '--overlay-control'  # the GUI adds and removes the windows; before '--' and the program
    assert cmd('overlay') == [c]
    assert cmd('overlay', {'auto': True}) == [c, '--auto']
    assert cmd('overlay', {'auto': True, 'auto_programs': ['mpv', ' ']}) == [c, '--auto', 'mpv']
    assert cmd('overlay', {'auto_programs': ['mpv']}) == [c]  # Auto mode off: the programs are not used
    assert cmd('overlay', {'command': "celluloid 'my video.mp4'", 'curtain': True}) == \
        [c, '--curtain', '--', 'celluloid', 'my video.mp4']
    assert check_values('overlay', {'curtain': True})
    assert check_values('overlay', {'command': '"unclosed'})


def test_overlay_windows_chosen_before_the_start(tmp_path):
    from gui.model.modes import build_command
    command = build_command('overlay', 'p', tmp_path / 'c.yml', {'auto': True}, windows=[0x3a00007, 5])
    assert command[command.index('--overlay-control'):] == \
        ['--overlay-control', '--auto', '--window', str(0x3a00007), '--window', '5']
    assert check_values('overlay', {}, windows=[5]) == []
    assert check_values('overlay', {'command': 'mpv'}, windows=[5]) == \
        ['Choose windows to censor or a program to start, not both.']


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
    cache.store_labels('nudity', pipeline, cache.LabelInfo(['BODY', 'face'], ['BODY']))
    assert cache.cached_labels('nudity', pipeline) == cache.LabelInfo(['BODY', 'face'], ['BODY'])
    pipeline.write_text('models: [x]\n')
    assert cache.cached_labels('nudity', pipeline) is None


def test_an_old_cache_without_segmentation_is_read_again(configs_dir, tmp_path):
    import yaml
    from gui.model import paths
    pipeline = tmp_path / 'pipeline.yml'
    pipeline.write_text('models: []\n')
    path = paths.cache_file('nudity')
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({'pipeline_hash': cache.pipeline_hash(pipeline), 'labels': ['face']}))
    assert cache.cached_labels('nudity', pipeline) is None


def test_parse_labels_output():
    out = ('[nevermore] Using CPU\n'
           '{"face": {"model": "nevermore", "segmentation": false}, "BODY": {"model": "people", "segmentation": true}}\n')
    assert cache.parse_labels_output(out) == cache.LabelInfo(['BODY', 'face'], ['BODY'])
