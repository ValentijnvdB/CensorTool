"""The settings.yml files of custom styles (gui/model/style_settings.py)."""
import pytest

pytest.importorskip('ruamel.yaml')

from gui.model.style_settings import find_style_settings, read_style_settings, save_style_settings  # noqa: E402

SETTINGS = """\
# Settings of the remote style.
# Read on every use.

host: localhost        # host of the server
port: 8188
workflow: flow.json    # relative to this folder
fast: true
ratio: 0.5
"""


@pytest.fixture
def styles_dir(tmp_path):
    folder = tmp_path / 'remote'
    folder.mkdir()
    (folder / 'style.py').write_text('')
    (folder / 'flow.json').write_text('{}')
    (folder / 'settings.yml').write_text(SETTINGS)
    (tmp_path / 'plain').mkdir()
    (tmp_path / 'plain' / 'style.py').write_text('')                  # no settings.yml
    (tmp_path / 'not_a_style').mkdir()
    (tmp_path / 'not_a_style' / 'settings.yml').write_text('a: 1\n')  # no style.py
    return tmp_path


def test_settings_files_are_found_and_described(styles_dir):
    found = find_style_settings(styles_dir)
    assert [f.name for f in found] == ['remote']
    remote = found[0]
    assert remote.description == 'Settings of the remote style. Read on every use.'
    specs = {s.key: s for s in remote.specs}
    assert {k: s.kind for k, s in specs.items()} == {
        'host': 'str', 'port': 'int', 'workflow': 'file', 'fast': 'bool', 'ratio': 'float'}
    assert specs['host'].description == 'Host of the server' and specs['port'].description == ''
    assert remote.values['port'] == 8188
    assert find_style_settings(styles_dir / 'missing') == []


def test_saving_keeps_comments_and_writes_only_changes(styles_dir):
    remote = find_style_settings(styles_dir)[0]
    workflow = str(styles_dir / 'remote' / 'flow.json')  # what a file dialog gives: stored relative
    assert save_style_settings(remote, {**remote.values, 'port': 9000, 'workflow': workflow}) == ['port']
    text = (styles_dir / 'remote' / 'settings.yml').read_text()
    assert text == SETTINGS.replace('port: 8188', 'port: 9000')
    assert save_style_settings(remote, remote.values) == []


def test_unreadable_settings_are_an_error(tmp_path):
    path = tmp_path / 'broken' / 'settings.yml'
    path.parent.mkdir()
    path.write_text('- a list\n')
    assert 'does not hold a mapping' in read_style_settings(path).error
    path.write_text('a: [unclosed\n')
    assert read_style_settings(path).error.startswith("Can't read")
