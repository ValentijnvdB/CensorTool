import pytest

import constants


@pytest.fixture(autouse=True)
def configs_dir(tmp_path, monkeypatch):
    """Every GUI test gets its own configs directory (configs/_gui is inside it)."""
    path = tmp_path / 'configs'
    path.mkdir()
    monkeypatch.setattr(constants, 'profiles_path', path)
    return path
