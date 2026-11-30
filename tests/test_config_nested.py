from pathlib import Path

import yaml

from navsight.config import dataset_path


def test_versioned_config_resolves_from_project_root(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    folder = tmp_path / "configs/phase2"
    folder.mkdir(parents=True)
    config = folder / "data.yaml"
    config.write_text("path: data/v2\ntrain: images/train\nval: images/val\n")
    actual = yaml.safe_load(Path(dataset_path(config)).read_text())
    assert actual["path"] == (tmp_path / "data/v2").as_posix()
