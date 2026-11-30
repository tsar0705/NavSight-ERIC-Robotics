"""Resolve dataset configuration without committing machine-specific paths."""

from pathlib import Path

import yaml


def dataset_path(config="configs/dataset.yaml"):
    config = Path(config).resolve()
    data = yaml.safe_load(config.read_text())
    root = Path(data["path"])
    if not root.is_absolute():
        project = next((p for p in config.parents if (p / "pyproject.toml").exists()), config.parent.parent)
        root = project / root
    root = root.resolve()
    data["path"] = root.as_posix()
    local = root / "dataset.yaml"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(local)
