"""Resolve dataset configuration without committing machine-specific paths."""

from pathlib import Path

import yaml


def dataset_path(config="configs/dataset.yaml"):
    config = Path(config).resolve()
    data = yaml.safe_load(config.read_text())
    root = Path(data["path"])
    if not root.is_absolute():
        root = config.parent.parent / root
    root = root.resolve()
    data["path"] = root.as_posix()
    local = root / "dataset.yaml"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(local)
