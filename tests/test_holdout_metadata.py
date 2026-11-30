"""Regression guard for the frozen full-video holdout, requiring metadata only."""

import json
from pathlib import Path


def test_protected_roadwork_videos_never_appear_in_training_or_validation():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "results/phase2/dataset/manifest_v2.json").read_text())
    frozen = json.loads((root / "results/phase2/dataset/strict_recording_holdout.json").read_text())

    def video(row):
        return tuple(row["group"].split(":")[:2])

    used = {
        video(r)
        for r in manifest["records"]
        if r["source"] == "roadwork_main" and r["split"] in ("train", "val")
    }
    names = set(frozen["filenames"])
    selected = [r for r in manifest["records"] if r["filename"] in names]
    assert len(selected) == len(names) == 102
    assert all(r["split"] == "test" for r in selected)
    assert all(video(r) not in used for r in selected if r["source"] == "roadwork_main")
    assert not frozen["model_or_test_metrics_used"]
