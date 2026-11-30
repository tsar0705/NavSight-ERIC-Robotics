"""Audit manifest/file agreement, target bounds, scene separation and frozen test."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from phase2_train import sha
from PIL import Image


def main():
    manifest = json.loads(Path("results/phase2/dataset/manifest_v2.json").read_text())
    splits, groups, road = {}, defaultdict(set), defaultdict(list)
    checked = 0
    for row in manifest["records"]:
        image, label = Path(row["image_path"]), Path(row["annotation_path"])
        assert sha(image) == row["image_sha256"]
        assert sha(label) == row["annotation_sha256"]
        assert label.read_bytes() == row["annotation_text"].encode()
        with Image.open(image) as opened:
            assert opened.size == (row["width"], row["height"])
            opened.verify()
        assert row["image_sha256"] not in splits
        splits[row["image_sha256"]] = row["split"]
        group = row["group"]
        # A derived negative crop intentionally shares its train source group.
        groups[group].add(row["split"])
        if row["source"] == "roadwork_main":
            road[row["split"]].append(row["gps"])
        for cls, x, y, w, h in row["boxes"]:
            assert cls in (0, 1, 2) and w > 0 and h > 0
            assert min(x - w / 2, y - h / 2) >= -1e-7 and max(x + w / 2, y + h / 2) <= 1 + 1e-7
        lines = [line.split() for line in label.read_text().splitlines() if line.strip()]
        assert len(lines) == len(row["boxes"])
        assert np.allclose(
            np.array(lines, dtype=float).reshape(-1, 5), np.array(row["boxes"]).reshape(-1, 5), atol=1e-7
        )
        checked += 1
    assert all(len(s) == 1 for s in groups.values()), "Source group crosses splits"
    distances = {}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        a, b = np.radians(road[first]), np.radians(road[second])
        delta = a[:, None, :] - b[None, :, :]
        haversine = (
            np.sin(delta[:, :, 0] / 2) ** 2
            + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin(delta[:, :, 1] / 2) ** 2
        )
        metres = 6371000 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
        distances[f"{first}_{second}"] = float(metres.min())
        assert metres.min() >= 149, "GPS buffer violated"
    frozen = json.loads(Path("results/phase2/dataset/protected_test_v1.json").read_text())
    for row in frozen:
        assert sha(Path("data/v2/images/historical_test") / row["filename"]) == row["image_sha256"]
        assert (
            sha(Path("data/v2/labels/historical_test") / (Path(row["filename"]).stem + ".txt"))
            == row["annotation_sha256"]
        )
    recording_sets = {
        split: {
            ":".join(r["group"].split(":")[:2])
            for r in manifest["records"]
            if r["source"] == "roadwork_main" and r["split"] == split
        }
        for split in ("train", "val", "test")
    }
    recording_overlap = {
        a + "_" + b: len(recording_sets[a] & recording_sets[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    strict = json.loads(Path("results/phase2/dataset/strict_recording_holdout.json").read_text())
    strict_rows = [r for r in manifest["records"] if r["filename"] in set(strict["filenames"])]
    assert len(strict_rows) == len(strict["filenames"]) == 102
    assert all(r["split"] == "test" for r in strict_rows)
    for row in strict_rows:
        if row["source"] == "roadwork_main":
            video = ":".join(row["group"].split(":")[:2])
            assert video not in recording_sets["train"] | recording_sets["val"]
    report = dict(
        status="PASS",
        checked_pairs=checked,
        frozen_test_pairs=len(frozen),
        counts=manifest["counts"],
        cross_split_exact_duplicates=0,
        cross_split_source_groups=0,
        roadwork_minimum_cross_split_gps_metres=distances,
        full_video_overlap_in_original_image_splits=recording_overlap,
        strict102_full_video_overlap_with_train_or_validation=0,
        strict102_source_counts=strict["counts"],
        rejected=manifest["rejected"],
        limitations="dHash exclusion is heuristic; COCO scene/geography unknown; full annotation completeness is not verified",
    )
    Path("results/phase2/dataset/integrity_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
