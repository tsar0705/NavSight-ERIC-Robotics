"""Evaluate candidate-supplied real optical-depth references; reject empty templates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def summarize(rows):
    if not rows:
        raise ValueError("No physical measurements supplied; validation remains pending")
    values = np.array(
        [
            [
                float(row[k])
                for k in ("true_height_m", "true_optical_depth_m", "bbox_height_px", "estimated_depth_m")
            ]
            for row in rows
        ]
    )
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Physical heights, depths and pixel measurements must be finite and positive")
    truth, estimate = values[:, 1], values[:, 3]
    error = estimate - truth
    return dict(
        measurements=len(rows),
        bias_m=float(error.mean()),
        mae_m=float(np.abs(error).mean()),
        median_absolute_error_m=float(np.median(np.abs(error))),
        rmse_m=float(np.sqrt(np.mean(error**2))),
        mape_percent=float(100 * np.mean(np.abs(error) / truth)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.csv.open()))
    overall = summarize(rows)
    camera = yaml.safe_load(args.camera.read_text())
    if not camera.get("calibrated"):
        raise ValueError("Supply the actually calibrated camera configuration")
    groups = {}
    for low, high in ((0, 2), (2, 5), (5, 10), (10, float("inf"))):
        subset = [r for r in rows if low <= float(r["true_optical_depth_m"]) < high]
        if subset:
            groups[f"{low}-{high}m"] = summarize(subset)
    report = dict(
        overall=overall,
        by_reference_depth=groups,
        input_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        camera_sha256=hashlib.sha256(args.camera.read_bytes()).hexdigest(),
        note="Candidate-supplied physical references; provenance/measurements require review. Optical depth, not slant range.",
    )
    if args.output.exists():
        raise ValueError("Refuse to overwrite a measurement report")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
