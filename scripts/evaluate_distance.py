"""Validate synthetic pinhole arithmetic or evaluate candidate-measured physical data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from navsight.distance_estimator import Camera, estimate


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--csv",
        type=Path,
        help="CSV with actual_m,predicted_m,class_name; measured physical ground truth only",
    )
    a = p.parse_args()
    out = Path("results/distance")
    out.mkdir(parents=True, exist_ok=True)
    if a.csv:
        records = list(csv.DictReader(a.csv.open()))
        for r in records:
            r["actual_m"], r["predicted_m"] = float(r["actual_m"]), float(r["predicted_m"])
        if not records or any(
            not np.isfinite(r["actual_m"])
            or not np.isfinite(r["predicted_m"])
            or min(r["actual_m"], r["predicted_m"]) <= 0
            for r in records
        ):
            raise ValueError("Require finite, positive physical measurements")
        kind = "candidate_supplied_physical_measurements_not_independently_verified"
    else:
        records = []
        camera = Camera(800, 800, 640, 360, 1280, 720, True)
        for height in (0.3, 0.5, 0.75, 0.9):
            for depth in (1.5, 2, 3, 5, 8, 12, 20, 30):
                pixels = camera.fy * height / depth
                r = estimate(
                    [620, 360 - pixels / 2, 660, 360 + pixels / 2],
                    camera,
                    dict(height_m=height, method="height", measured=True),
                )
                records.append(
                    dict(actual_m=depth, predicted_m=r["depth_m"], class_name="synthetic", height_m=height)
                )
        kind = "synthetic_arithmetic_only_not_real_world_accuracy"
    actual = np.array([r["actual_m"] for r in records])
    predicted = np.array([r["predicted_m"] for r in records])
    error = predicted - actual
    report = dict(
        validation_type=kind,
        samples=len(records),
        mae_m=float(np.abs(error).mean()),
        rmse_m=float(np.sqrt(np.square(error).mean())),
        mape_percent=float((np.abs(error) / actual).mean() * 100),
        physical_validation="not executed" if not a.csv else "candidate supplied",
    )
    name = "physical" if a.csv else "synthetic"
    (out / (name + "_metrics.json")).write_text(json.dumps(report, indent=2))
    (out / (name + "_records.json")).write_text(json.dumps(records, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
