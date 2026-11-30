"""Rescore sealed subset from cached fixed-point predictions, without tuning."""

import json
from pathlib import Path

from phase2_operating_points import score


def main():
    subset = json.loads(Path("results/phase2/dataset/strict_recording_holdout.json").read_text())
    names = set(subset["filenames"])
    thresholds = json.loads(Path("results/phase2/operating_points/selected_val/metrics.json").read_text())[
        "thresholds"
    ]
    for source, size in (("selected_newtest", 640), ("baseline_newtest_320", 320)):
        rows = json.loads(Path(f"results/phase2/operating_points/{source}/predictions.json").read_text())
        rows = [r for r in rows if r["filename"] in names]
        assert len(rows) == 102
        report = dict(
            source_predictions=source,
            subset_policy=subset["policy"],
            input_images=len(rows),
            thresholds=thresholds,
            selected=score(rows, thresholds, size),
            fixed_025=score(rows, {str(c): 0.25 for c in range(3)}, size),
        )
        output = Path(f"results/phase2/operating_points/{source}_strict102")
        output.mkdir(parents=True, exist_ok=True)
        if (output / "metrics.json").exists():
            raise ValueError("Refuse to overwrite strict subset score")
        (output / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
