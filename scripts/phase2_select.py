"""Seal candidate selection using common validation results before test evaluation."""

import argparse
import json
import shutil
from pathlib import Path

from phase2_train import sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialization-only", action="store_true")
    args = parser.parse_args()
    candidates = ["b_highres_frozen", "c_highres_unfrozen"]
    if args.initialization_only:
        scores = {}
        for name in candidates:
            report = json.loads(Path(f"results/phase2/training/{name}/experiment.json").read_text())
            scores[name] = report["validation"]["selection_score"]
        print(f"models/phase2/candidates/{max(scores, key=scores.get)}_best.pt")
        return
    candidates.extend(["d_expanded", "baseline"])
    records = {}
    for name in candidates:
        metrics = json.loads(Path(f"results/phase2/evaluation/{name}_v2val/metrics.json").read_text())
        path = (
            "models/baseline_v1/best.pt" if name == "baseline" else f"models/phase2/candidates/{name}_best.pt"
        )
        records[name] = dict(
            path=path, sha256=sha(path), metrics=metrics, score=metrics["map50_95"] + 0.15 * metrics["recall"]
        )
    selected = max(records, key=lambda n: records[n]["score"])
    out = Path("results/phase2/selection.json")
    if out.exists():
        raise ValueError("Selection already sealed")
    target = Path("models/phase2/best.pt")
    if target.exists():
        raise ValueError("Selected checkpoint exists")
    shutil.copy2(records[selected]["path"], target)
    out.write_text(
        json.dumps(
            dict(
                selected=selected,
                rule="Common v2 validation AP50-95 + 0.15*macro recall",
                test_used=False,
                candidates=records,
                checkpoint_sha256=sha(target),
            ),
            indent=2,
        )
    )
    print(selected)


if __name__ == "__main__":
    main()
