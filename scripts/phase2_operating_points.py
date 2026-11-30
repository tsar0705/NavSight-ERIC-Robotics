"""Validation-only threshold selection and fixed-threshold, size-stratified scoring.

AP remains the separate Ultralytics confidence-sweep evaluation. Matching here is
class-aware greedy confidence order at IoU >= 0.5, with one match per target.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from phase2_train import sha
from ultralytics import YOLO


def overlap(box, boxes):
    if len(boxes) == 0:
        return np.array([])
    area = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).prod(1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(1) - area
    return area / np.maximum(union, 1e-12)


def score(rows, thresholds, imgsz):
    totals = {str(c): dict(tp=0, fp=0, fn=0) for c in range(3)}
    sizes = {
        space: {name: dict(targets=0, matched=0) for name in ("<16", "16-31", "32-63", "64+")}
        for space in ("source", "model")
    }
    for row in rows:
        gt = np.array(row["targets"], dtype=float).reshape(-1, 5)
        matched = set()
        for pred in sorted(row["predictions"], key=lambda p: -p[5]):
            cls = int(pred[0])
            if pred[5] < thresholds[str(cls)]:
                continue
            candidates = [i for i, g in enumerate(gt) if int(g[0]) == cls and i not in matched]
            ious = overlap(np.array(pred[1:5]), gt[candidates, 1:5])
            if len(ious) and max(ious) >= 0.5:
                matched.add(candidates[int(np.argmax(ious))])
                totals[str(cls)]["tp"] += 1
            else:
                totals[str(cls)]["fp"] += 1
        for index, target in enumerate(gt):
            if index not in matched:
                totals[str(int(target[0]))]["fn"] += 1
            height = target[4] - target[2]
            for space, scale in (("source", 1), ("model", imgsz / max(row["width"], row["height"]))):
                value = height * scale
                name = "<16" if value < 16 else "16-31" if value < 32 else "32-63" if value < 64 else "64+"
                sizes[space][name]["targets"] += 1
                sizes[space][name]["matched"] += index in matched
    for counts in totals.values():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        counts.update(
            precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1)
        )
    for buckets in sizes.values():
        for bucket in buckets.values():
            bucket["recall"] = bucket["matched"] / max(bucket["targets"], 1)
    return dict(per_class=totals, size_recall=sizes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", default="results/phase2/dataset/manifest_v2.json")
    p.add_argument("--root", default="data/v2")
    p.add_argument("--split", choices=["val", "test", "historical_test"], default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--name", required=True)
    p.add_argument("--thresholds", type=Path)
    p.add_argument("--filenames-json", type=Path)
    a = p.parse_args()
    if a.split != "val" and not a.thresholds:
        p.error("Test thresholds must be fixed from validation")
    output = Path("results/phase2/operating_points") / a.name
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise ValueError("Refuse to overwrite recorded result")
    manifest = json.loads(Path(a.manifest).read_text())
    allowed = set(json.loads(a.filenames_json.read_text())["filenames"]) if a.filenames_json else None
    rows = []
    model = YOLO(a.model)
    for item in manifest["records"]:
        if item["split"] != a.split:
            continue
        if allowed is not None and item["filename"] not in allowed:
            continue
        width, height = item["width"], item["height"]
        targets = []
        # Match Ultralytics' float32 exact-label deduplication without changing source files.
        normalized = np.array(
            [line.split() for line in item["annotation_text"].splitlines() if line.strip()], dtype=np.float32
        ).reshape(-1, 5)
        normalized = np.unique(normalized, axis=0)
        for cls, x, y, w, h in normalized.astype(float).tolist():
            targets.append(
                [cls, (x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height]
            )
        result = model.predict(
            str(Path(a.root) / "images" / a.split / item["filename"]),
            imgsz=a.imgsz,
            conf=0.01,
            iou=0.7,
            device=a.device,
            rect=False,
            verbose=False,
        )[0]
        predictions = [
            [int(c), *box.tolist(), float(conf)]
            for box, c, conf in zip(result.boxes.xyxy.cpu(), result.boxes.cls.cpu(), result.boxes.conf.cpu())
        ]
        rows.append(
            dict(
                filename=item["filename"],
                width=width,
                height=height,
                targets=targets,
                predictions=predictions,
            )
        )
    (output / "predictions.json").write_text(json.dumps(rows))
    sweep = {}
    if a.thresholds:
        thresholds = {str(k): float(v) for k, v in yaml.safe_load(a.thresholds.read_text()).items()}
    else:
        thresholds = {}
        for value in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7):
            sweep[str(value)] = score(rows, {str(c): value for c in range(3)}, a.imgsz)["per_class"]
        for c in range(3):
            thresholds[str(c)] = float(max(sweep, key=lambda t: (sweep[t][str(c)]["f1"], float(t))))
        (output / "thresholds.yaml").write_text(yaml.safe_dump(thresholds))
    report = dict(
        arguments=vars(a)
        | {
            "thresholds": str(a.thresholds) if a.thresholds else None,
            "filenames_json": str(a.filenames_json) if a.filenames_json else None,
        },
        model_sha256=sha(a.model),
        manifest_sha256=sha(a.manifest),
        thresholds=thresholds,
        policy="Per-class validation F1 maximization; ties choose higher threshold; IoU 0.5",
        selected=score(rows, thresholds, a.imgsz),
        fixed_025=score(rows, {str(c): 0.25 for c in range(3)}, a.imgsz),
        sweep=sweep,
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
