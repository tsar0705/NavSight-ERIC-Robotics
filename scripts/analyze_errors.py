"""Fixed operating-point held-out analysis, with auditable IoU matching."""

import json
from collections import Counter
from pathlib import Path

import cv2
import torch

from navsight import NAMES
from navsight.detector import Detector


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0


def main():
    torch.set_num_threads(4)
    detector = Detector("models/best.pt", conf=0.25)
    out = Path("results/evaluation/error_examples")
    out.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    records = []
    saved = Counter()
    for path in sorted(Path("data/processed/images/test").glob("*.jpg")):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        truth = []
        for line in (Path("data/processed/labels/test") / (path.stem + ".txt")).read_text().splitlines():
            cls, x, y, w, h = map(float, line.split())
            truth.append(
                dict(
                    class_id=int(cls),
                    bbox=[
                        (x - w / 2) * width,
                        (y - h / 2) * height,
                        (x + w / 2) * width,
                        (y + h / 2) * height,
                    ],
                )
            )
        predictions = sorted(detector.predict(image), key=lambda d: -d["confidence"])
        matched = set()
        false = []
        for d in predictions:
            choices = [
                (iou(d["bbox_xyxy"], g["bbox"]), i)
                for i, g in enumerate(truth)
                if i not in matched and g["class_id"] == d["class_id"]
            ]
            overlap, index = max(choices, default=(0, -1))
            if overlap >= 0.5:
                matched.add(index)
            else:
                false.append(d)
        missed = [g for i, g in enumerate(truth) if i not in matched]
        wrong = sum(
            any(iou(d["bbox_xyxy"], g["bbox"]) >= 0.5 and d["class_id"] != g["class_id"] for g in missed)
            for d in false
        )
        counts = dict(
            tp=len(matched),
            fp=len(false),
            fn=len(missed),
            wrong_class_overlap=wrong,
            small_gt=sum(g["bbox"][3] - g["bbox"][1] < 32 for g in truth),
            small_fn=sum(g["bbox"][3] - g["bbox"][1] < 32 for g in missed),
        )
        totals.update(counts)
        records.append(dict(image=path.name, **counts, predictions=predictions, ground_truth=truth))
        category = "missed" if missed else "false_positive" if false else "correct"
        if path.name.startswith("bdd100k") and saved[category] < 2:
            canvas = image.copy()
            for g in truth:
                x1, y1, x2, y2 = map(int, g["bbox"])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 210, 40), 2)
                cv2.putText(
                    canvas, "GT " + NAMES[g["class_id"]], (x1, max(16, y1 - 4)), 0, 0.5, (40, 210, 40), 1
                )
            for d in predictions:
                x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (20, 80, 240), 2)
                cv2.putText(
                    canvas,
                    f"pred {d['class_name']} {d['confidence']:.2f}",
                    (x1, min(height - 4, y2 + 16)),
                    0,
                    0.5,
                    (20, 80, 240),
                    1,
                )
            cv2.imwrite(str(out / f"{category}_{saved[category]}.jpg"), canvas)
            saved[category] += 1
    report = dict(
        confidence=0.25,
        iou=0.5,
        matching="descending-confidence greedy, same-class IoU >= .5",
        totals=dict(totals),
        images=records,
    )
    Path("results/evaluation/error_analysis.json").write_text(json.dumps(report, indent=2))
    Path("results/evaluation/error_analysis.md").write_text(
        "# Held-out error analysis\n\nFixed confidence 0.25 and IoU 0.5; greedy matching.\n\n"
        + "\n".join(f"- {key}: {value}" for key, value in totals.items())
        + "\n\nSmall means original-source box height <32 pixels; this is not COCO AP-small. "
        "Source-specific label omissions can inflate apparent false positives. Green boxes are source labels; "
        "red boxes are actual model predictions. BDD-only examples are selected deterministically, including misses.\n"
    )
    print(json.dumps(dict(totals), indent=2))


if __name__ == "__main__":
    main()
