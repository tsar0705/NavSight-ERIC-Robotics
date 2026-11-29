import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--name", default="pytorch_test")
    p.add_argument("--half", action="store_true")
    a = p.parse_args()
    from ultralytics import YOLO

    from navsight.config import dataset_path

    m = YOLO(a.model, task="detect").val(
        data=dataset_path(),
        split="test",
        device=a.device,
        imgsz=a.imgsz,
        batch=1,
        workers=0,
        plots=True,
        quantize=16 if a.half else None,
        project=str(Path("results/evaluation").resolve()),
        name=a.name,
        exist_ok=True,
        rect=False,
    )
    precision, recall = float(m.box.mp), float(m.box.mr)
    report = dict(
        model=a.model,
        split="test",
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / (precision + recall) if precision + recall else 0,
        map50=float(m.box.map50),
        map50_95=float(m.box.map),
        speed_ms=m.speed,
        note="P/R at Ultralytics evaluation's smoothed mean-F1 operating point on this split; F1 is harmonic mean of macro P/R. Fixed operating threshold is analyzed separately.",
    )
    out = Path("results/evaluation") / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    with (out / "per_class_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "precision", "recall", "map50", "map50_95"])
        for idx, c in enumerate(m.box.ap_class_index):
            writer.writerow([int(c), m.names[int(c)], *map(float, m.box.class_result(idx))])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
