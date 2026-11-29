import argparse
import json
from pathlib import Path
import csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--name", default="pytorch_test")
    a = p.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.model, task="detect").val(data="configs/dataset.yaml", split="test", device=a.device,
        imgsz=a.imgsz, batch=1, workers=0, plots=True, project="results/evaluation", name=a.name)
    precision, recall = float(m.box.mp), float(m.box.mr)
    report = dict(model=a.model, split="test", precision=precision, recall=recall,
        f1=2*precision*recall/(precision+recall) if precision+recall else 0,
        map50=float(m.box.map50), map50_95=float(m.box.map), speed_ms=m.speed,
        note="P/R at Ultralytics validation-selected operating point; F1 is harmonic mean of macro P/R")
    out = Path("results/evaluation")/a.name
    out.mkdir(parents=True, exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report, indent=2))
    with (out/"per_class_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id","class_name","precision","recall","map50","map50_95"])
        for idx, c in enumerate(m.box.ap_class_index):
            writer.writerow([int(c),m.names[int(c)], *map(float,m.box.class_result(idx))])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
