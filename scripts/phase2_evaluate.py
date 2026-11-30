"""Named, matched-square evaluation into phase2; split defaults to validation."""

import argparse
import json
import platform

from phase2_train import PROJECT, resolve_data

from navsight.evaluation import detection_metrics

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="configs/phase2/dataset_v1.yaml")
    p.add_argument("--manifest", default="results/baseline_v1/dataset/manifest.json")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--half", action="store_true")
    p.add_argument("--native-cache", action="store_true")
    a = p.parse_args()
    from ultralytics import YOLO

    data = resolve_data(a.data, a.native_cache, a.manifest)
    out = PROJECT / "results/phase2/evaluation" / a.name
    if (out / "metrics.json").exists():
        raise ValueError("Evaluation already recorded; choose another name")
    metrics = YOLO(a.model, task="detect").val(
        data=data,
        split=a.split,
        imgsz=a.imgsz,
        device=a.device,
        quantize=16 if a.half else None,
        batch=1,
        workers=2 if platform.system() == "Linux" else 0,
        rect=False,
        plots=True,
        project=str(out.parent),
        name=out.name,
        exist_ok=True,
    )
    report = detection_metrics(metrics)
    report.update(arguments=vars(a), speed_ms=metrics.speed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
