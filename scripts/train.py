"""Real pretrained transfer learning; entry point guarded for Windows multiprocessing."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="configs/dataset.yaml")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--name", default="finetune")
    p.add_argument("--freeze", type=int, default=10, help="Freeze first N layers; 0 unfreezes backbone")
    a = p.parse_args()
    from ultralytics import YOLO

    from navsight.config import dataset_path

    model = YOLO(a.model)
    start = time.perf_counter()
    model.train(
        data=dataset_path(a.data),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=0,
        seed=42,
        deterministic=True,
        patience=8,
        pretrained=True,
        project=str(Path("results/training").resolve()),
        name=a.name,
        exist_ok=False,
        optimizer="AdamW",
        lr0=0.001,
        mosaic=0.5,
        close_mosaic=5,
        fliplr=0.3,
        degrees=3,
        perspective=0.0,
        cache=False,
        plots=True,
        freeze=a.freeze,
    )
    duration = time.perf_counter() - start
    run = Path(model.trainer.save_dir)
    best = run / "weights/best.pt"
    Path("models").mkdir(exist_ok=True)
    if a.name != "smoke":
        shutil.copy2(best, "models/best.pt")
    info = dict(
        command_args=vars(a),
        duration_seconds=duration,
        run=str(run),
        checkpoint=str(best),
        sha256=hashlib.sha256(best.read_bytes()).hexdigest(),
        selection="best validation fitness (Ultralytics)",
        seed=42,
        dataset_manifest_sha256=hashlib.sha256(
            Path("results/dataset/manifest.json").read_bytes()
        ).hexdigest(),
    )
    (run / "experiment.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
