"""Versioned GPU/CPU training. Never overwrites the preserved v1 weights/results."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import yaml

from navsight.evaluation import detection_metrics

PROJECT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_data(config, native_cache=False, manifest=None):
    config = Path(config).resolve()
    data = yaml.safe_load(config.read_text())
    source = Path(data["path"])
    if not source.is_absolute():
        source = PROJECT / source
    if native_cache:
        identifier = sha(manifest)[:16] if manifest else hashlib.sha256(str(source).encode()).hexdigest()[:16]
        cache = Path.home() / ".cache/navsight/datasets" / identifier
        ready = cache / "copy_verified.json"
        if not ready.exists():
            for folder in ("images", "labels"):
                shutil.copytree(
                    source / folder,
                    cache / folder,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.cache"),
                )
            verified = 0
            if manifest:
                record = json.loads(Path(manifest).read_text())
                for item in record["records"]:
                    expected = item.get("image_sha256", item.get("sha256"))
                    image = cache / "images" / item["split"] / item["filename"]
                    if sha(image) != expected:
                        raise ValueError("Native dataset image hash mismatch")
                    if item.get("annotation_sha256"):
                        label = cache / "labels" / item["split"] / (Path(item["filename"]).stem + ".txt")
                        if sha(label) != item["annotation_sha256"]:
                            raise ValueError("Native annotation hash mismatch")
                    verified += 1
            ready.write_text(
                json.dumps(
                    dict(
                        source=str(source),
                        verified_images=verified,
                        manifest_sha256=sha(manifest) if manifest else None,
                    ),
                    indent=2,
                )
            )
        source = cache
    data["path"] = source.as_posix()
    runtime = PROJECT / "results/phase2/runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    target = runtime / (config.stem + ("_linux" if platform.system() == "Linux" else "_windows") + ".yaml")
    target.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(target)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="models/baseline_v1/best.pt")
    p.add_argument("--data", default="configs/phase2/dataset_v1.yaml")
    p.add_argument("--manifest", default="results/baseline_v1/dataset/manifest.json")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--freeze", type=int, default=10)
    p.add_argument("--lr0", type=float, default=0.0003)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--device", default="0")
    p.add_argument("--native-cache", action="store_true")
    a = p.parse_args()
    import torch
    from ultralytics import YOLO

    if a.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no GPU training claimed")
    data = resolve_data(a.data, a.native_cache, a.manifest)
    model = YOLO(a.model)
    initial_sha = sha(a.model)
    start = time.perf_counter()
    metrics = model.train(
        data=data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        freeze=a.freeze,
        lr0=a.lr0,
        device=a.device,
        amp=a.device != "cpu",
        workers=2 if platform.system() == "Linux" else 0,
        seed=42,
        deterministic=True,
        optimizer="AdamW",
        patience=a.patience,
        mosaic=0.5,
        close_mosaic=10,
        fliplr=0.3,
        degrees=3,
        perspective=0,
        cache=False,
        plots=True,
        warmup_epochs=2,
        warmup_bias_lr=0.001,
        project=str(PROJECT / "results/phase2/training"),
        name=a.name,
        exist_ok=False,
    )
    elapsed = time.perf_counter() - start
    run = Path(model.trainer.save_dir)
    output = PROJECT / "models/phase2/candidates" / (a.name + "_best.pt")
    if output.exists():
        raise ValueError("Refuse to overwrite a candidate checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run / "weights/best.pt", output)
    rows = list(csv.DictReader((run / "results.csv").open()))
    summary = detection_metrics(metrics)
    summary["selection_score"] = summary["map50_95"] + 0.15 * summary["recall"]
    report = dict(
        arguments=vars(a),
        completed_epochs=len(rows),
        training_duration_seconds=elapsed,
        initialization_sha256=initial_sha,
        checkpoint=output.relative_to(PROJECT).as_posix(),
        checkpoint_sha256=sha(output),
        dataset_manifest_sha256=sha(a.manifest),
        data_runtime=data,
        validation=summary,
        hardware=dict(
            os=platform.platform(),
            python=platform.python_version(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if a.device != "cpu" else None,
        ),
        checkpoint_rule="Best Ultralytics validation AP fitness within run; candidate selection compares validation AP50-95 + 0.15*macro recall",
    )
    (run / "experiment.json").write_text(json.dumps(report, indent=2))
    (run / "validation_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
