import hashlib
import json
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":
    artifacts = []
    for p in sorted(Path("models").glob("*")):
        if p.suffix not in (".pt", ".onnx"):
            continue
        artifacts.append(
            dict(path=p.as_posix(), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        )
    manifest = dict(
        artifacts=artifacts,
        names={0: "cone", 1: "barrier", 2: "stop_sign"},
        input_size=[1, 3, 320, 320],
        pretrained="Ultralytics official yolo11n.pt (COCO)",
        license="AGPL-3.0, upstream obligations apply",
        experiments=[str(p) for p in Path("results/training").glob("finetune*/experiment.json")],
        distribution="Local submission ZIP; no externally hosted fine-tuned download verified",
    )
    trained = YOLO("models/best.pt").model
    manifest["trained_model_parameters_on_load"] = sum(p.numel() for p in trained.parameters())
    manifest["trained_names_on_load"] = trained.names
    manifest["runtime_dtype_on_load"] = str(next(trained.parameters()).dtype)
    initial = Path("yolo11n.pt")
    if initial.exists():
        pretrained = YOLO(str(initial)).model
        manifest["pretrained_artifact"] = dict(
            sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
            bytes=initial.stat().st_size,
            parameters=sum(p.numel() for p in pretrained.parameters()),
            original_names=pretrained.names,
            source="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt",
        )
    Path("models/model_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
