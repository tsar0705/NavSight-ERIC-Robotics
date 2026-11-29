import hashlib
import json
from pathlib import Path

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
    Path("models/model_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
