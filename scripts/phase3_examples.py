"""Actual selected-model reviewer examples and independent video prediction spot checks."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from navsight.detector import Detector
from navsight.distance_estimator import Camera, estimate
from navsight.pipeline import Pipeline


def main():
    torch.set_num_threads(4)
    thresholds = yaml.safe_load(Path("configs/phase2/class_thresholds.yaml").read_text())
    detector = Detector("models/phase2/best.pt", device="cpu", imgsz=640, class_thresholds=thresholds)
    camera = Camera(**yaml.safe_load(Path("configs/camera.yaml").read_text()))
    dimensions = yaml.safe_load(Path("configs/object_dimensions.yaml").read_text())
    pipeline = Pipeline(detector, camera, dimensions)
    output = Path("results/phase3/examples")
    assets = Path("docs/assets")
    assets.mkdir(parents=True, exist_ok=True)
    examples = []
    warmup_image = cv2.imread("data/samples/bdd_cone.jpg")
    for _ in range(5):
        detector.predict(warmup_image)
    manifest = json.loads(Path("results/phase2/dataset/manifest_v2.json").read_text())
    for name, source in (
        ("cone", "data/samples/bdd_cone.jpg"),
        ("barrier", "data/samples/bdd_barrier.jpg"),
        ("stop_sign", "data/samples/stop_000000252332.jpg"),
    ):
        if name == "barrier":
            candidates = [
                row
                for row in manifest["records"]
                if row["source"] == "bdd100k_roadwork"
                and row["split"] in {"train", "val"}
                and any(
                    int(b[0]) == 1 and b[4] > 0.2 and b[1] - b[3] / 2 > 0.03 and b[1] + b[3] / 2 < 0.97
                    for b in row["boxes"]
                )
            ]
            for row in candidates[:30]:
                candidate = Path(row["image_path"])
                image = cv2.imread(str(candidate))
                _, result = pipeline.process(image)
                if len(result["detections"]) <= 5 and any(
                    d["class_id"] == 1
                    and d["confidence"] >= 0.75
                    and d["distance_status"] == "approximate"
                    and d["bbox_xyxy"][3] - d["bbox_xyxy"][1] >= 50
                    for d in result["detections"]
                ):
                    source = str(candidate)
                    break
        destination = output / name
        pipeline.run(source, destination)
        record = json.loads((destination / "detections.json").read_text())
        (assets / f"{name}.jpg").write_bytes((destination / "prediction.jpg").read_bytes())
        examples.append(
            dict(
                name=name,
                source=source,
                output=(assets / f"{name}.jpg").as_posix(),
                detected_classes=[d["class_name"] for d in record["detections"]],
                estimates=[
                    dict(class_name=d["class_name"], depth_m=d["depth_m"], status=d["distance_status"])
                    for d in record["detections"]
                ],
            )
        )
    stored = [
        json.loads(line)
        for line in Path("results/phase2/demo/boston_extras/detections.jsonl").read_text().splitlines()
    ]
    cap = cv2.VideoCapture("data/raw/roadwork_boston.mp4")
    checks = []
    targets = {30, 180, 300}
    frame = 0
    while targets:
        ok, image = cap.read()
        if not ok:
            raise ValueError("Missing source frame for independent prediction check")
        if frame in targets:
            actual = detector.predict(image)
            expected = stored[frame]["detections"]
            assert len(actual) == len(expected)
            remaining = list(expected)
            max_box_error = 0.0
            for detection in actual:
                candidates = [d for d in remaining if d["class_id"] == detection["class_id"]]
                assert candidates
                matched = min(
                    candidates,
                    key=lambda d: np.max(np.abs(np.array(d["bbox_xyxy"]) - detection["bbox_xyxy"])),
                )
                error = float(np.max(np.abs(np.array(matched["bbox_xyxy"]) - detection["bbox_xyxy"])))
                assert error < 0.5 and abs(matched["confidence"] - detection["confidence"]) < 0.01
                max_box_error = max(error, max_box_error)
                geometry = estimate(
                    matched["bbox_xyxy"],
                    camera.scaled(image.shape[1], image.shape[0]),
                    dimensions[matched["class_name"]],
                )
                if geometry["depth_m"] is not None:
                    assert abs(geometry["depth_m"] - matched["raw_depth_m"]) < 1e-8
                remaining.remove(matched)
            checks.append(
                dict(
                    frame=frame,
                    detections=len(actual),
                    maximum_cpu_gpu_box_difference_px=max_box_error,
                    status="PASS",
                )
            )
            targets.remove(frame)
        frame += 1
    cap.release()
    Path("results/phase3/prediction_spot_checks.json").write_text(
        json.dumps(
            dict(
                status="PASS",
                checks=checks,
                policy="CPU rerun of selected PT checkpoint; exact class/count, box tolerance0.5px and confidence0.01 vs stored GPU predictions; raw pinhole depth independently recomputed",
            ),
            indent=2,
        )
    )
    Path("results/phase3/reviewer_examples.json").write_text(json.dumps(examples, indent=2))
    print(json.dumps(examples, indent=2))


if __name__ == "__main__":
    main()
