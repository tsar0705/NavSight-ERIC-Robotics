import json
import time
from pathlib import Path

import cv2

from navsight.distance_estimator import estimate
from navsight.visualization import annotate


class Pipeline:
    def __init__(self, detector, camera, dimensions):
        self.detector, self.camera, self.dimensions = detector, camera, dimensions

    def process(self, image, frame_id=0, timestamp_seconds=0.0):
        start = time.perf_counter()
        camera = self.camera.scaled(image.shape[1], image.shape[0])
        if camera.distortion:
            import numpy as np

            matrix = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]], dtype=float)
            image = cv2.undistort(image, matrix, np.asarray(camera.distortion, dtype=float))
        detections = self.detector.predict(image)
        for d in detections:
            d.update(estimate(d["bbox_xyxy"], camera, self.dimensions.get(d["class_name"], {})))
            d["track_id"] = None
        visual = annotate(image, detections)
        elapsed = time.perf_counter() - start
        caption = (
            f"NavSight | {Path(getattr(self.detector, 'model_path', 'detector')).name} | "
            f"{len(detections)} objects | process {1 / max(elapsed, 1e-9):.1f} FPS"
        )
        cv2.rectangle(visual, (0, 0), (visual.shape[1], 32), (22, 25, 30), -1)
        cv2.putText(visual, caption, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
        return visual, dict(
            frame_id=frame_id,
            timestamp_seconds=timestamp_seconds,
            processing_seconds=elapsed,
            detections=detections,
        )

    def run(self, source, output, show=False):
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        image = None if str(source).isdigit() else cv2.imread(str(source))
        if image is not None:
            visual, record = self.process(image)
            if not cv2.imwrite(str(out / "prediction.jpg"), visual):
                raise OSError("Could not write prediction image")
            (out / "detections.json").write_text(
                json.dumps(record, indent=2, allow_nan=False), encoding="utf-8"
            )
            return
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
        live = str(source).isdigit()
        started = time.perf_counter()
        writer = None
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open image/video/camera: {source}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 0 < fps < 240 else 30
            with (out / "detections.jsonl").open("w", encoding="utf-8") as stream:
                frame_id = 0
                while True:
                    ok, image = cap.read()
                    if not ok:
                        break
                    timestamp = (
                        time.perf_counter() - started if live else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    )
                    visual, record = self.process(image, frame_id, timestamp)
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(out / "prediction.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (image.shape[1], image.shape[0]),
                        )
                        if not writer.isOpened():
                            raise OSError("Could not open video writer")
                    writer.write(visual)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    frame_id += 1
                    if show:
                        cv2.imshow("NavSight", visual)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                if frame_id == 0:
                    raise ValueError("Source contains no decodable frames")
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()
