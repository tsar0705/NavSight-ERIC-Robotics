import json
import time
from pathlib import Path

import cv2

from navsight.distance_estimator import estimate
from navsight.visualization import annotate


class Pipeline:
    def __init__(self, detector, camera, dimensions, *, tracker=None, optical_flow=None, homography=None):
        self.detector, self.camera, self.dimensions = detector, camera, dimensions
        self.tracker, self.optical_flow, self.homography = tracker, optical_flow, homography
        if optical_flow is not None and tracker is None:
            raise ValueError("Cone optical flow requires tracking IDs")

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
        if self.tracker is not None:
            self.tracker.update(detections, frame_id)
        vectors = self.optical_flow.update(image, detections) if self.optical_flow is not None else []
        visual = annotate(image, detections)
        if self.optical_flow is not None:
            self.optical_flow.draw(visual, vectors)
            cv2.putText(
                visual,
                "LK: apparent pixel motion (includes camera motion)",
                (10, max(50, image.shape[0] - 38)),
                0,
                0.4,
                (0, 235, 235),
                1,
                cv2.LINE_AA,
            )
        mapping = None
        if self.homography is not None:
            mapper = self.homography.at_resolution(image.shape[1], image.shape[0])
            visual, mapping = mapper.compose(visual, image, detections)
        elapsed = time.perf_counter() - start
        caption = (
            f"NavSight | {Path(getattr(self.detector, 'model_path', 'detector')).name} | "
            f"{getattr(self.detector, 'options', {}).get('device', 'test')} | "
            f"{len(detections)} objects | process {1 / max(elapsed, 1e-9):.1f} FPS"
        )
        cv2.rectangle(visual, (0, 0), (image.shape[1], 32), (22, 25, 30), -1)
        cv2.putText(visual, caption, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
        record = dict(
            frame_id=frame_id,
            timestamp_seconds=timestamp_seconds,
            processing_seconds=elapsed,
            detections=detections,
        )
        if self.optical_flow is not None:
            record["optical_flow"] = dict(
                units="source_pixels_per_frame",
                interpretation="apparent motion including ego-motion",
                vectors=vectors,
            )
        if mapping is not None:
            record["homography"] = mapping
        return visual, record

    def run(self, source, output, show=False):
        if self.tracker is not None:
            self.tracker.reset()
        if self.optical_flow is not None:
            self.optical_flow.reset()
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
                    # MP4/YUV encoders may silently crop odd dimensions. Pad only the output canvas.
                    bottom, right = visual.shape[0] % 2, visual.shape[1] % 2
                    if bottom or right:
                        visual = cv2.copyMakeBorder(
                            visual, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=(22, 25, 30)
                        )
                    record["video_padding_right_bottom"] = [right, bottom]
                    record["encoded_frame_size"] = [visual.shape[1], visual.shape[0]]
                    if writer is None:
                        writer = cv2.VideoWriter(
                            str(out / "prediction.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (visual.shape[1], visual.shape[0]),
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
