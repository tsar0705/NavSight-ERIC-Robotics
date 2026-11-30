import numpy as np
import pytest

from navsight.distance_estimator import Camera
from navsight.homography import Homography
from navsight.optical_flow import SparseConeFlow
from navsight.pipeline import Pipeline
from navsight.tracking import IoUTracker


class Detector:
    model_path = "synthetic-test.pt"

    def predict(self, image):
        return [dict(class_id=0, class_name="cone", confidence=0.9, bbox_xyxy=[20, 20, 60, 90])]


@pytest.mark.parametrize("bird_width, encoded_width", [(100, 200), (101, 202)])
def test_pipeline_optional_features_and_video_writer_shape(tmp_path, bird_width, encoded_width):
    import json

    import cv2

    source = tmp_path / "synthetic_input.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (100, 100))
    rng = np.random.default_rng(7)
    for _ in range(3):
        writer.write(rng.integers(0, 255, (100, 100, 3), dtype=np.uint8))
    writer.release()
    homography = Homography(
        [[0, 0], [100, 0], [100, 100], [0, 100]],
        [[0, 0], [100, 0], [100, 100], [0, 100]],
        bird_width,
        100,
        100,
        100,
    )
    pipeline = Pipeline(
        Detector(),
        Camera(100, 100, 50, 50, 100, 100),
        {"cone": {"height_m": 0.5}},
        tracker=IoUTracker(),
        optical_flow=SparseConeFlow(),
        homography=homography,
    )
    pipeline.run(source, tmp_path / "output")
    records = [json.loads(s) for s in (tmp_path / "output/detections.jsonl").read_text().splitlines()]
    assert len(records) == 3 and len({r["detections"][0]["track_id"] for r in records}) == 1
    cap = cv2.VideoCapture(str(tmp_path / "output/prediction.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == encoded_width
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    cap.release()
    assert all(r["homography"]["metric"] is False for r in records)
    assert all(r["video_padding_right_bottom"] == [bird_width % 2, 0] for r in records)
