import numpy as np

from navsight.distance_estimator import Camera
from navsight.pipeline import Pipeline


class FakeDetector:
    def predict(self, image):
        return [dict(class_id=0, class_name="cone", confidence=0.9, bbox_xyxy=[10, 10, 40, 60])]


def test_pipeline_json(tmp_path):
    import json

    p = Pipeline(FakeDetector(), Camera(100, 100, 50, 50, 100, 100), {"cone": {"height_m": 0.5}})
    image, result = p.process(np.zeros((100, 100, 3), np.uint8), 12, 0.4)
    assert result["frame_id"] == 12
    assert result["detections"][0]["depth_m"] == 1
    assert image.any()
    json.dumps(result, allow_nan=False)


def test_calibration_rejects_no_views():
    import pytest

    from navsight.calibration import calibrate

    with pytest.raises(ValueError, match="usable views"):
        calibrate([], 9, 6, 0.025)
