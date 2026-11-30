from types import SimpleNamespace

import numpy as np
import pytest

from navsight.detector import Detector


def test_class_thresholds_preserve_lower_threshold_predictions(tmp_path, monkeypatch):
    import ultralytics

    options = {}

    def box(cls, confidence):
        return SimpleNamespace(
            cls=np.array(cls), conf=np.array(confidence), xyxy=np.array([[0.0, 0.0, 20.0, 30.0]])
        )

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, image, **kwargs):
            options.update(kwargs)
            return [
                SimpleNamespace(
                    names={0: "cone", 1: "barrier", 2: "stop_sign"},
                    boxes=[box(0, 0.15), box(1, 0.3), box(2, 0.4)],
                )
            ]

    monkeypatch.setattr(ultralytics, "YOLO", FakeModel)
    path = tmp_path / "fixture.pt"
    path.touch()
    detector = Detector(path, class_thresholds={"cone": 0.1, "2": 0.5})
    # numpy's ndarray has no cpu(); use a tiny tensor-like wrapper for coordinates.
    import torch

    old_predict = detector.model.predict

    def predict(*args, **kwargs):
        results = old_predict(*args, **kwargs)
        for b in results[0].boxes:
            b.xyxy = torch.tensor(b.xyxy)
        return results

    detector.model.predict = predict
    assert [d["class_id"] for d in detector.predict(np.zeros((40, 40, 3), np.uint8))] == [0, 1]
    assert options["conf"] == 0.1
    with pytest.raises(ValueError, match="thresholds"):
        Detector(path, class_thresholds={"unknown": 0.1})
