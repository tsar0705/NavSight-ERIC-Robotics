"""Real model integration tests; missing weights are explicitly unavailable, never fabricated."""

from pathlib import Path

import cv2
import pytest

from navsight.detector import Detector


@pytest.mark.parametrize("model", ["models/best.pt", "models/best.onnx"])
def test_real_backend(model):
    if not Path(model).exists():
        pytest.skip(f"Actual fine-tuned model not available: {model}")
    import torch

    torch.set_num_threads(4)
    sample = next(Path("data/samples").glob("*.jpg"), None)
    if sample is None:
        pytest.skip("Redistributable source sample not yet packaged")
    image = cv2.imread(str(sample))
    detections = Detector(model, conf=0.01).predict(image)
    assert detections, "No detections at low threshold on the packaged positive scene"
    for d in detections:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        assert 0 <= x1 < x2 <= image.shape[1]
        assert 0 <= y1 < y2 <= image.shape[0]
        assert d["class_id"] in (0, 1, 2)
        assert 0 <= d["confidence"] <= 1


def test_missing_model():
    with pytest.raises(FileNotFoundError, match="Model not found"):
        Detector("models/does_not_exist.pt")
