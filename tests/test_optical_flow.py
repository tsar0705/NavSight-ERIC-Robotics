import cv2
import numpy as np

from navsight.optical_flow import SparseConeFlow


def texture():
    image = np.zeros((120, 120, 3), np.uint8)
    rng = np.random.default_rng(42)
    image[20:90, 20:90] = rng.integers(0, 255, (70, 70, 3), dtype=np.uint8)
    return image


def detection(dx=0, dy=0):
    return [dict(class_id=0, track_id=7, bbox_xyxy=[15 + dx, 15 + dy, 95 + dx, 95 + dy])]


def test_known_translation_and_association():
    flow = SparseConeFlow()
    first = texture()
    assert flow.update(first, detection()) == []
    moved = cv2.warpAffine(first, np.float32([[1, 0, 3], [0, 1, 2]]), (120, 120))
    vectors = flow.update(moved, detection(3, 2))
    assert len(vectors) >= 8
    assert np.allclose(np.median([v["displacement_px"] for v in vectors], axis=0), [3, 2], atol=0.4)
    assert {v["track_id"] for v in vectors} == {7}


def test_stationary_and_lost_points():
    flow = SparseConeFlow()
    image = texture()
    flow.update(image, detection())
    vectors = flow.update(image, detection())
    assert vectors and max(np.linalg.norm(v["displacement_px"]) for v in vectors) < 0.05
    flow.update(np.zeros_like(image), [])
    assert not flow.points
    assert flow.update(image, detection()) == []


def test_blank_and_resolution_reset():
    flow = SparseConeFlow()
    assert flow.update(np.zeros((120, 120, 3), np.uint8), detection()) == []
    assert flow.update(np.zeros((60, 60, 3), np.uint8), []) == []
    assert flow.previous.shape == (60, 60)
