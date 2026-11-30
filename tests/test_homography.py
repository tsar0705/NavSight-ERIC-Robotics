import numpy as np
import pytest

from navsight.homography import Homography


def mapper():
    return Homography(
        [[0, 0], [100, 0], [100, 100], [0, 100]], [[0, 0], [200, 0], [200, 200], [0, 200]], 200, 200, 100, 100
    )


def test_known_mapping_and_resize():
    h = mapper()
    assert np.allclose(h.transform_points([[25, 30], [50, 50]]), [[50, 60], [100, 100]])
    assert np.allclose(h.at_resolution(200, 200).transform_points([[50, 60]]), [[50, 60]])
    assert h.warp(np.zeros((100, 100, 3), np.uint8)).shape == (200, 200, 3)


@pytest.mark.parametrize(
    "points",
    [
        [[0, 0], [0, 0], [100, 100], [0, 100]],
        [[0, 0], [25, 25], [50, 50], [100, 100]],
        [[0, 0], [100, 100], [100, 0], [0, 100]],
        [[0, 0], [100, 0], [float("nan"), 100], [0, 100]],
    ],
)
def test_invalid_quadrilateral(points):
    with pytest.raises(ValueError):
        Homography(points, [[0, 0], [100, 0], [100, 100], [0, 100]])


def test_opposite_winding_rejected():
    with pytest.raises(ValueError, match="winding"):
        Homography([[0, 0], [100, 0], [100, 100], [0, 100]], [[0, 0], [0, 100], [100, 100], [100, 0]])


def test_only_ground_supported_classes_are_projected():
    image = np.zeros((100, 100, 3), np.uint8)
    ds = [
        dict(class_id=c, class_name=n, bbox_xyxy=[10, 10, 30, 40], track_id=c + 1)
        for c, n in enumerate(["cone", "barrier", "stop_sign"])
    ]
    result, record = mapper().compose(image, image, ds)
    assert result.shape == (100, 200, 3)
    assert {p["class_name"] for p in record["ground_contact_points"]} == {"cone", "barrier"}
    assert record["metric"] is False
