import pytest

from navsight.distance_estimator import Camera, estimate, ground_depth, reference_focal

C = Camera(800, 800, 640, 360, 1280, 720, True)
P = dict(height_m=0.5, width_m=0.25, measured=True, method="height")


def test_depth_and_range():
    r = estimate([540, 260, 640, 460], C, P)
    assert r["depth_m"] == 2
    assert r["range_m"] > r["depth_m"]
    assert r["distance_status"] == "valid"


def test_resize_invariance():
    box = [540, 260, 640, 460]
    assert estimate(box, C, P)["depth_m"] == estimate([x / 2 for x in box], C.scaled(640, 360), P)["depth_m"]


@pytest.mark.parametrize(
    "box", [[1, 1, 1, 2], [-1, 2, 30, 40], [0, 0, 1400, 700], [1, 1, float("nan"), 4], [2, 2, 3, 3]]
)
def test_invalid(box):
    assert estimate(box, C, P)["depth_m"] is None


def test_width_and_combined():
    assert estimate([540, 260, 640, 460], C, {**P, "method": "width"})["depth_m"] == 2
    assert estimate([540, 260, 640, 460], C, {**P, "method": "combined"})["depth_m"] == 2


def test_monotonic_and_unknown():
    assert estimate([100, 100, 200, 200], C, P)["depth_m"] > estimate([100, 100, 200, 300], C, P)["depth_m"]
    assert estimate([100, 100, 200, 200], C, {})["depth_m"] is None


def test_assumptions_and_occlusion():
    assert estimate([10, 10, 100, 100], C, {**P, "measured": False})["distance_status"] == "approximate"
    assert estimate([10, 10, 100, 100], C, P, occluded=True)["distance_status"] == "unreliable"
    assert estimate([0, 10, 100, 100], C, P)["distance_status"] == "unreliable"


def test_calibration_formulas():
    assert reference_focal(200, 2, 0.5) == 800
    assert Camera.from_fov(1280, 720, 90, 90).fx == pytest.approx(640)
    with pytest.raises(ValueError):
        reference_focal(0, 2, 0.5)
    with pytest.raises(ValueError):
        Camera.from_fov(1280, 720, 180, 90)


def test_ground():
    assert ground_depth(640, 520, C, 1, 0) == pytest.approx(5)
    assert ground_depth(640, 300, C, 1, 0) is None


def test_uncertainty():
    r = estimate([540, 260, 640, 460], C, P)
    assert r["sensitivity_interval_m"][0] < 2 < r["sensitivity_interval_m"][1]


@pytest.mark.parametrize("f", [0, -1, float("nan"), float("inf")])
def test_bad_intrinsics(f):
    with pytest.raises(ValueError):
        Camera(f, 800, 640, 360, 1280, 720)
