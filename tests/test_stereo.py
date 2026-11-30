import numpy as np
import pytest

from navsight.stereo import stereo_depth


def test_known_rectified_projection_and_sensitivity():
    depths = np.array([1.0, 2.0, 5.0, 10.0])
    d = 800 * 0.12 / depths
    assert np.allclose(stereo_depth(800, 0.12, d), depths)
    assert abs(stereo_depth(800, 0.12, 5) - stereo_depth(800, 0.12, 6)) > abs(
        stereo_depth(800, 0.12, 50) - stereo_depth(800, 0.12, 51)
    )


def test_nonphysical_geometry_is_rejected():
    with pytest.raises(ValueError):
        stereo_depth(800, 0.12, [0, 10])
    with pytest.raises(ValueError):
        stereo_depth(0, 0.12, 10)
    with pytest.raises(ValueError):
        stereo_depth(800, 0.12, float("nan"))
