"""Rectified stereo arithmetic; callers must establish calibration/correspondence."""

import numpy as np


def stereo_depth(focal_px, baseline_m, disparity_px):
    disparity = np.asarray(disparity_px, dtype=float)
    if not np.isfinite(focal_px) or not np.isfinite(baseline_m) or min(focal_px, baseline_m) <= 0:
        raise ValueError("Finite positive focal length and baseline required")
    if not np.isfinite(disparity).all() or np.any(disparity <= 0):
        raise ValueError("Finite positive rectified disparity required")
    result = focal_px * baseline_m / disparity
    return float(result) if result.ndim == 0 else result
