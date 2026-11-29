"""OpenCV chessboard calibration with physical square dimensions in metres."""

from pathlib import Path

import cv2
import numpy as np

from navsight.distance_estimator import Camera


def calibrate(images, columns, rows, square_m):
    if min(columns, rows) < 3 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError("Use at least 3x3 inner corners and a positive measured square size")
    template = np.zeros((columns * rows, 3), np.float32)
    template[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_m
    world, pixels, used, size = [], [], [], None
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unreadable calibration image {path}")
        current = (image.shape[1], image.shape[0])
        if size is not None and current != size:
            raise ValueError("Calibration images must have identical dimensions")
        size = current
        ok, corners = cv2.findChessboardCorners(image, (columns, rows))
        if ok:
            corners = cv2.cornerSubPix(
                image,
                corners,
                (11, 11),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
            )
            world.append(template.copy())
            pixels.append(corners)
            used.append(str(Path(path).name))
    if len(used) < 8:
        raise ValueError(f"Only {len(used)} usable views; collect >=8 varied chessboard views")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(world, pixels, size, None, None)
    camera = Camera(
        float(matrix[0, 0]),
        float(matrix[1, 1]),
        float(matrix[0, 2]),
        float(matrix[1, 2]),
        *size,
        calibrated=True,
    )
    return camera, dict(rms_reprojection_px=float(rms), distortion=distortion.ravel().tolist(), views=used)
