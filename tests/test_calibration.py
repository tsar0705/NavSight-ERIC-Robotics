"""Synthetic rendered board validates the OpenCV workflow, not physical camera accuracy."""

import cv2
import numpy as np

from navsight.calibration import calibrate


def test_synthetic_chessboard_workflow(tmp_path):
    texture = np.zeros((280, 400), dtype=np.uint8)
    for row in range(7):
        for col in range(10):
            texture[row * 40 : (row + 1) * 40, col * 40 : (col + 1) * 40] = 255 * ((row + col) % 2)
    matrix = np.array([[600.0, 0, 320], [0, 610.0, 240], [0, 0, 1]])
    outer = np.array([[0, 0, 0], [0.3, 0, 0], [0.3, 0.21, 0], [0, 0.21, 0]], dtype=np.float32)
    source = np.array([[0, 0], [400, 0], [400, 280], [0, 280]], dtype=np.float32)
    paths = []
    for i in range(12):
        rotation = np.array([-0.25 + (i % 4) * 0.15, -0.25 + (i // 4) * 0.22, 0.04 * (i % 3)], dtype=float)
        translation = np.array([-0.14 + 0.01 * (i % 3), -0.1, 0.65 + 0.04 * (i % 4)], dtype=float)
        target, _ = cv2.projectPoints(outer, rotation, translation, matrix, np.zeros(5))
        transform = cv2.getPerspectiveTransform(source, target.reshape(-1, 2))
        image = cv2.warpPerspective(texture, transform, (640, 480), borderValue=180)
        path = tmp_path / f"view_{i}.jpg"
        cv2.imwrite(str(path), image)
        paths.append(path)
    camera, report = calibrate(paths, 9, 6, 0.03)
    assert len(report["views"]) >= 8
    assert report["rms_reprojection_px"] < 1
    assert abs(camera.fx - 600) < 60
    assert abs(camera.fy - 610) < 60
