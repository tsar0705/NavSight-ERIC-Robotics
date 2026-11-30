"""Validated planar projective mapping. Uncalibrated outputs are qualitative pixels."""

from dataclasses import dataclass

import cv2
import numpy as np


def _quadrilateral(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("Expected four finite 2D points in cyclic correspondence order")
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))
    if len(np.unique(p, axis=0)) != 4 or abs(area) < 1e-4 or not cv2.isContourConvex(p.astype(np.float32)):
        raise ValueError("Quadrilateral must be nondegenerate, convex and cyclically ordered")
    return p, area


@dataclass
class Homography:
    source_points: list
    destination_points: list
    output_width: int = 480
    output_height: int = 600
    source_width: int = 1280
    source_height: int = 720

    def __post_init__(self):
        source, a = _quadrilateral(self.source_points)
        destination, b = _quadrilateral(self.destination_points)
        if a * b <= 0:
            raise ValueError("Source and destination winding must agree; verify point correspondence")
        if min(self.output_width, self.output_height, self.source_width, self.source_height) <= 0:
            raise ValueError("Image dimensions must be positive")
        self.matrix = cv2.getPerspectiveTransform(source.astype(np.float32), destination.astype(np.float32))
        if (
            not np.isfinite(self.matrix).all()
            or np.linalg.matrix_rank(self.matrix) < 3
            or np.linalg.cond(self.matrix) > 1e12
        ):
            raise ValueError("Degenerate or ill-conditioned homography")

    def at_resolution(self, width, height):
        if width == self.source_width and height == self.source_height:
            return self
        points = np.asarray(self.source_points) * np.array(
            [width / self.source_width, height / self.source_height]
        )
        return Homography(
            points.tolist(), self.destination_points, self.output_width, self.output_height, width, height
        )

    def transform_points(self, points):
        p = np.asarray(points, dtype=np.float64)
        if p.size == 0:
            return np.empty((0, 2), dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError("Expected finite Nx2 point array")
        homogeneous = np.column_stack([p, np.ones(len(p))]) @ self.matrix.T
        if np.any(np.abs(homogeneous[:, 2]) < 1e-8):
            raise ValueError("Point projects to the homography horizon")
        return homogeneous[:, :2] / homogeneous[:, 2:]

    def warp(self, image):
        return cv2.warpPerspective(image, self.matrix, (self.output_width, self.output_height))

    def compose(self, annotated, image, detections):
        bird = self.warp(image)
        points = []
        for d in detections:
            if d["class_id"] not in (0, 1):
                continue  # Elevated sign faces are not ground-contact measurements.
            x1, _, x2, y2 = d["bbox_xyxy"]
            try:
                x, y = self.transform_points([[(x1 + x2) / 2, y2]])[0]
            except ValueError:
                continue
            inside = 0 <= x < self.output_width and 0 <= y < self.output_height
            points.append(
                dict(
                    track_id=d.get("track_id"),
                    class_name=d["class_name"],
                    source_xy=[(x1 + x2) / 2, y2],
                    birdseye_xy=[float(x), float(y)],
                    in_output_bounds=bool(inside),
                )
            )
            if inside:
                cv2.circle(bird, (int(x), int(y)), 5, (40, 200, 255), -1)
        cv2.rectangle(bird, (0, 0), (self.output_width, 56), (22, 25, 30), -1)
        cv2.putText(bird, "Qualitative bird's-eye", (8, 22), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bird, "not metric; ground points only", (8, 44), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        h = annotated.shape[0]
        bird = cv2.resize(bird, (round(self.output_width * h / self.output_height), h))
        return np.concatenate([annotated, bird], axis=1), dict(
            metric=False, units="birdseye_pixels", ground_contact_points=points
        )
