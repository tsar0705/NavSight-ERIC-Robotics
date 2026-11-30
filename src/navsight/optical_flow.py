"""Sparse pyramidal LK inside tracked cone boxes, with forward/backward rejection.

Vectors are apparent source-image displacement per frame, including camera motion.
They do not establish independent cone motion or physical velocity.
"""

import cv2
import numpy as np


class SparseConeFlow:
    def __init__(self, max_points=30, min_points=8, fb_threshold=1.5):
        if max_points < 1 or not 0 <= min_points <= max_points or fb_threshold <= 0:
            raise ValueError("Invalid optical-flow configuration")
        self.max_points, self.min_points, self.fb_threshold = max_points, min_points, fb_threshold
        self.reset()

    def reset(self):
        self.previous = None
        self.points = {}

    def _features(self, gray, box):
        h, w = gray.shape
        x1, y1, x2, y2 = map(int, box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 5 or y2 - y1 < 5:
            return np.empty((0, 1, 2), dtype=np.float32)
        mask = np.zeros_like(gray)
        mask[y1:y2, x1:x2] = 255
        points = cv2.goodFeaturesToTrack(
            gray, maxCorners=self.max_points, qualityLevel=0.01, minDistance=4, mask=mask, blockSize=5
        )
        return points if points is not None else np.empty((0, 1, 2), dtype=np.float32)

    def update(self, image, detections):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("Optical flow requires a uint8 gray/BGR image")
        if self.previous is not None and self.previous.shape != gray.shape:
            self.reset()
        vectors = []
        next_points = {}
        for d in detections:
            key = d.get("track_id")
            if d["class_id"] != 0 or key is None:
                continue
            p0 = self.points.get(key)
            reliable = np.empty((0, 1, 2), dtype=np.float32)
            if self.previous is not None and p0 is not None and len(p0):
                p1, forward, error = cv2.calcOpticalFlowPyrLK(
                    self.previous,
                    gray,
                    p0,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                )
                if p1 is not None:
                    pback, back, _ = cv2.calcOpticalFlowPyrLK(
                        gray, self.previous, p1, None, winSize=(21, 21), maxLevel=3
                    )
                    if pback is not None:
                        fb = np.linalg.norm(pback.reshape(-1, 2) - p0.reshape(-1, 2), axis=1)
                        p = p1.reshape(-1, 2)
                        x1, y1, x2, y2 = d["bbox_xyxy"]
                        valid = (
                            (forward.ravel() == 1)
                            & (back.ravel() == 1)
                            & np.isfinite(p).all(axis=1)
                            & (fb <= self.fb_threshold)
                        )
                        valid &= (
                            (error.ravel() < 40)
                            & (p[:, 0] >= x1)
                            & (p[:, 0] <= x2)
                            & (p[:, 1] >= y1)
                            & (p[:, 1] <= y2)
                        )
                        reliable = p1[valid].reshape(-1, 1, 2)
                        for a, b, e in zip(p0.reshape(-1, 2)[valid], p[valid], fb[valid]):
                            vectors.append(
                                dict(
                                    track_id=key,
                                    from_xy=a.tolist(),
                                    to_xy=b.tolist(),
                                    displacement_px=(b - a).tolist(),
                                    forward_backward_error_px=float(e),
                                )
                            )
            next_points[key] = (
                self._features(gray, d["bbox_xyxy"])
                if len(reliable) < self.min_points
                else reliable[: self.max_points]
            )
        self.previous = gray.copy()
        self.points = next_points
        return vectors

    @staticmethod
    def draw(image, vectors):
        for v in vectors:
            a = tuple(np.rint(v["from_xy"]).astype(int))
            b = tuple(np.rint(v["to_xy"]).astype(int))
            cv2.arrowedLine(image, a, b, (0, 235, 235), 1, cv2.LINE_AA, tipLength=0.3)
        return image
