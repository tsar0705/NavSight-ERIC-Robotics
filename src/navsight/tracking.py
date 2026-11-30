"""Conservative class-gated IoU association; ambiguous matches start new identities."""

import math
from dataclasses import dataclass

from navsight.temporal_filter import DistanceEMA


def box_iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    class_id: int
    bbox: list
    last_seen: int


class IoUTracker:
    def __init__(self, iou_threshold=0.2, max_age=15, alpha=0.35, ambiguity_margin=0.05):
        if not 0 < iou_threshold <= 1 or max_age < 1 or not 0 <= ambiguity_margin < 1:
            raise ValueError("Invalid tracker configuration")
        self.threshold, self.max_age, self.ambiguity = iou_threshold, max_age, ambiguity_margin
        self.filter = DistanceEMA(alpha)
        self.reset()

    def reset(self):
        self.tracks = {}
        self.next_id = 1
        self.last_frame = -1
        self.filter.reset()

    def update(self, detections, frame_id):
        if frame_id <= self.last_frame:
            self.reset()
        self.last_frame = frame_id
        self.tracks = {k: t for k, t in self.tracks.items() if frame_id - t.last_seen <= self.max_age}
        pairs = []
        for i, d in enumerate(detections):
            box = d["bbox_xyxy"]
            if (
                len(box) != 4
                or not all(math.isfinite(x) for x in box)
                or box[2] <= box[0]
                or box[3] <= box[1]
            ):
                raise ValueError("Tracker received invalid box")
            for key, t in self.tracks.items():
                overlap = box_iou(box, t.bbox) if t.class_id == d["class_id"] else 0
                if overlap >= self.threshold:
                    pairs.append((overlap, i, key))
        ambiguous_d, ambiguous_t = set(), set()
        for axis, keys in [(1, range(len(detections))), (2, list(self.tracks))]:
            for key in keys:
                scores = sorted((p[0] for p in pairs if p[axis] == key), reverse=True)
                if len(scores) > 1 and scores[0] - scores[1] < self.ambiguity:
                    (ambiguous_d if axis == 1 else ambiguous_t).add(key)
        assigned = {}
        used = set()
        for _, i, key in sorted(pairs, reverse=True):
            if i not in assigned and key not in used and i not in ambiguous_d and key not in ambiguous_t:
                assigned[i] = key
                used.add(key)
        for i, d in enumerate(detections):
            key = assigned.get(i)
            if key is None:
                key = self.next_id
                self.next_id += 1
                status = "ambiguous_new" if i in ambiguous_d else "new"
            else:
                status = "matched"
            self.tracks[key] = Track(key, d["class_id"], list(d["bbox_xyxy"]), frame_id)
            d["track_id"], d["track_status"] = key, status
            d["raw_depth_m"] = d.get("depth_m")
            d["smoothed_depth_m"] = self.filter.update(
                key, d.get("depth_m"), frame_id, valid=d.get("distance_status") in ("valid", "approximate")
            )
        self.filter.retain(set(self.tracks))
        return detections
