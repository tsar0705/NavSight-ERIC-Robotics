import pytest

from navsight.temporal_filter import DistanceEMA
from navsight.tracking import IoUTracker


def d(box=(10, 10, 30, 60), cls=0, z=2, status="approximate"):
    return dict(class_id=cls, bbox_xyxy=list(box), depth_m=z, distance_status=status)


def test_ids_class_gating_and_per_object_smoothing():
    tracker = IoUTracker(alpha=0.5)
    first = tracker.update([d(), d((70, 10, 90, 60), z=10)], 0)
    ids = [r["track_id"] for r in first]
    second = tracker.update([d((11, 10, 31, 60), z=4), d((71, 10, 91, 60), z=8)], 1)
    assert [r["track_id"] for r in second] == ids
    assert [r["smoothed_depth_m"] for r in second] == [3, 9]
    assert tracker.update([d((11, 10, 31, 60), cls=1)], 2)[0]["track_id"] not in ids


def test_expiration_gap_and_invalid_measurement():
    tracker = IoUTracker(max_age=2)
    first = tracker.update([d()], 0)[0]
    assert tracker.update([], 1) == []
    fresh = tracker.update([d(z=4)], 2)[0]
    assert fresh["track_id"] == first["track_id"] and fresh["smoothed_depth_m"] == 4
    rejected = tracker.update([d(z=9, status="unreliable")], 3)[0]
    assert rejected["smoothed_depth_m"] is None and rejected["raw_depth_m"] == 9
    tracker.update([], 6)
    assert not tracker.tracks and not tracker.filter.states


def test_ambiguous_assignment_does_not_mix_tracks():
    tracker = IoUTracker()
    old = tracker.update([d(z=2), d(z=10)], 0)
    new = tracker.update([d(z=5)], 1)[0]
    assert new["track_id"] not in [r["track_id"] for r in old]
    assert new["track_status"] == "ambiguous_new" and new["smoothed_depth_m"] == 5


def test_ema_rejects_invalid_and_resets_after_gap():
    f = DistanceEMA(0.5)
    assert f.update(1, 2, 0) == 2
    assert f.update(1, 4, 1) == 3
    assert f.update(1, float("nan"), 2) is None
    assert f.update(1, 10, 3) == 10
    assert f.update(1, 20, 6) == 20
    with pytest.raises(ValueError):
        DistanceEMA(0)
