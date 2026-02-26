from kitchenguard.learned_tracker import (
    ClassAwareByteTracker,
    ClassAwareCentroidTracker,
)
from kitchenguard.types import BoundingBox, Detection


def detection(
    label: str,
    class_id: int,
    x: int,
    *,
    confidence: float = 0.9,
) -> Detection:
    return Detection(
        BoundingBox(x, 10, x + 20, 30),
        label=label,
        confidence=confidence,
        class_id=class_id,
    )


def test_centroid_tracker_never_matches_across_classes() -> None:
    tracker = ClassAwareCentroidTracker(max_distance_px=100)

    first = tracker.update(
        [detection("hand", 0, 10), detection("utensil", 1, 12)],
        frame_shape=(100, 100),
    )
    second = tracker.update(
        [detection("hand", 0, 13), detection("utensil", 1, 10)],
        frame_shape=(100, 100),
    )

    first_ids = {item.detection.label: item.track_id for item in first.tracked_detections}
    second_ids = {
        item.detection.label: item.track_id for item in second.tracked_detections
    }
    assert second_ids == first_ids


def test_bytetrack_requires_class_id() -> None:
    tracker = ClassAwareByteTracker()
    value = Detection(BoundingBox(10, 10, 30, 30), label="hand")

    try:
        tracker.update([value], frame_shape=(100, 100))
    except ValueError as error:
        assert "class_id" in str(error)
    else:
        raise AssertionError("Expected missing class_id to be rejected")


def test_bytetrack_keeps_a_stable_id_for_one_class() -> None:
    tracker = ClassAwareByteTracker()

    first = tracker.update(
        [detection("hand", 0, 10)],
        frame_shape=(100, 100),
    )
    second = tracker.update(
        [detection("hand", 0, 12)],
        frame_shape=(100, 100),
    )

    assert len(first.tracked_detections) == 1
    assert len(second.tracked_detections) == 1
    assert first.tracked_detections[0].track_id == second.tracked_detections[0].track_id


def test_bytetrack_isolates_classes_and_reports_loss_and_reentry() -> None:
    tracker = ClassAwareByteTracker()
    visible = [detection("hand", 0, 10), detection("utensil", 1, 10)]

    first = tracker.update(visible, frame_shape=(100, 100))
    missing = tracker.update([], frame_shape=(100, 100))
    returned = tracker.update(visible, frame_shape=(100, 100))

    first_ids = {
        item.detection.label: item.track_id for item in first.tracked_detections
    }
    returned_ids = {
        item.detection.label: item.track_id for item in returned.tracked_detections
    }
    assert len(set(first_ids.values())) == 2
    assert missing.lost_track_ids == tuple(sorted(first_ids.values()))
    assert returned_ids == first_ids
