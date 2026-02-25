from pathlib import Path

from kitchenguard.synthetic_fixture import FRAME_COUNT, generate_fixture
from kitchenguard.tracker import CentroidTracker, render_tracking_video
from kitchenguard.types import BoundingBox, Detection


def detection_at(x: int, y: int, *, half_size: int = 5) -> Detection:
    return Detection(
        BoundingBox(
            x_min=x - half_size,
            y_min=y - half_size,
            x_max=x + half_size,
            y_max=y + half_size,
        )
    )


def test_nearby_detections_keep_stable_temporary_id() -> None:
    tracker = CentroidTracker(max_distance_px=20.0)

    ids = [
        tracker.update([detection_at(x, 100)]).tracked_detections[0].track_id
        for x in (100, 105, 110, 116)
    ]

    assert ids == [1, 1, 1, 1]


def test_track_expires_after_configured_missing_frames() -> None:
    tracker = CentroidTracker(max_missing_frames=2)
    tracker.update([detection_at(100, 100)])

    first_missing = tracker.update([])
    second_missing = tracker.update([])
    expired = tracker.update([])

    assert first_missing.lost_track_ids == ()
    assert second_missing.lost_track_ids == ()
    assert expired.lost_track_ids == (1,)
    assert tracker.active_track_ids == ()


def test_far_detection_receives_new_temporary_id() -> None:
    tracker = CentroidTracker(max_distance_px=20.0)
    first = tracker.update([detection_at(100, 100)])

    second = tracker.update([detection_at(200, 100)])

    assert first.tracked_detections[0].track_id == 1
    assert second.tracked_detections[0].track_id == 2
    assert second.tracked_detections[0].association_status == "new"


def test_equal_candidate_distances_are_reported_as_ambiguous() -> None:
    tracker = CentroidTracker(max_distance_px=30.0, ambiguity_margin_px=2.0)
    initial = tracker.update([detection_at(100, 100), detection_at(120, 100)])
    assert [tracked.track_id for tracked in initial.tracked_detections] == [1, 2]

    ambiguous = tracker.update([detection_at(110, 100)])

    assert ambiguous.ambiguous_track_ids == (1, 2)
    assert ambiguous.tracked_detections[0].track_id == 3
    assert ambiguous.tracked_detections[0].association_status == "ambiguous"
    assert tracker.active_track_ids == (3,)


def test_fixture_keeps_one_temporary_id(tmp_path: Path) -> None:
    input_path = tmp_path / "fixture.mp4"
    output_path = tmp_path / "tracks.mp4"
    generate_fixture(input_path)

    report = render_tracking_video(input_path, output_path)

    assert report.frame_count == FRAME_COUNT
    assert report.unique_track_ids == (1,)
    assert report.ambiguous_associations == 0
    assert report.lost_tracks == 0
    assert output_path.stat().st_size > 0
