from kitchenguard.food_container_region import (
    FoodContainerRegionManager,
    bounding_box_iou,
)
from kitchenguard.tracker import TrackedDetection
from kitchenguard.types import BoundingBox, Detection


def tracked(
    track_id: int,
    box: tuple[int, int, int, int],
    *,
    label: str = "food_container",
    confidence: float = 0.8,
    association_status: str = "matched",
) -> TrackedDetection:
    assert association_status in ("new", "matched", "ambiguous")
    return TrackedDetection(
        track_id=track_id,
        detection=Detection(
            BoundingBox(*box),
            label=label,
            confidence=confidence,
            class_id=2 if label == "food_container" else 1,
        ),
        association_status=association_status,
    )


def test_bounding_box_iou_uses_half_open_geometry() -> None:
    left = BoundingBox(0, 0, 10, 10)
    right = BoundingBox(5, 0, 15, 10)

    assert bounding_box_iou(left, right) == 50 / 150


def test_region_must_stabilize_before_becoming_eligible() -> None:
    manager = FoodContainerRegionManager(minimum_presence_duration_s=0.25)
    first = manager.update((tracked(4, (10, 10, 50, 50)),), timestamp_s=0.0)
    stable = manager.update((tracked(4, (11, 10, 51, 50)),), timestamp_s=0.25)

    assert first.regions[0].stable is False
    assert stable.regions[0].stable is True
    assert stable.regions[0].box == BoundingBox(11, 10, 51, 50)


def test_duplicate_boxes_collapse_to_longest_established_track() -> None:
    manager = FoodContainerRegionManager(
        duplicate_iou_threshold=0.9,
        minimum_presence_duration_s=0.0,
    )
    first = manager.update((tracked(1, (10, 10, 110, 110)),), timestamp_s=0.0)
    duplicate = manager.update(
        (
            tracked(1, (11, 10, 111, 110), confidence=0.4),
            tracked(9, (10, 10, 110, 110), confidence=0.99),
        ),
        timestamp_s=0.5,
    )

    assert len(duplicate.regions) == 1
    assert duplicate.regions[0].temporary_track_id == (
        first.regions[0].temporary_track_id
    )
    assert duplicate.regions[0].box == BoundingBox(11, 10, 111, 110)
    assert duplicate.regions[0].source_track_ids == (1, 9)


def test_spatially_distinct_containers_remain_independent() -> None:
    manager = FoodContainerRegionManager(minimum_presence_duration_s=0.0)
    update = manager.update(
        (
            tracked(1, (10, 10, 50, 50)),
            tracked(2, (100, 10, 140, 50)),
            tracked(3, (5, 5, 20, 20), label="utensil"),
        ),
        timestamp_s=0.0,
    )

    assert len(update.regions) == 2
    assert {region.temporary_track_id for region in update.regions} == {1, 2}


def test_established_region_survives_grace_then_expires() -> None:
    manager = FoodContainerRegionManager(
        minimum_presence_duration_s=0.25,
        max_missing_duration_s=0.75,
    )
    manager.update((tracked(1, (10, 10, 50, 50)),), timestamp_s=0.0)
    live = manager.update((tracked(1, (10, 10, 50, 50)),), timestamp_s=0.25)
    missing = manager.update((), timestamp_s=0.9)
    expired = manager.update((), timestamp_s=1.01)

    assert live.regions[0].status == "live"
    assert missing.regions[0].status == "temporarily_missing"
    assert missing.regions[0].box == live.regions[0].box
    assert expired.regions == ()
    assert expired.lost_region_ids == (live.regions[0].temporary_track_id,)


def test_unstable_one_frame_false_detection_is_discarded_without_loss() -> None:
    manager = FoodContainerRegionManager(
        minimum_presence_duration_s=0.25,
        max_missing_duration_s=0.75,
    )
    manager.update((tracked(1, (10, 10, 50, 50)),), timestamp_s=0.0)
    missing = manager.update((), timestamp_s=0.1)

    assert missing.regions == ()
    assert missing.lost_region_ids == ()


def test_reacquired_region_keeps_identity_and_updates_box() -> None:
    manager = FoodContainerRegionManager(
        minimum_presence_duration_s=0.0,
        max_missing_duration_s=0.75,
    )
    first = manager.update((tracked(7, (10, 10, 50, 50)),), timestamp_s=0.0)
    manager.update((), timestamp_s=0.4)
    reacquired = manager.update(
        (tracked(7, (12, 10, 52, 50)),),
        timestamp_s=0.6,
    )

    assert reacquired.regions[0].temporary_track_id == (
        first.regions[0].temporary_track_id
    )
    assert reacquired.regions[0].status == "live"
    assert reacquired.regions[0].box == BoundingBox(12, 10, 52, 50)
