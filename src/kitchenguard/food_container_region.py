"""Dynamic monitored regions derived from tracked food-container boxes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from kitchenguard.tracker import TrackedDetection
from kitchenguard.types import BoundingBox, Point

type FoodContainerRegionStatus = Literal["live", "temporarily_missing", "ambiguous"]


@dataclass(frozen=True, slots=True)
class FoodContainerRegion:
    temporary_track_id: int
    box: BoundingBox
    status: FoodContainerRegionStatus
    stable: bool
    confidence: float
    source_track_ids: tuple[int, ...]

    @property
    def polygon(self) -> tuple[Point, ...]:
        return (
            (self.box.x_min, self.box.y_min),
            (self.box.x_max - 1, self.box.y_min),
            (self.box.x_max - 1, self.box.y_max - 1),
            (self.box.x_min, self.box.y_max - 1),
        )


@dataclass(frozen=True, slots=True)
class FoodContainerRegionUpdate:
    regions: tuple[FoodContainerRegion, ...]
    lost_region_ids: tuple[int, ...]


@dataclass(slots=True)
class _RegionState:
    temporary_track_id: int
    box: BoundingBox
    first_seen_s: float
    last_seen_s: float
    confidence: float
    source_track_ids: set[int] = field(default_factory=set)


def bounding_box_iou(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(
        0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min)
    )
    intersection_height = max(
        0, min(left.y_max, right.y_max) - max(left.y_min, right.y_min)
    )
    intersection = intersection_width * intersection_height
    union = left.width * left.height + right.width * right.height - intersection
    return intersection / union if union else 0.0


class FoodContainerRegionManager:
    """Deduplicate, stabilize, and retain tracked food-container regions."""

    def __init__(
        self,
        *,
        duplicate_iou_threshold: float = 0.9,
        minimum_presence_duration_s: float = 0.25,
        max_missing_duration_s: float = 0.75,
    ) -> None:
        if not 0.0 <= duplicate_iou_threshold <= 1.0:
            raise ValueError("duplicate_iou_threshold must be within [0, 1]")
        if minimum_presence_duration_s < 0:
            raise ValueError("minimum_presence_duration_s must be non-negative")
        if max_missing_duration_s < 0:
            raise ValueError("max_missing_duration_s must be non-negative")
        self.duplicate_iou_threshold = duplicate_iou_threshold
        self.minimum_presence_duration_s = minimum_presence_duration_s
        self.max_missing_duration_s = max_missing_duration_s
        self._states: dict[int, _RegionState] = {}
        self._source_first_seen_s: dict[int, float] = {}
        self._next_region_id = 1
        self._last_timestamp_s = -1.0

    def _clusters(
        self, tracked: list[TrackedDetection]
    ) -> list[list[TrackedDetection]]:
        parents = list(range(len(tracked)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parents[right_root] = left_root

        for left in range(len(tracked)):
            for right in range(left + 1, len(tracked)):
                if (
                    bounding_box_iou(tracked[left].box, tracked[right].box)
                    >= self.duplicate_iou_threshold
                ):
                    union(left, right)

        grouped: dict[int, list[TrackedDetection]] = {}
        for index, item in enumerate(tracked):
            grouped.setdefault(find(index), []).append(item)
        return list(grouped.values())

    def _representative(
        self, cluster: list[TrackedDetection], timestamp_s: float
    ) -> TrackedDetection:
        for item in cluster:
            self._source_first_seen_s.setdefault(item.track_id, timestamp_s)
        return min(
            cluster,
            key=lambda item: (
                -(timestamp_s - self._source_first_seen_s[item.track_id]),
                -item.detection.confidence,
                item.track_id,
            ),
        )

    def update(
        self,
        tracked_detections: tuple[TrackedDetection, ...],
        *,
        timestamp_s: float,
    ) -> FoodContainerRegionUpdate:
        if timestamp_s < 0:
            raise ValueError("timestamp_s must be non-negative")
        if timestamp_s < self._last_timestamp_s:
            raise ValueError("Region timestamps must be non-decreasing")
        self._last_timestamp_s = timestamp_s

        containers = [
            item
            for item in tracked_detections
            if item.detection.label == "food_container"
        ]
        current_region_ids: set[int] = set()
        regions: list[FoodContainerRegion] = []

        for cluster in self._clusters(containers):
            representative = self._representative(cluster, timestamp_s)
            source_ids = {item.track_id for item in cluster}
            matches = [
                state
                for state in self._states.values()
                if state.temporary_track_id not in current_region_ids
                and state.source_track_ids.intersection(source_ids)
            ]
            if not matches:
                matches = [
                    state
                    for state in self._states.values()
                    if state.temporary_track_id not in current_region_ids
                    and bounding_box_iou(state.box, representative.box)
                    >= self.duplicate_iou_threshold
                ]
            if matches:
                state = min(matches, key=lambda item: item.temporary_track_id)
                state.box = representative.box
                state.last_seen_s = timestamp_s
                state.confidence = representative.detection.confidence
                state.source_track_ids.update(source_ids)
            else:
                region_id = self._next_region_id
                self._next_region_id += 1
                state = _RegionState(
                    temporary_track_id=region_id,
                    box=representative.box,
                    first_seen_s=timestamp_s,
                    last_seen_s=timestamp_s,
                    confidence=representative.detection.confidence,
                    source_track_ids=set(source_ids),
                )
                self._states[region_id] = state

            current_region_ids.add(state.temporary_track_id)
            stable = (
                timestamp_s - state.first_seen_s
                >= self.minimum_presence_duration_s
            )
            status: FoodContainerRegionStatus = (
                "ambiguous"
                if any(item.association_status == "ambiguous" for item in cluster)
                else "live"
            )
            regions.append(
                FoodContainerRegion(
                    temporary_track_id=state.temporary_track_id,
                    box=state.box,
                    status=status,
                    stable=stable,
                    confidence=state.confidence,
                    source_track_ids=tuple(sorted(state.source_track_ids)),
                )
            )

        lost: list[int] = []
        for region_id, state in list(self._states.items()):
            if region_id in current_region_ids:
                continue
            stable = (
                state.last_seen_s - state.first_seen_s
                >= self.minimum_presence_duration_s
            )
            missing_duration_s = timestamp_s - state.last_seen_s
            if not stable:
                del self._states[region_id]
                continue
            if missing_duration_s > self.max_missing_duration_s:
                lost.append(region_id)
                del self._states[region_id]
                continue
            regions.append(
                FoodContainerRegion(
                    temporary_track_id=region_id,
                    box=state.box,
                    status="temporarily_missing",
                    stable=True,
                    confidence=state.confidence,
                    source_track_ids=tuple(sorted(state.source_track_ids)),
                )
            )

        return FoodContainerRegionUpdate(
            regions=tuple(sorted(regions, key=lambda item: item.temporary_track_id)),
            lost_region_ids=tuple(sorted(lost)),
        )
