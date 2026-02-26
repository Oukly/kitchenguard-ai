"""Class-aware tracker adapters for learned object detections."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Protocol

import numpy as np

from kitchenguard.tracker import CentroidTracker, TrackedDetection, TrackerUpdate
from kitchenguard.types import BoundingBox, Detection


class LearnedObjectTracker(Protocol):
    def update(
        self,
        detections: list[Detection],
        *,
        frame_shape: tuple[int, int],
    ) -> TrackerUpdate:
        """Update one frame, where frame_shape is `(height, width)`."""
        ...


class ClassAwareCentroidTracker:
    """Run one existing centroid tracker per class to prevent cross-class matches."""

    def __init__(
        self,
        *,
        max_distance_px: float = 50.0,
        max_missing_frames: int = 5,
        ambiguity_margin_px: float = 5.0,
    ) -> None:
        self._tracker_args = {
            "max_distance_px": max_distance_px,
            "max_missing_frames": max_missing_frames,
            "ambiguity_margin_px": ambiguity_margin_px,
        }
        self._trackers: dict[str, CentroidTracker] = {}
        self._global_ids: dict[tuple[str, int], int] = {}
        self._next_global_id = 1

    def _global_id(self, label: str, local_id: int) -> int:
        key = (label, local_id)
        if key not in self._global_ids:
            self._global_ids[key] = self._next_global_id
            self._next_global_id += 1
        return self._global_ids[key]

    def update(
        self,
        detections: list[Detection],
        *,
        frame_shape: tuple[int, int],
    ) -> TrackerUpdate:
        del frame_shape
        by_label: dict[str, list[Detection]] = {}
        for detection in detections:
            by_label.setdefault(detection.label, []).append(detection)
        labels = sorted(set(self._trackers) | set(by_label))
        tracked: list[TrackedDetection] = []
        lost: list[int] = []
        ambiguous: list[int] = []
        for label in labels:
            tracker = self._trackers.setdefault(label, CentroidTracker(**self._tracker_args))
            update = tracker.update(by_label.get(label, []))
            for item in update.tracked_detections:
                tracked.append(
                    TrackedDetection(
                        track_id=self._global_id(label, item.track_id),
                        detection=item.detection,
                        association_status=item.association_status,
                    )
                )
            lost.extend(self._global_id(label, value) for value in update.lost_track_ids)
            ambiguous.extend(
                self._global_id(label, value) for value in update.ambiguous_track_ids
            )
        return TrackerUpdate(
            tracked_detections=tuple(sorted(tracked, key=lambda item: item.track_id)),
            lost_track_ids=tuple(sorted(lost)),
            ambiguous_track_ids=tuple(sorted(ambiguous)),
        )


@dataclass(frozen=True, slots=True)
class ByteTrackConfig:
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("track_high_thresh", self.track_high_thresh),
            ("track_low_thresh", self.track_low_thresh),
            ("new_track_thresh", self.new_track_thresh),
            ("match_thresh", self.match_thresh),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if self.track_low_thresh > self.track_high_thresh:
            raise ValueError("track_low_thresh must not exceed track_high_thresh")
        if self.track_buffer < 0:
            raise ValueError("track_buffer must be non-negative")


class ClassAwareByteTracker:
    """Pinned Ultralytics ByteTrack, isolated per class."""

    def __init__(self, config: ByteTrackConfig | None = None) -> None:
        self.config = config or ByteTrackConfig()
        self._trackers: dict[int, object] = {}
        self._global_ids: dict[tuple[int, int], int] = {}
        self._active_ids: set[int] = set()
        self._next_global_id = 1

    def _new_tracker(self) -> object:
        from ultralytics.trackers.byte_tracker import BYTETracker

        return BYTETracker(
            SimpleNamespace(
                track_high_thresh=self.config.track_high_thresh,
                track_low_thresh=self.config.track_low_thresh,
                new_track_thresh=self.config.new_track_thresh,
                track_buffer=self.config.track_buffer,
                match_thresh=self.config.match_thresh,
                fuse_score=self.config.fuse_score,
            )
        )

    def _global_id(self, class_id: int, local_id: int) -> int:
        key = (class_id, local_id)
        if key not in self._global_ids:
            self._global_ids[key] = self._next_global_id
            self._next_global_id += 1
        return self._global_ids[key]

    def update(
        self,
        detections: list[Detection],
        *,
        frame_shape: tuple[int, int],
    ) -> TrackerUpdate:
        from ultralytics.engine.results import Boxes

        by_class: dict[int, list[Detection]] = {}
        for detection in detections:
            if detection.class_id is None:
                raise ValueError("ByteTrack requires class_id on every detection")
            by_class.setdefault(detection.class_id, []).append(detection)
        class_ids = sorted(set(self._trackers) | set(by_class))
        tracked: list[TrackedDetection] = []
        current_ids: set[int] = set()
        known_before = set(self._global_ids)
        for class_id in class_ids:
            tracker = self._trackers.get(class_id)
            if tracker is None:
                tracker = self._new_tracker()
                self._trackers[class_id] = tracker
            class_detections = by_class.get(class_id, [])
            rows = np.asarray(
                [
                    [
                        detection.box.x_min,
                        detection.box.y_min,
                        detection.box.x_max,
                        detection.box.y_max,
                        detection.confidence,
                        class_id,
                    ]
                    for detection in class_detections
                ],
                dtype=np.float32,
            )
            if rows.size == 0:
                rows = np.empty((0, 6), dtype=np.float32)
            output = tracker.update(Boxes(rows, frame_shape))  # type: ignore[attr-defined]
            for row in output:
                x_min, y_min, x_max, y_max, local_track_id, score, _, _ = row.tolist()
                local_id = int(local_track_id)
                global_id = self._global_id(class_id, local_id)
                current_ids.add(global_id)
                label = next(
                    (
                        detection.label
                        for detection in class_detections
                        if detection.class_id == class_id
                    ),
                    str(class_id),
                )
                integer_x_min = max(0, min(int(np.floor(x_min)), frame_shape[1] - 1))
                integer_y_min = max(0, min(int(np.floor(y_min)), frame_shape[0] - 1))
                integer_x_max = max(0, min(int(np.ceil(x_max)), frame_shape[1]))
                integer_y_max = max(0, min(int(np.ceil(y_max)), frame_shape[0]))
                if integer_x_max <= integer_x_min or integer_y_max <= integer_y_min:
                    continue
                detection = Detection(
                    box=BoundingBox(
                        integer_x_min,
                        integer_y_min,
                        integer_x_max,
                        integer_y_max,
                    ),
                    label=label,
                    confidence=float(score),
                    class_id=class_id,
                )
                tracked.append(
                    TrackedDetection(
                        track_id=global_id,
                        detection=detection,
                        association_status=(
                            "matched" if (class_id, local_id) in known_before else "new"
                        ),
                    )
                )
        lost = self._active_ids - current_ids
        self._active_ids = current_ids
        return TrackerUpdate(
            tracked_detections=tuple(sorted(tracked, key=lambda item: item.track_id)),
            lost_track_ids=tuple(sorted(lost)),
            ambiguous_track_ids=(),
        )


def create_learned_tracker(name: str) -> LearnedObjectTracker:
    if name == "bytetrack":
        return ClassAwareByteTracker()
    if name == "centroid":
        return ClassAwareCentroidTracker()
    raise ValueError(f"Unsupported learned tracker: {name}")
