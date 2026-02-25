"""Anonymous temporary centroid tracker with explicit ambiguity handling."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.detector import HSVColorDetector
from kitchenguard.types import BoundingBox, Centroid, Detection

type AssociationStatus = Literal["new", "matched", "ambiguous"]


@dataclass(frozen=True, slots=True)
class TrackedDetection:
    """One frame-level detection with an anonymous, temporary integer ID."""

    track_id: int
    detection: Detection
    association_status: AssociationStatus

    @property
    def box(self) -> BoundingBox:
        return self.detection.box

    @property
    def centroid(self) -> Centroid:
        return self.detection.box.centroid


@dataclass(frozen=True, slots=True)
class TrackerUpdate:
    """Observable results and lifecycle changes from one tracker frame."""

    tracked_detections: tuple[TrackedDetection, ...]
    lost_track_ids: tuple[int, ...]
    ambiguous_track_ids: tuple[int, ...]


@dataclass(slots=True)
class _Track:
    track_id: int
    detection: Detection
    missing_frames: int = 0

    @property
    def centroid(self) -> Centroid:
        return self.detection.box.centroid


@dataclass(frozen=True, slots=True)
class TrackingVideoReport:
    input_path: Path
    output_path: Path
    frame_count: int
    fps: float
    width: int
    height: int
    unique_track_ids: tuple[int, ...]
    ambiguous_associations: int
    lost_tracks: int


class CentroidTracker:
    """Associate detections by centroid distance without permanent identity."""

    def __init__(
        self,
        *,
        max_distance_px: float = 50.0,
        max_missing_frames: int = 5,
        ambiguity_margin_px: float = 5.0,
    ) -> None:
        if max_distance_px <= 0:
            raise ValueError("max_distance_px must be positive")
        if max_missing_frames < 0:
            raise ValueError("max_missing_frames must be non-negative")
        if ambiguity_margin_px < 0:
            raise ValueError("ambiguity_margin_px must be non-negative")

        self.max_distance_px = max_distance_px
        self.max_missing_frames = max_missing_frames
        self.ambiguity_margin_px = ambiguity_margin_px
        self._next_track_id = 1
        self._tracks: dict[int, _Track] = {}

    @property
    def active_track_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._tracks))

    @staticmethod
    def _distance(left: Centroid, right: Centroid) -> float:
        return math.hypot(left[0] - right[0], left[1] - right[1])

    def _create_track(
        self,
        detection: Detection,
        association_status: AssociationStatus,
    ) -> TrackedDetection:
        track_id = self._next_track_id
        self._next_track_id += 1
        self._tracks[track_id] = _Track(track_id=track_id, detection=detection)
        return TrackedDetection(
            track_id=track_id,
            detection=detection,
            association_status=association_status,
        )

    def update(self, detections: list[Detection]) -> TrackerUpdate:
        """Associate one frame of detections and update track lifecycles."""
        if not self._tracks:
            tracked = tuple(self._create_track(detection, "new") for detection in detections)
            return TrackerUpdate(tracked, (), ())

        distances: dict[tuple[int, int], float] = {}
        for track_id, track in self._tracks.items():
            for detection_index, detection in enumerate(detections):
                distance = self._distance(track.centroid, detection.box.centroid)
                if distance <= self.max_distance_px:
                    distances[(track_id, detection_index)] = distance

        ambiguous_track_ids: set[int] = set()
        ambiguous_detection_indices: set[int] = set()

        for detection_index in range(len(detections)):
            candidates = sorted(
                (
                    (distance, track_id)
                    for (track_id, candidate_index), distance in distances.items()
                    if candidate_index == detection_index
                ),
                key=lambda item: (item[0], item[1]),
            )
            if len(candidates) >= 2:
                best_distance = candidates[0][0]
                if candidates[1][0] - best_distance <= self.ambiguity_margin_px:
                    ambiguous_detection_indices.add(detection_index)
                    ambiguous_track_ids.update(
                        track_id
                        for distance, track_id in candidates
                        if distance - best_distance <= self.ambiguity_margin_px
                    )

        for track_id in self._tracks:
            candidates = sorted(
                (
                    (distance, detection_index)
                    for (candidate_track_id, detection_index), distance in distances.items()
                    if candidate_track_id == track_id
                ),
                key=lambda item: (item[0], item[1]),
            )
            if len(candidates) >= 2:
                best_distance = candidates[0][0]
                if candidates[1][0] - best_distance <= self.ambiguity_margin_px:
                    ambiguous_track_ids.add(track_id)
                    ambiguous_detection_indices.update(
                        detection_index
                        for distance, detection_index in candidates
                        if distance - best_distance <= self.ambiguity_margin_px
                    )

        for track_id in ambiguous_track_ids:
            self._tracks.pop(track_id, None)

        candidate_pairs = sorted(
            (
                (distance, track_id, detection_index)
                for (track_id, detection_index), distance in distances.items()
                if track_id not in ambiguous_track_ids
                and detection_index not in ambiguous_detection_indices
            ),
            key=lambda item: (item[0], item[1], item[2]),
        )

        matched_track_ids: set[int] = set()
        matched_detection_indices: set[int] = set()
        tracked_by_detection: dict[int, TrackedDetection] = {}

        for _distance, track_id, detection_index in candidate_pairs:
            if track_id in matched_track_ids or detection_index in matched_detection_indices:
                continue
            track = self._tracks.get(track_id)
            if track is None:
                continue
            detection = detections[detection_index]
            track.detection = detection
            track.missing_frames = 0
            matched_track_ids.add(track_id)
            matched_detection_indices.add(detection_index)
            tracked_by_detection[detection_index] = TrackedDetection(
                track_id=track_id,
                detection=detection,
                association_status="matched",
            )

        lost_track_ids: list[int] = []
        for track_id, track in tuple(self._tracks.items()):
            if track_id in matched_track_ids:
                continue
            track.missing_frames += 1
            if track.missing_frames > self.max_missing_frames:
                lost_track_ids.append(track_id)
                del self._tracks[track_id]

        for detection_index, detection in enumerate(detections):
            if detection_index in tracked_by_detection:
                continue
            status: AssociationStatus = (
                "ambiguous" if detection_index in ambiguous_detection_indices else "new"
            )
            tracked_by_detection[detection_index] = self._create_track(detection, status)

        tracked = tuple(
            tracked_by_detection[index] for index in sorted(tracked_by_detection)
        )
        return TrackerUpdate(
            tracked_detections=tracked,
            lost_track_ids=tuple(sorted(lost_track_ids)),
            ambiguous_track_ids=tuple(sorted(ambiguous_track_ids)),
        )


def draw_tracks(
    frame: NDArray[np.uint8],
    tracked_detections: tuple[TrackedDetection, ...],
) -> NDArray[np.uint8]:
    """Return a frame copy annotated with temporary track IDs."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR frame with shape (H, W, 3)")

    annotated = frame.copy()
    for tracked in tracked_detections:
        box = tracked.box
        color = (0, 0, 255) if tracked.association_status == "ambiguous" else (255, 255, 0)
        cv2.rectangle(
            annotated,
            (box.x_min, box.y_min),
            (box.x_max - 1, box.y_max - 1),
            color,
            2,
        )
        cv2.putText(
            annotated,
            f"track {tracked.track_id} | {tracked.association_status}",
            (box.x_min, max(box.y_min - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


def render_tracking_video(
    input_path: Path,
    output_path: Path,
    *,
    detector: HSVColorDetector | None = None,
    tracker: CentroidTracker | None = None,
) -> TrackingVideoReport:
    """Detect, track, annotate, and summarize one recorded video."""
    active_detector = detector or HSVColorDetector()
    active_tracker = tracker or CentroidTracker()
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    writer: cv2.VideoWriter | None = None
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError(
                f"Input video reported invalid metadata: fps={fps}, size={width}x{height}"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter.fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open MP4V video writer for: {output_path}")

        frame_count = 0
        observed_track_ids: set[int] = set()
        ambiguous_associations = 0
        lost_tracks = 0

        while True:
            readable, frame = capture.read()
            if not readable:
                break
            typed_frame = cast("NDArray[np.uint8]", frame)
            update = active_tracker.update(active_detector.detect(typed_frame))
            observed_track_ids.update(
                tracked.track_id for tracked in update.tracked_detections
            )
            ambiguous_associations += len(update.ambiguous_track_ids)
            ambiguous_associations += sum(
                tracked.association_status == "ambiguous"
                for tracked in update.tracked_detections
            )
            lost_tracks += len(update.lost_track_ids)
            writer.write(draw_tracks(typed_frame, update.tracked_detections))
            frame_count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raise RuntimeError(f"Input video contained no readable frames: {input_path}")

    return TrackingVideoReport(
        input_path=input_path,
        output_path=output_path,
        frame_count=frame_count,
        fps=fps,
        width=width,
        height=height,
        unique_track_ids=tuple(sorted(observed_track_ids)),
        ambiguous_associations=ambiguous_associations,
        lost_tracks=lost_tracks,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input recorded video")
    parser.add_argument("--output", type=Path, required=True, help="Tracked MP4 output")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = render_tracking_video(args.input, args.output)
    print(
        "tracking_overlay"
        f" input={report.input_path}"
        f" output={report.output_path}"
        f" frames={report.frame_count}"
        f" fps={report.fps:.1f}"
        f" size={report.width}x{report.height}"
        f" unique_track_ids={list(report.unique_track_ids)}"
        f" ambiguous={report.ambiguous_associations}"
        f" lost={report.lost_tracks}"
    )


if __name__ == "__main__":
    main()
