"""Deterministic temporal state for neutral source-to-destination review events."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TextIO, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.detector import HSVColorDetector
from kitchenguard.tracker import CentroidTracker
from kitchenguard.zones import contains_point, load_zone_config

type EventStatus = Literal["review", "unclear"]
type ContinuityStatus = Literal["reliable", "ambiguous"]


@dataclass(frozen=True, slots=True)
class TrackZoneObservation:
    """Zone membership for one temporary track at one video timestamp."""

    track_id: int
    timestamp_s: float
    zone_names: frozenset[str]
    continuity: ContinuityStatus = "reliable"

    def __post_init__(self) -> None:
        if self.track_id <= 0:
            raise ValueError("track_id must be positive")
        if self.timestamp_s < 0:
            raise ValueError("timestamp_s must be non-negative")


@dataclass(frozen=True, slots=True)
class EventRecord:
    """A neutral review or uncertainty record, never proof of wrongdoing."""

    track_id: int
    status: EventStatus
    reason: str
    source_zone: str | None = None
    destination_zone: str | None = None
    start_time_s: float | None = None
    end_time_s: float | None = None
    event_type: str = "zone_sequence_review"

    def __post_init__(self) -> None:
        if self.track_id <= 0:
            raise ValueError("track_id must be positive")
        if not self.reason.strip():
            raise ValueError("Event reason must not be empty")
        if self.status == "review":
            required = (
                self.source_zone,
                self.destination_zone,
                self.start_time_s,
                self.end_time_s,
            )
            if any(value is None for value in required):
                raise ValueError("Review events require zones and start/end timestamps")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "event_type": self.event_type,
            "track_id": self.track_id,
        }
        if self.source_zone is not None:
            payload["source_zone"] = self.source_zone
        if self.destination_zone is not None:
            payload["destination_zone"] = self.destination_zone
        if self.start_time_s is not None:
            payload["start_time_s"] = self.start_time_s
        if self.end_time_s is not None:
            payload["end_time_s"] = self.end_time_s
        payload["status"] = self.status
        payload["reason"] = self.reason
        return payload


@dataclass(slots=True)
class _TrackEventState:
    previous_zones: frozenset[str] = field(default_factory=frozenset)
    pending_source_time_s: float | None = None
    last_timestamp_s: float = -1.0
    completed: bool = False


@dataclass(frozen=True, slots=True)
class EventRunReport:
    input_path: Path
    output_path: Path
    frame_count: int
    fps: float
    review_events: int
    unclear_events: int


class ZoneSequenceEventEngine:
    """Recognize source entry followed by destination entry for one track."""

    def __init__(
        self,
        *,
        source_zone: str = "source",
        destination_zone: str = "prep",
        max_transition_s: float = 8.0,
    ) -> None:
        if not source_zone.strip() or not destination_zone.strip():
            raise ValueError("Zone names must not be empty")
        if source_zone == destination_zone:
            raise ValueError("Source and destination zones must differ")
        if max_transition_s <= 0:
            raise ValueError("max_transition_s must be positive")

        self.source_zone = source_zone
        self.destination_zone = destination_zone
        self.max_transition_s = max_transition_s
        self._states: dict[int, _TrackEventState] = {}

    def observe(self, observation: TrackZoneObservation) -> tuple[EventRecord, ...]:
        """Consume one observation and return zero or one deterministic event."""
        state = self._states.setdefault(observation.track_id, _TrackEventState())
        if observation.timestamp_s < state.last_timestamp_s:
            raise ValueError(
                f"Track {observation.track_id} timestamps must be non-decreasing"
            )

        if observation.continuity == "ambiguous":
            events = self.mark_track_unclear(
                observation.track_id,
                reason="track association became ambiguous before destination-zone entry",
            )
            return events

        entered_zones = observation.zone_names - state.previous_zones
        state.last_timestamp_s = observation.timestamp_s

        if state.completed:
            state.previous_zones = observation.zone_names
            return ()

        if state.pending_source_time_s is not None:
            elapsed = observation.timestamp_s - state.pending_source_time_s
            if elapsed > self.max_transition_s:
                state.pending_source_time_s = None

        events: tuple[EventRecord, ...] = ()
        if (
            self.destination_zone in entered_zones
            and state.pending_source_time_s is not None
        ):
            events = (
                EventRecord(
                    track_id=observation.track_id,
                    source_zone=self.source_zone,
                    destination_zone=self.destination_zone,
                    start_time_s=round(state.pending_source_time_s, 3),
                    end_time_s=round(observation.timestamp_s, 3),
                    status="review",
                    reason=(
                        f"same temporary track entered {self.source_zone} "
                        f"then {self.destination_zone}"
                    ),
                ),
            )
            state.pending_source_time_s = None
            state.completed = True

        if (
            not state.completed
            and state.pending_source_time_s is None
            and self.source_zone in entered_zones
        ):
            state.pending_source_time_s = observation.timestamp_s

        state.previous_zones = observation.zone_names
        return events

    def mark_track_unclear(
        self,
        track_id: int,
        *,
        reason: str = "track continuity lost before destination-zone entry",
    ) -> tuple[EventRecord, ...]:
        """End track state and emit unclear only when a source entry was pending."""
        state = self._states.pop(track_id, None)
        if state is None or state.completed or state.pending_source_time_s is None:
            return ()
        return (
            EventRecord(
                track_id=track_id,
                status="unclear",
                reason=reason,
            ),
        )

    def mark_track_lost(self, track_id: int) -> tuple[EventRecord, ...]:
        return self.mark_track_unclear(track_id=track_id)


def _write_events(handle: TextIO, events: tuple[EventRecord, ...]) -> tuple[int, int]:
    review_count = 0
    unclear_count = 0
    for event in events:
        handle.write(json.dumps(event.to_dict(), separators=(",", ":")) + "\n")
        if event.status == "review":
            review_count += 1
        else:
            unclear_count += 1
    return review_count, unclear_count


def run_event_video(
    input_path: Path,
    zones_path: Path,
    output_path: Path,
    *,
    max_transition_s: float = 8.0,
) -> EventRunReport:
    """Run detection, tracking, zones, and temporal state for inspection."""
    zone_config = load_zone_config(zones_path)
    detector = HSVColorDetector()
    tracker = CentroidTracker()
    engine = ZoneSequenceEventEngine(max_transition_s=max_transition_s)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        capture.release()
        raise RuntimeError(f"Input video reported invalid FPS: {fps}")
    if (width, height) != (zone_config.frame_width, zone_config.frame_height):
        capture.release()
        raise ValueError(
            f"Input video is {width}x{height}, but zones require "
            f"{zone_config.frame_width}x{zone_config.frame_height}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = 0
    review_events = 0
    unclear_events = 0

    try:
        with output_path.open("w", encoding="utf-8") as output:
            while True:
                readable, frame = capture.read()
                if not readable:
                    break
                typed_frame = cast("NDArray[np.uint8]", frame)
                timestamp_s = frame_count / fps
                update = tracker.update(detector.detect(typed_frame))

                for track_id in update.ambiguous_track_ids:
                    counts = _write_events(
                        output,
                        engine.mark_track_unclear(
                            track_id,
                            reason=(
                                "track association became ambiguous before "
                                "destination-zone entry"
                            ),
                        ),
                    )
                    review_events += counts[0]
                    unclear_events += counts[1]

                for track_id in update.lost_track_ids:
                    counts = _write_events(output, engine.mark_track_lost(track_id))
                    review_events += counts[0]
                    unclear_events += counts[1]

                for tracked in update.tracked_detections:
                    zone_names = frozenset(
                        zone.name
                        for zone in zone_config.zones
                        if contains_point(zone, tracked.centroid)
                    )
                    continuity: ContinuityStatus = (
                        "ambiguous"
                        if tracked.association_status == "ambiguous"
                        else "reliable"
                    )
                    events = engine.observe(
                        TrackZoneObservation(
                            track_id=tracked.track_id,
                            timestamp_s=timestamp_s,
                            zone_names=zone_names,
                            continuity=continuity,
                        )
                    )
                    counts = _write_events(output, events)
                    review_events += counts[0]
                    unclear_events += counts[1]

                frame_count += 1

            for track_id in tracker.active_track_ids:
                counts = _write_events(
                    output,
                    engine.mark_track_unclear(
                        track_id,
                        reason="video ended before destination-zone entry",
                    ),
                )
                review_events += counts[0]
                unclear_events += counts[1]
    finally:
        capture.release()

    if frame_count == 0:
        raise RuntimeError(f"Input video contained no readable frames: {input_path}")

    return EventRunReport(
        input_path=input_path,
        output_path=output_path,
        frame_count=frame_count,
        fps=fps,
        review_events=review_events,
        unclear_events=unclear_events,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input recorded video")
    parser.add_argument("--zones", type=Path, required=True, help="Zone JSON configuration")
    parser.add_argument("--output", type=Path, required=True, help="Event JSONL output")
    parser.add_argument("--max-transition-s", type=float, default=8.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_event_video(
        args.input,
        args.zones,
        args.output,
        max_transition_s=args.max_transition_s,
    )
    print(
        "event_run"
        f" input={report.input_path}"
        f" output={report.output_path}"
        f" frames={report.frame_count}"
        f" fps={report.fps:.1f}"
        f" review={report.review_events}"
        f" unclear={report.unclear_events}"
    )


if __name__ == "__main__":
    main()
