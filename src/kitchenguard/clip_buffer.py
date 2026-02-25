"""Bounded pre-event frame buffer and streaming evidence clip writer."""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.detector import HSVColorDetector
from kitchenguard.event_engine import (
    ContinuityStatus,
    EventRecord,
    TrackZoneObservation,
    ZoneSequenceEventEngine,
)
from kitchenguard.tracker import CentroidTracker, draw_tracks
from kitchenguard.zones import contains_point, draw_zones, load_zone_config


class EvidenceEvent(Protocol):
    def to_dict(self) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class BufferedFrame:
    frame_index: int
    frame: NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class ClipStarted:
    clip_number: int
    clip_path: Path
    metadata_path: Path


@dataclass(frozen=True, slots=True)
class EvidenceClipResult:
    clip_number: int
    clip_path: Path
    metadata_path: Path
    trigger_frame_index: int
    actual_start_frame_index: int
    actual_end_frame_index: int
    frames_written: int
    complete: bool


@dataclass(slots=True)
class _ActiveClip:
    clip_number: int
    clip_path: Path
    metadata_path: Path
    event: EvidenceEvent
    writer: cv2.VideoWriter
    trigger_frame_index: int
    requested_end_frame_index: int
    actual_start_frame_index: int
    actual_end_frame_index: int
    frames_written: int


@dataclass(frozen=True, slots=True)
class EvidenceRunReport:
    input_path: Path
    output_dir: Path
    frame_count: int
    fps: float
    review_events: int
    unclear_events: int
    clip_results: tuple[EvidenceClipResult, ...]


class EvidenceClipWriter:
    """Keep bounded history in memory and stream active clips to disk."""

    def __init__(
        self,
        *,
        output_dir: Path,
        fps: float,
        frame_size: tuple[int, int],
        pre_event_s: float = 8.0,
        post_event_s: float = 2.0,
        max_active_clips: int = 4,
    ) -> None:
        width, height = frame_size
        if fps <= 0:
            raise ValueError("fps must be positive")
        if width <= 0 or height <= 0:
            raise ValueError("frame_size dimensions must be positive")
        if pre_event_s < 0 or post_event_s < 0:
            raise ValueError("Pre/post-event seconds must be non-negative")
        if max_active_clips <= 0:
            raise ValueError("max_active_clips must be positive")

        self.output_dir = output_dir
        self.fps = fps
        self.frame_size = frame_size
        self.pre_event_s = pre_event_s
        self.post_event_s = post_event_s
        self.max_active_clips = max_active_clips
        self.pre_event_frames = round(pre_event_s * fps)
        self.post_event_frames = round(post_event_s * fps)
        self._buffer: deque[BufferedFrame] = deque(maxlen=self.pre_event_frames + 1)
        self._active: dict[int, _ActiveClip] = {}
        self._completed: list[EvidenceClipResult] = []
        self._last_frame_index: int | None = None
        self._next_clip_number = 1
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def buffered_frame_count(self) -> int:
        return len(self._buffer)

    @property
    def completed_clips(self) -> tuple[EvidenceClipResult, ...]:
        return tuple(self._completed)

    def _validate_frame(self, frame: NDArray[np.uint8]) -> None:
        width, height = self.frame_size
        if (
            frame.ndim != 3
            or frame.shape != (height, width, 3)
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                f"Expected uint8 BGR frame {(height, width, 3)}, got "
                f"shape={frame.shape}, dtype={frame.dtype}"
            )

    def add_frame(
        self,
        frame_index: int,
        frame: NDArray[np.uint8],
    ) -> tuple[EvidenceClipResult, ...]:
        """Buffer one frame and stream it to clips already in progress."""
        self._validate_frame(frame)
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if self._last_frame_index is not None and frame_index != self._last_frame_index + 1:
            raise ValueError("Frames must be added in consecutive increasing order")

        self._last_frame_index = frame_index
        self._buffer.append(BufferedFrame(frame_index=frame_index, frame=frame.copy()))
        completed_now: list[EvidenceClipResult] = []

        for clip_number, active in tuple(self._active.items()):
            if frame_index <= active.trigger_frame_index:
                continue
            active.writer.write(frame)
            active.frames_written += 1
            active.actual_end_frame_index = frame_index
            if frame_index >= active.requested_end_frame_index:
                completed_now.append(self._finish_clip(clip_number, complete=True))

        return tuple(completed_now)

    def trigger(self, event: EvidenceEvent, frame_index: int) -> ClipStarted:
        """Start an evidence clip using buffered history through the trigger."""
        if self._last_frame_index != frame_index:
            raise ValueError("Trigger frame must be the most recently added frame")
        if len(self._active) >= self.max_active_clips:
            raise RuntimeError("Maximum number of active evidence clips reached")

        clip_number = self._next_clip_number
        self._next_clip_number += 1
        clip_path = self.output_dir / f"event_{clip_number:04d}.mp4"
        metadata_path = self.output_dir / f"event_{clip_number:04d}.json"
        writer = cv2.VideoWriter(
            str(clip_path),
            cv2.VideoWriter.fourcc(*"mp4v"),
            self.fps,
            self.frame_size,
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open MP4V video writer for: {clip_path}")

        start_limit = frame_index - self.pre_event_frames
        buffered = tuple(
            item for item in self._buffer if item.frame_index >= start_limit
        )
        if not buffered:
            writer.release()
            raise RuntimeError("No buffered frames are available for the trigger")

        for item in buffered:
            writer.write(item.frame)

        active = _ActiveClip(
            clip_number=clip_number,
            clip_path=clip_path,
            metadata_path=metadata_path,
            event=event,
            writer=writer,
            trigger_frame_index=frame_index,
            requested_end_frame_index=frame_index + self.post_event_frames,
            actual_start_frame_index=buffered[0].frame_index,
            actual_end_frame_index=buffered[-1].frame_index,
            frames_written=len(buffered),
        )
        self._active[clip_number] = active

        if self.post_event_frames == 0:
            self._finish_clip(clip_number, complete=True)

        return ClipStarted(
            clip_number=clip_number,
            clip_path=clip_path,
            metadata_path=metadata_path,
        )

    def _finish_clip(self, clip_number: int, *, complete: bool) -> EvidenceClipResult:
        active = self._active.pop(clip_number)
        active.writer.release()
        result = EvidenceClipResult(
            clip_number=active.clip_number,
            clip_path=active.clip_path,
            metadata_path=active.metadata_path,
            trigger_frame_index=active.trigger_frame_index,
            actual_start_frame_index=active.actual_start_frame_index,
            actual_end_frame_index=active.actual_end_frame_index,
            frames_written=active.frames_written,
            complete=complete,
        )
        metadata: dict[str, object] = {
            "event": active.event.to_dict(),
            "clip_file": active.clip_path.name,
            "trigger_frame_index": active.trigger_frame_index,
            "requested_pre_event_s": self.pre_event_s,
            "requested_post_event_s": self.post_event_s,
            "actual_start_frame_index": active.actual_start_frame_index,
            "actual_end_frame_index": active.actual_end_frame_index,
            "actual_start_time_s": active.actual_start_frame_index / self.fps,
            "actual_end_time_s": active.actual_end_frame_index / self.fps,
            "frames_written": active.frames_written,
            "complete": complete,
        }
        active.metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        self._completed.append(result)
        return result

    def close(self) -> tuple[EvidenceClipResult, ...]:
        """Close remaining clips, marking those without full post-context incomplete."""
        completed_now = tuple(
            self._finish_clip(clip_number, complete=False)
            for clip_number in tuple(self._active)
        )
        return completed_now


def run_evidence_video(
    input_path: Path,
    zones_path: Path,
    output_dir: Path,
    *,
    pre_event_s: float = 8.0,
    post_event_s: float = 2.0,
    max_transition_s: float = 8.0,
) -> EvidenceRunReport:
    """Run the current modules and write annotated evidence clips for events."""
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

    clip_writer = EvidenceClipWriter(
        output_dir=output_dir,
        fps=fps,
        frame_size=(width, height),
        pre_event_s=pre_event_s,
        post_event_s=post_event_s,
    )
    frame_count = 0
    review_events = 0
    unclear_events = 0

    try:
        while True:
            readable, frame = capture.read()
            if not readable:
                break
            typed_frame = cast("NDArray[np.uint8]", frame)
            timestamp_s = frame_count / fps
            detections = detector.detect(typed_frame)
            update = tracker.update(detections)
            frame_events: list[EventRecord] = []

            for track_id in update.ambiguous_track_ids:
                frame_events.extend(
                    engine.mark_track_unclear(
                        track_id,
                        reason=(
                            "track association became ambiguous before "
                            "destination-zone entry"
                        ),
                    )
                )
            for track_id in update.lost_track_ids:
                frame_events.extend(engine.mark_track_lost(track_id))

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
                frame_events.extend(
                    engine.observe(
                        TrackZoneObservation(
                            track_id=tracked.track_id,
                            timestamp_s=timestamp_s,
                            zone_names=zone_names,
                            continuity=continuity,
                        )
                    )
                )

            annotated = draw_tracks(
                draw_zones(typed_frame, zone_config),
                update.tracked_detections,
            )
            clip_writer.add_frame(frame_count, annotated)
            for event in frame_events:
                clip_writer.trigger(event, frame_count)
                if event.status == "review":
                    review_events += 1
                else:
                    unclear_events += 1

            frame_count += 1

        if frame_count > 0:
            final_frame_index = frame_count - 1
            for track_id in tracker.active_track_ids:
                end_events = engine.mark_track_unclear(
                    track_id,
                    reason="video ended before destination-zone entry",
                )
                for event in end_events:
                    clip_writer.trigger(event, final_frame_index)
                    if event.status == "review":
                        review_events += 1
                    else:
                        unclear_events += 1
    finally:
        capture.release()
        clip_writer.close()

    if frame_count == 0:
        raise RuntimeError(f"Input video contained no readable frames: {input_path}")

    return EvidenceRunReport(
        input_path=input_path,
        output_dir=output_dir,
        frame_count=frame_count,
        fps=fps,
        review_events=review_events,
        unclear_events=unclear_events,
        clip_results=clip_writer.completed_clips,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input recorded video")
    parser.add_argument("--zones", type=Path, required=True, help="Zone JSON configuration")
    parser.add_argument("--output", type=Path, required=True, help="Evidence clip directory")
    parser.add_argument("--pre-event-s", type=float, default=8.0)
    parser.add_argument("--post-event-s", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_evidence_video(
        args.input,
        args.zones,
        args.output,
        pre_event_s=args.pre_event_s,
        post_event_s=args.post_event_s,
    )
    complete_clips = sum(result.complete for result in report.clip_results)
    print(
        "evidence_run"
        f" input={report.input_path}"
        f" output={report.output_dir}"
        f" frames={report.frame_count}"
        f" fps={report.fps:.1f}"
        f" review={report.review_events}"
        f" unclear={report.unclear_events}"
        f" clips={len(report.clip_results)}"
        f" complete_clips={complete_clips}"
        f" pre_event_s={args.pre_event_s:.1f}"
        f" post_event_s={args.post_event_s:.1f}"
    )
    for result in report.clip_results:
        print(
            "evidence_clip"
            f" path={result.clip_path}"
            f" metadata={result.metadata_path}"
            f" frames={result.frames_written}"
            f" start_frame={result.actual_start_frame_index}"
            f" trigger_frame={result.trigger_frame_index}"
            f" end_frame={result.actual_end_frame_index}"
            f" complete={str(result.complete).lower()}"
        )


if __name__ == "__main__":
    main()
