"""Final recorded-video pipeline for the narrow KitchenGuard MVP."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.clip_buffer import EvidenceClipResult, EvidenceClipWriter
from kitchenguard.detector import HSVColorDetector, HSVDetectorConfig
from kitchenguard.event_engine import (
    ContinuityStatus,
    EventRecord,
    TrackZoneObservation,
    ZoneSequenceEventEngine,
)
from kitchenguard.run_output import RunPaths, prepare_output
from kitchenguard.tracker import CentroidTracker, draw_tracks
from kitchenguard.zones import contains_point, draw_zones, load_zone_config


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """All tunable baseline values used by one deterministic run."""

    detector: HSVDetectorConfig = field(default_factory=HSVDetectorConfig)
    max_track_distance_px: float = 50.0
    max_missing_frames: int = 5
    ambiguity_margin_px: float = 5.0
    max_transition_s: float = 8.0
    pre_event_s: float = 8.0
    post_event_s: float = 2.0


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    input_path: Path
    zones_path: Path
    paths: RunPaths
    frames_processed: int
    video_fps: float
    video_width: int
    video_height: int
    runtime_s: float
    review_events: int
    unclear_events: int
    clip_results: tuple[EvidenceClipResult, ...]
    config: PipelineConfig

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "input_video": str(self.input_path),
            "zones_config": str(self.zones_path),
            "frames_processed": self.frames_processed,
            "video_fps": self.video_fps,
            "video_width": self.video_width,
            "video_height": self.video_height,
            "video_duration_s": self.frames_processed / self.video_fps,
            "runtime_s": self.runtime_s,
            "review_events": self.review_events,
            "unclear_events": self.unclear_events,
            "clips_written": len(self.clip_results),
            "complete_clips": sum(result.complete for result in self.clip_results),
            "outputs": {
                "annotated_video": str(self.paths.annotated_video),
                "events_jsonl": str(self.paths.events_jsonl),
                "clips_dir": str(self.paths.clips_dir),
                "run_summary": str(self.paths.run_summary),
            },
            "configuration": {
                "detector": {
                    "lower_hsv": list(self.config.detector.lower_hsv),
                    "upper_hsv": list(self.config.detector.upper_hsv),
                    "min_area_px": self.config.detector.min_area_px,
                    "opening_kernel_size": self.config.detector.opening_kernel_size,
                    "closing_kernel_size": self.config.detector.closing_kernel_size,
                },
                "tracker": {
                    "max_distance_px": self.config.max_track_distance_px,
                    "max_missing_frames": self.config.max_missing_frames,
                    "ambiguity_margin_px": self.config.ambiguity_margin_px,
                },
                "event_engine": {
                    "max_transition_s": self.config.max_transition_s,
                },
                "evidence": {
                    "pre_event_s": self.config.pre_event_s,
                    "post_event_s": self.config.post_event_s,
                },
            },
            "claim_boundary": (
                "Decision-support output for human review; not proof of "
                "contamination, wrongdoing, or noncompliance."
            ),
        }


def _write_events(output: TextIO, events: list[EventRecord]) -> tuple[int, int]:
    review = 0
    unclear = 0
    for event in events:
        output.write(json.dumps(event.to_dict(), separators=(",", ":")) + "\n")
        if event.status == "review":
            review += 1
        else:
            unclear += 1
    output.flush()
    return review, unclear


def _draw_event_banner(
    frame: NDArray[np.uint8],
    events: list[EventRecord],
) -> NDArray[np.uint8]:
    if not events:
        return frame
    annotated = frame.copy()
    for row, event in enumerate(events):
        color = (0, 165, 255) if event.status == "review" else (0, 0, 255)
        text = f"{event.event_type} | {event.status}"
        y = 58 + row * 24
        cv2.rectangle(annotated, (8, y - 18), (370, y + 5), (20, 20, 20), thickness=-1)
        cv2.putText(
            annotated,
            text,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def run_pipeline(
    input_path: Path,
    zones_path: Path,
    output_dir: Path,
    *,
    config: PipelineConfig | None = None,
    overwrite: bool = False,
) -> PipelineRunResult:
    """Run the full recorded-video MVP and write its complete output bundle."""
    started_at = time.perf_counter()
    active_config = config or PipelineConfig()
    paths = RunPaths.from_output_dir(output_dir)
    prepare_output(paths, overwrite=overwrite)

    zones = load_zone_config(zones_path)
    detector = HSVColorDetector(active_config.detector)
    tracker = CentroidTracker(
        max_distance_px=active_config.max_track_distance_px,
        max_missing_frames=active_config.max_missing_frames,
        ambiguity_margin_px=active_config.ambiguity_margin_px,
    )
    event_engine = ZoneSequenceEventEngine(
        max_transition_s=active_config.max_transition_s
    )

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(
            f"Input video reported invalid metadata: fps={fps}, size={width}x{height}"
        )
    if (width, height) != (zones.frame_width, zones.frame_height):
        capture.release()
        raise ValueError(
            f"Input video is {width}x{height}, but zones require "
            f"{zones.frame_width}x{zones.frame_height}"
        )

    annotated_writer = cv2.VideoWriter(
        str(paths.annotated_video),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not annotated_writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open MP4V video writer for: {paths.annotated_video}")

    clip_writer = EvidenceClipWriter(
        output_dir=paths.clips_dir,
        fps=fps,
        frame_size=(width, height),
        pre_event_s=active_config.pre_event_s,
        post_event_s=active_config.post_event_s,
    )
    frames_processed = 0
    review_events = 0
    unclear_events = 0

    try:
        with paths.events_jsonl.open("w", encoding="utf-8") as events_output:
            while True:
                readable, frame = capture.read()
                if not readable:
                    break
                typed_frame = cast("NDArray[np.uint8]", frame)
                timestamp_s = frames_processed / fps
                detections = detector.detect(typed_frame)
                tracker_update = tracker.update(detections)
                frame_events: list[EventRecord] = []

                for track_id in tracker_update.ambiguous_track_ids:
                    frame_events.extend(
                        event_engine.mark_track_unclear(
                            track_id,
                            reason=(
                                "track association became ambiguous before "
                                "destination-zone entry"
                            ),
                        )
                    )
                for track_id in tracker_update.lost_track_ids:
                    frame_events.extend(event_engine.mark_track_lost(track_id))

                for tracked in tracker_update.tracked_detections:
                    zone_names = frozenset(
                        zone.name
                        for zone in zones.zones
                        if contains_point(zone, tracked.centroid)
                    )
                    continuity: ContinuityStatus = (
                        "ambiguous"
                        if tracked.association_status == "ambiguous"
                        else "reliable"
                    )
                    frame_events.extend(
                        event_engine.observe(
                            TrackZoneObservation(
                                track_id=tracked.track_id,
                                timestamp_s=timestamp_s,
                                zone_names=zone_names,
                                continuity=continuity,
                            )
                        )
                    )

                annotated = draw_tracks(
                    draw_zones(typed_frame, zones),
                    tracker_update.tracked_detections,
                )
                annotated = _draw_event_banner(annotated, frame_events)
                annotated_writer.write(annotated)
                clip_writer.add_frame(frames_processed, annotated)

                counts = _write_events(events_output, frame_events)
                review_events += counts[0]
                unclear_events += counts[1]
                for event in frame_events:
                    clip_writer.trigger(event, frames_processed)

                frames_processed += 1

            if frames_processed > 0:
                final_frame_index = frames_processed - 1
                end_events: list[EventRecord] = []
                for track_id in tracker.active_track_ids:
                    end_events.extend(
                        event_engine.mark_track_unclear(
                            track_id,
                            reason="video ended before destination-zone entry",
                        )
                    )
                counts = _write_events(events_output, end_events)
                review_events += counts[0]
                unclear_events += counts[1]
                for event in end_events:
                    clip_writer.trigger(event, final_frame_index)
    finally:
        capture.release()
        annotated_writer.release()
        clip_writer.close()

    if frames_processed == 0:
        raise RuntimeError(f"Input video contained no readable frames: {input_path}")

    result = PipelineRunResult(
        input_path=input_path,
        zones_path=zones_path,
        paths=paths,
        frames_processed=frames_processed,
        video_fps=fps,
        video_width=width,
        video_height=height,
        runtime_s=round(time.perf_counter() - started_at, 6),
        review_events=review_events,
        unclear_events=unclear_events,
        clip_results=clip_writer.completed_clips,
        config=active_config,
    )
    paths.run_summary.write_text(
        json.dumps(result.to_summary_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return result
