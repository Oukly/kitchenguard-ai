"""Recorded-video learned detection and temporary tracking pipeline."""

from __future__ import annotations

import json
import platform
import statistics
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.learned_detector import DetectionTiming
from kitchenguard.learned_tracker import LearnedObjectTracker, create_learned_tracker
from kitchenguard.model_manifest import ModelManifest
from kitchenguard.tracker import TrackedDetection
from kitchenguard.types import Detection


class TimedDetector(Protocol):
    manifest: ModelManifest
    last_timing: DetectionTiming

    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        ...


@dataclass(frozen=True, slots=True)
class LearnedRunPaths:
    output_dir: Path
    annotated_video: Path
    detections_jsonl: Path
    tracks_jsonl: Path
    run_summary: Path

    @classmethod
    def from_output_dir(cls, output_dir: Path) -> LearnedRunPaths:
        return cls(
            output_dir=output_dir,
            annotated_video=output_dir / "annotated.mp4",
            detections_jsonl=output_dir / "detections.jsonl",
            tracks_jsonl=output_dir / "tracks.jsonl",
            run_summary=output_dir / "run_summary.json",
        )


@dataclass(frozen=True, slots=True)
class LearnedPipelineResult:
    input_path: Path
    paths: LearnedRunPaths
    frames_processed: int
    fps: float
    width: int
    height: int
    runtime_s: float
    total_detections: int
    unique_track_ids: tuple[int, ...]


def prepare_learned_output(paths: LearnedRunPaths, *, overwrite: bool) -> None:
    known = (
        paths.annotated_video,
        paths.detections_jsonl,
        paths.tracks_jsonl,
        paths.run_summary,
    )
    conflicts = tuple(path for path in known if path.exists())
    if conflicts and not overwrite:
        joined = ", ".join(str(path) for path in conflicts)
        raise FileExistsError(
            f"Learned run outputs already exist: {joined}. "
            "Choose another output or pass --overwrite."
        )
    if overwrite:
        for path in conflicts:
            path.unlink()
    paths.output_dir.mkdir(parents=True, exist_ok=True)


def detection_to_dict(detection: Detection) -> dict[str, object]:
    box = detection.box
    return {
        "class_name": detection.label,
        "class_id": detection.class_id,
        "confidence": round(detection.confidence, 8),
        "box": [box.x_min, box.y_min, box.x_max, box.y_max],
    }


def track_to_dict(track: TrackedDetection) -> dict[str, object]:
    return {
        "temporary_track_id": track.track_id,
        **detection_to_dict(track.detection),
        "continuity": (
            "ambiguous" if track.association_status == "ambiguous" else "reliable"
        ),
        "association_status": track.association_status,
    }


_CLASS_COLORS = {
    "hand": (255, 210, 0),
    "utensil": (255, 0, 180),
    "food_container": (0, 220, 100),
}


def draw_learned_objects(
    frame: NDArray[np.uint8],
    detections: list[Detection],
    tracked: tuple[TrackedDetection, ...] = (),
) -> NDArray[np.uint8]:
    """Draw learned classes, scores, and optional temporary track IDs."""
    annotated = frame.copy()
    for detection in detections:
        box = detection.box
        color = _CLASS_COLORS.get(detection.label, (255, 255, 255))
        label = f"{detection.label.upper().replace('_', ' ')} {detection.confidence:.2f}"
        cv2.rectangle(
            annotated,
            (box.x_min, box.y_min),
            (box.x_max - 1, box.y_max - 1),
            color,
            2,
        )
        cv2.putText(
            annotated,
            label,
            (box.x_min, max(box.y_min - 7, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
    for track in tracked:
        box = track.box
        color = _CLASS_COLORS.get(track.detection.label, (255, 255, 255))
        cv2.putText(
            annotated,
            f"track {track.track_id}",
            (box.x_min, min(box.y_max + 17, frame.shape[0] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def _timing_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
    return {
        "mean_ms": round(statistics.fmean(values), 6),
        "p50_ms": round(statistics.median(values), 6),
        "p95_ms": round(ordered[p95_index], 6),
    }


def run_learned_pipeline(
    input_path: Path,
    output_dir: Path,
    detector: TimedDetector,
    *,
    tracker: LearnedObjectTracker | None = None,
    tracker_name: str = "bytetrack",
    overwrite: bool = False,
) -> LearnedPipelineResult:
    """Run learned perception on every frame and write inspectable JSONL outputs."""
    started = time.perf_counter()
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

    paths = LearnedRunPaths.from_output_dir(output_dir)
    prepare_learned_output(paths, overwrite=overwrite)
    writer = cv2.VideoWriter(
        str(paths.annotated_video),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open MP4V video writer for: {paths.annotated_video}")

    active_tracker = tracker or create_learned_tracker(tracker_name)
    frames_processed = 0
    total_detections = 0
    observed_track_ids: set[int] = set()
    preprocess_timings: list[float] = []
    inference_timings: list[float] = []
    postprocess_timings: list[float] = []
    tracking_timings: list[float] = []
    try:
        with (
            paths.detections_jsonl.open("w", encoding="utf-8") as detections_output,
            paths.tracks_jsonl.open("w", encoding="utf-8") as tracks_output,
        ):
            while True:
                readable, frame = capture.read()
                if not readable:
                    break
                typed_frame = cast("NDArray[np.uint8]", frame)
                detections = detector.detect(typed_frame)
                tracking_started = time.perf_counter()
                update = active_tracker.update(
                    detections,
                    frame_shape=(height, width),
                )
                tracking_ms = (time.perf_counter() - tracking_started) * 1000
                timestamp_s = frames_processed / fps
                detections_output.write(
                    json.dumps(
                        {
                            "frame_index": frames_processed,
                            "timestamp_s": round(timestamp_s, 8),
                            "detections": [
                                detection_to_dict(detection) for detection in detections
                            ],
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                tracks_output.write(
                    json.dumps(
                        {
                            "frame_index": frames_processed,
                            "timestamp_s": round(timestamp_s, 8),
                            "tracks": [
                                track_to_dict(track)
                                for track in update.tracked_detections
                            ],
                            "lost_track_ids": list(update.lost_track_ids),
                            "ambiguous_track_ids": list(
                                update.ambiguous_track_ids
                            ),
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                writer.write(
                    draw_learned_objects(
                        typed_frame,
                        detections,
                        update.tracked_detections,
                    )
                )
                observed_track_ids.update(
                    item.track_id for item in update.tracked_detections
                )
                total_detections += len(detections)
                preprocess_timings.append(detector.last_timing.preprocess_ms)
                inference_timings.append(detector.last_timing.inference_ms)
                postprocess_timings.append(detector.last_timing.postprocess_ms)
                tracking_timings.append(tracking_ms)
                frames_processed += 1
    finally:
        capture.release()
        writer.release()

    if frames_processed == 0:
        raise RuntimeError(f"Input video contained no readable frames: {input_path}")
    runtime_s = time.perf_counter() - started
    summary = {
        "pipeline": "learned_object_detection_and_tracking",
        "input_video": str(input_path),
        "frames_processed": frames_processed,
        "video": {
            "fps": fps,
            "width": width,
            "height": height,
            "duration_s": frames_processed / fps,
        },
        "runtime_s": round(runtime_s, 6),
        "total_detections": total_detections,
        "unique_track_ids": sorted(observed_track_ids),
        "tracker": tracker_name,
        "model_manifest": detector.manifest.to_dict(),
        "timing": {
            "preprocess": _timing_summary(preprocess_timings),
            "inference": _timing_summary(inference_timings),
            "postprocess": _timing_summary(postprocess_timings),
            "tracking": _timing_summary(tracking_timings),
            "end_to_end_fps": round(frames_processed / runtime_s, 6),
        },
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "onnxruntime": version("onnxruntime"),
            "ultralytics": version("ultralytics"),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "outputs": {
            "annotated_video": str(paths.annotated_video),
            "detections_jsonl": str(paths.detections_jsonl),
            "tracks_jsonl": str(paths.tracks_jsonl),
            "run_summary": str(paths.run_summary),
        },
        "claim_boundary": (
            "These are staged 2D object detections and temporary tracks. They do "
            "not prove physical contact, contamination, wrongdoing, or broad "
            "real-world kitchen accuracy."
        ),
    }
    paths.run_summary.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return LearnedPipelineResult(
        input_path=input_path,
        paths=paths,
        frames_processed=frames_processed,
        fps=fps,
        width=width,
        height=height,
        runtime_s=round(runtime_s, 6),
        total_detections=total_detections,
        unique_track_ids=tuple(sorted(observed_track_ids)),
    )
