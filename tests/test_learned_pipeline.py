import json
from pathlib import Path

import cv2
import numpy as np

from kitchenguard.learned_detector import DetectionTiming
from kitchenguard.learned_pipeline import run_learned_pipeline
from kitchenguard.learned_tracker import ClassAwareCentroidTracker
from kitchenguard.model_manifest import ModelManifest
from kitchenguard.synthetic_fixture import inspect_video
from kitchenguard.types import BoundingBox, Detection


class FakeLearnedDetector:
    def __init__(self, *, emit: bool = True) -> None:
        self.emit = emit
        self.manifest = ModelManifest(
            model_name="fake",
            framework="test",
            classes=("hand", "utensil", "food_container"),
            input_width=64,
            input_height=64,
            padding_color=(114, 114, 114),
            confidence_threshold=0.25,
            end2end=True,
            output_shape=(1, 300, 6),
            dataset_sha256="1" * 64,
            weights_sha256="2" * 64,
            license="AGPL-3.0-only",
        )
        self.last_timing = DetectionTiming(1.0, 2.0, 0.5)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if not self.emit:
            return []
        return [
            Detection(
                BoundingBox(10, 10, 30, 30),
                label="hand",
                confidence=0.9,
                class_id=0,
            )
        ]


def write_video(path: Path, frame_count: int = 5) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter.fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    assert writer.isOpened()
    for index in range(frame_count):
        writer.write(np.full((48, 64, 3), 20 + index, dtype=np.uint8))
    writer.release()


def test_learned_pipeline_writes_complete_bundle(tmp_path: Path) -> None:
    input_path = tmp_path / "input.mp4"
    write_video(input_path)

    result = run_learned_pipeline(
        input_path,
        tmp_path / "run",
        FakeLearnedDetector(),
        tracker=ClassAwareCentroidTracker(),
    )

    assert result.frames_processed == 5
    assert result.total_detections == 5
    assert result.unique_track_ids == (1,)
    assert inspect_video(result.paths.annotated_video).frame_count == 5
    assert len(result.paths.detections_jsonl.read_text().splitlines()) == 5
    assert len(result.paths.tracks_jsonl.read_text().splitlines()) == 5
    detection_rows = [
        json.loads(line)
        for line in result.paths.detections_jsonl.read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert [row["timestamp_s"] for row in detection_rows] == [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
    ]
    summary = json.loads(result.paths.run_summary.read_text(encoding="utf-8"))
    assert summary["timing"]["inference"]["mean_ms"] == 2.0
    assert summary["model_manifest"]["end2end"] is True


def test_learned_pipeline_supports_zero_detection_output(tmp_path: Path) -> None:
    input_path = tmp_path / "input.mp4"
    write_video(input_path)

    result = run_learned_pipeline(
        input_path,
        tmp_path / "empty",
        FakeLearnedDetector(emit=False),
        tracker=ClassAwareCentroidTracker(),
    )

    assert result.total_detections == 0
    first = json.loads(
        result.paths.detections_jsonl.read_text(encoding="utf-8").splitlines()[0]
    )
    assert first["detections"] == []
