import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from kitchenguard.contact_pipeline import (
    DISPLAY_REVIEW_BANNER,
    ContactPipelineRunResult,
    _load_event_font,
    run_contact_pipeline,
)
from kitchenguard.hand_landmarker import DetectedHand
from kitchenguard.learned_tracker import ClassAwareCentroidTracker
from kitchenguard.synthetic_fixture import inspect_video
from kitchenguard.types import BoundingBox, Detection


def write_video(path: Path, *, frame_count: int = 20) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10.0, (160, 120)
    )
    assert writer.isOpened()
    for frame_index in range(frame_count):
        frame = np.full((120, 160, 3), 30 + frame_index, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def write_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "frame_width": 160,
                "frame_height": 120,
                "hand_landmarker": {
                    "num_hands": 1,
                    "min_hand_detection_confidence": 0.5,
                    "min_hand_presence_confidence": 0.5,
                    "min_tracking_confidence": 0.5,
                },
                "hand_proxy_padding_px": 3,
                "tracker": {
                    "max_distance_px": 30.0,
                    "max_missing_frames": 2,
                    "ambiguity_margin_px": 3.0,
                },
                "food_container_region": {
                    "duplicate_iou_threshold": 0.9,
                    "minimum_presence_duration_s": 0.0,
                    "max_missing_duration_s": 0.75,
                },
                "minimum_overlap_ratio": 0.05,
                "minimum_contact_duration_s": 0.5,
                "pre_event_s": 0.6,
                "post_event_s": 0.2,
            }
        ),
        encoding="utf-8",
    )


def hand_at(center_x: float) -> DetectedHand:
    points = tuple(
        (
            center_x + ((index % 5) - 2) * 0.025,
            0.45 + ((index // 5) - 2) * 0.04,
            0.0,
        )
        for index in range(21)
    )
    return DetectedHand(points, handedness="Right")


class FakeLandmarker:
    def __init__(self, *, center_x: float, disappear_after: int | None = None) -> None:
        self.center_x = center_x
        self.disappear_after = disappear_after
        self.calls = 0
        self.closed = False

    def detect(
        self, rgb_frame: np.ndarray, timestamp_ms: int
    ) -> tuple[DetectedHand, ...]:
        assert rgb_frame.shape == (120, 160, 3)
        assert timestamp_ms >= 0
        self.calls += 1
        if self.disappear_after is not None and self.calls > self.disappear_after:
            return ()
        return (hand_at(self.center_x),)

    def close(self) -> None:
        self.closed = True


class FakeObjectDetector:
    def __init__(
        self,
        *,
        container_box: BoundingBox | None = None,
        include_container: bool = True,
        include_utensil: bool = False,
        duplicate_container: bool = False,
    ) -> None:
        self.container_box = (
            container_box or BoundingBox(80, 20, 150, 110)
            if include_container
            else None
        )
        self.include_utensil = include_utensil
        self.duplicate_container = duplicate_container

    def detect(self, frame: np.ndarray) -> list[Detection]:
        assert frame.shape == (120, 160, 3)
        detections: list[Detection] = []
        if self.container_box is not None:
            detections.append(
                Detection(
                    self.container_box,
                    label="food_container",
                    confidence=0.8,
                    class_id=2,
                )
            )
            if self.duplicate_container:
                detections.append(
                    Detection(
                        BoundingBox(
                            self.container_box.x_min + 1,
                            self.container_box.y_min,
                            self.container_box.x_max + 1,
                            self.container_box.y_max,
                        ),
                        label="food_container",
                        confidence=0.7,
                        class_id=2,
                    )
                )
        if self.include_utensil:
            detections.append(
                Detection(
                    BoundingBox(5, 5, 35, 35),
                    label="utensil",
                    confidence=0.8,
                    class_id=1,
                )
            )
        return detections


def run_fake(
    tmp_path: Path,
    *,
    hand_center_x: float,
    detector: FakeObjectDetector | None = None,
    output_name: str = "run",
    overwrite: bool = False,
) -> tuple[ContactPipelineRunResult, FakeLandmarker]:
    input_path = tmp_path / "input.mp4"
    config_path = tmp_path / "contact.json"
    if not input_path.exists():
        write_video(input_path)
    if not config_path.exists():
        write_config(config_path)
    fake = FakeLandmarker(center_x=hand_center_x)
    result = run_contact_pipeline(
        input_path,
        config_path,
        None,
        tmp_path / output_name,
        overwrite=overwrite,
        landmarker=fake,
        object_detector=detector or FakeObjectDetector(),
        object_tracker=ClassAwareCentroidTracker(),
    )
    return result, fake


def test_contact_pipeline_writes_detector_driven_review_bundle(
    tmp_path: Path,
) -> None:
    result, fake = run_fake(tmp_path, hand_center_x=0.7)

    assert result.frames_processed == 20
    assert result.review_events == 1
    assert result.unclear_events == 0
    assert len(result.clip_results) == 1
    assert inspect_video(result.paths.annotated_video).frame_count == 20
    assert fake.calls == 20
    assert not fake.closed

    event = json.loads(result.paths.events_jsonl.read_text(encoding="utf-8"))
    assert event["event_type"] == "possible_direct_hand_food_container_contact"
    assert event["temporary_hand_track_id"] == 1
    assert event["temporary_food_container_track_id"] == 1
    assert event["region_source"] == "learned_food_container_box"
    assert event["confirmed_overlap_duration_s"] == 0.5
    assert "food_region" not in event
    assert event["status"] == "review"
    assert event["utensil_status"] == "not_evaluated"
    assert event["start_time_s"] == 0.0
    assert event["end_time_s"] == 0.5

    clip_metadata = json.loads(
        result.paths.clips_dir.joinpath("event_0001.json").read_text(encoding="utf-8")
    )
    assert clip_metadata["trigger_frame_index"] == 5
    assert clip_metadata["complete"] is True

    summary = json.loads(result.paths.run_summary.read_text(encoding="utf-8"))
    assert summary["contact_detector"]["required"] is True
    assert summary["contact_detector"]["affects_contact_events"] is True
    assert summary["contact_detector"]["region_source"] == (
        "learned_food_container_box"
    )
    assert "food_regions" not in summary["configuration"]
    assert "not food segmentation" in summary["claim_boundary"]
    assert DISPLAY_REVIEW_BANNER == (
        "POSSIBLE HAND–FOOD CONTAINER REGION CONTACT — REVIEW"
    )
    font = _load_event_font()
    assert font.getbbox("–") != font.getbbox("\ufffd")
    assert font.getbbox("—") != font.getbbox("\ufffd")


def test_contact_pipeline_can_write_an_empty_event_file(tmp_path: Path) -> None:
    result, _fake = run_fake(tmp_path, hand_center_x=0.2, output_name="no_event")

    assert result.review_events == 0
    assert result.unclear_events == 0
    assert result.paths.events_jsonl.read_text(encoding="utf-8") == ""
    assert result.clip_results == ()


def test_detector_box_location_controls_contact_region(tmp_path: Path) -> None:
    result, _fake = run_fake(
        tmp_path,
        hand_center_x=0.2,
        detector=FakeObjectDetector(
            container_box=BoundingBox(5, 20, 70, 110),
        ),
        output_name="moved_container",
    )

    assert result.review_events == 1


def test_utensil_without_container_never_drives_contact_event(tmp_path: Path) -> None:
    result, _fake = run_fake(
        tmp_path,
        hand_center_x=0.2,
        detector=FakeObjectDetector(include_container=False, include_utensil=True),
        output_name="utensil_only",
    )

    assert result.review_events == 0
    assert result.unclear_events == 0


def test_duplicate_container_boxes_produce_one_pair_event(tmp_path: Path) -> None:
    result, _fake = run_fake(
        tmp_path,
        hand_center_x=0.7,
        detector=FakeObjectDetector(duplicate_container=True),
        output_name="duplicate",
    )

    events = [
        json.loads(line)
        for line in result.paths.events_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert len(events) == 1
    assert events[0]["temporary_food_container_track_id"] == 1


def test_contact_pipeline_emits_unclear_on_first_missing_hand_frame(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "input.mp4"
    config_path = tmp_path / "contact.json"
    write_video(input_path)
    write_config(config_path)
    fake = FakeLandmarker(center_x=0.7, disappear_after=3)

    result = run_contact_pipeline(
        input_path,
        config_path,
        None,
        tmp_path / "visibility_loss",
        landmarker=fake,
        object_detector=FakeObjectDetector(),
        object_tracker=ClassAwareCentroidTracker(),
    )

    assert result.review_events == 0
    assert result.unclear_events == 1
    event = json.loads(result.paths.events_jsonl.read_text(encoding="utf-8"))
    assert event["status"] == "unclear"
    assert event["start_time_s"] == 0.0
    assert event["end_time_s"] == 0.3
    assert "visibility" in event["reason"]


def test_contact_pipeline_requires_object_detector(tmp_path: Path) -> None:
    input_path = tmp_path / "input.mp4"
    config_path = tmp_path / "contact.json"
    write_video(input_path)
    write_config(config_path)

    with pytest.raises(ValueError, match="object_detector is required"):
        run_contact_pipeline(
            input_path,
            config_path,
            None,
            tmp_path / "missing_detector",
            landmarker=FakeLandmarker(center_x=0.7),
        )


def test_contact_pipeline_preserves_overwrite_safety(tmp_path: Path) -> None:
    run_fake(tmp_path, hand_center_x=0.7)

    with pytest.raises(FileExistsError, match="--overwrite"):
        run_fake(tmp_path, hand_center_x=0.7)

    result, _fake = run_fake(tmp_path, hand_center_x=0.7, overwrite=True)
    assert result.review_events == 1
    assert len(tuple(result.paths.clips_dir.glob("event_*.mp4"))) == 1
