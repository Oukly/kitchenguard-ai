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
                "food_regions": [
                    {
                        "name": "food",
                        "polygon": [[80, 20], [150, 20], [150, 110], [80, 110]],
                    }
                ],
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
    def __init__(self, *, inside: bool, disappear_after: int | None = None) -> None:
        self.inside = inside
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
        return (hand_at(0.7 if self.inside else 0.2),)

    def close(self) -> None:
        self.closed = True


class FakeObjectDetector:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        assert frame.shape == (120, 160, 3)
        return [
            Detection(
                BoundingBox(5, 5, 35, 35),
                label="utensil",
                confidence=0.8,
                class_id=1,
            )
        ]


def run_fake(
    tmp_path: Path,
    *,
    inside: bool,
    output_name: str = "run",
    overwrite: bool = False,
) -> tuple[ContactPipelineRunResult, FakeLandmarker]:
    input_path = tmp_path / "input.mp4"
    config_path = tmp_path / "contact.json"
    if not input_path.exists():
        write_video(input_path)
    if not config_path.exists():
        write_config(config_path)
    fake = FakeLandmarker(inside=inside)
    result = run_contact_pipeline(
        input_path,
        config_path,
        None,
        tmp_path / output_name,
        overwrite=overwrite,
        landmarker=fake,
    )
    return result, fake


def test_contact_pipeline_writes_one_review_bundle_with_fake_landmarker(
    tmp_path: Path,
) -> None:
    result, fake = run_fake(tmp_path, inside=True)

    assert result.frames_processed == 20
    assert result.review_events == 1
    assert result.unclear_events == 0
    assert len(result.clip_results) == 1
    assert result.paths.annotated_video.exists()
    assert result.paths.events_jsonl.exists()
    assert result.paths.run_summary.exists()
    assert result.paths.clips_dir.joinpath("event_0001.mp4").exists()
    assert inspect_video(result.paths.annotated_video).frame_count == 20
    assert fake.calls == 20
    assert not fake.closed

    event = json.loads(result.paths.events_jsonl.read_text(encoding="utf-8"))
    assert event["event_type"] == "possible_direct_hand_food_contact"
    assert event["temporary_hand_track_id"] == 1
    assert event["status"] == "review"
    assert event["utensil_status"] == "not_evaluated"
    assert event["start_time_s"] == 0.0
    assert event["end_time_s"] == 0.5

    clip_metadata = json.loads(
        result.paths.clips_dir.joinpath("event_0001.json").read_text(encoding="utf-8")
    )
    assert clip_metadata["actual_start_frame_index"] == 0
    assert clip_metadata["trigger_frame_index"] == 5
    assert clip_metadata["actual_end_frame_index"] == 7
    assert clip_metadata["complete"] is True

    summary = json.loads(result.paths.run_summary.read_text(encoding="utf-8"))
    assert summary["model"]["adapter"] == "injected_test_double"
    assert summary["review_events"] == 1
    assert "not proof of physical contact" in summary["claim_boundary"]
    assert DISPLAY_REVIEW_BANNER == (
        "POSSIBLE DIRECT HAND–FOOD REGION CONTACT — REVIEW"
    )
    font = _load_event_font()
    assert font.getbbox("–") != font.getbbox("\ufffd")
    assert font.getbbox("—") != font.getbbox("\ufffd")


def test_contact_pipeline_can_write_an_empty_event_file(tmp_path: Path) -> None:
    result, _fake = run_fake(tmp_path, inside=False, output_name="no_event")

    assert result.review_events == 0
    assert result.unclear_events == 0
    assert result.paths.events_jsonl.read_text(encoding="utf-8") == ""
    assert result.clip_results == ()


def test_contact_pipeline_emits_unclear_on_first_missing_candidate_frame(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "input.mp4"
    config_path = tmp_path / "contact.json"
    write_video(input_path)
    write_config(config_path)
    fake = FakeLandmarker(inside=True, disappear_after=3)

    result = run_contact_pipeline(
        input_path,
        config_path,
        None,
        tmp_path / "visibility_loss",
        landmarker=fake,
    )

    assert result.review_events == 0
    assert result.unclear_events == 1
    event = json.loads(result.paths.events_jsonl.read_text(encoding="utf-8"))
    assert event["status"] == "unclear"
    assert event["start_time_s"] == 0.0
    assert event["end_time_s"] == 0.3
    assert "visibility" in event["reason"]


def test_contact_pipeline_preserves_overwrite_safety(tmp_path: Path) -> None:
    run_fake(tmp_path, inside=True)

    with pytest.raises(FileExistsError, match="--overwrite"):
        run_fake(tmp_path, inside=True)

    result, _fake = run_fake(tmp_path, inside=True, overwrite=True)
    assert result.review_events == 1
    assert len(tuple(result.paths.clips_dir.glob("event_*.mp4"))) == 1


def test_learned_overlay_does_not_change_contact_events(tmp_path: Path) -> None:
    baseline, _fake = run_fake(tmp_path, inside=True, output_name="baseline")
    input_path = tmp_path / "input.mp4"
    config_path = tmp_path / "contact.json"
    with_overlay = run_contact_pipeline(
        input_path,
        config_path,
        None,
        tmp_path / "overlay",
        landmarker=FakeLandmarker(inside=True),
        object_detector=FakeObjectDetector(),
        object_tracker=ClassAwareCentroidTracker(),
    )

    assert with_overlay.paths.events_jsonl.read_bytes() == (
        baseline.paths.events_jsonl.read_bytes()
    )
    summary = json.loads(with_overlay.paths.run_summary.read_text(encoding="utf-8"))
    assert summary["learned_overlay"]["enabled"] is True
    assert summary["learned_overlay"]["affects_contact_events"] is False
