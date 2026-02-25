from pathlib import Path

import cv2
import numpy as np
import pytest

from kitchenguard.detector import (
    HSVColorDetector,
    draw_detections,
    render_detection_video,
)
from kitchenguard.synthetic_fixture import (
    FRAME_COUNT,
    generate_fixture,
    inspect_video,
    render_frame,
    target_center,
)


def test_green_target_produces_expected_detection() -> None:
    frame_index = 70
    frame = render_frame(frame_index)
    detector = HSVColorDetector()

    detections = detector.detect(frame)

    assert len(detections) == 1
    detection = detections[0]
    expected_x, expected_y = target_center(frame_index)
    center_x, center_y = detection.box.centroid
    assert center_x == pytest.approx(expected_x, abs=1.0)
    assert center_y == pytest.approx(expected_y, abs=1.0)
    assert detection.label == "colored_target"


def test_wrong_colored_target_produces_no_detection() -> None:
    frame = np.full((360, 640, 3), 32, dtype=np.uint8)
    cv2.circle(frame, (320, 180), 18, (0, 0, 255), thickness=-1)

    assert HSVColorDetector().detect(frame) == []


def test_small_green_noise_is_rejected() -> None:
    frame = np.full((360, 640, 3), 32, dtype=np.uint8)
    cv2.circle(frame, (320, 180), 4, (0, 255, 0), thickness=-1)

    assert HSVColorDetector().detect(frame) == []


def test_detection_annotation_does_not_mutate_input() -> None:
    frame = render_frame(70)
    detections = HSVColorDetector().detect(frame)
    original = frame.copy()

    annotated = draw_detections(frame, detections)

    assert np.array_equal(frame, original)
    assert not np.array_equal(annotated, original)


def test_fixture_has_exactly_one_detection_per_frame(tmp_path: Path) -> None:
    input_path = tmp_path / "fixture.mp4"
    output_path = tmp_path / "detections.mp4"
    input_report = generate_fixture(input_path)

    report = render_detection_video(input_path, output_path, HSVColorDetector())
    output_report = inspect_video(output_path)

    assert report.frame_count == FRAME_COUNT
    assert report.exactly_one_frames == FRAME_COUNT
    assert report.zero_detection_frames == 0
    assert report.multiple_detection_frames == 0
    assert report.total_detections == FRAME_COUNT
    assert output_report.frame_count == input_report.frame_count
    assert output_report.fps == pytest.approx(input_report.fps)
    assert (output_report.width, output_report.height) == (
        input_report.width,
        input_report.height,
    )
