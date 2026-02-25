from pathlib import Path

import pytest

from kitchenguard.synthetic_fixture import (
    FPS,
    FRAME_COUNT,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    generate_fixture,
    target_center,
)
from kitchenguard.types import BoundingBox, Detection


def test_generated_fixture_opens_with_expected_metadata(tmp_path: Path) -> None:
    output_path = tmp_path / "demo.mp4"

    report = generate_fixture(output_path)

    assert report.path == output_path
    assert report.frame_count == FRAME_COUNT
    assert report.fps == pytest.approx(FPS)
    assert report.width == FRAME_WIDTH
    assert report.height == FRAME_HEIGHT
    assert report.duration_s == pytest.approx(12.0)
    assert output_path.stat().st_size > 0


def test_target_path_starts_outside_and_moves_left_to_right() -> None:
    centers = [target_center(index) for index in range(FRAME_COUNT)]

    assert centers[0] == (30, 180)
    assert centers[-1] == (520, 180)
    assert all(left[0] <= right[0] for left, right in zip(centers, centers[1:], strict=False))


def test_bounding_box_uses_half_open_xyxy_coordinates() -> None:
    detection = Detection(BoundingBox(x_min=10, y_min=20, x_max=30, y_max=50))

    assert detection.box.width == 20
    assert detection.box.height == 30
    assert detection.box.centroid == (20.0, 35.0)


def test_bounding_box_rejects_zero_area() -> None:
    with pytest.raises(ValueError, match="positive width and height"):
        BoundingBox(x_min=10, y_min=20, x_max=10, y_max=50)
