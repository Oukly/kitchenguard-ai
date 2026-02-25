import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from kitchenguard.synthetic_fixture import generate_fixture, inspect_video
from kitchenguard.zones import (
    Zone,
    ZoneConfig,
    contains_point,
    draw_zones,
    load_zone_config,
    render_zone_video,
)


@pytest.fixture
def source_zone() -> Zone:
    return Zone(
        name="source",
        polygon=((80, 100), (240, 100), (240, 260), (80, 260)),
        color_bgr=(0, 165, 255),
    )


def test_point_inside_polygon(source_zone: Zone) -> None:
    assert contains_point(source_zone, (160, 180))


def test_point_outside_polygon(source_zone: Zone) -> None:
    assert not contains_point(source_zone, (300, 180))


def test_polygon_boundary_counts_as_inside(source_zone: Zone) -> None:
    assert contains_point(source_zone, (80, 180))


def test_zone_config_rejects_point_outside_frame(source_zone: Zone) -> None:
    invalid_zone = Zone(
        name="invalid",
        polygon=((0, 0), (640, 0), (10, 10)),
        color_bgr=(0, 0, 255),
    )

    with pytest.raises(ValueError, match="outside configured frame"):
        ZoneConfig(frame_width=640, frame_height=360, zones=(source_zone, invalid_zone))


def test_load_zone_config_rejects_duplicate_names(tmp_path: Path) -> None:
    path = tmp_path / "zones.json"
    zone = {
        "name": "source",
        "polygon": [[10, 10], [20, 10], [20, 20]],
        "color_bgr": [0, 165, 255],
    }
    path.write_text(
        json.dumps({"frame_width": 100, "frame_height": 100, "zones": [zone, zone]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unique"):
        load_zone_config(path)


def test_draw_zones_returns_annotated_copy(source_zone: Zone) -> None:
    config = ZoneConfig(frame_width=640, frame_height=360, zones=(source_zone,))
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    annotated = draw_zones(frame, config)

    assert annotated.shape == frame.shape
    assert not np.shares_memory(annotated, frame)
    assert np.count_nonzero(annotated) > 0
    assert np.count_nonzero(frame) == 0


def test_zone_overlay_preserves_video_properties(tmp_path: Path) -> None:
    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "zones.mp4"
    config_path = Path("configs/demo_zones.json")
    input_report = generate_fixture(input_path)

    overlay_report = render_zone_video(input_path, config_path, output_path)
    output_report = inspect_video(output_path)

    assert overlay_report.frame_count == input_report.frame_count
    assert overlay_report.zone_count == 2
    assert output_report.frame_count == input_report.frame_count
    assert output_report.fps == pytest.approx(input_report.fps)
    assert (output_report.width, output_report.height) == (
        input_report.width,
        input_report.height,
    )

    input_capture = cv2.VideoCapture(str(input_path))
    output_capture = cv2.VideoCapture(str(output_path))
    try:
        input_ok, input_frame = input_capture.read()
        output_ok, output_frame = output_capture.read()
    finally:
        input_capture.release()
        output_capture.release()

    assert input_ok and output_ok
    assert not np.array_equal(input_frame, output_frame)
