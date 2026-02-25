from pathlib import Path

from kitchenguard.calibration import extract_calibration_frame
from kitchenguard.synthetic_fixture import generate_fixture, target_center


def test_extract_calibration_frame_and_hsv_sample(tmp_path: Path) -> None:
    input_path = tmp_path / "fixture.mp4"
    output_path = tmp_path / "reference.png"
    frame_index = 70
    generate_fixture(input_path)

    report = extract_calibration_frame(
        input_path,
        output_path,
        frame_index=frame_index,
        sample_point=target_center(frame_index),
    )

    assert output_path.exists()
    assert report.frame_count == 120
    assert report.fps == 10.0
    assert (report.width, report.height) == (640, 360)
    assert report.sample_hsv is not None
    hue, saturation, value = report.sample_hsv
    assert 45 <= hue <= 85
    assert saturation >= 120
    assert value >= 120


def test_calibration_rejects_sample_outside_frame(tmp_path: Path) -> None:
    input_path = tmp_path / "fixture.mp4"
    generate_fixture(input_path)

    try:
        extract_calibration_frame(
            input_path,
            tmp_path / "reference.png",
            frame_index=0,
            sample_point=(640, 100),
        )
    except ValueError as error:
        assert "outside video frame" in str(error)
    else:
        raise AssertionError("Expected an out-of-frame sample to fail")
