import json
from pathlib import Path

import pytest

from kitchenguard.detection_parity import compare_detection_jsonl


def write_detections(path: Path, detections: list[dict[str, object]]) -> None:
    path.write_text(
        json.dumps({"frame_index": 0, "detections": detections}) + "\n",
        encoding="utf-8",
    )


def test_detection_parity_is_independent_of_output_order(tmp_path: Path) -> None:
    first = {
        "class_id": 0,
        "confidence": 0.9,
        "box": [10, 10, 30, 30],
    }
    second = {
        "class_id": 1,
        "confidence": 0.8,
        "box": [40, 10, 60, 30],
    }
    reference = tmp_path / "reference.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    write_detections(reference, [first, second])
    write_detections(candidate, [second, first])

    report = compare_detection_jsonl(reference, candidate)

    assert report["passed"] is True
    assert report["minimum_box_iou"] == 1.0
    assert report["matched_detections"] == 2


def test_detection_parity_rejects_shifted_box(tmp_path: Path) -> None:
    reference = tmp_path / "reference.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    write_detections(
        reference,
        [{"class_id": 0, "confidence": 0.9, "box": [10, 10, 30, 30]}],
    )
    write_detections(
        candidate,
        [{"class_id": 0, "confidence": 0.9, "box": [12, 10, 32, 30]}],
    )

    with pytest.raises(ValueError, match="Box parity"):
        compare_detection_jsonl(reference, candidate)
