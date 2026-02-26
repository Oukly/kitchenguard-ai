"""Order-independent parity checks for detector JSONL outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from kitchenguard.types import BoundingBox


def _iou(left: BoundingBox, right: BoundingBox) -> float:
    width = max(0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min))
    height = max(0, min(left.y_max, right.y_max) - max(left.y_min, right.y_min))
    intersection = width * height
    if intersection == 0:
        return 0.0
    union = left.width * left.height + right.width * right.height - intersection
    return intersection / union


def _load_rows(path: Path) -> list[dict[str, Any]]:
    try:
        return [
            cast("dict[str, Any]", json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read detection JSONL {path}: {error}") from error


def compare_detection_jsonl(
    reference_path: Path,
    candidate_path: Path,
    *,
    minimum_iou: float = 0.99,
    maximum_score_difference: float = 1e-4,
) -> dict[str, object]:
    """Match predictions by class and box instead of relying on unstable row order."""
    if not 0.0 <= minimum_iou <= 1.0:
        raise ValueError("minimum_iou must be within [0, 1]")
    if maximum_score_difference < 0.0:
        raise ValueError("maximum_score_difference must be non-negative")
    reference_rows = _load_rows(reference_path)
    candidate_rows = _load_rows(candidate_path)
    if len(reference_rows) != len(candidate_rows):
        raise ValueError(
            f"Frame count differs: reference={len(reference_rows)}, "
            f"candidate={len(candidate_rows)}"
        )
    matched = 0
    worst_iou = 1.0
    maximum_measured_score_difference = 0.0
    for reference_row, candidate_row in zip(
        reference_rows,
        candidate_rows,
        strict=True,
    ):
        frame_index = int(reference_row["frame_index"])
        if frame_index != int(candidate_row["frame_index"]):
            raise ValueError(f"Frame order differs at reference frame {frame_index}")
        reference = cast("list[dict[str, Any]]", reference_row["detections"])
        remaining = list(cast("list[dict[str, Any]]", candidate_row["detections"]))
        if len(reference) != len(remaining):
            raise ValueError(
                f"Detection count differs at frame {frame_index}: "
                f"reference={len(reference)}, candidate={len(remaining)}"
            )
        for expected in reference:
            expected_class = int(expected["class_id"])
            expected_box = BoundingBox(*(int(value) for value in expected["box"]))
            compatible = [
                (index, value)
                for index, value in enumerate(remaining)
                if int(value["class_id"]) == expected_class
            ]
            if not compatible:
                raise ValueError(
                    f"No class {expected_class} match at frame {frame_index}"
                )
            selected_index, selected = max(
                compatible,
                key=lambda indexed: _iou(
                    expected_box,
                    BoundingBox(
                        *(int(value) for value in indexed[1]["box"])
                    ),
                ),
            )
            measured_iou = _iou(
                expected_box,
                BoundingBox(*(int(value) for value in selected["box"])),
            )
            score_difference = abs(
                float(expected["confidence"]) - float(selected["confidence"])
            )
            if measured_iou < minimum_iou:
                raise ValueError(
                    f"Box parity failed at frame {frame_index}: "
                    f"IoU={measured_iou:.8f} < {minimum_iou:.8f}"
                )
            if score_difference > maximum_score_difference:
                raise ValueError(
                    f"Score parity failed at frame {frame_index}: "
                    f"difference={score_difference:.8f} > "
                    f"{maximum_score_difference:.8f}"
                )
            remaining.pop(selected_index)
            matched += 1
            worst_iou = min(worst_iou, measured_iou)
            maximum_measured_score_difference = max(
                maximum_measured_score_difference,
                score_difference,
            )
    return {
        "frames": len(reference_rows),
        "matched_detections": matched,
        "minimum_box_iou": worst_iou,
        "maximum_score_difference": maximum_measured_score_difference,
        "required_minimum_box_iou": minimum_iou,
        "allowed_maximum_score_difference": maximum_score_difference,
        "passed": True,
    }
