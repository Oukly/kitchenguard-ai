"""Small reproducible detector evaluator for KitchenGuard's three-class taxonomy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.ml_dataset import CLASS_IDS
from kitchenguard.types import BoundingBox, Detection


class EvaluatedDetector(Protocol):
    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        ...


@dataclass(frozen=True, slots=True)
class GroundTruth:
    image_id: str
    class_id: int
    box: BoundingBox


@dataclass(frozen=True, slots=True)
class ScoredPrediction:
    image_id: str
    detection: Detection


def box_iou(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(
        0,
        min(left.x_max, right.x_max) - max(left.x_min, right.x_min),
    )
    intersection_height = max(
        0,
        min(left.y_max, right.y_max) - max(left.y_min, right.y_min),
    )
    intersection = intersection_width * intersection_height
    if intersection == 0:
        return 0.0
    union = (
        left.width * left.height
        + right.width * right.height
        - intersection
    )
    return intersection / union


def _load_ground_truth(
    dataset_root: Path,
    split: str,
) -> tuple[list[tuple[Path, NDArray[np.uint8]]], list[GroundTruth]]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Missing YOLO split directories for {split}")
    images: list[tuple[Path, NDArray[np.uint8]]] = []
    ground_truth: list[GroundTruth] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable evaluation image: {image_path}")
        typed_image = cast("NDArray[np.uint8]", image)
        images.append((image_path, typed_image))
        height, width = typed_image.shape[:2]
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing evaluation label: {label_path}")
        for line in label_path.read_text(encoding="utf-8").splitlines():
            class_text, center_x, center_y, box_width, box_height = line.split()
            class_id = int(class_text)
            normalized = tuple(
                float(value) for value in (center_x, center_y, box_width, box_height)
            )
            x_min = max(0, int(np.floor((normalized[0] - normalized[2] / 2) * width)))
            y_min = max(0, int(np.floor((normalized[1] - normalized[3] / 2) * height)))
            x_max = min(width, int(np.ceil((normalized[0] + normalized[2] / 2) * width)))
            y_max = min(height, int(np.ceil((normalized[1] + normalized[3] / 2) * height)))
            ground_truth.append(
                GroundTruth(
                    image_id=image_path.stem,
                    class_id=class_id,
                    box=BoundingBox(x_min, y_min, x_max, y_max),
                )
            )
    return images, ground_truth


def _average_precision(recalls: list[float], precisions: list[float]) -> float:
    if not recalls:
        return 0.0
    interpolated = []
    for recall_threshold in np.linspace(0.0, 1.0, 101):
        candidates = [
            precision
            for recall, precision in zip(recalls, precisions, strict=True)
            if recall >= recall_threshold
        ]
        interpolated.append(max(candidates, default=0.0))
    return float(np.mean(interpolated))


def _class_metrics(
    class_id: int,
    predictions: list[ScoredPrediction],
    ground_truth: list[GroundTruth],
    iou_threshold: float,
) -> dict[str, float | int]:
    class_ground_truth = [
        value for value in ground_truth if value.class_id == class_id
    ]
    by_image: dict[str, list[tuple[int, GroundTruth]]] = {}
    for index, value in enumerate(class_ground_truth):
        by_image.setdefault(value.image_id, []).append((index, value))
    class_predictions = sorted(
        (
            value
            for value in predictions
            if value.detection.class_id == class_id
        ),
        key=lambda value: value.detection.confidence,
        reverse=True,
    )
    matched: set[int] = set()
    true_positives = 0
    false_positives = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for prediction in class_predictions:
        candidates = sorted(
            (
                (box_iou(prediction.detection.box, truth.box), index)
                for index, truth in by_image.get(prediction.image_id, [])
                if index not in matched
            ),
            reverse=True,
        )
        if candidates and candidates[0][0] >= iou_threshold:
            matched.add(candidates[0][1])
            true_positives += 1
        else:
            false_positives += 1
        recalls.append(
            true_positives / len(class_ground_truth) if class_ground_truth else 0.0
        )
        precisions.append(true_positives / (true_positives + false_positives))
    false_negatives = len(class_ground_truth) - true_positives
    return {
        "ground_truth": len(class_ground_truth),
        "predictions": len(class_predictions),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": (
            true_positives / (true_positives + false_positives)
            if true_positives + false_positives
            else 0.0
        ),
        "recall": (
            true_positives / len(class_ground_truth)
            if class_ground_truth
            else 0.0
        ),
        "average_precision": _average_precision(recalls, precisions),
    }


def evaluate_detector(
    detector: EvaluatedDetector,
    dataset_root: Path,
    split: str,
    output_path: Path,
) -> dict[str, object]:
    """Evaluate a detector at COCO IoU thresholds and persist raw failures."""
    images, ground_truth = _load_ground_truth(dataset_root, split)
    predictions: list[ScoredPrediction] = []
    for image_path, image in images:
        predictions.extend(
            ScoredPrediction(image_path.stem, detection)
            for detection in detector.detect(image)
        )
    thresholds = [round(value, 2) for value in np.arange(0.5, 1.0, 0.05)]
    per_threshold: dict[str, dict[str, dict[str, float | int]]] = {}
    for threshold in thresholds:
        per_threshold[f"{threshold:.2f}"] = {
            name: _class_metrics(class_id, predictions, ground_truth, threshold)
            for name, class_id in CLASS_IDS.items()
        }
    ap50_values = [
        float(per_threshold["0.50"][name]["average_precision"])
        for name in CLASS_IDS
    ]
    all_ap_values = [
        float(per_threshold[f"{threshold:.2f}"][name]["average_precision"])
        for threshold in thresholds
        for name in CLASS_IDS
    ]
    report: dict[str, object] = {
        "split": split,
        "images": len(images),
        "ground_truth_instances": len(ground_truth),
        "predictions": len(predictions),
        "map50": float(np.mean(ap50_values)),
        "map50_95": float(np.mean(all_ap_values)),
        "per_class_at_iou_0_50": per_threshold["0.50"],
        "per_iou_threshold": per_threshold,
        "taxonomy_note": (
            "The unmodified COCO baseline has no hand or plate category; "
            "unsupported classes therefore have zero recall."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
