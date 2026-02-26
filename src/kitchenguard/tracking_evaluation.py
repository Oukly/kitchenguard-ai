"""TrackEval-backed metrics for the staged KitchenGuard tracking case study."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from trackeval.metrics import CLEAR, HOTA, Identity

from kitchenguard.ml_dataset import CLASS_IDS
from kitchenguard.types import BoundingBox


def _read_frames(path: Path, *, predicted: bool) -> dict[int, list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Tracking annotations not found: {path}")
    frames: dict[int, list[dict[str, Any]]] = {}
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        try:
            row = cast("dict[str, Any]", json.loads(line))
            frame_index = int(row["frame_index"])
            objects = cast(
                "list[dict[str, Any]]",
                row["tracks"],
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Invalid tracking JSONL row at {path}:{line_number}"
            ) from error
        if frame_index < 0 or frame_index in frames:
            raise ValueError(f"Duplicate or negative frame index at {path}:{line_number}")
        normalized: list[dict[str, Any]] = []
        for item in objects:
            track_key = "temporary_track_id" if predicted else "track_id"
            try:
                track_id = int(item[track_key])
                class_id = int(item["class_id"])
                box_values = tuple(int(value) for value in item["box"])
                box = BoundingBox(*box_values)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid tracked object at {path}:{line_number}"
                ) from error
            if track_id < 0 or class_id not in CLASS_IDS.values():
                raise ValueError(
                    f"Invalid track or class ID at {path}:{line_number}"
                )
            normalized.append(
                {"track_id": track_id, "class_id": class_id, "box": box}
            )
        frames[frame_index] = normalized
    return frames


def _box_iou(left: BoundingBox, right: BoundingBox) -> float:
    width = max(0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min))
    height = max(0, min(left.y_max, right.y_max) - max(left.y_min, right.y_min))
    intersection = width * height
    if intersection == 0:
        return 0.0
    union = left.width * left.height + right.width * right.height - intersection
    return intersection / union


def _metric_data(
    ground_truth: Mapping[int, list[dict[str, Any]]],
    predictions: Mapping[int, list[dict[str, Any]]],
    *,
    class_id: int | None,
) -> dict[str, Any]:
    max_frame = max((*ground_truth.keys(), *predictions.keys()), default=-1)
    gt_identity_map: dict[tuple[int, int], int] = {}
    predicted_identity_map: dict[tuple[int, int], int] = {}
    gt_ids: list[NDArray[np.int64]] = []
    tracker_ids: list[NDArray[np.int64]] = []
    similarities: list[NDArray[np.float64]] = []
    for frame_index in range(max_frame + 1):
        gt_items = [
            item
            for item in ground_truth.get(frame_index, [])
            if class_id is None or item["class_id"] == class_id
        ]
        predicted_items = [
            item
            for item in predictions.get(frame_index, [])
            if class_id is None or item["class_id"] == class_id
        ]
        gt_frame_ids: list[int] = []
        tracker_frame_ids: list[int] = []
        for item in gt_items:
            key = (int(item["class_id"]), int(item["track_id"]))
            gt_frame_ids.append(gt_identity_map.setdefault(key, len(gt_identity_map)))
        for item in predicted_items:
            key = (int(item["class_id"]), int(item["track_id"]))
            tracker_frame_ids.append(
                predicted_identity_map.setdefault(key, len(predicted_identity_map))
            )
        similarity = np.zeros((len(gt_items), len(predicted_items)), dtype=np.float64)
        for gt_index, gt_item in enumerate(gt_items):
            for predicted_index, predicted_item in enumerate(predicted_items):
                if gt_item["class_id"] == predicted_item["class_id"]:
                    similarity[gt_index, predicted_index] = _box_iou(
                        cast("BoundingBox", gt_item["box"]),
                        cast("BoundingBox", predicted_item["box"]),
                    )
        gt_ids.append(np.asarray(gt_frame_ids, dtype=np.int64))
        tracker_ids.append(np.asarray(tracker_frame_ids, dtype=np.int64))
        similarities.append(similarity)
    return {
        "num_tracker_dets": sum(len(value) for value in tracker_ids),
        "num_gt_dets": sum(len(value) for value in gt_ids),
        "num_gt_ids": len(gt_identity_map),
        "num_tracker_ids": len(predicted_identity_map),
        "num_timesteps": max_frame + 1,
        "gt_ids": gt_ids,
        "tracker_ids": tracker_ids,
        "similarity_scores": similarities,
    }


def _evaluate_metric_data(data: dict[str, Any]) -> dict[str, float | int]:
    hota_metric = HOTA({"PRINT_CONFIG": False})
    identity_metric = Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})
    clear_metric = CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False})
    hota = cast("dict[str, Any]", hota_metric.eval_sequence(data))
    identity = cast("dict[str, Any]", identity_metric.eval_sequence(data))
    clear = cast("dict[str, Any]", clear_metric.eval_sequence(data))
    return {
        "hota": float(np.mean(cast("NDArray[np.float64]", hota["HOTA"]))),
        "idf1": float(identity["IDF1"]),
        "id_switches": int(clear["IDSW"]),
        "fragmentations": int(clear["Frag"]),
        "track_recall": float(clear["CLR_Re"]),
        "mota": float(clear["MOTA"]),
        "ground_truth_detections": int(data["num_gt_dets"]),
        "predicted_detections": int(data["num_tracker_dets"]),
        "ground_truth_tracks": int(data["num_gt_ids"]),
        "predicted_tracks": int(data["num_tracker_ids"]),
    }


def evaluate_tracking_case_study(
    ground_truth_path: Path,
    predictions_path: Path,
    output_path: Path,
) -> dict[str, object]:
    """Evaluate fixed annotations and predictions without claiming a MOT benchmark."""
    ground_truth = _read_frames(ground_truth_path, predicted=False)
    predictions = _read_frames(predictions_path, predicted=True)
    report: dict[str, object] = {
        "evaluation_name": "Staged KitchenGuard Tracking Case Study",
        "iou_threshold": 0.5,
        "overall": _evaluate_metric_data(
            _metric_data(ground_truth, predictions, class_id=None)
        ),
        "per_class": {
            class_name: _evaluate_metric_data(
                _metric_data(ground_truth, predictions, class_id=class_id)
            )
            for class_name, class_id in CLASS_IDS.items()
        },
        "interpretation_boundary": (
            "These metrics describe fixed-camera staged recordings and are not "
            "a general multi-object tracking benchmark."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
