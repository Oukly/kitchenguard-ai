from pathlib import Path

import cv2
import numpy as np

from kitchenguard.detection_evaluation import select_confidence_threshold
from kitchenguard.types import BoundingBox, Detection


class FakeDetector:
    def detect(self, frame: np.ndarray) -> list[Detection]:
        del frame
        return [
            Detection(BoundingBox(10, 10, 30, 30), "hand", 0.9, 0),
            Detection(BoundingBox(35, 35, 50, 50), "hand", 0.1, 0),
        ]


def test_select_confidence_threshold_balances_precision_and_recall(
    tmp_path: Path,
) -> None:
    image_dir = tmp_path / "images" / "test"
    label_dir = tmp_path / "labels" / "test"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    assert cv2.imwrite(
        str(image_dir / "frame.jpg"),
        np.zeros((64, 64, 3), dtype=np.uint8),
    )
    (label_dir / "frame.txt").write_text(
        "0 0.3125 0.3125 0.3125 0.3125\n",
        encoding="utf-8",
    )

    report = select_confidence_threshold(
        FakeDetector(),
        tmp_path,
        "test",
        tmp_path / "threshold.json",
        thresholds=(0.05, 0.5),
    )

    assert report["selected_threshold"] == 0.5
    assert report["represented_classes"] == ["hand"]
    selected = report["selected"]
    assert isinstance(selected, dict)
    assert selected["macro_recall"] == 1.0
