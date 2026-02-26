from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from kitchenguard.autolabel import (
    RawAutoLabel,
    run_autolabel,
    select_auto_labels,
)


class FakeAutoLabelDetector:
    model_id: str = "fake"
    model_revision: str | None = "test"

    def predict(self, image: Image.Image) -> list[RawAutoLabel]:
        del image
        return [
            RawAutoLabel("a human hand", 0.9, (5.0, 5.0, 25.0, 25.0)),
            RawAutoLabel("a white ceramic plate", 0.8, (10.0, 30.0, 60.0, 50.0)),
            RawAutoLabel("a bowl", 0.4, (11.0, 30.0, 59.0, 50.0)),
        ]


def test_auto_label_selection_suppresses_perfume_confusion() -> None:
    labels = select_auto_labels(
        [
            RawAutoLabel("a metal dining fork", 0.8, (60.0, 10.0, 80.0, 80.0)),
            RawAutoLabel("a perfume bottle", 0.9, (55.0, 5.0, 85.0, 85.0)),
            RawAutoLabel("a human hand", 0.9, (40.0, 5.0, 75.0, 40.0)),
        ],
        image_width=100,
        image_height=100,
    )

    assert [(label.class_name, label.confidence) for label in labels] == [
        ("hand", 0.9)
    ]


def test_auto_label_selection_deduplicates_same_class() -> None:
    labels = select_auto_labels(
        [
            RawAutoLabel("a white ceramic plate", 0.8, (10.0, 10.0, 80.0, 80.0)),
            RawAutoLabel("a bowl", 0.6, (11.0, 11.0, 79.0, 79.0)),
        ],
        image_width=100,
        image_height=100,
    )

    assert len(labels) == 1
    assert labels[0].source_prompt == "a white ceramic plate"


def test_auto_label_selection_uses_stricter_utensil_threshold() -> None:
    labels = select_auto_labels(
        [
            RawAutoLabel("a metal dining fork", 0.39, (10.0, 10.0, 80.0, 20.0)),
            RawAutoLabel("a human hand", 0.39, (10.0, 30.0, 80.0, 80.0)),
        ],
        image_width=100,
        image_height=100,
    )

    assert [label.class_name for label in labels] == ["hand"]


def test_auto_label_run_writes_reviewable_yolo_dataset(tmp_path: Path) -> None:
    images = tmp_path / "input"
    images.mkdir()
    cv2.imwrite(
        str(images / "frame.jpg"),
        np.zeros((64, 80, 3), dtype=np.uint8),
    )

    report = run_autolabel(
        images,
        tmp_path / "output",
        FakeAutoLabelDetector(),
        split="train",
    )

    assert report["images"] == 1
    assert report["requires_human_review"] is True
    label_lines = (
        tmp_path / "output" / "labels" / "train" / "frame.txt"
    ).read_text(encoding="utf-8").splitlines()
    assert len(label_lines) == 2
    assert label_lines[0].startswith("0 ")
    assert label_lines[1].startswith("2 ")
    assert (tmp_path / "output" / "previews" / "page_001.jpg").is_file()
