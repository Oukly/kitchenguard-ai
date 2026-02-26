import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from kitchenguard.ml_dataset import (
    assemble_yolo_dataset,
    merge_reviewed_yolo_export,
    quarantine_flagged_hard_negatives,
    validate_yolo_dataset,
    write_yolo_review_pages,
)


def _write_split(root: Path, split: str, stem: str, class_id: int) -> None:
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(
        str(image_dir / f"{stem}.jpg"),
        np.full(
            (32, 48, 3),
            sum(stem.encode("utf-8")) % 256,
            dtype=np.uint8,
        ),
    )
    (label_dir / f"{stem}.txt").write_text(
        f"{class_id} 0.50000000 0.50000000 0.50000000 0.50000000\n",
        encoding="utf-8",
    )


def test_assemble_yolo_dataset_adds_only_target_training_frames(
    tmp_path: Path,
) -> None:
    public = tmp_path / "public"
    target = tmp_path / "target"
    for split in ("train", "validation", "test"):
        _write_split(public, split, f"public_{split}", 2)
    _write_split(target, "train", "target_train", 0)

    output = tmp_path / "adapted"
    manifest = assemble_yolo_dataset(
        public,
        output,
        additional_train_root=target,
    )

    assert manifest.is_file()
    assert len(list((output / "images" / "train").glob("*.jpg"))) == 2
    assert len(list((output / "images" / "validation").glob("*.jpg"))) == 1
    assert len(list((output / "images" / "test").glob("*.jpg"))) == 1
    assert (output / "images" / "train" / "target_target_train.jpg").is_file()
    report = validate_yolo_dataset(output)
    assert report["images"] == 4
    assert report["instances_by_class"] == {
        "hand": 1,
        "utensil": 0,
        "food_container": 3,
    }


def test_write_yolo_review_pages_renders_all_images(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    for index in range(21):
        _write_split(dataset, "train", f"frame_{index}", index % 3)

    report = write_yolo_review_pages(
        dataset,
        "train",
        tmp_path / "review",
    )

    assert report.is_file()
    assert (tmp_path / "review" / "train_001.jpg").is_file()
    assert (tmp_path / "review" / "train_002.jpg").is_file()


def test_merge_reviewed_export_replaces_used_classes_and_retains_others(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    _write_split(base, "test", "frame_a", 1)
    _write_split(base, "test", "frame_b", 1)
    reviewed_zip = tmp_path / "reviewed.zip"
    with zipfile.ZipFile(reviewed_zip, "w") as archive:
        archive.writestr(
            "labels/train/frame_a.txt",
            "0 0.4 0.4 0.2 0.2\n2 0.5 0.5 0.4 0.4\n",
        )
        archive.writestr(
            "labels/train/frame_b.txt",
            "2 0.5 0.5 0.4 0.4\n",
        )

    report_path = merge_reviewed_yolo_export(
        base,
        reviewed_zip,
        tmp_path / "merged",
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["reviewed_classes"] == ["hand", "food_container"]
    assert report["ai_retained_classes"] == ["utensil"]
    frame_a = (tmp_path / "merged/labels/test/frame_a.txt").read_text()
    frame_b = (tmp_path / "merged/labels/test/frame_b.txt").read_text()
    assert {int(line.split()[0]) for line in frame_a.splitlines()} == {0, 1, 2}
    assert {int(line.split()[0]) for line in frame_b.splitlines()} == {1, 2}


def test_quarantine_flagged_hard_negatives_is_recoverable(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "open_images"
    for split in ("train", "validation", "test"):
        _write_split(dataset, split, f"{split}_negative", 0)
        label_path = dataset / "labels" / split / f"{split}_negative.txt"
        label_path.write_text("", encoding="utf-8")
        manifest = {
            "images": [
                {
                    "image_id": f"{split}_negative",
                    "image_path": f"images/{split}/{split}_negative.jpg",
                    "label_path": f"labels/{split}/{split}_negative.txt",
                    "target_box_count": 0,
                }
            ]
        }
        (dataset / f"open_images_{split}_manifest.json").write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )
    audit = {
        "method": "local_zero_shot_object_detection",
        "model_id": "fake",
        "model_revision": "test",
        "images": 1,
        "records": [
            {
                "image": "train_train_negative.jpg",
                "labels": [{"class_name": "hand"}],
            }
        ],
    }
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")

    report = quarantine_flagged_hard_negatives(
        dataset,
        audit_path,
        tmp_path / "quarantine",
    )

    assert report.is_file()
    assert not (dataset / "images" / "train" / "train_negative.jpg").exists()
    assert (tmp_path / "quarantine" / "images" / "train" / "train_negative.jpg").is_file()
