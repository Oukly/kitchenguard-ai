import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from kitchenguard.ml_dataset import (
    freeze_target_candidate_manifests,
    load_selected_metadata,
    sample_video_frames,
    select_open_images,
    validate_yolo_dataset,
)


def write_annotations(path: Path) -> None:
    fieldnames = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax"]
    rows = [
        ["a", "/m/0k65p", "0.1", "0.4", "0.1", "0.5"],
        ["b", "/m/0dt3t", "0.2", "0.5", "0.2", "0.6"],
        ["c", "/m/050gv4", "0.1", "0.9", "0.4", "0.9"],
        ["d", "/m/0p833", "0.2", "0.5", "0.2", "0.7"],
    ]
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(fieldnames)
        writer.writerows(rows)


def test_open_images_selection_balances_classes_and_clean_negatives(
    tmp_path: Path,
) -> None:
    annotations = tmp_path / "boxes.csv"
    write_annotations(annotations)

    groups = select_open_images(
        annotations,
        per_class_images=1,
        hard_negative_images=1,
    )

    assert {group.image_id for group in groups} == {"a", "b", "c", "d"}
    negative = next(group for group in groups if group.image_id == "d")
    assert negative.target_boxes == ()
    assert negative.hard_negative_labels == ("/m/0p833",)


def test_metadata_requires_listed_cc_by_2(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.csv"
    metadata.write_text(
        "ImageID,License,OriginalURL,OriginalLandingURL,Author,Title\n"
        "a,https://creativecommons.org/licenses/by/2.0/,u,l,author,title\n",
        encoding="utf-8",
    )

    loaded = load_selected_metadata(metadata, {"a"})

    assert loaded["a"]["author"] == "author"

    with pytest.raises(ValueError, match="Missing attribution"):
        load_selected_metadata(metadata, {"missing"})


def test_video_sampling_is_bounded_and_writes_manifest(tmp_path: Path) -> None:
    video_path = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter.fourcc(*"mp4v"), 10.0, (64, 48)
    )
    assert writer.isOpened()
    for index in range(20):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        cv2.circle(frame, (5 + index * 2, 24), 4, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    manifest = sample_video_frames(
        video_path,
        tmp_path / "frames",
        max_frames=5,
        duplicate_hamming_distance=0,
    )

    assert manifest.exists()
    assert len(tuple((tmp_path / "frames").glob("*.jpg"))) <= 5
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    assert raw["frames"][0]["frame_index"] == 0
    assert raw["frames"][-1]["frame_index"] == 19


def test_yolo_dataset_validation_rejects_out_of_range_box(tmp_path: Path) -> None:
    image_dir = tmp_path / "images" / "train"
    label_dir = tmp_path / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    cv2.imwrite(str(image_dir / "a.jpg"), np.zeros((20, 20, 3), dtype=np.uint8))
    (label_dir / "a.txt").write_text("0 0.5 0.5 1.2 0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="outside"):
        validate_yolo_dataset(tmp_path)


def test_yolo_dataset_validation_allows_serialized_edge_rounding(
    tmp_path: Path,
) -> None:
    image_dir = tmp_path / "images" / "train"
    label_dir = tmp_path / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    cv2.imwrite(str(image_dir / "a.jpg"), np.zeros((20, 20, 3), dtype=np.uint8))
    (label_dir / "a.txt").write_text(
        "0 0.70108697 0.23632812 0.20031053 0.47265625\n",
        encoding="utf-8",
    )

    report = validate_yolo_dataset(tmp_path)

    assert report["images"] == 1


def test_yolo_dataset_validation_rejects_duplicate_content_across_splits(
    tmp_path: Path,
) -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    for split in ("train", "validation"):
        image_dir = tmp_path / "images" / split
        label_dir = tmp_path / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        cv2.imwrite(str(image_dir / f"{split}.png"), image)
        (label_dir / f"{split}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n",
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match="Duplicate image content"):
        validate_yolo_dataset(tmp_path)


def test_yolo_dataset_validation_rejects_whole_video_split_leak(
    tmp_path: Path,
) -> None:
    for index, split in enumerate(("train", "test")):
        image_dir = tmp_path / "images" / split
        label_dir = tmp_path / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        image_path = image_dir / f"IMG_9000_{index:06d}.png"
        cv2.imwrite(
            str(image_path),
            np.full((20, 20, 3), index * 30, dtype=np.uint8),
        )
        (label_dir / f"{image_path.stem}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n",
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match="Source video IMG_9000"):
        validate_yolo_dataset(tmp_path)


def test_candidate_registry_removes_local_source_path(tmp_path: Path) -> None:
    candidates = tmp_path / "candidates" / "train"
    candidates.mkdir(parents=True)
    source_hash = "a" * 64
    (candidates / "IMG_1_frames.json").write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "source_video": "/private/local/IMG_1.MOV",
                        "source_video_sha256": source_hash,
                        "frame_index": 4,
                        "timestamp_s": 0.4,
                        "image": "IMG_1_000004.jpg",
                        "sha256": "b" * 64,
                        "difference_hash": "0" * 16,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    splits = tmp_path / "splits.json"
    splits.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "filename": "IMG_1.MOV",
                        "role": "adaptation_train",
                        "sha256": source_hash,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "registry.json"

    freeze_target_candidate_manifests(candidates, splits, output)

    registry = json.loads(output.read_text(encoding="utf-8"))
    assert registry["videos"][0]["source_video"] == "IMG_1.MOV"
    assert "/private/local" not in output.read_text(encoding="utf-8")
