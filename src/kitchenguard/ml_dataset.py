"""Reproducible Open Images selection and target-video frame extraction."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO, cast

import cv2
import numpy as np
import requests
from numpy.typing import NDArray

OPEN_IMAGES_CLASS_MAP = {
    "/m/0k65p": "hand",
    "/m/0dt3t": "utensil",
    "/m/0cmx8": "utensil",
    "/m/04ctx": "utensil",
    "/m/058qzx": "utensil",
    "/m/050gv4": "food_container",
    "/m/04kkgm": "food_container",
    "/m/03hj559": "food_container",
    "/m/0h8n27j": "food_container",
}
OPEN_IMAGES_HARD_NEGATIVE_LABELS = {
    "/m/04dr76w",  # Bottle
    "/m/02p5f1q",  # Coffee cup
    "/m/014trl",  # Cosmetics
    "/m/050k8",  # Mobile phone
    "/m/02jvh9",  # Mug
    "/m/0p833",  # Perfume
    "/m/02s195",  # Vase
}
CLASS_IDS = {"hand": 0, "utensil": 1, "food_container": 2}
OPEN_IMAGES_IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
CC_BY_2_MARKER = "creativecommons.org/licenses/by/2.0"


@dataclass(frozen=True, slots=True)
class OpenImagesBox:
    label_mid: str
    class_name: str | None
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self) -> None:
        values = (self.x_min, self.x_max, self.y_min, self.y_max)
        if any(not 0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"Open Images box coordinates must be within [0, 1]: {values}")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError(f"Open Images box must have positive area: {values}")


@dataclass(frozen=True, slots=True)
class OpenImagesGroup:
    image_id: str
    target_boxes: tuple[OpenImagesBox, ...]
    hard_negative_labels: tuple[str, ...]


@contextmanager
def _open_csv(source: str | Path) -> Iterator[TextIO]:
    source_text = str(source)
    if source_text.startswith(("https://", "http://")):
        response = requests.get(source_text, stream=True, timeout=120)
        response.raise_for_status()
        response.raw.decode_content = True
        wrapper = io.TextIOWrapper(response.raw, encoding="utf-8", newline="")
        try:
            yield wrapper
        finally:
            wrapper.close()
            response.close()
    else:
        with Path(source).open("r", encoding="utf-8", newline="") as local:
            yield local


def _box_from_row(row: dict[str, str]) -> OpenImagesBox:
    label_mid = row["LabelName"]
    return OpenImagesBox(
        label_mid=label_mid,
        class_name=OPEN_IMAGES_CLASS_MAP.get(label_mid),
        x_min=float(row["XMin"]),
        x_max=float(row["XMax"]),
        y_min=float(row["YMin"]),
        y_max=float(row["YMax"]),
    )


def iter_open_images_groups(source: str | Path) -> Iterator[OpenImagesGroup]:
    """Stream grouped relevant annotations without holding the source CSV in memory."""
    with _open_csv(source) as csv_file:
        reader = csv.DictReader(csv_file)
        current_image_id: str | None = None
        relevant_rows: list[OpenImagesBox] = []
        previous_image_id = ""
        for row in reader:
            image_id = row["ImageID"]
            if image_id < previous_image_id:
                raise ValueError("Open Images annotation CSV must be sorted by ImageID")
            previous_image_id = image_id
            if current_image_id is None:
                current_image_id = image_id
            if image_id != current_image_id:
                if relevant_rows:
                    assert current_image_id is not None
                    yield _group_relevant_rows(current_image_id, relevant_rows)
                current_image_id = image_id
                relevant_rows = []
            label_mid = row["LabelName"]
            if label_mid in OPEN_IMAGES_CLASS_MAP or label_mid in OPEN_IMAGES_HARD_NEGATIVE_LABELS:
                relevant_rows.append(_box_from_row(row))
        if current_image_id is not None and relevant_rows:
            yield _group_relevant_rows(current_image_id, relevant_rows)


def _group_relevant_rows(
    image_id: str,
    rows: list[OpenImagesBox],
) -> OpenImagesGroup:
    target_boxes = tuple(row for row in rows if row.class_name is not None)
    negative_labels = tuple(
        sorted({row.label_mid for row in rows if row.label_mid in OPEN_IMAGES_HARD_NEGATIVE_LABELS})
    )
    return OpenImagesGroup(image_id, target_boxes, negative_labels)


def _reservoir_add(
    reservoir: list[OpenImagesGroup],
    value: OpenImagesGroup,
    *,
    seen: int,
    capacity: int,
    randomizer: random.Random,
) -> None:
    if len(reservoir) < capacity:
        reservoir.append(value)
        return
    replacement = randomizer.randrange(seen)
    if replacement < capacity:
        reservoir[replacement] = value


def select_open_images(
    annotations_source: str | Path,
    *,
    per_class_images: int,
    hard_negative_images: int,
    seed: int = 2026,
) -> tuple[OpenImagesGroup, ...]:
    """Select a deterministic balanced subset with fully target-free hard negatives."""
    if per_class_images <= 0:
        raise ValueError("per_class_images must be positive")
    if hard_negative_images < 0:
        raise ValueError("hard_negative_images must be non-negative")
    randomizer = random.Random(seed)
    reservoirs = {name: [] for name in CLASS_IDS}
    seen = {name: 0 for name in CLASS_IDS}
    negatives: list[OpenImagesGroup] = []
    negatives_seen = 0
    for group in iter_open_images_groups(annotations_source):
        present_classes = {
            cast(str, box.class_name) for box in group.target_boxes if box.class_name
        }
        for class_name in present_classes:
            seen[class_name] += 1
            _reservoir_add(
                reservoirs[class_name],
                group,
                seen=seen[class_name],
                capacity=per_class_images,
                randomizer=randomizer,
            )
        if group.hard_negative_labels and not group.target_boxes:
            negatives_seen += 1
            _reservoir_add(
                negatives,
                group,
                seen=negatives_seen,
                capacity=hard_negative_images,
                randomizer=randomizer,
            )
    shortages = {
        class_name: len(values)
        for class_name, values in reservoirs.items()
        if len(values) < per_class_images
    }
    if shortages:
        raise ValueError(f"Open Images source did not satisfy class quotas: {shortages}")
    selected = {
        group.image_id: group for values in (*reservoirs.values(), negatives) for group in values
    }
    return tuple(selected[image_id] for image_id in sorted(selected))


def load_selected_metadata(
    metadata_source: str | Path,
    selected_image_ids: set[str],
) -> dict[str, dict[str, str]]:
    """Read attribution rows for selected images and require listed CC BY 2.0."""
    metadata: dict[str, dict[str, str]] = {}
    with _open_csv(metadata_source) as csv_file:
        for row in csv.DictReader(csv_file):
            image_id = row["ImageID"]
            if image_id not in selected_image_ids:
                continue
            license_url = row.get("License", "")
            if CC_BY_2_MARKER not in license_url:
                raise ValueError(
                    f"Selected image {image_id} is not listed as CC BY 2.0: {license_url}"
                )
            metadata[image_id] = {
                "original_url": row.get("OriginalURL", ""),
                "landing_url": row.get("OriginalLandingURL", ""),
                "license": license_url,
                "author": row.get("Author", ""),
                "title": row.get("Title", ""),
            }
            if len(metadata) == len(selected_image_ids):
                break
    missing = sorted(selected_image_ids - set(metadata))
    if missing:
        raise ValueError(f"Missing attribution metadata for {len(missing)} selected images")
    return metadata


def _download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    temporary.replace(path)


def materialize_open_images_dataset(
    groups: tuple[OpenImagesGroup, ...],
    metadata: dict[str, dict[str, str]],
    *,
    split: str,
    output_dir: Path,
    annotations_source: str,
    metadata_source: str,
) -> Path:
    """Download selected images and write YOLO labels plus an immutable manifest."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    image_dir = output_dir / "images" / split
    label_dir = output_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for group in groups:
        image_path = image_dir / f"{group.image_id}.jpg"
        if not image_path.exists():
            _download_file(
                OPEN_IMAGES_IMAGE_URL.format(split=split, image_id=group.image_id),
                image_path,
            )
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Downloaded image is unreadable: {image_path}")
        label_lines = []
        for box in group.target_boxes:
            if box.class_name is None:
                continue
            center_x = (box.x_min + box.x_max) / 2
            center_y = (box.y_min + box.y_max) / 2
            width = box.x_max - box.x_min
            height = box.y_max - box.y_min
            label_lines.append(
                f"{CLASS_IDS[box.class_name]} {center_x:.8f} {center_y:.8f} "
                f"{width:.8f} {height:.8f}"
            )
        label_path = label_dir / f"{group.image_id}.txt"
        label_path.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )
        image_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        records.append(
            {
                "image_id": group.image_id,
                "split": split,
                "image_path": str(image_path.relative_to(output_dir)),
                "label_path": str(label_path.relative_to(output_dir)),
                "sha256": image_digest,
                "target_box_count": len(group.target_boxes),
                "hard_negative_labels": list(group.hard_negative_labels),
                "attribution": metadata[group.image_id],
                "requires_manual_audit": True,
            }
        )
    manifest = {
        "schema_version": 1,
        "source": "Open Images V7",
        "annotations_source": annotations_source,
        "metadata_source": metadata_source,
        "annotation_license": "CC BY 4.0",
        "image_license_filter": "CC BY 2.0 as listed by Open Images",
        "class_map": OPEN_IMAGES_CLASS_MAP,
        "class_ids": CLASS_IDS,
        "split": split,
        "manual_audit_complete": False,
        "images": records,
    }
    manifest_path = output_dir / f"open_images_{split}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def _link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def assemble_yolo_dataset(
    public_root: Path,
    output_dir: Path,
    *,
    additional_train_root: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Assemble public-only or target-adapted splits without changing sources."""
    if output_dir.resolve() in {
        public_root.resolve(),
        additional_train_root.resolve() if additional_train_root else None,
    }:
        raise ValueError("Assembly output must differ from every source dataset")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Dataset assembly output is not empty: {output_dir}. Pass --overwrite."
        )
    if overwrite and output_dir.exists():
        for directory_name in ("images", "labels"):
            generated_directory = output_dir / directory_name
            if generated_directory.exists():
                shutil.rmtree(generated_directory)
        for filename in ("dataset.yaml", "dataset_manifest.json"):
            generated_file = output_dir / filename
            if generated_file.exists():
                generated_file.unlink()

    records: list[dict[str, object]] = []
    counts = {name: 0 for name in CLASS_IDS}
    for split in ("train", "validation", "test"):
        split_sources = [("open_images", public_root)]
        if split == "train" and additional_train_root is not None:
            split_sources.append(("target", additional_train_root))
        image_output = output_dir / "images" / split
        label_output = output_dir / "labels" / split
        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)
        for source_name, source_root in split_sources:
            image_source = source_root / "images" / split
            label_source = source_root / "labels" / split
            if not image_source.is_dir() or not label_source.is_dir():
                raise FileNotFoundError(f"Missing {split} split in source dataset: {source_root}")
            for image_path in sorted(image_source.iterdir()):
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                source_label = label_source / f"{image_path.stem}.txt"
                if not source_label.is_file():
                    raise FileNotFoundError(f"Missing source label for assembly: {source_label}")
                destination_stem = f"{source_name}_{image_path.stem}"
                destination_image = image_output / f"{destination_stem}{image_path.suffix.lower()}"
                destination_label = label_output / f"{destination_stem}.txt"
                _link_or_copy(image_path, destination_image)
                _link_or_copy(source_label, destination_label)
                for line in source_label.read_text(encoding="utf-8").splitlines():
                    if not line:
                        continue
                    class_id = int(line.split(maxsplit=1)[0])
                    class_name = next(
                        name for name, mapped_id in CLASS_IDS.items() if mapped_id == class_id
                    )
                    counts[class_name] += 1
                records.append(
                    {
                        "split": split,
                        "source": source_name,
                        "source_image": str(image_path.relative_to(source_root)),
                        "image": str(destination_image.relative_to(output_dir)),
                        "label": str(destination_label.relative_to(output_dir)),
                        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        "label_sha256": hashlib.sha256(source_label.read_bytes()).hexdigest(),
                    }
                )

    dataset_yaml = (
        f"path: {output_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/validation\n"
        "test: images/test\n"
        "names:\n"
        "  0: hand\n"
        "  1: utensil\n"
        "  2: food_container\n"
    )
    (output_dir / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "kind": "open_images_plus_target_adaptation"
        if additional_train_root
        else "open_images_only",
        "class_ids": CLASS_IDS,
        "manual_audit_complete": False,
        "images": len(records),
        "instances_by_class": counts,
        "records": records,
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def merge_reviewed_yolo_export(
    base_root: Path,
    reviewed_zip: Path,
    output_dir: Path,
    *,
    split: str = "test",
    overwrite: bool = False,
) -> Path:
    """Merge reviewed classes from a CVAT YOLO ZIP with remaining AI proposals.

    A class is considered reviewed only when it appears at least once anywhere
    in the export. For those classes, the reviewed file is authoritative on
    every exported image, including files where the class is absent. Classes
    never used in the export retain their base AI-assisted labels.
    """
    image_source = base_root / "images" / split
    label_source = base_root / "labels" / split
    if not image_source.is_dir() or not label_source.is_dir():
        raise FileNotFoundError(f"Missing {split} split in base dataset: {base_root}")
    if not reviewed_zip.is_file():
        raise FileNotFoundError(f"Reviewed annotation ZIP does not exist: {reviewed_zip}")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Merge output is not empty: {output_dir}. Pass --overwrite.")
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)

    with zipfile.ZipFile(reviewed_zip) as archive:
        label_members = sorted(
            name
            for name in archive.namelist()
            if name.endswith(".txt") and "/labels/" in f"/{name}"
        )
        if not label_members:
            raise ValueError("Reviewed annotation ZIP contains no YOLO label files")
        reviewed_by_stem: dict[str, list[str]] = {}
        reviewed_class_ids: set[int] = set()
        for member in label_members:
            lines = [
                line.strip()
                for line in archive.read(member).decode("utf-8").splitlines()
                if line.strip()
            ]
            for line in lines:
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Invalid YOLO label in {member}: {line}")
                class_id = int(fields[0])
                if class_id not in CLASS_IDS.values():
                    raise ValueError(f"Unknown class {class_id} in {member}")
                reviewed_class_ids.add(class_id)
            stem = Path(member).stem
            if stem in reviewed_by_stem:
                raise ValueError(f"Duplicate reviewed label stem: {stem}")
            reviewed_by_stem[stem] = lines

    base_images = {
        path.stem: path
        for path in image_source.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    if set(reviewed_by_stem) != set(base_images):
        missing = sorted(set(base_images) - set(reviewed_by_stem))
        extra = sorted(set(reviewed_by_stem) - set(base_images))
        raise ValueError(f"Reviewed/base image mismatch: missing={missing}, extra={extra}")

    output_images = output_dir / "images" / split
    output_labels = output_dir / "labels" / split
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    retained_class_ids = set(CLASS_IDS.values()) - reviewed_class_ids
    output_counts = {name: 0 for name in CLASS_IDS}
    for stem, image_path in sorted(base_images.items()):
        base_label = label_source / f"{stem}.txt"
        if not base_label.is_file():
            raise FileNotFoundError(f"Missing base label: {base_label}")
        retained_lines = [
            line
            for line in base_label.read_text(encoding="utf-8").splitlines()
            if line.strip() and int(line.split(maxsplit=1)[0]) in retained_class_ids
        ]
        reviewed_lines = [
            line
            for line in reviewed_by_stem[stem]
            if int(line.split(maxsplit=1)[0]) in reviewed_class_ids
        ]
        merged_lines = sorted(
            reviewed_lines + retained_lines,
            key=lambda line: (int(line.split(maxsplit=1)[0]), line),
        )
        for line in merged_lines:
            class_id = int(line.split(maxsplit=1)[0])
            class_name = next(
                name for name, mapped_id in CLASS_IDS.items() if mapped_id == class_id
            )
            output_counts[class_name] += 1
        _link_or_copy(image_path, output_images / image_path.name)
        (output_labels / f"{stem}.txt").write_text(
            "\n".join(merged_lines) + ("\n" if merged_lines else ""),
            encoding="utf-8",
        )

    (output_dir / "dataset.yaml").write_text(
        f"path: {output_dir.resolve()}\n"
        f"test: images/{split}\n"
        "names:\n"
        "  0: hand\n"
        "  1: utensil\n"
        "  2: food_container\n",
        encoding="utf-8",
    )
    report = {
        "schema_version": 1,
        "kind": "human_reviewed_plus_ai_unreviewed_classes",
        "base_dataset": str(base_root),
        "reviewed_export": str(reviewed_zip),
        "split": split,
        "images": len(base_images),
        "reviewed_classes": [
            name for name, class_id in CLASS_IDS.items() if class_id in reviewed_class_ids
        ],
        "ai_retained_classes": [
            name for name, class_id in CLASS_IDS.items() if class_id in retained_class_ids
        ],
        "instances_by_class": output_counts,
    }
    report_path = output_dir / "merge_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report_path


def _review_thumbnail(
    image_path: Path,
    label_path: Path,
    *,
    width: int = 320,
    height: int = 240,
) -> tuple[NDArray[np.uint8], dict[str, int]]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unreadable review image: {image_path}")
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(image, (resized_width, resized_height))
    canvas = np.full((height, width, 3), 32, dtype=np.uint8)
    offset_x = (width - resized_width) // 2
    offset_y = (height - resized_height) // 2
    canvas[
        offset_y : offset_y + resized_height,
        offset_x : offset_x + resized_width,
    ] = resized
    colors = {
        CLASS_IDS["hand"]: (0, 0, 255),
        CLASS_IDS["utensil"]: (255, 0, 255),
        CLASS_IDS["food_container"]: (0, 220, 0),
    }
    reverse_classes = {class_id: name for name, class_id in CLASS_IDS.items()}
    counts = {name: 0 for name in CLASS_IDS}
    lines = label_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        class_text, center_x, center_y, box_width, box_height = line.split()
        class_id = int(class_text)
        normalized = tuple(float(value) for value in (center_x, center_y, box_width, box_height))
        x_min = round(offset_x + (normalized[0] - normalized[2] / 2) * resized_width)
        y_min = round(offset_y + (normalized[1] - normalized[3] / 2) * resized_height)
        x_max = round(offset_x + (normalized[0] + normalized[2] / 2) * resized_width)
        y_max = round(offset_y + (normalized[1] + normalized[3] / 2) * resized_height)
        color = colors[class_id]
        cv2.rectangle(canvas, (x_min, y_min), (x_max, y_max), color, 2)
        class_name = reverse_classes[class_id]
        counts[class_name] += 1
        cv2.putText(
            canvas,
            class_name.upper(),
            (max(0, x_min), max(18, y_min - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    title = image_path.stem
    if not lines:
        title += "  HARD NEGATIVE"
    cv2.putText(
        canvas,
        title[:42],
        (6, height - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas, counts


def write_yolo_review_pages(
    dataset_root: Path,
    split: str,
    output_dir: Path,
) -> Path:
    """Render every YOLO annotation into compact pages for manual auditing."""
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Missing YOLO split directories for {split}")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    thumbnails: list[NDArray[np.uint8]] = []
    counts = {name: 0 for name in CLASS_IDS}
    hard_negatives = 0
    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing review label: {label_path}")
        thumbnail, image_counts = _review_thumbnail(image_path, label_path)
        thumbnails.append(thumbnail)
        for class_name, count in image_counts.items():
            counts[class_name] += count
        if not label_path.read_text(encoding="utf-8").strip():
            hard_negatives += 1
    page_paths: list[str] = []
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    for page_start in range(0, len(thumbnails), 20):
        page = list(thumbnails[page_start : page_start + 20])
        while len(page) < 20:
            page.append(blank)
        rows = [np.hstack(page[row_start : row_start + 5]) for row_start in range(0, 20, 5)]
        page_path = output_dir / f"{split}_{page_start // 20 + 1:03d}.jpg"
        if not cv2.imwrite(str(page_path), np.vstack(rows)):
            raise RuntimeError(f"Could not write review page: {page_path}")
        page_paths.append(page_path.name)
    report = {
        "schema_version": 1,
        "dataset": str(dataset_root),
        "split": split,
        "images": len(image_paths),
        "instances_by_class": counts,
        "hard_negative_images": hard_negatives,
        "pages": page_paths,
        "audit_complete": False,
    }
    report_path = output_dir / f"{split}_review_report.json"
    report_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report_path


def quarantine_flagged_hard_negatives(
    dataset_root: Path,
    audit_report_path: Path,
    quarantine_dir: Path,
) -> Path:
    """Move AI-flagged negative images aside and update split manifests."""
    audit = json.loads(audit_report_path.read_text(encoding="utf-8"))
    flagged = [cast("dict[str, Any]", record) for record in audit["records"] if record["labels"]]
    manifests: dict[str, tuple[Path, dict[str, Any]]] = {}
    for split in ("train", "validation", "test"):
        manifest_path = dataset_root / f"open_images_{split}_manifest.json"
        manifests[split] = (
            manifest_path,
            cast(
                "dict[str, Any]",
                json.loads(manifest_path.read_text(encoding="utf-8")),
            ),
        )
    removed: list[dict[str, object]] = []
    for audit_record in flagged:
        audit_name = str(audit_record["image"])
        matching_split = next(
            (
                split
                for split in ("train", "validation", "test")
                if audit_name.startswith(f"{split}_")
            ),
            None,
        )
        if matching_split is None:
            raise ValueError(f"Audit image does not identify a split: {audit_name}")
        original_name = audit_name.removeprefix(f"{matching_split}_")
        image_id = Path(original_name).stem
        manifest_path, manifest = manifests[matching_split]
        matching_records = [
            cast("dict[str, Any]", record)
            for record in manifest["images"]
            if str(record["image_id"]) == image_id
        ]
        if len(matching_records) != 1:
            raise ValueError(f"Expected one {matching_split} manifest record for {image_id}")
        source_record = matching_records[0]
        if int(source_record["target_box_count"]) != 0:
            raise ValueError(f"Refusing to quarantine positive image: {image_id}")
        source_image = dataset_root / str(source_record["image_path"])
        source_label = dataset_root / str(source_record["label_path"])
        destination_image = quarantine_dir / "images" / matching_split / source_image.name
        destination_label = quarantine_dir / "labels" / matching_split / source_label.name
        destination_image.parent.mkdir(parents=True, exist_ok=True)
        destination_label.parent.mkdir(parents=True, exist_ok=True)
        if source_image.exists():
            shutil.move(source_image, destination_image)
        elif not destination_image.exists():
            raise FileNotFoundError(f"Missing flagged image: {source_image}")
        if source_label.exists():
            shutil.move(source_label, destination_label)
        elif not destination_label.exists():
            raise FileNotFoundError(f"Missing flagged label: {source_label}")
        manifest["images"] = [
            record for record in manifest["images"] if str(record["image_id"]) != image_id
        ]
        manifest["hard_negative_audit"] = {
            "method": str(audit["method"]),
            "model_id": str(audit["model_id"]),
            "model_revision": audit["model_revision"],
            "audit_report": str(audit_report_path),
            "flagged_images_quarantined": True,
        }
        removed.append(
            {
                "split": matching_split,
                "image_id": image_id,
                "source_record": source_record,
                "flagged_predictions": audit_record["labels"],
                "quarantine_image": str(destination_image),
                "quarantine_label": str(destination_label),
            }
        )
        manifests[matching_split] = (manifest_path, manifest)
    for manifest_path, manifest in manifests.values():
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
    report = {
        "schema_version": 1,
        "audit_report": str(audit_report_path),
        "quarantined_images": len(removed),
        "remaining_clean_candidates": int(audit["images"]) - len(removed),
        "records": removed,
    }
    report_path = quarantine_dir / "quarantine_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report_path


def _difference_hash(frame: NDArray[np.uint8]) -> int:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    differences = resized[:, 1:] > resized[:, :-1]
    result = 0
    for index, value in enumerate(differences.flat):
        if value:
            result |= 1 << index
    return result


def sample_video_frames(
    video_path: Path,
    output_dir: Path,
    *,
    max_frames: int = 40,
    duplicate_hamming_distance: int = 4,
) -> Path:
    """Evenly sample a video while dropping visually near-duplicate frames."""
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if duplicate_hamming_distance < 0:
        raise ValueError("duplicate_hamming_distance must be non-negative")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if frame_count <= 0 or fps <= 0:
        capture.release()
        raise RuntimeError(f"Video reported invalid metadata: frames={frame_count}, fps={fps}")
    requested_indices = np.linspace(
        0,
        frame_count - 1,
        num=min(max_frames * 3, frame_count),
        dtype=np.int64,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    source_video_sha256 = hashlib.sha256(video_path.read_bytes()).hexdigest()
    retained_candidates: list[tuple[int, int]] = []
    records: list[dict[str, object]] = []
    try:
        for frame_index in requested_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            readable, frame = capture.read()
            if not readable:
                continue
            typed_frame = cast("NDArray[np.uint8]", frame)
            perceptual_hash = _difference_hash(typed_frame)
            if any(
                (perceptual_hash ^ previous).bit_count() <= duplicate_hamming_distance
                for _, previous in retained_candidates
            ):
                continue
            retained_candidates.append((int(frame_index), perceptual_hash))
        if len(retained_candidates) > max_frames:
            retained_indices = np.linspace(
                0,
                len(retained_candidates) - 1,
                num=max_frames,
                dtype=np.int64,
            )
            selected_candidates = [retained_candidates[int(index)] for index in retained_indices]
        else:
            selected_candidates = retained_candidates
        for frame_index, perceptual_hash in selected_candidates:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            readable, frame = capture.read()
            if not readable:
                raise RuntimeError(f"Could not reread selected frame {frame_index}: {video_path}")
            typed_frame = cast("NDArray[np.uint8]", frame)
            filename = f"{video_path.stem}_{int(frame_index):06d}.jpg"
            frame_path = output_dir / filename
            if not cv2.imwrite(str(frame_path), typed_frame):
                raise RuntimeError(f"Could not write sampled frame: {frame_path}")
            records.append(
                {
                    "source_video": str(video_path),
                    "source_video_sha256": source_video_sha256,
                    "frame_index": int(frame_index),
                    "timestamp_s": int(frame_index) / fps,
                    "image": filename,
                    "sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest(),
                    "difference_hash": f"{perceptual_hash:016x}",
                    "requires_manual_annotation": True,
                }
            )
    finally:
        capture.release()
    manifest_path = output_dir / f"{video_path.stem}_frames.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sampling": "even_candidates_plus_dhash_deduplication",
                "max_frames": max_frames,
                "duplicate_hamming_distance": duplicate_hamming_distance,
                "frames": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path


def freeze_target_candidate_manifests(
    candidates_root: Path,
    split_contract_path: Path,
    output_path: Path,
) -> Path:
    """Write a portable registry of sampled timestamps and hashes."""
    split_contract = json.loads(split_contract_path.read_text(encoding="utf-8"))
    videos = {
        str(video["filename"]): cast("dict[str, Any]", video) for video in split_contract["videos"]
    }
    frozen: list[dict[str, object]] = []
    found_videos: set[str] = set()
    for manifest_path in sorted(candidates_root.rglob("*_frames.json")):
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_frames = cast("list[dict[str, Any]]", raw["frames"])
        if not raw_frames:
            raise ValueError(f"Candidate manifest has no frames: {manifest_path}")
        source_name = Path(str(raw_frames[0]["source_video"])).name
        contract = videos.get(source_name)
        if contract is None:
            raise ValueError(f"No split contract for candidate source: {source_name}")
        if source_name in found_videos:
            raise ValueError(f"Duplicate candidate manifest for: {source_name}")
        found_videos.add(source_name)
        source_hash = str(raw_frames[0]["source_video_sha256"])
        if source_hash != str(contract["sha256"]):
            raise ValueError(f"Source video checksum mismatch for: {source_name}")
        frame_indices: set[int] = set()
        portable_frames: list[dict[str, object]] = []
        for frame in raw_frames:
            frame_index = int(frame["frame_index"])
            if frame_index in frame_indices:
                raise ValueError(f"Duplicate frame index for {source_name}: {frame_index}")
            frame_indices.add(frame_index)
            portable_frames.append(
                {
                    "frame_index": frame_index,
                    "timestamp_s": round(float(frame["timestamp_s"]), 8),
                    "image": str(frame["image"]),
                    "sha256": str(frame["sha256"]),
                    "difference_hash": str(frame["difference_hash"]),
                    "requires_manual_annotation": True,
                }
            )
        frozen.append(
            {
                "source_video": source_name,
                "source_video_sha256": source_hash,
                "role": str(contract["role"]),
                "frames": portable_frames,
            }
        )
    missing = sorted(set(videos) - found_videos)
    if missing:
        raise ValueError(f"Missing candidate manifests for: {missing}")
    registry = {
        "schema_version": 1,
        "split_unit": "whole_video",
        "manual_annotation_complete": False,
        "videos": sorted(frozen, key=lambda value: str(value["source_video"])),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return output_path


def validate_yolo_dataset(dataset_root: Path) -> dict[str, object]:
    """Validate YOLO labels, image readability, and whole-video split isolation."""
    errors: list[str] = []
    class_counts = {name: 0 for name in CLASS_IDS}
    image_count = 0
    first_image_by_hash: dict[str, tuple[str, Path]] = {}
    video_stems_by_split: dict[str, set[str]] = {}
    for split in ("train", "validation", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        if not image_dir.exists():
            continue
        for image_path in sorted(image_dir.glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image_count += 1
            image = cv2.imread(str(image_path))
            if image is None:
                errors.append(f"Unreadable image: {image_path}")
            image_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            previous_image = first_image_by_hash.get(image_digest)
            if previous_image is not None:
                previous_split, previous_path = previous_image
                errors.append(
                    f"Duplicate image content in {previous_split} and {split}: "
                    f"{previous_path}, {image_path}"
                )
            else:
                first_image_by_hash[image_digest] = (split, image_path)
            frame_match = re.fullmatch(r"(.+)_\d{6}", image_path.stem)
            if frame_match:
                video_stem = frame_match.group(1)
                for other_split, other_stems in video_stems_by_split.items():
                    if other_split != split and video_stem in other_stems:
                        errors.append(
                            f"Source video {video_stem} appears in both {other_split} and {split}"
                        )
                video_stems_by_split.setdefault(split, set()).add(video_stem)
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                errors.append(f"Missing label file: {label_path}")
                continue
            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                fields = line.split()
                if len(fields) != 5:
                    errors.append(f"{label_path}:{line_number}: expected 5 fields")
                    continue
                try:
                    class_id = int(fields[0])
                    coordinates = [float(value) for value in fields[1:]]
                except ValueError:
                    errors.append(f"{label_path}:{line_number}: non-numeric label")
                    continue
                if class_id not in CLASS_IDS.values():
                    errors.append(f"{label_path}:{line_number}: unknown class {class_id}")
                    continue
                if any(not 0.0 <= value <= 1.0 for value in coordinates):
                    errors.append(f"{label_path}:{line_number}: coordinate outside [0,1]")
                    continue
                if coordinates[2] <= 0 or coordinates[3] <= 0:
                    errors.append(f"{label_path}:{line_number}: non-positive box size")
                    continue
                center_x, center_y, width, height = coordinates
                # CVAT exports six decimal places, which can move an edge by
                # up to 5e-7 when a box touches the image boundary.
                serialization_tolerance = 1e-6
                if (
                    center_x - width / 2 < -serialization_tolerance
                    or center_x + width / 2 > 1 + serialization_tolerance
                    or center_y - height / 2 < -serialization_tolerance
                    or center_y + height / 2 > 1 + serialization_tolerance
                ):
                    errors.append(f"{label_path}:{line_number}: box extends outside image")
                    continue
                class_name = next(name for name, value in CLASS_IDS.items() if value == class_id)
                class_counts[class_name] += 1
    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors[:50]))
    return {
        "images": image_count,
        "instances_by_class": class_counts,
        "content_duplicates_across_splits": 0,
        "source_video_split_leaks": 0,
    }
