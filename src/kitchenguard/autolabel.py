"""Local open-vocabulary auto-labeling for KitchenGuard target frames."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from kitchenguard.ml_dataset import CLASS_IDS

GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
GROUNDING_DINO_LICENSE = "Apache-2.0"
TARGET_PROMPTS = (
    "a human hand",
    "a metal dining fork",
    "a metal spoon",
    "a table knife",
    "a white ceramic plate",
    "a bowl",
)
HARD_NEGATIVE_PROMPTS = (
    "a perfume bottle",
    "a cosmetic bottle",
)

type FloatBox = tuple[float, float, float, float]

TARGET_THRESHOLD = 0.35
UTENSIL_THRESHOLD = 0.4
HARD_NEGATIVE_THRESHOLD = 0.5
NMS_IOU = 0.5
NMS_CONTAINMENT_OVERLAP = 0.8
HARD_NEGATIVE_OVERLAP = 0.6


@dataclass(frozen=True, slots=True)
class RawAutoLabel:
    prompt: str
    confidence: float
    box: FloatBox

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Auto-label confidence must be finite and within [0, 1]")
        if len(self.box) != 4 or any(not math.isfinite(value) for value in self.box):
            raise ValueError("Auto-label box must contain four finite values")


@dataclass(frozen=True, slots=True)
class SelectedAutoLabel:
    class_id: int
    class_name: str
    confidence: float
    box: FloatBox
    source_prompt: str


class AutoLabelDetector(Protocol):
    model_id: str
    model_revision: str | None

    def predict(self, image: Image.Image) -> list[RawAutoLabel]:
        ...


class GroundingDinoAutoLabelDetector:
    """Grounding DINO adapter using the official Transformers implementation."""

    def __init__(
        self,
        *,
        model_id: str = GROUNDING_DINO_MODEL_ID,
        device: str = "auto",
        proposal_threshold: float = 0.2,
        text_threshold: float = 0.2,
    ) -> None:
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )

        if not 0.0 <= proposal_threshold <= 1.0:
            raise ValueError("proposal_threshold must be within [0, 1]")
        if not 0.0 <= text_threshold <= 1.0:
            raise ValueError("text_threshold must be within [0, 1]")
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model_id = model_id
        self._device = device
        self._proposal_threshold = proposal_threshold
        self._text_threshold = text_threshold
        self._processor: Any = AutoProcessor.from_pretrained(model_id)
        self._model: Any = (
            AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
            .to(device)
            .eval()
        )
        self.model_revision = getattr(self._model.config, "_commit_hash", None)
        self._prompts = [list((*TARGET_PROMPTS, *HARD_NEGATIVE_PROMPTS))]

    def predict(self, image: Image.Image) -> list[RawAutoLabel]:
        import torch

        inputs: Any = self._processor(
            images=image,
            text=self._prompts,
            return_tensors="pt",
        ).to(self._device)
        with torch.inference_mode():
            outputs = self._model(**inputs)
        result: dict[str, Any] = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self._proposal_threshold,
            text_threshold=self._text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        return [
            RawAutoLabel(
                prompt=str(prompt),
                confidence=float(confidence),
                box=(
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3]),
                ),
            )
            for prompt, confidence, box in zip(
                result["text_labels"],
                result["scores"],
                result["boxes"],
                strict=True,
            )
        ]


def _prompt_class(prompt: str) -> int | None:
    normalized = prompt.lower()
    if any(value in normalized for value in ("perfume", "cosmetic", "bottle")):
        return -1
    if "hand" in normalized:
        return CLASS_IDS["hand"]
    if any(value in normalized for value in ("fork", "spoon", "knife")):
        return CLASS_IDS["utensil"]
    if any(value in normalized for value in ("plate", "bowl", "tray")):
        return CLASS_IDS["food_container"]
    return None


def _box_area(box: FloatBox) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _intersection(left: FloatBox, right: FloatBox) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    return width * height


def _iou(left: FloatBox, right: FloatBox) -> float:
    intersection = _intersection(left, right)
    union = _box_area(left) + _box_area(right) - intersection
    return intersection / union if union > 0 else 0.0


def _overlap_over_smaller(left: FloatBox, right: FloatBox) -> float:
    smaller = min(_box_area(left), _box_area(right))
    return _intersection(left, right) / smaller if smaller > 0 else 0.0


def select_auto_labels(
    raw_labels: list[RawAutoLabel],
    *,
    image_width: int,
    image_height: int,
    target_threshold: float = TARGET_THRESHOLD,
    utensil_threshold: float = UTENSIL_THRESHOLD,
    hard_negative_threshold: float = HARD_NEGATIVE_THRESHOLD,
    nms_iou: float = NMS_IOU,
    nms_containment_overlap: float = NMS_CONTAINMENT_OVERLAP,
    hard_negative_overlap: float = HARD_NEGATIVE_OVERLAP,
) -> list[SelectedAutoLabel]:
    """Filter, suppress hard-negative confusion, and deduplicate target boxes."""
    for name, value in (
        ("target_threshold", target_threshold),
        ("utensil_threshold", utensil_threshold),
        ("hard_negative_threshold", hard_negative_threshold),
        ("nms_iou", nms_iou),
        ("nms_containment_overlap", nms_containment_overlap),
        ("hard_negative_overlap", hard_negative_overlap),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be within [0, 1]")
    targets: list[SelectedAutoLabel] = []
    hard_negatives: list[RawAutoLabel] = []
    reverse_classes = {class_id: name for name, class_id in CLASS_IDS.items()}
    for raw in raw_labels:
        class_id = _prompt_class(raw.prompt)
        clipped = (
            min(max(raw.box[0], 0.0), float(image_width)),
            min(max(raw.box[1], 0.0), float(image_height)),
            min(max(raw.box[2], 0.0), float(image_width)),
            min(max(raw.box[3], 0.0), float(image_height)),
        )
        if _box_area(clipped) <= 0:
            continue
        normalized = RawAutoLabel(raw.prompt, raw.confidence, clipped)
        if class_id == -1 and raw.confidence >= hard_negative_threshold:
            hard_negatives.append(normalized)
        class_threshold = (
            utensil_threshold
            if class_id == CLASS_IDS["utensil"]
            else target_threshold
        )
        if (
            class_id is not None
            and class_id >= 0
            and raw.confidence >= class_threshold
        ):
            targets.append(
                SelectedAutoLabel(
                    class_id=class_id,
                    class_name=reverse_classes[class_id],
                    confidence=raw.confidence,
                    box=clipped,
                    source_prompt=raw.prompt,
                )
            )
    unsuppressed = [
        target
        for target in targets
        if target.class_name == "hand"
        or all(
            _overlap_over_smaller(target.box, negative.box)
            < hard_negative_overlap
            for negative in hard_negatives
        )
    ]
    kept: list[SelectedAutoLabel] = []
    for candidate in sorted(
        unsuppressed,
        key=lambda value: value.confidence,
        reverse=True,
    ):
        if all(
            candidate.class_id != previous.class_id
            or (
                _iou(candidate.box, previous.box) < nms_iou
                and _overlap_over_smaller(candidate.box, previous.box)
                < nms_containment_overlap
            )
            for previous in kept
        ):
            kept.append(candidate)
    return sorted(kept, key=lambda value: (value.class_id, value.box))


def _yolo_line(
    label: SelectedAutoLabel,
    *,
    image_width: int,
    image_height: int,
) -> str:
    x_min, y_min, x_max, y_max = label.box
    center_x = (x_min + x_max) / 2 / image_width
    center_y = (y_min + y_max) / 2 / image_height
    width = (x_max - x_min) / image_width
    height = (y_max - y_min) / image_height
    return (
        f"{label.class_id} {center_x:.8f} {center_y:.8f} "
        f"{width:.8f} {height:.8f}"
    )


def _draw_preview(
    image: NDArray[np.uint8],
    labels: list[SelectedAutoLabel],
    filename: str,
) -> NDArray[np.uint8]:
    colors = {
        CLASS_IDS["hand"]: (0, 0, 255),
        CLASS_IDS["utensil"]: (255, 0, 255),
        CLASS_IDS["food_container"]: (0, 200, 0),
    }
    output = image.copy()
    for label in labels:
        x_min, y_min, x_max, y_max = (round(value) for value in label.box)
        color = colors[label.class_id]
        cv2.rectangle(output, (x_min, y_min), (x_max, y_max), color, 5)
        cv2.putText(
            output,
            f"{label.class_name.upper()} {label.confidence:.2f}",
            (max(0, x_min), max(35, y_min - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            3,
            cv2.LINE_AA,
        )
    cv2.putText(
        output,
        filename,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 0),
        3,
        cv2.LINE_AA,
    )
    return output


def _write_preview_pages(
    previews: list[NDArray[np.uint8]],
    output_dir: Path,
) -> list[str]:
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    output_names: list[str] = []
    for page_index in range(0, len(previews), 12):
        page = previews[page_index : page_index + 12]
        thumbnails = [cv2.resize(image, (480, 270)) for image in page]
        blank = np.zeros((270, 480, 3), dtype=np.uint8)
        while len(thumbnails) < 12:
            thumbnails.append(blank)
        rows = [
            np.hstack(thumbnails[row_start : row_start + 3])
            for row_start in range(0, 12, 3)
        ]
        page_path = preview_dir / f"page_{page_index // 12 + 1:03d}.jpg"
        if not cv2.imwrite(str(page_path), np.vstack(rows)):
            raise RuntimeError(f"Could not write auto-label preview: {page_path}")
        output_names.append(str(page_path.relative_to(output_dir)))
    return output_names


def run_autolabel(
    images_dir: Path,
    output_dir: Path,
    detector: AutoLabelDetector,
    *,
    split: str,
    overwrite: bool = False,
) -> dict[str, object]:
    """Auto-label a directory into a reviewable Ultralytics YOLO dataset."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Auto-label output is not empty: {output_dir}. Pass --overwrite."
        )
    if overwrite and output_dir.exists():
        for directory_name in ("images", "labels", "previews"):
            generated_directory = output_dir / directory_name
            if generated_directory.exists():
                shutil.rmtree(generated_directory)
        for filename in ("dataset.yaml", "autolabel_report.json"):
            generated_file = output_dir / filename
            if generated_file.exists():
                generated_file.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_output = output_dir / "images" / split
    label_output = output_dir / "labels" / split
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise ValueError(f"No supported images found in: {images_dir}")
    records: list[dict[str, object]] = []
    previews: list[NDArray[np.uint8]] = []
    counts = {name: 0 for name in CLASS_IDS}
    for image_path in image_paths:
        with Image.open(image_path) as loaded:
            rgb_image = loaded.convert("RGB")
            width, height = rgb_image.size
            raw = detector.predict(rgb_image)
        selected = select_auto_labels(
            raw,
            image_width=width,
            image_height=height,
        )
        shutil.copy2(image_path, image_output / image_path.name)
        label_path = label_output / f"{image_path.stem}.txt"
        label_path.write_text(
            "\n".join(
                _yolo_line(
                    label,
                    image_width=width,
                    image_height=height,
                )
                for label in selected
            )
            + ("\n" if selected else ""),
            encoding="utf-8",
        )
        for label in selected:
            counts[label.class_name] += 1
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise ValueError(f"Unreadable auto-label image: {image_path}")
        previews.append(
            _draw_preview(
                cast("NDArray[np.uint8]", bgr),
                selected,
                image_path.name,
            )
        )
        records.append(
            {
                "image": image_path.name,
                "labels": [
                    {
                        "class_id": label.class_id,
                        "class_name": label.class_name,
                        "confidence": round(label.confidence, 8),
                        "box_xyxy": [round(value, 4) for value in label.box],
                        "source_prompt": label.source_prompt,
                    }
                    for label in selected
                ],
            }
        )
    dataset_yaml = (
        f"path: {output_dir.resolve()}\n"
        f"train: images/{split}\n"
        f"val: images/{split}\n"
        "names:\n"
        "  0: hand\n"
        "  1: utensil\n"
        "  2: food_container\n"
    )
    (output_dir / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8")
    preview_paths = _write_preview_pages(previews, output_dir)
    report: dict[str, object] = {
        "schema_version": 1,
        "method": "local_zero_shot_object_detection",
        "model_id": detector.model_id,
        "model_revision": detector.model_revision,
        "model_license": GROUNDING_DINO_LICENSE,
        "transformers_version": version("transformers"),
        "target_prompts": list(TARGET_PROMPTS),
        "hard_negative_prompts": list(HARD_NEGATIVE_PROMPTS),
        "selection_thresholds": {
            "hand": TARGET_THRESHOLD,
            "utensil": UTENSIL_THRESHOLD,
            "food_container": TARGET_THRESHOLD,
            "hard_negative": HARD_NEGATIVE_THRESHOLD,
            "nms_iou": NMS_IOU,
            "nms_containment_overlap": NMS_CONTAINMENT_OVERLAP,
            "hard_negative_overlap": HARD_NEGATIVE_OVERLAP,
        },
        "split": split,
        "images": len(image_paths),
        "labels_by_class": counts,
        "requires_human_review": True,
        "previews": preview_paths,
        "records": records,
    }
    (output_dir / "autolabel_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
