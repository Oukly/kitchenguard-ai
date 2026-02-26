"""Shared NMS-free YOLO preprocessing and output decoding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from kitchenguard.model_manifest import ModelManifest
from kitchenguard.types import BoundingBox, Detection


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    original_width: int
    original_height: int
    input_width: int
    input_height: int
    scale: float
    pad_left: int
    pad_top: int


@dataclass(frozen=True, slots=True)
class PreprocessedFrame:
    tensor: NDArray[np.float32]
    transform: LetterboxTransform


def _validate_frame(frame: NDArray[np.uint8]) -> None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR frame with shape (H, W, 3)")
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError("Frame dimensions must be positive")


def preprocess_bgr(
    frame: NDArray[np.uint8],
    manifest: ModelManifest,
) -> PreprocessedFrame:
    """Letterbox one BGR frame into a contiguous normalized NCHW RGB tensor."""
    _validate_frame(frame)
    original_height, original_width = frame.shape[:2]
    scale = min(
        manifest.input_width / original_width,
        manifest.input_height / original_height,
    )
    resized_width = max(1, round(original_width * scale))
    resized_height = max(1, round(original_height * scale))
    pad_width = manifest.input_width - resized_width
    pad_height = manifest.input_height - resized_height
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top

    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=manifest.padding_color,
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[None, ...],
        dtype=np.float32,
    )
    tensor /= np.float32(255.0)
    return PreprocessedFrame(
        tensor=cast("NDArray[np.float32]", tensor),
        transform=LetterboxTransform(
            original_width=original_width,
            original_height=original_height,
            input_width=manifest.input_width,
            input_height=manifest.input_height,
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
        ),
    )


def decode_end2end_output(
    output: NDArray[np.floating],
    transform: LetterboxTransform,
    manifest: ModelManifest,
) -> list[Detection]:
    """Decode `[x1,y1,x2,y2,score,class]` predictions without applying NMS."""
    predictions = np.asarray(output)
    if predictions.ndim == 3:
        if predictions.shape[0] != 1:
            raise ValueError(f"Expected output batch size 1, got {predictions.shape}")
        predictions = predictions[0]
    if predictions.ndim != 2 or predictions.shape[1] != 6:
        raise ValueError(f"Expected NMS-free output shape [N, 6], got {predictions.shape}")
    if not np.isfinite(predictions).all():
        raise ValueError("Model output contains non-finite values")

    detections: list[Detection] = []
    for x_min, y_min, x_max, y_max, confidence, class_value in predictions:
        score = float(confidence)
        if score < manifest.confidence_threshold:
            continue
        rounded_class = round(float(class_value))
        if not math.isclose(float(class_value), rounded_class, abs_tol=1e-4):
            raise ValueError(f"Model returned a non-integral class index: {class_value}")
        class_id = int(rounded_class)
        if not 0 <= class_id < len(manifest.classes):
            raise ValueError(f"Model returned an unknown class index: {class_id}")

        restored_x_min = (float(x_min) - transform.pad_left) / transform.scale
        restored_y_min = (float(y_min) - transform.pad_top) / transform.scale
        restored_x_max = (float(x_max) - transform.pad_left) / transform.scale
        restored_y_max = (float(y_max) - transform.pad_top) / transform.scale
        clipped_x_min = min(max(restored_x_min, 0.0), float(transform.original_width))
        clipped_y_min = min(max(restored_y_min, 0.0), float(transform.original_height))
        clipped_x_max = min(max(restored_x_max, 0.0), float(transform.original_width))
        clipped_y_max = min(max(restored_y_max, 0.0), float(transform.original_height))
        integer_x_min = max(0, min(math.floor(clipped_x_min), transform.original_width - 1))
        integer_y_min = max(0, min(math.floor(clipped_y_min), transform.original_height - 1))
        integer_x_max = max(0, min(math.ceil(clipped_x_max), transform.original_width))
        integer_y_max = max(0, min(math.ceil(clipped_y_max), transform.original_height))
        if integer_x_max <= integer_x_min or integer_y_max <= integer_y_min:
            continue
        detections.append(
            Detection(
                box=BoundingBox(
                    x_min=integer_x_min,
                    y_min=integer_y_min,
                    x_max=integer_x_max,
                    y_max=integer_y_max,
                ),
                label=manifest.classes[class_id],
                confidence=score,
                class_id=class_id,
            )
        )
    return detections
