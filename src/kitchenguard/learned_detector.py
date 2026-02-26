"""Learned detector adapters for PyTorch and NMS-free ONNX artifacts."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from kitchenguard.learned_preprocessing import (
    decode_end2end_output,
    preprocess_bgr,
)
from kitchenguard.model_manifest import (
    load_model_manifest,
    validate_model_file,
)
from kitchenguard.types import BoundingBox, Detection


@dataclass(frozen=True, slots=True)
class DetectionTiming:
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms


class OnnxDetector:
    """ONNX Runtime CPU adapter for the fixed NMS-free deployment contract."""

    def __init__(
        self,
        model_path: Path,
        manifest_path: Path,
        *,
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
        validate_checksum: bool = True,
    ) -> None:
        import onnxruntime as ort

        self.model_path = model_path
        self.manifest_path = manifest_path
        self.manifest = load_model_manifest(manifest_path)
        if validate_checksum:
            validate_model_file(model_path, self.manifest)
        self._session = ort.InferenceSession(str(model_path), providers=list(providers))
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) < 1:
            raise ValueError("Expected an ONNX detector with one input and at least one output")
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        self.last_timing = DetectionTiming(0.0, 0.0, 0.0)

    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        preprocess_started = time.perf_counter()
        prepared = preprocess_bgr(frame, self.manifest)
        inference_started = time.perf_counter()
        output = self._session.run(
            [self._output_name],
            {self._input_name: prepared.tensor},
        )[0]
        postprocess_started = time.perf_counter()
        detections = decode_end2end_output(
            cast("NDArray[np.floating]", output),
            prepared.transform,
            self.manifest,
        )
        finished = time.perf_counter()
        self.last_timing = DetectionTiming(
            preprocess_ms=(inference_started - preprocess_started) * 1000,
            inference_ms=(postprocess_started - inference_started) * 1000,
            postprocess_ms=(finished - postprocess_started) * 1000,
        )
        return detections


class UltralyticsDetector:
    """PyTorch adapter used for checkpoint evaluation and overlay parity."""

    def __init__(
        self,
        model_path: Path,
        manifest_path: Path,
        *,
        device: str = "cpu",
        validate_checksum: bool = True,
    ) -> None:
        from ultralytics import YOLO

        self.model_path = model_path
        self.manifest_path = manifest_path
        self.manifest = load_model_manifest(manifest_path)
        if validate_checksum:
            validate_model_file(model_path, self.manifest)
        self._model: Any = YOLO(str(model_path))
        self._device = device
        self.last_timing = DetectionTiming(0.0, 0.0, 0.0)

    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        started = time.perf_counter()
        results = self._model.predict(
            frame,
            imgsz=(self.manifest.input_height, self.manifest.input_width),
            conf=self.manifest.confidence_threshold,
            device=self._device,
            end2end=True,
            verbose=False,
        )
        inference_finished = time.perf_counter()
        boxes = results[0].boxes
        detections: list[Detection] = []
        if boxes is not None:
            for coordinates, confidence, class_value in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy(),
                strict=True,
            ):
                class_id = int(class_value)
                if not 0 <= class_id < len(self.manifest.classes):
                    raise ValueError(f"Model returned an unknown class index: {class_id}")
                x_min, y_min, x_max, y_max = coordinates.tolist()
                integer_x_min = max(0, min(int(np.floor(x_min)), frame.shape[1] - 1))
                integer_y_min = max(0, min(int(np.floor(y_min)), frame.shape[0] - 1))
                integer_x_max = max(0, min(int(np.ceil(x_max)), frame.shape[1]))
                integer_y_max = max(0, min(int(np.ceil(y_max)), frame.shape[0]))
                if integer_x_max <= integer_x_min or integer_y_max <= integer_y_min:
                    continue
                detections.append(
                    Detection(
                        box=BoundingBox(
                            integer_x_min,
                            integer_y_min,
                            integer_x_max,
                            integer_y_max,
                        ),
                        label=self.manifest.classes[class_id],
                        confidence=float(confidence),
                        class_id=class_id,
                    )
                )
        finished = time.perf_counter()
        speed = results[0].speed
        self.last_timing = DetectionTiming(
            preprocess_ms=float(speed.get("preprocess", 0.0)),
            inference_ms=float(speed.get("inference", (inference_finished - started) * 1000)),
            postprocess_ms=float(speed.get("postprocess", (finished - inference_finished) * 1000)),
        )
        return detections


class CocoBaselineDetector:
    """Unmodified COCO model mapped only where its taxonomy overlaps ours."""

    _COCO_TO_TARGET = {
        42: ("utensil", 1),  # fork
        43: ("utensil", 1),  # knife
        44: ("utensil", 1),  # spoon
        45: ("food_container", 2),  # bowl
    }

    def __init__(
        self,
        model_name: str = "yolo26n.pt",
        *,
        confidence_threshold: float = 0.25,
        device: str = "cpu",
    ) -> None:
        from ultralytics import YOLO

        self._model: Any = YOLO(model_name)
        self._confidence_threshold = confidence_threshold
        self._device = device
        self.last_timing = DetectionTiming(0.0, 0.0, 0.0)

    def detect(self, frame: NDArray[np.uint8]) -> list[Detection]:
        results = self._model.predict(
            frame,
            imgsz=640,
            conf=self._confidence_threshold,
            device=self._device,
            end2end=True,
            verbose=False,
        )
        boxes = results[0].boxes
        detections: list[Detection] = []
        if boxes is not None:
            for coordinates, confidence, class_value in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy(),
                strict=True,
            ):
                mapping = self._COCO_TO_TARGET.get(int(class_value))
                if mapping is None:
                    continue
                label, class_id = mapping
                x_min, y_min, x_max, y_max = coordinates.tolist()
                integer_box = (
                    max(0, min(int(np.floor(x_min)), frame.shape[1] - 1)),
                    max(0, min(int(np.floor(y_min)), frame.shape[0] - 1)),
                    max(0, min(int(np.ceil(x_max)), frame.shape[1])),
                    max(0, min(int(np.ceil(y_max)), frame.shape[0])),
                )
                if integer_box[2] <= integer_box[0] or integer_box[3] <= integer_box[1]:
                    continue
                detections.append(
                    Detection(
                        BoundingBox(*integer_box),
                        label=label,
                        confidence=float(confidence),
                        class_id=class_id,
                    )
                )
        speed = results[0].speed
        self.last_timing = DetectionTiming(
            preprocess_ms=float(speed.get("preprocess", 0.0)),
            inference_ms=float(speed.get("inference", 0.0)),
            postprocess_ms=float(speed.get("postprocess", 0.0)),
        )
        return detections


def create_learned_detector(
    model_path: Path,
    manifest_path: Path,
    *,
    device: str = "cpu",
) -> OnnxDetector | UltralyticsDetector:
    """Create the correct adapter from an explicitly supported model suffix."""
    suffix = model_path.suffix.lower()
    if suffix == ".onnx":
        return OnnxDetector(model_path, manifest_path)
    if suffix == ".pt":
        return UltralyticsDetector(model_path, manifest_path, device=device)
    raise ValueError(f"Unsupported learned-model format: {model_path.suffix}")
