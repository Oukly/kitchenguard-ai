"""Immutable learned-model metadata shared by Python and C++ inference."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_MANIFEST_SCHEMA_VERSION = 1
KITCHENGUARD_CLASSES = ("hand", "utensil", "food_container")


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Deployment contract for a trained NMS-free detector."""

    model_name: str
    framework: str
    classes: tuple[str, ...]
    input_width: int
    input_height: int
    padding_color: tuple[int, int, int]
    confidence_threshold: float
    end2end: bool
    output_shape: tuple[int, int, int]
    dataset_sha256: str
    weights_sha256: str
    license: str
    pytorch_sha256: str | None = None
    schema_version: int = MODEL_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MODEL_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported model manifest schema_version: {self.schema_version}"
            )
        if not self.model_name.strip() or not self.framework.strip():
            raise ValueError("model_name and framework must not be empty")
        if not self.classes or any(not name.strip() for name in self.classes):
            raise ValueError("classes must contain non-empty names")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must not contain duplicates")
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError("Model input dimensions must be positive")
        if any(not 0 <= channel <= 255 for channel in self.padding_color):
            raise ValueError("padding_color channels must be within [0, 255]")
        if (
            not math.isfinite(self.confidence_threshold)
            or not 0.0 <= self.confidence_threshold <= 1.0
        ):
            raise ValueError("confidence_threshold must be finite and within [0, 1]")
        if not self.end2end:
            raise ValueError("KitchenGuard learned models must use the NMS-free head")
        if self.output_shape[0] != 1 or self.output_shape[2] != 6:
            raise ValueError("Expected NMS-free output shape [1, max_detections, 6]")
        for name, digest in (
            ("dataset_sha256", self.dataset_sha256),
            ("weights_sha256", self.weights_sha256),
            ("pytorch_sha256", self.pytorch_sha256),
        ):
            if digest is None:
                continue
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if not self.license.strip():
            raise ValueError("license must not be empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "model_name": self.model_name,
            "framework": self.framework,
            "classes": list(self.classes),
            "input": {
                "width": self.input_width,
                "height": self.input_height,
                "layout": "NCHW",
                "dtype": "float32",
                "color_order": "RGB",
                "normalization": "[0,1]",
                "letterbox": True,
                "padding_color": list(self.padding_color),
            },
            "confidence_threshold": self.confidence_threshold,
            "end2end": self.end2end,
            "nms": False,
            "output_shape": list(self.output_shape),
            "dataset_sha256": self.dataset_sha256,
            "weights_sha256": self.weights_sha256,
            "artifacts": {
                "onnx_sha256": self.weights_sha256,
                "pytorch_sha256": self.pytorch_sha256,
            },
            "license": self.license,
        }


def _expect_mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def load_model_manifest(path: Path) -> ModelManifest:
    """Load and strictly validate a model manifest."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Model manifest does not exist: {path}") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid model manifest JSON: {error}") from error
    root = _expect_mapping(raw, "manifest")
    input_config = _expect_mapping(root.get("input"), "input")
    artifacts = root.get("artifacts")
    artifact_config = (
        _expect_mapping(artifacts, "artifacts") if artifacts is not None else {}
    )
    try:
        padding_values = [int(value) for value in input_config["padding_color"]]
        output_values = [int(value) for value in root["output_shape"]]
        if len(padding_values) != 3 or len(output_values) != 3:
            raise ValueError("padding_color and output_shape must contain 3 values")
        return ModelManifest(
            schema_version=int(root["schema_version"]),
            model_name=str(root["model_name"]),
            framework=str(root["framework"]),
            classes=tuple(str(value) for value in root["classes"]),
            input_width=int(input_config["width"]),
            input_height=int(input_config["height"]),
            padding_color=(
                padding_values[0],
                padding_values[1],
                padding_values[2],
            ),
            confidence_threshold=float(root["confidence_threshold"]),
            end2end=bool(root["end2end"]),
            output_shape=(output_values[0], output_values[1], output_values[2]),
            dataset_sha256=str(root["dataset_sha256"]),
            weights_sha256=str(
                artifact_config.get("onnx_sha256", root["weights_sha256"])
            ),
            pytorch_sha256=(
                str(artifact_config["pytorch_sha256"])
                if artifact_config.get("pytorch_sha256") is not None
                else None
            ),
            license=str(root["license"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        validation_prefixes = (
            "Unsupported",
            "KitchenGuard",
            "Expected",
            "Model",
            "classes",
            "padding",
            "confidence",
            "dataset",
            "weights",
            "license",
        )
        if isinstance(error, ValueError) and str(error).startswith(validation_prefixes):
            raise
        raise ValueError(f"Invalid model manifest structure: {error}") from error


def validate_model_file(model_path: Path, manifest: ModelManifest) -> None:
    """Require the deployed model to match the manifest checksum."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Learned model does not exist: {model_path}")
    measured = sha256_file(model_path)
    expected = (
        manifest.pytorch_sha256
        if model_path.suffix.lower() == ".pt"
        else manifest.weights_sha256
    )
    if expected is None:
        raise ValueError(
            f"Model manifest has no checksum for {model_path.suffix or 'this artifact'}"
        )
    if measured != expected:
        raise ValueError(
            "Learned-model SHA-256 mismatch: "
            f"manifest={expected}, measured={measured}"
        )


def write_model_manifest(path: Path, manifest: ModelManifest) -> None:
    """Write a canonical, human-readable manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
