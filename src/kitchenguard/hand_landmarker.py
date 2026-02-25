"""MediaPipe Hand Landmarker adapter with a fakeable frame-level interface."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

from kitchenguard.contact_config import HandLandmarkerConfig

type NormalizedLandmark = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class DetectedHand:
    normalized_landmarks: tuple[NormalizedLandmark, ...]
    handedness: str | None = None

    def __post_init__(self) -> None:
        if len(self.normalized_landmarks) != 21:
            raise ValueError("A detected hand must contain exactly 21 landmarks")
        if any(
            not math.isfinite(value)
            for landmark in self.normalized_landmarks
            for value in landmark
        ):
            raise ValueError("Hand landmarks must contain only finite coordinates")


class HandLandmarker(Protocol):
    def detect(
        self,
        rgb_frame: NDArray[np.uint8],
        timestamp_ms: int,
    ) -> tuple[DetectedHand, ...]: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ModelAssetMetadata:
    filename: str
    model_name: str
    source_url: str
    sha256: str
    mediapipe_version: str

    def to_dict(self) -> dict[str, str]:
        return {
            "filename": self.filename,
            "model_name": self.model_name,
            "source_url": self.source_url,
            "sha256": self.sha256,
            "mediapipe_version": self.mediapipe_version,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_asset(
    model_path: Path,
    manifest_path: Path | None = None,
) -> ModelAssetMetadata:
    """Validate model existence, provenance manifest, checksum, and package version."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Hand Landmarker model not found: {model_path}")
    active_manifest_path = manifest_path or model_path.with_suffix(".json")
    try:
        raw: object = json.loads(active_manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Hand Landmarker manifest not found: {active_manifest_path}"
        ) from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid model manifest {active_manifest_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("Model manifest root must be a JSON object")
    data = cast("dict[str, object]", raw)
    required = ("filename", "model_name", "source_url", "sha256", "mediapipe_version")
    if any(not isinstance(data.get(key), str) for key in required):
        raise ValueError(f"Model manifest must contain string fields: {', '.join(required)}")
    metadata = ModelAssetMetadata(
        filename=cast("str", data["filename"]),
        model_name=cast("str", data["model_name"]),
        source_url=cast("str", data["source_url"]),
        sha256=cast("str", data["sha256"]),
        mediapipe_version=cast("str", data["mediapipe_version"]),
    )
    if model_path.name != metadata.filename:
        raise ValueError(
            f"Model filename {model_path.name!r} does not match manifest "
            f"{metadata.filename!r}"
        )
    actual_hash = sha256_file(model_path)
    if actual_hash != metadata.sha256:
        raise ValueError(
            f"Model SHA-256 mismatch: expected {metadata.sha256}, got {actual_hash}"
        )
    if mp.__version__ != metadata.mediapipe_version:
        raise ValueError(
            f"MediaPipe version mismatch: manifest requires "
            f"{metadata.mediapipe_version}, installed {mp.__version__}"
        )
    return metadata


class MediaPipeHandLandmarker:
    """Blocking MediaPipe adapter configured for decoded recorded-video frames."""

    def __init__(self, model_path: Path, config: HandLandmarkerConfig) -> None:
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=config.num_hands,
            min_hand_detection_confidence=config.min_hand_detection_confidence,
            min_hand_presence_confidence=config.min_hand_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(
        self,
        rgb_frame: NDArray[np.uint8],
        timestamp_ms: int,
    ) -> tuple[DetectedHand, ...]:
        if (
            rgb_frame.ndim != 3
            or rgb_frame.shape[2] != 3
            or rgb_frame.dtype != np.uint8
        ):
            raise ValueError("Expected a uint8 RGB frame with shape (H, W, 3)")
        if timestamp_ms < 0 or timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("MediaPipe video timestamps must be strictly increasing")
        self._last_timestamp_ms = timestamp_ms
        contiguous = np.ascontiguousarray(rgb_frame)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        hands: list[DetectedHand] = []
        for index, landmarks in enumerate(result.hand_landmarks):
            handedness: str | None = None
            if index < len(result.handedness) and result.handedness[index]:
                handedness = result.handedness[index][0].category_name
            hands.append(
                DetectedHand(
                    normalized_landmarks=tuple(
                        (float(landmark.x), float(landmark.y), float(landmark.z))
                        for landmark in landmarks
                    ),
                    handedness=handedness,
                )
            )
        return tuple(hands)

    def close(self) -> None:
        self._landmarker.close()
