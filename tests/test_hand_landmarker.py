import hashlib
import json
from pathlib import Path

import mediapipe as mp
import pytest

from kitchenguard.hand_landmarker import DetectedHand, validate_model_asset


def landmarks() -> tuple[tuple[float, float, float], ...]:
    return tuple((index / 20, index / 20, 0.0) for index in range(21))


def test_detected_hand_requires_exactly_21_finite_landmarks() -> None:
    assert len(DetectedHand(landmarks()).normalized_landmarks) == 21
    with pytest.raises(ValueError, match="exactly 21"):
        DetectedHand(landmarks()[:-1])


def test_model_manifest_validates_filename_hash_and_version(tmp_path: Path) -> None:
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"model bytes")
    sha256 = hashlib.sha256(b"model bytes").hexdigest()
    manifest = tmp_path / "hand_landmarker.json"
    manifest.write_text(
        json.dumps(
            {
                "filename": model.name,
                "model_name": "test model",
                "source_url": "https://example.test/model.task",
                "sha256": sha256,
                "mediapipe_version": mp.__version__,
            }
        ),
        encoding="utf-8",
    )

    metadata = validate_model_asset(model)

    assert metadata.sha256 == sha256


def test_model_manifest_rejects_checksum_mismatch(tmp_path: Path) -> None:
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"model bytes")
    (tmp_path / "hand_landmarker.json").write_text(
        json.dumps(
            {
                "filename": model.name,
                "model_name": "test model",
                "source_url": "https://example.test/model.task",
                "sha256": "0" * 64,
                "mediapipe_version": mp.__version__,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_model_asset(model)
