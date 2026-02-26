import json
from pathlib import Path

import pytest

from kitchenguard.model_manifest import (
    ModelManifest,
    load_model_manifest,
    sha256_file,
    validate_model_file,
    write_model_manifest,
)


def manifest(
    weights_sha256: str = "0" * 64,
    pytorch_sha256: str | None = None,
) -> ModelManifest:
    return ModelManifest(
        model_name="kitchenguard-yolo26n",
        framework="ultralytics-yolo26-onnx",
        classes=("hand", "utensil", "food_container"),
        input_width=640,
        input_height=640,
        padding_color=(114, 114, 114),
        confidence_threshold=0.25,
        end2end=True,
        output_shape=(1, 300, 6),
        dataset_sha256="1" * 64,
        weights_sha256=weights_sha256,
        pytorch_sha256=pytorch_sha256,
        license="AGPL-3.0-only",
    )


def test_model_manifest_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    write_model_manifest(path, manifest())

    loaded = load_model_manifest(path)

    assert loaded == manifest()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["nms"] is False
    assert raw["input"]["layout"] == "NCHW"


def test_model_manifest_rejects_nms_model() -> None:
    with pytest.raises(ValueError, match="NMS-free"):
        ModelManifest(
            model_name="bad",
            framework="test",
            classes=("hand",),
            input_width=640,
            input_height=640,
            padding_color=(114, 114, 114),
            confidence_threshold=0.25,
            end2end=False,
            output_shape=(1, 300, 6),
            dataset_sha256="1" * 64,
            weights_sha256="2" * 64,
            license="AGPL-3.0-only",
        )


def test_model_checksum_validation(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"model")
    matching = manifest(sha256_file(model_path))

    validate_model_file(model_path, matching)

    with pytest.raises(ValueError, match="mismatch"):
        validate_model_file(model_path, manifest())


def test_model_manifest_validates_pytorch_and_onnx_artifacts(tmp_path: Path) -> None:
    pytorch_path = tmp_path / "model.pt"
    onnx_path = tmp_path / "model.onnx"
    pytorch_path.write_bytes(b"pytorch")
    onnx_path.write_bytes(b"onnx")
    deployed = manifest(
        sha256_file(onnx_path),
        pytorch_sha256=sha256_file(pytorch_path),
    )

    validate_model_file(pytorch_path, deployed)
    validate_model_file(onnx_path, deployed)
