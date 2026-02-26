import numpy as np
import pytest

from kitchenguard.learned_preprocessing import (
    decode_end2end_output,
    preprocess_bgr,
)
from kitchenguard.model_manifest import ModelManifest


def manifest() -> ModelManifest:
    return ModelManifest(
        model_name="test",
        framework="test",
        classes=("hand", "utensil", "food_container"),
        input_width=640,
        input_height=640,
        padding_color=(114, 114, 114),
        confidence_threshold=0.25,
        end2end=True,
        output_shape=(1, 300, 6),
        dataset_sha256="1" * 64,
        weights_sha256="2" * 64,
        license="AGPL-3.0-only",
    )


def test_letterbox_preprocessing_is_contiguous_rgb_nchw() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:, :, 2] = 255

    prepared = preprocess_bgr(frame, manifest())

    assert prepared.tensor.shape == (1, 3, 640, 640)
    assert prepared.tensor.dtype == np.float32
    assert prepared.tensor.flags.c_contiguous
    assert prepared.transform.scale == pytest.approx(3.2)
    assert prepared.transform.pad_left == 0
    assert prepared.transform.pad_top == 160
    assert prepared.tensor[0, 0, 320, 320] == pytest.approx(1.0)
    assert prepared.tensor[0, 2, 320, 320] == pytest.approx(0.0)


def test_nms_free_decode_filters_and_restores_half_open_boxes() -> None:
    prepared = preprocess_bgr(np.zeros((100, 200, 3), dtype=np.uint8), manifest())
    output = np.asarray(
        [
            [
                [160.0, 192.0, 480.0, 448.0, 0.9, 1.0],
                [0.0, 0.0, 20.0, 20.0, 0.1, 0.0],
            ]
        ],
        dtype=np.float32,
    )

    detections = decode_end2end_output(output, prepared.transform, manifest())

    assert len(detections) == 1
    assert detections[0].label == "utensil"
    assert detections[0].confidence == pytest.approx(0.9)
    assert (
        detections[0].box.x_min,
        detections[0].box.y_min,
        detections[0].box.x_max,
        detections[0].box.y_max,
    ) == (50, 10, 150, 90)


def test_nms_free_decode_rejects_non_finite_and_unknown_classes() -> None:
    prepared = preprocess_bgr(np.zeros((100, 200, 3), dtype=np.uint8), manifest())
    non_finite = np.asarray([[[0, 0, 1, 1, np.nan, 0]]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        decode_end2end_output(non_finite, prepared.transform, manifest())

    unknown = np.asarray([[[0, 0, 10, 10, 0.9, 99]]], dtype=np.float32)
    with pytest.raises(ValueError, match="unknown class"):
        decode_end2end_output(unknown, prepared.transform, manifest())
