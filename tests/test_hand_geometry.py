import math

import cv2
import numpy as np
import pytest

from kitchenguard.hand_geometry import (
    build_hand_proxy,
    fingertips_inside_polygon,
    hand_region_overlap_ratio,
    normalized_landmarks_to_pixels,
    polygon_mask,
)


def normalized_hand() -> tuple[tuple[float, float, float], ...]:
    return tuple(
        (0.1 + (index % 5) * 0.1, 0.2 + (index // 5) * 0.1, 0.0)
        for index in range(21)
    )


def test_normalized_landmarks_round_clip_and_convert() -> None:
    landmarks = list(normalized_hand())
    landmarks[0] = (-0.2, 1.2, 0.0)
    landmarks[1] = (0.5, 0.5, 0.0)

    points = normalized_landmarks_to_pixels(
        tuple(landmarks), frame_width=101, frame_height=51
    )

    assert points[0] == (0, 50)
    assert points[1] == (50, 25)


def test_normalized_landmarks_require_21_finite_points() -> None:
    with pytest.raises(ValueError, match="exactly 21"):
        normalized_landmarks_to_pixels(
            normalized_hand()[:-1], frame_width=100, frame_height=100
        )

    landmarks = list(normalized_hand())
    landmarks[5] = (math.nan, 0.2, 0.0)
    with pytest.raises(ValueError, match="finite"):
        normalized_landmarks_to_pixels(
            tuple(landmarks), frame_width=100, frame_height=100
        )


def test_proxy_mask_polygon_and_box_stay_inside_frame() -> None:
    points = normalized_landmarks_to_pixels(
        normalized_hand(), frame_width=100, frame_height=80
    )
    proxy = build_hand_proxy(
        points,
        frame_width=100,
        frame_height=80,
        padding_px=8,
    )

    assert proxy.mask.shape == (80, 100)
    assert proxy.mask.dtype == np.uint8
    assert cv2.countNonZero(proxy.mask) > 0
    assert 0 <= proxy.box.x_min < proxy.box.x_max <= 100
    assert 0 <= proxy.box.y_min < proxy.box.y_max <= 80
    assert all(0 <= x < 100 and 0 <= y < 80 for x, y in proxy.proxy_polygon)


def test_padding_increases_proxy_area() -> None:
    points = normalized_landmarks_to_pixels(
        normalized_hand(), frame_width=100, frame_height=80
    )
    base = build_hand_proxy(
        points, frame_width=100, frame_height=80, padding_px=0
    )
    padded = build_hand_proxy(
        points, frame_width=100, frame_height=80, padding_px=5
    )

    assert cv2.countNonZero(padded.mask) > cv2.countNonZero(base.mask)


def test_overlap_ratio_uses_hand_area_as_denominator() -> None:
    hand = np.zeros((10, 10), dtype=np.uint8)
    food = np.zeros((10, 10), dtype=np.uint8)
    hand[2:6, 2:6] = 255
    food[2:6, 2:4] = 255

    assert hand_region_overlap_ratio(hand, food) == 0.5


def test_fingertips_on_boundary_count_as_inside() -> None:
    landmarks = tuple((0, 0) for _ in range(21))
    mutable = list(landmarks)
    mutable[4] = (10, 10)
    mutable[8] = (20, 15)
    mutable[12] = (21, 15)
    polygon = ((10, 10), (20, 10), (20, 20), (10, 20))

    assert fingertips_inside_polygon(tuple(mutable), polygon) == (4, 8)
    assert cv2.countNonZero(
        polygon_mask(polygon, frame_width=30, frame_height=30)
    ) > 0
